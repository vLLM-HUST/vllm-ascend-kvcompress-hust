# SPDX-License-Identifier: Apache-2.0
"""Offline AoH classification from original, unsharded Q/K projections."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ...host.model_config import model_shape_from_config
from ..base import ModelShape

FILES = ("eff_rank.npy", "eff_rank_kv.npy", "head_classification.npy")


def effective_rank(query: torch.Tensor, key: torch.Tensor) -> float:
    # Thin QR removes orthogonal factors from K.T @ Q without squaring
    # the condition number or materializing the hidden x hidden product.
    rq = torch.linalg.qr(query.float().T, mode="r").R
    rk = torch.linalg.qr(key.float().T, mode="r").R
    singular = torch.linalg.svdvals(rk @ rq.T)
    total = singular.sum()
    if not torch.isfinite(total) or total <= 0:
        raise ValueError("AoH needs finite, nonzero Q/K spectra")
    p = singular[singular > 0] / total
    return float(torch.exp(-(p * p.log()).sum()))


def score_layer(
    q: torch.Tensor, k: torch.Tensor, shape: ModelShape, gated: bool
) -> list[float]:
    nq, nk, d = shape.num_attention_heads, shape.num_kv_heads, shape.head_dim
    if (
        q.ndim != 2
        or q.shape[0] != nq * d * (1 + int(gated))
        or k.shape != (nk * d, q.shape[1])
        or nq % nk
    ):
        raise ValueError("unexpected Q/K projection shape or GQA grouping")
    queries = q.reshape(nq, 1 + int(gated), d, -1)[:, 0]
    keys = k.reshape(nk, d, -1)
    return [
        effective_rank(head, keys[i // (nq // nk)]) for i, head in enumerate(queries)
    ]


def classify(
    scores: np.ndarray, kv_heads: int, global_heads: int
) -> tuple[np.ndarray, np.ndarray]:
    if type(global_heads) is not int or not 0 <= global_heads <= kv_heads:
        raise ValueError("invalid number of global heads per layer")
    groups = scores.reshape(len(scores), kv_heads, -1).mean(axis=-1)
    order = np.argsort(groups, axis=-1, kind="stable")
    labels = np.zeros(groups.shape, dtype=np.uint8)
    np.put_along_axis(labels, order[:, :global_heads], 1, axis=-1)
    return groups, labels


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(model: Path, shape: ModelShape) -> dict:
    index = model / "model.safetensors.index.json"
    return dict(
        format_version=1,
        model_type=shape.model_type,
        layers=list(shape.full_attention_layer_indices),
        num_attention_heads=shape.num_attention_heads,
        num_kv_heads=shape.num_kv_heads,
        head_dim=shape.head_dim,
        config_sha256=_digest(model / "config.json"),
        index_sha256=_digest(index) if index.exists() else None,
    )


def _projections(model: Path, shape: ModelShape):
    from safetensors import safe_open

    index = model / "model.safetensors.index.json"
    if index.exists():
        weights = json.loads(index.read_text())["weight_map"]
    else:
        path = model / "model.safetensors"
        with safe_open(path, framework="pt", device="cpu") as f:
            weights = dict.fromkeys(f.keys(), path.name)
    for layer in shape.full_attention_layer_indices:
        pair = []
        for kind in ("q", "k"):
            suffix = f"layers.{layer}.self_attn.{kind}_proj.weight"
            names = [
                name
                for name in weights
                if name in (f"model.{suffix}", f"model.language_model.{suffix}")
            ]
            if len(names) != 1:
                raise ValueError(f"expected one projection for {suffix}")
            name = names[0]
            with safe_open(model / weights[name], framework="pt", device="cpu") as f:
                pair.append(f.get_tensor(name))
        yield pair


def generate(
    model: Path,
    output: Path,
    global_heads: int | None = None,
    upstream_commit: str | None = None,
) -> None:
    if upstream_commit is not None and not re.fullmatch(
        "[0-9a-f]{40}", upstream_commit
    ):
        raise ValueError("expected a full upstream commit SHA")
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    shape = model_shape_from_config(
        SimpleNamespace(hf_text_config=SimpleNamespace(**text))
    )
    gated = text.get("attn_output_gate", shape.model_type.startswith("qwen3_5"))
    if global_heads is None:
        global_heads = (shape.num_kv_heads + 1) // 2
    fingerprint = hashlib.sha256()
    rows = []
    for q, k in _projections(model, shape):
        for weight in (q, k):
            fingerprint.update(weight.contiguous().view(torch.uint8).numpy())
        rows.append(score_layer(q, k, shape, gated))
    scores = np.asarray(rows, dtype=np.float32)
    groups, labels = classify(scores, shape.num_kv_heads, global_heads)
    output.mkdir(exist_ok=True, parents=True)
    for name, array in zip(FILES, (scores, groups, labels), strict=True):
        np.save(output / name, array, allow_pickle=False)
    metadata = dict(
        **_identity(model, shape),
        model=model.name,
        qk_sha256=fingerprint.hexdigest(),
        gated=gated,
        upstream="https://github.com/ernie-research/AoH",
        upstream_commit=upstream_commit,
        algorithm="fp32-qr-svd",
        aggregation="gqa-mean-stable-ascending",
        global_heads=global_heads,
        sha256={name: _digest(output / name) for name in FILES},
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_table(
    directory: Path, model: Path, shape: ModelShape, *, verify_weights: bool = False
) -> np.ndarray:
    metadata = json.loads((directory / "metadata.json").read_text())
    if any(metadata.get(k) != v for k, v in _identity(model, shape).items()):
        raise ValueError("AoH table does not match checkpoint or layer mapping")
    if verify_weights:
        fingerprint = hashlib.sha256()
        for pair in _projections(model, shape):
            for weight in pair:
                fingerprint.update(weight.contiguous().view(torch.uint8).numpy())
        if metadata["qk_sha256"] != fingerprint.hexdigest():
            raise ValueError("AoH Q/K weight fingerprint mismatch")
    for name in FILES:
        if metadata["sha256"][name] != _digest(directory / name):
            raise ValueError(f"AoH artifact checksum mismatch: {name}")
    scores, groups, labels = (
        np.load(directory / name, allow_pickle=False) for name in FILES
    )
    if (
        scores.shape
        != (len(shape.full_attention_layer_indices), shape.num_attention_heads)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or np.any(scores <= 0)
    ):
        raise ValueError("invalid AoH effective ranks")
    expected, mask = classify(scores, shape.num_kv_heads, metadata["global_heads"])
    if (
        labels.dtype != np.uint8
        or not np.array_equal(mask, labels)
        or groups.shape != mask.shape
        or not np.allclose(expected, groups, rtol=1e-6)
    ):
        raise ValueError("inconsistent AoH KV classification")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--global-heads", type=int)
    parser.add_argument("--upstream-commit")
    args = parser.parse_args()
    generate(args.model, args.output, args.global_heads, args.upstream_commit)


if __name__ == "__main__":
    main()
