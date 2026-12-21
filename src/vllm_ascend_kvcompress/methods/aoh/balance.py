# SPDX-License-Identifier: Apache-2.0
"""Permute whole TP shards once. No KV traffic crosses ranks during inference."""

from __future__ import annotations

import numpy as np
import torch


def balance(labels: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Minimize the larger allocation with the minimum number of swaps."""
    if labels.shape[1] != 2:
        raise ValueError("AoH TP balancing expects two KV heads")
    delta = labels[:, 0].astype(int) - labels[:, 1].astype(int)
    excess = int(delta.sum())
    swaps = tuple(
        int(i) for i in np.flatnonzero(delta == np.sign(excess))[: abs(excess) // 2]
    )
    result = labels.copy()
    if swaps:
        result[list(swaps)] = labels[list(swaps), ::-1]
    return result, swaps


@torch.no_grad()
def exchange_shards(runner, layer_indices, swaps):
    if not swaps:
        return
    from vllm.distributed import get_tp_group
    from vllm.model_executor.models.utils import extract_layer_index

    group = get_tp_group()
    context = runner.compilation_config.static_forward_context
    targets = {layer_indices[i] for i in swaps}
    modules = {}
    for module in runner.get_model().modules():
        attn = getattr(module, "attn", None)
        name = getattr(attn, "layer_name", None)
        if (
            name is None
            or context.get(name) is not attn
            or not hasattr(module, "qkv_proj")
            or not hasattr(module, "o_proj")
        ):
            continue
        index = extract_layer_index(name)
        if index in targets:
            modules[index] = module
    if set(modules) != targets or group.world_size != 2:
        raise RuntimeError("AoH cannot identify the TP2 attention projections")
    for index in sorted(targets):
        module = modules[index]
        for proj in (module.qkv_proj, module.o_proj):
            weight = proj.weight
            if (
                weight.ndim != 2
                or weight.dtype not in (torch.float16, torch.bfloat16)
                or getattr(proj, "bias", None) is not None
                or getattr(proj, "quant_config", None) is not None
                or getattr(proj, "tp_size", 2) != 2
            ):
                raise RuntimeError(
                    "AoH balancing requires dense bias-free TP2 projections"
                )
    for index in sorted(targets):
        # Q, gate, K and V move together with the matching input columns of
        # the row-parallel output projection. Q/K norms are replicated.
        for proj in (modules[index].qkv_proj, modules[index].o_proj):
            weight = proj.weight
            dense = weight
            if weight.device.type == "npu":
                import torch_npu

                dense = torch_npu.npu_format_cast(weight, 2)
            parts = group.all_gather(dense.contiguous(), dim=0).chunk(2, dim=0)
            weight.copy_(parts[1 - group.rank_in_group])
            del parts
