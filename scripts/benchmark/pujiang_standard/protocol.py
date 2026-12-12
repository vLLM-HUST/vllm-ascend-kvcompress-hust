"""Load and pin five-datasets-20261113-v1. Questions are not in this bundle."""

import hashlib
import json
from pathlib import Path

STANDARD_ID = "five-datasets-20261113-v1"
STANDARD_SHA256 = "66c050b7c6d705853f10bc437e6ace1707a9b46d43b6bdb7159724045045b756"
RUN_GUIDE_ID = "five-datasets-run-guide-20261116-v2"
RUN_GUIDE_SHA256 = "1f8305a89b44fd82fe5cf44be6a930fd33ef537cb8630dc1646f9a7fec68781e"
SCOPES = {
    "quick": ("mmlu",),
    "full": ("mmlu", "hle", "frontier", "swe", "terminal"),
}
PROFILE_FILES = {
    "mmlu": "mmlu-fixed200.json",
    "hle": "hle-fixed200.json",
    "frontier": "frontier-full160.json",
    "swe": "public-agent-trace-fixed32-v1.json",
    "terminal": "public-agent-trace-fixed32-v1.json",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol(root):
    """Return the pinned standard and its profile files, or raise ValueError."""
    root = Path(root)
    path = root / "standard.json"
    if not path.is_file():
        raise ValueError(f"missing standard.json under {root}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != STANDARD_SHA256:
        raise ValueError(
            f"standard.json SHA256 is {digest}, expected {STANDARD_SHA256}"
        )
    standard = json.loads(raw)
    if (
        standard.get("standard_id") != STANDARD_ID
        or len(standard.get("datasets", [])) != 5
    ):
        raise ValueError("standard identity does not match five-datasets-20261113-v1")
    profiles = {}
    for name, artifact in standard["artifacts"].items():
        file = root / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"missing protocol artifact: {name}")
        if (
            file.stat().st_size != artifact["bytes"]
            or _sha256(file) != artifact["sha256"]
        ):
            raise ValueError(f"protocol artifact checksum mismatch: {name}")
        if name in PROFILE_FILES.values():
            profiles[name] = json.loads(file.read_bytes())
    return {"root": root, "digest": digest, "standard": standard, "profiles": profiles}


def dataset_spec(bundle, dataset_id):
    for spec in bundle["standard"]["datasets"]:
        if spec["id"] == dataset_id:
            return spec
    raise ValueError(f"unknown dataset: {dataset_id}")


def profile_for(bundle, dataset_id):
    name = PROFILE_FILES[dataset_id]
    try:
        return bundle["profiles"][name]
    except KeyError as error:
        raise ValueError(f"protocol profile was not loaded: {name}") from error


def load_run_guide(path):
    """Pin the run guide. Its timings are a historical engine, not this result."""
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RUN_GUIDE_SHA256:
        raise ValueError(f"run guide SHA256 is {digest}, expected {RUN_GUIDE_SHA256}")
    guide = json.loads(raw)
    if (
        guide.get("guide_id") != RUN_GUIDE_ID
        or guide.get("standard_id") != STANDARD_ID
        or guide.get("standard_sha256") != STANDARD_SHA256
    ):
        raise ValueError("run guide identity does not match five-datasets-20261113-v1")
    return {"path": path, "digest": digest, "guide": guide}
