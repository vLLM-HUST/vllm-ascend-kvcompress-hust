"""B0 is the same server with the plugin off. B1 adds only the plugin config."""

import json
from pathlib import Path

from .protocol import STANDARD_ID


def load_pair(path):
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_config_dir"] = path.parent
    return config


def _flag(args, name):
    if name not in args:
        raise ValueError(f"server_args is missing {name}")
    value = args[args.index(name) + 1]
    if not value.isdigit():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def check_pair(config, scope, *, required_concurrency=None):
    if config.get("standard_id") != STANDARD_ID:
        raise ValueError(f"pair config must pin {STANDARD_ID}")
    arms = config.get("arms") or {}
    if set(arms) != {"b0", "b1"}:
        raise ValueError("pair config requires exactly b0 and b1")
    b0, b1 = arms["b0"], arms["b1"]
    if b0.get("plugin_config"):
        raise ValueError("B0 must leave the plugin off")
    plugin = b1.get("plugin_config")
    if not plugin:
        raise ValueError("B1 requires plugin_config")
    plugin_path = Path(plugin)
    if not plugin_path.is_absolute():
        plugin_path = config["_config_dir"] / plugin_path
    if not plugin_path.is_file():
        raise ValueError(f"missing B1 plugin configuration: {plugin_path}")
    for key in ("base_url", "served_model"):
        if b0.get(key) != b1.get(key) or not b0.get(key):
            raise ValueError(f"B0 and B1 {key} must be identical")
    args = config.get("server_args")
    if not isinstance(args, list) or "--no-enable-prefix-caching" not in args:
        raise ValueError("both arms must disable prefix caching")
    if (
        "--tensor-parallel-size" not in args
        or _flag(args, "--tensor-parallel-size") != 2
    ):
        raise ValueError("Qwen3.5-35B-A3B pair uses tensor-parallel-size 2")
    sequences = _flag(args, "--max-num-seqs")
    if required_concurrency is None:
        if scope not in ("quick", "full"):
            raise ValueError("standard pair scope must be quick or full")
        needed = 200
    else:
        if type(required_concurrency) is not int or required_concurrency <= 0:
            raise ValueError("required_concurrency must be a positive integer")
        needed = required_concurrency
    if sequences < needed:
        raise ValueError(
            f"--max-num-seqs {sequences} cannot admit the frozen concurrency {needed}"
        )
    if _flag(args, "--max-model-len") < 18432:
        raise ValueError(
            "--max-model-len must cover a 16384-token trace plus 2048 output"
        )
    env = config.get("server_env") or {}
    devices = str(env.get("ASCEND_RT_VISIBLE_DEVICES", ""))
    ids = [item for item in devices.split(",") if item.strip()]
    if len(ids) != 2 or len(set(ids)) != 2:
        raise ValueError(
            "ASCEND_RT_VISIBLE_DEVICES must list two distinct runtime-visible ids"
        )
    physical = config.get("physical_devices")
    if physical is not None and (
        not isinstance(physical, list)
        or len(physical) != 2
        or any(type(item) is not int or item < 0 for item in physical)
        or len(set(physical)) != 2
    ):
        raise ValueError("physical_devices must list two distinct nonnegative integers")
    return {
        "standard_id": config.get("standard_id"),
        "served_model": b0["served_model"],
        "base_url": b0["base_url"],
        "plugin_config": str(plugin_path),
        "max_num_seqs": sequences,
        "max_model_len": _flag(args, "--max-model-len"),
    }
