"""Freeze this plugin's B0/B1. A plan is not a completed model run."""

import hashlib
import json
import subprocess
from pathlib import Path

SCHEDULER_COMMIT = "KV compression scheduler commit "
WORKER_ACK = "KV compression worker commit acknowledged "
SCHEDULER_BOUND = "Ascend KV compression scheduler bound "
WORKER_BOUND = "Ascend KV compression cache bound "


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def activation_from_log(text):
    """HTTP success is not activation. Only scheduler commit plus worker ack counts."""
    if not text:
        return {
            "status": "not_observed",
            "scheduler_commits": 0,
            "worker_acks": 0,
            "scheduler_bound": False,
            "worker_bound": False,
        }
    commits = text.count(SCHEDULER_COMMIT)
    acks = text.count(WORKER_ACK)
    bound = SCHEDULER_BOUND in text
    worker = WORKER_BOUND in text
    if commits and acks:
        status = "triggered"
    elif bound or worker or commits or acks:
        status = "loaded_not_triggered"
    else:
        status = "not_observed"
    return {
        "status": status,
        "scheduler_commits": commits,
        "worker_acks": acks,
        "scheduler_bound": bound,
        "worker_bound": worker,
    }


def tokenizer_files(model_path, expected):
    model_path = Path(model_path)
    files = {}
    for name, digest in expected.items():
        path = model_path / name
        actual = _sha_file(path) if path.is_file() else None
        files[name] = {"sha256": actual, "match": actual == digest}
    return {
        "model_path": str(model_path),
        "match": all(item["match"] for item in files.values()),
        "files": files,
    }


def plugin_facts(config_path):
    config_path = Path(config_path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    method = payload.get("method_config") or {}
    stats = Path(str(method.get("stats_path", "")))
    return {
        "path": str(config_path),
        "sha256": _sha_file(config_path),
        "provider": payload.get("provider"),
        "method": payload.get("method"),
        "stats_path": str(stats),
        "stats_exists": stats.is_file(),
        "stats_sha256": _sha_file(stats) if stats.is_file() else None,
        "auto_calibrate": method.get("auto_calibrate"),
        "kv_budget": method.get("kv_budget"),
        "recompute_window": method.get("recompute_window"),
        "min_output_tokens_for_compression": method.get(
            "min_output_tokens_for_compression"
        ),
    }


def _serve_argv(model_path, server_args):
    return [
        "python",
        "scripts/env/benchmark_host.py",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model_path),
        *server_args,
    ]


def arm_commands(model_path, server_args, plugin_config):
    """B0 and B1 share argv. Only the process environment differs."""
    argv = _serve_argv(model_path, server_args)
    b0 = {
        "launcher": ["scripts/set_env.sh", "run", "b0", "--", *argv],
        "env": {
            "VLLM_ASCEND_KVCOMPRESS_ENABLED": "0",
            "VLLM_PLUGINS": "ascend",
        },
    }
    b1 = {
        "launcher": ["scripts/set_env.sh", "run", "b1", "--", *argv],
        "env": {
            "VLLM_ASCEND_KVCOMPRESS_ENABLED": "1",
            "VLLM_PLUGINS": "ascend,ascend_kvcompress",
            "VLLM_ASCEND_KVCOMPRESS_CONFIG": str(plugin_config),
        },
    }
    return {"b0": b0, "b1": b1, "argv_difference": []}


def write_local_pair(example_path, model_path, stats_path, output):
    example_path = Path(example_path)
    output = Path(output)
    if (output / "pair.json").exists():
        raise ValueError(f"local pair already exists: {output / 'pair.json'}")
    output.mkdir(parents=True, exist_ok=True)
    example = json.loads(example_path.read_text(encoding="utf-8"))
    plugin_rel = example["arms"]["b1"]["plugin_config"]
    plugin_src = Path(plugin_rel)
    if not plugin_src.is_absolute():
        plugin_src = example_path.parent / plugin_src
    plugin = json.loads(plugin_src.read_text(encoding="utf-8"))
    plugin["method_config"]["stats_path"] = str(Path(stats_path).resolve())
    plugin_out = output / "qwen3.5-35b-a3b-triattention.json"
    plugin_out.write_text(
        json.dumps(plugin, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    example.pop("_config_dir", None)
    example["model_path"] = str(Path(model_path).resolve())
    example["arms"]["b1"]["plugin_config"] = plugin_out.name
    pair_out = output / "pair.json"
    pair_out.write_text(
        json.dumps(example, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return pair_out


def worktree_identity(repo):
    repo = Path(repo)

    def run(args):
        return subprocess.check_output(args, cwd=repo, text=True).strip()

    porcelain = run(["git", "status", "--porcelain"])
    return {
        "repository": "vllm-ascend-kvcompress-hust",
        "path": str(repo),
        "head": run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(porcelain),
    }


def hardware_status(device_paths):
    present = [str(path) for path in device_paths if Path(path).exists()]
    return {
        "status": "available"
        if present and len(present) == len(device_paths)
        else "not_available",
        "devices": present,
    }
