#!/usr/bin/env python3
"""Run plugin-off and plugin-on arms on one HUST host."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def arm_environment(arm, prefix, inherited=None):
    """Both arms share the host. Clear inherited activation before setting the mode."""
    env = dict(os.environ if inherited is None else inherited)
    for key in list(env):
        if key.startswith("VLLM_") and key != "VLLM_API_KEY":
            env.pop(key)
    env["KVCOMPRESS_HOST_ENV"] = str(prefix)
    env["VLLM_ASCEND_KVCOMPRESS_ENABLED"] = "1" if arm == "b1" else "0"
    env["VLLM_PLUGINS"] = "ascend,ascend_kvcompress" if arm == "b1" else "ascend"
    if arm == "b1":
        config = (os.environ if inherited is None else inherited).get(
            "VLLM_ASCEND_KVCOMPRESS_CONFIG"
        )
        if not config:
            raise ValueError("B1 run requires VLLM_ASCEND_KVCOMPRESS_CONFIG")
        config = Path(config).expanduser().resolve()
        if not config.is_file():
            raise ValueError(f"missing B1 plugin configuration: {config}")
        env["VLLM_ASCEND_KVCOMPRESS_CONFIG"] = str(config)
    return env


def main():
    parser = argparse.ArgumentParser(prog="set_env.sh", description=__doc__)
    parser.add_argument("action", choices=("run",))
    parser.add_argument("target", choices=("b0", "b1"))
    parser.add_argument("--prefix", type=Path)
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    command = argv[boundary + 1 :]
    args = parser.parse_args(argv[:boundary])
    try:
        default = Path(
            os.environ.get("KVCOMPRESS_HOST_ENV", ROOT.parent / ".envs/kvcompress-host")
        )
        prefix = (args.prefix or default).expanduser().absolute()
        if not command:
            parser.error("run requires -- COMMAND [ARGS...]")
        env = arm_environment(args.target, prefix)
        os.execvpe(
            "bash",
            ["bash", str(ROOT / "scripts/env/ascend_env.sh"), *command],
            env,
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
