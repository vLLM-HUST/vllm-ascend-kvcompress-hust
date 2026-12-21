#!/usr/bin/env python3
"""Run the frozen five-dataset protocol against this plugin's B0 and B1."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.benchmark.common.io import write  # noqa: E402
from scripts.benchmark.pujiang_standard.execute import (  # noqa: E402
    compare_tokenize,
    run_arm,
    tokenize_arm,
)
from scripts.benchmark.pujiang_standard.graders import grader_identity  # noqa: E402
from scripts.benchmark.pujiang_standard.identity import (  # noqa: E402
    activation_from_log,
    arm_commands,
    hardware_status,
    plugin_facts,
    tokenizer_files,
    worktree_identity,
    write_local_pair,
)
from scripts.benchmark.pujiang_standard.inputs import prepare_inputs  # noqa: E402
from scripts.benchmark.pujiang_standard.pair import (  # noqa: E402
    check_pair,
    load_pair,
)
from scripts.benchmark.pujiang_standard.plan import campaign  # noqa: E402
from scripts.benchmark.pujiang_standard.protocol import (  # noqa: E402
    STANDARD_ID,
    load_protocol,
    load_run_guide,
)
from scripts.benchmark.pujiang_standard.regrade import (  # noqa: E402
    prepare_judge,
    rescore_judge,
)
from scripts.benchmark.pujiang_standard.report import (  # noqa: E402
    campaign_report,
    pair_delta,
)


def parser():
    p = argparse.ArgumentParser(
        prog="run_benchmark.sh",
        description=(
            "Frozen five-datasets-20261113-v1 campaign. "
            "B0 disables this plugin and B1 enables it on the same host."
        ),
    )
    p.add_argument(
        "action",
        choices=(
            "verify",
            "plan",
            "prepare-inputs",
            "check-pair",
            "freeze",
            "readiness",
            "run",
            "judge",
            "tokenize",
            "report",
            "prepare-judge",
            "rescore",
        ),
    )
    p.add_argument("--protocol", type=Path)
    p.add_argument("--run-guide", type=Path)
    p.add_argument("--pujiang-root", type=Path)
    p.add_argument("--scope", choices=("quick", "full"))
    p.add_argument("--dataset", choices=("mmlu", "hle", "frontier", "swe", "terminal"))
    p.add_argument("--arm", choices=("b0", "b1"))
    p.add_argument("--config", type=Path)
    p.add_argument("--base-url")
    p.add_argument("--served-model")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--api-key-env")
    p.add_argument("--model-path", type=Path)
    p.add_argument("--stats-path", type=Path)
    p.add_argument("--example-pair", type=Path)
    p.add_argument("--activation-log", type=Path)
    p.add_argument("--preparation", type=Path)
    p.add_argument("--arm-root", type=Path)
    p.add_argument("--other-tokenize", type=Path)
    p.add_argument("--solver-output", type=Path)
    p.add_argument("--judge-material", type=Path)
    p.add_argument("--judge-output", type=Path)
    return p


def _protocol(args, p):
    if not args.protocol:
        p.error("this action requires --protocol")
    try:
        return load_protocol(args.protocol)
    except ValueError as error:
        p.error(str(error))


def _guide(args, p):
    if not args.run_guide:
        p.error("this action requires --run-guide")
    try:
        return load_run_guide(args.run_guide)
    except ValueError as error:
        p.error(str(error))


def _report(baseline, candidate, output):
    left = json.loads((Path(baseline) / "summary.json").read_text(encoding="utf-8"))
    right = json.loads((Path(candidate) / "summary.json").read_text(encoding="utf-8"))
    same_cases = json.loads((Path(baseline) / "plan.json").read_text(encoding="utf-8"))
    other_cases = json.loads(
        (Path(candidate) / "plan.json").read_text(encoding="utf-8")
    )
    if same_cases["dataset"]["cases"] != other_cases["dataset"]["cases"]:
        raise ValueError("arms do not share the frozen case list")
    if same_cases["dataset"]["generation"] != other_cases["dataset"]["generation"]:
        raise ValueError("arms do not share the frozen generation settings")
    payload = {
        "standard_id": left["standard_id"],
        "standard_sha256": left["standard_sha256"],
        "dataset": left["dataset"],
        "scope": left["scope"],
        "phase": left["phase"],
        "complete": left["unfinished"] == 0 and right["unfinished"] == 0,
        "execution_status": "executed"
        if left["unfinished"] == 0 and right["unfinished"] == 0
        else "partial",
        "delta": pair_delta(left, right),
        "b0": left,
        "b1": right,
    }
    write(output, payload)
    return payload


def _identity(args, pair_path):
    config = load_pair(pair_path)
    checked = check_pair(config, args.scope)
    plugin = plugin_facts(checked["plugin_config"])
    commands = arm_commands(
        config["model_path"], config["server_args"], checked["plugin_config"]
    )
    runtime_ids = str(config["server_env"]["ASCEND_RT_VISIBLE_DEVICES"]).split(",")
    physical_ids = config.get("physical_devices", runtime_ids)
    devices = [Path(f"/dev/davinci{item}") for item in physical_ids]
    model = Path(config["model_path"])
    return {
        "mod_repository": "vllm-ascend-kvcompress-hust",
        "mod_revision": worktree_identity(ROOT),
        "base_runtime": json.loads(
            (ROOT / "requirements/ascend-host.json").read_text(encoding="utf-8")
        ),
        "mod_activation": {
            "b0": "VLLM_ASCEND_KVCOMPRESS_ENABLED=0 and VLLM_PLUGINS=ascend",
            "b1": (
                "VLLM_ASCEND_KVCOMPRESS_ENABLED=1, plugin entry, "
                "and VLLM_ASCEND_KVCOMPRESS_CONFIG"
            ),
            "evidence": "not_observed",
        },
        "pair": checked,
        "plugin": plugin,
        "commands": commands,
        "model_path_exists": model.is_dir(),
        "hardware": hardware_status(devices),
        "server_env": config["server_env"],
        "physical_devices": list(physical_ids),
        "model_experiment": "not_executed",
        "judge_graders": {
            dataset: grader_identity(dataset) for dataset in ("hle", "frontier")
        },
    }


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.action in ("prepare-judge", "rescore"):
            if args.dataset not in ("hle", "frontier") or not args.output:
                p.error(
                    "prepare-judge/rescore require --dataset hle|frontier and --output"
                )
            bundle = _protocol(args, p)
            if args.action == "prepare-judge":
                if not args.solver_output or not args.judge_material:
                    p.error(
                        "prepare-judge requires --solver-output and --judge-material"
                    )
                result = prepare_judge(
                    bundle,
                    args.dataset,
                    args.solver_output,
                    args.judge_material,
                    args.output,
                )
            else:
                if not args.judge_output:
                    p.error("rescore requires --judge-output")
                result = rescore_judge(
                    bundle, args.dataset, args.judge_output, args.output
                )
            print(json.dumps(result, indent=2))
            return
        if args.action == "verify":
            bundle = _protocol(args, p)
            payload = {"standard_id": STANDARD_ID, "sha256": bundle["digest"]}
            if args.run_guide:
                guide = _guide(args, p)
                payload["run_guide_id"] = guide["guide"]["guide_id"]
                payload["run_guide_sha256"] = guide["digest"]
            print(json.dumps(payload))
            return
        if args.action == "plan":
            if not args.scope or not args.output:
                p.error("plan requires --scope and --output")
            plan = campaign(_protocol(args, p), args.scope)
            write(args.output, plan)
            print(args.output)
            return
        if args.action == "prepare-inputs":
            if not args.scope or not args.output or not args.pujiang_root:
                p.error("prepare-inputs requires --scope, --pujiang-root and --output")
            manifest = prepare_inputs(
                _protocol(args, p), args.scope, args.pujiang_root, args.output
            )
            print(json.dumps(manifest, indent=2))
            return
        if args.action in ("freeze", "readiness"):
            if not args.scope or not args.output:
                p.error(f"{args.action} requires --scope and --output")
            if (
                args.action == "freeze"
                and args.example_pair
                and args.model_path
                and args.stats_path
            ):
                args.config = write_local_pair(
                    args.example_pair,
                    args.model_path,
                    args.stats_path,
                    args.output.parent / f"{args.output.stem}-pair",
                )
            if not args.config:
                p.error(f"{args.action} requires --config")
            bundle = _protocol(args, p)
            guide = _guide(args, p)
            identity = _identity(args, args.config)
            if args.model_path:
                profile = bundle["profiles"]["public-agent-trace-fixed32-v1.json"]
                identity["tokenizer_files"] = tokenizer_files(
                    args.model_path, profile["tokenizer_files"]
                )
                identity["tokenizer_package"] = {
                    "host_transformers": "5.18.0",
                    "protocol_transformers": profile["tokenizer_implementation"][
                        "transformers"
                    ],
                    "token_ids": "not_executed",
                }
            if args.activation_log:
                identity["mod_activation"]["evidence"] = activation_from_log(
                    args.activation_log.read_text(encoding="utf-8", errors="replace")
                )
            plan = campaign(bundle, args.scope)
            preparation = None
            if args.preparation:
                preparation = json.loads(args.preparation.read_text(encoding="utf-8"))
            payload = campaign_report(plan, guide, preparation, identity, args.arm_root)
            payload["run_guide_sha256"] = guide["digest"]
            write(args.output, payload)
            print(args.output)
            return
        if args.action == "check-pair":
            if not args.config or not args.scope:
                p.error("check-pair requires --config and --scope")
            print(json.dumps(check_pair(load_pair(args.config), args.scope), indent=2))
            return
        if args.action == "report":
            if not args.baseline or not args.candidate or not args.output:
                p.error("report requires --baseline, --candidate and --output")
            print(
                json.dumps(
                    _report(args.baseline, args.candidate, args.output), indent=2
                )
            )
            return
        if args.action == "tokenize":
            if not all(
                (
                    args.protocol,
                    args.dataset,
                    args.inputs,
                    args.output,
                    args.base_url,
                    args.served_model,
                )
            ):
                p.error(
                    "tokenize requires protocol, dataset, inputs, "
                    "output, base-url and served-model"
                )
            bundle = _protocol(args, p)
            if args.model_path:
                profile = bundle["profiles"]["public-agent-trace-fixed32-v1.json"]
                files = tokenizer_files(args.model_path, profile["tokenizer_files"])
                if not files["match"]:
                    p.error(
                        "tokenizer files differ from the trace pin; "
                        "do not generate under this standard"
                    )
            summary, records = tokenize_arm(
                bundle,
                args.dataset,
                args.base_url,
                args.served_model,
                args.inputs,
                args.output,
            )
            if args.other_tokenize:
                text = args.other_tokenize.read_text(encoding="utf-8")
                other = [json.loads(line) for line in text.splitlines() if line.strip()]
                summary["arm_agreement"] = compare_tokenize(other, records)
                write(args.output / "agreement.json", summary["arm_agreement"])
            print(json.dumps(summary, indent=2))
            return
        if args.action not in ("run", "judge"):
            p.error(f"unknown action: {args.action}")
        if not all(
            (
                args.protocol,
                args.scope,
                args.dataset,
                args.arm,
                args.inputs,
                args.output,
            )
        ):
            p.error(
                "run and judge require protocol, scope, dataset, arm, inputs and output"
            )
        if not args.base_url or not args.served_model:
            p.error("run and judge require --base-url and --served-model")
        api_key = None
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env)
            if not api_key:
                p.error("API key environment variable is unset")
        summary = run_arm(
            _protocol(args, p),
            args.scope,
            args.dataset,
            args.arm,
            args.base_url,
            args.served_model,
            args.inputs,
            args.output,
            phase="judge" if args.action == "judge" else "solver",
            api_key=api_key,
        )
        print(json.dumps(summary, indent=2))
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
