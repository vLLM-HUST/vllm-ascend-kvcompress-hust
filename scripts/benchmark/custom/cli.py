"""Prepare and run the fixed, mixed five-dataset diagnostic profile."""

import argparse
import json
import subprocess
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.benchmark.common.io import write
from scripts.benchmark.pujiang_standard.execute import load_rows
from scripts.benchmark.pujiang_standard.identity import (
    activation_from_log,
    plugin_facts,
    tokenizer_files,
    worktree_identity,
    write_local_pair,
)
from scripts.benchmark.pujiang_standard.pair import check_pair, load_pair
from scripts.benchmark.pujiang_standard.protocol import load_protocol, profile_for
from scripts.benchmark.pujiang_standard.report import pair_delta

from . import execute as client
from .execute import admission, judge_inputs, mixed_phase
from .profile import (
    DATASETS,
    PROFILE_ID,
    empty_output,
    load_prepared,
    plan,
    prepare,
    sha,
)
from .service import ROOT, Service


def render_report(report, receipt):
    lines = [
        "# Five-dataset fast diagnostic",
        "",
        f"Profile: `{PROFILE_ID}`. "
        "Mixed workload; diagnostic subset, not standard benchmark scores.",
        "",
        "| Dataset | B0 success/planned | B1 success/planned | "
        "B0/B1 correct | Throughput change |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in DATASETS:
        entry = report["datasets"][name]
        quality = [
            entry.get("judge", {}).get(arm, entry[arm]).get("quality")
            for arm in ("b0", "b1")
        ]
        correct = "/".join(str(q["correct"]) if q else "not measured" for q in quality)
        delta = entry["delta"]["throughput_change"]
        change = "undefined" if delta is None else f"{delta * 100:+.2f}%"
        lines.append(
            f"| {name} | {entry['b0']['succeeded']}/{entry['b0']['planned']} "
            f"| {entry['b1']['succeeded']}/{entry['b1']['planned']} "
            f"| {correct} | {change} |"
        )
    lines += [
        "",
        f"Whole round: {receipt['wall_seconds'] / 60:.2f} minutes, "
        f"including {len(receipt['launches'])} service launches and cleanup.",
        "Per-dataset latency/throughput belongs to this mixed load. "
        "See report.json for counts, truncation, unresolved grades, "
        "and raw phase metrics.",
        "Continuous C8 and official full-profile acceptance are not included.",
    ]
    return "\n".join(lines) + "\n"


def sampler(output, stopped, service):
    with (output / "devices.jsonl").open("x") as stream:
        while not stopped.is_set():
            try:
                sample = subprocess.run(
                    ["npu-smi", "info"], capture_output=True, text=True, timeout=15
                )
                value = {
                    "unix": time.time(),
                    "monotonic": time.monotonic(),
                    "arm": service.arm,
                    "output": sample.stdout,
                    "error": sample.stderr,
                    "returncode": sample.returncode,
                }
            except (OSError, subprocess.TimeoutExpired) as error:
                value = {"unix": time.time(), "error": str(error)}
            stream.write(json.dumps(value) + "\n")
            stream.flush()
            stopped.wait(5)


def run(bundle, inputs, config_path, output):
    started = time.monotonic()
    experiment, rows = load_prepared(bundle, inputs)
    config = load_pair(config_path)
    checked = check_pair(
        config, None, required_concurrency=experiment["solver_concurrency"]
    )
    for key in ("model_path", "host_prefix"):
        path = Path(config[key]).expanduser()
        config[key] = str((config["_config_dir"] / path).resolve())
    if not Path(config["model_path"]).is_dir():
        raise ValueError("model_path must be a prepared local model")
    tokenizers = tokenizer_files(
        config["model_path"], profile_for(bundle, "swe")["tokenizer_files"]
    )
    if not tokenizers["match"]:
        raise ValueError("model/tokenizer differs from the parent trace profile")
    facts = plugin_facts(checked["plugin_config"])
    if facts["method"] == "aoh":
        settings = json.loads(Path(checked["plugin_config"]).read_text())[
            "method_config"
        ]
        table = (ROOT / settings["table_dir"]).resolve()
        metadata = json.loads((table / "metadata.json").read_text())
        files = ("head_classification.npy", "eff_rank.npy", "eff_rank_kv.npy")
        digests = {name: sha(table / name) for name in files}
        if digests != metadata.get("sha256"):
            raise ValueError("AoH classification checksums do not match")
        facts.update(
            table_dir=str(table),
            table_sha256=digests,
            metadata_sha256=sha(table / "metadata.json"),
            method_config=settings,
        )
    elif not facts["stats_exists"]:
        raise ValueError("prepare calibration statistics before the timed pair")
    output = empty_output(output)
    identity = {
        "mod": worktree_identity(ROOT),
        "plugin": facts,
        "host_lock": json.loads((ROOT / "requirements/ascend-host.json").read_text()),
        "pair": {k: v for k, v in config.items() if k != "_config_dir"},
        "tokenizer_files": tokenizers,
        "inputs_manifest_sha256": sha(Path(inputs) / "manifest.json"),
    }
    write(output / "plan.json", experiment)
    write(output / "identity.json", identity)
    source_files = sorted(
        {
            *ROOT.glob("src/**/*.py"),
            *ROOT.glob("scripts/benchmark/**/*.py"),
            *ROOT.glob("scripts/env/*.py"),
            *ROOT.glob("scripts/env/*.sh"),
            ROOT / "scripts/set_env.sh",
            ROOT / "scripts/run_custom_benchmark.sh",
            ROOT / "scripts/benchmark/custom/five-datasets-fast-v1.json",
        }
    )
    write(
        output / "source-sha256.json",
        {str(path.relative_to(ROOT)): sha(path) for path in source_files},
    )
    with zipfile.ZipFile(
        output / "execution-source.zip", "x", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in source_files:
            archive.write(path, str(path.relative_to(ROOT)))
    service = Service(config, checked, output)
    stopped = threading.Event()
    observer = threading.Thread(
        target=sampler, args=(output, stopped, service), daemon=True
    )
    observer.start()

    def stage(label):
        with (output / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "stage": label,
                        "unix": time.time(),
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
                + "\n"
            )
        print(label, flush=True)

    solvers, solver_rows, phases, judges = {}, {}, {}, {}
    success = False
    report = None
    try:
        reference = None
        for arm in ("b0", "b1"):
            stage(arm + " startup")
            service.start(arm, arm)
            stage(arm + " tokenize")
            current = admission(
                experiment,
                rows,
                checked["base_url"],
                checked["served_model"],
                output / (arm + "-tokenize.json"),
                reference,
            )
            if reference is None:
                reference = current
            stage(arm + " mixed solver")
            solvers[arm], solver_rows[arm], phases[arm] = mixed_phase(
                experiment,
                rows,
                arm,
                "solver",
                checked["base_url"],
                checked["served_model"],
                output / arm,
            )
            service.stop()
        material = {
            name: load_rows(Path(inputs) / (name + "-judge-material.jsonl"))
            for name in ("hle", "frontier")
        }
        stage("judge startup")
        service.start("b0", "judge")
        stage("paired judge")
        slots = threading.BoundedSemaphore(experiment["judge_concurrency"])

        def grade_transport(*args):
            with slots:
                return client._http(*args)

        pending = {}
        for arm in ("b0", "b1"):
            ready, skipped = judge_inputs(experiment, material, solver_rows[arm])
            write(output / (arm + "-judge-skipped.json"), skipped)
            pending[arm] = ready
        # Both sets share one judge and one global request limit, so short grades
        # can fill idle lanes while the longer Research responses are generated.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                arm: pool.submit(
                    mixed_phase,
                    experiment,
                    ready,
                    arm,
                    "judge",
                    checked["base_url"],
                    checked["served_model"],
                    output / (arm + "-judge"),
                    grade_transport,
                )
                for arm, ready in pending.items()
            }
            for arm, future in futures.items():
                judges[arm], _, _ = future.result()
        service.stop()
        report = {
            "profile_id": PROFILE_ID,
            "scope": "custom",
            "workload": "mixed",
            "datasets": {},
            "solver_phases": phases,
        }
        for name in DATASETS:
            report["datasets"][name] = {
                "b0": solvers["b0"][name],
                "b1": solvers["b1"][name],
                "delta": pair_delta(solvers["b0"][name], solvers["b1"][name]),
            }
            if name in ("hle", "frontier"):
                report["datasets"][name]["judge"] = {
                    arm: judges[arm][name] for arm in ("b0", "b1")
                }
        report["activation"] = activation_from_log(
            (output / "b1-server.log").read_text()
        )
        success = True
        return report
    except BaseException:
        (output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        try:
            service.stop()
        finally:
            stopped.set()
            observer.join(timeout=20)
            wall = time.monotonic() - started
            stage("completed" if success else "incomplete")
            all_succeeded = success and all(
                summary["failed"] == 0 and summary["unfinished"] == 0
                for phase in (solvers, judges)
                for arm in phase.values()
                for summary in arm.values()
            )
            receipt = {
                "completed": success,
                "wall_seconds": wall,
                "target_wall_seconds": experiment["target_wall_seconds"],
                "within_target": all_succeeded
                and service.process is None
                and wall <= experiment["target_wall_seconds"],
                "launches": service.receipt(),
                "owned_processes_released": service.process is None,
                "scope": "custom",
                "continuous_c8": "not_included",
                "all_requests_succeeded": all_succeeded,
            }
            write(output / "receipt.json", receipt)
            if report is not None:
                report["receipt"] = receipt
                write(output / "report.json", report)
                if success:
                    (output / "report.md").write_text(render_report(report, receipt))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "configure", "run"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--stats-path", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "configure":
            if not args.model_path or not args.stats_path:
                parser.error("configure requires --model-path and --stats-path")
            example = ROOT / "examples/benchmark/custom-fast-pair.json"
            target = write_local_pair(
                example, args.model_path, args.stats_path, args.output
            )
            value = json.loads(target.read_text())
            value["host_prefix"] = str(
                (example.parent / value["host_prefix"]).resolve()
            )
            target.write_text(json.dumps(value, indent=2) + "\n")
            print(target)
            return
        if not args.protocol:
            parser.error("this action requires --protocol")
        bundle = load_protocol(args.protocol)
        if args.action == "plan":
            write(args.output, plan(bundle))
        elif args.action == "prepare":
            if not args.inputs:
                parser.error("prepare requires --inputs with parent prepared inputs")
            prepare(bundle, args.inputs, args.output)
        else:
            if not args.inputs or not args.config:
                parser.error("run requires --inputs and --config")
            run(bundle, args.inputs, args.config, args.output)
        print(args.output)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
