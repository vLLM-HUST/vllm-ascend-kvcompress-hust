"""Freeze membership and prepare local inputs for the five-dataset fast profile."""

import copy
import hashlib
import json
from pathlib import Path

from scripts.benchmark.common.io import write
from scripts.benchmark.pujiang_standard.execute import load_rows
from scripts.benchmark.pujiang_standard.plan import dataset_plan
from scripts.benchmark.pujiang_standard.requests import restored_messages

PROFILE_ID = "five-datasets-fast-v1"
PROFILE_SHA256 = "c02e990cc61c2848825987cf56c20a9dc33ca5eb88dda20389511e4c874a2e91"
DATASETS = ("mmlu", "hle", "frontier", "swe", "terminal")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    path = Path(__file__).with_name(PROFILE_ID + ".json")
    if sha(path) != PROFILE_SHA256:
        raise ValueError("custom profile checksum mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def plan(bundle):
    profile = manifest()
    if profile["parent_standard_sha256"] != bundle["digest"]:
        raise ValueError("custom profile parent standard differs")
    result = {
        "standard_id": PROFILE_ID,
        "standard_sha256": PROFILE_SHA256,
        "profile_id": PROFILE_ID,
        "scope": "custom",
        "parent_standard_id": profile["parent_standard_id"],
        "parent_standard_sha256": bundle["digest"],
        "solver_concurrency": profile["solver_concurrency"],
        "judge_concurrency": profile["judge_concurrency"],
        "target_wall_seconds": profile["target_wall_seconds"],
        "datasets": [],
    }
    for name in DATASETS:
        dataset = copy.deepcopy(dataset_plan(bundle, name))
        selected = profile["datasets"][name]
        wanted = set(selected["case_ids"])
        cases = [case for case in dataset["cases"] if case["case_id"] in wanted]
        if [case["case_id"] for case in cases] != selected["case_ids"]:
            raise ValueError("subset must retain parent membership and case order")
        dataset.update(
            cases=cases, tasks=selected["tasks"], requests_per_arm=len(cases)
        )
        dataset["generation"].update(
            max_tokens=profile["max_tokens"][name],
            concurrency=profile["solver_concurrency"],
            arrival="round_robin_mixed_five_dataset_closed_loop",
        )
        dataset["generation"].pop("timeout_seconds", None)
        if name in ("hle", "frontier"):
            dataset["generation"]["judge_max_tokens"] = profile["judge_max_tokens"]
        dataset["timeout_seconds"] = 900
        result["datasets"].append(dataset)
    return result


def empty_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError("use an empty output directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_rows(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_rows(path, cases):
    # Retain only selected rows: trace source inputs may contain large histories.
    wanted = {case["case_id"] for case in cases}
    selected = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["case_id"] in wanted:
                if row["case_id"] in selected:
                    raise ValueError("duplicate selected input case")
                selected[row["case_id"]] = row
    if set(selected) != wanted:
        raise ValueError("selected inputs are missing; prepare the parent inputs first")
    return [selected[case["case_id"]] for case in cases]


def prepare(bundle, inputs, output):
    prepared = plan(bundle)
    inputs = Path(inputs)
    output = empty_output(output)
    files = {}
    for dataset in prepared["datasets"]:
        name = dataset["id"]
        rows = select_rows(inputs / (name + ".jsonl"), dataset["cases"])
        for case, row in zip(dataset["cases"], rows, strict=True):
            restored_messages(name, case, row)
        target = output / (name + ".jsonl")
        write_rows(target, rows)
        files[target.name] = sha(target)
        if name in ("hle", "frontier"):
            target = output / (name + "-judge-material.jsonl")
            write_rows(target, select_rows(inputs / target.name, dataset["cases"]))
            files[target.name] = sha(target)
    write(output / "plan.json", prepared)
    files["plan.json"] = sha(output / "plan.json")
    receipt = {
        "profile_id": PROFILE_ID,
        "profile_sha256": PROFILE_SHA256,
        "files": files,
        "execution_status": "prepared_not_executed",
    }
    write(output / "manifest.json", receipt)
    return receipt


def load_prepared(bundle, folder):
    folder = Path(folder)
    receipt = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = plan(bundle)
    names = {
        "plan.json",
        *(name + ".jsonl" for name in DATASETS),
        "hle-judge-material.jsonl",
        "frontier-judge-material.jsonl",
    }
    if (
        receipt.get("profile_sha256") != PROFILE_SHA256
        or set(receipt.get("files", {})) != names
    ):
        raise ValueError("prepared inputs belong to a different profile")
    for name, digest in receipt["files"].items():
        path = folder / name
        if path.is_symlink() or sha(path) != digest:
            raise ValueError("prepared input checksum mismatch")
    if json.loads((folder / "plan.json").read_text()) != expected:
        raise ValueError("prepared plan differs from the fixed custom profile")
    rows = {name: load_rows(folder / (name + ".jsonl")) for name in DATASETS}
    return expected, rows
