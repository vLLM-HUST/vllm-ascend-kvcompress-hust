"""Prepare original-protocol judge calls or rescore retained judge text offline."""

import hashlib
import json
from pathlib import Path

from scripts.benchmark.common.io import write

from .execute import _ordered_rows, _summary, load_rows
from .graders import grader_identity
from .inputs import build_judge_rows
from .plan import dataset_plan
from .requests import canonical_sha
from .scoring import judge_status


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source(bundle, dataset_id, folder):
    dataset = dataset_plan(bundle, dataset_id)
    if dataset_id not in ("hle", "frontier"):
        raise ValueError("only HLE and Frontier have judge stages")
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if (
        plan.get("standard_sha256") != bundle["digest"]
        or plan.get("dataset") != dataset
    ):
        raise ValueError("source run does not match the frozen dataset plan")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary.get("dataset") != dataset_id or summary.get("arm") not in ("b0", "b1"):
        raise ValueError("source dataset/arm identity is invalid")
    return folder, dataset, plan, summary


def _destination(output, source):
    output = Path(output)
    if output.resolve() == source.resolve() or (
        output.exists() and any(output.iterdir())
    ):
        raise ValueError("use a new output directory; preserve original records")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _solver_records(path):
    # SSE evidence can be many GiB. Hash each complete record, retaining only
    # fields needed to prepare a judge call, without holding all SSE in RAM.
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(
                {
                    "case_id": record["case_id"],
                    "status": record["status"],
                    "text": record.get("text") or "",
                    "retained_record_sha256": canonical_sha(record),
                }
            )
    return rows


def prepare_judge(bundle, dataset_id, solver_output, material_path, output):
    source, dataset, plan, summary = _source(bundle, dataset_id, solver_output)
    if summary.get("phase") != "solver":
        raise ValueError("prepare-judge requires retained solver output")
    records = _ordered_rows(
        dataset["cases"], _solver_records(source / "requests.jsonl"), allow_subset=True
    )
    rows, skipped = build_judge_rows(
        dataset_id, dataset["cases"], load_rows(material_path), records
    )
    output = _destination(output, source)
    receipt = {
        "standard_id": plan["standard_id"],
        "standard_sha256": bundle["digest"],
        "dataset": dataset_id,
        "arm": summary["arm"],
        "grading": grader_identity(dataset_id),
        "planned": dataset["requests_per_arm"],
        "ready_judge_requests": len(rows),
        "skipped_solver_cases": len(skipped),
        "solver_requests_sha256": _sha(source / "requests.jsonl"),
        "solver_plan_sha256": _sha(source / "plan.json"),
        "material_sha256": _sha(material_path),
        "execution_status": "prepared_not_executed",
        "model_requests": 0,
        "quality": None,
    }
    _write_rows(output / "inputs.jsonl", rows)
    write(output / "skipped.json", skipped)
    write(output / "receipt.json", receipt)
    return receipt


def rescore_judge(bundle, dataset_id, judge_output, output):
    source, dataset, plan, source_summary = _source(bundle, dataset_id, judge_output)
    if source_summary.get("phase") != "judge":
        raise ValueError("rescore requires retained judge output")
    records = _ordered_rows(
        dataset["cases"], load_rows(source / "requests.jsonl"), allow_subset=True
    )
    expected = grader_identity(dataset_id)
    bound = plan.get("grading") == expected and all(
        row.get("grading") == expected for row in records
    )
    if bound:
        summary = _summary(plan, dataset, source_summary["arm"], "judge", records)
    else:
        by_id = {row["case_id"]: row for row in records}
        parseable = 0
        for case in dataset["cases"]:
            row = by_id.get(case["case_id"], {})
            status, _ = judge_status(
                dataset_id, case["track"], row.get("text"), row.get("finish_reason")
            )
            parseable += status != "unresolved"
        summary = {
            "dataset": dataset_id,
            "arm": source_summary["arm"],
            "phase": "judge",
            "planned": dataset["requests_per_arm"],
            "retained_judge_records": len(records),
            "quality_status": "rejudge_required",
            "quality": None,
            "reason": "Grader identity does not match the selected protocol.",
            "parseable_under_reference_rules": parseable,
            "pending_original_protocol_judgments": dataset["requests_per_arm"],
        }
    summary.update(
        grading=expected,
        source_judge_requests_sha256=_sha(source / "requests.jsonl"),
        source_judge_plan_sha256=_sha(source / "plan.json"),
        model_requests=0,
        original_records_preserved=True,
    )
    output = _destination(output, source)
    write(output / "summary.json", summary)
    if bound:
        write(output / "plan.json", plan)
        _write_rows(output / "requests.jsonl", records)
    return summary
