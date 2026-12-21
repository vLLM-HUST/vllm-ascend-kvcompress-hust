"""Run each arm as one mixed workload, then grade both arms on the same B0."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.benchmark.common.io import write
from scripts.benchmark.common.metrics import percentile, solver_metrics
from scripts.benchmark.pujiang_standard.execute import (
    _http,
    _json_post,
    _one,
    _summary,
    compare_tokenize,
    token_ids_sha,
)
from scripts.benchmark.pujiang_standard.graders import grader_identity
from scripts.benchmark.pujiang_standard.inputs import build_judge_rows
from scripts.benchmark.pujiang_standard.requests import restored_messages

from .profile import PROFILE_ID, PROFILE_SHA256, write_rows


def admission(plan, rows, base_url, model, output, previous=None, sender=None):
    sender = sender or _json_post
    records = []
    for dataset in plan["datasets"]:
        name = dataset["id"]
        for case, row in zip(dataset["cases"], rows[name], strict=True):
            messages, tools = restored_messages(name, case, row)
            body = {"model": model, "messages": messages}
            if name != "mmlu":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if tools is not None:
                body["tools"] = tools
            ids = sender(base_url + "/tokenize", body).get("tokens")
            if not ids or not all(type(value) is int for value in ids):
                raise ValueError("tokenizer admission failed: " + case["case_id"])
            if (
                case.get("prompt_tokens") is not None
                and len(ids) != case["prompt_tokens"]
            ):
                raise ValueError(
                    "trace token count differs from parent: " + case["case_id"]
                )
            records.append(
                {
                    "case_id": case["case_id"],
                    "status": "ok",
                    "count": len(ids),
                    "token_ids_sha256": token_ids_sha(ids),
                }
            )
    write(output, records)
    if previous is not None and not compare_tokenize(previous, records)["match"]:
        raise ValueError("B0/B1 tokenizer IDs differ")
    return records


def mixed_phase(plan, rows, arm, phase, base_url, model, output, transport=None):
    output = Path(output)
    datasets = [
        d
        for d in plan["datasets"]
        if phase == "solver" or d["id"] in ("hle", "frontier")
    ]
    jobs_by_dataset = {}
    for dataset in datasets:
        by_id = {row["case_id"]: row for row in rows[dataset["id"]]}
        jobs_by_dataset[dataset["id"]] = [
            (dataset, case, by_id[case["case_id"]])
            for case in dataset["cases"]
            if case["case_id"] in by_id
        ]
    # Round-robin preserves each dataset's frozen order within the mixed queue.
    jobs = [
        items[index]
        for index in range(max(map(len, jobs_by_dataset.values())))
        for items in jobs_by_dataset.values()
        if index < len(items)
    ]
    records = {dataset["id"]: [] for dataset in datasets}

    def invoke(job):
        dataset, case, row = job
        body_capture = {}

        def capture(url, body, headers, timeout):
            body_capture.update(body)
            result = (transport or _http)(url, body, headers, timeout)
            if result.get("status") == "ok" and (
                not result.get("text", "").strip()
                or result.get("finish_reason") not in ("stop", "length")
                or not isinstance(result.get("output_tokens"), int)
                or not 0 < result["output_tokens"] <= body["max_tokens"]
                or result.get("first_token") is None
                or "[DONE]" not in (result.get("sse") or "")
            ):
                result.update(status="failed", error="incomplete generated response")
            return result

        record = _one(
            dataset["id"],
            dataset["generation"],
            model,
            base_url + "/v1/chat/completions",
            {"Content-Type": "application/json"},
            dataset["timeout_seconds"],
            case,
            row,
            phase,
            capture,
        )
        record.update(dataset=dataset["id"], actual_request_body=body_capture)
        write(output / "journal" / (record["case_id"] + ".json"), record)
        return record

    concurrency = plan[
        "solver_concurrency" if phase == "solver" else "judge_concurrency"
    ]
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for record in pool.map(invoke, jobs):
            records[record["dataset"]].append(record)
    results = {}
    for dataset in datasets:
        name = dataset["id"]
        folder = output / name
        child_plan = {
            key: plan[key]
            for key in (
                "standard_id",
                "standard_sha256",
                "parent_standard_id",
                "parent_standard_sha256",
                "profile_id",
                "scope",
            )
        }
        child_plan["dataset"] = dataset
        if phase == "judge":
            child_plan["grading"] = grader_identity(name)
        summary = _summary(child_plan, dataset, arm, phase, records[name])
        if phase == "solver":
            valid = [row for row in records[name] if row["status"] == "ok"]
            summary["metrics"]["ttft_p99"] = percentile(
                [row["first_token"] - row["submit"] for row in valid], 0.99
            )
            summary["metrics"]["tpot_p99"] = percentile(
                [
                    (row["completed"] - row["first_token"]) / (row["output_tokens"] - 1)
                    for row in valid
                    if row["output_tokens"] > 1
                ],
                0.99,
            )
        summary.update(
            profile_id=PROFILE_ID,
            profile_sha256=PROFILE_SHA256,
            standard_sha256=PROFILE_SHA256,
            workload="mixed",
            scope="custom",
            actual_mixed_concurrency=concurrency,
        )
        write(folder / "plan.json", child_plan)
        write_rows(folder / "requests.jsonl", records[name])
        write(folder / "summary.json", summary)
        results[name] = summary
    flat = [record for group in records.values() for record in group]
    totals = {
        "phase": phase,
        "arm": arm,
        "concurrency": concurrency,
        "requests": len(flat),
        "wall_seconds": time.monotonic() - started,
        "metrics": solver_metrics(flat) if phase == "solver" else None,
    }
    write(output / "phase.json", totals)
    return results, records, totals


def judge_inputs(plan, material, solver_records):
    result = {}
    skipped = {}
    for dataset in plan["datasets"]:
        name = dataset["id"]
        if name in ("hle", "frontier"):
            result[name], skipped[name] = build_judge_rows(
                name, dataset["cases"], material[name], solver_records[name]
            )
    return result, skipped
