"""Send one frozen arm and keep every planned request in the record."""

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.benchmark.common.io import write
from scripts.benchmark.common.metrics import solver_metrics

from .graders import grader_identity
from .plan import dataset_plan
from .requests import completion_body, judge_body, restored_messages
from .scoring import judge_status, score_mmlu


def load_rows(path):
    rows = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _event_content(line):
    if not line.startswith("data:"):
        return False
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return False
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return False
    for choice in event.get("choices") or []:
        content = (choice.get("delta") or {}).get("content")
        if isinstance(content, str) and content:
            return True
    return False


def parse_sse(payload):
    text = []
    finish = None
    tokens = None
    for line in payload.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        event = json.loads(data)
        usage = event.get("usage") or {}
        if usage.get("completion_tokens") is not None:
            tokens = usage["completion_tokens"]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                text.append(content)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return "".join(text), finish, tokens


def _http(url, body, headers, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    submit = time.monotonic()
    first = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            chunks = []
            for raw in response:
                line = raw.decode()
                if first is None and _event_content(line):
                    first = time.monotonic()
                chunks.append(line)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        return {
            "status": "failed",
            "error": str(error),
            "submit": submit,
            "completed": time.monotonic(),
            "first_token": None,
            "text": "",
            "finish_reason": None,
            "output_tokens": None,
        }
    completed = time.monotonic()
    sse = "".join(chunks)
    text, finish, tokens = parse_sse(sse)
    return {
        "status": "ok",
        "error": None,
        "submit": submit,
        "completed": completed,
        "first_token": first,
        "text": text,
        "finish_reason": finish,
        "output_tokens": tokens,
        "sse": sse,
    }


def _ordered_rows(cases, rows, allow_subset=False):
    seen = set()
    for row in rows:
        case_id = row.get("case_id")
        if case_id in seen:
            raise ValueError(f"duplicate input case_id: {case_id}")
        seen.add(case_id)
    expected = [case["case_id"] for case in cases]
    if allow_subset:
        expected = [case_id for case_id in expected if case_id in seen]
    if [row.get("case_id") for row in rows] != expected:
        raise ValueError("input case order differs from the frozen profile")
    return rows


def _one(
    dataset_id, generation, model, url, headers, timeout, case, row, phase, transport
):
    if phase == "judge":
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{case['case_id']}: judge messages are required")
        if row.get("grading") != grader_identity(dataset_id):
            raise ValueError("judge inputs lack the current frozen grader identity")
        body = judge_body(dataset_id, generation, model, messages)
        tools_executed = False
    else:
        messages, tools = restored_messages(dataset_id, case, row)
        salt = f"{dataset_id}:{case['case_id']}:{time.time_ns()}"
        body = completion_body(
            dataset_id, generation, model, messages, tools=tools, cache_salt=salt
        )
        tools_executed = False
    try:
        result = transport(url, body, headers, timeout)
    except Exception as error:  # transport failures stay on this request
        result = {
            "status": "failed",
            "error": str(error),
            "submit": None,
            "completed": None,
            "first_token": None,
            "text": "",
            "finish_reason": None,
            "output_tokens": None,
        }
    record = {
        "case_id": case["case_id"],
        "phase": phase,
        "status": result["status"],
        "error": result.get("error"),
        "submit": result.get("submit"),
        "first_token": result.get("first_token"),
        "completed": result.get("completed"),
        "text": result.get("text") or "",
        "finish_reason": result.get("finish_reason"),
        "output_tokens": result.get("output_tokens"),
        "tools_executed": tools_executed,
        "request_max_tokens": body["max_tokens"],
        "tool_choice": body.get("tool_choice"),
        "sse": result.get("sse"),
    }
    if phase == "solver" and row.get("answer") is not None:
        record["answer"] = row["answer"]
    if phase == "judge":
        record["grading"] = row["grading"]
        record["solver_record_sha256"] = row.get("solver_record_sha256")
    for key in ("category", "track", "modality"):
        if key in case:
            record[key] = case[key]
    return record


def _summary(plan, dataset, arm, phase, records):
    executed = len(records)
    succeeded = sum(record["status"] == "ok" for record in records)
    payload = {
        "standard_id": plan.get("standard_id"),
        "dataset": dataset["id"],
        "mode": dataset["mode"],
        "arm": arm,
        "phase": phase,
        "planned": dataset["requests_per_arm"],
        "executed": executed,
        "succeeded": succeeded,
        "failed": executed - succeeded,
        "unfinished": dataset["requests_per_arm"] - executed,
        "generation": dataset["generation"],
        "length_stops": sum(
            record.get("finish_reason") == "length" for record in records
        ),
        "metrics": solver_metrics(records) if phase == "solver" else None,
        "activation": "not_observed_by_client",
        "tools_executed": 0,
    }
    if dataset["id"] == "mmlu" and phase == "solver":
        payload["quality_status"] = "rule_scored"
        payload["quality"] = score_mmlu(dataset["cases"], records)
    elif dataset["mode"] == "inference_only":
        payload["quality_status"] = "not_measured"
        payload["quality"] = None
    elif phase == "judge":
        groups = {}
        for case in dataset["cases"]:
            key = case.get("track") or ""
            if case.get("modality"):
                key = f"{key}:{case['modality']}"
            groups.setdefault(
                key,
                {
                    "planned": 0,
                    "correct": 0,
                    "incorrect": 0,
                    "unresolved": 0,
                    "missing": 0,
                },
            )
            groups[key]["planned"] += 1
            groups[key]["missing"] += 1
        unresolved = correct = incorrect = 0
        seen = {record["case_id"]: record for record in records}
        for case in dataset["cases"]:
            key = case.get("track") or ""
            if case.get("modality"):
                key = f"{key}:{case['modality']}"
            record = seen.get(case["case_id"])
            if record is None:
                unresolved += 1
                groups[key]["unresolved"] += 1
                continue
            groups[key]["missing"] -= 1
            status, grade = judge_status(
                dataset["id"],
                case["track"],
                record.get("text") if record.get("status") == "ok" else None,
                record.get("finish_reason"),
            )
            record["judge_status"] = status
            record["grade"] = grade
            if status == "correct":
                correct += 1
                groups[key]["correct"] += 1
            elif status == "incorrect":
                incorrect += 1
                groups[key]["incorrect"] += 1
            else:
                unresolved += 1
                groups[key]["unresolved"] += 1
        payload["quality_status"] = "reference_grader_scored"
        payload["grading"] = grader_identity(dataset["id"])
        payload["quality"] = {
            "denominator": dataset["requests_per_arm"],
            "correct": correct,
            "incorrect": incorrect,
            "unresolved": unresolved,
            "by_stratum": groups,
        }
    else:
        payload["quality_status"] = "awaiting_judge"
        payload["quality"] = None
    return payload


def run_arm(
    bundle,
    scope,
    dataset_id,
    arm,
    base_url,
    served_model,
    inputs_path,
    output,
    phase="solver",
    transport=None,
    api_key=None,
):
    if arm not in ("b0", "b1"):
        raise ValueError("arm must be b0 or b1")
    if phase not in ("solver", "judge"):
        raise ValueError("phase must be solver or judge")
    if dataset_id not in {"mmlu", "hle", "frontier", "swe", "terminal"}:
        raise ValueError(f"unknown dataset: {dataset_id}")
    from .protocol import SCOPES

    if dataset_id not in SCOPES[scope]:
        raise ValueError(f"{dataset_id} is outside the {scope} scope")
    if phase == "judge" and dataset_id not in ("hle", "frontier"):
        raise ValueError("only HLE and Frontier have a judge phase")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    dataset = dataset_plan(bundle, dataset_id)
    rows = _ordered_rows(
        dataset["cases"], load_rows(inputs_path), allow_subset=phase == "judge"
    )
    selected_ids = {row["case_id"] for row in rows}
    cases = [case for case in dataset["cases"] if case["case_id"] in selected_ids]
    for case, row in zip(cases, rows, strict=True):
        if phase == "judge":
            if not isinstance(row.get("messages"), list) or not row["messages"]:
                raise ValueError(f"{case['case_id']}: judge messages are required")
            if row.get("grading") != grader_identity(dataset_id):
                raise ValueError("unbound/incompatible judge inputs; use prepare-judge")
        else:
            restored_messages(dataset_id, case, row)
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    sender = transport or _http
    workers = dataset["generation"]["concurrency"]

    def invoke(item):
        case, row = item
        return _one(
            dataset_id,
            dataset["generation"],
            served_model,
            url,
            headers,
            dataset["timeout_seconds"],
            case,
            row,
            phase,
            sender,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(invoke, zip(cases, rows, strict=True)))
    plan = {
        "standard_id": bundle["standard"]["standard_id"],
        "standard_sha256": bundle["digest"],
        "scope": scope,
        "dataset": dataset,
    }
    if phase == "judge":
        plan["grading"] = grader_identity(dataset_id)
    write(output / "plan.json", plan)
    summary = _summary(plan, dataset, arm, phase, records)
    with (output / "requests.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary["standard_id"] = plan["standard_id"]
    summary["standard_sha256"] = plan["standard_sha256"]
    summary["scope"] = scope
    write(output / "summary.json", summary)
    return summary


def token_ids_sha(ids):
    payload = json.dumps(ids, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def tokenize_arm(
    bundle, dataset_id, base_url, served_model, inputs_path, output, transport=None
):
    """Record /tokenize hashes. This does not generate or score."""
    from .plan import dataset_plan
    from .requests import restored_messages

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    dataset = dataset_plan(bundle, dataset_id)
    rows = _ordered_rows(dataset["cases"], load_rows(inputs_path))
    url = base_url.rstrip("/") + "/tokenize"
    sender = transport or _json_post
    records = []
    for case, row in zip(dataset["cases"], rows, strict=True):
        messages, tools = restored_messages(dataset_id, case, row)
        body = {"model": served_model, "messages": messages}
        if dataset_id in ("hle", "frontier", "swe", "terminal"):
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if tools is not None:
            body["tools"] = tools
        try:
            payload = sender(url, body)
            ids = payload.get("tokens")
            integers = isinstance(ids, list) and all(
                isinstance(item, int) for item in ids
            )
            if not integers:
                raise ValueError("tokenize response did not return integer token ids")
            record = {
                "case_id": case["case_id"],
                "status": "ok",
                "count": len(ids),
                "token_ids_sha256": token_ids_sha(ids),
                "expected_prompt_tokens": case.get("prompt_tokens"),
            }
            if case.get("prompt_tokens") is not None:
                record["count_match"] = len(ids) == case["prompt_tokens"]
        except (ValueError, urllib.error.URLError, TimeoutError, OSError) as error:
            record = {
                "case_id": case["case_id"],
                "status": "failed",
                "error": str(error),
            }
        records.append(record)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tokenize.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "dataset": dataset_id,
        "planned": len(dataset["cases"]),
        "ok": sum(record.get("status") == "ok" for record in records),
        "count_mismatches": sum(
            record.get("count_match") is False for record in records
        ),
        "generation": "not_executed",
        "arm_agreement": None,
    }
    write(output / "summary.json", summary)
    return summary, records


def _json_post(url, body):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode())


def compare_tokenize(left_records, right_records):
    if [row.get("case_id") for row in left_records] != [
        row.get("case_id") for row in right_records
    ]:
        raise ValueError("tokenize case order differs")
    mismatches = []
    for left, right in zip(left_records, right_records, strict=True):
        if (
            left.get("status") != "ok"
            or right.get("status") != "ok"
            or not left.get("token_ids_sha256")
            or left.get("count_match") is False
            or right.get("count_match") is False
            or left.get("token_ids_sha256") != right.get("token_ids_sha256")
        ):
            mismatches.append(left.get("case_id"))
    return {"match": bool(left_records) and not mismatches, "mismatches": mismatches}
