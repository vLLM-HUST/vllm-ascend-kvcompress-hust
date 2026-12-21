"""Bind restored source rows to the frozen case list. No resampling."""

import copy
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .graders import HLE_SYSTEM_PROMPT, grader_identity, judge_prompt
from .requests import canonical_sha

INITIAL_PROMPT_SHA256 = (
    "d7337806b4d84eef7a86bcb20bf3d64b65e72736c1603e16d08cadebac436f0a"
)
SWE_TOOLS_SHA256 = "95c0546bbc92c4a6a9e6780ae825d78e05e2c436211603790502303b7f74fcf8"
_SWE_MESSAGE_KEYS = {
    "role",
    "content",
    "name",
    "tool_calls",
    "tool_call_id",
    "function_call",
    "reasoning_content",
}


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_file(path, expected):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing source file: {path}")
    digest = _sha_file(path)
    if digest != expected:
        raise ValueError(f"source SHA256 mismatch for {path}: {digest}")
    return path


def _jsonl(path):
    # Split only on LF. splitlines() also breaks on U+2028 inside a JSON string.
    rows = []
    text = Path(path).read_text(encoding="utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    for line in text.split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _swe_tools():
    path = Path(__file__).with_name("swe-agent-v110-tools.json")
    digest = _sha_file(path)
    if digest != SWE_TOOLS_SHA256:
        raise ValueError("SWE official tool schema manifest changed")
    return json.loads(path.read_text(encoding="utf-8"))


def extract_published(dataset, path, tools_manifest=None):
    """Keep published wire messages. SWE-agent metadata stays off the body."""
    path = Path(path)
    if dataset == "swe":
        data = json.loads(path.read_bytes())
        tools = None
        if data.get("replay_config"):
            if tools_manifest is None:
                tools_manifest = _swe_tools()
            config = data["replay_config"]
            config = json.loads(config) if isinstance(config, str) else config
            tool_config = config["agent"]["tools"]
            command_docs = hashlib.sha256(
                tool_config["command_docs"].encode()
            ).hexdigest()
            if (
                data["info"]["swe_agent_version"] != tools_manifest["agent_version"]
                or command_docs != tools_manifest["command_docs_sha256"]
                or [item["path"] for item in tool_config["bundles"]]
                != tools_manifest["tool_bundle_paths"]
                or not tool_config["enable_bash_tool"]
                or tool_config["parse_function"]["type"] != "function_calling"
                or config["agent"]["model"]["convert_system_to_user"]
            ):
                raise ValueError(
                    "SWE trajectory tool/version configuration differs from the pin"
                )
            tools = tools_manifest["tools"]
        result = []
        for index, step in enumerate(data["trajectory"]):
            query = step.get("query")
            if not isinstance(query, list) or not query:
                result.append(
                    {"source_index": index, "invalid_reason": "missing_published_query"}
                )
                continue
            if any(
                not isinstance(message, dict)
                or "role" not in message
                or "content" not in message
                for message in query
            ):
                result.append(
                    {
                        "source_index": index,
                        "invalid_reason": "incomplete_published_message",
                    }
                )
                continue
            body = {
                "messages": [
                    {
                        key: copy.deepcopy(value)
                        for key, value in message.items()
                        if key in _SWE_MESSAGE_KEYS
                    }
                    for message in query
                ]
            }
            for source, message in zip(query, body["messages"], strict=True):
                if source["role"] == "tool" and source.get("tool_call_ids"):
                    message["tool_call_id"] = source["tool_call_ids"][0]
            if tools is not None:
                body["tools"] = copy.deepcopy(tools)
            result.append({"source_index": index, "body": body})
        return result
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    kept = ("messages", "tools", "tool_choice", "parallel_tool_calls")
    return [
        {
            "source_index": index,
            "body": {
                key: copy.deepcopy(row["payload"][key])
                for key in kept
                if key in row["payload"]
            },
        }
        for index, row in enumerate(rows)
    ]


def _restore_source(source, cache_root):
    """Use a cached public file, or download it and check size and SHA256."""
    target = Path(cache_root) / source["cache_key"]
    if target.is_file():
        if (
            target.stat().st_size != source["size"]
            or _sha_file(target) != source["sha256"]
        ):
            raise ValueError("cached public trajectory changed: " + source["cache_key"])
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    urls = [source["url"], *source.get("alternate_urls", [])]
    failures = []
    for url in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with (
                urllib.request.urlopen(request, timeout=180) as response,
                partial.open("wb") as stream,
            ):
                size = 0
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > source["size"]:
                        raise ValueError("published trajectory exceeds frozen size")
                    stream.write(block)
            if size != source["size"] or _sha_file(partial) != source["sha256"]:
                raise ValueError("published trajectory differs from frozen SHA256")
            partial.replace(target)
            return target
        except (OSError, ValueError) as error:
            failures.append(type(error).__name__ + ": " + str(error))
            partial.unlink(missing_ok=True)
    raise RuntimeError(
        "cannot restore published trajectory "
        + source["cache_key"]
        + ": "
        + "; ".join(failures)
    )


def bind_traces(dataset_id, cases, profile, cache_root):
    """Restore frozen trace bodies. A short list is not written."""
    sources = profile["datasets"][dataset_id]["sources"]
    needed = {case["source_key"] for case in cases}
    selected = [source for source in sources if source["cache_key"] in needed]
    if {source["cache_key"] for source in selected} != needed:
        missing_keys = sorted(needed - {source["cache_key"] for source in selected})
        raise ValueError(
            "frozen trace source is not in the profile: " + missing_keys[0]
        )
    local = {}
    missing = []

    def _one(source):
        try:
            return source["cache_key"], _restore_source(source, cache_root), None
        except (OSError, RuntimeError, ValueError) as error:
            return source["cache_key"], None, type(error).__name__ + ": " + str(error)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, path, error in pool.map(_one, selected):
            if error:
                missing.append({"source_key": key, "error": error})
            else:
                local[key] = path
    if missing:
        return None, missing
    tools = _swe_tools() if dataset_id == "swe" else None
    extracted = {}
    rows = []
    for case in cases:
        key = case["source_key"]
        if key not in extracted:
            extracted[key] = extract_published(dataset_id, local[key], tools)
        item = extracted[key][case["extracted_index"]]
        if item.get("invalid_reason"):
            raise ValueError(
                f"{case['case_id']}: published request is {item['invalid_reason']}"
            )
        if item["source_index"] != case["source_index"]:
            raise ValueError(f"{case['case_id']}: published request index changed")
        if canonical_sha(item["body"]) != case["source_body_sha256"]:
            raise ValueError(f"{case['case_id']}: source body SHA256 does not match")
        rows.append(
            {
                "case_id": case["case_id"],
                "body": item["body"],
                "source_body_sha256": case["source_body_sha256"],
            }
        )
    return rows, []


def _write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_mmlu_example(row, answered):
    options = [option for option in row["options"] if option != "N/A"]
    index = row["answer_index"]
    if not 0 <= index < len(options) <= 10 or options[index] != row["options"][index]:
        raise ValueError("option filtering would change the frozen answer index")
    if row["answer"] != chr(65 + index):
        raise ValueError("answer letter does not match answer_index")
    text = "Question:\n" + row["question"] + "\nOptions:\n"
    text += "".join(f"{chr(65 + i)}. {option}\n" for i, option in enumerate(options))
    if answered:
        cot = row["cot_content"].replace(
            "A: Let's think step by step.", "Answer: Let's think step by step."
        )
        text += cot + "\n\n"
    else:
        text += "Answer: Let's think step by step."
    return text


def mmlu_prompt(instruction, validation, row):
    examples = [item for item in validation if item["category"] == row["category"]]
    if len(examples) != 5:
        raise ValueError("MMLU validation must contain five examples for the subject")
    prefix = instruction.replace("{$}", row["category"]) + "\n"
    prefix += "".join(format_mmlu_example(item, True) for item in examples)
    return prefix + format_mmlu_example(row, False)


def bind_mmlu(cases, test_rows, validation, instruction):
    by_id = {}
    for row in test_rows:
        question_id = row["question_id"]
        if question_id in by_id:
            raise ValueError("duplicate MMLU question_id")
        by_id[question_id] = row
    bound = []
    for case in cases:
        if not case["case_id"].startswith("mmlu-pro-"):
            raise ValueError(f"unexpected MMLU case id: {case['case_id']}")
        question_id = int(case["case_id"].removeprefix("mmlu-pro-"))
        row = by_id.get(question_id)
        if row is None:
            raise ValueError(
                f"frozen MMLU case is missing from the source: {case['case_id']}"
            )
        if canonical_sha(row) != case["source_row_sha256"]:
            raise ValueError(f"{case['case_id']}: source row SHA256 does not match")
        prompt = mmlu_prompt(instruction, validation, row)
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest != case["prompt_sha256"]:
            raise ValueError(f"{case['case_id']}: prompt SHA256 does not match")
        if row["category"] != case["category"]:
            raise ValueError(f"{case['case_id']}: category does not match")
        bound.append(
            {
                "case_id": case["case_id"],
                "prompt": prompt,
                "answer": row["answer"],
            }
        )
    return bound


def hle_task(track, index, row):
    return {
        "case_id": f"{track}-{row['id']}",
        "id": row["id"],
        "track": track,
        "row_index": index,
        "problem": row["question"],
        "answer": str(row["answer"]),
        "image": row.get("image") or "",
        "answer_type": row["answer_type"],
        "subject": row.get("category") or row.get("raw_subject") or "unknown",
    }


def _hle_messages(task):
    content = [{"type": "text", "text": task["problem"]}]
    if task["image"]:
        content.append({"type": "image_url", "image_url": {"url": task["image"]}})
    return [
        {"role": "system", "content": HLE_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def bind_indexed(cases, tasks, id_key="case_id"):
    by_id = {}
    for task in tasks:
        if task[id_key] in by_id:
            raise ValueError(f"duplicate source case: {task[id_key]}")
        by_id[task[id_key]] = task
    bound = []
    answers = []
    for case in cases:
        task = by_id.get(case["case_id"])
        if task is None:
            raise ValueError(
                f"frozen case is missing from the source: {case['case_id']}"
            )
        if canonical_sha(task) != case["task_sha256"]:
            raise ValueError(f"{case['case_id']}: task SHA256 does not match")
        if task.get("row_index") != case.get("source_row_index"):
            raise ValueError(f"{case['case_id']}: source row index does not match")
        if task.get("track") != case.get("track"):
            raise ValueError(f"{case['case_id']}: track does not match")
        bound.append(task)
        answers.append({"case_id": case["case_id"], "answer": task["answer"]})
    return bound, answers


def frontier_task(track, index, row):
    return dict(row, case_id=f"{track}-{index:04d}", track=track, row_index=index)


def bind_frontier(cases, rows_by_track):
    tasks = []
    raw_by_id = {}
    for track, rows in rows_by_track.items():
        for index, row in enumerate(rows):
            task = frontier_task(track, index, row)
            tasks.append(task)
            raw_by_id[task["case_id"]] = row
    bound, answers = bind_indexed(cases, tasks)
    for case, task in zip(cases, bound, strict=True):
        if canonical_sha(raw_by_id[case["case_id"]]) != case["source_row_sha256"]:
            raise ValueError(f"{case['case_id']}: source row SHA256 does not match")
        if task["track"] != case["track"]:
            raise ValueError(f"{case['case_id']}: frontier track does not match")
    return bound, answers


def solver_rows_from_tasks(dataset_id, tasks):
    rows = []
    for task in tasks:
        if dataset_id == "hle":
            messages = _hle_messages(task)
        elif dataset_id == "frontier":
            messages = [{"role": "user", "content": task["problem"]}]
        else:
            raise ValueError(f"{dataset_id} has no message binder")
        rows.append(
            {
                "case_id": task["case_id"],
                "task_sha256": canonical_sha(task),
                "messages": messages,
            }
        )
    return rows


def judge_material(tasks):
    return [
        {
            "case_id": task["case_id"],
            "question": task["problem"],
            "answer": task["answer"],
        }
        for task in tasks
    ]


def build_judge_rows(dataset_id, cases, material, solver_records):
    """Judge rows only where solver text exists. Skipped cases stay listed."""
    grading = grader_identity(dataset_id)
    by_material = {row["case_id"]: row for row in material}
    by_record = {row["case_id"]: row for row in solver_records}
    if len(by_material) != len(material) or len(by_record) != len(solver_records):
        raise ValueError("duplicate case ID in judge material or solver records")
    if set(by_record) - {case["case_id"] for case in cases}:
        raise ValueError("solver records contain unknown cases")
    rows = []
    skipped = []
    for case in cases:
        record = by_record.get(case["case_id"])
        text = "" if record is None else record.get("text") or ""
        if record is None or record.get("status") != "ok" or not str(text).strip():
            skipped.append(
                {
                    "case_id": case["case_id"],
                    "reason": "solver_missing"
                    if record is None
                    else "solver_failed_or_empty",
                }
            )
            continue
        source = by_material.get(case["case_id"])
        if source is None:
            raise ValueError(f"{case['case_id']}: missing local judge material")
        rows.append(
            {
                "case_id": case["case_id"],
                "grading": grading,
                "solver_record_sha256": (
                    record["retained_record_sha256"]
                    if "retained_record_sha256" in record
                    else canonical_sha(record)
                ),
                "messages": [
                    {
                        "role": "user",
                        "content": judge_prompt(
                            dataset_id,
                            case["track"],
                            source["question"],
                            text,
                            source["answer"],
                        ),
                    }
                ],
            }
        )
    return rows, skipped


def _read_parquet(path):
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise ValueError(
            "MMLU prepare needs pyarrow in the benchmark interpreter"
        ) from error
    return parquet.read_table(path).to_pylist()


def _pujiang_paths(root):
    root = Path(root)
    return {
        "mmlu_test": root / "mmlu-pro/assets/mmlu-pro/data/test-00000-of-00001.parquet",
        "mmlu_validation": root
        / "mmlu-pro/assets/mmlu-pro/data/validation-00000-of-00001.parquet",
        "mmlu_instruction": root
        / "mmlu-pro/reference/MMLU-Pro/cot_prompt_lib/initial_prompt.txt",
        "hle_gold": root / "hle-verified/assets/gold/test.jsonl",
        "hle_revision": root / "hle-verified/assets/revision/test.jsonl",
        "frontier_olympiad": root / "frontier-science/assets/olympiad/test.jsonl",
        "frontier_research": root / "frontier-science/assets/research/test.jsonl",
    }


def prepare_dataset(bundle, dataset_id, pujiang_root, output):
    """Write one frozen JSONL, or a missing-source record for traces."""
    from .plan import dataset_plan

    output = Path(output)
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    dataset = dataset_plan(bundle, dataset_id)
    paths = _pujiang_paths(pujiang_root)
    profile = bundle["profiles"][
        {
            "mmlu": "mmlu-fixed200.json",
            "hle": "hle-fixed200.json",
            "frontier": "frontier-full160.json",
            "swe": "public-agent-trace-fixed32-v1.json",
            "terminal": "public-agent-trace-fixed32-v1.json",
        }[dataset_id]
    ]
    if dataset_id in ("swe", "terminal"):
        cache = Path(pujiang_root) / "public-agent-traces"
        rows, missing = bind_traces(dataset_id, dataset["cases"], profile, cache)
        if missing:
            return {
                "dataset": dataset_id,
                "status": "missing_source",
                "requests": 0,
                "planned": dataset["requests_per_arm"],
                "reason": "published trace files could not be restored",
                "missing_count": len(missing),
                "missing": missing[:8],
            }
        _write_jsonl(output, rows)
        return {
            "dataset": dataset_id,
            "status": "prepared",
            "requests": len(rows),
            "planned": dataset["requests_per_arm"],
            "path": str(output),
            "sha256": _sha_file(output),
            "quality_measured": False,
            "tools_executed": False,
        }
    if dataset_id == "mmlu":
        hashes = profile["source_parquet_sha256"]
        test_path = _check_file(paths["mmlu_test"], hashes["test"])
        validation_path = _check_file(paths["mmlu_validation"], hashes["validation"])
        instruction_path = _check_file(paths["mmlu_instruction"], INITIAL_PROMPT_SHA256)
        rows = bind_mmlu(
            dataset["cases"],
            _read_parquet(test_path),
            _read_parquet(validation_path),
            instruction_path.read_text(encoding="utf-8"),
        )
        _write_jsonl(output, rows)
        return {
            "dataset": dataset_id,
            "status": "prepared",
            "requests": len(rows),
            "planned": dataset["requests_per_arm"],
            "path": str(output),
            "sha256": _sha_file(output),
        }
    if dataset_id == "hle":
        hashes = profile["source_asset_sha256"]
        gold = _jsonl(_check_file(paths["hle_gold"], hashes["gold"]))
        revision = _jsonl(_check_file(paths["hle_revision"], hashes["revision"]))
        tasks = [hle_task("gold", i, row) for i, row in enumerate(gold)]
        tasks += [hle_task("revision", i, row) for i, row in enumerate(revision)]
        bound, _answers = bind_indexed(dataset["cases"], tasks)
        rows = solver_rows_from_tasks("hle", bound)
        _write_jsonl(output, rows)
        material_path = output.with_name(output.stem + "-judge-material.jsonl")
        _write_jsonl(material_path, judge_material(bound))
        return {
            "dataset": dataset_id,
            "status": "prepared",
            "requests": len(rows),
            "planned": dataset["requests_per_arm"],
            "path": str(output),
            "sha256": _sha_file(output),
            "judge_material": str(material_path),
            "answers_kept_out_of_solver_rows": True,
        }
    hashes = profile["source_asset_sha256"]
    tracks = {
        "olympiad": _jsonl(_check_file(paths["frontier_olympiad"], hashes["olympiad"])),
        "research": _jsonl(_check_file(paths["frontier_research"], hashes["research"])),
    }
    bound, _answers = bind_frontier(dataset["cases"], tracks)
    rows = solver_rows_from_tasks("frontier", bound)
    _write_jsonl(output, rows)
    material_path = output.with_name(output.stem + "-judge-material.jsonl")
    _write_jsonl(material_path, judge_material(bound))
    return {
        "dataset": dataset_id,
        "status": "prepared",
        "requests": len(rows),
        "planned": dataset["requests_per_arm"],
        "path": str(output),
        "sha256": _sha_file(output),
        "judge_material": str(material_path),
        "answers_kept_out_of_solver_rows": True,
    }


def prepare_inputs(bundle, scope, pujiang_root, output):
    from .protocol import SCOPES

    output = Path(output)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    datasets = []
    for dataset_id in SCOPES[scope]:
        target = output / f"{dataset_id}.jsonl"
        datasets.append(prepare_dataset(bundle, dataset_id, pujiang_root, target))
    manifest = {
        "standard_id": bundle["standard"]["standard_id"],
        "standard_sha256": bundle["digest"],
        "scope": scope,
        "datasets": datasets,
        "model_experiment": "not_executed",
    }
    prepared = [item["dataset"] for item in datasets if item["status"] == "prepared"]
    missing = [item["dataset"] for item in datasets if item["status"] != "prepared"]
    manifest["preparation_status"] = "passed" if not missing else "partial"
    manifest["prepared"] = prepared
    manifest["missing"] = missing
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return manifest
