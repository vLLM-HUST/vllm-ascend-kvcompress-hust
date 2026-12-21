"""Build a campaign from the frozen profiles. No resampling or budget edits."""

from .protocol import SCOPES, dataset_spec, profile_for

RUNNER_TIMEOUT = {
    "mmlu": 1800,
    "hle": 1800,
    "frontier": 1800,
    "swe": 600,
    "terminal": 600,
}


def _generation(dataset_id, spec, profile):
    if dataset_id == "mmlu":
        source = profile["generation"]
        return {
            "max_tokens": source["max_completion_tokens"],
            "temperature": source["temperature"],
            "seed": source["request_seed"],
            "concurrency": spec["concurrency"],
            "thinking": None,
            "tool_choice": None,
            "retries": source["inference_retries"],
            "arrival": source["arrival"],
        }
    if dataset_id in ("hle", "frontier"):
        source = profile["generation"]
        return {
            "max_tokens": source["solver_max_tokens"],
            "judge_max_tokens": source["judge_max_tokens"],
            "temperature": source["temperature"],
            "seed": source["seed"],
            "concurrency": source["concurrency"],
            "thinking": False,
            "tool_choice": None,
            "retries": source["automatic_retries"],
        }
    source = profile["generation"]
    return {
        "max_tokens": source["max_tokens"],
        "temperature": source["temperature"],
        "seed": source["seed"],
        "concurrency": profile["concurrency"],
        "thinking": False,
        "tool_choice": "none",
        "retries": 0,
        "timeout_seconds": profile["timeout_seconds"],
    }


def _cases(dataset_id, profile):
    if dataset_id in ("swe", "terminal"):
        rows = profile["datasets"][dataset_id]["requests"]
    else:
        rows = profile["cases"]
    cases = []
    for row in rows:
        case = {"case_id": row["case_id"]}
        for key in (
            "category",
            "track",
            "modality",
            "prompt_sha256",
            "task_sha256",
            "source_row_sha256",
            "source_row_index",
            "source_body_sha256",
            "source_key",
            "source_index",
            "extracted_index",
            "prompt_tokens",
        ):
            if key in row:
                case[key] = row[key]
        cases.append(case)
    return cases


def dataset_plan(bundle, dataset_id):
    spec = dataset_spec(bundle, dataset_id)
    profile = profile_for(bundle, dataset_id)
    cases = _cases(dataset_id, profile)
    if len(cases) != spec["requests_per_arm"]:
        raise ValueError(
            f"{dataset_id}: profile has {len(cases)} requests, "
            f"standard expects {spec['requests_per_arm']}"
        )
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError(f"{dataset_id}: duplicate case ids in the frozen profile")
    generation = _generation(dataset_id, spec, profile)
    if generation["concurrency"] != spec["concurrency"]:
        raise ValueError(f"{dataset_id}: profile concurrency differs from the standard")
    if generation["max_tokens"] != spec["max_output_tokens"]:
        raise ValueError(f"{dataset_id}: profile output cap differs from the standard")
    return {
        "id": dataset_id,
        "name": spec["name"],
        "mode": spec["mode"],
        "tasks": spec["tasks"],
        "requests_per_arm": spec["requests_per_arm"],
        "generation": generation,
        "timeout_seconds": RUNNER_TIMEOUT[dataset_id],
        "cases": cases,
    }


def campaign(bundle, scope):
    if scope not in SCOPES:
        raise ValueError("scope must be quick or full")
    datasets = [dataset_plan(bundle, dataset_id) for dataset_id in SCOPES[scope]]
    return {
        "standard_id": bundle["standard"]["standard_id"],
        "standard_sha256": bundle["digest"],
        "scope": scope,
        "datasets": datasets,
    }
