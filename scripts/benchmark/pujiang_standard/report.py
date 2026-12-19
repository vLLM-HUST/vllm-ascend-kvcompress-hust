"""Pair and campaign reports. Missing measurements stay missing."""

import json
from pathlib import Path

from .graders import grader_identity


def _change(candidate, baseline):
    if candidate is None or baseline is None or baseline == 0:
        return None
    return candidate / baseline - 1


def _improvement(candidate, baseline):
    if candidate is None or baseline is None or baseline == 0:
        return None
    return 1 - candidate / baseline


def _metric(summary, name):
    metrics = summary.get("metrics") or {}
    return metrics.get(name)


def pair_delta(baseline, candidate):
    """Throughput change is B1/B0-1. TTFT and TPOT improvement is 1-B1/B0."""
    for key in ("standard_sha256", "dataset", "scope", "phase"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"arms differ in {key}")
    if baseline.get("arm") != "b0" or candidate.get("arm") != "b1":
        raise ValueError("report expects baseline b0 and candidate b1")
    if baseline.get("phase") == "judge":
        expected = grader_identity(baseline["dataset"])
        if any(s.get("grading") != expected for s in (baseline, candidate)):
            raise ValueError("incompatible judge graders; rescore or rejudge first")
    b0 = _metric(baseline, "throughput")
    b1 = _metric(candidate, "throughput")
    comparable = (
        baseline.get("unfinished") == 0
        and candidate.get("unfinished") == 0
        and baseline.get("phase") == "solver"
        and b0 not in (None, 0)
        and b1 is not None
    )
    return {
        "dataset": baseline.get("dataset"),
        "scope": baseline.get("scope"),
        "phase": baseline.get("phase"),
        "comparable": comparable,
        "planned": baseline.get("planned"),
        "b0_executed": baseline.get("executed"),
        "b1_executed": candidate.get("executed"),
        "b0_succeeded": baseline.get("succeeded"),
        "b1_succeeded": candidate.get("succeeded"),
        "b0_failed": baseline.get("failed"),
        "b1_failed": candidate.get("failed"),
        "b0_unfinished": baseline.get("unfinished"),
        "b1_unfinished": candidate.get("unfinished"),
        "b0_length_stops": baseline.get("length_stops"),
        "b1_length_stops": candidate.get("length_stops"),
        "throughput_change": _change(b1, b0),
        "ttft_improvement": _improvement(
            _metric(candidate, "ttft_mean"), _metric(baseline, "ttft_mean")
        ),
        "tpot_improvement": _improvement(
            _metric(candidate, "tpot_mean"), _metric(baseline, "tpot_mean")
        ),
        "ttft_n": {
            "b0": _metric(baseline, "ttft_n"),
            "b1": _metric(candidate, "ttft_n"),
        },
        "tpot_n": {
            "b0": _metric(baseline, "tpot_n"),
            "b1": _metric(candidate, "tpot_n"),
        },
        "tpot_undefined": {
            "b0": _metric(baseline, "tpot_undefined"),
            "b1": _metric(candidate, "tpot_undefined"),
        },
        "quality": {"b0": baseline.get("quality"), "b1": candidate.get("quality")},
        "quality_status": {
            "b0": baseline.get("quality_status"),
            "b1": candidate.get("quality_status"),
        },
        "cost": {"status": "not_measured", "change": None, "unit": None},
        "activation": {
            "b0": baseline.get("activation"),
            "b1": candidate.get("activation"),
        },
    }


def historical_reference(guide):
    timing = (guide or {}).get("timing") or {}
    execution = (guide or {}).get("execution") or {}
    return {
        "used_as_this_mod_result": False,
        "engine_release": execution.get("engine_release"),
        "note": (
            "Run-guide timings and the reference engine release are a different "
            "runtime. They are not this plugin's scores."
        ),
        "observed_stage_minutes": timing.get("observed_r6_stage_minutes"),
    }


def campaign_report(plan, guide, preparation, identity, arm_root=None):
    """Assemble preparation, historical reference, and any finished arm dirs."""
    arm_root = None if arm_root is None else Path(arm_root)
    datasets = {}
    any_executed = False
    for dataset in plan["datasets"]:
        name = dataset["id"]
        entry = {
            "planned_requests_per_arm": dataset["requests_per_arm"],
            "tasks": dataset["tasks"],
            "mode": dataset["mode"],
            "b0": "not_executed",
            "b1": "not_executed",
            "judge": {"b0": "not_executed", "b1": "not_executed"}
            if name in ("hle", "frontier")
            else "not_applicable",
        }
        prepared = {
            item["dataset"]: item for item in (preparation or {}).get("datasets", [])
        }.get(name)
        if prepared:
            entry["inputs"] = prepared["status"]
        else:
            entry["inputs"] = "not_prepared"
        if arm_root is not None:
            for arm in ("b0", "b1"):
                summary = arm_root / name / arm / "summary.json"
                if summary.is_file():
                    entry[arm] = json.loads(summary.read_text(encoding="utf-8"))
                    any_executed = True
            if name in ("hle", "frontier"):
                for arm in ("b0", "b1"):
                    judge = arm_root / name / (arm + "-judge") / "summary.json"
                    if not judge.is_file():
                        continue
                    value = json.loads(judge.read_text(encoding="utf-8"))
                    if value.get("grading") != grader_identity(name):
                        value["quality"] = None
                        value["quality_status"] = "rejudge_required"
                    entry["judge"][arm] = value
        if isinstance(entry["b0"], dict) and isinstance(entry["b1"], dict):
            entry["delta"] = pair_delta(entry["b0"], entry["b1"])
        datasets[name] = entry
    prepared_ok = (preparation or {}).get("preparation_status")
    execution = "partial" if any_executed else "not_executed"
    return {
        "standard_id": plan["standard_id"],
        "standard_sha256": plan["standard_sha256"],
        "scope": plan["scope"],
        "execution_status": execution,
        "preparation_status": prepared_ok or "not_prepared",
        "identity": identity,
        "historical_reference": historical_reference(
            None if guide is None else guide.get("guide", guide)
        ),
        "datasets": datasets,
        "continuous_c8": {
            "status": "not_executed",
            "warmup_seconds": 60,
            "formal_seconds": 300,
            "lengths": [4096, 16384],
            "concurrency": 8,
            "note": "Separate from the five frozen profiles.",
        },
        "acceptance_targets": {
            "4.1_effective_compute": "not_executed",
            "4.2_performance_and_quality": "not_executed",
            "4.3_context_stability": "not_executed",
            "4.4_cost_and_utilization": "not_measured",
        },
        "cost": {"status": "not_measured", "change": None, "unit": None},
    }
