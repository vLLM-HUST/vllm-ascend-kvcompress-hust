"""Fixed diagnostic membership, mixed metrics, grading, and owned lifecycle."""

import copy
import json
import time
from contextlib import nullcontext
from pathlib import Path

import pytest

from scripts.benchmark.custom import cli, execute, profile, service
from scripts.benchmark.pujiang_standard.pair import check_pair
from scripts.benchmark.pujiang_standard.requests import canonical_sha


def transport(_url, body, *_):
    text = "A"
    if "response_format" in body:
        text = json.dumps(
            {
                "extracted_final_answer": "A",
                "reasoning": "match",
                "correct": "yes",
                "confidence": 100,
                "strict": True,
            }
        )
    elif "VERDICT" in body["messages"][0]["content"]:
        text = (
            "VERDICT: 8\n"
            if "The rubric:" in body["messages"][0]["content"]
            else "VERDICT: CORRECT\n"
        )
    now = time.monotonic()
    return {
        "status": "ok",
        "text": text,
        "output_tokens": 3,
        "submit": now,
        "first_token": now + 0.001,
        "completed": now + 0.01,
        "finish_reason": "stop",
        "sse": "data: [DONE]\n",
    }


@pytest.fixture
def small():
    result = {
        "standard_id": profile.PROFILE_ID,
        "standard_sha256": profile.PROFILE_SHA256,
        "parent_standard_id": "parent",
        "parent_standard_sha256": "parent-sha",
        "profile_id": profile.PROFILE_ID,
        "scope": "custom",
        "solver_concurrency": 3,
        "judge_concurrency": 2,
        "target_wall_seconds": 1800,
        "datasets": [],
    }
    rows = {}
    material = {}
    for name in profile.DATASETS:
        tracks = {
            "hle": ["gold", "revision"],
            "frontier": ["olympiad", "research"],
        }.get(name, [None])
        cases = []
        rows[name] = []
        material[name] = []
        for index, track in enumerate(tracks):
            key = name + str(index)
            case = {"case_id": key}
            if track:
                case.update(track=track, modality="text")
            row = {
                "case_id": key,
                "messages": [{"role": "user", "content": "Q"}],
                "answer": "A",
            }
            if name in ("swe", "terminal"):
                body = {"messages": row["messages"], "tools": []}
                row["body"] = body
                case.update(source_body_sha256=canonical_sha(body), prompt_tokens=5)
            cases.append(case)
            rows[name].append(row)
            material[name].append({"case_id": key, "question": "Q", "answer": "A"})
        result["datasets"].append(
            {
                "id": name,
                "mode": "inference_only"
                if name in ("swe", "terminal")
                else "quality_and_inference",
                "tasks": len(cases),
                "requests_per_arm": len(cases),
                "timeout_seconds": 5,
                "cases": cases,
                "generation": {
                    "max_tokens": 2048,
                    "judge_max_tokens": 2048,
                    "concurrency": 3,
                    "temperature": 0,
                    "seed": 17,
                },
            }
        )
    return result, rows, material


def test_frozen_profile_has_five_stratified_datasets_and_compression_eligible_budgets():
    data = profile.manifest()
    assert {name: len(spec["case_ids"]) for name, spec in data["datasets"].items()} == {
        "mmlu": 14,
        "hle": 8,
        "frontier": 4,
        "swe": 8,
        "terminal": 6,
    }
    assert all(n >= 2048 for n in data["max_tokens"].values())
    assert data["max_tokens"]["hle"] >= 5632
    assert sum(len(s["case_ids"]) for s in data["datasets"].values()) == 40


def test_custom_plan_retains_parent_order_and_strata():
    root = (
        Path(__file__).resolve().parents[2]
        / "llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1"
    )
    if not root.exists():
        pytest.skip("parent public protocol not downloaded")
    from scripts.benchmark.pujiang_standard.protocol import load_protocol

    plan = profile.plan(load_protocol(root))
    by = {d["id"]: d for d in plan["datasets"]}
    assert len({c["category"] for c in by["mmlu"]["cases"]}) == 14
    from collections import Counter

    assert set(
        Counter((c["track"], c["modality"]) for c in by["hle"]["cases"]).values()
    ) == {2}
    assert Counter(c["track"] for c in by["frontier"]["cases"]) == {
        "olympiad": 2,
        "research": 2,
    }
    assert plan["standard_id"] != plan["parent_standard_id"]
    from scripts.benchmark.pujiang_standard.protocol import profile_for

    parent = load_protocol(root)
    for name in ("swe", "terminal"):
        selected = {c["case_id"] for c in by[name]["cases"]}
        tasks = Counter(
            row["task_id"]
            for row in profile_for(parent, name)["datasets"][name]["requests"]
            if row["case_id"] in selected
        )
        assert len(tasks) == 4
        if name == "swe":
            assert len({task.rsplit("-", 2)[0] for task in tasks}) == 4
            assert set(tasks.values()) == {2}
        else:
            assert Counter(tasks.values()) == {1: 2, 2: 2}


def test_prepare_checksums_and_does_not_execute_tools(small, tmp_path, monkeypatch):
    plan, rows, material = small
    monkeypatch.setattr(profile, "plan", lambda _: plan)
    inputs = tmp_path / "parent"
    inputs.mkdir()
    for name in profile.DATASETS:
        profile.write_rows(inputs / (name + ".jsonl"), rows[name])
    for name in ["hle", "frontier"]:
        profile.write_rows(inputs / (name + "-judge-material.jsonl"), material[name])
    out = tmp_path / "prepared"
    receipt = profile.prepare({}, inputs, out)
    assert receipt["execution_status"] == "prepared_not_executed"
    loaded, actual = profile.load_prepared({}, out)
    assert loaded == plan and actual == rows
    with (out / "swe.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        profile.load_prepared({}, out)


def test_mixed_pair_and_original_graders(small, tmp_path):
    plan, rows, material = small
    salts = []
    for arm in ["b0", "b1"]:
        summaries, records, phase = execute.mixed_phase(
            plan,
            rows,
            arm,
            "solver",
            "http://unused",
            "model",
            tmp_path / arm,
            transport,
        )
        assert phase["requests"] == 7 and phase["metrics"]["output_tokens"] == 21
        assert summaries["mmlu"]["quality"]["correct"] == 1
        assert summaries["swe"]["quality"] is None
        for name in ["swe", "terminal"]:
            body = records[name][0]["actual_request_body"]
            assert body["tool_choice"] == "none" and body["max_tokens"] == 2048
            assert not body.get("ignore_eos", False)
            salts.append(body["cache_salt"])
        ready, skipped = execute.judge_inputs(plan, material, records)
        judged, _, _ = execute.mixed_phase(
            plan,
            ready,
            arm,
            "judge",
            "http://unused",
            "judge",
            tmp_path / (arm + "-judge"),
            transport,
        )
        assert all(not cases for cases in skipped.values())
        assert judged["hle"]["quality"]["correct"] == 2
        assert judged["frontier"]["quality"]["correct"] == 2
        assert judged["hle"]["actual_mixed_concurrency"] == 2
    assert len(set(salts)) == 4


def test_admission_rejects_changed_token_ids_before_generation(small, tmp_path):
    plan, rows, _ = small
    first = execute.admission(
        plan,
        rows,
        "http://unused",
        "model",
        tmp_path / "b0.json",
        sender=lambda *_: {"tokens": [1] * 5},
    )
    with pytest.raises(ValueError, match="IDs differ"):
        execute.admission(
            plan,
            rows,
            "http://unused",
            "model",
            tmp_path / "b1.json",
            first,
            sender=lambda *_: {"tokens": [2] * 5},
        )


def test_incomplete_stream_is_failed_without_retry_or_missing_denominators(
    small, tmp_path
):
    plan, rows, _ = small
    calls = []

    def incomplete(*args):
        calls.append(1)
        result = transport(*args)
        result["sse"] = 'data: {"choices": []}\n'
        return result

    summaries, records, _ = execute.mixed_phase(
        plan, rows, "b0", "solver", "http://unused", "model", tmp_path, incomplete
    )
    assert len(calls) == 7
    assert sum(s["failed"] for s in summaries.values()) == 7
    assert summaries["mmlu"]["quality"]["denominator"] == 1
    assert summaries["mmlu"]["quality"]["correct"] == 0
    assert records["mmlu"][0]["sse"]


def test_service_does_not_start_on_an_occupied_port(tmp_path, monkeypatch):
    monkeypatch.setattr(service.socket, "create_connection", lambda *_: nullcontext())
    owner = service.Service({}, {"base_url": "http://127.0.0.1:18180"}, tmp_path)
    with pytest.raises(ValueError, match="occupied"):
        owner.start("b0", "b0")
    assert owner.process is None


def test_managed_round_uses_three_launches_and_releases_on_failure(
    small, tmp_path, monkeypatch
):
    plan, rows, material = small
    monkeypatch.setattr(cli, "load_prepared", lambda *_: (plan, rows))
    monkeypatch.setattr(cli, "tokenizer_files", lambda *_: {"match": True})
    monkeypatch.setattr(cli, "profile_for", lambda *_: {"tokenizer_files": {}})
    monkeypatch.setattr(cli, "sampler", lambda *_: None)
    monkeypatch.setattr(execute, "_http", transport)
    monkeypatch.setattr(execute, "_json_post", lambda *_: {"tokens": [1] * 5})

    class FakeService:
        fail = False

        def __init__(self, config, checked, output):
            self.output = output
            self.arm = None
            self.process = None
            self.launches = []

        def start(self, arm, label):
            self.arm = arm
            self.process = object()
            self.launches.append(label)
            if self.fail and label == "b1":
                raise RuntimeError("startup failed")
            (self.output / (label + "-server.log")).write_text("")

        def stop(self):
            self.process = None
            self.arm = None

        def receipt(self):
            return self.launches

    monkeypatch.setattr(cli, "Service", FakeService)
    config = json.loads(
        (cli.ROOT / "examples/benchmark/custom-fast-pair.json").read_text()
    )
    model = tmp_path / "model"
    model.mkdir()
    config["model_path"] = str(model)
    stats = tmp_path / "stats.pt"
    stats.write_bytes(b"fixture")
    plugin = tmp_path / "plugin.json"
    plugin.write_text(json.dumps({"method_config": {"stats_path": str(stats)}}))
    config["arms"]["b1"]["plugin_config"] = str(plugin)
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps(config))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "manifest.json").write_text("{}")
    for name in ["hle", "frontier"]:
        profile.write_rows(inputs / (name + "-judge-material.jsonl"), material[name])
    result = cli.run({}, inputs, pair, tmp_path / "out")
    assert result["receipt"]["launches"] == ["b0", "b1", "judge"]
    assert result["receipt"]["all_requests_succeeded"] is True
    FakeService.fail = True
    with pytest.raises(RuntimeError, match="startup failed"):
        cli.run({}, inputs, pair, tmp_path / "failed")
    receipt = json.loads((tmp_path / "failed/receipt.json").read_text())
    assert receipt["completed"] is False and receipt["owned_processes_released"] is True
    assert (tmp_path / "failed/b0/mmlu/requests.jsonl").exists()


def test_pair_capacity_is_explicit_for_custom_profile(tmp_path):
    config = json.loads(
        (cli.ROOT / "examples/benchmark/custom-fast-pair.json").read_text()
    )
    plugin = tmp_path / "plugin.json"
    plugin.write_text("{}")
    config["_config_dir"] = tmp_path
    config["arms"]["b1"]["plugin_config"] = str(plugin)
    assert check_pair(config, None, required_concurrency=32)["max_num_seqs"] == 32
    with pytest.raises(ValueError, match="cannot admit"):
        check_pair(config, "full")
    changed = copy.deepcopy(config)
    args = changed["server_args"]
    args[args.index("--max-num-seqs") + 1] = "16"
    with pytest.raises(ValueError, match="cannot admit"):
        check_pair(changed, None, required_concurrency=32)
