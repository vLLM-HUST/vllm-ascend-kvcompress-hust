"""Frozen five-dataset plan, request contract and arm comparison."""

import json
from pathlib import Path

import pytest

from scripts.benchmark.common.metrics import solver_metrics
from scripts.benchmark.pujiang_standard import execute
from scripts.benchmark.pujiang_standard.cli import main
from scripts.benchmark.pujiang_standard.execute import (
    _event_content,
    compare_tokenize,
    parse_sse,
)
from scripts.benchmark.pujiang_standard.graders import grader_identity
from scripts.benchmark.pujiang_standard.identity import (
    activation_from_log,
    tokenizer_files,
)
from scripts.benchmark.pujiang_standard.inputs import (
    build_judge_rows,
    format_mmlu_example,
    hle_task,
)
from scripts.benchmark.pujiang_standard.pair import check_pair, load_pair
from scripts.benchmark.pujiang_standard.plan import campaign
from scripts.benchmark.pujiang_standard.protocol import (
    RUN_GUIDE_SHA256,
    STANDARD_SHA256,
    load_protocol,
    load_run_guide,
)
from scripts.benchmark.pujiang_standard.report import campaign_report, pair_delta
from scripts.benchmark.pujiang_standard.requests import (
    canonical_sha,
    completion_body,
    restored_messages,
)
from scripts.benchmark.pujiang_standard.scoring import extract_mmlu_answer, score_mmlu

PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1"
)
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bundle():
    if not PROTOCOL.is_dir():
        pytest.skip("frozen protocol bundle is not in this workspace")
    return load_protocol(PROTOCOL)


def test_protocol_pin_and_campaign_counts(bundle):
    assert bundle["digest"] == STANDARD_SHA256
    quick = campaign(bundle, "quick")
    assert [item["id"] for item in quick["datasets"]] == ["mmlu"]
    mmlu = quick["datasets"][0]
    assert mmlu["requests_per_arm"] == 200
    assert mmlu["cases"][0]["case_id"] == "mmlu-pro-02804"
    assert mmlu["generation"]["max_tokens"] == 8192
    assert mmlu["generation"]["concurrency"] == 200
    assert mmlu["generation"]["thinking"] is None
    full = campaign(bundle, "full")
    counts = {item["id"]: item["requests_per_arm"] for item in full["datasets"]}
    assert counts == {
        "mmlu": 200,
        "hle": 200,
        "frontier": 160,
        "swe": 64,
        "terminal": 48,
    }
    swe = next(item for item in full["datasets"] if item["id"] == "swe")
    assert swe["mode"] == "inference_only"
    assert swe["generation"]["tool_choice"] == "none"
    assert swe["generation"]["max_tokens"] == 2048
    hle = next(item for item in full["datasets"] if item["id"] == "hle")
    assert hle["generation"]["judge_max_tokens"] == 8192
    assert hle["generation"]["thinking"] is False


def test_mmlu_prompt_hash_is_refused(bundle):
    case = campaign(bundle, "quick")["datasets"][0]["cases"][0]
    with pytest.raises(ValueError, match="prompt SHA256"):
        restored_messages(
            "mmlu",
            case,
            {"case_id": case["case_id"], "prompt": "not the frozen prompt"},
        )


def test_completion_body_follows_the_profile():
    mmlu = completion_body(
        "mmlu",
        {"max_tokens": 8192, "temperature": 0, "seed": 0},
        "qwen35-eval",
        [{"role": "user", "content": "Q"}],
    )
    assert mmlu["max_tokens"] == 8192
    assert "chat_template_kwargs" not in mmlu
    assert "tool_choice" not in mmlu
    body = {
        "messages": [{"role": "user", "content": "trace"}],
        "tools": [{"name": "bash"}],
    }
    case = {"case_id": "swe-trace-00-0", "source_body_sha256": canonical_sha(body)}
    messages, tools = restored_messages(
        "swe", case, {"case_id": case["case_id"], "body": body}
    )
    sent = completion_body(
        "swe",
        {"max_tokens": 2048, "temperature": 0, "seed": 17},
        "qwen35-eval",
        messages,
        tools=tools,
        cache_salt="fresh",
    )
    assert sent["tool_choice"] == "none"
    assert sent["tools"] == [{"name": "bash"}]
    assert sent["cache_salt"] == "fresh"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_mmlu_extractor_and_denominator():
    assert extract_mmlu_answer("reasoning\nThe answer is C.") == "C"
    assert extract_mmlu_answer("Answer: b") is None
    assert extract_mmlu_answer("maybe\nJ") == "J"
    assert extract_mmlu_answer("I choose option A today") == "A"
    cases = [{"case_id": "mmlu-pro-1", "category": "law"}, {"case_id": "mmlu-pro-2"}]
    records = [
        {"case_id": "mmlu-pro-1", "status": "ok", "text": "Answer: A", "answer": "A"},
        {"case_id": "mmlu-pro-2", "status": "failed", "text": "", "answer": "B"},
    ]
    scored = score_mmlu(cases, records)
    assert scored["denominator"] == 2
    assert scored["correct"] == 1
    assert scored["incorrect"] == 1


def test_judge_traffic_is_outside_solver_throughput():
    metrics = solver_metrics(
        [
            {
                "phase": "solver",
                "status": "ok",
                "submit": 0.0,
                "first_token": 1.0,
                "completed": 3.0,
                "output_tokens": 3,
            },
            {
                "phase": "judge",
                "status": "ok",
                "submit": 0.0,
                "first_token": 10.0,
                "completed": 100.0,
                "output_tokens": 50,
            },
        ]
    )
    assert metrics["output_tokens"] == 3
    assert metrics["throughput"] == 1
    assert metrics["tpot_n"] == 1
    assert metrics["tpot_mean"] == 1


def test_check_pair_accepts_the_example_and_rejects_plugin_on_b0():
    path = REPO / "examples/benchmark/pair.json"
    checked = check_pair(load_pair(path), "full")
    assert checked["max_num_seqs"] == 200
    config = load_pair(path)
    config["arms"]["b0"]["plugin_config"] = config["arms"]["b1"]["plugin_config"]
    with pytest.raises(ValueError, match="plugin off"):
        check_pair(config, "full")
    config = load_pair(path)
    args = config["server_args"]
    args.remove("--no-enable-prefix-caching")
    with pytest.raises(ValueError, match="prefix caching"):
        check_pair(config, "quick")


def test_run_arm_records_failures_and_refuses_reordered_inputs(
    bundle, tmp_path, monkeypatch
):
    dataset = {
        "id": "mmlu",
        "name": "MMLU-Pro",
        "mode": "quality_and_inference",
        "tasks": 1,
        "requests_per_arm": 1,
        "timeout_seconds": 5,
        "generation": {
            "max_tokens": 8192,
            "temperature": 0,
            "seed": 0,
            "concurrency": 1,
            "retries": 0,
        },
        "cases": [{"case_id": "mmlu-pro-1", "category": "law"}],
    }
    monkeypatch.setattr(execute, "dataset_plan", lambda _bundle, _dataset: dataset)
    seen = {}

    def transport(url, body, headers, timeout):
        seen["body"] = body
        seen["url"] = url
        return {
            "status": "ok",
            "submit": 1.0,
            "first_token": 1.2,
            "completed": 2.0,
            "text": "Answer: A",
            "finish_reason": "stop",
            "output_tokens": 4,
        }

    output = tmp_path / "b1"
    summary = execute.run_arm(
        bundle,
        "quick",
        "mmlu",
        "b1",
        "http://127.0.0.1:18180",
        "qwen35-eval",
        _write_jsonl(
            tmp_path / "ok.jsonl",
            [
                {
                    "case_id": "mmlu-pro-1",
                    "messages": [{"role": "user", "content": "Q"}],
                    "answer": "A",
                }
            ],
        ),
        output,
        transport=transport,
    )
    assert seen["body"]["max_tokens"] == 8192
    assert summary["planned"] == 1
    assert summary["quality"]["correct"] == 1
    assert summary["tools_executed"] == 0
    assert (output / "requests.jsonl").is_file()
    with pytest.raises(ValueError, match="case order"):
        execute.run_arm(
            bundle,
            "quick",
            "mmlu",
            "b0",
            "http://127.0.0.1:18180",
            "qwen35-eval",
            _write_jsonl(
                tmp_path / "bad.jsonl",
                [{"case_id": "other", "messages": [{"role": "user", "content": "Q"}]}],
            ),
            tmp_path / "b0",
            transport=transport,
        )


def test_cli_verify(bundle):
    assert bundle["digest"]
    with pytest.raises(SystemExit) as error:
        main(["verify"])
    assert error.value.code == 2
    main(["verify", "--protocol", str(PROTOCOL)])


def test_run_guide_pin():
    path = Path(__file__).resolve().parents[2]
    path = path / "llm-workloads-and-benchmarks/website-publication/data"
    path = path / "dataset-run-guide-v1.json"
    if not path.is_file():
        pytest.skip("run guide is not in this workspace")
    guide = load_run_guide(path)
    assert guide["digest"] == RUN_GUIDE_SHA256
    assert guide["guide"]["guide_id"] == "five-datasets-run-guide-20261116-v2"


def test_activation_log_requires_commit_and_ack():
    assert activation_from_log("")["status"] == "not_observed"
    loaded = activation_from_log("Ascend KV compression scheduler bound threshold")
    assert loaded["status"] == "loaded_not_triggered"
    triggered = activation_from_log(
        "KV compression scheduler commit request_id=a\n"
        "KV compression worker commit acknowledged request_id=a\n"
    )
    assert triggered["status"] == "triggered"
    assert triggered["scheduler_commits"] == 1
    assert triggered["worker_acks"] == 1


def test_pair_delta_keeps_a_negative_throughput_change():
    baseline = {
        "arm": "b0",
        "dataset": "mmlu",
        "scope": "quick",
        "phase": "solver",
        "standard_sha256": "abc",
        "planned": 1,
        "executed": 1,
        "succeeded": 1,
        "failed": 0,
        "unfinished": 0,
        "length_stops": 0,
        "metrics": {
            "throughput": 10,
            "ttft_mean": 2,
            "tpot_mean": 4,
            "ttft_n": 1,
            "tpot_n": 1,
            "tpot_undefined": 0,
        },
        "quality": {"correct": 1},
        "quality_status": "rule_scored",
        "activation": "not_observed_by_client",
    }
    changed = dict(baseline["metrics"], throughput=8, ttft_mean=3, tpot_mean=2)
    candidate = dict(baseline, arm="b1", metrics=changed)
    delta = pair_delta(baseline, candidate)
    assert delta["comparable"] is True
    assert delta["throughput_change"] == pytest.approx(-0.2)
    assert delta["ttft_improvement"] == pytest.approx(-0.5)
    assert delta["tpot_improvement"] == pytest.approx(0.5)
    assert delta["cost"]["status"] == "not_measured"
    assert delta["cost"]["change"] is None


def test_campaign_report_does_not_treat_history_as_this_run():
    plan = {
        "standard_id": "five-datasets-20261113-v1",
        "standard_sha256": "abc",
        "scope": "quick",
        "datasets": [
            {
                "id": "mmlu",
                "requests_per_arm": 200,
                "tasks": 200,
                "mode": "quality_and_inference",
            }
        ],
    }
    guide = {
        "guide": {
            "execution": {"engine_release": "full-answer-b1-20261113-r6"},
            "timing": {
                "observed_r6_stage_minutes": [{"name": "mmlu-pair", "minutes": 1}]
            },
        }
    }
    report = campaign_report(plan, guide, None, {"model_experiment": "not_executed"})
    assert report["execution_status"] == "not_executed"
    assert report["historical_reference"]["used_as_this_mod_result"] is False
    assert report["datasets"]["mmlu"]["b0"] == "not_executed"
    assert report["continuous_c8"]["status"] == "not_executed"
    assert report["acceptance_targets"]["4.1_effective_compute"] == "not_executed"
    assert report["cost"]["status"] == "not_measured"


def test_hle_task_hash_and_judge_skip(bundle):
    case = next(
        item["cases"][0]
        for item in campaign(bundle, "full")["datasets"]
        if item["id"] == "hle"
    )
    source = (
        Path(__file__).resolve().parents[2]
        / ".benchmarks/pujiang/hle-verified/assets/gold/test.jsonl"
    )
    if not source.is_file():
        pytest.skip("HLE gold source is not in this workspace")
    row = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    task = hle_task("gold", 0, row)
    assert task["case_id"] == case["case_id"]
    assert canonical_sha(task) == case["task_sha256"]
    rows, skipped = build_judge_rows(
        "hle",
        [case],
        [{"case_id": case["case_id"], "question": "Q", "answer": "A"}],
        [{"case_id": case["case_id"], "status": "failed", "text": ""}],
    )
    assert rows == []
    assert skipped[0]["reason"] == "solver_failed_or_empty"


def test_sse_ignores_null_content():
    assert _event_content('data: {"choices":[{"delta":{"content":null}}]}') is False
    assert _event_content('data: {"choices":[{"delta":{"content":"A"}}]}') is True
    text, finish, tokens = parse_sse(
        'data: {"choices":[{"delta":{"content":"A"},"finish_reason":null}]}\n'
        "data: "
        '{"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"completion_tokens":1}}\n'
        "data: [DONE]\n"
    )
    assert text == "A"
    assert finish == "stop"
    assert tokens == 1


def test_tokenize_agreement_and_tokenizer_pin(tmp_path):
    left = [{"case_id": "a", "status": "ok", "token_ids_sha256": "aa"}]
    right = [{"case_id": "a", "status": "ok", "token_ids_sha256": "bb"}]
    assert compare_tokenize(left, right)["match"] is False
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_bytes(b"nope")
    status = tokenizer_files(model, {"tokenizer.json": "abc"})
    assert status["match"] is False


def test_extract_published_trace_bodies(tmp_path):
    from scripts.benchmark.pujiang_standard.inputs import extract_published

    terminal = tmp_path / "one.jsonl"
    terminal.write_bytes(
        (
            json.dumps(
                {
                    "t": 1,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "tool_choice": "auto",
                        "ignored": True,
                    },
                }
            )
            + "\n"
        ).encode()
    )
    extracted = extract_published("terminal", terminal)
    assert extracted[0]["body"] == {
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "auto",
    }
    traj = tmp_path / "one.traj"
    traj.write_text(
        json.dumps(
            {
                "trajectory": [
                    {
                        "query": [
                            {"role": "user", "content": "hi", "extra": 1},
                            {
                                "role": "tool",
                                "content": "out",
                                "tool_call_ids": ["abc"],
                            },
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    swe = extract_published("swe", traj)
    assert swe[0]["body"]["messages"][0] == {"role": "user", "content": "hi"}
    assert swe[0]["body"]["messages"][1]["tool_call_id"] == "abc"
    assert "tools" not in swe[0]["body"]


def test_bind_traces_uses_a_matching_cache(tmp_path):
    import hashlib

    from scripts.benchmark.pujiang_standard.inputs import bind_traces

    payload = {"messages": [{"role": "user", "content": "hi"}]}
    raw = (json.dumps({"t": 1, "payload": payload}) + "\n").encode()
    cache = tmp_path / "cache"
    path = cache / "terminal" / "one.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    body = {"messages": payload["messages"]}
    case = {
        "case_id": "terminal-trace-00-0",
        "source_key": "terminal/one.jsonl",
        "extracted_index": 0,
        "source_index": 0,
        "source_body_sha256": canonical_sha(body),
    }
    profile = {
        "datasets": {
            "terminal": {
                "sources": [
                    {
                        "cache_key": "terminal/one.jsonl",
                        "url": "https://invalid.example/one",
                        "size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ]
            }
        }
    }
    rows, missing = bind_traces("terminal", [case], profile, cache)
    assert missing == []
    assert rows == [
        {
            "case_id": "terminal-trace-00-0",
            "body": body,
            "source_body_sha256": case["source_body_sha256"],
        }
    ]


def test_jsonl_reader_keeps_unicode_line_separator(tmp_path):
    from scripts.benchmark.pujiang_standard.inputs import _jsonl

    path = tmp_path / "rows.jsonl"
    path.write_text('{"text":"a\u2028b"}\n', encoding="utf-8")
    assert _jsonl(path) == [{"text": "a\u2028b"}]
    assert execute.load_rows(path) == [{"text": "a\u2028b"}]


def test_mmlu_example_rejects_shifted_answer_index():
    row = {
        "question": "Q",
        "options": ["N/A", "yes"],
        "answer_index": 1,
        "answer": "B",
        "cot_content": "A: Let's think step by step. because\n",
    }
    with pytest.raises(ValueError, match="answer index"):
        format_mmlu_example(row, False)


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_judge_subset_keeps_full_denominator(bundle, tmp_path, monkeypatch):
    dataset = {
        "id": "hle",
        "mode": "quality_and_inference",
        "requests_per_arm": 3,
        "timeout_seconds": 5,
        "generation": {
            "judge_max_tokens": 8192,
            "concurrency": 1,
            "temperature": 0,
            "seed": 17,
        },
        "cases": [
            {"case_id": key, "track": "gold", "modality": "text"}
            for key in ("a", "b", "c")
        ],
    }
    monkeypatch.setattr(execute, "dataset_plan", lambda *_: dataset)

    def transport(_url, body, *_):
        assert body["response_format"]["json_schema"]["name"] == "ExtractedAnswer"
        assert body["response_format"]["json_schema"]["strict"] is True
        return {
            "status": "ok",
            "finish_reason": "stop",
            "text": json.dumps(
                {
                    "extracted_final_answer": "A",
                    "reasoning": "matches",
                    "correct": "yes",
                    "confidence": 100,
                    "strict": True,
                }
            ),
        }

    rows = [
        {
            "case_id": "b",
            "grading": grader_identity("hle"),
            "messages": [{"role": "user", "content": "Q"}],
        }
    ]
    summary = execute.run_arm(
        bundle,
        "full",
        "hle",
        "b0",
        "http://unused",
        "judge",
        _write_jsonl(tmp_path / "judge.jsonl", rows),
        tmp_path / "out",
        phase="judge",
        transport=transport,
    )
    assert summary["planned"] == 3
    assert summary["executed"] == 1
    assert summary["unfinished"] == 2
    assert summary["quality"]["correct"] == 1
    assert summary["quality"]["unresolved"] == 2
    assert summary["quality"]["by_stratum"]["gold:text"]["missing"] == 2
    saved = json.loads((tmp_path / "out/requests.jsonl").read_text())
    assert saved["judge_status"] == "correct"
    assert saved["grade"]["extracted_final_answer"] == "A"
    with pytest.raises(ValueError, match="case order"):
        execute._ordered_rows(dataset["cases"], [{"case_id": "unknown"}], True)
    with pytest.raises(ValueError, match="case order"):
        execute._ordered_rows(
            dataset["cases"], [{"case_id": "c"}, {"case_id": "a"}], True
        )


def test_tokenize_failures_never_establish_agreement():
    failed = [{"case_id": "a", "status": "failed"}]
    assert not compare_tokenize(failed, failed)["match"]
    assert not compare_tokenize([], [])["match"]
    wrong_count = [
        {"case_id": "a", "status": "ok", "token_ids_sha256": "aa", "count_match": False}
    ]
    assert not compare_tokenize(wrong_count, wrong_count)["match"]


def test_tokenize_uses_generation_thinking_mode(bundle, tmp_path, monkeypatch):
    dataset = {
        "cases": [
            {
                "case_id": "a",
                "source_body_sha256": canonical_sha(
                    {"messages": [{"role": "user", "content": "Q"}]}
                ),
            }
        ]
    }
    from scripts.benchmark.pujiang_standard import plan

    monkeypatch.setattr(plan, "dataset_plan", lambda *_: dataset)

    def transport(url, body):
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return {"tokens": [1, 2]}

    path = _write_jsonl(
        tmp_path / "inputs.jsonl",
        [{"case_id": "a", "body": {"messages": [{"role": "user", "content": "Q"}]}}],
    )
    summary, _ = execute.tokenize_arm(
        bundle,
        "swe",
        "http://unused",
        "model",
        path,
        tmp_path / "out",
        transport=transport,
    )
    assert summary["ok"] == 1


def test_mmlu_frozen_scorer_parentheses_and_precedence():
    assert extract_mmlu_answer("The answer is (B).") == "B"
    assert extract_mmlu_answer("The answer is C. Later the answer is (D).") == "C"
    assert extract_mmlu_answer("Answer: A\nAnswer: B") == "A"
    assert extract_mmlu_answer("Options A and B; I select C today.") == "C"
    assert extract_mmlu_answer("no letter answer") is None


def test_pair_keeps_runtime_and_physical_device_ids_separate():
    config = load_pair(REPO / "examples/benchmark/pair.json")
    config["physical_devices"] = [6, 7]
    check_pair(config, "full")
    config["physical_devices"] = [6, 6]
    with pytest.raises(ValueError, match="physical_devices"):
        check_pair(config, "full")


def test_hardware_status_requires_all_declared_devices(tmp_path):
    from scripts.benchmark.pujiang_standard.identity import hardware_status

    a, b = tmp_path / "a", tmp_path / "b"
    a.touch()
    assert hardware_status([a, b])["status"] == "not_available"
    b.touch()
    assert hardware_status([a, b])["status"] == "available"
