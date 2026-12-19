"""Reference grading boundaries and offline reuse of original solver output."""

import copy
import json

import pytest

from scripts.benchmark.pujiang_standard import execute, regrade
from scripts.benchmark.pujiang_standard.graders import (
    HLE_RESPONSE_FORMAT,
    grader_identity,
    judge_grade,
    judge_prompt,
)
from scripts.benchmark.pujiang_standard.inputs import build_judge_rows
from scripts.benchmark.pujiang_standard.report import campaign_report, pair_delta
from scripts.benchmark.pujiang_standard.requests import judge_body
from scripts.benchmark.pujiang_standard.scoring import judge_status


def hle_reply(**updates):
    data = {
        "extracted_final_answer": "42",
        "reasoning": "matches",
        "correct": "yes",
        "confidence": 90,
        "strict": True,
    }
    data.update(updates)
    return json.dumps(data)


@pytest.mark.parametrize("correct,expected", [("yes", "correct"), ("no", "incorrect")])
def test_hle_original_structured_grade(correct, expected):
    status, grade = judge_status("hle", "gold", hle_reply(correct=correct), "stop")
    assert status == expected
    assert grade["extracted_final_answer"] == "42"


@pytest.mark.parametrize(
    "text,finish",
    [
        ('{"correct":true}', "stop"),
        (hle_reply(), "length"),
        (hle_reply(confidence=True), "stop"),
        (hle_reply(confidence=101), "stop"),
        (hle_reply(correct=True), "stop"),
        (hle_reply(strict=False), "stop"),
        (hle_reply(extra="ignored"), "stop"),
        (hle_reply().replace('"42"', "NaN"), "stop"),
        (
            hle_reply().replace('"strict": true', '"strict": false, "strict": true'),
            "stop",
        ),
    ],
)
def test_hle_strict_json_rejects_relaxed_or_truncated_grades(text, finish):
    assert judge_status("hle", "revision", text, finish)[0] == "unresolved"


@pytest.mark.parametrize(
    "track,text,finish,expected",
    [
        ("olympiad", "Reason\nVERDICT: CORRECT", "stop", "correct"),
        ("olympiad", "VERDICT: INCORRECT\nVERDICT: CORRECT", "stop", "incorrect"),
        ("research", "VERDICT: 6.99\n", "stop", "incorrect"),
        ("research", "VERDICT: 7\n", "stop", "correct"),
        ("research", "VERDICT: 10\n", "stop", "correct"),
        ("research", "VERDICT: 11\n", "stop", "unresolved"),
        ("research", "VERDICT: 7", "length", "unresolved"),
        ("research", "VERDICT: 7\n", "length", "correct"),
        ("research", "VERDICT: 6\nVERDICT: 7", "length", "incorrect"),
        ("olympiad", '{"correct":true}', "stop", "unresolved"),
    ],
)
def test_frontier_original_first_complete_verdict(track, text, finish, expected):
    assert judge_status("frontier", track, text, finish)[0] == expected


def test_frontier_audit_does_not_rewrite_verdict():
    grade = judge_grade(
        "frontier", "research", "Total: 8\nVERDICT: 6\nVERDICT: 9\n", "stop"
    )
    assert grade["correct"] is False and grade["score"] == 6
    assert {f["kind"] for f in grade["audit_flags"]} == {
        "explicit_total_differs_from_verdict",
        "multiple_different_verdicts",
    }


def test_original_prompt_roles_and_hle_response_format():
    research = judge_prompt("frontier", "research", "Q", "candidate", "rubric")
    assert "The rubric: rubric" in research and "VERDICT: <total_points>" in research
    assert "The reference answer: 42" in judge_prompt(
        "frontier", "olympiad", "Q", "candidate", "42"
    )
    gen = {"judge_max_tokens": 8192, "temperature": 0, "seed": 17}
    messages = [{"role": "user", "content": "Q"}]
    body = judge_body("hle", gen, "judge", messages)
    assert body["response_format"] == HLE_RESPONSE_FORMAT
    body["response_format"]["json_schema"]["strict"] = False
    assert HLE_RESPONSE_FORMAT["json_schema"]["strict"] is True
    assert "response_format" not in judge_body("frontier", gen, "judge", messages)


@pytest.fixture
def source(tmp_path, monkeypatch):
    dataset = {
        "id": "hle",
        "mode": "quality_and_inference",
        "requests_per_arm": 2,
        "timeout_seconds": 5,
        "generation": {
            "judge_max_tokens": 8192,
            "concurrency": 1,
            "temperature": 0,
            "seed": 17,
        },
        "cases": [
            {"case_id": key, "track": "gold", "modality": "text"} for key in ("a", "b")
        ],
    }
    monkeypatch.setattr(regrade, "dataset_plan", lambda *_: dataset)
    monkeypatch.setattr(execute, "dataset_plan", lambda *_: dataset)
    folder = tmp_path / "source"
    folder.mkdir()
    plan = {
        "standard_id": "frozen",
        "standard_sha256": "sha",
        "scope": "full",
        "dataset": dataset,
    }
    (folder / "plan.json").write_text(json.dumps(plan))
    (folder / "summary.json").write_text(
        json.dumps({"dataset": "hle", "arm": "b0", "phase": "judge"})
    )
    return {"digest": "sha", "standard": {"standard_id": "frozen"}}, folder, plan


def test_unbound_judge_replies_require_matching_grader_identity(source, tmp_path):
    bundle, folder, _ = source
    raw = (
        json.dumps(
            {
                "case_id": "a",
                "status": "ok",
                "text": '{"correct":true}',
                "finish_reason": "stop",
            }
        )
        + "\n"
    )
    (folder / "requests.jsonl").write_text(raw)
    summary = regrade.rescore_judge(bundle, "hle", folder, tmp_path / "rescore")
    assert summary["quality_status"] == "rejudge_required"
    assert summary["quality"] is None and summary["model_requests"] == 0
    assert summary["pending_original_protocol_judgments"] == 2
    assert summary["parseable_under_reference_rules"] == 0
    assert (folder / "requests.jsonl").read_text() == raw


def test_offline_rescore_preserves_full_denominator_and_originals(source, tmp_path):
    bundle, folder, plan = source
    plan["grading"] = grader_identity("hle")
    (folder / "plan.json").write_text(json.dumps(plan))
    record = {
        "case_id": "a",
        "status": "ok",
        "text": hle_reply(),
        "finish_reason": "stop",
        "grading": grader_identity("hle"),
    }
    raw = json.dumps(record) + "\n"
    (folder / "requests.jsonl").write_text(raw)
    summary = regrade.rescore_judge(bundle, "hle", folder, tmp_path / "rescore")
    assert summary["quality"]["correct"] == 1
    assert summary["quality"]["denominator"] == 2
    assert summary["quality"]["unresolved"] == 1
    assert (folder / "requests.jsonl").read_text() == raw
    with pytest.raises(ValueError, match="new output"):
        regrade.rescore_judge(bundle, "hle", folder, folder)


def test_prepare_judge_skips_failed_solver_and_requires_frozen_identity(
    source, tmp_path
):
    bundle, folder, plan = source
    (folder / "summary.json").write_text(
        json.dumps({"dataset": "hle", "arm": "b0", "phase": "solver"})
    )
    records = [
        {"case_id": "a", "status": "ok", "text": "answer 42"},
        {"case_id": "b", "status": "failed", "text": ""},
    ]
    (folder / "requests.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in records)
    )
    material = tmp_path / "material.jsonl"
    material.write_text(
        json.dumps({"case_id": "a", "question": "Q", "answer": "42"}) + "\n"
    )
    receipt = regrade.prepare_judge(bundle, "hle", folder, material, tmp_path / "ready")
    assert receipt["ready_judge_requests"] == 1 and receipt["skipped_solver_cases"] == 1
    rows = [
        json.loads(x)
        for x in (tmp_path / "ready/inputs.jsonl").read_text().splitlines()
    ]
    assert rows[0]["grading"] == grader_identity("hle")
    assert "extracted_final_answer" in rows[0]["messages"][0]["content"]
    bad = copy.deepcopy(rows)
    bad[0].pop("grading")
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps(bad[0]) + "\n")
    with pytest.raises(ValueError, match="unbound/incompatible"):
        execute.run_arm(
            bundle,
            "full",
            "hle",
            "b0",
            "http://unused",
            "judge",
            path,
            tmp_path / "run",
            phase="judge",
            transport=lambda *_: pytest.fail("network forbidden"),
        )
    with pytest.raises(ValueError, match="duplicate"):
        build_judge_rows("hle", plan["dataset"]["cases"], [], records + records)


def test_reports_require_matching_judge_identity(tmp_path):
    dataset = {
        "id": "hle",
        "mode": "quality_and_inference",
        "tasks": 2,
        "requests_per_arm": 2,
    }
    plan = {
        "standard_id": "frozen",
        "standard_sha256": "sha",
        "scope": "full",
        "datasets": [dataset],
    }
    folder = tmp_path / "hle/b0-judge"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(
        json.dumps({"quality": {"correct": 2}, "phase": "judge"})
    )
    report = campaign_report(plan, None, None, {}, tmp_path)
    assert report["datasets"]["hle"]["judge"]["b0"]["quality"] is None
    assert (
        report["datasets"]["hle"]["judge"]["b0"]["quality_status"] == "rejudge_required"
    )
    left = {
        "standard_sha256": "sha",
        "dataset": "hle",
        "scope": "full",
        "phase": "judge",
        "arm": "b0",
    }
    right = dict(left, arm="b1")
    with pytest.raises(ValueError, match="incompatible judge"):
        pair_delta(left, right)
