# SPDX-License-Identifier: Apache-2.0
"""Frozen prompts and grader semantics from the project reference runner.

Prompt source attribution is retained below. Frontier prompts are CC BY 4.0,
transcribed from Appendix B of arXiv:2601.21165v1. HLE strings identify the
pinned centerforaisafety/hle source revision. Parsers are adapted from the
reference client's parse_grade functions, without changing extraction rules.
"""

import copy
import hashlib
import json
import math
import re
from pathlib import Path

REFERENCE_COMMIT = "ceeff236d26e1922bc09448322defb7dcbf12b2d"
REFERENCE_SHA256 = {
    "evaluation-clients/frontier/hust_eval_frontierscience/official_prompts.py": (
        "5d0a1ebd27e1180f0a390aaa469eda90db5da2cbc6da2e3a1def91e539a4c17d"
    ),
    "evaluation-clients/frontier/hust_eval_frontierscience/pipeline.py": (
        "3267a5314ead5e1de0b98b178ea7f6732afa9c1df0de545050e690e696bab663"
    ),
    "evaluation-clients/hle/hust_eval_hle_verified/official_prompts.py": (
        "983de1a08d9c0d584a50f8146ce9bf4d18a028b2334220c5e91cfc7f5a2a93cc"
    ),
    "evaluation-clients/hle/hust_eval_hle_verified/pipeline.py": (
        "51deda3e41d8ac54a55c770acc9250b775189261f36186304878c89eb81f63a7"
    ),
}

HLE_SYSTEM_PROMPT = (
    "Your response should be in the following format:\nExplanation: "
    "{your explanation for your answer choice}\nAnswer: {your chosen"
    " answer}\nConfidence: {your confidence score between 0% and "
    "100% for your answer}"
)

HLE_JUDGE_PROMPT = (
    "Judge whether the following [response] to [question] is "
    "correct or not based on the precise and unambiguous "
    "[correct_answer] below.\n\n[question]: {question}\n\n[response]: "
    "{response}\n\nYour judgement must be in the format and criteria "
    "specified below:\n\nextracted_final_answer: The final exact "
    "answer extracted from the [response]. Put the extracted answer"
    " as 'None' if there is no exact, final answer to extract from "
    "the response.\n\n[correct_answer]: {correct_answer}\n\nreasoning: "
    "Explain why the extracted_final_answer is correct or incorrect"
    " based on [correct_answer], focusing only on if there are "
    "meaningful differences between [correct_answer] and the "
    "extracted_final_answer. Do not comment on any background to "
    "the problem, do not attempt to solve the problem, do not argue"
    " for any answer different than [correct_answer], focus only on"
    " whether the answers match.\n\ncorrect: Answer 'yes' if "
    "extracted_final_answer matches the [correct_answer] given "
    "above, or is within a small margin of error for numerical "
    "problems. Answer 'no' otherwise, i.e. if there if there is any"
    " inconsistency, ambiguity, non-equivalency, or if the "
    "extracted answer is incorrect.\n\n\nconfidence: The extracted "
    "confidence score between 0|\\%| and 100|\\%| from [response]. "
    "Put 100 if there is no confidence score available."
)

HLE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ExtractedAnswer",
        "strict": True,
        "schema": {
            "type": "object",
            "title": "ExtractedAnswer",
            "properties": {
                "extracted_final_answer": {
                    "type": "string",
                    "title": "Extracted Final Answer",
                },
                "reasoning": {"type": "string", "title": "Reasoning"},
                "correct": {
                    "type": "string",
                    "enum": ["yes", "no"],
                    "title": "Correct",
                },
                "confidence": {"type": "integer", "title": "Confidence"},
                "strict": {"type": "boolean", "const": True, "title": "Strict"},
            },
            "required": [
                "extracted_final_answer",
                "reasoning",
                "correct",
                "confidence",
                "strict",
            ],
            "additionalProperties": False,
        },
    },
}

HLE_PROMPT_SOURCE = {
    "repo": "centerforaisafety/hle",
    "commit": "22ed3074b1e7b134bcbc09028d0ba320839b0655",
    "files": {
        "run_judge_results.py": (
            "a796e74d6e58beab3bd88f46182f599443a102308b2d1c7e0b4b22f578468446"
        ),
        "run_model_predictions.py": (
            "d2062d8afcfb8968f350bbae953e897d4303a6f72a4ae7d97b7db0137a333b17"
        ),
    },
    "note": (
        "Exact Python string values, not reformatted; original HLE protocol "
        "adapted to HLE-Verified data, not Verified authors audit/repair pipeline."
    ),
}

FRONTIER_JUDGE_PROMPTS = {
    "olympiad": (
        "You are grading an attempted answer to a science olympiad "
        "problem. You will be given the problem, attempted answer, and "
        "reference answer. Evaluate the solution against the provided "
        "reference solution, ensuring it is complete and matches the "
        "reference solution. Pay close attention to detail and grade it"
        " strictly, but fairly.\n\nThe reference answer is either a "
        "single number or expression in latex formatting, a chemical "
        "formula, a compound name, or a phrase referring to a specific "
        "name, entity, or method.\n\nMark the attempted answer as correct"
        " if it fully matches the reference answer or is otherwise "
        "equivalent (e.g., an equivalent algebraic expression, a "
        "numerical number within 1 decimal place rounding of the "
        "reference answer (e.g., 6.69 ≈ 6.7), an equivalent name for a "
        "compound/formula, equivalent when accounting for units, etc.)."
        " Mark it as incorrect if it is not equivalent to the reference"
        " answer.\n***\nThe problem: {problem}\n***\nThe reference answer: "
        "{reference answer}\n***\nThe attempted answer: {answer}\n***\n"
        "First, think step-by-step about whether the attempted answer "
        "matches the reference answer. If the attempted answer is "
        'correct, write "VERDICT: CORRECT" in the last line of your '
        "response, with no other text or formatting. If it is "
        'incorrect, write "VERDICT: INCORRECT".'
    ),
    "research": (
        "You are grading a science exam.\n\nYou will be given the "
        "problem, attempted answer, and a rubric to grade the answer. "
        "The rubric will total up to 10 points.\n\nEvaluate the attemped "
        "answer against the provided rubric. Pay close attention to "
        "detail and grade it strictly, but fairly. Only evaluate "
        "against the rubric, as you yourself should not make any "
        "judgements (e.g., even if you think the answer is correct but "
        "rubric is wrong, you should treat the rubric as the gold "
        "standard). Return the absolute total number of points earned "
        "(it can be a decimal based on the rubric). ***\nThe problem: "
        "{problem}\n***\nThe rubric: {rubric}\n***\nThe attempted answer: "
        "{answer}\n***\nFirst, think step-by-step about each rubric item."
        " Explain your reasoning for each rubric item. Then, tally the "
        "points up and write VERDICT: <total_points> in the last line "
        "of your response, no other text. For example, VERDICT: 2.5 or "
        "VERDICT: 8."
    ),
}

FRONTIER_PROMPT_SOURCE = {
    "paper": "https://arxiv.org/abs/2601.21165v1",
    "pdf_sha256": "a11077ec358612db1098b715c7631fd249e4b909afda5716fb573ffcc0663cfe",
    "pages": [13, 14],
    "license": "CC BY 4.0",
    "message_role_assumption": (
        "single user message; paper does not specify API message roles"
    ),
}


def parse_hle_grade(track, text, finish_reason, policy="strict_json"):
    if policy not in ("strict_json", "complete_json"):
        raise ValueError("unknown scoring policy")
    if finish_reason not in (("stop"), ("length")) or (
        policy == ("strict_json") and finish_reason != ("stop")
    ):
        raise ValueError("judge must finish normally under strict_json")

    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate JSON field")
            obj[key] = value
        return obj

    def invalid_constant(value):
        raise ValueError("non-finite JSON value")

    obj = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    required = {
        "extracted_final_answer",
        "reasoning",
        "correct",
        "confidence",
        "strict",
    }
    if not isinstance(obj, dict) or set(obj) != required:
        raise ValueError("judge response does not match official schema")
    if not all(
        isinstance(obj[k], str) for k in ("extracted_final_answer", "reasoning")
    ):
        raise ValueError("answer/reasoning must be strings")
    if obj["correct"] not in ("yes", "no") or obj["strict"] is not True:
        raise ValueError("invalid correctness/strict fields")
    if type(obj["confidence"]) is not int or not 0 <= obj["confidence"] <= 100:
        raise ValueError("confidence must be integer 0..100")
    return {
        "correct": obj["correct"] == "yes",
        "score": None,
        "reason": obj["reasoning"],
        "extracted_final_answer": obj[("extracted_final_answer")],
        "confidence": obj[("confidence")],
        "audit_flags": [{"kind": "complete_json_recovered_from_length"}]
        if finish_reason == ("length")
        else [],
        "extraction": "complete_structured_json",
    }


def audit_reason(reason, score):
    """Conservative diagnostics only: never rewrite the official final verdict."""
    from decimal import Decimal

    flags = []
    plain = reason.replace("**", "")
    pattern = (
        "(?im)^\\s*(?:final score|total score|"
        "total points|total points earned|tot"
        "al)\\s*[:=]\\s*([0-9]+(?:\\.[0-9]+)?)\\s"
        "*(?:/\\s*10|out of 10)?\\s*[.!]?\\s*$"
    )
    for match in re.finditer(pattern, plain):
        if Decimal(match.group(1)) != Decimal(str(score)):
            flags.append(
                {
                    "kind": "explicit_total_differs_from_verdict",
                    "excerpt": match.group(0).strip(),
                }
            )
    expression = (
        "(?<![\\w.])([0-9]+(?:\\.[0-9]+)?(?:\\s*"
        "\\+\\s*[0-9]+(?:\\.[0-9]+)?)+)\\s*=\\s*(["
        "0-9]+(?:\\.[0-9]+)?)(?![\\w.])"
    )
    for match in re.finditer(expression, plain):
        left = sum(Decimal(x.strip()) for x in match.group(1).split("+"))
        if left != Decimal(match.group(2)):
            flags.append(
                {
                    "kind": "arithmetic_in_reason_inconsistent",
                    "excerpt": match.group(0),
                }
            )
    return flags


def parse_frontier_grade(track, text, finish_reason, policy="strict_final"):
    if policy == "mmlu_extract_first":
        if finish_reason not in ("stop", "length"):
            raise ValueError("unexpected judge finish_reason")
        value = r"CORRECT|INCORRECT" if track == "olympiad" else r"[0-9]+(?:\.[0-9]+)?"
        pattern = re.compile(r"(?m)^[ \t]*VERDICT:[ \t]*(" + value + r")[ \t]*\r?$")
        matches = list(pattern.finditer(text))
        # A numeric suffix at truncated EOF may be only part of a number.
        if finish_reason == "length" and not text.endswith("\n"):
            matches = [m for m in matches if m.end() < len(text)]
        if not matches:
            raise ValueError("no complete explicit VERDICT")
        selected = matches[0]
        token = selected.group(1)
        score = None if track == "olympiad" else float(token)
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 10):
            raise ValueError("first verdict score outside [0,10]")
        flags = [] if score is None else audit_reason(text, score)
        values = [m.group(1) for m in matches]
        if len(set(values)) > 1:
            flags.append({"kind": "multiple_different_verdicts", "values": values})
        if finish_reason == "length":
            flags.append({"kind": "truncated_judge_verdict_recovered"})
        return {
            "correct": token == "CORRECT" if score is None else score >= 7,
            "score": score,
            "reason": text,
            "audit_flags": flags,
            "extraction": "first_complete_explicit_verdict",
            "verdict_count": len(matches),
            "selected_verdict": selected.group(0).strip(),
        }
    if policy != "strict_final":
        raise ValueError("unknown scoring_policy")
    if finish_reason != "stop":
        raise ValueError("judge must finish normally (stop), not be truncated")
    lines = text.strip().splitlines()
    if not lines:
        raise ValueError("empty judge reply")
    last = lines[-1].strip()
    reason = "\n".join(lines[:-1])
    if track == "olympiad":
        if last not in ("VERDICT: CORRECT", "VERDICT: INCORRECT"):
            raise ValueError("last line must be the official Olympiad VERDICT")
        return {
            "correct": last == ("VERDICT: CORRECT"),
            "score": None,
            "reason": reason,
            "audit_flags": [],
        }
    match = re.fullmatch(r"VERDICT: ([0-9]+(?:\.[0-9]+)?)", last)
    if match is None:
        raise ValueError("last line must be VERDICT: <numeric points>")
    score = float(match.group(1))
    if not math.isfinite(score) or not 0 <= score <= 10:
        raise ValueError("score must be a finite number in [0,10]")
    return {
        "correct": score >= 7,
        "score": score,
        "reason": reason,
        "audit_flags": audit_reason(reason, score),
    }


def grader_identity(dataset_id):
    if dataset_id not in ("hle", "frontier"):
        raise ValueError("only HLE and Frontier have judge graders")
    return {
        "id": "pujiang-reference-graders/v1",
        "dataset": dataset_id,
        "reference_commit": REFERENCE_COMMIT,
        "reference_sha256": dict(REFERENCE_SHA256),
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "policy": "strict_json" if dataset_id == "hle" else "mmlu_extract_first",
    }


def judge_prompt(dataset_id, track, question, response, correct_answer):
    if dataset_id == "hle":
        return HLE_JUDGE_PROMPT.format(
            question=question, response=response, correct_answer=correct_answer
        )
    if dataset_id == "frontier" and track in FRONTIER_JUDGE_PROMPTS:
        return FRONTIER_JUDGE_PROMPTS[track].format_map(
            {
                "problem": question,
                "answer": response,
                "reference answer": correct_answer,
                "rubric": correct_answer,
            }
        )
    raise ValueError("unknown judge dataset/track")


def response_format(dataset_id):
    if dataset_id == "hle":
        return copy.deepcopy(HLE_RESPONSE_FORMAT)
    if dataset_id != "frontier":
        raise ValueError("only HLE and Frontier have judge graders")
    return None


def judge_grade(dataset_id, track, text, finish_reason):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty judge response")
    if dataset_id == "hle" and track in ("gold", "revision"):
        return parse_hle_grade(track, text, finish_reason, "strict_json")
    if dataset_id == "frontier" and track in FRONTIER_JUDGE_PROMPTS:
        return parse_frontier_grade(track, text, finish_reason, "mmlu_extract_first")
    raise ValueError("unknown judge dataset/track")
