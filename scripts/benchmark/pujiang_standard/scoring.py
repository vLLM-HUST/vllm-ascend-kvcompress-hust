"""MMLU rule extraction. HLE and Frontier keep the judge output unchanged."""

import json
import re


# Frozen original scorer SHA256:
# c2237c69f848e2358abe71c68f54143b5c090a81bd4f7915088b19b8ae157801
def extract_mmlu_answer(text: str) -> str | None:
    for pattern in (r"answer is \(?([A-J])\)?", r".*[aA]nswer:\s*([A-J])"):
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return match.group(0) if match else None


def score_mmlu(cases, records):
    by_id = {record["case_id"]: record for record in records}
    correct = incorrect = length_stops = 0
    categories = {}
    for case in cases:
        record = by_id.get(case["case_id"])
        category = case.get("category", "")
        bucket = categories.setdefault(category, {"correct": 0, "planned": 0})
        bucket["planned"] += 1
        extracted = (
            None if record is None else extract_mmlu_answer(record.get("text") or "")
        )
        expected = None if record is None else record.get("answer")
        length = bool(record and record.get("finish_reason") == "length")
        if length:
            length_stops += 1
        ok = (
            record is not None
            and record.get("status") == "ok"
            and isinstance(expected, str)
            and extracted == expected.strip().upper()
        )
        if ok:
            correct += 1
            bucket["correct"] += 1
        else:
            incorrect += 1
    return {
        "denominator": len(cases),
        "correct": correct,
        "incorrect": incorrect,
        "length_stops": length_stops,
        "by_category": categories,
    }


def judge_status(text):
    """Classify a judge body. Unknown JSON stays unresolved rather than incorrect."""
    if not text:
        return "unresolved", None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return "unresolved", None
    if not isinstance(payload, dict) or "correct" not in payload:
        return "unresolved", payload
    if not isinstance(payload["correct"], bool):
        return "unresolved", payload
    return ("correct" if payload["correct"] else "incorrect"), payload
