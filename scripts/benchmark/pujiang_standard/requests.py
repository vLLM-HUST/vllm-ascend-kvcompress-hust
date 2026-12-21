"""Frozen chat bodies. Trace calls set tool_choice=none and never run tools."""

import hashlib
import json
import uuid

from .graders import response_format


def canonical_sha(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def prompt_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def completion_body(
    dataset_id, generation, model, messages, tools=None, cache_salt=None
):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": generation["max_tokens"],
        "temperature": generation["temperature"],
        "seed": generation["seed"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if dataset_id in ("hle", "frontier", "swe", "terminal"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if dataset_id in ("swe", "terminal"):
        body["tool_choice"] = "none"
        body["cache_salt"] = cache_salt or str(uuid.uuid4())
        if tools is not None:
            body["tools"] = tools
    return body


def judge_body(dataset_id, generation, model, messages):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": generation["judge_max_tokens"],
        "temperature": generation["temperature"],
        "seed": generation["seed"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    schema = response_format(dataset_id)
    if schema is not None:
        body["response_format"] = schema
    return body


def restored_messages(dataset_id, case, record):
    """Check a restored input row and return messages plus optional tools."""
    if record.get("case_id") != case["case_id"]:
        raise ValueError(f"input case_id does not match {case['case_id']}")
    expected_prompt = case.get("prompt_sha256")
    if expected_prompt:
        prompt = record.get("prompt")
        if not isinstance(prompt, str) or prompt_sha(prompt) != expected_prompt:
            raise ValueError(
                f"{case['case_id']}: prompt SHA256 does not match the profile"
            )
    expected_task = case.get("task_sha256")
    if expected_task and record.get("task_sha256") not in (None, expected_task):
        raise ValueError(f"{case['case_id']}: task SHA256 does not match the profile")
    if expected_task and "task_sha256" not in record:
        raise ValueError(f"{case['case_id']}: restored row is missing task_sha256")
    tools = None
    if dataset_id in ("swe", "terminal"):
        body = record.get("body")
        if not isinstance(body, dict):
            raise ValueError(f"{case['case_id']}: trace row requires a body object")
        if canonical_sha(body) != case["source_body_sha256"]:
            raise ValueError(f"{case['case_id']}: source body SHA256 does not match")
        messages = body.get("messages", record.get("messages"))
        tools = body.get("tools")
    else:
        messages = record.get("messages")
        if expected_prompt:
            messages = [{"role": "user", "content": record["prompt"]}]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{case['case_id']}: messages are required")
    return messages, tools
