"""OpenAI-compatible Server-Sent Events (SSE) stream parser."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

STREAM_IDLE_TIMEOUT_S = 180.0


def _parse_sse_stream(
    lines: Any,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Assemble OpenAI-compatible SSE chunks (content, reasoning_content, tool_calls, usage)."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}

    for raw_line in lines:
        if cancel_event is not None and cancel_event.is_set():
            break
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("stream exceeded worker deadline")
        line = (
            raw_line.decode("utf-8", errors="replace").strip()
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line).strip()
        )
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk.get("error"), dict):
            err = chunk["error"]
            msg = err.get("message") or str(err)
            raise RuntimeError(f"upstream stream error: {msg}")
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            finish_reason = c0["finish_reason"]
        delta = c0.get("delta") or {}
        if delta.get("content"):
            content_parts.append(delta["content"])
        if delta.get("reasoning_content"):
            reasoning_parts.append(delta["reasoning_content"])
        for tc_delta in delta.get("tool_calls") or []:
            idx = int(tc_delta.get("index", 0))
            entry = tool_calls_by_idx.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc_delta.get("id"):
                entry["id"] = tc_delta["id"]
            if tc_delta.get("type"):
                entry["type"] = tc_delta["type"]
            fn = tc_delta.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "choices": [{"message": msg, "finish_reason": finish_reason}],
        "usage": usage,
    }
