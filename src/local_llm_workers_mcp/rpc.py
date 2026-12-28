"""MCP JSON-RPC 2.0 protocol definitions, bounded reply encoding, and stdio loop."""
from __future__ import annotations

import json
import sys
from typing import Any

from .manager import WorkerManager
from .security import _truncate

MAX_REQUEST_BYTES = 512_000
MAX_RESPONSE_BYTES = 512_000

MCP_TOOLS = [
    {
        "name": "worker_health",
        "description": "Check upstream OpenAI-compatible inference server health and active local worker slot usage.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "worker_spawn",
        "description": (
            "Spawn a bounded local LLM sub-agent against the configured OpenAI-compatible server. "
            "Use mode='audit' for read-only analysis, or mode='code' with explicit allowed_paths on a "
            "non-protected git worktree/branch for scoped edits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "description": "Short worker role (e.g. 'Parser Security Auditor')."},
                "task": {"type": "string", "description": "Clear, bounded task prompt and expected output format."},
                "workspace": {"type": "string", "description": "Absolute path to workspace directory."},
                "mode": {"type": "string", "enum": ["audit", "code"], "default": "audit"},
                "allowed_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Required in mode='code': relative file/dir paths the worker may edit.",
                },
                "verify_cmd": {
                    "type": "string",
                    "description": "Optional single verification command (no shell chaining) allowed in mode='code'.",
                },
                "max_turns": {"type": "integer", "default": 10, "description": "Max tool turns (1-20; default 10 audit, 14 code)."},
                "timeout_s": {"type": "integer", "default": 180, "description": "Wall-clock timeout seconds (10-900)."},
                "effort": {"type": "string", "enum": ["max", "xhigh", "high", "medium", "low"], "default": "high", "description": "Reasoning effort for reasoning-capable models (fixed per session to preserve KV cache)."},
                "model": {"type": "string", "description": "Optional model override (defaults to server --model)."},
                "allow_non_git_scratch": {"type": "boolean", "default": False},
            },
            "required": ["role", "task", "workspace"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    },
    {
        "name": "worker_followup",
        "description": (
            "Continue a finished worker in its existing warm KV-cache conversation with a follow-up "
            "instruction (e.g. fix a review finding or finish verification without re-reading files)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "worker_id": {"type": "string"},
                "message": {"type": "string", "description": "Follow-up prompt for the worker."},
                "extra_turns": {"type": "integer", "default": 6, "description": "Additional turns (1-20)."},
                "timeout_s": {"type": "integer", "default": 180, "description": "Wall-clock timeout seconds (10-900)."},
            },
            "required": ["worker_id", "message"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    },
    {
        "name": "worker_wait",
        "description": "Wait for one or more workers to finish and return their reports, traces, and diffs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "worker_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "timeout_s": {"type": "integer", "default": 180},
            },
            "required": ["worker_ids"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "worker_status",
        "description": "Check non-blocking status of one worker (or list all workers if omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {"worker_id": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
    },
    {
        "name": "worker_cancel",
        "description": "Cancel a running worker.",
        "inputSchema": {
            "type": "object",
            "properties": {"worker_id": {"type": "string"}},
            "required": ["worker_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
    },
]


def _rpc_error(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _encode_bounded_reply(reply: dict[str, Any], limit: int = MAX_RESPONSE_BYTES) -> str:
    encoded = json.dumps(reply, ensure_ascii=True)
    if len(encoded) <= limit:
        return encoded
    # Progressively trim bulky fields in tool content before failing over the wire cap.
    try:
        content = reply.get("result", {}).get("content", [])
        if content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
            doc = json.loads(content[0]["text"])
            if isinstance(doc, dict):
                items = doc.get("results") if isinstance(doc.get("results"), list) else [doc]
                for item in items:
                    if isinstance(item, dict):
                        if item.get("git_diff"):
                            item["git_diff"] = _truncate(str(item["git_diff"]), 4000, 1000)
                        if isinstance(item.get("tool_trace"), list):
                            item["tool_trace"] = item["tool_trace"][-5:]
                        if item.get("report"):
                            item["report"] = _truncate(str(item["report"]), 8000, 2000)
                content[0]["text"] = json.dumps(doc, ensure_ascii=True)
                encoded = json.dumps(reply, ensure_ascii=True)
                if len(encoded) <= limit:
                    return encoded
    except Exception:
        pass
    return json.dumps(_rpc_error(reply.get("id"), -32603, "response exceeds size limit"))


def handle_rpc(msg: dict[str, Any], manager: WorkerManager) -> dict[str, Any] | None:
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        proto = params.get("protocolVersion", "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "local-llm-workers-mcp", "version": "0.1.0"},
                "instructions": (
                    "Dispatch bounded parallel audit or scoped-code sub-agents onto a local "
                    "OpenAI-compatible LLM inference endpoint."
                ),
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method in ("resources/list", "resources/templates/list"):
        key = "resources" if method == "resources/list" else "resourceTemplates"
        return {"jsonrpc": "2.0", "id": rid, "result": {key: []}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "worker_health":
                doc = manager.health()
            elif name == "worker_spawn":
                doc = manager.spawn(args)
            elif name == "worker_followup":
                doc = manager.followup(args)
            elif name == "worker_wait":
                doc = manager.wait(args.get("worker_ids", []), args.get("timeout_s", 180))
            elif name == "worker_status":
                doc = manager.status(args.get("worker_id"))
            elif name == "worker_cancel":
                doc = manager.cancel(str(args.get("worker_id", "")))
            else:
                return _rpc_error(rid, -32602, f"unknown tool: {name}")
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(doc, ensure_ascii=True)}],
                    "isError": False,
                },
            }
        except ValueError as exc:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
        except Exception as exc:
            return _rpc_error(rid, -32603, f"internal error: {exc}")
    if rid is None:
        return None
    return _rpc_error(rid, -32601, f"unknown method: {method}")


def serve_stdio(manager: WorkerManager, stdin_buf: Any = None, stdout_stream: Any = None) -> int:
    in_buf = stdin_buf if stdin_buf is not None else sys.stdin.buffer
    out_stream = stdout_stream if stdout_stream is not None else sys.stdout
    while True:
        line = in_buf.readline(MAX_REQUEST_BYTES + 1)
        if not line:
            return 0
        if len(line) > MAX_REQUEST_BYTES:
            # Drain the remainder of the oversized line without terminating the MCP server.
            while not line.endswith(b"\n"):
                chunk = in_buf.readline(MAX_REQUEST_BYTES)
                if not chunk:
                    break
                line = chunk
            print(json.dumps(_rpc_error(None, -32600, "request exceeds size limit")), file=out_stream, flush=True)
            continue
        if not line.strip():
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except Exception:
            print(json.dumps(_rpc_error(None, -32700, "invalid JSON")), file=out_stream, flush=True)
            continue
        reply = handle_rpc(msg, manager)
        if reply is not None:
            print(_encode_bounded_reply(reply), file=out_stream, flush=True)
