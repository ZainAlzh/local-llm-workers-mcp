#!/usr/bin/env python3
"""Zero-dependency stdio MCP server for bounded local OpenAI-compatible LLM workers.

Public facade & CLI entrypoint re-exporting all server primitives from focused
submodules (`policy`, `security`, `sse`, `tools`, `manager`, `rpc`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from .manager import (
    DEFAULT_BASE_URL,
    DEFAULT_EFFORT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PROFILE,
    MAX_CONCURRENT_WORKERS,
    MAX_RETAINED_WORKERS,
    MAX_TIMEOUT_LIMIT,
    MAX_TURNS_LIMIT,
    VALID_EFFORTS,
    WorkerManager,
    WorkerState,
)
from .policy import NoOpPolicy, PolicyHook, RulePolicy
from .rpc import (
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    MCP_TOOLS,
    _encode_bounded_reply,
    _rpc_error,
    handle_rpc,
    serve_stdio,
)
from .security import (
    BLOCKED_FILE_SUFFIXES,
    BLOCKED_FILENAMES,
    BLOCKED_PATH_PARTS,
    BLOCKED_PATH_SUBSTRINGS,
    DEFAULT_PROTECTED_BRANCHES,
    FORBIDDEN_VERIFY_PATTERNS,
    MAX_READ_BYTES,
    MAX_TOOL_OUTPUT_CHARS,
    SHELL_INTERPRETERS,
    _atomic_write_text,
    _git_branch,
    _git_diff_summary,
    _is_blocked_path,
    _path_in_allowlist,
    _paths_overlap,
    _pid_is_alive,
    _resolve_workspace_path,
    _truncate,
    _validate_verify_cmd,
)
from .sse import STREAM_IDLE_TIMEOUT_S, _parse_sse_stream
from .tools import (
    CODE_EXTRA_TOOLS,
    MAX_PARALLEL_TOOLS,
    READ_TOOLS,
    READONLY_TOOLS,
    VERIFY_TOOL,
    _summarize_tool_args,
    exec_tool,
    search_python,
)

__all__ = [
    "MCP_TOOLS",
    "NoOpPolicy",
    "PolicyHook",
    "RulePolicy",
    "WorkerManager",
    "WorkerState",
    "handle_rpc",
    "main",
    "serve_stdio",
]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="local-llm-workers-mcp",
        description="Zero-dependency stdio MCP server for bounded local OpenAI-compatible LLM workers.",
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible inference base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Default model ID")
    ap.add_argument("--profile", choices=["openai", "deepseek"], default=DEFAULT_PROFILE, help="Payload profile")
    ap.add_argument("--policy-file", type=Path, default=None, help="Optional JSON RulePolicy file")
    ap.add_argument("--max-workers", type=int, default=MAX_CONCURRENT_WORKERS, help="Max concurrent workers")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max output tokens per turn")
    ap.add_argument("--state-dir", type=Path, default=None, help="Optional worker metadata snapshot directory")
    a = ap.parse_args(argv)

    policy: PolicyHook = RulePolicy.from_json(a.policy_file) if a.policy_file else NoOpPolicy()
    extra_hdrs_raw = os.environ.get("LOCAL_LLM_EXTRA_HEADERS", "").strip()
    extra_headers = json.loads(extra_hdrs_raw) if extra_hdrs_raw else {}
    manager = WorkerManager(
        base_url=a.base_url,
        default_model=a.model,
        profile=a.profile,
        policy=policy,
        extra_headers=extra_headers,
        max_workers=a.max_workers,
        max_tokens=a.max_tokens,
        state_dir=a.state_dir,
    )
    return serve_stdio(manager)


if __name__ == "__main__":
    raise SystemExit(main())
