#!/usr/bin/env python3
"""Zero-dependency stdio MCP server for bounded local OpenAI-compatible LLM workers.

Spawns guardrailed parallel sub-agents against any local OpenAI-compatible inference
server (vLLM, llama.cpp, SGLang, spark-router, Ollama):
- `audit` (default): strictly read-only repo inspection (list_files, read_file,
  search_code, git_info). Zero write or shell tools.
- `code`: scoped implementation inside an explicit `allowed_paths` allowlist on a
  non-protected git branch, with concurrent path-overlap rejection, optional single-command
  `verify_cmd` (`shell=False`), and automatic unified `git diff` reporting.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .policy import NoOpPolicy, PolicyHook, RulePolicy

DEFAULT_BASE_URL = os.environ.get("LOCAL_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8100"
DEFAULT_MODEL = os.environ.get("LOCAL_LLM_MODEL", "default-model")
DEFAULT_PROFILE = os.environ.get("LOCAL_LLM_PROFILE", "openai").strip().lower() or "openai"
READONLY_TOOLS = frozenset({"list_files", "read_file", "search_code", "git_info"})
MAX_PARALLEL_TOOLS = 8

VALID_EFFORTS = ("max", "xhigh", "high", "medium", "low")
DEFAULT_EFFORT = "high"
DEFAULT_MAX_TOKENS = int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "16384"))
STREAM_IDLE_TIMEOUT_S = 180.0
MAX_RETAINED_WORKERS = 20
MAX_CONCURRENT_WORKERS = 10
MAX_TURNS_LIMIT = 20
MAX_TIMEOUT_LIMIT = 900
MAX_READ_BYTES = 24_000
MAX_TOOL_OUTPUT_CHARS = 18_000
MAX_REQUEST_BYTES = 512_000
MAX_RESPONSE_BYTES = 512_000
DEFAULT_PROTECTED_BRANCHES = frozenset({"main", "master", "HEAD"})

BLOCKED_PATH_PARTS = {
    ".git",
    ".secrets",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
}
BLOCKED_PATH_SUBSTRINGS = (
    "/.secrets/",
    "/.ssh/",
    "/.aws/",
    "/.gnupg/",
)
BLOCKED_FILE_SUFFIXES = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".parquet",
    ".npz",
    ".npy",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".h5",
    ".db",
    ".sqlite",
    ".sqlite3",
}
BLOCKED_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
}

FORBIDDEN_VERIFY_PATTERNS = (
    "rm -rf",
    "rm -fr",
    "git reset",
    "git clean",
    "git push",
    "sudo ",
    "systemctl",
    "curl ",
    "wget ",
    "ssh ",
    "scp ",
    "rsync ",
    "> /",
    "chmod ",
    "chown ",
)
SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "cmd", "cmd.exe", "powershell"})


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS, tail_chars: int = 3000) -> str:
    """Head+tail pruning so tracebacks and final test summaries at the tail survive."""
    if len(text) <= limit:
        return text
    tail = min(tail_chars, max(0, limit // 3))
    head = max(0, limit - tail)
    omitted = len(text) - head - tail
    if tail <= 0:
        return text[:head] + f"\n... [pruned {omitted} chars]"
    return text[:head] + f"\n... [pruned {omitted} middle chars] ...\n" + text[-tail:]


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


def _is_blocked_path(resolved: Path, workspace: Path) -> str | None:
    s = str(resolved)
    for sub in BLOCKED_PATH_SUBSTRINGS:
        if sub in s:
            return f"blocked path segment: {sub}"
    try:
        rel = resolved.relative_to(workspace)
    except ValueError:
        return "path escapes workspace"
    for part in rel.parts:
        if part in BLOCKED_PATH_PARTS:
            return f"blocked directory: {part}"
    name = resolved.name.lower()
    if name in BLOCKED_FILENAMES or name.startswith(".env."):
        return f"blocked sensitive file: {resolved.name}"
    if resolved.suffix.lower() in BLOCKED_FILE_SUFFIXES:
        return f"blocked binary/data/secret extension: {resolved.suffix}"
    return None


def _resolve_workspace_path(
    workspace: Path,
    rel_path: str,
    *,
    policy: PolicyHook | None = None,
    is_write: bool = False,
    content: str = "",
) -> tuple[Path | None, str | None]:
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None, "path must be a non-empty relative path"
    raw = rel_path.strip()
    for sub in BLOCKED_PATH_SUBSTRINGS:
        if sub in raw:
            return None, f"blocked path segment: {sub}"
    candidate = (workspace / raw).resolve()
    err = _is_blocked_path(candidate, workspace)
    if err:
        return None, err
    if policy is not None:
        verdict = policy.check_file(candidate, workspace, is_write=is_write, content=content)
        if verdict is not None:
            return None, f"policy ({verdict[0]}): {verdict[1]}"
    return candidate, None


def _path_in_allowlist(resolved: Path, allowed_resolved: list[Path]) -> bool:
    for allow in allowed_resolved:
        if resolved == allow:
            return True
        try:
            resolved.relative_to(allow)
            return True
        except ValueError:
            continue
    return False


def _git_branch(workspace: Path) -> str | None:
    for cmd in (
        ["git", "-C", str(workspace), "symbolic-ref", "--short", "HEAD"],
        ["git", "-C", str(workspace), "rev-parse", "--abbrev-ref", "HEAD"],
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass
    return None


def _git_diff_summary(workspace: Path, allowed_paths: list[str] | None = None) -> tuple[list[str], str]:
    path_args = ["--", *allowed_paths] if allowed_paths else []
    try:
        status = subprocess.run(
            ["git", "-C", str(workspace), "status", "--porcelain", *path_args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        changed = [line[3:].strip() for line in status.stdout.splitlines() if len(line) >= 4]
        diff = subprocess.run(
            ["git", "-C", str(workspace), "diff", "--no-color", *path_args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return changed, _truncate(diff.stdout, 16_000)
    except Exception as exc:
        return [], f"[git diff unavailable: {exc}]"


def _paths_overlap(paths_a: list[Path], paths_b: list[Path]) -> bool:
    for a in paths_a:
        for b in paths_b:
            if a == b:
                return True
            try:
                a.relative_to(b)
                return True
            except ValueError:
                pass
            try:
                b.relative_to(a)
                return True
            except ValueError:
                pass
    return False


def _validate_verify_cmd(
    cmd: str,
    workspace: Path | None = None,
    *,
    policy: PolicyHook | None = None,
) -> str | None:
    if any(ch in cmd for ch in ("\n", "\r")):
        return "verify_cmd must be a single line"
    if any(tok in cmd for tok in (";", "&&", "||", "|", "`", "$(")):
        return "verify_cmd must be a single command without shell chaining/pipes"
    try:
        argv = shlex.split(cmd)
    except ValueError as exc:
        return f"verify_cmd failed shell tokenization: {exc}"
    if not argv:
        return "verify_cmd must not be empty"
    normalized = " ".join(argv).lower()
    for pat in FORBIDDEN_VERIFY_PATTERNS:
        if pat in normalized:
            return f"verify_cmd contains forbidden pattern: {pat!r}"
    exe = Path(argv[0]).name.lower()
    if exe in SHELL_INTERPRETERS and any(tok in ("-c", "-lc", "/c") for tok in argv[1:]):
        return f"verify_cmd cannot invoke shell wrapper {exe!r} with -c"
    if policy is not None:
        verdict = policy.check_command(cmd, workspace or Path.cwd())
        if verdict is not None:
            return f"verify_cmd blocked by policy ({verdict[0]}): {verdict[1]}"
    return None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _atomic_write_text(fp: Path, content: str) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(f".{fp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, fp)


READ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories under a relative path in the workspace (max 200 entries).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (use '.' for workspace root)."},
                    "max_depth": {"type": "integer", "description": "Max directory depth (1-4, default 2)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the workspace with 1-based line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside workspace."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 199)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search text/regex across the workspace (ripgrep if available, else Python regex; max 50 matches).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                    "path": {"type": "string", "description": "Optional relative subpath to narrow search (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_info",
            "description": "Read-only git inspection: status, diff, or recent log.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "diff", "log"]},
                    "path": {"type": "string", "description": "Optional relative path filter."},
                },
                "required": ["action"],
            },
        },
    },
]

CODE_EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact target text in an allowed file. Pass either (target, replacement) for one edit "
                "or edits=[{target, replacement}, ...] to apply multiple non-overlapping edits atomically in one turn."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside allowed_paths."},
                    "target": {"type": "string", "description": "Exact existing text to replace (non-empty, must occur once)."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                    "edits": {
                        "type": "array",
                        "description": "Optional list of {target, replacement} edits to apply in one call.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside allowed_paths.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside allowed_paths."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
]

VERIFY_TOOL = {
    "type": "function",
    "function": {
        "name": "run_verify",
        "description": "Run the lead-approved single verification command for this task (shell=False).",
        "parameters": {"type": "object", "properties": {}},
    },
}


@dataclass
class WorkerState:
    worker_id: str
    role: str
    mode: str
    model: str
    workspace: Path
    task: str
    allowed_paths: list[str]
    allowed_resolved: list[Path]
    max_turns: int
    timeout_s: int
    verify_cmd: str | None
    effort: str = DEFAULT_EFFORT
    status: str = "running"  # running | completed | failed | cancelled | timeout
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    turns_used: int = 0
    active_tool: str | None = None
    active_tool_summary: str | None = None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    report: str = ""
    error: str | None = None
    changed_files: list[str] = field(default_factory=list)
    git_diff: str = ""
    last_verify_exit_code: int | None = None
    usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    )
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    def summary(self, include_result: bool = False) -> dict[str, Any]:
        elapsed = round((self.finished_at or time.time()) - self.created_at, 2)
        out: dict[str, Any] = {
            "worker_id": self.worker_id,
            "role": self.role,
            "mode": self.mode,
            "model": self.model,
            "effort": self.effort,
            "workspace": str(self.workspace),
            "status": self.status,
            "turns_used": self.turns_used,
            "max_turns": self.max_turns,
            "elapsed_s": elapsed,
            "tool_calls": len(self.tool_trace),
            "usage": dict(self.usage),
        }
        if include_result:
            out["report"] = self.report
            out["error"] = self.error
            out["tool_trace"] = list(self.tool_trace[-30:])
            if self.mode == "code":
                out["changed_files"] = list(self.changed_files)
                out["git_diff"] = self.git_diff
                out["last_verify_exit_code"] = self.last_verify_exit_code
        return out


def _summarize_tool_args(raw_args: str) -> str | None:
    try:
        obj = json.loads(raw_args) if raw_args else {}
        if isinstance(obj, dict):
            for k in ("path", "file_path", "pattern", "query", "action"):
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()[:120]
    except Exception:
        pass
    return None


class WorkerManager:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        default_model: str = DEFAULT_MODEL,
        profile: str = DEFAULT_PROFILE,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        policy: PolicyHook | None = None,
        protected_branches: Sequence[str] | None = None,
        max_workers: int = MAX_CONCURRENT_WORKERS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        state_dir: Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.profile = profile.strip().lower() or "openai"
        self.api_key = api_key if api_key is not None else os.environ.get("LOCAL_LLM_API_KEY", "").strip()
        self.extra_headers = dict(extra_headers or {})
        self.policy: PolicyHook = policy if policy is not None else NoOpPolicy()
        env_branches = os.environ.get("LOCAL_LLM_PROTECTED_BRANCHES", "").strip()
        if protected_branches is not None:
            self.protected_branches = frozenset(protected_branches)
        elif env_branches:
            self.protected_branches = frozenset(b.strip() for b in env_branches.split(",") if b.strip())
        else:
            self.protected_branches = DEFAULT_PROTECTED_BRANCHES
        self.max_workers = max(1, int(max_workers))
        self.max_tokens = max(256, int(max_tokens))

        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._workers: dict[str, WorkerState] = {}
        self._state_dir = state_dir
        self._state_file = (self._state_dir / f"pid-{os.getpid()}.json") if self._state_dir is not None else None
        if self._state_dir is not None:
            self._prune_stale_state_files()
            atexit.register(self._flush_state_safe, True)

    def _prune_stale_state_files(self) -> None:
        if self._state_dir is None or not self._state_dir.is_dir():
            return
        cutoff = time.time() - 86_400
        for fp in self._state_dir.glob("pid-*.json"):
            if fp == self._state_file:
                continue
            try:
                st = fp.stat()
                if st.st_mtime < cutoff:
                    pid_str = fp.stem.removeprefix("pid-")
                    if pid_str.isdigit() and not _pid_is_alive(int(pid_str)):
                        fp.unlink(missing_ok=True)
            except OSError:
                pass

    def _flush_state_safe(self, exiting: bool = False) -> None:
        """Best-effort atomic JSON snapshot of active worker metadata for external monitors."""
        if self._state_dir is None or self._state_file is None:
            return
        try:
            with self._flush_lock:
                with self._lock:
                    workers_payload = []
                    for w in self._workers.values():
                        first_line = (w.task.splitlines()[0] if w.task else "").strip()[:140]
                        workers_payload.append({
                            "worker_id": w.worker_id,
                            "role": w.role,
                            "task_preview": first_line,
                            "mode": w.mode,
                            "model": w.model,
                            "effort": w.effort,
                            "workspace": str(w.workspace),
                            "status": "cancelled" if (exiting and w.status == "running") else w.status,
                            "turns_used": w.turns_used,
                            "max_turns": w.max_turns,
                            "active_tool": None if exiting else w.active_tool,
                            "active_tool_summary": None if exiting else w.active_tool_summary,
                            "error": w.error,
                            "usage": dict(w.usage),
                            "created_at": w.created_at,
                            "updated_at": time.time() if exiting else w.updated_at,
                            "finished_at": time.time() if (exiting and w.finished_at is None) else w.finished_at,
                        })
                if not workers_payload:
                    if exiting and self._state_file.exists():
                        self._state_file.unlink(missing_ok=True)
                    return
                self._state_dir.mkdir(parents=True, exist_ok=True)
                doc = {"pid": os.getpid(), "updated_at": time.time(), "workers": workers_payload}
                tmp = self._state_dir / f".pid-{os.getpid()}-{threading.get_ident()}.json.tmp"
                tmp.write_text(json.dumps(doc), encoding="utf-8")
                os.replace(tmp, self._state_file)
        except OSError:
            pass

    def health(self) -> dict[str, Any]:
        with self._lock:
            active = sum(1 for w in self._workers.values() if w.status == "running")
            total = len(self._workers)
        try:
            headers: dict[str, str] = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            req = urllib.request.Request(f"{self.base_url}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=5) as resp:
                upstream = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            upstream = {"ok": False, "error": str(exc)}
        return {
            "base_url": self.base_url,
            "upstream": upstream,
            "active_workers": active,
            "max_concurrent_workers": self.max_workers,
            "total_workers_spawned": total,
        }

    def spawn(self, args: dict[str, Any]) -> dict[str, Any]:
        role = str(args.get("role", "")).strip()
        task = str(args.get("task", "")).strip()
        ws_raw = str(args.get("workspace", "")).strip()
        mode = str(args.get("mode", "audit")).strip().lower()
        raw_model = str(args.get("model", "")).strip()
        model = raw_model or self.default_model
        effort = str(args.get("effort", DEFAULT_EFFORT)).strip().lower() or DEFAULT_EFFORT
        if effort not in VALID_EFFORTS:
            raise ValueError(f"effort must be one of {VALID_EFFORTS}")
        default_turns = 14 if mode == "code" else 10
        max_turns = int(args.get("max_turns", default_turns))
        timeout_s = int(args.get("timeout_s", 180))
        verify_cmd = args.get("verify_cmd")
        allowed_paths = args.get("allowed_paths") or []
        allow_non_git_scratch = bool(args.get("allow_non_git_scratch", False))

        if not role or not task or not ws_raw:
            raise ValueError("role, task, and workspace are required")
        if mode not in ("audit", "code"):
            raise ValueError("mode must be 'audit' or 'code'")
        if not (1 <= max_turns <= MAX_TURNS_LIMIT):
            raise ValueError(f"max_turns must be between 1 and {MAX_TURNS_LIMIT}")
        if not (10 <= timeout_s <= MAX_TIMEOUT_LIMIT):
            raise ValueError(f"timeout_s must be between 10 and {MAX_TIMEOUT_LIMIT}")

        workspace = Path(ws_raw).expanduser().resolve()
        if not workspace.is_dir():
            raise ValueError(f"workspace does not exist or is not a directory: {workspace}")
        for raw_check in (ws_raw, str(workspace)):
            for sub in BLOCKED_PATH_SUBSTRINGS:
                if sub in raw_check:
                    raise ValueError(f"workspace is in a blocked location: {sub}")

        allowed_resolved: list[Path] = []
        if mode == "code":
            branch = _git_branch(workspace)
            if branch is None:
                if not allow_non_git_scratch:
                    raise ValueError("code mode requires a git worktree/branch (or allow_non_git_scratch=true)")
            elif branch in self.protected_branches:
                raise ValueError(
                    f"code mode refuses protected branch '{branch}'; pass an isolated worktree/topic branch"
                )
            if not isinstance(allowed_paths, list) or not allowed_paths:
                raise ValueError("code mode requires a non-empty allowed_paths list")
            for raw_p in allowed_paths:
                rp, err = _resolve_workspace_path(workspace, str(raw_p), policy=self.policy, is_write=True)
                if err or rp is None:
                    raise ValueError(f"invalid allowed_paths entry {raw_p!r}: {err}")
                allowed_resolved.append(rp)
            if verify_cmd is not None:
                verify_cmd = str(verify_cmd).strip()
                if verify_cmd:
                    verr = _validate_verify_cmd(verify_cmd, workspace, policy=self.policy)
                    if verr:
                        raise ValueError(verr)
                else:
                    verify_cmd = None
        else:
            verify_cmd = None

        with self._lock:
            active = sum(1 for w in self._workers.values() if w.status == "running")
            if active >= self.max_workers:
                raise ValueError(f"at capacity: {active}/{self.max_workers} workers running")
            if mode == "code":
                for existing in self._workers.values():
                    if existing.status == "running" and existing.mode == "code" and _paths_overlap(
                        allowed_resolved, existing.allowed_resolved
                    ):
                        raise ValueError(
                            f"allowed_paths overlap with running code worker {existing.worker_id} "
                            f"({existing.allowed_paths})"
                        )
            wid = f"wrk-{uuid.uuid4().hex[:8]}"
            state = WorkerState(
                worker_id=wid,
                role=role,
                mode=mode,
                model=model,
                workspace=workspace,
                task=task,
                allowed_paths=[str(p) for p in allowed_paths],
                allowed_resolved=allowed_resolved,
                max_turns=max_turns,
                timeout_s=timeout_s,
                verify_cmd=verify_cmd,
                effort=effort,
            )
            self._workers[wid] = state
            self._prune_old_workers_locked()
            summary = state.summary(include_result=False)
        self._flush_state_safe()

        t = threading.Thread(target=self._run_worker, args=(state,), daemon=True, name=wid)
        state.thread = t
        t.start()
        return summary

    def _prune_old_workers_locked(self) -> None:
        finished = [
            (w.finished_at or w.created_at, wid)
            for wid, w in self._workers.items()
            if w.status != "running"
        ]
        if len(finished) <= MAX_RETAINED_WORKERS:
            return
        finished.sort()
        for _, wid in finished[: len(finished) - MAX_RETAINED_WORKERS]:
            self._workers.pop(wid, None)

    def followup(self, args: dict[str, Any]) -> dict[str, Any]:
        worker_id = str(args.get("worker_id", "")).strip()
        message = str(args.get("message", "")).strip()
        extra_turns = int(args.get("extra_turns", 6))
        timeout_s = int(args.get("timeout_s", 180))
        if not worker_id or not message:
            raise ValueError("worker_id and message are required")
        if not (1 <= extra_turns <= MAX_TURNS_LIMIT):
            raise ValueError(f"extra_turns must be between 1 and {MAX_TURNS_LIMIT}")
        if not (10 <= timeout_s <= MAX_TIMEOUT_LIMIT):
            raise ValueError(f"timeout_s must be between 10 and {MAX_TIMEOUT_LIMIT}")

        with self._lock:
            state = self._workers.get(worker_id)
            if not state:
                raise ValueError(f"unknown worker_id: {worker_id}")
            if state.status == "running" or (state.thread is not None and state.thread.is_alive()):
                raise ValueError(f"worker {worker_id} is still running or winding down")
            if not state.messages:
                raise ValueError(f"worker {worker_id} has no retained conversation history")
            active = sum(1 for w in self._workers.values() if w.status == "running")
            if active >= self.max_workers:
                raise ValueError(f"at capacity: {active}/{self.max_workers} workers running")
            state.messages.append({"role": "user", "content": message})
            state.max_turns = state.turns_used + extra_turns
            state.timeout_s = timeout_s
            state.status = "running"
            state.error = None
            state.finished_at = None
            state.updated_at = time.time()
            state.active_tool = None
            state.active_tool_summary = None
            state.cancel_event.clear()
            state.done_event.clear()
            summary = state.summary(include_result=False)
        self._flush_state_safe()

        t = threading.Thread(target=self._run_worker, args=(state,), daemon=True, name=f"{worker_id}-fu")
        state.thread = t
        t.start()
        return summary

    def status(self, worker_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if worker_id:
                w = self._workers.get(worker_id)
                if not w:
                    raise ValueError(f"unknown worker_id: {worker_id}")
                return w.summary(include_result=(w.status != "running"))
            return {"workers": [w.summary(include_result=False) for w in self._workers.values()]}

    def wait(self, worker_ids: list[str], timeout_s: int = 180) -> dict[str, Any]:
        if not isinstance(worker_ids, list) or not worker_ids:
            raise ValueError("worker_ids must be a non-empty list")
        timeout_s = max(1, min(int(timeout_s), MAX_TIMEOUT_LIMIT))
        with self._lock:
            targets = []
            for wid in worker_ids:
                w = self._workers.get(str(wid))
                if not w:
                    raise ValueError(f"unknown worker_id: {wid}")
                targets.append(w)

        deadline = time.monotonic() + timeout_s
        for w in targets:
            rem = max(0.0, deadline - time.monotonic())
            w.done_event.wait(timeout=rem)

        with self._lock:
            return {
                "all_done": all(w.done_event.is_set() for w in targets),
                "results": [w.summary(include_result=True) for w in targets],
            }

    def cancel(self, worker_id: str) -> dict[str, Any]:
        with self._lock:
            w = self._workers.get(worker_id)
            if not w:
                raise ValueError(f"unknown worker_id: {worker_id}")
            w.cancel_event.set()
            if w.status == "running":
                w.status = "cancelled"
                w.finished_at = time.time()
                w.updated_at = w.finished_at
                w.active_tool = None
                w.active_tool_summary = None
                w.done_event.set()
            summary = w.summary(include_result=True)
        self._flush_state_safe()
        return summary

    def _build_system_prompt(self, state: WorkerState) -> str:
        lines = [
            f"You are a focused local LLM sub-agent acting as: {state.role}.",
            f"Workspace: {state.workspace}",
            f"Mode: {state.mode.upper()}.",
            "Rules:",
            "- Stay strictly within the assigned task. Do NOT go on tangents or inspect unrelated files.",
            "- Cite exact file paths and line numbers for every factual claim.",
            "- Never invent file contents, metrics, or test outcomes.",
            "- Keep your final response crisp, structured, and directly actionable for the lead agent.",
        ]
        for rule in self.policy.extra_system_rules(state.workspace):
            lines.append(f"- POLICY: {rule}")
        if state.mode == "audit":
            lines.append("- You are READ-ONLY. Inspect only what you need, then deliver your audit.")
        else:
            lines.append(
                f"- You may ONLY modify files inside allowed_paths: {state.allowed_paths}. "
                "Do not refactor unrelated code. Keep diffs minimal and clean."
            )
            if state.verify_cmd:
                lines.append(f"- After editing, call `run_verify` to run: `{state.verify_cmd}`.")
        return "\n".join(lines)

    def _search_python(self, state: WorkerState, target: Path, pattern: str) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"error: invalid regex pattern: {exc}"
        matches: list[str] = []
        files_to_scan = [target] if target.is_file() else []
        if target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in BLOCKED_PATH_PARTS and not d.startswith("."))
                rp = Path(root)
                for f in sorted(files):
                    files_to_scan.append(rp / f)
        for fp in files_to_scan:
            resolved = fp.resolve()
            if (
                _is_blocked_path(resolved, state.workspace) is not None
                or self.policy.check_file(resolved, state.workspace, is_write=False) is not None
            ):
                continue
            try:
                raw = resolved.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                rel = resolved.relative_to(state.workspace).as_posix()
                per_file = 0
                for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        matches.append(f"{rel}:{lineno}:{line}")
                        per_file += 1
                        if len(matches) >= 50:
                            return _truncate("\n".join(matches))
                        if per_file >= 10:
                            break
            except OSError:
                continue
        return _truncate("\n".join(matches)) if matches else "(no matches)"

    def _exec_tool(self, state: WorkerState, name: str, raw_args: str) -> str:
        try:
            args = json.loads(raw_args) if raw_args else {}
            if not isinstance(args, dict):
                return "error: tool arguments must be a JSON object"
        except json.JSONDecodeError as exc:
            return f"error: invalid JSON tool arguments: {exc}"

        if name == "list_files":
            rel = str(args.get("path", ".")).strip() or "."
            depth = max(1, min(int(args.get("max_depth", 2)), 4))
            target, err = _resolve_workspace_path(state.workspace, rel, policy=self.policy)
            if err or target is None:
                return f"error: {err}"
            if not target.is_dir():
                return f"error: not a directory: {rel}"
            entries: list[str] = []
            base_depth = len(target.parts)
            for root, dirs, files in os.walk(target):
                rp = Path(root)
                cur_depth = len(rp.parts) - base_depth
                dirs[:] = sorted(d for d in dirs if d not in BLOCKED_PATH_PARTS and not d.startswith("."))
                if cur_depth >= depth:
                    dirs[:] = []
                for f in sorted(files):
                    fp = rp / f
                    resolved_fp = fp.resolve()
                    if (
                        _is_blocked_path(resolved_fp, state.workspace) is None
                        and self.policy.check_file(resolved_fp, state.workspace, is_write=False) is None
                    ):
                        entries.append(fp.relative_to(state.workspace).as_posix())
                        if len(entries) >= 200:
                            entries.append("... [capped at 200 entries]")
                            return "\n".join(entries)
            return "\n".join(entries) if entries else "(empty directory)"

        if name == "read_file":
            rel = str(args.get("path", "")).strip()
            target, err = _resolve_workspace_path(state.workspace, rel, policy=self.policy)
            if err or target is None:
                return f"error: {err}"
            if not target.is_file():
                return f"error: file not found: {rel}"
            start = max(1, int(args.get("start_line", 1)))
            end = max(start, int(args.get("end_line", start + 199)))
            try:
                raw = target.read_bytes()
                if b"\x00" in raw[:4096]:
                    return "error: binary file refused"
                lines = raw.decode("utf-8", errors="replace").splitlines()
            except OSError as exc:
                return f"error: failed to read {rel}: {exc}"
            total = len(lines)
            sliced = lines[start - 1 : min(end, total)]
            out_lines = [f"File: {rel} (showing lines {start}-{min(end, total)} of {total})"]
            used = 0
            for idx, line in enumerate(sliced, start=start):
                entry = f"{idx}: {line}"
                used += len(entry) + 1
                if used > MAX_READ_BYTES:
                    out_lines.append("... [truncated at byte limit; request a narrower line range]")
                    break
                out_lines.append(entry)
            return "\n".join(out_lines)

        if name == "search_code":
            pattern = str(args.get("pattern", "")).strip()
            if not pattern:
                return "error: pattern is required"
            rel = str(args.get("path", ".")).strip() or "."
            target, err = _resolve_workspace_path(state.workspace, rel, policy=self.policy)
            if err or target is None:
                return f"error: {err}"
            if shutil.which("rg") is None:
                return self._search_python(state, target, pattern)
            cmd = [
                "rg", "-n", "--no-heading", "--max-count", "10",
                "--glob", "!.git/**", "--glob", "!*.parquet", "--glob", "!*.safetensors",
                "--", pattern, str(target),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
                if proc.returncode == 2:
                    return f"error: invalid search pattern: {(proc.stderr or '').strip()}"
                ws_prefix = str(state.workspace) + "/"
                cleaned: list[str] = []
                for ln in proc.stdout.splitlines():
                    rel_ln = ln.replace(ws_prefix, "", 1)
                    hit_file = rel_ln.split(":", 1)[0]
                    hit_path = (state.workspace / hit_file).resolve()
                    if (
                        _is_blocked_path(hit_path, state.workspace) is not None
                        or self.policy.check_file(hit_path, state.workspace, is_write=False) is not None
                    ):
                        continue
                    cleaned.append(rel_ln)
                    if len(cleaned) >= 50:
                        break
                if not cleaned:
                    return "(no matches)"
                return _truncate("\n".join(cleaned))
            except Exception as exc:
                return f"error: search failed: {exc}"

        if name == "git_info":
            action = str(args.get("action", "")).strip()
            rel = args.get("path")
            git_cmd = ["git", "-C", str(state.workspace)]
            if action == "status":
                git_cmd += ["status", "--short", "--branch"]
            elif action == "diff":
                git_cmd += ["diff", "--stat"]
            elif action == "log":
                git_cmd += ["log", "-n", "10", "--oneline"]
            else:
                return "error: action must be status, diff, or log"
            if rel:
                target, err = _resolve_workspace_path(state.workspace, str(rel), policy=self.policy)
                if err or target is None:
                    return f"error: {err}"
                git_cmd += ["--", str(target.relative_to(state.workspace))]
            try:
                proc = subprocess.run(git_cmd, capture_output=True, text=True, timeout=10, check=False)
                return _truncate(proc.stdout.strip() or proc.stderr.strip() or "(empty)")
            except Exception as exc:
                return f"error: git_info failed: {exc}"

        if state.mode != "code":
            return f"error: tool '{name}' is disabled in audit (read-only) mode"

        if name == "edit_file":
            rel = str(args.get("path", "")).strip()
            fp, err = _resolve_workspace_path(state.workspace, rel, policy=self.policy, is_write=True)
            if err or fp is None:
                return f"error: {err}"
            if not _path_in_allowlist(fp, state.allowed_resolved):
                return f"error: {rel} is outside allowed_paths {state.allowed_paths}"
            if not fp.is_file():
                return f"error: file not found: {rel}"
            raw_edits = args.get("edits")
            if raw_edits is not None:
                if not isinstance(raw_edits, list) or not raw_edits:
                    return "error: edits must be a non-empty list of {target, replacement}"
                pairs = []
                for idx, item in enumerate(raw_edits):
                    if not isinstance(item, dict) or not isinstance(item.get("target"), str) or not isinstance(item.get("replacement"), str):
                        return f"error: edits[{idx}] requires string target and replacement"
                    if not item["target"]:
                        return f"error: edits[{idx}] target must be non-empty"
                    pairs.append((item["target"], item["replacement"]))
            else:
                target_str = args.get("target")
                replacement = args.get("replacement")
                if not isinstance(target_str, str) or not isinstance(replacement, str):
                    return "error: provide (target, replacement) or edits=[...]"
                if not target_str:
                    return "error: target must be non-empty"
                pairs = [(target_str, replacement)]
            content = fp.read_text(encoding="utf-8")
            updated = content
            for idx, (t_str, r_str) in enumerate(pairs):
                count = updated.count(t_str)
                if count == 0:
                    return f"error: edit[{idx}] target string not found in file"
                if count > 1:
                    return f"error: edit[{idx}] target string matched {count} times; provide more surrounding context"
                updated = updated.replace(t_str, r_str, 1)
            verdict = self.policy.check_file(fp, state.workspace, is_write=True, content=updated)
            if verdict is not None:
                return f"error: policy ({verdict[0]}): {verdict[1]}"
            _atomic_write_text(fp, updated)
            return f"ok: edited {rel} ({len(pairs)} replacement(s))"

        if name == "write_file":
            rel = str(args.get("path", "")).strip()
            content = args.get("content")
            if not isinstance(content, str):
                return "error: content must be a string"
            fp, err = _resolve_workspace_path(state.workspace, rel, policy=self.policy, is_write=True, content=content)
            if err or fp is None:
                return f"error: {err}"
            if not _path_in_allowlist(fp, state.allowed_resolved):
                return f"error: {rel} is outside allowed_paths {state.allowed_paths}"
            _atomic_write_text(fp, content)
            return f"ok: wrote {rel} ({len(content)} chars)"

        if name == "run_verify":
            if not state.verify_cmd:
                return "error: no verify_cmd configured for this worker"
            verr = _validate_verify_cmd(state.verify_cmd, state.workspace, policy=self.policy)
            if verr is not None:
                return f"error: {verr}"
            try:
                argv = shlex.split(state.verify_cmd)
                proc = subprocess.run(
                    argv,
                    cwd=str(state.workspace),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                state.last_verify_exit_code = proc.returncode
                out = f"exit_code={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                return _truncate(out, 10_000)
            except Exception as exc:
                return f"error: verify_cmd failed: {exc}"

        return f"error: unknown tool {name}"

    def _build_chat_payload(
        self,
        state: WorkerState,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Build an OpenAI-compatible streaming payload (`openai` or `deepseek` profile)."""
        payload: dict[str, Any] = {
            "model": state.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.profile == "deepseek":
            payload.update({
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "reasoning_effort": state.effort,
                "thinking": {"type": "enabled"},
                "session_id": state.worker_id,
            })
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        return payload

    def _call_upstream(
        self,
        state: WorkerState,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        deadline: float,
        *,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        payload = self._build_chat_payload(state, messages, tools, tool_choice=tool_choice)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "X-Spark-Workload": "background",
            **self.extra_headers,
        }
        if self.api_key:
            headers.setdefault("Authorization", f"Bearer {self.api_key}")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        idle_timeout = min(STREAM_IDLE_TIMEOUT_S, max(5.0, deadline - time.monotonic()))
        with urllib.request.urlopen(req, timeout=idle_timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                return _parse_sse_stream(resp, deadline=deadline, cancel_event=state.cancel_event)
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def _run_worker(self, state: WorkerState) -> None:
        deadline = time.monotonic() + state.timeout_s
        tools = list(READ_TOOLS)
        if state.mode == "code":
            tools.extend(CODE_EXTRA_TOOLS)
            if state.verify_cmd:
                tools.append(VERIFY_TOOL)

        if not state.messages:
            state.messages = [
                {"role": "system", "content": self._build_system_prompt(state)},
                {"role": "user", "content": state.task},
            ]
        messages = state.messages

        try:
            while state.turns_used < state.max_turns:
                if state.cancel_event.is_set():
                    with self._lock:
                        state.status = "cancelled"
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 2.0:
                    with self._lock:
                        state.status = "timeout"
                        state.error = f"exceeded timeout_s={state.timeout_s}"
                    return

                turn = state.turns_used
                is_final_turn = turn == state.max_turns - 1
                # Keep `tools` in payload under `tool_choice="none"` so the server preserves
                # the KV prefix cache instead of re-prefilling the entire history cold.
                tool_choice = "none" if is_final_turn else "auto"
                if is_final_turn and turn > 0:
                    # Ephemeral final-turn nudge: never mutate `state.messages` so followups
                    # do not inherit a stale "stop calling tools" instruction.
                    call_messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": "Final turn: stop calling tools and write your complete, concise final report now.",
                        },
                    ]
                else:
                    call_messages = messages

                with self._lock:
                    state.active_tool = None
                    state.active_tool_summary = None
                    state.updated_at = time.time()
                self._flush_state_safe()
                resp = self._call_upstream(state, call_messages, tools, deadline, tool_choice=tool_choice)
                if state.cancel_event.is_set():
                    with self._lock:
                        state.status = "cancelled"
                    return
                usage = resp.get("usage") or {}
                pt_details = usage.get("prompt_tokens_details") or {}
                cached = int(pt_details.get("cached_tokens", 0) or usage.get("prompt_cache_hit_tokens", 0) or 0)
                with self._lock:
                    state.turns_used += 1
                    state.updated_at = time.time()
                    state.usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                    state.usage["completion_tokens"] += int(usage.get("completion_tokens", 0))
                    state.usage["cached_tokens"] += cached

                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tool_calls = msg.get("tool_calls") or []
                content = msg.get("content") or ""

                assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
                if msg.get("reasoning_content") is not None:
                    assistant_entry["reasoning_content"] = msg["reasoning_content"]
                if tool_calls:
                    assistant_entry["tool_calls"] = tool_calls
                messages.append(assistant_entry)

                if not tool_calls:
                    finish_reason = choice.get("finish_reason")
                    if finish_reason == "length" and not content.strip() and not is_final_turn:
                        messages.append({
                            "role": "user",
                            "content": "Your previous reply hit the output token limit before emitting a tool call or answer. Keep reasoning brief and emit your next tool call or final answer now.",
                        })
                        continue
                    with self._lock:
                        state.report = content.strip()
                        state.status = "completed"
                    return

                # Execute contiguous read-only tool batches concurrently while keeping
                # mutating/verify tools strictly sequential and preserving tool_call_id order.
                idx = 0
                while idx < len(tool_calls):
                    if state.cancel_event.is_set():
                        with self._lock:
                            state.status = "cancelled"
                        return
                    tc0 = tool_calls[idx]
                    fn0 = tc0.get("function") or {}
                    tname0 = str(fn0.get("name", ""))
                    with self._lock:
                        state.active_tool = tname0
                        state.active_tool_summary = _summarize_tool_args(str(fn0.get("arguments", "")))
                        state.updated_at = time.time()
                    self._flush_state_safe()
                    if tname0 in READONLY_TOOLS:
                        end = idx + 1
                        while end < len(tool_calls):
                            fne = tool_calls[end].get("function") or {}
                            if str(fne.get("name", "")) not in READONLY_TOOLS:
                                break
                            end += 1
                        batch = tool_calls[idx:end]
                        if len(batch) > 1:
                            with concurrent.futures.ThreadPoolExecutor(
                                max_workers=min(MAX_PARALLEL_TOOLS, len(batch))
                            ) as pool:
                                futs = [
                                    pool.submit(
                                        self._exec_tool,
                                        state,
                                        str((tc.get("function") or {}).get("name", "")),
                                        str((tc.get("function") or {}).get("arguments", "{}")),
                                    )
                                    for tc in batch
                                ]
                                results = [f.result() for f in futs]
                        else:
                            results = [self._exec_tool(state, tname0, str(fn0.get("arguments", "{}")))]
                        for tc, result in zip(batch, results):
                            fn = tc.get("function") or {}
                            tname = str(fn.get("name", ""))
                            targs = str(fn.get("arguments", "{}"))
                            with self._lock:
                                state.tool_trace.append({
                                    "turn": turn + 1,
                                    "tool": tname,
                                    "args_preview": targs[:160],
                                    "ok": not result.startswith("error:"),
                                })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"call_{turn}"),
                                "content": result,
                            })
                        idx = end
                    else:
                        targs0 = str(fn0.get("arguments", "{}"))
                        result = self._exec_tool(state, tname0, targs0)
                        tool_ok = (
                            result.startswith("exit_code=0")
                            if tname0 == "run_verify"
                            else not result.startswith("error:")
                        )
                        with self._lock:
                            state.tool_trace.append({
                                "turn": turn + 1,
                                "tool": tname0,
                                "args_preview": targs0[:160],
                                "ok": tool_ok,
                            })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc0.get("id", f"call_{turn}"),
                            "content": result,
                        })
                        idx += 1

            with self._lock:
                state.status = "completed"
                if not state.report:
                    state.report = "(worker reached max_turns without final text)"
        except urllib.error.URLError as exc:
            with self._lock:
                if state.cancel_event.is_set():
                    state.status = "cancelled"
                else:
                    state.status = "failed"
                    state.error = f"upstream unreachable: {exc}"
        except Exception as exc:
            with self._lock:
                if state.cancel_event.is_set():
                    state.status = "cancelled"
                else:
                    state.status = "failed"
                    state.error = f"{type(exc).__name__}: {exc}"
        finally:
            changed_files: list[str] = []
            git_diff = ""
            if state.mode == "code":
                changed_files, git_diff = _git_diff_summary(state.workspace, state.allowed_paths)
            with self._lock:
                if state.mode == "code":
                    state.changed_files = changed_files
                    state.git_diff = git_diff
                state.active_tool = None
                state.active_tool_summary = None
                state.finished_at = time.time()
                state.updated_at = state.finished_at
                state.done_event.set()
            self._flush_state_safe()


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
