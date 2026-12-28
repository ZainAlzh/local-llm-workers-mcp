"""Worker lifecycle state, concurrent execution pool, and upstream OpenAI client."""
from __future__ import annotations

import atexit
import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .policy import NoOpPolicy, PolicyHook
from .security import (
    BLOCKED_PATH_SUBSTRINGS,
    DEFAULT_PROTECTED_BRANCHES,
    _git_branch,
    _git_diff_summary,
    _paths_overlap,
    _pid_is_alive,
    _resolve_workspace_path,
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

DEFAULT_BASE_URL = os.environ.get("LOCAL_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8100"
DEFAULT_MODEL = os.environ.get("LOCAL_LLM_MODEL", "default-model")
DEFAULT_PROFILE = os.environ.get("LOCAL_LLM_PROFILE", "openai").strip().lower() or "openai"

VALID_EFFORTS = ("max", "xhigh", "high", "medium", "low")
DEFAULT_EFFORT = "high"
DEFAULT_MAX_TOKENS = int(os.environ.get("LOCAL_LLM_MAX_TOKENS", "16384"))
MAX_RETAINED_WORKERS = 20
MAX_CONCURRENT_WORKERS = 10
MAX_TURNS_LIMIT = 20
MAX_TIMEOUT_LIMIT = 900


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
        return search_python(state.workspace, self.policy, target, pattern)

    def _exec_tool(self, state: WorkerState, name: str, raw_args: str) -> str:
        return exec_tool(state, self.policy, name, raw_args)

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
