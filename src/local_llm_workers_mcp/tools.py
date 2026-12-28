"""Worker tool schemas and sandboxed read/edit/write/verify tool execution."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .policy import PolicyHook
from .security import (
    BLOCKED_PATH_PARTS,
    MAX_READ_BYTES,
    _atomic_write_text,
    _is_blocked_path,
    _path_in_allowlist,
    _resolve_workspace_path,
    _truncate,
    _validate_verify_cmd,
)

READONLY_TOOLS = frozenset({"list_files", "read_file", "search_code", "git_info"})
MAX_PARALLEL_TOOLS = 8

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


def search_python(workspace: Path, policy: PolicyHook, target: Path, pattern: str) -> str:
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
            _is_blocked_path(resolved, workspace) is not None
            or policy.check_file(resolved, workspace, is_write=False) is not None
        ):
            continue
        try:
            raw = resolved.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            rel = resolved.relative_to(workspace).as_posix()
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


def exec_tool(state: Any, policy: PolicyHook, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            return "error: tool arguments must be a JSON object"
    except json.JSONDecodeError as exc:
        return f"error: invalid JSON tool arguments: {exc}"

    if name == "list_files":
        rel = str(args.get("path", ".")).strip() or "."
        depth = max(1, min(int(args.get("max_depth", 2)), 4))
        target, err = _resolve_workspace_path(state.workspace, rel, policy=policy)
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
                    and policy.check_file(resolved_fp, state.workspace, is_write=False) is None
                ):
                    entries.append(fp.relative_to(state.workspace).as_posix())
                    if len(entries) >= 200:
                        entries.append("... [capped at 200 entries]")
                        return "\n".join(entries)
        return "\n".join(entries) if entries else "(empty directory)"

    if name == "read_file":
        rel = str(args.get("path", "")).strip()
        target, err = _resolve_workspace_path(state.workspace, rel, policy=policy)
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
        target, err = _resolve_workspace_path(state.workspace, rel, policy=policy)
        if err or target is None:
            return f"error: {err}"
        if shutil.which("rg") is None:
            return search_python(state.workspace, policy, target, pattern)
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
                    or policy.check_file(hit_path, state.workspace, is_write=False) is not None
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
            target, err = _resolve_workspace_path(state.workspace, str(rel), policy=policy)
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
        fp, err = _resolve_workspace_path(state.workspace, rel, policy=policy, is_write=True)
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
        verdict = policy.check_file(fp, state.workspace, is_write=True, content=updated)
        if verdict is not None:
            return f"error: policy ({verdict[0]}): {verdict[1]}"
        _atomic_write_text(fp, updated)
        return f"ok: edited {rel} ({len(pairs)} replacement(s))"

    if name == "write_file":
        rel = str(args.get("path", "")).strip()
        content = args.get("content")
        if not isinstance(content, str):
            return "error: content must be a string"
        fp, err = _resolve_workspace_path(state.workspace, rel, policy=policy, is_write=True, content=content)
        if err or fp is None:
            return f"error: {err}"
        if not _path_in_allowlist(fp, state.allowed_resolved):
            return f"error: {rel} is outside allowed_paths {state.allowed_paths}"
        _atomic_write_text(fp, content)
        return f"ok: wrote {rel} ({len(content)} chars)"

    if name == "run_verify":
        if not state.verify_cmd:
            return "error: no verify_cmd configured for this worker"
        verr = _validate_verify_cmd(state.verify_cmd, state.workspace, policy=policy)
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
