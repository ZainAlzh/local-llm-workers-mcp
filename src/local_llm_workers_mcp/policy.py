"""Pluggable workspace file, command, and prompt policy hooks for local-llm-workers-mcp."""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class PolicyHook(Protocol):
    def check_file(
        self,
        resolved_path: Path,
        workspace: Path,
        *,
        is_write: bool = False,
        content: str = "",
    ) -> tuple[str, str] | None: ...

    def check_command(self, cmd: str, workspace: Path) -> tuple[str, str] | None: ...

    def extra_system_rules(self, workspace: Path) -> list[str]: ...


class NoOpPolicy:
    """Default permissive policy hook (base path/branch/verify guards still apply)."""

    def check_file(
        self,
        resolved_path: Path,
        workspace: Path,
        *,
        is_write: bool = False,
        content: str = "",
    ) -> tuple[str, str] | None:
        return None

    def check_command(self, cmd: str, workspace: Path) -> tuple[str, str] | None:
        return None

    def extra_system_rules(self, workspace: Path) -> list[str]:
        return []


@dataclass
class RulePolicy:
    """JSON-configurable policy enforcing read-only paths, sealed files, and command blocks."""

    read_only_globs: list[str] = field(default_factory=list)
    sealed_globs: list[str] = field(default_factory=list)
    blocked_path_substrings: list[str] = field(default_factory=list)
    blocked_command_patterns: list[str] = field(default_factory=list)
    system_rules: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path) -> "RulePolicy":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("policy JSON must be an object")
        return cls(
            read_only_globs=[str(x) for x in raw.get("read_only_globs") or []],
            sealed_globs=[str(x) for x in raw.get("sealed_globs") or []],
            blocked_path_substrings=[str(x) for x in raw.get("blocked_path_substrings") or []],
            blocked_command_patterns=[str(x) for x in raw.get("blocked_command_patterns") or []],
            system_rules=[str(x) for x in raw.get("system_rules") or []],
        )

    @staticmethod
    def _matches_any(rel_posix: str, globs: list[str]) -> str | None:
        for pat in globs:
            if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(Path(rel_posix).name, pat):
                return pat
        return None

    def check_file(
        self,
        resolved_path: Path,
        workspace: Path,
        *,
        is_write: bool = False,
        content: str = "",
    ) -> tuple[str, str] | None:
        full = str(resolved_path)
        for sub in self.blocked_path_substrings:
            if sub and sub in full:
                return ("blocked_path", f"path matches blocked substring {sub!r}")
        try:
            rel = resolved_path.relative_to(workspace).as_posix()
        except ValueError:
            rel = full
        sealed = self._matches_any(rel, self.sealed_globs)
        if sealed is not None:
            return ("sealed_file", f"file {rel!r} is sealed by policy glob {sealed!r}")
        if is_write:
            ro = self._matches_any(rel, self.read_only_globs)
            if ro is not None:
                return ("read_only_path", f"write blocked on read-only path {rel!r} ({ro!r})")
        return None

    def check_command(self, cmd: str, workspace: Path) -> tuple[str, str] | None:
        for pat in self.blocked_command_patterns:
            if pat and re.search(pat, cmd, re.IGNORECASE):
                return ("blocked_command", f"command matched policy pattern {pat!r}")
        return None

    def extra_system_rules(self, workspace: Path) -> list[str]:
        return list(self.system_rules)
