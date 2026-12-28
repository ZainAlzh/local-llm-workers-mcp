"""Path sandboxing, git guards, verify command validation, and safe file utilities."""
from __future__ import annotations

import os
import shlex
import subprocess
import threading
from pathlib import Path

from .policy import PolicyHook

MAX_READ_BYTES = 24_000
MAX_TOOL_OUTPUT_CHARS = 18_000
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
