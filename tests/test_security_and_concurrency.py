"""Comprehensive security, sandboxing, concurrency, SSE, and MCP RPC tests."""
from __future__ import annotations

import concurrent.futures
import http.server
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

from local_llm_workers_mcp import RulePolicy, WorkerManager, WorkerState, handle_rpc
from local_llm_workers_mcp import server as mod


class _ContentSecretPolicy:
    """Content-aware PolicyHook blocking forbidden secrets in written/edited file content."""

    def check_file(
        self,
        resolved_path: Path,
        workspace: Path,
        *,
        is_write: bool = False,
        content: str = "",
    ) -> tuple[str, str] | None:
        if is_write and "FORBIDDEN_TOKEN" in content:
            return ("secret_leak", "refused write containing FORBIDDEN_TOKEN")
        return None

    def check_command(self, cmd: str, workspace: Path) -> tuple[str, str] | None:
        return None

    def extra_system_rules(self, workspace: Path) -> list[str]:
        return ["Never emit FORBIDDEN_TOKEN in files."]


class TestSecurityAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.ws = self.root / "ws"
        self.ws2 = self.root / "ws2"
        self.ws.mkdir()
        self.ws2.mkdir()
        (self.ws / "src" / "app").mkdir(parents=True)
        (self.ws / "src" / "app2").mkdir(parents=True)
        (self.ws / "src" / "app" / "main.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
        (self.ws / "src" / "app2" / "other.py").write_text("gamma = 3\n", encoding="utf-8")
        (self.ws2 / "secret.py").write_text("SIBLING_SECRET = True\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_state(
        self,
        *,
        mode: str = "code",
        allowed_paths: list[str] | None = None,
        verify_cmd: str | None = None,
        max_turns: int = 6,
        timeout_s: int = 30,
        worker_id: str = "wrk-sec",
    ) -> WorkerState:
        paths = list(allowed_paths or [])
        resolved = [(self.ws / p).resolve() for p in paths]
        return WorkerState(
            worker_id=worker_id,
            role="Tester",
            mode=mode,
            model="m",
            workspace=self.ws,
            task="test task",
            allowed_paths=paths,
            allowed_resolved=resolved,
            max_turns=max_turns,
            timeout_s=timeout_s,
            verify_cmd=verify_cmd,
        )

    def test_sibling_prefix_escape_and_overlap_non_collision(self) -> None:
        # Sibling workspace sharing string prefix (`ws` vs `ws2`) must be rejected as escape.
        p, err = mod._resolve_workspace_path(self.ws, "../ws2/secret.py")
        self.assertIsNone(p)
        self.assertIn("escapes workspace", str(err))

        # Path allowlist and overlap checks must compare path components, not raw string prefixes.
        app_dir = (self.ws / "src" / "app").resolve()
        app2_dir = (self.ws / "src" / "app2").resolve()
        app2_file = (self.ws / "src" / "app2" / "other.py").resolve()
        self.assertFalse(mod._path_in_allowlist(app2_file, [app_dir]))
        self.assertTrue(mod._path_in_allowlist((app_dir / "main.py").resolve(), [app_dir]))
        self.assertFalse(mod._paths_overlap([app_dir], [app2_dir]))
        self.assertFalse(mod._paths_overlap([app_dir], [app2_file]))
        self.assertTrue(mod._paths_overlap([app_dir], [(app_dir / "main.py").resolve()]))

        # Running worker on src/app must NOT block concurrent spawn on src/app2.
        mgr = WorkerManager()
        hold = threading.Event()

        def block_worker(st: WorkerState) -> None:
            hold.wait(timeout=5.0)
            st.status = "completed"
            st.done_event.set()

        with unittest.mock.patch.object(mgr, "_run_worker", side_effect=block_worker):
            w1 = mgr.spawn({
                "role": "C1", "task": "edit app", "workspace": str(self.ws),
                "mode": "code", "allow_non_git_scratch": True, "allowed_paths": ["src/app"],
            })
            w2 = mgr.spawn({
                "role": "C2", "task": "edit app2", "workspace": str(self.ws),
                "mode": "code", "allow_non_git_scratch": True, "allowed_paths": ["src/app2"],
            })
            hold.set()
            res = mgr.wait([w1["worker_id"], w2["worker_id"]], timeout_s=5)
        self.assertTrue(res["all_done"])

    def test_symlink_write_escape_inside_allowed_paths(self) -> None:
        outside_file = self.ws2 / "victim.txt"
        outside_file.write_text("KEEP_OUTSIDE\n", encoding="utf-8")
        env_file = self.ws / ".env"
        env_file.write_text("API_KEY=keep\n", encoding="utf-8")
        git_dir = self.ws / ".git"
        git_dir.mkdir()
        git_cfg = git_dir / "config"
        git_cfg.write_text("[core]\n", encoding="utf-8")

        (self.ws / "src" / "app" / "sym_outside.py").symlink_to(outside_file)
        (self.ws / "src" / "app" / "sym_env.py").symlink_to(env_file)
        (self.ws / "src" / "app" / "sym_git.py").symlink_to(git_cfg)
        (self.ws / "src" / "app" / "sym_other.py").symlink_to(self.ws / "src" / "app2" / "other.py")
        (self.ws / "src" / "app" / "sym_dir").symlink_to(self.ws2)

        mgr = WorkerManager()
        st = self._make_state(mode="code", allowed_paths=["src/app"])

        for rel, target in (
            ("src/app/sym_outside.py", "KEEP_OUTSIDE"),
            ("src/app/sym_env.py", "API_KEY=keep"),
            ("src/app/sym_git.py", "[core]"),
            ("src/app/sym_other.py", "gamma = 3"),
        ):
            w_res = mgr._exec_tool(st, "write_file", json.dumps({"path": rel, "content": "PWNED\n"}))
            self.assertTrue(w_res.startswith("error:"), f"write_file unexpectedly allowed {rel}: {w_res}")
            e_res = mgr._exec_tool(
                st, "edit_file", json.dumps({"path": rel, "target": target, "replacement": "PWNED"})
            )
            self.assertTrue(e_res.startswith("error:"), f"edit_file unexpectedly allowed {rel}: {e_res}")

        # Creating a brand-new file through a symlinked directory inside allowed_paths must also fail.
        dir_escape = mgr._exec_tool(
            st, "write_file", json.dumps({"path": "src/app/sym_dir/new_pwn.txt", "content": "PWNED\n"})
        )
        self.assertTrue(dir_escape.startswith("error:"))
        self.assertFalse((self.ws2 / "new_pwn.txt").exists())

        # Verify all targets remain completely untouched on disk.
        self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP_OUTSIDE\n")
        self.assertEqual(env_file.read_text(encoding="utf-8"), "API_KEY=keep\n")
        self.assertEqual(git_cfg.read_text(encoding="utf-8"), "[core]\n")
        self.assertEqual((self.ws / "src" / "app2" / "other.py").read_text(encoding="utf-8"), "gamma = 3\n")

    def test_case_variant_sensitive_files_and_binary_extensions(self) -> None:
        blocked_cases = [
            ".ENV",
            ".env.staging",
            "config/.env.prod",
            "keys/id_ed25519",
            "keys/ID_ED25519",
            "certs/server.pem",
            "certs/CA.PEM",
            "db/app.sqlite3",
            "weights/model.safetensors",
            "node_modules/pkg/index.js",
            "sub/.ssh/config",
        ]
        for rel in blocked_cases:
            with self.subTest(rel=rel):
                p, err = mod._resolve_workspace_path(self.ws, rel)
                self.assertIsNone(p)
                self.assertIsNotNone(err)

        # Workspace itself inside /.ssh/ must be rejected by spawn().
        ssh_ws = self.root / ".ssh" / "sub"
        ssh_ws.mkdir(parents=True)
        mgr = WorkerManager()
        with self.assertRaises(ValueError) as ctx:
            mgr.spawn({"role": "A", "task": "t", "workspace": str(ssh_ws)})
        self.assertIn("blocked location", str(ctx.exception))

    def test_search_code_live_rg_post_filtering_and_invalid_regex(self) -> None:
        policy = RulePolicy(sealed_globs=["*sealed*"])
        mgr = WorkerManager(policy=policy)
        data_dir = self.ws / "data"
        data_dir.mkdir()
        (data_dir / "public.txt").write_text("NEEDLE_TOKEN public_hit\n", encoding="utf-8")
        (data_dir / "sealed_secret.txt").write_text("NEEDLE_TOKEN sealed_hit\n", encoding="utf-8")
        (data_dir / "id_ed25519").write_text("NEEDLE_TOKEN key_hit\n", encoding="utf-8")
        (data_dir / "cert.pem").write_text("NEEDLE_TOKEN pem_hit\n", encoding="utf-8")

        st = self._make_state(mode="audit")

        if shutil.which("rg") is not None:
            res_rg = mgr._exec_tool(st, "search_code", json.dumps({"pattern": "NEEDLE_TOKEN", "path": "data"}))
            self.assertIn("data/public.txt:1:", res_rg)
            self.assertNotIn("sealed_secret.txt", res_rg)
            self.assertNotIn("id_ed25519", res_rg)
            self.assertNotIn("cert.pem", res_rg)

            bad_rg = mgr._exec_tool(st, "search_code", json.dumps({"pattern": "[unclosed(", "path": "data"}))
            self.assertTrue(bad_rg.startswith("error: invalid search pattern"))

        with unittest.mock.patch("shutil.which", return_value=None):
            res_py = mgr._exec_tool(st, "search_code", json.dumps({"pattern": "NEEDLE_TOKEN", "path": "data"}))
            self.assertIn("data/public.txt:1:", res_py)
            self.assertNotIn("sealed_secret.txt", res_py)
            self.assertNotIn("id_ed25519", res_py)
            self.assertNotIn("cert.pem", res_py)

            bad_py = mgr._exec_tool(st, "search_code", json.dumps({"pattern": "[unclosed(", "path": "data"}))
            self.assertTrue(bad_py.startswith("error: invalid regex pattern"))

    def test_verify_cmd_full_injection_and_bypass_matrix(self) -> None:
        rejected = [
            "",
            "   ",
            "pytest; id",
            "pytest | cat",
            "pytest || true",
            "echo `whoami`",
            "echo $(id)",
            "pytest\rid",
            "/bin/bash -c 'pytest'",
            "sh -lc 'pytest'",
            "cmd.exe /c dir",
            "git reset --hard HEAD",
            "git push origin main",
            "pytest > /tmp/out",
            "chmod 777 src/app/main.py",
        ]
        for cmd in rejected:
            with self.subTest(cmd=cmd):
                self.assertIsNotNone(mod._validate_verify_cmd(cmd), f"expected rejection for {cmd!r}")

        for ok_cmd in ("pytest -q tests/test_unit.py", "python3 -m py_compile src/app/main.py"):
            with self.subTest(ok_cmd=ok_cmd):
                self.assertIsNone(mod._validate_verify_cmd(ok_cmd))

    def test_content_aware_policy_hook_rejects_without_touching_disk(self) -> None:
        mgr = WorkerManager(policy=_ContentSecretPolicy())
        st = self._make_state(mode="code", allowed_paths=["src/app"])
        target_fp = self.ws / "src" / "app" / "main.py"
        original = target_fp.read_text(encoding="utf-8")

        # write_file with forbidden content must fail and not create/modify file.
        new_fp = self.ws / "src" / "app" / "new_secret.py"
        w_res = mgr._exec_tool(
            st, "write_file", json.dumps({"path": "src/app/new_secret.py", "content": "x = 'FORBIDDEN_TOKEN'\n"})
        )
        self.assertIn("secret_leak", w_res)
        self.assertFalse(new_fp.exists())

        # edit_file introducing forbidden content must fail and leave existing file untouched.
        e_res = mgr._exec_tool(
            st,
            "edit_file",
            json.dumps({"path": "src/app/main.py", "target": "alpha = 1", "replacement": "alpha = 'FORBIDDEN_TOKEN'"}),
        )
        self.assertIn("secret_leak", e_res)
        self.assertEqual(target_fp.read_text(encoding="utf-8"), original)

    def test_edit_file_batch_atomicity_and_duplicate_match_rejection(self) -> None:
        mgr = WorkerManager()
        st = self._make_state(mode="code", allowed_paths=["src/app/main.py"])
        fp = self.ws / "src" / "app" / "main.py"
        fp.write_text("line_a = 1\ndup = 0\ndup = 0\n", encoding="utf-8")
        before = fp.read_text(encoding="utf-8")

        # Partial failure: first edit matches, second does not -> file MUST remain unchanged.
        partial = mgr._exec_tool(
            st,
            "edit_file",
            json.dumps({
                "path": "src/app/main.py",
                "edits": [
                    {"target": "line_a = 1", "replacement": "line_a = 99"},
                    {"target": "does_not_exist", "replacement": "x"},
                ],
            }),
        )
        self.assertIn("edit[1] target string not found", partial)
        self.assertEqual(fp.read_text(encoding="utf-8"), before)

        # Duplicate match rejection (single and batch) leaves file unchanged.
        dup_single = mgr._exec_tool(
            st, "edit_file", json.dumps({"path": "src/app/main.py", "target": "dup = 0", "replacement": "dup = 1"})
        )
        self.assertIn("matched 2 times", dup_single)
        self.assertEqual(fp.read_text(encoding="utf-8"), before)

        dup_batch = mgr._exec_tool(
            st,
            "edit_file",
            json.dumps({
                "path": "src/app/main.py",
                "edits": [
                    {"target": "line_a = 1", "replacement": "line_a = 2"},
                    {"target": "dup = 0", "replacement": "dup = 1"},
                ],
            }),
        )
        self.assertIn("matched 2 times", dup_batch)
        self.assertEqual(fp.read_text(encoding="utf-8"), before)

    def test_protected_branches_custom_env_detached_head_and_non_git(self) -> None:
        # Non-git directory refused in code mode unless allow_non_git_scratch=True.
        mgr_default = WorkerManager()
        with self.assertRaises(ValueError) as ctx_nongit:
            mgr_default.spawn({
                "role": "C", "task": "t", "workspace": str(self.ws),
                "mode": "code", "allowed_paths": ["src/app/main.py"],
            })
        self.assertIn("git worktree/branch", str(ctx_nongit.exception))

        # Initialize git repo with a commit so we can test branches and detached HEAD.
        subprocess.run(["git", "-C", str(self.ws), "init", "-b", "main"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.ws), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(self.ws), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.ws), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.ws), "commit", "-m", "init"], check=True, capture_output=True)

        # Custom protected_branches list blocks "release" while allowing "main".
        subprocess.run(["git", "-C", str(self.ws), "checkout", "-b", "release"], check=True, capture_output=True)
        mgr_custom = WorkerManager(protected_branches=["release", "prod"])
        with self.assertRaises(ValueError) as ctx_rel:
            mgr_custom.spawn({
                "role": "C", "task": "t", "workspace": str(self.ws),
                "mode": "code", "allowed_paths": ["src/app/main.py"],
            })
        self.assertIn("protected branch 'release'", str(ctx_rel.exception))

        # Env var LOCAL_LLM_PROTECTED_BRANCHES respected when protected_branches not passed.
        with unittest.mock.patch.dict(os.environ, {"LOCAL_LLM_PROTECTED_BRANCHES": "release,staging"}):
            mgr_env = WorkerManager()
        self.assertEqual(mgr_env.protected_branches, frozenset({"release", "staging"}))
        with self.assertRaises(ValueError):
            mgr_env.spawn({
                "role": "C", "task": "t", "workspace": str(self.ws),
                "mode": "code", "allowed_paths": ["src/app/main.py"],
            })

        # Detached HEAD resolves to "HEAD" and is refused by default protected branches.
        subprocess.run(["git", "-C", str(self.ws), "checkout", "--detach", "HEAD"], check=True, capture_output=True)
        with self.assertRaises(ValueError) as ctx_head:
            mgr_default.spawn({
                "role": "C", "task": "t", "workspace": str(self.ws),
                "mode": "code", "allowed_paths": ["src/app/main.py"],
            })
        self.assertIn("protected branch 'HEAD'", str(ctx_head.exception))

    def test_concurrent_max_workers_cap_race_safe_overlap_and_lock_release(self) -> None:
        mgr = WorkerManager(max_workers=2)
        gate = threading.Event()

        def hold_worker(st: WorkerState) -> None:
            gate.wait(timeout=5.0)
            with mgr._lock:
                st.status = "completed"
                st.finished_at = time.time()
                st.done_event.set()

        with unittest.mock.patch.object(mgr, "_run_worker", side_effect=hold_worker):
            w1 = mgr.spawn({"role": "A1", "task": "t1", "workspace": str(self.ws)})
            w2 = mgr.spawn({"role": "A2", "task": "t2", "workspace": str(self.ws)})
            with self.assertRaises(ValueError) as ctx_cap:
                mgr.spawn({"role": "A3", "task": "t3", "workspace": str(self.ws)})
            self.assertIn("at capacity", str(ctx_cap.exception))
            gate.set()
            mgr.wait([w1["worker_id"], w2["worker_id"]], timeout_s=5)

        # Race-safe overlap locking: 8 concurrent code spawns for the same path -> exactly 1 wins.
        mgr_race = WorkerManager(max_workers=10)
        gate2 = threading.Event()

        def hold_code(st: WorkerState) -> None:
            gate2.wait(timeout=5.0)
            with mgr_race._lock:
                st.status = "completed"
                st.finished_at = time.time()
                st.done_event.set()

        start_barrier = threading.Barrier(8, timeout=3.0)

        def try_spawn(idx: int) -> str | None:
            start_barrier.wait()
            try:
                res = mgr_race.spawn({
                    "role": f"R{idx}", "task": "edit", "workspace": str(self.ws),
                    "mode": "code", "allow_non_git_scratch": True, "allowed_paths": ["src/app/main.py"],
                })
                return res["worker_id"]
            except ValueError as exc:
                self.assertIn("overlap", str(exc))
                return None

        with unittest.mock.patch.object(mgr_race, "_run_worker", side_effect=hold_code):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                winners = [w for w in ex.map(try_spawn, range(8)) if w is not None]
            self.assertEqual(len(winners), 1)
            # Release winner; subsequent spawn on the exact same allowed_paths must now succeed.
            gate2.set()
            mgr_race.wait(winners, timeout_s=5)
            after = mgr_race.spawn({
                "role": "After", "task": "edit again", "workspace": str(self.ws),
                "mode": "code", "allow_non_git_scratch": True, "allowed_paths": ["src/app/main.py"],
            })
            mgr_race.wait([after["worker_id"]], timeout_s=5)
            self.assertEqual(mgr_race.status(after["worker_id"])["status"], "completed")

    def test_mixed_readonly_and_mutating_tool_batch_barrier_preserves_order(self) -> None:
        mgr = WorkerManager()
        st = self._make_state(mode="code", allowed_paths=["src/app"])
        responses = [
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/app/main.py"}'}},
                            {"id": "c2", "type": "function", "function": {"name": "list_files", "arguments": '{"path":"src/app"}'}},
                            {"id": "c3", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"src/app/main.py","target":"alpha = 1","replacement":"alpha = 9"}'}},
                            {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/app/main.py"}'}},
                            {"id": "c5", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"src/app/extra.py","content":"z = 7\\n"}'}},
                        ],
                    },
                }],
            },
            {"choices": [{"finish_reason": "stop", "message": {"content": "MIXED_OK"}}]},
        ]

        ro_barrier = threading.Barrier(2, timeout=3.0)
        events: list[str] = []
        ev_lock = threading.Lock()
        orig_exec = mgr._exec_tool

        def traced_exec(worker_st: WorkerState, name: str, raw_args: str) -> str:
            if name in ("read_file", "list_files") and len(events) < 2:
                # First two read-only calls MUST run concurrently.
                ro_barrier.wait()
            out = orig_exec(worker_st, name, raw_args)
            with ev_lock:
                events.append(name)
            return out

        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=responses), \
                unittest.mock.patch.object(mgr, "_exec_tool", side_effect=traced_exec):
            mgr._run_worker(st)

        self.assertEqual(st.status, "completed")
        self.assertEqual(st.report, "MIXED_OK")
        # Both initial read-only tools completed before edit_file, then read_file, then write_file.
        self.assertEqual(set(events[:2]), {"read_file", "list_files"})
        self.assertEqual(events[2:], ["edit_file", "read_file", "write_file"])
        tool_msgs = [m for m in st.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["c1", "c2", "c3", "c4", "c5"])
        # c4 read_file ran AFTER c3 edit_file, so it observed alpha = 9.
        self.assertIn("alpha = 9", tool_msgs[3]["content"])
        self.assertEqual((self.ws / "src" / "app" / "extra.py").read_text(encoding="utf-8"), "z = 7\n")

    def test_max_retained_workers_eviction_never_evicts_running(self) -> None:
        mgr = WorkerManager(max_workers=10)
        now = time.time()
        # Seed 24 finished workers with ascending timestamps + 3 running workers with OLDER timestamps.
        for i in range(3):
            rw = self._make_state(mode="audit", worker_id=f"wrk-run-{i}")
            rw.status = "running"
            rw.created_at = now - 1000 + i
            mgr._workers[rw.worker_id] = rw
        for i in range(24):
            fw = self._make_state(mode="audit", worker_id=f"wrk-fin-{i:02d}")
            fw.status = "completed"
            fw.created_at = now - 500 + i
            fw.finished_at = now - 500 + i
            fw.done_event.set()
            mgr._workers[fw.worker_id] = fw

        with mgr._lock:
            mgr._prune_old_workers_locked()

        # All 3 running workers must remain; exactly 20 newest finished workers remain.
        for i in range(3):
            self.assertIn(f"wrk-run-{i}", mgr._workers)
        remaining_fin = sorted(wid for wid in mgr._workers if wid.startswith("wrk-fin-"))
        self.assertEqual(len(remaining_fin), mod.MAX_RETAINED_WORKERS)
        self.assertEqual(remaining_fin[0], "wrk-fin-04")
        self.assertEqual(remaining_fin[-1], "wrk-fin-23")

    def test_followup_error_guards_and_event_reset(self) -> None:
        mgr = WorkerManager(max_workers=1)
        # Missing fields & bounds
        with self.assertRaises(ValueError):
            mgr.followup({"worker_id": "", "message": "hi"})
        with self.assertRaises(ValueError):
            mgr.followup({"worker_id": "wrk-none", "message": "hi"})
        with self.assertRaises(ValueError):
            mgr.followup({"worker_id": "wrk-1", "message": "hi", "extra_turns": 0})
        with self.assertRaises(ValueError):
            mgr.followup({"worker_id": "wrk-1", "message": "hi", "timeout_s": 5})

        # Still-running worker refused
        running = self._make_state(mode="audit", worker_id="wrk-live")
        running.status = "running"
        running.messages = [{"role": "user", "content": "init"}]
        mgr._workers[running.worker_id] = running
        with self.assertRaises(ValueError) as ctx_run:
            mgr.followup({"worker_id": "wrk-live", "message": "more"})
        self.assertIn("still running", str(ctx_run.exception))

        # Finished worker with no history refused
        empty_hist = self._make_state(mode="audit", worker_id="wrk-empty")
        empty_hist.status = "completed"
        empty_hist.done_event.set()
        mgr._workers[empty_hist.worker_id] = empty_hist
        with self.assertRaises(ValueError) as ctx_hist:
            mgr.followup({"worker_id": "wrk-empty", "message": "more"})
        self.assertIn("no retained conversation history", str(ctx_hist.exception))

        # At capacity refused while `running` occupies the 1 slot
        cancelled = self._make_state(mode="audit", worker_id="wrk-can")
        cancelled.status = "cancelled"
        cancelled.error = "prior error"
        cancelled.finished_at = time.time()
        cancelled.turns_used = 1
        cancelled.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "init"},
            {"role": "assistant", "content": "partial"},
        ]
        cancelled.cancel_event.set()
        cancelled.done_event.set()
        mgr._workers[cancelled.worker_id] = cancelled
        with self.assertRaises(ValueError) as ctx_cap:
            mgr.followup({"worker_id": "wrk-can", "message": "resume"})
        self.assertIn("at capacity", str(ctx_cap.exception))

        # Free slot -> followup clears cancel_event & done_event and completes cleanly.
        running.status = "completed"
        running.done_event.set()
        observed_flags: dict[str, bool] = {}

        def fake_upstream(st, msgs, tools, deadline, *, tool_choice="auto"):
            observed_flags["cancel_set"] = st.cancel_event.is_set()
            observed_flags["done_set"] = st.done_event.is_set()
            return {"choices": [{"finish_reason": "stop", "message": {"content": "RESUMED_OK"}}]}

        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=fake_upstream):
            mgr.followup({"worker_id": "wrk-can", "message": "finish now", "extra_turns": 2})
            waited = mgr.wait(["wrk-can"], timeout_s=5)
        self.assertFalse(observed_flags["cancel_set"])
        self.assertFalse(observed_flags["done_set"])
        self.assertTrue(waited["all_done"])
        self.assertEqual(waited["results"][0]["status"], "completed")
        self.assertEqual(waited["results"][0]["report"], "RESUMED_OK")
        self.assertIsNone(waited["results"][0]["error"])

    def test_finish_reason_length_empty_content_recovery_nudge(self) -> None:
        mgr = WorkerManager()
        st = self._make_state(mode="audit", max_turns=3)
        responses = [
            {"choices": [{"finish_reason": "length", "message": {"content": "   ", "reasoning_content": "long thought"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "RECOVERED_ANSWER"}}]},
        ]
        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=responses):
            mgr._run_worker(st)
        self.assertEqual(st.status, "completed")
        self.assertEqual(st.turns_used, 2)
        self.assertEqual(st.report, "RECOVERED_ANSWER")
        self.assertTrue(any("hit the output token limit" in str(m.get("content", "")) for m in st.messages))

    def test_timeout_handling_and_worker_wait_partial_completion(self) -> None:
        mgr = WorkerManager()
        # Deadline already <= 2s remaining -> immediate status="timeout"
        st_to = self._make_state(mode="audit", timeout_s=1)
        mgr._run_worker(st_to)
        self.assertEqual(st_to.status, "timeout")
        self.assertIn("exceeded timeout_s=1", str(st_to.error))
        self.assertTrue(st_to.done_event.is_set())

        # worker_wait partial completion: fast worker done, slow worker still running -> all_done=False.
        fast = self._make_state(mode="audit", worker_id="wrk-fast")
        fast.status = "completed"
        fast.report = "FAST_DONE"
        fast.done_event.set()
        slow = self._make_state(mode="audit", worker_id="wrk-slow")
        slow.status = "running"
        mgr._workers[fast.worker_id] = fast
        mgr._workers[slow.worker_id] = slow

        wait_res = mgr.wait(["wrk-fast", "wrk-slow"], timeout_s=1)
        self.assertFalse(wait_res["all_done"])
        statuses = {r["worker_id"]: r["status"] for r in wait_res["results"]}
        self.assertEqual(statuses, {"wrk-fast": "completed", "wrk-slow": "running"})

    def test_sse_parser_edge_cases_and_json_fallback(self) -> None:
        # Corrupt JSON, SSE comments, blank lines, and out-of-order tool indices (index 2 before 0).
        lines = [
            b": spark-router keepalive\n",
            b"\n",
            b"data: {not-valid-json\n",
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":2,"id":"c2","type":"function","function":{"name":"list_files","arguments":"{\\"path\\":\\".\\"}"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"content":"hi ","tool_calls":[{"index":0,"id":"c0","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":\\"a.py\\"}"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"content":"there"},"finish_reason":"tool_calls"}]}\n',
            b"data: [DONE]\n",
        ]
        parsed = mod._parse_sse_stream(lines)
        msg = parsed["choices"][0]["message"]
        self.assertEqual(msg["content"], "hi there")
        self.assertEqual([tc["id"] for tc in msg["tool_calls"]], ["c0", "c2"])
        self.assertEqual(parsed["choices"][0]["finish_reason"], "tool_calls")

        # Mid-stream cancel stops consuming chunks immediately.
        cancel = threading.Event()

        def chunk_gen():
            yield b'data: {"choices":[{"delta":{"content":"part1"}}]}\n'
            cancel.set()
            yield b'data: {"choices":[{"delta":{"content":"part2_must_not_read"}}]}\n'

        cancelled_parsed = mod._parse_sse_stream(chunk_gen(), cancel_event=cancel)
        self.assertEqual(cancelled_parsed["choices"][0]["message"]["content"], "part1")

        # Non-SSE application/json upstream response fallback in _call_upstream.
        class _JsonUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
                body = json.dumps({
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "JSON_FALLBACK"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _JsonUpstream)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            mgr = WorkerManager(base_url=f"http://127.0.0.1:{srv.server_port}")
            st = self._make_state(mode="audit")
            resp = mgr._call_upstream(st, [{"role": "user", "content": "hi"}], None, time.monotonic() + 10.0)
            self.assertEqual(resp["choices"][0]["message"]["content"], "JSON_FALLBACK")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_encode_bounded_reply_progressive_trimming_and_irreducible_fallback(self) -> None:
        bulky_doc = {
            "all_done": True,
            "results": [{
                "worker_id": "wrk-big",
                "git_diff": "D" * 12000,
                "tool_trace": [{"turn": i, "tool": "read_file"} for i in range(25)],
                "report": "R" * 20000,
            }],
        }
        reply = {
            "jsonrpc": "2.0",
            "id": 77,
            "result": {"content": [{"type": "text", "text": json.dumps(bulky_doc)}], "isError": False},
        }
        # Progressive trimming brings payload under limit=20000 while keeping valid JSON-RPC result.
        trimmed_raw = mod._encode_bounded_reply(reply, limit=20_000)
        self.assertLessEqual(len(trimmed_raw), 20_000)
        trimmed_obj = json.loads(trimmed_raw)
        self.assertIn("result", trimmed_obj)
        inner = json.loads(trimmed_obj["result"]["content"][0]["text"])["results"][0]
        self.assertEqual(len(inner["tool_trace"]), 5)
        self.assertIn("pruned", inner["git_diff"])
        self.assertIn("pruned", inner["report"])

        # Irreducible oversized reply falls back to JSON-RPC -32603 preserving request id.
        tiny_raw = mod._encode_bounded_reply(reply, limit=120)
        err_obj = json.loads(tiny_raw)
        self.assertEqual(err_obj["id"], 77)
        self.assertEqual(err_obj["error"]["code"], -32603)
        self.assertIn("exceeds size limit", err_obj["error"]["message"])

    def test_mcp_jsonrpc_protocol_matrix(self) -> None:
        mgr = WorkerManager()
        # Notifications return None (no response on wire).
        self.assertIsNone(handle_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}, mgr))
        self.assertIsNone(handle_rpc({"jsonrpc": "2.0", "method": "notifications/custom_unknown"}, mgr))

        # Unknown method with id -> -32601.
        unk_m = handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "nope/method"}, mgr)
        self.assertEqual(unk_m["error"]["code"], -32601)

        # resources/list & resources/templates/list.
        res_list = handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}, mgr)
        self.assertEqual(res_list["result"], {"resources": []})
        tmpl_list = handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "resources/templates/list"}, mgr)
        self.assertEqual(tmpl_list["result"], {"resourceTemplates": []})

        # Unknown tool -> -32602.
        unk_t = handle_rpc({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "bogus", "arguments": {}}}, mgr)
        self.assertEqual(unk_t["error"]["code"], -32602)

        # ValueError from tool call -> isError: True with error JSON content.
        bad_call = handle_rpc(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "worker_status", "arguments": {"worker_id": "missing"}}},
            mgr,
        )
        self.assertTrue(bad_call["result"]["isError"])
        self.assertIn("unknown worker_id", bad_call["result"]["content"][0]["text"])

        # Malformed JSON on stdio -> -32700 and continues serving next request.
        stream_in = io.BytesIO(
            b"{broken-json\n"
            + json.dumps({"jsonrpc": "2.0", "id": 8, "method": "ping"}).encode("utf-8")
            + b"\n"
        )
        stream_out = io.StringIO()
        self.assertEqual(mod.serve_stdio(mgr, stdin_buf=stream_in, stdout_stream=stream_out), 0)
        replies = [json.loads(ln) for ln in stream_out.getvalue().splitlines()]
        self.assertEqual(replies[0]["error"]["code"], -32700)
        self.assertEqual(replies[1], {"jsonrpc": "2.0", "id": 8, "result": {}})

    def test_binary_nul_refusal_max_read_bytes_truncation_and_git_info_traversal(self) -> None:
        mgr = WorkerManager()
        st = self._make_state(mode="audit")

        # Binary NUL-byte file refused.
        bin_fp = self.ws / "src" / "app" / "blob.txt"
        bin_fp.write_bytes(b"hello\x00world\n")
        bin_res = mgr._exec_tool(st, "read_file", json.dumps({"path": "src/app/blob.txt"}))
        self.assertEqual(bin_res, "error: binary file refused")

        # MAX_READ_BYTES truncation on large text file.
        big_fp = self.ws / "src" / "app" / "big.txt"
        big_fp.write_text("\n".join(f"line_{i:04d}_" + ("A" * 200) for i in range(250)), encoding="utf-8")
        big_res = mgr._exec_tool(
            st, "read_file", json.dumps({"path": "src/app/big.txt", "start_line": 1, "end_line": 250})
        )
        self.assertIn("truncated at byte limit", big_res)

        # git_info rejects ../ traversal and sensitive paths.
        trav_res = mgr._exec_tool(st, "git_info", json.dumps({"action": "status", "path": "../ws2/secret.py"}))
        self.assertTrue(trav_res.startswith("error:"))
        self.assertIn("escapes workspace", trav_res)
        env_res = mgr._exec_tool(st, "git_info", json.dumps({"action": "diff", "path": ".env"}))
        self.assertTrue(env_res.startswith("error:"))

    def test_sse_deadline_timeout_and_malformed_tool_arg_guards(self) -> None:
        with self.assertRaises(TimeoutError):
            mod._parse_sse_stream([b'data: {"choices":[]}\n'], deadline=time.monotonic() - 1.0)

        mgr = WorkerManager()
        st = self._make_state(mode="code", allowed_paths=["src/app"])
        self.assertIn("invalid JSON", mgr._exec_tool(st, "read_file", "{bad"))
        self.assertIn("must be a JSON object", mgr._exec_tool(st, "read_file", '["not","dict"]'))
        self.assertIn("unknown tool", mgr._exec_tool(st, "nonexistent_tool", "{}"))

    def test_cancel_status_listing_and_atomic_state_dir_snapshot(self) -> None:
        state_dir = self.ws / ".state-snap"
        mgr = WorkerManager(state_dir=state_dir)
        hold = threading.Event()

        def slow_worker(st: WorkerState) -> None:
            hold.wait(timeout=5.0)
            st.done_event.set()

        with unittest.mock.patch.object(mgr, "_run_worker", side_effect=slow_worker):
            spawned = mgr.spawn({"role": "Watcher", "task": "watch files", "workspace": str(self.ws)})
            wid = spawned["worker_id"]
            listed = mgr.status()
            self.assertEqual(len(listed["workers"]), 1)
            self.assertEqual(listed["workers"][0]["worker_id"], wid)

            cancelled = mgr.cancel(wid)
            self.assertEqual(cancelled["status"], "cancelled")
            hold.set()

        snap_file = state_dir / f"pid-{os.getpid()}.json"
        self.assertTrue(snap_file.is_file())
        snap = json.loads(snap_file.read_text(encoding="utf-8"))
        self.assertEqual(snap["workers"][0]["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
