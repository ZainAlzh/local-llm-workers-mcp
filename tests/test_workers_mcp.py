"""Unit tests for local-llm-workers-mcp guardrails, policy hooks, portability, and MCP RPC."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

from local_llm_workers_mcp import RulePolicy, WorkerManager, WorkerState, handle_rpc
from local_llm_workers_mcp import server as mod


class TestWorkersMcp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name).resolve()
        (self.ws / "src").mkdir()
        (self.ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
        (self.ws / "src" / "other.py").write_text("y = 2\n", encoding="utf-8")
        (self.ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.ws / "data.parquet").write_bytes(b"PAR1")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_blocked_paths_and_symlink_escape(self) -> None:
        self.assertIsNotNone(mod._resolve_workspace_path(self.ws, "../etc/passwd")[1])
        self.assertIsNotNone(mod._resolve_workspace_path(self.ws, ".env")[1])
        self.assertIsNotNone(mod._resolve_workspace_path(self.ws, ".git/config")[1])
        self.assertIsNotNone(mod._resolve_workspace_path(self.ws, "data.parquet")[1])
        p, err = mod._resolve_workspace_path(self.ws, "src/app.py")
        self.assertIsNone(err)
        self.assertEqual(p, (self.ws / "src" / "app.py").resolve())

        # Symlink inside workspace pointing outside must be hidden from list_files and blocked from read_file.
        with tempfile.TemporaryDirectory() as outside:
            secret = Path(outside) / "leak.txt"
            secret.write_text("OUTSIDE_SECRET\n", encoding="utf-8")
            (self.ws / "src" / "link.txt").symlink_to(secret)
            mgr = WorkerManager()
            st = WorkerState(
                worker_id="wrk-sym", role="Auditor", mode="audit", model="m",
                workspace=self.ws, task="audit", allowed_paths=[], allowed_resolved=[],
                max_turns=4, timeout_s=30, verify_cmd=None,
            )
            listed = mgr._exec_tool(st, "list_files", json.dumps({"path": "src"}))
            self.assertNotIn("link.txt", listed)
            read_res = mgr._exec_tool(st, "read_file", json.dumps({"path": "src/link.txt"}))
            self.assertTrue(read_res.startswith("error:"))

    def test_verify_cmd_validation_blocks_shell_wrappers_and_chaining(self) -> None:
        self.assertIsNone(mod._validate_verify_cmd("python3 -m unittest test_foo.py"))
        self.assertIsNotNone(mod._validate_verify_cmd("pytest && rm -rf /"))
        self.assertIsNotNone(mod._validate_verify_cmd("rm -fr build"))
        self.assertIsNotNone(mod._validate_verify_cmd("bash -c 'pytest'"))
        self.assertIsNotNone(mod._validate_verify_cmd("pytest\nrm -rf /"))
        self.assertIsNotNone(mod._validate_verify_cmd("python3 -c 'unterminated"))
        self.assertIsNotNone(mod._validate_verify_cmd("sudo systemctl restart foo"))
        self.assertIsNotNone(mod._validate_verify_cmd("curl http://example.com"))

    def test_audit_mode_blocks_writes(self) -> None:
        mgr = WorkerManager()
        state = WorkerState(
            worker_id="wrk-test", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="audit", allowed_paths=[], allowed_resolved=[],
            max_turns=4, timeout_s=30, verify_cmd=None,
        )
        res = mgr._exec_tool(
            state,
            "edit_file",
            json.dumps({"path": "src/app.py", "target": "x = 1", "replacement": "x = 2"}),
        )
        self.assertTrue(res.startswith("error:"))
        self.assertEqual((self.ws / "src" / "app.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_code_mode_enforces_allowlist_branch_guard_empty_target_and_atomic_edit(self) -> None:
        mgr = WorkerManager()
        subprocess.run(["git", "-C", str(self.ws), "init", "-b", "main"], check=True, capture_output=True)
        with self.assertRaises(ValueError) as ctx:
            mgr.spawn({
                "role": "Coder", "task": "edit app", "workspace": str(self.ws),
                "mode": "code", "allowed_paths": ["src/app.py"],
            })
        self.assertIn("protected branch", str(ctx.exception))

        subprocess.run(["git", "-C", str(self.ws), "checkout", "-b", "work/test"], check=True, capture_output=True)
        allowed = [(self.ws / "src" / "app.py").resolve()]
        state = WorkerState(
            worker_id="wrk-code", role="Coder", mode="code", model="m",
            workspace=self.ws, task="edit", allowed_paths=["src/app.py"], allowed_resolved=allowed,
            max_turns=4, timeout_s=30, verify_cmd="python3 -m py_compile src/app.py",
        )
        denied = mgr._exec_tool(
            state, "edit_file", json.dumps({"path": "src/other.py", "target": "y = 2", "replacement": "y = 9"})
        )
        self.assertIn("outside allowed_paths", denied)

        empty_err = mgr._exec_tool(
            state, "edit_file", json.dumps({"path": "src/app.py", "target": "", "replacement": "bad"})
        )
        self.assertIn("non-empty", empty_err)

        ok = mgr._exec_tool(
            state, "edit_file", json.dumps({"path": "src/app.py", "target": "x = 1", "replacement": "x = 42"})
        )
        self.assertTrue(ok.startswith("ok:"))
        self.assertEqual((self.ws / "src" / "app.py").read_text(encoding="utf-8"), "x = 42\n")

        v = mgr._exec_tool(state, "run_verify", "{}")
        self.assertIn("exit_code=0", v)
        self.assertEqual(state.last_verify_exit_code, 0)

        (self.ws / "src" / "app.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
        batch_ok = mgr._exec_tool(
            state,
            "edit_file",
            json.dumps({
                "path": "src/app.py",
                "edits": [
                    {"target": "a = 1", "replacement": "a = 10"},
                    {"target": "b = 2", "replacement": "b = 20"},
                ],
            }),
        )
        self.assertIn("2 replacement(s)", batch_ok)
        self.assertEqual((self.ws / "src" / "app.py").read_text(encoding="utf-8"), "a = 10\nb = 20\n")

    def test_mcp_rpc_framing_and_oversized_line_recovery(self) -> None:
        mgr = WorkerManager()
        init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, mgr)
        self.assertEqual(init["result"]["serverInfo"]["name"], "local-llm-workers-mcp")
        tools = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, mgr)
        names = [t["name"] for t in tools["result"]["tools"]]
        self.assertEqual(
            names,
            ["worker_health", "worker_spawn", "worker_followup", "worker_wait", "worker_status", "worker_cancel"],
        )

        # Oversized stdin line returns -32600 and server keeps serving subsequent valid requests.
        huge = (b"x" * (mod.MAX_REQUEST_BYTES + 200)) + b"\n"
        ping = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8") + b"\n"
        out = io.StringIO()
        rc = mod.serve_stdio(mgr, stdin_buf=io.BytesIO(huge + ping), stdout_stream=out)
        self.assertEqual(rc, 0)
        lines = [json.loads(ln) for ln in out.getvalue().splitlines()]
        self.assertEqual(lines[0]["error"]["code"], -32600)
        self.assertEqual(lines[1], {"jsonrpc": "2.0", "id": 9, "result": {}})

    def test_payload_profiles_and_model_override(self) -> None:
        mgr_oa = WorkerManager(default_model="qwen-coder", profile="openai")
        st = WorkerState(
            worker_id="wrk-1", role="R", mode="audit", model="qwen-coder",
            workspace=self.ws, task="t", allowed_paths=[], allowed_resolved=[],
            max_turns=4, timeout_s=30, verify_cmd=None, effort="max",
        )
        p_oa = mgr_oa._build_chat_payload(st, [{"role": "user", "content": "hi"}], None)
        self.assertEqual(p_oa["model"], "qwen-coder")
        self.assertNotIn("top_k", p_oa)
        self.assertNotIn("thinking", p_oa)

        mgr_ds = WorkerManager(default_model="deepseek-v4", profile="deepseek")
        p_ds = mgr_ds._build_chat_payload(st, [{"role": "user", "content": "hi"}], None)
        self.assertEqual(p_ds["top_k"], 0)
        self.assertEqual(p_ds["reasoning_effort"], "max")
        self.assertEqual(p_ds["thinking"], {"type": "enabled"})
        self.assertEqual(p_ds["session_id"], "wrk-1")

        with unittest.mock.patch.object(mgr_oa, "_run_worker", lambda s: s.done_event.set()):
            res = mgr_oa.spawn({"role": "R", "task": "t", "workspace": str(self.ws), "model": "custom-model"})
        self.assertEqual(res["model"], "custom-model")

    def test_head_tail_truncate_and_sse_parser(self) -> None:
        text = "HEADER\n" + ("x" * 5000) + "\nAssertionError: expected 1 got 2"
        pruned = mod._truncate(text, limit=300, tail_chars=80)
        self.assertTrue(pruned.startswith("HEADER\n") and pruned.endswith("AssertionError: expected 1 got 2"))

        chunks = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"more","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_","arguments":"{\\"path\\":"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"\\"a.py\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":64}}}\n',
            b"data: [DONE]\n",
        ]
        parsed = mod._parse_sse_stream(chunks)
        msg = parsed["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "think more")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 64)

        err_chunks = [
            b'data: {"error":{"message":"engine connection lost","type":"server_error"}}\n',
            b"data: [DONE]\n",
        ]
        with self.assertRaises(RuntimeError) as ctx:
            mod._parse_sse_stream(err_chunks)
        self.assertIn("engine connection lost", str(ctx.exception))

    def test_followup_overlap_search_fallback_and_parallel_tools(self) -> None:
        mgr = WorkerManager()
        state = WorkerState(
            worker_id="wrk-fu1", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="init", allowed_paths=[], allowed_resolved=[],
            max_turns=4, timeout_s=30, verify_cmd=None, status="completed", turns_used=2,
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "init"}, {"role": "assistant", "content": "ok"}],
        )
        state.done_event.set()
        mgr._workers["wrk-fu1"] = state
        with unittest.mock.patch.object(mgr, "_run_worker", lambda s: s.done_event.set()):
            out = mgr.followup({"worker_id": "wrk-fu1", "message": "now check line 10", "extra_turns": 3})
        self.assertEqual(out["max_turns"], 5)

        busy = WorkerState(
            worker_id="wrk-busy", role="Coder1", mode="code", model="m",
            workspace=self.ws, task="edit", allowed_paths=["src"],
            allowed_resolved=[(self.ws / "src").resolve()], max_turns=4, timeout_s=30, verify_cmd=None,
        )
        mgr._workers["wrk-busy"] = busy
        with self.assertRaises(ValueError) as ctx:
            mgr.spawn({
                "role": "Coder2", "task": "edit", "workspace": str(self.ws),
                "mode": "code", "allow_non_git_scratch": True, "allowed_paths": ["src/app.py"],
            })
        self.assertIn("overlap", str(ctx.exception))

        # Pattern starting with '--' works with both rg and pure-Python fallback.
        (self.ws / "src" / "app.py").write_text("flag = '--hard-end-idx'\n", encoding="utf-8")
        out_rg = mgr._exec_tool(busy, "search_code", json.dumps({"pattern": "--hard-end-idx"}))
        self.assertIn("src/app.py:1:", out_rg)
        with unittest.mock.patch("shutil.which", return_value=None):
            out_py = mgr._exec_tool(busy, "search_code", json.dumps({"pattern": "--hard-end-idx"}))
        self.assertIn("src/app.py:1:", out_py)

        # Parallel read-only batch executes concurrently and preserves order.
        par_state = WorkerState(
            worker_id="wrk-par", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="read 3", allowed_paths=[], allowed_resolved=[],
            max_turns=3, timeout_s=30, verify_cmd=None,
        )
        responses = [
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'}},
                            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/other.py"}'}},
                            {"id": "c3", "type": "function", "function": {"name": "list_files", "arguments": '{"path":"src"}'}},
                        ],
                    },
                }],
            },
            {"choices": [{"finish_reason": "stop", "message": {"content": "ALL_DONE"}}]},
        ]
        barrier = threading.Barrier(3, timeout=3.0)
        orig_exec = mgr._exec_tool

        def slow_exec(st, name, raw_args):
            barrier.wait()
            return orig_exec(st, name, raw_args)

        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=responses), \
                unittest.mock.patch.object(mgr, "_exec_tool", side_effect=slow_exec):
            mgr._run_worker(par_state)
        self.assertEqual(par_state.status, "completed")
        tool_msgs = [m for m in par_state.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["c1", "c2", "c3"])

    def test_final_turn_kv_preservation_and_cancel_race(self) -> None:
        mgr = WorkerManager()
        state = WorkerState(
            worker_id="wrk-final", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="inspect", allowed_paths=[], allowed_resolved=[],
            max_turns=2, timeout_s=30, verify_cmd=None,
        )
        captured: list[tuple[list[dict], list[dict] | None, str]] = []
        responses = [
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'}}],
                    },
                }],
            },
            {"choices": [{"finish_reason": "stop", "message": {"content": "FINAL_REPORT"}}]},
        ]

        def fake_call(st, msgs, tools, deadline, *, tool_choice="auto"):
            captured.append((list(msgs), tools, tool_choice))
            return responses[len(captured) - 1]

        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=fake_call):
            mgr._run_worker(state)
        self.assertEqual(captured[1][1], captured[0][1])
        self.assertEqual(captured[1][2], "none")
        self.assertFalse(any("Final turn:" in str(m.get("content", "")) for m in state.messages))

        # Cancel race: if cancel_event is set when upstream raises, status MUST remain "cancelled" (not "failed").
        c_state = WorkerState(
            worker_id="wrk-can", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="t", allowed_paths=[], allowed_resolved=[],
            max_turns=2, timeout_s=30, verify_cmd=None,
        )
        c_state.cancel_event.set()
        with unittest.mock.patch.object(mgr, "_call_upstream", side_effect=RuntimeError("aborted")):
            mgr._run_worker(c_state)
        self.assertEqual(c_state.status, "cancelled")

    def test_rule_policy_read_only_sealed_and_blocked_commands(self) -> None:
        policy = RulePolicy.from_json(Path(__file__).resolve().parents[1] / "examples" / "policy.example.json")
        mgr = WorkerManager(policy=policy)

        frozen_dir = self.ws / "benchmarks" / "frozen"
        data_dir = self.ws / "data"
        frozen_dir.mkdir(parents=True)
        data_dir.mkdir(parents=True)
        (frozen_dir / "ledger.csv").write_text("model,score\nbase,0.9\n", encoding="utf-8")
        (data_dir / "sealed_holdout.csv").write_text("row,1\n", encoding="utf-8")
        (data_dir / "train.csv").write_text("row,2\n", encoding="utf-8")

        audit = WorkerState(
            worker_id="wrk-pol-r", role="Auditor", mode="audit", model="m",
            workspace=self.ws, task="audit", allowed_paths=[], allowed_resolved=[],
            max_turns=4, timeout_s=30, verify_cmd=None,
        )
        # System prompt injects custom policy rule.
        self.assertIn("Holdout datasets", mgr._build_system_prompt(audit))
        # Read-only path allows reads, blocks spawn/writes.
        self.assertIn("base,0.9", mgr._exec_tool(audit, "read_file", json.dumps({"path": "benchmarks/frozen/ledger.csv"})))
        with self.assertRaises(ValueError) as ctx:
            mgr.spawn({
                "role": "Coder", "task": "edit", "workspace": str(self.ws),
                "mode": "code", "allow_non_git_scratch": True,
                "allowed_paths": ["benchmarks/frozen/ledger.csv"],
            })
        self.assertIn("read_only_path", str(ctx.exception))

        # Sealed file blocked from read, hidden from list_files & search_code.
        self.assertIn("sealed_file", mgr._exec_tool(audit, "read_file", json.dumps({"path": "data/sealed_holdout.csv"})))
        listed = mgr._exec_tool(audit, "list_files", json.dumps({"path": "data"}))
        self.assertIn("data/train.csv", listed)
        self.assertNotIn("sealed_holdout.csv", listed)
        with unittest.mock.patch("shutil.which", return_value=None):
            self.assertEqual(mgr._exec_tool(audit, "search_code", json.dumps({"pattern": "row,1", "path": "data"})), "(no matches)")

        # Policy blocks custom verify commands at spawn and defensively in run_verify.
        self.assertIsNotNone(mod._validate_verify_cmd("terraform destroy -auto-approve", self.ws, policy=policy))
        code_st = WorkerState(
            worker_id="wrk-pol-c", role="Coder", mode="code", model="m",
            workspace=self.ws, task="edit", allowed_paths=["src/app.py"],
            allowed_resolved=[(self.ws / "src" / "app.py").resolve()],
            max_turns=4, timeout_s=30, verify_cmd="docker system prune -f",
        )
        self.assertIn("blocked_command", mgr._exec_tool(code_st, "run_verify", "{}"))

    def test_cross_platform_stale_state_pruning(self) -> None:
        state_dir = self.ws / ".state"
        state_dir.mkdir()
        dead = state_dir / "pid-99999999.json"
        alive = state_dir / f"pid-{os.getpid()}.json"
        dead.write_text("{}", encoding="utf-8")
        alive.write_text("{}", encoding="utf-8")
        old_ts = 1_000_000.0
        os.utime(dead, (old_ts, old_ts))
        os.utime(alive, (old_ts, old_ts))
        _ = WorkerManager(state_dir=state_dir)
        self.assertFalse(dead.exists())
        self.assertTrue(alive.exists())


if __name__ == "__main__":
    unittest.main()
