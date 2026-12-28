# local-llm-workers-mcp

A zero-dependency Python stdio MCP server (JSON-RPC 2.0, MCP `2024-11-05`) that dispatches bounded, parallel audit and scoped-code sub-agents onto any local OpenAI-compatible LLM inference server (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`, or [`spark-router`](https://github.com/ZainAlzh/spark-router)). Part of [github.com/ZainAlzh](https://github.com/ZainAlzh).

[![CI](https://github.com/ZainAlzh/local-llm-workers-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/ZainAlzh/local-llm-workers-mcp/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/worker-sandbox-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/worker-sandbox-light.png">
  <img alt="local-llm-workers-mcp stdio JSON-RPC lifecycle, audit vs scoped code sandboxing, and warm KV followup architecture" src="assets/worker-sandbox-dark.png" width="100%">
</picture>

## Why I built this

When you run a frontier coding agent as the lead orchestrator alongside a fast local GPU server, you want to offload bounded read-only codebase audits and tightly scoped file edits to local GPUs without handing local models unrestricted shell access or letting concurrent workers trample each other's files.

`local-llm-workers-mcp` puts a strict sandbox and lifecycle layer in front of any OpenAI-compatible `/v1/chat/completions` stream using pure Python stdlib (`0` third-party runtime dependencies).

## Architecture

- **Six MCP lifecycle tools:** `worker_health`, `worker_spawn`, `worker_followup`, `worker_wait`, `worker_status`, and `worker_cancel`.
- **Two strict isolation modes:**
  - **`audit` (default):** Read-only workspace inspection (`list_files`, `read_file`, `search_code` with automatic ripgrep/Python fallback, `git_info`). Zero write or shell tools.
  - **`code`:** Scoped implementation requiring a non-protected git branch (refuses `main`, `master`, `HEAD` by default), an explicit `allowed_paths` allowlist, concurrent path-overlap rejection across running workers, atomic temp-file writes, optional single-command `run_verify` (`shell=False`, rejecting shell chaining and `sh -c` wrappers), and automatic unified `git diff` capture on completion.
- **Parallel read-only execution + warm KV-cache continuations:** Executes contiguous read-only tool batches up to 8-way in parallel (`ThreadPoolExecutor`) while preserving exact `tool_call_id` ordering and executing mutating/verify tools sequentially. Retains finished worker histories (up to 20) for warm-KV `worker_followup` turns, and keeps `tools` in the final-turn payload under `tool_choice="none"` with an ephemeral nudge so the inference server keeps its KV prefix cache hot.
- **Pluggable workspace policy (`RulePolicy` / `PolicyHook`):** Configure read-only globs, sealed files (blocked from reads and hidden from listings/search), blocked command regexes, and custom system prompt rules via `--policy-file` (`examples/policy.example.json`), layered over built-in symlink-escape and secret-file guards.
- **Bounded wire framing:** Head+tail output truncation (`18,000` char cap, preserving the final `3,000` chars of tracebacks/test summaries), `24,000` byte read cap, progressive response trimming, and `512 KB` framing limits without crashing on oversized stdin lines.

## Quickstart

Install and run the test suite (31 pytest tests including 28 subtests, Linux & macOS, zero GPU or external packages required):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

Run as a stdio MCP server (see `examples/mcp-client.example.json`):

```sh
local-llm-workers-mcp \
  --base-url http://127.0.0.1:8100 \
  --model default-model \
  --profile openai \
  --policy-file examples/policy.example.json
```

Pass `--profile deepseek` when targeting DeepSeek-V4/R1 reasoning endpoints that accept `reasoning_effort`, `thinking`, `top_k`, and `session_id`.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
