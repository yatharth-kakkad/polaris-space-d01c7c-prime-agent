---
patch:
  - core
  - daemon
  - runtime
---

Fix Fireworks GLM-5.3/5.4 thinking-only HTTP 400 errors on `rlm.query`/`rlm.map` (use `ThinkingLevel::Low` when `model.reasoning` is true) and add bounded transient retry on connection/429/5xx errors; add positional `data` support to `rlm.query`, optional single-arg `rlm.map([prompts])`, and transparent >64 auto-chunking; suppress stale wakes from superseded auto-backgrounded `cell-done` completions on already-idle sessions so completed final answers are never overwritten; exclude internal daemon `.orphans.jsonl` and `~/.prime/agent/` paths from passive verification watch sets; and sharpen `usage.md` guidance for cold spec-only falsifying inputs and resumed REPL state.
