---
patch:
  - core
  - daemon
---

Restore lean default delegation discipline in `usage.md` (keeping single-model sessions without `subagentEffort` fast and low-cost while preserving proactive parallel fan-out and `isolate=True` worktrees in `SubagentEffort::Medium` and `SubagentEffort::High`), and suppress superseded `cell-done`-only inbox arrival rows at dequeue time in `pa-daemon` so stale completions queued while newer `python_repl` cells ran can never wake a post-answer turn and overwrite a completed final answer.
