---
minor:
  - core
  - daemon
  - runtime
---

Fix the `.16` late-wake answer-overwrite race by suppressing redundant `[child-exited: no-reply ...]` follow-up notices while a blocking `rlm.collect(..., timeout_ms > 0)` waits on or has already settled a child; add Tier 1 lightweight stateless typed REPL recursion (`rlm.query` / `rlm.map`) billed cleanly to the session's active model with zero kernel boots and zero stray wakes; add general-purpose zero-pollution ephemeral Git worktree / APFS copy-on-write isolation directly to `rlm.spawn(..., isolate=True)` and `rlm.spawn_many` (`rlm.sandbox.diff/apply/cleanup` + dead-PID orphan sweeper); filter unexecuted placeholder claims in `rlm.verify.challenge`; and streamline the RLM prompt surface.
