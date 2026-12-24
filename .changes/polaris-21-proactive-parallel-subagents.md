---
patch:
  - core
---

Replace the defensive anti-spawning framing in `usage.md` and `SubagentEffort::Medium`/`High` with an affirmative plan-to-parallel fan-out contract: when a task or plan has 2+ disjoint deliverables, independent modules/files, or independent research/verification tracks, launch disjoint workers together via `rlm.spawn_many` (with `isolate=True` whenever parallel workers edit the same repository, merging via `rlm.sandbox.apply(handle)`) instead of grinding sequentially in the root session, while keeping single-step tasks local and using `rlm.query`/`rlm.map` for stateless chunk extraction.
