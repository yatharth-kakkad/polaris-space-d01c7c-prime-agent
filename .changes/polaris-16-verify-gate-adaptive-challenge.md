---
minor:
  - core
  - runtime
---

Add a bounded 1-shot stop-hook continuation gate when code files are edited and observed or explicit `rlm.verify` checks remain `stale` or `failed` (ignoring read-only diagnostics and doc-only edits), deduplicate unchanged passive observer JSONL commits, track edits inside workspace `/tmp` checkouts, and extend `rlm.verify.challenge` with adaptive `mode="auto" | "contract" | "artifact"` early-assumption and late-diff clean-room review modes.
