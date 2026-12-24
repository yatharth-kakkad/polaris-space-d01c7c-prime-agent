---
minor:
  - types
  - telemetry
  - core
  - daemon
  - runtime
---

Add native durable verification obligations (`rlm.verify.expect`, `run`, `record`, `waive`, `status`, `clear`) and a bounded single-shot clean-room blind challenger (`rlm.verify.challenge`) across `pa-types`, `pa-telemetry`, `pa-core`, `pa-daemon`, and `prime-agent-runtime`, with immutable probe hashing, watched-file staleness invalidation, real-vs-mock separation, compaction continuity, soft plan-completion warnings, and zero overhead when unused.
