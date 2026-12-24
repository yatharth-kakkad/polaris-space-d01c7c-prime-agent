---
minor:
  - types
  - telemetry
  - core
  - daemon
  - runtime
---

Add native durable verification obligations (`rlm.verify.expect`, `run`, `record`, `waive`, `invalidate`, `status`, `clear`), a lightweight passive background observer (automatically tracking ambient pre-edit repro failures, post-edit checks, mock-only scope, and watched-file/unverified-edit staleness even when `rlm.verify` is not explicitly invoked), and a bounded single-shot clean-room blind challenger (`rlm.verify.challenge`) across `pa-types`, `pa-telemetry`, `pa-core`, `pa-daemon`, and `prime-agent-runtime`, with zero overhead when idle.
