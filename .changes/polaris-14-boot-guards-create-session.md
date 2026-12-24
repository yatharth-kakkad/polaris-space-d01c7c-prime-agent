---
patch:
  - kernel
  - daemon
  - agent
  - ai
  - runtime
---

Batch kernel bootstrap probes into a single cancelable check with override disk memoization and cancelable speculative prewarm; suppress duplicate aborted `cell-done` wakes after explicit `stop_cell`; fix `#41` `BusyWait` pagination false positives and empty `collect` timeout leaks; fix `BashHandle` exit publication ordering and SSE `error: false/0` handling; make `rlm.create_session` create truly independent top-level depth-0 chats with the 1–3 word title contract; trim runaway assistant trailing newlines and strip fabricated `<harness_notice kind="inbox">` EOT tails; and add concise RLM verification/source-grounding guidance.
