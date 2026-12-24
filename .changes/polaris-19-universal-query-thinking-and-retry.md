---
patch:
  - core
  - runtime
---

Make `rlm.query` and `rlm.map` thinking-level resolution, `max_tokens` headroom, and transient retries fully model- and provider-agnostic: single `rlm.query` inherits the parent session's live thinking level (clamped via `thinkingLevelMap`), parallel `rlm.map` picks the model's lightest supported level (`Off` only when explicitly supported, otherwise clamping upward to `Minimal`/`Low`/`Medium`/`High`), both accept an explicit `thinking=` override and model-native `max_tokens` headroom (`16,384` default when reasoning, `4,096` when off, capped at `model.max_tokens`), unlisted/custom models automatically fall back once on thinking-rejection 400s and cache the working level, and transient retries cover `408`/`429`/`5xx`/`529`/connection/EOF/DNS errors across all providers.
