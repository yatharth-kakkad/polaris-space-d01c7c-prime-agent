---
patch:
  - core
---

Default both `rlm.query` and `rlm.map` to the model's lightest supported thinking level with tighter default token caps (`4,096`/`2,048` single, `2,048`/`1,024` batch, still overrideable via `thinking=` / `max_tokens=`), tighten the stateless system contract and typed JSON extractor to prevent prose drift, guard passive `rlm.verify` against treating unexecuted `rlm.query`/`rlm.map` prose as code verification, and add an explicit anti-sleep-polling / targeted-test rule in `usage.md`.
