# Diagnosing subagent startup and Auto routing

For an ordinary worker in the daemon, look next to its transcript at `<agent-dir>/session-artifacts/<parent-session-id>/<child-id>/rlm-diagnostics.ndjson`. This local file does not drive routing, billing, replay or model context. It contains IDs, catalog selectors, measurements and categorical outcomes, not prompts, names, paths, answers, raw provider replies or error messages. Treat it as private. There is no remote telemetry sink for it.

Each line is one observation (`v: 1`, `atMs` in Unix milliseconds). Writes are best effort and off the launch path. Read by event, not file order; ignore an incomplete trailing line. A missing record is unknown. No history is backfilled. Rejected spawns, unpersisted parents, factory jobs, Decision API children, refinements and inline mode are outside this trace.

| Event | Interpretation |
| --- | --- |
| `spawned` | `childId`, `sessionId`, `parentSessionId`, `parentModel`, resolved `model`, `parentTurnActive`, `admissionMs` (through worker creation, including selection), and `selection`. The child transcript is authoritative for the model that actually ran. |
| `kickoff` | `dispatchDelayMs` from registration to first prompt send; `promptMs` through acknowledgment, including any recovery. `outcome` is `admitted`, `confirmedOnDisk`, `retried` or `failed`. This is not time to first token. |
| `settled` | Terminal `status`, `durationMs` from registration to verdict, whether the parent saw a reply and whether there was an answer. `observedCostUsd` is the latest positive child cost estimate available at settlement, not a final bill. |
| `collected` | First settled result returned via collect. `deleted: true` denotes a cancellation receipt, not retrieval of the answer. Repeated polls do not count as more results. |
| `parentFollowUp` | A subsequent message to an already settled child was acknowledged; `collected` indicates whether collection had been observed. This best-effort observation skips busy registries. A follow-up can be a new task, not necessarily rework. |

`selection.mode` is `auto`, `fixed`, `inherit` or `disabled`. With Auto, a null `selection.fallback` means the routed selector passed final resolution, **even if it matches the parent**. `noDecision` or `modelRejected` means the parent was used instead. `selection.router` records:

- `routerModel`, `latencyMs`, `selectedTier`, total eligible `candidateCount` and the first 24 eligible `candidates` in routing order, with tiers. This cap affects only diagnostics. Unusable selector shapes are redacted.
- `fallback`: `null` for a valid pick, `firstCandidate` for a within-tier default, or a failure category such as `noCandidates`, `missingConfig`, `timeout`, `requestFailed` or `invalidReply`. A tier with only one eligible option does not require a separate pick.
- `routerInputTokens`, `routerOutputTokens` and `routerCostUsd` when available. Unknown cost is `null`, not zero. The structured Jev endpoint reports token counts, not a guaranteed USD price. The streaming path may use catalog estimates. No estimated charge is inserted into the usage ledger.

Inspect decisions locally, for example:

```sh
find ~/.prime/agent/session-artifacts -name rlm-diagnostics.ndjson -exec jq -c 'select(.event=="spawned") | {sessionId, parentModel, model, selection}' {} +
```

For comparisons, join `sessionId` to the child's own `usage-ledger/<sessionId>.jsonl` and use the parent-child edges for grouping. Do not add a settled estimate to ledger spend. To assess quality, join an independent test or reviewer label (accepted, reworked, unknown) by `sessionId`. A stop, collection or later contact alone does not establish acceptance. Compare elapsed time to an accepted result; parallel child durations overlap.
