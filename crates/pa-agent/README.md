# pa-agent

The agent loop.

## Scope
Drives provider streams, dispatches tools, sequences turns and queued messages, and propagates cancellation. The caller supplies continuation and stop hooks.

## Non-goals
No tool implementations (pa-core), providers (pa-ai), session persistence, or UI. Tools implement `AgentTool`.

## Public API
`run_agent_loop` and `run_agent_loop_continue` drive the loop. `Agent::run_status` reads the configured model, thinking level and streaming flag together, without copying the transcript. `Agent::state` provides the full snapshot. `Agent::reserve_idle` reserves the boundary after a complete run against new admissions. Keep its guard only for short context commits; release it before model calls or contended storage locks.

## Depends on
No workspace dependencies.
