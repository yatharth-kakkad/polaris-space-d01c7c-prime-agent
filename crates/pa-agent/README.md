# pa-agent

The agent loop.

## Scope
Drives provider streams, dispatches tools, sequences turns and queued messages, and propagates cancellation. The caller supplies continuation and stop hooks.

## Non-goals
No tool implementations (pa-core), providers (pa-ai), session persistence, or UI. Tools implement `AgentTool`.

## Public API
`run_agent_loop` and `run_agent_loop_continue` drive the loop. `Agent::run_status` reads the configured model, thinking level and streaming flag together, without copying the transcript. `Agent::state` provides the full snapshot. `Agent::reserve_idle` reserves the boundary after a complete run against new admissions. Keep its guard only for short context commits; release it before model calls or contended storage locks.

`Agent::set_ready_input_hook` installs a synchronous, per-run source of already available input. It runs only when a nonterminating tool batch already requires another model request and no steering owns that request. The source receives the run model and thinking level and returns at most one message. It must not block or start work. An offered message follows normal message events and context ordering. It cannot start a turn, bypass a stop, or turn a completion into verification evidence.

`AbortSignal::wait_for_abort_or_close` consumes a background listener's signal so it does not keep the run alive. It returns `true` on abort or `false` when the last owner drops without aborting. `AbortSignal::aborted` still waits only for an abort.

## Depends on
No workspace dependencies.
