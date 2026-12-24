//! Daemon bridge for native `rlm.session.get_model` / `rlm.session.set_model`:
//! authoritative state snapshots, immediate idle apply, turn-boundary apply,
//! durable JSONL rows, and standard daemon event broadcasts (`model_changed`,
//! `thinking_level_changed`, `service_tier_changed`, `session_state`) plus
//! roster deltas so all attached UIs stay synced.

use std::sync::{Arc, Mutex, Weak};

use pa_core::session_engine::turn_boundary::{
    service_tier_wire_name, PendingModelChange, SessionModelHost, SessionModelHostFuture,
    SessionModelState,
};
use pa_types::ai::{get_supported_thinking_levels, Model, ServiceTier};
use serde_json::{json, Value};

use crate::agent_engine::AgentSessionEngine;
use crate::engine::{EngineModelSelection, SessionEngine as _, SessionModelAppliedEvent};
use crate::roster_activity::RosterPushQueue;
use crate::worker::{emit_worker_event_with, EventPump, SessionCore};

/// Applied outcome produced by [`AgentSessionEngine::apply_session_model_change`].
#[derive(Debug, Clone)]
pub(crate) struct AppliedSessionModelChange {
    pub(crate) state: SessionModelState,
    pub(crate) event: SessionModelAppliedEvent,
}

fn model_supports_service_tier(model: Option<&Model>, tier: ServiceTier) -> bool {
    match model {
        Some(model) => {
            pa_types::ai::supports_service_tier_fields(&model.provider, &model.api, &model.id, tier)
        }
        None => tier == ServiceTier::Default,
    }
}

fn clamp_tier_for_model(model: Option<&Model>, tier: ServiceTier) -> ServiceTier {
    match tier {
        ServiceTier::Default => ServiceTier::Default,
        other if model_supports_service_tier(model, other) => other,
        _ => ServiceTier::Default,
    }
}

/// Build the client-facing `session_state` event body from live state.
#[must_use]
pub(crate) fn session_state_event_value(state: &SessionModelState) -> Value {
    let model_selector = if state.provider.is_empty() {
        state.model_id.clone()
    } else {
        format!("{}/{}", state.provider, state.model_id)
    };
    json!({
        "type": "session_state",
        "model": model_selector,
        "provider": state.provider,
        "modelId": state.model_id,
        "modelName": state.model_name,
        "thinkingLevel": state.thinking.wire_name(),
        "availableThinkingLevels": state.available_thinking_levels,
        "subagentModel": state.subagent_model,
        "subagentModelSupported": true,
        "subagentDepth": state.subagent_depth,
        "serviceTier": service_tier_wire_name(state.service_tier),
    })
}

impl AgentSessionEngine {
    /// Snapshot authoritative live session model state from the engine.
    #[must_use]
    pub(crate) fn session_model_state(&self, busy: bool) -> SessionModelState {
        let current_model = self.session_model().ok();
        let (provider, model_id, model_name, available_thinking_levels) =
            if let Some(model) = &current_model {
                (
                    model.provider.clone(),
                    model.id.clone(),
                    if model.name.is_empty() {
                        model.id.clone()
                    } else {
                        model.name.clone()
                    },
                    get_supported_thinking_levels(model)
                        .into_iter()
                        .map(|level| level.wire_name().to_string())
                        .collect(),
                )
            } else {
                let (provider, model_id) = self.model_identity();
                let provider = provider.unwrap_or_default();
                let model_id = model_id.unwrap_or_default();
                (
                    provider,
                    model_id.clone(),
                    model_id,
                    vec!["off".to_string()],
                )
            };
        let thinking = self.effective_thinking();
        let subagent_model = self.subagent_model();
        let subagent_depth = self
            .rlm_max_depth_status()
            .get("maxDepth")
            .and_then(Value::as_u64)
            .unwrap_or(u64::from(crate::rlm_children::DEFAULT_RLM_MAX_DEPTH));
        let service_tier = self.active_service_tier().unwrap_or(ServiceTier::Auto);

        SessionModelState {
            current_model,
            provider,
            model_id,
            model_name,
            thinking,
            available_thinking_levels,
            subagent_model,
            subagent_depth,
            service_tier,
            busy,
        }
    }

    /// Apply a validated [`PendingModelChange`] to this engine in safe order
    /// (`model` -> `thinking` -> `subagent_model` -> `subagent_depth` ->
    /// `service_tier`). Must run on a blocking thread (never directly inside
    /// `self.runtime`'s async worker pool).
    ///
    /// # Errors
    ///
    /// Returns an error if the model switch or depth update fails.
    pub(crate) fn apply_session_model_change(
        &self,
        change: PendingModelChange,
    ) -> anyhow::Result<AppliedSessionModelChange> {
        let cwd = self.cwd();
        let agent_dir = self.config.agent_dir.clone();
        let previous_thinking = self.effective_thinking();

        let mut model_changed: Option<(String, String)> = None;
        if let Some((provider, model_id)) = change.model {
            let switched = self.switch_model(EngineModelSelection {
                provider: Some(provider.clone()),
                model: Some(model_id.clone()),
                api_key: None,
                thinking: None,
            });
            if !switched {
                anyhow::bail!("Model switch to \"{provider}/{model_id}\" failed");
            }
            let mut settings = pa_core::settings::SettingsManager::create(&cwd, &agent_dir);
            let _ = settings.set_default_model_and_provider(&provider, &model_id);
            model_changed = Some((provider, model_id));
        }

        let mut thinking_changed: Option<String> = None;
        if let Some(requested_thinking) = change.thinking {
            let _ = self.switch_thinking_level(requested_thinking);
            let effective = self.effective_thinking();
            if effective != previous_thinking {
                let reasoning = self
                    .session_model()
                    .is_ok_and(|model| pa_types::ai::supports_thinking(&model));
                if reasoning || effective != pa_types::ai::ModelThinkingLevel::Off {
                    let mut settings = pa_core::settings::SettingsManager::create(&cwd, &agent_dir);
                    let _ = settings.set_default_thinking_level(
                        pa_core::settings::ThinkingLevelSetting::from_model_level(effective),
                    );
                }
                thinking_changed = Some(effective.wire_name().to_string());
            }
        } else if model_changed.is_some() {
            let effective = self.effective_thinking();
            if effective != previous_thinking {
                thinking_changed = Some(effective.wire_name().to_string());
            }
        }

        if let Some(subagent_model) = change.subagent_model {
            self.set_subagent_model(subagent_model.into_option());
        }

        if let Some(depth) = change.subagent_depth {
            self.set_rlm_max_depth(depth, false)?;
        }

        let active_model = self.session_model().ok();
        let service_tier_requested = change.service_tier;
        let service_tier_effective = if let Some(requested_tier) = service_tier_requested {
            let effective = clamp_tier_for_model(active_model.as_ref(), requested_tier);
            self.configure_service_tier(Some(effective));
            if model_supports_service_tier(active_model.as_ref(), requested_tier) {
                let mut settings = pa_core::settings::SettingsManager::create(&cwd, &agent_dir);
                let _ = settings.set_default_service_tier(requested_tier);
            }
            effective
        } else if model_changed.is_some() {
            let current_tier = self.active_service_tier();
            match current_tier {
                Some(tier) => {
                    let effective = clamp_tier_for_model(active_model.as_ref(), tier);
                    self.configure_service_tier(Some(effective));
                    effective
                }
                None => ServiceTier::Auto,
            }
        } else {
            self.active_service_tier().unwrap_or(ServiceTier::Auto)
        };

        let state = self.session_model_state(false);
        let session_state = session_state_event_value(&state);
        let event = SessionModelAppliedEvent {
            model_changed,
            thinking_changed,
            service_tier_requested,
            service_tier_effective,
            session_state,
        };
        Ok(AppliedSessionModelChange { state, event })
    }
}

/// Apply one [`SessionModelAppliedEvent`] to `SessionCore` (durable JSONL rows
/// and service-tier fields) and return the client-facing daemon events to
/// broadcast (`model_changed`, `thinking_level_changed`,
/// `service_tier_changed`, `session_state`).
#[must_use]
pub(crate) fn apply_session_model_event_to_core_locked(
    core: &mut SessionCore,
    event: &SessionModelAppliedEvent,
) -> Vec<Value> {
    let mut frames = Vec::new();

    if let Some((provider, model_id)) = &event.model_changed {
        if let Some(store) = core.store.as_mut() {
            let _ = store.persist_entry(
                "model_change",
                json!({ "provider": provider, "modelId": model_id }),
            );
        }
        let thinking_level = event
            .session_state
            .get("thinkingLevel")
            .and_then(Value::as_str)
            .unwrap_or("off");
        frames.push(json!({
            "type": "model_changed",
            "provider": provider,
            "modelId": model_id,
            "model": format!("{provider}/{model_id}"),
            "thinkingLevel": thinking_level,
        }));
    }

    if let Some(level) = &event.thinking_changed {
        if let Some(store) = core.store.as_mut() {
            let _ = store.persist_entry("thinking_level_change", json!({ "thinkingLevel": level }));
        }
        frames.push(json!({
            "type": "thinking_level_changed",
            "level": level,
        }));
    }

    let previous_active_tier = core.active_service_tier;
    if let Some(requested_tier) = event.service_tier_requested {
        let preference_changed = core.service_tier != Some(requested_tier);
        core.service_tier = Some(requested_tier);
        core.active_service_tier = Some(event.service_tier_effective);
        if preference_changed {
            if let Some(store) = core.store.as_mut() {
                let _ = store.persist_entry(
                    "service_tier_change",
                    json!({ "serviceTier": requested_tier }),
                );
            }
        }
    } else if event.model_changed.is_some() && core.service_tier.is_some() {
        core.active_service_tier = Some(event.service_tier_effective);
    }

    if core.active_service_tier != previous_active_tier {
        let active = core.active_service_tier.unwrap_or(ServiceTier::Auto);
        frames.push(json!({
            "type": "service_tier_changed",
            "serviceTier": service_tier_wire_name(active),
        }));
    }

    frames.push(event.session_state.clone());
    frames
}

/// Daemon [`SessionModelHost`] wired from `Worker` into `AgentSessionEngine`.
pub(crate) struct DaemonSessionModelHost {
    engine: Weak<AgentSessionEngine>,
    core: Arc<Mutex<SessionCore>>,
    events: Arc<EventPump>,
    roster_pushes: RosterPushQueue,
}

impl DaemonSessionModelHost {
    #[must_use]
    pub(crate) fn new(
        engine: Weak<AgentSessionEngine>,
        core: Arc<Mutex<SessionCore>>,
        events: Arc<EventPump>,
        roster_pushes: RosterPushQueue,
    ) -> Self {
        Self {
            engine,
            core,
            events,
            roster_pushes,
        }
    }
}

impl SessionModelHost for DaemonSessionModelHost {
    fn snapshot(&self) -> SessionModelHostFuture<SessionModelState> {
        let engine = self.engine.clone();
        let core = Arc::clone(&self.core);
        Box::pin(async move {
            let Some(engine) = engine.upgrade() else {
                anyhow::bail!("the session ended before the request could be served");
            };
            let busy = core.lock().unwrap().busy;
            // Read live engine state off the async executor (model resolution
            // may consult disk-backed settings/catalog caches).
            let state = tokio::task::spawn_blocking(move || engine.session_model_state(busy))
                .await
                .map_err(|error| anyhow::anyhow!("session model snapshot task failed: {error}"))?;
            Ok(state)
        })
    }

    fn apply_immediately(
        &self,
        change: PendingModelChange,
    ) -> SessionModelHostFuture<SessionModelState> {
        let engine = self.engine.clone();
        let core = Arc::clone(&self.core);
        let events = Arc::clone(&self.events);
        let roster_pushes = self.roster_pushes.clone();
        Box::pin(async move {
            let Some(engine) = engine.upgrade() else {
                anyhow::bail!("the session ended before the request could be served");
            };
            let applied =
                tokio::task::spawn_blocking(move || engine.apply_session_model_change(change))
                    .await
                    .map_err(|error| {
                        anyhow::anyhow!("session model apply task failed: {error}")
                    })??;
            let frames = {
                let mut core_guard = core.lock().unwrap();
                apply_session_model_event_to_core_locked(&mut core_guard, &applied.event)
            };
            for frame in frames {
                emit_worker_event_with(&core, &events, frame);
            }
            roster_pushes.push();
            Ok(applied.state)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_engine::tests::{admit, faux_engine_with_settings};
    use crate::agent_engine::FAUX_TEST_LOCK;
    use crate::engine::EngineEvent;
    use crate::worker::{Worker, WorkerConfig};
    use pa_core::session_engine::turn_boundary::SubagentModelChange;
    use pa_types::ai::ModelThinkingLevel;

    fn write_faux_models_json(agent_dir: &std::path::Path) {
        std::fs::create_dir_all(agent_dir).unwrap();
        std::fs::write(
            agent_dir.join("models.json"),
            json!({
                "providers": {
                    "battery": {
                        "api": "faux",
                        "baseUrl": "http://127.0.0.1:9",
                        "apiKey": "sk-battery",
                        "models": [
                            {
                                "id": "full-a",
                                "name": "Full A",
                                "api": "faux",
                                "reasoning": true,
                                "thinkingLevelMap": {
                                    "off": "none",
                                    "minimal": "minimal",
                                    "low": "low",
                                    "medium": "medium",
                                    "high": "high",
                                    "xhigh": "xhigh",
                                    "max": "max"
                                },
                                "input": ["text"],
                                "contextWindow": 100_000,
                                "maxTokens": 4096
                            },
                            {
                                "id": "capped-b",
                                "name": "Capped B",
                                "api": "faux",
                                "reasoning": true,
                                "thinkingLevelMap": {
                                    "off": null,
                                    "minimal": null,
                                    "low": "low",
                                    "medium": "medium",
                                    "high": "high"
                                },
                                "input": ["text", "image"],
                                "contextWindow": 200_000,
                                "maxTokens": 4096
                            }
                        ]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn turn_boundary_applies_scheduled_model_change_and_emits_session_events() {
        let _faux = FAUX_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (engine, dir) =
            faux_engine_with_settings(&json!({ "responses": [{ "text": "seed reply" }] }), 1);
        write_faux_models_json(&dir.path().join("agent"));
        admit(&engine, "seed turn".to_string(), &mut Vec::new());

        // Schedule merged model + clamped thinking + subagent_model + depth + tier.
        {
            let guard = engine.session.blocking_lock();
            let session = guard.as_ref().expect("built session");
            engine.runtime.block_on(async {
                session
                    .turn_boundary
                    .schedule_model_change(PendingModelChange {
                        model: Some(("battery".to_string(), "capped-b".to_string())),
                        thinking: None,
                        subagent_model: Some(SubagentModelChange::Set(
                            "battery/full-a".to_string(),
                        )),
                        subagent_depth: Some(3),
                        service_tier: None,
                    })
                    .await;
                session
                    .turn_boundary
                    .schedule_model_change(PendingModelChange {
                        model: None,
                        thinking: Some(ModelThinkingLevel::Max),
                        subagent_model: None,
                        subagent_depth: None,
                        service_tier: Some(ServiceTier::Priority),
                    })
                    .await;
            });
        }

        // Run the real turn boundary and assert EngineEvent::SessionModelApplied.
        let mut emitted = Vec::new();
        let _ = engine.run_turn_boundary(&mut |event| {
            emitted.push(event);
            true
        });
        let applied_event = emitted
            .into_iter()
            .find_map(|event| match event {
                EngineEvent::SessionModelApplied(applied) => Some(applied),
                _ => None,
            })
            .expect("SessionModelApplied emitted at turn boundary");

        let state = engine.session_model_state(false);
        assert_eq!(state.provider, "battery");
        assert_eq!(state.model_id, "capped-b");
        assert_eq!(state.model_name, "Capped B");
        // Max dynamically clamped downward to High for capped-b!
        assert_eq!(state.thinking, ModelThinkingLevel::High);
        assert_eq!(
            state.available_thinking_levels,
            vec!["low", "medium", "high"]
        );
        assert_eq!(state.subagent_model.as_deref(), Some("battery/full-a"));
        assert_eq!(state.subagent_depth, 3);
        assert_eq!(
            applied_event.model_changed,
            Some(("battery".to_string(), "capped-b".to_string()))
        );
        assert_eq!(applied_event.thinking_changed.as_deref(), Some("high"));

        // Pending change is consumed once at the boundary.
        let still_pending = {
            let guard = engine.session.blocking_lock();
            let session = guard.as_ref().expect("built session");
            engine
                .runtime
                .block_on(session.turn_boundary.model_change_pending())
        };
        assert!(!still_pending);

        // Verify the worker core helper emits standard daemon events and persists rows.
        let worker_dir = tempfile::TempDir::new().unwrap();
        let store = crate::session_store::SessionFile::create(
            &worker_dir.path().to_string_lossy(),
            None,
            0,
        );
        let mut core =
            SessionCore::test_core(Some(store), worker_dir.path().to_string_lossy().to_string());
        let frames = apply_session_model_event_to_core_locked(&mut core, &applied_event);
        let types: Vec<&str> = frames
            .iter()
            .filter_map(|frame| frame.get("type").and_then(Value::as_str))
            .collect();
        assert!(types.contains(&"model_changed"), "{types:?}");
        assert!(types.contains(&"thinking_level_changed"), "{types:?}");
        assert!(types.contains(&"session_state"), "{types:?}");
        let session_state = frames
            .iter()
            .find(|frame| frame["type"] == "session_state")
            .unwrap();
        assert_eq!(session_state["model"], "battery/capped-b");
        assert_eq!(session_state["thinkingLevel"], "high");
        assert_eq!(session_state["subagentModel"], "battery/full-a");
        assert_eq!(session_state["subagentDepth"], 3);
    }

    #[allow(clippy::await_holding_lock)] // the faux registry is process-global: the guard must span the async flow
    #[tokio::test]
    async fn daemon_worker_session_model_host_applies_when_idle_and_broadcasts_events() {
        let _faux = FAUX_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::TempDir::new().unwrap();
        let agent_dir = dir.path().join("agent");
        write_faux_models_json(&agent_dir);

        let worker = Arc::new(Worker::new(
            WorkerConfig {
                socket_path: dir.path().join("worker.sock"),
                supervisor_socket_path: std::path::PathBuf::new(),
                token: "tok".to_string(),
                worker_instance_id: String::new(),
                active_session_id: "sess-1".to_string(),
                agent_dir,
                recovery_journal_path: dir.path().join("recovery.jsonl"),
                telemetry_disabled: Some(true),
                script: Some(json!({ "engine": "faux", "responses": [{ "text": "ok" }] })),
            },
            None,
        ));
        let created = worker
            .dispatch("create", &json!({ "noSession": true, "cwd": dir.path() }))
            .await;
        assert!(created.success, "create failed: {created:?}");

        let engine = worker.agent_engine.as_ref().expect("agent engine");
        let host = DaemonSessionModelHost::new(
            Arc::downgrade(engine),
            Arc::clone(&worker.core),
            Arc::clone(&worker.events),
            worker.roster_pushes.clone(),
        );

        let before = host.snapshot().await.expect("snapshot");
        assert!(!before.busy);

        let mut rx = worker.events.subscribe();
        let after = host
            .apply_immediately(PendingModelChange {
                model: Some(("battery".to_string(), "capped-b".to_string())),
                thinking: Some(ModelThinkingLevel::Max),
                subagent_model: Some(SubagentModelChange::Set("battery/full-a".to_string())),
                subagent_depth: Some(4),
                service_tier: Some(ServiceTier::Default),
            })
            .await
            .expect("apply immediately");

        assert_eq!(after.provider, "battery");
        assert_eq!(after.model_id, "capped-b");
        assert_eq!(after.thinking, ModelThinkingLevel::High);
        assert_eq!(after.subagent_model.as_deref(), Some("battery/full-a"));
        assert_eq!(after.subagent_depth, 4);

        // Drain broadcast frames and assert model_changed, thinking_level_changed, session_state.
        let mut seen = Vec::new();
        while let Ok(frame) = rx.try_recv() {
            if let Ok(parsed) = serde_json::from_slice::<Value>(&frame.payload) {
                if let Some(kind) = parsed.pointer("/event/type").and_then(Value::as_str) {
                    seen.push(kind.to_string());
                }
            }
        }
        assert!(seen.iter().any(|kind| kind == "model_changed"), "{seen:?}");
        assert!(
            seen.iter().any(|kind| kind == "thinking_level_changed"),
            "{seen:?}"
        );
        assert!(seen.iter().any(|kind| kind == "session_state"), "{seen:?}");
    }

    #[test]
    fn aborted_turn_clears_pending_model_change() {
        let _faux = FAUX_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (engine, _dir) =
            faux_engine_with_settings(&json!({ "responses": [{ "text": "seed" }] }), 1);
        admit(&engine, "seed".to_string(), &mut Vec::new());
        let guard = engine.session.blocking_lock();
        let session = guard.as_ref().expect("built session");
        engine.runtime.block_on(async {
            session
                .turn_boundary
                .schedule_model_change(PendingModelChange {
                    subagent_depth: Some(4),
                    ..Default::default()
                })
                .await;
            assert!(session.turn_boundary.model_change_pending().await);
            session.turn_boundary.clear_pending().await;
            assert!(!session.turn_boundary.model_change_pending().await);
        });
    }
}
