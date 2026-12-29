//! The RLM child-management surface: the worker arms for
//! `cancel_rlm_child`, `delete_rlm_subagent`, `set_rlm_max_depth`, and
//! `set_subagent_model`.
//! Each handler answers the exact TS wire shape; the behavior lives in
//! the engine seams and the supervisor-backed children registry.

use serde_json::{json, Value};

use crate::protocol::{response_failure, response_success, DaemonResponse};
use crate::worker::Worker;

impl Worker {
    /// `cancel_rlm_child`: cancel one live child run by id. The TS wire contract is `{ cancelled:
    /// boolean }` - an unknown or already-settled child id answers `false`, never an error.
    pub(crate) async fn handle_cancel_rlm_child(&self, payload: &Value) -> DaemonResponse {
        if let Err(response) = self.require_created("cancel_rlm_child") {
            return response;
        }
        let Some(child_id) = payload.get("childId").and_then(Value::as_str) else {
            return response_failure(
                None,
                "cancel_rlm_child",
                "cancel_rlm_child requires a childId",
                None,
            );
        };
        let cancelled = self.engine.cancel_rlm_child(child_id).await;
        response_success(
            None,
            "cancel_rlm_child",
            Some(json!({ "cancelled": cancelled })),
        )
    }

    /// `delete_rlm_subagent`: delete one inactive child by id. The TS
    /// wire contract is `{ deleted: boolean }`, plus `reason: "running"`
    /// when a live child refused the delete; a teardown failure surfaces as the command failure.
    pub(crate) async fn handle_delete_rlm_subagent(&self, payload: &Value) -> DaemonResponse {
        if let Err(response) = self.require_created("delete_rlm_subagent") {
            return response;
        }
        let Some(child_id) = payload.get("childId").and_then(Value::as_str) else {
            return response_failure(
                None,
                "delete_rlm_subagent",
                "delete_rlm_subagent requires a childId",
                None,
            );
        };
        match self.engine.delete_rlm_subagent(child_id).await {
            Ok("deleted") => response_success(
                None,
                "delete_rlm_subagent",
                Some(json!({ "deleted": true })),
            ),
            Ok("running") => response_success(
                None,
                "delete_rlm_subagent",
                Some(json!({ "deleted": false, "reason": "running" })),
            ),
            Ok(_) => response_success(
                None,
                "delete_rlm_subagent",
                Some(json!({ "deleted": false })),
            ),
            Err(error) => response_failure(None, "delete_rlm_subagent", &error.to_string(), None),
        }
    }

    /// `set_rlm_max_depth`: set the session's recursion bound, optionally persisting it as the
    /// global settings default. The response is the TS `SetRlmMaxDepthResult` wire object.
    pub(crate) async fn handle_set_rlm_max_depth(&self, payload: &Value) -> DaemonResponse {
        if let Err(response) = self.require_created("set_rlm_max_depth") {
            return response;
        }
        let Some(max_depth) = payload.get("maxDepth").and_then(Value::as_u64) else {
            return response_failure(
                None,
                "set_rlm_max_depth",
                "RLM max depth must be a non-negative integer.",
                None,
            );
        };
        let global = payload.get("global").and_then(Value::as_bool) == Some(true);
        // The engine call blocks on the engine runtime (the durable
        // `rlm_max_depth_state` write takes the engine session lock), so it
        // runs on a blocking thread — a direct call would `block_on` from
        // inside the worker's runtime and die.
        let engine = std::sync::Arc::clone(&self.engine);
        let result =
            tokio::task::spawn_blocking(move || engine.set_rlm_max_depth(max_depth, global))
                .await
                .unwrap_or_else(|error| Err(anyhow::anyhow!("RLM max depth task failed: {error}")));
        match result {
            Ok(result) => response_success(None, "set_rlm_max_depth", Some(result)),
            Err(error) => response_failure(None, "set_rlm_max_depth", &error.to_string(), None),
        }
    }

    /// `set_subagent_model`: set or clear the session's subagent model override
    /// (`null` / `""` -> `None`, `"inherit"` -> `Some("inherit")`, `"auto"` ->
    /// `Some("auto")`, or `"provider/id"` -> validated selector), update the
    /// engine and children registry, broadcast `session_state`, and return the
    /// updated `subagentModel`.
    pub(crate) async fn handle_set_subagent_model(&self, payload: &Value) -> DaemonResponse {
        // Resolve and commit against the same session, including during a switch.
        let _replacement_gate = self.replacement_gate.lock().await;
        if let Err(response) = self.require_created("set_subagent_model") {
            return response;
        }
        let raw_model = match payload.get("model") {
            None | Some(Value::Null) => None,
            Some(Value::String(raw)) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            Some(_) => {
                return response_failure(
                    None,
                    "set_subagent_model",
                    "set_subagent_model model must be a string or null",
                    None,
                );
            }
        };

        let cwd = self.core.lock().unwrap().cwd.clone();
        let agent_dir = self.config.agent_dir.clone();
        let resolved = match raw_model {
            None => None,
            Some(mode) if mode.eq_ignore_ascii_case("inherit") => Some("inherit".to_string()),
            Some(mode) if mode.eq_ignore_ascii_case("auto") => Some("auto".to_string()),
            Some(reference) => {
                let check_cwd = cwd;
                let check_agent_dir = agent_dir;
                let outcome = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
                    let allowlist = crate::model_allowlist::load(
                        std::path::Path::new(&check_cwd),
                        &check_agent_dir,
                    );
                    let model = pa_core::session_engine::turn_boundary::resolve_catalog_model(
                        &check_agent_dir,
                        std::path::Path::new(&check_cwd),
                        &reference,
                    )?;
                    let selector = format!("{}/{}", model.provider, model.id);
                    crate::model_allowlist::assert_allowed(&allowlist, &selector)?;
                    Ok(selector)
                })
                .await
                .unwrap_or_else(|error| {
                    Err(anyhow::anyhow!(
                        "subagent model resolution task failed: {error}"
                    ))
                });
                match outcome {
                    Ok(selector) => Some(selector),
                    Err(error) => {
                        if let (Some(refusal), Some(agent_engine)) = (
                            error.downcast_ref::<pa_core::models::ModelAllowlistRefusal>(),
                            self.agent_engine.as_ref(),
                        ) {
                            agent_engine
                                .note_model_refused("set_subagent_model", &refusal.selector);
                        }
                        if let Some(
                            refusal @ pa_core::models::SetModelSelectionError::ProviderUnauthenticated {
                                ..
                            },
                        ) = error.downcast_ref::<pa_core::models::SetModelSelectionError>()
                        {
                            return response_failure(
                                None,
                                "set_subagent_model",
                                &refusal.to_string(),
                                refusal.unauthenticated_provider().map(|provider| {
                                    pa_types::daemon::DaemonErrorInfo::ModelProviderUnauthenticated {
                                        provider: provider.to_string(),
                                    }
                                }),
                            );
                        }
                        return response_failure(
                            None,
                            "set_subagent_model",
                            &error.to_string(),
                            None,
                        );
                    }
                }
            }
        };

        // A successful RPC must survive reopening the chat, even before its
        // first prompt. Keep the live engine and future children unchanged
        // if the session file does not accept the setting.
        let core = std::sync::Arc::clone(&self.core);
        let engine = std::sync::Arc::clone(&self.engine);
        let selection = resolved.clone();
        let saved = tokio::task::spawn_blocking(move || {
            let mut guard = core.lock().unwrap();
            let store = guard
                .store
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("missing session store"))?;
            store.persist_subagent_model(selection.as_deref())?;
            engine.set_subagent_model(selection);
            Ok::<_, anyhow::Error>(())
        })
        .await
        .map_err(anyhow::Error::from)
        .and_then(|result| result);
        if let Err(error) = saved {
            return response_failure(
                None,
                "set_subagent_model",
                &format!("Could not save subagent model: {error}"),
                None,
            );
        }

        let session_state_frame = if let Some(agent_engine) = &self.agent_engine {
            let busy = self.core.lock().unwrap().busy;
            let agent_engine = std::sync::Arc::clone(agent_engine);
            let resolved_fallback = resolved.clone();
            tokio::task::spawn_blocking(move || {
                let state = agent_engine.session_model_state(busy);
                crate::session_model_control::session_state_event_value(&state)
            })
            .await
            .unwrap_or_else(|_| {
                json!({
                    "type": "session_state",
                    "subagentModel": resolved_fallback,
                    "subagentModelSupported": true,
                })
            })
        } else {
            json!({
                "type": "session_state",
                "subagentModel": resolved,
                "subagentModelSupported": true,
            })
        };
        self.emit_worker_event(session_state_frame);
        self.push_roster_delta();

        response_success(
            None,
            "set_subagent_model",
            Some(json!({ "subagentModel": resolved })),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    async fn created_worker() -> Arc<Worker> {
        let dir = std::env::temp_dir().join(format!("pa-worker-rlm-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::worker::WorkerConfig {
            socket_path: dir.join("worker.sock"),
            supervisor_socket_path: std::path::PathBuf::new(),
            token: "token".to_string(),
            worker_instance_id: String::new(),
            active_session_id: "rlm-session".to_string(),
            agent_dir: dir.join("agent"),
            recovery_journal_path: dir.join("recovery.jsonl"),
            telemetry_disabled: None,
            script: Some(json!({ "responses": ["ack"] })),
        };
        let worker = Arc::new(Worker::new(config, None));
        let created = worker
            .dispatch(
                "create",
                &json!({ "noSession": true, "cwd": "/tmp", "name": "rlm-surface" }),
            )
            .await;
        assert!(created.success, "create failed: {created:?}");
        worker
    }

    #[tokio::test]
    async fn cancel_rlm_child_answers_the_ts_cancelled_shape() {
        let worker = created_worker().await;
        let response = worker
            .dispatch(
                "cancel_rlm_child",
                &json!({ "activeSessionId": "rlm-session", "childId": "ghost-child" }),
            )
            .await;
        assert!(response.success);
        assert_eq!(response.data, Some(json!({ "cancelled": false })));
    }

    #[tokio::test]
    async fn delete_rlm_subagent_answers_the_ts_not_found_shape() {
        let worker = created_worker().await;
        let response = worker
            .dispatch(
                "delete_rlm_subagent",
                &json!({ "activeSessionId": "rlm-session", "childId": "ghost-child" }),
            )
            .await;
        assert!(response.success);
        assert_eq!(response.data, Some(json!({ "deleted": false })));
    }

    #[tokio::test]
    async fn set_rlm_max_depth_answers_the_ts_result_shape() {
        let worker = created_worker().await;
        let response = worker
            .dispatch(
                "set_rlm_max_depth",
                &json!({ "activeSessionId": "rlm-session", "maxDepth": 3 }),
            )
            .await;
        assert!(response.success);
        assert_eq!(
            response.data,
            Some(json!({ "maxDepth": 3, "source": "chat", "globalSaved": false }))
        );

        let status = worker
            .dispatch(
                "get_rlm_max_depth_status",
                &json!({ "activeSessionId": "rlm-session" }),
            )
            .await;
        assert!(status.success);

        // The scripted harness engine owns no settings surface, so a
        // `global: true` request answers `globalSaved: false` (the real
        // agent engine writes the settings default and answers `true`).
        let response = worker
            .dispatch(
                "set_rlm_max_depth",
                &json!({ "activeSessionId": "rlm-session", "maxDepth": 4, "global": true }),
            )
            .await;
        assert!(response.success);
        assert_eq!(
            response.data,
            Some(json!({ "maxDepth": 4, "source": "chat", "globalSaved": false }))
        );
    }

    #[tokio::test]
    async fn missing_required_fields_fail() {
        let worker = created_worker().await;
        for command_type in ["cancel_rlm_child", "delete_rlm_subagent"] {
            let response = worker
                .dispatch(command_type, &json!({ "activeSessionId": "s" }))
                .await;
            assert!(
                !response.success,
                "{command_type} must fail without childId"
            );
        }
        let response = worker
            .dispatch("set_rlm_max_depth", &json!({ "activeSessionId": "s" }))
            .await;
        assert!(!response.success);
        assert_eq!(
            response.error.as_deref(),
            Some("RLM max depth must be a non-negative integer.")
        );
    }

    #[tokio::test]
    async fn a_failed_subagent_model_write_does_not_change_the_live_selection() {
        let worker = created_worker().await;
        let directory = tempfile::tempdir().unwrap();
        // An existing directory is not an appendable session file.
        worker
            .core
            .lock()
            .unwrap()
            .store
            .as_mut()
            .unwrap()
            .set_path(directory.path().to_path_buf());
        let result = worker
            .dispatch("set_subagent_model", &json!({"model": "auto"}))
            .await;
        assert!(!result.success, "an unrecorded selection was acknowledged");
        let state = worker.dispatch("get_state", &json!({})).await;
        assert_eq!(state.data.unwrap()["subagentModel"], Value::Null);
    }

    #[tokio::test]
    async fn set_subagent_model_validates_updates_state_and_broadcasts() {
        let worker = created_worker().await;
        std::fs::create_dir_all(&worker.config.agent_dir).unwrap();
        std::fs::write(
            worker.config.agent_dir.join("models.json"),
            json!({
                "providers": {
                    "prime-inference": {
                        "api": "openai-completions",
                        "baseUrl": "http://127.0.0.1:9/v1",
                        "apiKey": "sk-test",
                        "models": [{
                            "id": "mock-sub",
                            "name": "Mock Sub",
                            "api": "openai-completions",
                            "baseUrl": "http://127.0.0.1:9/v1",
                            "contextWindow": 128_000,
                            "maxTokens": 4_096,
                            "reasoning": true,
                        }],
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        let initial = worker
            .dispatch("get_state", &json!({ "activeSessionId": "rlm-session" }))
            .await;
        assert!(initial.success);
        let initial_data = initial.data.expect("state data");
        assert_eq!(initial_data["subagentModel"], Value::Null);
        assert_eq!(initial_data["subagentModelSupported"], json!(true));

        let mut sub = worker.events.subscribe();
        for (input, expected) in [
            (json!("AUTO"), json!("auto")),
            (json!("Inherit"), json!("inherit")),
            (
                json!("prime-inference/mock-sub"),
                json!("prime-inference/mock-sub"),
            ),
            (json!(""), Value::Null),
            (Value::Null, Value::Null),
        ] {
            let response = worker
                .dispatch(
                    "set_subagent_model",
                    &json!({ "activeSessionId": "rlm-session", "model": input }),
                )
                .await;
            assert!(response.success, "unexpected failure: {response:?}");
            assert_eq!(response.data, Some(json!({ "subagentModel": expected })));

            let state = worker
                .dispatch("get_state", &json!({ "activeSessionId": "rlm-session" }))
                .await;
            assert_eq!(state.data.as_ref().unwrap()["subagentModel"], expected);
            assert_eq!(
                state.data.as_ref().unwrap()["subagentModelSupported"],
                json!(true)
            );

            let conn = worker
                .dispatch(
                    "get_connection_state",
                    &json!({ "activeSessionId": "rlm-session" }),
                )
                .await;
            assert_eq!(conn.data.as_ref().unwrap()["subagentModel"], expected);
            assert_eq!(
                conn.data.as_ref().unwrap()["subagentModelSupported"],
                json!(true)
            );
        }

        let mut saw_session_state = false;
        while let Ok(frame) = sub.try_recv() {
            if let Ok(parsed) = serde_json::from_slice::<Value>(&frame.payload) {
                if parsed["event"]["type"] == "session_state" {
                    assert_eq!(parsed["event"]["subagentModelSupported"], json!(true));
                    saw_session_state = true;
                }
            }
        }
        assert!(saw_session_state, "expected session_state event broadcast");

        let bad_selector = worker
            .dispatch(
                "set_subagent_model",
                &json!({ "activeSessionId": "rlm-session", "model": "bogus/does-not-exist" }),
            )
            .await;
        assert!(!bad_selector.success);

        let bad_type = worker
            .dispatch(
                "set_subagent_model",
                &json!({ "activeSessionId": "rlm-session", "model": 42 }),
            )
            .await;
        assert!(!bad_type.success);
    }
}
