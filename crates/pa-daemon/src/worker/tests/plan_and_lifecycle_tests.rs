use super::*;
use pa_core::kernel::shared::KernelFileActivity;
use pa_core::session_engine::rlm_host::RlmChildResult;
use pa_types::daemon::DaemonOutbound;
use pa_types::plan::{PlanStepStatus, PlanUpdatedBy, PLAN_STATE_CUSTOM_TYPE};

fn worker_with_script(
    dir: &std::path::Path,
    active_session_id: &str,
    script: Value,
) -> Arc<Worker> {
    let config = WorkerConfig {
        socket_path: dir.join(format!("{active_session_id}.sock")),
        supervisor_socket_path: std::path::PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: String::new(),
        active_session_id: active_session_id.to_string(),
        agent_dir: dir.join("agent"),
        recovery_journal_path: dir.join(format!("{active_session_id}-recovery.jsonl")),
        telemetry_disabled: Some(true),
        script: Some(script),
    };
    Arc::new(Worker::new(config, /*registration*/ None))
}

async fn created_persisted_worker(
    dir: &std::path::Path,
    active_session_id: &str,
    session_file: Option<&std::path::Path>,
) -> std::sync::Arc<Worker> {
    let cwd = dir.join("workspace");
    std::fs::create_dir_all(&cwd).unwrap();
    let worker = worker_with_script(dir, active_session_id, json!({ "responses": ["ack"] }));
    let sessions_dir = dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).unwrap();
    let mut create_payload = json!({
        "cwd": cwd.display().to_string(),
        "sessionDir": sessions_dir.display().to_string(),
        "name": "plan-test",
    });
    if let Some(path) = session_file {
        create_payload["sessionPath"] = json!(path.display().to_string());
    }
    let created = worker.dispatch("create", &create_payload).await;
    assert!(created.success, "create failed: {created:?}");
    worker
}

fn drain_outbound(
    rx: &mut tokio::sync::broadcast::Receiver<Arc<OutboundFrame>>,
    expected_type: &str,
) -> Vec<DaemonOutbound> {
    let mut frames = Vec::new();
    while let Ok(frame) = rx.try_recv() {
        if frame.outbound_type == expected_type {
            let parsed: DaemonOutbound =
                serde_json::from_slice(&frame.payload).expect("valid DaemonOutbound");
            frames.push(parsed);
        }
    }
    frames
}

// The worker registers an ask handler in each mode. Only the interactive
// client can answer, regardless of whether the worker installed telemetry.
#[allow(clippy::await_holding_lock)] // The faux registry is process-global for the whole build.
#[tokio::test]
async fn daemon_prompt_only_offers_questions_to_interactive_clients() {
    let _faux = crate::agent_engine::tests::FAUX_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for mode in ["interactive", "print", "json", "acp", "a2a"] {
        let dir = tempfile::tempdir().unwrap();
        let script = json!({ "engine": "faux", "responses": ["ack"] });
        let worker = worker_with_script(dir.path(), mode, script);
        let created = worker
            .dispatch(
                "create",
                &json!({ "cwd": dir.path(), "noSession": true, "executionMode": mode }),
            )
            .await;
        assert!(created.success, "create failed: {created:?}");
        let response = worker.dispatch("get_system_prompt", &json!({})).await;
        assert!(response.success, "prompt read failed: {response:?}");
        let data = response.data.unwrap();
        let prompt = data["systemPrompt"].as_str().unwrap();
        assert!(prompt.contains("rlm.create_session("), "{mode}");
        assert_eq!(prompt.contains("rlm.ask("), mode == "interactive", "{mode}");
        assert_eq!(
            prompt.contains("plain-text clarification question"),
            mode != "interactive",
            "{mode}"
        );
        let killed = worker.dispatch("kill", &json!({})).await;
        assert!(killed.success, "kill failed: {killed:?}");
    }
}

#[tokio::test]
async fn subagent_model_survives_restart_and_follows_the_session_file() {
    let dir = tempfile::tempdir().unwrap();
    let first = worker_with_script(dir.path(), "before", json!({}));
    std::fs::create_dir_all(&first.config.agent_dir).unwrap();
    std::fs::write(
        first.config.agent_dir.join("settings.json"),
        r#"{"subagentDefaultModel":"inherit"}"#,
    )
    .unwrap();
    let create = json!({
        "cwd": dir.path(), "sessionPath": dir.path().join("chat.jsonl"), "model": "main",
    });
    assert!(first.dispatch("create", &create).await.success);
    let set = first
        .dispatch("set_subagent_model", &json!({ "model": "auto" }))
        .await;
    assert!(set.success, "set failed: {set:?}");
    assert!(first.dispatch("kill", &json!({})).await.success);
    drop(first);

    let reopened = worker_with_script(dir.path(), "after", json!({}));
    assert!(reopened.dispatch("create", &create).await.success);
    for command in ["get_state", "get_connection_state"] {
        let state = reopened.dispatch(command, &json!({})).await;
        assert_eq!(state.data.unwrap()["subagentModel"], "auto", "{command}");
    }

    let clear = reopened
        .dispatch("set_subagent_model", &json!({ "model": null }))
        .await;
    assert!(clear.success, "clear failed: {clear:?}");
    assert!(reopened.dispatch("new_session", &json!({})).await.success);
    assert_eq!(reopened.engine.subagent_model().as_deref(), Some("inherit"));
    assert!(reopened.dispatch("switch_session", &create).await.success);
    assert_eq!(reopened.engine.subagent_model(), None);
}

#[tokio::test]
async fn plan_persists_in_jsonl_reloads_and_broadcasts_plan_changed() {
    let dir = tempfile::tempdir().unwrap();
    let worker = created_persisted_worker(dir.path(), "plan-sess-1", None).await;
    let session_file = worker
        .core
        .lock()
        .unwrap()
        .store
        .as_ref()
        .expect("store")
        .path
        .clone();
    let mut rx = worker.events.subscribe();

    // Initially empty.
    let initial = worker.dispatch("plan_get", &json!({})).await;
    assert!(initial.success);
    assert_eq!(initial.data.unwrap()["plan"], Value::Null);

    // Update via daemon RPC -> persists in JSONL + broadcasts PlanChanged.
    let updated = worker
        .dispatch(
            "plan_update",
            &json!({
                "items": [
                    {"title": "Inspect", "content": "Inspect protocol", "status": "in_progress"},
                    "Implement plan", "Verify tests"
                ],
                "updatedBy": "agent",
            }),
        )
        .await;
    assert!(updated.success, "plan_update failed: {updated:?}");
    let data = updated.data.unwrap();
    assert_eq!(data["revision"], 1);
    assert_eq!(data["plan"]["items"][0]["title"], "Inspect");
    assert!(data["plan"]["items"][1].get("title").is_none());
    assert_eq!(data["plan"]["items"][0]["status"], "in_progress");
    assert_eq!(data["plan"]["counts"]["total"], 3);

    // Confirm broadcast arrived.
    let broadcasts = drain_outbound(&mut rx, "plan_changed");
    assert_eq!(broadcasts.len(), 1);
    match &broadcasts[0] {
        DaemonOutbound::PlanChanged {
            active_session_id,
            plan,
            revision,
            updated_by,
            ..
        } => {
            assert_eq!(active_session_id, "plan-sess-1");
            assert_eq!(*revision, 1);
            assert_eq!(*updated_by, PlanUpdatedBy::Agent);
            let plan = plan.as_ref().expect("plan present");
            assert_eq!(serde_json::to_value(plan).unwrap(), data["plan"]);
            assert_eq!(plan.items.len(), 3);
            assert_eq!(plan.items[0].status, PlanStepStatus::InProgress);
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    // Confirm durable JSONL row landed on disk.
    let jsonl = std::fs::read_to_string(&session_file).unwrap();
    assert!(jsonl.contains(PLAN_STATE_CUSTOM_TYPE));

    // Release the first worker's lease before reopening the same session JSONL file.
    worker.core.lock().unwrap().store = None;
    drop(worker);

    // Reopen into a brand-new Worker from the same session JSONL file.
    let reloaded = created_persisted_worker(dir.path(), "plan-sess-2", Some(&session_file)).await;
    let fetched = reloaded.dispatch("plan_get", &json!({})).await;
    assert!(fetched.success);
    let fetched_data = fetched.data.unwrap();
    assert_eq!(fetched_data, data);
    assert_eq!(fetched_data["revision"], 1);
    assert_eq!(
        fetched_data["plan"]["items"][0]["content"],
        "Inspect protocol"
    );

    // Incremental advance op works on reloaded plan and persists revision 2.
    let mut rx2 = reloaded.events.subscribe();
    let advanced = reloaded
        .dispatch("plan_update", &json!({ "op": "advance" }))
        .await;
    assert!(advanced.success, "advance failed: {advanced:?}");
    let adv_data = advanced.data.unwrap();
    assert_eq!(adv_data["revision"], 2);
    assert_eq!(adv_data["plan"]["items"][0]["title"], "Inspect");
    assert_eq!(adv_data["plan"]["items"][0]["status"], "completed");
    assert_eq!(adv_data["plan"]["items"][1]["status"], "in_progress");

    // Clear plan -> persists tombstone + broadcasts PlanChanged with plan: None.
    let cleared = reloaded
        .dispatch("plan_clear", &json!({ "updatedBy": "user" }))
        .await;
    assert!(cleared.success);
    assert_eq!(cleared.data.unwrap()["plan"], Value::Null);

    let broadcasts2 = drain_outbound(&mut rx2, "plan_changed");
    assert_eq!(broadcasts2.len(), 2);
    match &broadcasts2[1] {
        DaemonOutbound::PlanChanged {
            plan,
            revision,
            updated_by,
            ..
        } => {
            assert!(plan.is_none());
            assert_eq!(*revision, 3);
            assert_eq!(*updated_by, PlanUpdatedBy::User);
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    // Release the second worker's lease before reopening after clear.
    reloaded.core.lock().unwrap().store = None;
    drop(reloaded);

    // Reopen after clear -> stays None.
    let after_clear =
        created_persisted_worker(dir.path(), "plan-sess-3", Some(&session_file)).await;
    let final_get = after_clear.dispatch("plan_get", &json!({})).await;
    assert_eq!(final_get.data.unwrap()["plan"], Value::Null);
}

#[tokio::test]
async fn file_activity_and_subagent_lifecycle_events_broadcast() {
    let dir = tempfile::tempdir().unwrap();
    let worker = created_persisted_worker(dir.path(), "events-sess", None).await;
    let mut rx = worker.events.subscribe();

    super::broadcast_session_file_activity(
        &worker.core,
        &worker.events,
        KernelFileActivity {
            paths: vec!["/repo/src/lib.rs".to_string()],
            cwds: vec!["/repo".to_string()],
            read_paths: vec![],
        },
    );
    let file_events = drain_outbound(&mut rx, "session_file_activity");
    assert_eq!(file_events.len(), 1);
    match &file_events[0] {
        DaemonOutbound::SessionFileActivity {
            active_session_id,
            paths,
            cwds,
            ..
        } => {
            assert_eq!(active_session_id, "events-sess");
            assert_eq!(paths, &vec!["/repo/src/lib.rs".to_string()]);
            assert_eq!(cwds, &vec!["/repo".to_string()]);
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    super::broadcast_subagent_lifecycle(
        &worker.events,
        crate::rlm_children::SubagentLifecycleEvent::Spawned {
            parent_active_session_id: "events-sess".to_string(),
            parent_session_id: Some("durable-parent".to_string()),
            child_id: "sub-12345678".to_string(),
            child_active_session_id: "child-active-1".to_string(),
            child_name: "worker-a".to_string(),
            model: "anthropic/claude-sonnet-4-6".to_string(),
            thinking: Some("max".to_string()),
            cwd: "/repo".to_string(),
        },
    );
    let spawned = drain_outbound(&mut rx, "subagent_spawned");
    assert_eq!(spawned.len(), 1);
    match &spawned[0] {
        DaemonOutbound::SubagentSpawned {
            parent_session_id,
            child_id,
            child_name,
            model,
            thinking,
            cwd,
            ..
        } => {
            assert_eq!(parent_session_id, "events-sess");
            assert_eq!(child_id, "sub-12345678");
            assert_eq!(child_name, "worker-a");
            assert_eq!(model, "anthropic/claude-sonnet-4-6");
            assert_eq!(thinking.as_deref(), Some("max"));
            assert_eq!(cwd, "/repo");
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    super::broadcast_subagent_lifecycle(
        &worker.events,
        crate::rlm_children::SubagentLifecycleEvent::Collected {
            parent_active_session_id: "events-sess".to_string(),
            parent_session_id: Some("durable-parent".to_string()),
            results: vec![RlmChildResult {
                rlm_child_id: "sub-12345678".to_string(),
                session_name: Some("worker-a".to_string()),
                session_dir: None,
                status: "completed",
                settled: true,
                answer_preview: Some("done".to_string()),
                answer_text: Some("done".to_string()),
                error: None,
                duration_ms: Some(420),
                tool_uses: Some(3),
                input_tokens: Some(100),
                output_tokens: Some(50),
                cost_usd: Some(0.01),
                board_posts: None,
                replied_since_task: Some(true),
                factory_task_busy: None,
            }],
        },
    );
    let collected = drain_outbound(&mut rx, "subagent_collected");
    assert_eq!(collected.len(), 1);
    match &collected[0] {
        DaemonOutbound::SubagentCollected {
            parent_session_id,
            results,
            ..
        } => {
            assert_eq!(parent_session_id, "events-sess");
            assert_eq!(results.len(), 1);
            assert_eq!(results[0]["rlmChildId"], "sub-12345678");
            assert_eq!(results[0]["status"], "completed");
            assert_eq!(results[0]["settled"], true);
        }
        other => panic!("unexpected frame: {other:?}"),
    }
}

#[test]
fn server_capabilities_advertise_plan_and_lifecycle_events() {
    let caps = crate::protocol::default_server_capabilities();
    for cap in [
        "native_plan",
        "file_activity_events",
        "subagent_lifecycle_events",
    ] {
        assert!(caps.iter().any(|c| c == cap), "missing capability {cap}");
    }
    let dir = tempfile::tempdir().unwrap();
    let worker_caps = super::worker_server_capabilities(dir.path());
    for cap in [
        "native_plan",
        "file_activity_events",
        "subagent_lifecycle_events",
    ] {
        assert!(
            worker_caps.iter().any(|c| c == cap),
            "missing worker capability {cap}"
        );
    }
}
