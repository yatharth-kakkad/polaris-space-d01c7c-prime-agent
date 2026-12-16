use super::*;
use pa_types::daemon::DaemonOutbound;
use pa_types::experiment_board::{
    ExperimentStatus, ExperimentUpdatedBy, EXPERIMENT_BOARD_CUSTOM_TYPE,
};

async fn created_persisted_worker(
    dir: &std::path::Path,
    active_session_id: &str,
    session_file: Option<&std::path::Path>,
) -> std::sync::Arc<Worker> {
    let cwd = dir.join("workspace");
    std::fs::create_dir_all(&cwd).unwrap();
    let config = WorkerConfig {
        socket_path: dir.join(format!("{active_session_id}.sock")),
        supervisor_socket_path: std::path::PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: String::new(),
        active_session_id: active_session_id.to_string(),
        agent_dir: dir.join("agent"),
        recovery_journal_path: dir.join(format!("{active_session_id}-recovery.jsonl")),
        telemetry_disabled: Some(true),
        script: Some(json!({ "responses": ["ack"] })),
    };
    let worker = std::sync::Arc::new(Worker::new(config, None));
    let sessions_dir = dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).unwrap();
    let mut create_payload = json!({
        "cwd": cwd.display().to_string(),
        "sessionDir": sessions_dir.display().to_string(),
        "name": "experiment-board-test",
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

#[tokio::test]
async fn experiment_board_persists_in_jsonl_reloads_patches_and_broadcasts() {
    let dir = tempfile::tempdir().unwrap();
    let worker = created_persisted_worker(dir.path(), "exp-sess-1", None).await;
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
    let initial = worker.dispatch("experiment_board_get", &json!({})).await;
    assert!(initial.success);
    assert_eq!(initial.data.unwrap()["board"], Value::Null);

    // Full declarative write via daemon RPC -> persists in JSONL + broadcasts ExperimentBoardChanged.
    let updated = worker
        .dispatch(
            "experiment_board_update",
            &json!({
                "board": {
                    "objective": "Optimize pass_rate vs cost_usd",
                    "baseline": "baseline",
                    "primaryMetric": { "key": "pass_rate", "higherIsBetter": true, "unit": "%" },
                    "entries": [
                        {
                            "id": "baseline",
                            "label": "Minimal ReAct",
                            "status": "kept",
                            "metrics": { "pass_rate": 0.667, "cost_usd": 7.64 },
                            "files": ["runs/summary.json"],
                            "note": "Cheapest baseline",
                        },
                        {
                            "id": "arm/cot-v1",
                            "label": "Chain of Thought",
                            "parent": "baseline",
                            "status": "running",
                            "metrics": { "pass_rate": 0.72 },
                        }
                    ],
                    "decisions": [
                        { "choice": "Keep baseline", "why": "Tied #1, cheapest" }
                    ],
                },
                "updatedBy": "agent",
            }),
        )
        .await;
    assert!(
        updated.success,
        "experiment_board_update failed: {updated:?}"
    );
    let data = updated.data.unwrap();
    assert_eq!(data["revision"], 1);
    assert_eq!(data["board"]["schema"], 2);
    assert_eq!(data["board"]["counts"]["kept"], 1);
    assert_eq!(data["board"]["counts"]["running"], 1);
    assert_eq!(data["board"]["counts"]["total"], 2);
    assert!(data["board"]["session"].is_string());
    assert!(data["board"]["cwd"].is_string());

    // Confirm broadcast arrived.
    let broadcasts = drain_outbound(&mut rx, "experiment_board_changed");
    assert_eq!(broadcasts.len(), 1);
    match &broadcasts[0] {
        DaemonOutbound::ExperimentBoardChanged {
            active_session_id,
            board,
            revision,
            updated_by,
            ..
        } => {
            assert_eq!(active_session_id, "exp-sess-1");
            assert_eq!(*revision, 1);
            assert_eq!(*updated_by, ExperimentUpdatedBy::Agent);
            let board = board.as_ref().expect("board present");
            assert_eq!(board.entries.len(), 2);
            assert_eq!(board.entries[0].status, ExperimentStatus::Kept);
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    // Confirm durable JSONL row landed on disk.
    let jsonl = std::fs::read_to_string(&session_file).unwrap();
    assert!(jsonl.contains(EXPERIMENT_BOARD_CUSTOM_TYPE));

    // Release the first worker's lease before reopening the same session JSONL file.
    worker.core.lock().unwrap().store = None;
    drop(worker);

    // Reload into a fresh worker from the same session file.
    let reloaded = created_persisted_worker(dir.path(), "exp-sess-2", Some(&session_file)).await;
    let mut rx2 = reloaded.events.subscribe();
    let fetched = reloaded.dispatch("experiment_board_get", &json!({})).await;
    assert!(fetched.success);
    let fetched_data = fetched.data.unwrap();
    assert_eq!(fetched_data["revision"], 1);
    assert_eq!(
        fetched_data["board"]["objective"],
        "Optimize pass_rate vs cost_usd"
    );

    // User single-entry update (`entryId`, `status`, `note`) defaults updatedBy to "user".
    let patched = reloaded
        .dispatch(
            "experiment_board_update",
            &json!({
                "entryId": "arm/cot-v1",
                "status": "pruned",
                "note": "Too expensive",
            }),
        )
        .await;
    assert!(patched.success, "entry patch failed: {patched:?}");
    let patched_data = patched.data.unwrap();
    assert_eq!(patched_data["revision"], 2);
    assert_eq!(patched_data["board"]["updatedBy"], "user");
    assert_eq!(patched_data["board"]["entries"][1]["status"], "pruned");
    assert_eq!(patched_data["board"]["entries"][1]["note"], "Too expensive");
    assert_eq!(patched_data["board"]["counts"]["pruned"], 1);
    let patch_broadcasts = drain_outbound(&mut rx2, "experiment_board_changed");
    assert_eq!(patch_broadcasts.len(), 1);

    // Clear board -> persists tombstone + broadcasts ExperimentBoardChanged with board: None.
    let cleared = reloaded
        .dispatch("experiment_board_clear", &json!({}))
        .await;
    assert!(cleared.success);
    let cleared_data = cleared.data.unwrap();
    assert_eq!(cleared_data["board"], Value::Null);
    assert_eq!(cleared_data["revision"], 3);
    assert_eq!(cleared_data["cleared"], true);

    let clear_broadcasts = drain_outbound(&mut rx2, "experiment_board_changed");
    assert_eq!(clear_broadcasts.len(), 1);
    match &clear_broadcasts[0] {
        DaemonOutbound::ExperimentBoardChanged {
            board,
            revision,
            updated_by,
            ..
        } => {
            assert!(board.is_none());
            assert_eq!(*revision, 3);
            assert_eq!(*updated_by, ExperimentUpdatedBy::User);
        }
        other => panic!("unexpected frame: {other:?}"),
    }

    // Release the second worker's lease before reopening after clear.
    reloaded.core.lock().unwrap().store = None;
    drop(reloaded);

    // Reopen a third time: cleared board stays None and revision stays 3.
    let after_clear = created_persisted_worker(dir.path(), "exp-sess-3", Some(&session_file)).await;
    let final_get = after_clear
        .dispatch("experiment_board_get", &json!({}))
        .await;
    assert!(final_get.success);
    let final_data = final_get.data.unwrap();
    assert_eq!(final_data["board"], Value::Null);
    assert_eq!(final_data["revision"], 3);
}

#[test]
fn server_capabilities_advertise_native_experiment_board() {
    let caps = crate::protocol::default_server_capabilities();
    assert!(
        caps.iter().any(|c| c == "native_experiment_board"),
        "missing default capability native_experiment_board"
    );
    let dir = tempfile::tempdir().unwrap();
    let worker_caps = super::worker_server_capabilities(dir.path());
    assert!(
        worker_caps.iter().any(|c| c == "native_experiment_board"),
        "missing worker capability native_experiment_board"
    );
}

#[tokio::test]
async fn child_worker_rpc_rejects_experiment_board_mutations() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("workspace");
    let sessions_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&sessions_dir).unwrap();
    let config = WorkerConfig {
        socket_path: dir.path().join("child-exp.sock"),
        supervisor_socket_path: std::path::PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: String::new(),
        active_session_id: "child-exp".to_string(),
        agent_dir: dir.path().join("agent"),
        recovery_journal_path: dir.path().join("child-exp-recovery.jsonl"),
        telemetry_disabled: Some(true),
        script: Some(json!({ "responses": ["ack"] })),
    };
    let worker = std::sync::Arc::new(Worker::new(config, None));
    let created = worker
        .dispatch(
            "create",
            &json!({
                "cwd": cwd.display().to_string(),
                "sessionDir": sessions_dir.display().to_string(),
                "rlmDepth": 1,
            }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let update = worker
        .dispatch(
            "experiment_board_update",
            &json!({ "objective": "Child write" }),
        )
        .await;
    assert!(!update.success);
    assert!(
        update
            .error
            .as_deref()
            .unwrap_or("")
            .contains("coordinator"),
        "expected coordinator error, got: {update:?}"
    );

    let clear = worker.dispatch("experiment_board_clear", &json!({})).await;
    assert!(!clear.success);
    assert!(
        clear.error.as_deref().unwrap_or("").contains("coordinator"),
        "expected coordinator error, got: {clear:?}"
    );
}

#[tokio::test]
async fn refresh_replaced_session_state_rehydrates_plan_and_experiment_board_without_stale_leak() {
    let dir = tempfile::tempdir().unwrap();
    let worker = created_persisted_worker(dir.path(), "replace-sess-1", None).await;
    let first_file = worker
        .core
        .lock()
        .unwrap()
        .store
        .as_ref()
        .expect("store")
        .path
        .clone();

    // Populate both plan and experiment board in session 1.
    assert!(
        worker
            .dispatch("plan_update", &json!({ "items": ["Step A", "Step B"] }))
            .await
            .success
    );
    assert!(
        worker
            .dispatch(
                "experiment_board_update",
                &json!({
                    "objective": "Session 1 objective",
                    "entries": [{ "id": "arm-a", "status": "running" }]
                }),
            )
            .await
            .success
    );

    let mut rx = worker.events.subscribe();

    // Start a brand-new session on the same worker -> plan & experiment board must clear and broadcast.
    let new_res = worker.dispatch("new_session", &json!({})).await;
    assert!(new_res.success, "new_session failed: {new_res:?}");

    let plan_after_new = worker.dispatch("plan_get", &json!({})).await;
    assert!(plan_after_new.success);
    assert_eq!(plan_after_new.data.unwrap()["plan"], Value::Null);

    let board_after_new = worker.dispatch("experiment_board_get", &json!({})).await;
    assert!(board_after_new.success);
    assert_eq!(board_after_new.data.unwrap()["board"], Value::Null);

    let mut plan_events = 0usize;
    let mut board_events = 0usize;
    while let Ok(frame) = rx.try_recv() {
        match frame.outbound_type {
            "plan_changed" => plan_events += 1,
            "experiment_board_changed" => board_events += 1,
            _ => {}
        }
    }
    assert_eq!(plan_events, 1);
    assert_eq!(board_events, 1);

    // Switch back to session 1 -> both plan and experiment board must rehydrate and broadcast.
    let switch_res = worker
        .dispatch(
            "switch_session",
            &json!({ "sessionPath": first_file.display().to_string() }),
        )
        .await;
    assert!(switch_res.success, "switch_session failed: {switch_res:?}");

    let plan_after_switch = worker.dispatch("plan_get", &json!({})).await;
    assert_eq!(
        plan_after_switch.data.unwrap()["plan"]["items"][0]["content"],
        "Step A"
    );
    let board_after_switch = worker.dispatch("experiment_board_get", &json!({})).await;
    assert_eq!(
        board_after_switch.data.unwrap()["board"]["objective"],
        "Session 1 objective"
    );

    let mut plan_events2 = 0usize;
    let mut board_events2 = 0usize;
    while let Ok(frame) = rx.try_recv() {
        match frame.outbound_type {
            "plan_changed" => plan_events2 += 1,
            "experiment_board_changed" => board_events2 += 1,
            _ => {}
        }
    }
    assert_eq!(plan_events2, 1);
    assert_eq!(board_events2, 1);
}
