//! Worker tests.
use super::*;

fn worker_with_journal() -> Arc<Worker> {
    let dir = std::env::temp_dir().join(format!("pa-worker-verdict-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    scripted_worker_with_journal(&dir, json!({ "responses": ["ack"] }))
}

fn scripted_worker_with_journal(dir: &std::path::Path, script: Value) -> Arc<Worker> {
    let config = WorkerConfig {
        socket_path: dir.join("worker.sock"),
        supervisor_socket_path: PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: uuid::Uuid::new_v4().to_string(),
        active_session_id: "target-session".to_string(),
        agent_dir: dir.join("agent"),
        recovery_journal_path: dir.join("recovery.jsonl"),
        telemetry_disabled: None,
        script: Some(script),
    };
    let worker = Arc::new(Worker::new(config, None));
    // The journal is opened in `serve()`; tests open it directly so the
    // checkpoints have the same durable sink as production.
    *worker.recovery.lock().unwrap() =
        Some(WorkerRecoveryJournal::open(&worker.config.recovery_journal_path).unwrap());
    worker
}

async fn created_worker_with_journal() -> Arc<Worker> {
    let worker = worker_with_journal();
    let created = worker
        .dispatch(
            "create",
            &json!({ "noSession": true, "cwd": "/tmp", "name": "target" }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");
    worker
}

fn latest_record(worker: &Worker) -> crate::journal::WorkerRecoveryRecord {
    WorkerRecoveryJournal::read_latest(&worker.config.recovery_journal_path)
        .unwrap()
        .into_iter()
        .find(|record| record.active_session_id == "target-session")
        .expect("session record")
}

/// The admission (not the pickup) proves the work, so a plain boot revives the worker.
#[tokio::test]
async fn idle_time_injected_admission_is_busy_evidence() {
    let worker = created_worker_with_journal().await;
    // Settle first: the create record's busy=true must not mask the
    // admission's verdict.
    worker.dispatch("clear_queue", &json!({})).await;
    assert!(
        !WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the settled session proves nothing"
    );
    let notify = Arc::new(crate::worker::WorkNotify::new(Arc::default()));
    admit_autonomous_follow_up(
        &worker.recovery,
        &worker.core,
        &notify,
        "continue the mission".to_string(),
    );
    assert!(
        WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the injected admission is live work"
    );
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "follow_up_queued");
    let (steering, follow_up, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        "target-session",
    )
    .unwrap()
    .expect("the admission flushed its snapshot");
    assert!(steering.is_empty(), "steering: {steering:?}");
    assert_eq!(follow_up[0].message, "continue the mission");
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

/// An idle session wakes on an invisible injected row; the admission is journal busy evidence.
#[tokio::test]
async fn a_bash_completion_notice_admits_the_steering_lane_with_busy_evidence() {
    let worker = created_worker_with_journal().await;
    worker.dispatch("clear_queue", &json!({})).await;
    let notify = Arc::new(crate::worker::WorkNotify::new(Arc::default()));
    admit_kernel_notice(
        &worker.recovery,
        &worker.core,
        &notify,
        crate::engine::KernelNotice::bash_completion(4321, "sleep 12; echo RW_WAKE_DONE", 0),
        || false,
    );
    let core = worker.core.lock().unwrap();
    let item = core
        .steering
        .front()
        .expect("the notice queues on the steering lane");
    let row = item.custom_message.as_ref().expect("the injected row");
    assert_eq!(
        row.get("customType").and_then(Value::as_str),
        Some("async_bash_completion"),
        "the row is the async-bash-completion notice: {row}"
    );
    assert_eq!(
        row["details"]["pid"],
        json!(4321),
        "the notice carries its pid: {row}"
    );
    assert!(
        item.message
            .starts_with("<harness_notice kind=\"bash_completed\" pid=\"4321\" exit_code=\"0\">"),
        "the turn runs on the notice content: {item:?}"
    );
    assert!(
        item.preview
            .as_deref()
            .is_some_and(|preview| preview.starts_with("Background command finished: ")),
        "the queue row carries the TS preview label: {item:?}"
    );
    // An idle session's wake is an invisible injected turn.
    assert!(!item.queue_visible, "the idle wake stays invisible");
    drop(core);
    assert!(
        WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the notice admission is live work"
    );
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "steer_queued");
    let (steering, _, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        "target-session",
    )
    .unwrap()
    .expect("the admission flushed its snapshot");
    assert_eq!(
        steering[0].message,
        "<harness_notice kind=\"bash_completed\" pid=\"4321\" exit_code=\"0\">\nCommand: \"sleep 12; echo RW_WAKE_DONE\"\n</harness_notice>"
    );
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

/// A busy session queues the notice as a visible steer row (TS `queueIfBusy`).
#[tokio::test]
async fn a_bash_completion_notice_on_a_busy_session_queues_a_visible_steer_row() {
    let worker = created_worker_with_journal().await;
    worker.core.lock().unwrap().busy = true;
    let notify = Arc::new(crate::worker::WorkNotify::new(Arc::default()));
    admit_kernel_notice(
        &worker.recovery,
        &worker.core,
        &notify,
        crate::engine::KernelNotice::bash_completion(99, "make gates", 2),
        || false,
    );
    let core = worker.core.lock().unwrap();
    let item = core.steering.front().expect("the queued notice");
    assert!(item.queue_visible, "the busy session keeps a visible row");
    assert_eq!(item.policy, TurnPolicy::Queued);
    drop(core);
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

/// The withdrawal settles the busy evidence so the journal never promises a replay.
#[tokio::test]
async fn bash_consumed_withdraws_the_undelivered_notice_and_settles() {
    let worker = created_worker_with_journal().await;
    worker.dispatch("clear_queue", &json!({})).await;
    let notify = Arc::new(crate::worker::WorkNotify::new(Arc::default()));
    admit_kernel_notice(
        &worker.recovery,
        &worker.core,
        &notify,
        crate::engine::KernelNotice::bash_completion(4321, "sleep 12; echo RW_WAKE_DONE", 0),
        || false,
    );
    assert!(
        WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the notice admission is live work"
    );
    // A different command under a reused pid must not withdraw (TS
    // `_isAsyncBashCompletionActionFor` matches both).
    withdraw_bash_completion_notice(
        &worker.recovery,
        &worker.core,
        /*inbox*/
        None, // The direct steering lane carries no inbox store.
        &crate::engine::BashConsumedNotice {
            pid: 4321,
            command: "another command".to_string(),
        },
        Some(worker.engine.as_ref()),
    );
    assert!(
        worker.core.lock().unwrap().steering.len() == 1,
        "the mismatched withdrawal kept the row"
    );
    assert!(
        WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the kept row stays live work"
    );
    withdraw_bash_completion_notice(
        &worker.recovery,
        &worker.core,
        /*inbox*/
        None, // The direct steering lane carries no inbox store.
        &crate::engine::BashConsumedNotice {
            pid: 4321,
            command: "sleep 12; echo RW_WAKE_DONE".to_string(),
        },
        /*engine*/
        None, // A retired engine must not prevent withdrawal or its checkpoint.
    );
    {
        let core = worker.core.lock().unwrap();
        assert!(
            core.steering.is_empty() && core.follow_up.is_empty(),
            "the consumed notice withdrew"
        );
    }
    assert!(
        !WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the withdrawal settled the busy evidence"
    );
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "queue_purged");
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

/// Cancelling an owned queued admission settles the verdict: removed rows
/// leave no busy evidence and no replayable snapshot.
#[tokio::test]
async fn cancelled_admission_drop_settles_the_verdict() {
    let worker = created_worker_with_journal().await;
    worker.dispatch("clear_queue", &json!({})).await;
    // The input pause parks the runner, so the admitted prompt stays queued.
    let pause = worker
        .dispatch(
            "acquire_session_input_pause",
            &json!({ "activeSessionId": "target-session", "leaseKey": "verdict", "clientId": "test" }),
        )
        .await;
    assert!(pause.success, "pause failed: {pause:?}");
    let admitted = worker
        .dispatch("prompt", &json!({ "admissionId": "a1", "message": "go" }))
        .await;
    assert!(admitted.success, "prompt failed: {admitted:?}");
    assert!(
        WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the admitted prompt is live work"
    );
    let cancelled = worker
        .dispatch(
            "cancel_prompt_admission",
            &json!({ "admissionId": "a1", "cancelOwned": true }),
        )
        .await;
    assert_eq!(cancelled.data, Some(json!({ "status": "owned" })));
    assert!(
        !WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the dropped rows leave no busy evidence"
    );
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "queue_dropped");
    let (steering, follow_up, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        "target-session",
    )
    .unwrap()
    .expect("the drop flushed its snapshot");
    assert!(
        steering.is_empty() && follow_up.is_empty(),
        "lanes: {steering:?} {follow_up:?}"
    );
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

/// The in-flight turn is live work: only its own `turn_end` (after the idle flip) settles it.
#[tokio::test]
async fn mid_turn_withdrawal_keeps_the_in_flight_turn_busy() {
    let worker = created_worker_with_journal().await;
    // Mid-turn: the runner is streaming, and the withdrawal leaves
    // nothing queued behind it.
    worker.core.lock().unwrap().busy = true;
    worker.dispatch("clear_queue", &json!({})).await;
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "queue_cleared");
    assert!(
        latest.busy,
        "the in-flight turn keeps the withdrawal's verdict busy"
    );
    let (steering, follow_up, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        "target-session",
    )
    .unwrap()
    .expect("the withdrawal flushed its snapshot");
    assert!(
        steering.is_empty() && follow_up.is_empty(),
        "the withdrawn rows left the snapshot: {steering:?} {follow_up:?}"
    );
    // The turn ends: the runner's idle flip precedes its settle, so the
    // same empty lanes now record busy=false.
    worker.core.lock().unwrap().busy = false;
    worker.dispatch("clear_queue", &json!({})).await;
    let latest = latest_record(&worker);
    assert_eq!(latest.operation, "queue_cleared");
    assert!(!latest.busy, "the settled turn leaves the session idle");
    assert!(
        !WorkerRecoveryJournal::read_interrupted(&worker.config.recovery_journal_path),
        "the settled session proves nothing"
    );
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

// Keep the large command future out of the recovery tests' state machines.
async fn dispatch(worker: &Worker, command: &str, payload: &Value) -> DaemonResponse {
    Box::pin(worker.dispatch(command, payload)).await
}

/// Seed exactly the admitted snapshot a crashed worker leaves; no session history rewrite.
async fn recovery_review_worker(busy: bool) -> Arc<Worker> {
    let worker = worker_with_journal();
    let item = |message: &str| crate::journal::WorkerQueueItemRecord {
        message: message.to_string(),
        priority: Some(QueuePriority::Human),
        preview: None,
        custom_message: None,
        queue_key: None,
        queue_visible: true,
        policy: "queued".to_string(),
        images: vec![],
        forced_batch: false,
    };
    worker
        .recovery
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .record_queue_checkpoint(
            "target-session",
            "saved-session",
            None,
            busy,
            if busy { "prompt_accepted" } else { "shutdown" },
            &[item("possibly interrupted"), item("never started")],
            &[item("later follow up")],
            false,
        )
        .unwrap();
    let created = dispatch(
        &worker,
        "create",
        &json!({ "noSession": true, "cwd": "/tmp" }),
    )
    .await;
    assert!(created.success, "create failed: {created:?}");
    worker
}

async fn recovery_resume_payload(worker: &Worker) -> Value {
    let response = dispatch(worker, "get_queue", &json!({})).await;
    let queue = response.data.expect("reviewed queue");
    assert_eq!(queue["workerInstanceId"], worker.config.worker_instance_id);
    assert_eq!(queue["recoveryReviewRequired"], true);
    assert!(queue["recoveryReviewToken"].is_string());
    json!({ "recoveryReviewToken": queue["recoveryReviewToken"] })
}

#[tokio::test]
async fn recovery_checkpoint_keeps_picked_input_until_the_user_row_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    // The scripted engine (unlike the faux provider) holds BEFORE emitting its user row.
    let worker = scripted_worker_with_journal(
        dir.path(),
        json!({ "responses": [{ "text": "held", "delayMs": 60_000 }] }),
    );
    let create = json!({ "sessionPath": dir.path().join("session.jsonl"), "cwd": dir.path(), "name": "held" });
    assert!(dispatch(&worker, "create", &create).await.success);
    assert!(
        dispatch(&worker, "prompt", &json!({ "message": "picked" }))
            .await
            .success
    );
    // Both a concurrent admission and a read-only update snapshot can refresh the journal.
    assert!(
        dispatch(&worker, "follow_up", &json!({ "message": "later" }))
            .await
            .success
    );
    let snapshot = dispatch(&worker, "update_snapshot", &json!({})).await;
    assert_eq!(snapshot.data.unwrap()["busy"], true);
    let (steering, follow_up, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        &worker.config.active_session_id,
    )
    .unwrap()
    .unwrap();
    assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
    let texts = |lane: Vec<crate::journal::WorkerQueueItemRecord>| {
        lane.into_iter()
            .map(|item| item.message)
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(steering), ["picked"]);
    assert_eq!(texts(follow_up), ["later"]);
}

#[tokio::test]
async fn recovery_guard_cancelled_pick_is_gone_before_turn_settle() {
    for command in [
        "abort_and_clear_queue",
        "abort",
        "abort_and_send_queued",
        "cancel_prompt_admission",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let worker = scripted_worker_with_journal(
            dir.path(),
            json!({ "responses": [{ "text": "held", "delayMs": 60_000 }] }),
        );
        let create = json!({ "sessionPath": dir.path().join("session.jsonl"), "cwd": dir.path(), "name": "held" });
        assert!(dispatch(&worker, "create", &create).await.success);
        let prompt = json!({ "message": "picked", "admissionId": "owned" });
        assert!(dispatch(&worker, "prompt", &prompt).await.success);
        assert!(
            dispatch(&worker, "follow_up", &json!({ "message": "later" }))
                .await
                .success
        );
        let snapshot = || {
            WorkerRecoveryJournal::read_queue_snapshot(
                &worker.config.recovery_journal_path,
                &worker.config.active_session_id,
            )
            .unwrap()
            .unwrap()
        };
        assert_eq!(snapshot().0[0].message, "picked");
        let cancel = json!({ "admissionId": "owned", "cancelOwned": true });
        assert!(dispatch(&worker, command, &cancel).await.success);
        // On this current-thread runtime the turn cannot settle until we yield.
        assert!(worker.core.lock().unwrap().busy);
        let (steering, follow_up, _) = snapshot();
        assert!(
            steering.is_empty(),
            "{command} left {steering:?} replayable"
        );
        assert_eq!(
            follow_up.len(),
            usize::from(command != "abort_and_clear_queue")
        );
        // A later snapshot during the drain cannot put the reservation back.
        assert!(
            dispatch(&worker, "update_snapshot", &json!({}))
                .await
                .success
        );
        assert!(
            snapshot().0.is_empty(),
            "{command} resurrected a cancelled pick"
        );
        assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
    }
}

#[tokio::test]
async fn recovery_guard_abort_reports_an_unpersisted_withdrawal() {
    let dir = tempfile::tempdir().unwrap();
    let worker = scripted_worker_with_journal(dir.path(), json!({ "responses": [] }));
    let create = json!({ "noSession": true, "cwd": dir.path() });
    assert!(dispatch(&worker, "create", &create).await.success);
    let _pause = worker.hold_queued_work_pause("cancel");
    assert!(
        dispatch(&worker, "prompt", &json!({ "message": "pending" }))
            .await
            .success
    );
    let path = &worker.config.recovery_journal_path;
    std::fs::rename(path, dir.path().join("saved")).unwrap();
    std::fs::create_dir(path).unwrap();
    assert!(!dispatch(&worker, "abort", &json!({})).await.success);
}

async fn reviewed_direct_worker(dir: &std::path::Path) -> Arc<Worker> {
    let worker = scripted_worker_with_journal(dir, json!({ "responses": [] }));
    let direct = serde_json::from_value(json!({
        "message": "direct", "policy": "direct", "queue_visible": false,
    }))
    .unwrap();
    worker
        .recovery
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .record_queue_snapshot("target-session", &[direct], &[], /*suspended*/ false)
        .unwrap();
    let create = json!({ "sessionPath": dir.join("session.jsonl"), "cwd": dir, "name": "held" });
    assert!(dispatch(&worker, "create", &create).await.success);
    worker
}

#[tokio::test]
async fn recovery_guard_plain_abort_preserves_the_parked_review() {
    let dir = tempfile::tempdir().unwrap();
    let worker = reviewed_direct_worker(dir.path()).await;
    let before = recovery_resume_payload(&worker).await;
    assert!(dispatch(&worker, "abort", &json!({})).await.success);
    assert_eq!(recovery_resume_payload(&worker).await, before);
}

#[tokio::test]
async fn recovery_guard_failed_review_edit_keeps_the_original_queue() {
    let dir = tempfile::tempdir().unwrap();
    let worker = reviewed_direct_worker(dir.path()).await;
    let before = recovery_resume_payload(&worker).await;
    let path = &worker.config.recovery_journal_path;
    std::fs::rename(path, dir.path().join("saved")).unwrap();
    std::fs::create_dir(path).unwrap();
    for mutation in [
        json!({ "type": "delete" }),
        json!({ "type": "replace", "lane": "followUp", "text": "new" }),
    ] {
        let mut edit = before.clone();
        edit["lane"] = json!("steering");
        edit["index"] = json!(0);
        edit["expectedText"] = json!("direct");
        edit["mutation"] = mutation;
        assert!(
            !dispatch(&worker, "mutate_queued_message", &edit)
                .await
                .success
        );
        assert_eq!(recovery_resume_payload(&worker).await, before);
    }
}

#[tokio::test]
async fn recovery_guard_committed_resume_survives_failed_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let worker = reviewed_direct_worker(dir.path()).await;
    assert!(dispatch(&worker, "clear_queue", &json!({})).await.success);
    let reviewed = recovery_resume_payload(&worker).await;
    // Only the all-idle rewrite fails. The release append is already durable.
    let path = &worker.config.recovery_journal_path;
    std::fs::create_dir(path.with_extension(format!("jsonl.tmp-{}", std::process::id()))).unwrap();
    let response = dispatch(&worker, "resume_queue", &reviewed).await;
    assert!(response.success, "resume failed: {response:?}");
    assert!(!worker.core.lock().unwrap().recovery_review_required);
    *worker.recovery.lock().unwrap() = None;
    let reopened = WorkerRecoveryJournal::open(path).unwrap();
    assert!(!reopened.queue_review_required("target-session"));
}

#[tokio::test]
async fn recovery_review_rejects_reused_token_after_failed_pickup() {
    let dir = tempfile::tempdir().unwrap();
    let worker = reviewed_direct_worker(dir.path()).await;
    let pause = worker.hold_queued_work_pause("pickup");
    let (done, settled) = tokio::sync::oneshot::channel();
    worker.core.lock().unwrap().steering[0].done = Some(super::queue::TurnWaiter::Settled(done));
    let reviewed = recovery_resume_payload(&worker).await;
    assert!(dispatch(&worker, "resume_queue", &reviewed).await.success);

    // The release committed, but pickup cannot reserve the entry. The exact
    // same row returns to review on the same worker.
    let path = &worker.config.recovery_journal_path;
    let saved = dir.path().join("saved");
    std::fs::rename(path, &saved).unwrap();
    std::fs::create_dir(path).unwrap();
    drop(pause);
    let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), settled)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(outcome, super::queue::TurnSettle::Failed(_)));
    std::fs::remove_dir(path).unwrap();
    std::fs::rename(saved, path).unwrap();

    let _pause = worker.hold_queued_work_pause("review");
    let fresh = recovery_resume_payload(&worker).await;
    assert!(!dispatch(&worker, "resume_queue", &reviewed).await.success);
    assert!(dispatch(&worker, "resume_queue", &fresh).await.success);
    assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
}

async fn failed_user_append_worker(dir: &std::path::Path) -> Arc<Worker> {
    let worker = scripted_worker_with_journal(dir, json!({ "responses": ["unreachable"] }));
    let path = dir.join("session.jsonl");
    let create = json!({ "sessionPath": path, "cwd": dir, "name": "held" });
    assert!(dispatch(&worker, "create", &create).await.success);
    // Fail the real append path without making the recovery journal unavailable.
    let saved = dir.join("original.jsonl");
    std::fs::rename(&path, &saved).unwrap();
    std::fs::create_dir(&path).unwrap();
    let result = dispatch(
        &worker,
        "prompt_and_wait",
        &json!({ "message": "uncertain" }),
    )
    .await;
    assert!(
        !result.success,
        "a failed user append must not report success"
    );
    worker
}

#[tokio::test]
async fn recovery_review_cannot_retry_a_failed_user_append_without_reopening() {
    let dir = tempfile::tempdir().unwrap();
    let worker = failed_user_append_worker(dir.path()).await;
    let reviewed = recovery_resume_payload(&worker).await;
    assert!(!dispatch(&worker, "resume_queue", &reviewed).await.success);
    assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
    let (steering, _, _) = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        &worker.config.active_session_id,
    )
    .unwrap()
    .unwrap();
    assert_eq!(steering.len(), 1);
    assert_eq!(steering[0].message, "uncertain");
}

#[tokio::test]
async fn recovery_guard_idle_failed_append_cannot_survive_acknowledged_clear() {
    let dir = tempfile::tempdir().unwrap();
    let worker = failed_user_append_worker(dir.path()).await;
    assert!(
        dispatch(&worker, "abort_and_clear_queue", &json!({}))
            .await
            .success
    );
    let reviewed = recovery_resume_payload(&worker).await;
    assert!(!dispatch(&worker, "resume_queue", &reviewed).await.success);
    assert!(
        dispatch(&worker, "update_snapshot", &json!({}))
            .await
            .success
    );
    assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
    // Transfer exclusive journal ownership just as worker exit would.
    *worker.recovery.lock().unwrap() = None;

    // Restore the original header without a user row. The cancelled prompt
    // must not be offered for replay by the replacement worker.
    let path = dir.path().join("session.jsonl");
    std::fs::remove_dir(&path).unwrap();
    std::fs::rename(dir.path().join("original.jsonl"), &path).unwrap();
    let replacement = scripted_worker_with_journal(dir.path(), json!({ "responses": [] }));
    let create = json!({ "sessionPath": path, "cwd": dir.path() });
    assert!(dispatch(&replacement, "create", &create).await.success);
    let queue = dispatch(&replacement, "get_queue", &json!({}))
        .await
        .data
        .unwrap();
    assert_eq!(queue["steering"], json!([]));
    assert!(dispatch(&replacement, "shutdown", &json!({})).await.success);
}

#[tokio::test]
async fn recovery_review_resumes_only_unaccepted_inputs_even_with_identical_text() {
    let live = tempfile::tempdir().unwrap();
    let saved = tempfile::tempdir().unwrap();
    let worker = scripted_worker_with_journal(
        live.path(),
        json!({ "engine": "faux", "responses": [{ "text": "held", "delayMs": 60_000 }] }),
    );
    let create = |dir: &std::path::Path| {
        json!({
            "sessionPath": dir.join("session.jsonl"),
            "cwd": dir,
            "name": "recovery",
        })
    };
    assert!(
        dispatch(&worker, "create", &create(live.path()))
            .await
            .success
    );
    let mut events = worker.events.subscribe();
    let pause = worker.hold_queued_work_pause("recovery");
    for (command, text) in [
        ("prompt", "repeat"),
        ("steer", "repeat"),
        ("follow_up", "last"),
    ] {
        assert!(
            dispatch(&worker, command, &json!({ "message": text }))
                .await
                .success
        );
    }
    drop(pause);
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let frame = events.recv().await.unwrap();
            if frame.outbound_type == "session_event" {
                let event = &serde_json::from_slice::<Value>(&frame.payload).unwrap()["event"];
                if event["type"] == "message_end" && event["message"]["role"] == "user" {
                    break;
                }
            }
        }
    })
    .await
    .expect("the first user row is durable while the answer is held");

    // Capture the crash boundary before any further queue mutation or clean shutdown.
    // Reopen those exact bytes on a fresh worker, not the original's later idle journal.
    for name in ["session.jsonl", "recovery.jsonl"] {
        std::fs::copy(live.path().join(name), saved.path().join(name)).unwrap();
    }
    assert!(dispatch(&worker, "shutdown", &json!({})).await.success);
    let replacement = scripted_worker_with_journal(saved.path(), json!({ "responses": ["ack"] }));
    assert!(
        dispatch(&replacement, "create", &create(saved.path()))
            .await
            .success
    );
    let reviewed = recovery_resume_payload(&replacement).await;
    let queue = dispatch(&replacement, "get_queue", &json!({}))
        .await
        .data
        .unwrap();
    assert_eq!(queue["steering"], json!(["repeat"]));
    assert_eq!(queue["followUp"], json!(["last"]));
    assert_eq!(
        replacement
            .core
            .lock()
            .unwrap()
            .steering
            .front()
            .map(|item| item.policy),
        Some(TurnPolicy::Queued),
        "the surviving row is the queued steer, not the identical direct prompt"
    );
    assert!(
        dispatch(&replacement, "resume_queue", &reviewed)
            .await
            .success
    );
    let idle = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        dispatch(&replacement, "wait_for_idle", &json!({})),
    )
    .await
    .expect("the reviewed tail settles");
    assert!(idle.success);
    let messages = dispatch(&replacement, "get_messages", &json!({}))
        .await
        .data
        .unwrap();
    let users: Vec<_> = messages["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "user")
        .map(crate::types::message_text)
        .collect();
    assert_eq!(users, ["repeat", "repeat", "last"]);
    assert!(dispatch(&replacement, "shutdown", &json!({})).await.success);
}

#[tokio::test]
async fn recovery_review_preserves_all_lanes_and_rejects_implicit_resume() {
    let worker = recovery_review_worker(/*busy*/ true).await;
    let before = {
        let core = worker.core.lock().unwrap();
        queue_lanes(&core)
    };
    for command in [
        "prompt",
        "prompt_and_wait",
        "steer",
        "follow_up",
        "abort_and_send_queued",
    ] {
        let response = dispatch(
            &worker,
            command,
            &json!({ "message": "must not run", "streamingBehavior": "steer" }),
        )
        .await;
        assert!(
            !response.success,
            "implicit resume via {command}: {response:?}"
        );
    }
    // The shared resume helper is also used by compaction, queue edits and abort helpers.
    worker.resume_queued_input();
    for command in ["get_state", "get_queue"] {
        let response = dispatch(&worker, command, &json!({})).await;
        assert_eq!(response.data.unwrap()["recoveryReviewRequired"], true);
    }
    let after = {
        let core = worker.core.lock().unwrap();
        assert!(core.recovery_review_required && core.queued_input_suspended);
        queue_lanes(&core)
    };
    assert_eq!(
        (before.steering, before.follow_up),
        (after.steering, after.follow_up)
    );

    // An explicit edit stays held and is durable; it must not silently acknowledge recovery.
    let reviewed = recovery_resume_payload(&worker).await;
    let edit = dispatch(
        &worker,
        "mutate_queued_message",
        &json!({
            "lane": "steering", "index": 0, "expectedText": "possibly interrupted",
            "recoveryReviewToken": reviewed["recoveryReviewToken"],
            "mutation": { "type": "replace", "text": "reviewed replacement" }
        }),
    )
    .await;
    assert!(edit.success);
    let journal = worker.recovery.lock().unwrap();
    let journal = journal.as_ref().unwrap();
    assert!(journal.queue_review_required("target-session"));
    let lanes = journal.latest_queue_snapshot("target-session").unwrap();
    assert_eq!(
        lanes
            .0
            .iter()
            .map(|row| row.message.as_str())
            .collect::<Vec<_>>(),
        ["reviewed replacement", "never started"]
    );
    assert_eq!(lanes.1[0].message, "later follow up");
    worker.core.lock().unwrap().shutdown_requested = true;
    worker.work_notify.notify_one();
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

#[tokio::test]
async fn recovery_review_survives_clean_stop_and_failed_explicit_resume() {
    let worker = recovery_review_worker(/*busy*/ true).await;
    let path = worker.config.recovery_journal_path.clone();
    // A later clean stop must not erase the previously unreviewed recovery.
    worker.record_recovery(false, "shutdown").unwrap();
    let original = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let payload = recovery_resume_payload(&worker).await;
    let response = dispatch(&worker, "resume_queue", &payload).await;
    assert!(!response.success);
    assert!(worker.core.lock().unwrap().recovery_review_required);
    assert!(worker
        .recovery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .queue_review_required("target-session"));
    std::fs::remove_dir(&path).unwrap();
    std::fs::write(&path, original).unwrap();

    // Re-open the exact persisted snapshot, as a second worker would do.
    *worker.recovery.lock().unwrap() = None;
    let reopened = WorkerRecoveryJournal::open(&path).unwrap();
    assert!(reopened.queue_review_required("target-session"));
    *worker.recovery.lock().unwrap() = Some(reopened);
    // Clearing all rows still leaves an explicit review to acknowledge. It is not an error
    // to resume an empty recovery queue: the user deliberately removed the uncertain work.
    assert!(dispatch(&worker, "clear_queue", &json!({})).await.success);
    assert!(worker.core.lock().unwrap().recovery_review_required);
    let payload = recovery_resume_payload(&worker).await;
    assert!(dispatch(&worker, "resume_queue", &payload).await.success);
    assert!(!worker.core.lock().unwrap().recovery_review_required);
    assert!(!worker
        .recovery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .queue_review_required("target-session"));
    worker.core.lock().unwrap().shutdown_requested = true;
    worker.work_notify.notify_one();
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

#[tokio::test]
async fn recovery_review_is_not_newly_required_after_a_confirmed_clean_stop() {
    let worker = recovery_review_worker(/*busy*/ false).await;
    assert!(!worker.core.lock().unwrap().recovery_review_required);
    assert!(!worker
        .recovery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .queue_review_required("target-session"));
    let response = dispatch(&worker, "get_state", &json!({})).await;
    assert_eq!(response.data.unwrap()["recoveryReviewRequired"], false);
    worker.core.lock().unwrap().shutdown_requested = true;
    worker.work_notify.notify_one();
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

#[tokio::test]
async fn recovery_review_explicit_resume_durably_releases_the_preserved_queue() {
    let worker = recovery_review_worker(/*busy*/ true).await;
    let (done, settled) = tokio::sync::oneshot::channel();
    worker
        .core
        .lock()
        .unwrap()
        .follow_up
        .back_mut()
        .unwrap()
        .done = Some(super::queue::TurnWaiter::Settled(done));
    let payload = recovery_resume_payload(&worker).await;
    let response = dispatch(&worker, "resume_queue", &payload).await;
    assert!(response.success, "resume failed: {response:?}");
    tokio::time::timeout(std::time::Duration::from_secs(5), settled)
        .await
        .unwrap()
        .unwrap();
    assert!(!worker.core.lock().unwrap().recovery_review_required);
    assert!(!worker
        .recovery
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .queue_review_required("target-session"));
    worker.core.lock().unwrap().shutdown_requested = true;
    worker.work_notify.notify_one();
    let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
}

#[tokio::test]
async fn recovery_review_includes_give_up_and_pending_rows_without_a_verdict() {
    for operation in [None, Some("worker_gave_up")] {
        let worker = worker_with_journal();
        {
            let mut guard = worker.recovery.lock().unwrap();
            let journal = guard.as_mut().unwrap();
            let row = serde_json::from_value(json!({ "message": "preserve this row" })).unwrap();
            journal
                .record_queue_snapshot("target-session", &[row], &[], false)
                .unwrap();
            if let Some(operation) = operation {
                journal
                    .record("target-session", "saved-session", None, false, operation)
                    .unwrap();
            }
        }
        assert!(
            dispatch(
                &worker,
                "create",
                &json!({ "noSession": true, "cwd": "/tmp" })
            )
            .await
            .success
        );
        let core = worker.core.lock().unwrap();
        assert!(core.recovery_review_required);
        assert_eq!(core.steering.front().unwrap().message, "preserve this row");
        drop(core);
        worker.core.lock().unwrap().shutdown_requested = true;
        worker.work_notify.notify_one();
        let _ = std::fs::remove_dir_all(worker.config.socket_path.parent().unwrap());
    }
}

#[tokio::test]
async fn recovery_review_rejects_missing_changed_queue_and_replaced_worker_tokens() {
    let worker = recovery_review_worker(/*busy*/ true).await;
    let reviewed = recovery_resume_payload(&worker).await;
    assert!(!dispatch(&worker, "resume_queue", &json!({})).await.success);

    // Same visible queue and active ID, but a different worker cannot accept the old review.
    let replacement = recovery_review_worker(/*busy*/ true).await;
    assert_ne!(
        worker.config.worker_instance_id,
        replacement.config.worker_instance_id
    );
    assert!(
        !dispatch(&replacement, "resume_queue", &reviewed)
            .await
            .success
    );
    assert!(replacement.core.lock().unwrap().recovery_review_required);
    let stale_delete = json!({
        "lane": "steering", "index": 0, "expectedText": "possibly interrupted",
        "recoveryReviewToken": reviewed["recoveryReviewToken"],
        "mutation": { "type": "delete" }
    });
    assert!(
        !dispatch(&replacement, "mutate_queued_message", &stale_delete)
            .await
            .success
    );
    assert_eq!(replacement.core.lock().unwrap().steering.len(), 2);

    // Even unchanged text with new attachments invalidates review; journal lanes alone
    // cannot detect this change when attachments are modified in memory.
    let edited = dispatch(
        &worker,
        "mutate_queued_message",
        &json!({
            "lane": "steering", "index": 0, "expectedText": "possibly interrupted",
            "recoveryReviewToken": reviewed["recoveryReviewToken"],
            "mutation": { "type": "replace", "text": "possibly interrupted",
                "images": [{ "type": "image", "mimeType": "image/png", "data": "ZmFrZQ==" }] }
        }),
    )
    .await;
    assert_eq!(edited.data.unwrap()["status"], "applied");
    assert!(!dispatch(&worker, "resume_queue", &reviewed).await.success);
    assert!(worker.core.lock().unwrap().recovery_review_required);
    let updated = recovery_resume_payload(&worker).await;
    assert_ne!(reviewed, updated);
    assert!(
        !dispatch(&worker, "mutate_queued_message", &stale_delete)
            .await
            .success
    );
    assert_eq!(worker.core.lock().unwrap().steering.len(), 2);
    // Clearing the queue also invalidates a token. The reviewed empty queue still can
    // be explicitly acknowledged without invoking the scripted model with fake images.
    assert!(dispatch(&worker, "clear_queue", &json!({})).await.success);
    assert!(!dispatch(&worker, "resume_queue", &updated).await.success);
    let empty = recovery_resume_payload(&worker).await;
    assert!(dispatch(&worker, "resume_queue", &empty).await.success);
    assert!(!dispatch(&worker, "resume_queue", &empty).await.success);
    assert!(
        !dispatch(&worker, "mutate_queued_message", &stale_delete)
            .await
            .success
    );
    for fixture in [worker, replacement] {
        fixture.core.lock().unwrap().shutdown_requested = true;
        fixture.work_notify.notify_one();
        let _ = std::fs::remove_dir_all(fixture.config.socket_path.parent().unwrap());
    }
}
