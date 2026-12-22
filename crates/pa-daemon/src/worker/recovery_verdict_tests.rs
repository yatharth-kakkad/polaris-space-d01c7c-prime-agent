//! Worker tests.
use super::*;

fn worker_with_journal() -> Arc<Worker> {
    let dir = std::env::temp_dir().join(format!("pa-worker-verdict-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = WorkerConfig {
        socket_path: dir.join("worker.sock"),
        supervisor_socket_path: PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: uuid::Uuid::new_v4().to_string(),
        active_session_id: "target-session".to_string(),
        agent_dir: dir.join("agent"),
        recovery_journal_path: dir.join("recovery.jsonl"),
        telemetry_disabled: None,
        script: Some(json!({ "responses": ["ack"] })),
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
    let created = worker
        .dispatch("create", &json!({ "noSession": true, "cwd": "/tmp" }))
        .await;
    assert!(created.success, "create failed: {created:?}");
    worker
}

async fn recovery_resume_payload(worker: &Worker) -> Value {
    let response = worker.dispatch("get_queue", &json!({})).await;
    let queue = response.data.expect("reviewed queue");
    assert_eq!(queue["workerInstanceId"], worker.config.worker_instance_id);
    json!({ "recoveryReviewToken": queue["recoveryReviewToken"] })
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
        let response = worker
            .dispatch(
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
        let response = worker.dispatch(command, &json!({})).await;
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
    let edit = worker
        .dispatch(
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
    let response = worker.dispatch("resume_queue", &payload).await;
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
    assert!(worker.dispatch("clear_queue", &json!({})).await.success);
    assert!(worker.core.lock().unwrap().recovery_review_required);
    let payload = recovery_resume_payload(&worker).await;
    assert!(worker.dispatch("resume_queue", &payload).await.success);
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
    let response = worker.dispatch("get_state", &json!({})).await;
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
    let response = worker.dispatch("resume_queue", &payload).await;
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
            worker
                .dispatch("create", &json!({ "noSession": true, "cwd": "/tmp" }))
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
    Box::pin(async {
        let worker = Box::pin(recovery_review_worker(/*busy*/ true)).await;
        let reviewed = Box::pin(recovery_resume_payload(&worker)).await;
        assert!(
            !Box::pin(worker.dispatch("resume_queue", &json!({})))
                .await
                .success
        );

        // Same visible queue and active ID, but a different worker cannot accept the old review.
        let replacement = Box::pin(recovery_review_worker(/*busy*/ true)).await;
        assert_ne!(
            worker.config.worker_instance_id,
            replacement.config.worker_instance_id
        );
        assert!(
            !replacement
                .dispatch("resume_queue", &reviewed)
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
            !replacement
                .dispatch("mutate_queued_message", &stale_delete)
                .await
                .success
        );
        assert_eq!(replacement.core.lock().unwrap().steering.len(), 2);

        // Even unchanged text with new attachments invalidates review; journal lanes alone
        // cannot detect this change when attachments are modified in memory.
        let edited = worker
        .dispatch(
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
        assert!(!worker.dispatch("resume_queue", &reviewed).await.success);
        assert!(worker.core.lock().unwrap().recovery_review_required);
        let updated = recovery_resume_payload(&worker).await;
        assert_ne!(reviewed, updated);
        assert!(
            !worker
                .dispatch("mutate_queued_message", &stale_delete)
                .await
                .success
        );
        assert_eq!(worker.core.lock().unwrap().steering.len(), 2);
        // Clearing the queue also invalidates a token. The reviewed empty queue still can
        // be explicitly acknowledged without invoking the scripted model with fake images.
        assert!(worker.dispatch("clear_queue", &json!({})).await.success);
        assert!(!worker.dispatch("resume_queue", &updated).await.success);
        let empty = recovery_resume_payload(&worker).await;
        assert!(worker.dispatch("resume_queue", &empty).await.success);
        assert!(!worker.dispatch("resume_queue", &empty).await.success);
        assert!(
            !worker
                .dispatch("mutate_queued_message", &stale_delete)
                .await
                .success
        );
        for fixture in [worker, replacement] {
            fixture.core.lock().unwrap().shutdown_requested = true;
            fixture.work_notify.notify_one();
            let _ = std::fs::remove_dir_all(fixture.config.socket_path.parent().unwrap());
        }
    })
    .await;
}
