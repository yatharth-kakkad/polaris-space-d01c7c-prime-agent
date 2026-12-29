//! No runner is started: these tests count pending wake rows, not model calls.
use super::*;
use crate::child_status_notices::{mint, mint_for};
use crate::worker::queue::withdraw_child_completion_notice;
use pa_core::session_engine::rlm_notices::{
    create_rlm_child_failure_message, create_rlm_child_terminal_notice, ChildCompletion,
    RlmChildTerminalNotice,
};
use pa_types::session::CustomMessage;

fn no_reply(child_id: &str) -> CustomMessage {
    create_rlm_child_terminal_notice(
        &RlmChildTerminalNotice::CompletedWithoutReply {
            child_id: child_id.to_string(),
            session_name: "lane".to_string(),
            last_assistant_text_preview: Some("done".to_string()),
        },
        1_000,
    )
}

fn payload(row: CustomMessage, nonce: &str) -> Value {
    let (text, wire) = child_notice_wire(row);
    json!({"message": text, "customMessage": wire, "rlmNoticeNonce": nonce})
}

fn completion_payload(run: &ChildCompletion) -> Value {
    let mut row = no_reply(run.child_id());
    run.tag(&mut row);
    payload(row, &mint_for(Some(run.clone())))
}

fn acknowledge(worker: &Worker, inbox: &Arc<SessionInbox>, run: &ChildCompletion) {
    assert!(run.mark_delivered());
    let _ = withdraw_child_completion_notice(
        &worker.recovery,
        &worker.core,
        Some((inbox, &worker.inbox_arrivals)),
        run,
        Some(worker.engine.as_ref()),
    );
}

fn pending(worker: &Worker) -> crate::journal::QueueSnapshotLanes {
    let snapshot = WorkerRecoveryJournal::read_queue_snapshot(
        &worker.config.recovery_journal_path,
        &worker.config.active_session_id,
    )
    .unwrap()
    .expect("queue checkpoint");
    let core = worker.core.lock().unwrap();
    let lanes = queue_lanes(&core);
    assert_eq!(
        snapshot,
        (lanes.steering, lanes.follow_up, core.queued_input_suspended)
    );
    snapshot
}

fn restore_inbox(worker: &Worker, dir: &std::path::Path) -> Arc<SessionInbox> {
    // The journal restores the custom rows, not the in-process arrivals batch.
    let (steering, follow_up, suspended) = restore_queue_snapshot(
        worker.recovery.lock().unwrap().as_ref().unwrap(),
        &worker.config.active_session_id,
    );
    {
        let mut core = worker.core.lock().unwrap();
        core.steering = steering;
        core.follow_up = follow_up;
        core.queued_input_suspended = suspended;
    }
    worker.inbox_arrivals.lock().unwrap().clear();
    let inbox = Arc::new(SessionInbox::open(Some(dir)));
    worker
        .agent_engine
        .as_ref()
        .unwrap()
        .set_inbox(Arc::clone(&inbox));
    inbox
}

#[tokio::test]
async fn only_admitted_child_messages_count_as_replies_at_settlement() {
    use pa_core::session_engine::inbox::{InboxReadFilter, MAX_INBOX_ITEMS};
    use pa_core::session_engine::rlm_host::RlmSubagentHost;

    let (worker, _, dir) = faux_worker_with_inbox();
    worker.core.lock().unwrap().busy = true;
    let engine = worker.agent_engine.as_ref().unwrap();
    let children = engine.children.as_ref().unwrap();
    for child in ["refused", "accepted"] {
        children
            .push_test_child(crate::rlm_children::RlmChildIdentity {
                rlm_child_id: child.to_string(),
                active_session_id: format!("live-{child}"),
                session_id: Some(child.to_string()),
                session_name: child.to_string(),
            })
            .await;
    }
    let inbox = Arc::new(SessionInbox::in_memory());
    engine.set_inbox(Arc::clone(&inbox));
    for index in 0..MAX_INBOX_ITEMS {
        inbox.push(inbox_notice("agent-message", "pending"), index as u64);
    }
    let reply = |active: &str, durable: &str| {
        json!({
            "message": "result",
            "sender": {
                "activeSessionId": active, "sessionId": durable,
                "parentActiveSessionId": "target-session",
            },
        })
    };
    let rejected = worker
        .dispatch("worker_deliver_message", &reply("live-refused", "refused"))
        .await;
    assert!(!rejected.success, "{rejected:?}");
    assert_eq!(
        inbox.read(&InboxReadFilter::default()).len(),
        MAX_INBOX_ITEMS
    );

    // Drain the otherwise idle engine runtime so a detached reply mark cannot
    // race the assertion. The successful delivery must count at ACK already.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while engine.runtime.metrics().num_alive_tasks() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("engine tasks drained");
    // An old active id cannot override the rebound child's durable id.
    let admitted = worker
        .dispatch("worker_deliver_message", &reply("live-refused", "accepted"))
        .await;
    assert!(admitted.success, "{admitted:?}");
    assert_eq!(inbox.len(), 1);
    children.settle_test_child("live-refused").await;
    children.settle_test_child("live-accepted").await;
    let entries = children.list_subagents().await.unwrap();
    assert_eq!(
        entries
            .iter()
            .map(|row| row.replied_since_task)
            .collect::<Vec<_>>(),
        [Some(false), Some(true)]
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn collection_retires_the_last_pending_wake_and_its_recovery_verdict() {
    for enabled in [true, false] {
        let (worker, inbox, dir) =
            faux_worker_with_inbox_settings(Some(json!({"agentInbox": {"enabled": enabled}})));
        let run = ChildCompletion::new("sub-1");
        assert!(
            worker
                .dispatch("steer", &completion_payload(&run))
                .await
                .success
        );
        if enabled {
            assert_eq!(arrival_rows(&worker), 1);
            assert!(admit_inbox_reminder(
                &worker.recovery,
                &worker.core,
                &worker.work_notify,
                &inbox,
                || false,
                worker.agent_engine.as_deref(),
            ));
            assert_eq!(reminder_rows(&worker), 1);
        } else {
            assert_eq!(pending(&worker).0.len(), 1);
        }
        assert!(WorkerRecoveryJournal::read_interrupted(
            &worker.config.recovery_journal_path
        ));

        acknowledge(&worker, &inbox, &run);

        assert_eq!(pending(&worker), (Vec::new(), Vec::new(), false));
        assert!(!WorkerRecoveryJournal::read_interrupted(
            &worker.config.recovery_journal_path
        ));
        assert!(inbox.is_empty() && SessionInbox::open(Some(&dir)).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn a_restored_mixed_queue_loses_only_the_collected_generation() {
    for enabled in [true, false] {
        let (worker, inbox, dir) =
            faux_worker_with_inbox_settings(Some(json!({"agentInbox": {"enabled": enabled}})));
        let run = ChildCompletion::new("sub-1");
        let cancelled = create_rlm_child_terminal_notice(
            &RlmChildTerminalNotice::Cancelled {
                child_id: "sub-1".to_string(),
                session_name: "lane".to_string(),
                reason: None,
            },
            2_000,
        );
        for request in [
            completion_payload(&run),
            completion_payload(&ChildCompletion::new("sub-1")),
            completion_payload(&ChildCompletion::new("sub-2")),
            payload(no_reply("sub-1"), &mint()), // legacy row, no run id
            payload(cancelled, &mint()),
            payload(
                create_rlm_child_failure_message("sub-1", "lane", "boom", 3_000),
                &mint(),
            ),
        ] {
            assert!(worker.dispatch("follow_up", &request).await.success);
        }
        // Both a peer and a human quote the exact notice text.
        let text = no_reply("sub-1").content.text();
        assert!(deliver_agent_message(&worker, &text).await.success);
        assert!(
            worker
                .dispatch("steer", &json!({"message": text}))
                .await
                .success
        );
        let mut expected = pending(&worker);
        let waiting = inbox.waiting_messages();

        let inbox = restore_inbox(&worker, &dir);
        assert_eq!(inbox.waiting_messages(), waiting);

        acknowledge(&worker, &inbox, &run);

        if enabled {
            assert_eq!(waiting.len(), 7);
            let survivors = &waiting[1..];
            assert_eq!(inbox.waiting_messages(), survivors);
            assert_eq!(worker.inbox_arrivals.lock().unwrap().as_slice(), survivors);
            assert_eq!((expected.0.len(), expected.1.len()), (2, 0));
            // The mixed batch still needs one wake. Only its projection changes.
            let wake = &mut expected.0[1];
            let (preview, text) =
                crate::worker::inbox_router::notice_text(survivors, survivors.len());
            wake.preview = Some(preview);
            wake.message = text;
            let twin = wake.custom_message.as_mut().unwrap();
            twin["content"] = json!(wake.message);
            twin["details"]["count"] = json!(survivors.len());
        } else {
            assert!(waiting.is_empty());
            assert_eq!((expected.0.len(), expected.1.len()), (2, 6));
            expected.1.remove(0);
        }
        assert_eq!(pending(&worker), expected);
        assert_eq!(
            SessionInbox::open(Some(&dir)).waiting_messages(),
            inbox.waiting_messages()
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn collecting_a_new_arrival_preserves_a_restored_peer_wake() {
    let (worker, inbox, dir) = faux_worker_with_inbox();
    let shown = inbox.push(bash_done_notice(1, "already shown"), 1_000);
    assert!(deliver_agent_message(&worker, "waiting peer").await.success);
    let waiting = inbox.waiting_messages();
    let inbox = restore_inbox(&worker, &dir);
    // An inlined message still waiting for transcript acceptance is not new.
    worker
        .core
        .lock()
        .unwrap()
        .inbox_shown_unaccepted
        .insert(shown.id);
    let run = ChildCompletion::new("sub-1");
    assert!(
        worker
            .dispatch("follow_up", &completion_payload(&run))
            .await
            .success
    );

    acknowledge(&worker, &inbox, &run);

    let (steering, follow_up, suspended) = pending(&worker);
    assert_eq!((steering.len(), follow_up.len(), suspended), (1, 0, false));
    assert_eq!(inbox.waiting_messages(), waiting);
    let peer = &waiting[1..];
    assert_eq!(worker.inbox_arrivals.lock().unwrap().as_slice(), peer);
    assert_eq!(
        steering[0].message,
        crate::worker::inbox_router::notice_text(peer, waiting.len()).1
    );
    let details = &steering[0].custom_message.as_ref().unwrap()["details"];
    assert_eq!(details["deliversAgentMessage"], true);
    assert_eq!(details["coversBashDone"], false);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn a_delayed_completion_cannot_resume_a_closed_parent() {
    for enabled in [true, false] {
        let (worker, inbox, dir) =
            faux_worker_with_inbox_settings(Some(json!({"agentInbox": {"enabled": enabled}})));
        let delayed = completion_payload(&ChildCompletion::new("sub-1"));
        // Replacement closes first, then clears the lanes before retiring the inbox.
        worker.agent_engine.as_ref().unwrap().mark_session_closed();
        worker.core.lock().unwrap().queued_input_suspended = true;
        let response = worker.dispatch("follow_up", &delayed).await;
        assert_eq!(response.data, Some(json!({"queued": false})));
        assert!(inbox.is_empty());
        {
            let core = worker.core.lock().unwrap();
            assert!(core.steering.is_empty() && core.follow_up.is_empty());
            assert!(core.queued_input_suspended);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn a_delayed_completion_cannot_follow_a_parent_across_replacement() {
    for enabled in [true, false] {
        let (worker, _, dir) =
            faux_worker_with_inbox_settings(Some(json!({"agentInbox": {"enabled": enabled}})));
        worker.core.lock().unwrap().store = Some(crate::session_store::SessionFile::create(
            "/fixture", /*parent_session*/ None, 0,
        ));
        let delayed = completion_payload(&ChildCompletion::new("sub-1"));
        // An in-memory fork can keep both the active and persisted session ids.
        worker.teardown_for_replacement().await.unwrap();
        worker.refresh_replaced_session_state().await;
        let successor = Arc::new(SessionInbox::in_memory());
        worker
            .agent_engine
            .as_ref()
            .unwrap()
            .set_inbox(Arc::clone(&successor));
        for current in [
            json!({"message": "human"}),
            payload(
                create_rlm_child_failure_message("sub-1", "lane", "boom", 2_000),
                &mint(),
            ),
            completion_payload(&ChildCompletion::new("sub-1")),
        ] {
            let admitted = worker.dispatch("steer", &current).await;
            assert_eq!(admitted.data, Some(json!({"queued": true})));
        }
        let expected = pending(&worker);
        let waiting = successor.waiting_messages();

        let response = worker.dispatch("follow_up", &delayed).await;

        assert_eq!(response.data, Some(json!({"queued": false})));
        assert_eq!(pending(&worker), expected);
        assert_eq!(successor.waiting_messages(), waiting);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn an_in_flight_notice_arriving_after_collection_neither_queues_nor_resumes() {
    for enabled in [true, false] {
        let (worker, inbox, dir) =
            faux_worker_with_inbox_settings(Some(json!({"agentInbox": {"enabled": enabled}})));
        let run = ChildCompletion::new("sub-1");
        let delayed = completion_payload(&run);
        worker.core.lock().unwrap().queued_input_suspended = true;
        acknowledge(&worker, &inbox, &run);

        let response = worker.dispatch("follow_up", &delayed).await;
        assert!(response.success, "{response:?}");
        assert_eq!(response.data, Some(json!({"queued": false})));
        assert!(inbox.is_empty());
        assert!(!WorkerRecoveryJournal::read_interrupted(
            &worker.config.recovery_journal_path
        ));
        {
            let core = worker.core.lock().unwrap();
            assert!(core.queued_input_suspended);
            assert!(core.steering.is_empty() && core.follow_up.is_empty());
        }
        assert!(
            !worker.dispatch("follow_up", &delayed).await.success,
            "even a skipped notice consumes its nonce"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
