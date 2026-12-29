//! Queue-lane mutation command: `mutate_queued_message`.
//! Wire contract: `get_queue` and the
//! `session_action_update` events expose each lane's message previews,
//! and a mutation addresses one preview by `lane` + `index` + `expectedText`.

use serde_json::Value;

use crate::protocol::{response_failure, response_success, DaemonResponse};
use crate::worker::{parse_prompt_images, Lane, QueuedItem, SessionCore, Worker};

/// The wire lane names: `"steering"` and `"followUp"`.
fn wire_lane(value: Option<&Value>) -> Option<Lane> {
    match value.and_then(Value::as_str) {
        Some("steering") => Some(Lane::Steering),
        Some("followUp") => Some(Lane::FollowUp),
        _ => None,
    }
}

impl Worker {
    /// `mutate_queued_message { lane, index, expectedText, mutation }`:
    /// apply one delete/move/replace against the queue preview.
    /// Rejections are statuses; malformed requests and failed review commits are errors.
    pub(crate) fn handle_mutate_queued_message(&self, payload: &Value) -> DaemonResponse {
        if let Err(response) = self.require_created("mutate_queued_message") {
            return response;
        }
        let Some(lane) = wire_lane(payload.get("lane")) else {
            return response_failure(
                None,
                "mutate_queued_message",
                "mutate_queued_message requires lane \"steering\" or \"followUp\"",
                None,
            );
        };
        let Some(index) = payload.get("index").and_then(Value::as_u64) else {
            return response_failure(
                None,
                "mutate_queued_message",
                "mutate_queued_message requires an index",
                None,
            );
        };
        let expected = payload
            .get("expectedText")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(mutation) = payload.get("mutation") else {
            return response_failure(
                None,
                "mutate_queued_message",
                "mutate_queued_message requires a mutation",
                None,
            );
        };
        let mutation_type = mutation
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !matches!(mutation_type, "delete" | "move" | "replace") {
            return response_failure(
                None,
                "mutate_queued_message",
                "mutate_queued_message requires mutation.type \"delete\", \"move\", or \"replace\"",
                None,
            );
        }
        let index = index as usize;
        // Reviewed edits and resume use the same recovery -> core lock order.
        // No other client may observe an edit that the journal did not accept.
        let reviewed = payload.get("recoveryReviewToken").is_some();
        let status = {
            let mut recovery = reviewed.then(|| self.recovery.lock().unwrap());
            let mut core = self.core.lock().unwrap();
            if !self.recovery_review_matches(&core, payload) {
                return response_failure(
                    None,
                    "mutate_queued_message",
                    "Recovery review is missing or stale; inspect get_queue before editing.",
                    None,
                );
            }
            let commit_review = |core: &SessionCore| {
                if !core.recovery_review_required {
                    return Ok(());
                }
                let Some(journal) = recovery.as_deref_mut().and_then(Option::as_mut) else {
                    anyhow::bail!("Recovery journal unavailable");
                };
                let lanes = crate::worker::queue_lanes(core);
                let store = core.store.as_ref();
                let session_file = store.map(|store| store.path.to_string_lossy().to_string());
                journal.record_queue_checkpoint_review(
                    &core.active_session_id,
                    store.map_or("", crate::session_store::SessionFile::session_id),
                    session_file.as_deref(),
                    core.busy || !lanes.steering.is_empty() || !lanes.follow_up.is_empty(),
                    "queue_mutated",
                    lanes,
                    core.queued_input_suspended,
                    /*recovery_review_required*/ true,
                )
            };
            let status = match mutate_lane(
                &mut core,
                lane,
                index,
                expected,
                mutation,
                mutation_type,
                commit_review,
            ) {
                Ok(status) => status,
                Err(error) => {
                    eprintln!("pa-daemon: recovery queue edit failed: {error:#}");
                    return response_failure(
                        None,
                        "mutate_queued_message",
                        "Could not persist recovery queue edit",
                        None,
                    );
                }
            };
            if status == "applied" {
                crate::worker::clear_withdrawn_progress_note(&core, self.engine.as_ref());
            }
            status
        };
        if status == "applied" {
            // Only an ordinary edit resumes the suspension. A reviewed queue
            // stays parked until a separate, token-authorized resume.
            if !reviewed {
                self.resume_queued_input();
                self.checkpoint_queue(crate::worker::QueueCheckpoint::Settle {
                    operation: "queue_mutated",
                });
            }
            let _ = crate::worker::emit_action_update_fresh(&self.core, &self.events);
            if !reviewed && mutation_type != "move" {
                self.work_notify.notify_one();
            }
        }
        response_success(
            None,
            "mutate_queued_message",
            Some(serde_json::json!({ "status": status })),
        )
    }

    /// Bind an explicit recovery review to this worker and all execution-affecting
    /// queue data, not just its visible previews. Caller holds the core lock.
    pub(crate) fn recovery_review_token(&self, core: &crate::worker::SessionCore) -> String {
        let lane = |items: &std::collections::VecDeque<crate::worker::QueuedItem>| {
            items
                .iter()
                .map(|item| {
                    serde_json::json!({
                        "message": item.message,
                        "priority": item.priority,
                        "preview": item.preview,
                        "customMessage": item.custom_message,
                        "agentMessage": item.agent_message,
                        "queueKey": item.queue_key,
                        "admissionId": item.admission_id,
                        "images": item.images,
                        "queueVisible": item.queue_visible,
                        "policy": item.policy.journal_value(),
                        "forcedBatch": item.forced_batch,
                    })
                })
                .collect::<Vec<_>>()
        };
        // `done` is only the response receiver, not an execution input. Unlike the
        // old journal representation, this review includes in-memory attachments.
        let reviewed = serde_json::json!({
            "domain": "prime-agent.worker-recovery-review.v1",
            "workerInstanceId": self.config.worker_instance_id,
            "generation": core.generation,
            "reviewEpoch": core.recovery_review_epoch,
            "activeSessionId": core.active_session_id,
            "sessionId": core.store.as_ref().map(crate::session_store::SessionFile::session_id),
            "steering": lane(&core.steering),
            "followUp": lane(&core.follow_up),
            "steeringMode": core.steering_mode,
            "followUpMode": core.follow_up_mode,
            "forcedAllSteering": core.forced_all_steering,
            "pendingNextTurn": core.pending_next_turn,
        });
        format!("rr1-{}", crate::paths::hash_key(&reviewed.to_string(), 64))
    }

    pub(crate) fn recovery_review_matches(
        &self,
        core: &crate::worker::SessionCore,
        payload: &Value,
    ) -> bool {
        let supplied = payload.get("recoveryReviewToken");
        if !core.recovery_review_required {
            // A delayed reviewed command cannot become ordinary work after another
            // client acknowledged recovery. Tokenless ordinary calls are unchanged.
            return supplied.is_none();
        }
        supplied
            .and_then(Value::as_str)
            .is_some_and(|token| token == self.recovery_review_token(core))
    }
}

fn lane_mut(core: &mut SessionCore, lane: Lane) -> &mut std::collections::VecDeque<QueuedItem> {
    match lane {
        Lane::Steering => &mut core.steering,
        Lane::FollowUp => &mut core.follow_up,
    }
}

/// Apply one edit under the queue lock. Revert just that edit if persistence
/// fails, without cloning the lane or losing any pending response senders.
fn mutate_lane(
    core: &mut SessionCore,
    lane: Lane,
    index: usize,
    expected: &str,
    mutation: &Value,
    mutation_type: &str,
    commit_review: impl FnOnce(&SessionCore) -> anyhow::Result<()>,
) -> anyhow::Result<&'static str> {
    let rows = lane_mut(core, lane);
    let Some(item) = rows.get_mut(index) else {
        return Ok("rejected");
    };
    if item.preview.as_deref().unwrap_or(item.message.as_str()) != expected {
        return Ok("rejected");
    }
    match mutation_type {
        "delete" => {
            let item = rows.remove(index).expect("matched queue row");
            if let Err(error) = commit_review(core) {
                lane_mut(core, lane).insert(index, item);
                return Err(error);
            }
            if let Some(done) = item.done {
                done.withdraw(crate::worker::QUEUED_PROMPT_DELETED);
            }
        }
        "move" => {
            let direction = mutation
                .get("direction")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let target = index as i64 + direction;
            if target < 0 || target as usize >= rows.len() || direction == 0 {
                return Ok("rejected");
            }
            rows.swap(index, target as usize);
            if let Err(error) = commit_review(core) {
                lane_mut(core, lane).swap(index, target as usize);
                return Err(error);
            }
        }
        "replace" => {
            // Editing only the text must not leave an injected delivery behind.
            if item.custom_message.is_some() || item.agent_message.is_some() {
                return Ok("rejected");
            }
            let Some(text) = mutation.get("text").and_then(Value::as_str) else {
                return Ok("rejected");
            };
            // A user's edit loses the labeled preview and coalescing key. An
            // absent images field keeps existing attachments.
            let message = std::mem::replace(&mut item.message, text.to_string());
            let preview = item.preview.take();
            let queue_key = item.queue_key.take();
            let images = mutation
                .get("images")
                .map(|_| std::mem::replace(&mut item.images, parse_prompt_images(mutation)));
            // A replace onto the other lane is a priority-ordered arrival there.
            let moved = wire_lane(mutation.get("lane"))
                .filter(|target| *target != lane)
                .map(|target| {
                    let item = lane_mut(core, lane)
                        .remove(index)
                        .expect("matched queue row");
                    let destination = lane_mut(core, target);
                    let offset = crate::worker::priority_index(destination, item.priority);
                    destination.insert(offset, item);
                    (target, offset)
                });
            if let Err(error) = commit_review(core) {
                if let Some((target, offset)) = moved {
                    let item = lane_mut(core, target)
                        .remove(offset)
                        .expect("moved queue row");
                    lane_mut(core, lane).insert(index, item);
                }
                let item = &mut lane_mut(core, lane)[index];
                item.message = message;
                item.preview = preview;
                item.queue_key = queue_key;
                if let Some(images) = images {
                    item.images = images;
                }
                return Err(error);
            }
        }
        _ => return Ok("rejected"),
    }
    Ok("applied")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    async fn created_worker() -> Arc<Worker> {
        let dir = std::env::temp_dir().join(format!("pa-worker-qc-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::worker::WorkerConfig {
            socket_path: dir.join("worker.sock"),
            supervisor_socket_path: std::path::PathBuf::new(),
            token: "token".to_string(),
            worker_instance_id: String::new(),
            active_session_id: "queue-session".to_string(),
            agent_dir: dir.join("agent"),
            recovery_journal_path: dir.join("recovery.jsonl"),
            telemetry_disabled: None,
            script: Some(json!({ "responses": ["ack"] })),
        };
        let worker = Arc::new(Worker::new(config, None));
        let created = worker
            .dispatch(
                "create",
                &json!({ "noSession": true, "cwd": "/tmp", "name": "queued" }),
            )
            .await;
        assert!(created.success, "create failed: {created:?}");
        worker
    }

    fn lane_texts(worker: &Worker, lane: Lane) -> Vec<String> {
        let core = worker.core.lock().unwrap();
        match lane {
            Lane::Steering => &core.steering,
            Lane::FollowUp => &core.follow_up,
        }
        .iter()
        .map(|item| item.message.clone())
        .collect()
    }

    #[tokio::test]
    async fn a_labeled_preview_row_is_addressed_and_edited_by_its_preview() {
        let worker = created_worker().await;
        {
            let mut core = worker.core.lock().unwrap();
            core.steering.push_back(crate::worker::QueuedItem {
                priority: crate::worker::QueuePriority::Background,
                message: "[heartbeat: every 10m run#0]\n\nnudge the mission".to_string(),
                preview: Some(
                    "Heartbeat prompt: [heartbeat: every 10m run#0]\n\nnudge the mission"
                        .to_string(),
                ),
                custom_message: None,
                agent_message: None,
                queue_key: None,
                admission_id: None,
                images: Vec::new(),
                done: None,
                queue_visible: true,
                policy: crate::worker::TurnPolicy::Injected,
                forced_batch: false,
            });
        }
        let queue = worker.dispatch("get_queue", &json!({})).await;
        assert!(queue.success);
        let data = queue.data.expect("queue data");
        assert_eq!(
            data["steering"][0],
            "Heartbeat prompt: [heartbeat: every 10m run#0]\n\nnudge the mission"
        );
        // The preview text addresses the row; the edited text becomes
        // the message and the label drops.
        let mutate = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "Heartbeat prompt: [heartbeat: every 10m run#0]\n\nnudge the mission",
                    "mutation": { "type": "replace", "text": "edited while parked" },
                }),
            )
            .await;
        assert!(mutate.success, "mutate failed: {mutate:?}");
        assert_eq!(mutate.data.expect("mutate data")["status"], "applied");
        assert_eq!(lane_texts(&worker, Lane::Steering), ["edited while parked"]);
        let queue = worker.dispatch("get_queue", &json!({})).await;
        let data = queue.data.expect("queue data");
        assert_eq!(data["steering"][0], "edited while parked");
    }

    /// A parked heartbeat (injected custom row) answers `rejected` on
    /// replace so an edit can never report `applied` while the turn
    /// still delivers the old injected content; delete still applies.
    #[tokio::test]
    async fn an_injected_heartbeat_row_rejects_replace_but_deletes() {
        let worker = created_worker().await;
        {
            let mut core = worker.core.lock().unwrap();
            core.steering.push_back(crate::worker::QueuedItem {
                priority: crate::worker::QueuePriority::Background,
                message: "[heartbeat: every 10m run#0]\n\nnudge the mission".to_string(),
                preview: Some(
                    "Heartbeat prompt: [heartbeat: every 10m run#0]\n\nnudge the mission"
                        .to_string(),
                ),
                custom_message: Some(json!({
                    "role": "custom",
                    "customType": "heartbeat_prompt",
                    "content": "[heartbeat: every 10m run#0]\n\nnudge the mission",
                    "display": true,
                    "details": { "jobId": "hb-1" },
                })),
                agent_message: None,
                queue_key: Some("heartbeat:hb-1".to_string()),
                admission_id: None,
                images: Vec::new(),
                done: None,
                queue_visible: true,
                policy: crate::worker::TurnPolicy::Injected,
                forced_batch: false,
            });
        }
        let expected = "Heartbeat prompt: [heartbeat: every 10m run#0]\n\nnudge the mission";
        let replace = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "lane": "steering",
                    "index": 0,
                    "expectedText": expected,
                    "mutation": { "type": "replace", "text": "edited while parked" },
                }),
            )
            .await;
        assert!(replace.success, "mutate failed: {replace:?}");
        assert_eq!(replace.data.expect("replace data")["status"], "rejected");
        // The row is untouched: the parked heartbeat keeps its injected
        // delivery and its labeled preview.
        {
            let core = worker.core.lock().unwrap();
            let item = core.steering.front().expect("the parked row");
            assert!(item.custom_message.is_some());
            assert!(item.preview.is_some());
        }
        let delete = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "lane": "steering",
                    "index": 0,
                    "expectedText": expected,
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert!(delete.success, "delete failed: {delete:?}");
        assert_eq!(delete.data.expect("delete data")["status"], "applied");
        assert_eq!(lane_texts(&worker, Lane::Steering), Vec::<String>::new());
    }

    #[tokio::test]
    async fn mutate_delete_moves_and_replaces_match_ts_status_wire() {
        let worker = created_worker().await;
        worker
            .dispatch(
                "steer",
                &json!({ "activeSessionId": "queue-session", "message": "one" }),
            )
            .await;
        worker
            .dispatch(
                "steer",
                &json!({ "activeSessionId": "queue-session", "message": "two" }),
            )
            .await;

        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "not the preview",
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert!(response.success);
        assert_eq!(response.data, Some(json!({ "status": "rejected" })));

        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "one",
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "applied" })));
        assert_eq!(lane_texts(&worker, Lane::Steering), vec!["two"]);

        worker
            .dispatch(
                "steer",
                &json!({ "activeSessionId": "queue-session", "message": "three" }),
            )
            .await;
        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "two",
                    "mutation": { "type": "move", "direction": 1 },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "applied" })));
        assert_eq!(lane_texts(&worker, Lane::Steering), vec!["three", "two"]);
        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 1,
                    "expectedText": "two",
                    "mutation": { "type": "move", "direction": 1 },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "rejected" })));

        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "three",
                    "mutation": { "type": "replace", "text": "edited", "lane": "followUp" },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "applied" })));
        assert_eq!(lane_texts(&worker, Lane::Steering), vec!["two"]);
        assert_eq!(lane_texts(&worker, Lane::FollowUp), vec!["edited"]);

        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 9,
                    "expectedText": "two",
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "rejected" })));

        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "bogus",
                    "index": 0,
                    "expectedText": "two",
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert!(!response.success);
        assert_eq!(response.command, "mutate_queued_message");
    }

    #[tokio::test]
    async fn resume_queue_matches_the_ts_wire_shapes() {
        let worker = created_worker().await;
        let response = worker.dispatch("resume_queue", &json!({})).await;
        assert!(!response.success);
        assert_eq!(response.error.as_deref(), Some("No queued work to resume"));
        assert_eq!(response.command, "resume_queue");

        worker
            .dispatch(
                "follow_up",
                &json!({ "activeSessionId": "queue-session", "message": "queued work" }),
            )
            .await;
        let response = worker.dispatch("resume_queue", &json!({})).await;
        assert!(response.success, "resume failed: {response:?}");
        assert_eq!(response.command, "resume_queue");
        assert!(response.data.is_none());
    }

    #[tokio::test]
    async fn delete_rejects_the_waiting_caller() {
        let worker = created_worker().await;
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        {
            let mut core = worker.core.lock().unwrap();
            core.steering.push_back(crate::worker::QueuedItem {
                priority: crate::worker::QueuePriority::Human,
                message: "waiting prompt".to_string(),
                preview: None,
                custom_message: None,
                agent_message: None,
                queue_key: None,
                admission_id: None,
                images: Vec::new(),
                done: Some(crate::worker::TurnWaiter::Settled(done_tx)),
                queue_visible: true,
                policy: crate::worker::TurnPolicy::Queued,
                forced_batch: false,
            });
        }
        let response = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": "waiting prompt",
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert_eq!(response.data, Some(json!({ "status": "applied" })));
        let settled = done_rx.await.expect("deleted waiter settles");
        assert_eq!(
            settled,
            crate::worker::TurnSettle::Withdrawn(
                "Queued prompt was deleted before delivery.".to_string()
            )
        );
    }

    /// A `replace` on an accepted agent-message delivery is rejected: its content must stay
    /// byte-identical to the prompt the turn runs on. Move and delete stay applicable.
    #[tokio::test]
    async fn replace_rejects_a_queued_agent_message_delivery() {
        let worker = created_worker().await;
        let delivered = worker
            .dispatch(
                "worker_deliver_message",
                &json!({
                    "targetActiveSessionId": "queue-session",
                    "message": "the research is done",
                    "sender": {
                        "activeSessionId": "source-session",
                        "sessionName": "research-lane",
                        "runtimeKind": "subagent",
                    },
                }),
            )
            .await;
        assert!(delivered.success, "deliver failed: {delivered:?}");
        // The queue strip addresses the delivery by its labeled preview,
        // not the rendered prompt.
        let expected = "Agent message received: the research is done";
        // A second queued prompt gives the delivery a move neighbor.
        worker
            .core
            .lock()
            .unwrap()
            .steering
            .push_back(crate::worker::QueuedItem {
                priority: crate::worker::QueuePriority::Human,
                preview: None,
                message: "plain prompt".to_string(),
                custom_message: None,
                agent_message: None,
                queue_key: None,
                admission_id: None,
                images: Vec::new(),
                done: None,
                queue_visible: true,
                policy: crate::worker::TurnPolicy::Queued,
                forced_batch: false,
            });

        let replaced = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": expected,
                    "mutation": { "type": "replace", "text": "edited" },
                }),
            )
            .await;
        assert_eq!(replaced.data, Some(json!({ "status": "rejected" })));

        let moved = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 0,
                    "expectedText": expected,
                    "mutation": { "type": "move", "direction": 1 },
                }),
            )
            .await;
        assert_eq!(moved.data, Some(json!({ "status": "applied" })));

        let deleted = worker
            .dispatch(
                "mutate_queued_message",
                &json!({
                    "activeSessionId": "queue-session",
                    "lane": "steering",
                    "index": 1,
                    "expectedText": expected,
                    "mutation": { "type": "delete" },
                }),
            )
            .await;
        assert_eq!(deleted.data, Some(json!({ "status": "applied" })));
        let remaining = worker
            .core
            .lock()
            .unwrap()
            .steering
            .front()
            .map(|item| item.message.clone());
        assert_eq!(remaining.as_deref(), Some("plain prompt"));
    }

    /// A cross-lane replace is an arrival in the target lane: the edited user
    /// item lands after earlier user items and before parked agent messages.
    #[tokio::test]
    async fn cross_lane_replace_lands_before_parked_agent_messages() {
        for (source, target, source_command, target_command, delivery_mode) in [
            ("followUp", "steering", "follow_up", "steer", "steer"),
            ("steering", "followUp", "steer", "follow_up", "follow_up"),
        ] {
            let worker = created_worker().await;
            worker.core.lock().unwrap().busy = true;
            for (command, payload) in [
                (target_command, json!({ "message": "earlier" })),
                (
                    "worker_deliver_message",
                    json!({
                        "targetActiveSessionId": "queue-session",
                        "message": "the research is done",
                        "sender": { "activeSessionId": "source-session" },
                        "deliveryMode": delivery_mode,
                    }),
                ),
                (source_command, json!({ "message": "draft" })),
            ] {
                let admitted = worker.dispatch(command, &payload).await;
                assert!(admitted.success, "{command}: {admitted:?}");
            }
            let replaced = worker
                .dispatch(
                    "mutate_queued_message",
                    &json!({
                        "lane": source,
                        "index": 0,
                        "expectedText": "draft",
                        "mutation": { "type": "replace", "text": "edited", "lane": target },
                    }),
                )
                .await;
            assert_eq!(replaced.data, Some(json!({ "status": "applied" })));
            let queue = worker.dispatch("get_queue", &json!({})).await;
            let data = queue.data.expect("queue data");
            assert_eq!(data[source], json!([]), "{source} -> {target}");
            assert_eq!(
                data[target],
                json!([
                    "earlier",
                    "edited",
                    "Agent message received: the research is done"
                ]),
                "{source} -> {target}"
            );
        }
    }
}
