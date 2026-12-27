//! Per-session pending user questions for native `rlm.ask` (`ask_request`):
//! registers questions, broadcasts `user_question_requested` /
//! `user_question_resolved` events, serves `user_question_list` /
//! `user_question_respond` / `user_question_dismiss`, and cancels waiting
//! questions cleanly on abort or shutdown.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pa_types::user_question::{
    PendingUserQuestion, UserQuestion, UserQuestionAnswerValue, UserQuestionRequest,
    UserQuestionResolution,
};
use serde_json::{json, Map, Value};
use tokio::sync::oneshot;

use crate::protocol::{response_failure, response_success, DaemonOutbound, DaemonResponse};
use crate::worker::{
    admit_inbox_notice, admit_kernel_notice, EventPump, Lane, OutboundFrame, Worker,
};

/// Upper bound on concurrently pending `rlm.ask` questions per session.
pub const MAX_PENDING_USER_QUESTIONS_PER_SESSION: usize = 32;

struct PendingEntry {
    question: PendingUserQuestion,
    reply: oneshot::Sender<anyhow::Result<UserQuestionResolution>>,
}

/// Outcome of resolving a pending question via `respond` or `dismiss`.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedUserQuestion {
    pub(crate) question: PendingUserQuestion,
    pub(crate) resolution: UserQuestionResolution,
    /// True when the kernel's `ask_request` waiter was already dropped/detached
    /// before the user responded.
    pub(crate) waiter_dropped: bool,
}

/// Cleans up a pending question if its `ask_request` future is dropped before
/// settling, so connected clients never retain an orphaned question card.
struct PendingDropGuard {
    pending: Arc<Mutex<Vec<PendingEntry>>>,
    events: Arc<EventPump>,
    active_session_id: String,
    question_id: String,
    armed: bool,
}

impl PendingDropGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingDropGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let removed = {
            let mut entries = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            entries
                .iter()
                .position(|entry| entry.question.question_id == self.question_id)
                .map(|idx| entries.remove(idx))
        };
        if removed.is_some() {
            let resolution = dismissed_resolution("cancelled");
            emit_resolved_frame(
                &self.events,
                &self.active_session_id,
                &self.question_id,
                &resolution,
            );
        }
    }
}

/// Worker-owned registry of pending `rlm.ask` user questions for one session.
pub(crate) struct UserQuestionManager {
    active_session_id: String,
    events: Arc<EventPump>,
    pending: Arc<Mutex<Vec<PendingEntry>>>,
    closing: AtomicBool,
}

impl UserQuestionManager {
    pub(crate) fn new(active_session_id: String, events: Arc<EventPump>) -> Self {
        Self {
            active_session_id,
            events,
            pending: Arc::new(Mutex::new(Vec::new())),
            closing: AtomicBool::new(false),
        }
    }

    /// Register one pending user question, broadcast `user_question_requested`,
    /// and await its resolution (answer, dismiss, timeout, or cancellation).
    pub(crate) fn ask(
        &self,
        request: UserQuestionRequest,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<UserQuestionResolution>> + Send>> {
        let active_session_id = self.active_session_id.clone();
        let events = Arc::clone(&self.events);
        let pending = Arc::clone(&self.pending);
        let timeout_ms = request.timeout_ms;

        let question_id = format!("uq_{}", uuid::Uuid::new_v4().simple());
        let question = PendingUserQuestion {
            question_id: question_id.clone(),
            active_session_id: active_session_id.clone(),
            title: request.title,
            questions: request.questions,
            created_at_ms: pa_core::autonomous::now_millis(),
            timeout_ms,
        };
        let (tx, rx) = oneshot::channel();

        {
            let mut entries = pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.closing.load(Ordering::SeqCst) {
                return Box::pin(async {
                    Err(anyhow::anyhow!(
                        "User question cancelled: session is closing"
                    ))
                });
            }
            if entries.len() >= MAX_PENDING_USER_QUESTIONS_PER_SESSION {
                return Box::pin(async {
                    Err(anyhow::anyhow!(
                        "Too many pending user questions for this session (max {MAX_PENDING_USER_QUESTIONS_PER_SESSION})"
                    ))
                });
            }
            entries.push(PendingEntry {
                question: question.clone(),
                reply: tx,
            });
            emit_requested_frame(&events, &active_session_id, &question);
        }

        let mut guard = PendingDropGuard {
            pending: Arc::clone(&pending),
            events: Arc::clone(&events),
            active_session_id: active_session_id.clone(),
            question_id: question_id.clone(),
            armed: true,
        };

        Box::pin(async move {
            let mut rx = rx;

            let outcome = if let Some(ms) = timeout_ms {
                tokio::select! {
                    received = &mut rx => {
                        guard.disarm();
                        received
                    }
                    () = tokio::time::sleep(Duration::from_millis(ms)) => {
                        let removed = {
                            let mut entries = pending
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            entries
                                .iter()
                                .position(|entry| entry.question.question_id == question_id)
                                .map(|idx| entries.remove(idx))
                        };
                        guard.disarm();
                        if removed.is_some() {
                            let resolution = dismissed_resolution("timeout");
                            emit_resolved_frame(
                                &events,
                                &active_session_id,
                                &question_id,
                                &resolution,
                            );
                            return Ok(resolution);
                        }
                        // A concurrent respond/dismiss/cancel already removed the entry;
                        // await the real outcome it is sending.
                        rx.await
                    }
                }
            } else {
                let received = rx.await;
                guard.disarm();
                received
            };

            match outcome {
                Ok(result) => result,
                Err(_) => Err(anyhow::anyhow!("User question cancelled: channel closed")),
            }
        })
    }

    /// Return all pending questions in creation order.
    pub(crate) fn list(&self) -> Vec<PendingUserQuestion> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|entry| entry.question.clone())
            .collect()
    }

    /// Submit structured answers for a pending question.
    ///
    /// # Errors
    ///
    /// Returns an error if `question_id` is empty or unknown, or if answers/custom
    /// violate the pending question's schema (`multiSelect` / `allowOther`).
    pub(crate) fn respond(
        &self,
        question_id: &str,
        answers: BTreeMap<String, UserQuestionAnswerValue>,
        custom: BTreeMap<String, String>,
    ) -> Result<ResolvedUserQuestion, String> {
        let question_id = question_id.trim();
        if question_id.is_empty() {
            return Err("questionId is required".to_string());
        }
        let resolution = UserQuestionResolution {
            answers,
            custom,
            dismissed: false,
            reason: None,
        };
        let entry = {
            let mut entries = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(pos) = entries
                .iter()
                .position(|entry| entry.question.question_id == question_id)
            else {
                return Err(format!("Pending user question not found: {question_id}"));
            };
            validate_response_against_questions(
                &entries[pos].question.questions,
                &resolution.answers,
                &resolution.custom,
            )?;
            entries.remove(pos)
        };
        emit_resolved_frame(
            &self.events,
            &self.active_session_id,
            &entry.question.question_id,
            &resolution,
        );
        let waiter_dropped = entry.reply.send(Ok(resolution.clone())).is_err();
        Ok(ResolvedUserQuestion {
            question: entry.question,
            resolution,
            waiter_dropped,
        })
    }

    /// Dismiss a pending question without answering.
    ///
    /// # Errors
    ///
    /// Returns an error if `question_id` is empty or unknown.
    pub(crate) fn dismiss(
        &self,
        question_id: &str,
        reason: Option<&str>,
    ) -> Result<ResolvedUserQuestion, String> {
        let question_id = question_id.trim();
        if question_id.is_empty() {
            return Err("questionId is required".to_string());
        }
        let reason_text = reason
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .unwrap_or("dismissed");
        let resolution = dismissed_resolution(reason_text);
        let entry = {
            let mut entries = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(pos) = entries
                .iter()
                .position(|entry| entry.question.question_id == question_id)
            else {
                return Err(format!("Pending user question not found: {question_id}"));
            };
            entries.remove(pos)
        };
        emit_resolved_frame(
            &self.events,
            &self.active_session_id,
            &entry.question.question_id,
            &resolution,
        );
        let waiter_dropped = entry.reply.send(Ok(resolution.clone())).is_err();
        Ok(ResolvedUserQuestion {
            question: entry.question,
            resolution,
            waiter_dropped,
        })
    }

    /// Cancel every pending question (e.g. on session abort), keeping the
    /// manager open for future turns.
    pub(crate) fn cancel_all(&self, reason: &str) -> usize {
        self.drain_with_error(reason, false)
    }

    /// Mark the manager closing and cancel every pending question (e.g. on
    /// session kill or worker shutdown).
    pub(crate) fn close(&self, reason: &str) -> usize {
        self.drain_with_error(reason, true)
    }

    fn drain_with_error(&self, reason: &str, mark_closing: bool) -> usize {
        let drained: Vec<PendingEntry> = {
            let mut entries = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if mark_closing {
                self.closing.store(true, Ordering::SeqCst);
            }
            std::mem::take(&mut *entries)
        };
        let count = drained.len();
        let resolution = dismissed_resolution(reason);
        for entry in drained {
            emit_resolved_frame(
                &self.events,
                &self.active_session_id,
                &entry.question.question_id,
                &resolution,
            );
            let _ = entry
                .reply
                .send(Err(anyhow::anyhow!("User question cancelled: {reason}")));
        }
        count
    }
}

fn validate_response_against_questions(
    questions: &[UserQuestion],
    answers: &BTreeMap<String, UserQuestionAnswerValue>,
    custom: &BTreeMap<String, String>,
) -> Result<(), String> {
    let by_id: HashMap<&str, &UserQuestion> = questions
        .iter()
        .map(|question| (question.id.as_str(), question))
        .collect();
    for (qid, value) in answers {
        let Some(question) = by_id.get(qid.as_str()) else {
            return Err(format!("Unknown question id in answers: {qid}"));
        };
        if matches!(value, UserQuestionAnswerValue::Multiple(_)) && !question.multi_select {
            return Err(format!(
                "Question \"{qid}\" does not allow multiple selections"
            ));
        }
    }
    for (qid, text) in custom {
        let Some(question) = by_id.get(qid.as_str()) else {
            return Err(format!("Unknown question id in custom answers: {qid}"));
        };
        if !text.trim().is_empty() && !question.allow_other {
            return Err(format!(
                "Question \"{qid}\" does not allow custom text responses"
            ));
        }
    }
    Ok(())
}

fn dismissed_resolution(reason: &str) -> UserQuestionResolution {
    UserQuestionResolution {
        answers: BTreeMap::new(),
        custom: BTreeMap::new(),
        dismissed: true,
        reason: Some(reason.to_string()),
    }
}

fn emit_requested_frame(
    events: &Arc<EventPump>,
    active_session_id: &str,
    question: &PendingUserQuestion,
) {
    let outbound = DaemonOutbound::UserQuestionRequested {
        active_session_id: active_session_id.to_string(),
        question: question.clone(),
        rest: Map::default(),
    };
    let payload = serde_json::to_vec(&outbound).unwrap_or_default();
    events.send(OutboundFrame::user_question_requested(payload));
}

fn emit_resolved_frame(
    events: &Arc<EventPump>,
    active_session_id: &str,
    question_id: &str,
    resolution: &UserQuestionResolution,
) {
    let outbound = DaemonOutbound::UserQuestionResolved {
        active_session_id: active_session_id.to_string(),
        question_id: question_id.to_string(),
        resolution: resolution.clone(),
        rest: Map::default(),
    };
    let payload = serde_json::to_vec(&outbound).unwrap_or_default();
    events.send(OutboundFrame::user_question_resolved(payload));
}

impl Worker {
    pub(crate) fn handle_user_question_list(&self) -> DaemonResponse {
        if let Err(response) = self.require_created("user_question_list") {
            return response;
        }
        response_success(
            None,
            "user_question_list",
            Some(json!({ "questions": self.user_questions.list() })),
        )
    }

    pub(crate) fn handle_user_question_respond(&self, payload: &Value) -> DaemonResponse {
        const NAME: &str = "user_question_respond";
        if let Err(response) = self.require_created(NAME) {
            return response;
        }
        let question_id = payload
            .get("questionId")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let answers: BTreeMap<String, UserQuestionAnswerValue> = match payload.get("answers") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(value) => match serde_json::from_value(value.clone()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return response_failure(
                        None,
                        NAME,
                        &format!("Invalid answers payload: {error}"),
                        None,
                    );
                }
            },
        };
        let custom: BTreeMap<String, String> = match payload.get("custom") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(value) => match serde_json::from_value(value.clone()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return response_failure(
                        None,
                        NAME,
                        &format!("Invalid custom payload: {error}"),
                        None,
                    );
                }
            },
        };
        match self.user_questions.respond(question_id, answers, custom) {
            Ok(resolved) => {
                self.maybe_enqueue_user_question_wake(&resolved);
                response_success(
                    None,
                    NAME,
                    Some(json!({
                        "questionId": resolved.question.question_id,
                        "resolution": resolved.resolution,
                    })),
                )
            }
            Err(error) => response_failure(None, NAME, &error, None),
        }
    }

    pub(crate) fn handle_user_question_dismiss(&self, payload: &Value) -> DaemonResponse {
        const NAME: &str = "user_question_dismiss";
        if let Err(response) = self.require_created(NAME) {
            return response;
        }
        let question_id = payload
            .get("questionId")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let reason = payload.get("reason").and_then(Value::as_str);
        match self.user_questions.dismiss(question_id, reason) {
            Ok(resolved) => {
                self.maybe_enqueue_user_question_wake(&resolved);
                response_success(
                    None,
                    NAME,
                    Some(json!({
                        "questionId": resolved.question.question_id,
                        "resolution": resolved.resolution,
                    })),
                )
            }
            Err(error) => response_failure(None, NAME, &error, None),
        }
    }

    /// Enqueue an inbox wake (or direct steering notice when inbox is disabled
    /// or unavailable) whenever a question resolves while the session is idle
    /// or its waiting `ask_request` call had already detached.
    fn maybe_enqueue_user_question_wake(&self, resolved: &ResolvedUserQuestion) {
        let (is_busy, supervisor_lost) = {
            let core = self.core.lock().unwrap();
            (core.busy, core.supervisor_lost)
        };
        if is_busy && !resolved.waiter_dropped {
            return;
        }
        let notice = pa_core::session_engine::bash_notices::KernelNotice::user_question_response(
            &resolved.question.question_id,
            &resolved.question.title,
            &resolved.resolution,
        );
        if let Some(engine) = self.agent_engine.as_ref() {
            if engine.session_is_closed() {
                return;
            }
            if supervisor_lost {
                if let (Some(inbox), Some(fields)) = (
                    engine.inbox(),
                    pa_core::session_engine::inbox::inbox_notice_fields(&notice),
                ) {
                    let now = pa_core::autonomous::now_millis();
                    let _ = engine.push_to_live_inbox_unbounded(&inbox, fields, now);
                }
                return;
            }
            let closed = || engine.session_is_closed();
            if crate::agent_inbox::inbox_enabled(&engine.cwd(), &self.config.agent_dir) {
                if let (Some(inbox), Some(fields)) = (
                    engine.inbox(),
                    pa_core::session_engine::inbox::inbox_notice_fields(&notice),
                ) {
                    let admitted = admit_inbox_notice(
                        &self.recovery,
                        &self.core,
                        &self.work_notify,
                        &inbox,
                        &self.inbox_arrivals,
                        fields,
                        Lane::Steering,
                        closed,
                        Some(engine.as_ref()),
                    );
                    if admitted.is_ok() {
                        return;
                    }
                }
            }
            admit_kernel_notice(
                &self.recovery,
                &self.core,
                &self.work_notify,
                notice,
                closed,
            );
            return;
        }
        admit_kernel_notice(
            &self.recovery,
            &self.core,
            &self.work_notify,
            notice,
            || false,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_types::user_question::UserQuestionOption;

    fn sample_request(timeout_ms: Option<u64>) -> UserQuestionRequest {
        UserQuestionRequest {
            title: "Release confirmation".to_string(),
            questions: vec![
                UserQuestion {
                    id: "target".to_string(),
                    prompt: "Where should we deploy?".to_string(),
                    options: vec![
                        UserQuestionOption {
                            id: "staging".to_string(),
                            label: "Staging".to_string(),
                            description: None,
                        },
                        UserQuestionOption {
                            id: "prod".to_string(),
                            label: "Production".to_string(),
                            description: Some("Live traffic".to_string()),
                        },
                    ],
                    multi_select: false,
                    allow_other: false,
                    placeholder: None,
                },
                UserQuestion {
                    id: "checks".to_string(),
                    prompt: "Which checks should run?".to_string(),
                    options: vec![
                        UserQuestionOption {
                            id: "smoke".to_string(),
                            label: "Smoke".to_string(),
                            description: None,
                        },
                        UserQuestionOption {
                            id: "canary".to_string(),
                            label: "Canary".to_string(),
                            description: None,
                        },
                    ],
                    multi_select: true,
                    allow_other: true,
                    placeholder: Some("Optional notes".to_string()),
                },
            ],
            timeout_ms,
        }
    }

    #[tokio::test]
    async fn ask_list_respond_and_broadcast_events() {
        let events = Arc::new(EventPump::new());
        let mut rx = events.subscribe();
        let manager = Arc::new(UserQuestionManager::new(
            "sess-1".to_string(),
            Arc::clone(&events),
        ));

        let ask_future = manager.ask(sample_request(None));
        let listed = manager.list();
        assert_eq!(listed.len(), 1);
        let qid = listed[0].question_id.clone();
        assert_eq!(listed[0].title, "Release confirmation");

        let requested_frame = rx.try_recv().expect("requested broadcast");
        assert_eq!(requested_frame.outbound_type, "user_question_requested");
        let requested_json: Value = serde_json::from_slice(&requested_frame.payload).unwrap();
        assert_eq!(requested_json["type"], "user_question_requested");
        assert_eq!(requested_json["activeSessionId"], "sess-1");
        assert_eq!(requested_json["question"]["questionId"], qid);

        // Validation errors keep the pending question intact for retry.
        let bad_multi = manager.respond(
            &qid,
            BTreeMap::from([(
                "target".to_string(),
                UserQuestionAnswerValue::Multiple(vec!["staging".to_string()]),
            )]),
            BTreeMap::new(),
        );
        assert!(bad_multi.is_err());
        let bad_custom = manager.respond(
            &qid,
            BTreeMap::new(),
            BTreeMap::from([("target".to_string(), "custom".to_string())]),
        );
        assert!(bad_custom.is_err());
        let bad_qid = manager.respond(
            &qid,
            BTreeMap::from([(
                "unknown".to_string(),
                UserQuestionAnswerValue::Single("x".to_string()),
            )]),
            BTreeMap::new(),
        );
        assert!(bad_qid.is_err());
        assert_eq!(manager.list().len(), 1);

        let resolved = manager
            .respond(
                &qid,
                BTreeMap::from([
                    (
                        "target".to_string(),
                        UserQuestionAnswerValue::Single("staging".to_string()),
                    ),
                    (
                        "checks".to_string(),
                        UserQuestionAnswerValue::Multiple(vec![
                            "smoke".to_string(),
                            "canary".to_string(),
                        ]),
                    ),
                ]),
                BTreeMap::from([("checks".to_string(), "extra check".to_string())]),
            )
            .expect("respond ok");
        assert!(!resolved.waiter_dropped);
        assert_eq!(manager.list(), []);

        let answer = ask_future.await.expect("ask resolves");
        assert_eq!(answer, resolved.resolution);
        assert!(!answer.dismissed);

        let resolved_frame = rx.try_recv().expect("resolved broadcast");
        assert_eq!(resolved_frame.outbound_type, "user_question_resolved");
        let resolved_json: Value = serde_json::from_slice(&resolved_frame.payload).unwrap();
        assert_eq!(resolved_json["type"], "user_question_resolved");
        assert_eq!(resolved_json["questionId"], qid);
        assert_eq!(resolved_json["resolution"]["dismissed"], false);
    }

    #[tokio::test]
    async fn dismiss_resolves_cleanly_and_clears_pending() {
        let events = Arc::new(EventPump::new());
        let manager = UserQuestionManager::new("sess-2".to_string(), events);

        let ask_future = manager.ask(sample_request(None));
        let qid = manager.list()[0].question_id.clone();

        let resolved = manager
            .dismiss(&qid, Some("user_closed"))
            .expect("dismiss ok");
        assert!(resolved.resolution.dismissed);
        assert_eq!(resolved.resolution.reason.as_deref(), Some("user_closed"));
        assert_eq!(manager.list(), []);

        let answer = ask_future.await.expect("ask resolves dismissed");
        assert_eq!(answer, resolved.resolution);
    }

    #[tokio::test]
    async fn cancel_all_and_close_reject_waiters_explicitly() {
        let events = Arc::new(EventPump::new());
        let manager = UserQuestionManager::new("sess-3".to_string(), events);

        let ask_future = manager.ask(sample_request(None));
        assert_eq!(manager.list().len(), 1);
        assert_eq!(manager.cancel_all("aborted"), 1);
        assert_eq!(manager.list(), []);

        let err = ask_future
            .await
            .expect_err("abort must error waiting ask_request");
        assert!(err.to_string().contains("aborted"), "{err}");

        // After cancel_all (abort), new questions are still accepted.
        let second_future = manager.ask(sample_request(None));
        assert_eq!(manager.list().len(), 1);
        // After close (shutdown), pending questions fail and new ones are refused.
        assert_eq!(manager.close("shutdown"), 1);
        let err = second_future
            .await
            .expect_err("shutdown must error waiting ask_request");
        assert!(err.to_string().contains("shutdown"), "{err}");

        let rejected = manager.ask(sample_request(None)).await;
        assert!(rejected.is_err());
    }

    #[tokio::test]
    async fn timeout_dismisses_cleanly_and_clears_pending() {
        let events = Arc::new(EventPump::new());
        let mut rx = events.subscribe();
        let manager = UserQuestionManager::new("sess-4".to_string(), events);

        let resolution = manager
            .ask(sample_request(Some(25)))
            .await
            .expect("timeout settles cleanly");
        assert!(resolution.dismissed);
        assert_eq!(resolution.reason.as_deref(), Some("timeout"));
        assert_eq!(manager.list(), []);

        let _requested = rx.try_recv().expect("requested event");
        let resolved = rx.try_recv().expect("timeout resolved event");
        assert_eq!(resolved.outbound_type, "user_question_resolved");
    }

    #[test]
    fn dropping_unpolled_ask_future_clears_pending_and_broadcasts_cancelled() {
        let events = Arc::new(EventPump::new());
        let mut rx = events.subscribe();
        let manager = UserQuestionManager::new("sess-drop".to_string(), events);

        let ask_future = manager.ask(sample_request(None));
        assert_eq!(manager.list().len(), 1);
        drop(ask_future);

        assert_eq!(manager.list(), []);
        let requested = rx.try_recv().expect("requested event");
        assert_eq!(requested.outbound_type, "user_question_requested");
        let resolved = rx.try_recv().expect("cancelled resolved event");
        assert_eq!(resolved.outbound_type, "user_question_resolved");
        let resolved_json: Value = serde_json::from_slice(&resolved.payload).unwrap();
        assert_eq!(resolved_json["resolution"]["dismissed"], true);
        assert_eq!(resolved_json["resolution"]["reason"], "cancelled");
    }

    #[tokio::test]
    async fn worker_rpc_wakes_idle_session_but_not_busy_foreground_session() {
        let dir = tempfile::TempDir::new().unwrap();
        let config = crate::worker::WorkerConfig {
            socket_path: dir.path().join("w.sock"),
            supervisor_socket_path: std::path::PathBuf::new(),
            token: "tok".to_string(),
            worker_instance_id: "w-1".to_string(),
            active_session_id: "sess-wake".to_string(),
            agent_dir: dir.path().join("agent"),
            recovery_journal_path: dir.path().join("recovery.jsonl"),
            script: Some(json!({ "responses": ["ack"] })),
            telemetry_disabled: None,
        };
        let worker = Worker::new(config, None);
        let created = worker
            .dispatch(
                "create",
                &json!({ "cwd": dir.path().to_string_lossy(), "noSession": true }),
            )
            .await;
        assert!(created.success, "{created:?}");

        // Case 1: busy session + live foreground waiter -> no inbox/steering wake queued.
        worker.core.lock().unwrap().busy = true;
        let fg_ask = worker.user_questions.ask(sample_request(None));
        let list_resp = worker.dispatch("user_question_list", &json!({})).await;
        assert!(list_resp.success);
        let qid = list_resp.data.unwrap()["questions"][0]["questionId"]
            .as_str()
            .unwrap()
            .to_string();
        let respond_resp = worker
            .dispatch(
                "user_question_respond",
                &json!({
                    "questionId": qid,
                    "answers": { "target": "staging" },
                    "custom": {}
                }),
            )
            .await;
        assert!(respond_resp.success, "{respond_resp:?}");
        let fg_res = fg_ask.await.expect("fg resolves");
        assert_eq!(
            fg_res.answers.get("target"),
            Some(&UserQuestionAnswerValue::Single("staging".to_string()))
        );
        assert!(
            worker.core.lock().unwrap().steering.is_empty(),
            "foreground busy answer must not enqueue a redundant wake"
        );

        // Case 2: idle session (e.g. backgrounded/detached ask) -> enqueues wake notice.
        worker.core.lock().unwrap().busy = false;
        let bg_ask = worker.user_questions.ask(sample_request(None));
        let qid2 = worker.user_questions.list()[0].question_id.clone();
        let dismiss_resp = worker
            .dispatch(
                "user_question_dismiss",
                &json!({ "questionId": qid2, "reason": "not now" }),
            )
            .await;
        assert!(dismiss_resp.success, "{dismiss_resp:?}");
        let bg_res = bg_ask.await.expect("bg resolves");
        assert!(bg_res.dismissed);
        // The idle worker's turn runner wakes on the queued steering notice;
        // verify either it queued or already delivered onto the session store.
        let woke = {
            let core = worker.core.lock().unwrap();
            !core.steering.is_empty() || core.busy || core.turn_end.is_some()
        };
        assert!(woke, "idle question resolution must wake the session");

        // Case 3: session abort cancels pending questions cleanly.
        let abort_ask = worker.user_questions.ask(sample_request(None));
        assert_eq!(worker.user_questions.list().len(), 1);
        let abort_resp = worker.dispatch("abort", &json!({})).await;
        assert!(abort_resp.success);
        assert_eq!(worker.user_questions.list(), []);
        assert!(
            abort_ask.await.is_err(),
            "abort must fail pending ask_request with cancellation error"
        );

        // Case 4: worker shutdown closes pending questions with explicit error.
        let shutdown_ask = worker.user_questions.ask(sample_request(None));
        assert_eq!(worker.user_questions.list().len(), 1);
        let shutdown_resp = worker.dispatch("shutdown", &json!({})).await;
        assert!(shutdown_resp.success, "{shutdown_resp:?}");
        assert_eq!(worker.user_questions.list(), []);
        let shutdown_err = shutdown_ask
            .await
            .expect_err("shutdown must fail pending ask_request");
        assert!(
            shutdown_err.to_string().contains("shutdown"),
            "{shutdown_err}"
        );
    }
}
