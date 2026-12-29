//! The session runtime: shared goal-driver + cron-store state with kernel
//! host-handler registration — the wiring layer binding the
//! goal/rlm-heartbeat host requests to a live session (the Rust
//! equivalent of the `AgentSession` host-request controllers).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::Mutex;

use crate::cron::store::AgentCronJobStore;
use crate::goals::GoalHostResponse;
use crate::kernel::shared::{host_handler, HostRequestHandlers};
use crate::session::manager::SessionManager;

use super::goal_driver::GoalDriver;
use super::host_requests::{
    handle_goal_host_request, handle_rlm_heartbeat_host_request, RlmHeartbeatMutationHook,
    SessionBinding,
};

/// The host-side purge of queued goal-context turns: the queue lanes live in the daemon
/// worker, so the completing kernel host request invokes this seam — dropping a
/// continuation queued while the goal was completing.
pub type QueuedGoalContextPurge = Arc<dyn Fn() + Send + Sync>;

/// Invoked after a kernel `plan_write` / `plan_clear` mutates the session plan;
/// the daemon worker installs the hook that persists the durable JSONL row and
/// broadcasts `plan_changed`.
pub type PlanMutationHook = Arc<dyn Fn(pa_types::plan::PersistedPlanState) + Send + Sync>;

/// Invoked after a kernel `verify_*` mutation updates the session verification ledger;
/// the daemon worker installs the hook that persists the durable JSONL row and
/// broadcasts `verification_changed`.
pub type VerificationMutationHook =
    Arc<dyn Fn(pa_types::verification::PersistedVerificationState) + Send + Sync>;

pub(super) fn notify_verification_mutation(
    slot: &std::sync::Mutex<Option<VerificationMutationHook>>,
    mutation: pa_types::verification::PersistedVerificationState,
) {
    // Hooks can re-enter the runtime; release the slot before invoking one.
    let hook = slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if let Some(hook) = hook {
        hook(mutation);
    }
}

/// Session-scoped runtime state the kernel bridge reaches.
pub struct SessionRuntime {
    goal_driver: Arc<Mutex<GoalDriver>>,
    plan_driver: Arc<Mutex<crate::plan::PlanDriver>>,
    verification_driver: Arc<Mutex<crate::verification::VerificationDriver>>,
    verification_activity: Arc<super::verification_flow::Activity>,
    has_verification_obligations: Arc<AtomicBool>,
    cron_store: Option<Arc<AgentCronJobStore>>,
    active_session_id: String,
    binding: SessionBinding,
    /// Invoked after a kernel `goal.complete` settles the goal; `None`
    /// when the embedding owns no queued goal contexts.
    goal_complete_purge: Option<QueuedGoalContextPurge>,
    /// Invoked after a kernel `rlm_heartbeat.*` mutation; `None` when
    /// the embedding owns no scheduler to re-arm.
    cron_mutation_hook: Option<RlmHeartbeatMutationHook>,
    /// Invoked after a kernel `plan_write` / `plan_clear` mutation.
    plan_mutation_hook: Option<PlanMutationHook>,
    /// Invoked after a kernel `verify_*` mutation (installable post-build by daemon workers).
    verification_mutation_hook: Arc<std::sync::Mutex<Option<VerificationMutationHook>>>,
    /// Optional fire-and-forget adoption telemetry client.
    telemetry_client: Option<pa_telemetry::TelemetryClient>,
    /// Durable session JSONL path when the `SessionManager` is in-memory (e.g. daemon worker).
    session_log_path: Option<std::path::PathBuf>,
}

impl SessionRuntime {
    pub(super) fn observer(
        &self,
        session: Arc<Mutex<SessionManager>>,
    ) -> super::verification_flow::Observer {
        super::verification_flow::Observer {
            session,
            driver: Arc::clone(&self.verification_driver),
            activity: Arc::clone(&self.verification_activity),
            flag: Arc::clone(&self.has_verification_obligations),
            hook: Arc::clone(&self.verification_mutation_hook),
            telemetry: self.telemetry_client.clone(),
        }
    }

    /// Build a runtime around the embedding's cron store, rehydrating any
    /// persisted goal. `None` is an embedding with no scheduler: kernel
    /// `rlm_heartbeat.*` requests stay unregistered (TS gates on the
    /// heartbeat controller).
    #[must_use]
    pub fn new(
        session: &SessionManager,
        cron_store: Option<Arc<AgentCronJobStore>>,
        active_session_id: String,
        binding: SessionBinding,
    ) -> Self {
        let is_coordinator = session.get_header().and_then(|h| h.rlm_depth).unwrap_or(0) == 0;
        let verification_driver =
            crate::verification::VerificationDriver::load_persisted(session, is_coordinator);
        let has_verification_obligations =
            Arc::new(AtomicBool::new(verification_driver.has_obligations()));
        Self {
            goal_driver: Arc::new(Mutex::new(GoalDriver::load_persisted(session))),
            plan_driver: Arc::new(Mutex::new(crate::plan::PlanDriver::load_persisted(
                session,
                is_coordinator,
            ))),
            verification_driver: Arc::new(Mutex::new(verification_driver)),
            verification_activity: Arc::default(),
            has_verification_obligations,
            cron_store,
            active_session_id,
            binding,
            goal_complete_purge: None,
            cron_mutation_hook: None,
            plan_mutation_hook: None,
            verification_mutation_hook: Arc::new(std::sync::Mutex::new(None)),
            telemetry_client: None,
            session_log_path: None,
        }
    }

    /// Record the durable session JSONL path for pathless managers (daemon workers),
    /// used by child read-only `plan.show()` to resolve the root session file.
    pub fn set_session_log_path(&mut self, path: Option<std::path::PathBuf>) {
        self.session_log_path = path;
    }

    /// Replace the plan driver with a caller-owned shared handle (used by the
    /// daemon worker so RPCs and kernel requests share one synchronized plan).
    pub fn set_plan_driver(&mut self, driver: Arc<Mutex<crate::plan::PlanDriver>>) {
        self.plan_driver = driver;
    }

    /// Set the plan mutation hook (persist durable row + broadcast `plan_changed`).
    pub fn set_plan_mutation_hook(&mut self, hook: PlanMutationHook) {
        self.plan_mutation_hook = Some(hook);
    }

    /// Install or replace the verification mutation hook (persist + broadcast `verification_changed`).
    pub fn set_verification_mutation_hook(&self, hook: VerificationMutationHook) {
        *self
            .verification_mutation_hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hook);
    }

    /// Attach the fire-and-forget adoption telemetry client.
    pub fn set_telemetry_client(&mut self, client: pa_telemetry::TelemetryClient) {
        self.telemetry_client = Some(client);
    }

    /// Set the post-completion purge seam (the daemon worker's queue purge).
    pub fn set_goal_complete_purge(&mut self, purge: QueuedGoalContextPurge) {
        self.goal_complete_purge = Some(purge);
    }

    /// Set the rlm heartbeat mutation hook (queued-fire withdrawal +
    /// scheduler re-arm).
    pub fn set_cron_mutation_hook(&mut self, hook: RlmHeartbeatMutationHook) {
        self.cron_mutation_hook = Some(hook);
    }

    #[must_use]
    pub fn goal_driver(&self) -> &Arc<Mutex<GoalDriver>> {
        &self.goal_driver
    }

    #[must_use]
    pub fn plan_driver(&self) -> &Arc<Mutex<crate::plan::PlanDriver>> {
        &self.plan_driver
    }

    #[must_use]
    pub fn verification_driver(&self) -> &Arc<Mutex<crate::verification::VerificationDriver>> {
        &self.verification_driver
    }

    /// Zero-overhead atomic flag indicating whether any verification obligations exist.
    #[must_use]
    pub fn has_verification_obligations_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.has_verification_obligations)
    }

    /// Shared verification mutation hook handle (used by file-activity invalidation).
    #[must_use]
    pub fn verification_mutation_hook_handle(
        &self,
    ) -> Arc<std::sync::Mutex<Option<VerificationMutationHook>>> {
        Arc::clone(&self.verification_mutation_hook)
    }

    /// The embedding's cron store; `None` when no scheduler is wired.
    #[must_use]
    pub fn cron_store(&self) -> Option<&Arc<AgentCronJobStore>> {
        self.cron_store.as_ref()
    }

    /// Register the `goal.*` and `rlm_heartbeat.*` handlers onto a handler
    /// map; the heartbeat handlers register only on a runtime that serves
    /// them (embeddings with cron wiring).
    pub fn register_host_handlers(
        &self,
        session: Arc<Mutex<SessionManager>>,
        handlers: &mut HostRequestHandlers,
    ) {
        let driver = self.goal_driver.clone();
        let goal_session = session;
        // TS `_completeGoalFromHost` clears the queued goal contexts: a continuation
        // queued behind the completing turn never runs post-completion.
        let goal_complete_purge = self.goal_complete_purge.clone();
        for request_type in ["goal.get", "goal.create", "goal.complete"] {
            let driver = driver.clone();
            let session = goal_session.clone();
            let purge = if request_type == "goal.complete" {
                goal_complete_purge.clone()
            } else {
                None
            };
            handlers.register(
                request_type,
                host_handler(move |payload| {
                    let driver = driver.clone();
                    let session = session.clone();
                    let purge = purge.clone();
                    Box::pin(async move {
                        let response = {
                            let mut driver = driver.lock().await;
                            let mut session = session.lock().await;
                            handle_goal_host_request(
                                request_type,
                                &payload.data,
                                &mut driver,
                                &mut session,
                            )?
                        };
                        if let Some(purge) = purge {
                            purge();
                        }
                        host_ok(&response)
                    })
                }),
            );
        }
        let session_log_path = self.session_log_path.clone().or_else(|| {
            (!self.binding.session_file.is_empty())
                .then(|| std::path::PathBuf::from(&self.binding.session_file))
        });
        let plan_driver = self.plan_driver.clone();
        let plan_session = goal_session.clone();
        let plan_mutation_hook = self.plan_mutation_hook.clone();
        let observer = self.observer(Arc::clone(&goal_session));
        observer.register(handlers);
        let plan_verify_driver = self.verification_driver.clone();
        let plan_has_verify = Arc::clone(&self.has_verification_obligations);
        for request_type in [
            "plan_get",
            "plan_write",
            "plan_clear",
            "plan.get",
            "plan.write",
            "plan.clear",
        ] {
            let driver = plan_driver.clone();
            let session = plan_session.clone();
            let hook = plan_mutation_hook.clone();
            let log_path = session_log_path.clone();
            let plan_observer = observer.clone();
            let verify_driver = plan_verify_driver.clone();
            let has_verify = Arc::clone(&plan_has_verify);
            handlers.register(
                request_type,
                host_handler(move |payload| {
                    let driver = driver.clone();
                    let session = session.clone();
                    let hook = hook.clone();
                    let log_path = log_path.clone();
                    let observer = plan_observer.clone();
                    let verify_driver = verify_driver.clone();
                    let has_verify = Arc::clone(&has_verify);
                    Box::pin(async move {
                        if matches!(request_type, "plan_get" | "plan.get") {
                            let is_coordinator = driver.lock().await.is_coordinator();
                            if !is_coordinator {
                                let root_file = {
                                    let session = session.lock().await;
                                    resolve_child_root_session_file(&session, log_path.as_deref())
                                };
                                if let Some(root_file) = root_file {
                                    let plan =
                                        crate::plan::read_persisted_plan_from_file(&root_file);
                                    return crate::plan::plan_tool_view(plan.as_ref());
                                }
                            }
                        }
                        let mut outcome = {
                            let mut driver = driver.lock().await;
                            let mut session = session.lock().await;
                            crate::plan::handle_plan_host_request(
                                request_type,
                                &payload.data,
                                &mut driver,
                                &mut session,
                            )?
                        };
                        if matches!(request_type, "plan_write" | "plan.write")
                            && has_verify.load(Ordering::Relaxed)
                        {
                            let op = payload.data.get("op").and_then(Value::as_str).unwrap_or("");
                            if matches!(op, "done" | "advance" | "write" | "set") {
                                observer.refresh().await?;
                                if let Some(warning) =
                                    verify_driver.lock().await.open_obligation_summary()
                                {
                                    if let Some(obj) = outcome.response.as_object_mut() {
                                        let entry = obj
                                            .entry("warnings")
                                            .or_insert_with(|| Value::Array(Vec::new()));
                                        if let Some(arr) = entry.as_array_mut() {
                                            arr.push(Value::String(warning));
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(mutation), Some(hook)) = (outcome.mutation, hook) {
                            hook(mutation);
                        }
                        Ok(outcome.response)
                    })
                }),
            );
        }
        let verify_driver = self.verification_driver.clone();
        let verify_session = goal_session;
        let verify_hook = Arc::clone(&self.verification_mutation_hook);
        let verify_flag = Arc::clone(&self.has_verification_obligations);
        let verify_telemetry = self.telemetry_client.clone();
        for request_type in [
            "verify_get",
            "verify_begin",
            "verify_complete",
            "verify_declare",
            "verify_record",
            "verify_invalidate",
            "verify_waive",
            "verify_challenge_begin",
            "verify_clear",
            "verify.get",
            "verify.declare",
            "verify.record",
            "verify.invalidate",
            "verify.waive",
            "verify.challenge_begin",
            "verify.clear",
        ] {
            let observer = observer.clone();
            let driver = verify_driver.clone();
            let session = verify_session.clone();
            let hook_slot = Arc::clone(&verify_hook);
            let flag = Arc::clone(&verify_flag);
            let log_path = session_log_path.clone();
            let telemetry = verify_telemetry.clone();
            handlers.register(
                request_type,
                host_handler(move |payload| {
                    let driver = driver.clone();
                    let session = session.clone();
                    let hook_slot = Arc::clone(&hook_slot);
                    let flag = Arc::clone(&flag);
                    let log_path = log_path.clone();
                    let telemetry = telemetry.clone();
                    let observer = observer.clone();
                    Box::pin(async move {
                        if matches!(request_type, "verify_get" | "verify.get") {
                            let is_coordinator = driver.lock().await.is_coordinator();
                            if !is_coordinator {
                                let root_file = {
                                    let session = session.lock().await;
                                    resolve_child_root_session_file(&session, log_path.as_deref())
                                };
                                if let Some(root_file) = root_file {
                                    let state = tokio::task::spawn_blocking(move || {
                                        crate::verification::read_checked_branch(&root_file)
                                    }).await??;
                                    return Ok(match state {
                                        Some(s) => serde_json::to_value(s)?,
                                        None => serde_json::json!({
                                            "schema": pa_types::verification::VERIFICATION_SCHEMA_VERSION,
                                            "obligations": [],
                                            "revision": 0,
                                            "updatedAt": 0,
                                            "challengeRuns": 0,
                                            "counts": pa_types::verification::VerificationCounts::default(),
                                        }),
                                    });
                                }
                            }
                        }
                        let clearing = matches!(request_type, "verify_clear" | "verify.clear");
                        let clear_call = if clearing {
                            observer.activity.start().as_ref()
                                .filter(|s| s.builtin)
                                .map(|s| s.call.clone())
                        } else {
                            None
                        };
                        // Clearing is allowed only for resolved checks. Recheck the
                        // watched bytes first, including edits made by subprocesses.
                        if clearing || matches!(request_type, "verify_get" | "verify.get") {
                            observer.refresh().await?;
                        } else {
                            observer.flush().await?;
                        }
                        let outcome = if request_type == "verify_begin" {
                            observer.activity.runs.begin(&payload.data, &driver, &session).await?
                        } else if request_type == "verify_complete" {
                            observer.activity.runs.complete(&payload.data, &driver, &session).await?
                        } else {
                            let mut driver = driver.lock().await;
                            let mut session = session.lock().await;
                            let old_binding = driver.binding;
                            let out = crate::verification::handle_verification_host_request(
                                request_type,
                                &payload.data,
                                &mut driver,
                                &mut session,
                            )?;
                            // A clear rotates the ledger inside a running tool. Advance only
                            // that foreground receipt, never a detached callback or run ticket.
                            if let Some(call) = clear_call {
                                if let Some(start) = observer.activity.start().as_mut().filter(|s| {
                                    s.builtin && s.call == call && s.branch == old_binding
                                }) {
                                    start.branch = driver.binding;
                                }
                            }
                            flag.store(driver.has_attention_items(), Ordering::Relaxed);
                            out
                        };
                        if let (Some(tel), Some(client)) = (outcome.telemetry, telemetry) {
                            tel.track(&client);
                        }
                        if let Some(mutation) = outcome.mutation {
                            notify_verification_mutation(&hook_slot, mutation);
                        }
                        Ok(outcome.response)
                    })
                }),
            );
        }
        // Scheduler-less embeddings expose goals but cannot create heartbeat jobs.
        let Some(store) = self.cron_store.clone() else {
            return;
        };
        let active_session_id = self.active_session_id.clone();
        let binding_session_id = self.binding.session_id.clone();
        let binding_session_file = self.binding.session_file.clone();
        let binding_cwd = self.binding.cwd.clone();
        let cron_mutation_hook = self.cron_mutation_hook.clone();
        for request_type in [
            "rlm_heartbeat.list",
            "rlm_heartbeat.create",
            "rlm_heartbeat.update",
            "rlm_heartbeat.delete",
        ] {
            let store = store.clone();
            let active_session_id = active_session_id.clone();
            let session_id = binding_session_id.clone();
            let session_file = binding_session_file.clone();
            let cwd = binding_cwd.clone();
            let mutation_hook = cron_mutation_hook.clone();
            handlers.register(
                request_type,
                host_handler(move |payload| {
                    let store = store.clone();
                    let active_session_id = active_session_id.clone();
                    let binding = SessionBinding {
                        session_id: session_id.clone(),
                        session_file: session_file.clone(),
                        cwd: cwd.clone(),
                    };
                    let mutation_hook = mutation_hook.clone();
                    Box::pin(async move {
                        let outcome = handle_rlm_heartbeat_host_request(
                            payload
                                .data
                                .get("type")
                                .and_then(Value::as_str)
                                .unwrap_or("rlm_heartbeat.list"),
                            &payload.data,
                            &store,
                            &active_session_id,
                            &binding,
                        )?;
                        // The embedding's post-mutation work: withdraw the
                        // queued fire and re-arm the cron scheduler.
                        if let Some(mutation) = outcome.mutation {
                            if let Some(hook) = &mutation_hook {
                                hook(mutation).await;
                            }
                        }
                        Ok(outcome.response)
                    })
                }),
            );
        }
    }
}

fn resolve_child_root_session_file(
    session: &SessionManager,
    fallback_log_path: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    let current_file = session.get_session_file().or(fallback_log_path)?;
    let root_file = super::swarm_board::resolve_root_session_file_with_header(
        current_file,
        session.get_header().cloned(),
    );
    (root_file != current_file).then_some(root_file)
}

fn host_ok(response: &GoalHostResponse) -> anyhow::Result<Value> {
    serde_json::to_value(response).map_err(anyhow::Error::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::shared::HostRequestPayload;

    fn persisted_session() -> SessionManager {
        let dir = tempfile::TempDir::new().unwrap();
        let session_dir = dir.path().join("session");
        std::fs::create_dir_all(&session_dir).unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        session.materialize_session_file(Some(session_dir));
        session
    }

    fn payload(data: Value) -> HostRequestPayload {
        HostRequestPayload { data }
    }

    /// The purge seam fires only for `goal.complete`, never on the way in.
    #[tokio::test]
    async fn goal_complete_purge_runs_only_after_goal_complete() {
        let session = Arc::new(Mutex::new(persisted_session()));
        let dir = tempfile::TempDir::new().unwrap();
        let mut runtime = SessionRuntime::new(
            &*session.lock().await,
            Some(Arc::new(AgentCronJobStore::new(
                dir.path().join("jobs.json"),
            ))),
            "live-1".to_string(),
            SessionBinding {
                session_id: "session-1".to_string(),
                session_file: "/w/s.jsonl".to_string(),
                cwd: "/w".to_string(),
            },
        );
        let purges = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sink = Arc::clone(&purges);
        runtime.set_goal_complete_purge(Arc::new(move || {
            sink.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }));
        let mut handlers = HostRequestHandlers::default();
        runtime.register_host_handlers(session, &mut handlers);

        let create = handlers.get("goal.create").unwrap().clone();
        create(payload(serde_json::json!({
            "type": "goal.create",
            "objective": "pin the purge ordering"
        })))
        .await
        .unwrap();
        let get = handlers.get("goal.get").unwrap().clone();
        get(payload(serde_json::json!({ "type": "goal.get" })))
            .await
            .unwrap();
        assert_eq!(purges.load(std::sync::atomic::Ordering::SeqCst), 0);

        let complete = handlers.get("goal.complete").unwrap().clone();
        complete(payload(serde_json::json!({ "type": "goal.complete" })))
            .await
            .unwrap();
        assert_eq!(purges.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn goal_handlers_round_trip_through_the_registry() {
        let session = Arc::new(Mutex::new(persisted_session()));
        let dir = tempfile::TempDir::new().unwrap();
        let runtime = SessionRuntime::new(
            &*session.lock().await,
            Some(Arc::new(AgentCronJobStore::new(
                dir.path().join("jobs.json"),
            ))),
            "live-1".to_string(),
            SessionBinding {
                session_id: "session-1".to_string(),
                session_file: "/w/s.jsonl".to_string(),
                cwd: "/w".to_string(),
            },
        );
        let mut handlers = HostRequestHandlers::default();
        runtime.register_host_handlers(session.clone(), &mut handlers);

        let create = handlers.get("goal.create").unwrap().clone();
        let response = create(payload(serde_json::json!({
            "type": "goal.create",
            "objective": "finish the port",
            "token_budget": 1000
        })))
        .await
        .unwrap();
        assert_eq!(response["goal"]["status"], "active");
        assert_eq!(response["goal"]["objective"], "finish the port");
        let persisted = session.lock().await;
        let goal_entries: Vec<&pa_types::session::FileEntry> = persisted
            .get_all_entries()
            .iter()
            .filter(|entry| {
                matches!(entry, pa_types::session::FileEntry::Custom { payload, .. }
                if payload.custom_type == crate::goals::GOAL_STATE_CUSTOM_TYPE)
            })
            .collect();
        assert_eq!(goal_entries.len(), 1);
        drop(persisted);

        let get = handlers.get("goal.get").unwrap().clone();
        let response = get(payload(serde_json::json!({ "type": "goal.get" })))
            .await
            .unwrap();
        assert_eq!(response["goal"]["objective"], "finish the port");
        assert_eq!(response["remaining_tokens"], 1000);

        let complete = handlers.get("goal.complete").unwrap().clone();
        let response = complete(payload(serde_json::json!({ "type": "goal.complete" })))
            .await
            .unwrap();
        assert_eq!(response["goal"]["status"], "complete");
        assert!(response["completion_budget_report"].is_string());
    }

    #[tokio::test]
    async fn heartbeat_handlers_round_trip_through_the_registry() {
        let session = Arc::new(Mutex::new(persisted_session()));
        let dir = tempfile::TempDir::new().unwrap();
        let runtime = SessionRuntime::new(
            &*session.lock().await,
            Some(Arc::new(AgentCronJobStore::new(
                dir.path().join("jobs.json"),
            ))),
            "live-1".to_string(),
            SessionBinding {
                session_id: "session-1".to_string(),
                session_file: "/w/s.jsonl".to_string(),
                cwd: "/w".to_string(),
            },
        );
        let mut handlers = HostRequestHandlers::default();
        runtime.register_host_handlers(session, &mut handlers);

        let create = handlers.get("rlm_heartbeat.create").unwrap().clone();
        let response = create(payload(serde_json::json!({
            "type": "rlm_heartbeat.create",
            "instruction": "watch the mission",
            "interval": "every 15m"
        })))
        .await
        .unwrap();
        assert_eq!(response["heartbeat"]["status"], "active");
        assert_eq!(response["heartbeat"]["instruction"], "watch the mission");
        let id = response["heartbeat"]["id"].as_str().unwrap().to_string();

        let update = handlers.get("rlm_heartbeat.update").unwrap().clone();
        let response = update(payload(serde_json::json!({
            "type": "rlm_heartbeat.update",
            "id": id,
            "status": "pause"
        })))
        .await
        .unwrap();
        assert_eq!(response["heartbeat"]["status"], "paused");
        let jobs = runtime
            .cron_store()
            .expect("the wired store")
            .try_list_rlm_heartbeats("live-1", true)
            .unwrap();
        assert_eq!(jobs.len(), 1);
    }

    /// Catalog reads announce nothing.
    #[tokio::test]
    async fn rlm_heartbeat_mutations_invoke_the_cron_mutation_hook() {
        let session = Arc::new(Mutex::new(persisted_session()));
        let dir = tempfile::TempDir::new().unwrap();
        let mut runtime = SessionRuntime::new(
            &*session.lock().await,
            Some(Arc::new(AgentCronJobStore::new(
                dir.path().join("jobs.json"),
            ))),
            "live-1".to_string(),
            SessionBinding {
                session_id: "session-1".to_string(),
                session_file: "/w/s.jsonl".to_string(),
                cwd: "/w".to_string(),
            },
        );
        let mutations: Arc<Mutex<Vec<super::super::host_requests::RlmHeartbeatMutation>>> =
            Arc::new(Mutex::new(Vec::new()));
        let sink = mutations.clone();
        runtime.set_cron_mutation_hook(Arc::new(move |mutation| {
            let sink = sink.clone();
            Box::pin(async move {
                sink.lock().await.push(mutation);
            })
        }));
        let mut handlers = HostRequestHandlers::default();
        runtime.register_host_handlers(session, &mut handlers);

        // Create announces the job (never withdrawing a queued fire).
        let create = handlers.get("rlm_heartbeat.create").unwrap().clone();
        let response = create(payload(serde_json::json!({
            "type": "rlm_heartbeat.create",
            "instruction": "watch the mission",
            "interval": "every 15m"
        })))
        .await
        .unwrap();
        let id = response["heartbeat"]["id"].as_str().unwrap().to_string();
        let seen = mutations.lock().await;
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].job.id, id);
        assert_eq!(seen[0].job.source.as_deref(), Some("rlm_heartbeat"));
        assert!(!seen[0].drop_queued);
        drop(seen);

        // A catalog read announces nothing.
        let list = handlers.get("rlm_heartbeat.list").unwrap().clone();
        let response = list(payload(serde_json::json!({ "type": "rlm_heartbeat.list" })))
            .await
            .unwrap();
        assert_eq!(response["heartbeats"].as_array().unwrap().len(), 1);
        assert_eq!(mutations.lock().await.len(), 1);

        // A pause withdraws the queued fire (TS `updateRlmHeartbeatForState`).
        let update = handlers.get("rlm_heartbeat.update").unwrap().clone();
        update(payload(serde_json::json!({
            "type": "rlm_heartbeat.update",
            "id": id,
            "status": "pause"
        })))
        .await
        .unwrap();
        let seen = mutations.lock().await;
        assert_eq!(seen.len(), 2);
        assert!(seen[1].drop_queued);
        drop(seen);

        // A delete always withdraws it.
        let delete = handlers.get("rlm_heartbeat.delete").unwrap().clone();
        delete(payload(serde_json::json!({
            "type": "rlm_heartbeat.delete",
            "id": id
        })))
        .await
        .unwrap();
        let seen = mutations.lock().await;
        assert_eq!(seen.len(), 3);
        assert!(seen[2].drop_queued);
    }

    #[tokio::test]
    async fn child_runtime_reads_root_plan_across_depths() {
        let dir = tempfile::TempDir::new().unwrap();
        let root_dir = dir.path().join("root");
        let child_dir = dir.path().join("child");
        let grandchild_dir = dir.path().join("grandchild");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(&child_dir).unwrap();
        std::fs::create_dir_all(&grandchild_dir).unwrap();

        // Depth-0 root writes a plan to disk.
        let mut root_session = SessionManager::in_memory(dir.path());
        root_session.materialize_session_file(Some(root_dir));
        let root_file = root_session.get_session_file().unwrap().to_path_buf();
        let mut root_plan = crate::plan::PlanDriver::new(true);
        root_plan
            .apply(
                &serde_json::json!({ "items": ["Run baseline", "Run ablation"] }),
                pa_types::plan::PlanUpdatedBy::Agent,
                Some(&mut root_session),
            )
            .unwrap();

        // Depth-1 child session file pointing to root via parentSession.
        let child_file = child_dir.join("child.jsonl");
        std::fs::write(
            &child_file,
            format!(
                "{}\n",
                serde_json::json!({
                    "type": "session",
                    "version": 3,
                    "id": "child-1",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "cwd": dir.path().display().to_string(),
                    "parentSession": root_file.display().to_string(),
                    "rlmDepth": 1,
                })
            ),
        )
        .unwrap();

        // Depth-2 grandchild session file pointing to child via parentSession.
        let grandchild_file = grandchild_dir.join("grandchild.jsonl");
        std::fs::write(
            &grandchild_file,
            format!(
                "{}\n",
                serde_json::json!({
                    "type": "session",
                    "version": 3,
                    "id": "grandchild-1",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "cwd": dir.path().display().to_string(),
                    "parentSession": child_file.display().to_string(),
                    "rlmDepth": 2,
                })
            ),
        )
        .unwrap();

        // Build depth-1 (persisted manager) and depth-2 (pathless manager with session_log_path) runtimes.
        let child_mgr = Arc::new(Mutex::new(SessionManager::open(
            dir.path(),
            &child_dir,
            &child_file,
        )));
        let child_runtime = SessionRuntime::new(
            &*child_mgr.lock().await,
            None,
            "child-live".to_string(),
            SessionBinding {
                session_id: "child-1".to_string(),
                session_file: child_file.display().to_string(),
                cwd: dir.path().display().to_string(),
            },
        );
        let mut child_handlers = HostRequestHandlers::default();
        child_runtime.register_host_handlers(child_mgr, &mut child_handlers);

        let gc_mgr = Arc::new(Mutex::new(SessionManager::in_memory(dir.path())));
        let mut gc_runtime = SessionRuntime::new(
            &*gc_mgr.lock().await,
            None,
            "gc-live".to_string(),
            SessionBinding {
                session_id: "grandchild-1".to_string(),
                session_file: String::new(),
                cwd: dir.path().display().to_string(),
            },
        );
        gc_runtime.plan_driver().lock().await.set_coordinator(false);
        gc_runtime.set_session_log_path(Some(grandchild_file.clone()));
        let mut gc_handlers = HostRequestHandlers::default();
        gc_runtime.register_host_handlers(gc_mgr, &mut gc_handlers);

        for handlers in [&child_handlers, &gc_handlers] {
            let plan_get = handlers.get("plan_get").unwrap().clone();
            let plan_res = plan_get(payload(serde_json::json!({}))).await.unwrap();
            assert_eq!(plan_res["items"][0]["content"], "Run baseline");

            let plan_write = handlers.get("plan_write").unwrap().clone();
            assert!(
                plan_write(payload(serde_json::json!({ "items": ["Hack"] })))
                    .await
                    .is_err()
            );
        }

        // Root clears plan -> children observe null.
        root_plan
            .clear(
                pa_types::plan::PlanUpdatedBy::Agent,
                Some(&mut root_session),
            )
            .unwrap();
        for handlers in [&child_handlers, &gc_handlers] {
            let plan_get = handlers.get("plan_get").unwrap().clone();
            assert_eq!(
                plan_get(payload(serde_json::json!({}))).await.unwrap(),
                Value::Null
            );
        }
    }

    #[tokio::test]
    async fn plan_done_surfaces_open_verification_warning_and_children_stay_read_only() {
        let session = Arc::new(Mutex::new(persisted_session()));
        let runtime = SessionRuntime::new(
            &*session.lock().await,
            None,
            "live-verify".to_string(),
            SessionBinding {
                session_id: "session-verify".to_string(),
                session_file: String::new(),
                cwd: "/w".to_string(),
            },
        );
        let mut handlers = HostRequestHandlers::default();
        runtime.register_host_handlers(Arc::clone(&session), &mut handlers);

        // Zero obligations -> plan_write carries no verification warning.
        let plan_write = handlers.get("plan_write").unwrap().clone();
        let p1 = plan_write(payload(serde_json::json!({
            "op": "write",
            "items": ["Fix bug", "Verify"]
        })))
        .await
        .unwrap();
        assert!(p1.get("warnings").is_none());

        // Declare a failing obligation -> plan_write(done) surfaces advisory warning.
        let verify_declare = handlers.get("verify_declare").unwrap().clone();
        verify_declare(payload(serde_json::json!({
            "id": "orig_repro",
            "statement": "ordered values union succeeds"
        })))
        .await
        .unwrap();
        let verify_record = handlers.get("verify_record").unwrap().clone();
        verify_record(payload(serde_json::json!({
            "id": "orig_repro",
            "passed": false,
            "observation": "ORDER BY error"
        })))
        .await
        .unwrap();

        let p2 = plan_write(payload(serde_json::json!({
            "op": "done",
            "steps": [1]
        })))
        .await
        .unwrap();
        let warnings = p2["warnings"].as_array().expect("advisory warning present");
        assert!(warnings.iter().any(|w| w
            .as_str()
            .is_some_and(|s| s.contains("1 failed [orig_repro]"))));

        // An unexecuted claim cannot make a failure disappear.
        assert!(verify_record(payload(serde_json::json!({
            "id":"orig_repro", "passed":true, "observation":"all queries pass"
        })))
        .await
        .is_err());
        let p3 = plan_write(payload(serde_json::json!({
            "op": "done",
            "steps": [2]
        })))
        .await
        .unwrap();
        assert!(p3["warnings"].as_array().is_some_and(|w| !w.is_empty()));

        // Child sessions cannot mutate obligations.
        runtime
            .verification_driver()
            .lock()
            .await
            .set_coordinator(false);
        assert!(verify_declare(payload(serde_json::json!({
            "id": "child_hack",
            "statement": "should fail"
        })))
        .await
        .is_err());
    }
}
