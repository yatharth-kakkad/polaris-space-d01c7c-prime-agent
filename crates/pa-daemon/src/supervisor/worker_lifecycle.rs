//! Worker lifecycle: the launch/probe/connect plumbing for new workers
//! and the stop, kill, retire, and tombstone passes for resident ones.

#[cfg(unix)]
use super::launch_budget::WORKER_CONNECT_BACKOFF_MS;
use super::launch_budget::{
    DEFAULT_WORKER_CONNECT_TIMEOUT_MS, WORKER_CONNECT_PROBE_MS, WORKER_CONNECT_TIMEOUT_ENV,
};
#[cfg(not(unix))]
use super::launch_budget::{WORKER_PROBE_BACKOFF_MAX_MS, WORKER_PROBE_BACKOFF_MIN_MS};
use super::routing::WORKER_REQUEST_TIMEOUT_MS;
use super::{
    anyhow, create_command_payload, json, persist_worker, socket, util, Arc, Context,
    DaemonCommand, DaemonWorkerDescriptor, DaemonWorkerLifecycle, DurableDaemonCreateCommand,
    Duration, EngineModelSelection, Map, Ordering, Path, ResidentWorker, Result, RouteAdmission,
    Supervisor, TempSync, TypedCreateRejection, Value, WorkerTransition, ROUTE_TIMEOUT_MS,
};
use crate::journal::WorkerRecoveryJournal;
use crate::lease::is_process_alive;
use crate::protocol::{response_failure, response_success, DaemonResponse};
use pa_types::platform::process::RecordedProcess;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex as StdMutex, OnceLock, Weak};

type LiveSubscriptionMap = HashMap<PathBuf, Vec<Weak<super::subscribers::ClientSubscriptions>>>;

fn live_client_subscriptions() -> &'static StdMutex<LiveSubscriptionMap> {
    static MAP: OnceLock<StdMutex<LiveSubscriptionMap>> = OnceLock::new();
    MAP.get_or_init(|| StdMutex::new(HashMap::new()))
}

fn canonical_or_absolute(base_cwd: &Path, raw_path: &str) -> Option<PathBuf> {
    let expanded = crate::paths::expand_tilde(raw_path).ok()?;
    let joined = if expanded.is_absolute() {
        expanded
    } else {
        base_cwd.join(expanded)
    };
    Some(
        std::fs::canonicalize(&joined)
            .or_else(|_| std::path::absolute(&joined))
            .unwrap_or(joined),
    )
}

/// Which admission path publishes a fresh worker's passive family.
pub(crate) enum RosterFamilySeedOwner {
    Create,
    Registration,
}

impl Supervisor {
    pub(super) fn track_client_subscription(
        &self,
        attached: &Arc<super::subscribers::ClientSubscriptions>,
    ) {
        let mut map = live_client_subscriptions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let list = map.entry(self.options.socket_path.clone()).or_default();
        list.retain(|weak| weak.strong_count() > 0);
        if !list
            .iter()
            .any(|weak| weak.as_ptr() == Arc::as_ptr(attached))
        {
            list.push(Arc::downgrade(attached));
        }
    }

    pub(super) fn untrack_client_subscription(
        &self,
        attached: &Arc<super::subscribers::ClientSubscriptions>,
    ) {
        let mut map = live_client_subscriptions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(list) = map.get_mut(&self.options.socket_path) {
            list.retain(|weak| weak.strong_count() > 0 && weak.as_ptr() != Arc::as_ptr(attached));
            if list.is_empty() {
                map.remove(&self.options.socket_path);
            }
        }
    }

    fn live_tracked_subscriptions(&self) -> Vec<Arc<super::subscribers::ClientSubscriptions>> {
        let mut map = live_client_subscriptions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(list) = map.get_mut(&self.options.socket_path) else {
            return Vec::new();
        };
        let mut live = Vec::with_capacity(list.len());
        list.retain(|weak| {
            if let Some(strong) = weak.upgrade() {
                live.push(strong);
                true
            } else {
                false
            }
        });
        if list.is_empty() {
            map.remove(&self.options.socket_path);
        }
        live
    }

    /// Only the first record of a successor returns the superseded ids. A worker
    /// can re-register before its create reply, so every path must wake and move
    /// viewers whose subscriber bucket was pruned on idle passivation.
    pub(super) fn record_session_binding(
        &self,
        active_session_id: &str,
        session_id: Option<&str>,
        session_file: Option<&str>,
    ) {
        let Some((previous_ids, binding)) =
            self.session_bindings
                .record(active_session_id, session_id, session_file)
        else {
            return;
        };
        let tracked = self.live_tracked_subscriptions();
        for previous in previous_ids {
            self.log_line(&format!(
                "session binding superseded: {previous} -> {} (file {:?})",
                binding.active_session_id, binding.session_file
            ));
            for sub in &tracked {
                if sub.contains(&previous) {
                    sub.attach(&self.session_subscribers, &previous);
                }
            }
            let event = json!({
                "type": "session_binding",
                "previousActiveSessionId": previous,
                "activeSessionId": binding.active_session_id,
                "sessionId": binding.session_id,
                "sessionFile": binding.session_file,
            });
            self.publish_session_event(&previous, &Arc::new(event));
            for sub in &tracked {
                if sub.contains(&previous) {
                    sub.rebind(
                        &self.session_subscribers,
                        &previous,
                        &binding.active_session_id,
                    );
                }
            }
        }
    }

    async fn find_dormant_retained_descriptor(
        &self,
        cwd_value: &str,
        session_path: &str,
    ) -> Option<DaemonWorkerDescriptor> {
        let target = canonical_or_absolute(Path::new(cwd_value), session_path)?;
        let mut matched: Option<DaemonWorkerDescriptor> = None;
        for (_, desc) in
            crate::descriptor::load_descriptors(&self.descriptor_dir, &self.options.socket_path)
        {
            if desc.stop_requested_at.is_some()
                || self.registry.get(&desc.worker_id).await.is_some()
            {
                continue;
            }
            let desc_cwd = desc
                .create_command
                .rest
                .get("cwd")
                .and_then(Value::as_str)
                .unwrap_or(cwd_value);
            let desc_file = desc
                .session_file
                .as_deref()
                .or(desc.create_command.session_path.as_deref());
            let same_file = desc_file
                .and_then(|raw| canonical_or_absolute(Path::new(desc_cwd), raw))
                .is_some_and(|candidate| candidate == target);
            if !same_file {
                continue;
            }
            if !matches!(
                WorkerRecoveryJournal::read_retained_work(Path::new(&desc.recovery_journal_path)),
                Ok(true)
            ) {
                continue;
            }
            if desc.pid > 0
                && RecordedProcess::probe(desc.pid as u32, desc.process_start_id.as_deref())
                    == RecordedProcess::Live
            {
                continue;
            }
            if matched
                .as_ref()
                .is_none_or(|prev| desc.updated_at >= prev.updated_at)
            {
                matched = Some(desc);
            }
        }
        matched
    }

    /// Complete a tombstoned stop for a worker encountered at adoption: adoption
    /// finishes the stop, never adopts the worker as healthy. The `archive_on_stop`
    /// variant rides it: the kill stop is irreversible; the per-session stop keeps
    /// the session resumable.
    pub(super) async fn finish_tombstoned_stop(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        alive: bool,
    ) {
        let kill_stop = resident.descriptor.lock().await.archive_on_stop == Some(true);
        if alive {
            // The worker outlived the stop: connect and forward the ORIGINAL stop intent —
            // kill for the kill stop, shutdown for the resumable stop. A failed connect
            // degrades to the finalize below.
            resident.transition(WorkerTransition::RequestStop);
            // TS stopWorker(force) bounds the graceful IPC leg to one
            // second before process escalation. Auth and stop share that
            // budget: the ordinary route's 30s timeout begins only AFTER
            // auth and cannot bound a silent listener in the auth phase.
            let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
            if matches!(
                self.connect_worker_for_stop(resident, deadline).await,
                Ok(())
            ) {
                let command = if kill_stop { "kill" } else { "shutdown" };
                let remaining_ms = deadline
                    .saturating_duration_since(tokio::time::Instant::now())
                    .as_millis() as u64;
                if remaining_ms > 0 {
                    let _ = self
                        .route_command_typed(
                            resident,
                            command,
                            json!({}),
                            remaining_ms,
                            RouteAdmission::SupervisorInternal,
                        )
                        .await;
                }
            }
        }
        // TS `scheduleWorkerStopFinalization`: the interrupted stop's
        // cleanup re-runs instead of a relaunch, honoring the variant.
        if kill_stop {
            // The descriptor survives an unsettled finalize; a settled stop still dies
            // only with a provably-gone process — the settle is not a death certificate.
            let settled = self.finalize_worker_stop(resident, None).await;
            if settled {
                if self.retire_worker_after_stop(resident, false).await {
                    self.log_line(&format!(
                        "finished the tombstoned stop of session worker {}",
                        resident.worker_id
                    ));
                }
            } else {
                self.log_line(&format!(
                    "tombstoned stop of session worker {} not settled; descriptor kept",
                    resident.worker_id
                ));
            }
        } else {
            // The per-session stop's durable half is the ephemeral schedule cancel (the
            // session stays resumable), and the descriptor dies only with a provably-gone
            // process. Only an owned (ephemeral) stop cancels its tree — a resident RLM
            // child's preserved jobs must survive a parent's stop-driven death.
            if resident.descriptor.lock().await.owner_client_id.is_some() {
                self.finalize_owned_stop(resident).await;
            }
            if self.retire_worker_after_stop(resident, false).await {
                self.log_line(&format!(
                    "finished the tombstoned per-session stop of session worker {}",
                    resident.worker_id
                ));
            }
        }
    }

    /// Launch a brand-new worker for a create command.
    pub(crate) async fn launch_worker(
        self: &Arc<Self>,
        create: &DaemonCommand,
        owner_client_id: Option<String>,
        family_seed_owner: RosterFamilySeedOwner,
    ) -> Result<(Arc<ResidentWorker>, Value)> {
        let DaemonCommand::Create {
            session_path,
            continue_recent,
            no_session,
            name,
            config,
            telemetry_disabled,
            runtime_metadata,
            env,
            launch_env,
            ..
        } = create
        else {
            return Err(anyhow!("launch_worker requires a create command"));
        };
        // The allowlisted client env (the pane identity, e.g. Herdr's
        // `HERDR_*`) re-filtered here (the socket peer is untrusted) and
        // carried on the durable create command: the worker resolves its
        // session's pane identity from the create payload — never from
        // this supervisor process's boot environment (the TS daemon
        // boot-context bug class, not reproduced) — and a respawned
        // worker re-receives the same identity.
        let client_env = env
            .as_ref()
            .map(crate::herdr::filter_client_env)
            .filter(|env| !env.is_empty());
        // The client's launch env (TS `launchEnv`) re-filtered on receipt
        // (the socket peer is untrusted). In-memory only; the lifetime is
        // documented on the `ResidentWorker::launch_env` field.
        let client_launch_env = launch_env
            .clone()
            .map(pa_types::daemon::launch_env::collect_launch_env)
            .filter(|env| !env.is_empty());
        // The shutdown gate: a create dispatched while the supervisor is
        // stopping must never launch a worker the stop pass would miss (a
        // late create racing a shutdown would otherwise orphan its worker
        // process). The command surfaces the same failure as any refused
        // create.
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(anyhow!(pa_types::daemon::SUPERVISOR_SHUTTING_DOWN_MESSAGE));
        }
        let config_object = config.as_ref().and_then(Value::as_object);
        let explicit_cwd = config_object
            .and_then(|config| config.get("cwd"))
            .and_then(Value::as_str);
        // A path-only reopen follows the session, not the supervisor's launch
        // directory. Pin the file before changing the worker's process cwd so a
        // relative sessionPath still opens the same file. Explicit-cwd creates
        // retain their existing relative-path semantics.
        let session_path = match (session_path, explicit_cwd) {
            (Some(path), None) => Some(
                std::path::absolute(crate::paths::expand_tilde(path)?)?
                    .to_string_lossy()
                    .into_owned(),
            ),
            _ => session_path.clone(),
        };
        let saved_cwd = if explicit_cwd.is_none() {
            session_path
                .as_deref()
                .filter(|path| Path::new(path).is_file())
                .and_then(|path| pa_core::session::manager::read_session_header(Path::new(path)))
                .map(|header| header.cwd)
                .filter(|cwd| !cwd.is_empty())
        } else {
            None
        };
        if let Some(cwd) = saved_cwd.as_ref().filter(|cwd| !Path::new(cwd).is_dir()) {
            return Err(anyhow!(
                "Saved session directory is unavailable: {cwd}. Supply an explicit cwd to reopen elsewhere."
            ));
        }
        let cwd_value = explicit_cwd
            .map(str::to_string)
            .or(saved_cwd)
            .or_else(|| {
                std::env::current_dir()
                    .ok()
                    .map(|p| p.to_string_lossy().to_string())
            })
            .unwrap_or_else(|| "/".to_string());
        let session_dir = config_object
            .and_then(|config| config.get("sessionDir"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let script = config_object
            .and_then(|config| config.get("script"))
            .and_then(Value::as_str)
            .map(str::to_string);
        // Explicit model selection from the create config: carried into the durable
        // create command so respawned workers resolve the same model and thinking level.
        let requested_thinking = match config_object.and_then(|config| config.get("thinking")) {
            None => None,
            Some(Value::String(level)) => match pa_ai::models::thinking_level_from_str(level) {
                Some(level) => Some(level),
                None => {
                    return Err(anyhow!(
                        "Invalid thinking level \"{level}\". Valid values: off, minimal, low, medium, high, xhigh, max"
                    ))
                }
            },
            Some(_) => {
                return Err(anyhow!(
                    "Invalid thinking level: expected a string"
                ))
            }
        };
        let model_selection = EngineModelSelection {
            provider: config_object
                .and_then(|config| config.get("provider"))
                .and_then(Value::as_str)
                .map(str::to_string),
            model: config_object
                .and_then(|config| config.get("model"))
                .and_then(Value::as_str)
                .map(str::to_string),
            api_key: config_object
                .and_then(|config| config.get("apiKey"))
                .and_then(Value::as_str)
                .map(str::to_string),
            thinking: requested_thinking,
        };
        if *no_session == Some(true) && session_path.is_some() {
            return Err(anyhow!(
                "Session cannot be both no-session and session-pathed"
            ));
        }
        // `continueRecent` is refused: a create must name its session (a sanctioned
        // divergence from the TS arm, which resolves the newest saved session for the cwd).
        if *continue_recent == Some(true) {
            return Err(anyhow!(
                "continueRecent is not supported: pass sessionPath to reopen a session, or open one through the agents view"
            ));
        }
        let dormant_descriptor = if *no_session == Some(true) {
            None
        } else if let Some(target_session_path) = session_path.as_deref() {
            self.find_dormant_retained_descriptor(&cwd_value, target_session_path)
                .await
        } else {
            None
        };
        let worker_id = dormant_descriptor
            .as_ref()
            .map_or_else(util::new_display_id, |desc| desc.worker_id.clone());
        let root_active_session_id = dormant_descriptor.as_ref().map_or_else(
            || worker_id.clone(),
            |desc| desc.root_active_session_id.clone(),
        );
        let worker_socket = socket::worker_socket_path(&self.options.socket_path, &worker_id);
        let now = util::now_iso();
        let mut durable_rest = serde_json::Map::new();
        durable_rest.insert("cwd".to_string(), json!(cwd_value));
        if let Some(session_dir) = &session_dir {
            durable_rest.insert("sessionDir".to_string(), json!(session_dir));
        }
        if let Some(name) = name {
            durable_rest.insert("name".to_string(), json!(name));
        }
        if let Some(script) = &script {
            durable_rest.insert("script".to_string(), json!(script));
        }
        if let Some(provider) = &model_selection.provider {
            durable_rest.insert("provider".to_string(), json!(provider));
        }
        if let Some(model) = &model_selection.model {
            durable_rest.insert("model".to_string(), json!(model));
        }
        if let Some(api_key) = &model_selection.api_key {
            durable_rest.insert("apiKey".to_string(), json!(api_key));
        }
        if let Some(thinking) = model_selection.thinking {
            durable_rest.insert("thinking".to_string(), json!(thinking.wire_name()));
        }
        // RLM recursion identity, the session flags, and the create-time scope (`models`)
        // ride the durable create command so a respawned worker replays the same session.
        for key in [
            "rlmDepth",
            "rlmMaxDepth",
            "parentSessionPath",
            // The `--no-session` tree's shared ephemeral board path: a
            // dropped key respawns daemon children onto their own fresh
            // board instead of the tree's shared one.
            "boardPath",
            "models",
            // The scripted-parent verification seam: a dropped key leaves
            // spawned children scriptless.
            "childScript",
            // The decision-child flag (`rlm.spawn kind="decision"`): a
            // dropped key respawns the decision child as a regular agent
            // session.
            "decisionChild",
            // The semantic-edge spawn anchor rides the durable create so a
            // respawned child keeps its provenance (its ledger
            // re-registers idempotently either way).
            "spawnedByRequestId",
            "systemPrompt",
            "appendSystemPrompt",
            // The session's explicit delegation effort: a dropped key
            // respawns the child without its prompt layer.
            "subagentEffort",
            "skills",
            "skillTriggers",
            "promptTemplates",
            "autonomous",
            "executionMode",
        ] {
            if let Some(value) = config_object.and_then(|config| config.get(key)) {
                durable_rest.insert(key.to_string(), value.clone());
            }
        }
        // The session's pane identity (the allowlisted client env) rides
        // the durable create command so the worker's `create` payload
        // carries it and a respawn replays it.
        if let Some(client_env) = client_env {
            durable_rest.insert("env".to_string(), serde_json::to_value(client_env)?);
        }
        // A child's RLM identity rides the durable create command too, so a
        // respawned or adopted child stays identifiable for ledger appends.
        if let Some(metadata) = &runtime_metadata {
            for key in ["rlmChildId"] {
                if let Some(value) = metadata.get(key) {
                    durable_rest.insert(key.to_string(), value.clone());
                }
            }
        }
        // The whole subagent runtime identity rides the durable create command
        // too, so a respawned child keeps its roster identity (parentPath#childId).
        if let Some(runtime_metadata) = &runtime_metadata {
            durable_rest.insert("runtimeMetadata".to_string(), runtime_metadata.clone());
        }
        // TS main.ts `telemetryDisabled`: only ever `Some(true)` (the enabled
        // and settings-only cases stay absent on the wire). Resolve both the
        // explicit wire flag and any daemon-level env opt-out (`PI_OFFLINE=1`,
        // `DO_NOT_TRACK=1`, `PRIME_AGENT_TELEMETRY=0`) and retain it in
        // `durable_rest` so relaunches and prepared update rosters keep it.
        let effective_telemetry_disabled = (*telemetry_disabled == Some(true)
            || pa_core::session_engine::telemetry::env_telemetry_disabled())
        .then_some(true);
        if effective_telemetry_disabled == Some(true) {
            durable_rest.insert("telemetryDisabled".to_string(), json!(true));
        }
        let recovery_journal_path = dormant_descriptor.as_ref().map_or_else(
            || {
                self.descriptor_dir.join(format!(
                    "{worker_id}{}",
                    crate::journal::RECOVERY_JOURNAL_SUFFIX
                ))
            },
            |desc| PathBuf::from(&desc.recovery_journal_path),
        );
        let descriptor = DaemonWorkerDescriptor {
            version: 2,
            worker_id: worker_id.clone(),
            pid: 0,
            process_start_id: None,
            socket_path: worker_socket.to_string_lossy().to_string(),
            recovery_journal_path: recovery_journal_path.to_string_lossy().to_string(),
            orphan_process_journal_path: Some(
                crate::journal::orphan_journal_path(&self.descriptor_dir, &worker_id)
                    .to_string_lossy()
                    .to_string(),
            ),
            supervisor_socket_path: self.options.socket_path.to_string_lossy().to_string(),
            authentication_token: uuid::Uuid::new_v4().to_string(),
            worker_instance_id: Some(uuid::Uuid::new_v4().to_string()),
            root_active_session_id,
            owner_client_id,
            root_session_id: None,
            session_file: session_path.clone(),
            session_dir: session_dir.clone(),
            telemetry_disabled: effective_telemetry_disabled,
            created_at: now.clone(),
            updated_at: now,
            lifecycle: DaemonWorkerLifecycle::Starting,
            create_command: DurableDaemonCreateCommand {
                session_path: session_path.clone(),
                no_session: *no_session,
                rest: durable_rest,
            },
            consecutive_failures: 0,
            stop_requested_at: None,
            archive_on_stop: None,
            last_failure_at: None,
            last_error: None,
            rest: Map::default(),
        };
        let descriptor_path = self.descriptor_dir.join(format!("{worker_id}.json"));
        let resident = ResidentWorker::new(worker_id.clone(), descriptor, descriptor_path.clone());
        // Claim before registration can observe the newly inserted resident.
        resident.roster_family_seed_owned_by_create.store(
            matches!(family_seed_owner, RosterFamilySeedOwner::Create),
            Ordering::SeqCst,
        );
        // TS stores `worker.launchEnv` before the spawn.
        resident.set_launch_env(client_launch_env);
        // Register the resident before spawning: the worker's boot self-registration must
        // find its identity in the registry (registration races the create replay).
        self.registry.insert(Arc::clone(&resident)).await;
        // An owner whose last connection closed before this insert was
        // missed by its disconnect scan; the arm checks the owner itself.
        self.schedule_owned_worker_cleanup(&resident).await;
        let deadline = self.connect_deadline();
        // A failed launch never leaves its half-registered resident behind:
        // a later stale-id rebind (or resolve) must not select a worker
        // that cannot route. The spawn record rides the unsynced TS
        // `persistWorker` shape on this fresh create (the relaunch paths
        // keep the synced persist).
        let child = match self
            .spawn_worker_process(&resident, deadline, TempSync::Unsynced)
            .await
        {
            Ok(child) => child,
            Err(error) => {
                self.registry.remove(&worker_id).await;
                self.file_shifts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove_worker(&worker_id);
                restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
                return Err(error);
            }
        };
        if self.shutting_down.load(Ordering::SeqCst) {
            let mut child = child;
            let _ = child.kill().await;
            self.registry.remove(&worker_id).await;
            self.file_shifts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove_worker(&worker_id);
            restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
            return Err(anyhow!("Supervisor is shutting down"));
        }
        if let Err(error) = self.connect_worker(&resident, deadline).await {
            let mut child = child;
            let _ = child.kill().await;
            self.registry.remove(&worker_id).await;
            self.file_shifts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove_worker(&worker_id);
            restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
            return Err(error);
        }
        let create_payload = {
            let descriptor = resident.descriptor.lock().await;
            create_command_payload(&descriptor.create_command)
        };
        let mut child = child;
        let response = match self
            .route_command_typed(
                &resident,
                "create",
                create_payload,
                WORKER_REQUEST_TIMEOUT_MS,
                RouteAdmission::SupervisorInternal,
            )
            .await
        {
            Ok(response) => response,
            Err(error) => {
                // The connected child dies with the failed create: an unmanaged survivor
                // would keep the session file while a retry mints a second worker over it.
                let _ = child.kill().await;
                self.registry.remove(&worker_id).await;
                self.file_shifts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove_worker(&worker_id);
                // A failed kill is not proof of death; preserve the journal
                // even though the existing create-failure path retires metadata.
                restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
                return Err(error);
            }
        };
        if !response.success {
            let _ = child.kill().await;
            restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
            self.registry.remove(&worker_id).await;
            self.file_shifts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove_worker(&worker_id);
            // A typed worker rejection relays verbatim (the typed text is the user-facing
            // refusal); the wrap stays for untyped failures.
            return Err(match response.error_info {
                Some(error_info) => {
                    let message = response.error.clone().unwrap_or_default();
                    // The typed rejection's text is multi-line; the log keeps one record per
                    // line, so only its headline rides the log line.
                    let headline = message.lines().next().unwrap_or_default();
                    match &error_info {
                        pa_types::daemon::DaemonErrorInfo::SessionAlreadyActive {
                            session_path,
                            active_session_id,
                        } => self.log_line(&format!(
                            "create refused: session file {session_path} is already active{} — {headline}",
                            active_session_id
                                .as_deref()
                                .map(|id| format!(" in {id}"))
                                .unwrap_or_default(),
                        )),
                        _ => self.log_line(&format!("create refused — {headline}")),
                    }
                    TypedCreateRejection {
                        message,
                        error_info,
                    }
                    .into()
                }
                None => anyhow!(
                    "session worker create failed: {}",
                    response.error.unwrap_or_default()
                ),
            });
        }
        // The create response is authoritative: a sessioned create must carry a non-empty
        // session file; `no_session` creates are in-memory by design.
        let create_summary = response
            .data
            .clone()
            .unwrap_or_else(|| json!({ "id": resident.worker_id.clone() }));
        if *no_session != Some(true) {
            let has_session_file = create_summary
                .get("sessionFile")
                .and_then(Value::as_str)
                .is_some_and(|file| !file.is_empty());
            if !has_session_file {
                // Never leave the spawned worker behind a degraded create: the shutdown is
                // graceful, and the awaited kill reaps the child (the monitor that would
                // own it is not spawned yet).
                let _ = self.stop_worker(&resident).await;
                let _ = child.kill().await;
                restore_or_remove_descriptor(&descriptor_path, dormant_descriptor.as_ref());
                return Err(anyhow!("session worker create returned no session file"));
            }
        }
        {
            let mut descriptor = resident.descriptor.lock().await;
            descriptor.lifecycle = DaemonWorkerLifecycle::Ready;
            // TS clears `launchEnv` at ready; an owned worker keeps it
            // for its recovery relaunch until ownership clears.
            if descriptor.owner_client_id.is_none() {
                resident.clear_launch_env();
            }
            descriptor.root_session_id = create_summary
                .get("sessionId")
                .and_then(Value::as_str)
                .map(str::to_string);
            // An empty session file (an in-memory `no_session` session) must not overwrite
            // the descriptor's identity: the durable create stays pathless so a respawned
            // worker replays the session as in-memory.
            if let Some(session_file) = create_summary
                .get("sessionFile")
                .and_then(Value::as_str)
                .map(str::to_string)
                .filter(|file| !file.is_empty())
            {
                descriptor.session_file = Some(session_file.clone());
                // The durable create command must reopen the same session file on relaunch,
                // or a respawned worker would create a fresh session and lose history.
                descriptor.create_command.session_path = Some(session_file);
            }
            // The binding table learns the durable identity here: a create over a session
            // file another worker owned supersedes the old id, and the notification tells
            // attached clients to rebind.
            self.record_session_binding(
                &worker_id,
                descriptor.root_session_id.as_deref(),
                descriptor.session_file.as_deref(),
            );
            persist_worker(&descriptor_path, &descriptor)?;
        }
        // The create completed with a validated session identity: client commands may
        // now be routed to this worker — nothing overtakes the session's create.
        resident.transition(WorkerTransition::SessionReady);
        let pid = child.id().unwrap_or(0);
        self.spawn_monitor(Arc::clone(&resident), Some(child), u64::from(pid), None);
        Ok((resident, create_summary))
    }

    /// Persist one subagent deletion (TS `recordRlmSubagentDeletion`): the ledger delete record is
    /// the topology tombstone, the display file a status tombstone. The transcript stays;
    /// live-edge reads drop tombstones, so the row disappears from rosters.
    pub(super) async fn tombstone_rlm_child(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        child_id: Option<&str>,
        reason: crate::rlm_ledger::RlmLedgerDeleteReason,
    ) -> Result<()> {
        let (session_file, session_dir, child_id) = {
            let descriptor = resident.descriptor.lock().await;
            let session_file = descriptor
                .session_file
                .clone()
                .ok_or_else(|| anyhow!("deleted RLM subagent has no session file"))?;
            let session_dir = descriptor
                .create_command
                .rest
                .get("sessionDir")
                .and_then(Value::as_str)
                .map_or_else(
                    || {
                        Path::new(&session_file)
                            .parent()
                            .map(|dir| dir.to_string_lossy().to_string())
                            .unwrap_or_default()
                    },
                    str::to_string,
                );
            (
                session_file,
                session_dir,
                child_id.map(str::to_string).or_else(|| {
                    descriptor
                        .create_command
                        .rest
                        .get("rlmChildId")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                }),
            )
        };
        let Some(child_id) = child_id else {
            anyhow::bail!("deleted RLM subagent is missing its child id");
        };
        let ledger = self
            .rlm_spawn_ledger_for(None)
            .await
            .with_context(|| "resolve the spawn ledger sessions dir".to_string())?;
        ledger
            .append_delete(&child_id, &session_file, reason)
            .with_context(|| format!("tombstone RLM subagent {child_id}"))?;
        // The display tombstone keeps the child's identity for hydration retries;
        // best-effort because the ledger tombstone is the authority.
        let display = crate::rlm_ledger::read_rlm_subagent_display(Path::new(&session_dir));
        let tombstone = crate::rlm_ledger::RlmSubagentDisplayEntry {
            type_tag: "rlm_subagent".to_string(),
            child_id: child_id.clone(),
            session_name: display
                .as_ref()
                .map(|entry| entry.session_name.clone())
                .unwrap_or_default(),
            session_dir,
            session_file: display
                .as_ref()
                .map_or_else(|| session_file.clone(), |entry| entry.session_file.clone()),
            rlm_parent_node_id: display
                .as_ref()
                .and_then(|entry| entry.rlm_parent_node_id.clone()),
            prompt: display.as_ref().and_then(|entry| entry.prompt.clone()),
            spawn_code: display.as_ref().and_then(|entry| entry.spawn_code.clone()),
            model: display.as_ref().and_then(|entry| entry.model.clone()),
            status: "deleted".to_string(),
            created_at: display.as_ref().map_or(0, |entry| entry.created_at),
        };
        if let Err(error) = crate::rlm_ledger::write_rlm_subagent_display(&tombstone) {
            self.log_line(&format!(
                "failed to reconcile display entry for tombstoned RLM subagent {child_id}: {error:#}"
            ));
        }
        Ok(())
    }

    /// The plain kill's stop aftermath, run on every route outcome: TS's root-kill block wraps
    /// the forward in a `finally`, so a hung worker still completes the stop. The stop's only
    /// `Err` is the tombstone persist, so the worker stays untouched and the kill retryable.
    /// Returns `true` once the worker is stopped, retired from the registry, and finalized.
    pub(super) async fn finish_plain_kill_stop(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        rest: &Map<String, Value>,
    ) -> bool {
        if let Err(error) = self.stop_worker(resident).await {
            self.log_line(&format!(
                "session worker {} stop after kill failed: {error:#}; the stop never durably started and stays retryable",
                resident.worker_id
            ));
            return false;
        }
        // The archived-stop finalize (the plain kill's durable half): the killed tree's
        // scheduled jobs cancel durably and the root file carries the `archived` state, so
        // no wake pass can revive the session. A ledger-tombstoned delete also sweeps the
        // child's artifacts.
        let deleted_child = rest
            .get("rlmLedgerDelete")
            .and_then(Value::as_str)
            .and_then(crate::rlm_ledger::RlmLedgerDeleteReason::from_wire)
            .map(|_| crate::stop_cleanup::DeletedChild);
        self.finalize_worker_stop(resident, deleted_child.as_ref())
            .await
    }

    /// The worker-driven idle passivation (TS's `idleEvictionMinutes`
    /// tier, whole-worker): an unowned worker whose park arm proved the
    /// idle state and crossed the threshold asks for its own graceful
    /// stop over the supervisor link — TS `canEvictWorker` reaches roots
    /// and children alike. The supervisor verifies the worker token,
    /// refuses a client-owned descriptor (TS `hasOwnerClient`), and re-reads
    /// the setting — the supervisor's own fresh-snapshot fence: a setting
    /// flipped to `"off"` (or past the threshold) between the worker's
    /// ask and the stop cancels the passivation. The stop runs under the
    /// eviction fence (TS `withEvictionFence`) and is the existing
    /// graceful path (`stop_worker`: durable tombstone, routed
    /// shutdown, process-retirement wait, registry removal, roster
    /// passivation), so the passivated worker's row stays visible and
    /// its next prompt (or an attach by durable id) wakes a fresh worker
    /// over the session file.
    #[cfg(test)]
    pub(crate) async fn handle_worker_idle_passivation(
        self: &Arc<Self>,
        command_id: &str,
        type_name: &str,
        worker_token: &str,
        idle_minutes: Option<u64>,
    ) -> DaemonResponse {
        self.handle_worker_idle_passivation_with_meta(
            command_id,
            type_name,
            worker_token,
            idle_minutes,
            &Map::default(),
        )
        .await
    }

    pub(crate) async fn handle_worker_idle_passivation_with_meta(
        self: &Arc<Self>,
        command_id: &str,
        type_name: &str,
        worker_token: &str,
        idle_minutes: Option<u64>,
        meta: &Map<String, Value>,
    ) -> DaemonResponse {
        let Some(resident) = self.registry.find_by_token(worker_token).await else {
            return response_failure(
                Some(command_id),
                type_name,
                "Worker authentication failed",
                None,
            );
        };
        // The owner and persistence gates: a client-owned worker or an
        // unpersisted `noSession: true` worker never passivates itself.
        {
            let descriptor = resident.descriptor.lock().await;
            if descriptor.owner_client_id.is_some() {
                return response_failure(
                    Some(command_id),
                    type_name,
                    "Idle passivation is refused for a client-owned worker",
                    None,
                );
            }
            if descriptor.create_command.no_session == Some(true) {
                return response_failure(
                    Some(command_id),
                    type_name,
                    "Idle passivation is refused for an unpersisted session",
                    None,
                );
            }
        }
        // The supervisor-side settings re-read (the fence): the same
        // `idleEvictionMinutes` surface the worker read.
        let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
        let settings =
            pa_core::settings::SettingsManager::create(cwd.as_path(), &self.options.agent_dir);
        let threshold = match settings.get_idle_eviction() {
            pa_core::settings::IdleEviction::Off => {
                return response_success(Some(command_id), type_name, None);
            }
            pa_core::settings::IdleEviction::Minutes(minutes) => minutes,
        };
        // The idle claim the worker reported must match the live setting (a stale ask
        // against a raised threshold is refused).
        if let Some(reported) = idle_minutes {
            if reported != threshold {
                return response_success(Some(command_id), type_name, None);
            }
        }
        // TS `withEvictionFence`: holding every in-flight route permit
        // proves no routed request is still running on this worker (a
        // drained `cron_add` or prompt would fail TS's fresh
        // `canEvictWorker`), and refuses new client routes until the
        // stop has retired the worker. A request in flight defers the
        // passivation; the worker's next park re-asks.
        let Ok(fence) = Arc::clone(&resident.inflight).try_acquire_many_owned(
            u32::try_from(crate::backpressure::WORKER_INFLIGHT_CAPACITY)
                .expect("in-flight capacity fits u32"),
        ) else {
            return response_success(Some(command_id), type_name, None);
        };
        if resident.cmd_tx.lock().await.is_some() {
            let mut prepare_payload = json!({});
            if let Some(obj) = prepare_payload.as_object_mut() {
                if let Some(seq) = meta.get("expectedEventSequence") {
                    obj.insert("expectedEventSequence".to_string(), seq.clone());
                }
                if let Some(ts) = meta.get("expectedLastActivityMs") {
                    obj.insert("expectedLastActivityMs".to_string(), ts.clone());
                }
            }
            let confirmed = self
                .route_command_fenced(
                    &resident,
                    "prepare_idle_passivation",
                    prepare_payload,
                    WORKER_REQUEST_TIMEOUT_MS,
                )
                .await;
            if !matches!(confirmed, Ok(ref resp) if resp.success) {
                drop(fence);
                return response_success(Some(command_id), type_name, None);
            }
        }
        match self.stop_worker_releasing(&resident, Some(fence)).await {
            Ok(()) => {
                self.log_line(&format!(
                    "session worker {} passivated idle (idleEvictionMinutes={threshold})",
                    resident.worker_id
                ));
                response_success(Some(command_id), type_name, None)
            }
            Err(error) => response_failure(
                Some(command_id),
                type_name,
                &format!("Idle passivation stop failed: {error:#}"),
                None,
            ),
        }
    }

    pub(crate) async fn stop_worker(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
    ) -> anyhow::Result<()> {
        self.stop_worker_releasing(resident, None).await
    }

    /// The graceful stop; `fence` (the idle passivation's) is released
    /// past the retire. Every other stop caller passes `None`.
    async fn stop_worker_releasing(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        fence: Option<tokio::sync::OwnedSemaphorePermit>,
    ) -> anyhow::Result<()> {
        // The stop's durable intent persists BEFORE the worker is told (TS
        // `persistWorkerStopTombstone`): a supervisor that dies mid-stop, or a worker that
        // survives the escalation, must never be adopted as healthy by a later boot.
        if let Err(error) = self.persist_stop_tombstone_stop(resident).await {
            if fence.is_some() && resident.cmd_tx.lock().await.is_some() {
                let _ = self
                    .route_command_fenced(
                        resident,
                        "cancel_idle_passivation",
                        json!({}),
                        ROUTE_TIMEOUT_MS,
                    )
                    .await;
            }
            return Err(error);
        }
        // The stop is intentional and final: routes waiting out a replacement
        // must fail fast instead of parking on this worker.
        resident.transition(WorkerTransition::RetireStopped);
        // The fence releases past the retire (a tombstone-persist failure
        // fails the stop before it, and the worker stays fully
        // routable) and before the shutdown route, which needs a permit
        // of its own. A client route that acquires a freed permit next
        // sees the retire (the post-admission check in routing.rs).
        drop(fence);
        match self
            .route_command_typed(
                resident,
                "shutdown",
                json!({}),
                ROUTE_TIMEOUT_MS,
                RouteAdmission::SupervisorInternal,
            )
            .await
        {
            Ok(response) if response.success => {}
            Ok(response) => {
                self.log_line(&format!(
                    "session worker {} shutdown route refused: {:?}",
                    resident.worker_id, response.error
                ));
            }
            Err(error) => {
                self.log_line(&format!(
                    "session worker {} shutdown route failed: {error:#}",
                    resident.worker_id
                ));
            }
        }
        // The per-session stop shares the terminal-stop contract: the descriptor dies only
        // with a provably-gone process — a worker that missed the shutdown stays adoptable.
        self.retire_worker_after_stop(resident, false).await;
        // A client-owned (ephemeral) worker's scheduled jobs die with the
        // registration (TS `cancelEphemeralWorkerScheduledJobs`).
        let (ephemeral, permanent_kill, root_active_session_id) = {
            let descriptor = resident.descriptor.lock().await;
            (
                descriptor.owner_client_id.is_some(),
                descriptor.archive_on_stop == Some(true),
                descriptor.root_active_session_id.clone(),
            )
        };
        if ephemeral {
            self.finalize_owned_stop(resident).await;
        }
        self.registry.remove(&resident.worker_id).await;
        self.registry.forget(&resident.worker_id).await;
        self.file_shifts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_worker(&resident.worker_id);
        self.session_subscribers.remove_session(&resident.worker_id);
        if root_active_session_id != resident.worker_id {
            self.session_subscribers
                .remove_session(&root_active_session_id);
        }
        if ephemeral || permanent_kill {
            for sub in self.live_tracked_subscriptions() {
                sub.detach(&self.session_subscribers, &resident.worker_id);
                if root_active_session_id != resident.worker_id {
                    sub.detach(&self.session_subscribers, &root_active_session_id);
                }
            }
        }
        // The residency change lands in the scheduled-jobs invalidation (TS
        // `broadcastHeartbeatsChanged`): the stopped session's durable jobs are passive
        // from here on, so a snapshot from while it was live must not be served again.
        self.broadcast_heartbeats_changed();
        // TS `flipWorkerRosterEntriesInactive`: the stopped worker's rows settle in place —
        // owned non-ephemeral, non-queued rows passivate and keep their model/thinking/cwd;
        // tombstoned, queued, and ephemeral rows die with the stop.
        self.passivate_roster_worker(&resident.worker_id, ephemeral)
            .await;
        Ok(())
    }

    /// Delete one stopped worker's descriptor only after its process is provably gone (TS
    /// `stopWorkerUntracked`'s contract): deleting the descriptor of a live worker orphans
    /// it behind its lease. Returns whether the descriptor was deleted or already absent.
    pub(super) async fn retire_worker_after_stop(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        keep_interrupted_work: bool,
    ) -> bool {
        self.retire_worker_after_stop_with_budgets(resident, keep_interrupted_work, None)
            .await
    }

    /// [`Self::retire_worker_after_stop`] with optional custom SIGTERM-grace and
    /// post-SIGKILL verify budgets (used by bounded supervisor signal-drain shutdown).
    pub(super) async fn retire_worker_after_stop_with_budgets(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        keep_interrupted_work: bool,
        escalation_budgets: Option<(Duration, Duration)>,
    ) -> bool {
        let (pid, start_id, recovery_journal_path, no_session) = {
            let descriptor = resident.descriptor.lock().await;
            (
                descriptor.pid as u32,
                descriptor.process_start_id.clone(),
                descriptor.recovery_journal_path.clone(),
                descriptor.create_command.no_session == Some(true),
            )
        };
        // An unobservable identity never receives the escalation's signals; a live process
        // behind such a pid keeps its tombstoned descriptor like a SIGKILL survivor (the
        // next boot retries the stop).
        let alive_unverified = (start_id.is_none()
            || crate::lease::get_process_start_id(pid).is_none())
            && crate::lease::is_process_alive(pid).unwrap_or(false);
        let outcome = match escalation_budgets {
            Some((term_grace, kill_verify)) => {
                crate::boot_reap::stop_process_with_budgets(
                    pid,
                    start_id.clone(),
                    term_grace,
                    kill_verify,
                )
                .await
            }
            None => crate::boot_reap::stop_process(pid, start_id.clone()).await,
        };
        match outcome {
            crate::boot_reap::ReapOutcome::Survived => {
                self.log_line(&format!(
                    "session worker {} survived the shutdown escalation; descriptor tombstoned for the next boot",
                    resident.worker_id
                ));
                false
            }
            _ if alive_unverified => {
                self.log_line(&format!(
                    "session worker {} cannot be identity-verified; descriptor tombstoned for the next boot",
                    resident.worker_id
                ));
                false
            }
            _ => {
                // The worker is provably gone, so its kernels can no longer
                // run their teardown reap: kill the `bash()` groups they
                // journaled before the descriptor dies with its files.
                self.reap_dead_worker_orphans(resident).await;
                if keep_interrupted_work
                    && !no_session
                    && WorkerRecoveryJournal::read_retained_work(Path::new(&recovery_journal_path))
                        .unwrap_or_else(|error| {
                            // An unreadable journal is not proof that it is safe to delete.
                            self.log_line(&format!(
                                "keeping session worker {} after journal read failure: {error:#}",
                                resident.worker_id
                            ));
                            true
                        })
                {
                    // A shutdown-continued worker keeps descriptor and journal so
                    // the next boot can adopt the interrupted work. An in-memory
                    // noSession worker has no saved conversation to adopt.
                    let mut descriptor = resident.descriptor.lock().await;
                    descriptor.stop_requested_at = None;
                    descriptor.archive_on_stop = None;
                    let _ = persist_worker(&resident.descriptor_path, &descriptor);
                    return false;
                }
                // Metadata retirement historically treats failed liveness probes
                // as gone. Journal deletion needs positive owner-death evidence:
                // an unobservable process may still be writing durable work.
                if RecordedProcess::probe(pid, start_id.as_deref()) == RecordedProcess::Gone {
                    let _ = std::fs::remove_file(&recovery_journal_path);
                }
                match std::fs::remove_file(&resident.descriptor_path) {
                    Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                        self.log_line(&format!(
                            "failed to retire the descriptor of session worker {}: {error}; descriptor kept",
                            resident.worker_id
                        ));
                        return false;
                    }
                    Ok(()) | Err(_) => {}
                }
                // The identity-pending side record dies with the descriptor it shadows
                // (an orphaned pending would shadow the next identity).
                let _ = crate::descriptor::clear_identity_pending(&resident.descriptor_path);
                // The reaper alone owns orphan-journal removal. A read or
                // identity-verified kill failure must preserve its retry records.
                true
            }
        }
    }

    /// Kill the `bash()` process groups a provably-dead worker's kernels
    /// journaled (TS `recoverUncertainWorkerOperations`' orphan sweep):
    /// a worker killed without its shutdown hook leaves them behind, and
    /// only the supervisor still knows the journal's path.
    pub(super) async fn reap_dead_worker_orphans(self: &Arc<Self>, resident: &Arc<ResidentWorker>) {
        // Capture one generation: a concurrent retry or registration may
        // replace the descriptor while the blocking identity probe runs.
        let (pid, start_id, orphan_path) = {
            let descriptor = resident.descriptor.lock().await;
            (
                descriptor.pid,
                descriptor.process_start_id.clone(),
                descriptor.orphan_process_journal_path.clone(),
            )
        };
        let Some(orphan_path) = orphan_path else {
            return;
        };
        let Ok(worker_pid) = i32::try_from(pid) else {
            return;
        };
        // The reap is blocking file I/O and kill signals (and on macOS a
        // `ps` probe): keep it off the async executor, as the adoption
        // identity probes do.
        let _ = tokio::task::spawn_blocking(move || {
            // Stop escalation and adopted-process watch failures do not
            // prove death. The proof and reap must use the same owner pid.
            if RecordedProcess::probe(worker_pid as u32, start_id.as_deref())
                != RecordedProcess::Gone
            {
                return;
            }
            pa_core::kernel::orphan_journal::reap_worker_orphan_processes(
                Path::new(&orphan_path),
                worker_pid,
            );
        })
        .await;
    }
}

fn restore_or_remove_descriptor(
    descriptor_path: &Path,
    prior_descriptor: Option<&DaemonWorkerDescriptor>,
) {
    if let Some(prior) = prior_descriptor {
        let _ = persist_worker(descriptor_path, prior);
    } else {
        let _ = std::fs::remove_file(descriptor_path);
    }
}

/// Whether a worker process is provably gone (the journal-owner rule: dead, or its pid now
/// belongs to another process). Pid 0 records no identity and is never proof.
pub(super) async fn worker_process_gone(pid: u64, start_id: Option<String>) -> bool {
    let Ok(pid) = u32::try_from(pid) else {
        return false;
    };
    if pid == 0 {
        return false;
    }
    // On macOS the start-id probe shells out to `ps`: keep it off the executor.
    tokio::task::spawn_blocking(move || {
        RecordedProcess::probe(pid, start_id.as_deref()) == RecordedProcess::Gone
    })
    .await
    .unwrap_or(false)
}

/// Probe a worker socket until it accepts connections or the connect budget runs out; the
/// error names the worker so a stuck launch reports which session never came up.
pub(super) async fn probe_worker_socket(
    worker_id: &str,
    socket_path: &Path,
    connect_deadline: tokio::time::Instant,
) -> Result<()> {
    // TS `WORKER_PROBE_BACKOFF_MIN_MS` doubles per retry up to `WORKER_PROBE_BACKOFF_MAX_MS`;
    // unix keeps the port's flat pause (see `launch_budget`).
    #[cfg(not(unix))]
    let mut backoff_ms = WORKER_PROBE_BACKOFF_MIN_MS;
    loop {
        if socket::can_connect(socket_path, Duration::from_millis(WORKER_CONNECT_PROBE_MS)).await {
            return Ok(());
        }
        if tokio::time::Instant::now() >= connect_deadline {
            return Err(anyhow!(
                "session worker {worker_id} did not come up in time"
            ));
        }
        #[cfg(unix)]
        tokio::time::sleep(Duration::from_millis(WORKER_CONNECT_BACKOFF_MS)).await;
        #[cfg(not(unix))]
        {
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            backoff_ms = backoff_ms
                .saturating_mul(2)
                .min(WORKER_PROBE_BACKOFF_MAX_MS);
        }
    }
}

/// The shared worker-connect deadline: probes, connect, and auth must all fit inside one
/// worker-connect budget from spawn time (the TS default, or the env override). An override
/// past the representable range falls back to the default.
pub(super) fn worker_connect_deadline() -> tokio::time::Instant {
    let timeout_ms = std::env::var(WORKER_CONNECT_TIMEOUT_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(DEFAULT_WORKER_CONNECT_TIMEOUT_MS);
    let now = tokio::time::Instant::now();
    now.checked_add(Duration::from_millis(timeout_ms))
        .unwrap_or_else(|| now + Duration::from_millis(DEFAULT_WORKER_CONNECT_TIMEOUT_MS))
}

impl Supervisor {
    /// The launch-probe deadline: the supervisor's pinned budget when
    /// one is set, else the process-wide env seam.
    pub(super) fn connect_deadline(&self) -> tokio::time::Instant {
        let budget = *self
            .worker_connect_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match budget {
            Some(budget) => tokio::time::Instant::now() + budget,
            None => worker_connect_deadline(),
        }
    }

    /// Test-only: pin this supervisor's launch-probe budget so a launch
    /// oracle fails its probe immediately without mutating the
    /// process-wide env var (a set value would leak into every parallel
    /// test's launch).
    #[cfg(test)]
    pub(crate) fn pin_worker_connect_budget_for_tests(&self, budget: Duration) {
        *self
            .worker_connect_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(budget);
    }
}

/// The real graceful-stop transport (spec §5 `Stopping`): the routed
/// `shutdown` request - the worker's handler is the flush barrier (it
/// persists the recovery journal and finalizes telemetry before replying) -
/// and a pid/start-id liveness poll for the exit wait (a foreign process
/// cannot be waited on directly). The stop is marked intentional before the
/// request so the monitor never races an exit into a crash-restart.
impl crate::update_stop::WorkerStopTransport for std::sync::Arc<Supervisor> {
    async fn request_shutdown(
        &self,
        resident: &Arc<ResidentWorker>,
        timeout: Duration,
    ) -> Result<()> {
        resident.transition(WorkerTransition::RequestStop);
        let response = self
            .route_command_typed(
                resident,
                "shutdown",
                json!({}),
                timeout.as_millis() as u64,
                RouteAdmission::SupervisorInternal,
            )
            .await?;
        if !response.success {
            anyhow::bail!(
                "worker {} refused the graceful stop: {}",
                resident.worker_id,
                response.error.unwrap_or_default()
            );
        }
        Ok(())
    }

    async fn wait_exit(&self, resident: &Arc<ResidentWorker>, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let (pid, start_id) = {
                let descriptor = resident.descriptor.lock().await;
                (descriptor.pid, descriptor.process_start_id.clone())
            };
            let alive = is_process_alive(pid as u32).unwrap_or(false)
                && start_id.as_deref().is_none_or(|start| {
                    crate::protocol::process_start_id(pid as u32).as_deref() == Some(start)
                });
            if !alive {
                return true;
            }
            if tokio::time::Instant::now() + WORKER_EXIT_POLL >= deadline {
                return false;
            }
            tokio::time::sleep(WORKER_EXIT_POLL).await;
        }
    }
}

/// How often the graceful-stop exit wait polls worker process liveness.
const WORKER_EXIT_POLL: Duration = Duration::from_millis(250);

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn supervisor_in(dir: &Path) -> Arc<Supervisor> {
        let agent_dir = dir.join("agent");
        std::fs::create_dir_all(&agent_dir).unwrap();
        Arc::new(
            Supervisor::new(crate::supervisor::SupervisorOptions {
                socket_path: dir.join("daemon.sock"),
                agent_dir,
            })
            .expect("supervisor"),
        )
    }

    fn reaped_pid() -> u32 {
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let pid = child.id();
        let _ = child.wait();
        pid
    }

    #[tokio::test]
    async fn the_provably_gone_retire_removes_the_recovery_journal() {
        let dir = tempfile::tempdir().expect("temp dir");
        let supervisor = supervisor_in(dir.path());
        let descriptor_dir = supervisor.descriptor_dir.clone();
        let pid = reaped_pid();
        let journal_path = descriptor_dir.join("w-gone.recovery.jsonl");
        std::fs::write(&journal_path, "{}\n").expect("journal");
        let unowned_journal = descriptor_dir.join("w-unowned.recovery.jsonl");
        let unknown_journal = descriptor_dir.join("w-unknown.recovery.jsonl");
        let retained = b"{\"queued\":\"durable work\"}\n";
        std::fs::write(&unowned_journal, retained).expect("unowned journal");
        std::fs::write(&unknown_journal, retained).expect("unknown journal");
        std::fs::write(descriptor_dir.join("w-unknown.json"), "not json")
            .expect("unverifiable descriptor");
        // A failed journal read must survive descriptor retirement for retry.
        let orphan_path = descriptor_dir.join("w-gone.orphans.jsonl");
        let unreadable = [0xff, 0xfe];
        std::fs::write(&orphan_path, unreadable).expect("orphan journal");
        let descriptor: DaemonWorkerDescriptor = serde_json::from_value(json!({
            "orphanProcessJournalPath": orphan_path.to_string_lossy(),
            "version": 2,
            "workerId": "w-gone",
            "pid": pid,
            "socketPath": "/tmp/w-gone.sock",
            "recoveryJournalPath": journal_path.to_string_lossy(),
            "supervisorSocketPath": supervisor.options.socket_path.to_string_lossy(),
            "authenticationToken": "token",
            "rootActiveSessionId": "w-gone",
            "createdAt": "2026-10-07T00:00:00Z",
            "updatedAt": "2026-10-07T00:00:00Z",
            "lifecycle": "ready",
            "createCommand": {},
            "consecutiveFailures": 0,
        }))
        .expect("descriptor");
        let descriptor_path = descriptor_dir.join("w-gone.json");
        persist_worker(&descriptor_path, &descriptor).expect("descriptor persisted");
        let resident =
            ResidentWorker::new("w-gone".to_string(), descriptor, descriptor_path.clone());

        assert!(supervisor.retire_worker_after_stop(&resident, false).await);

        assert!(
            !journal_path.exists(),
            "the journal dies with the descriptor"
        );
        assert!(!descriptor_path.exists());
        assert_eq!(std::fs::read(orphan_path).unwrap(), unreadable);
        assert_eq!(std::fs::read(unowned_journal).unwrap(), retained);
        assert_eq!(std::fs::read(unknown_journal).unwrap(), retained);
    }
    #[tokio::test]
    async fn retirement_reports_unlink_failure_and_keeps_pending_identity_for_retry() {
        let dir = tempfile::tempdir().expect("temp dir");
        let supervisor = supervisor_in(dir.path());
        let descriptor_path = supervisor.descriptor_dir.join("w-retire.json");
        // No recorded identity means this fixture never reaches a signal
        // carrier. A directory forces an unlink error even when run as root.
        let descriptor: DaemonWorkerDescriptor = serde_json::from_value(json!({
            "version": 2,
            "workerId": "w-retire",
            "pid": 0,
            "socketPath": dir.path().join("worker.sock"),
            "recoveryJournalPath": dir.path().join("recovery.jsonl"),
            "supervisorSocketPath": supervisor.options.socket_path,
            "authenticationToken": "token",
            "rootActiveSessionId": "w-retire",
            "createdAt": "2026-10-07T00:00:00Z",
            "updatedAt": "2026-10-07T00:00:00Z",
            "lifecycle": "ready",
            "createCommand": {},
            "consecutiveFailures": 0,
        }))
        .expect("descriptor");
        std::fs::create_dir(&descriptor_path).expect("blocked descriptor path");
        crate::descriptor::write_identity_pending(
            &descriptor_path,
            "moved-session",
            "moved.jsonl",
            "2026-10-07T00:00:01Z",
        )
        .expect("pending identity");
        let resident =
            ResidentWorker::new("w-retire".to_string(), descriptor, descriptor_path.clone());

        assert!(!supervisor.retire_worker_after_stop(&resident, false).await);
        assert!(descriptor_path.is_dir());
        assert!(crate::descriptor::read_identity_pending(&descriptor_path).is_some());

        std::fs::remove_dir(&descriptor_path).expect("unblock descriptor path");
        persist_worker(&descriptor_path, &*resident.descriptor.lock().await)
            .expect("descriptor persisted for retry");
        assert!(supervisor.retire_worker_after_stop(&resident, false).await);
        assert!(!descriptor_path.exists());
        assert!(crate::descriptor::read_identity_pending(&descriptor_path).is_none());
        assert!(supervisor.retire_worker_after_stop(&resident, false).await);
    }

    #[tokio::test]
    async fn a_live_worker_keeps_its_orphan_journal() {
        let dir = tempfile::tempdir().expect("temp dir");
        let supervisor = supervisor_in(dir.path());
        let orphan_path = supervisor.descriptor_dir.join("w-live.orphans.jsonl");
        std::fs::write(&orphan_path, "").expect("orphan journal");
        let descriptor: DaemonWorkerDescriptor = serde_json::from_value(json!({
            "version": 2,
            "workerId": "w-live",
            "pid": std::process::id(),
            "socketPath": "/tmp/w-live.sock",
            "recoveryJournalPath": "/tmp/w-live.recovery.jsonl",
            "orphanProcessJournalPath": orphan_path.to_string_lossy(),
            "supervisorSocketPath": supervisor.options.socket_path.to_string_lossy(),
            "authenticationToken": "token",
            "rootActiveSessionId": "w-live",
            "createdAt": "2026-10-07T00:00:00Z",
            "updatedAt": "2026-10-07T00:00:00Z",
            "lifecycle": "ready",
            "createCommand": {},
            "consecutiveFailures": 0,
        }))
        .expect("descriptor");
        let resident = ResidentWorker::new(
            "w-live".to_string(),
            descriptor,
            supervisor.descriptor_dir.join("w-live.json"),
        );
        supervisor.reap_dead_worker_orphans(&resident).await;
        assert_eq!(std::fs::read(orphan_path).unwrap(), b"");
    }

    #[tokio::test]
    async fn clean_shutdown_preserves_parked_review_journal_and_descriptor() {
        assert_parked_review_survives(b"").await;
    }

    #[tokio::test]
    async fn clean_shutdown_preserves_parked_review_before_torn_utf8_tail() {
        // The next append stops after the first byte of a two-byte UTF-8 character.
        assert_parked_review_survives(
            b"{\"activeSessionId\":\"w-parked\",\"sessionId\":\"sess-\xc3",
        )
        .await;
    }

    async fn assert_parked_review_survives(tail: &[u8]) {
        use std::io::Write;

        let dir = tempfile::tempdir().expect("temp dir");
        let supervisor = supervisor_in(dir.path());
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        let start_id = crate::lease::get_process_start_id(pid);
        child.wait().unwrap();

        let journal_path = supervisor.descriptor_dir.join("w-parked.recovery.jsonl");
        let parked = {
            let mut journal = WorkerRecoveryJournal::open(&journal_path).expect("open journal");
            let item = crate::journal::WorkerQueueItemRecord {
                message: "parked follow-up".to_string(),
                priority: None,
                preview: None,
                custom_message: None,
                queue_key: None,
                queue_visible: true,
                policy: "queued".to_string(),
                forced_batch: false,
                images: Vec::new(),
            };
            journal
                .record_queue_checkpoint_review(
                    "w-parked",
                    "sess-parked",
                    Some("/tmp/sess-parked.jsonl"),
                    /*busy*/ false,
                    "shutdown",
                    crate::worker::QueueLanes {
                        steering: Vec::new(),
                        follow_up: vec![item],
                        picked: None,
                    },
                    /*suspended*/ true,
                    /*recovery_review_required*/ true,
                )
                .expect("checkpoint parked review");
            journal
                .latest_queue_snapshot("w-parked")
                .expect("parked lanes")
        };
        std::fs::OpenOptions::new()
            .append(true)
            .open(&journal_path)
            .unwrap()
            .write_all(tail)
            .unwrap();
        let original = std::fs::read(&journal_path).unwrap();
        let session_file = dir.path().join("sess-parked.jsonl");
        std::fs::write(
            &session_file,
            "{\"type\":\"session\",\"version\":3,\"id\":\"sess-parked\",\"timestamp\":\"t\",\"cwd\":\"/tmp\"}\n",
        )
        .unwrap();
        let descriptor_path = supervisor.descriptor_dir.join("w-parked.json");
        let descriptor: DaemonWorkerDescriptor = serde_json::from_value(json!({
            "version": 2,
            "workerId": "w-parked",
            "pid": pid,
            "processStartId": start_id,
            "socketPath": supervisor.descriptor_dir.join("w-parked.sock").to_string_lossy(),
            "recoveryJournalPath": journal_path.to_string_lossy(),
            "supervisorSocketPath": supervisor.options.socket_path.to_string_lossy(),
            "authenticationToken": "tok-parked",
            "rootActiveSessionId": "w-parked",
            "sessionFile": session_file.to_string_lossy(),
            "createdAt": "2026-10-07T00:00:00Z",
            "updatedAt": "2026-10-07T00:00:00Z",
            "lifecycle": "ready",
            "createCommand": { "sessionPath": session_file.to_string_lossy(), "cwd": "/tmp" },
            "consecutiveFailures": 0,
            "stopRequestedAt": "2026-10-07T00:01:00Z",
            "archiveOnStop": false,
        }))
        .expect("descriptor");
        persist_worker(&descriptor_path, &descriptor).expect("persist descriptor");
        let resident =
            ResidentWorker::new("w-parked".to_string(), descriptor, descriptor_path.clone());

        assert!(
            !WorkerRecoveryJournal::read_interrupted(&journal_path),
            "parked work is not marked busy for automatic boot execution"
        );
        assert!(WorkerRecoveryJournal::read_retained_work(&journal_path).unwrap());
        assert!(
            !supervisor
                .retire_worker_after_stop(&resident, /*keep_interrupted_work*/ true)
                .await
        );
        assert!(
            journal_path.exists(),
            "parked journal must survive clean shutdown"
        );
        assert!(
            descriptor_path.exists(),
            "descriptor must survive for next-open reconnect"
        );
        let found = supervisor
            .find_dormant_retained_descriptor("/tmp", &session_file.to_string_lossy())
            .await
            .expect("next open finds dormant retained descriptor");
        assert_eq!(found.worker_id, "w-parked");
        assert_eq!(std::fs::read(&journal_path).unwrap(), original);
        let reopened = WorkerRecoveryJournal::open(Path::new(&found.recovery_journal_path))
            .expect("reopen retained journal");
        assert!(reopened.queue_review_required("w-parked"));
        assert_eq!(reopened.latest_queue_snapshot("w-parked"), Some(parked));
    }

    #[tokio::test]
    async fn idle_passivation_cancels_under_fence_when_worker_reports_new_queued_work() {
        let dir = tempfile::tempdir().expect("temp dir");
        let agent_dir = dir.path().join("agent");
        std::fs::create_dir_all(&agent_dir).unwrap();
        std::fs::write(
            agent_dir.join("settings.json"),
            r#"{"idleEvictionMinutes": 1}"#,
        )
        .unwrap();
        let supervisor = Arc::new(
            Supervisor::new(crate::supervisor::SupervisorOptions {
                socket_path: dir.path().join("sup.sock"),
                agent_dir,
            })
            .expect("supervisor"),
        );
        let descriptor_path = supervisor.descriptor_dir.join("w-raced.json");
        let descriptor: DaemonWorkerDescriptor = serde_json::from_value(json!({
            "version": 2,
            "workerId": "w-raced",
            "pid": std::process::id(),
            "socketPath": "/tmp/w-raced.sock",
            "recoveryJournalPath": "/tmp/w-raced.recovery.jsonl",
            "supervisorSocketPath": supervisor.options.socket_path.to_string_lossy(),
            "authenticationToken": "raced-token",
            "rootActiveSessionId": "w-raced",
            "createdAt": "2026-10-07T00:00:00Z",
            "updatedAt": "2026-10-07T00:00:00Z",
            "lifecycle": "ready",
            "createCommand": {},
            "consecutiveFailures": 0,
        }))
        .expect("descriptor");
        let resident = ResidentWorker::new("w-raced".to_string(), descriptor, descriptor_path);
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<crate::registry::WorkerRequest>(4);
        resident
            .install_command_channel(resident.begin_connection(), cmd_tx)
            .await;
        resident.transition(WorkerTransition::SessionReady);
        supervisor.registry.insert(Arc::clone(&resident)).await;

        let pump_resident = Arc::clone(&resident);
        tokio::spawn(async move {
            if let Some(req) = cmd_rx.recv().await {
                assert_eq!(req.command_type, "prepare_idle_passivation");
                if let Some(reply) = pump_resident.pending.lock().await.remove(&req.request_id) {
                    let _ = reply.send(crate::registry::WorkerReply::Typed(response_failure(
                        None,
                        "prepare_idle_passivation",
                        "Worker is no longer idle",
                        None,
                    )));
                }
            }
        });

        let mut meta = Map::new();
        meta.insert("expectedEventSequence".to_string(), json!(4));
        let resp = supervisor
            .handle_worker_idle_passivation_with_meta(
                "p-1",
                "worker_idle_passivation",
                "raced-token",
                Some(1),
                &meta,
            )
            .await;
        assert!(resp.success);
        assert!(
            supervisor.registry.get("w-raced").await.is_some(),
            "worker with newly admitted steer/follow-up must remain resident"
        );
        assert!(
            resident.descriptor.lock().await.stop_requested_at.is_none(),
            "cancelled passivation must not write a stop tombstone"
        );
    }

    #[tokio::test]
    async fn passivated_viewer_receives_wake_binding_notification_on_reopen() {
        let dir = tempfile::tempdir().expect("temp dir");
        let supervisor = supervisor_in(dir.path());
        let session_file = dir.path().join("wake.jsonl");
        std::fs::write(&session_file, "{}\n").unwrap();
        let session_file_str = session_file.to_string_lossy().to_string();

        supervisor.record_session_binding("w-old", Some("durable-1"), Some(&session_file_str));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let viewer =
            crate::supervisor::subscribers::ClientSubscriptions::new("conn-viewer".to_string(), tx);
        supervisor.track_client_subscription(&viewer);
        viewer.attach(&supervisor.session_subscribers, "w-old");

        // Passivation prunes the active event bucket for `w-old`.
        supervisor.session_subscribers.remove_session("w-old");
        assert_eq!(
            supervisor
                .session_subscribers
                .publish("w-old", &Arc::new(json!({ "type": "while-passivated" })))
                .delivered,
            0
        );

        // Waking the same durable session on `w-new` notifies and migrates the passive viewer.
        supervisor.record_session_binding("w-new", Some("durable-1"), Some(&session_file_str));
        let wake = rx.try_recv().expect("viewer receives session_binding wake");
        assert_eq!(wake["type"], json!("session_binding"));
        assert_eq!(wake["previousActiveSessionId"], json!("w-old"));
        assert_eq!(wake["activeSessionId"], json!("w-new"));
        assert!(viewer.contains("w-new"));
        assert!(!viewer.contains("w-old"));
    }
}
