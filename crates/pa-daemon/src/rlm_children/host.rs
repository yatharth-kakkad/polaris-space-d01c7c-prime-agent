//! The host adapter concern: the `RlmSubagentHost` wire surface
//! (`spawn`, `create_session`, `list_subagents`, `delete_subagent`,
//! `collect`, `rename`) over the supervisor's child-sessions registry,
//! with the spawn-admission helpers only this surface uses.
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt as _;
use pa_core::kernel::normalize_requested_rlm_subagent_session_name;
use pa_core::kernel::rlm_runtime::normalize_requested_rlm_root_session_name;
use pa_core::session_engine::agent_messaging::assert_direct_agent_message_target;
use pa_core::session_engine::rlm_host::{on_collect_delivery, RlmSpawnKind};

use super::retirement::{Retirement, RetirementEvent, RetirementIntent};
use super::run_state::{RunEvent, RunState, RunVerdict};
use super::{
    bail, clamp_child_thinking, create_default_rlm_subagent_session_name, json, now_ms,
    resolve_child_cwd, rlm_child_label, rlm_depth_limit_error, spawn_name_unavailable_error, Arc,
    ChildCloseReason, ChildObservationSource, ChildRecord, Context, DaemonCommand, Duration,
    Instant, Mutex, Path, RlmChildResult, RlmCreateSessionHandle, RlmCreateSessionRequest,
    RlmDeleteSubagentResult, RlmHostFuture, RlmSpawnHandle, RlmSpawnRequest, RlmSubagentEntry,
    RlmSubagentHost, SpawnNameReservationGuard, SupervisorChildSessions,
    SupervisorChildSessionsInner, Value, KILL_TIMEOUT_MS, RENAME_TIMEOUT_MS, STATE_TIMEOUT_MS,
};

const COLLECT_CONCURRENCY: usize = 8;
const ZERO_COLLECT_REFRESH_BUDGET: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
pub(super) enum PromptWait {
    Release,
    Admission,
}

impl PromptWait {
    fn satisfied(self, run: &RunState) -> bool {
        match self {
            Self::Release => run.prompt_released(),
            Self::Admission => run.prompt_admitted(),
        }
    }
}

pub(super) async fn wait_for_prompt_state(
    record: &Arc<Mutex<ChildRecord>>,
    wait_for: PromptWait,
    deadline: Option<Instant>,
) -> bool {
    loop {
        let signal = record.lock().await.run.notifier();
        let wake = signal.notified();
        tokio::pin!(wake);
        let _ = wake.as_mut().enable();
        {
            let record = record.lock().await;
            if wait_for.satisfied(&record.run) {
                return true;
            }
            let stopped = match wait_for {
                PromptWait::Release => false,
                PromptWait::Admission => {
                    !record.run.is_running()
                        || record.retirement.closed_by_parent()
                        || record.retirement.retiring()
                }
            };
            if stopped {
                return false;
            }
        }
        if let Some(deadline) = deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if tokio::time::timeout(remaining, wake).await.is_err() {
                return wait_for.satisfied(&record.lock().await.run);
            }
        } else {
            wake.await;
        }
    }
}

fn child_model_resolver<'a>(
    this: &'a SupervisorChildSessionsInner,
    identity: &'a super::ParentIdentity,
) -> crate::rlm_child_model::ChildModelResolver<'a> {
    crate::rlm_child_model::ChildModelResolver {
        agent_dir: &this.agent_dir,
        cwd: Path::new(identity.cwd.as_deref().unwrap_or("/")),
        parent: identity.model.as_deref(),
        session_id: identity.session_id.as_deref(),
        telemetry: Some(&this.model_refusal_telemetry),
    }
}

/// The `rlm.create_session` launch env (TS `createRlmRootSession`'s
/// minimal map: `collectDaemonLaunchEnv({ PATH })` plus the provider's
/// env API-key var plus `PRIME_TEAM_ID` for prime-inference), plus the
/// telemetry switch vars so the parent's opt-out carries over.
fn create_session_launch_env(
    model: &str,
    read_env: impl Fn(&str) -> Option<String>,
) -> std::collections::BTreeMap<String, String> {
    let mut env = std::collections::BTreeMap::new();
    for key in
        std::iter::once("PATH").chain(pa_core::session_engine::telemetry::TELEMETRY_SWITCH_VARS)
    {
        if let Some(value) = read_env(key) {
            env.insert(key.to_string(), value);
        }
    }
    let provider = model
        .split_once('/')
        .map_or(model, |(provider, _)| provider);
    if let Some(env_key) =
        pa_ai::env_api_keys::find_env_keys(provider).and_then(|keys| keys.first().cloned())
    {
        if let Some(value) = read_env(&env_key) {
            env.insert(env_key, value);
        }
    }
    if provider == "prime-inference" {
        if let Some(team) = read_env("PRIME_TEAM_ID") {
            env.insert("PRIME_TEAM_ID".to_string(), team);
        }
    }
    env
}

impl RlmSubagentHost for SupervisorChildSessions {
    fn spawn(&self, request: RlmSpawnRequest) -> RlmHostFuture<RlmSpawnHandle> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            let internal_model = request.internal_model()?;
            let identity = this.identity.lock().expect("identity lock").clone();
            // A refinement child spawns nothing: its children would be
            // ordinary sessions that can write the harness, and only the
            // refinement's parent commits harness edits.
            if identity.refine_child {
                bail!("A refinement child cannot spawn subagents; finish with the proposal as your final message.");
            }
            // The recursion budget bounds subagents only. A refinement
            // child is a one-shot refinement run owned by its parent, not a
            // worker of the tree: refusing it at the limit would lock
            // every depth-2 session (or any session with a lowered max
            // depth) out of `refine.run()` and the compaction-triggered
            // refinement, so the `refine_child` spawn never spends the budget.
            if request.kind != RlmSpawnKind::Refine && identity.rlm_depth >= identity.rlm_max_depth
            {
                bail!(rlm_depth_limit_error(
                    identity.rlm_depth,
                    identity.rlm_max_depth
                ));
            }
            let requested_name = normalize_requested_rlm_subagent_session_name(
                request.name.as_deref(),
                "rlm.spawn",
            )?;
            if let Some(name) = &requested_name {
                assert_direct_agent_message_target(name)?;
            }
            let child_id = format!("sub-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
            let name = requested_name.unwrap_or_else(|| {
                create_default_rlm_subagent_session_name(&request.prompt, &child_id)
            });
            // A requested name is reserved before the first await and held
            // until the admission settles, so parallel same-name spawns
            // cannot both register; a default name never reserves.
            let _reservation = request
                .name
                .is_some()
                .then(|| {
                    if !this.reserve_spawn_name(&name) {
                        return Err(spawn_name_unavailable_error(&name, identity.rlm_depth + 1));
                    }
                    Ok(SpawnNameReservationGuard {
                        inner: Arc::clone(&this),
                        name: name.clone(),
                    })
                })
                .transpose()?;
            let started = Instant::now();
            let admission = async {
                this.assert_name_available(&name, identity.rlm_depth + 1)
                    .await?;
                // The child's eventual working directory: the create
                // below runs it there, so the decision model resolves from
                // the same project-scoped settings the child's engine
                // reads (`SettingsManager::create(cwd, agent_dir)`), never
                // from the parent's cwd — the two can name different
                // `decisionModel` values.
                let cwd = resolve_child_cwd(
                    Path::new(identity.cwd.as_deref().unwrap_or("/")),
                    request.cwd.as_deref(),
                    "rlm.spawn",
                )?;
                // A decision child runs the settings decision model: the
                // spawn refuses with the same actionable message the
                // decision path serves while the setting is unset or
                // unresolvable, then resolves through the ordinary
                // child-model path so the allowlist still gates the selector.
                let resolver = child_model_resolver(&this, &identity);
                let mut selection = None;
                let model = match request.kind {
                    RlmSpawnKind::Decision => {
                        // The selector lookup loads settings synchronously
                        // (a lock with bounded retries), so it runs off the
                        // async executor — the same offload the allowlist
                        // loader below it makes.
                        let selector_cwd = cwd.clone();
                        let selector_agent_dir = this.agent_dir.clone();
                        let selector = tokio::task::spawn_blocking(move || {
                            pa_core::session_engine::decision_api::decision_model_selector(
                                &selector_cwd,
                                &selector_agent_dir,
                            )
                        })
                        .await
                        .context("the decision selector load task join failed")?
                        .map_err(anyhow::Error::msg)?;
                        resolver.resolve(Some(&selector), "spawn", "subagent").await?
                    }
                    RlmSpawnKind::Refine | RlmSpawnKind::PinnedFactory => {
                        resolver.resolve(internal_model, "spawn", "subagent").await?
                    }
                    RlmSpawnKind::Subagent => {
                        let mode = this
                            .subagent_model
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone();
                        let (model, source) = resolver
                            .subagent_with_selection(mode.as_deref(), &request.prompt)
                            .await?;
                        selection = Some(source);
                        model
                    }
                };
                let clamped_thinking = clamp_child_thinking(
                    &this.agent_dir,
                    request.thinking.as_deref().or(identity.thinking.as_deref()),
                    &model,
                );
                let thinking = clamped_thinking.as_deref();
                // The child's effort: the spawn override, else the parent's
                // resolved effort stepped down one rung. Subagent spawns
                // only — a refine child never spawns (its engine refuses),
                // so the layer's fan-out instructions would only mislead it.
                let subagent_effort = matches!(request.kind, RlmSpawnKind::Subagent | RlmSpawnKind::PinnedFactory)
                    .then(|| {
                        pa_types::ai::inherited_subagent_effort(
                            request.subagent_effort,
                            identity.subagent_effort,
                        )
                    })
                    .flatten();
                let child_dir = this.child_session_dir(&child_id, &identity)?;
                // Every spawned child — a decision child included —
                // presents the subagent runtime identity; the decision
                // flag rides the create command's `decisionChild` key
                // (the admission projects it onto the ledger edge).
                let mut runtime_metadata = json!({
                    // The refine child: its engine refuses harness writes and
                    // spawns, and its settle hands the proposal to the parent.
                    "kind": if request.kind == RlmSpawnKind::Refine { "refine" } else { "subagent" },
                    "rlmChildId": child_id,
                    "parentActiveSessionId": this.parent_active_session_id,
                    "rlmDepth": identity.rlm_depth + 1,
                    "createdAt": now_ms(),
                });
                // The admission's ledger spawn record reads the run tag back.
                if let Some(factory) = &request.factory {
                    runtime_metadata["factory"] = json!(factory);
                    // The child's create reads its output contract here,
                    // and a respawn replays it with the rest.
                    if let Some(contract) = &factory.contract {
                        runtime_metadata["factoryContract"] = contract.clone();
                    }
                }
                let created = this
                    .create_child(
                        &child_id,
                        Some(&name),
                        Some(&request.prompt),
                        identity.rlm_depth + 1,
                        &model,
                        thinking,
                        subagent_effort,
                        request.kind,
                        &cwd.to_string_lossy(),
                        &child_dir,
                        request.spawned_by_request_id.as_deref(),
                        Some(runtime_metadata),
                        &identity,
                        // TS runs `rlm.spawn` children in-process
                        // inside the parent worker, so they share its
                        // env; the Rust child is a separate worker
                        // process, so the spawn forwards the parent
                        // worker's env (filtered) instead.
                        Some(pa_types::daemon::launch_env::collect_process_launch_env()),
                    )
                    .await?;
                let record = ChildRecord {
                    rlm_child_id: child_id.clone(),
                    session_name: created.session_name.clone().unwrap_or_else(|| name.clone()),
                    active_session_id: created.active_session_id.clone(),
                    session_id: created.session_id.clone(),
                    session_dir: created.session_dir.clone(),
                    model: model.clone(),
                    label: rlm_child_label(&request.prompt),
                    started_at_ms: now_ms(),
                    run: RunState::held(),
                    decision_child: request.kind == RlmSpawnKind::Decision,
                    answer_preview: None,
                    answer_text: None,
                    answer_captured: false,
                    replied_since_task: false,
                    progress_note: None,
                    tool_use_count: None,
                    input_tokens: None,
                    output_tokens: None,
                    cost_usd: None,
                    live_observation: None,
                    direct_observation: Arc::new(Mutex::new(())),
                    notice_delivered: false,
                    active_collectors: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    factory: request.factory.is_some(),
                    factory_task_busy: None,
                    refine_child: request.kind == RlmSpawnKind::Refine,
                    retirement: Retirement::live(),
                    session_file: created.session_file.clone(),
                    last_emitted_status: None,
                    last_published_outcome: None,
                    outcome_publish_lock: std::sync::Arc::new(tokio::sync::Mutex::new(())),
                    rename_lock: std::sync::Arc::new(tokio::sync::Mutex::new(())),
                };
                let trace = record.diagnostics().zip(selection).map(|(log, source)| {
                    let registered = Instant::now();
                    let active = this.parent_turn.borrow().running;
                    log.spawned(&record, &identity, &source, started, active);
                    (log, registered)
                });
                let record = Arc::new(Mutex::new(record));
                this.children.lock().await.push(Arc::clone(&record));
                this.refresh_running().await;
                this.emit_child_update(&record).await;
                anyhow::Ok((
                    record,
                    created,
                    model,
                    thinking.map(str::to_string),
                    cwd.to_string_lossy().to_string(),
                    trace,
                ))
            }
            .await;
            let (record, created, model, resolved_thinking, resolved_cwd, trace) = admission?;
            this.emit_subagent_lifecycle(super::SubagentLifecycleEvent::Spawned {
                parent_active_session_id: this.parent_active_session_id.clone(),
                parent_session_id: identity.session_id.clone(),
                child_id: child_id.clone(),
                child_active_session_id: created.active_session_id.clone(),
                child_name: created.session_name.clone().unwrap_or_else(|| name.clone()),
                model: model.clone(),
                thinking: resolved_thinking,
                cwd: resolved_cwd,
            });
            // Return at registration; the detached sender owns prompt admission.
            let watcher_this = Arc::clone(&this);
            let watcher_record = Arc::clone(&record);
            // TS `spawnMessage`: the kickoff rides prompt admission as
            // the parent's `agent_message` row, so the child renders a
            // parent message and the model reads the
            // "[task from parent]" label.
            let prompt = request.prompt.as_str();
            let kickoff_content = format!("[task from parent]\n\n{prompt}");
            let kickoff_row_id = format!(
                "{}{child_id}",
                pa_core::session_engine::agent_messaging::SPAWN_KICKOFF_ID_PREFIX
            );
            let mut parent_endpoint = json!({
                "activeSessionId": this.parent_active_session_id,
            });
            if let Some(session_id) = &identity.session_id {
                parent_endpoint["sessionId"] = json!(session_id);
            }
            if let Some(name) = this
                .parent_session_name
                .lock()
                .expect("parent session name lock")
                .clone()
            {
                parent_endpoint["sessionName"] = json!(name);
            }
            let kickoff_row =
                pa_core::session_engine::agent_messaging::create_agent_session_message_row(
                    &pa_core::session_engine::agent_messaging::AgentSessionMessageRowPayload {
                        id: &kickoff_row_id,
                        prompt: &kickoff_content,
                        message: prompt,
                        from: &parent_endpoint,
                        from_relationship: Some(
                            pa_core::session_engine::agent_messaging::AgentFamilyRelationship::Parent,
                        ),
                        // TS `spawnMessage` carries no `target`.
                        target: None,
                        timestamp: now_ms(),
                    },
                );
            let child_active_session_id = created.active_session_id.clone();
            let child_session_file = created.session_file.clone();
            let child_log_id = child_id.clone();
            // An ordinary child can work as soon as it is registered. A parent
            // turn can span many tool calls, including work parallel to this child.
            // Keep the existing ordering for decision and factory tasks; refinement
            // waits for explicit release after its parent records the flight.
            let refine_child = request.kind == RlmSpawnKind::Refine;
            let ordinary = request.kind == RlmSpawnKind::Subagent && request.factory.is_none();
            let spawning_turn = if ordinary || refine_child {
                None
            } else {
                let turn = *this.parent_turn.borrow();
                turn.running.then_some(turn.completed)
            };
            tokio::spawn(async move {
                let _waiter_guard = super::WaiterGuard::enter(&watcher_this.active_waiters);
                if refine_child {
                    wait_for_prompt_state(&watcher_record, PromptWait::Release, None).await;
                } else if let Some(generation) = spawning_turn {
                    tokio::select! {
                        () = watcher_this.wait_turn_done(generation) => {}
                        _ = wait_for_prompt_state(
                            &watcher_record,
                            PromptWait::Release,
                            /*deadline*/ None,
                        ) => {}
                    }
                }
                // Share the rename/delete gate through prompt admission. A
                // delete that wins this gate must finish (or refuse its kill)
                // before a queued kickoff can reach the worker.
                let rename_lock = watcher_record.lock().await.rename_lock.clone();
                let prompt_guard = loop {
                    let signal = watcher_record.lock().await.run.notifier();
                    let wake = signal.notified();
                    tokio::pin!(wake);
                    let _ = wake.as_mut().enable();
                    let guard = rename_lock.lock().await;
                    let record = watcher_record.lock().await;
                    if record.retirement.closed_by_parent() {
                        return;
                    }
                    if !record.retirement.retiring() {
                        break guard;
                    }
                    // An interrupted delete still owns admission. A later
                    // refused kill wakes this sender and leaves it runnable.
                    drop(record);
                    drop(guard);
                    wake.await;
                };
                let sent = Instant::now();
                let mut outcome = "admitted";
                if let Err(error) = watcher_this
                    .prompt_child(
                        &child_active_session_id,
                        &kickoff_content,
                        Some(&kickoff_row),
                    )
                    .await
                {
                    // The route can fail ambiguously around a worker
                    // replacement. The durable session file arbitrates: a
                    // kickoff row in the file landed (re-sending would
                    // duplicate the first turn); one retry is safe.
                    let landed = session_file_carries_spawn_kickoff(
                        child_session_file.as_deref(),
                        &kickoff_row_id,
                    );
                    let retried = if landed {
                        outcome = "confirmedOnDisk";
                        Ok(())
                    } else {
                        outcome = "retried";
                        watcher_this
                            .prompt_child(
                                &child_active_session_id,
                                &kickoff_content,
                                Some(&kickoff_row),
                            )
                            .await
                    };
                    if let Err(retry_error) = retried {
                        drop(prompt_guard);
                        if let Some((log, registered)) = trace {
                            log.kickoff(registered, sent, "failed");
                        }
                        eprintln!(
                            "pa-daemon: RLM child task prompt failed for {child_log_id}: {error:#}; retry failed: {retry_error:#}"
                        );
                        let _ = watcher_this
                            .kill_child(&child_active_session_id, ChildCloseReason::Killed)
                            .await;
                        watcher_this
                            .settle_failed(&watcher_record, format!("{retry_error:#}"))
                            .await;
                        return;
                    }
                }
                // The worker accepted the task: from here an idle read is a
                // finished run, never the pre-prompt idle worker.
                watcher_record
                    .lock()
                    .await
                    .run
                    .apply(RunEvent::PromptAdmitted);
                drop(prompt_guard);
                if let Some((log, registered)) = trace {
                    log.kickoff(registered, sent, outcome);
                }
                watcher_this.watch_child_settle(&watcher_record).await;
            });
            Ok(RlmSpawnHandle {
                rlm_child_id: child_id,
                name,
                session_dir: created.session_dir,
                model,
            })
        })
    }

    fn create_session(
        &self,
        request: RlmCreateSessionRequest,
    ) -> RlmHostFuture<RlmCreateSessionHandle> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            let normalized_name = normalize_requested_rlm_root_session_name(
                request.name.as_deref(),
                "rlm.create_session",
            )?;
            if let Some(name) = &normalized_name {
                assert_direct_agent_message_target(name)?;
            }
            let identity = this.identity.lock().expect("identity lock").clone();
            if identity.rlm_depth != 0 {
                bail!("rlm.create_session is available only from a depth-0 session");
            }
            let model = child_model_resolver(&this, &identity)
                .resolve(
                    request.model.as_deref(),
                    "create_session",
                    "top-level session",
                )
                .await?;
            // A depth-0 resident session is created exactly like a client
            // `create`: the shared sessions dir and the requested cwd.
            let cwd = resolve_child_cwd(
                Path::new(identity.cwd.as_deref().unwrap_or("/")),
                request.cwd.as_deref(),
                "rlm.create_session",
            )?;
            let sessions_dir = crate::paths::sessions_dir(&this.agent_dir)?;
            std::fs::create_dir_all(&sessions_dir)
                .with_context(|| format!("create sessions dir {}", sessions_dir.display()))?;
            let clamped_thinking = clamp_child_thinking(
                &this.agent_dir,
                request.thinking.as_deref().or(identity.thinking.as_deref()),
                &model,
            );
            let thinking = clamped_thinking.as_deref();
            let created = this
                .launch_child(
                    "root",
                    normalized_name.as_deref(),
                    &request.prompt,
                    0,
                    &model,
                    thinking,
                    // A depth-0 resident session resolves its own effort:
                    // no inheritance, only the settings default.
                    None,
                    &cwd.to_string_lossy(),
                    &sessions_dir,
                    None,
                    &identity,
                    // The TS minimal map for a depth-0 root (the
                    // env-key heuristic is stated in the PR).
                    Some(create_session_launch_env(&model, |key| {
                        std::env::var(key).ok()
                    })),
                )
                .await?;
            // The TS create-path summary validation: a resident depth-0
            // session must never report another depth.
            if created.summary_rlm_depth.is_some_and(|depth| depth != 0) {
                bail!("Daemon supervisor returned an invalid depth-0 session summary");
            }
            Ok(RlmCreateSessionHandle {
                active_session_id: created.active_session_id.clone(),
                session_id: created
                    .session_id
                    .clone()
                    .unwrap_or_else(|| created.active_session_id.clone()),
                name: created
                    .session_name
                    .clone()
                    .unwrap_or_else(|| created.active_session_id.clone()),
                session_file: created.session_file.unwrap_or_default(),
                model,
            })
        })
    }

    fn active_subagent_count(&self) -> RlmHostFuture<usize> {
        let count = self.active_child_count();
        Box::pin(async move { Ok(count) })
    }

    fn list_subagents(&self) -> RlmHostFuture<Vec<RlmSubagentEntry>> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            let records = this.children.lock().await.clone();
            // The children's live note and tool count join from the
            // supervisor's pushed roster: one in-memory read, never a busy
            // child worker round trip. A failed read keeps the last values
            // each record observed; the settle watcher owns worker refreshes.
            let request_order = this
                .observation_requests
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(peers) = this.child_roster_rows(&records).await {
                for record in &records {
                    let (rlm_child_id, active_session_id) = {
                        let record = record.lock().await;
                        (
                            record.rlm_child_id.clone(),
                            record.active_session_id.clone(),
                        )
                    };
                    let live = peers
                        .iter()
                        .find(|row| {
                            row.get("rlmChildId").and_then(Value::as_str)
                                == Some(rlm_child_id.as_str())
                        })
                        .or_else(|| {
                            peers.iter().find(|row| {
                                row.get("activeSessionId").and_then(Value::as_str)
                                    == Some(active_session_id.as_str())
                            })
                        });
                    if let Some(live) = live {
                        this.observe_live_state(
                            record,
                            live,
                            request_order,
                            ChildObservationSource::Roster,
                        )
                        .await;
                    }
                }
            }
            let mut entries = Vec::with_capacity(records.len());
            for record in &records {
                // A roster read is a snapshot: the rows serve the records'
                // last observed state without another round trip.
                let record = record.lock().await;
                entries.push(SupervisorChildSessions::entry(&record));
            }
            Ok(entries)
        })
    }

    fn delete_subagent(&self, target: String) -> RlmHostFuture<RlmDeleteSubagentResult> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            // Selector errors surface unwrapped (the TS message is the
            // product surface); only the kill below gets a delete context.
            let record = match this.resolve_record(&target, "subagent").await {
                Ok(record) => record,
                Err(miss) => {
                    // Retirement is idempotent (the M5 class): a selector
                    // whose delete receipt already returned answers from
                    // the tombstone instead of erroring, so a re-delete of
                    // a settled child (an operator retire, the factory's
                    // cancel pass) never reports the slot as still held.
                    let matches = this
                        .deleted_children
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .values()
                        .filter(|deleted| deleted.matches(&target))
                        .cloned()
                        .collect::<Vec<_>>();
                    match matches.len() {
                        0 => return Err(miss),
                        1 => {
                            let deleted = &matches[0];
                            return Ok(RlmDeleteSubagentResult {
                                subagent: RlmSubagentEntry {
                                    rlm_child_id: deleted.rlm_child_id.clone(),
                                    active_session_id: Some(deleted.active_session_id.clone()),
                                    session_id: deleted.session_id.clone(),
                                    session_name: deleted.session_name.clone(),
                                    session_dir: deleted.session_dir.clone(),
                                    status: deleted.status,
                                    activity: None,
                                    tool_use_count: None,
                                    duration_ms: Some(
                                        now_ms().saturating_sub(deleted.started_at_ms),
                                    ),
                                    answer_preview: deleted.answer_preview.clone(),
                                    replied_since_task: None,
                                    progress_note: None,
                                    label: None,
                                    last_activity_at: Some(deleted.started_at_ms),
                                    activity_stale_ms: None,
                                },
                                outcome: Some("deleted"),
                            });
                        }
                        _ => bail!(
                            "RLM subagent selector \"{target}\" is ambiguous in the current parent session"
                        ),
                    }
                }
            };
            let rename_lock = record.lock().await.rename_lock.clone();
            let _rename_guard = rename_lock.lock().await;
            let already_terminated = record.lock().await.retirement.intent().is_some();
            let no_longer_matches = {
                let record = record.lock().await;
                (record.retirement.closed_by_parent() && !already_terminated)
                    || !record.matches(&target)
            };
            if no_longer_matches {
                bail!("No direct RLM subagent matches \"{target}\" in the current parent session");
            }
            let active_session_id = record.lock().await.active_session_id.clone();
            // Kill first: a failed kill keeps the child tracked; the
            // `rlmLedgerDelete` marker tells the supervisor this kill is a
            // delete, never a plain stop.
            let record_guard = record.lock().await;
            let command = DaemonCommand::Kill {
                id: None,
                active_session_id: active_session_id.clone(),
                rest: serde_json::Map::from_iter([
                    ("rlmLedgerDelete".to_string(), json!("user")),
                    ("rlmChildId".to_string(), json!(record_guard.rlm_child_id)),
                ]),
            };
            drop(record_guard);
            let was_running = {
                // A delete of a LIVE run must not let a settle watcher that
                // wakes inside the kill window append a clean
                // `child_returned` beside the cancel line. The gate is this
                // mark, not a fake settle: a fake settle would make the
                // watcher treat the live run as finished and exit, which a
                // failed kill would then strand (a live, unwatched child).
                // A settled child's delete records no cancel line, so it
                // leaves its return alone.
                let mut row = record.lock().await;
                let was_running = row.run.is_running();
                if was_running && row.retirement.apply(RetirementEvent::BeginDelete) {
                    row.run.notifier().notify_waiters();
                }
                was_running
            };
            if !already_terminated {
                if let Err(error) = this
                    .command(&command, KILL_TIMEOUT_MS)
                    .await
                    .with_context(|| format!("kill RLM child \"{target}\""))
                {
                    // The kill never landed: clear the mark so the
                    // still-live child stays watchable and a later cancel
                    // can still record the parent -> child edge.
                    let mut record = record.lock().await;
                    if record.retirement.apply(RetirementEvent::KillRefused) {
                        record.run.notifier().notify_waiters();
                    }
                    return Err(error);
                }
                record
                    .lock()
                    .await
                    .retirement
                    .apply(RetirementEvent::KillConfirmed(RetirementIntent::Delete {
                        was_running,
                    }));
            }
            this.finish_retirement(&record).await;
            let entry = {
                let record = record.lock().await;
                SupervisorChildSessions::entry(&record)
            };
            Ok(RlmDeleteSubagentResult {
                subagent: entry,
                outcome: Some("deleted"),
            })
        })
    }

    fn collect(
        &self,
        targets: Vec<String>,
        timeout_ms: u64,
        wait_any: bool,
    ) -> RlmHostFuture<Vec<RlmChildResult>> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            let budget = if timeout_ms == 0 {
                ZERO_COLLECT_REFRESH_BUDGET
            } else {
                Duration::from_millis(timeout_ms)
            };
            let deadline = tokio::time::Instant::now() + budget;
            let _waiter_guard = super::WaiterGuard::enter(&this.active_waiters);
            // Resolve targets outside the registry lock: `resolve_record`
            // takes it too, and the tokio mutex is not re-entrant.
            let mut records: Vec<Arc<Mutex<ChildRecord>>> = if targets.is_empty() {
                this.children.lock().await.clone()
            } else {
                Vec::with_capacity(targets.len())
            };
            // A target whose delete receipt already returned resolves
            // to its settled cancelled envelope; unknown
            // selectors keep erroring (a respawned freed name wins first).
            let mut deleted_results = Vec::new();
            let mut collected = Vec::new();
            let mut fresh_deletion = false;
            for target in &targets {
                let record = match this.resolve_record(target, "child").await {
                    Ok(record) => record,
                    Err(miss) => {
                        let matches = this
                            .deleted_children
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .values()
                            .filter(|deleted| deleted.matches(target))
                            .cloned()
                            .collect::<Vec<_>>();
                        match matches.len() {
                            0 => return Err(miss),
                            1 => {
                                let deleted = &matches[0];
                                deleted_results.push(SupervisorChildSessions::deleted_collect_result(deleted));
                                fresh_deletion |= !deleted.collected_settled.load(Ordering::SeqCst);
                                collected.push((
                                    Arc::clone(&deleted.collected_settled),
                                    deleted.diagnostics.clone(),
                                    true,
                                ));
                            }
                            _ => bail!(
                                "RLM child selector \"{target}\" is ambiguous in the current parent session"
                            ),
                        }
                        continue;
                    }
                };
                records.push(record);
            }
            let mut reported = Vec::new();
            let mut collector_guards = Vec::new();
            if timeout_ms > 0 {
                // Resolve every selector before this point, then release the
                // selected live prompts as one batch before waiting on a child.
                for record in &records {
                    let mut record = record.lock().await;
                    // Cancellation while acquiring the next lock must release this hold.
                    let mut guard = super::WaiterGuard::enter(&record.active_collectors);
                    guard.notify_on_release = Some(record.run.notifier());
                    collector_guards.push(guard);
                    // Freeze the reported generations for this waiter. A concurrent
                    // collect cannot consume a settlement that arrives while we wait.
                    if wait_any {
                        let flag = &record.run.collected_settled;
                        reported.push(flag.load(Ordering::SeqCst).then(|| Arc::clone(flag)));
                    }
                    if record.run.is_running()
                        && !record.retirement.closed_by_parent()
                        && !record.retirement.retiring()
                    {
                        record.run.apply(RunEvent::ReleasePrompt);
                    }
                }
            }
            let wait_for_any = wait_any && timeout_ms > 0;
            let mut reads = vec![CollectRead::Unobserved; records.len()];
            if wait_for_any {
                // Nothing selected can ever settle: the selected set is
                // fixed at entry (a later spawn cannot join it), so an
                // empty selection answers its empty snapshot at once
                // instead of parking on the settle barrier for the whole
                // timeout.
                if records.is_empty() && deleted_results.is_empty() {
                    return Ok(Vec::new());
                }
                // The first uncollected settlement wins: every admitted child already
                // has a settle watcher (`watch_child_settle` in
                // lifecycle.rs) that refreshes the worker, applies the
                // settle, and fires `settle_notify`, so this loop only
                // parks on the barrier and re-checks the cached
                // settlement — it never polls the workers itself. The
                // barrier arms BEFORE each re-check, so a settlement
                // landing mid-recheck still wakes the parked wait. A row
                // whose settle raced the answer capture answers with its
                // cached snapshot; a later collect retries missing answers.
                while !fresh_deletion && !selected_collect_ready(&records, &reported).await {
                    let notified = this.settle_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if selected_collect_ready(&records, &reported).await {
                        break;
                    }
                    if deadline <= tokio::time::Instant::now() {
                        break;
                    }
                    let _ = tokio::time::timeout_at(deadline, notified.as_mut()).await;
                }
            } else {
                // Give every readable child a turn before any admission or idle wait.
                // Cached ordinary answers don't need a slot or a share of the budget.
                let sessions = this.as_ref();
                let mut readable = Vec::new();
                for (record, read) in records.iter().zip(&mut reads) {
                    let child = record.lock().await;
                    if !child.run.prompt_admitted() {
                        *read = CollectRead::PendingAdmission;
                    } else if child.run.is_running() || !child.answer_captured || child.factory {
                        readable.push((record, read));
                    }
                }
                let batches = readable.len().div_ceil(COLLECT_CONCURRENCY);
                let snapshots = futures::stream::iter(readable.into_iter().enumerate())
                    .for_each_concurrent(
                        COLLECT_CONCURRENCY,
                        |(index, (record, read))| async move {
                            let now = tokio::time::Instant::now();
                            let left = batches - index / COLLECT_CONCURRENCY;
                            let share = deadline.saturating_duration_since(now)
                                / u32::try_from(left).unwrap_or(u32::MAX);
                            refresh_for_collect(sessions, record, now + share, read).await;
                        },
                    );
                let _ = tokio::time::timeout_at(deadline, snapshots).await;

                if timeout_ms > 0 && tokio::time::Instant::now() < deadline {
                    let waits = futures::stream::iter(records.iter().zip(&mut reads))
                        .for_each_concurrent(COLLECT_CONCURRENCY, |(record, read)| async move {
                            if *read == CollectRead::PendingAdmission {
                                if !wait_for_prompt_state(
                                    record,
                                    PromptWait::Admission,
                                    Some(deadline.into_std()),
                                )
                                .await
                                {
                                    return;
                                }
                                refresh_for_collect(sessions, record, deadline, read).await;
                            }
                            let active_session_id = {
                                let record = record.lock().await;
                                if !record.run.is_running() {
                                    return;
                                }
                                record.active_session_id.clone()
                            };
                            let remaining =
                                deadline.saturating_duration_since(tokio::time::Instant::now());
                            sessions.wait_for_child(&active_session_id, remaining).await;
                            refresh_for_collect(sessions, record, deadline, read).await;
                        });
                    let _ = tokio::time::timeout_at(deadline, waits).await;
                }
            }
            // Publish observations only once the whole snapshot can be returned.
            let board_counts = this.board_contributions().await;
            let mut results = Vec::with_capacity(records.len() + deleted_results.len());
            let mut completions = Vec::new();
            let mut errors = Vec::new();
            for (record, read) in records.iter().zip(reads) {
                let mut record = record.lock().await;
                let posts = board_counts
                    .as_ref()
                    .zip(record.session_id.as_deref())
                    .map(|(counts, id)| counts.get(id).copied().unwrap_or(0));
                let mut result = SupervisorChildSessions::collect_result(&record, posts);
                if !wait_for_any && read != CollectRead::Observed {
                    // A timed-out read cannot confirm a previous idle observation.
                    // Do not clear a concurrent observer's update on the shared record.
                    result.factory_task_busy = None;
                }
                if result.settled {
                    if !record.notice_delivered
                        && !record.refine_child
                        && matches!(record.run.verdict(), Some(RunVerdict::Error(_)))
                        && result
                            .error
                            .as_deref()
                            .is_some_and(|text| !text.trim().is_empty())
                    {
                        let flag = record
                            .run
                            .received_error
                            .get_or_insert_with(|| Arc::new(AtomicBool::new(false)));
                        if !flag.load(Ordering::Acquire) {
                            errors.push(Arc::clone(flag));
                        }
                    }
                    // Bind the trusted, uncapped answer to this exact snapshot.
                    // A later run or a late answer cannot qualify this reply.
                    if let Some(completion) = record.run.completion.as_ref().filter(|completion| {
                        !completion.delivered()
                            && completion.child_id() == result.rlm_child_id
                            && matches!(record.run.verdict(), Some(RunVerdict::Done))
                            && !record.factory
                            && !record.refine_child
                            && !record.decision_child
                            && !record.replied_since_task
                            && !record.retirement.retiring()
                            && !record.retirement.closed_by_parent()
                            && result
                                .answer_text
                                .as_deref()
                                .is_some_and(|text| !text.trim().is_empty())
                    }) {
                        completions.push(completion.clone());
                    }
                    collected.push((
                        Arc::clone(&record.run.collected_settled),
                        record.diagnostics(),
                        false,
                    ));
                }
                results.push(result);
            }
            results.extend(deleted_results);
            let settled_results: Vec<RlmChildResult> = results
                .iter()
                .filter(|result| result.settled)
                .cloned()
                .collect();
            if !settled_results.is_empty() {
                let parent_session_id = this
                    .identity
                    .lock()
                    .expect("identity lock")
                    .session_id
                    .clone();
                this.emit_subagent_lifecycle(super::SubagentLifecycleEvent::Collected {
                    parent_active_session_id: this.parent_active_session_id.clone(),
                    parent_session_id,
                    results: settled_results,
                });
            }
            for (flag, log, deleted) in collected {
                if let (false, Some(log)) = (flag.swap(true, Ordering::SeqCst), log) {
                    log.collected(deleted);
                }
            }
            // The observation above drives wait_any, not notice delivery. Keep
            // every hold through the reply; dropping an unconfirmed callback
            // wakes the watchers without marking any completion delivered.
            if !completions.is_empty() || !errors.is_empty() {
                let sink = this
                    .collection_sink
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                on_collect_delivery(move || {
                    for error in errors {
                        error.store(true, Ordering::Release);
                    }
                    for completion in completions {
                        if let (true, Some(sink)) = (completion.mark_delivered(), &sink) {
                            sink(&completion);
                        }
                    }
                    drop(collector_guards);
                });
            }
            Ok(results)
        })
    }

    fn rename(&self, name: String, session_id: Option<String>) -> RlmHostFuture<String> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            // Resolve the target: the caller's own session (an absent
            // session id, its live active id, or its durable session id),
            // or one direct child by rlm child id, active id, or durable
            // session id ONLY — a child NAME never selects a rename
            // target (TS `renameAgentFamilySession`).
            let identity = this.identity.lock().expect("identity lock").clone();
            let self_target = match &session_id {
                None => true,
                Some(target) => {
                    target == &this.parent_active_session_id
                        || identity.session_id.as_deref() == Some(target.as_str())
                }
            };
            let (active_session_id, record) = if self_target {
                (this.parent_active_session_id.clone(), None)
            } else {
                let target = session_id.clone().unwrap_or_default();
                let mut by_ids = None;
                let mut by_name = false;
                {
                    let children = this.children.lock().await;
                    for candidate in children.iter() {
                        let record = candidate.lock().await;
                        if record.matches_id(&target) {
                            by_ids = Some(Arc::clone(candidate));
                            break;
                        }
                        if record.session_name == target {
                            by_name = true;
                        }
                    }
                }
                match by_ids {
                    Some(record) => {
                        let active_session_id = record.lock().await.active_session_id.clone();
                        (active_session_id, Some(record))
                    }
                    None if by_name => bail!(
                        "rlm.rename session_id \"{target}\" must be the full session id or a child handle, not a session name or id suffix"
                    ),
                    None => bail!(
                        "rlm.rename can only rename the current session or one of its direct children"
                    ),
                }
            };
            let name = if record.is_some() || identity.rlm_depth > 0 {
                normalize_requested_rlm_subagent_session_name(Some(&name), "rlm.rename")?
                    .context("rlm.rename requires a name")?
            } else {
                normalize_requested_rlm_root_session_name(Some(&name), "rlm.rename")?
                    .context("rlm.rename requires a name")?
            };
            assert_direct_agent_message_target(&name)?;
            // Serialize the daemon command and parent-side record update
            // against another rename or delete of this child.
            let rename_lock = if let Some(record) = &record {
                Some(record.lock().await.rename_lock.clone())
            } else {
                None
            };
            let _rename_guard = if let Some(lock) = &rename_lock {
                Some(lock.lock().await)
            } else {
                None
            };
            if let Some(record) = &record {
                if record.lock().await.retirement.closed_by_parent() {
                    bail!(
                        "rlm.rename can only rename the current session or one of its direct children"
                    );
                }
            }
            // The rename itself is daemon-owned: the supervisor's live
            // rename route reserves the name, asserts sibling uniqueness
            // across the family, and appends the child's RLM ledger
            // rename. `renamedBy: parent` marks the parent-directed
            // rename so the renamed session's transcript notice names it.
            // The child may be passivated — or a prior wake may have
            // re-keyed its roster row past the record's spawn-time id —
            // so the rename rides the same durable-selector wake retry
            // the child prompts use (the record keeps the spawn-time
            // routing id; only its durable session id still names a
            // passivated child).
            let renamed_by = record.as_ref().map(|_| {
                pa_core::session_engine::agent_messaging::AgentFamilyRelationship::Parent
                    .as_str()
                    .to_string()
            });
            let make_command = |selector: &str| DaemonCommand::Rename {
                id: None,
                active_session_id: selector.to_string(),
                name: name.clone(),
                renamed_by: renamed_by.clone(),
                rest: serde_json::Map::default(),
            };
            this.command_with_durable_wake(
                make_command,
                &active_session_id,
                RENAME_TIMEOUT_MS,
                &format!("rename session \"{active_session_id}\""),
            )
            .await?;
            // A parent-directed rename updates the parent-side record so
            // the roster row, collect/delete selectors, and the parent's
            // name-availability check all stop matching the old name.
            if let Some(record) = record {
                record.lock().await.session_name = name.clone();
            }
            Ok(name)
        })
    }

    /// The session's own worker answers, image payloads left out.
    fn session_messages(&self, start: i64, limit: u64, roles: Vec<String>) -> RlmHostFuture<Value> {
        let this = Arc::clone(&self.inner);
        Box::pin(async move {
            let command = DaemonCommand::GetSessionMessages {
                id: None,
                active_session_id: this.parent_active_session_id.clone(),
                start,
                limit,
                roles,
                session_file: None,
                rest: serde_json::Map::default(),
            };
            this.command(&command, STATE_TIMEOUT_MS).await
        })
    }
}

/// Whether the child's durable session file already carries the spawn
/// kickoff row (`agent_message` custom row with `details.id` =
/// `spawn:<child id>`). The session file is the record a worker
/// replacement replays from, so it arbitrates an ambiguous prompt-route
/// failure: a row in the file was durably processed by the dead worker (a
/// re-send would duplicate the first turn), a missing row provably never
/// landed.
fn session_file_carries_spawn_kickoff(session_file: Option<&str>, spawn_row_id: &str) -> bool {
    let Some(path) = session_file.filter(|path| !path.is_empty()) else {
        return false;
    };
    let Ok(content) = std::fs::read_to_string(path) else {
        return false;
    };
    content
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .any(|entry| {
            entry.get("type").and_then(Value::as_str) == Some("custom_message")
                && entry.get("customType").and_then(Value::as_str)
                    == Some(pa_core::session_engine::agent_messaging::AGENT_MESSAGE_CUSTOM_TYPE)
                && entry.pointer("/details/id").and_then(Value::as_str) == Some(spawn_row_id)
        })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CollectRead {
    PendingAdmission,
    Unobserved,
    Observed,
}

async fn refresh_for_collect(
    sessions: &SupervisorChildSessionsInner,
    record: &Arc<Mutex<ChildRecord>>,
    deadline: tokio::time::Instant,
    read: &mut CollectRead,
) {
    *read = CollectRead::Unobserved;
    if tokio::time::Instant::now() < deadline
        && tokio::time::timeout_at(deadline, sessions.refresh_record(record))
            .await
            .is_ok()
    {
        *read = CollectRead::Observed;
    }
}

/// A fresh settlement, or no selected child still running, answers the wait.
async fn selected_collect_ready(
    records: &[Arc<Mutex<ChildRecord>>],
    reported: &[Option<Arc<AtomicBool>>],
) -> bool {
    let mut any_running = false;
    for (record, prior) in records.iter().zip(reported) {
        let record = record.lock().await;
        if record.run.is_running() {
            any_running = true;
        } else if prior
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &record.run.collected_settled))
        {
            return true;
        }
    }
    !any_running
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{response_failure, response_success};
    use crate::rlm_children::{ParentIdentity, RlmChildIdentity};
    use pa_types::platform::transport::bind_transport;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;

    #[test]
    fn create_session_carries_the_parents_telemetry_opt_out() {
        let expected = BTreeMap::from([
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("DO_NOT_TRACK".to_string(), "1".to_string()),
            ("PI_OFFLINE".to_string(), "1".to_string()),
            ("PRIME_AGENT_TELEMETRY".to_string(), "0".to_string()),
        ]);
        let mut parent = expected.clone();
        parent.insert("UNRELATED".to_string(), "not forwarded".to_string());
        assert_eq!(
            create_session_launch_env("custom/custom", |key| parent.get(key).cloned()),
            expected
        );
    }

    #[tokio::test]
    async fn session_subagent_model_takes_precedence_over_enabled_tier_routing() {
        let router_hits = Arc::new(AtomicUsize::new(0));
        let router_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let router_addr = router_listener.local_addr().unwrap();
        let hits_clone = Arc::clone(&router_hits);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = router_listener.accept().await {
                hits_clone.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0_u8; 4096];
                let _ = stream.read(&mut buf).await;
                let sse = concat!(
                    r#"data: {"id":"1","object":"chat.completion.chunk","#,
                    r#""choices":[{"index":0,"delta":{"role":"assistant","#,
                    r#""content":"{\"tier\":\"low\",\"model\":\"testroute/routed-low\"}"},"#,
                    r#""finish_reason":"stop"}]}"#,
                    "\n\n",
                    "data: [DONE]\n\n"
                );
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = stream.write_all(reply.as_bytes()).await;
            }
        });

        let env = tempfile::tempdir().unwrap();
        let agent_dir = env.path().join("agent");
        let cwd = env.path().join("work");
        std::fs::create_dir_all(&agent_dir).unwrap();
        std::fs::create_dir_all(&cwd).unwrap();
        let models_json = json!({
            "providers": {
                "testroute": {
                    "baseUrl": format!("http://{router_addr}"),
                    "apiKey": "test-route-key",
                    "api": "openai-completions",
                    "models": [
                        { "id": "parent-model", "name": "Parent", "reasoning": true, "contextWindow": 200_000 },
                        { "id": "sub-default", "name": "Sub Default", "reasoning": true, "contextWindow": 128_000 },
                        { "id": "routed-low", "name": "Routed Low", "reasoning": false, "contextWindow": 128_000 },
                        { "id": "router-model", "name": "Router", "reasoning": false, "contextWindow": 128_000 }
                    ]
                }
            }
        });
        std::fs::write(agent_dir.join("models.json"), models_json.to_string()).unwrap();
        std::fs::write(
            agent_dir.join("settings.json"),
            json!({
                "subagentRouting": {
                    "enabled": true,
                    "routerModel": "testroute/router-model",
                    "tiers": { "low": ["testroute/routed-low"] }
                }
            })
            .to_string(),
        )
        .unwrap();

        let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
        let sock_dir = crate::test_support::restricted_temp_dir();
        let socket = sock_dir.path().join("supervisor.sock");
        let listener = bind_transport(&socket).await.unwrap();
        tokio::spawn(async move {
            let _sock_dir = sock_dir;
            while let Ok(stream) = listener.accept().await {
                let seen_tx = seen_tx.clone();
                tokio::spawn(async move {
                    let (reader, mut writer) = stream.split();
                    let mut reader = BufReader::new(reader);
                    writer
                        .write_all(
                            b"{\"type\":\"daemon_hello\",\"protocol\":{\"name\":\"prime-agent.daemon\",\"version\":7}}\n",
                        )
                        .await
                        .unwrap();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap() == 0 {
                            return;
                        }
                        let value: Value = serde_json::from_str(line.trim()).unwrap();
                        let id = value["id"].as_str().unwrap_or_default().to_string();
                        let command = value["command"].clone();
                        let command_type = command["type"].as_str().unwrap_or_default();
                        let response = match command_type {
                            "create" => {
                                let _ = seen_tx.send(command.clone());
                                let session_name = command["name"].as_str().unwrap_or_default();
                                response_success(
                                    Some(&id),
                                    command_type,
                                    Some(json!({
                                        "activeSessionId": format!("child-live-{session_name}"),
                                        "sessionId": format!("child-file-{session_name}"),
                                        "sessionFile": format!("/tmp/{session_name}.jsonl"),
                                        "sessionName": session_name,
                                    })),
                                )
                            }
                            "prompt" | "wait_for_idle" | "kill" => {
                                response_success(Some(&id), command_type, None)
                            }
                            "get_state" => response_success(
                                Some(&id),
                                command_type,
                                Some(json!({
                                    "isStreaming": false,
                                    "sessionActions": { "queuedCount": 0 },
                                })),
                            ),
                            other => response_failure(Some(&id), other, "unexpected command", None),
                        };
                        let mut out = serde_json::to_string(&response).unwrap();
                        out.push('\n');
                        if writer.write_all(out.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });

        let link = Arc::new(crate::supervisor_link::SupervisorLink::new(socket));
        let sessions = SupervisorChildSessions::new(
            link,
            agent_dir.clone(),
            "parent-live".to_string(),
            Arc::new(crate::model_allowlist::ModelRefusalTelemetry::new(
                agent_dir, /*telemetry_disabled*/ true,
            )),
            String::new(),
        );
        sessions.set_identity(ParentIdentity {
            model: Some("testroute/parent-model".to_string()),
            cwd: Some(cwd.to_string_lossy().to_string()),
            ..ParentIdentity::with_default_depth()
        });
        sessions.set_subagent_model(Some("testroute/sub-default".to_string()));

        // Explicit session subagent_model takes precedence over enabled global tier routing.
        sessions
            .spawn(RlmSpawnRequest {
                prompt: "inspect workspace".to_string(),
                name: Some("worker-session-override".to_string()),
                model: None,
                thinking: None,
                subagent_effort: None,
                kind: RlmSpawnKind::Subagent,
                cwd: None,
                spawned_by_request_id: None,
                factory: None,
            })
            .await
            .expect("spawn with session subagent_model");
        let created = seen_rx.recv().await.expect("create command");
        assert_eq!(created["config"]["provider"], json!("testroute"));
        assert_eq!(created["config"]["model"], json!("sub-default"));
        assert_eq!(router_hits.load(Ordering::SeqCst), 0);

        // Clearing session subagent_model allows enabled global tier routing to run.
        sessions.set_subagent_model(None);
        sessions
            .spawn(RlmSpawnRequest {
                prompt: "inspect workspace".to_string(),
                name: Some("worker-tier-routed".to_string()),
                model: None,
                thinking: None,
                subagent_effort: None,
                kind: RlmSpawnKind::Subagent,
                cwd: None,
                spawned_by_request_id: None,
                factory: None,
            })
            .await
            .expect("spawn with global tier routing");
        let routed_create = seen_rx.recv().await.expect("routed create command");
        assert_eq!(routed_create["config"]["provider"], json!("testroute"));
        assert_eq!(routed_create["config"]["model"], json!("routed-low"));
        assert_eq!(router_hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn zero_timeout_collect_gathers_running_children_concurrently_once() {
        let state_calls = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(2));

        let sock_dir = crate::test_support::restricted_temp_dir();
        let socket = sock_dir.path().join("supervisor.sock");
        let listener = bind_transport(&socket).await.unwrap();
        let calls_srv = Arc::clone(&state_calls);
        let inflight_srv = Arc::clone(&in_flight);
        let max_srv = Arc::clone(&max_in_flight);
        let barrier_srv = Arc::clone(&barrier);
        tokio::spawn(async move {
            let _sock_dir = sock_dir;
            while let Ok(stream) = listener.accept().await {
                let calls = Arc::clone(&calls_srv);
                let active_requests = Arc::clone(&inflight_srv);
                let max_seen = Arc::clone(&max_srv);
                let barrier = Arc::clone(&barrier_srv);
                tokio::spawn(async move {
                    let (reader, mut writer) = stream.split();
                    let mut reader = BufReader::new(reader);
                    writer
                        .write_all(
                            b"{\"type\":\"daemon_hello\",\"protocol\":{\"name\":\"prime-agent.daemon\",\"version\":7}}\n",
                        )
                        .await
                        .unwrap();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap() == 0 {
                            return;
                        }
                        let value: Value = serde_json::from_str(line.trim()).unwrap();
                        let id = value["id"].as_str().unwrap_or_default().to_string();
                        let command = value["command"].clone();
                        let command_type = command["type"].as_str().unwrap_or_default();
                        let response = if command_type == "get_state" {
                            calls.fetch_add(1, Ordering::SeqCst);
                            let cur = active_requests.fetch_add(1, Ordering::SeqCst) + 1;
                            max_seen.fetch_max(cur, Ordering::SeqCst);
                            barrier.wait().await;
                            active_requests.fetch_sub(1, Ordering::SeqCst);
                            response_success(
                                Some(&id),
                                command_type,
                                Some(json!({
                                    "isStreaming": true,
                                    "sessionActions": { "queuedCount": 0 },
                                })),
                            )
                        } else {
                            response_failure(Some(&id), command_type, "unexpected command", None)
                        };
                        let mut out = serde_json::to_string(&response).unwrap();
                        out.push('\n');
                        if writer.write_all(out.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });

        let env = tempfile::tempdir().unwrap();
        let link = Arc::new(crate::supervisor_link::SupervisorLink::new(socket));
        let sessions = SupervisorChildSessions::new(
            link,
            env.path().to_path_buf(),
            "parent-live".to_string(),
            Arc::new(crate::model_allowlist::ModelRefusalTelemetry::new(
                env.path().to_path_buf(),
                /*telemetry_disabled*/ true,
            )),
            String::new(),
        );
        for idx in 0..2 {
            sessions
                .push_test_child(RlmChildIdentity {
                    rlm_child_id: format!("sub-c{idx}"),
                    active_session_id: format!("child-live-{idx}"),
                    session_id: Some(format!("child-session-{idx}")),
                    session_name: format!("worker-{idx}"),
                })
                .await;
        }
        // Also seed a third already-settled child with captured answer: zero-timeout collect
        // must serve its cached snapshot without polling `get_state`.
        sessions
            .push_test_child(RlmChildIdentity {
                rlm_child_id: "sub-settled".to_string(),
                active_session_id: "child-live-settled".to_string(),
                session_id: Some("child-session-settled".to_string()),
                session_name: "worker-settled".to_string(),
            })
            .await;
        {
            let children = sessions.inner.children.lock().await;
            let mut settled = children[2].lock().await;
            settled.run.apply(RunEvent::IdleRead {
                final_turn_error: None,
            });
            settled.answer_preview = Some("cached answer".to_string());
            settled.answer_text = Some("cached answer".to_string());
            settled.answer_captured = true;
        }

        let results = tokio::time::timeout(
            Duration::from_secs(3),
            sessions.collect(Vec::new(), 0, /*wait_any*/ false),
        )
        .await
        .expect("concurrent zero-timeout collect unblocks two-party barrier")
        .expect("collect succeeds");
        assert_eq!(results.len(), 3);
        assert_eq!(state_calls.load(Ordering::SeqCst), 2);
        assert!(max_in_flight.load(Ordering::SeqCst) >= 2);
        assert_eq!(results[2].status, "done");
        assert_eq!(results[2].answer_preview.as_deref(), Some("cached answer"));
    }
}
