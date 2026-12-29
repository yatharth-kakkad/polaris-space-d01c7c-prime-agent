//! Ordering and delivery for the session's existing verification ledger.
//! File notifications can race tool completion. Queue the paths synchronously;
//! the next receipt also drains them, under the same driver → session lock order.
use super::{
    result_views,
    runtime::{notify_verification_mutation, VerificationMutationHook},
};
use crate::kernel::shared::{host_handler, FileActivityCallback, HostRequestHandlers};
use crate::session::manager::SessionManager;
use crate::verification::{self, runs::Runs, VerificationDriver};
use pa_agent::types::{AfterToolCallContext, AfterToolCallResult, ToolResultContent};
use pa_types::ai::{is_python_tool_name, PYTHON_TOOL_NAME};
use pa_types::verification::PersistedVerificationState;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, MutexGuard, PoisonError,
};

#[derive(Default)]
pub(super) struct Activity {
    pub runs: Runs,
    // Keep each path's last (batch, position): the bounded passive watch
    // list takes the most recent edits, not the lexicographically last.
    writes: Mutex<HashMap<String, (u64, usize)>>,
    epoch: AtomicU64,
    // Python is sequential. A detached cell has already returned its tool
    // result and can subsequently report failures only.
    start: Mutex<Option<Started>>,
}

impl Activity {
    pub(super) fn start(&self) -> MutexGuard<'_, Option<Started>> {
        self.start.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(super) struct Started {
    pub(super) call: String,
    pub(super) builtin: bool,
    epoch: u64,
    pub(super) branch: uuid::Uuid,
}

#[derive(Clone)]
pub(super) struct Observer {
    pub activity: Arc<Activity>,
    pub driver: Arc<tokio::sync::Mutex<VerificationDriver>>,
    pub session: Arc<tokio::sync::Mutex<SessionManager>>,
    pub flag: Arc<AtomicBool>,
    pub hook: Arc<Mutex<Option<VerificationMutationHook>>>,
    pub telemetry: Option<pa_telemetry::TelemetryClient>,
}

impl Observer {
    pub fn file_activity(&self, upstream: Option<FileActivityCallback>) -> FileActivityCallback {
        let this = self.clone();
        Arc::new(move |change| {
            if !change.paths.is_empty() {
                this.activity.runs.observe_writes(&change.paths);
                let first = {
                    let mut pending = this
                        .activity
                        .writes
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let batch = this.activity.epoch.fetch_add(1, Ordering::Release);
                    let first = pending.is_empty();
                    for (position, path) in change.paths.iter().enumerate() {
                        pending.insert(path.clone(), (batch, position));
                    }
                    first
                };
                if first {
                    if let Ok(handle) = tokio::runtime::Handle::try_current() {
                        let observer = this.clone();
                        handle.spawn(async move {
                            if let Err(error) = observer.flush().await {
                                tracing::warn!(%error,"verification invalidation failed");
                            }
                        });
                    }
                }
            }
            if let Some(callback) = &upstream {
                callback(change);
            }
        })
    }

    fn publish(
        &self,
        update: PersistedVerificationState,
        action: pa_telemetry::VerificationAction,
    ) {
        if let Some(tel) = &self.telemetry {
            verification::telemetry_snapshot(action, None, None, update.state.as_ref()).track(tel);
        }
        notify_verification_mutation(&self.hook, update);
    }

    pub async fn flush(&self) -> anyhow::Result<()> {
        if self
            .activity
            .writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
        {
            return Ok(());
        }
        let patch = {
            let mut d = self.driver.lock().await;
            let mut s = self.session.lock().await;
            let mut changes: Vec<_> = self
                .activity
                .writes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .drain()
                .collect();
            if changes.is_empty() {
                return Ok(());
            }
            changes.sort_unstable_by_key(|(_, order)| *order);
            let paths: Vec<_> = changes.into_iter().map(|(path, _)| path).collect();
            let update = d.observe_file_writes(&paths, Some(&mut s))?;
            self.flag.store(d.has_attention_items(), Ordering::Relaxed);
            update
        };
        if let Some(p) = patch {
            self.publish(p, pa_telemetry::VerificationAction::Invalidate);
        }
        Ok(())
    }

    pub async fn refresh(&self) -> anyhow::Result<()> {
        self.flush().await?;
        if self.flag.load(Ordering::Relaxed) {
            if let Some(p) = verification::runs::refresh(&self.driver, &self.session).await? {
                self.publish(p, pa_telemetry::VerificationAction::Invalidate);
            }
        }
        Ok(())
    }

    pub fn register(&self, handlers: &mut HostRequestHandlers) {
        let data = Arc::clone(&self.activity);
        handlers.on_verify_exit = Some(Arc::new(move |exit| data.runs.observe_exit(exit)));
        let observer = self.clone();
        handlers.bind_late_checks = Some(Arc::new(move || {
            let owner = observer.clone();
            // The synchronous kernel reader must not wait on the async driver.
            // Tool starts have already captured their branch. Direct kernel
            // calls can only bind when a branch is immediately available.
            let branch = owner
                .activity
                .start()
                .as_ref()
                .filter(|s| s.builtin)
                .map(|s| s.branch)
                .or_else(|| owner.driver.try_lock().ok().map(|d| d.binding))?;
            Some(host_handler(move |payload| {
                let owner = owner.clone();
                async move {
                    let mut data = payload.data;
                    if let Some(commands) = data.get_mut("commands").map(Value::take) {
                        data["shellOutcomes"] = commands;
                    }
                    owner
                        .record(
                            "",
                            "detached check failed",
                            &data,
                            branch,
                            /*clean_start*/ None,
                        )
                        .await?;
                    Ok(Value::Null)
                }
            }))
        }));
        let session = Arc::clone(&self.session);
        handlers.register(
            "result_read",
            host_handler(move |payload| {
                let session = Arc::clone(&session);
                async move {
                    let input = &payload.data;
                    let start = input["start"]
                        .as_i64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| anyhow::anyhow!("Invalid result start"))?;
                    let limit = input["limit"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n <= crate::kernel::shared::DEFAULT_MAX_OUTPUT_CHARS)
                        .ok_or_else(|| anyhow::anyhow!("Invalid result limit"))?;
                    let s = session.lock().await;
                    let text = input["reference"]
                        .as_str()
                        .and_then(|reference| result_views::resolve(&s, reference))
                        .ok_or_else(|| {
                            anyhow::anyhow!("Result unavailable on this session branch")
                        })?;
                    Ok(json!({"text":text.chars().skip(start).take(limit).collect::<String>()}))
                }
            }),
        );
    }

    pub async fn starting(&self, call: String) {
        let branch = self.driver.lock().await.binding;
        let epoch = self.activity.epoch.load(Ordering::Acquire);
        *self.activity.start() = Some(Started {
            call,
            builtin: false,
            epoch,
            branch,
        });
    }

    pub async fn finish(
        &self,
        ctx: &AfterToolCallContext,
    ) -> anyhow::Result<Option<AfterToolCallResult>> {
        if !is_python_tool_name(&ctx.tool_call.name) {
            return Ok(None);
        }
        let Some(start) = self
            .activity
            .start()
            .take_if(|s| s.call == ctx.tool_call.id)
            .filter(|s| s.builtin)
        else {
            return Ok(None);
        };
        let data = &ctx.result.details;
        if !data["check"].is_object()
            && !data["shellOutcomes"].is_array()
            && !data["searchOutcome"].is_object()
        {
            return Ok(None);
        }
        let clean = !ctx.is_error && data["status"] == "ok" && data.get("detachedCellId").is_none();
        let output = if !clean || data["check"]["passed"] == false {
            ctx.result
                .content
                .iter()
                .find_map(|block| match block {
                    ToolResultContent::Text(text) => Some(text.text.as_str()),
                    _ => None,
                })
                .unwrap_or_default()
        } else {
            ""
        };
        let code = ctx.args["code"].as_str().unwrap_or_default();
        let scope = self
            .record(
                code,
                output,
                data,
                start.branch,
                clean.then_some(start.epoch),
            )
            .await?;
        if let Some(scope) = scope.filter(|_| ctx.tool_call.name == PYTHON_TOOL_NAME) {
            let mut details = data.clone();
            result_views::stamp(&scope, &ctx.tool_call.id, &mut details);
            if details.get("verifiedResult").is_some() {
                return Ok(Some(AfterToolCallResult {
                    details: Some(details),
                    ..Default::default()
                }));
            }
        }
        Ok(None)
    }

    // Admit presentation separately from verification credit. Both use
    // the same call, branch and write fences. A search never clears a check.
    async fn record(
        &self,
        code: &str,
        output: &str,
        data: &Value,
        branch: uuid::Uuid,
        clean_start: Option<u64>,
    ) -> anyhow::Result<Option<String>> {
        let epoch = self.activity.epoch.load(Ordering::Acquire);
        let commands = data["shellOutcomes"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let complete = clean_start.is_some()
            && data["commandsClipped"] != true
            && commands.len() <= 64
            && commands.iter().all(|v| {
                v["exitCode"]
                    .as_i64()
                    .is_some_and(|exit| exit == 0 || v["runner"] == true)
            });
        // An opaque shell after a runner may have modified files outside
        // Python's write guard. Don't credit that earlier run on later bytes.
        let last_other = commands.iter().rposition(|cmd| cmd["runner"] != true);
        let mut checks = Vec::new();
        let mut unsettled = HashSet::new();
        let mut has_runner = false;
        for (index, run) in commands.iter().enumerate() {
            if run["runner"] != true {
                continue;
            }
            has_runner = true;
            let Some(probe) = run["probe"]
                .as_str()
                .filter(|p| p.len() == 64 && p.bytes().all(|b| b.is_ascii_hexdigit()))
            else {
                continue;
            };
            let current =
                complete && run["fresh"] == true && last_other.is_none_or(|last| index > last);
            match run["exitCode"].as_i64() {
                Some(exit) if exit != 0 || current => {
                    checks.push(
                        json!({"probe":probe, "passed":exit == 0, "runner":true, "exitCode":exit}),
                    );
                }
                _ => {
                    unsettled.insert(probe);
                }
            }
        }
        // An assertion and a test command are independent. The old combined
        // verdict cannot tell which failed, so never turn it into a runner pass.
        let assertion = if has_runner {
            &data["assertionCheck"]
        } else {
            &data["check"]
        };
        if assertion["passed"] == false
            || (complete && clean_start == Some(epoch) && assertion["passed"] == true)
        {
            checks.push(assertion.clone());
        }
        if checks.is_empty() && unsettled.is_empty() {
            if !complete || clean_start != Some(epoch) || !data["searchOutcome"].is_object() {
                return Ok(None);
            }
            // Child sessions are read-only for the ledger but can still
            // project a complete search from their own retained history.
            self.flush().await?;
            let driver = self.driver.lock().await;
            let session = self.session.lock().await;
            return Ok((driver.binding == branch
                && self.activity.epoch.load(Ordering::Acquire) == epoch)
                .then(|| session.get_session_id().to_owned()));
        }
        self.flush().await?;
        let files = {
            let driver = self.driver.lock().await;
            if !driver.is_coordinator() || driver.binding != branch {
                return Ok(None);
            }
            driver.ambient_watches()
        };
        // Hash once per cell (not per command), off the async worker and
        // without a session lock. A read error denies credit, not failures.
        let digest = if checks.iter().any(|c| c["passed"] == true) {
            let cwd = self.session.lock().await.get_cwd().to_owned();
            verification::runs::hash_watches(cwd, files).await.ok()
        } else {
            None
        };
        let mut update;
        let mut scope = None;
        {
            let mut driver = self.driver.lock().await;
            if driver.binding != branch || !driver.is_coordinator() {
                return Ok(None);
            }
            let mut session = self.session.lock().await;
            // One cell commits one snapshot, even with several independent
            // failures. A pending repeat retires the old pass, not a failure.
            update = driver.stale_where(
                |item| {
                    verification::is_ambient(item)
                        && item
                            .probe_hash
                            .as_deref()
                            .is_some_and(|p| unsettled.contains(p))
                },
                None,
            )?;
            for mut check in checks {
                let passed = check["passed"] == true;
                if passed {
                    let Some(digest) = &digest else {
                        continue;
                    };
                    if self.activity.epoch.load(Ordering::Acquire) != epoch {
                        continue;
                    }
                    check["artifactDigest"] = json!(digest);
                }
                if let Some(change) = driver
                    .observe_repl_execution(code, output, &check, /*is_error*/ false, None)?
                {
                    update = Some(change);
                }
                if passed
                    && commands.len() == 1
                    && check["runner"] == true
                    && data["check"]["passed"] == true
                    && check["probe"]
                        .as_str()
                        .is_some_and(|probe| driver.passed_runner(probe))
                {
                    scope = Some(session.get_session_id().to_owned());
                }
            }
            if let Some(patch) = &update {
                VerificationDriver::persist(patch, &mut session)?;
            }
            self.flag
                .store(driver.has_attention_items(), Ordering::Relaxed);
        }
        if let Some(patch) = update {
            self.publish(patch, pa_telemetry::VerificationAction::Record);
        }
        Ok(scope)
    }
}
