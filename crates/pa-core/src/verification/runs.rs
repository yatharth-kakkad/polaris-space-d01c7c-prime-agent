//! Named checks have a single-use execution, separate from a report about a check.
//! The kernel reports the actual process exit (or callable completion) on its private
//! protocol. No host-request JSON, tool output, or model text can create that event.
use super::{
    is_ambient, now_ms, obligation_id, parse_scope, parse_watch_files, state_response,
    telemetry_snapshot, watches, ObligationStatus, PersistedVerificationState, SessionManager,
    VerificationDriver, VerificationHostOutcome, VerificationObligation,
};
use anyhow::{anyhow, ensure, Result};
use pa_telemetry::VerificationAction;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use tokio::sync::Mutex as AsyncMutex;
use uuid::Uuid;

pub(super) const WATCH_BASE: &str = "verificationCwd";

fn exact_probe(hash: &str) -> bool {
    hash.strip_prefix("cmd:")
        .or_else(|| hash.strip_prefix("py:"))
        .is_some_and(|digest| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()))
}

struct Run {
    branch: Uuid,
    contract: VerificationObligation,
    cwd: PathBuf,
    before: Option<String>,
    written: bool,
    exit: Option<Exit>,
}

enum Exit {
    Command { activity: String, code: i64 },
    Callable(bool),
    Invalid,
}

/// Registration is synchronous on the kernel reader before the matching
/// completion request can be dispatched. At most one ticket per obligation.
#[derive(Default)]
pub(crate) struct Runs(Mutex<HashMap<Uuid, Run>>);

fn checked_contract<'a>(
    driver: &'a VerificationDriver,
    payload: &Value,
) -> Result<&'a VerificationObligation> {
    ensure!(
        driver.is_coordinator,
        "Only the coordinator session can run checks."
    );
    let id = obligation_id(payload)?;
    let item = driver
        .state
        .as_ref()
        .and_then(|s| s.obligations.iter().find(|item| item.id == id))
        .ok_or_else(|| anyhow!("No active verification obligation {id:?}"))?;
    ensure!(
        !is_ambient(item) && item.status != ObligationStatus::Waived,
        "Not a runnable verification contract."
    );
    ensure!(
        item.probe_hash.is_some() && item.probe_hash.as_deref() == payload["probeHash"].as_str(),
        "Probe hash mismatch for {id:?}."
    );
    if let Some(scope) = payload.get("scope") {
        ensure!(
            parse_scope(scope.as_str())? == item.scope,
            "Verification scope mismatch for {id:?}."
        );
    }
    Ok(item)
}

pub(crate) async fn hash_watches(cwd: PathBuf, files: Vec<String>) -> Result<Option<String>> {
    if files.is_empty() {
        return Ok(None);
    }
    tokio::task::spawn_blocking(move || watches::digest(&cwd, &files)).await?
}

impl Runs {
    // A watched file may change and be restored before the second digest.
    // Do not lose a known write just because the final bytes match again.
    pub(crate) fn observe_writes(&self, paths: &[String]) {
        let mut runs = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for run in runs.values_mut() {
            run.written |= run
                .contract
                .watch_files
                .iter()
                .any(|w| paths.iter().any(|m| super::paths_match(w, m)));
        }
    }

    pub(crate) fn observe_exit(&self, data: &Value) {
        let Some(id) = data["runId"].as_str().and_then(|x| Uuid::parse_str(x).ok()) else {
            return;
        };
        let mut runs = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(run) = runs.get_mut(&id) else { return };
        let hash = run.contract.probe_hash.as_deref().unwrap_or_default();
        if let Some(cmd) = hash.strip_prefix("cmd:") {
            run.exit = Some(
                match (data["activityId"].as_str(), data["exitCode"].as_i64()) {
                    (Some(activity), Some(code))
                        if run.exit.is_none()
                            && data["commandDigest"] == cmd
                            && activity.len() == 32
                            && activity.bytes().all(|c| c.is_ascii_hexdigit()) =>
                    {
                        Exit::Command {
                            activity: activity.to_owned(),
                            code,
                        }
                    }
                    _ => Exit::Invalid,
                },
            );
        } else if hash.starts_with("py:") && data["probeHash"] == hash {
            run.exit = Some(if run.exit.is_some() {
                Exit::Invalid
            } else {
                Exit::Callable(
                    data["returned"] == true
                        && data["hadTraceback"] == false
                        && data["shellFailed"] == false,
                )
            });
        }
    }

    pub(crate) async fn begin(
        &self,
        raw: &Value,
        driver: &AsyncMutex<VerificationDriver>,
        session: &AsyncMutex<SessionManager>,
    ) -> Result<VerificationHostOutcome> {
        let (branch, mut contract) = {
            let d = driver.lock().await;
            (d.binding, checked_contract(&d, raw)?.clone())
        };
        let cwd = raw["cwd"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or_else(|| anyhow!("Expected the check's working directory."))?;
        let probe = contract.probe_hash.as_deref().unwrap_or_default();
        ensure!(
            exact_probe(probe),
            "This probe lacks an exact lock. Explicitly waive it and declare a new check."
        );
        ensure!(
            parse_watch_files(raw.get("watchFiles"))? == contract.watch_files,
            "The watched files changed before launch."
        );
        if let Some(base) = contract.rest.get(WATCH_BASE) {
            ensure!(
                base == &raw["cwd"],
                "The check's workspace changed. Re-run it in the original directory."
            );
        }
        let before = hash_watches(cwd.clone(), contract.watch_files.clone()).await?;
        let mut d = driver.lock().await;
        let mut s = session.lock().await;
        ensure!(
            d.binding == branch && checked_contract(&d, raw)? == &contract,
            "The verification contract changed before launch."
        );
        let mut mutation = None;
        // A cancelled or abandoned re-run must not leave the previous pass live.
        if contract.status == ObligationStatus::Passed || !contract.rest.contains_key(WATCH_BASE) {
            if contract.status == ObligationStatus::Passed {
                contract.status = ObligationStatus::Stale;
            }
            contract.rest.insert(WATCH_BASE.into(), raw["cwd"].clone());
            contract.updated_at = now_ms();
            let item = d
                .state
                .as_mut()
                .and_then(|state| state.obligations.iter_mut().find(|o| o.id == contract.id))
                .expect("checked contract");
            item.clone_from(&contract);
            mutation = Some(d.finalize_mutation(now_ms(), Some(&mut s))?);
        }
        d.touched_obligations.insert(contract.id.clone());
        let ticket = Uuid::new_v4();
        let mut runs = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        runs.retain(|_, r| r.branch == branch && r.contract.id != contract.id);
        runs.insert(
            ticket,
            Run {
                branch,
                contract,
                cwd,
                before,
                written: false,
                exit: None,
            },
        );
        Ok(VerificationHostOutcome {
            response: json!({"runId":ticket.to_string()}),
            mutation,
            telemetry: None,
        })
    }

    pub(crate) async fn complete(
        &self,
        raw: &Value,
        driver: &AsyncMutex<VerificationDriver>,
        session: &AsyncMutex<SessionManager>,
    ) -> Result<VerificationHostOutcome> {
        let ticket = raw["runId"]
            .as_str()
            .and_then(|key| Uuid::parse_str(key).ok())
            .ok_or_else(|| anyhow!("Missing verification run ID."))?;
        // Do not detach the run while hashing. A newer launch for this ID
        // must still be able to supersede it, even on an identical contract.
        let expired = || anyhow!("Expired or already used verification run.");
        let (cwd, files) = {
            let runs = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let run = runs.get(&ticket).ok_or_else(expired)?;
            (run.cwd.clone(), run.contract.watch_files.clone())
        };
        let after = hash_watches(cwd, files).await;
        let mut d = driver.lock().await;
        let mut s = session.lock().await;
        let run = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&ticket)
            .ok_or_else(expired)?;
        let unchanged = !run.written && matches!(&after, Ok(digest) if digest == &run.before);
        ensure!(
            d.binding == run.branch && checked_contract(&d, raw)? == &run.contract,
            "The verification contract changed during the check. Re-run it."
        );
        let measured = match &run.exit {
            Some(Exit::Command { activity, code }) => {
                *code == 0
                    && raw["activityId"].as_str() == Some(activity.as_str())
                    && raw["exitCode"].as_i64() == Some(*code)
            }
            Some(Exit::Callable(success)) => *success && raw["returned"] == true,
            _ => false,
        };
        let passed =
            measured && unchanged && raw["hadTraceback"] == false && raw["shellFailed"] == false;
        let note = if unchanged {
            match run.exit {
                Some(Exit::Command { code, .. }) => format!(
                    "exit {code}{}",
                    if passed || code != 0 {
                        ""
                    } else {
                        "; incomplete verification"
                    }
                ),
                Some(Exit::Callable(_)) if passed => "Python probe completed".into(),
                _ => raw["observation"]
                    .as_str()
                    .filter(|_| raw["hadTraceback"] == true)
                    .unwrap_or("Missing or unsuccessful execution evidence")
                    .to_string(),
            }
        } else {
            "Watched files changed or became unreadable during the check; rerun on the final revision.".to_string()
        };
        let receipt = json!({
            "id": run.contract.id,
            "probeHash": run.contract.probe_hash,
            "passed": passed,
            "observation": note,
            "artifactDigest": after.ok().flatten()
        });
        let mutation = d.record_execution(&receipt, Some(&mut s))?;
        let status = if passed {
            ObligationStatus::Passed
        } else {
            ObligationStatus::Failed
        };
        Ok(VerificationHostOutcome {
            response: state_response(&d)?,
            mutation: Some(mutation),
            telemetry: Some(telemetry_snapshot(
                VerificationAction::Record,
                Some(status.as_str()),
                Some(run.contract.scope.as_str()),
                d.state.as_ref(),
            )),
        })
    }
}

/// Old positive reports without an execution binding are historical, not proof.
/// This also runs on a child's read-only copy, never with the parent ledger locked.
pub(super) fn current_receipt(item: &VerificationObligation, base: &std::path::Path) -> bool {
    let cwd = if is_ambient(item) {
        if !base.is_absolute()
            && item
                .watch_files
                .iter()
                .any(|p| !std::path::Path::new(p).is_absolute())
        {
            return false;
        }
        base
    } else {
        let Some(path) = item.rest.get(WATCH_BASE).and_then(Value::as_str) else {
            return false;
        };
        if !item.probe_hash.as_deref().is_some_and(exact_probe) {
            return false;
        }
        std::path::Path::new(path)
    };
    matches!(watches::digest(cwd, &item.watch_files), Ok(actual) if item.artifact_digest == actual)
}

/// Recheck passed, watched results on the host, including external writes missed by
/// the Python file guard. Don't let an old digest read invalidate a newer run.
pub(crate) async fn refresh(
    driver: &AsyncMutex<VerificationDriver>,
    session: &AsyncMutex<SessionManager>,
) -> Result<Option<PersistedVerificationState>> {
    let (branch, checks) = {
        let d = driver.lock().await;
        let Some(state) = d.state.as_ref().filter(|_| d.is_coordinator) else {
            return Ok(None);
        };
        let checks: Vec<_> = state
            .obligations
            .iter()
            .filter(|o| o.status == ObligationStatus::Passed)
            .cloned()
            .collect();
        (d.binding, checks)
    };
    if checks.is_empty() {
        return Ok(None);
    }
    let base = session.lock().await.get_cwd().to_owned();
    let mismatches = tokio::task::spawn_blocking(move || {
        checks
            .into_iter()
            .filter(|item| !current_receipt(item, &base))
            .map(|item| {
                let code =
                    is_ambient(&item) && item.watch_files.iter().any(|f| super::is_code_file(f));
                (item, code)
            })
            .collect::<Vec<_>>()
    })
    .await?;
    if mismatches.is_empty() {
        return Ok(None);
    }
    let mut d = driver.lock().await;
    if d.binding != branch {
        return Ok(None);
    }
    let mut s = session.lock().await;
    let mut code_changed = false;
    let mutation = d.stale_where(
        |item| {
            let Some((_, code)) = mismatches.iter().find(|(old, _)| old == item) else {
                return false;
            };
            code_changed |= *code;
            true
        },
        Some(&mut s),
    )?;
    // A subprocess can change source files without a Python file notification.
    // Its invalidation must reach the same stop gate as an observed edit.
    if code_changed {
        d.code_edits = super::CodeEdits::Unchecked;
    }
    Ok(mutation)
}
