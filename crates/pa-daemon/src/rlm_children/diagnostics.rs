//! Best-effort local observations, never replayed or sent to a model/telemetry.
//! Use a sibling of the child transcript, not the size-limited topology ledger.
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pa_core::session_engine::subagent_router::diagnostic_selector;
use serde_json::{json, Value};

use super::{now_ms, ChildRecord, ParentIdentity, SupervisorChildSessions};
use crate::rlm_child_model::Selection;

pub(super) const FILE_NAME: &str = "rlm-diagnostics.ndjson";

#[derive(Debug, Clone)]
pub(super) struct Diagnostics(PathBuf);

impl ChildRecord {
    pub(super) fn diagnostics(&self) -> Option<Diagnostics> {
        let dir = Path::new(&self.session_dir);
        // Only ordinary, durable children have an owned artifact directory here.
        if self.factory
            || self.decision_child
            || self.refine_child
            // Restored rows have no live end time or durable first-collect flag.
            || (self.run.funnel_fired() && self.run.ended_at_ms().is_none())
            || !dir.ends_with(&self.rlm_child_id)
        {
            return None;
        }
        Some(Diagnostics(dir.join(FILE_NAME)))
    }
}

impl SupervisorChildSessions {
    /// A later handoff may mean a correction or a new task. Never infer a grade
    /// or wait for a busy registry just to record it.
    pub(crate) fn observe_parent_follow_up(&self, target: &str) {
        let Ok(children) = self.inner.children.try_lock() else {
            return;
        };
        for child in children.iter() {
            let Ok(record) = child.try_lock() else {
                continue;
            };
            // Match collect_result's settled bit: the notice funnel may still be
            // draining when a parent acts on a result it has already collected.
            if !record.matches_id(target) || record.run.is_running() {
                continue;
            }
            if let Some(log) = record.diagnostics() {
                log.record(
                    json!({"event": "parentFollowUp", "collected": record.settlement_collected()}),
                );
            }
            break;
        }
    }
}

impl Diagnostics {
    pub(super) fn spawned(
        &self,
        record: &ChildRecord,
        parent: &ParentIdentity,
        selection: &Selection,
        started: Instant,
        parent_active: bool,
    ) {
        self.record(json!({
            "event": "spawned",
            "childId": record.rlm_child_id,
            "sessionId": record.session_id,
            "parentSessionId": parent.session_id,
            "parentModel": parent.model.as_deref().and_then(diagnostic_selector),
            "model": diagnostic_selector(&record.model),
            "selection": selection,
            "parentTurnActive": parent_active,
            "admissionMs": started.elapsed().as_millis(),
        }));
    }

    pub(super) fn kickoff(&self, registered: Instant, sent: Instant, outcome: &'static str) {
        self.record(json!({
            "event": "kickoff",
            "dispatchDelayMs": sent.duration_since(registered).as_millis(),
            "promptMs": sent.elapsed().as_millis(),
            "outcome": outcome,
        }));
    }

    pub(super) fn settled(&self, record: &ChildRecord) {
        self.record(json!({
            "event": "settled",
            "status": record.run.status(),
            "durationMs": record.run.ended_at_ms().map(|t| t.saturating_sub(record.started_at_ms)),
            "replied": record.replied_since_task,
            "hasAnswer": record.answer_text.as_ref().is_some_and(|s| !s.trim().is_empty()),
            "observedCostUsd": record.cost_usd.filter(|v| v.is_finite() && *v > 0.0),
        }));
    }

    pub(super) fn collected(&self, deleted: bool) {
        self.record(json!({"event": "collected", "deleted": deleted}));
    }

    // Timestamp the observation, not the write. Consumers cannot assume file order.
    fn record(&self, mut row: Value) {
        let path = self.0.clone();
        row["v"] = json!(1);
        row["atMs"] = json!(now_ms());
        tokio::task::spawn_blocking(move || {
            // Do not follow pre-existing links or append through special files.
            if path.symlink_metadata().is_ok_and(|m| !m.is_file()) {
                return;
            }
            let mut options = OpenOptions::new();
            pa_core::platform::set_private_mode(&mut options);
            let mut line = row.to_string();
            line.push('\n');
            if let Err(error) = options
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| {
                    pa_core::platform::perms::restrict_open_file(&f)?;
                    f.write_all(line.as_bytes())
                })
            {
                // Retirement can remove the directory before the writer runs.
                if error.kind() != std::io::ErrorKind::NotFound {
                    let _ = writeln!(
                        std::io::stderr(),
                        "pa-daemon: child diagnostics: {:?}",
                        error.kind()
                    );
                }
            }
        });
    }
}
