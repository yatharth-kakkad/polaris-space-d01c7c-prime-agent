//! Stopping the discovered daemons: the pure action planners, the safe
//! re-probing executors, and the three command drivers (`status`/`doctor`/
//! `shutdown`).
//!
//! Deliberate TS divergences: the `stopHiddenSupervisors` duplicate-kill loop
//! is not ported (the socket lease makes two owners of one path impossible);
//! `acquireDaemonShutdownAdmission` and the supervisor-ownership registry rule
//! have no Rust counterpart yet.

use std::path::Path;

use pa_types::daemon::DaemonCommand;
use serde::Serialize;

use super::format::{print_reap_report, print_shutdown_report};
use super::kill::{
    force_kill_daemon, force_stop_tracked_workers, kill_daemon, remove_socket_file,
    stop_tracked_process, terminate_verified_residuals,
};
use super::plan::{
    plan_reap, plan_shutdown_all, plan_shutdown_confirmation, ReapActionKind,
    ShutdownConfirmationPlan,
};
use super::{
    discover_daemons, discover_orphaned_workers, is_daemon_process_listening,
    is_socket_refused_and_unheld, probe_daemon, DaemonInfo, DaemonStateRoot, OrphanedWorkerInfo,
};

/// `status`: the daemons discovered in the given state root as JSON or
/// as the table.
pub(crate) fn run_ps(json: bool, root: &DaemonStateRoot) {
    let daemons = discover_daemons(root);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&daemons).unwrap_or_default()
        );
        return;
    }
    if daemons.is_empty() {
        println!("No background services found.");
        return;
    }
    println!("{}", super::format_daemon_list_table(&daemons));
}

/// The JSON payload for `prime-agent doctor --json`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DoctorReport {
    daemons: Vec<DaemonInfo>,
    orphaned_workers: Vec<OrphanedWorkerInfo>,
}

/// `doctor`: inspect background services and orphaned live workers in `root`.
pub(crate) fn run_doctor(json: bool, root: &DaemonStateRoot) {
    let daemons = discover_daemons(root);
    let orphaned_workers = discover_orphaned_workers(root);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&DoctorReport {
                daemons,
                orphaned_workers,
            })
            .unwrap_or_default()
        );
        return;
    }
    if daemons.is_empty() && orphaned_workers.is_empty() {
        println!("No background services found.");
        return;
    }
    if !daemons.is_empty() {
        println!("{}", super::format_daemon_list_table(&daemons));
    }
    if !orphaned_workers.is_empty() {
        if !daemons.is_empty() {
            println!();
        }
        println!(
            "Orphaned workers:
{}",
            super::format_orphaned_workers_table(&orphaned_workers)
        );
    }
}

/// Execute `doctor --fix` in `root`, returning `(reaped, skipped)` rows:
/// - removes dead socket files (including dead default `daemon.sock` when
///   `ECONNREFUSED` and unheld by any live listener),
/// - stops idle non-default daemons,
/// - stops **idle** orphaned workers (identity-gated) and cleans their records,
/// - preserves **busy** orphaned workers with an explicit warning.
pub(crate) struct ReapOutcomes {
    pub reaped: Vec<(String, String)>,
    pub skipped: Vec<(String, String)>,
}

pub(crate) fn reap_in_root(root: &DaemonStateRoot) -> ReapOutcomes {
    let daemons = discover_daemons(root);
    let mut reaped: Vec<(String, String)> = Vec::new();
    let mut skipped: Vec<(String, String)> = Vec::new();
    for action in plan_reap(&daemons, false) {
        let socket_path = action.daemon.socket_path.display().to_string();
        let pid = action.daemon.pid;
        match action.kind {
            ReapActionKind::Skip => skipped.push((socket_path, action.reason.unwrap_or_default())),
            ReapActionKind::RemoveFile => {
                // Re-probe before unlinking: the socket must refuse connections
                // (ECONNREFUSED) with no live listener/holder.
                if probe_daemon(&action.daemon.socket_path).reachable
                    || !is_socket_refused_and_unheld(&action.daemon.socket_path, root)
                {
                    skipped.push((
                        socket_path,
                        "now reachable or held by a live listener; not removing socket file"
                            .to_string(),
                    ));
                } else if remove_socket_file(&action.daemon.socket_path) {
                    reaped.push((socket_path, "removed stale socket file".to_string()));
                } else {
                    skipped.push((socket_path, "could not remove socket file".to_string()));
                }
            }
            ReapActionKind::Kill => {
                // Re-probe right before killing: a daemon classified unreachable at
                // discovery may have started answering; never signal one that responds.
                if probe_daemon(&action.daemon.socket_path).reachable {
                    apply(
                        reap_reachable_daemon(&action.daemon.socket_path, pid),
                        &socket_path,
                        &mut reaped,
                        &mut skipped,
                    );
                } else {
                    kill_daemon(pid.unwrap_or(0));
                    remove_socket_file(&action.daemon.socket_path);
                    reaped.push((
                        socket_path,
                        format!("killed unreachable daemon (pid {})", pid.unwrap_or(0)),
                    ));
                }
            }
            ReapActionKind::Shutdown => {
                apply(
                    reap_reachable_daemon(&action.daemon.socket_path, pid),
                    &socket_path,
                    &mut reaped,
                    &mut skipped,
                );
            }
        }
    }

    for worker in discover_orphaned_workers(root) {
        let worker_socket = worker.worker_socket_path.display().to_string();
        if worker.busy {
            skipped.push((
                worker_socket,
                format!(
                    r#"warning: busy orphaned worker (pid {}, session {}) left running; use "prime-agent shutdown --force" to force-stop"#,
                    worker.pid, worker.session_id
                ),
            ));
            continue;
        }
        if stop_tracked_process(worker.pid, worker.process_start_id.as_deref()) {
            let _ = remove_socket_file(&worker.worker_socket_path);
            let _ = std::fs::remove_file(&worker.descriptor_path);
            let _ = std::fs::remove_file(&worker.recovery_journal_path);
            reaped.push((
                worker_socket,
                format!(
                    "stopped idle orphaned worker (pid {}, session {})",
                    worker.pid, worker.session_id
                ),
            ));
        } else {
            skipped.push((
                worker_socket,
                format!(
                    "could not safely stop idle orphaned worker (pid {}, session {})",
                    worker.pid, worker.session_id
                ),
            ));
        }
    }

    ReapOutcomes { reaped, skipped }
}

/// `doctor --fix`: clean up clearly-safe daemons, dead sockets, and idle
/// orphaned workers. Returns the process exit code (always 0 — failures and
/// busy warnings are reported as kept lines).
pub(crate) fn run_reap(json: bool, root: &DaemonStateRoot) -> i32 {
    let ReapOutcomes { reaped, skipped } = reap_in_root(root);
    if json {
        println!("{}", reap_report_json(&reaped, &skipped));
        return 0;
    }
    print_reap_report(&reaped, &skipped);
    0
}

/// Ask a reachable daemon to stop, but only after a fresh probe confirms
/// it is idle.
fn reap_reachable_daemon(socket_path: &Path, pid: Option<u32>) -> StopOutcome {
    let probe = probe_daemon(socket_path);
    if !probe.reachable {
        return StopOutcome::Skipped("no longer reachable".to_string());
    }
    if probe.session_count != Some(0) {
        let count = match probe.session_count {
            Some(count) => count.to_string(),
            None => "unknown".to_string(),
        };
        return StopOutcome::Skipped(format!("now has {count} session(s)"));
    }
    if shutdown_daemon(socket_path, false) {
        StopOutcome::Reaped(format!(
            "stopped idle background service{}",
            pid.map(|pid| format!(" (pid {pid})")).unwrap_or_default()
        ))
    } else {
        StopOutcome::Skipped("shutdown request failed".to_string())
    }
}

enum StopOutcome {
    Reaped(String),
    Skipped(String),
}

fn apply(
    outcome: StopOutcome,
    socket_path: &str,
    reaped: &mut Vec<(String, String)>,
    skipped: &mut Vec<(String, String)>,
) {
    match outcome {
        StopOutcome::Reaped(action) => reaped.push((socket_path.to_string(), action)),
        StopOutcome::Skipped(reason) => skipped.push((socket_path.to_string(), reason)),
    }
}

/// `shutdown`. Returns the process exit code: 1 when anything failed
/// (or the JSON confirmation error), 0 otherwise.
pub(crate) fn run_shutdown_all(json: bool, force: bool, root: &DaemonStateRoot) -> i32 {
    let daemons = discover_daemons(root);
    match plan_shutdown_confirmation(
        daemons.len(),
        json,
        force,
        std::io::IsTerminal::is_terminal(&std::io::stdin()),
    ) {
        ShutdownConfirmationPlan::JsonError => {
            let failed: Vec<(String, String)> = daemons
                .iter()
                .map(|daemon| {
                    (
                        daemon.socket_path.display().to_string(),
                        r#"confirmation required; use "prime-agent shutdown --force --json""#
                            .to_string(),
                    )
                })
                .collect();
            println!("{}", shutdown_report_json(&[], &failed));
            1
        }
        ShutdownConfirmationPlan::TtyError => {
            // The public-command wrapper turns the throw into the standard `Error: …`
            // failure (stderr + exit 1); only reachable once there are daemons to stop.
            eprintln!(
                "Error: Shutdown requires confirmation in an interactive terminal. Use \"prime-agent shutdown --force\"."
            );
            1
        }
        ShutdownConfirmationPlan::Prompt => {
            if !prompt_yes_no(
                "Stop every agent and background service? Active work will be interrupted.",
            ) {
                println!("\x1b[2mShutdown cancelled.\x1b[22m");
                return 0;
            }
            run_shutdown_converging(json, force, root)
        }
        ShutdownConfirmationPlan::None => run_shutdown_converging(json, force, root),
    }
}

/// Run the planned actions, then (with `force`) sweep residuals until
/// the listener set quiets down.
fn run_shutdown_converging(json: bool, force: bool, root: &DaemonStateRoot) -> i32 {
    let mut stopped: Vec<(String, String)> = Vec::new();
    let mut failed: Vec<(String, String)> = Vec::new();
    let mut handled_pids: std::collections::HashSet<u32> = std::collections::HashSet::new();

    let daemons = discover_daemons(root);
    let action_order = |kind: &ReapActionKind| match kind {
        ReapActionKind::Shutdown => 0,
        ReapActionKind::RemoveFile => 1,
        ReapActionKind::Kill => 2,
        ReapActionKind::Skip => 3,
    };
    let mut actions = plan_shutdown_all(&daemons, force);
    actions.sort_by_key(|action| action_order(&action.kind));

    for action in actions {
        let socket_path = action.daemon.socket_path.display().to_string();
        let pid = action.daemon.pid;
        if let Some(pid) = pid {
            if handled_pids.contains(&pid) {
                remove_socket_file(&action.daemon.socket_path);
                stopped.push((
                    socket_path.clone(),
                    format!("background service already stopped (pid {pid})"),
                ));
                if force {
                    for reason in
                        force_stop_tracked_workers(&action.daemon.socket_path, &root.agent_dir)
                    {
                        failed.push((socket_path.clone(), reason));
                    }
                }
                continue;
            }
        }
        match action.kind {
            ReapActionKind::Skip => {
                failed.push((socket_path.clone(), action.reason.unwrap_or_default()));
            }
            ReapActionKind::RemoveFile => {
                if probe_daemon(&action.daemon.socket_path).reachable {
                    apply_stop(
                        stop_background_service(
                            &action.daemon.socket_path,
                            pid,
                            &mut handled_pids,
                            force,
                        ),
                        &socket_path,
                        &mut stopped,
                        &mut failed,
                    );
                } else if remove_socket_file(&action.daemon.socket_path) {
                    stopped.push((socket_path.clone(), "removed stale socket file".to_string()));
                } else {
                    failed.push((
                        socket_path.clone(),
                        "could not remove socket file".to_string(),
                    ));
                }
            }
            ReapActionKind::Kill => {
                if probe_daemon(&action.daemon.socket_path).reachable {
                    apply_stop(
                        stop_background_service(
                            &action.daemon.socket_path,
                            pid,
                            &mut handled_pids,
                            force,
                        ),
                        &socket_path,
                        &mut stopped,
                        &mut failed,
                    );
                } else if let Some(pid) = pid.filter(|pid| {
                    is_daemon_process_listening(*pid, &action.daemon.socket_path, root)
                }) {
                    apply_stop(
                        verified_force_kill(
                            pid,
                            &action.daemon.socket_path,
                            format!("killed unreachable background service (pid {pid})"),
                            &mut handled_pids,
                        ),
                        &socket_path,
                        &mut stopped,
                        &mut failed,
                    );
                } else {
                    remove_socket_file(&action.daemon.socket_path);
                    stopped.push((
                        socket_path.clone(),
                        "background service already stopped".to_string(),
                    ));
                }
            }
            ReapActionKind::Shutdown => {
                apply_stop(
                    stop_background_service(
                        &action.daemon.socket_path,
                        pid,
                        &mut handled_pids,
                        force,
                    ),
                    &socket_path,
                    &mut stopped,
                    &mut failed,
                );
            }
        }
        if force && action.kind != ReapActionKind::Skip {
            for reason in force_stop_tracked_workers(&action.daemon.socket_path, &root.agent_dir) {
                failed.push((socket_path.clone(), reason));
            }
        }
    }

    if force {
        terminate_verified_residuals(root, &mut stopped, &mut failed, &handled_pids);
    }

    // The exit code follows the failures in both output modes.
    if json {
        println!("{}", shutdown_report_json(&stopped, &failed));
        return i32::from(!failed.is_empty());
    }
    print_shutdown_report(&stopped, &failed);
    i32::from(!failed.is_empty())
}

fn apply_stop(
    outcome: StopOutcome,
    socket_path: &str,
    stopped: &mut Vec<(String, String)>,
    failed: &mut Vec<(String, String)>,
) {
    match outcome {
        StopOutcome::Reaped(action) => stopped.push((socket_path.to_string(), action)),
        StopOutcome::Skipped(reason) => failed.push((socket_path.to_string(), reason)),
    }
}

/// Stop one daemon gracefully, escalating only with `force`.
fn stop_background_service(
    socket_path: &Path,
    pid: Option<u32>,
    handled_pids: &mut std::collections::HashSet<u32>,
    force: bool,
) -> StopOutcome {
    if shutdown_daemon(socket_path, force) {
        if let Some(pid) = pid {
            handled_pids.insert(pid);
        }
        return StopOutcome::Reaped(format!(
            "stopped background service{}",
            pid.map(|pid| format!(" (pid {pid})")).unwrap_or_default()
        ));
    }
    if !probe_daemon(socket_path).reachable {
        remove_socket_file(socket_path);
        return StopOutcome::Reaped("background service already stopped".to_string());
    }
    let Some(pid) = pid else {
        return StopOutcome::Skipped("still listening but no pid to kill".to_string());
    };
    if !force {
        return StopOutcome::Skipped("did not stop gracefully; retry with --force".to_string());
    }
    verified_force_kill(
        pid,
        socket_path,
        format!("force-killed unresponsive background service (pid {pid})"),
        handled_pids,
    )
}

/// Verified force-kill for one daemon (the supervisor-side contract the
/// worker-side `stop_tracked_process` already implements): the pid joins
/// `handled_pids` and the socket file is removed only on confirmed death — a
/// survivor of SIGKILL is reported failed, its socket file kept so the
/// invisible listener stays discoverable for the sweep and the doctor.
fn verified_force_kill(
    pid: u32,
    socket_path: &Path,
    success_action: String,
    handled_pids: &mut std::collections::HashSet<u32>,
) -> StopOutcome {
    if !force_kill_daemon(pid) {
        return StopOutcome::Skipped(format!(
            "could not safely stop daemon (pid {pid}); it survived SIGKILL"
        ));
    }
    handled_pids.insert(pid);
    remove_socket_file(socket_path);
    StopOutcome::Reaped(success_action)
}

/// Ask the daemon to stop and confirm it actually stopped listening: the ack
/// alone is not proof; success only once the socket stops accepting.
fn shutdown_daemon(socket_path: &Path, force: bool) -> bool {
    let Ok(mut client) = crate::daemon_client::DaemonClient::connect_probe(socket_path) else {
        return false;
    };
    let shutdown = DaemonCommand::Shutdown {
        id: None,
        force: Some(force),
        rest: serde_json::Map::default(),
    };
    // The daemon may still stop; the connectivity check below is the source
    // of truth.
    let _ = client.request_with_timeout(shutdown, 1_500);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if !probe_daemon(socket_path).reachable {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    false
}

/// Empty or anything-but-yes resolves false (default No).
pub(crate) fn prompt_yes_no(message: &str) -> bool {
    use std::io::Write as _;
    print!("{message} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return false;
    }
    let normalized = answer.trim().to_ascii_lowercase();
    normalized == "y" || normalized == "yes"
}

/// One acted-on service in the JSON reports: the socket path first,
/// then the action, or the reason on failure.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ActionEntry {
    socket_path: String,
    action: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReasonEntry {
    socket_path: String,
    reason: String,
}

/// The reap JSON report, `{reaped, skipped}` in that order.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReapReport {
    reaped: Vec<ActionEntry>,
    skipped: Vec<ReasonEntry>,
}

/// The shutdown JSON report, `{stopped, failed}` in that order.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ShutdownReport {
    stopped: Vec<ActionEntry>,
    failed: Vec<ReasonEntry>,
}

fn action_entries(rows: &[(String, String)]) -> Vec<ActionEntry> {
    rows.iter()
        .map(|(socket_path, action)| ActionEntry {
            socket_path: socket_path.clone(),
            action: action.clone(),
        })
        .collect()
}

fn reason_entries(rows: &[(String, String)]) -> Vec<ReasonEntry> {
    rows.iter()
        .map(|(socket_path, reason)| ReasonEntry {
            socket_path: socket_path.clone(),
            reason: reason.clone(),
        })
        .collect()
}

fn reap_report_json(reaped: &[(String, String)], skipped: &[(String, String)]) -> String {
    serde_json::to_string_pretty(&ReapReport {
        reaped: action_entries(reaped),
        skipped: reason_entries(skipped),
    })
    .unwrap_or_default()
}

fn shutdown_report_json(stopped: &[(String, String)], failed: &[(String, String)]) -> String {
    serde_json::to_string_pretty(&ShutdownReport {
        stopped: action_entries(stopped),
        failed: reason_entries(failed),
    })
    .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_force_kill_reports_confirmed_death_and_removes_the_socket() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let socket_path = tmp.path().join("daemon.sock");
        std::fs::write(&socket_path, b"").expect("create the socket file");
        let mut child = std::process::Command::new("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn a sleep child");
        let pid = child.id();
        let mut handled_pids = std::collections::HashSet::new();

        let outcome = verified_force_kill(
            pid,
            &socket_path,
            "killed unreachable background service".to_string(),
            &mut handled_pids,
        );

        match outcome {
            StopOutcome::Reaped(action) => {
                assert_eq!(action, "killed unreachable background service");
            }
            StopOutcome::Skipped(reason) => panic!("expected a reaped outcome, got {reason}"),
        }
        assert!(handled_pids.contains(&pid));
        assert!(
            !socket_path.exists(),
            "a confirmed death removes the socket file"
        );
        let _ = child.wait();
    }

    #[test]
    fn shutdown_report_json_pins_the_failure_shape() {
        // Every failure path funnels into this report; a survived
        // SIGKILL must surface as a `failed` reason entry.
        let report = serde_json::from_str::<serde_json::Value>(&shutdown_report_json(
            &[],
            &[(
                "/tmp/r6-shape.sock".to_string(),
                "could not safely stop daemon (pid 4242); it survived SIGKILL".to_string(),
            )],
        ))
        .expect("well-formed JSON");
        assert_eq!(
            report,
            serde_json::json!({
                "stopped": [],
                "failed": [
                    {
                        "socketPath": "/tmp/r6-shape.sock",
                        "reason": "could not safely stop daemon (pid 4242); it survived SIGKILL"
                    }
                ]
            })
        );
    }

    #[cfg(unix)]
    fn write_orphan_worker_fixture(
        root: &DaemonStateRoot,
        worker_id: &str,
        session_id: &str,
        pid: u32,
        busy: bool,
    ) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        let descriptor_dir = root.agent_dir.join("daemon-workers").join("fixture-sup");
        std::fs::create_dir_all(&descriptor_dir).expect("descriptor dir");
        let socket_dir = root.socket_dir.as_ref().expect("socket dir");
        std::fs::create_dir_all(socket_dir).expect("socket dir");
        let worker_socket = socket_dir.join(format!("worker-fixture-{worker_id}.sock"));
        std::fs::write(&worker_socket, b"").expect("worker socket placeholder");
        let journal = descriptor_dir.join(format!("{worker_id}.recovery.jsonl"));
        let op = if busy { "prompt_accepted" } else { "turn_end" };
        std::fs::write(
            &journal,
            format!(
                "{}
",
                serde_json::json!({
                    "activeSessionId": worker_id,
                    "sessionId": session_id,
                    "busy": busy,
                    "operation": op,
                    "recordedAt": "2026-12-13T00:00:00Z",
                })
            ),
        )
        .expect("write recovery journal");
        let start_id = pa_types::platform::process::process_start_id(pid)
            .expect("live child process_start_id");
        let descriptor = descriptor_dir.join(format!("{worker_id}.json"));
        std::fs::write(
            &descriptor,
            serde_json::json!({
                "workerId": worker_id,
                "rootActiveSessionId": worker_id,
                "rootSessionId": session_id,
                "pid": pid,
                "processStartId": start_id,
                "supervisorSocketPath": root.default_socket_path.display().to_string(),
                "socketPath": worker_socket.display().to_string(),
                "recoveryJournalPath": journal.display().to_string(),
            })
            .to_string(),
        )
        .expect("write descriptor");
        (descriptor, worker_socket, journal)
    }

    #[cfg(unix)]
    #[test]
    fn doctor_discovers_orphaned_workers_with_busy_flags_and_formats_output() {
        let tmp =
            tempfile::tempdir_in(Path::new("/tmp").canonicalize().expect("/tmp")).expect("tempdir");
        let socket_dir = tmp.path().join("sockets");
        std::fs::create_dir_all(&socket_dir).expect("socket dir");
        let default_socket = socket_dir.join("daemon.sock");
        // Bind and drop to create a dead ECONNREFUSED default daemon.sock.
        drop(std::os::unix::net::UnixListener::bind(&default_socket).expect("bind dead sock"));

        let root = DaemonStateRoot {
            agent_dir: tmp.path().join("agent"),
            socket_dir: Some(socket_dir),
            default_socket_path: default_socket.clone(),
        };

        let mut idle_child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn idle child");
        let mut busy_child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn busy child");

        let _ = write_orphan_worker_fixture(&root, "w-idle", "sess-idle-1", idle_child.id(), false);
        let _ = write_orphan_worker_fixture(&root, "w-busy", "sess-busy-2", busy_child.id(), true);

        let orphans = discover_orphaned_workers(&root);
        assert_eq!(
            orphans.len(),
            2,
            "both orphaned workers discovered: {orphans:?}"
        );
        let idle = orphans
            .iter()
            .find(|w| w.session_id == "sess-idle-1")
            .expect("idle orphan");
        let busy = orphans
            .iter()
            .find(|w| w.session_id == "sess-busy-2")
            .expect("busy orphan");
        assert_eq!(idle.pid, idle_child.id());
        assert!(!idle.busy);
        assert_eq!(busy.pid, busy_child.id());
        assert!(busy.busy);

        // Verify human table and JSON report shapes carry pid, session_id, and busy.
        let table = super::super::format_orphaned_workers_table(&orphans);
        assert!(table.contains("pid") && table.contains("session_id") && table.contains("busy"));
        assert!(table.contains("sess-idle-1") && table.contains("false"));
        assert!(table.contains("sess-busy-2") && table.contains("true"));

        let json_val = serde_json::to_value(DoctorReport {
            daemons: discover_daemons(&root),
            orphaned_workers: orphans,
        })
        .expect("serialize DoctorReport");
        let json_orphans = json_val["orphanedWorkers"]
            .as_array()
            .expect("orphanedWorkers");
        assert_eq!(json_orphans.len(), 2);
        assert!(json_orphans.iter().any(|w| {
            w["pid"] == idle_child.id() && w["sessionId"] == "sess-idle-1" && w["busy"] == false
        }));
        assert!(json_orphans.iter().any(|w| {
            w["pid"] == busy_child.id() && w["sessionId"] == "sess-busy-2" && w["busy"] == true
        }));

        // When a live listener owns the supervisor socket, workers are NOT orphaned.
        std::fs::remove_file(&default_socket).expect("remove dead sock");
        let live_listener =
            std::os::unix::net::UnixListener::bind(&default_socket).expect("bind live sock");
        let live_orphans = discover_orphaned_workers(&root);
        assert!(
            live_orphans.is_empty(),
            "workers under a live supervisor must not be reported orphaned: {live_orphans:?}"
        );
        drop(live_listener);

        let _ = idle_child.kill();
        let _ = idle_child.wait();
        let _ = busy_child.kill();
        let _ = busy_child.wait();
    }

    #[cfg(unix)]
    #[test]
    fn doctor_fix_removes_dead_default_socket_stops_idle_orphan_and_preserves_busy_orphan() {
        let tmp =
            tempfile::tempdir_in(Path::new("/tmp").canonicalize().expect("/tmp")).expect("tempdir");
        let socket_dir = tmp.path().join("sockets");
        std::fs::create_dir_all(&socket_dir).expect("socket dir");
        let default_socket = socket_dir.join("daemon.sock");
        // Bind and drop: dead ECONNREFUSED default daemon.sock with no listener.
        drop(std::os::unix::net::UnixListener::bind(&default_socket).expect("bind dead sock"));
        assert!(default_socket.exists());

        let root = DaemonStateRoot {
            agent_dir: tmp.path().join("agent"),
            socket_dir: Some(socket_dir),
            default_socket_path: default_socket.clone(),
        };

        let mut idle_child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn idle child");
        let mut busy_child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn busy child");
        let idle_pid = idle_child.id();
        let busy_pid = busy_child.id();

        let (idle_desc, idle_sock, idle_journal) =
            write_orphan_worker_fixture(&root, "w-idle", "sess-idle-fix", idle_pid, false);
        let (busy_desc, _busy_sock, _busy_journal) =
            write_orphan_worker_fixture(&root, "w-busy", "sess-busy-fix", busy_pid, true);

        // Reap the direct idle child on exit so wait/liveness doesn't see a zombie.
        let reaper = std::thread::spawn(move || idle_child.wait());

        let ReapOutcomes { reaped, skipped } = reap_in_root(&root);
        let _ = reaper.join();

        assert!(
            !default_socket.exists(),
            "dead default daemon.sock must be removed by doctor --fix; reaped={reaped:?}, skipped={skipped:?}"
        );
        assert!(
            reaped.iter().any(
                |(path, action)| path == &default_socket.display().to_string()
                    && action == "removed stale socket file"
            ),
            "dead default socket removal must be reported: {reaped:?}"
        );
        assert!(
            reaped.iter().any(
                |(_, action)| action.contains("stopped idle orphaned worker")
                    && action.contains("sess-idle-fix")
            ),
            "idle orphaned worker stop must be reported: {reaped:?}"
        );
        assert!(
            !idle_desc.exists() && !idle_sock.exists() && !idle_journal.exists(),
            "stopped idle orphan records must be cleaned up"
        );
        assert!(
            !pa_types::platform::process::is_process_alive(idle_pid).unwrap_or(false),
            "idle orphaned worker process must be stopped"
        );

        assert!(
            pa_types::platform::process::is_process_alive(busy_pid).unwrap_or(false),
            "busy orphaned worker must NOT be silently killed"
        );
        assert!(busy_desc.exists(), "busy orphan descriptor must remain");
        assert!(
            skipped.iter().any(
                |(_, reason)| reason.contains("warning: busy orphaned worker")
                    && reason.contains("sess-busy-fix")
            ),
            "busy orphaned worker warning must be reported in skipped: {skipped:?}"
        );

        let _ = busy_child.kill();
        let _ = busy_child.wait();
    }
}
