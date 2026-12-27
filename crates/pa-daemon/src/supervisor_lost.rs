//! Worker orphan recovery and garbage collection: when the supervisor socket
//! returns `ECONNREFUSED` or `ENOENT`, an orphaned worker with a live
//! descriptor acquires an exclusive flock (`daemon.lock` beside `daemon.sock`),
//! re-checks the socket under the lock, and launches a replacement supervisor
//! so live sessions re-register without losing state. If recovery cannot bring
//! a supervisor back, idle workers exit after a short bounded window and busy
//! workers exit after a bounded hard cap.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use crate::worker::{
    Worker, WORKER_SUPERVISOR_LOST_BUSY_CAP_MS_ENV, WORKER_SUPERVISOR_LOST_EXIT_MS_ENV,
};

/// Default fallback orphan-exit window for idle workers (30s).
const DEFAULT_LOST_EXIT_MS: u64 = 30_000;
/// Bounded hard cap for busy workers when replacement-supervisor launch fails
/// or is unavailable (2 minutes), preventing indefinite orphan leaks.
const DEFAULT_BUSY_LOST_HARD_CAP_MS: u64 = 120_000;
/// Initial availability check after worker boot.
const FIRST_CHECK: Duration = Duration::from_millis(1_500);
/// Steady-state check cadence while the supervisor is healthy.
const CHECK_INTERVAL: Duration = Duration::from_secs(2);
/// Tighter check cadence once the supervisor goes unreachable.
const ABSENT_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// Brief confirmation delay before launching a replacement supervisor so
/// intentional fast restarts (e.g. update restart) are never raced.
const REPLACEMENT_LAUNCH_DELAY: Duration = Duration::from_millis(2_500);
/// Minimum interval between replacement-supervisor launch attempts per worker.
const REPLACEMENT_LAUNCH_COOLDOWN: Duration = Duration::from_secs(5);
/// Maximum time the lock holder waits for the spawned replacement supervisor
/// to bind its socket before releasing `daemon.lock`.
const REPLACEMENT_STARTUP_WAIT: Duration = Duration::from_secs(3);
/// Bounded probe: a supervisor socket that answers slower than this counts
/// as transiently unreachable, never as dead.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SupervisorSocketState {
    /// A live supervisor (or another user's live listener) answered.
    Live,
    /// Definite absence: `ECONNREFUSED` or `ENOENT` only.
    Dead,
    /// Timeout or transient I/O error: do not spawn a replacement supervisor.
    Transient,
}

/// The supervisor-lost exit window for idle workers: the env override when it
/// is a finite non-negative number, else [`DEFAULT_LOST_EXIT_MS`].
fn lost_exit_ms() -> u64 {
    parse_non_negative_ms(
        std::env::var(WORKER_SUPERVISOR_LOST_EXIT_MS_ENV)
            .ok()
            .as_deref(),
        DEFAULT_LOST_EXIT_MS,
    )
}

/// The bounded hard cap for busy workers when supervisor recovery fails: the
/// env override when valid, else [`DEFAULT_BUSY_LOST_HARD_CAP_MS`], always at
/// least the idle window.
fn busy_lost_hard_cap_ms(idle_window_ms: u64) -> u64 {
    parse_non_negative_ms(
        std::env::var(WORKER_SUPERVISOR_LOST_BUSY_CAP_MS_ENV)
            .ok()
            .as_deref(),
        DEFAULT_BUSY_LOST_HARD_CAP_MS,
    )
    .max(idle_window_ms)
}

/// The TS parse contract: `Number(raw)` kept only when finite and >= 0.
fn parse_non_negative_ms(raw: Option<&str>, default_ms: u64) -> u64 {
    raw.and_then(|raw| raw.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .map_or(default_ms, |value| value as u64)
}

/// Exclusive flock file beside the supervisor socket (`daemon.lock` for
/// `daemon.sock`, `<name>.flock` for custom socket filenames).
pub(crate) fn replacement_lock_path(socket_path: &Path) -> PathBuf {
    let file_name = socket_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("daemon.sock");
    let lock_name = if file_name == "daemon.sock" {
        "daemon.lock".to_string()
    } else {
        format!("{file_name}.flock")
    };
    socket_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(
            || PathBuf::from(&lock_name),
            |parent| parent.join(&lock_name),
        )
}

/// Probe the supervisor socket and distinguish live, definitely dead
/// (`ECONNREFUSED`/`ENOENT`), and transient/saturated states.
async fn probe_supervisor_socket(socket: &Path) -> SupervisorSocketState {
    let connect = pa_types::platform::transport::connect_transport(socket);
    match tokio::time::timeout(CONNECT_TIMEOUT, connect).await {
        Ok(Ok(stream)) => {
            drop(stream);
            SupervisorSocketState::Live
        }
        Ok(Err(error)) => match error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind)
        {
            Some(std::io::ErrorKind::PermissionDenied) => SupervisorSocketState::Live,
            Some(std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound) => {
                SupervisorSocketState::Dead
            }
            _ => SupervisorSocketState::Transient,
        },
        Err(_) => SupervisorSocketState::Transient,
    }
}

/// Whether this worker has a live (non-tombstoned, non-failed) persisted
/// descriptor on disk that a replacement supervisor can adopt. Standalone
/// workers without a descriptor (or tombstoned workers mid-stop) must not
/// launch a replacement supervisor that would only reject them.
fn has_adoptable_descriptor(worker: &Worker) -> bool {
    let descriptor_path = crate::descriptor::descriptor_dir(
        &worker.config.agent_dir,
        &worker.config.supervisor_socket_path,
    )
    .join(format!("{}.json", worker.config.active_session_id));
    let Ok(content) = std::fs::read_to_string(&descriptor_path) else {
        return false;
    };
    let Ok(descriptor) = serde_json::from_str::<crate::descriptor::WorkerDescriptor>(&content)
    else {
        return false;
    };
    descriptor.stop_requested_at.is_none()
        && descriptor.lifecycle != pa_types::daemon::DaemonWorkerLifecycle::Failed
}

/// Build the replacement-supervisor spawn command using `exe` with matching
/// socket and agent-dir arguments and all inherited worker env vars stripped.
fn build_replacement_supervisor_command(
    exe: &Path,
    socket_path: &Path,
    agent_dir: &Path,
) -> Command {
    let mut command = Command::new(exe);
    let is_pa_daemon = exe
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name == "pa-daemon" || name == "pa-daemon.exe");
    if is_pa_daemon {
        command
            .arg("supervisor")
            .arg("--socket")
            .arg(socket_path)
            .arg("--agent-dir")
            .arg(agent_dir);
    } else {
        command
            .args(["--mode", "daemon", "--daemon-socket"])
            .arg(socket_path);
    }
    crate::worker::strip_inherited_worker_env_from(&mut command);
    command
        .env(crate::paths::AGENT_DIR_ENV, agent_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    pa_core::platform::process::set_new_session(&mut command);
    #[cfg(not(unix))]
    pa_core::platform::process::set_new_process_group(&mut command);
    command
}

/// Acquire the exclusive flock (`daemon.lock` beside `daemon.sock`), re-check
/// the socket under the lock, and spawn a detached replacement supervisor if
/// the socket is still `ECONNREFUSED` or `ENOENT`. Returns `true` when a live
/// supervisor is confirmed listening before returning.
async fn try_launch_replacement_supervisor(worker: &Worker) -> bool {
    let socket_path = &worker.config.supervisor_socket_path;
    let lock_path = replacement_lock_path(socket_path);
    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return false;
        }
    }
    let Ok(lock_file) = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
    else {
        return false;
    };
    // Non-blocking exclusive flock: if a sibling worker already holds the lock,
    // it is launching the replacement supervisor right now.
    match pa_core::platform::try_lock_exclusive(&lock_file) {
        Ok(()) => {}
        Err(_) => return false,
    }

    // Re-check under the lock: another worker or client may have started a
    // supervisor just before we acquired the lock.
    let rechecked = probe_supervisor_socket(socket_path).await;
    if rechecked != SupervisorSocketState::Dead {
        let _ = pa_core::platform::unlock_file(&lock_file);
        return rechecked == SupervisorSocketState::Live;
    }

    let Ok(exe) = std::env::current_exe() else {
        let _ = pa_core::platform::unlock_file(&lock_file);
        return false;
    };
    let mut command =
        build_replacement_supervisor_command(&exe, socket_path, &worker.config.agent_dir);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            eprintln!(
                "pa-daemon worker: failed to launch replacement supervisor on {}: {error}",
                socket_path.display()
            );
            let _ = pa_core::platform::unlock_file(&lock_file);
            return false;
        }
    };

    // Hold the flock briefly until the replacement supervisor binds its socket
    // (or exits early) so sibling workers never spawn duplicates.
    let deadline = tokio::time::Instant::now() + REPLACEMENT_STARTUP_WAIT;
    let mut came_up = false;
    while tokio::time::Instant::now() < deadline {
        if probe_supervisor_socket(socket_path).await == SupervisorSocketState::Live {
            came_up = true;
            break;
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            came_up = probe_supervisor_socket(socket_path).await == SupervisorSocketState::Live;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let _ = pa_core::platform::unlock_file(&lock_file);
    came_up
}

/// Arm the orphan-recovery and exit monitor for `worker`: runs for the
/// process's whole lifetime.
pub(crate) fn start(worker: Arc<Worker>) {
    tokio::spawn(async move {
        monitor(worker).await;
    });
}

/// Availability-check loop: a live supervisor connection or reachable socket
/// resets the absence timer; a definitely dead socket (`ECONNREFUSED`/`ENOENT`)
/// with an adoptable descriptor launches a replacement supervisor under an
/// exclusive flock; if recovery fails, idle workers exit after `lost_exit_ms`
/// and busy workers exit after `busy_lost_hard_cap_ms`.
async fn monitor(worker: Arc<Worker>) {
    let idle_window_ms = lost_exit_ms();
    let window = Duration::from_millis(idle_window_ms);
    let busy_hard_cap = Duration::from_millis(busy_lost_hard_cap_ms(idle_window_ms));
    let mut absent_since: Option<tokio::time::Instant> = None;
    let mut last_launch_attempt: Option<tokio::time::Instant> = None;
    let mut delay = FIRST_CHECK;
    loop {
        tokio::time::sleep(delay).await;
        let present = worker.core.lock().unwrap().shutdown_requested
            || worker.supervisor_claims.load(Ordering::SeqCst) > 0;
        let state = if present {
            SupervisorSocketState::Live
        } else {
            probe_supervisor_socket(&worker.config.supervisor_socket_path).await
        };
        if state == SupervisorSocketState::Live {
            if absent_since.is_some() {
                worker.notify_supervisor_available();
            }
            absent_since = None;
            last_launch_attempt = None;
            worker.core.lock().unwrap().supervisor_lost = false;
            delay = CHECK_INTERVAL;
            continue;
        }

        let since = *absent_since.get_or_insert_with(tokio::time::Instant::now);
        delay = ABSENT_CHECK_INTERVAL;

        // Only launch a replacement supervisor on definite ECONNREFUSED/ENOENT
        // when this worker has a live adoptable descriptor.
        if state == SupervisorSocketState::Dead
            && since.elapsed() >= REPLACEMENT_LAUNCH_DELAY
            && last_launch_attempt
                .is_none_or(|attempt| attempt.elapsed() >= REPLACEMENT_LAUNCH_COOLDOWN)
            && has_adoptable_descriptor(&worker)
        {
            last_launch_attempt = Some(tokio::time::Instant::now());
            if try_launch_replacement_supervisor(&worker).await {
                absent_since = None;
                worker.core.lock().unwrap().supervisor_lost = false;
                worker.notify_supervisor_available();
                delay = CHECK_INTERVAL;
                continue;
            }
        }

        if since.elapsed() < window {
            continue;
        }
        let ongoing =
            worker.core.lock().unwrap().has_ongoing_work() || worker.user_bash.is_running();
        if ongoing {
            if since.elapsed() < busy_hard_cap {
                // Active work owns the worker up to the bounded hard cap.
                continue;
            }
            exit_orphaned(&worker, since, /*forced_busy*/ true).await;
        }
        if worker.pending_detached_completions() > 0 && since.elapsed() < busy_hard_cap {
            // A backgrounded cell must not outlive the supervisor: no client
            // is left to see or stop it. The scoped idle cancel stops it, and
            // the exit waits until its notice is stored in the inbox (no
            // turn starts for it); the stop's grace and kernel retirement
            // bound the wait.
            worker.core.lock().unwrap().supervisor_lost = true;
            worker.engine.abort_background_cell();
            continue;
        }
        exit_orphaned(&worker, since, /*forced_busy*/ false).await;
    }
}

/// Orphaned worker exit: when `forced_busy` is true (busy hard cap reached after
/// replacement launch failed), aborts active work and preserves the interrupted
/// busy verdict in the recovery journal; otherwise records idle `shutdown`.
async fn exit_orphaned(worker: &Worker, absent_since: tokio::time::Instant, forced_busy: bool) {
    eprintln!(
        "pa-daemon worker: supervisor {} unreachable for {}s; exiting orphaned worker (forced_busy={forced_busy})",
        worker.config.supervisor_socket_path.display(),
        absent_since.elapsed().as_secs()
    );
    let interrupted_turn = if forced_busy {
        let interrupted = {
            let mut core = worker.core.lock().unwrap();
            let interrupted = core.busy && !core.abort_requested && core.turn_end.is_none();
            core.shutdown_requested = true;
            core.abort_requested = true;
            interrupted
        };
        let _ = worker.record_recovery(interrupted, "shutdown_orphaned");
        worker.user_bash.abort_and_settle().await;
        worker.engine.abort_in_flight_turn();
        worker.work_notify.notify_one();
        interrupted
    } else {
        false
    };
    if let Some(agent_engine) = &worker.agent_engine {
        agent_engine.dispose_kernel().await;
    }
    if !forced_busy {
        let _ = worker.record_recovery(false, "shutdown");
    } else if interrupted_turn {
        let _ = worker.record_recovery(true, "shutdown_orphaned");
    }
    let lease = worker
        .core
        .lock()
        .unwrap()
        .store
        .as_ref()
        .and_then(|store| store.lease.clone());
    if let Some(lease) = lease {
        lease.write_sidecars();
    }
    worker.close_listener_then_cleanup_socket().await;
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lost_exit_window_parses_the_ts_contract() {
        assert_eq!(parse_non_negative_ms(None, DEFAULT_LOST_EXIT_MS), 30_000);
        assert_eq!(
            parse_non_negative_ms(Some("garbage"), DEFAULT_LOST_EXIT_MS),
            DEFAULT_LOST_EXIT_MS
        );
        assert_eq!(
            parse_non_negative_ms(Some("-1"), DEFAULT_LOST_EXIT_MS),
            DEFAULT_LOST_EXIT_MS
        );
        assert_eq!(
            parse_non_negative_ms(Some("NaN"), DEFAULT_LOST_EXIT_MS),
            DEFAULT_LOST_EXIT_MS
        );
        assert_eq!(parse_non_negative_ms(Some("0"), DEFAULT_LOST_EXIT_MS), 0);
        assert_eq!(
            parse_non_negative_ms(Some("15000"), DEFAULT_LOST_EXIT_MS),
            15_000
        );
        assert_eq!(
            parse_non_negative_ms(Some("15000.5"), DEFAULT_LOST_EXIT_MS),
            15_000
        );
    }

    #[test]
    fn busy_hard_cap_defaults_and_respects_idle_floor() {
        assert_eq!(
            parse_non_negative_ms(None, DEFAULT_BUSY_LOST_HARD_CAP_MS),
            120_000
        );
        assert_eq!(
            parse_non_negative_ms(Some("45000"), DEFAULT_BUSY_LOST_HARD_CAP_MS),
            45_000
        );
        assert_eq!(
            parse_non_negative_ms(Some("5000"), DEFAULT_BUSY_LOST_HARD_CAP_MS).max(30_000),
            30_000
        );
    }

    #[test]
    fn replacement_lock_sits_beside_daemon_sock() {
        assert_eq!(
            replacement_lock_path(Path::new("/tmp/prime-agent-501/daemon.sock")),
            PathBuf::from("/tmp/prime-agent-501/daemon.lock")
        );
        assert_eq!(
            replacement_lock_path(Path::new("/tmp/custom/alt.sock")),
            PathBuf::from("/tmp/custom/alt.sock.flock")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn probe_classifies_live_and_dead_sockets() {
        let dir = crate::test_support::restricted_temp_dir();
        let missing = dir.path().join("missing.sock");
        assert_eq!(
            probe_supervisor_socket(&missing).await,
            SupervisorSocketState::Dead
        );

        let socket = dir.path().join("daemon.sock");
        let listener = pa_types::platform::transport::bind_transport(&socket)
            .await
            .expect("bind");
        assert_eq!(
            probe_supervisor_socket(&socket).await,
            SupervisorSocketState::Live
        );
        drop(listener);
        assert_eq!(
            probe_supervisor_socket(&socket).await,
            SupervisorSocketState::Dead
        );
    }
}
