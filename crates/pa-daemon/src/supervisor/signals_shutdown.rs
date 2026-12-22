//! Shutdown and signal handling: the drain arms, the shutdown entry, and the
//! daemon-closing shutdown event.
use std::collections::HashSet;
use std::time::Duration;

use super::{
    join_all, json, load_descriptors, socket, Arc, Ordering, ResidentWorker, RouteAdmission,
    Supervisor, Value, WorkerTransition,
};
// The only use is the broadcast inside the unix begin_signal_drain arm.
#[cfg(unix)]
use super::ClientRouting;
// The only use sits behind the unix update-drain arm below.
#[cfg(unix)]
use super::PrepareState;

/// Env override for the bounded graceful signal-drain deadline (ms).
pub const SHUTDOWN_DRAIN_TIMEOUT_ENV: &str = "PA_DAEMON_SHUTDOWN_DRAIN_TIMEOUT_MS";
/// Env override for the post-drain SIGTERM grace before SIGKILL (ms).
pub const SHUTDOWN_TERM_GRACE_ENV: &str = "PA_DAEMON_SHUTDOWN_TERM_GRACE_MS";

const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_MS: u64 = 10_000;
const DEFAULT_SHUTDOWN_TERM_GRACE_MS: u64 = 2_000;
const SHUTDOWN_KILL_VERIFY: Duration = Duration::from_secs(2);
const SHUTDOWN_EXIT_POLL: Duration = Duration::from_millis(25);

fn duration_from_env_ms(var: &str, default_ms: u64) -> Duration {
    let ms = std::env::var(var)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|ms| *ms > 0)
        .unwrap_or(default_ms);
    Duration::from_millis(ms)
}

/// The non-update `daemon_closing` frame: every connected client learns the daemon is
/// going down for a shutdown.
pub(super) fn daemon_closing_shutdown_event() -> Value {
    json!({ "type": "daemon_closing", "reason": "shutdown" })
}

/// Wait until a worker process exits cleanly after acknowledging `shutdown`,
/// bounded by `deadline`. Returns `true` if the process is gone before `deadline`.
async fn wait_worker_exited_by(
    pid: u32,
    start_id: Option<&str>,
    deadline: tokio::time::Instant,
) -> bool {
    if pid == 0 {
        return true;
    }
    loop {
        let probe_start = start_id.map(str::to_string);
        let gone = tokio::task::spawn_blocking(move || {
            pa_types::platform::process::RecordedProcess::probe(pid, probe_start.as_deref())
                == pa_types::platform::process::RecordedProcess::Gone
        })
        .await
        .unwrap_or(false);
        if gone {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(SHUTDOWN_EXIT_POLL).await;
    }
}

impl Supervisor {
    /// Run the one terminal stop pass, whichever connection first reaches it: the stop
    /// must still start even if the initiating client disconnects. `shutdown_started`
    /// is the one-owner gate.
    pub(super) async fn ensure_shutdown_started(self: &Arc<Self>) {
        if self.shutdown_started.swap(true, Ordering::SeqCst) {
            return;
        }
        self.begin_shutdown().await;
    }

    /// Collect every live worker owned by this supervisor: registered residents,
    /// any live persisted descriptors not yet in the registry (e.g. during boot
    /// adoption), and any live registered PIDs not already represented.
    async fn collect_shutdown_targets(
        self: &Arc<Self>,
    ) -> (Vec<Arc<ResidentWorker>>, Vec<(String, u32, Option<String>)>) {
        let mut residents = self.registry.list().await;
        let mut seen_worker_ids: HashSet<String> = residents
            .iter()
            .map(|resident| resident.worker_id.clone())
            .collect();
        let mut seen_pids: HashSet<u32> = HashSet::new();
        for resident in &residents {
            let pid = resident.descriptor.lock().await.pid as u32;
            if pid > 0 {
                seen_pids.insert(pid);
            }
        }

        // Sweep persisted descriptors for this socket so workers still being
        // adopted at boot are never missed by shutdown.
        for (path, mut descriptor) in
            load_descriptors(&self.descriptor_dir, &self.options.socket_path)
        {
            if seen_worker_ids.contains(&descriptor.worker_id) {
                continue;
            }
            let pid = descriptor.pid as u32;
            let expected = descriptor.process_start_id.clone();
            let proc_live = if pid > 0 {
                tokio::task::spawn_blocking(move || {
                    pa_types::platform::process::RecordedProcess::probe(pid, expected.as_deref())
                        == pa_types::platform::process::RecordedProcess::Live
                })
                .await
                .unwrap_or(false)
            } else {
                false
            };
            let socket_live = socket::can_connect(
                std::path::Path::new(&descriptor.socket_path),
                Duration::from_millis(200),
            )
            .await;
            if !proc_live && !socket_live {
                continue;
            }
            if proc_live && descriptor.process_start_id.is_none() {
                descriptor.process_start_id = crate::protocol::process_start_id(pid);
            }
            seen_worker_ids.insert(descriptor.worker_id.clone());
            if pid > 0 {
                seen_pids.insert(pid);
            }
            residents.push(ResidentWorker::new(
                descriptor.worker_id.clone(),
                descriptor,
                path,
            ));
        }

        // Belt: any worker that registered (epoch 1, 2, ...) whose live PID is
        // not already in `residents`.
        let mut extra_pids = Vec::new();
        for record in self.registry.list_registrations().await {
            let pid = record.registration.pid as u32;
            if pid == 0 || seen_pids.contains(&pid) {
                continue;
            }
            let alive = tokio::task::spawn_blocking(move || {
                crate::lease::is_process_alive(pid).unwrap_or(false)
            })
            .await
            .unwrap_or(false);
            if alive {
                seen_pids.insert(pid);
                let start_id = crate::protocol::process_start_id(pid);
                extra_pids.push((record.registration.active_session_id, pid, start_id));
            }
        }

        (residents, extra_pids)
    }

    /// Gracefully shut down one worker within `drain_deadline`, then escalate
    /// with SIGTERM -> `term_grace` -> SIGKILL if it survives past the deadline.
    async fn shutdown_one_resident(
        self: &Arc<Self>,
        resident: Arc<ResidentWorker>,
        drain_deadline: tokio::time::Instant,
        term_grace: Duration,
    ) {
        resident.transition(WorkerTransition::RetireStopped);
        // Persist stop tombstone before telling the worker (resumable stop
        // variant); log and continue on error so a tombstone write failure
        // never leaks a live orphaned worker.
        if self.persist_stop_tombstone_stop(&resident).await.is_err() {
            self.log_line(&format!(
                "session worker {} stop tombstone could not persist; proceeding with shutdown escalation",
                resident.worker_id
            ));
        }

        // Ensure a disconnected resident (e.g. epoch-2 re-register or disk-only
        // boot adoption race) gets a best-effort connection so it can flush its
        // recovery journal cleanly on routed `shutdown`.
        if resident.cmd_tx.lock().await.is_none() {
            let connect_limit =
                (tokio::time::Instant::now() + Duration::from_secs(1)).min(drain_deadline);
            if connect_limit > tokio::time::Instant::now() {
                let _ = self.connect_worker_for_stop(&resident, connect_limit).await;
            }
        }

        let remaining_ms = drain_deadline
            .saturating_duration_since(tokio::time::Instant::now())
            .as_millis() as u64;
        let routed_ok = if remaining_ms > 0 {
            matches!(
                self.route_command_typed(
                    &resident,
                    "shutdown",
                    json!({ "daemonShutdown": true }),
                    remaining_ms,
                    RouteAdmission::SupervisorInternal,
                )
                .await,
                Ok(response) if response.success
            )
        } else {
            false
        };

        let (pid, start_id) = {
            let mut descriptor = resident.descriptor.lock().await;
            let pid = descriptor.pid as u32;
            if pid > 0 && descriptor.process_start_id.is_none() {
                descriptor.process_start_id = crate::protocol::process_start_id(pid);
            }
            (pid, descriptor.process_start_id.clone())
        };

        // If the worker acknowledged `shutdown`, wait up to the remaining drain
        // budget for its own `exit_after_close()` before escalating to SIGTERM.
        if routed_ok && pid > 0 {
            let _ = wait_worker_exited_by(pid, start_id.as_deref(), drain_deadline).await;
        }

        // Escalate any survivor (SIGTERM -> term_grace -> SIGKILL -> verify),
        // reap dead-worker orphan process groups, and preserve the recovery
        // journal + descriptor when an in-flight turn was interrupted.
        self.retire_worker_after_stop_with_budgets(
            &resident,
            /*keep_interrupted_work*/ true,
            Some((term_grace, SHUTDOWN_KILL_VERIFY)),
        )
        .await;
    }

    pub(super) async fn begin_shutdown(self: &Arc<Self>) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let drain_timeout = duration_from_env_ms(
            SHUTDOWN_DRAIN_TIMEOUT_ENV,
            DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_MS,
        );
        let term_grace =
            duration_from_env_ms(SHUTDOWN_TERM_GRACE_ENV, DEFAULT_SHUTDOWN_TERM_GRACE_MS);
        let drain_deadline = tokio::time::Instant::now() + drain_timeout;

        let (residents, extra_pids) = self.collect_shutdown_targets().await;

        // Fan out across ALL workers concurrently so one busy/stuck worker can
        // never starve idle or epoch-2 re-registered workers behind it.
        join_all(residents.into_iter().map(|resident| {
            let supervisor = Arc::clone(self);
            async move {
                supervisor
                    .shutdown_one_resident(resident, drain_deadline, term_grace)
                    .await;
            }
        }))
        .await;

        if !extra_pids.is_empty() {
            join_all(extra_pids.into_iter().map(|(worker_id, pid, start_id)| {
                let supervisor = Arc::clone(self);
                async move {
                    let outcome = crate::boot_reap::stop_process_with_budgets(
                        pid,
                        start_id,
                        term_grace,
                        SHUTDOWN_KILL_VERIFY,
                    )
                    .await;
                    supervisor.log_line(&format!(
                        "shutdown fallback sweep: registered worker {worker_id} (pid {pid}) - {outcome:?}"
                    ));
                }
            }))
            .await;
        }

        self.registry.clear().await;
        self.file_shifts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        // The workers are all stopped now, so the accept loop may exit; the gate alone
        // is not enough — an inbound connection could fall the loop out mid-stop.
        self.accept_exit.store(true, Ordering::SeqCst);
        self.shutdown_notify.notify_one();
    }

    /// Best-effort bounded cleanup run before `std::process::exit(0)` on a
    /// forced second shutdown signal: terminates surviving tracked workers and
    /// unlinks `daemon.sock` if it still belongs to this supervisor's bound inode.
    #[cfg(unix)]
    pub(crate) async fn force_exit_cleanup(self: &Arc<Self>) {
        let _ = tokio::time::timeout(Duration::from_millis(250), async {
            let (residents, extra_pids) = self.collect_shutdown_targets().await;
            let mut targets: Vec<(u32, Option<String>)> = Vec::new();
            for resident in residents {
                let desc = resident.descriptor.lock().await;
                let pid = desc.pid as u32;
                if pid > 0 {
                    targets.push((pid, desc.process_start_id.clone()));
                }
            }
            for (_, pid, start_id) in extra_pids {
                targets.push((pid, start_id));
            }
            for (pid, start_id) in targets {
                if pa_types::platform::process::RecordedProcess::probe(pid, start_id.as_deref())
                    == pa_types::platform::process::RecordedProcess::Live
                {
                    let _ = pa_core::platform::process::kill_pid(
                        pid as i32,
                        pa_core::platform::process::Signal::Kill,
                    );
                }
            }
        })
        .await;
        let expected_identity = self.bound_socket_identity.lock().unwrap().clone();
        if expected_identity.is_some() {
            socket::cleanup_socket_path(&self.options.socket_path, expected_identity);
        }
    }

    /// The OS-signal drain step (the loop in `crate::signal_drain` runs this once per
    /// signal): the first signal enters the graceful drain; any later signal, or one
    /// that finds a shutdown or update exit already committed, force-exits. Returns
    /// `true` when this call started the drain; `false` when one was already in flight.
    /// A signal that finds `Stopping` or `accept_exit` published never flips the gate.
    #[cfg(unix)]
    pub(crate) fn begin_signal_drain(self: &Arc<Self>) -> bool {
        if self.update_prepare.active_state() == Some(PrepareState::Stopping)
            || self.accept_exit.load(Ordering::SeqCst)
            || self.shutting_down.swap(true, Ordering::SeqCst)
        {
            return false;
        }
        self.log_line(
            "received shutdown signal; entering graceful drain: new client commands refused, running turns settle through the workers' routed shutdown",
        );
        let _ = self.events.send((
            ClientRouting::Broadcast,
            std::sync::Arc::new(daemon_closing_shutdown_event()),
        ));
        let supervisor = Arc::clone(self);
        tokio::spawn(async move {
            supervisor.ensure_shutdown_started().await;
        });
        true
    }
}
