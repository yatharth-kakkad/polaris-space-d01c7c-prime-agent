//! Supervisor-side inverted index tracking which live workers have read workspace files,
//! so writes from one session quietly notify other resident sessions holding stale views.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use pa_types::daemon::{DaemonWorkerCommand, ExternalFileChange};
use serde_json::{Map, Value};

use super::{ResidentWorker, RouteAdmission, Supervisor, ROUTE_TIMEOUT_MS};

/// Maximum tracked file paths retained per live worker (FIFO eviction).
pub(crate) const MAX_PATHS_PER_WORKER: usize = 512;

const IGNORED_POSIX_PREFIXES: &[&str] = &[
    "/tmp/",
    "/private/tmp/",
    "/var/folders/",
    "/dev/",
    "/proc/",
    "/sys/",
];

const IGNORED_SEGMENTS: &[&str] = &[
    "/.git/",
    "/node_modules/",
    "/target/",
    "/.venv/",
    "/venv/",
    "/.cargo/",
    "/dist/",
    "/build/",
    "/.next/",
    "/.pytest_cache/",
    "/.mypy_cache/",
    "/.ruff_cache/",
    "/__pycache__/",
    "/site-packages/",
    "/dist-packages/",
];

fn normalize_slashes(path: &str) -> String {
    if std::path::MAIN_SEPARATOR == '\\' {
        path.replace('\\', "/")
    } else {
        path.to_string()
    }
}

fn dir_prefix(path: &Path) -> Option<String> {
    let text = path.to_str()?;
    if text.is_empty() {
        return None;
    }
    let normalized = normalize_slashes(text);
    let trimmed = normalized.trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    Some(format!("{trimmed}/"))
}

fn dynamic_ignored_prefixes() -> Vec<String> {
    let mut candidates = Vec::new();
    candidates.push(std::env::temp_dir());
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            candidates.push(Path::new(&home).join(".prime"));
        }
    }
    for var in ["PRIME_AGENT_DIR", "PI_CODING_AGENT_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                candidates.push(val.into());
            }
        }
    }
    let mut prefixes = Vec::new();
    for candidate in candidates {
        if let Some(prefix) = dir_prefix(&candidate) {
            prefixes.push(prefix);
        }
        if let Ok(canon) = std::fs::canonicalize(&candidate) {
            if let Some(prefix) = dir_prefix(&canon) {
                if !prefixes.contains(&prefix) {
                    prefixes.push(prefix);
                }
            }
        }
    }
    prefixes
}

/// Defense-in-depth workspace-only filter matching `rlm.file_guard._is_cross_session_ignored`.
pub(crate) fn is_cross_session_ignored(path: &str) -> bool {
    if path.is_empty() {
        return true;
    }
    let normalized = normalize_slashes(path);
    if normalized.rsplit_once('.').is_some_and(|(_, suffix)| {
        suffix.eq_ignore_ascii_case("pyc") || suffix.eq_ignore_ascii_case("pyo")
    }) {
        return true;
    }
    if IGNORED_POSIX_PREFIXES
        .iter()
        .any(|prefix| normalized.starts_with(prefix))
    {
        return true;
    }
    if IGNORED_SEGMENTS.iter().any(|seg| normalized.contains(seg)) {
        return true;
    }
    dynamic_ignored_prefixes()
        .iter()
        .any(|prefix| normalized.starts_with(prefix))
}

/// Inverted index mapping canonical file paths to live reader worker IDs, with a bounded
/// per-worker FIFO for O(k) cleanup on worker exit.
#[derive(Debug, Default)]
pub(crate) struct FileShiftIndex {
    readers_by_path: HashMap<String, HashSet<String>>,
    paths_by_worker: HashMap<String, VecDeque<String>>,
}

impl FileShiftIndex {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn record_activity(
        &mut self,
        worker_id: &str,
        read_paths: &[String],
        written_paths: &[String],
    ) {
        for path in read_paths.iter().chain(written_paths.iter()) {
            self.record_worker_path(worker_id, path);
        }
    }

    fn record_worker_path(&mut self, worker_id: &str, path: &str) {
        if is_cross_session_ignored(path) {
            return;
        }
        self.record_worker_path_unchecked(worker_id, path);
    }

    #[cfg(test)]
    pub(crate) fn record_worker_path_for_test(&mut self, worker_id: &str, path: &str) {
        self.record_worker_path_unchecked(worker_id, path);
    }

    fn record_worker_path_unchecked(&mut self, worker_id: &str, path: &str) {
        if self
            .readers_by_path
            .get(path)
            .is_some_and(|readers| readers.contains(worker_id))
        {
            return;
        }
        let worker_paths = self
            .paths_by_worker
            .entry(worker_id.to_string())
            .or_default();
        while worker_paths.len() >= MAX_PATHS_PER_WORKER {
            if let Some(evicted) = worker_paths.pop_front() {
                if let Some(readers) = self.readers_by_path.get_mut(&evicted) {
                    readers.remove(worker_id);
                    if readers.is_empty() {
                        self.readers_by_path.remove(&evicted);
                    }
                }
            }
        }
        worker_paths.push_back(path.to_string());
        self.readers_by_path
            .entry(path.to_string())
            .or_default()
            .insert(worker_id.to_string());
    }

    pub(crate) fn other_readers_for_path(&self, path: &str, editor_worker_id: &str) -> Vec<String> {
        if is_cross_session_ignored(path) {
            return Vec::new();
        }
        self.other_readers_for_path_unchecked(path, editor_worker_id)
    }

    fn other_readers_for_path_unchecked(&self, path: &str, editor_worker_id: &str) -> Vec<String> {
        self.readers_by_path
            .get(path)
            .map(|readers| {
                readers
                    .iter()
                    .filter(|wid| wid.as_str() != editor_worker_id)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(crate) fn remove_worker(&mut self, worker_id: &str) {
        let Some(paths) = self.paths_by_worker.remove(worker_id) else {
            return;
        };
        for path in paths {
            if let Some(readers) = self.readers_by_path.get_mut(&path) {
                readers.remove(worker_id);
                if readers.is_empty() {
                    self.readers_by_path.remove(&path);
                }
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.readers_by_path.clear();
        self.paths_by_worker.clear();
    }

    #[cfg(test)]
    pub(crate) fn tracked_path_count(&self) -> usize {
        self.readers_by_path.len()
    }
}

fn extract_string_list(payload: &Value, key: &str) -> Vec<String> {
    payload
        .get(key)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().filter(|s| !s.is_empty()).map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn stat_regular_file(path: &str) -> Option<(i64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    let mtime_ns = {
        use std::os::unix::fs::MetadataExt;
        meta.mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(meta.mtime_nsec())
    };
    #[cfg(not(unix))]
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(0);
    Some((mtime_ns, meta.len()))
}

impl Supervisor {
    /// Update the cross-session file-shift index from a worker's `session_file_activity` frame,
    /// notify other resident workers that previously read any written path, and return `true`
    /// iff the frame carries write/cwd activity that should be broadcast to connected clients.
    pub(crate) fn handle_session_file_activity(
        self: &Arc<Self>,
        resident: &Arc<ResidentWorker>,
        payload: &Value,
    ) -> bool {
        let paths = extract_string_list(payload, "paths");
        let cwds = extract_string_list(payload, "cwds");
        let read_paths = extract_string_list(payload, "readPaths");

        let affected_by_path: Vec<(String, Vec<String>)> = {
            let mut index = self
                .file_shifts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            index.record_activity(&resident.worker_id, &read_paths, &paths);
            paths
                .iter()
                .filter_map(|path| {
                    let targets = index.other_readers_for_path(path, &resident.worker_id);
                    (!targets.is_empty()).then(|| (path.clone(), targets))
                })
                .collect()
        };

        if !affected_by_path.is_empty() {
            let editor_session_id = payload
                .get("activeSessionId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    payload
                        .get("sessionId")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or(&resident.worker_id)
                .to_string();
            let editor_name = {
                let roster = self
                    .roster
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                roster
                    .by_active_session_id(&editor_session_id)
                    .and_then(|entry| entry.summary.get("sessionName").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            };

            let mut changes_by_worker: HashMap<String, Vec<ExternalFileChange>> = HashMap::new();
            for (path, targets) in affected_by_path {
                let Some((mtime_ns, size)) = stat_regular_file(&path) else {
                    continue;
                };
                let change = ExternalFileChange {
                    path,
                    mtime_ns,
                    size,
                    editor_session_id: editor_session_id.clone(),
                    editor_name: editor_name.clone(),
                };
                for target_worker_id in targets {
                    changes_by_worker
                        .entry(target_worker_id)
                        .or_default()
                        .push(change.clone());
                }
            }

            for (target_worker_id, changes) in changes_by_worker {
                let supervisor = Arc::clone(self);
                tokio::spawn(async move {
                    let Some(target) = supervisor.registry.get(&target_worker_id).await else {
                        return;
                    };
                    let route_state = target.route_state();
                    if !route_state.connected || route_state.retired() {
                        return;
                    }
                    let command = DaemonWorkerCommand::WorkerNotifyFileShifted {
                        id: None,
                        changes,
                        rest: Map::default(),
                    };
                    let Ok(cmd_value) = serde_json::to_value(&command) else {
                        return;
                    };
                    let _ = supervisor
                        .route_command_typed(
                            &target,
                            "worker_notify_file_shifted",
                            cmd_value,
                            ROUTE_TIMEOUT_MS,
                            RouteAdmission::SupervisorInternal,
                        )
                        .await;
                });
            }
        }

        !paths.is_empty() || !cwds.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignore_filter_blocks_temp_agent_state_and_vcs_paths() {
        assert!(is_cross_session_ignored(""));
        assert!(is_cross_session_ignored("/tmp/scratch.rs"));
        assert!(is_cross_session_ignored("/private/tmp/scratch.rs"));
        assert!(is_cross_session_ignored("/var/folders/aa/bb/T/file.txt"));
        assert!(is_cross_session_ignored("/workspace/repo/.git/HEAD"));
        assert!(is_cross_session_ignored(
            "/workspace/repo/node_modules/a/b.js"
        ));
        assert!(is_cross_session_ignored("/workspace/repo/target/debug/pa"));
        assert!(is_cross_session_ignored("/workspace/repo/.venv/lib/x.py"));
        assert!(is_cross_session_ignored("/workspace/repo/venv/lib/x.py"));
        assert!(is_cross_session_ignored(
            "/workspace/repo/.cargo/config.toml"
        ));
        assert!(is_cross_session_ignored("/workspace/repo/dist/out.js"));
        assert!(is_cross_session_ignored("/workspace/repo/build/out.o"));
        assert!(is_cross_session_ignored("/workspace/repo/.next/trace"));
        assert!(is_cross_session_ignored("/workspace/repo/.pytest_cache/x"));
        assert!(is_cross_session_ignored("/workspace/repo/.mypy_cache/x"));
        assert!(is_cross_session_ignored("/workspace/repo/.ruff_cache/x"));

        assert!(!is_cross_session_ignored("/workspace/repo/src/lib.rs"));
        assert!(!is_cross_session_ignored(
            "/workspace/worktree-a/src/lib.rs"
        ));
        assert!(!is_cross_session_ignored(
            "/workspace/worktree-b/src/lib.rs"
        ));
    }

    #[test]
    fn ignore_filter_matches_bytecode_suffixes_case_insensitively() {
        for path in [
            "/workspace/src/cache.pyc",
            "/workspace/src/cache.PyC",
            "/workspace/src/cache.pyo",
            "/workspace/src/cache.PyO",
            "/workspace/src/.pYc",
            "/workspace/src/.PYO",
        ] {
            assert!(is_cross_session_ignored(path), "{path}");
        }
        for path in [
            "/workspace/src/cache.py",
            "/workspace/src/cache.pyc/",
            "/workspace/src/cache.pyc.bak",
            "/workspace/src/cache.pycx",
        ] {
            assert!(!is_cross_session_ignored(path), "{path}");
        }
    }

    #[test]
    fn inverted_index_tracks_readers_respects_worktree_disjoint_paths_and_cleans_up_on_exit() {
        let mut index = FileShiftIndex::new();
        index.record_activity("w-a", &["/workspace/wt1/src/lib.rs".to_string()], &[]);
        index.record_activity(
            "w-b",
            &[
                "/workspace/wt1/src/lib.rs".to_string(),
                "/workspace/wt2/src/lib.rs".to_string(),
            ],
            &[],
        );
        // Ignored paths are never indexed.
        index.record_activity("w-b", &["/tmp/ignored.rs".to_string()], &[]);
        assert_eq!(index.tracked_path_count(), 2);

        // Editing wt1 notifies w-b, never self (w-a).
        assert_eq!(
            index.other_readers_for_path("/workspace/wt1/src/lib.rs", "w-a"),
            vec!["w-b".to_string()]
        );
        // Editing wt2 does not notify w-a (disjoint worktree canonical path).
        assert!(index
            .other_readers_for_path("/workspace/wt2/src/lib.rs", "w-b")
            .is_empty());

        // Worker exit cleans up all of w-b's entries in O(k).
        index.remove_worker("w-b");
        assert!(index
            .other_readers_for_path("/workspace/wt1/src/lib.rs", "w-a")
            .is_empty());
        assert_eq!(index.tracked_path_count(), 1);

        index.remove_worker("w-a");
        assert_eq!(index.tracked_path_count(), 0);
    }

    #[test]
    fn per_worker_fifo_bounds_tracked_paths_at_512() {
        let mut index = FileShiftIndex::new();
        for i in 0..(MAX_PATHS_PER_WORKER + 10) {
            index.record_worker_path_for_test("w-1", &format!("/workspace/repo/src/f{i}.rs"));
        }
        assert_eq!(index.tracked_path_count(), MAX_PATHS_PER_WORKER);
        // Oldest 10 paths were evicted; newest path remains.
        assert!(index
            .other_readers_for_path_unchecked("/workspace/repo/src/f0.rs", "w-2")
            .is_empty());
        assert_eq!(
            index.other_readers_for_path_unchecked(
                &format!("/workspace/repo/src/f{}.rs", MAX_PATHS_PER_WORKER + 9),
                "w-2"
            ),
            vec!["w-1".to_string()]
        );
    }

    #[tokio::test]
    async fn pure_read_activity_suppresses_client_broadcast_while_writes_broadcast() {
        let dir = crate::test_support::restricted_temp_dir();
        let agent_dir = dir.path().join("agent");
        std::fs::create_dir_all(&agent_dir).unwrap();
        let supervisor = Arc::new(
            Supervisor::new(crate::supervisor::SupervisorOptions {
                socket_path: dir.path().join("daemon.sock"),
                agent_dir,
            })
            .expect("supervisor"),
        );
        let descriptor: pa_types::daemon::DaemonWorkerDescriptor =
            serde_json::from_value(serde_json::json!({
                "version": 2,
                "workerId": "w-reader",
                "pid": 0,
                "socketPath": "/tmp/none.sock",
                "recoveryJournalPath": dir.path().join("j.jsonl").to_string_lossy(),
                "supervisorSocketPath": "/tmp/none.sock",
                "authenticationToken": "token",
                "rootActiveSessionId": "sess-reader",
                "createdAt": "t",
                "updatedAt": "t",
                "lifecycle": "ready",
                "createCommand": {},
                "consecutiveFailures": 0,
            }))
            .expect("descriptor");
        let resident = Arc::new(ResidentWorker::new(
            "w-reader".to_string(),
            descriptor,
            dir.path().join("w-reader.descriptor.json"),
        ));

        // Pure read frame updates the index but MUST NOT broadcast to Polaris/clients.
        let should_broadcast_reads = supervisor.handle_session_file_activity(
            &resident,
            &serde_json::json!({
                "type": "session_file_activity",
                "activeSessionId": "sess-reader",
                "sessionId": "sess-reader",
                "paths": [],
                "cwds": [],
                "readPaths": ["/workspace/repo/src/lib.rs"]
            }),
        );
        assert!(!should_broadcast_reads);
        assert_eq!(
            supervisor
                .file_shifts
                .lock()
                .unwrap()
                .other_readers_for_path("/workspace/repo/src/lib.rs", "w-other"),
            vec!["w-reader".to_string()]
        );

        // Write/cwd frame DOES broadcast to clients.
        let should_broadcast_write = supervisor.handle_session_file_activity(
            &resident,
            &serde_json::json!({
                "type": "session_file_activity",
                "activeSessionId": "sess-reader",
                "sessionId": "sess-reader",
                "paths": ["/workspace/repo/src/lib.rs"],
                "cwds": []
            }),
        );
        assert!(should_broadcast_write);
    }

    #[tokio::test]
    async fn worker_notify_file_shifted_does_not_wake_idle_worker_and_dedups_and_withdraws() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().join("workspace");
        std::fs::create_dir_all(&cwd).unwrap();
        let sessions_dir = dir.path().join("sessions");
        std::fs::create_dir_all(&sessions_dir).unwrap();
        let config = crate::worker::WorkerConfig {
            socket_path: dir.path().join("shift-worker.sock"),
            supervisor_socket_path: std::path::PathBuf::new(),
            token: "token".to_string(),
            worker_instance_id: String::new(),
            active_session_id: "shift-sess".to_string(),
            agent_dir: dir.path().join("agent"),
            recovery_journal_path: dir.path().join("shift-recovery.jsonl"),
            telemetry_disabled: Some(true),
            script: Some(serde_json::json!({ "responses": ["ack"] })),
        };
        let worker = Arc::new(crate::worker::Worker::new(config, None));
        let created = worker
            .dispatch(
                "create",
                &serde_json::json!({
                    "cwd": cwd.display().to_string(),
                    "sessionDir": sessions_dir.display().to_string(),
                    "name": "shift-target",
                }),
            )
            .await;
        assert!(created.success, "create failed: {created:?}");

        let notify_payload = serde_json::json!({
            "type": "worker_notify_file_shifted",
            "changes": [
                {
                    "path": "/workspace/repo/src/a.rs",
                    "mtimeNs": 1000,
                    "size": 50,
                    "editorSessionId": "sess-editor",
                    "editorName": "editor-worker"
                },
                {
                    "path": "/workspace/repo/src/b.rs",
                    "mtimeNs": 2000,
                    "size": 60,
                    "editorSessionId": "sess-editor",
                    "editorName": "editor-worker"
                }
            ]
        });
        let resp = worker
            .dispatch("worker_notify_file_shifted", &notify_payload)
            .await;
        assert!(resp.success, "notify failed: {resp:?}");

        // Worker remains completely idle with empty queue (no idle wake, no queued actions).
        let state = worker.dispatch("get_state", &serde_json::json!({})).await;
        assert!(state.success);
        let state_data = state.data.unwrap();
        assert_eq!(state_data["isStreaming"], serde_json::json!(false));
        let queue = worker.dispatch("get_queue", &serde_json::json!({})).await;
        assert!(queue.success);
        let queue_data = queue.data.unwrap();
        assert!(queue_data["steering"].as_array().unwrap().is_empty());
        assert!(queue_data["followUp"].as_array().unwrap().is_empty());
        assert_eq!(worker.pending_file_shifts.lock().unwrap().pending_len(), 2);

        // Self-read of a.rs withdraws its stale notice before drain.
        worker
            .pending_file_shifts
            .lock()
            .unwrap()
            .mark_self_activity(&[], &["/workspace/repo/src/a.rs".to_string()]);
        assert_eq!(worker.pending_file_shifts.lock().unwrap().pending_len(), 1);

        // Draining delivers only b.rs and records its revision; re-notifying same revision is deduped.
        let note = worker
            .pending_file_shifts
            .lock()
            .unwrap()
            .take_tool_result_note()
            .expect("b.rs note");
        assert!(note.contains("/workspace/repo/src/b.rs (edited by editor-worker)"));
        assert!(!note.contains("/workspace/repo/src/a.rs"));

        let dup_resp = worker
            .dispatch(
                "worker_notify_file_shifted",
                &serde_json::json!({
                    "changes": [{
                        "path": "/workspace/repo/src/b.rs",
                        "mtimeNs": 2000,
                        "size": 60,
                        "editorSessionId": "sess-editor",
                        "editorName": "editor-worker"
                    }]
                }),
            )
            .await;
        assert!(dup_resp.success);
        assert!(worker.pending_file_shifts.lock().unwrap().is_empty());
    }
}
