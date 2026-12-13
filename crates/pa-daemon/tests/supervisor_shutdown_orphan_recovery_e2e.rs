//! Regression tests for supervisor SIGTERM drain (F1) and SIGKILL
//! replacement-supervisor launch + live-worker re-adoption (F2).
// Narrowing casts sit at OS pid/file-size boundaries; too_many_lines is style-only for e2e tests.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use pa_daemon::descriptor::WorkerDescriptor;
use pa_daemon::journal::WorkerRecoveryJournal;
use pa_types::platform::process::{is_process_alive, process_start_id, RecordedProcess};
use serde_json::{json, Value};

struct ProcessGuard {
    child: Child,
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Best-effort cleanup of any spawned replacement supervisor or workers so a
/// failing assertion never leaves stray processes behind.
struct PidCleanup {
    pids: Vec<(u32, Option<String>)>,
}

impl PidCleanup {
    fn new() -> Self {
        Self { pids: Vec::new() }
    }

    fn track(&mut self, pid: u32, start_id: Option<String>) {
        if pid > 0 {
            self.pids.push((pid, start_id));
        }
    }
}

impl Drop for PidCleanup {
    fn drop(&mut self) {
        for (pid, start_id) in &self.pids {
            if RecordedProcess::probe(*pid, start_id.as_deref()) == RecordedProcess::Live {
                let _ = pa_core::platform::process::kill_pid(
                    *pid as i32,
                    pa_core::platform::process::Signal::Kill,
                );
            }
        }
    }
}

fn short_temp_dir() -> tempfile::TempDir {
    tempfile::tempdir_in(Path::new("/tmp").canonicalize().expect("canonical /tmp"))
        .expect("temp dir in /tmp")
}

fn spawn_supervisor(socket: &Path, agent_dir: &Path) -> ProcessGuard {
    std::fs::create_dir_all(agent_dir).expect("agent dir");
    let child = Command::new(env!("CARGO_BIN_EXE_pa-daemon"))
        .arg("supervisor")
        .arg("--socket")
        .arg(socket)
        .arg("--agent-dir")
        .arg(agent_dir)
        .env("PRIME_AGENT_CODING_AGENT_DIR", agent_dir)
        .env_remove("PA_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn pa-daemon supervisor");
    ProcessGuard { child }
}

fn wait_socket_ready(socket: &Path, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        if UnixStream::connect(socket).is_ok() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "supervisor socket {} did not become ready within {timeout:?}",
            socket.display()
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

struct Client {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
}

impl Client {
    fn connect(socket: &Path) -> (Self, Value) {
        let stream = UnixStream::connect(socket).expect("connect supervisor socket");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("set read timeout");
        let writer = stream.try_clone().expect("clone stream");
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).expect("read daemon_hello");
        let hello: Value = serde_json::from_str(line.trim()).expect("parse daemon_hello");
        (Self { reader, writer }, hello)
    }

    fn request(&mut self, id: &str, command: &Value) -> Value {
        let envelope = json!({
            "type": "command",
            "id": id,
            "protocol": {
                "name": "prime-agent.daemon",
                "version": pa_types::daemon::DAEMON_PROTOCOL_VERSION,
            },
            "command": command,
        });
        let mut raw = serde_json::to_string(&envelope).expect("serialize envelope");
        raw.push('\n');
        self.writer
            .write_all(raw.as_bytes())
            .expect("write command");
        self.writer.flush().expect("flush command");
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for reply {id}"
            );
            let mut line = String::new();
            let n = self.reader.read_line(&mut line).expect("read line");
            assert!(n > 0, "supervisor closed connection waiting for {id}");
            if let Ok(value) = serde_json::from_str::<Value>(line.trim()) {
                if value.get("id").and_then(Value::as_str) == Some(id) {
                    return value;
                }
            }
        }
    }
}

fn load_descriptor(agent_dir: &Path, socket: &Path, worker_id: &str) -> WorkerDescriptor {
    let path =
        pa_daemon::descriptor::descriptor_dir(agent_dir, socket).join(format!("{worker_id}.json"));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Ok(desc) = serde_json::from_str::<WorkerDescriptor>(&content) {
                if desc.pid > 0 {
                    return desc;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "descriptor {} never became ready",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn worker_still_alive(pid: u32, start_id: Option<&str>) -> bool {
    match RecordedProcess::probe(pid, start_id) {
        RecordedProcess::Live => true,
        RecordedProcess::Gone => false,
        RecordedProcess::Unknown => is_process_alive(pid).unwrap_or(false),
    }
}

/// Test 1 (F1): Start supervisor with 3 workers (2 idle + 1 mid-turn running a
/// 60s tool command). Send SIGTERM to supervisor. Assert: within 15s zero worker
/// processes remain alive, `daemon.sock` does not exist on disk, and the
/// recovery journal records the interrupted in-flight turn.
#[test]
fn sigterm_drains_all_workers_removes_socket_and_records_interrupted_turn() {
    let dir = short_temp_dir();
    let socket = dir.path().join("daemon.sock");
    let agent_dir = dir.path().join("agent");
    let sessions_dir = agent_dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).expect("sessions dir");

    let mut cleanup = PidCleanup::new();
    let mut daemon = spawn_supervisor(&socket, &agent_dir);
    wait_socket_ready(&socket, Duration::from_secs(10));
    let (mut client, hello) = Client::connect(&socket);
    assert_eq!(hello["type"], "daemon_hello");

    let mut worker_ids = Vec::new();
    // 2 idle workers (complete one short turn so they settle idle).
    for idx in 0..2 {
        let script = dir.path().join(format!("idle-{idx}.json"));
        std::fs::write(
            &script,
            json!({ "responses": [{ "text": format!("idle-{idx}"), "delayMs": 10 }] }).to_string(),
        )
        .expect("write idle script");
        let created = client.request(
            &format!("create-idle-{idx}"),
            &json!({
                "type": "create",
                "config": {
                    "cwd": dir.path().to_string_lossy(),
                    "sessionDir": sessions_dir.to_string_lossy(),
                    "script": script.to_string_lossy(),
                },
            }),
        );
        assert_eq!(created["success"], true, "create idle-{idx}: {created}");
        let id = created["data"]["id"]
            .as_str()
            .expect("idle worker id")
            .to_string();
        let done = client.request(
            &format!("prompt-idle-{idx}"),
            &json!({
                "type": "prompt_and_wait",
                "activeSessionId": id,
                "message": "hello",
            }),
        );
        assert_eq!(done["success"], true, "prompt idle-{idx}: {done}");
        worker_ids.push(id);
    }

    // 1 busy worker mid-turn running a long 60s tool call (models `sleep 60`).
    let busy_script = dir.path().join("busy.json");
    std::fs::write(
        &busy_script,
        json!({
            "responses": [{
                "text": "running long command",
                "toolCalls": [{
                    "toolCallId": "call-sleep-60",
                    "toolName": "bash",
                    "args": { "command": "sleep 60" },
                    "result": "slept",
                    "delayMs": 60_000,
                }],
            }]
        })
        .to_string(),
    )
    .expect("write busy script");
    let created_busy = client.request(
        "create-busy",
        &json!({
            "type": "create",
            "config": {
                "cwd": dir.path().to_string_lossy(),
                "sessionDir": sessions_dir.to_string_lossy(),
                "script": busy_script.to_string_lossy(),
            },
        }),
    );
    assert_eq!(created_busy["success"], true, "create busy: {created_busy}");
    let busy_id = created_busy["data"]["id"]
        .as_str()
        .expect("busy worker id")
        .to_string();
    let busy_session_file = created_busy["data"]["sessionFile"]
        .as_str()
        .expect("busy session file")
        .to_string();
    worker_ids.push(busy_id.clone());

    let prompted = client.request(
        "prompt-busy",
        &json!({
            "type": "prompt",
            "activeSessionId": busy_id,
            "message": "run sleep 60",
        }),
    );
    assert_eq!(prompted["success"], true, "prompt busy: {prompted}");

    // Wait until the busy turn is genuinely mid-tool-call and journaled.
    let busy_descriptor = load_descriptor(&agent_dir, &socket, &busy_id);
    let busy_journal_path = PathBuf::from(&busy_descriptor.recovery_journal_path);
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    while !(WorkerRecoveryJournal::read_interrupted(&busy_journal_path)
        && std::fs::read_to_string(&busy_session_file)
            .unwrap_or_default()
            .contains("call-sleep-60"))
    {
        assert!(
            Instant::now() < ready_deadline,
            "busy worker never entered its in-flight tool call"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    let mut tracked_workers = Vec::new();
    for wid in &worker_ids {
        let desc = load_descriptor(&agent_dir, &socket, wid);
        let pid = desc.pid as u32;
        let start_id = desc
            .process_start_id
            .clone()
            .or_else(|| process_start_id(pid));
        assert!(
            worker_still_alive(pid, start_id.as_deref()),
            "worker {wid} (pid {pid}) must be alive before SIGTERM"
        );
        cleanup.track(pid, start_id.clone());
        tracked_workers.push((wid.clone(), pid, start_id));
    }

    // Send SIGTERM to the supervisor and enforce a strict 15s total budget.
    let started = Instant::now();
    let deadline = started + Duration::from_secs(15);
    let status = Command::new("kill")
        .arg("-TERM")
        .arg(daemon.child.id().to_string())
        .status()
        .expect("send SIGTERM to supervisor");
    assert!(status.success(), "kill -TERM failed");

    let exit_status = loop {
        if let Some(status) = daemon.child.try_wait().expect("poll supervisor") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "supervisor did not exit within 15s after SIGTERM"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        exit_status.success(),
        "supervisor must exit 0 on graceful SIGTERM drain, got {exit_status}"
    );

    // Every worker process must be dead within the 15s budget.
    for (wid, pid, start_id) in &tracked_workers {
        while worker_still_alive(*pid, start_id.as_deref()) {
            assert!(
                Instant::now() < deadline,
                "worker {wid} (pid {pid}) survived supervisor SIGTERM past 15s"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    // daemon.sock must not exist on disk.
    assert!(
        std::fs::symlink_metadata(&socket).is_err(),
        "daemon.sock must be unlinked on supervisor exit: {}",
        socket.display()
    );

    // The recovery journal must exist and record the interrupted in-flight turn.
    assert!(
        busy_journal_path.exists(),
        "busy worker recovery journal must be preserved: {}",
        busy_journal_path.display()
    );
    assert!(
        WorkerRecoveryJournal::read_interrupted(&busy_journal_path),
        "recovery journal must record the interrupted in-flight turn (busy=true)"
    );
}

/// Test 2 (F2): Start supervisor with 2 idle workers alive. Send SIGKILL to the
/// supervisor (so no drain runs). Assert: a replacement supervisor is listening
/// on the socket within 10s AND both workers re-register as live
/// (`was_alive: true`) rather than being restored dead from disk.
#[test]
fn sigkill_triggers_replacement_supervisor_and_live_worker_readoption() {
    let dir = short_temp_dir();
    let socket = dir.path().join("daemon.sock");
    let agent_dir = dir.path().join("agent");
    let sessions_dir = agent_dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).expect("sessions dir");

    let mut cleanup = PidCleanup::new();
    let mut daemon = spawn_supervisor(&socket, &agent_dir);
    wait_socket_ready(&socket, Duration::from_secs(10));
    let orig_supervisor_pid = daemon.child.id();
    let (mut client, hello) = Client::connect(&socket);
    assert_eq!(hello["type"], "daemon_hello");

    let mut worker_records = Vec::new();
    for idx in 0..2 {
        let script = dir.path().join(format!("idle-survive-{idx}.json"));
        std::fs::write(
            &script,
            json!({ "responses": [{ "text": format!("ok-{idx}"), "delayMs": 10 }] }).to_string(),
        )
        .expect("write script");
        let created = client.request(
            &format!("c-{idx}"),
            &json!({
                "type": "create",
                "config": {
                    "cwd": dir.path().to_string_lossy(),
                    "sessionDir": sessions_dir.to_string_lossy(),
                    "script": script.to_string_lossy(),
                },
            }),
        );
        assert_eq!(created["success"], true, "create {idx}: {created}");
        let id = created["data"]["id"]
            .as_str()
            .expect("worker id")
            .to_string();
        let done = client.request(
            &format!("p-{idx}"),
            &json!({
                "type": "prompt_and_wait",
                "activeSessionId": id,
                "message": "hi",
            }),
        );
        assert_eq!(done["success"], true, "prompt {idx}: {done}");

        let desc = load_descriptor(&agent_dir, &socket, &id);
        let pid = desc.pid as u32;
        let start_id = desc
            .process_start_id
            .clone()
            .or_else(|| process_start_id(pid));
        assert!(
            worker_still_alive(pid, start_id.as_deref()),
            "idle worker {id} (pid {pid}) must be alive"
        );
        cleanup.track(pid, start_id.clone());
        worker_records.push((id, pid, start_id));
    }
    drop(client);

    let log_path = pa_daemon::paths::daemon_log_path(&socket, &agent_dir);
    let log_offset = std::fs::metadata(&log_path).map_or(0, |m| m.len() as usize);

    // Send SIGKILL to the supervisor (no drain runs).
    daemon.child.kill().expect("SIGKILL supervisor");
    let _ = daemon.child.wait();

    // Within 10s, a replacement supervisor must be listening on `socket`.
    let deadline = Instant::now() + Duration::from_secs(10);
    let (mut client2, replacement_pid) = loop {
        if let Ok(stream) = UnixStream::connect(&socket) {
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");
            let writer = stream.try_clone().expect("clone stream");
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            if reader.read_line(&mut line).is_ok() && !line.trim().is_empty() {
                if let Ok(hello) = serde_json::from_str::<Value>(line.trim()) {
                    if hello["type"] == "daemon_hello" {
                        if let Some(pid) = hello["supervisorPid"].as_u64() {
                            if pid as u32 != orig_supervisor_pid {
                                let pid = pid as u32;
                                cleanup.track(pid, process_start_id(pid));
                                break (Client { reader, writer }, pid);
                            }
                        }
                    }
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "replacement supervisor did not start listening on {} within 10s after SIGKILL; log:\n{}",
            socket.display(),
            std::fs::read_to_string(&log_path).unwrap_or_default()
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_ne!(
        replacement_pid, orig_supervisor_pid,
        "replacement supervisor must be a new process"
    );

    // Wait for both workers to be present on the replacement supervisor's `list`.
    let list_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let list = client2.request("list", &json!({ "type": "list" }));
        if list["success"] == true {
            let ids: Vec<String> = list["data"]["sessions"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|row| row["id"].as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if worker_records
                .iter()
                .all(|(id, _, _)| ids.iter().any(|found| found == id))
            {
                break;
            }
        }
        assert!(
            Instant::now() < list_deadline,
            "both live idle workers did not appear in replacement supervisor list; log:\n{}",
            std::fs::read_to_string(&log_path).unwrap_or_default()
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Both workers must still be the EXACT SAME live processes (not restored dead from disk).
    for (id, orig_pid, orig_start_id) in &worker_records {
        assert!(
            worker_still_alive(*orig_pid, orig_start_id.as_deref()),
            "worker {id} (pid {orig_pid}) died instead of being adopted live"
        );
        let desc = load_descriptor(&agent_dir, &socket, id);
        assert_eq!(
            desc.pid as u32, *orig_pid,
            "worker {id} descriptor pid changed — restored dead instead of adopted live"
        );
    }

    // Log must record live adoption (`was alive: true`), never `(was alive: false)`.
    let new_log = std::fs::read_to_string(&log_path).unwrap_or_default();
    let tail = if new_log.len() >= log_offset {
        &new_log[log_offset..]
    } else {
        new_log.as_str()
    };
    for (id, _, _) in &worker_records {
        assert!(
            !tail.contains(&format!("adopted session worker {id} (was alive: false)")),
            "worker {id} was restored dead from disk instead of adopted live!\n{tail}"
        );
        assert!(
            tail.contains(&format!("adopted session worker {id} (was alive: true)"))
                || tail.contains(&format!(
                    "adopted session worker {id} via self-registration (was alive: true)"
                )),
            "expected live adoption log line for worker {id} (`was alive: true`), got:\n{tail}"
        );
    }

    // Shut down replacement supervisor cleanly at test end.
    let sd = client2.request("sd", &json!({ "type": "shutdown" }));
    assert_eq!(sd["success"], true, "shutdown replacement supervisor: {sd}");
    let shutdown_deadline = Instant::now() + Duration::from_secs(10);
    while worker_still_alive(replacement_pid, None) && Instant::now() < shutdown_deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
}
