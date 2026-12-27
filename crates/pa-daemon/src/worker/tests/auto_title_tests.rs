//! Auto-titling of brand-new unnamed root chats on their first user prompt.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::*;
use crate::engine::{EngineEvent, PromptRequest};
use crate::worker::WorkerConfig;

struct AutoTitleEngine {
    calls: Arc<AtomicUsize>,
    title: Option<String>,
    started: Option<Arc<tokio::sync::Notify>>,
    release: Option<Arc<tokio::sync::Notify>>,
    finished: Arc<tokio::sync::Notify>,
}

type GatedTitleFixture = (
    Arc<AutoTitleEngine>,
    Arc<AtomicUsize>,
    Arc<tokio::sync::Notify>,
    Arc<tokio::sync::Notify>,
    Arc<tokio::sync::Notify>,
);

impl AutoTitleEngine {
    fn immediate(title: Option<&str>) -> (Arc<Self>, Arc<AtomicUsize>, Arc<tokio::sync::Notify>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let finished = Arc::new(tokio::sync::Notify::new());
        let engine = Arc::new(Self {
            calls: Arc::clone(&calls),
            title: title.map(str::to_string),
            started: None,
            release: None,
            finished: Arc::clone(&finished),
        });
        (engine, calls, finished)
    }

    fn gated(title: Option<&str>) -> GatedTitleFixture {
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let finished = Arc::new(tokio::sync::Notify::new());
        let engine = Arc::new(Self {
            calls: Arc::clone(&calls),
            title: title.map(str::to_string),
            started: Some(Arc::clone(&started)),
            release: Some(Arc::clone(&release)),
            finished: Arc::clone(&finished),
        });
        (engine, calls, started, release, finished)
    }
}

impl SessionEngine for AutoTitleEngine {
    fn run_prompt(
        &self,
        _: usize,
        _: PromptRequest,
        _: &dyn Fn() -> bool,
        _: &mut dyn FnMut(EngineEvent) -> bool,
    ) {
    }

    fn run_side_question(
        &self,
        request: crate::engine::SideQuestionRequest,
        signal: &pa_agent::abort::AbortSignal,
        sink: &pa_core::session_engine::side_question::SideQuestionSink,
    ) -> crate::engine::SideQuestionOutcome {
        crate::engine::ScriptedEngine::default().run_side_question(request, signal, sink)
    }

    fn run_compaction(
        &self,
        request: crate::engine::CompactionRequest,
        signal: &pa_agent::abort::AbortSignal,
    ) -> crate::engine::CompactionOutcome {
        crate::engine::ScriptedEngine::default().run_compaction(request, signal)
    }

    fn run_branch_summary(
        &self,
        request: crate::engine::BranchSummaryRequest,
        signal: &pa_agent::abort::AbortSignal,
    ) -> crate::engine::BranchSummaryOutcome {
        crate::engine::ScriptedEngine::default().run_branch_summary(request, signal)
    }

    fn rebuild_session_context(
        &self,
        _: Vec<pa_types::session::FileEntry>,
        _: pa_core::session_engine::goal_driver::GoalBranchReload,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn generate_auto_title<'a>(
        &'a self,
        _prompt: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let title = self.title.clone();
        let started = self.started.clone();
        let release = self.release.clone();
        let finished = Arc::clone(&self.finished);
        Box::pin(async move {
            if let Some(started) = started {
                started.notify_one();
            }
            if let Some(release) = release {
                release.notified().await;
            }
            finished.notify_waiters();
            title
        })
    }
}

fn worker_with_auto_title_engine(
    dir: &std::path::Path,
    session_id: &str,
    engine: Arc<dyn SessionEngine>,
) -> Worker {
    let mut worker = Worker::new(
        WorkerConfig {
            socket_path: dir.join("worker.sock"),
            supervisor_socket_path: PathBuf::new(),
            token: "auto-title-test".into(),
            worker_instance_id: String::new(),
            active_session_id: session_id.into(),
            agent_dir: dir.join("agent"),
            recovery_journal_path: dir.join("recovery.jsonl"),
            telemetry_disabled: Some(true),
            script: Some(json!({ "responses": ["ack", "ack2"] })),
        },
        None,
    );
    worker.engine = engine;
    worker
}

async fn wait_for_session_name(worker: &Worker, expected: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let state = worker.dispatch("get_state", &json!({})).await;
        if state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str)
            == Some(expected)
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for sessionName={expected:?}, last state={state:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn auto_title_renames_unnamed_root_chat_on_first_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, _finished) = AutoTitleEngine::immediate(Some("Debug OAuth Refresh"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-root", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let mut subscription = worker.events.subscribe();
    let prompt = worker
        .dispatch(
            "prompt_and_wait",
            &json!({ "message": "Help me debug the OAuth refresh bug" }),
        )
        .await;
    assert!(prompt.success, "prompt_and_wait failed: {prompt:?}");

    wait_for_session_name(&worker, "Debug OAuth Refresh").await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let events = session_events_since(&mut subscription);
    assert!(
        events.iter().any(|ev| {
            ev.get("type").and_then(Value::as_str) == Some("session_info_changed")
                && ev.get("name").and_then(Value::as_str) == Some("Debug OAuth Refresh")
        }),
        "expected session_info_changed broadcast, got: {events:?}"
    );
    assert!(
        !events.iter().any(|ev| {
            ev.get("message")
                .and_then(|m| m.get("customType"))
                .and_then(Value::as_str)
                == Some(pa_core::session_engine::messages::SESSION_RENAMED_CUSTOM_TYPE)
        }),
        "first auto-title must not emit a noisy session_renamed transcript row: {events:?}"
    );

    // Verify durable persistence in the session file on disk.
    let session_path = {
        let core = worker.core.lock().unwrap();
        core.store.as_ref().unwrap().path.clone()
    };
    let reopened = SessionFile::open(&session_path).expect("reopen session file");
    assert_eq!(reopened.session_name(), Some("Debug OAuth Refresh"));

    // A second prompt never re-triggers auto-titling.
    let second = worker
        .dispatch(
            "prompt_and_wait",
            &json!({ "message": "Follow-up question" }),
        )
        .await;
    assert!(second.success, "second prompt failed: {second:?}");
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn auto_title_skips_already_named_chat() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, _finished) = AutoTitleEngine::immediate(Some("Should Not Apply"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-named", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir, "name": "Existing Chat" }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let prompt = worker
        .dispatch("prompt_and_wait", &json!({ "message": "Hello world" }))
        .await;
    assert!(prompt.success, "prompt failed: {prompt:?}");
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let state = worker.dispatch("get_state", &json!({})).await;
    assert_eq!(
        state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str),
        Some("Existing Chat")
    );
}

#[tokio::test]
async fn auto_title_skips_subagent_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, _finished) = AutoTitleEngine::immediate(Some("Should Not Apply"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-child", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir, "rlmDepth": 1 }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let prompt = worker
        .dispatch(
            "prompt_and_wait",
            &json!({ "message": "Run delegated task" }),
        )
        .await;
    assert!(prompt.success, "prompt failed: {prompt:?}");
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let state = worker.dispatch("get_state", &json!({})).await;
    assert_eq!(
        state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str),
        None
    );
}

#[tokio::test]
async fn auto_title_skips_slash_commands() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, _finished) = AutoTitleEngine::immediate(Some("Should Not Apply"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-slash", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let prompt = worker
        .dispatch("prompt_and_wait", &json!({ "message": "/help" }))
        .await;
    assert!(prompt.success, "prompt failed: {prompt:?}");
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let state = worker.dispatch("get_state", &json!({})).await;
    assert_eq!(
        state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str),
        None
    );
}

#[tokio::test]
async fn auto_title_skips_resumed_unnamed_chat_with_existing_messages() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, _finished) = AutoTitleEngine::immediate(Some("Should Not Apply"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-resumed", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    // Seed an existing user message before the prompt, simulating a resumed unnamed chat.
    {
        let mut core = worker.core.lock().unwrap();
        core.store.as_mut().unwrap().append_message(&json!({
            "role": "user",
            "content": "Earlier conversation message",
            "timestamp": 1,
        }));
    }

    let prompt = worker
        .dispatch(
            "prompt_and_wait",
            &json!({ "message": "Continue where we left off" }),
        )
        .await;
    assert!(prompt.success, "prompt failed: {prompt:?}");
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let state = worker.dispatch("get_state", &json!({})).await;
    assert_eq!(
        state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str),
        None
    );
}

#[tokio::test]
async fn auto_title_does_not_overwrite_manual_rename_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let session_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&session_dir).unwrap();
    let (engine, calls, started, release, finished) =
        AutoTitleEngine::gated(Some("Stale Generated Title"));
    let worker = worker_with_auto_title_engine(dir.path(), "auto-title-race", engine);

    let created = worker
        .dispatch(
            "create",
            &json!({ "cwd": "/tmp", "sessionDir": session_dir }),
        )
        .await;
    assert!(created.success, "create failed: {created:?}");

    let mut subscription = worker.events.subscribe();
    let prompt = worker
        .dispatch(
            "prompt_and_wait",
            &json!({ "message": "Explain the worker architecture" }),
        )
        .await;
    assert!(prompt.success, "prompt failed: {prompt:?}");

    // Wait until the auto-title generator is in flight, then rename manually.
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("auto-title task should start");
    let renamed = worker
        .dispatch("rename", &json!({ "name": "Manual User Title" }))
        .await;
    assert!(renamed.success, "manual rename failed: {renamed:?}");

    // Release the in-flight generator and give its post-await apply step time to run.
    let done_wait = finished.notified();
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(2), done_wait)
        .await
        .expect("auto-title task should finish");
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let state = worker.dispatch("get_state", &json!({})).await;
    assert_eq!(
        state
            .data
            .as_ref()
            .and_then(|d| d.get("sessionName"))
            .and_then(Value::as_str),
        Some("Manual User Title")
    );
    let events = session_events_since(&mut subscription);
    assert!(
        !events.iter().any(|ev| {
            ev.get("type").and_then(Value::as_str) == Some("session_info_changed")
                && ev.get("name").and_then(Value::as_str) == Some("Stale Generated Title")
        }),
        "in-flight auto-title must never overwrite a manual rename: {events:?}"
    );
}
