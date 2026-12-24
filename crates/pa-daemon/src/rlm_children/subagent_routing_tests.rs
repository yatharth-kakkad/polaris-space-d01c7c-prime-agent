//! Opt-in subagent tier routing wiring tests:
//! - disabled routing preserves `subagent_override -> parent_model` identically;
//! - per-spawn selectors are refused before routing or child creation;
//! - enabled routing with empty/unresolvable pool fails open to inheriting the parent model;
//! - `clamp_child_thinking` continues to clamp parent thinking for the resolved model.

use super::*;
use crate::protocol::{response_failure, response_success};
use pa_core::session_engine::rlm_host::RlmSpawnKind;
use pa_types::platform::transport::bind_transport;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

const TEST_MODELS_JSON: &str = r#"{
  "providers": {
    "testroute": {
      "baseUrl": "http://127.0.0.1:9",
      "apiKey": "test-route-key",
      "api": "openai-completions",
      "models": [
        { "id": "parent-model", "name": "Parent Model", "reasoning": true, "contextWindow": 200000 },
        { "id": "sub-default", "name": "Sub Default", "reasoning": true, "contextWindow": 128000 },
        { "id": "explicit-model", "name": "Explicit Model", "reasoning": false, "contextWindow": 128000 },
        { "id": "low-non-reasoning", "name": "Low Non-Reasoning", "reasoning": false, "contextWindow": 128000 }
      ]
    }
  }
}"#;

async fn recording_supervisor(
    dir: tempfile::TempDir,
    socket: std::path::PathBuf,
    seen_tx: mpsc::UnboundedSender<Value>,
) {
    let listener = bind_transport(&socket).await.unwrap();
    tokio::spawn(async move {
        let _dir = dir;
        loop {
            let Ok(stream) = listener.accept().await else {
                return;
            };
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
                    let command_type: &str = command["type"].as_str().unwrap_or_default();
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
}

async fn setup_sessions(
    agent_dir: &Path,
    cwd: &Path,
    parent_thinking: Option<&str>,
    subagent_override: Option<&str>,
) -> (SupervisorChildSessions, mpsc::UnboundedReceiver<Value>) {
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    let dir = crate::test_support::restricted_temp_dir();
    let socket = dir.path().join("supervisor.sock");
    recording_supervisor(dir, socket.clone(), seen_tx).await;
    let link = Arc::new(crate::supervisor_link::SupervisorLink::new(socket));
    let sessions = SupervisorChildSessions::new(
        link,
        agent_dir.to_path_buf(),
        "parent-live".to_string(),
        Arc::new(crate::model_allowlist::ModelRefusalTelemetry::new(
            agent_dir.to_path_buf(),
            true,
        )),
        String::new(),
    );
    sessions.set_identity(ParentIdentity {
        model: Some("testroute/parent-model".to_string()),
        thinking: parent_thinking.map(str::to_string),
        cwd: Some(cwd.to_string_lossy().to_string()),
        ..ParentIdentity::with_default_depth()
    });
    sessions.set_subagent_model(subagent_override.map(str::to_string));
    (sessions, seen_rx)
}

fn spawn_req(name: &str, model: Option<&str>) -> RlmSpawnRequest {
    RlmSpawnRequest {
        prompt: "inspect the workspace".to_string(),
        name: Some(name.to_string()),
        model: model.map(str::to_string),
        thinking: None,
        subagent_effort: None,
        kind: RlmSpawnKind::Subagent,
        cwd: None,
        spawned_by_request_id: None,
        factory: None,
    }
}

#[tokio::test]
async fn disabled_routing_preserves_subagent_override_and_parent_fallback() {
    let env = tempfile::tempdir().unwrap();
    let agent_dir = env.path().join("agent");
    let cwd = env.path().join("work");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(agent_dir.join("models.json"), TEST_MODELS_JSON).unwrap();
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{
            "subagentRouting": {
                "enabled": false,
                "tiers": { "low": ["testroute/low-non-reasoning"] }
            }
        }"#,
    )
    .unwrap();

    // With subagent_override set, disabled routing uses subagent_override.
    let (sessions, mut seen_rx) =
        setup_sessions(&agent_dir, &cwd, None, Some("testroute/sub-default")).await;
    sessions
        .spawn(spawn_req("worker-override", None))
        .await
        .expect("spawn admission");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("sub-default"));

    // Without subagent_override, disabled routing inherits parent model.
    sessions.set_subagent_model(None);
    sessions
        .spawn(spawn_req("worker-parent", None))
        .await
        .expect("spawn admission");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("parent-model"));
}

#[tokio::test]
async fn a_fixed_pin_bypasses_enabled_routing_and_clamps_thinking() {
    let env = tempfile::tempdir().unwrap();
    let agent_dir = env.path().join("agent");
    let cwd = env.path().join("work");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(agent_dir.join("models.json"), TEST_MODELS_JSON).unwrap();
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{
            "subagentRouting": {
                "enabled": true,
                "routerModel": "typesafe/jev-latest",
                "tiers": { "low": ["testroute/low-non-reasoning"] }
            }
        }"#,
    )
    .unwrap();

    let (sessions, mut seen_rx) = setup_sessions(
        &agent_dir,
        &cwd,
        Some("max"),
        Some("testroute/explicit-model"),
    )
    .await;
    for selector in [
        "testroute/parent-model",
        "testroute/explicit-model",
        "sub-default",
    ] {
        let error = sessions
            .spawn(spawn_req("worker-fixed", Some(selector)))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Omit model"), "{error}");
    }
    assert!(seen_rx.try_recv().is_err());
    sessions
        .spawn(spawn_req("worker-fixed", None))
        .await
        .expect("spawn admission");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("explicit-model"));
    // The pinned non-reasoning model clamps inherited parent thinking to "off".
    assert_eq!(created["config"]["thinking"], json!("off"));
}

#[tokio::test]
async fn enabled_routing_empty_pool_falls_back_to_parent_model() {
    let env = tempfile::tempdir().unwrap();
    let agent_dir = env.path().join("agent");
    let cwd = env.path().join("work");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::write(agent_dir.join("models.json"), TEST_MODELS_JSON).unwrap();
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{
            "subagentRouting": {
                "enabled": true,
                "tiers": { "high": ["missing/does-not-exist"] }
            }
        }"#,
    )
    .unwrap();

    // Without an explicit session subagent_model override, router failure/empty pool
    // falls back cleanly to inheriting the parent model.
    let (sessions, mut seen_rx) = setup_sessions(&agent_dir, &cwd, None, None).await;
    sessions
        .spawn(spawn_req("worker-fallback", None))
        .await
        .expect("spawn admission");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("parent-model"));
}

#[tokio::test]
async fn auto_and_inherit_session_modes_override_legacy_routing_enabled_flag() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    let router_hits = Arc::new(AtomicUsize::new(0));
    let router_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let router_addr = router_listener.local_addr().unwrap();
    let hits_clone = Arc::clone(&router_hits);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = router_listener.accept().await {
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0_u8; 4_096];
            let _ = stream.read(&mut buf).await;
            let sse = concat!(
                r#"data: {"id":"1","object":"chat.completion.chunk","#,
                r#""choices":[{"index":0,"delta":{"role":"assistant","#,
                r#""content":"{\"tier\":\"low\",\"model\":\"testroute/low-non-reasoning\"}"},"#,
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
    std::fs::write(
        agent_dir.join("models.json"),
        json!({
            "providers": {
                "testroute": {
                    "baseUrl": format!("http://{router_addr}"),
                    "apiKey": "test-route-key",
                    "api": "openai-completions",
                    "models": [
                        { "id": "parent-model", "name": "Parent Model", "reasoning": true, "contextWindow": 200_000 },
                        { "id": "explicit-model", "name": "Explicit Model", "reasoning": false, "contextWindow": 128_000 },
                        { "id": "low-non-reasoning", "name": "Low Non-Reasoning", "reasoning": false, "contextWindow": 128_000 },
                        { "id": "router-model", "name": "Router Model", "reasoning": false, "contextWindow": 128_000 }
                    ]
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    // 1. "auto" routes per-spawn even when settings `subagentRouting.enabled == false`.
    std::fs::write(
        agent_dir.join("settings.json"),
        json!({
            "subagentRouting": {
                "enabled": false,
                "routerModel": "testroute/router-model",
                "tiers": { "low": ["testroute/low-non-reasoning"] }
            }
        })
        .to_string(),
    )
    .unwrap();
    let (sessions, mut seen_rx) = setup_sessions(&agent_dir, &cwd, Some("max"), Some("auto")).await;
    sessions
        .spawn(spawn_req("worker-auto", None))
        .await
        .expect("spawn with auto mode");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("low-non-reasoning"));
    assert_eq!(created["config"]["thinking"], json!("off"));
    assert_eq!(router_hits.load(Ordering::SeqCst), 1);

    // Even an in-pool selector is not an agent choice. No router or create.
    for selector in ["testroute/explicit-model", "testroute/low-non-reasoning"] {
        let error = sessions
            .spawn(spawn_req("worker-inherit", Some(selector)))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Omit model"), "{error}");
    }
    assert!(seen_rx.try_recv().is_err());
    assert_eq!(router_hits.load(Ordering::SeqCst), 1);

    // 2. "inherit" inherits parent model immediately even when `subagentRouting.enabled == true`.
    std::fs::write(
        agent_dir.join("settings.json"),
        json!({
            "subagentRouting": {
                "enabled": true,
                "routerModel": "testroute/router-model",
                "tiers": { "low": ["testroute/low-non-reasoning"] }
            }
        })
        .to_string(),
    )
    .unwrap();
    sessions.set_subagent_model(Some("inherit".to_string()));
    sessions
        .spawn(spawn_req("worker-inherit", None))
        .await
        .expect("spawn with inherit mode");
    let created = seen_rx.recv().await.expect("create command");
    assert_eq!(created["config"]["provider"], json!("testroute"));
    assert_eq!(created["config"]["model"], json!("parent-model"));
    assert_eq!(router_hits.load(Ordering::SeqCst), 1);
}
