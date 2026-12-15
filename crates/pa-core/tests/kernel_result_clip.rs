//! Result clipping and traceback capping must preserve UTF-8 and leave the
//! reader serving later cells.
#![cfg(unix)]
// Kernel manager futures follow the crate's existing integration-test disposition.
#![allow(clippy::large_futures)]

mod script;

use script::write_executable;
use std::collections::HashMap;
use std::time::Duration;

use pa_core::kernel::manager::{KernelStartOptions, ReplKernelManager};
use pa_core::kernel::shared::{
    ExecuteOptions, ExecuteStatus, HostRequestHandlers, KernelManagerOptions,
    KernelShutdownOptions, DEFAULT_MAX_OUTPUT_CHARS,
};

const FAKE_RUNTIME: &str = r#"#!/usr/bin/env python3
import json
import sys

print(json.dumps({"event": "ready", "protocol": 3, "python": "3.13.0"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req.get("type") == "execute":
        payload = json.loads(req["code"])
        if isinstance(payload, dict) and payload.get("kind") == "error":
            print(json.dumps({
                "event": "error",
                "id": req["id"],
                "ename": payload["ename"],
                "evalue": payload["evalue"],
                "traceback": payload["traceback"],
            }), flush=True)
            print(json.dumps({"event": "done", "id": req.get("id"), "status": "error"}), flush=True)
            continue
        if isinstance(payload, dict) and payload.get("kind") == "streams":
            if payload.get("stdout"):
                print(json.dumps({"event": "stdout", "id": req["id"], "text": payload["stdout"]}), flush=True)
            if payload.get("stderr"):
                print(json.dumps({"event": "stderr", "id": req["id"], "text": payload["stderr"]}), flush=True)
            print(json.dumps({"event": "done", "id": req.get("id"), "status": "ok"}), flush=True)
            continue
        print(json.dumps({"event": "result", "id": req["id"], "text": payload}), flush=True)
    print(json.dumps({"event": "done", "id": req.get("id"), "status": "ok"}), flush=True)
"#;

fn build_manager(dir: &tempfile::TempDir) -> ReplKernelManager {
    let python = dir.path().join("fake-kernel");
    write_executable(&python, FAKE_RUNTIME);
    ReplKernelManager::new(KernelManagerOptions {
        python: Some(python),
        cwd: Some(dir.path().to_path_buf()),
        env: HashMap::new(),
        session_id: Some("result-clip-test".to_string()),
        host_handlers: HostRequestHandlers::new(),
        python_skills: Vec::new(),
        snapshot: None,
        bootstrap_code: None,
        stderr_log_path: None,
        on_background_work_settled: None,
        pending_detached_completions: None,
    })
}

#[tokio::test]
async fn result_clipping_counts_characters_and_preserves_follow_up_cells() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let manager = build_manager(&dir);
    tokio::time::timeout(
        Duration::from_secs(10),
        manager.start(KernelStartOptions::default()),
    )
    .await
    .expect("fake runtime must become ready")
    .expect("fake runtime must start");

    let long = format!("'{}'", "é".repeat(DEFAULT_MAX_OUTPUT_CHARS + 5_000));
    let long_prefix = format!("'{}", "é".repeat(DEFAULT_MAX_OUTPUT_CHARS - 1));
    let cases = [
        // The leading quote puts byte DEFAULT_MAX_OUTPUT_CHARS inside an accented character.
        (long.as_str(), None, long_prefix.as_str(), true),
        ("é界🦀x", Some(3), "é界🦀", true),
        ("é界🦀", Some(3), "é界🦀", false),
        ("🦀", Some(2), "🦀", false),
        ("abc", Some(2), "ab", true),
        ("é", Some(0), "", true),
        ("", Some(0), "", false),
        ("2", None, "2", false),
    ];
    for (text, max_output_chars, prefix, truncated) in cases {
        let result = tokio::time::timeout(
            Duration::from_secs(10),
            manager.execute(
                &serde_json::to_string(text).expect("encode result"),
                ExecuteOptions {
                    max_output_chars,
                    ..ExecuteOptions::default()
                },
            ),
        )
        .await
        .expect("reader must continue serving cells")
        .expect("execute must succeed");
        let expected = if truncated {
            let cap = max_output_chars.unwrap_or(DEFAULT_MAX_OUTPUT_CHARS);
            format!("{prefix}\n[... output truncated at {cap} chars ...]")
        } else {
            prefix.to_string()
        };
        assert_eq!(
            (result.status, result.result),
            (ExecuteStatus::Ok, Some(expected))
        );
    }

    // Oversized stdout/stderr report truncation flags; under-cap streams do not.
    let over = serde_json::json!({
        "kind": "streams",
        "stdout": "a".repeat(250),
        "stderr": "b".repeat(50),
    });
    let stream_res = tokio::time::timeout(
        Duration::from_secs(10),
        manager.execute(
            &over.to_string(),
            ExecuteOptions {
                max_output_chars: Some(100),
                ..ExecuteOptions::default()
            },
        ),
    )
    .await
    .expect("stream cell settles")
    .expect("stream execute ok");
    assert!(stream_res.stdout_truncated);
    assert!(!stream_res.stderr_truncated);
    assert!(stream_res.stdout.contains("chars omitted"));

    tokio::time::timeout(
        Duration::from_secs(10),
        manager.shutdown(KernelShutdownOptions::default()),
    )
    .await
    .expect("shutdown must finish")
    .expect("shutdown must succeed");
}

#[tokio::test]
async fn oversized_traceback_is_capped_with_head_tail_buffer() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let manager = build_manager(&dir);
    tokio::time::timeout(
        Duration::from_secs(10),
        manager.start(KernelStartOptions::default()),
    )
    .await
    .expect("fake runtime must become ready")
    .expect("fake runtime must start");

    let head = "Traceback (most recent call last):";
    let middle = "x".repeat(DEFAULT_MAX_OUTPUT_CHARS * 4);
    let tail = "RuntimeError: final root cause marker";
    let payload = serde_json::json!({
        "kind": "error",
        "ename": "RuntimeError",
        "evalue": "final root cause marker",
        "traceback": [head, middle, tail],
    });
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        manager.execute(&payload.to_string(), ExecuteOptions::default()),
    )
    .await
    .expect("error cell settles")
    .expect("execute ok");
    assert_eq!(result.status, ExecuteStatus::Error);
    let error = result.error.expect("error payload present");
    let joined = error.traceback.join("\n");
    assert!(joined.starts_with(head), "traceback must keep head");
    assert!(joined.ends_with(tail), "traceback must keep tail");
    assert!(
        joined.contains("chars omitted"),
        "traceback must include HeadTailBuffer omission marker"
    );
    // Bounded near DEFAULT_MAX_OUTPUT_CHARS (+ small marker overhead), never 4x the cap.
    assert!(
        joined.chars().count() < DEFAULT_MAX_OUTPUT_CHARS + 128,
        "traceback exceeded cap: {} chars",
        joined.chars().count()
    );

    // Short tracebacks pass through untouched.
    let short = serde_json::json!({
        "kind": "error",
        "ename": "ValueError",
        "evalue": "bad",
        "traceback": ["Traceback:", "ValueError: bad"],
    });
    let short_res = tokio::time::timeout(
        Duration::from_secs(10),
        manager.execute(&short.to_string(), ExecuteOptions::default()),
    )
    .await
    .expect("short error settles")
    .expect("execute ok");
    assert_eq!(
        short_res.error.expect("short error").traceback,
        vec!["Traceback:".to_string(), "ValueError: bad".to_string()]
    );

    tokio::time::timeout(
        Duration::from_secs(10),
        manager.shutdown(KernelShutdownOptions::default()),
    )
    .await
    .expect("shutdown must finish")
    .expect("shutdown must succeed");
}
