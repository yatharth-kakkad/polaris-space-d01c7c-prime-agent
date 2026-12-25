//! The rlm-children tests (the persisted max-depth scan, the settled-child release probe).
use super::*;
use pa_core::session_engine::rlm_host::persisted_rlm_max_depth;

/// The reference reader the depth scan replaced, verbatim: the whole-file
/// read plus a full `parse_session_entries` walk. The scan
/// (`rlm_host::persisted_rlm_max_depth`) must match it on every class.
fn persisted_rlm_max_depth_reference(path: Option<&str>) -> Option<u64> {
    let path = std::path::Path::new(path?);
    let content = std::fs::read_to_string(path).ok()?;
    crate::session_store::parse_session_entries(&content)
        .iter()
        .rev()
        .find_map(|entry| {
            (entry.get("type").and_then(serde_json::Value::as_str) == Some("custom")
                && entry.get("customType").and_then(serde_json::Value::as_str)
                    == Some("rlm_max_depth_state"))
            .then(|| {
                entry
                    .get("data")
                    .and_then(|data| data.get("maxDepth"))
                    .and_then(serde_json::Value::as_u64)
            })
            .flatten()
        })
}

fn depth_override_row(id: &str, depth: &serde_json::Value) -> String {
    json!({
        "type": "custom",
        "id": id,
        "timestamp": "2026-01-01T00:00:02.000Z",
        "customType": "rlm_max_depth_state",
        "data": { "maxDepth": depth },
    })
    .to_string()
}

/// The depth scan matches the reference reader over every row class:
/// absent, present (last/mid-file), a non-`u64` bound, malformed lines,
/// the shape-loose row, the marker-text false-positive gate, CRLF,
/// multi-byte content, invalid UTF-8, and the fallthroughs.
#[test]
fn persisted_rlm_max_depth_scan_matches_reference_across_classes() {
    let header = || {
        json!({
            "type": "session", "version": 3, "id": "s",
            "timestamp": "2026-01-01T00:00:00.000Z", "cwd": "/w",
        })
        .to_string()
    };
    let message = || {
        json!({
            "type": "message", "id": "m1", "timestamp": "2026-01-01T00:00:01.000Z",
            "message": { "role": "user", "content": "we ship rlm_max_depth_state fixes", "timestamp": 0 },
        })
        .to_string()
    };
    let unicode_message = || {
        json!({
            "type": "message", "id": "m1", "timestamp": "2026-01-01T00:00:01.000Z",
            "message": { "role": "user", "content": "emoji \u{1f69b}\u{1f69b} bytes across boundaries", "timestamp": 0 },
        })
        .to_string()
    };
    // The shape-loose row: parses as a raw `Value` but would fail the
    // typed `SessionEntry` reader (no `id`) — the scan must see it too.
    let shape_loose = || {
        json!({
            "type": "custom",
            "timestamp": "2026-01-01T00:00:03.000Z",
            "customType": "rlm_max_depth_state",
            "data": { "maxDepth": 7 },
        })
        .to_string()
    };
    let malformed = || r#"{"type": "message", "id": "broken""#.to_string();
    let missing_bound_row = || {
        json!({
            "type": "custom", "id": "d2", "timestamp": "2026-01-01T00:00:04.000Z",
            "customType": "rlm_max_depth_state", "data": {},
        })
        .to_string()
    };
    let marker_text_row = || {
        json!({
            "type": "message", "id": "m2", "timestamp": "2026-01-01T00:00:02.000Z",
            "message": { "role": "assistant", "content": "rlm_max_depth_state", "timestamp": 0 },
        })
        .to_string()
    };

    let classes: Vec<(&str, String)> = [
        ("absent", [header(), message()].join("\n")),
        (
            "present_last",
            [header(), message(), depth_override_row("d1", &json!(5))].join("\n"),
        ),
        (
            "present_mid",
            [
                header(),
                message(),
                depth_override_row("d1", &json!(5)),
                message(),
            ]
            .join("\n"),
        ),
        // A non-`u64` bound must not stop the scan: the older valid row wins.
        (
            "non_u64_bound_continues",
            [
                header(),
                message(),
                depth_override_row("d1", &json!(5)),
                depth_override_row("d2", &json!("many")),
            ]
            .join("\n"),
        ),
        (
            "missing_bound_continues",
            [
                header(),
                message(),
                depth_override_row("d1", &json!(5)),
                missing_bound_row(),
            ]
            .join("\n"),
        ),
        (
            "malformed_lines_skipped",
            [
                header(),
                malformed(),
                depth_override_row("d1", &json!(9)),
                malformed(),
            ]
            .join("\n"),
        ),
        (
            "shape_loose_row_found",
            [header(), message(), shape_loose()].join("\n"),
        ),
        (
            "marker_text_not_a_row",
            [header(), message(), marker_text_row()].join("\n"),
        ),
        (
            "crlf_lines",
            [header(), message(), depth_override_row("d1", &json!(11))].join("\r\n"),
        ),
        (
            "unicode_content_absent",
            [header(), unicode_message()].join("\n"),
        ),
        (
            "unicode_content_present",
            [
                header(),
                unicode_message(),
                depth_override_row("d1", &json!(3)),
            ]
            .join("\n"),
        ),
        // The escaped-marker classes (the union gate's `\u` arm): an
        // escaped marker character is the reference's row after decoding
        // (the scan honors it), and an escaped NON-marker stays rejected.
        (
            "escaped_customType_honored",
            [
                header(),
                message(),
                // Raw (never re-serialized): `\u0073` decodes to `s`.
                r#"{"type":"custom","id":"e1","timestamp":"2026-01-01T00:00:05.000Z","customType":"rlm_max_depth_\u0073tate","data":{"maxDepth":13}}"#
                    .to_string(),
            ]
            .join("\n"),
        ),
        (
            "escaped_non_marker_rejected",
            [
                header(),
                message(),
                // `\u0041` decodes to `A`: NOT the marker — both readers return `None`.
                r#"{"type":"custom","id":"e2","timestamp":"2026-01-01T00:00:06.000Z","customType":"totally_other_\u0041type","data":{"maxDepth":13}}"#
                    .to_string(),
            ]
            .join("\n"),
        ),
        ("empty_file", String::new()),
    ]
    .into();
    for (name, content) in classes {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("session.jsonl");
        let mut bytes = content.into_bytes();
        if !bytes.is_empty() {
            bytes.push(b'\n');
        }
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.display().to_string();
        assert_eq!(
            persisted_rlm_max_depth(Some(&path_str)),
            persisted_rlm_max_depth_reference(Some(&path_str)),
            "depth class {name}"
        );
    }
    // An invalid UTF-8 byte voids the override for both readers.
    {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("session.jsonl");
        let mut bytes = format!(
            "{}\n{}\n{}\n",
            header(),
            message(),
            depth_override_row("d1", &json!(5))
        )
        .into_bytes();
        bytes.push(0xff);
        bytes.push(b'\n');
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.display().to_string();
        assert_eq!(
            persisted_rlm_max_depth(Some(&path_str)),
            persisted_rlm_max_depth_reference(Some(&path_str)),
            "depth class invalid_utf8"
        );
        assert!(
            persisted_rlm_max_depth(Some(&path_str)).is_none(),
            "invalid utf8 voids the override"
        );
    }
    // Missing file and absent path: both readers keep the create-carried bound.
    assert_eq!(persisted_rlm_max_depth(None), None);
    assert_eq!(
        persisted_rlm_max_depth(None),
        persisted_rlm_max_depth_reference(None)
    );
    let missing = "/nonexistent-cold-open-residual/session.jsonl";
    assert_eq!(
        persisted_rlm_max_depth(Some(missing)),
        persisted_rlm_max_depth_reference(Some(missing))
    );
}

/// The settled-child kernel release policy (TS #2483): with no registered
/// jobs the release probe fires; a jobs probe reporting this session's jobs
/// defers it.
#[test]
fn release_settled_child_kernel_defers_to_scheduled_jobs_and_fires_the_release_probe() {
    let _faux = FAUX_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (engine, _dir) = faux_engine_with_settings(&serde_json::json!({ "responses": [] }), 1);
    let engine = std::sync::Arc::new(engine);
    engine
        .ensure_core_session(&engine.resolve_model().expect("faux model"))
        .expect("session build");
    let fired = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe_fired = std::sync::Arc::clone(&fired);
    engine.set_test_probes(
        None,
        Some(std::sync::Arc::new(move || {
            probe_fired.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(std::future::ready(()))
        })),
    );
    // No children and no jobs probe: the release probe fires once.
    engine
        .runtime
        .block_on(engine.release_settled_child_kernel());
    assert_eq!(fired.load(std::sync::atomic::Ordering::SeqCst), 1);
    // A jobs probe reporting jobs defers the release.
    *engine
        .registered_jobs_probe
        .lock()
        .expect("registered jobs probe lock") = Some(std::sync::Arc::new(|| true));
    engine
        .runtime
        .block_on(engine.release_settled_child_kernel());
    assert_eq!(fired.load(std::sync::atomic::Ordering::SeqCst), 1);
}

fn passivation_engine() -> (Arc<AgentSessionEngine>, tempfile::TempDir) {
    let dir = tempfile::TempDir::new().unwrap();
    let engine = std::sync::Arc::new(
        AgentSessionEngine::new(AgentEngineConfig {
            cwd: dir.path().to_path_buf(),
            agent_dir: dir.path().join("agent"),
            provider: None,
            model: None,
            api_key: None,
            thinking: None,
            session_dir: None,
            session_file: None,
            faux_script: Some(serde_json::json!({ "responses": [] }).to_string()),
            supervisor_link: Some(crate::agent_engine::SupervisorLinkConfig {
                socket_path: dir.path().join("dead.sock"),
                active_session_id: "parent-session".to_string(),
                worker_token: "token".to_string(),
            }),
            telemetry_disabled: None,
            cron_store: None,
            queued_steering_probe: None,
        })
        .unwrap(),
    );
    engine
        .ensure_core_session(&engine.resolve_model().expect("faux model"))
        .expect("session build");
    (engine, dir)
}

#[test]
fn can_passivate_worker_waits_for_an_unnoticed_child_failure_to_be_collected() {
    use pa_core::session_engine::rlm_host::RlmSubagentHost;

    let _faux = FAUX_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (engine, _dir) = passivation_engine();
    let children = engine.children.as_ref().expect("children registry");
    engine.runtime.block_on(async {
        children
            .push_test_child(crate::rlm_children::RlmChildIdentity {
                rlm_child_id: "child-1".to_string(),
                active_session_id: "child-session".to_string(),
                session_id: None,
                session_name: "worker-1".to_string(),
            })
            .await;
        children.mark_replied("child-session").await;
        // Finish the run without the watcher's terminal notice.
        children
            .settle_test_child_failed("child-session", "request timed out".to_string())
            .await;
        assert!(!children.any_running().await && !children.has_active_waiters());
        assert!(!engine.can_passivate_worker().await);

        let results = children
            .collect(vec!["child-1".to_string()], 0, /*wait_any*/ false)
            .await
            .expect("collect failed child");
        assert_eq!(results[0].error.as_deref(), Some("request timed out"));
        assert!(engine.can_passivate_worker().await);
    });
}

/// Successfully settled children are rediscovered on revival and do not block passivation.
#[test]
fn can_passivate_worker_enforces_settled_waiter_inbox_and_trigger_gates() {
    let _faux = FAUX_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (engine, dir) = passivation_engine();
    let fired = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe_fired = std::sync::Arc::clone(&fired);
    engine.set_test_probes(
        None,
        Some(std::sync::Arc::new(move || {
            probe_fired.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(std::future::ready(()))
        })),
    );
    assert!(engine
        .runtime
        .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)));
    // Live background work blocks the passivation, and the release
    // consumes the same gate: the probe never fires while it runs.
    engine.set_test_probes(Some(std::sync::Arc::new(|| 1)), None);
    assert!(!engine
        .runtime
        .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)));
    engine
        .runtime
        .block_on(engine.release_settled_child_kernel());
    assert_eq!(fired.load(std::sync::atomic::Ordering::SeqCst), 0);
    engine.set_test_probes(Some(std::sync::Arc::new(|| 0)), None);
    *engine
        .registered_jobs_probe
        .lock()
        .expect("registered jobs probe lock") = Some(std::sync::Arc::new(|| true));
    assert!(!engine
        .runtime
        .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)));
    engine
        .runtime
        .block_on(engine.release_settled_child_kernel());
    assert_eq!(fired.load(std::sync::atomic::Ordering::SeqCst), 0);
    *engine
        .registered_jobs_probe
        .lock()
        .expect("registered jobs probe lock") = None;
    // An unsettled child blocks passivation; once settled (and with no active
    // collect/watch waiters), the root can passivate (settled children are
    // rediscovered from the spawn ledger on revival).
    let children = engine.children.clone().expect("children registry");
    engine.runtime.block_on(async {
        children
            .push_test_child(crate::rlm_children::RlmChildIdentity {
                rlm_child_id: "child-1".to_string(),
                active_session_id: "child-session".to_string(),
                session_id: None,
                session_name: "worker-1".to_string(),
            })
            .await;
    });
    assert!(
        !engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)),
        "an unsettled child must block passivation"
    );
    engine.runtime.block_on(async {
        children.settle_test_child("child-session").await;
    });
    assert!(
        engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)),
        "a root session with only settled children must be allowed to passivate"
    );
    // An active collect/watch waiter still blocks passivation until it drops.
    let waiter = children.enter_test_waiter();
    assert!(
        !engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)),
        "an active collect/watch waiter must block passivation"
    );
    drop(waiter);
    assert!(engine
        .runtime
        .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)));

    // Unread durable `agent_inbox` items block passivation until drained.
    let inbox = std::sync::Arc::new(pa_core::session_engine::inbox::SessionInbox::in_memory());
    inbox.push(
        pa_core::session_engine::inbox::InboxNotice {
            class: pa_types::inbox_notice::INBOX_CLASS_AGENT_MESSAGE,
            sender: Some("worker-1".to_string()),
            text: "unread message".to_string(),
            meta: serde_json::Map::new(),
        },
        crate::util::now_ms(),
    );
    engine.set_inbox(std::sync::Arc::clone(&inbox));
    assert!(
        !engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)),
        "unread durable inbox items must block passivation"
    );
    let _ = inbox.read(&pa_core::session_engine::inbox::InboxReadFilter::default());
    assert!(
        engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(&*engine)),
        "draining inbox unblocks passivation"
    );

    // Active in-memory `skill_triggers` block passivation until deactivated
    // (seeded via create resources into a built session's provisioner without
    // cold-booting a Python kernel).
    let trigger_pkg = dir.path().join("src").join("handoff");
    std::fs::create_dir_all(&trigger_pkg).expect("create trigger pkg");
    std::fs::write(trigger_pkg.join("__init__.py"), "").expect("write trigger __init__.py");
    let trigger_engine = std::sync::Arc::new(
        AgentSessionEngine::new(AgentEngineConfig {
            cwd: dir.path().to_path_buf(),
            agent_dir: dir.path().join("agent"),
            provider: None,
            model: None,
            api_key: None,
            thinking: None,
            session_dir: None,
            session_file: None,
            faux_script: Some(serde_json::json!({ "responses": [] }).to_string()),
            supervisor_link: None,
            telemetry_disabled: None,
            cron_store: None,
            queued_steering_probe: None,
        })
        .unwrap(),
    );
    trigger_engine
        .create_resources
        .write()
        .unwrap()
        .skill_triggers
        .push(pa_types::skill_triggers::SkillTriggerSpec {
            trigger_id: "handoff".to_string(),
            import_name: "handoff".to_string(),
            package_path: dir.path().to_string_lossy().to_string(),
            mode: pa_types::skill_triggers::SkillTriggerMode::Session,
            inherit_children: false,
        });
    trigger_engine
        .ensure_core_session(&trigger_engine.resolve_model().expect("faux model"))
        .expect("trigger session build");
    assert_eq!(trigger_engine.list_skill_triggers().len(), 1);
    assert!(
        !trigger_engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(
                &*trigger_engine
            )),
        "active skill triggers must block passivation"
    );
    trigger_engine.runtime.block_on(async {
        let removed = trigger_engine
            .deactivate_skill_trigger("handoff")
            .await
            .expect("deactivate skill trigger");
        assert!(removed);
    });
    assert!(
        trigger_engine
            .runtime
            .block_on(crate::engine::SessionEngine::can_passivate_worker(
                &*trigger_engine
            )),
        "deactivating skill triggers unblocks passivation"
    );

    engine
        .runtime
        .block_on(engine.release_settled_child_kernel());
    assert_eq!(fired.load(std::sync::atomic::Ordering::SeqCst), 1);
}
