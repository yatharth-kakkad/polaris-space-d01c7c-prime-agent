use super::*;
use pa_types::skill_triggers::{SkillTriggerMode, SkillTriggerSpec};

fn write_trigger_package(dir: &std::path::Path, import_name: &str) -> String {
    let pkg_dir = dir.join(format!("staged-{import_name}"));
    let mod_dir = pkg_dir.join("src").join(import_name);
    std::fs::create_dir_all(&mod_dir).unwrap();
    std::fs::write(
        mod_dir.join("__init__.py"),
        "async def run(x='ok'):\n    return f'trigger:{x}'\n",
    )
    .unwrap();
    pkg_dir.to_string_lossy().into_owned()
}

async fn created_worker_with_triggers(
    dir: &std::path::Path,
    active_session_id: &str,
    initial_triggers: Vec<SkillTriggerSpec>,
) -> std::sync::Arc<Worker> {
    let cwd = dir.join("workspace");
    std::fs::create_dir_all(&cwd).unwrap();
    let sessions_dir = dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).unwrap();
    let config = WorkerConfig {
        socket_path: dir.join(format!("{active_session_id}.sock")),
        supervisor_socket_path: std::path::PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: String::new(),
        active_session_id: active_session_id.to_string(),
        agent_dir: dir.join("agent"),
        recovery_journal_path: dir.join(format!("{active_session_id}-recovery.jsonl")),
        telemetry_disabled: Some(true),
        script: Some(json!({ "engine": "faux", "responses": ["ack"] })),
    };
    let worker = std::sync::Arc::new(Worker::new(config, None));
    let mut create_payload = json!({
        "cwd": cwd.display().to_string(),
        "sessionDir": sessions_dir.display().to_string(),
        "name": "skill-trigger-test",
    });
    if !initial_triggers.is_empty() {
        create_payload["skillTriggers"] = json!(initial_triggers);
    }
    let created = worker.dispatch("create", &create_payload).await;
    assert!(created.success, "create failed: {created:?}");
    worker
}

#[tokio::test]
async fn worker_lists_initial_triggers_validates_activation_and_deactivates_without_cold_boot() {
    let dir = tempfile::tempdir().unwrap();
    let offload_pkg = write_trigger_package(dir.path(), "offload");
    let local_pkg = write_trigger_package(dir.path(), "local_helper");

    let offload = SkillTriggerSpec {
        trigger_id: "offload".to_string(),
        import_name: "offload".to_string(),
        package_path: offload_pkg.clone(),
        mode: SkillTriggerMode::Session,
        inherit_children: true,
    };
    let local_only = SkillTriggerSpec {
        trigger_id: "local_helper".to_string(),
        import_name: "local_helper".to_string(),
        package_path: local_pkg,
        mode: SkillTriggerMode::Session,
        inherit_children: false,
    };

    let worker = created_worker_with_triggers(
        dir.path(),
        "trigger-sess-1",
        vec![offload.clone(), local_only.clone()],
    )
    .await;
    assert!(
        worker.agent_engine.is_some(),
        "faux worker must mount AgentSessionEngine"
    );

    // Listing initial triggers succeeds and returns both seeded session triggers.
    let listed = worker.dispatch("list_skill_triggers", &json!({})).await;
    assert!(listed.success, "list failed: {listed:?}");
    assert_eq!(
        listed.data.unwrap(),
        json!({ "triggers": [offload, local_only] })
    );

    // Validation rejects bad triggerId, reserved importName, relative packagePath, and bad mode.
    for (label, bad_payload) in [
        (
            "bad triggerId",
            json!({
                "triggerId": "Bad Upper",
                "importName": "offload",
                "packagePath": offload_pkg,
            }),
        ),
        (
            "reserved importName",
            json!({
                "triggerId": "offload",
                "importName": "rlm",
                "packagePath": offload_pkg,
            }),
        ),
        (
            "relative packagePath",
            json!({
                "triggerId": "offload",
                "importName": "offload",
                "packagePath": "relative/offload",
            }),
        ),
        (
            "invalid mode",
            json!({
                "triggerId": "offload",
                "importName": "offload",
                "packagePath": offload_pkg,
                "mode": "forever",
            }),
        ),
    ] {
        let resp = worker
            .dispatch("activate_skill_trigger", &bad_payload)
            .await;
        assert!(
            !resp.success,
            "{label}: activate_skill_trigger must reject invalid payload"
        );
    }

    // Deactivating removes the trigger without cold-booting a kernel.
    let removed = worker
        .dispatch(
            "deactivate_skill_trigger",
            &json!({ "triggerId": "offload" }),
        )
        .await;
    assert!(removed.success, "deactivate failed: {removed:?}");
    assert_eq!(
        removed.data.unwrap(),
        json!({ "ok": true, "triggerId": "offload", "removed": true })
    );

    let removed_again = worker
        .dispatch(
            "deactivate_skill_trigger",
            &json!({ "triggerId": "offload" }),
        )
        .await;
    assert!(removed_again.success);
    assert_eq!(
        removed_again.data.unwrap(),
        json!({ "ok": true, "triggerId": "offload", "removed": false })
    );

    let after = worker.dispatch("list_skill_triggers", &json!({})).await;
    assert!(after.success);
    assert_eq!(after.data.unwrap(), json!({ "triggers": [local_only] }));
}

#[tokio::test]
async fn worker_create_rejects_invalid_initial_skill_triggers() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("workspace");
    std::fs::create_dir_all(&cwd).unwrap();
    let config = WorkerConfig {
        socket_path: dir.path().join("bad-trigger.sock"),
        supervisor_socket_path: std::path::PathBuf::new(),
        token: "token".to_string(),
        worker_instance_id: String::new(),
        active_session_id: "bad-trigger-sess".to_string(),
        agent_dir: dir.path().join("agent"),
        recovery_journal_path: dir.path().join("bad-trigger-recovery.jsonl"),
        telemetry_disabled: Some(true),
        script: Some(json!({ "engine": "faux", "responses": ["ack"] })),
    };
    let worker = std::sync::Arc::new(Worker::new(config, None));
    let created = worker
        .dispatch(
            "create",
            &json!({
                "noSession": true,
                "cwd": cwd.display().to_string(),
                "skillTriggers": [{
                    "triggerId": "offload",
                    "importName": "offload",
                    "packagePath": dir.path().join("missing-pkg").display().to_string(),
                    "mode": "session",
                    "inheritChildren": true,
                }],
            }),
        )
        .await;
    assert!(
        !created.success,
        "create must reject missing skillTriggers packagePath"
    );
}
