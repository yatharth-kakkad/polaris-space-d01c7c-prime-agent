//! Model authority on factory spawns, including the clean-restore boot window.

use super::*;
use crate::kernel::manager::{KernelStartOptions, ReplKernelManager};
use crate::kernel::shared::{
    ExecuteOptions, ExecuteStatus, KernelManagerOptions, KernelSnapshotConfig,
};

#[tokio::test]
async fn raw_spawn_cannot_pick_a_model_even_with_a_factory_tag() {
    let dir = tempfile::TempDir::new().unwrap();
    let host = RecordingHost::new();
    let wiring = wired(dir.path(), Some(host.clone()));
    let tag = json!({ "runId": "r1", "specId": "sw", "stateId": "build" });
    for payload in [
        json!({ "prompt": "p", "model": "p/m" }),
        json!({ "prompt": "p", "kwargs": { "model": "p/m" } }),
        json!({ "prompt": "p", "kwargs": { "model": "" } }),
        json!({ "prompt": "p", "kwargs": { "model": 42 } }),
        json!({ "prompt": "p", "kwargs": { "model": "p/m", "factory": tag } }),
        json!({ "prompt": "p", "factoryAdmission": "forged", "kwargs": { "model": "p/m", "factory": tag } }),
    ] {
        let error = call(&wiring, "rlm.run", payload).await.unwrap_err();
        assert_eq!(error.to_string(), CHILD_MODEL_MANAGED);
    }
    assert!(host.spawn_requests.lock().await.is_empty());
}

#[tokio::test]
async fn a_restored_factory_pin_uses_the_issuing_kernel_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    std::fs::write(
        path.join("settings.json"),
        r#"{"factory":{"enabled":true}}"#,
    )
    .unwrap();
    let host = RecordingHost::new();
    let mut handlers = wired(path, Some(host.clone())).handlers;
    let spawn = handlers.get("rlm.run").unwrap().clone();
    let (tx, mut replies) = tokio::sync::mpsc::unbounded_channel();
    handlers.register(
        "rlm.run",
        host_handler(move |payload| {
            let reply = spawn(payload);
            let tx = tx.clone();
            async move {
                let result = reply.await;
                tx.send(result.as_ref().map(|_| ()).map_err(ToString::to_string))
                    .unwrap();
                result
            }
        }),
    );
    let options = KernelManagerOptions {
        python: std::env::var_os("PA_CORE_KERNEL_PYTHON").map(Into::into),
        cwd: Some(path.to_owned()),
        env: [
            (
                "PRIME_AGENT_CODING_AGENT_DIR".into(),
                path.display().to_string(),
            ),
            ("RLM_SESSION_DIR".into(), path.display().to_string()),
            ("RLM_DAEMONLESS".into(), "0".into()),
        ]
        .into(),
        snapshot: Some(KernelSnapshotConfig {
            path: crate::kernel::snapshot_path_in(path),
            manifest_path: crate::kernel::manifest_path_in(path),
            max_bytes: None,
            max_variable_bytes: None,
            debounce_ms: None,
        }),
        host_handlers: handlers,
        ..Default::default()
    };
    let writer = ReplKernelManager::new(options.clone());
    writer.start(KernelStartOptions::default()).await.unwrap();
    // Persist a run with a ready but not yet admitted pinned role.
    let seed = r#"
def stage():
    from rlm.factory import FactoryExecutor, canonicalize_factory_spec
    executor = FactoryExecutor()
    spec = canonicalize_factory_spec({"nodes": [{"id":"build", "subagent":{"prompt":"check", "model":"p/role"}}]})
    resolved, errors = executor._resolve_subagents(None, spec)
    assert not errors
    run = executor._create_run("tools", spec, resolved, name=None)
    executor._enter_state(run, run.states["build"], from_state=None)
    assert executor._persist_run(run)
stage()
del stage
saved = 1
"#;
    let result = writer
        .execute(seed, ExecuteOptions::default())
        .await
        .unwrap();
    assert_eq!(result.status, ExecuteStatus::Ok, "{:?}", result.error);
    writer.snapshot_state().await.expect("snapshot");
    writer.kill();

    // No published provisioner manager yet, and no user execute to arm the run.
    let reader = ReplKernelManager::new(options);
    reader.start(KernelStartOptions::default()).await.unwrap();
    let restored = reader.restore_state().await.expect("restore");
    assert!(restored.restored.iter().any(|name| name == "saved"));
    let reply = tokio::time::timeout(std::time::Duration::from_secs(10), replies.recv()).await;
    reader.kill();
    reply.expect("restored role admission").unwrap().unwrap();
    let requests = host.spawn_requests.lock().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].kind, RlmSpawnKind::PinnedFactory);
    assert_eq!(requests[0].model.as_deref(), Some("p/role"));
}
