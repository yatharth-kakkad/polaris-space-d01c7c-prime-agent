// Pedantic-gate dispositions as src/lib.rs (large_futures/too_many_lines/casts).
#![allow(
    clippy::large_futures,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

//! Verifier: end-to-end `rlm.verify` contract over a REAL Python kernel and full
//! `SessionEngine` host bridge (no model API calls; driven by `ScriptedProvider`).
//! Exercises immutable obligation declaration, locked probe execution, refusal of
//! silent probe substitution, automatic stale detection on watched-file mutation,
//! advisory warning injection on `rlm.plan.done`, and durable session JSONL persistence.
#![cfg(unix)]

use std::path::PathBuf;
use std::sync::Arc;

use pa_agent::scripted::{tool_call_turn_steps, ScriptedProvider, ScriptedTurn};
use pa_core::session::manager::SessionManager;
use pa_core::session_engine::engine::{create_session, SessionEngineConfig};
use pa_core::session_engine::PromptOptions;
use serde_json::json;

fn kernel_python() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("PA_CORE_KERNEL_PYTHON") {
        let explicit = PathBuf::from(explicit);
        assert!(
            explicit.exists(),
            "PA_CORE_KERNEL_PYTHON {} not found",
            explicit.display()
        );
        return Some(explicit);
    }
    let candidate = PathBuf::from(std::env::var("HOME").map_or_else(
        |_| "/home/ubuntu/.prime/agent/kernel-venv/bin/python".to_string(),
        |home| format!("{home}/.prime/agent/kernel-venv/bin/python"),
    ));
    if candidate.exists() {
        let has_verify = std::process::Command::new(&candidate)
            .args(["-c", "import rlm; assert hasattr(rlm, 'verify')"])
            .status()
            .is_ok_and(|s| s.success());
        if has_verify {
            return Some(candidate);
        }
        eprintln!(
            "kernel python {} lacks rlm.verify (older installed runtime); skipping live kernel test",
            candidate.display()
        );
        return None;
    }
    eprintln!(
        "kernel python {} not found; skipping live kernel test",
        candidate.display()
    );
    None
}

struct EnvOverride {
    saved: Vec<(String, Option<String>)>,
}

impl EnvOverride {
    fn apply(pairs: &[(&str, Option<String>)]) -> Self {
        let saved = pairs
            .iter()
            .map(|(key, value)| {
                let prev = std::env::var(key).ok();
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
                ((*key).to_string(), prev)
            })
            .collect();
        Self { saved }
    }
}

impl Drop for EnvOverride {
    fn drop(&mut self) {
        for (key, prev) in &self.saved {
            match prev {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn scripted_model() -> pa_agent::types::Model {
    serde_json::from_value(json!({
        "id": "faux-1", "name": "Faux", "api": "test", "provider": "faux",
        "baseUrl": "http://localhost", "reasoning": false,
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 200_000, "maxTokens": 4_000
    }))
    .expect("faux loop model")
}

fn registry_model() -> pa_types::ai::Model {
    serde_json::from_value(json!({
        "id": "faux-1", "name": "Faux", "api": "test", "provider": "faux",
        "baseUrl": "http://localhost", "reasoning": false, "input": ["text"],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 200_000, "maxTokens": 4_000
    }))
    .expect("faux registry model")
}

#[tokio::test]
async fn real_kernel_verify_roundtrip_blocks_substitution_and_tracks_staleness() {
    let Some(python) = kernel_python() else {
        return;
    };
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let runtime_src = repo_root.join("prime-agent-runtime/src");
    let temp = tempfile::TempDir::new().expect("tempdir");
    let agent_dir = temp.path().join("agent");
    let sessions_dir = agent_dir.join("sessions");
    std::fs::create_dir_all(&sessions_dir).expect("sessions_dir");
    let cwd = temp.path().join("work");
    std::fs::create_dir_all(&cwd).expect("work");
    std::fs::write(cwd.join("calc.py"), "VALUE = 5\n").expect("write calc.py");

    let prev_pythonpath = std::env::var("PYTHONPATH").ok();
    let merged_pythonpath = match prev_pythonpath {
        Some(prev) if !prev.is_empty() => format!("{}:{prev}", runtime_src.display()),
        _ => runtime_src.display().to_string(),
    };
    let _env = EnvOverride::apply(&[
        (
            "PRIME_AGENT_KERNEL_PYTHON",
            Some(python.display().to_string()),
        ),
        ("PI_PACKAGE_DIR", Some(repo_root.display().to_string())),
        ("PYTHONPATH", Some(merged_pythonpath)),
        ("PRIME_AGENT_CODING_AGENT_DIR", None),
        ("PRIME_API_KEY", None),
    ]);

    let mut session = SessionManager::in_memory(&cwd);
    session.materialize_session_file(Some(sessions_dir));

    let cell_code = r#"
import pathlib
from rlm import file_guard

await rlm.plan.write(["Lock check", "Verify after edit"])

def check_calc():
    ns = {}
    exec(pathlib.Path("calc.py").read_text(), ns)
    assert ns["VALUE"] == 5, f"expected 5, got {ns['VALUE']}"

await rlm.verify.expect("calc_eq_5", "calc.py sets VALUE == 5", check=check_calc, watch=["calc.py"])
r1 = await rlm.verify.run("calc_eq_5")
assert r1["obligations"][0]["status"] == "passed", r1

# The host lock must protect a replacement even after losing the kernel cache.
import importlib
verify_module = importlib.import_module("rlm.verify")
for cold in (False, True):
    if cold:
        verify_module._LOCAL_PROBES.clear()
    attempted = []
    try:
        await rlm.verify.run("calc_eq_5", check=lambda: attempted.append(True))
        raise AssertionError("substitution should have been refused")
    except Exception as exc:
        assert "Probe hash mismatch" in str(exc), str(exc)
    assert not attempted

rebound = await rlm.verify.run("calc_eq_5", check=check_calc)
assert rebound["obligations"][0]["artifactDigest"] == r1["obligations"][0]["artifactDigest"]

# Extending the contract invalidates the earlier pass and retains both paths.
expanded = await rlm.verify.expect("calc_eq_5", "calc.py sets VALUE == 5", watch=["second.py"])
assert expanded["obligations"][0]["status"] == "stale", expanded
rechecked = await rlm.verify.run("calc_eq_5")
assert rechecked["obligations"][0]["watchFiles"] == ["calc.py", "second.py"]
assert (await rlm.verify.status())["obligations"][0]["status"] == "passed"

# Mutate watched file -> status() detects drift -> stale -> plan.done warns!
pathlib.Path("calc.py").write_text("VALUE = 99\n")
file_guard.flush_activity()
st = await rlm.verify.status()
assert st["obligations"][0]["status"] == "stale", st

p_warn = await rlm.plan.done(1)
assert any("1 stale [calc_eq_5]" in w for w in p_warn.get("warnings", [])), p_warn

# Re-run locked check -> fails; restore file -> passes -> plan.done clean!
r_fail = await rlm.verify.run("calc_eq_5")
assert r_fail["obligations"][0]["status"] == "failed", r_fail

pathlib.Path("calc.py").write_text("VALUE = 5\n")
file_guard.flush_activity()
r_ok = await rlm.verify.run("calc_eq_5")
assert r_ok["obligations"][0]["status"] == "passed", r_ok

p_clean = await rlm.plan.done(2)
assert "warnings" not in p_clean, p_clean
print("VERIFY_KERNEL_E2E_OK")
"#;

    let model = scripted_model();
    let provider = Arc::new(ScriptedProvider::new(model.clone()));
    provider.push_turn(ScriptedTurn::Events(tool_call_turn_steps(
        &model,
        Some("exercising rlm.verify"),
        vec![("call-verify-1", "python_repl", json!({ "code": cell_code }))],
    )));
    provider.push_text_turn("All verification checks completed.");

    let engine = create_session(SessionEngineConfig {
        cell_wake: None,
        on_background_cell: None,
        on_late_sent_agent_message: None,
        board_post_hook: None,
        semantic_edges: None,
        cron_store: None,
        queued_steering_probe: None,
        should_stop_after_turn: None,
        image_model_router: None,
        steering_mode: None,
        follow_up_mode: None,
        cwd,
        agent_dir,
        model: Some(model),
        thinking_level: None,
        subagent_effort: None,
        stream_fn: Some(provider.stream_fn()),
        tools: Vec::new(),
        custom_system_prompt: None,
        prompt_guidelines: Vec::new(),
        session_manager: Some(session),
        extra_host_handlers: None,
        conversation_log_path: None,
        additional_skill_paths: Vec::new(),
        additional_prompt_paths: Vec::new(),
        extra_builtin_skill_overrides: Vec::new(),
        initial_skill_triggers: Vec::new(),
        rlm_subagent_host: None,
        usage_store: None,
        inbox: None,
        progress_note_emit: None,
        rlm_depth: None,
        factory_child: false,
        refine_child: false,
        factory_contract: None,
        daemonless: true,
        telemetry: None,
        model_info: Some(registry_model()),
        mcp_manager: None,
        kernel_ready_gate: None,
        prewarm_ipython_kernel: None,
        on_background_work_settled: None,
        on_file_activity: None,
        pending_file_shifts: None,
        plan_driver: None,
        plan_mutation_hook: None,
        bash_notice_wake: None,
        queued_goal_context_purge: None,
    })
    .await
    .expect("create_session");

    let outcome = engine
        .prompt("run verify e2e", PromptOptions::default())
        .await
        .expect("prompt");
    assert_eq!(outcome, pa_core::session_engine::PromptOutcome::Prompt);

    let entries = serde_json::to_value(engine.session.entries().await).unwrap();
    let rows = entries.as_array().unwrap();
    let result = rows
        .iter()
        .map(|entry| &entry["message"])
        .find(|message| message["role"] == "toolResult" && message["toolCallId"] == "call-verify-1")
        .expect("kernel result");
    assert_eq!(result["details"]["status"], "ok", "{}", result["content"]);
    assert!(result["details"]["stdout"]
        .as_str()
        .unwrap()
        .lines()
        .any(|line| line == "VERIFY_KERNEL_E2E_OK"));
    assert!(rows
        .iter()
        .any(|entry| entry["customType"] == "session_verification_state"));
    let final_state = engine
        .verification_driver
        .lock()
        .await
        .current()
        .expect("verification state present");
    assert_eq!(final_state.counts.passed, 1);
    assert_eq!(final_state.counts.open_count(), 0);

    // A real workspace write, passing check and later edit must steer once. The
    // final answer can report the blocker without another tool or continuation.
    let before = provider.calls().len();
    let cells = [
        (
            "write",
            "p = pathlib.Path('gate.py')\np.write_text('VALUE = 5')\nfile_guard.flush_activity()",
        ),
        ("check", "assert p.read_text() == 'VALUE = 5'"),
        (
            "edit",
            "p.write_text('VALUE = 6')\nfile_guard.flush_activity()",
        ),
        // Neither a success-looking string nor a check preceding another edit
        // provides a receipt for the final file.
        ("prose", "print('pytest: 12 passed')"),
        ("race", "assert p.read_text() == 'VALUE = 6'\np.write_text('VALUE = 7')\nfile_guard.flush_activity()"),
    ];
    for (id, code) in cells {
        provider.push_tool_call_turn(None, vec![(id, "python_repl", json!({ "code": code }))]);
    }
    provider.push_text_turn("Finished.");
    provider.push_text_turn("The final gate.py edit remains unverified.");
    engine
        .prompt("edit gate.py", PromptOptions::default())
        .await
        .unwrap();
    let requests = provider.calls();
    assert_eq!(requests.len() - before, cells.len() + 2);
    let follow_up =
        serde_json::to_string(requests.last().unwrap().messages.last().unwrap()).unwrap();
    assert!(
        follow_up.contains("stale")
            && follow_up.contains("ambient:last_check")
            && follow_up.contains("gate.py"),
        "{follow_up}"
    );

    // The same session now has a failed ambient check, but this new request
    // was diagnostic only. Prior code edits must not trigger another turn.
    provider.push_tool_call_turn(
        None,
        vec![(
            "diagnose",
            "python_repl",
            json!({ "code": "assert p.read_text() == 'VALUE = 5'" }),
        )],
    );
    provider.push_text_turn("The value is 7, not 5.");
    engine
        .prompt("why does this check fail?", PromptOptions::default())
        .await
        .unwrap();
    let diagnostic = engine.verification_driver.lock().await.current().unwrap();
    assert!(diagnostic.obligations.iter().any(|o| {
        o.id == pa_core::verification::AMBIENT_LAST_CHECK_ID
            && o.status == pa_types::verification::ObligationStatus::Failed
    }));
    assert_eq!(provider.calls().len() - requests.len(), 2);
}
