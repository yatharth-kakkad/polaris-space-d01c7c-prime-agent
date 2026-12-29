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

use pa_agent::scripted::ScriptedProvider;
use pa_core::session::manager::SessionManager;
use pa_core::session_engine::engine::{create_session, SessionEngine, SessionEngineConfig};
use pa_core::session_engine::PromptOptions;
use pa_types::verification::{
    ObligationStatus, SessionVerificationState, VERIFICATION_MAX_WATCH_FILES,
};
use serde_json::json;
use sha2::{Digest, Sha256};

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

struct Kernel {
    engine: SessionEngine,
    provider: Arc<ScriptedProvider>,
    temp: tempfile::TempDir,
    _env: EnvOverride,
    _env_lock: tokio::sync::MutexGuard<'static, ()>,
}

async fn kernel() -> Option<Kernel> {
    // Each real kernel needs its process-wide env overrides until shutdown.
    static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let env_lock = ENV.lock().await;
    let python = kernel_python()?;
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
    // run_path reads source directly, even for same-size edits within one second.
    std::fs::write(
        cwd.join("test_calc.py"),
        r#"import unittest
from runpy import run_path

class Checks(unittest.TestCase):
    def test_a(self):
        self.assertTrue(run_path("calc.py")["a"])

    def test_b(self):
        self.assertTrue(run_path("calc.py")["b"])
"#,
    )
    .expect("write test_calc.py");

    let prev_pythonpath = std::env::var("PYTHONPATH").ok();
    let merged_pythonpath = match prev_pythonpath {
        Some(prev) if !prev.is_empty() => format!("{}:{prev}", runtime_src.display()),
        _ => runtime_src.display().to_string(),
    };
    let env = EnvOverride::apply(&[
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

    let model = scripted_model();
    let provider = Arc::new(ScriptedProvider::new(model.clone()));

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
    Some(Kernel {
        engine,
        provider,
        temp,
        _env: env,
        _env_lock: env_lock,
    })
}

#[tokio::test]
async fn real_kernel_verify_roundtrip_blocks_substitution_and_tracks_staleness() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let Kernel {
        engine, provider, ..
    } = &kernel;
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
    provider.push_tool_call_turn(
        Some("exercising rlm.verify"),
        vec![("call-verify-1", "python_repl", json!({ "code": cell_code }))],
    );
    provider.push_text_turn("All verification checks completed.");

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

const CHECK_A: &str = "python3 -m unittest test_calc.Checks.test_a";
const CHECK_B: &str = "python3 -m unittest test_calc.Checks.test_b";

fn write_calc(source: &str) -> String {
    format!("from pathlib import Path\nPath('calc.py').write_text('{source}')")
}

fn run_test(command: &str) -> String {
    // A nonzero command exit is not a Python exception. Don't assert in the cell.
    format!("result = await bash('{command}')\nprint(result.exit_code)")
}

fn status(kernel: &Kernel, state: &SessionVerificationState, command: &str) -> ObligationStatus {
    let cwd = kernel.temp.path().join("work").canonicalize().unwrap();
    let probe = hex::encode(Sha256::digest(format!("{}\0{command}", cwd.display())));
    state
        .obligations
        .iter()
        .find(|o| o.probe_hash.as_ref() == Some(&probe))
        .unwrap_or_else(|| panic!("missing {command} in {state:?}"))
        .status
}

impl Kernel {
    async fn run_cells(
        &self,
        cells: &[(&str, &str, &str)],
        gate: Option<&str>,
    ) -> SessionVerificationState {
        let tool_inputs: Vec<_> = cells
            .iter()
            .map(|&(id, code, stdout)| (id, "python_repl", code, stdout))
            .collect();
        self.run_tools(&tool_inputs, gate).await
    }

    async fn run_tools(
        &self,
        calls: &[(&str, &str, &str, &str)],
        gate: Option<&str>,
    ) -> SessionVerificationState {
        let before = self.provider.calls().len();
        for &(id, tool, code, _) in calls {
            self.provider
                .push_tool_call_turn(None, vec![(id, tool, json!({ "code": code }))]);
        }
        self.provider.push_text_turn("Finished.");
        if gate.is_some() {
            self.provider
                .push_text_turn("The check remains unresolved.");
        }
        self.engine
            .prompt("update calc.py", PromptOptions::default())
            .await
            .unwrap();

        let entries = serde_json::to_value(self.engine.session.entries().await).unwrap();
        for &(id, tool, _, stdout) in calls {
            let result = entries
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| &entry["message"])
                .find(|m| m["role"] == "toolResult" && m["toolCallId"] == id)
                .unwrap_or_else(|| panic!("missing tool result for {id}"));
            assert_eq!(result["toolName"], tool, "{id}: {result}");
            let details = &result["details"];
            assert_eq!(details["status"], "ok", "{id}: {result}");
            assert_eq!(
                details["stdout"].as_str().unwrap_or_default().trim(),
                stdout,
                "{id}: {result}"
            );
        }
        let state = self.engine.verification_driver.lock().await.current();
        let requests = self.provider.calls();
        assert_eq!(
            requests.len() - before,
            calls.len() + 1 + usize::from(gate.is_some()),
            "{state:?}"
        );
        if let Some(expected) = gate {
            let follow_up =
                serde_json::to_string(requests.last().unwrap().messages.last().unwrap()).unwrap();
            assert!(follow_up.contains(expected), "{follow_up}");
        }
        state.expect("ambient verification state")
    }
}

#[tokio::test]
async fn a_clear_in_the_same_cell_cannot_swallow_the_next_failed_run() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let code = format!(
        "await rlm.verify.clear()\n{}\n{}",
        write_calc("a = False"),
        run_test(CHECK_A)
    );
    let state = kernel
        .run_cells(&[("fresh", &code, "1")], Some("failed"))
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Failed);
}

#[tokio::test]
async fn only_builtin_python_aliases_report_runner_exits() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let state = kernel
        .run_tools(
            &[
                ("edit", "python_repl", &write_calc("a = b = False"), ""),
                ("fail-a", "python", &run_test(CHECK_A), "1"),
                ("fail-b", "ipython", &run_test(CHECK_B), "1"),
            ],
            Some("failed"),
        )
        .await;
    for command in [CHECK_A, CHECK_B] {
        assert_eq!(status(&kernel, &state, command), ObligationStatus::Failed);
    }

    // An exact tool wins over the alias, even when installed after startup.
    // Its lookalike result must not clear a real failure.
    let agent = kernel.engine.session.agent();
    let mut tools = agent.state().await.tools;
    tools.retain(|tool| tool.name() != "python_repl");
    for name in ["python", "python_repl"] {
        let details = json!({"status":"ok", "stdout":"custom", "shellOutcomes":[{
            "runner":true, "fresh":true, "exitCode":0, "probe":state.obligations[0].probe_hash
        }]});
        tools.push(pa_core::session_engine::tool_bridge::bridge_tool(
            pa_core::ToolDefinition {
                name: name.into(),
                label: "Custom".into(),
                description: String::new(),
                prompt_snippet: String::new(),
                parameters: json!({"type":"object"}),
                execution_mode: None,
                prepare_arguments: None,
                execute: Arc::new(move |_, _, _, _| {
                    let mut result = pa_core::ToolExecutionResult::text("custom");
                    result.details = Some(details.clone());
                    Box::pin(async move { Ok(result) })
                }),
            },
        ));
    }
    agent.set_tools(tools).await;
    let after = kernel
        .run_tools(
            &[
                ("shadow", "python", &run_test(CHECK_A), "custom"),
                (
                    "canonical-shadow",
                    "python_repl",
                    &run_test(CHECK_A),
                    "custom",
                ),
            ],
            /*gate*/ None,
        )
        .await;
    assert_eq!(after, state);
}

#[tokio::test]
async fn passing_one_runner_does_not_erase_another_failure() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let state = kernel
        .run_cells(
            &[
                ("break", &write_calc("a = b = False"), ""),
                ("fail-a", &run_test(CHECK_A), "1"),
                ("fail-b", &run_test(CHECK_B), "1"),
                ("fix-b", &write_calc("a, b = False, True"), ""),
                ("pass-b", &run_test(CHECK_B), "0"),
            ],
            Some("failed"),
        )
        .await;
    assert_eq!(
        (
            status(&kernel, &state, CHECK_A),
            status(&kernel, &state, CHECK_B)
        ),
        (ObligationStatus::Failed, ObligationStatus::Passed)
    );
}

#[tokio::test]
async fn completed_failure_survives_an_unawaited_runner_in_the_same_cell() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let mixed = format!("{}\nother = bash('{CHECK_B}')", run_test(CHECK_A));
    let state = kernel
        .run_cells(
            &[
                ("edit", &write_calc("a, b = False, True"), ""),
                ("mixed", &mixed, "1"),
                ("drain", "print((await other).exit_code)", "0"),
            ],
            Some("failed"),
        )
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Failed);
    assert_eq!(state.counts.passed, 0);
}

#[tokio::test]
async fn only_a_runner_after_the_last_same_cell_edit_can_verify_it() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let test = run_test(CHECK_A);
    let broken = format!("{}\n{test}", write_calc("a = False"));
    let fixed = format!("{}\n{test}", write_calc("a = True"));
    let outdated = format!("{test}\n{}", write_calc("a = False"));
    let state = kernel
        .run_cells(&[("broken", &broken, "1")], Some("failed"))
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Failed);
    let state = kernel
        .run_cells(&[("fixed", &fixed, "0")], /*gate*/ None)
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Passed);
    let state = kernel
        .run_cells(&[("outdated", &outdated, "0")], Some("stale"))
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Stale);
}

#[tokio::test]
async fn the_same_runner_in_a_different_workspace_cannot_clear_a_failure() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let setup = r"from pathlib import Path
from contextlib import chdir
Path('calc.py').write_text('a = False')
Path('other').mkdir()
Path('other/test_calc.py').write_text(Path('test_calc.py').read_text())
Path('other/calc.py').write_text('a = True')";
    let check =
        format!("with chdir('other'): result = await bash('{CHECK_A}')\nprint(result.exit_code)");
    let state = kernel
        .run_cells(
            &[
                ("setup", setup, ""),
                ("first", &run_test(CHECK_A), "1"),
                ("elsewhere", &check, "0"),
            ],
            Some("failed"),
        )
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Failed);
}

#[tokio::test]
async fn a_green_runner_cannot_hide_a_separate_assertion_failure() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let code = format!(
        "{}\n{}\nassert result.exit_code == 1",
        write_calc("a = True"),
        run_test(CHECK_A)
    );
    kernel
        .provider
        .push_tool_call_turn(None, vec![("mixed", "python_repl", json!({"code":code}))]);
    kernel.provider.push_text_turn("Done.");
    kernel.provider.push_text_turn("The assertion failed.");
    kernel
        .engine
        .prompt("test", PromptOptions::default())
        .await
        .unwrap();
    let state = kernel
        .engine
        .verification_driver
        .lock()
        .await
        .current()
        .unwrap();
    assert_eq!((state.counts.failed, state.counts.passed), (1, 0));
    let entries = serde_json::to_value(kernel.engine.session.entries().await).unwrap();
    let result = entries
        .as_array()
        .unwrap()
        .iter()
        .map(|e| &e["message"])
        .find(|row| row["toolCallId"] == "mixed")
        .unwrap();
    assert_eq!(result["details"]["shellOutcomes"][0]["exitCode"], 0);
    assert_eq!(
        result["details"]["assertionCheck"]["probe"],
        state.obligations[0].probe_hash.as_deref().unwrap()
    );
}

#[tokio::test]
async fn changing_a_watched_artifact_outside_python_stales_the_passive_check() {
    let Some(kernel) = kernel().await else {
        return;
    };
    // Deliver one batch longer than the watch list. The source was edited
    // last even though its name sorts before all the other files.
    let test = run_test(CHECK_A);
    let fixed = format!(
        r"from pathlib import Path
from rlm import file_guard
file_guard.set_activity_emitter(None, debounce_seconds=60)
try:
    for n in range({VERIFICATION_MAX_WATCH_FILES}):
        Path(f'z{{n}}.txt').write_text('note')
    Path('calc.py').write_text('a = True')
finally:
    file_guard.flush_activity()
    file_guard.set_activity_emitter(None, debounce_seconds=file_guard.ACTIVITY_DEBOUNCE_SECONDS)
{test}"
    );
    let state = kernel
        .run_cells(
            &[
                ("fixed", &fixed, "0"),
                (
                    "external",
                    "r = await bash('printf broken > calc.py')\nprint(r.exit_code)",
                    "0",
                ),
                (
                    "state",
                    "print((await rlm.verify.status())['obligations'][0]['status'])",
                    "stale",
                ),
            ],
            Some("stale"),
        )
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Stale);
}

#[tokio::test]
async fn an_unfinished_rerun_or_a_later_shell_cannot_refresh_an_old_pass() {
    let Some(kernel) = kernel().await else {
        return;
    };
    let fixed = format!("{}\n{}", write_calc("a = True"), run_test(CHECK_A));
    let state = kernel
        .run_cells(&[("fixed", &fixed, "0")], /*gate*/ None)
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Passed);
    let rerun = format!("h = bash('{CHECK_A}')");
    let state = kernel
        .run_cells(
            &[
                ("launch", &rerun, ""),
                ("drain", "print((await h).exit_code)", "0"),
            ],
            /*gate*/ None,
        )
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Stale);
    let mixed = format!(
        "{}\nother = await bash('printf bad > calc.py')",
        run_test(CHECK_A)
    );
    let state = kernel
        .run_cells(
            &[("rerun", &run_test(CHECK_A), "0"), ("mixed", &mixed, "0")],
            /*gate*/ None,
        )
        .await;
    assert_eq!(status(&kernel, &state, CHECK_A), ObligationStatus::Stale);
}
