//! Exercise the provider boundary and result retrieval through a real kernel.
#![cfg(unix)]

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pa_agent::scripted::ScriptedProvider;
use pa_agent::stream::LlmContext;
use pa_agent::types::{Message, Model, ToolResultContent, ToolResultMessage};
use pa_core::session::manager::SessionManager;
use pa_core::session_engine::engine::{create_session, SessionEngineConfig};
use pa_core::session_engine::PromptOptions;
use pa_types::session::{AgentMessage, FileEntry};
use serde_json::json;

// This integration binary has one test, so no other test shares these overrides.
#[derive(Default)]
struct KernelEnv(Vec<(&'static str, Option<OsString>)>);

impl KernelEnv {
    fn set(&mut self, key: &'static str, value: &Path) {
        self.0.push((key, env::var_os(key)));
        env::set_var(key, value);
    }
}

impl Drop for KernelEnv {
    fn drop(&mut self) {
        for (key, old) in &self.0 {
            match old {
                Some(value) => env::set_var(key, value),
                None => env::remove_var(key),
            }
        }
    }
}

fn stored<'a>(entries: &'a [FileEntry], id: &str) -> &'a str {
    let result = entries
        .iter()
        .find_map(|entry| {
            let FileEntry::Message {
                message: AgentMessage::ToolResult(row),
                ..
            } = entry
            else {
                return None;
            };
            (row.tool_call_id == id).then_some(row)
        })
        .unwrap_or_else(|| panic!("missing session result {id}"));
    let details = result.details.as_ref().expect("kernel details");
    assert_eq!(details["status"], "ok", "{id}: {:?}", result.content);
    let text = details["stdout"].as_str().expect("kernel stdout");
    assert_eq!(result.content.len(), 1);
    assert_eq!(result.content[0].text(), Some(text));
    text
}

fn visible<'a>(request: &'a LlmContext, id: &str) -> &'a ToolResultMessage {
    request
        .messages
        .iter()
        .find_map(|message| {
            let Message::ToolResult(row) = message else {
                return None;
            };
            (row.tool_call_id == id).then_some(row)
        })
        .unwrap_or_else(|| panic!("missing provider result {id}"))
}

// Keep the same session alive across both prompts and the typed host callback.
#[allow(clippy::large_futures, clippy::too_many_lines)]
#[tokio::test]
async fn only_clean_passing_test_output_is_compact_and_retrievable() {
    let python = env::var_os("PA_CORE_KERNEL_PYTHON")
        .map(PathBuf::from)
        .or_else(|| {
            let home = PathBuf::from(env::var_os("HOME")?);
            let installed = home.join(".prime/agent/kernel-venv/bin/python");
            installed.is_file().then_some(installed)
        });
    let Some(python) = python else {
        eprintln!("no kernel interpreter; set PA_CORE_KERNEL_PYTHON to run verified_views");
        return;
    };
    assert!(
        python.is_file(),
        "missing interpreter: {}",
        python.display()
    );
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let agent_dir = temp.path().join("agent");
    let cwd = temp.path().join("work");
    for dir in [&home, &agent_dir, &cwd] {
        std::fs::create_dir(dir).unwrap();
    }
    let mut vars = KernelEnv::default();
    vars.set("HOME", &home);
    vars.set("PRIME_AGENT_CODING_AGENT_DIR", &agent_dir);
    vars.set("PRIME_AGENT_KERNEL_PYTHON", &python);
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    vars.set("PI_PACKAGE_DIR", &repo);

    let model = Model {
        context_window: 200_000,
        max_tokens: 4_000,
        ..Model::unknown()
    };
    let provider = Arc::new(ScriptedProvider::new(model.clone()));
    let mut session = SessionManager::in_memory(&cwd);
    session.materialize_session_file(Some(agent_dir.join("sessions")));
    let engine = create_session(SessionEngineConfig {
        cwd,
        agent_dir,
        model: Some(model),
        stream_fn: Some(provider.stream_fn()),
        session_manager: Some(session),
        daemonless: true,
        ..SessionEngineConfig::default()
    })
    .await
    .unwrap();
    let cell = |id: &str, code: &str| {
        provider.push_tool_call_turn(None, vec![(id, "python_repl", json!({ "code": code }))]);
    };
    cell(
        "write",
        r#"from pathlib import Path
from rlm import file_guard
# Only the failing module is picked up by bare unittest discovery.
for name, expected in [("batch_ok", 19900), ("batch_notice", 19900), ("test_failure", 0)]:
    Path(name + ".py").write_text(f"""import unittest, warnings
class Batch(unittest.TestCase):
    def test_total(self):
        if __name__ == "batch_notice":
            warnings.simplefilter("always")
            warnings.warn("check this batch")
        total = 0
        for i in range(200):
            total += i
            print("batch row %03d: subtotal %05d" % (i, total))
        self.assertEqual(total, {expected})
""")
file_guard.flush_activity()"#,
    );
    cell(
        "pass",
        r#"r=await bash("python3 -m unittest -v batch_ok"); print(r.output,end="")"#,
    );
    provider.push_text_turn("The batch passed.");
    engine
        .prompt("write and run the batch", PromptOptions::default())
        .await
        .unwrap();

    let calls = provider.calls();
    let follow_up = calls.last().unwrap();
    let projected = visible(follow_up, "pass");
    let [ToolResultContent::Text(summary)] = projected.content.as_slice() else {
        panic!("expected one compact test result");
    };
    let (_, tail) = summary
        .text
        .split_once("await rlm.results.read(\"")
        .expect("retrieval call");
    let (reference, _) = tail.split_once("\")").expect("quoted reference");
    assert_eq!(reference.len(), 32);
    assert!(reference.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(projected.details.is_none());
    assert!(!serde_json::to_string(&follow_up.messages)
        .unwrap()
        .contains("batch row 000: subtotal"));

    cell(
        "read",
        &format!(r#"print(await rlm.results.read("{reference}"), end="")"#),
    );
    cell(
        "slice",
        &format!(r#"print(await rlm.results.read("{reference}", start=137, limit=41), end="")"#),
    );
    cell("replay", r#"print(r.output, end="")"#);
    cell(
        "noisy",
        r#"n=await bash("python3 -m unittest -v batch_ok"); print(n.output,end=""); print("extra output")"#,
    );
    cell(
        "warning",
        r#"w=await bash("python3 -m unittest -v batch_notice"); print(w.output,end="")"#,
    );
    cell(
        "multiline",
        r#"m=await bash("python3 -m unittest\necho done"); print(m.output,end="")"#,
    );
    cell(
        "fail",
        r#"f=await bash("python3 -m unittest -v test_failure"); print(f.output,end="")"#,
    );
    cell("silent", r#"ignored=await bash("exit 9")"#);
    cell(
        "exits",
        "print(r.exit_code, n.exit_code, w.exit_code, m.exit_code, f.exit_code)",
    );
    provider.push_text_turn("The second batch failed.");
    engine
        .prompt("retrieve and compare the batches", PromptOptions::default())
        .await
        .unwrap();

    let entries = engine.session.entries().await;
    let original = stored(&entries, "pass");
    assert_eq!(original.matches("batch row").count(), 200);
    assert!(summary.text.len() < original.len() / 4);
    assert_eq!(stored(&entries, "read"), original);
    assert_eq!(
        stored(&entries, "slice"),
        original.chars().skip(137).take(41).collect::<String>()
    );
    assert_eq!(stored(&entries, "replay"), original);
    assert!(stored(&entries, "noisy").ends_with("extra output\n"));
    assert!(stored(&entries, "warning").contains("UserWarning: check this batch"));
    let multiline = stored(&entries, "multiline");
    assert!(multiline.contains("AssertionError") && multiline.ends_with("done\n"));
    assert!(stored(&entries, "fail").contains("AssertionError"));
    assert_eq!(stored(&entries, "exits"), "0 0 0 0 1\n");

    let calls = provider.calls();
    let request = calls.last().unwrap();
    assert_eq!(visible(request, "pass"), projected);
    // A shell's nonzero exit is independent of the enclosing cell's success.
    let silent = visible(request, "silent");
    let details = silent.details.as_ref().unwrap();
    assert_eq!(details["status"], "ok");
    assert_eq!(details["shellOutcomes"][0]["exitCode"], 9);
    let [ToolResultContent::Text(exit)] = silent.content.as_slice() else {
        panic!("missing exit status");
    };
    assert!(exit.text.contains('9'));
    assert!(details.get("check").is_none());
    for id in [
        "read",
        "slice",
        "replay",
        "noisy",
        "warning",
        "multiline",
        "fail",
    ] {
        let stdout = stored(&entries, id);
        let row = visible(request, id);
        assert_eq!(row.content, [ToolResultContent::text(stdout)], "{id}");
        assert_eq!(row.details.as_ref().unwrap()["stdout"], stdout, "{id}");
    }
    eprintln!(
        "provider result text: {} bytes on replay, {} bytes projected",
        original.len(),
        summary.text.len()
    );
}
