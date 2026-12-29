//! Exercise the provider boundary and result retrieval through a real kernel.
#![cfg(unix)]

use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pa_agent::scripted::ScriptedProvider;
use pa_agent::stream::LlmContext;
use pa_agent::types::{Message, Model, ToolResultContent, ToolResultMessage};
use pa_core::kernel::shared::DEFAULT_MAX_OUTPUT_CHARS;
use pa_core::session::manager::SessionManager;
use pa_core::session_engine::engine::{create_session, SessionEngineConfig};
use pa_core::session_engine::PromptOptions;
use pa_types::session::{AgentMessage, FileEntry};
use serde_json::json;
use sha2::{Digest, Sha256};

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

fn stored_row<'a>(entries: &'a [FileEntry], id: &str) -> &'a pa_types::ai::ToolResultMessage {
    entries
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
        .unwrap_or_else(|| panic!("missing session result {id}"))
}

fn stored<'a>(entries: &'a [FileEntry], id: &str) -> &'a str {
    let result = stored_row(entries, id);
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

fn result_reference(row: &ToolResultMessage) -> &str {
    let [ToolResultContent::Text(summary)] = row.content.as_slice() else {
        panic!("expected one compact result");
    };
    assert!(row.details.is_none());
    let (_, tail) = summary
        .text
        .split_once("await rlm.results.read(\"")
        .expect("retrieval call");
    let (reference, _) = tail.split_once("\")").expect("quoted reference");
    assert_eq!(reference.len(), 32);
    assert!(reference
        .bytes()
        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    reference
}

fn digest(text: &str) -> String {
    hex::encode(Sha256::digest(text))
}

fn search_preview<'a>(
    entries: &'a [FileEntry],
    id: &str,
    raw: &str,
    displayed: &str,
    count: usize,
    files: Option<usize>,
) -> &'a str {
    let details = stored_row(entries, id).details.as_ref().expect("details");
    assert_eq!(details["status"], "ok", "{id}");
    assert!(details.get("check").is_none(), "{id}");
    assert!(details.get("assertionCheck").is_none(), "{id}");
    let outcome = &details["searchOutcome"];
    let preview = outcome["preview"].as_str().expect("search preview");
    let mut expected = json!({
        "kind": if files.is_some() { "repo" } else { "web" },
        "complete": true,
        "outputDigest": digest(raw),
        "renderDigest": digest(displayed),
        "count": count,
        "preview": preview,
    });
    if let Some(files) = files {
        expected["files"] = json!(files);
        let [run] = details["shellOutcomes"]
            .as_array()
            .expect("shell outcomes")
            .as_slice()
        else {
            panic!("{id}: expected one shell outcome");
        };
        assert_eq!(run["runner"], false, "{id}");
        assert_eq!(run["exitCode"], 0, "{id}");
        assert_eq!(run["fresh"], true, "{id}");
        let probe = run["probe"].as_str().expect("probe");
        assert_eq!(probe.len(), 64, "{id}");
        assert!(probe.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
        assert_eq!(run["outputDigest"], outcome["outputDigest"], "{id}");
    } else {
        assert!(details.get("shellOutcomes").is_none(), "{id}");
    }
    assert_eq!(outcome, &expected, "{id}");
    assert!(
        preview.len() <= 8_192 && preview.len() < displayed.len(),
        "{id}"
    );
    preview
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
    let mut repo_output = String::new();
    let mut diagnostic_source = String::new();
    for (index, name) in ["lookup_a.txt", "lookup_b.txt"].into_iter().enumerate() {
        let mut source = String::new();
        for line in 1..=40 {
            let number = index * 40 + line - 1;
            let row = format!(
                "needle row {number:03}: café 東京 🦀 amber lantern meadow across alpine trail\n"
            );
            source.push_str(&row);
            write!(repo_output, "{name}:{line}:{row}").unwrap();
        }
        if index == 0 {
            diagnostic_source = source.replacen("amber", "Error: upstream", 1);
        }
        std::fs::write(cwd.join(name), source).unwrap();
    }
    std::fs::write(cwd.join("lookup_c.txt"), diagnostic_source).unwrap();
    std::fs::write(cwd.join("lookup_output.txt"), &repo_output).unwrap();
    let mut json_source = String::new();
    for number in 0..12 {
        writeln!(
            json_source,
            "needle json {number:02}: café 東京 🦀 amber lantern meadow across alpine trail"
        )
        .unwrap();
    }
    std::fs::write(cwd.join("lookup_json.txt"), json_source).unwrap();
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
        "raised",
        r#"print("before exception"); raise RuntimeError("broken cell")"#,
    );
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
    let raised = visible(request, "raised");
    let details = raised.details.as_ref().expect("failed cell details");
    assert_eq!(details["status"], "error");
    assert_eq!(details["stdout"], "before exception\n");
    assert!(raised.is_error);
    assert_eq!(json!(raised), json!(stored_row(&entries, "raised")));
    // A shell's nonzero exit is independent of the enclosing cell's success.
    let silent = visible(request, "silent");
    assert!(!silent.is_error);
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

    // A failed check is already present. Neither searches nor reading their
    // originals may award a pass or clear that failure.
    let before_search = engine
        .verification_driver
        .lock()
        .await
        .current()
        .expect("the failed test recorded a verification state");
    assert!(before_search.counts.failed > 0);
    let rg_available = match std::process::Command::new("rg").arg("--version").output() {
        Ok(output) => {
            assert!(output.status.success(), "rg --version failed");
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("rg unavailable; skipping only repo search cases");
            false
        }
        Err(error) => panic!("cannot check rg availability: {error}"),
    };

    if rg_available {
        cell(
            "search_repo",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print(s.output, end="")"#,
        );
        cell(
            "search_repo_lf",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print(s.output)"#,
        );
        cell(
            "search_repo_repr",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); s.output"#,
        );
        cell(
            "search_repo_json",
            r#"s=await bash("rg --no-config --json needle lookup_json.txt"); print(s.output, end="")"#,
        );
        cell(
            "search_repo_untyped",
            r#"s=await bash("printf '%s\\n' \"$(cat lookup_output.txt)\""); print(s.output, end="")"#,
        );
        cell(
            "search_repo_modified",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print(s.output.replace("needle", "altered", 1), end="")"#,
        );
        cell(
            "search_repo_partial",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print(s.output[:-80], end="")"#,
        );
        cell(
            "search_repo_mixed",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print(s.output, end=""); print("extra context")"#,
        );
        cell(
            "search_repo_multi",
            r#"s=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); unused=await bash("printf note"); print(s.output, end="")"#,
        );
        cell(
            "search_repo_error",
            r#"s=await bash("rg --no-config -nH needle lookup_a.txt missing-file.txt"); print(s.output, end="")"#,
        );
        cell(
            "search_repo_diagnostic",
            r#"s=await bash("rg --no-config -nH needle lookup_c.txt"); print(s.output, end="")"#,
        );
        cell(
            "search_repo_prepare",
            r#"old_search=await bash("rg --no-config -nH --sort path needle lookup_a.txt lookup_b.txt"); print("ready")"#,
        );
        cell("search_repo_stale", r#"print(old_search.output, end="")"#);
    }

    let header = "websearch / SearXNG / live\n\n";
    let snippet = "café 東京 🦀 amber lantern meadow across alpine trail ".repeat(12);
    let mut web_output = header.to_owned();
    let mut web_preview = header.to_owned();
    for index in 0..10 {
        let card = format!(
            "## Page {index:02}\nURL: https://example.org/item/{index:02}\nEngines: duckduckgo, brave\n"
        );
        write!(web_output, "{card}Snippet: {snippet}\n\n").unwrap();
        writeln!(web_preview, "{card}").unwrap();
    }
    let web_code = format!(
        r#"import sys
web_actual = {}
web_preview = {}
web_count = 10
web_record = getattr(sys.modules.get("rlm.repl"), "_record_web_search", None)
if web_record is not None:
    web_record(web_actual, web_preview, web_count)
print(web_actual, end="")"#,
        serde_json::to_string(&web_output).unwrap(),
        serde_json::to_string(&web_preview).unwrap()
    );
    cell("search_web", &web_code);
    cell(
        "search_web_cap",
        &format!(
            r#"capped = web_actual[:-2] + "x" * ({DEFAULT_MAX_OUTPUT_CHARS} - len(web_actual)) + "\n\n"
web_record(capped, web_preview, web_count)
print(capped, end="")"#
        ),
    );
    cell("search_web_untyped", r#"print(web_actual, end="")"#);
    cell(
        "search_web_foreign",
        r#"if web_record is not None:
    web_record(web_actual, web_preview, web_count)
web_copy = (" " + web_actual)[1:]
print(web_copy, end="")"#,
    );
    cell(
        "search_web_partial",
        r#"if web_record is not None:
    web_record(web_actual, web_preview, web_count)
print(web_actual[:-80], end="")"#,
    );
    cell(
        "search_web_mixed",
        r#"if web_record is not None:
    web_record(web_actual, web_preview, web_count)
print(web_actual, end="")
print("extra context")"#,
    );
    cell(
        "search_web_error",
        r#"bad_web = web_actual + "Error: upstream unavailable\n"
if web_record is not None:
    web_record(bad_web, web_preview, web_count)
print(bad_web, end="")"#,
    );
    provider.push_text_turn("The search examples were captured.");
    engine
        .prompt("inspect the search examples", PromptOptions::default())
        .await
        .unwrap();

    assert_eq!(
        engine.verification_driver.lock().await.current(),
        Some(before_search.clone())
    );
    let entries = engine.session.entries().await;
    let calls = provider.calls();
    let request = calls.last().unwrap();
    assert_eq!(stored(&entries, "search_web"), web_output);
    assert_eq!(
        search_preview(
            &entries,
            "search_web",
            &web_output,
            &web_output,
            10,
            /*files*/ None
        ),
        web_preview
    );
    let web_row = visible(request, "search_web");
    let web_reference = result_reference(web_row).to_owned();
    let [ToolResultContent::Text(web_summary)] = web_row.content.as_slice() else {
        panic!("expected compact web search");
    };
    assert!(web_summary.text.contains(web_preview.as_str()));
    assert!(web_summary.text.len() < web_output.len());
    eprintln!(
        "web search text: {} original bytes, {} projected bytes",
        web_output.len(),
        web_summary.text.len()
    );
    assert_eq!(stored(&entries, "search_web_untyped"), web_output);
    assert_eq!(stored(&entries, "search_web_foreign"), web_output);
    assert_eq!(
        stored(&entries, "search_web_partial"),
        web_output
            .chars()
            .take(web_output.chars().count() - 80)
            .collect::<String>()
    );
    assert_eq!(
        stored(&entries, "search_web_mixed"),
        format!("{web_output}extra context\n")
    );
    assert_eq!(
        stored(&entries, "search_web_error"),
        format!("{web_output}Error: upstream unavailable\n")
    );

    let mut controls = vec![
        "search_web_untyped",
        "search_web_foreign",
        "search_web_partial",
        "search_web_mixed",
        "search_web_error",
    ];
    let repo_references = if rg_available {
        assert_eq!(stored(&entries, "search_repo"), repo_output);
        let repo_preview = repo_output.lines().take(3).collect::<Vec<_>>().join("\n");
        assert_eq!(
            search_preview(
                &entries,
                "search_repo",
                &repo_output,
                &repo_output,
                80,
                /*files*/ Some(2)
            ),
            repo_preview
        );
        let repo_row = visible(request, "search_repo");
        let repo_reference = result_reference(repo_row).to_owned();
        let [ToolResultContent::Text(repo_summary)] = repo_row.content.as_slice() else {
            panic!("expected compact repo search");
        };
        assert!(repo_summary.text.contains(repo_preview.as_str()));
        assert!(repo_summary.text.len() < repo_output.len());
        eprintln!(
            "repo search text: {} original bytes, {} projected bytes",
            repo_output.len(),
            repo_summary.text.len()
        );

        let repo_lf = format!("{repo_output}\n");
        assert_eq!(stored(&entries, "search_repo_lf"), repo_lf);
        assert_eq!(
            search_preview(
                &entries,
                "search_repo_lf",
                &repo_output,
                &repo_lf,
                80,
                /*files*/ Some(2)
            ),
            repo_preview
        );
        let lf_reference = result_reference(visible(request, "search_repo_lf")).to_owned();

        let repo_repr = format!("'{}'", repo_output.replace('\n', "\\n"));
        let returned_row = stored_row(&entries, "search_repo_repr");
        assert_eq!(returned_row.content.len(), 1);
        assert_eq!(returned_row.content[0].text(), Some(repo_repr.as_str()));
        assert_eq!(returned_row.details.as_ref().unwrap()["result"], repo_repr);
        assert_eq!(
            search_preview(
                &entries,
                "search_repo_repr",
                &repo_output,
                &repo_repr,
                80,
                /*files*/ Some(2)
            ),
            repo_preview
        );
        let returned_reference = result_reference(visible(request, "search_repo_repr")).to_owned();

        let json_output = stored(&entries, "search_repo_json").to_owned();
        assert!(json_output.len() >= 2_048 && json_output.chars().count() < 12_288);
        assert!(json_output.contains("\"type\":\"summary\""));
        let json_preview = search_preview(
            &entries,
            "search_repo_json",
            &json_output,
            &json_output,
            12,
            /*files*/ Some(1),
        );
        assert!(json_preview.contains("lookup_json.txt:1:needle json 00"));
        assert!(!json_preview.contains("\"type\""));
        let json_row = visible(request, "search_repo_json");
        let json_reference = result_reference(json_row).to_owned();
        let [ToolResultContent::Text(json_summary)] = json_row.content.as_slice() else {
            panic!("expected compact JSON search");
        };
        assert!(json_summary.text.len() < json_output.len());
        eprintln!(
            "JSON search text: {} original bytes, {} projected bytes",
            json_output.len(),
            json_summary.text.len()
        );

        assert_eq!(stored(&entries, "search_repo_untyped"), repo_output);
        assert_eq!(
            stored(&entries, "search_repo_modified"),
            repo_output.replacen("needle", "altered", 1)
        );
        assert_eq!(
            stored(&entries, "search_repo_partial"),
            repo_output
                .chars()
                .take(repo_output.chars().count() - 80)
                .collect::<String>()
        );
        assert_eq!(
            stored(&entries, "search_repo_mixed"),
            format!("{repo_output}extra context\n")
        );
        assert_eq!(stored(&entries, "search_repo_multi"), repo_output);
        assert_eq!(stored(&entries, "search_repo_stale"), repo_output);
        assert!(stored(&entries, "search_repo_error").contains("missing-file.txt"));
        assert_eq!(
            stored_row(&entries, "search_repo_error")
                .details
                .as_ref()
                .unwrap()["shellOutcomes"][0]["exitCode"],
            2
        );
        assert!(stored(&entries, "search_repo_diagnostic").contains("Error: upstream"));
        controls.extend([
            "search_repo_untyped",
            "search_repo_modified",
            "search_repo_partial",
            "search_repo_mixed",
            "search_repo_multi",
            "search_repo_error",
            "search_repo_diagnostic",
            "search_repo_stale",
        ]);
        Some((
            repo_reference,
            lf_reference,
            returned_reference,
            json_reference,
            json_output,
        ))
    } else {
        None
    };

    for id in controls {
        let original = stored(&entries, id);
        let row = visible(request, id);
        assert_eq!(row.content, [ToolResultContent::text(original)], "{id}");
        let details = row.details.as_ref().expect("unprojected details");
        assert_eq!(details["stdout"], original, "{id}");
        assert!(details.get("verifiedResult").is_none(), "{id}");
        assert!(details.get("check").is_none(), "{id}");
    }

    // Run the instruction the model actually sees, including its print channel.
    let cap = visible(request, "search_web_cap");
    let [ToolResultContent::Text(cap_summary)] = cap.content.as_slice() else {
        panic!("expected one result");
    };
    let (_, read) = cap_summary.text.split_once("Full output: ").unwrap();
    cell("search_web_cap_read", read.split_once("]\n").unwrap().0);
    let web_start = web_output.chars().position(|ch| ch == '東').unwrap() - 1;
    cell(
        "search_web_read",
        &format!(r#"print(await rlm.results.read("{web_reference}"), end="")"#),
    );
    cell(
        "search_web_slice",
        &format!(
            r#"print(await rlm.results.read("{web_reference}", start={web_start}, limit=41), end="")"#
        ),
    );
    if let Some((repo_reference, lf_reference, returned_reference, json_reference, _)) =
        &repo_references
    {
        let repo_start = repo_output.chars().position(|ch| ch == '東').unwrap() - 1;
        cell(
            "search_repo_read",
            &format!(r#"print(await rlm.results.read("{repo_reference}"), end="")"#),
        );
        cell(
            "search_repo_slice",
            &format!(
                r#"print(await rlm.results.read("{repo_reference}", start={repo_start}, limit=41), end="")"#
            ),
        );
        cell(
            "search_repo_lf_read",
            &format!(r#"print(await rlm.results.read("{lf_reference}"), end="")"#),
        );
        cell(
            "search_repo_repr_read",
            &format!(r#"print(await rlm.results.read("{returned_reference}"), end="")"#),
        );
        cell(
            "search_repo_json_read",
            &format!(r#"print(await rlm.results.read("{json_reference}"), end="")"#),
        );
    }
    provider.push_text_turn("The originals were read.");
    engine
        .prompt("read the search originals", PromptOptions::default())
        .await
        .unwrap();
    let entries = engine.session.entries().await;
    assert_eq!(stored(&entries, "search_web_read"), web_output);
    let capped = stored(&entries, "search_web_cap");
    assert_eq!(capped.chars().count(), DEFAULT_MAX_OUTPUT_CHARS);
    assert_eq!(stored(&entries, "search_web_cap_read"), capped);
    let web_slice = web_output
        .chars()
        .skip(web_start)
        .take(41)
        .collect::<String>();
    assert!(web_slice.contains("東京"));
    assert_eq!(stored(&entries, "search_web_slice"), web_slice);
    if let Some((_, _, _, _, json_output)) = repo_references {
        let repo_start = repo_output.chars().position(|ch| ch == '東').unwrap() - 1;
        let repo_slice = repo_output
            .chars()
            .skip(repo_start)
            .take(41)
            .collect::<String>();
        assert!(repo_slice.contains("東京"));
        assert_eq!(stored(&entries, "search_repo_read"), repo_output);
        assert_eq!(stored(&entries, "search_repo_slice"), repo_slice);
        assert_eq!(
            stored(&entries, "search_repo_lf_read"),
            format!("{repo_output}\n")
        );
        assert_eq!(
            stored(&entries, "search_repo_repr_read"),
            format!("'{}'", repo_output.replace('\n', "\\n"))
        );
        assert_eq!(stored(&entries, "search_repo_json_read"), json_output);
    }
    assert_eq!(
        engine.verification_driver.lock().await.current(),
        Some(before_search)
    );
}
