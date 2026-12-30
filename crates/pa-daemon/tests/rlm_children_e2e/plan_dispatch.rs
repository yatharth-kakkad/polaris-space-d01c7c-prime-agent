use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::{child_session_file, spawn_daemon, spawn_kickoff_count, Client};

#[test]
fn plan_write_dispatches_assignments_once_without_replaying_them() {
    // Use a ready interpreter; this test must not bootstrap or mutate a venv.
    let python = if let Some(path) = std::env::var_os("PA_E2E_KERNEL_PYTHON") {
        let path = PathBuf::from(path);
        assert!(
            path.exists(),
            "PA_E2E_KERNEL_PYTHON {} not found",
            path.display()
        );
        path
    } else {
        let home =
            std::env::var_os("HOME").map_or_else(|| PathBuf::from("/home/ubuntu"), PathBuf::from);
        let path = home.join(".prime/agent/kernel-venv/bin/python");
        if !path.exists() {
            eprintln!(
                "kernel python {} not found; skipping plan dispatch e2e",
                path.display()
            );
            return;
        }
        path
    };

    let dir = tempfile::tempdir().expect("temp dir");
    let socket = dir.path().join("daemon.sock");
    let agent_dir = dir.path().join("agent");
    let sessions = agent_dir.join("sessions");
    let project = dir.path().join("project");
    let scratch = dir.path().join("scratch");
    let receipt = dir.path().join("receipt.json");
    std::fs::create_dir_all(&sessions).expect("sessions dir");
    std::fs::create_dir_all(&project).expect("project dir");
    std::fs::create_dir_all(&scratch).expect("scratch dir");
    std::fs::write(project.join("fixture.txt"), "fixture\n").expect("project fixture");

    let child_script = dir.path().join("child.json");
    std::fs::write(
        &child_script,
        json!({ "engine": "faux", "responses": ["scope complete"] }).to_string(),
    )
    .expect("write child script");
    let cell = r#"
import json
import os
from pathlib import Path
from rlm import RLMSpawnHandle

reader_prompt = "Inspect the fixture and report the reader result."
writer_prompt = "Build the fixture and report the writer result."
result = await rlm.plan.write(
    ["Inspect", "Build", "Verify"],
    workers=[
        {"name": "reader", "prompt": reader_prompt},
        {"name": "writer", "prompt": writer_prompt, "isolate": True},
    ],
)
handles = result["workers"]
assert type(handles) is list and len(handles) == 2, handles
assert all(isinstance(handle, RLMSpawnHandle) for handle in handles), handles
by_name = {handle.name: handle for handle in handles}
assert set(by_name) == {"reader", "writer"}, handles
assert len({handle.rlm_child_id for handle in handles}) == 2, handles
assert by_name["reader"].sandbox_id is None and by_name["reader"].sandbox_dir is None
assert by_name["writer"].sandbox_id and by_name["writer"].sandbox_dir
assert (Path(by_name["writer"].sandbox_dir) / "fixture.txt").read_text() == "fixture\n"

before = await rlm.plan.show()
changed = await rlm.plan.done(1, start_next=True)
after = await rlm.plan.show()
assert [step["content"] for step in before["items"]] == ["Inspect", "Build", "Verify"]
assert changed["items"][0]["status"] == after["items"][0]["status"] == "completed"
snapshots = [{key: value for key, value in result.items() if key != "workers"}, before, changed, after]
assert all(prompt not in json.dumps(snapshot, default=repr) for snapshot in snapshots
           for prompt in (reader_prompt, writer_prompt)), snapshots
roster = await rlm.list_subagents()
assert {row.rlm_child_id for row in roster} == {handle.rlm_child_id for handle in handles}, roster
assert len(roster) == 2, roster
Path(os.environ["PLAN_TEST_RECEIPT"]).write_text(json.dumps([
    {"name": handle.name, "id": handle.rlm_child_id, "session_dir": str(handle.session_dir),
     "sandbox_dir": handle.sandbox_dir}
    for handle in handles
]))
"#;
    let script = dir.path().join("parent.json");
    std::fs::write(
        &script,
        json!({
            "engine": "faux",
            "responses": [
                { "content": [
                    { "type": "toolCall", "name": "python_repl", "arguments": { "code": cell } }
                ] },
                "assignments admitted",
                "notice observed",
                "notice observed",
                "notice observed"
            ]
        })
        .to_string(),
    )
    .expect("write parent script");

    let _daemon = spawn_daemon(&socket, &agent_dir);
    let (mut client, _) = Client::connect(&socket);
    let mut request = |command: &Value| {
        let id = command["type"].as_str().expect("command type");
        client.send_command(id, command);
        let mut response = client.read_response_slow(id);
        assert_eq!(response["success"], true, "{id} failed: {response}");
        response["data"].take()
    };
    let parent = request(&json!({
        "type": "create", "name": "parent",
        "launchEnv": {
            "PI_OFFLINE": "1", "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PRIME_AGENT_CODING_AGENT_DIR": agent_dir, "PRIME_AGENT_KERNEL_PYTHON": python,
            "TMPDIR": scratch, "PLAN_TEST_RECEIPT": receipt
        },
        "config": {
            "cwd": project, "sessionDir": sessions, "script": script, "childScript": child_script
        }
    }));
    let id = parent["activeSessionId"].as_str().expect("parent id");
    let session_file = parent["sessionFile"].as_str().expect("parent session file");
    request(&json!({ "type": "prompt", "activeSessionId": id, "message": "Dispatch the plan" }));
    // This barrier observes settlement without a collect call that could drive dispatch.
    let idle = request(&json!({
        "type": "wait_for_idle", "activeSessionId": id, "waitForRlmQuiescence": true
    }));
    assert_ne!(idle["timedOut"], true, "parent did not reach quiescence");
    let messages = request(&json!({ "type": "get_messages", "activeSessionId": id }));
    let receipt_text = std::fs::read_to_string(&receipt)
        .unwrap_or_else(|error| panic!("plan cell did not finish: {error}; messages: {messages}"));
    let handles: Vec<Value> = serde_json::from_str(&receipt_text).expect("handle receipt");
    let children = request(&json!({ "type": "get_rlm_children", "activeSessionId": id }));
    let children = children["children"].as_array().expect("children roster");
    assert_eq!(
        children.len(),
        2,
        "show/done must not dispatch again: {children:?}"
    );

    for (name, prompt) in [
        (
            "reader",
            "Inspect the fixture and report the reader result.",
        ),
        ("writer", "Build the fixture and report the writer result."),
    ] {
        let handle = handles
            .iter()
            .find(|handle| handle["name"] == name)
            .expect("named handle");
        let child_id = handle["id"].as_str().expect("child id");
        let child = children
            .iter()
            .find(|child| child["id"] == child_id)
            .expect("admitted child");
        assert_eq!(child["status"], "done", "child did not run: {child}");
        let child_dir = handle["session_dir"].as_str().expect("child session dir");
        let child_file = child_session_file(child_dir);
        assert_eq!(spawn_kickoff_count(&child_file, child_id), 1);
        let rows: Vec<Value> = std::fs::read_to_string(&child_file)
            .expect("child session")
            .lines()
            .map(|line| serde_json::from_str(line).expect("child session row"))
            .collect();
        let kickoffs: Vec<_> = rows
            .iter()
            .filter(|row| {
                row["type"] == "custom_message"
                    && row["customType"] == "agent_message"
                    && row["details"]["fromRelationship"] == "parent"
            })
            .collect();
        assert_eq!(
            kickoffs.len(),
            1,
            "each scope is delivered exactly once: {rows:?}"
        );
        assert_eq!(kickoffs[0]["details"]["message"], prompt);
        assert_eq!(
            kickoffs[0]["content"],
            format!("[task from parent]\n\n{prompt}")
        );

        let child_cwd = Path::new(rows[0]["cwd"].as_str().expect("child cwd"))
            .canonicalize()
            .expect("canonical child cwd");
        let expected_cwd = if name == "writer" {
            let sandbox = PathBuf::from(handle["sandbox_dir"].as_str().expect("sandbox dir"))
                .canonicalize()
                .expect("canonical sandbox");
            assert!(sandbox.starts_with(scratch.canonicalize().expect("canonical scratch")));
            sandbox
        } else {
            project.canonicalize().expect("canonical project")
        };
        assert_eq!(child_cwd, expected_cwd, "{name} ran in the wrong workspace");
    }

    let plan_rows: Vec<Value> = std::fs::read_to_string(session_file)
        .expect("parent session")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("parent session row"))
        .filter(|row| row["type"] == "custom" && row["customType"] == "session_plan_state")
        .collect();
    assert!(
        plan_rows.len() >= 2,
        "write and done must persist plan snapshots: {plan_rows:?}"
    );
    for row in &plan_rows {
        let plan = &row["data"]["plan"];
        assert!(plan["items"].is_array(), "missing persisted plan: {row}");
        let persisted = row["data"].to_string();
        assert!(!persisted.contains("Inspect the fixture and report the reader result."));
        assert!(!persisted.contains("Build the fixture and report the writer result."));
    }
    request(&json!({ "type": "kill", "activeSessionId": id }));
}
