//! Named verifier controls over the real session host and Python kernel. No model turns.
#![cfg(unix)]

use std::env;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use pa_agent::scripted::ScriptedProvider;
use pa_agent::types::Model;
use pa_core::kernel::shared::{ExecuteOptions, ExecuteStatus};
use pa_core::session_engine::engine::{create_session, SessionEngineConfig};
use pa_types::verification::ObligationStatus::{self, Failed, Passed, Pending, Stale};

#[derive(Default)]
struct TestEnv(Vec<(&'static str, Option<OsString>)>);

impl TestEnv {
    fn set(&mut self, name: &'static str, value: impl AsRef<OsStr>) {
        self.0.push((name, env::var_os(name)));
        env::set_var(name, value);
    }
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        for (name, value) in self.0.drain(..) {
            if let Some(value) = value {
                env::set_var(name, value);
            } else {
                env::remove_var(name);
            }
        }
    }
}

async fn run_contract(code: &str) -> Option<Vec<ObligationStatus>> {
    // Serialize this test binary's process-wide kernel overrides, including HOME lookup.
    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _guard = ENV_LOCK.lock().await;
    let python = env::var_os("PA_CORE_KERNEL_PYTHON")
        .map(PathBuf::from)
        .or_else(|| {
            let python =
                PathBuf::from(env::var_os("HOME")?).join(".prime/agent/kernel-venv/bin/python");
            python.is_file().then_some(python)
        });
    let Some(python) = python else {
        eprintln!("No kernel venv; set PA_CORE_KERNEL_PYTHON to run the verifier controls");
        return None;
    };
    assert!(python.is_file(), "missing kernel: {}", python.display());
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let cwd = temp.path().join("work");
    std::fs::create_dir(&agent_dir).unwrap();
    std::fs::create_dir(&cwd).unwrap();
    let mut vars = TestEnv::default();
    vars.set("HOME", temp.path());
    vars.set("PRIME_AGENT_CODING_AGENT_DIR", &agent_dir);
    vars.set("PRIME_AGENT_KERNEL_PYTHON", python);
    vars.set(
        "PI_PACKAGE_DIR",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    );
    vars.set("PRIME_API_KEY", "");

    let model = Model::unknown();
    let provider = Arc::new(ScriptedProvider::new(model.clone()));
    let engine = Box::pin(create_session(SessionEngineConfig {
        cwd,
        agent_dir,
        model: Some(model),
        stream_fn: Some(provider.stream_fn()),
        daemonless: true,
        ..SessionEngineConfig::default()
    }))
    .await
    .unwrap();
    // Inspect each host mutation. A later status() refresh could hide a transient pass.
    let history = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&history);
    engine.set_verification_mutation_hook(Arc::new(move |update| {
        if let Some(item) = update
            .state
            .and_then(|state| state.obligations.into_iter().find(|item| item.id == "gate"))
        {
            log.lock().unwrap().push(item.status);
        }
    }));
    let provisioner = engine.kernel_provisioner_weak().upgrade().unwrap();
    let kernel = provisioner
        .ensure(/*on_progress*/ None, /*signal*/ None)
        .await
        .unwrap();
    let result = kernel
        .execute(code, ExecuteOptions::default())
        .await
        .unwrap();
    engine.dispose_kernel().await;
    assert_eq!(result.status, ExecuteStatus::Ok, "{result:?}");
    let states = std::mem::take(&mut *history.lock().unwrap());
    Some(states)
}

#[tokio::test]
async fn a_locked_unittest_must_pass_again_after_a_watched_edit() {
    let code = r#"
from pathlib import Path
from rlm import file_guard
Path("test_gate.py").write_text('''
from pathlib import Path
from unittest import TestCase

class Gate(TestCase):
    def test_value(self):
        value = Path("value.txt").read_text()
        with Path("runs").open("a") as runs:
            runs.write(value + "|")
        print("1 passed")
        self.assertEqual(value.strip(), "yes")
''')
value = Path("value.txt")
value.write_text("no")
watch = ["test_gate.py", "value.txt"]
locked = await rlm.verify.expect("gate", "value is yes", watch=watch,
                                 check="python3 -m unittest test_gate.Gate.test_value")
contract = locked["obligations"][0]
assert contract["watchFiles"] == watch, locked
await rlm.verify.run("gate")
value.write_text("yes")
await rlm.verify.run("gate")
value.write_text(" yes ")
file_guard.flush_activity()
print("1 passed")
stale = await rlm.verify.status()
assert stale["obligations"][0]["status"] == "stale", stale
fresh = await rlm.verify.run("gate")
assert fresh["obligations"][0]["probeHash"] == contract["probeHash"], fresh
assert Path("runs").read_text() == "no|yes| yes |"
"#;
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        states.retain(|s| *s != Pending);
        states.dedup();
        assert_eq!(states, [Failed, Passed, Stale, Passed]);
    }
}

#[tokio::test]
async fn clearing_verification_rechecks_watches_changed_outside_python() {
    let code = r#"
from pathlib import Path
Path("subject").write_text("good")
await rlm.verify.expect("gate", "the subject is good", watch=["subject"],
                        check='test "$(cat subject)" = good', run_now=True)
changed = await bash("printf bad > subject")
assert changed.exit_code == 0
try:
    await rlm.verify.clear()
except RuntimeError:
    pass
else:
    raise AssertionError("cleared an outdated pass without a waiver")
"#;
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        states.dedup();
        assert_eq!(states, [Pending, Passed, Stale]);
    }
}

#[tokio::test]
async fn a_manual_pass_cannot_satisfy_an_unbound_obligation() {
    let code = r#"
await rlm.verify.expect("gate", "the suite passed")
try:
    await rlm.verify.record("gate", passed=True, observation="1 passed")
except (ValueError, RuntimeError):
    pass
else:
    raise AssertionError("accepted a pass without execution")
"#;
    if let Some(states) = Box::pin(run_contract(code)).await {
        assert_eq!(states, [Pending]);
    }
}

#[tokio::test]
async fn an_in_flight_callable_cannot_pass_an_expanded_watch_set() {
    let code = r#"
import asyncio
from pathlib import Path
Path("actual").write_text("yes")
Path("expected").write_text("yes")
started, release = asyncio.Event(), asyncio.Event()
async def check():
    matches = Path("actual").read_text() == Path("expected").read_text()
    started.set()
    await release.wait()
    return matches

await rlm.verify.expect("gate", "values match", check=check, watch=["actual"])
probe = asyncio.create_task(rlm.verify.run("gate"))
ready = asyncio.create_task(started.wait())
await asyncio.wait((probe, ready), return_when=asyncio.FIRST_COMPLETED)
assert not probe.done(), probe.result()
try:
    changed = await rlm.verify.expect("gate", "values match", watch=["expected"])
    assert changed["obligations"][0]["watchFiles"] == ["actual", "expected"], changed
finally:
    release.set()
try:
    result = await probe
except (ValueError, RuntimeError):
    pass  # Rejecting the superseded receipt is also valid.
else:
    assert result["obligations"][0]["status"] != "passed", result

rerun = await rlm.verify.run("gate")
assert rerun["obligations"][0]["status"] == "passed", rerun
"#;
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        assert_eq!(states.pop(), Some(Passed));
        assert!(!states.contains(&Passed), "{states:?}");
    }
}

#[tokio::test]
async fn changing_workspace_or_losing_a_watched_file_cannot_supply_a_pass() {
    let code = r#"
from pathlib import Path
import os
Path("work2").mkdir()
Path("test.py").write_text("raise SystemExit(9)")
Path("work2/test.py").write_text("raise SystemExit(0)")
await rlm.verify.expect("gate", "the registered script succeeds", check="python3 test.py", watch=["test.py"])
os.chdir("work2")
try:
    await rlm.verify.run("gate")
except (ValueError, RuntimeError):
    pass
else:
    raise AssertionError("ran a different copy of test.py")
os.chdir("..")
failed = await rlm.verify.run("gate")
assert failed["obligations"][0]["status"] == "failed", failed
Path("test.py").write_text("raise SystemExit(0)")
await rlm.verify.run("gate")
# A subprocess is not covered by Python's open audit hook.
removed = await bash("python3 -c 'import os; os.unlink(\"test.py\")'")
assert removed.exit_code == 0
state = await rlm.verify.status()
assert state["obligations"][0]["status"] == "stale", state
"#;
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        states.dedup();
        assert_eq!(states, [Pending, Failed, Passed, Stale]);
    }
}

#[tokio::test]
async fn background_process_or_unfinished_callable_cannot_pass_a_check() {
    let code = r#"
import asyncio
import os
from pathlib import Path
os.mkfifo("release")
pipe = os.open("release", os.O_RDWR)
try:
    await rlm.verify.expect("gate", "a completed test process", check="(read -r line < release; exit 9) &")
    result = await rlm.verify.run("gate")
finally:
    os.write(pipe, b"release\n")
    os.close(pipe)
assert result["obligations"][0]["status"] == "failed", result
gate = asyncio.Event()
async def delayed():
    await gate.wait()
    await bash("exit 9")
async def probe():
    global child
    child = asyncio.create_task(delayed())
await rlm.verify.expect("join", "the delayed child has settled", check=probe)
try:
    result = await rlm.verify.run("join")
    assert result["obligations"][1]["status"] == "failed", result
finally:
    gate.set()
    await child
"#;
    if let Some(states) = Box::pin(run_contract(code)).await {
        assert_eq!(states.last(), Some(&Failed));
        assert!(!states.contains(&Passed));
    }
}

#[tokio::test]
async fn reporting_a_zero_exit_without_the_observed_process_is_not_evidence() {
    let code = r#"
import os
from rlm import host_request
state = await rlm.verify.expect("gate", "should fail", check="exit 9")
lock = state["obligations"][0]["probeHash"]
run = await host_request("verify_begin", {"id": "gate", "probeHash": lock, "cwd": os.getcwd()})
claims = {"id": "gate", "runId": run["runId"], "probeHash": lock, "exitCode": 0,
          "activityId": "a" * 32, "hadTraceback": False, "shellFailed": False, "passed": True}
result = await host_request("verify_complete", claims)
assert result["obligations"][0]["status"] == "failed", result
try:
    await host_request("verify_complete", claims)
except RuntimeError:
    pass
else:
    raise AssertionError("accepted a replay")
"#;
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        states.dedup();
        assert_eq!(states, [Pending, Failed]);
    }
}

#[tokio::test]
async fn redundant_watch_components_match_rewrites_only_in_the_locked_workspace() {
    let code = r"
from pathlib import Path
item = Path('sub/item')
item.parent.mkdir()
item.write_text('original')
def rewrite():
    item.write_text('temporary')
    item.write_text('original')
    return True

await rlm.verify.expect('gate', 'item is stable', watch=['sub//./item'], check=rewrite)
await rlm.verify.run('gate')
item = Path('other/sub/item')
item.parent.mkdir(parents=True)
await rlm.verify.run('gate')
";
    if let Some(mut states) = Box::pin(run_contract(code)).await {
        states.dedup();
        assert_eq!(states, [Pending, Failed, Passed]);
    }
}

#[tokio::test]
async fn an_observed_rewrite_during_a_probe_stays_invalid_even_if_bytes_match_again() {
    let code = r"
from pathlib import Path
value = Path('subject')
value.write_text('bad')
def rewrite():
    value.write_text('good')
    assert value.read_text() == 'good'
    value.write_text('bad')
await rlm.verify.expect('gate', 'the subject is good', watch=['subject'], check=rewrite)
result = await rlm.verify.run('gate')
assert result['obligations'][0]['status'] == 'failed', result
";
    if let Some(states) = Box::pin(run_contract(code)).await {
        assert_eq!(states.last(), Some(&Failed));
        assert!(!states.contains(&Passed));
    }
}
