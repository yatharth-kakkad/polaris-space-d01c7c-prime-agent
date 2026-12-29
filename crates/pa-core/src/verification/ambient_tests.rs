//! Passive evidence is bounded, but unrelated results cannot retire open checks.
use super::*;

fn observe_command(
    driver: &mut VerificationDriver,
    probe: &str,
    passed: bool,
) -> Option<PersistedVerificationState> {
    driver
        .observe_repl_execution(
            "await bash(command)",
            "",
            &json!({"probe": probe, "passed": passed}),
            /*is_error*/ false,
            None,
        )
        .unwrap()
}

#[test]
fn resumed_pre_edit_assertions_resolve_only_the_matching_failure() {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    let failed = driver
        .observe_repl_execution(
            "assert ready()",
            "AssertionError",
            &json!({"probe": "ready", "passed": false}),
            /*is_error*/ true,
            None,
        )
        .unwrap()
        .unwrap();
    let mut resumed =
        VerificationDriver::from_persisted(Some(failed), /*is_coordinator*/ true);
    for probe in ["other", "ready"] {
        let result = resumed
            .observe_repl_execution(
                &format!("assert {probe}()"),
                "",
                &json!({"probe": probe, "passed": true}),
                /*is_error*/ false,
                None,
            )
            .unwrap();
        assert_eq!(result.is_some(), probe == "ready");
    }
    let state = resumed.current().unwrap();
    assert_eq!((state.counts.total, state.counts.passed), (1, 1));
}

#[test]
fn independent_ambient_failures_require_matching_passes() {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    driver.observe_file_writes(&["a.rs".into()], None).unwrap();
    observe_command(&mut driver, "A", /*passed*/ false).unwrap();
    let first = driver.current().unwrap().obligations.remove(0);
    driver.observe_file_writes(&["b.rs".into()], None).unwrap();
    let both = observe_command(&mut driver, "B", /*passed*/ false).unwrap();
    let mut resumed = VerificationDriver::from_persisted(Some(both), /*is_coordinator*/ true);
    assert!(resumed.open_obligation_summary().unwrap().contains("b.rs"));

    observe_command(&mut resumed, "B", /*passed*/ true).unwrap();
    let state = resumed.current().unwrap();
    assert_eq!(state.obligations[0], first);
    assert_eq!((state.counts.failed, state.counts.passed), (1, 1));
    assert!(observe_command(&mut resumed, "B", /*passed*/ true).is_none());
    observe_command(&mut resumed, "A", /*passed*/ true).unwrap();
    assert!(resumed.open_obligation_summary().is_none());
}

#[test]
fn stale_ambient_check_survives_an_unrelated_pass() {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    let files = ["solver.rs".into()];
    driver.observe_file_writes(&files, None).unwrap();
    observe_command(&mut driver, "A", /*passed*/ true).unwrap();
    driver.observe_file_writes(&files, None).unwrap();
    let stale = driver.current().unwrap().obligations.remove(0);
    observe_command(&mut driver, "B", /*passed*/ false).unwrap();
    observe_command(&mut driver, "B", /*passed*/ true).unwrap();
    assert_eq!(driver.current().unwrap().obligations[0], stale);
    assert!(driver.take_stop_gate().is_some());
}

#[test]
fn waived_ambient_slot_does_not_hide_new_failures() {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    driver
        .observe_file_writes(&["solver.rs".into()], None)
        .unwrap();
    observe_command(&mut driver, "A", /*passed*/ false).unwrap();
    driver
        .waive(
            &json!({"id": AMBIENT_LAST_CHECK_ID, "reason": "not applicable"}),
            None,
        )
        .unwrap();
    let waived = driver.current().unwrap().obligations.remove(0);
    driver
        .observe_repl_execution(
            "await rlm.verify.status()\nawait bash(command)",
            "",
            &json!({"probe": "B", "passed": false}),
            /*is_error*/ false,
            None,
        )
        .unwrap()
        .expect("a status read must not suppress a shell failure");
    for (code, check) in [
        ("mock.patch('x')", json!({"probe": "B", "passed": true})),
        (
            "await run()",
            json!({"probe": "B", "passed": true, "explicit": true}),
        ),
    ] {
        assert!(driver
            .observe_repl_execution(code, "", &check, /*is_error*/ false, None)
            .unwrap()
            .is_none());
    }
    assert!(driver.take_stop_gate().is_some());
    observe_command(&mut driver, "B", /*passed*/ true).unwrap();
    assert_eq!(driver.current().unwrap().obligations[0], waived);
    assert!(driver.open_obligation_summary().is_none());
}

fn full_ledger_with_one_pass() -> VerificationDriver {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    for n in 1..VERIFICATION_MAX_OBLIGATIONS {
        driver
            .declare(&json!({"id": n.to_string(), "statement":"check"}), None)
            .unwrap();
    }
    driver
        .observe_repl_execution(
            "await bash(command)",
            "",
            &json!({"probe":"A", "passed":true, "runner":true}),
            /*is_error*/ false,
            None,
        )
        .unwrap()
        .unwrap();
    driver
}

#[test]
fn a_named_contract_can_reuse_a_completed_unwatched_pass_at_capacity() {
    let mut driver = full_ledger_with_one_pass();
    let mut locked = driver.current().unwrap().obligations;
    locked.pop().unwrap();
    let new = json!({"id":"build", "statement":"build succeeds"});
    driver.declare(&new, None).unwrap();
    let mut state = driver.current().unwrap();
    assert_eq!(state.obligations.pop().unwrap().id, "build");
    assert_eq!(state.obligations, locked);
}

#[test]
fn a_new_failure_can_reuse_a_completed_unwatched_pass_at_capacity() {
    let mut driver = full_ledger_with_one_pass();
    observe_command(&mut driver, "B", /*passed*/ false).unwrap();
    assert!(observe_command(&mut driver, "B", /*passed*/ false).is_none());
    let state = driver.current().unwrap();
    assert_eq!(state.counts.failed, 1);
    assert!(!ambient_overflow(&state));
    assert!(driver
        .declare(&json!({"id":"build", "statement":"build succeeds"}), None)
        .is_err());
}

#[test]
fn a_full_ledger_preserves_watched_passes_until_refresh() {
    for passed in ["B", "A"] {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        for n in 2..VERIFICATION_MAX_OBLIGATIONS {
            driver
                .declare(&json!({"id": n.to_string(), "statement":"check"}), None)
                .unwrap();
        }
        driver.observe_file_writes(&["f.py".into()], None).unwrap();
        for probe in ["A", "B"] {
            observe_command(&mut driver, probe, /*passed*/ false).unwrap();
        }
        observe_command(&mut driver, passed, /*passed*/ true).unwrap();
        // An external write may not be discovered until the next watch refresh.
        let full = driver.current().unwrap();
        observe_command(&mut driver, "C", /*passed*/ false).unwrap();
        let overflow = driver.current().unwrap();
        assert_eq!(overflow.obligations, full.obligations);
        assert!(ambient_overflow(&overflow));
    }
}

#[test]
fn ambient_capacity_preserves_open_obligations() {
    let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
    let files = ["solver.rs".into()];
    driver.observe_file_writes(&files, None).unwrap();
    for n in 0..VERIFICATION_MAX_OBLIGATIONS {
        observe_command(&mut driver, &n.to_string(), /*passed*/ true).unwrap();
    }
    assert_eq!(driver.current().unwrap().counts.total, 1);
    for n in 0..VERIFICATION_MAX_OBLIGATIONS {
        observe_command(&mut driver, &n.to_string(), /*passed*/ false).unwrap();
    }
    let full = driver.current().unwrap();
    let overflow = observe_command(&mut driver, "extra", /*passed*/ false).unwrap();
    let mut resumed =
        VerificationDriver::from_persisted(Some(overflow), /*is_coordinator*/ true);
    assert_eq!(resumed.current().unwrap().obligations, full.obligations);
    assert!(observe_command(&mut resumed, "extra", /*passed*/ false).is_none());
    resumed.observe_file_writes(&files, None).unwrap();
    for n in 0..VERIFICATION_MAX_OBLIGATIONS {
        observe_command(&mut resumed, &n.to_string(), /*passed*/ true).unwrap();
    }
    let state = resumed.current().unwrap();
    assert_eq!(state.counts.passed, VERIFICATION_MAX_OBLIGATIONS);
    assert!(open_obligation_summary_for(Some(&state)).is_some());
    assert!(resumed.take_stop_gate().is_some());
}
