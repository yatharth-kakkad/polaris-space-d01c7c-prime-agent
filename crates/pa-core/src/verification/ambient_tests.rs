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
