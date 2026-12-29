//! Compact-session tests.
use super::*;
use pa_types::ai::{AssistantMessage, UserContent};

fn session_with_turns(cwd: &std::path::Path, turns: usize) -> SessionManager {
    let mut session = SessionManager::in_memory(cwd);
    for i in 0..turns {
        session
            .append_message(AgentMessage::User(pa_types::ai::UserMessage {
                content: UserContent::Text(format!("turn {i} message with some words")),
                timestamp: 0,
                rest: serde_json::Map::default(),
            }))
            .unwrap();
        session
            .append_message(AgentMessage::Assistant(AssistantMessage {
                content: vec![pa_types::ai::AssistantContentBlock::Text(
                    pa_types::ai::TextContent {
                        text: format!("reply {i}"),
                        text_signature: None,
                        rest: serde_json::Map::default(),
                    },
                )],
                api: "openai-completions".to_string(),
                provider: "test".to_string(),
                model: "m".to_string(),
                response_model: None,
                response_id: None,
                diagnostics: None,
                usage: pa_types::ai::Usage {
                    input: 100,
                    output: 20,
                    cache_read: 0,
                    cache_write: 0,
                    total_tokens: 120,
                    cost: pa_types::ai::UsageCost::default(),
                },
                stop_reason: pa_types::ai::StopReason::Stop,
                stop_reason_raw: None,
                error_message: None,
                timestamp: 0,
                rest: serde_json::Map::default(),
            }))
            .unwrap();
    }
    session
}

/// The faux provider with one scripted summarizer response. The faux
/// seam is process-global, so every registration unregisters on drop.
fn faux_registration() -> pa_ai::faux::FauxProviderRegistration {
    let registration =
        pa_ai::faux::register_faux_provider(pa_ai::faux::RegisterFauxProviderOptions {
            models: Some(vec![pa_ai::faux::FauxModelDefinition {
                id: "compact-m".to_string(),
                name: Some("Compact Model".to_string()),
                reasoning: Some(false),
                input: Some(vec![pa_types::ai::ModelInput::Text]),
                cost: None,
                context_window: Some(1_000),
                max_tokens: Some(256),
            }]),
            ..Default::default()
        });
    registration.set_responses(vec![pa_ai::faux::FauxResponseStep::Message(
        pa_ai::faux::faux_assistant_text_message(
            "## Goal\nsummarized goal",
            pa_ai::faux::FauxAssistantMessageOptions::default(),
        ),
    )]);
    registration
}

mod auxiliary_model;
mod cut_math;
mod execute_compaction;
mod prepare_compaction;
mod second_compaction;
mod skip_guards;
mod split_turn;

async fn execute_compaction(
    session: &mut SessionManager,
    options: CompactOptions<'_>,
) -> anyhow::Result<CompactOutcome> {
    let started_at = std::time::Instant::now();
    let mut attempt = match prepare_attempt(session, &options) {
        Ok(attempt) => attempt,
        Err(skip) => return Ok(CompactOutcome::Skipped(skip)),
    };
    let prepared = summarize_attempt(&attempt, &options, &SummaryBill::default()).await?;
    assert!(
        commit_attempt(session, &mut attempt, &prepared, options.abort)?,
        "no concurrent writer in a unit test"
    );
    Ok(CompactOutcome::Ran(Box::new(CompactRun {
        result: prepared.result,
        entry: prepared.entry,
        duration_ms: started_at.elapsed().as_millis() as u64,
        ipython_state: None,
    })))
}

#[test]
fn active_plan_compaction_line_is_zero_overhead_when_absent_or_terminal_and_lists_in_progress() {
    let mut summary = "Prior summary text".to_string();
    assert!(append_active_plan_line(&mut summary, None).is_none());
    assert_eq!(summary, "Prior summary text");

    let mut driver = crate::plan::PlanDriver::new(true);
    let active_plan = driver
        .apply(
            &serde_json::json!({
                "op": "write",
                "items": [
                    { "content": "Inspect logs", "status": "completed" },
                    { "content": "Patch status", "status": "in_progress" },
                    { "title": "Ship", "content": "Cut release", "status": "in_progress" }
                ]
            }),
            pa_types::plan::PlanUpdatedBy::Agent,
            None,
        )
        .unwrap()
        .plan
        .unwrap();

    let suffix = append_active_plan_line(&mut summary, Some(&active_plan))
        .expect("appended suffix when unfinished plan is active");
    assert!(suffix.contains("Active session plan: 1/3 completed"));
    assert!(suffix.contains("2: \"Patch status\""));
    assert!(suffix.contains("3: \"Ship\""));
    assert!(suffix.contains("reconcile every step"));

    // Terminal plan (all completed/skipped) appends nothing (0 bytes).
    let terminal_plan = driver
        .apply(
            &serde_json::json!({
                "op": "write",
                "items": [
                    { "content": "Inspect logs", "status": "completed" },
                    { "content": "Patch status", "status": "completed" },
                    { "content": "Cut release", "status": "skipped" }
                ]
            }),
            pa_types::plan::PlanUpdatedBy::Agent,
            None,
        )
        .unwrap()
        .plan
        .unwrap();
    let mut summary2 = "Done summary".to_string();
    assert!(append_active_plan_line(&mut summary2, Some(&terminal_plan)).is_none());
    assert_eq!(summary2, "Done summary");
}

#[test]
fn active_verification_compaction_line_is_zero_overhead_when_absent_or_resolved() {
    let mut summary = "Prior summary".to_string();
    assert!(append_active_verification_line(&mut summary, None).is_none());
    assert_eq!(summary, "Prior summary");

    let mut driver = crate::verification::VerificationDriver::new(true);
    driver
        .declare(
            &serde_json::json!({
                "id": "repro_1",
                "statement": "distance equals sqrt(5)"
            }),
            None,
        )
        .unwrap();
    driver
        .record(
            &serde_json::json!({
                "id": "repro_1",
                "passed": false,
                "observation": "returned 1"
            }),
            None,
        )
        .unwrap();
    let state = driver.current().unwrap();
    let suffix = append_active_verification_line(&mut summary, Some(&state))
        .expect("appended suffix when failed obligation exists");
    assert!(suffix.contains("1 failed [repro_1]"));
    assert!(suffix.contains("rlm.verify.status()"));

    // Exercise the compactor on a resolved snapshot, not a manual pass claim.
    let mut resolved = state;
    resolved.obligations[0].status = pa_types::verification::ObligationStatus::Passed;
    resolved.counts =
        pa_types::verification::VerificationCounts::from_obligations(&resolved.obligations);
    let mut summary2 = "Clean summary".to_string();
    assert!(append_active_verification_line(&mut summary2, Some(&resolved)).is_none());
    assert_eq!(summary2, "Clean summary");
}
