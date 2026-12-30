//! Display clocks follow a prompt, not an individual provider request.
use super::*;

#[tokio::test]
async fn work_timing_survives_a_tool_handoff_steer_retry_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.jsonl");
    let mut store = SessionFile::create("/fixture", None, 0);
    store.set_path(path.clone());
    store.rewrite().unwrap();

    let prompt = json!({ "role": "user", "content": "first", "timestamp": 1000 });
    let call = json!({
        "role": "assistant", "stopReason": "toolUse", "timestamp": 2000,
        "content": [{ "type": "toolCall", "id": "a", "name": "bash", "arguments": {} }]
    });
    let result = json!({ "role": "toolResult", "toolCallId": "a", "content": "out" });
    let first = Arc::new(GateProbeEngine {
        frames: vec![
            EngineEvent::UserMessage(prompt.clone()),
            EngineEvent::AssistantMessage(call.clone()),
            EngineEvent::ToolResultMessage(result.clone()),
            EngineEvent::TurnEnd {
                message: call.clone(),
                tool_results: vec![result.clone()],
            },
            EngineEvent::AgentEnd {
                messages: vec![prompt, call, result],
                aborted: false,
            },
            EngineEvent::Done(Ok(())),
        ],
        ..GateProbeEngine::default()
    });
    let runner = burst_runner(first.clone());
    let mut subscription = runner.events.subscribe();
    {
        let mut core = runner.core.lock().unwrap();
        core.store = Some(store);
        core.steering
            .push_back(queued_prompt("steer", TurnPolicy::Queued));
    }
    runner
        .run_turn(
            first,
            Lane::Steering,
            vec![queued_prompt("first", TurnPolicy::Direct)],
        )
        .await;

    let steer = runner.core.lock().unwrap().steering.pop_front().unwrap();
    let failed = json!({ "role": "assistant", "stopReason": "error", "errorMessage": "down" });
    let answer = json!({
        "role": "assistant", "stopReason": "stop", "timestamp": 4000,
        "content": [{ "type": "text", "text": "done" }]
    });
    let next = Arc::new(GateProbeEngine {
        frames: vec![
            EngineEvent::UserMessage(
                json!({ "role": "user", "content": "steer", "timestamp": 3000 }),
            ),
            EngineEvent::AssistantMessage(failed.clone()),
            EngineEvent::AgentEnd {
                messages: vec![failed],
                aborted: false,
            },
            EngineEvent::AutoRetryStart {
                attempt: 1,
                max_attempts: 2,
                delay_ms: 1_000,
                error_message: "down".to_string(),
                reason: pa_core::session_engine::auto_retry::RetryStartReason::Quick,
            },
            EngineEvent::AgentStart,
            EngineEvent::AssistantMessage(answer.clone()),
            EngineEvent::TurnEnd {
                message: answer.clone(),
                tool_results: vec![],
            },
            EngineEvent::AgentEnd {
                messages: vec![answer.clone()],
                aborted: false,
            },
            EngineEvent::Done(Ok(())),
        ],
        ..GateProbeEngine::default()
    });
    runner.run_turn(next, Lane::Steering, vec![steer]).await;

    let timed: Vec<_> = runner_events(&mut subscription)
        .into_iter()
        .filter(|event| event.get("workStartedAt").is_some())
        .collect();
    assert_eq!(
        timed,
        [json!({ "type": "agent_end", "messages": [answer], "workStartedAt": 1000 })]
    );

    let store = SessionFile::open(&path).unwrap();
    let entry = store.entries().last().unwrap();
    assert_eq!(
        entry.fields,
        json!({ "message": answer, "workStartedAt": 1000 })
    );
    let page = store
        .transcript_page(&pa_types::daemon::TranscriptPage::End {
            before: None,
            limit: 1,
        })
        .unwrap();
    assert!(page.more);
    let mut display = answer;
    display["completedAt"] = crate::util::iso_to_unix_ms(&entry.timestamp)
        .unwrap()
        .into();
    display["workStartedAt"] = json!(1000);
    assert_eq!(page.messages, [display]);
}

#[tokio::test]
async fn work_timing_excludes_injected_prompts_and_aborted_run_ends() {
    for (policy, aborted) in [(TurnPolicy::Injected, false), (TurnPolicy::Direct, true)] {
        // The run's own abort marker wins even when the reply looks complete.
        let reply = json!({ "role": "assistant", "content": "text", "stopReason": "stop" });
        let engine = Arc::new(GateProbeEngine {
            frames: vec![
                EngineEvent::UserMessage(json!({ "role": "user", "timestamp": 1000 })),
                EngineEvent::AssistantMessage(reply.clone()),
                EngineEvent::AgentEnd {
                    messages: vec![reply],
                    aborted,
                },
                if aborted {
                    EngineEvent::DoneAborted
                } else {
                    EngineEvent::Done(Ok(()))
                },
            ],
            ..GateProbeEngine::default()
        });
        let runner = burst_runner(engine.clone());
        let mut subscription = runner.events.subscribe();
        runner
            .run_turn(
                engine,
                Lane::Steering,
                vec![queued_prompt("prompt", policy)],
            )
            .await;
        let end = runner_events(&mut subscription)
            .into_iter()
            .find(|event| event["type"] == "agent_end")
            .unwrap();
        assert!(end.get("workStartedAt").is_none(), "{end}");
    }
}
