//! Tool-call batch execution: sequential and parallel dispatch, per-tool
//! preparation outcomes, batch termination, and tool-result message
//! emission.

use std::sync::Arc;

use crate::abort::AbortSignal;
use crate::types::{
    AgentContext, AgentEvent, AgentTool, AgentToolResult, AssistantMessage, ToolCall,
    ToolExecutionMode, ToolResultMessage,
};

use super::tool_call::{
    create_tool_result_message, emit_tool_execution_end, emit_tool_result_message,
    execute_prepared_tool_call, finalize_tool_call_outcome, lightweight_hook_context,
    prepare_tool_call, ExecutedToolCallOutcome,
};
use super::{AgentEventSink, AgentLoopConfig};

pub(crate) struct ExecutedToolCallBatch {
    pub(crate) messages: Vec<ToolResultMessage>,
    pub(crate) terminate: bool,
}

pub(crate) struct FinalizedToolCallOutcome {
    pub(crate) tool_call: ToolCall,
    pub(crate) result: AgentToolResult,
    pub(crate) is_error: bool,
}

/// Tool lookup by name; exact matches win over alias-based dispatch.
pub(crate) fn find_tool<'a>(
    tools: &'a [Arc<dyn AgentTool>],
    name: &str,
) -> Option<&'a Arc<dyn AgentTool>> {
    if let Some(tool) = tools.iter().find(|t| t.name() == name) {
        return Some(tool);
    }
    tools.iter().find(|t| t.accepts_alias(name))
}

pub(crate) async fn execute_tool_calls(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    let tool_calls = assistant_message
        .tool_calls()
        .into_iter()
        .cloned()
        .collect::<Vec<ToolCall>>();
    let has_sequential_tool_call = tool_calls.iter().any(|tc| {
        find_tool(&current_context.tools, &tc.name).and_then(|tool| tool.execution_mode())
            == Some(ToolExecutionMode::Sequential)
    });
    if config.tool_execution == ToolExecutionMode::Sequential || has_sequential_tool_call {
        execute_tool_calls_sequential(
            current_context,
            assistant_message,
            &tool_calls,
            config,
            signal,
            emit,
        )
        .await
    } else {
        execute_tool_calls_parallel(
            current_context,
            assistant_message,
            &tool_calls,
            config,
            signal,
            emit,
        )
        .await
    }
}

async fn execute_tool_calls_sequential(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    let mut finalized_calls: Vec<FinalizedToolCallOutcome> = Vec::new();
    let mut messages: Vec<ToolResultMessage> = Vec::new();
    let hook_context = (config.before_tool_call.is_some() || config.after_tool_call.is_some())
        .then(|| lightweight_hook_context(current_context));

    for tool_call in tool_calls {
        if signal.is_some_and(AbortSignal::is_aborted) {
            break;
        }

        emit(AgentEvent::ToolExecutionStart {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.name.clone(),
            args: tool_call.arguments.clone(),
        })
        .await?;

        let preparation = prepare_tool_call(
            current_context,
            hook_context.as_ref(),
            assistant_message,
            tool_call,
            config,
            signal,
        )
        .await;
        let finalized = match preparation {
            Preparation::Blocked { result } => FinalizedToolCallOutcome {
                tool_call: tool_call.clone(),
                result,
                is_error: true,
            },
            Preparation::InvalidCall { args, result } => {
                finalize_tool_call_outcome(
                    hook_context.clone(),
                    assistant_message,
                    tool_call,
                    args,
                    ExecutedToolCallOutcome {
                        result,
                        is_error: true,
                    },
                    config,
                    signal,
                )
                .await?
            }
            Preparation::Prepared(prepared) => {
                let executed =
                    execute_prepared_tool_call(&prepared, config.tool_progress, signal, emit).await;
                finalize_tool_call_outcome(
                    hook_context.clone(),
                    assistant_message,
                    &prepared.tool_call,
                    prepared.args,
                    executed,
                    config,
                    signal,
                )
                .await?
            }
        };

        emit_tool_execution_end(&finalized, emit).await?;
        let tool_result_message = create_tool_result_message(&finalized);
        emit_tool_result_message(&tool_result_message, emit).await?;
        messages.push(tool_result_message);
        finalized_calls.push(finalized);

        if signal.is_some_and(AbortSignal::is_aborted) {
            break;
        }
    }

    Ok(ExecutedToolCallBatch {
        messages,
        terminate: should_terminate_tool_batch(&finalized_calls),
    })
}

/// `tool_execution_end` is emitted in completion order (from inside the
/// concurrent tasks), while tool-result message events are emitted afterwards
/// in assistant source order, matching the TS reference.
async fn execute_tool_calls_parallel(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    enum TaskOrOutcome {
        Task(tokio::task::JoinHandle<anyhow::Result<FinalizedToolCallOutcome>>),
        // Boxed: the finalized outcome holds the tool call's ordered
        // argument map (insertion-ordered for wire parity), which dwarfs
        // the join handle and would trip `large_enum_variant`.
        Outcome(Box<FinalizedToolCallOutcome>),
    }

    let mut entries: Vec<TaskOrOutcome> = Vec::new();
    let hook_context = (config.before_tool_call.is_some() || config.after_tool_call.is_some())
        .then(|| lightweight_hook_context(current_context));

    for tool_call in tool_calls {
        emit(AgentEvent::ToolExecutionStart {
            tool_call_id: tool_call.id.clone(),
            tool_name: tool_call.name.clone(),
            args: tool_call.arguments.clone(),
        })
        .await?;

        let preparation = prepare_tool_call(
            current_context,
            hook_context.as_ref(),
            assistant_message,
            tool_call,
            config,
            signal,
        )
        .await;
        match preparation {
            Preparation::Blocked { result } => {
                let finalized = FinalizedToolCallOutcome {
                    tool_call: tool_call.clone(),
                    result,
                    is_error: true,
                };
                emit_tool_execution_end(&finalized, emit).await?;
                entries.push(TaskOrOutcome::Outcome(Box::new(finalized)));
            }
            Preparation::InvalidCall { args, result } => {
                let finalized = finalize_tool_call_outcome(
                    hook_context.clone(),
                    assistant_message,
                    tool_call,
                    args,
                    ExecutedToolCallOutcome {
                        result,
                        is_error: true,
                    },
                    config,
                    signal,
                )
                .await?;
                emit_tool_execution_end(&finalized, emit).await?;
                entries.push(TaskOrOutcome::Outcome(Box::new(finalized)));
            }
            Preparation::Prepared(prepared) => {
                let sink = Arc::clone(emit);
                let assistant_message = assistant_message.clone();
                let after_context = if config.after_tool_call.is_some() {
                    hook_context.clone()
                } else {
                    None
                };
                let config = config.clone();
                let signal = signal.cloned().unwrap_or_default();
                let handle = tokio::spawn(async move {
                    let executed = execute_prepared_tool_call(
                        &prepared,
                        config.tool_progress,
                        Some(&signal),
                        &sink,
                    )
                    .await;
                    let finalized = finalize_tool_call_outcome(
                        after_context,
                        &assistant_message,
                        &prepared.tool_call,
                        prepared.args,
                        executed,
                        &config,
                        Some(&signal),
                    )
                    .await?;
                    emit_tool_execution_end(&finalized, &sink).await?;
                    Ok(finalized)
                });
                entries.push(TaskOrOutcome::Task(handle));
            }
        }
    }

    // Promise.all semantics: await every entry; results stay in source order.
    let mut ordered_finalized_calls: Vec<FinalizedToolCallOutcome> = Vec::new();
    for entry in entries {
        match entry {
            TaskOrOutcome::Outcome(finalized) => ordered_finalized_calls.push(*finalized),
            TaskOrOutcome::Task(handle) => {
                let finalized = handle.await.map_err(|error| {
                    anyhow::anyhow!("Parallel tool execution task failed: {error}")
                })??;
                ordered_finalized_calls.push(finalized);
            }
        }
    }

    let mut messages: Vec<ToolResultMessage> = Vec::new();
    for finalized in &ordered_finalized_calls {
        let tool_result_message = create_tool_result_message(finalized);
        emit_tool_result_message(&tool_result_message, emit).await?;
        messages.push(tool_result_message);
    }

    Ok(ExecutedToolCallBatch {
        messages,
        terminate: should_terminate_tool_batch(&ordered_finalized_calls),
    })
}

pub(crate) enum Preparation {
    Prepared(PreparedToolCall),
    InvalidCall {
        args: serde_json::Value,
        result: AgentToolResult,
    },
    Blocked {
        result: AgentToolResult,
    },
}

pub(crate) struct PreparedToolCall {
    pub(crate) tool_call: ToolCall,
    pub(crate) tool: Arc<dyn AgentTool>,
    pub(crate) args: serde_json::Value,
}

/// The batch terminate rule: ANY terminating result ends the turn, not
/// every one. Models emit work calls and the sanctioned `rlm.end_turn()`
/// in one message. Every call in the batch still executes before the turn
/// ends.
fn should_terminate_tool_batch(finalized_calls: &[FinalizedToolCallOutcome]) -> bool {
    !finalized_calls.is_empty()
        && finalized_calls
            .iter()
            .any(|finalized| finalized.result.terminate == Some(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        AfterToolCallResult, AgentToolUpdateCallback, AssistantContent, BeforeToolCallResult,
        Model, StopReason, Usage,
    };
    use std::sync::Mutex;

    struct StrictSchemaTool;

    impl AgentTool for StrictSchemaTool {
        fn name(&self) -> &'static str {
            "strict_tool"
        }
        fn description(&self) -> &'static str {
            "requires a string field `cmd`"
        }
        fn parameters(&self) -> &serde_json::Value {
            static PARAMS: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
            PARAMS.get_or_init(|| {
                serde_json::json!({
                    "type": "object",
                    "properties": { "cmd": { "type": "string" } },
                    "required": ["cmd"]
                })
            })
        }
        fn execute(
            self: Arc<Self>,
            _tool_call_id: String,
            _params: serde_json::Value,
            _signal: AbortSignal,
            _on_update: AgentToolUpdateCallback,
        ) -> crate::BoxFut<'static, anyhow::Result<AgentToolResult>> {
            Box::pin(async { Ok(AgentToolResult::text("executed")) })
        }
    }

    fn test_model() -> Model {
        Model {
            id: "test".to_string(),
            name: "Test".to_string(),
            api: "openai-completions".to_string(),
            provider: "openai".to_string(),
            base_url: "https://api.example.com".to_string(),
            reasoning: false,

            cost: crate::types::UsageCost::default(),
            context_window: 128_000,
            max_tokens: 4_096,
            max_tokens_explicit: false,
        }
    }

    fn assistant_with_calls(calls: Vec<ToolCall>) -> AssistantMessage {
        AssistantMessage {
            content: calls.into_iter().map(AssistantContent::ToolCall).collect(),
            api: "openai-completions".to_string(),
            provider: "openai".to_string(),
            model: "test".to_string(),
            response_model: None,
            response_id: None,
            usage: Usage::zero(),
            stop_reason: StopReason::ToolUse,
            stop_reason_raw: None,
            error_message: None,
            diagnostics: None,
            timestamp: 1,
        }
    }

    #[tokio::test]
    async fn missing_tool_and_schema_errors_reach_after_tool_call_while_blocked_calls_do_not() {
        for mode in [ToolExecutionMode::Sequential, ToolExecutionMode::Parallel] {
            let observed: Arc<Mutex<Vec<(String, serde_json::Value, bool)>>> =
                Arc::new(Mutex::new(Vec::new()));
            let observed_hook = Arc::clone(&observed);
            let mut config =
                AgentLoopConfig::new(test_model(), AgentLoopConfig::default_convert_to_llm());
            config.tool_execution = mode;
            config.before_tool_call = Some(Arc::new(|ctx, _signal| {
                Box::pin(async move {
                    if ctx.args.get("cmd").and_then(serde_json::Value::as_str) == Some("blocked") {
                        return Ok(Some(BeforeToolCallResult {
                            block: true,
                            reason: Some("blocked by guard".to_string()),
                        }));
                    }
                    Ok(None)
                })
            }));
            config.after_tool_call = Some(Arc::new(move |ctx, _signal| {
                let observed_hook = Arc::clone(&observed_hook);
                Box::pin(async move {
                    observed_hook.lock().unwrap().push((
                        ctx.tool_call.name.clone(),
                        ctx.args.clone(),
                        ctx.is_error,
                    ));
                    Ok(Some(AfterToolCallResult::default()))
                })
            }));

            let context = AgentContext {
                system_prompt: String::new(),
                messages: Vec::new(),
                tools: vec![Arc::new(StrictSchemaTool)],
            };
            let assistant = assistant_with_calls(vec![
                ToolCall {
                    id: "c1".to_string(),
                    name: "unknown_tool".to_string(),
                    arguments: serde_json::json!({ "raw": 1 }),
                    thought_signature: None,
                },
                ToolCall {
                    id: "c2".to_string(),
                    name: "strict_tool".to_string(),
                    arguments: serde_json::json!({ "wrong": true }),
                    thought_signature: None,
                },
                ToolCall {
                    id: "c3".to_string(),
                    name: "strict_tool".to_string(),
                    arguments: serde_json::json!({ "cmd": "blocked" }),
                    thought_signature: None,
                },
                ToolCall {
                    id: "c4".to_string(),
                    name: "strict_tool".to_string(),
                    arguments: serde_json::json!({ "cmd": "ok" }),
                    thought_signature: None,
                },
            ]);
            let sink: AgentEventSink = Arc::new(|_event| Box::pin(async { Ok(()) }));

            let batch = execute_tool_calls(&context, &assistant, &config, None, &sink)
                .await
                .unwrap();
            assert_eq!(batch.messages.len(), 4);
            assert!(batch.messages[0].is_error);
            assert!(batch.messages[1].is_error);
            assert!(batch.messages[2].is_error);
            assert!(!batch.messages[3].is_error);

            let recorded = observed.lock().unwrap().clone();
            assert_eq!(
                recorded,
                vec![
                    (
                        "unknown_tool".to_string(),
                        serde_json::json!({ "raw": 1 }),
                        true
                    ),
                    (
                        "strict_tool".to_string(),
                        serde_json::json!({ "wrong": true }),
                        true
                    ),
                    (
                        "strict_tool".to_string(),
                        serde_json::json!({ "cmd": "ok" }),
                        false
                    ),
                ],
                "mode {mode:?}: missing tool and schema errors must observe after_tool_call while blocked calls skip it"
            );
        }
    }
}
