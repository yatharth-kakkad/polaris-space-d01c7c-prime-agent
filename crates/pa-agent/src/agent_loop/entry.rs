//! Public entry points of the agent loop.

use crate::abort::AbortSignal;
use crate::stream::StreamFn;
use crate::types::{AgentContext, AgentEvent, AgentMessage};

use super::run::run_loop;
use super::{AgentEventSink, AgentLoopConfig, ReadyInputFn};

/// Start an agent loop with new prompt messages. Returns every message produced by the run.
///
/// # Errors
///
/// Returns an error if an emitted event fails to send, or the run fails.
pub async fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: &AgentLoopConfig,
    emit: AgentEventSink,
    signal: Option<&AbortSignal>,
    stream_fn: Option<&StreamFn>,
) -> anyhow::Result<Vec<AgentMessage>> {
    run_agent_loop_with_input(
        Some(prompts),
        context,
        config,
        emit,
        signal,
        stream_fn,
        /*ready_input*/ None,
    )
    .await
}

/// Continue an agent loop from the current context without adding a new
/// message. Used for retries. The last message in context must convert to
/// a `user` or `toolResult` message via `convert_to_llm`.
///
/// # Errors
///
/// Errors if the context has no messages, the last message has role `assistant`, or the run fails.
pub async fn run_agent_loop_continue(
    context: AgentContext,
    config: &AgentLoopConfig,
    emit: AgentEventSink,
    signal: Option<&AbortSignal>,
    stream_fn: Option<&StreamFn>,
) -> anyhow::Result<Vec<AgentMessage>> {
    run_agent_loop_with_input(
        /*prompts*/ None, context, config, emit, signal, stream_fn, /*ready_input*/ None,
    )
    .await
}

/// Only `None` continues a run. An empty prompt batch still starts a new run.
pub(crate) async fn run_agent_loop_with_input(
    prompts: Option<Vec<AgentMessage>>,
    mut context: AgentContext,
    config: &AgentLoopConfig,
    emit: AgentEventSink,
    signal: Option<&AbortSignal>,
    stream_fn: Option<&StreamFn>,
    ready_input: Option<ReadyInputFn>,
) -> anyhow::Result<Vec<AgentMessage>> {
    let mut new_messages = if let Some(prompts) = prompts {
        context.messages.extend_from_slice(&prompts);
        prompts
    } else {
        let Some(last) = context.messages.last() else {
            anyhow::bail!("Cannot continue: no messages in context");
        };
        if last.role() == "assistant" {
            anyhow::bail!("Cannot continue from message role: assistant");
        }
        Vec::new()
    };

    emit(AgentEvent::AgentStart).await?;
    emit(AgentEvent::TurnStart).await?;
    for prompt in &new_messages {
        emit(AgentEvent::MessageStart {
            message: prompt.clone(),
        })
        .await?;
        emit(AgentEvent::MessageEnd {
            message: prompt.clone(),
        })
        .await?;
    }

    run_loop(
        &mut context,
        &mut new_messages,
        config,
        signal,
        &emit,
        stream_fn,
        ready_input.as_ref(),
    )
    .await?;
    Ok(new_messages)
}
