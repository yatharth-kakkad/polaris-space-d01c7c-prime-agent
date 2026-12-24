//! Streaming one assistant response: context transform, LLM-bound message
//! conversion, the model stream event loop, and the aborted-message
//! finalize path.

use std::sync::Arc;

use crate::abort::{is_abort_error, AbortSignal};
use crate::stream::{LlmContext, StreamFn, StreamRequestOptions, ToolDefinition};
use crate::types::{AgentContext, AgentEvent, AgentMessage, AssistantContent, AssistantMessage};

use super::abort::{create_aborted_assistant_message, race_with_abort};
use super::{AgentEventSink, AgentLoopConfig};

pub(crate) async fn stream_assistant_response(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
    stream_fn: Option<&StreamFn>,
) -> anyhow::Result<AssistantMessage> {
    let mut partial_event: Option<Arc<crate::stream::AssistantMessageEvent>> = None;
    let mut added_partial = false;

    // The TS closure captures `partialMessage`/`addedPartial` by reference;
    // here the finish helper runs inline in the abort path below.
    macro_rules! finish_aborted_message {
        () => {{
            let mut final_message = create_aborted_assistant_message(
                config,
                partial_event.as_deref().and_then(event_partial),
            );
            sanitize_final_assistant_message(&mut final_message);
            if added_partial {
                *context.messages.last_mut().unwrap() = AgentMessage::from(final_message.clone());
            } else {
                context
                    .messages
                    .push(AgentMessage::from(final_message.clone()));
                emit(AgentEvent::MessageStart {
                    message: AgentMessage::from(final_message.clone()),
                })
                .await?;
            }
            emit(AgentEvent::MessageEnd {
                message: AgentMessage::from(final_message.clone()),
            })
            .await?;
            final_message
        }};
    }

    let result = stream_assistant_response_inner(
        context,
        config,
        signal,
        emit,
        stream_fn,
        &mut partial_event,
        &mut added_partial,
    )
    .await;

    match result {
        Ok(message) => Ok(message),
        Err(error) => {
            if signal.is_some_and(AbortSignal::is_aborted) && is_abort_error(&error) {
                return Ok(finish_aborted_message!());
            }
            Err(error)
        }
    }
}

/// Inner body of `streamAssistantResponse`.
// Direct port of the TS `try` block.
#[allow(clippy::too_many_lines)]
async fn stream_assistant_response_inner(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
    stream_fn: Option<&StreamFn>,
    partial_event: &mut Option<Arc<crate::stream::AssistantMessageEvent>>,
    added_partial: &mut bool,
) -> anyhow::Result<AssistantMessage> {
    crate::abort::throw_if_aborted_signal(signal)?;

    let mut messages: Vec<AgentMessage> = context.messages.clone();
    if let Some(transform) = config.transform_context.as_ref() {
        messages = race_with_abort(
            transform(messages, signal.cloned().unwrap_or_default()),
            signal,
        )
        .await?;
    }

    let llm_messages = race_with_abort((config.convert_to_llm)(messages), signal).await?;

    let stream_fn = stream_fn.ok_or_else(|| {
        anyhow::anyhow!(
            "No stream function provided; the agent loop requires a model stream function (pa-ai integration supplies the default)"
        )
    })?;

    let resolved_api_key = match config.get_api_key.as_ref() {
        Some(get_api_key) => {
            match race_with_abort(get_api_key(config.model.provider.clone()), signal).await? {
                Some(key) => Some(key),
                None => config.api_key.clone(),
            }
        }
        None => config.api_key.clone(),
    };

    let llm_context = LlmContext {
        system_prompt: Some(
            config
                .get_system_prompt
                .as_ref()
                .map_or_else(|| context.system_prompt.clone(), |hook| hook()),
        ),
        messages: llm_messages,
        tools: context
            .tools
            .iter()
            .map(|tool| ToolDefinition {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                parameters: tool.parameters().clone(),
            })
            .collect(),
    };

    let options = StreamRequestOptions {
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        reasoning: config.reasoning,
        session_id: config.session_id.clone(),
        transport: config.transport,
        service_tier: config.service_tier,
        api_key: resolved_api_key,
        signal: signal.cloned().unwrap_or_default(),
        // The TS loop config's `onPayload`/`onResponse` ride every stream
        // call; the Rust request-timing seam composes them per request at
        // the `StreamFn` boundary instead.
        on_payload: None,
        on_response: None,
        headers: None,
    };

    let mut response = race_with_abort(
        stream_fn(config.model.clone(), llm_context, options),
        signal,
    )
    .await?;

    loop {
        let next = match signal {
            Some(signal) => {
                // TS races the iterator with `closeIterator` as the abort
                // callback: cancel the stream when the user aborts mid-read.
                let result = crate::abort::race_with_abort(response.next_event(), signal).await;
                if result.is_err() {
                    response.close();
                }
                result?
            }
            None => response.next_event().await,
        };
        let Some(event) = next else {
            break;
        };

        match event {
            crate::stream::AssistantMessageEvent::Start { partial } => {
                let message = AgentMessage::from(partial.clone());
                *added_partial = true;
                context.messages.push(message.clone());
                *partial_event = Some(Arc::new(crate::stream::AssistantMessageEvent::Start {
                    partial,
                }));
                emit(AgentEvent::MessageStart { message }).await?;
            }
            event if event.is_delta() => {
                let event = Arc::new(event);
                if let Some(partial) = event_partial(&event) {
                    *partial_event = Some(Arc::clone(&event));
                    emit(AgentEvent::MessageUpdate {
                        message: Arc::new(AgentMessage::from(partial.clone())),
                        assistant_message_event: event,
                    })
                    .await?;
                }
            }
            ref event if event.terminal_message().is_some() => {
                let mut final_message = event.terminal_message().unwrap().clone();
                match race_with_abort(response.result(), signal).await {
                    Ok(result_message) => final_message = result_message,
                    Err(error) => {
                        let aborted = signal.is_some_and(AbortSignal::is_aborted);
                        if !(aborted && is_abort_error(&error)) {
                            return Err(error);
                        }
                    }
                }
                sanitize_final_assistant_message(&mut final_message);
                if *added_partial {
                    *context.messages.last_mut().unwrap() =
                        AgentMessage::from(final_message.clone());
                } else {
                    context
                        .messages
                        .push(AgentMessage::from(final_message.clone()));
                }
                if !*added_partial {
                    emit(AgentEvent::MessageStart {
                        message: AgentMessage::from(final_message.clone()),
                    })
                    .await?;
                }
                emit(AgentEvent::MessageEnd {
                    message: AgentMessage::from(final_message.clone()),
                })
                .await?;
                return Ok(final_message);
            }
            _ => {}
        }
    }

    // Stream ended without a terminal event: resolve the final message (TS
    // awaits `response.result()` here too).
    let mut final_message = race_with_abort(response.result(), signal).await?;
    sanitize_final_assistant_message(&mut final_message);
    if *added_partial {
        *context.messages.last_mut().unwrap() = AgentMessage::from(final_message.clone());
    } else {
        context
            .messages
            .push(AgentMessage::from(final_message.clone()));
        emit(AgentEvent::MessageStart {
            message: AgentMessage::from(final_message.clone()),
        })
        .await?;
    }
    emit(AgentEvent::MessageEnd {
        message: AgentMessage::from(final_message.clone()),
    })
    .await?;
    Ok(final_message)
}

fn event_partial(event: &crate::stream::AssistantMessageEvent) -> Option<&AssistantMessage> {
    match event {
        crate::stream::AssistantMessageEvent::Start { partial }
        | crate::stream::AssistantMessageEvent::TextStart { partial, .. }
        | crate::stream::AssistantMessageEvent::TextDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::TextEnd { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingStart { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingEnd { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallStart { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallEnd { partial, .. } => Some(partial),
        _ => None,
    }
}

/// Prevent autoregressive EOT degeneration on finalized assistant text:
/// 1. Strip fabricated turn-boundary continuations (e.g., blank-line runaway
///    followed by `<harness_notice kind="inbox"` or role label + `<harness_notice`)
///    so a model EOT slip cannot spoof system notices into the transcript or
///    poison future turns.
/// 2. Trim trailing newlines (`\n`/`\r`) so trailing blank lines cannot snowball
///    across turns into an EOT failure.
fn sanitize_final_assistant_message(message: &mut AssistantMessage) {
    let text_indices: Vec<usize> = message
        .content
        .iter()
        .enumerate()
        .filter_map(|(idx, block)| matches!(block, AssistantContent::Text(_)).then_some(idx))
        .collect();
    if text_indices.is_empty() {
        return;
    }
    let mut combined = String::new();
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(text_indices.len());
    for &idx in &text_indices {
        if let AssistantContent::Text(tc) = &message.content[idx] {
            let start = combined.len();
            combined.push_str(&tc.text);
            spans.push((idx, start, combined.len()));
        }
    }
    let mut logical_len = find_fabricated_harness_notice_tail(&combined).unwrap_or(combined.len());
    logical_len = combined[..logical_len].trim_end_matches(['\n', '\r']).len();
    if logical_len == combined.len() {
        return;
    }
    for (idx, start, end) in spans {
        if let AssistantContent::Text(tc) = &mut message.content[idx] {
            if logical_len <= start {
                tc.text.clear();
            } else if logical_len < end {
                tc.text.truncate(logical_len - start);
            }
        }
    }
}

/// Locate a fabricated `<harness_notice ...>` turn-continuation tail starting
/// on its own line (optionally preceded by a leaked role label such as `ユーザー`
/// or `User:` after blank lines). Inline mentions like `` `<harness_notice` ``
/// are untouched.
fn find_fabricated_harness_notice_tail(text: &str) -> Option<usize> {
    let mut offset = 0usize;
    while let Some(rel) = text[offset..].find("<harness_notice ") {
        let tag_pos = offset + rel;
        let line_start = text[..tag_pos].rfind('\n').map_or(0, |nl| nl + 1);
        let line_prefix = &text[line_start..tag_pos];
        // Must begin at line start (or with a leaked role label on the same line,
        // never inside prose/backticks).
        let prefix_trimmed = line_prefix.trim();
        let is_line_start_or_role = prefix_trimmed.is_empty()
            || matches!(
                prefix_trimmed,
                "ユーザー" | "User" | "User:" | "USER" | "USER:" | "System" | "System:"
            );
        let tag_end = text[tag_pos..].find('>').map(|i| tag_pos + i + 1);
        let is_inbox_tag = tag_end
            .map(|end| &text[tag_pos..end])
            .is_some_and(|tag| tag.contains("kind=\"inbox\"") || tag.contains("kind='inbox'"));
        if is_line_start_or_role && is_inbox_tag {
            // Walk back over an optional standalone leaked role line right above
            // the tag and preceding blank lines.
            let mut cut = line_start;
            let before = text[..cut].trim_end_matches(['\n', '\r', ' ', '\t']);
            if let Some(prev_nl) = before.rfind('\n') {
                let prev_line = before[prev_nl + 1..].trim();
                if matches!(
                    prev_line,
                    "ユーザー" | "User" | "User:" | "USER" | "USER:" | "System" | "System:"
                ) {
                    cut = prev_nl;
                }
            } else if matches!(
                before.trim(),
                "ユーザー" | "User" | "User:" | "USER" | "USER:" | "System" | "System:"
            ) {
                cut = 0;
            }
            if !inside_open_fence(&text[..cut]) {
                return Some(cut);
            }
        }
        offset = tag_pos + "<harness_notice ".len();
    }
    None
}

fn inside_open_fence(prefix: &str) -> bool {
    let mut open: Option<(char, usize)> = None;
    for line in prefix.lines() {
        let trimmed = line.trim_start();
        let Some(first) = trimmed.chars().next() else {
            continue;
        };
        if first != '`' && first != '~' {
            continue;
        }
        let count = trimmed.chars().take_while(|&c| c == first).count();
        if count < 3 {
            continue;
        }
        let rest = &trimmed[count..];
        match open {
            None => open = Some((first, count)),
            Some((ch, len)) if ch == first && count >= len && rest.trim().is_empty() => {
                open = None;
            }
            _ => {}
        }
    }
    open.is_some()
}

#[cfg(test)]
mod sanitize_tests {
    use super::*;
    use crate::types::{StopReason, TextContent, Usage};

    fn msg_with_text(text: &str) -> AssistantMessage {
        AssistantMessage {
            content: vec![AssistantContent::Text(TextContent {
                text: text.to_string(),
                text_signature: None,
            })],
            api: "test".to_string(),
            provider: "google".to_string(),
            model: "gemini-4-neon".to_string(),
            response_model: None,
            response_id: None,
            usage: Usage::zero(),
            stop_reason: StopReason::Stop,
            stop_reason_raw: None,
            error_message: None,
            diagnostics: None,
            timestamp: 0,
        }
    }

    fn text_of(msg: &AssistantMessage) -> &str {
        match &msg.content[0] {
            AssistantContent::Text(tc) => &tc.text,
            _ => unreachable!(),
        }
    }

    #[test]
    fn strips_trailing_newlines_and_fabricated_japanese_user_inbox_tail() {
        let mut m = msg_with_text(
            "Fixes are underway.\n\n\n\n\n\nユーザー\n<harness_notice kind=\"inbox\" time=\"12:47 UTC\">1 new message\n[agent-message from child:worker]\nDone!</harness_notice>",
        );
        sanitize_final_assistant_message(&mut m);
        assert_eq!(text_of(&m), "Fixes are underway.");
    }

    #[test]
    fn trims_runaway_trailing_newlines_without_touching_body() {
        let mut m = msg_with_text("Line 1\n\nLine 2.\n\n\n\n\n");
        sanitize_final_assistant_message(&mut m);
        assert_eq!(text_of(&m), "Line 1\n\nLine 2.");
    }

    #[test]
    fn preserves_inline_and_fenced_code_mentions_of_harness_notice() {
        let inline = "Never echo `<harness_notice kind=\"inbox\">` in replies.";
        let mut m1 = msg_with_text(inline);
        sanitize_final_assistant_message(&mut m1);
        assert_eq!(text_of(&m1), inline);

        let fenced = "Example:\n```xml\n<harness_notice kind=\"inbox\" time=\"12:00 UTC\">demo</harness_notice>\n```";
        let mut m2 = msg_with_text(fenced);
        sanitize_final_assistant_message(&mut m2);
        assert_eq!(text_of(&m2), fenced);
    }
}
