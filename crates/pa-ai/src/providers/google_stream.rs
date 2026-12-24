//! Shared Google stream-chunk processing: the single Rust implementation of the chunk handler the
//! TS duplicates across `google.ts` and `google-vertex.ts` — text/thinking part transitions with
//! thought-signature retention, function-call tool calls, finish-reason mapping, and usage
//! accounting.

use serde_json::{Map, Value};

use crate::event_stream::{AssistantMessageEvent, AssistantMessageEventWriter};
use crate::models::calculate_cost;
use crate::providers::google_shared::{is_thinking_part, map_google_stop_reason};
use crate::types::{
    AssistantContent, AssistantMessage, Model, StopReason, TextContent, ThinkingContent, ToolCall,
    Usage, UsageCost,
};
use crate::utils_inner::stream_failure::{
    stream_drop_failure, OpenStreamBlock, StreamFailureError,
};

/// Streaming state shared by the Gemini and Vertex providers.
pub struct GoogleStreamState {
    /// Currently open block kind ("text" or "thinking").
    current_kind: Option<&'static str>,
    tool_call_counter: u64,
    saw_finish_reason: bool,
}

impl GoogleStreamState {
    pub fn new() -> Self {
        Self {
            current_kind: None,
            tool_call_counter: 0,
            saw_finish_reason: false,
        }
    }

    fn close_current_block(
        &mut self,
        output: &AssistantMessage,
        writer: &AssistantMessageEventWriter,
    ) {
        let Some(kind) = self.current_kind.take() else {
            return;
        };
        let Some(index) = output.content.len().checked_sub(1) else {
            return;
        };
        match kind {
            "text" => {
                writer.push_partial(|| AssistantMessageEvent::TextEnd {
                    content_index: index as u64,
                    content: match &output.content[index] {
                        AssistantContent::Text(text) => text.text.clone(),
                        AssistantContent::Thinking(_) | AssistantContent::ToolCall(_) => {
                            String::new()
                        }
                    },
                    partial: output.clone(),
                });
            }
            _ => {
                writer.push_partial(|| AssistantMessageEvent::ThinkingEnd {
                    content_index: index as u64,
                    content: match &output.content[index] {
                        AssistantContent::Thinking(thinking) => thinking.thinking.clone(),
                        AssistantContent::Text(_) | AssistantContent::ToolCall(_) => String::new(),
                    },
                    partial: output.clone(),
                });
            }
        }
    }

    /// Process one streamed `GenerateContentResponse` chunk.
    // Long by design: mirrors the provider's stream shape.
    #[allow(clippy::too_many_lines)]
    pub fn handle_chunk(
        &mut self,
        chunk: &Value,
        model: &Model,
        output: &mut AssistantMessage,
        writer: &AssistantMessageEventWriter,
    ) -> Result<(), String> {
        use AssistantMessageEvent;
        if output.response_id.is_none() {
            if let Some(id) = chunk.get("responseId").and_then(|value| value.as_str()) {
                output.response_id = Some(id.to_string());
            }
        }
        let candidate = chunk
            .get("candidates")
            .and_then(|value| value.as_array())
            .and_then(|candidates| candidates.first())
            .cloned();

        if let Some(candidate) = &candidate {
            if let Some(parts) = candidate
                .get("content")
                .and_then(|content| content.get("parts"))
                .and_then(|value| value.as_array())
            {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(|value| value.as_str()) {
                        let is_thinking = is_thinking_part(part);
                        let signature = part
                            .get("thoughtSignature")
                            .and_then(Value::as_str)
                            .filter(|signature| !signature.is_empty());
                        // A signed part must keep its own boundary, even when its text is empty.
                        let can_merge = signature.is_none()
                            && match output.content.last() {
                                Some(AssistantContent::Thinking(thinking)) => {
                                    self.current_kind == Some("thinking")
                                        && is_thinking
                                        && thinking.thinking_signature.is_none()
                                }
                                Some(AssistantContent::Text(text)) => {
                                    self.current_kind == Some("text")
                                        && !is_thinking
                                        && text.text_signature.is_none()
                                }
                                Some(AssistantContent::ToolCall(_)) | None => false,
                            };
                        if !can_merge {
                            self.close_current_block(output, writer);
                            if is_thinking {
                                output
                                    .content
                                    .push(AssistantContent::Thinking(ThinkingContent {
                                        thinking: String::new(),
                                        thinking_signature: None,
                                        redacted: None,
                                        rest: Map::default(),
                                    }));
                                self.current_kind = Some("thinking");
                                let start_index = (output.content.len() - 1) as u64;
                                writer.push_partial(|| AssistantMessageEvent::ThinkingStart {
                                    content_index: start_index,
                                    partial: output.clone(),
                                });
                            } else {
                                output.content.push(AssistantContent::Text(TextContent {
                                    text: String::new(),
                                    text_signature: None,
                                    rest: Map::default(),
                                }));
                                self.current_kind = Some("text");
                                let start_index = (output.content.len() - 1) as u64;
                                writer.push_partial(|| AssistantMessageEvent::TextStart {
                                    content_index: start_index,
                                    partial: output.clone(),
                                });
                            }
                        }
                        let index = output.content.len() - 1;
                        if is_thinking {
                            if let Some(AssistantContent::Thinking(thinking)) =
                                output.content.get_mut(index)
                            {
                                thinking.thinking.push_str(text);
                                thinking.thinking_signature = signature.map(str::to_string);
                            }
                            writer.push_partial(|| AssistantMessageEvent::ThinkingDelta {
                                content_index: index as u64,
                                delta: text.to_string(),
                                partial: output.clone(),
                            });
                        } else {
                            if let Some(AssistantContent::Text(text_block)) =
                                output.content.get_mut(index)
                            {
                                text_block.text.push_str(text);
                                text_block.text_signature = signature.map(str::to_string);
                            }
                            writer.push_partial(|| AssistantMessageEvent::TextDelta {
                                content_index: index as u64,
                                delta: text.to_string(),
                                partial: output.clone(),
                            });
                        }
                    }

                    if part.get("functionCall").is_some() {
                        self.close_current_block(output, writer);
                        let function_call =
                            part.get("functionCall").cloned().unwrap_or(Value::Null);
                        let provided_id = function_call.get("id").and_then(|value| value.as_str());
                        let needs_new_id = match provided_id {
                            None => true,
                            Some(id) => output.content.iter().any(|block| {
                                matches!(block, AssistantContent::ToolCall(tool_call) if tool_call.id == id)
                            }),
                        };
                        let tool_call_id = if needs_new_id {
                            self.tool_call_counter += 1;
                            format!(
                                "{}_{}_{}",
                                function_call
                                    .get("name")
                                    .and_then(|value| value.as_str())
                                    .unwrap_or_default(),
                                crate::utils_inner::diagnostics::now_ms(),
                                self.tool_call_counter
                            )
                        } else {
                            provided_id.unwrap_or_default().to_string()
                        };

                        let tool_call = ToolCall {
                            id: tool_call_id,
                            name: function_call
                                .get("name")
                                .and_then(|value| value.as_str())
                                .unwrap_or_default()
                                .to_string(),
                            arguments: function_call
                                .get("args")
                                .and_then(|value| value.as_object())
                                .cloned()
                                .unwrap_or_default(),
                            thought_signature: part
                                .get("thoughtSignature")
                                .and_then(|value| value.as_str())
                                .map(std::string::ToString::to_string),
                            rest: Map::default(),
                        };

                        output
                            .content
                            .push(AssistantContent::ToolCall(tool_call.clone()));
                        let index = (output.content.len() - 1) as u64;
                        writer.push_partial(|| AssistantMessageEvent::ToolcallStart {
                            content_index: index,
                            partial: output.clone(),
                        });
                        writer.push_partial(|| AssistantMessageEvent::ToolcallDelta {
                            content_index: index,
                            delta: Value::Object(tool_call.arguments.clone()).to_string(),
                            partial: output.clone(),
                        });
                        writer.push_partial(|| AssistantMessageEvent::ToolcallEnd {
                            content_index: index,
                            tool_call,
                            partial: output.clone(),
                        });
                    }
                }
            }

            if let Some(finish_reason) = candidate
                .get("finishReason")
                .and_then(|value| value.as_str())
            {
                self.saw_finish_reason = true;
                output.stop_reason = map_google_stop_reason(finish_reason)?;
                let has_tool_call = output
                    .content
                    .iter()
                    .any(|block| matches!(block, AssistantContent::ToolCall(_)));
                if has_tool_call && output.stop_reason == StopReason::Stop {
                    output.stop_reason = StopReason::ToolUse;
                }
                if output.stop_reason == StopReason::Error {
                    output.stop_reason_raw = Some(finish_reason.to_string());
                }
            }
        }

        if let Some(usage_metadata) = chunk.get("usageMetadata") {
            let get = |field: &str| {
                usage_metadata
                    .get(field)
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
            };
            let prompt_tokens = get("promptTokenCount");
            let tool_use_tokens = get("toolUsePromptTokenCount");
            let cached_tokens = get("cachedContentTokenCount");
            // Google lists tool-use tokens separately from promptTokenCount (inside
            // totalTokenCount only); they are input tokens fed back as tool results (#4455).
            output.usage = Usage {
                input: prompt_tokens.saturating_sub(cached_tokens) + tool_use_tokens,
                output: get("candidatesTokenCount") + get("thoughtsTokenCount"),
                cache_read: cached_tokens,
                cache_write: 0,
                total_tokens: get("totalTokenCount"),
                cost: UsageCost::default(),
            };
            calculate_cost(model, &mut output.usage, None);
        }

        if let Some(prompt_feedback) = chunk.get("promptFeedback") {
            if let Some(reason) = prompt_feedback
                .get("blockReason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|reason| !reason.is_empty() && *reason != "BLOCK_REASON_UNSPECIFIED")
            {
                let has_output = output.content.iter().any(|block| match block {
                    AssistantContent::Text(text) => !text.text.is_empty(),
                    AssistantContent::ToolCall(_) => true,
                    AssistantContent::Thinking(_) => false,
                });
                if !has_output {
                    let detail = prompt_feedback
                        .get("blockReasonMessage")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|message| !message.is_empty())
                        .map(|message| format!(": {message}"))
                        .unwrap_or_default();
                    return Err(format!("Gemini blocked the prompt ({reason}){detail}"));
                }
            }
        }

        Ok(())
    }

    /// Close any remaining open block at end of stream.
    pub fn finish(&mut self, output: &AssistantMessage, writer: &AssistantMessageEventWriter) {
        self.close_current_block(output, writer);
    }

    /// Verify that the SSE stream carried a candidate `finishReason` before EOF.
    pub(crate) fn verify_completed(
        &self,
        output: &AssistantMessage,
    ) -> Result<(), StreamFailureError> {
        if self.saw_finish_reason {
            return Ok(());
        }
        let open_block = match output.content.last() {
            Some(AssistantContent::Thinking(_)) => OpenStreamBlock::Thinking,
            Some(AssistantContent::Text(_)) => OpenStreamBlock::Text,
            Some(AssistantContent::ToolCall(_)) => OpenStreamBlock::ToolCall,
            None => OpenStreamBlock::None,
        };
        Err(stream_drop_failure(open_block))
    }
}

impl Default for GoogleStreamState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event_stream::{create_assistant_message_event_stream, initial_assistant_message};
    use crate::providers::google_shared::convert_messages;
    use crate::types::{Context, Message};
    use serde_json::json;

    #[test]
    fn signed_parts_survive_replay_without_merging() {
        for (provider, api) in [
            ("google", "google-generative-ai"),
            ("google-vertex", "google-vertex"),
        ] {
            let model: Model = serde_json::from_value(json!({
                "id": "gemini-3-pro-preview", "name": "Gemini", "provider": provider, "api": api,
                "baseUrl": "https://unused.invalid", "reasoning": true, "input": ["text"],
                "contextWindow": 10000, "maxTokens": 100,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
            }))
            .unwrap();
            let parts = vec![
                json!({"text": "First.", "thoughtSignature": "c2lnQQ=="}),
                json!({"text": "Second.", "thoughtSignature": "c2lnQg=="}),
                json!({"text": "Unsigned."}),
                json!({"text": "", "thoughtSignature": "c2lnQw=="}),
                json!({"thought": true, "text": "", "thoughtSignature": "c2lnRA=="}),
            ];
            let mut state = GoogleStreamState::new();
            let mut output = initial_assistant_message(api, provider, &model.id);
            let (writer, _stream) = create_assistant_message_event_stream();
            for part in &parts {
                state
                    .handle_chunk(
                        &json!({"candidates": [{"content": {"parts": [part]}}]}),
                        &model,
                        &mut output,
                        &writer,
                    )
                    .unwrap();
            }
            state.finish(&output, &writer);
            let replay = convert_messages(
                &model,
                &Context {
                    system_prompt: None,
                    messages: vec![Message::Assistant(output)],
                    tools: None,
                },
            );
            assert_eq!(
                replay,
                vec![json!({"role": "model", "parts": parts})],
                "{provider}"
            );
        }
    }

    /// Discussion #4455: Google lists tool-use tokens separately from `promptTokenCount` (inside
    /// `totalTokenCount` only); they are input tokens fed back as tool results.
    #[test]
    fn tool_use_prompt_tokens_count_as_input() {
        let model: Model = serde_json::from_value(json!({
            "id": "gemini-3-pro-preview", "name": "Gemini", "provider": "google",
            "api": "google-generative-ai", "baseUrl": "https://unused.invalid",
            "reasoning": true, "input": ["text"], "contextWindow": 10000, "maxTokens": 100,
            "cost": {"input": 2, "output": 1, "cacheRead": 0, "cacheWrite": 0}
        }))
        .unwrap();
        let (writer, _stream) = create_assistant_message_event_stream();
        let mut state = GoogleStreamState::new();
        let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);

        // A published Gemini usage sample: 149 = 70 prompt + 79 tool-use input tokens.
        state
            .handle_chunk(
                &json!({
                    "candidates": [],
                    "usageMetadata": {
                        "promptTokenCount": 70,
                        "candidatesTokenCount": 53,
                        "thoughtsTokenCount": 199,
                        "toolUsePromptTokenCount": 79,
                        "totalTokenCount": 401
                    }
                }),
                &model,
                &mut output,
                &writer,
            )
            .unwrap();
        assert_eq!(
            (
                output.usage.input,
                output.usage.output,
                output.usage.total_tokens
            ),
            (149, 252, 401)
        );
        assert!((output.usage.cost.input.as_f64() - 0.000_298).abs() < 1e-12);

        // Cache hits still leave ordinary input only, with tool-use tokens added on top.
        state
            .handle_chunk(
                &json!({
                    "candidates": [],
                    "usageMetadata": {
                        "promptTokenCount": 70,
                        "candidatesTokenCount": 53,
                        "thoughtsTokenCount": 199,
                        "toolUsePromptTokenCount": 79,
                        "cachedContentTokenCount": 30,
                        "totalTokenCount": 401
                    }
                }),
                &model,
                &mut output,
                &writer,
            )
            .unwrap();
        assert_eq!(output.usage.input, 119);
        assert_eq!(output.usage.cache_read, 30);
    }

    #[test]
    fn prompt_feedback_block_reason_returns_error() {
        let model: Model = serde_json::from_value(json!({
            "id": "gemini-3-pro-preview", "name": "Gemini", "provider": "google",
            "api": "google-generative-ai", "baseUrl": "https://unused.invalid",
            "reasoning": true, "input": ["text"], "contextWindow": 10000, "maxTokens": 100,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        }))
        .unwrap();

        for reason in [
            "PROHIBITED_CONTENT",
            "SAFETY",
            "BLOCKLIST",
            "IMAGE_SAFETY",
            "OTHER",
        ] {
            let (writer, _stream) = create_assistant_message_event_stream();
            let mut state = GoogleStreamState::new();
            let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);

            let err = state
                .handle_chunk(
                    &json!({
                        "responseId": "resp_blocked",
                        "promptFeedback": { "blockReason": reason }
                    }),
                    &model,
                    &mut output,
                    &writer,
                )
                .expect_err("expected prompt block error");
            assert_eq!(err, format!("Gemini blocked the prompt ({reason})"));
            assert_eq!(output.response_id.as_deref(), Some("resp_blocked"));
        }

        // Includes optional blockReasonMessage when present.
        let (writer, _stream) = create_assistant_message_event_stream();
        let mut state = GoogleStreamState::new();
        let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);
        let err = state
            .handle_chunk(
                &json!({
                    "responseId": "resp_msg",
                    "candidates": [],
                    "promptFeedback": {
                        "blockReason": "PROHIBITED_CONTENT",
                        "blockReasonMessage": "Prompt violates usage policy."
                    }
                }),
                &model,
                &mut output,
                &writer,
            )
            .expect_err("expected prompt block error with detail");
        assert_eq!(
            err,
            "Gemini blocked the prompt (PROHIBITED_CONTENT): Prompt violates usage policy."
        );
    }

    #[test]
    fn prompt_feedback_unspecified_or_with_candidate_output_is_ignored() {
        let model: Model = serde_json::from_value(json!({
            "id": "gemini-3-pro-preview", "name": "Gemini", "provider": "google",
            "api": "google-generative-ai", "baseUrl": "https://unused.invalid",
            "reasoning": true, "input": ["text"], "contextWindow": 10000, "maxTokens": 100,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        }))
        .unwrap();

        // BLOCK_REASON_UNSPECIFIED is ignored.
        let (writer, _stream) = create_assistant_message_event_stream();
        let mut state = GoogleStreamState::new();
        let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);
        state
            .handle_chunk(
                &json!({
                    "promptFeedback": { "blockReason": "BLOCK_REASON_UNSPECIFIED" }
                }),
                &model,
                &mut output,
                &writer,
            )
            .unwrap();

        // Candidate text present: do not fail.
        state
            .handle_chunk(
                &json!({
                    "candidates": [{ "content": { "parts": [{ "text": "Hello" }] } }],
                    "promptFeedback": { "blockReason": "OTHER" }
                }),
                &model,
                &mut output,
                &writer,
            )
            .unwrap();
        assert_eq!(output.content.len(), 1);

        // Candidate tool call present: do not fail.
        let (writer, _stream) = create_assistant_message_event_stream();
        let mut state = GoogleStreamState::new();
        let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);
        state
            .handle_chunk(
                &json!({
                    "candidates": [{
                        "content": {
                            "parts": [{ "functionCall": { "name": "bash", "args": {} } }]
                        }
                    }],
                    "promptFeedback": { "blockReason": "SAFETY" }
                }),
                &model,
                &mut output,
                &writer,
            )
            .unwrap();
        assert_eq!(output.content.len(), 1);
    }

    #[test]
    fn tool_calls_promote_only_normal_stop_reason() {
        let model: Model = serde_json::from_value(json!({
            "id": "gemini-3-pro-preview", "name": "Gemini", "provider": "google",
            "api": "google-generative-ai", "baseUrl": "https://unused.invalid",
            "reasoning": false, "input": ["text"], "contextWindow": 10000, "maxTokens": 100,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
        }))
        .unwrap();

        for (finish_reason, expected_stop, expected_raw) in [
            ("STOP", StopReason::ToolUse, None),
            ("MAX_TOKENS", StopReason::Length, None),
            (
                "MALFORMED_FUNCTION_CALL",
                StopReason::Error,
                Some("MALFORMED_FUNCTION_CALL"),
            ),
        ] {
            let (writer, _stream) = create_assistant_message_event_stream();
            let mut state = GoogleStreamState::new();
            let mut output = initial_assistant_message(&model.api, &model.provider, &model.id);
            state
                .handle_chunk(
                    &json!({
                        "candidates": [{
                            "content": {
                                "parts": [{ "functionCall": { "name": "bash", "args": { "cmd": "ls" } } }]
                            },
                            "finishReason": finish_reason
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 10,
                            "candidatesTokenCount": 5,
                            "totalTokenCount": 15
                        }
                    }),
                    &model,
                    &mut output,
                    &writer,
                )
                .unwrap();
            state.verify_completed(&output).expect("saw finishReason");
            assert_eq!(output.stop_reason, expected_stop, "{finish_reason}");
            assert_eq!(
                output.stop_reason_raw.as_deref(),
                expected_raw,
                "{finish_reason}"
            );
            assert_eq!(output.usage.total_tokens, 15, "{finish_reason}");
        }
    }
}
