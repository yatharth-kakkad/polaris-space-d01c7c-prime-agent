//! `OpenAI` Responses API streaming provider: session-affinity headers, prompt-cache retention,
//! reasoning params with encrypted-content include, service-tier pricing, and the shared Responses
//! stream processor.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::env_api_keys::get_env_api_key;
use crate::event_stream::{
    create_assistant_message_event_stream, AssistantMessageEvent, AssistantMessageEventStream,
    AssistantMessageEventWriter,
};
use crate::models::{clamp_thinking_level, supports_thinking};
use crate::providers::openai_responses_shared::{
    apply_service_tier_pricing, convert_responses_messages, convert_responses_tools,
    ConvertResponsesMessagesOptions, ConvertResponsesToolsOptions, ReasoningSummary,
    ResponsesStreamHooks, OPENAI_TOOL_CALL_PROVIDERS,
};
use crate::providers::openai_responses_stream::{ResponseProgress, ToolFinality};
use crate::providers::simple_options::build_base_options;
use crate::registry::Provider;
use crate::types::{
    done_reason, error_reason, AssistantContent, AssistantMessage, CacheRetention, Context, Model,
    ModelExt, ModelThinkingLevel, ServiceTier, SimpleStreamOptions, StopReason, StreamOptions,
    Usage,
};
use crate::utils_inner::diagnostics::{
    append_assistant_message_diagnostic, create_assistant_message_diagnostic, now_ms,
};
use crate::utils_inner::http::{send, HttpResponse, RequestOptions};
use crate::utils_inner::json_parse::{parse_json_with_repair, parse_streaming_json};
use crate::utils_inner::sse::SseDecoder;
use crate::utils_inner::stream_failure::{
    format_stream_failure_message, record_stream_failure, stream_failure_from_stop_reason,
    ProviderError,
};

pub const API_OPENAI_RESPONSES: &str = "openai-responses";

fn resolve_cache_retention(cache_retention: Option<CacheRetention>) -> CacheRetention {
    if let Some(retention) = cache_retention {
        return retention;
    }
    if std::env::var("PI_CACHE_RETENTION").as_deref() == Ok("long") {
        return CacheRetention::Long;
    }
    CacheRetention::Short
}

/// Resolved compat (`Required<OpenAIResponsesCompat>`).
pub struct ResolvedResponsesCompat {
    pub send_session_id_header: bool,
    pub supports_long_cache_retention: bool,
}

pub fn get_responses_compat(model: &Model) -> ResolvedResponsesCompat {
    // TS reads the responses compat directly: the wire object cannot tag its shape, and a
    // shared-key-only object still decodes — every field is optional and unknown keys are ignored,
    // so the responses view of any compat object is lossless for this API.
    let compat = model.compat.as_ref().and_then(|compat| {
        serde_json::from_value::<pa_types::ai::OpenAiResponsesCompat>(compat.raw.clone().into())
            .ok()
    });
    ResolvedResponsesCompat {
        send_session_id_header: compat
            .as_ref()
            .and_then(|c| c.send_session_id_header)
            .unwrap_or(true),
        supports_long_cache_retention: compat
            .as_ref()
            .and_then(|c| c.supports_long_cache_retention)
            .unwrap_or(true),
    }
}

fn get_prompt_cache_retention(
    compat: &ResolvedResponsesCompat,
    cache_retention: CacheRetention,
) -> Option<&'static str> {
    if cache_retention == CacheRetention::Long && compat.supports_long_cache_retention {
        Some("24h")
    } else {
        None
    }
}

/// Provider-native options.
#[derive(Clone, Default)]
pub struct OpenAIResponsesOptions {
    pub base: StreamOptions,
    pub reasoning_effort: Option<ModelThinkingLevel>,
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Overrides `base.service_tier` when set.
    pub service_tier: Option<ServiceTier>,
}

impl OpenAIResponsesOptions {
    pub fn from_base(base: StreamOptions) -> Self {
        Self {
            base,
            reasoning_effort: None,
            reasoning_summary: None,
            service_tier: None,
        }
    }
}

fn resolve_request_service_tier(
    model: &Model,
    options: &OpenAIResponsesOptions,
) -> Option<ServiceTier> {
    // GitHub Copilot rejects the service_tier FIELD itself (400) for every value.
    if model.provider == "github-copilot" {
        return None;
    }
    options.service_tier.or(options.base.service_tier)
}

pub fn stream_openai_responses(
    model: &Model,
    context: &Context,
    options: Option<&OpenAIResponsesOptions>,
) -> AssistantMessageEventStream {
    let options = options.cloned();
    let model = model.clone();
    let context = context.clone();
    let (writer, reader) = create_assistant_message_event_stream();

    tokio::spawn(async move {
        let mut output = AssistantMessage {
            content: Vec::new(),
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_reason_raw: None,
            error_message: None,
            timestamp: now_ms(),
            rest: Map::default(),
        };

        let result = run_stream(&model, &context, options.as_ref(), &mut output, &writer).await;
        match result {
            Ok(()) => {
                writer.push(AssistantMessageEvent::Done {
                    reason: done_reason(output.stop_reason),
                    message: output,
                });
                writer.end(None);
            }
            Err(error) => {
                output.stop_reason = if error == ProviderError::Aborted {
                    StopReason::Aborted
                } else {
                    StopReason::Error
                };
                output.error_message = Some(format_stream_failure_message(&error));
                record_stream_failure(
                    (&model.provider, &model.id, &model.api),
                    &mut output,
                    &error,
                );
                writer.push(AssistantMessageEvent::Error {
                    reason: error_reason(output.stop_reason),
                    error: output.clone(),
                });
                writer.end(Some(output));
            }
        }
    });

    reader
}

fn build_headers(
    model: &Model,
    api_key: &str,
    options: &OpenAIResponsesOptions,
    cache_session_id: Option<&str>,
) -> Vec<(String, String)> {
    let compat = get_responses_compat(model);
    // The default Authorization goes in first so model and caller headers replace it (header names
    // compare case-insensitively) instead of shipping a second Authorization alongside theirs.
    let mut headers: Vec<(String, String)> =
        vec![("Authorization".into(), format!("Bearer {api_key}"))];
    for (name, value) in model.headers.iter().flatten() {
        headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    if let Some(cache_session_id) = cache_session_id {
        if compat.send_session_id_header {
            headers.push(("session_id".into(), cache_session_id.to_string()));
        }
        headers.push(("x-client-request-id".into(), cache_session_id.to_string()));
    }
    if let Some(options_headers) = &options.base.headers {
        for (name, value) in options_headers {
            headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
            headers.push((name.clone(), value.clone()));
        }
    }
    crate::providers::opencode_headers::apply(
        &mut headers,
        &model.provider,
        options.base.session_id.as_deref(),
    );
    headers
}

fn build_params(model: &Model, context: &Context, options: &OpenAIResponsesOptions) -> Value {
    let messages = convert_responses_messages(
        model,
        context,
        &OPENAI_TOOL_CALL_PROVIDERS,
        ConvertResponsesMessagesOptions::include_system_prompt(),
    );

    let cache_retention = resolve_cache_retention(options.base.cache_retention);
    let compat = get_responses_compat(model);
    let mut params = Map::new();
    params.insert("model".into(), json!(model.id));
    params.insert("input".into(), json!(messages));
    params.insert("stream".into(), json!(true));
    if cache_retention != CacheRetention::None {
        if let Some(session_id) = &options.base.session_id {
            params.insert("prompt_cache_key".into(), json!(session_id));
        }
    }
    if let Some(retention) = get_prompt_cache_retention(&compat, cache_retention) {
        params.insert("prompt_cache_retention".into(), json!(retention));
    }
    params.insert("store".into(), json!(false));

    if let Some(max_tokens) = options.base.max_tokens {
        params.insert("max_output_tokens".into(), json!(max_tokens));
    }
    if let Some(temperature) = options.base.temperature {
        params.insert("temperature".into(), json!(temperature));
    }
    if let Some(service_tier) = resolve_request_service_tier(model, options) {
        params.insert(
            "service_tier".into(),
            serde_json::to_value(service_tier).unwrap_or(Value::Null),
        );
    }
    if let Some(tools) = &context.tools {
        if !tools.is_empty() {
            params.insert(
                "tools".into(),
                json!(convert_responses_tools(
                    tools,
                    ConvertResponsesToolsOptions { strict: None }
                )),
            );
        }
    }
    if supports_thinking(model) {
        if options.reasoning_effort.is_some() || options.reasoning_summary.is_some() {
            let effort = match options.reasoning_effort {
                Some(effort) => model
                    .thinking_level_map_value(effort)
                    .and_then(Option::<&String>::cloned)
                    .unwrap_or_else(|| effort.wire_name().to_string()),
                None => "medium".to_string(),
            };
            let summary = options.reasoning_summary.map_or(
                "auto",
                super::openai_responses_hooks::ReasoningSummary::as_str,
            );
            params.insert(
                "reasoning".into(),
                json!({ "effort": effort, "summary": summary }),
            );
            params.insert("include".into(), json!(["reasoning.encrypted_content"]));
        } else if model.provider != "github-copilot" {
            let off_null = model
                .thinking_level_map_value(ModelThinkingLevel::Off)
                .is_some_and(|value| value.is_none());
            if !off_null {
                let off_value = model
                    .thinking_level_map_value(ModelThinkingLevel::Off)
                    .and_then(Option::<&String>::cloned)
                    .unwrap_or_else(|| "none".to_string());
                params.insert("reasoning".into(), json!({ "effort": off_value }));
            }
        }
        if model.provider == "xai" {
            params.insert("include".into(), json!(["reasoning.encrypted_content"]));
        }
    }

    Value::Object(params)
}

// Long by design: mirrors the provider's stream shape.
#[allow(clippy::too_many_lines)]
async fn run_stream(
    model: &Model,
    context: &Context,
    options: Option<&OpenAIResponsesOptions>,
    output: &mut AssistantMessage,
    writer: &AssistantMessageEventWriter,
) -> Result<(), ProviderError> {
    let options = options.cloned().unwrap_or_default();
    let api_key = options
        .base
        .api_key
        .clone()
        .or_else(|| get_env_api_key(&model.provider))
        .unwrap_or_default();
    let cache_retention = resolve_cache_retention(options.base.cache_retention);
    let cache_session_id = if cache_retention == CacheRetention::None {
        None
    } else {
        options.base.session_id.clone()
    };

    let mut params = build_params(model, context, &options);
    if let Some(on_payload) = &options.base.on_payload {
        if let Some(next) = on_payload(params.clone(), model) {
            params = next;
        }
    }

    let url = format!("{}/responses", model.base_url.trim_end_matches('/'));
    let headers = build_headers(model, &api_key, &options, cache_session_id.as_deref());
    let mut response: HttpResponse = send(RequestOptions {
        method: reqwest::Method::POST,
        url,
        headers,
        body: Some(params.to_string()),
        signal: options.base.signal.clone(),
        timeout_ms: options.base.timeout_ms,
        connection: crate::utils_inner::stream_failure::ConnectionErrorProfile::Sdk,
        transport: crate::utils_inner::http::Transport::Http1,
    })
    .await?;

    if let Some(on_response) = &options.base.on_response {
        on_response(
            crate::types::ProviderResponse {
                status: response.status,
                headers: response.headers.clone().into_iter().collect(),
            },
            model,
        );
    }
    let request_id = response.headers.get("x-request-id").cloned();

    if response.status >= 400 {
        let body = response.read_all_text().await.unwrap_or_default();
        return Err(ProviderError::from_http_status_body(
            response.status,
            &body,
            response.headers.clone(),
        ));
    }

    writer.push(AssistantMessageEvent::Start {
        partial: output.clone(),
    });

    let model_id = model.id.clone();
    let hooks = ResponsesStreamHooks {
        request_service_tier: resolve_request_service_tier(model, &options),
        resolve_service_tier: None,
        apply_service_tier_pricing: Some(Box::new(move |usage, service_tier| {
            apply_service_tier_pricing(usage, service_tier.as_deref(), &model_id);
        })),
    };

    let malformed = |reason| {
        ProviderError::StreamFailure(stream_failure_from_stop_reason(
            Some(reason),
            request_id.as_deref(),
        ))
    };
    let mut final_tools = HashMap::new();
    let stream_result: Result<Value, ProviderError>;
    {
        let mut processor =
            crate::providers::openai_responses_shared::ResponsesStreamProcessor::new(
                model, output, writer, hooks,
            );
        // The TS try/catch encloses the streaming section and the abort and stop-reason checks; the
        // catch settles partial tool calls before the error event carries the message.
        stream_result = async {
            let mut decoder = SseDecoder::new();
            let mut saw_tool = false;
            let mut reasoning_open = false;
            let mut fragment_wait = Duration::ZERO;
            let terminal = 'body: loop {
                let chunk = response.next_text().await?;
                let mut pending_bytes = decoder.pending_data_bytes();
                let events = match chunk.as_deref() {
                    Some(text) => decoder.push_text(text),
                    None => decoder.finish(),
                };
                // Restore provisional credit at the frame boundary. Only a
                // meaningful event below will clear that wait permanently.
                if !events.is_empty() {
                    pending_bytes = 0;
                    if let Some(waited) = &mut response.progress_wait {
                        *waited = waited.saturating_add(std::mem::take(&mut fragment_wait));
                    }
                }
                for sse in events {
                    let data = sse.data.trim();
                    if data.is_empty() {
                        continue;
                    }
                    if data == "[DONE]" {
                        // A transport terminator is not a successful Responses terminal.
                        break 'body Value::Null;
                    }
                    let event = if let Ok(event) = parse_json_with_repair(data) {
                        event
                    } else {
                        let preview = parse_streaming_json(Some(data));
                        if matches!(
                            preview["type"].as_str(),
                            Some(
                                "response.completed"
                                    | "response.incomplete"
                                    | "response.output_item.done"
                                    | "response.function_call_arguments.done"
                            )
                        ) {
                            return Err(malformed("malformed_response"));
                        }
                        preview
                    };
                    // An output index routes a frame; it cannot override a call's identity.
                    let index = event.get("output_index");
                    let conflict = match event["type"].as_str() {
                        Some(
                            "response.function_call_arguments.delta"
                            | "response.function_call_arguments.done",
                        ) => processor.conflicts_with_tool(index, &event, "item_id"),
                        Some("response.output_item.done")
                            if event["item"]["type"] == "function_call" =>
                        {
                            processor.conflicts_with_tool(index, &event["item"], "id")
                        }
                        _ => false,
                    };
                    if conflict {
                        return Err(malformed("malformed_tool_call"));
                    }
                    match processor.handle_event(&event)? {
                        ResponseProgress::Terminal => break 'body event,
                        ResponseProgress::ToolPreview(index) => {
                            saw_tool = true;
                            final_tools.remove(&index);
                        }
                        ResponseProgress::ToolFinal(index, finality) => {
                            saw_tool = true;
                            if final_tools.insert(index, finality) == Some(finality) {
                                continue;
                            }
                        }
                        ResponseProgress::IncompleteTool(index) => {
                            final_tools.remove(&index);
                            continue;
                        }
                        ResponseProgress::Reasoning { open } => reasoning_open = open,
                        ResponseProgress::Output => {}
                        ResponseProgress::Ignored => continue,
                    }
                    // Opaque reasoning can overlap a tool. Only the last closed
                    // reasoning slot resumes the tool's progress requirement.
                    response.progress_wait =
                        (saw_tool && !reasoning_open).then_some(Duration::ZERO);
                }
                // A read can also start the next frame. Allow growing data to
                // span many reads, but never revive an expired wait after a ping.
                if decoder.pending_data_bytes() > pending_bytes
                    && !response.remaining_idle_time().is_zero()
                {
                    if let Some(waited) = &mut response.progress_wait {
                        fragment_wait = fragment_wait.saturating_add(std::mem::take(waited));
                    }
                }
                if chunk.is_none() {
                    break Value::Null;
                }
            };
            if options
                .base
                .signal
                .as_ref()
                .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            {
                return Err(ProviderError::Aborted);
            }
            processor.finish()?;
            if matches!(
                processor.stop_reason(),
                StopReason::Aborted | StopReason::Error
            ) {
                return Err(ProviderError::StreamFailure(
                    stream_failure_from_stop_reason(
                        processor.stop_reason_raw(),
                        request_id.as_deref(),
                    ),
                ));
            }
            Ok(terminal)
        }
        .await;
        if stream_result.is_err() {
            processor.settle_partial_tool_calls();
        }
    }

    let terminal = stream_result?;
    let response = &terminal["response"];
    if !response.is_object()
        || matches!(response["status"].as_str(), Some("queued" | "in_progress"))
    {
        return Err(malformed("malformed_response"));
    }
    if terminal["type"] == "response.incomplete" {
        output.stop_reason = StopReason::Length;
    }

    // Never hydrate two streamed calls from one terminal item, or pick one
    // of several conflicting final items. Item IDs and terminal call IDs can
    // be omitted, but a shared item ID cannot name different calls.
    let mut terminal_tools = HashMap::new();
    let mut terminal_item_ids = HashMap::new();
    for item in response["output"].as_array().into_iter().flatten() {
        if item["type"] != "function_call" {
            continue;
        }
        let call_id = item["call_id"].as_str().unwrap_or_default();
        let item_id = item["id"].as_str().unwrap_or_default();
        if (!call_id.is_empty() && terminal_tools.insert(call_id, item).is_some())
            || (!item_id.is_empty() && terminal_item_ids.insert(item_id, call_id).is_some())
        {
            return Err(malformed("malformed_tool_call"));
        }
    }
    let mut item_ids = HashSet::new();
    let mut call_ids = HashSet::new();
    for block in &output.content {
        let AssistantContent::ToolCall(call) = block else {
            continue;
        };
        let Some((call_id, item_id)) = call.id.split_once('|') else {
            continue;
        };
        if (!call_id.is_empty() && !call_ids.insert(call_id))
            || (!item_id.is_empty() && !item_ids.insert(item_id))
            || (!call_id.is_empty()
                && terminal_item_ids
                    .get(item_id)
                    .is_some_and(|terminal_call_id| {
                        !terminal_call_id.is_empty() && *terminal_call_id != call_id
                    }))
        {
            return Err(malformed("malformed_tool_call"));
        }
    }

    // Length still dispatches tool calls. A syntactically valid delta is only
    // a preview: require a finished item, or final arguments on a complete turn.
    let incomplete = output.stop_reason == StopReason::Length;
    let before = output.content.len();
    let mut index = 0usize;
    output.content.retain_mut(|block| {
        let finality = final_tools.get(&index);
        index += 1;
        let AssistantContent::ToolCall(call) = block else {
            return true;
        };
        let finalized = match finality {
            Some(ToolFinality::Item) => true,
            Some(ToolFinality::Arguments) => !incomplete,
            None => false,
        };
        // Some compatible providers put the final arguments only in response.output.
        let Some((call_id, item_id)) = call.id.split_once('|') else {
            return false;
        };
        if call_id.is_empty() {
            return false;
        }
        let Some(item) = terminal_tools.get(call_id) else {
            return finalized;
        };
        if item
            .get("status")
            .is_some_and(|status| status != "completed")
            || (incomplete && !finalized && item["status"] != "completed")
            || item
                .get("name")
                .is_some_and(|name| name != call.name.as_str())
            || (!item_id.is_empty() && item.get("id").is_some_and(|id| id != item_id))
        {
            return false;
        }
        let Some(text) = item["arguments"].as_str().filter(|text| !text.is_empty()) else {
            return finalized;
        };
        let Ok(Value::Object(arguments)) = serde_json::from_str(text) else {
            return false;
        };
        // Terminal output may complete a preview, but not replace validated arguments.
        if finality.is_some() {
            return arguments == call.arguments;
        }
        call.arguments = arguments;
        true
    });
    let discarded = before - output.content.len();
    if discarded > 0 {
        if !incomplete {
            return Err(malformed("malformed_tool_call"));
        }
        append_assistant_message_diagnostic(
            output,
            create_assistant_message_diagnostic(
                "incomplete_tool_call",
                /*error*/ None,
                Some(json!({"discarded": discarded})),
            ),
        );
    }

    Ok(())
}

pub fn stream_simple_openai_responses(
    model: &Model,
    context: &Context,
    options: Option<&SimpleStreamOptions>,
) -> AssistantMessageEventStream {
    let api_key = options
        .and_then(|options| options.base.api_key.clone())
        .or_else(|| get_env_api_key(&model.provider));
    let Some(api_key) = api_key else {
        let (writer, reader) = create_assistant_message_event_stream();
        let message = AssistantMessage {
            content: Vec::new(),
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::default(),
            stop_reason: StopReason::Error,
            stop_reason_raw: None,
            error_message: Some(format!("No API key for provider: {}", model.provider)),
            timestamp: now_ms(),
            rest: Map::default(),
        };
        writer.push(AssistantMessageEvent::Error {
            reason: crate::types::ErrorStopReason::Error,
            error: message.clone(),
        });
        writer.end(Some(message));
        return reader;
    };
    let base = build_base_options(model, options, Some(&api_key));
    let clamped_reasoning = options
        .and_then(|options| options.reasoning)
        .map(|reasoning| clamp_thinking_level(model, reasoning));
    let reasoning_effort = clamped_reasoning.filter(|level| *level != ModelThinkingLevel::Off);
    let stream_options = OpenAIResponsesOptions {
        base,
        reasoning_effort,
        reasoning_summary: None,
        service_tier: None,
    };
    stream_openai_responses(model, context, Some(&stream_options))
}

/// Registry provider for the `openai-responses` API.
pub struct OpenAIResponsesProvider;

impl Provider for OpenAIResponsesProvider {
    fn api(&self) -> &str {
        API_OPENAI_RESPONSES
    }

    fn stream(
        &self,
        model: &Model,
        context: &Context,
        options: Option<&StreamOptions>,
    ) -> AssistantMessageEventStream {
        let options = options.map(|base| OpenAIResponsesOptions::from_base(base.clone()));
        stream_openai_responses(model, context, options.as_ref())
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: &Context,
        options: Option<&SimpleStreamOptions>,
    ) -> AssistantMessageEventStream {
        stream_simple_openai_responses(model, context, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;
    use tokio::time::timeout;

    /// A responses-served model with a wire `compat` object (the whole model need not be
    /// responses-shaped for the compat resolution).
    // Test-only helper; adapting its signature and call sites would churn test fixtures.
    #[allow(clippy::needless_pass_by_value)]
    fn compat_model(raw: serde_json::Value) -> Model {
        serde_json::from_value(serde_json::json!({
            "id": "m", "name": "m", "api": "openai-responses", "provider": "xai",
            "baseUrl": "https://api.x.ai/v1", "reasoning": true, "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 1000, "maxTokens": 100,
            "compat": raw,
        }))
        .unwrap()
    }

    // No Content-Length or EOF: keep the body open until the provider settles.
    async fn held_open_stream(
        idle_ms: u64,
    ) -> (AssistantMessageEventStream, tokio::net::TcpStream) {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut model = compat_model(json!({}));
        model.base_url = format!("http://{}", listener.local_addr().unwrap());
        model.provider = "openai".into();
        let options = SimpleStreamOptions::from_base(StreamOptions {
            api_key: Some("test".into()),
            signal: Some(tokio_util::sync::CancellationToken::new()),
            timeout_ms: Some(idle_ms),
            ..Default::default()
        });
        let mut stream =
            stream_simple_openai_responses(&model, &Context::default(), Some(&options));
        let socket = timeout(Duration::from_secs(5), async {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert_ne!(socket.read(&mut [0; 1024]).await.unwrap(), 0);
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                .await
                .unwrap();
            assert!(matches!(
                stream.next_event().await,
                Some(AssistantMessageEvent::Start { .. })
            ));
            socket
        })
        .await
        .expect("loopback request and response headers");
        (stream, socket)
    }

    #[tokio::test]
    async fn held_open_body_ends_at_the_responses_terminal_frame() {
        for (frame, reason, failure) in [
            (
                r#"{"type":"response.completed","response":{"status":"completed"}}"#,
                StopReason::Stop,
                None,
            ),
            (
                r#"{"type":"response.incomplete","response":{"status":"incomplete"}}"#,
                StopReason::Length,
                None,
            ),
            ("[DONE]", StopReason::Error, Some("stream_drop")),
        ] {
            let (stream, mut socket) = held_open_stream(30_000).await;
            socket
                .write_all(format!("data: {frame}\n\n").as_bytes())
                .await
                .unwrap();
            let output = timeout(Duration::from_secs(3), stream.result())
                .await
                .expect("the protocol ended; do not wait for HTTP EOF");
            let kind = output
                .diagnostics
                .as_ref()
                .and_then(|items| items.first())
                .and_then(|item| item.details.as_ref())
                .and_then(|details| details.get("kind"))
                .and_then(Value::as_str);
            assert_eq!((output.stop_reason, kind), (reason, failure));
        }
    }

    async fn held_tool_stream(
        reasoning: &[Value],
    ) -> (AssistantMessageEventStream, tokio::net::TcpStream) {
        let (mut stream, mut socket) = held_open_stream(500).await;
        let tool = json!({"type":"function_call", "id":"fc", "call_id":"call", "name":"example"});
        for (index, item) in reasoning.iter().chain([&tool]).enumerate() {
            let added =
                json!({"type":"response.output_item.added", "output_index":index, "item":item});
            socket
                .write_all(format!("data: {added}\n\n").as_bytes())
                .await
                .unwrap();
            assert!(matches!(
                timeout(Duration::from_secs(3), stream.next_event()).await,
                Ok(Some(
                    AssistantMessageEvent::ThinkingStart { .. }
                        | AssistantMessageEvent::ToolcallStart { .. }
                ))
            ));
        }
        (stream, socket)
    }

    #[tokio::test]
    async fn held_open_body_requires_progress_during_a_tool_call() {
        let (stream, mut socket) = held_tool_stream(&[]).await;
        // Valid deltas span longer than the idle interval. Then only ignored
        // frames and empty argument deltas arrive; none may renew that interval.
        let mut deltas = [r#"{"part":""#, "a", "b", "c", "d", "e", "f", "g", "h"].into_iter();
        let mut packets = tokio::time::interval(Duration::from_millis(100));
        let result = stream.result();
        tokio::pin!(result);
        let output = timeout(Duration::from_secs(4), async {
            loop {
                tokio::select! {
                    biased;
                    output = &mut result => break output,
                    _ = packets.tick() => {
                        let delta = deltas.next().unwrap_or_default();
                        let event = json!({"type":"response.function_call_arguments.delta",
                            "output_index": 0, "delta": delta});
                        let packet = format!(": keepalive\n\ndata: {{\"type\":\"ping\"}}\n\ndata: {event}\n\n");
                        socket.write_all(packet.as_bytes()).await.unwrap();
                    }
                }
            }
        })
        .await
        .expect("heartbeats must not keep a partial tool call pending");
        let [crate::types::AssistantContent::ToolCall(call)] = output.content.as_slice() else {
            panic!("expected one partial tool call");
        };
        assert_eq!(output.stop_reason, StopReason::Error);
        assert_eq!(output.error_message.as_deref(), Some("Request timed out."));
        assert_eq!(call.arguments["part"], "abcdefgh");
    }

    #[tokio::test]
    async fn tool_progress_wait_resumes_only_after_the_last_reasoning_item() {
        let reasoning = [
            json!({"type":"reasoning","id":"r0"}),
            json!({"type":"reasoning","id":"r1"}),
        ];
        let (mut stream, mut socket) = held_tool_stream(&reasoning).await;
        let mut packets = tokio::time::interval(Duration::from_millis(100));
        for (index, item) in reasoning.iter().enumerate() {
            let done =
                json!({"type":"response.output_item.done", "output_index":index, "item":item});
            socket
                .write_all(format!("data: {done}\n\n").as_bytes())
                .await
                .unwrap();
            assert!(matches!(
                timeout(Duration::from_secs(3), stream.next_event()).await,
                Ok(Some(AssistantMessageEvent::ThinkingEnd { .. }))
            ));
            if index == 0 {
                for _ in 0..9 {
                    tokio::select! {
                        biased;
                        early = stream.next_event() => panic!("still reasoning: {early:?}"),
                        _ = packets.tick() => socket.write_all(b": ping\n\n").await.unwrap(),
                    }
                }
            }
        }
        // A fragmented comment is not a fragmented data field.
        let output = timeout(Duration::from_secs(3), async {
            let result = stream.result();
            tokio::pin!(result);
            loop {
                tokio::select! {
                    biased;
                    output = &mut result => break output,
                    _ = packets.tick() => socket.write_all(b": ping").await.unwrap(),
                }
            }
        })
        .await
        .expect("the tool deadline must resume");
        assert_eq!(output.error_message.as_deref(), Some("Request timed out."));
    }

    #[tokio::test]
    async fn tool_progress_wait_allows_a_fragmented_data_field() {
        let (mut stream, mut socket) = held_tool_stream(&[]).await;
        let done = json!({"type":"response.function_call_arguments.done", "output_index":0,
            "arguments":r#"{"part":"abcdefgh"}"#});
        let mut packets = tokio::time::interval(Duration::from_millis(100));
        for chunk in format!("data: {done}\n\n").as_bytes().chunks(10) {
            tokio::select! {
                biased;
                early = stream.next_event() => panic!("still receiving data: {early:?}"),
                _ = packets.tick() => socket.write_all(chunk).await.unwrap(),
            }
        }
        let terminal = json!({"type":"response.completed","response":{"status":"completed"}});
        socket
            .write_all(format!("data: {terminal}\n\n").as_bytes())
            .await
            .unwrap();
        let output = timeout(Duration::from_secs(3), stream.result())
            .await
            .unwrap();
        assert_eq!(output.stop_reason, StopReason::ToolUse);
        assert_eq!(
            json!(output.content)[0]["arguments"],
            json!({"part":"abcdefgh"})
        );
    }

    // EOF isolates the safety checks from the held-body timing regression.
    async fn response_with_eof(events: &[Value]) -> AssistantMessage {
        use std::fmt::Write;

        let (stream, mut socket) = held_open_stream(30_000).await;
        let mut body = String::new();
        for event in events {
            writeln!(body, "data: {event}\n").unwrap();
        }
        socket.write_all(body.as_bytes()).await.unwrap();
        socket.shutdown().await.unwrap();
        timeout(Duration::from_secs(3), stream.result())
            .await
            .expect("response with EOF")
    }

    #[tokio::test]
    async fn duplicate_tool_identities_cannot_authorize_a_call() {
        let added = json!({"type":"response.output_item.added", "output_index":0,
            "item":{"type":"function_call", "id":"fc", "call_id":"c", "name":"example"}});
        let mut finished = added["item"].clone();
        finished["arguments"] = json!(r#"{"part":1}"#);
        for (starts, finals) in [(2, 1), (1, 2)] {
            let mut events = vec![added.clone(); starts];
            events.push(
                json!({"type":"response.completed", "response":{"status":"completed",
                "output":vec![finished.clone(); finals]}}),
            );
            assert_eq!(
                response_with_eof(&events).await.stop_reason,
                StopReason::Error
            );
        }
    }

    #[tokio::test]
    async fn conflicting_streamed_tool_identity_cannot_authorize_a_call() {
        let call = json!({"type":"function_call", "id":"fc", "call_id":"c", "name":"example"});
        let events = [
            json!({"type":"response.output_item.added", "output_index":0, "item":call}),
            json!({"type":"response.function_call_arguments.delta", "output_index":0,
                "item_id":"fc", "delta":"{}"}),
            json!({"type":"response.function_call_arguments.done", "output_index":0,
                "item_id":"fc", "name":"example", "arguments":"{}"}),
            json!({"type":"response.output_item.done", "output_index":0, "item":call}),
            json!({"type":"response.completed", "response":{"status":"completed", "output":[call]}}),
        ];
        assert_eq!(
            response_with_eof(&events).await.stop_reason,
            StopReason::ToolUse
        );
        for (index, path) in [
            (1, "/item_id"),
            (2, "/item_id"),
            (2, "/name"),
            (3, "/item/id"),
            (3, "/item/call_id"),
            (3, "/item/name"),
            (4, "/response/output/0/id"),
            (4, "/response/output/0/call_id"),
        ] {
            let mut conflict = events.clone();
            *conflict[index].pointer_mut(path).unwrap() = json!("other");
            assert_eq!(
                response_with_eof(&conflict).await.stop_reason,
                StopReason::Error,
                "{}",
                conflict[index]
            );
        }
    }

    #[tokio::test]
    async fn terminal_replay_cannot_replace_final_arguments() {
        let call = json!({"type":"function_call", "call_id":"c", "name":"example"});
        let added = json!({"type":"response.output_item.added", "output_index":0, "item":call});
        let mut finished = call.clone();
        finished["arguments"] = json!(r#"{"part":1}"#);
        for done in [
            json!({"type":"response.output_item.done", "output_index":0, "item":finished}),
            json!({"type":"response.function_call_arguments.done", "output_index":0,
                "arguments":finished["arguments"]}),
        ] {
            for (arguments, reason) in [
                (r#"{ "part": 1 }"#, StopReason::ToolUse),
                (r#"{"part":2}"#, StopReason::Error),
            ] {
                let mut replay = call.clone();
                replay["arguments"] = json!(arguments);
                let output = response_with_eof(&[
                    added.clone(),
                    done.clone(),
                    json!({"type":"response.completed", "response":{"status":"completed",
                        "output":[replay]}}),
                ])
                .await;
                assert_eq!(output.stop_reason, reason, "{done}: {arguments}");
            }
        }
    }

    #[tokio::test]
    async fn incomplete_response_retains_only_finalized_tool_calls() {
        let finished =
            json!({"type":"function_call", "id":"fc1", "call_id":"c1", "name":"example"});
        let pending = json!({"type":"function_call", "id":"fc2", "call_id":"c2", "name":"example"});
        let output = response_with_eof(&[
            json!({"type":"response.output_item.added", "output_index":0, "item":finished}),
            json!({"type":"response.function_call_arguments.delta", "output_index":0, "delta":"{}"}),
            json!({"type":"response.output_item.done", "output_index":0, "item":finished}),
            json!({"type":"response.output_item.added", "output_index":1, "item":pending}),
            // Even syntactically valid preview arguments are not authorization to execute.
            json!({"type":"response.function_call_arguments.delta", "output_index":1,
                "delta":r#"{"note":"private-preview"}"#}),
            json!({"type":"response.incomplete", "response":{"status":"incomplete",
                "usage":{"output_tokens":17}}}),
        ]).await;
        assert_eq!(
            (output.stop_reason, output.usage.output),
            (StopReason::Length, 17)
        );
        assert_eq!(
            json!(output.content),
            json!([
                {"type":"toolCall", "id":"c1|fc1", "name":"example", "arguments":{}}
            ])
        );
        let diagnostics = output.diagnostics.expect("record discarded tool previews");
        assert_eq!(diagnostics.len(), 1);
        assert!(!json!(diagnostics).to_string().contains("private-preview"));
    }

    #[tokio::test]
    async fn completed_response_requires_final_arguments_not_a_repaired_preview() {
        let call = json!({"type":"function_call", "id":"fc", "call_id":"c", "name":"example"});
        let mut finished = call.clone();
        finished["arguments"] = json!(r#"{"part":"final"}"#);
        for (items, reason) in [
            (json!([]), StopReason::Error),
            (json!([finished]), StopReason::ToolUse),
        ] {
            let output = response_with_eof(&[
                json!({"type":"response.output_item.added", "output_index":0, "item":call}),
                json!({"type":"response.function_call_arguments.delta", "output_index":0,
                    "delta":r#"{"part":"draft"#}),
                json!({"type":"response.completed", "response":{"status":"completed", "output":items}}),
            ]).await;
            assert_eq!(output.stop_reason, reason);
            if reason == StopReason::ToolUse {
                assert_eq!(
                    json!(output.content)[0]["arguments"],
                    json!({"part":"final"})
                );
            }
        }
    }

    /// An explicit Authorization from the model or the caller (a custom provider's `authHeader:
    /// true` puts one in the caller headers) replaces the default bearer header instead of
    /// shipping beside it, whatever the header name's case.
    #[test]
    fn explicit_authorization_replaces_the_default() {
        let authorizations = |model: &Model, caller: Option<&str>| {
            let options = OpenAIResponsesOptions {
                base: StreamOptions {
                    headers: caller.map(|token| {
                        std::collections::HashMap::from([(
                            "authorization".to_string(),
                            format!("Bearer {token}"),
                        )])
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            build_headers(model, "default-key", &options, None)
                .into_iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"))
                .collect::<Vec<_>>()
        };
        let mut model = compat_model(serde_json::json!({}));
        assert_eq!(
            authorizations(&model, None),
            vec![(
                "Authorization".to_string(),
                "Bearer default-key".to_string()
            )]
        );
        assert_eq!(
            authorizations(&model, Some("caller-token")),
            vec![(
                "authorization".to_string(),
                "Bearer caller-token".to_string()
            )]
        );
        model.headers = Some(std::collections::BTreeMap::from([(
            "AUTHORIZATION".to_string(),
            "Bearer model-token".to_string(),
        )]));
        assert_eq!(
            authorizations(&model, None),
            vec![(
                "AUTHORIZATION".to_string(),
                "Bearer model-token".to_string()
            )]
        );
    }

    #[test]
    fn the_shared_key_only_compat_decodes_for_responses_models() {
        // TS `getXaiSubscriptionModel`'s compat carries only `supportsLongCacheRetention: false`;
        // the responses provider reads the responses view directly (the wire object cannot tag its
        // shape).
        let model = compat_model(serde_json::json!({ "supportsLongCacheRetention": false }));
        let compat = get_responses_compat(&model);
        assert!(!compat.supports_long_cache_retention);
        assert!(
            compat.send_session_id_header,
            "the absent header flag defaults on"
        );
    }

    /// A `reasoning: false` model whose map addresses levels (the live catalog's
    /// `gpt-5.3-chat-latest` shape, served over the Responses API) is thinking-capable: the
    /// requested effort reaches the request with the map's value. The flag alone must not veto a
    /// route that declares addressable levels.
    #[test]
    fn a_map_addressable_model_sends_the_reasoning_effort_without_the_flag() {
        let model = serde_json::from_value::<Model>(json!({
            "id": "gpt-5.3-chat-latest", "name": "GPT-5.3 Chat (latest)",
            "api": "openai-responses", "provider": "openai",
            "baseUrl": "https://api.openai.com/v1", "reasoning": false,
            "thinkingLevelMap": { "off": null, "xhigh": "xhigh" }, "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 128_000, "maxTokens": 16_384
        }))
        .unwrap();
        let mut options = OpenAIResponsesOptions::from_base(StreamOptions::default());
        options.reasoning_effort = Some(ModelThinkingLevel::Xhigh);
        let params = build_params(&model, &Context::default(), &options);
        assert_eq!(
            params.get("reasoning"),
            Some(&json!({ "effort": "xhigh", "summary": "auto" }))
        );
    }

    #[tokio::test]
    async fn stream_simple_forwards_service_tier_and_omits_for_github_copilot() {
        let capture = |model: &Model, tier: Option<ServiceTier>| {
            let model = model.clone();
            async move {
                let captured = std::sync::Arc::new(std::sync::Mutex::new(None::<Value>));
                let captured_for_hook = std::sync::Arc::clone(&captured);
                let signal = tokio_util::sync::CancellationToken::new();
                let signal_for_hook = signal.clone();
                let mut options = SimpleStreamOptions::default();
                options.base.api_key = Some("sk-test".to_string());
                options.base.service_tier = tier;
                options.base.signal = Some(signal);
                options.base.on_payload = Some(std::sync::Arc::new(move |payload, _| {
                    *captured_for_hook.lock().unwrap() = Some(payload);
                    signal_for_hook.cancel();
                    None
                }));
                let context = Context {
                    system_prompt: None,
                    messages: vec![crate::types::Message::User(crate::types::UserMessage {
                        content: pa_types::ai::UserContent::Text("hi".to_string()),
                        timestamp: 0,
                        rest: serde_json::Map::new(),
                    })],
                    tools: None,
                };
                let result = stream_simple_openai_responses(&model, &context, Some(&options))
                    .result()
                    .await;
                assert_eq!(result.stop_reason, StopReason::Aborted);
                let payload = captured
                    .lock()
                    .unwrap()
                    .clone()
                    .expect("on_payload captured outgoing JSON");
                payload
            }
        };

        let mut openai_model = compat_model(serde_json::json!({}));
        openai_model.id = "gpt-5.5".to_string();
        openai_model.provider = "openai".to_string();

        assert_eq!(
            capture(&openai_model, Some(ServiceTier::Priority)).await["service_tier"],
            json!("priority")
        );
        assert_eq!(
            capture(&openai_model, Some(ServiceTier::Flex)).await["service_tier"],
            json!("flex")
        );
        assert_eq!(
            capture(&openai_model, Some(ServiceTier::Default)).await["service_tier"],
            json!("default")
        );
        assert!(capture(&openai_model, None)
            .await
            .get("service_tier")
            .is_none());

        let mut copilot_model = openai_model.clone();
        copilot_model.provider = "github-copilot".to_string();
        assert!(capture(&copilot_model, Some(ServiceTier::Priority))
            .await
            .get("service_tier")
            .is_none());
        let copilot_opts = OpenAIResponsesOptions {
            base: StreamOptions {
                service_tier: Some(ServiceTier::Priority),
                ..Default::default()
            },
            service_tier: Some(ServiceTier::Priority),
            ..Default::default()
        };
        assert_eq!(
            resolve_request_service_tier(&copilot_model, &copilot_opts),
            None
        );

        let override_opts = OpenAIResponsesOptions {
            base: StreamOptions {
                service_tier: Some(ServiceTier::Priority),
                ..Default::default()
            },
            service_tier: Some(ServiceTier::Flex),
            ..Default::default()
        };
        assert_eq!(
            resolve_request_service_tier(&openai_model, &override_opts),
            Some(ServiceTier::Flex)
        );
    }
}
