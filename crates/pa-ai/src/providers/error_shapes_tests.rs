//! Provider error shapes, per API, replayed through a local server: every provider surfaces the
//! provider's own message and classifies the failure through `classify_stream_failure` (quota and
//! billing are `payment_required`, never retried), for error frames sent after the 200 and for HTTP
//! error bodies alike.

use std::fmt::Write as _;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::types::{
    AssistantMessage, Context, Model, SimpleStreamOptions, StopReason, StreamOptions,
};

/// Serve one response (`status`, SSE `body`) to the provider's POST, after reading the whole request.
async fn serve(status: u16, body: String) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let read = socket.read(&mut chunk).await.unwrap();
            request.extend_from_slice(&chunk[..read]);
            let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                assert_ne!(read, 0, "request ended before its headers");
                continue;
            };
            let length = String::from_utf8_lossy(&request[..end])
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            if read == 0 || request.len() >= end + 4 + length {
                break;
            }
        }
        let content_type = if status == 200 {
            "text/event-stream"
        } else {
            "application/json"
        };
        let response = format!(
            "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
    });
    addr
}

/// Stream `api` against a server answering `status` with the SSE `frames` (or the raw body for a
/// non-200) and return the final message.
async fn final_message(
    api: &str,
    provider: &str,
    status: u16,
    frames: &[&str],
) -> AssistantMessage {
    let mut body = String::new();
    for frame in frames {
        if status == 200 {
            write!(body, "{frame}\n\n").unwrap();
        } else {
            body.push_str(frame);
        }
    }
    let addr = serve(status, body).await;
    let model: Model = serde_json::from_value(json!({
        "id": "test-model", "name": "Test", "api": api, "provider": provider,
        "baseUrl": format!("http://{addr}"), "reasoning": false, "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 128_000, "maxTokens": 128,
    }))
    .unwrap();
    let context = Context {
        system_prompt: None,
        messages: vec![],
        tools: None,
    };
    let options = SimpleStreamOptions {
        base: StreamOptions {
            api_key: Some("test".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let options = Some(&options);
    let stream = match api {
        "openai-completions" => {
            super::openai_completions::stream_simple_openai_completions(&model, &context, options)
        }
        "anthropic-messages" => {
            super::anthropic::stream_simple_anthropic(&model, &context, options)
        }
        "google-generative-ai" => super::google::stream_simple_google(&model, &context, options),
        "mistral-conversations" => super::mistral::stream_simple_mistral(&model, &context, options),
        "openai-responses" => {
            super::openai_responses::stream_simple_openai_responses(&model, &context, options)
        }
        other => panic!("no test route for {other}"),
    };
    stream.result().await
}

/// The `provider_stream_failure` diagnostic details of a failed message.
fn failure(message: &AssistantMessage) -> Value {
    assert_eq!(
        message.stop_reason,
        StopReason::Error,
        "expected a failure, got {message:?}"
    );
    message
        .diagnostics
        .iter()
        .flatten()
        .find(|diagnostic| diagnostic.type_ == "provider_stream_failure")
        .and_then(|diagnostic| diagnostic.details.clone())
        .map(|details| serde_json::to_value(details).unwrap())
        .expect("a provider_stream_failure diagnostic")
}

const TEXT_CHUNK: &str = r#"data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"#;

#[tokio::test]
#[allow(clippy::too_many_lines, clippy::type_complexity)] // one table of wire fixtures
async fn every_provider_reports_and_classifies_its_own_error_shape() {
    let cases: &[(&str, &str, u16, &[&str], &str, &str)] = &[
        // OpenRouter: a numeric code (an HTTP status) on a chunk after the 200, with the
        // `finish_reason: "error"` stop. Was "Provider finish_reason: error", unclassified.
        (
            "openai-completions",
            "openrouter",
            200,
            &[
                TEXT_CHUNK,
                r#"data: {"id":"c1","object":"chat.completion.chunk","error":{"code":402,"message":"Insufficient credits. Add more using https://openrouter.ai/settings/credits"},"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}"#,
            ],
            "payment_required",
            "Insufficient credits. Add more",
        ),
        // OpenAI-compatible servers (Fireworks, vLLM, LiteLLM, ...): the OpenAI error object as a
        // bare data line, then the connection ends. Was a retried `stream_drop`.
        (
            "openai-completions",
            "fireworks",
            200,
            &[
                r#"data: {"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#,
            ],
            "payment_required",
            "You exceeded your current quota",
        ),
        (
            "openai-completions",
            "fireworks",
            200,
            &[
                TEXT_CHUNK,
                r#"data: {"error":{"message":"Rate limit reached for requests","type":"requests","code":"rate_limit_exceeded"}}"#,
            ],
            "rate_limit",
            "Rate limit reached for requests",
        ),
        // Anthropic: billing and overload `error` events; an error frame without its `event:`
        // line (Anthropic-compatible proxies) was ignored.
        (
            "anthropic-messages",
            "anthropic",
            200,
            &[
                r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":1,"output_tokens":0}}}"#,
                r#"event: error
data: {"type":"error","error":{"type":"billing_error","message":"Your credit balance is too low."}}"#,
            ],
            "payment_required",
            "Your credit balance is too low.",
        ),
        (
            "anthropic-messages",
            "anthropic",
            200,
            &[
                r#"data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            ],
            "overloaded",
            "Overloaded",
        ),
        // Gemini: an error object in the SSE stream (numeric code, canonical `status`). Was
        // ignored: the turn ended as an empty success.
        (
            "google-generative-ai",
            "google",
            200,
            &[
                r#"data: {"candidates":[{"content":{"parts":[{"text":"Hel"}],"role":"model"}}]}"#,
                r#"data: {"error":{"code":503,"message":"The model is overloaded. Please try again later.","status":"UNAVAILABLE"}}"#,
            ],
            "server_error",
            "The model is overloaded",
        ),
        // Gemini prompt block: HTTP 200 SSE chunk with promptFeedback.blockReason and no
        // candidates. Was ignored and finished as an empty stop.
        (
            "google-generative-ai",
            "google",
            200,
            &[
                r#"data: {"responseId":"resp_1","promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}"#,
            ],
            "safety",
            "Gemini blocked the prompt (PROHIBITED_CONTENT)",
        ),
        (
            "google-generative-ai",
            "google",
            200,
            &[
                r#"data: {"responseId":"resp_2","promptFeedback":{"blockReason":"OTHER","blockReasonMessage":"Input rejected by policy"}}"#,
            ],
            "safety",
            "Gemini blocked the prompt (OTHER): Input rejected by policy",
        ),
        // Gemini HTTP 429: the message and status reach the user (was "(ApiError, 429)" only).
        (
            "google-generative-ai",
            "google",
            429,
            &[
                r#"{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"37s"}]}}"#,
            ],
            "rate_limit",
            "(RESOURCE_EXHAUSTED, 429): You exceeded your current quota",
        ),
        // Mistral: the top-level error object in the stream. Was ignored.
        (
            "mistral-conversations",
            "mistral",
            200,
            &[
                r#"data: {"object":"error","message":"Requests rate limit exceeded","type":"rate_limited","param":null,"code":"1300"}"#,
            ],
            "rate_limit",
            "Requests rate limit exceeded",
        ),
        // OpenAI Responses (compat5): nested error event.
        (
            "openai-responses",
            "openai",
            200,
            &[r#"event: error
data: {"type":"error","error":{"type":"insufficient_quota","code":"insufficient_quota","message":"You exceeded your current quota."}}"#],
            "payment_required",
            "Error Code insufficient_quota: You exceeded your current quota.",
        ),
    ];
    for (api, provider, status, frames, kind, text) in cases {
        let message = final_message(api, provider, *status, frames).await;
        let details = failure(&message);
        let error = message.error_message.clone().unwrap_or_default();
        assert_eq!(details["kind"], json!(kind), "{api}/{provider}: {error}");
        assert!(error.contains(text), "{api}/{provider}: {error}");
        assert!(!error.contains("Error Code :"), "{api}/{provider}: {error}");
    }
}

#[tokio::test]
async fn gemini_retry_info_is_the_server_requested_wait() {
    let message = final_message(
        "google-generative-ai",
        "google",
        429,
        &[r#"{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"37s"}]}}"#],
    )
    .await;
    assert_eq!(failure(&message)["retryAfterMs"], json!(37_000));
}

/// Gemini's context overflow reaches the overflow detector (it matches the message text, which
/// was reduced to "(`ApiError`, 400)"), so the turn compacts instead of failing.
#[tokio::test]
async fn gemini_context_overflow_is_detected() {
    let message = final_message(
        "google-generative-ai",
        "google",
        400,
        &[r#"{"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}"#],
    )
    .await;
    assert_eq!(failure(&message)["kind"], json!("invalid_request"));
    assert!(crate::utils_inner::overflow::is_context_overflow(
        &message, None
    ));
}
