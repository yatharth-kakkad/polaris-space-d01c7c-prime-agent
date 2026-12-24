//! The stream-failure unit battery: the classification tables, the retry
//! parsing, and the wire shapes.
use super::*;
use std::collections::HashMap;

#[test]
fn classifies_provider_error_types() {
    assert_eq!(
        classify_stream_failure(Some("refusal"), None),
        StreamFailureKind::Refusal
    );
    assert_eq!(
        classify_stream_failure(Some("SAFETY"), None),
        StreamFailureKind::Safety
    );
    assert_eq!(
        classify_stream_failure(Some("overloaded_error"), None),
        StreamFailureKind::Overloaded
    );
    assert_eq!(
        classify_stream_failure(Some("other"), Some(529)),
        StreamFailureKind::Overloaded
    );
    assert_eq!(
        classify_stream_failure(Some("rate_limit_error"), None),
        StreamFailureKind::RateLimit
    );
    assert_eq!(
        classify_stream_failure(Some("usage_not_included"), None),
        StreamFailureKind::RateLimit
    );
    assert_eq!(
        classify_stream_failure(Some("other"), Some(429)),
        StreamFailureKind::RateLimit
    );
    assert_eq!(
        classify_stream_failure(Some("authentication_error"), None),
        StreamFailureKind::Auth
    );
    assert_eq!(
        classify_stream_failure(Some("forbidden"), None),
        StreamFailureKind::Permission
    );
    assert_eq!(
        classify_stream_failure(Some("invalid_request_error"), None),
        StreamFailureKind::InvalidRequest
    );
    assert_eq!(
        classify_stream_failure(Some("api_error"), None),
        StreamFailureKind::ServerError
    );
    assert_eq!(
        classify_stream_failure(Some("other"), Some(503)),
        StreamFailureKind::ServerError
    );
    assert_eq!(
        classify_stream_failure(Some("weird"), None),
        StreamFailureKind::Unknown
    );
    // A 402 classifies by status, before any body-text pattern: the same wallet drain must not fork
    // on the response body's `error.type` text.
    assert_eq!(
        classify_stream_failure(Some("insufficient_credits"), Some(402)),
        StreamFailureKind::PaymentRequired
    );
    assert_eq!(
        classify_stream_failure(Some("invalid_request_error"), Some(402)),
        StreamFailureKind::PaymentRequired
    );
    assert_eq!(
        classify_stream_failure(None, Some(402)),
        StreamFailureKind::PaymentRequired
    );
    // An exhausted quota is a payment failure even as a 429 or mid-stream.
    for quota in [
        "insufficient_quota",
        "credit_balance_exhausted",
        "billing_hard_limit_reached",
    ] {
        assert_eq!(
            classify_stream_failure(Some(quota), Some(429)),
            StreamFailureKind::PaymentRequired
        );
    }
}

#[test]
fn http_quota_bodies_are_payment_failures_but_message_text_is_not() {
    let quota = ProviderError::from_http_status_body(
        429,
        r#"{"error":{"message":"You exceeded your current quota.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#,
        HashMap::new(),
    );
    assert_eq!(
        extract_stream_failure_info(&quota).kind,
        StreamFailureKind::PaymentRequired
    );
    // Without a structured type, "billing" in free text does not decide: the status does.
    let text =
        ProviderError::from_http_status_body(503, "billing service unavailable", HashMap::new());
    assert_eq!(
        extract_stream_failure_info(&text).kind,
        StreamFailureKind::ServerError
    );
}

#[test]
fn truncates_raw_payload() {
    let long = "x".repeat(2500);
    let truncated = truncate_raw_payload(&long);
    assert_eq!(truncated.chars().count(), 2001);
    assert!(truncated.ends_with('\u{2026}'));
}

#[test]
fn parses_retry_after_headers() {
    let mut headers = std::collections::HashMap::new();
    headers.insert("retry-after-ms".to_string(), "250".to_string());
    assert_eq!(parse_retry_after_ms(&headers), Some(250));
    headers.clear();
    headers.insert("retry-after".to_string(), "3".to_string());
    assert_eq!(parse_retry_after_ms(&headers), Some(3000));
}

/// The connection-failure texts per family, verified against the TS binary. pa-core's
/// `TRANSPORT_DISCLOSURES` prefix-matches these to mark a failure retryable transport.
#[test]
fn connection_error_texts() {
    let aws_http1 = || ConnectionErrorProfile::AwsHttp1 {
        host: "127.0.0.1".to_string(),
        port: 1,
    };
    let aws_http2 = || ConnectionErrorProfile::AwsHttp2 {
        host: "127.0.0.1".to_string(),
        port: 1,
    };
    let hint = "\n  Deserialization error: to see the raw response, inspect the hidden field {error}.$response on this object.";
    let cases = [
        (
            ConnectionErrorProfile::Sdk,
            ConnectionErrorKind::Connect,
            "Connection error.".to_string(),
        ),
        (
            ConnectionErrorProfile::Sdk,
            ConnectionErrorKind::Timeout,
            "Request timed out.".to_string(),
        ),
        (
            ConnectionErrorProfile::RawFetch,
            ConnectionErrorKind::Connect,
            "Unable to connect. Is the computer able to access the url?".to_string(),
        ),
        (
            ConnectionErrorProfile::MistralSdk,
            ConnectionErrorKind::Connect,
            "Unexpected HTTP client error: TypeError: Unable to connect. Is the computer able to access the url?".to_string(),
        ),
        (
            aws_http1(),
            ConnectionErrorKind::Connect,
            "connect ECONNREFUSED 127.0.0.1:1".to_string(),
        ),
        (
            aws_http1(),
            ConnectionErrorKind::Reset,
            "read ECONNRESET".to_string(),
        ),
        (
            aws_http2(),
            ConnectionErrorKind::Connect,
            "The pending stream has been canceled (caused by: connect ECONNREFUSED 127.0.0.1:1)"
                .to_string(),
        ),
        (
            aws_http2(),
            ConnectionErrorKind::H2Request(H2Failure::Protocol),
            "Protocol error".to_string(),
        ),
        (
            aws_http2(),
            ConnectionErrorKind::H2MidStream(H2Failure::StreamReset {
                nghttp2_code: "NGHTTP2_INTERNAL_ERROR".to_string(),
            }),
            format!("Stream closed with error code NGHTTP2_INTERNAL_ERROR{hint}"),
        ),
        (
            aws_http2(),
            ConnectionErrorKind::H2MidStream(H2Failure::SessionClosed { code: 1 }),
            format!("Session closed with error code 1{hint}"),
        ),
        (
            aws_http2(),
            ConnectionErrorKind::H2MidStream(H2Failure::Canceled),
            format!("The pending stream has been canceled{hint}"),
        ),
    ];
    for (profile, kind, text) in cases {
        let error = ProviderError::Connection(ProviderConnectionError {
            kind,
            profile,
            cause: "transport".to_string(),
        });
        assert_eq!(error.to_string(), text);
    }
}

/// The TS `extractStreamFailureParts` fallback chain: a body without an error type takes the SDK
/// error's own class name, and an error-resolved retry wait overrides the raw header.
#[test]
fn http_error_name_fallback_and_retry_override() {
    let error = ProviderError::Http(ProviderHttpError {
        // A type-less 429 body, like a google `ApiError` (its error `code` is numeric): the
        // qualifiers show the class name.
        message: "429 {\"error\":{\"code\":429}}".to_string(),
        status: Some(429),
        body: Some("{\"error\":{\"code\":429}}".to_string()),
        headers: HashMap::default(),
        request_id: None,
        sdk_name: Some("ApiError".to_string()),
        retry_after_ms: None,
        provider_error_type: None,
    });
    let info = extract_stream_failure_info(&error);
    assert_eq!(info.provider_error_type.as_deref(), Some("ApiError"));
    assert_eq!(info.kind, StreamFailureKind::RateLimit);
    assert_eq!(
        format_stream_failure_message(&error),
        "Provider rate limit exceeded (ApiError, 429)"
    );
    assert_eq!(
        diagnostic_error_info(&error).name.as_deref(),
        Some("ApiError")
    );

    // An explicit `err.code` beats both the body type and the class name, and the error-resolved
    // wait beats the header.
    let mut headers = std::collections::HashMap::new();
    headers.insert("retry-after".to_string(), "1".to_string());
    let error = ProviderError::Http(ProviderHttpError {
        message: "boom".to_string(),
        status: Some(429),
        body: None,
        headers,
        request_id: None,
        sdk_name: Some("CodexApiError".to_string()),
        retry_after_ms: Some(60_000),
        provider_error_type: Some("usage_limit_reached".to_string()),
    });
    let info = extract_stream_failure_info(&error);
    assert_eq!(
        info.provider_error_type.as_deref(),
        Some("usage_limit_reached")
    );
    assert_eq!(info.retry_after_ms, Some(60_000));
    assert_eq!(
        diagnostic_error_info(&error).name.as_deref(),
        Some("CodexApiError")
    );
}

/// Google canonical codes and AWS exception names classify on their own (stream frames and AWS
/// exceptions carry no HTTP status).
#[test]
fn classifies_google_status_codes_and_aws_exception_names() {
    for (name, kind) in [
        ("RESOURCE_EXHAUSTED", StreamFailureKind::RateLimit),
        (
            "ServiceQuotaExceededException",
            StreamFailureKind::RateLimit,
        ),
        ("UNAUTHENTICATED", StreamFailureKind::Auth),
        ("ExpiredTokenException", StreamFailureKind::Auth),
        ("UnrecognizedClientException", StreamFailureKind::Auth),
        ("invalid_api_key", StreamFailureKind::Auth),
        ("PERMISSION_DENIED", StreamFailureKind::Permission),
        ("INVALID_ARGUMENT", StreamFailureKind::InvalidRequest),
        ("FAILED_PRECONDITION", StreamFailureKind::InvalidRequest),
        ("ValidationException", StreamFailureKind::InvalidRequest),
        (
            "ResourceNotFoundException",
            StreamFailureKind::InvalidRequest,
        ),
        ("model_not_found", StreamFailureKind::InvalidRequest),
        ("INTERNAL", StreamFailureKind::ServerError),
        ("DEADLINE_EXCEEDED", StreamFailureKind::ServerError),
        ("InternalServerException", StreamFailureKind::ServerError),
        ("ModelStreamErrorException", StreamFailureKind::ServerError),
        ("ModelNotReadyException", StreamFailureKind::ServerError),
        ("ModelTimeoutException", StreamFailureKind::ServerError),
    ] {
        assert_eq!(classify_stream_failure(Some(name), None), kind, "{name}");
    }
    // An exhausted balance is still a payment failure, ahead of the quota-window pattern.
    assert_eq!(
        classify_stream_failure(Some("insufficient_quota"), None),
        StreamFailureKind::PaymentRequired
    );
}

#[test]
fn provider_error_objects_read_every_wire_shape() {
    let parse = |value: serde_json::Value| ProviderErrorObject::parse(&value);
    // OpenAI / OpenAI-compatible gateways: nested, string code.
    let openai = parse(serde_json::json!({"error": {"message": "m", "type": "t", "code": "c"}}));
    assert_eq!(
        (
            openai.code.as_deref(),
            openai.error_type.as_deref(),
            openai.message.as_deref()
        ),
        (Some("c"), Some("t"), Some("m"))
    );
    // A top-level event (`type` names the event, not the error).
    let flat = parse(serde_json::json!({"type": "error", "code": "c", "message": "m"}));
    assert_eq!((flat.code.as_deref(), flat.error_type), (Some("c"), None));
    // Google: numeric code is the status, `status` the type, RetryInfo the wait.
    let google = parse(serde_json::json!([{"error": {"code": 429, "message": "m",
        "status": "RESOURCE_EXHAUSTED", "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1.5s"}]}}]));
    assert_eq!(google.status, Some(429));
    assert_eq!(google.code, None);
    assert_eq!(google.error_type.as_deref(), Some("RESOURCE_EXHAUSTED"));
    assert_eq!(google.retry_after_ms, Some(1500));
    // Bare strings and FastAPI's `detail`.
    assert_eq!(
        parse(serde_json::json!({"error": "model not found"}))
            .message
            .as_deref(),
        Some("model not found")
    );
    assert_eq!(
        parse(serde_json::json!({"detail": "Not Found"}))
            .message
            .as_deref(),
        Some("Not Found")
    );
    // Mistral: a top-level object whose message may itself be structured.
    let mistral = parse(
        serde_json::json!({"object": "error", "type": "invalid_request_message_error",
        "message": {"detail": [{"msg": "bad", "input": "opaque-sse-marker"}]}}),
    );
    assert_eq!(
        mistral.error_type.as_deref(),
        Some("invalid_request_message_error")
    );
    assert_eq!(mistral.message.as_deref(), Some("bad"));
    // A quota code beside a generic type is still a payment failure.
    let quota = parse(serde_json::json!({"error": {"type": "server_error",
        "code": "credit_balance_exhausted"}}));
    assert_eq!(quota.kind(None), StreamFailureKind::PaymentRequired);
}

#[test]
fn stream_error_frames_are_classified_and_never_blank() {
    let frame = |raw: &str| stream_error_frame(&serde_json::from_str(raw).unwrap(), raw);
    assert_eq!(frame(r#"{"choices":[{"delta":{"content":"hi"}}]}"#), None);
    assert_eq!(frame(r#"{"error":null,"choices":[]}"#), None);
    let openrouter =
        frame(r#"{"error":{"code":402,"message":"Insufficient credits"},"choices":[]}"#).unwrap();
    assert_eq!(openrouter.info.kind, StreamFailureKind::PaymentRequired);
    assert_eq!(
        openrouter.message,
        "Provider requires payment (402): Insufficient credits"
    );
    let gemini = frame(
        r#"{"error":{"code":500,"message":"An internal error has occurred.","status":"INTERNAL"}}"#,
    )
    .unwrap();
    assert_eq!(gemini.info.kind, StreamFailureKind::ServerError);
    assert_eq!(
        gemini.message,
        "Provider server error (INTERNAL, 500): An internal error has occurred."
    );
    // No code, type or message: the opaque frame is not shown or persisted.
    let empty = frame(r#"{"error":{}}"#).unwrap();
    assert_eq!(empty.message, "Provider stream failed");
    assert_eq!(empty.info.raw, None);
    let opaque = frame(r#"{"error":{"opaque_payload":"opaque-sse-marker"}}"#).unwrap();
    assert_eq!(opaque.message, "Provider stream failed");
    let diagnostics = serde_json::to_string(&opaque.info).unwrap();
    assert!(!diagnostics.contains("opaque-sse-marker"));
    assert!(frame(r#"{"error":[]}"#).is_some());
    assert!(frame(r#"{"type":"error","error":false}"#).is_some());
}

#[test]
fn http_bodies_keep_their_message_in_every_shape() {
    let google = ProviderError::from_http_status_body(
        429,
        r#"{"error":{"code":429,"message":"You exceeded your current quota.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"37s"}]}}"#,
        HashMap::new(),
    );
    assert_eq!(
        google.to_string(),
        "Provider rate limit exceeded (RESOURCE_EXHAUSTED, 429): You exceeded your current quota."
    );
    assert_eq!(
        extract_stream_failure_info(&google).retry_after_ms,
        Some(37_000)
    );
    let ollama = ProviderError::from_http_status_body(
        404,
        r#"{"error":"model 'x' not found"}"#,
        HashMap::new(),
    );
    assert_eq!(
        ollama.to_string(),
        "Provider rejected the request (404): model 'x' not found"
    );
    // Free text never decides a non-retried verdict: a 500 stays a server error.
    let text = ProviderError::from_http_status_body(
        500,
        "upstream validation service crashed",
        HashMap::new(),
    );
    assert_eq!(
        extract_stream_failure_info(&text).kind,
        StreamFailureKind::ServerError
    );
}

#[test]
fn gemini_prompt_block_classifies_as_safety_for_any_reason() {
    for message in [
        "Gemini blocked the prompt (PROHIBITED_CONTENT)",
        "Gemini blocked the prompt (SAFETY)",
        "Gemini blocked the prompt (BLOCKLIST)",
        "Gemini blocked the prompt (IMAGE_SAFETY)",
        "Gemini blocked the prompt (OTHER)",
        "Gemini blocked the prompt (OTHER): internal policy check",
    ] {
        let info = extract_stream_failure_info(&ProviderError::Message(message.to_string()));
        assert_eq!(info.kind, StreamFailureKind::Safety, "{message}");
    }
}
