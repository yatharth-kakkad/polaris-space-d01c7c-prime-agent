//! Kernel host-request validation and handler registration for native `rlm.ask`
//! (`ask_request`): parses and bounds structured user-question requests before
//! delegating to the host's pending-question store (e.g. the daemon worker).

use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use pa_types::user_question::{
    UserQuestion, UserQuestionOption, UserQuestionRequest, UserQuestionResolution,
};
use serde_json::Value;

use crate::kernel::shared::{host_handler, HostRequestHandlers};

/// The kernel host request type for native `rlm.ask`.
pub const ASK_REQUEST_TYPE: &str = "ask_request";

pub const MAX_USER_QUESTION_TITLE_CHARS: usize = 256;
pub const MAX_USER_QUESTIONS: usize = 10;
pub const MAX_USER_QUESTION_OPTIONS: usize = 20;
pub const MAX_USER_QUESTION_ID_CHARS: usize = 64;
pub const MAX_USER_QUESTION_PROMPT_CHARS: usize = 2_048;
pub const MAX_USER_QUESTION_OPTION_LABEL_CHARS: usize = 256;
pub const MAX_USER_QUESTION_OPTION_DESCRIPTION_CHARS: usize = 512;
pub const MAX_USER_QUESTION_PLACEHOLDER_CHARS: usize = 256;
pub const MAX_USER_QUESTION_TIMEOUT_MS: u64 = 24 * 60 * 60 * 1000;

/// Async host seam that registers one pending question, notifies clients, and
/// awaits the user's answer, dismissal, timeout, or cancellation.
pub type UserQuestionHandler = Arc<
    dyn Fn(
            UserQuestionRequest,
        ) -> Pin<Box<dyn Future<Output = anyhow::Result<UserQuestionResolution>> + Send>>
        + Send
        + Sync,
>;

/// Parse and validate one `ask_request` kernel host-request payload.
///
/// Strips the envelope's routing `type` key, validates all size and uniqueness
/// bounds, and trims surrounding whitespace from text fields.
///
/// # Errors
///
/// Returns a descriptive error when the payload is not a JSON object, fails
/// schema deserialization, or violates any field bound or uniqueness rule.
pub fn parse_ask_request(payload: &Value) -> anyhow::Result<UserQuestionRequest> {
    let mut obj = payload
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("ask_request payload must be an object"))?
        .clone();
    obj.remove("type");
    let raw: UserQuestionRequest = serde_json::from_value(Value::Object(obj))
        .map_err(|error| anyhow::anyhow!("invalid ask_request payload: {error}"))?;
    validate_user_question_request(raw)
}

/// Validate and normalize an already-deserialized [`UserQuestionRequest`].
///
/// # Errors
///
/// Returns an error when the title, question list, question ids, prompts,
/// options, placeholders, or timeout exceed bounds or violate invariants.
pub fn validate_user_question_request(
    request: UserQuestionRequest,
) -> anyhow::Result<UserQuestionRequest> {
    let title = validate_required_text(
        &request.title,
        "ask_request title",
        MAX_USER_QUESTION_TITLE_CHARS,
    )?;
    if request.questions.is_empty() {
        anyhow::bail!("ask_request questions must contain at least 1 question");
    }
    if request.questions.len() > MAX_USER_QUESTIONS {
        anyhow::bail!("ask_request questions must contain at most {MAX_USER_QUESTIONS} questions");
    }
    if let Some(timeout_ms) = request.timeout_ms {
        if timeout_ms == 0 || timeout_ms > MAX_USER_QUESTION_TIMEOUT_MS {
            anyhow::bail!(
                "ask_request timeoutMs must be between 1 and {MAX_USER_QUESTION_TIMEOUT_MS}"
            );
        }
    }

    let mut seen_question_ids = HashSet::with_capacity(request.questions.len());
    let mut questions = Vec::with_capacity(request.questions.len());
    for (index, question) in request.questions.into_iter().enumerate() {
        let q_ctx = format!("ask_request questions[{index}]");
        let id = validate_required_text(
            &question.id,
            &format!("{q_ctx}.id"),
            MAX_USER_QUESTION_ID_CHARS,
        )?;
        if !seen_question_ids.insert(id.clone()) {
            anyhow::bail!("ask_request contains duplicate question id \"{id}\"");
        }
        let prompt = validate_required_text(
            &question.prompt,
            &format!("{q_ctx}.prompt"),
            MAX_USER_QUESTION_PROMPT_CHARS,
        )?;
        if question.options.len() > MAX_USER_QUESTION_OPTIONS {
            anyhow::bail!(
                "{q_ctx}.options must contain at most {MAX_USER_QUESTION_OPTIONS} options"
            );
        }
        if question.options.is_empty() && !question.allow_other {
            anyhow::bail!("{q_ctx} must provide options or set allowOther=true");
        }
        let mut seen_option_ids = HashSet::with_capacity(question.options.len());
        let mut options = Vec::with_capacity(question.options.len());
        for (opt_index, option) in question.options.into_iter().enumerate() {
            let opt_ctx = format!("{q_ctx}.options[{opt_index}]");
            let opt_id = validate_required_text(
                &option.id,
                &format!("{opt_ctx}.id"),
                MAX_USER_QUESTION_ID_CHARS,
            )?;
            if !seen_option_ids.insert(opt_id.clone()) {
                anyhow::bail!("{q_ctx} contains duplicate option id \"{opt_id}\"");
            }
            let label = validate_required_text(
                &option.label,
                &format!("{opt_ctx}.label"),
                MAX_USER_QUESTION_OPTION_LABEL_CHARS,
            )?;
            let description = validate_optional_text(
                option.description.as_deref(),
                &format!("{opt_ctx}.description"),
                MAX_USER_QUESTION_OPTION_DESCRIPTION_CHARS,
            )?;
            options.push(UserQuestionOption {
                id: opt_id,
                label,
                description,
            });
        }
        let placeholder = validate_optional_text(
            question.placeholder.as_deref(),
            &format!("{q_ctx}.placeholder"),
            MAX_USER_QUESTION_PLACEHOLDER_CHARS,
        )?;
        questions.push(UserQuestion {
            id,
            prompt,
            options,
            multi_select: question.multi_select,
            allow_other: question.allow_other,
            placeholder,
        });
    }

    Ok(UserQuestionRequest {
        title,
        questions,
        timeout_ms: request.timeout_ms,
    })
}

fn validate_required_text(raw: &str, field: &str, max_chars: usize) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("{field} must not be empty");
    }
    if trimmed.chars().count() > max_chars {
        anyhow::bail!("{field} must be at most {max_chars} characters");
    }
    Ok(trimmed.to_string())
}

fn validate_optional_text(
    raw: Option<&str>,
    field: &str,
    max_chars: usize,
) -> anyhow::Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > max_chars {
        anyhow::bail!("{field} must be at most {max_chars} characters");
    }
    Ok(Some(trimmed.to_string()))
}

/// Register the `ask_request` host handler on `handlers`, validating payloads
/// before invoking `handler`.
pub fn register_user_question_host_handler(
    handler: UserQuestionHandler,
    handlers: &mut HostRequestHandlers,
) {
    handlers.register(
        ASK_REQUEST_TYPE,
        host_handler(move |payload| {
            let handler = Arc::clone(&handler);
            async move {
                let request = parse_ask_request(&payload.data)?;
                let resolution = handler(request).await?;
                serde_json::to_value(resolution)
                    .map_err(|error| anyhow::anyhow!("failed to encode ask_request reply: {error}"))
            }
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::shared::HostRequestPayload;
    use pa_types::user_question::UserQuestionAnswerValue;
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn parses_valid_request_and_strips_transport_type() {
        let parsed = parse_ask_request(&json!({
            "type": ASK_REQUEST_TYPE,
            "title": "  Confirm release  ",
            "questions": [
                {
                    "id": " target ",
                    "prompt": " Where should we deploy? ",
                    "options": [
                        { "id": "staging", "label": "Staging", "description": "  Pre-prod  " },
                        { "id": "prod", "label": "Production", "description": "   " }
                    ],
                    "multi_select": true,
                    "allow_other": false,
                    "placeholder": "  Choose target  "
                }
            ],
            "timeoutMs": 30_000
        }))
        .expect("valid request");
        assert_eq!(parsed.title, "Confirm release");
        assert_eq!(parsed.timeout_ms, Some(30_000));
        assert_eq!(parsed.questions.len(), 1);
        let q = &parsed.questions[0];
        assert_eq!(q.id, "target");
        assert_eq!(q.prompt, "Where should we deploy?");
        assert!(q.multi_select);
        assert!(!q.allow_other);
        assert_eq!(q.placeholder.as_deref(), Some("Choose target"));
        assert_eq!(q.options[0].description.as_deref(), Some("Pre-prod"));
        assert_eq!(q.options[1].description, None);
    }

    #[test]
    fn rejects_invalid_or_unbounded_requests() {
        assert!(parse_ask_request(&json!({
            "title": "   ",
            "questions": [{ "id": "q1", "prompt": "hi" }]
        }))
        .is_err());

        assert!(parse_ask_request(&json!({
            "title": "x".repeat(MAX_USER_QUESTION_TITLE_CHARS + 1),
            "questions": [{ "id": "q1", "prompt": "hi" }]
        }))
        .is_err());

        assert!(parse_ask_request(&json!({
            "title": "Empty",
            "questions": []
        }))
        .is_err());

        let too_many: Vec<Value> = (0..=MAX_USER_QUESTIONS)
            .map(|i| json!({ "id": format!("q{i}"), "prompt": "hi" }))
            .collect();
        assert!(parse_ask_request(&json!({
            "title": "Too many",
            "questions": too_many
        }))
        .is_err());

        assert!(parse_ask_request(&json!({
            "title": "Dup ids",
            "questions": [
                { "id": "q1", "prompt": "one" },
                { "id": "q1", "prompt": "two" }
            ]
        }))
        .is_err());

        assert!(parse_ask_request(&json!({
            "title": "No options and no custom",
            "questions": [
                { "id": "q1", "prompt": "impossible", "options": [], "allowOther": false }
            ]
        }))
        .is_err());

        assert!(parse_ask_request(&json!({
            "title": "Zero timeout",
            "questions": [{ "id": "q1", "prompt": "hi" }],
            "timeoutMs": 0
        }))
        .is_err());
    }

    #[tokio::test]
    async fn host_handler_validates_and_returns_resolution() {
        let mut handlers = HostRequestHandlers::default();
        register_user_question_host_handler(
            Arc::new(|request| {
                Box::pin(async move {
                    assert_eq!(request.title, "Pick one");
                    Ok(UserQuestionResolution {
                        answers: BTreeMap::from([(
                            "q1".to_string(),
                            UserQuestionAnswerValue::Single("a".to_string()),
                        )]),
                        custom: BTreeMap::new(),
                        dismissed: false,
                        reason: None,
                    })
                })
            }),
            &mut handlers,
        );
        let handler = handlers.get(ASK_REQUEST_TYPE).expect("registered").clone();
        let reply = handler(HostRequestPayload {
            data: json!({
                "type": ASK_REQUEST_TYPE,
                "title": "Pick one",
                "questions": [{
                    "id": "q1",
                    "prompt": "A or B?",
                    "options": [{ "id": "a", "label": "A" }]
                }]
            }),
        })
        .await
        .expect("ok reply");
        assert_eq!(
            reply,
            json!({
                "answers": { "q1": "a" },
                "custom": {},
                "dismissed": false
            })
        );
    }

    #[test]
    fn user_question_notice_routes_to_user_question_inbox_class() {
        let resolution = UserQuestionResolution {
            answers: BTreeMap::from([(
                "q1".to_string(),
                UserQuestionAnswerValue::Single("staging".to_string()),
            )]),
            custom: BTreeMap::new(),
            dismissed: false,
            reason: None,
        };
        let notice = crate::session_engine::bash_notices::KernelNotice::user_question_response(
            "uq_42",
            "Confirm deploy",
            &resolution,
        );
        let fields = crate::session_engine::inbox::inbox_notice_fields(&notice)
            .expect("user_question_response routes into inbox");
        assert_eq!(
            fields.class,
            pa_types::inbox_notice::INBOX_CLASS_USER_QUESTION
        );
        assert_eq!(fields.sender, None);
        assert!(fields.text.contains("kind=\"user_question_resolved\""));
        assert!(fields.text.contains("staging"));
        assert_eq!(fields.meta["questionId"], "uq_42");
        assert_eq!(fields.meta["dismissed"], false);
        let inbox = crate::session_engine::inbox::SessionInbox::in_memory();
        let stored = inbox.push(fields, 1_700_000_000_000);
        assert_eq!(stored.key(), Some("uq_42"));
    }
}
