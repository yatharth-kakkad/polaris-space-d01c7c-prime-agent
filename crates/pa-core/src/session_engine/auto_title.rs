//! Best-effort auto-titling for brand-new unnamed root sessions from their
//! first user prompt. Runs out-of-band over SSE via the configured
//! `auxiliaryModel` (falling back to the session model) so it adds zero
//! latency to user turns and never interferes with Codex `WebSockets`.

use std::time::Duration;

use pa_types::ai::{
    minimum_reasoning, AssistantContentBlock, Context, Message, Model, StopReason, UserContent,
    UserMessage,
};

use super::auxiliary_model::{
    resolve_auxiliary_model, session_fallback_with_headers, AuxiliaryModelContext,
};

const AUTO_TITLE_SYSTEM_PROMPT: &str = "Compose a complete, ultra-concise chat title capturing the core topic in 1 to 3 words and at most 36 Unicode characters. Choose fewer or shorter words if needed; never cut off a word or end with a connector, operator, or ellipsis. Reply with only the title in plain text—no quotes, markdown, or trailing punctuation.";
const AUTO_TITLE_RETRY_INSTRUCTION: &str = "The previous title was invalid or incomplete. Try again with a different, complete title that fits the limits from the start. Do not truncate it.";

const MAX_TITLE_CHARS: usize = 36;
const MAX_TITLE_WORDS: usize = 3;
const MAX_PROMPT_CHARS: usize = 1_200;
const AUTO_TITLE_REQUIRED_CONTEXT_TOKENS: u64 = 2_000;
const AUTO_TITLE_TIMEOUT: Duration = Duration::from_secs(30);
const AUTO_TITLE_MAX_TOKENS: u64 = 64;
/// Reasoning models (e.g. Gemini 4, GPT reasoning, Claude thinking) count
/// thinking tokens against `max_tokens`/`maxOutputTokens`. A small budget like
/// 128 gets exhausted by thinking alone and yields zero text blocks.
const AUTO_TITLE_REASONING_MAX_TOKENS: u64 = 1_024;
const AUTO_TITLE_REASONING_RETRY_MAX_TOKENS: u64 = 2_048;

/// Strip validated Polaris `<prime-ui-context ...>` envelopes (encoded with
/// JavaScript UTF-16 code-unit lengths) and leading `<skill ...>` expansion
/// blocks so auto-titling inspects only the user-authored message text.
#[must_use]
pub fn extract_auto_title_user_text(message: &str) -> String {
    let unwrapped = (|| -> Option<&str> {
        let body = message.strip_prefix("<prime-ui-context user-length=\"")?;
        let (header, body) = body.split_once("\">\n")?;
        let (user_len, context_len) = header.split_once("\" context-length=\"")?;
        let user_len = user_len.parse::<usize>().ok()?;
        let context_len = context_len.parse::<usize>().ok()?;
        let end = if context_len == 0 {
            0
        } else {
            let mut units = 0usize;
            body.char_indices().find_map(|(index, ch)| {
                units += ch.len_utf16();
                if units == context_len {
                    Some(index + ch.len_utf8())
                } else {
                    None
                }
            })?
        };
        let user = body[end..].strip_prefix("\n</prime-ui-context>\n\n")?;
        (user.encode_utf16().count() == user_len).then_some(user)
    })()
    .unwrap_or(message);

    let mut current = unwrapped.to_string();
    while let Some(block) = pa_types::skill_blocks::parse_skill_block(&current) {
        match block.user_message {
            Some(next) => current = next,
            None => return String::new(),
        }
    }
    current
}

/// Whether a user prompt is eligible for automatic session titling:
/// non-empty after unwrapping hidden UI/skill prefixes and trimming, and not
/// a slash command (`/help`, `/compact`, …).
#[must_use]
pub fn should_auto_title_prompt(message: &str) -> bool {
    let user_text = extract_auto_title_user_text(message);
    let trimmed = user_text.trim();
    !trimmed.is_empty() && !trimmed.starts_with('/')
}

/// Check whether a name is structurally complete, independently of its word
/// and character limits. Manual user-chosen names do not use this check.
#[must_use]
pub(crate) fn is_complete_title(name: &str) -> bool {
    let name = name.trim();
    if !name.chars().any(char::is_alphanumeric) || name.contains("...") || name.contains('…') {
        return false;
    }

    let mut brackets = Vec::new();
    let mut double_quoted = false;
    let mut backticked = false;
    let mut smart_quoted = false;
    for ch in name.chars() {
        match ch {
            '(' => brackets.push(')'),
            '[' => brackets.push(']'),
            '{' => brackets.push('}'),
            ')' | ']' | '}' => {
                if brackets.pop() != Some(ch) {
                    return false;
                }
            }
            '"' => double_quoted = !double_quoted,
            '`' => backticked = !backticked,
            '“' => {
                if smart_quoted {
                    return false;
                }
                smart_quoted = true;
            }
            '”' => {
                if !smart_quoted {
                    return false;
                }
                smart_quoted = false;
            }
            _ => {}
        }
    }
    if !brackets.is_empty() || double_quoted || backticked || smart_quoted {
        return false;
    }

    // Inspect the final content inside balanced wrappers and sentence punctuation.
    let mut end = name;
    loop {
        let before = end;
        end = end
            .trim_end_matches([')', ']', '}', '"', '`', '”', '!', '?'])
            .trim_end();
        if end.ends_with("..") {
            return false;
        }
        end = end.strip_suffix('.').unwrap_or(end).trim_end();
        if end == before {
            break;
        }
    }

    if end.ends_with(['&', '/', '\\', '|', '=', '-', '–', '—', ':', ';', ',']) {
        return false;
    }
    if end.ends_with(['+', '#', '<', '>', '*', '^', '~'])
        && end
            .trim_end_matches(['+', '#', '<', '>', '*', '^', '~'])
            .chars()
            .last()
            .is_none_or(char::is_whitespace)
    {
        return false;
    }

    let Some(last_word) = end.split_whitespace().last() else {
        return false;
    };
    let last_word = last_word.trim_start_matches(['(', '[', '{', '"', '`', '“']);
    let single_acronym = name.split_whitespace().count() == 1
        && last_word.chars().any(char::is_alphabetic)
        && last_word
            .chars()
            .filter(|ch| ch.is_alphabetic())
            .all(char::is_uppercase);
    single_acronym
        || !["and", "or", "but", "of", "to", "for", "with", "from"]
            .iter()
            .any(|word| last_word.eq_ignore_ascii_case(word))
}

/// Normalize harmless wrappers and whitespace from a model-generated title.
/// Reject an incomplete or over-budget reply instead of cutting it to fit.
#[must_use]
pub fn sanitize_auto_title(raw: &str) -> Option<String> {
    let mut lines = raw.lines().map(str::trim).filter(|line| !line.is_empty());
    let mut s = lines.next()?;
    if lines.next().is_some() {
        return None;
    }
    loop {
        let before = s;
        s = s.trim();
        // A heading needs whitespace after its hashes, unlike a name such as #123.
        let heading_end = s.bytes().take_while(|byte| *byte == b'#').count();
        if heading_end > 0
            && s[heading_end..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            s = s[heading_end..].trim_start();
        }
        if let Some(rest) = s
            .strip_prefix("- ")
            .or_else(|| s.strip_prefix("* "))
            .or_else(|| s.strip_prefix("> "))
        {
            s = rest.trim_start();
        }
        // Strip leading `Title:` label (case-insensitive).
        if s.len() >= 6 && s.is_char_boundary(6) && s[..6].eq_ignore_ascii_case("title:") {
            s = s[6..].trim();
        }
        // Strip matching outer wrappers (bold, quotes, backticks, smart quotes).
        for (open, close) in [
            ("**", "**"),
            ("__", "__"),
            ("\"", "\""),
            ("'", "'"),
            ("`", "`"),
            ("\u{201c}", "\u{201d}"),
            ("\u{2018}", "\u{2019}"),
            ("*", "*"),
        ] {
            if s.len() >= open.len() + close.len() {
                if let Some(inner) = s
                    .strip_prefix(open)
                    .and_then(|rest| rest.strip_suffix(close))
                {
                    s = inner.trim();
                }
            }
        }
        if s.contains("...") || s.contains('…') || s.trim_end_matches(['!', '?']).ends_with("..")
        {
            return None;
        }
        s = s.trim_end_matches(['.', '!', '?']).trim();
        if s == before {
            break;
        }
    }

    let cleaned = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.split_whitespace().count() > MAX_TITLE_WORDS
        || cleaned.chars().count() > MAX_TITLE_CHARS
        || !is_complete_title(&cleaned)
    {
        None
    } else {
        Some(cleaned)
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

/// Generate a concise session title for `prompt` using the auxiliary model
/// (or the session model as fallback). Best-effort: returns `None` silently
/// on any error, timeout, or unusable reply.
pub async fn generate_session_title(
    prompt: &str,
    session_model: &Model,
    session_api_key: Option<&str>,
    auxiliary: Option<&AuxiliaryModelContext>,
    session_id: Option<&str>,
) -> Option<String> {
    let user_text = extract_auto_title_user_text(prompt);
    let trimmed_user = user_text.trim();
    if trimmed_user.is_empty() || trimmed_user.starts_with('/') {
        return None;
    }
    let truncated_prompt = truncate_chars(trimmed_user, MAX_PROMPT_CHARS).to_string();

    let resolved = match auxiliary {
        Some(context) => {
            let ctx = context.clone();
            let model = session_model.clone();
            let api_key = session_api_key.map(str::to_string);
            let fallback_api_key = api_key.clone();
            tokio::task::spawn_blocking(move || {
                resolve_auxiliary_model(
                    &ctx,
                    "session title",
                    &model,
                    api_key.as_deref(),
                    Some(AUTO_TITLE_REQUIRED_CONTEXT_TOKENS),
                )
            })
            .await
            .unwrap_or_else(|_| {
                session_fallback_with_headers(context, session_model, fallback_api_key)
            })
        }
        None => super::auxiliary_model::ResolvedAuxiliaryModel {
            model: session_model.clone(),
            api_key: session_api_key.map(str::to_string),
            headers: session_model.headers.clone(),
        },
    };

    let mut context = Context {
        system_prompt: Some(AUTO_TITLE_SYSTEM_PROMPT.to_string()),
        messages: vec![Message::User(UserMessage {
            content: UserContent::Text(truncated_prompt),
            timestamp: 0,
            rest: serde_json::Map::default(),
        })],
        tools: None,
    };

    let reasoning = minimum_reasoning(&resolved.model);
    let budgets = if reasoning.is_some() {
        [
            AUTO_TITLE_REASONING_MAX_TOKENS,
            AUTO_TITLE_REASONING_RETRY_MAX_TOKENS,
        ]
    } else {
        [AUTO_TITLE_MAX_TOKENS, AUTO_TITLE_MAX_TOKENS]
    };

    for (attempt, max_tokens) in budgets.into_iter().enumerate() {
        if attempt > 0 {
            context.system_prompt = Some(format!(
                "{AUTO_TITLE_SYSTEM_PROMPT}\n{AUTO_TITLE_RETRY_INSTRUCTION}"
            ));
        }
        let cancel = tokio_util::sync::CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let mut stream_options =
            pa_ai::types::SimpleStreamOptions::from_base(pa_ai::types::StreamOptions {
                signal: Some(cancel),
                max_tokens: Some(max_tokens),
                api_key: resolved.api_key.clone(),
                session_id: session_id.map(str::to_string),
                // One-off title prompt rides SSE: never interferes with a Codex WebSocket.
                transport: Some(pa_ai::types::Transport::Sse),
                headers: resolved
                    .headers
                    .clone()
                    .map(|headers| headers.into_iter().collect()),
                ..Default::default()
            });
        stream_options.reasoning = reasoning;

        let response = tokio::time::timeout(
            AUTO_TITLE_TIMEOUT,
            pa_ai::complete_simple(&resolved.model, &context, Some(stream_options)),
        )
        .await
        .ok()?
        .ok()?;

        match response.stop_reason {
            StopReason::Stop => {
                let text = response
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        AssistantContentBlock::Text(text) => Some(text.text.as_str()),
                        AssistantContentBlock::Thinking(_) | AssistantContentBlock::ToolCall(_) => {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if let Some(title) = sanitize_auto_title(&text) {
                    return Some(title);
                }
            }
            // A length-limited response may contain a plausible but partial title.
            StopReason::Length => {}
            StopReason::Error | StopReason::Aborted | StopReason::ToolUse => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    type CapturedRequests = Arc<Mutex<Vec<(Context, pa_ai::types::SimpleStreamOptions)>>>;

    struct RecordingProvider {
        inner: Arc<dyn pa_ai::Provider>,
        requests: CapturedRequests,
    }

    impl pa_ai::Provider for RecordingProvider {
        fn api(&self) -> &str {
            self.inner.api()
        }

        fn stream(
            &self,
            model: &Model,
            context: &Context,
            options: Option<&pa_ai::types::StreamOptions>,
        ) -> pa_ai::AssistantMessageEventStream {
            self.inner.stream(model, context, options)
        }

        fn stream_simple(
            &self,
            model: &Model,
            context: &Context,
            options: Option<&pa_ai::types::SimpleStreamOptions>,
        ) -> pa_ai::AssistantMessageEventStream {
            if let Some(options) = options {
                self.requests
                    .lock()
                    .unwrap()
                    .push((context.clone(), options.clone()));
            }
            self.inner.stream_simple(model, context, options)
        }
    }

    fn recording_faux_provider() -> (
        pa_ai::faux::FauxProviderRegistration,
        CapturedRequests,
        String,
    ) {
        let registration = pa_ai::faux::register_faux_provider(
            pa_ai::faux::RegisterFauxProviderOptions::default(),
        );
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = RecordingProvider {
            inner: pa_ai::registry::get_api_provider(&registration.api).unwrap(),
            requests: Arc::clone(&requests),
        };
        let source = format!("auto-title-test-{}", registration.api);
        pa_ai::registry::register_api_provider(Arc::new(provider), Some(&source));
        (registration, requests, source)
    }

    fn title_response(text: &str, stop_reason: StopReason) -> pa_ai::faux::FauxResponseStep {
        pa_ai::faux::FauxResponseStep::Message(pa_ai::faux::faux_assistant_text_message(
            text,
            pa_ai::faux::FauxAssistantMessageOptions {
                stop_reason: Some(stop_reason),
                ..Default::default()
            },
        ))
    }

    #[test]
    fn sanitize_strips_quotes_backticks_and_markdown_prefixes() {
        assert_eq!(
            sanitize_auto_title("\"Fix login redirect.\""),
            Some("Fix login redirect".to_string())
        );
        assert_eq!(
            sanitize_auto_title("'Debug OAuth refresh!'"),
            Some("Debug OAuth refresh".to_string())
        );
        assert_eq!(
            sanitize_auto_title("`Refactor worker queue?`"),
            Some("Refactor worker queue".to_string())
        );
        assert_eq!(
            sanitize_auto_title("### Title: Fix daemon startup."),
            Some("Fix daemon startup".to_string())
        );
        assert_eq!(
            sanitize_auto_title("- **Add auto-rename support**."),
            Some("Add auto-rename support".to_string())
        );
        assert_eq!(
            sanitize_auto_title("* Inspect memory footprint."),
            Some("Inspect memory footprint".to_string())
        );
    }

    #[test]
    fn sanitize_requires_one_nonempty_line_and_collapses_whitespace() {
        let raw = "\n   \n  Fix   build\t\tfailure  \n";
        assert_eq!(
            sanitize_auto_title(raw),
            Some("Fix build failure".to_string())
        );
        assert_eq!(sanitize_auto_title("Fix build\nSecond line"), None);
    }

    #[test]
    fn sanitize_preserves_internal_apostrophes() {
        assert_eq!(
            sanitize_auto_title("Fix user's session."),
            Some("Fix user's session".to_string())
        );
    }

    #[test]
    fn sanitize_accepts_names_already_within_budget() {
        assert_eq!(
            sanitize_auto_title("Authentication"),
            Some("Authentication".to_string())
        );
        assert_eq!(
            sanitize_auto_title("OAuth Refresh"),
            Some("OAuth Refresh".to_string())
        );
        assert_eq!(
            sanitize_auto_title("Subagent Model Routing"),
            Some("Subagent Model Routing".to_string())
        );
    }

    #[test]
    fn structurally_complete_titles_preserve_names_and_reject_fragments() {
        for name in [
            "C++",
            "C#",
            "Vec<T>",
            "R&D",
            "研究 計画",
            "fleet:\tworker-1",
            "ID-17",
            "AND",
            "Code (C++)",
            "One Two Three Four",
        ] {
            assert!(is_complete_title(name), "should be complete: {name:?}");
        }
        assert!(is_complete_title(&"あ".repeat(64)));
        for name in [
            "",
            "— / :",
            "Cache Routing &",
            "Cache Routing and",
            "Cache Routing OF",
            "Cache Routing +",
            "Cache Routing >",
            "Cache Routing *",
            "Cache Routing /",
            "Cache Routing…",
            "Cache Routing...",
            "Task (A &)",
            "Task \"and\"",
            "Task and.",
            "Agent [tools",
            "Agent [tools}",
            "Agent \"tools",
            "Agent `tools",
            "Agent..!?",
        ] {
            assert!(!is_complete_title(name), "should be incomplete: {name:?}");
        }
    }

    #[test]
    fn sanitize_rejects_incomplete_or_over_budget_without_cutting() {
        for raw in [
            "",
            "   \n\t  ",
            "\"\"...",
            "Title:   ",
            "###   ",
            "— / :",
            "Cache Routing &",
            "Inspect memory footprint...",
            "Fix flaky daemon worker reconnect loop",
            "Investigate intermittent reconnection",
        ] {
            assert_eq!(sanitize_auto_title(raw), None, "raw title: {raw:?}");
        }
        let max = "あ".repeat(MAX_TITLE_CHARS);
        assert_eq!(sanitize_auto_title(&max), Some(max.clone()));
        assert_eq!(sanitize_auto_title(&format!("{max}あ")), None);
        assert_eq!(sanitize_auto_title("C++ R&D"), Some("C++ R&D".into()));
        assert_eq!(sanitize_auto_title("#123"), Some("#123".into()));
    }

    #[test]
    fn reasoning_budget_leaves_headroom_for_thoughts_and_title_text() {
        const {
            assert!(AUTO_TITLE_REASONING_MAX_TOKENS >= 1_024);
            assert!(AUTO_TITLE_REASONING_RETRY_MAX_TOKENS > AUTO_TITLE_REASONING_MAX_TOKENS);
        }
    }

    #[tokio::test]
    async fn invalid_or_length_limited_titles_get_one_corrective_attempt() {
        let (registration, requests, source) = recording_faux_provider();
        let model = registration.get_model();
        let generate = || {
            generate_session_title(
                "Review cache behavior",
                &model,
                Some("fixture-key"),
                None,
                Some("fixture-session"),
            )
        };

        registration.set_responses(vec![
            title_response("Cache Health", StopReason::Stop),
            title_response("Unused Title", StopReason::Stop),
        ]);
        assert_eq!(generate().await, Some("Cache Health".into()));
        assert_eq!(registration.call_count(), 1);
        assert_eq!(registration.get_pending_response_count(), 1);

        registration.set_responses(vec![
            title_response("Cache Routing &", StopReason::Stop),
            title_response("Cache Routing", StopReason::Stop),
        ]);
        assert_eq!(generate().await, Some("Cache Routing".into()));
        assert_eq!(registration.call_count(), 3);

        registration.set_responses(vec![
            title_response("Cache Routing", StopReason::Length),
            title_response("Cache Review", StopReason::Stop),
        ]);
        assert_eq!(generate().await, Some("Cache Review".into()));
        assert_eq!(registration.call_count(), 5);

        registration.set_responses(vec![
            title_response("Cache Routing", StopReason::Length),
            title_response("Cache &", StopReason::Stop),
            title_response("Unused Title", StopReason::Stop),
        ]);
        assert_eq!(generate().await, None);
        assert_eq!(registration.call_count(), 7);
        assert_eq!(registration.get_pending_response_count(), 1);

        registration.set_responses(vec![
            title_response("partial", StopReason::Error),
            title_response("Unused Title", StopReason::Stop),
        ]);
        assert_eq!(generate().await, None);
        assert_eq!(registration.call_count(), 8);
        assert_eq!(registration.get_pending_response_count(), 1);

        let requests = requests.lock().unwrap();
        assert!(!requests[1]
            .0
            .system_prompt
            .as_deref()
            .unwrap()
            .contains(AUTO_TITLE_RETRY_INSTRUCTION));
        assert!(requests[2]
            .0
            .system_prompt
            .as_deref()
            .unwrap()
            .contains(AUTO_TITLE_RETRY_INSTRUCTION));
        for (_, options) in requests.iter() {
            assert_eq!(options.base.transport, Some(pa_ai::types::Transport::Sse));
            assert_eq!(options.base.max_tokens, Some(AUTO_TITLE_MAX_TOKENS));
            assert_eq!(options.base.api_key.as_deref(), Some("fixture-key"));
            assert_eq!(options.base.session_id.as_deref(), Some("fixture-session"));
            assert!(options.base.signal.as_ref().unwrap().is_cancelled());
        }
        drop(requests);
        pa_ai::registry::unregister_api_providers(&source);
    }

    #[tokio::test]
    async fn corrective_retry_preserves_mandatory_reasoning_and_its_budget() {
        use pa_types::ai::{thinking_level_map, ModelThinkingLevel};

        let (registration, requests, source) = recording_faux_provider();
        let mut model = registration.get_model();
        model.reasoning = true;
        model.thinking_level_map = Some(thinking_level_map(&[(ModelThinkingLevel::Off, None)]));
        registration.set_responses(vec![
            title_response("Cache", StopReason::Length),
            title_response("Cache Review", StopReason::Stop),
        ]);

        assert_eq!(
            generate_session_title("Review cache behavior", &model, None, None, None).await,
            Some("Cache Review".into())
        );
        let requests = requests.lock().unwrap();
        assert_eq!(
            requests
                .iter()
                .map(|(_, options)| (options.reasoning, options.base.max_tokens))
                .collect::<Vec<_>>(),
            vec![
                (
                    Some(ModelThinkingLevel::Minimal),
                    Some(AUTO_TITLE_REASONING_MAX_TOKENS)
                ),
                (
                    Some(ModelThinkingLevel::Minimal),
                    Some(AUTO_TITLE_REASONING_RETRY_MAX_TOKENS),
                ),
            ]
        );
        drop(requests);
        pa_ai::registry::unregister_api_providers(&source);
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_or_dropped_generation_cancels_the_stream() {
        let (registration, requests, source) = recording_faux_provider();
        let model = registration.get_model();
        let delayed = || pa_ai::faux::FauxResponseStep::Delayed {
            message: pa_ai::faux::faux_assistant_text_message(
                "Cache Health",
                pa_ai::faux::FauxAssistantMessageOptions::default(),
            ),
            delay_ms: 120_000,
        };

        registration.set_responses(vec![delayed()]);
        let start = tokio::time::Instant::now();
        assert_eq!(
            generate_session_title("Review cache behavior", &model, None, None, None).await,
            None
        );
        assert!(start.elapsed() >= AUTO_TITLE_TIMEOUT);
        assert_eq!(registration.call_count(), 1);
        assert!(requests.lock().unwrap()[0]
            .1
            .base
            .signal
            .as_ref()
            .unwrap()
            .is_cancelled());

        registration.set_responses(vec![delayed()]);
        let mut generation = Box::pin(generate_session_title(
            "Review cache behavior",
            &model,
            None,
            None,
            None,
        ));
        assert!(futures::poll!(&mut generation).is_pending());
        let signal = requests.lock().unwrap()[1].1.base.signal.clone().unwrap();
        assert!(!signal.is_cancelled());
        drop(generation);
        assert!(signal.is_cancelled());
        pa_ai::registry::unregister_api_providers(&source);
    }

    #[test]
    fn should_auto_title_skips_slash_commands_and_empty_prompts() {
        assert!(!should_auto_title_prompt(""));
        assert!(!should_auto_title_prompt("   \n\t "));
        assert!(!should_auto_title_prompt("/help"));
        assert!(!should_auto_title_prompt("  /compact keep summary"));
        assert!(!should_auto_title_prompt("/goal finish tests"));
        assert!(should_auto_title_prompt("Fix the failing unit test"));
        assert!(should_auto_title_prompt(
            "  Explain crates/pa-daemon/src/worker.rs"
        ));
    }

    #[test]
    fn extracts_user_prompt_past_polaris_context_and_skill_wrappers() {
        let context = format!(
            "<attached-file name=\"big.txt\">🚀{}</attached-file>",
            "x".repeat(2_500)
        );
        let user = "Debug OAuth refresh loop 🚀";
        let envelope = format!(
            "<prime-ui-context user-length=\"{}\" context-length=\"{}\">\n{context}\n</prime-ui-context>\n\n{user}",
            user.encode_utf16().count(),
            context.encode_utf16().count(),
        );
        assert!(should_auto_title_prompt(&envelope));
        assert_eq!(extract_auto_title_user_text(&envelope), user);

        // Wrapped slash commands must still be skipped after unwrapping <prime-ui-context>.
        let slash_user = "/compact keep notes";
        let slash_envelope = format!(
            "<prime-ui-context user-length=\"{}\" context-length=\"{}\">\n{context}\n</prime-ui-context>\n\n{slash_user}",
            slash_user.encode_utf16().count(),
            context.encode_utf16().count(),
        );
        assert!(!should_auto_title_prompt(&slash_envelope));

        // Attachment-only prompts with empty user text must not auto-title from file contents.
        let empty_user_envelope = format!(
            "<prime-ui-context user-length=\"0\" context-length=\"{}\">\n{context}\n</prime-ui-context>\n\n",
            context.encode_utf16().count(),
        );
        assert!(!should_auto_title_prompt(&empty_user_envelope));

        // Leading <skill ...> blocks unwrap to trailing user text (or empty when none).
        let skill_wrapped =
            "<skill name=\"websearch\" location=\"/s/SKILL.md\">\nBody\n</skill>\n\nFix flaky test";
        assert_eq!(
            extract_auto_title_user_text(skill_wrapped),
            "Fix flaky test"
        );
        let skill_only = "<skill name=\"websearch\" location=\"/s/SKILL.md\">\nBody\n</skill>";
        assert!(!should_auto_title_prompt(skill_only));

        // Malformed/literal tag typed by user stays intact.
        let literal = "<prime-ui-context>Explain why this tag failed</prime-ui-context>";
        assert_eq!(extract_auto_title_user_text(literal), literal);
    }
}
