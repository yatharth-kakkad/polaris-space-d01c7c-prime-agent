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

const AUTO_TITLE_SYSTEM_PROMPT: &str = "Generate an ultra-concise 1 to 3 word chat title (strictly 1-3 words, no more, no less; max 36 characters) capturing the core topic. Reply with only the title in plain text—no quotes, markdown, filler words, or trailing punctuation.";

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

/// Normalize a raw model-generated title into a short, clean single-line
/// session name: first non-empty line, markdown/quote/prefix wrappers
/// stripped, whitespace collapsed, capped to 1–3 words and at most 36
/// characters on a word boundary, with trailing punctuation removed.
#[must_use]
pub fn sanitize_auto_title(raw: &str) -> Option<String> {
    let first_line = raw.lines().map(str::trim).find(|line| !line.is_empty())?;
    let mut s = first_line;
    loop {
        let before = s;
        s = s.trim();
        // Strip markdown heading prefixes (`#`, `##`, …) and list bullets (`- `, `* `).
        if let Some(rest) = s.strip_prefix('#') {
            s = rest.trim_start_matches('#').trim_start();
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
        // Also strip stray unclosed quotes/backticks (e.g. from token truncation).
        s = s.trim_matches(['"', '`', '\u{201c}', '\u{201d}']).trim();
        s = s.trim_end_matches(['.', '!', '?', ':', ';']).trim();
        if s == before {
            break;
        }
    }

    let capped_words = s
        .split_whitespace()
        .take(MAX_TITLE_WORDS)
        .collect::<Vec<_>>()
        .join(" ");
    if capped_words.is_empty() {
        return None;
    }

    let truncated = truncate_on_word_boundary(&capped_words, MAX_TITLE_CHARS);
    let stripped_inline = truncated.replace(['`', '*'], "");
    let cleaned = stripped_inline.trim().trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '.' | '!' | '?' | ':' | ';' | ',' | '-' | '–' | '—' | '/')
    });
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn truncate_on_word_boundary(text: &str, max_chars: usize) -> &str {
    let Some((byte_idx, next_char)) = text.char_indices().nth(max_chars) else {
        return text;
    };
    let prefix = &text[..byte_idx];
    if next_char.is_whitespace() {
        return prefix.trim_end();
    }
    match prefix.rfind(char::is_whitespace) {
        Some(ws_idx) if ws_idx > 0 => prefix[..ws_idx].trim_end(),
        _ => prefix,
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

    let context = Context {
        system_prompt: Some(AUTO_TITLE_SYSTEM_PROMPT.to_string()),
        messages: vec![Message::User(UserMessage {
            content: UserContent::Text(truncated_prompt),
            timestamp: 0,
            rest: serde_json::Map::default(),
        })],
        tools: None,
    };

    let reasoning = minimum_reasoning(&resolved.model);
    let initial_budget = if reasoning.is_some() {
        AUTO_TITLE_REASONING_MAX_TOKENS
    } else {
        AUTO_TITLE_MAX_TOKENS
    };
    let budgets: &[u64] = if reasoning.is_some() {
        &[initial_budget, AUTO_TITLE_REASONING_RETRY_MAX_TOKENS]
    } else {
        &[initial_budget]
    };

    for &max_tokens in budgets {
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

        if matches!(
            response.stop_reason,
            StopReason::Error | StopReason::Aborted | StopReason::ToolUse
        ) {
            return None;
        }

        let text = response
            .content
            .iter()
            .filter_map(|block| match block {
                AssistantContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");

        if let Some(title) = sanitize_auto_title(&text) {
            return Some(title);
        }
        // Only retry if thinking tokens exhausted max_tokens before emitting text.
        if response.stop_reason != StopReason::Length {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_strips_quotes_backticks_and_markdown_prefixes() {
        assert_eq!(
            sanitize_auto_title("\"Fix login redirect loop.\""),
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
            sanitize_auto_title("### Title: Fix daemon startup race:"),
            Some("Fix daemon startup".to_string())
        );
        assert_eq!(
            sanitize_auto_title("- **Add auto-rename support**;"),
            Some("Add auto-rename support".to_string())
        );
        assert_eq!(
            sanitize_auto_title("* Inspect memory footprint..."),
            Some("Inspect memory footprint".to_string())
        );
    }

    #[test]
    fn sanitize_takes_first_non_empty_line_and_collapses_whitespace() {
        let raw = "\n   \n  Fix   build\t\tfailure  \nSecond line ignored\n";
        assert_eq!(
            sanitize_auto_title(raw),
            Some("Fix build failure".to_string())
        );
    }

    #[test]
    fn sanitize_preserves_internal_apostrophes() {
        assert_eq!(
            sanitize_auto_title("Fix user's session."),
            Some("Fix user's session".to_string())
        );
    }

    #[test]
    fn sanitize_strictly_caps_titles_to_one_to_three_words() {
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
        assert_eq!(
            sanitize_auto_title("Fix flaky daemon worker reconnect loop"),
            Some("Fix flaky daemon".to_string())
        );
        assert_eq!(
            sanitize_auto_title("OAuth Refresh — Token Expiry Bug"),
            Some("OAuth Refresh".to_string())
        );
        assert_eq!(
            sanitize_auto_title("Daemon / Worker : Socket Race"),
            Some("Daemon / Worker".to_string())
        );
        assert_eq!(
            sanitize_auto_title("Worker Socket / Reconnect Bug"),
            Some("Worker Socket".to_string())
        );
    }

    #[test]
    fn sanitize_rejects_empty_and_punctuation_only() {
        assert_eq!(sanitize_auto_title(""), None);
        assert_eq!(sanitize_auto_title("   \n\t  "), None);
        assert_eq!(sanitize_auto_title("\"\"..."), None);
        assert_eq!(sanitize_auto_title("Title:   "), None);
        assert_eq!(sanitize_auto_title("###   "), None);
        assert_eq!(sanitize_auto_title("— / :"), None);
    }

    #[test]
    fn sanitize_truncates_on_word_boundary_at_36_chars() {
        let long = "Investigate intermittent reconnection";
        let title = sanitize_auto_title(long).expect("non-empty title");
        assert!(title.chars().count() <= MAX_TITLE_CHARS);
        assert_eq!(title, "Investigate intermittent");
    }

    #[test]
    fn reasoning_budget_leaves_headroom_for_thoughts_and_title_text() {
        const {
            assert!(AUTO_TITLE_REASONING_MAX_TOKENS >= 1_024);
            assert!(AUTO_TITLE_REASONING_RETRY_MAX_TOKENS > AUTO_TITLE_REASONING_MAX_TOKENS);
        }
    }

    #[test]
    fn sanitize_truncates_single_long_token_safely_on_utf8_boundary() {
        let long_cjk = "あ".repeat(75);
        let title = sanitize_auto_title(&long_cjk).expect("non-empty title");
        assert_eq!(title.chars().count(), MAX_TITLE_CHARS);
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
