//! Repeated-error and spin-loop guard for the session agent loop.
//!
//! Detects degenerate tool-call loops and advises on environment failures
//! without imposing an arbitrary turn limit or tripping on distinct calls:
//! 1. Identical error signature streak (warn at 4, halt at 6)
//! 2. Identical `(tool, trimmed_args, output_text)` streak (warn at 3, halt at 5)
//! 3. Alternating 2-call `A-B` cycle (`A != B`) (warn at 3 cycles / 6 calls, halt at 4 cycles / 8 calls)
//! 4. Environment failures in 4 of 6 results (advisory only, 12-turn cooldown)
//!
//! The first three signals use two-stage escalation: Stage 1 appends a `<loop_guard>` nudge to
//! the tool result; Stage 2 appends a halt notice allowing one final text-only
//! turn, blocks any tool call on that final turn via `before_tool_call`, and
//! stops the loop via `should_stop_after_turn` so the model's final answer is
//! preserved.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use pa_agent::agent_loop::BeforeToolCallFn;
use pa_agent::types::{
    AfterToolCallContext, AfterToolCallResult, AgentMessage, BeforeToolCallContext,
    BeforeToolCallResult, Message, ShouldStopAfterTurnContext, ToolResultContent,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

const ERROR_WARN_STREAK: usize = 4;
const ERROR_HALT_STREAK: usize = 6;

const IDENTICAL_WARN_STREAK: usize = 3;
const IDENTICAL_HALT_STREAK: usize = 5;

const CYCLE_WARN_COUNT: usize = 3;
const CYCLE_HALT_COUNT: usize = 4;

const MAX_CALL_HISTORY: usize = CYCLE_HALT_COUNT * 2;
const MAX_ERROR_SUMMARY_CHARS: usize = 240;
const ENV_SCAN_BYTES: usize = 4_096;
const ENV_FAILURE_PATTERNS: &str = "temporary failure|could not resolve host|name or service not known|network is unreachable|connection refused|operation not permitted|permission denied|connectionerror|permissionerror";

/// Env var that disables the loop guard when set to a truthy value (`1`, `true`, `yes`).
pub const DISABLE_LOOP_GUARD_ENV: &str = "PRIME_AGENT_DISABLE_LOOP_GUARD";

/// Returns `true` when the `PRIME_AGENT_DISABLE_LOOP_GUARD` opt-out env var is set.
#[must_use]
pub(crate) fn is_disabled_by_env() -> bool {
    std::env::var(DISABLE_LOOP_GUARD_ENV).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GuardPhase {
    #[default]
    Active,
    /// Stage 2 halt armed during the current turn's `after_tool_call`.
    /// Further tool calls are blocked; the end of THIS turn advances to
    /// `FinalTurnInProgress` and returns `false` to allow one final text-only turn.
    HaltPendingFinalTurn,
    /// The one final text-only turn is in progress. Tool calls are blocked and
    /// `should_stop_after_turn` returns `true` to preserve the final answer and stop.
    FinalTurnInProgress,
    /// Halted until a new user message arrives.
    Halted,
}

#[derive(Debug, Default)]
struct LoopGuardState {
    user_anchor: Option<(usize, Option<i64>)>,
    last_error_sig: Option<String>,
    error_streak: usize,
    last_call_fp: Option<[u8; 32]>,
    identical_streak: usize,
    call_history: VecDeque<[u8; 32]>,
    warned_cycle: bool,
    env_window: u8,           // Low six bits represent the last six results.
    env_cooldown: Option<u8>, // Some(0) is still a warned episode.
    phase: GuardPhase,
    halt_reason: Option<String>,
}

impl LoopGuardState {
    fn reset_tracking(&mut self) {
        self.last_error_sig = None;
        self.error_streak = 0;
        self.last_call_fp = None;
        self.identical_streak = 0;
        self.call_history.clear();
        self.warned_cycle = false;
        self.env_window = 0;
        self.env_cooldown = None;
        self.phase = GuardPhase::Active;
        self.halt_reason = None;
    }

    /// Synchronize with the context's user messages.
    ///
    /// A new user message (higher count or strictly newer timestamp) resets the
    /// guard so interactive sessions never get stuck after a halt. Compaction
    /// drops older user messages without advancing the last user timestamp, so
    /// it shrinks the tracked count without resetting streaks or halt state.
    fn sync_user_messages(&mut self, messages: &[AgentMessage]) {
        let (cur_count, cur_ts) = user_message_marker(messages);
        match self.user_anchor {
            None => {
                self.user_anchor = Some((cur_count, cur_ts));
            }
            Some((prev_count, prev_ts)) => {
                let newer_ts = match (cur_ts, prev_ts) {
                    (Some(cur), Some(prev)) => cur > prev,
                    (Some(_), None) => true,
                    _ => false,
                };
                if cur_count > prev_count || newer_ts {
                    self.reset_tracking();
                    self.user_anchor = Some((cur_count, cur_ts));
                } else if cur_count < prev_count {
                    // Compaction removed older user messages: lower the count
                    // baseline without resetting the guard or losing `prev_ts`,
                    // so a subsequent real user message still resets even if
                    // timestamps tie.
                    let kept_ts = match (cur_ts, prev_ts) {
                        (Some(cur), Some(prev)) => Some(cur.max(prev)),
                        (Some(cur), None) => Some(cur),
                        (None, prev) => prev,
                    };
                    self.user_anchor = Some((cur_count, kept_ts));
                }
            }
        }
    }
}

/// Shared per-session loop-guard controller wired into the `Agent` loop hooks.
#[derive(Clone, Default)]
pub(crate) struct LoopGuard {
    state: Arc<Mutex<LoopGuardState>>,
}

impl LoopGuard {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Hook for `AgentOptions::before_tool_call`.
    #[must_use]
    pub(crate) fn before_tool_call_hook(&self) -> BeforeToolCallFn {
        let guard = self.clone();
        Arc::new(move |context, _signal| {
            let guard = guard.clone();
            Box::pin(async move { Ok(guard.on_before_tool_call(&context)) })
        })
    }

    /// Hook for `AgentOptions::after_tool_call`.
    #[must_use]
    #[cfg(test)]
    fn after_tool_call_hook(&self) -> pa_agent::agent_loop::AfterToolCallFn {
        let guard = self.clone();
        Arc::new(move |context, _signal| {
            let guard = guard.clone();
            Box::pin(async move { Ok(guard.on_after_tool_call(&context)) })
        })
    }

    /// Evaluates whether a tool call should be blocked before execution.
    pub(crate) fn on_before_tool_call(
        &self,
        context: &BeforeToolCallContext,
    ) -> Option<BeforeToolCallResult> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sync_user_messages(&context.context.messages);
        if state.phase == GuardPhase::Active {
            return None;
        }
        let reason = state
            .halt_reason
            .as_deref()
            .unwrap_or("repeated spin loop detected");
        Some(BeforeToolCallResult {
            block: true,
            reason: Some(format!(
                "<loop_guard>Tool call blocked: loop guard halted further tool execution ({reason}). Provide a concise final text-only response without calling tools.</loop_guard>"
            )),
        })
    }

    /// Records a completed tool call and returns a Stage 1 nudge or Stage 2 halt
    /// notice when any signal crosses its threshold.
    pub(crate) fn on_after_tool_call(
        &self,
        context: &AfterToolCallContext,
    ) -> Option<AfterToolCallResult> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sync_user_messages(&context.context.messages);

        if state.phase != GuardPhase::Active {
            return None;
        }

        let tool_name = context.tool_call.name.as_str();
        let output_text = extract_output_text(&context.result.content);
        let mut fingerprint_output = output_text.clone();
        if let Some(reads) = context
            .result
            .details
            .get("transcriptReads")
            .and_then(|v| v.as_array())
        {
            for r in reads {
                let first = r.get("first").and_then(Value::as_i64).unwrap_or(-1);
                let returned = r.get("returned").and_then(Value::as_u64).unwrap_or(0);
                let agent = r.get("agent").and_then(|v| v.as_str()).unwrap_or("");
                let role = r.get("role").and_then(|v| v.as_str()).unwrap_or("");
                write!(
                    &mut fingerprint_output,
                    "\0tr:{first}:{returned}:{agent}:{role}"
                )
                .expect("writing to a String cannot fail");
            }
        }
        let canonical_args = canonicalize_args(&context.args);
        let call_fp = call_fingerprint(tool_name, &canonical_args, &fingerprint_output);

        // Signal 1: identical error signature streak.
        let mut error_summary: Option<String> = None;
        if is_tool_error(context.is_error, &context.result.details) {
            let sig = error_signature(tool_name, &context.result.details, &output_text);
            if state.last_error_sig.as_deref() == Some(sig.as_str()) {
                state.error_streak += 1;
            } else {
                state.last_error_sig = Some(sig.clone());
                state.error_streak = 1;
            }
            error_summary = Some(sig);
        } else {
            state.last_error_sig = None;
            state.error_streak = 0;
        }

        // Signal 2: identical (tool, trimmed_args, output_text) streak.
        if state.last_call_fp == Some(call_fp) {
            state.identical_streak += 1;
        } else {
            state.last_call_fp = Some(call_fp);
            state.identical_streak = 1;
        }

        // Signal 3: alternating 2-call A-B cycle (A != B).
        if state.call_history.len() == MAX_CALL_HISTORY {
            state.call_history.pop_front();
        }
        state.call_history.push_back(call_fp);
        let cycles = alternating_cycle_count(&state.call_history);
        if cycles < CYCLE_WARN_COUNT {
            state.warned_cycle = false;
        }

        // Check Stage 2 halt thresholds first (halt overrides warn).
        let halt_reason = if state.error_streak >= ERROR_HALT_STREAK {
            Some(format!(
                "{} consecutive identical errors ({})",
                state.error_streak,
                error_summary.as_deref().unwrap_or(tool_name)
            ))
        } else if state.identical_streak >= IDENTICAL_HALT_STREAK {
            Some(format!(
                "{} consecutive identical `{tool_name}` calls with identical output",
                state.identical_streak
            ))
        } else if cycles >= CYCLE_HALT_COUNT {
            Some(format!(
                "{cycles} consecutive alternating 2-call cycles with identical outputs"
            ))
        } else {
            None
        };

        if let Some(reason) = halt_reason {
            state.phase = GuardPhase::HaltPendingFinalTurn;
            state.halt_reason = Some(reason.clone());
            let notice = format!(
                "<loop_guard>Loop guard halted further tool execution ({reason}). You have one final text-only turn: do not call any more tools; summarize your progress, the blocker, and next steps.</loop_guard>"
            );
            return Some(AfterToolCallResult {
                content: Some(append_notice(&context.result.content, &notice)),
                ..Default::default()
            });
        }

        // Check Stage 1 warning thresholds.
        let mut warn_notice = if state.error_streak == ERROR_WARN_STREAK {
            Some(format!(
                "<loop_guard>Detected {} consecutive identical tool errors ({}). Change your approach or inspect the root cause instead of repeating the same failing call.</loop_guard>",
                state.error_streak,
                error_summary.as_deref().unwrap_or(tool_name)
            ))
        } else if state.identical_streak == IDENTICAL_WARN_STREAK {
            Some(format!(
                "<loop_guard>Detected {} consecutive identical `{tool_name}` calls producing the exact same output. Change your approach instead of repeating the same call.</loop_guard>",
                state.identical_streak
            ))
        } else if cycles == CYCLE_WARN_COUNT && !state.warned_cycle {
            state.warned_cycle = true;
            Some(format!(
                "<loop_guard>Detected {cycles} consecutive alternating 2-call cycles producing identical outputs. Break the cycle with a different strategy.</loop_guard>"
            ))
        } else {
            None
        };

        let details = &context.result.details;
        let env_failure = [Some(output_text.as_str()), error_summary.as_deref()]
            .into_iter()
            .chain(["stdout", "stderr", "result"].map(|key| details[key].as_str()))
            .flatten()
            .any(|text| {
                let bytes = &text.as_bytes()[..text.len().min(ENV_SCAN_BYTES)];
                ENV_FAILURE_PATTERNS.split('|').any(|p| {
                    let p = p.as_bytes();
                    bytes.windows(p.len()).any(|w| w.eq_ignore_ascii_case(p))
                })
            });
        let clean = !env_failure && error_summary.is_none();
        let code = context.args["code"].as_str().unwrap_or("");
        let code = &code[..code.floor_char_boundary(ENV_SCAN_BYTES)];
        let edited = details.get("diffs").is_some()
            || matches!(tool_name, "edit" | "apply_patch")
            || state.env_window != 0
                && ["edit(", "edit.run(", "apply_patch", ".write"]
                    .iter()
                    .any(|p| code.contains(p));
        // A clean step ends a warned episode; before that it is just a gap in the window.
        if clean && (edited || state.env_cooldown.is_some()) {
            state.env_window = 0;
            state.env_cooldown = None;
        } else {
            state.env_window = (state.env_window << 1 | u8::from(env_failure)) & 0b11_1111;
            if env_failure
                && state.env_window.count_ones() >= 4
                && state.env_cooldown.is_none_or(|turns| turns == 0)
            {
                state.env_cooldown = Some(12);
                warn_notice.get_or_insert_with(|| "<loop_guard>Several recent calls hit network or permission errors. Check the environment constraints and try a local alternative before retrying.</loop_guard>".to_string());
            }
        }

        warn_notice.map(|notice| AfterToolCallResult {
            content: Some(append_notice(&context.result.content, &notice)),
            ..Default::default()
        })
    }

    /// Evaluates turn-end stopping for the loop guard.
    ///
    /// Returns:
    /// - `None`: guard is active; defer to downstream hooks (e.g. daemon threshold yield).
    /// - `Some(false)`: halt just triggered this turn; allow one final text-only turn.
    /// - `Some(true)`: the final turn completed (or guard is already halted); stop immediately.
    pub(crate) fn should_stop_after_turn(
        &self,
        context: &ShouldStopAfterTurnContext,
    ) -> Option<bool> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sync_user_messages(&context.context.messages);
        state.env_cooldown = state.env_cooldown.map(|turns| turns.saturating_sub(1));
        match state.phase {
            GuardPhase::Active => None,
            GuardPhase::HaltPendingFinalTurn => {
                state.phase = GuardPhase::FinalTurnInProgress;
                Some(false)
            }
            GuardPhase::FinalTurnInProgress => {
                state.phase = GuardPhase::Halted;
                Some(true)
            }
            GuardPhase::Halted => Some(true),
        }
    }
}

fn user_message_marker(messages: &[AgentMessage]) -> (usize, Option<i64>) {
    let mut count = 0usize;
    let mut last_ts = None;
    for msg in messages {
        if let AgentMessage::Standard(Message::User(user)) = msg {
            count += 1;
            last_ts = Some(user.timestamp);
        }
    }
    (count, last_ts)
}

fn is_tool_error(is_error: bool, details: &Value) -> bool {
    is_error
        || details
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|status| status.eq_ignore_ascii_case("error"))
}

fn extract_output_text(content: &[ToolResultContent]) -> String {
    let mut out = String::new();
    for block in content {
        if let ToolResultContent::Text(tc) = block {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&tc.text);
        }
    }
    out.trim().to_string()
}

fn canonicalize_args(value: &Value) -> String {
    fn normalize(v: &Value) -> Value {
        match v {
            Value::String(s) => Value::String(s.trim().to_string()),
            Value::Array(items) => Value::Array(items.iter().map(normalize).collect()),
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut sorted = serde_json::Map::with_capacity(map.len());
                for key in keys {
                    sorted.insert(key.clone(), normalize(&map[key]));
                }
                Value::Object(sorted)
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => v.clone(),
        }
    }
    serde_json::to_string(&normalize(value)).unwrap_or_default()
}

fn call_fingerprint(tool_name: &str, canonical_args: &str, output_text: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(tool_name.as_bytes());
    hasher.update([0u8]);
    hasher.update(canonical_args.as_bytes());
    hasher.update([0u8]);
    hasher.update(output_text.as_bytes());
    hasher.finalize().into()
}

fn strip_cell_numbers(input: &str) -> String {
    if !input.contains("<cell-") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("<cell-") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + "<cell-".len()..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after.as_bytes().get(digits) == Some(&b'>') {
            out.push_str("<cell-N>");
            rest = &after[digits + 1..];
        } else {
            out.push_str("<cell-");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn truncate_chars(input: &str, max_chars: usize) -> &str {
    match input.char_indices().nth(max_chars) {
        Some((idx, _)) => &input[..idx],
        None => input,
    }
}

fn error_signature(tool_name: &str, details: &Value, output_text: &str) -> String {
    if let Some(err) = details.get("error") {
        let ename = err
            .get("ename")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let evalue = err
            .get("evalue")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !ename.is_empty() || !evalue.is_empty() {
            let norm = strip_cell_numbers(evalue);
            let clipped = truncate_chars(&norm, MAX_ERROR_SUMMARY_CHARS);
            return format!("{tool_name}::{ename}:{clipped}");
        }
    }
    let summary = if output_text.contains("Traceback (most recent call last):") {
        output_text
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("")
    } else {
        output_text.trim()
    };
    let norm = strip_cell_numbers(summary);
    let clipped = truncate_chars(&norm, MAX_ERROR_SUMMARY_CHARS);
    format!("{tool_name}::{clipped}")
}

fn alternating_cycle_count(history: &VecDeque<[u8; 32]>) -> usize {
    let n = history.len();
    if n < 2 {
        return 0;
    }
    let a = history[n - 2];
    let b = history[n - 1];
    if a == b {
        return 0;
    }
    let mut cycles = 1;
    let mut idx = n - 2;
    while idx >= 2 && history[idx - 2] == a && history[idx - 1] == b {
        cycles += 1;
        idx -= 2;
    }
    cycles
}

fn append_notice(content: &[ToolResultContent], notice: &str) -> Vec<ToolResultContent> {
    let mut out = content.to_vec();
    if let Some(ToolResultContent::Text(last)) = out.last_mut() {
        if !last.text.is_empty() {
            last.text.push_str("\n\n");
        }
        last.text.push_str(notice);
    } else {
        out.push(ToolResultContent::text(notice));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_agent::types::{
        AgentContext, AgentToolResult, AssistantMessage, StopReason, ToolCall, Usage, UserContent,
        UserMessage,
    };
    use serde_json::json;

    fn user_msg(text: &str, timestamp: i64) -> AgentMessage {
        AgentMessage::Standard(Message::User(UserMessage {
            content: UserContent::Text(text.to_string()),
            timestamp,
        }))
    }

    fn dummy_assistant() -> AssistantMessage {
        AssistantMessage {
            content: Vec::new(),
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test".to_string(),
            response_model: None,
            response_id: None,
            usage: Usage::zero(),
            stop_reason: StopReason::ToolUse,
            stop_reason_raw: None,
            error_message: None,
            diagnostics: None,
            timestamp: 0,
        }
    }

    fn make_context(messages: Vec<AgentMessage>) -> AgentContext {
        AgentContext {
            system_prompt: String::new(),
            messages,
            tools: Vec::new(),
        }
    }

    fn before_ctx(messages: &[AgentMessage], tool: &str, args: Value) -> BeforeToolCallContext {
        BeforeToolCallContext {
            assistant_message: dummy_assistant(),
            tool_call: ToolCall {
                id: "tc1".to_string(),
                name: tool.to_string(),
                arguments: args.clone(),
                thought_signature: None,
            },
            args,
            context: make_context(messages.to_vec()),
        }
    }

    fn after_ctx(
        messages: &[AgentMessage],
        tool: &str,
        args: Value,
        output: &str,
        details: Value,
        is_error: bool,
    ) -> AfterToolCallContext {
        AfterToolCallContext {
            assistant_message: dummy_assistant(),
            tool_call: ToolCall {
                id: "tc1".to_string(),
                name: tool.to_string(),
                arguments: args.clone(),
                thought_signature: None,
            },
            args,
            result: AgentToolResult {
                content: vec![ToolResultContent::text(output)],
                details,
                terminate: None,
            },
            is_error,
            context: make_context(messages.to_vec()),
        }
    }

    fn stop_ctx(messages: &[AgentMessage]) -> ShouldStopAfterTurnContext {
        ShouldStopAfterTurnContext {
            message: dummy_assistant(),
            tool_results: Vec::new(),
            context: make_context(messages.to_vec()),
            new_messages: Vec::new(),
        }
    }

    fn result_text(res: &AfterToolCallResult) -> String {
        res.content
            .as_deref()
            .map(extract_output_text)
            .unwrap_or_default()
    }

    #[test]
    fn environment_advisory_is_windowed_and_nonblocking() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("work", 100)];
        let before = before_ctx(&msgs, "python_repl", json!({}));
        let probe = |step: usize, output: &str| {
            let code = if matches!(step, 4 | 5) {
                format!("path_{step}.write_text(data)") // raised and masked failures
            } else {
                format!("probe_{step}()")
            };
            let args = json!({"code": code});
            let mut ctx = after_ctx(&msgs, "python_repl", args, output, json!({}), step == 4);
            if step == 0 || step == 2 {
                ctx.result.content.clear();
                ctx.result.details[["stdout", "stderr"][step / 2]] = json!(output);
            }
            guard.on_after_tool_call(&ctx)
        };
        let outputs = "Temporary failure in name resolution|ok|Could not resolve host|ok|Network is unreachable|Permission denied";
        for (step, output) in outputs.split('|').enumerate() {
            assert_eq!(probe(step, output).is_some(), step == 5);
            assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), None);
        }
        for step in 6..17 {
            assert!(probe(step, "Connection refused").is_none());
            assert!(guard.on_before_tool_call(&before).is_none());
            assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), None);
        }
        assert!(probe(17, "Operation not permitted").is_some());
        assert!(probe(18, "ok").is_none());
        for step in 19..23 {
            assert_eq!(probe(step, "Permission denied").is_some(), step == 22);
        }
        assert!(probe(23, "local work succeeded").is_none());
        for step in 24..27 {
            assert!(probe(step, "Permission denied").is_none());
        }
        let is_error = false;
        let edited = after_ctx(&msgs, "edit", json!({}), "edited", json!({}), is_error);
        assert!(guard.on_after_tool_call(&edited).is_none());
        for step in 27..31 {
            assert_eq!(probe(step, "Permission denied").is_some(), step == 30);
        }
    }

    #[test]
    fn error_streak_warns_at_4_and_halts_at_6_including_details_status_error() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("solve it", 100)];

        // Simulate tool_bridge.rs dropping `is_error` while keeping `details["status"] == "error"`.
        for i in 1..=6 {
            let args = json!({ "code": format!("attempt({i})") });
            let details = json!({
                "status": "error",
                "error": {
                    "ename": "SyntaxError",
                    "evalue": format!("invalid syntax (<cell-{i}>, line 1)"),
                }
            });
            let res = guard.on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                args,
                &format!("SyntaxError: invalid syntax (<cell-{i}>, line 1)"),
                details,
                false,
            ));
            match i {
                1..=3 | 5 => assert!(res.is_none(), "unexpected trigger at step {i}"),
                4 => {
                    let text = result_text(res.as_ref().expect("warn at 4"));
                    assert!(text.contains("<loop_guard>"));
                    assert!(text.contains("4 consecutive identical tool errors"));
                    assert!(guard.should_stop_after_turn(&stop_ctx(&msgs)).is_none());
                }
                6 => {
                    let text = result_text(res.as_ref().expect("halt at 6"));
                    assert!(text.contains("<loop_guard>"));
                    assert!(text.contains("halted further tool execution"));
                }
                _ => unreachable!(),
            }
        }

        // Turn N ends: allow 1 final text-only turn.
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), Some(false));
        // Any tool call on the final turn is blocked.
        let blocked = guard
            .on_before_tool_call(&before_ctx(&msgs, "python_repl", json!({"code": "1"})))
            .expect("tool call must be blocked on final turn");
        assert!(blocked.block);
        assert!(blocked.reason.unwrap().contains("<loop_guard>"));
        // Final turn ends: stop immediately.
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), Some(true));
    }

    #[test]
    fn error_streak_resets_on_different_error_or_success() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("work", 100)];

        for i in 1..=3 {
            assert!(guard
                .on_after_tool_call(&after_ctx(
                    &msgs,
                    "python_repl",
                    json!({"code": format!("bad_{i}()")}),
                    "ValueError: boom",
                    json!({"status": "error", "error": {"ename": "ValueError", "evalue": "boom"}}),
                    true,
                ))
                .is_none());
        }
        // Different error resets streak to 1.
        assert!(guard
            .on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                json!({"code": "other()"}),
                "KeyError: 'k'",
                json!({"status": "error", "error": {"ename": "KeyError", "evalue": "'k'"}}),
                true,
            ))
            .is_none());
        // Success resets streak to 0.
        assert!(guard
            .on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                json!({"code": "ok()"}),
                "done",
                json!({"status": "ok"}),
                false,
            ))
            .is_none());
        // 3 more identical errors still below warn threshold of 4.
        for i in 1..=3 {
            assert!(guard
                .on_after_tool_call(&after_ctx(
                    &msgs,
                    "python_repl",
                    json!({"code": format!("again_{i}()")}),
                    "ValueError: boom",
                    json!({"status": "error", "error": {"ename": "ValueError", "evalue": "boom"}}),
                    true,
                ))
                .is_none());
        }
    }

    #[test]
    fn identical_call_and_output_warns_at_3_and_halts_at_5() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("check status", 100)];

        let variants = [
            json!({"code": "check()"}),
            json!({"code": "  check()  "}),
            json!({"code": "check()\n"}),
            json!({"code": "\tcheck()"}),
            json!({"code": "check()"}),
        ];
        for (idx, args) in variants.into_iter().enumerate() {
            let step = idx + 1;
            let res = guard.on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                args,
                "still pending",
                json!({"status": "ok"}),
                false,
            ));
            match step {
                1 | 2 | 4 => assert!(res.is_none(), "unexpected trigger at step {step}"),
                3 => {
                    let text = result_text(res.as_ref().expect("warn at 3"));
                    assert!(text.contains("3 consecutive identical `python_repl` calls"));
                }
                5 => {
                    let text = result_text(res.as_ref().expect("halt at 5"));
                    assert!(text.contains("halted further tool execution"));
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), Some(false));
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs)), Some(true));
    }

    #[test]
    fn alternating_ab_cycle_warns_at_3_cycles_and_halts_at_4_cycles() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("debug", 100)];

        for step in 1..=8 {
            let (code, output) = if step % 2 == 1 {
                ("inspect_a()", "state_a")
            } else {
                ("inspect_b()", "state_b")
            };
            let res = guard.on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                json!({"code": code}),
                output,
                json!({"status": "ok"}),
                false,
            ));
            match step {
                1..=5 | 7 => assert!(res.is_none(), "unexpected trigger at step {step}"),
                6 => {
                    let text = result_text(res.as_ref().expect("warn at 3 cycles (6 calls)"));
                    assert!(text.contains("3 consecutive alternating 2-call cycles"));
                }
                8 => {
                    let text = result_text(res.as_ref().expect("halt at 4 cycles (8 calls)"));
                    assert!(text.contains("halted further tool execution"));
                    assert!(text.contains("4 consecutive alternating 2-call cycles"));
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn never_trips_on_distinct_calls_with_identical_short_or_empty_output() {
        let guard = LoopGuard::new();
        let msgs = vec![user_msg("run 40 distinct steps", 100)];

        for i in 0..40 {
            let output = if i % 2 == 0 { "" } else { "ok" };
            let res = guard.on_after_tool_call(&after_ctx(
                &msgs,
                "python_repl",
                json!({"code": format!("step_{i} = {i}")}),
                output,
                json!({"status": "ok"}),
                false,
            ));
            assert!(res.is_none(), "false positive on distinct step {i}");
            assert!(guard
                .on_before_tool_call(&before_ctx(
                    &msgs,
                    "python_repl",
                    json!({"code": format!("next_{i}")})
                ))
                .is_none());
            assert!(guard.should_stop_after_turn(&stop_ctx(&msgs)).is_none());
        }
    }

    #[test]
    fn auto_resets_on_new_user_message_after_halt() {
        let guard = LoopGuard::new();
        let msgs1 = vec![user_msg("first prompt", 100)];

        for _ in 0..5 {
            let _ = guard.on_after_tool_call(&after_ctx(
                &msgs1,
                "python_repl",
                json!({"code": "noop()"}),
                "same",
                json!({"status": "ok"}),
                false,
            ));
        }
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs1)), Some(false));
        assert_eq!(guard.should_stop_after_turn(&stop_ctx(&msgs1)), Some(true));
        assert!(guard
            .on_before_tool_call(&before_ctx(&msgs1, "python_repl", json!({"code": "1"})))
            .is_some_and(|r| r.block));

        // Interactive user sends a new prompt: guard must reset completely.
        let msgs2 = vec![
            user_msg("first prompt", 100),
            user_msg("try a different file", 200),
        ];
        assert!(guard
            .on_before_tool_call(&before_ctx(&msgs2, "python_repl", json!({"code": "1"})))
            .is_none());
        assert!(guard.should_stop_after_turn(&stop_ctx(&msgs2)).is_none());
    }

    #[test]
    fn mid_run_compaction_cannot_evade_guard_but_later_user_message_still_resets() {
        let guard = LoopGuard::new();
        let before_compaction = vec![
            user_msg("turn 1", 100),
            user_msg("turn 2", 200),
            user_msg("turn 3", 300),
        ];

        // 4 identical errors -> Stage 1 warning.
        for i in 1..=4 {
            let res = guard.on_after_tool_call(&after_ctx(
                &before_compaction,
                "python_repl",
                json!({"code": format!("fail_{i}()")}),
                "RuntimeError: stuck",
                json!({"status": "error", "error": {"ename": "RuntimeError", "evalue": "stuck"}}),
                true,
            ));
            assert_eq!(res.is_some(), i == 4);
        }

        // Compaction removes older user messages (0 user messages left, only summary).
        let after_compaction: Vec<AgentMessage> = Vec::new();
        assert!(guard
            .on_after_tool_call(&after_ctx(
                &after_compaction,
                "python_repl",
                json!({"code": "fail_5()"}),
                "RuntimeError: stuck",
                json!({"status": "error", "error": {"ename": "RuntimeError", "evalue": "stuck"}}),
                true,
            ))
            .is_none());
        // 6th identical error still halts!
        let sixth = guard
            .on_after_tool_call(&after_ctx(
                &after_compaction,
                "python_repl",
                json!({"code": "fail_6()"}),
                "RuntimeError: stuck",
                json!({"status": "error", "error": {"ename": "RuntimeError", "evalue": "stuck"}}),
                true,
            ))
            .expect("must halt at 6 despite mid-run compaction");
        assert!(result_text(&sixth).contains("halted further tool execution"));
        assert_eq!(
            guard.should_stop_after_turn(&stop_ctx(&after_compaction)),
            Some(false)
        );
        assert_eq!(
            guard.should_stop_after_turn(&stop_ctx(&after_compaction)),
            Some(true)
        );

        // A new user message after compaction + halt still resets cleanly (even if ts == 0).
        let fresh_user = vec![user_msg("new task", 0)];
        assert!(guard
            .on_before_tool_call(&before_ctx(
                &fresh_user,
                "python_repl",
                json!({"code": "1"})
            ))
            .is_none());
        assert!(guard
            .should_stop_after_turn(&stop_ctx(&fresh_user))
            .is_none());
    }

    struct CountingTool {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl pa_agent::types::AgentTool for CountingTool {
        fn name(&self) -> &'static str {
            "python_repl"
        }

        fn description(&self) -> &'static str {
            "counting test tool"
        }

        fn parameters(&self) -> &Value {
            static SCHEMA: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
            SCHEMA.get_or_init(|| {
                json!({
                    "type": "object",
                    "properties": { "code": { "type": "string" } },
                    "required": ["code"]
                })
            })
        }

        fn label(&self) -> &'static str {
            "python_repl"
        }

        fn execute(
            self: Arc<Self>,
            _tool_call_id: String,
            _params: Value,
            _signal: pa_agent::abort::AbortSignal,
            _on_update: pa_agent::types::AgentToolUpdateCallback,
        ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
            let calls = Arc::clone(&self.calls);
            Box::pin(async move {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(AgentToolResult {
                    content: vec![ToolResultContent::text("still unchanged")],
                    details: json!({ "status": "ok" }),
                    terminate: None,
                })
            })
        }
    }

    fn test_model() -> pa_agent::types::Model {
        pa_agent::types::Model {
            id: "test-model".to_string(),
            name: "Test".to_string(),
            api: "test".to_string(),
            provider: "test".to_string(),
            base_url: "http://localhost".to_string(),
            reasoning: false,
            cost: pa_agent::types::UsageCost::default(),
            context_window: 128_000,
            max_tokens: 4_096,
            max_tokens_explicit: false,
        }
    }

    #[tokio::test]
    async fn agent_loop_preserves_final_text_turn_after_stage2_halt_and_skips_boundary() {
        let model = test_model();
        let provider = Arc::new(pa_agent::scripted::ScriptedProvider::new(model.clone()));
        for i in 1..=5 {
            provider.push_tool_call_turn(
                None,
                vec![(&format!("c{i}"), "python_repl", json!({"code": "poll()"}))],
            );
        }
        provider.push_text_turn("Final summary after loop guard halt.");

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let boundary_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let guard = LoopGuard::new();
        let agent = pa_agent::agent::Agent::new(pa_agent::agent::AgentOptions {
            initial_state: pa_agent::agent::AgentInitialState {
                model: Some(model),
                tools: Some(vec![Arc::new(CountingTool {
                    calls: Arc::clone(&calls),
                })]),
                ..Default::default()
            },
            stream_fn: Some(provider.stream_fn()),
            before_tool_call: Some(guard.before_tool_call_hook()),
            after_tool_call: Some(guard.after_tool_call_hook()),
            should_stop_after_turn: Some({
                let guard = guard.clone();
                let boundary_hits = Arc::clone(&boundary_hits);
                Arc::new(move |context| {
                    let guard = guard.clone();
                    let boundary_hits = Arc::clone(&boundary_hits);
                    Box::pin(async move {
                        if let Some(stop) = guard.should_stop_after_turn(&context) {
                            return Ok(stop);
                        }
                        boundary_hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok(false)
                    })
                })
            }),
            ..Default::default()
        });

        agent.prompt("check job").await.expect("prompt succeeds");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 5);
        // Boundary only ran on the 4 pre-halt turns, not on the halt turn or final turn.
        assert_eq!(boundary_hits.load(std::sync::atomic::Ordering::SeqCst), 4);

        let messages = agent.state().await.messages;
        let last_assistant_text = messages.iter().rev().find_map(|msg| match msg {
            AgentMessage::Standard(Message::Assistant(a)) => {
                a.content.iter().find_map(|c| match c {
                    pa_agent::types::AssistantContent::Text(t) => Some(t.text.clone()),
                    _ => None,
                })
            }
            _ => None,
        });
        assert_eq!(
            last_assistant_text.as_deref(),
            Some("Final summary after loop guard halt.")
        );
    }

    #[tokio::test]
    async fn agent_loop_blocks_stubborn_tool_call_on_final_turn_and_stops() {
        let model = test_model();
        let provider = Arc::new(pa_agent::scripted::ScriptedProvider::new(model.clone()));
        for i in 1..=7 {
            provider.push_tool_call_turn(
                None,
                vec![(&format!("c{i}"), "python_repl", json!({"code": "poll()"}))],
            );
        }

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let guard = LoopGuard::new();
        let agent = pa_agent::agent::Agent::new(pa_agent::agent::AgentOptions {
            initial_state: pa_agent::agent::AgentInitialState {
                model: Some(model),
                tools: Some(vec![Arc::new(CountingTool {
                    calls: Arc::clone(&calls),
                })]),
                ..Default::default()
            },
            stream_fn: Some(provider.stream_fn()),
            before_tool_call: Some(guard.before_tool_call_hook()),
            after_tool_call: Some(guard.after_tool_call_hook()),
            should_stop_after_turn: Some({
                let guard = guard.clone();
                Arc::new(move |context| {
                    let guard = guard.clone();
                    Box::pin(
                        async move { Ok(guard.should_stop_after_turn(&context).unwrap_or(false)) },
                    )
                })
            }),
            ..Default::default()
        });

        agent.prompt("spin forever").await.expect("prompt succeeds");
        // Calls 1..=5 execute; call 6 is blocked by before_tool_call; call 7 is never reached.
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 5);
        assert_eq!(provider.calls().len(), 6);
    }
}
