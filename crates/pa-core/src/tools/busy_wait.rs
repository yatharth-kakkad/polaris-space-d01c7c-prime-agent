//! Busy-wait spin circuit-breaker.
//!
//! Eval transcripts showed runaway polling loops inside one assistant run:
//! thousands of consecutive `print('idle-a')` / `print('idle-b')` no-op
//! cells, hundreds of `rlm.inbox.read()` / `.done()` probe cells, and
//! hundreds of byte-identical `bash('ls /proc/<pid> ...')` re-issues. Each
//! cell burns a full model round trip while the real work runs on in the
//! background, so the loop only stops when the task's budget does.
//!
//! [`BusyWaitSpinDetector`] watches polling streaks and interleaved probes
//! within one run. Yielding uses the same `terminate` path as `rlm.end_turn()`:
//! children, background cells, and bash handles keep running and can wake us.

use std::hash::{DefaultHasher, Hash, Hasher};

use super::ipython::ExecuteResult;

/// Cells at or under this size are candidates for the polling classifier
/// and the identical-skeleton streak rule.
pub const MAX_POLLING_CELL_CHARS: usize = 240;

/// Consecutive polling cells before the warning is appended to the tool
/// output.
pub const WARN_STREAK: u32 = 4;

/// Consecutive polling cells before the turn is force-ended.
pub const END_STREAK: u32 = 6;

/// String literals at or under this length collapse in the normalized
/// skeleton (`print('idle-a')` and `print('idle-n30')` both become
/// `print(<str>)`). Longer literals stay verbatim so distinct real code
/// keeps distinct skeletons.
const SHORT_LITERAL_CHARS: usize = 32;

/// The maximum number of lines a cell may span and still classify as a
/// polling cell.
const MAX_POLLING_CELL_LINES: usize = 8;

/// The warning appended to the `python_repl` output at [`WARN_STREAK`].
pub const SPIN_WARNING_MESSAGE: &str = "[harness warning] Detected repeated busy-wait polling cells. Stop polling and end your turn now with one short plain-text line; the harness will wake you automatically when background work finishes.";

/// The notice appended to the `python_repl` output when the turn is
/// force-ended at [`END_STREAK`].
pub const SPIN_END_TURN_MESSAGE: &str = "[harness notice] Ended turn automatically after repeated busy-wait polling cells. Background work continues running and will wake you when finished.";

/// The shared detector handle: the session engine keeps one for the
/// per-run reset while the ipython tool feeds it cells.
pub type BusyWaitSpinDetectorHandle = std::sync::Arc<std::sync::Mutex<BusyWaitSpinDetector>>;

#[must_use]
pub(crate) fn should_reset_spin_detector(event: &pa_agent::types::AgentEvent) -> bool {
    matches!(
        event,
        pa_agent::types::AgentEvent::MessageStart { message }
            if !matches!(message.role(), "assistant" | "toolResult")
    )
}

/// What the detector asks the caller to do after one observed cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinAction {
    /// The cell changed nothing; keep watching.
    None,
    /// Append [`SPIN_WARNING_MESSAGE`] to this cell's tool output.
    Warn,
    /// Append [`SPIN_END_TURN_MESSAGE`] and end the turn cleanly (the
    /// `rlm.end_turn()` terminate path: background work is untouched).
    EndTurn,
}

type ChildCount =
    dyn Fn() -> futures::future::BoxFuture<'static, anyhow::Result<usize>> + Send + Sync;

/// Per-run polling history, reset on a new user or notice turn.
#[derive(Default)]
pub struct BusyWaitSpinDetector {
    streak: u32,
    probes: u8,
    recent_probes: Vec<u64>,
    warned: bool,
    last_skeleton: Option<String>,
    pub(crate) child_count: Option<Box<ChildCount>>,
}

impl BusyWaitSpinDetector {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.streak = 0;
        self.probes = 0;
        self.recent_probes.clear();
        self.warned = false;
        self.last_skeleton = None;
    }

    pub fn observe(&mut self, code: &str, has_bg_work: bool) -> SpinAction {
        self.observe_result(code, has_bg_work, &ExecuteResult::default())
    }

    pub(super) fn observe_result(
        &mut self,
        code: &str,
        has_bg_work: bool,
        result: &ExecuteResult,
    ) -> SpinAction {
        if !result.inbox_messages.is_empty() || result.detached.is_some() {
            self.reset();
            return SpinAction::None;
        }
        let skeleton = (code.len() <= MAX_POLLING_CELL_CHARS).then(|| normalize_for_spin(code));
        let repeated = skeleton.is_some() && self.last_skeleton == skeleton;
        let cell = if has_bg_work || repeated {
            classify(code, has_bg_work)
        } else {
            Cell::Work
        };
        if cell == Cell::Probe {
            // Keep a bounded recent set of exact probe keys (code + stable
            // transcript-read pagination metadata, excluding volatile counters).
            // Novel advancing probes (start=0/2/4/6/8 or distinct targets) do
            // not count as spins; repeated or alternating probes (A/B, A/B/C,
            // or identical list_subagents() calls) hit the recent set and count.
            let mut key = DefaultHasher::new();
            let probe = code.trim();
            // Varying a plain timer is not a new target. Keep distinct job IDs,
            // transcript pages and all other probes separate.
            let delay = probe
                .strip_prefix("await asyncio.sleep(")
                .or_else(|| probe.strip_prefix("time.sleep("))
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.trim().parse::<f64>().ok());
            if delay.is_some() {
                "sleep".hash(&mut key);
            } else {
                probe.hash(&mut key);
            }
            for r in &result.transcript_reads {
                r.get("first")
                    .and_then(serde_json::Value::as_i64)
                    .hash(&mut key);
                r.get("returned")
                    .and_then(serde_json::Value::as_u64)
                    .hash(&mut key);
                r.get("agent").and_then(|v| v.as_str()).hash(&mut key);
                r.get("role").and_then(|v| v.as_str()).hash(&mut key);
                if let Some(roles) = r.get("roles").and_then(|v| v.as_array()) {
                    for role in roles {
                        role.as_str().hash(&mut key);
                    }
                }
            }
            let k = key.finish();
            let seen_recently = self.recent_probes.contains(&k);
            if !seen_recently {
                let had_prior = !self.recent_probes.is_empty();
                if self.recent_probes.len() >= 4 {
                    self.recent_probes.remove(0);
                }
                self.recent_probes.push(k);
                if had_prior {
                    self.streak = 0;
                    self.probes = 0;
                    self.warned = false;
                }
            }
        }
        if cell == Cell::Work {
            self.streak = 0;
            self.warned = false;
        } else {
            self.streak += 1;
        }
        self.last_skeleton = skeleton;
        // Only live probes enter the eight-cell window; idle prints and
        // uninterrupted streaks retain their existing consecutive rules.
        let probe = has_bg_work && cell == Cell::Probe;
        self.probes = (self.probes << 1) | u8::from(probe);
        if self.streak >= END_STREAK || (probe && self.streak < 5 && self.probes.count_ones() >= 5)
        {
            self.reset();
            return SpinAction::EndTurn;
        }
        let warn = probe && (self.probes & 0b0011_1111).count_ones() >= WARN_STREAK;
        if (self.streak == WARN_STREAK || warn) && !self.warned {
            self.warned = true;
            return SpinAction::Warn;
        }
        SpinAction::None
    }

    /// The current consecutive polling-cell count.
    #[must_use]
    pub fn streak(&self) -> u32 {
        self.streak
    }
}

/// Collapse a cell to a skeleton that survives cosmetic re-issues:
/// whitespace runs become one space, short string literals become
/// `<str>`, and alphanumeric runs containing a digit become `<n>`
/// (`print('idle-a')`, `print('idle-b')`, and `print('idle-n30')` all
/// normalize to `print(<str>)`; `task6.done()` and `task7.done()` both
/// normalize to `<n>.done()`).
#[must_use]
pub fn normalize_for_spin(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let mut chars = code.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' | '"' => {
                let quote = c;
                let mut literal = String::new();
                let mut closed = false;
                while let Some(inner) = chars.next() {
                    if inner == '\\' {
                        literal.push('\\');
                        if let Some(escaped) = chars.next() {
                            literal.push(escaped);
                        }
                    } else if inner == quote {
                        closed = true;
                        break;
                    } else {
                        literal.push(inner);
                    }
                }
                if closed && literal.chars().count() <= SHORT_LITERAL_CHARS {
                    out.push_str("<str>");
                } else {
                    out.push(quote);
                    out.push_str(&literal);
                    if closed {
                        out.push(quote);
                    }
                }
            }
            c if c.is_alphanumeric() || c == '_' => {
                let mut word = String::new();
                word.push(c);
                while let Some(&next) = chars.peek() {
                    if next.is_alphanumeric() || next == '_' {
                        word.push(next);
                        chars.next();
                    } else {
                        break;
                    }
                }
                if word.chars().any(|c| c.is_ascii_digit()) {
                    out.push_str("<n>");
                } else {
                    out.push_str(&word);
                }
            }
            c if c.is_whitespace() => {
                while let Some(&next) = chars.peek() {
                    if next.is_whitespace() {
                        chars.next();
                    } else {
                        break;
                    }
                }
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            _ => out.push(c),
        }
    }
    out.trim_end().to_string()
}

/// True when a short cell, with background work outstanding, only does
/// passive polling or a no-op: `pass` / `...`, bare literal `print(...)`,
/// inbox/liveness probes (`rlm.inbox.read()`, `.done()`, `.running`,
/// `.poll()`, `.tail(`), process peeks inside a real `bash(...)` call
/// (`ls /proc`, the `ps` command, `pgrep`), or sleeps (`time.sleep`,
/// `asyncio.sleep`). A cell doing real work — distinct code, edits, test
/// runs — never classifies as polling, even when it mentions a marker in
/// a string literal, a comment, or beside substantive statements.
#[must_use]
pub fn is_polling_cell(code: &str, has_bg_work: bool) -> bool {
    has_bg_work && classify(code, has_bg_work) != Cell::Work
}

#[derive(PartialEq, Eq)]
enum Cell {
    Work,
    Idle,
    Probe,
}

/// Simple displays can accompany a probe but are not probes by themselves.
fn classify(code: &str, has_bg_work: bool) -> Cell {
    let trimmed = code.trim();
    if trimmed.len() > MAX_POLLING_CELL_CHARS || trimmed.lines().count() > MAX_POLLING_CELL_LINES {
        return Cell::Work;
    }
    let mut cell = Cell::Idle;
    for statement in statements(trimmed) {
        if is_no_op_statement(&statement) {
            continue;
        }
        if is_probe_statement(&statement, has_bg_work) {
            cell = Cell::Probe;
            continue;
        }
        if !has_bg_work {
            return Cell::Work;
        }
        let display = statement
            .strip_prefix("for ")
            .and_then(|s| s.split_once(':'))
            .filter(|(head, _)| head.contains(" in ") && !head.contains('('))
            .map_or(statement.as_str(), |(_, body)| body.trim());
        if !display.is_empty()
            && !print_call_argument(display)
                .is_some_and(|args| args.split("len(").all(|part| !part.contains('(')))
        {
            return Cell::Work;
        }
        if cell == Cell::Idle {
            cell = Cell::Work;
        }
    }
    cell
}

/// Split a cell into top-level statements: semicolons and newlines at
/// bracket depth zero (outside string literals and comments) end one
/// statement; continuation lines inside brackets and multi-line literals
/// stay with their statement. Comment text is dropped, so a comment-only
/// line yields no statement.
fn statements(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut depth: usize = 0;
    let mut chars = code.chars().peekable();
    let mut in_comment = false;
    while let Some(c) = chars.next() {
        if in_comment {
            if c == '\n' {
                in_comment = false;
                push_statement(&mut out, &mut current);
            }
            continue;
        }
        match c {
            '#' => in_comment = true,
            '\'' | '"' => {
                current.push(c);
                // Scan the whole literal (escape-aware, multi-line safe):
                // its contents are data, never statement structure.
                while let Some(inner) = chars.next() {
                    current.push(inner);
                    if inner == '\\' {
                        if let Some(escaped) = chars.next() {
                            current.push(escaped);
                        }
                        continue;
                    }
                    if inner == c {
                        break;
                    }
                }
            }
            '(' | '[' | '{' => {
                depth += 1;
                current.push(c);
            }
            ')' | ']' | '}' => {
                depth = depth.saturating_sub(1);
                current.push(c);
            }
            ';' if depth == 0 => push_statement(&mut out, &mut current),
            '\n' => {
                if depth == 0 {
                    push_statement(&mut out, &mut current);
                } else {
                    current.push(' ');
                }
            }
            _ => current.push(c),
        }
    }
    push_statement(&mut out, &mut current);
    out
}

fn push_statement(out: &mut Vec<String>, current: &mut String) {
    let statement = current.trim();
    if !statement.is_empty() {
        out.push(statement.to_string());
    }
    current.clear();
}

/// One statement that only probes liveness or output: an inbox read, a
/// `.done()` / `.running` / `.poll()` / `.tail(` check, an in-code sleep,
/// or a `bash(...)` call whose command only peeks at processes. The
/// Python-level markers must appear in executed code — never inside a
/// string literal or comment — and the shell peeks only inside a real
/// `bash(...)` call's command text, so `time.sleep(` in replacement text
/// or `ps` in a path reads as the work it is.
fn is_probe_statement(statement: &str, has_bg_work: bool) -> bool {
    const CODE_MARKERS: &[&str] = &[
        "rlm.collect(",
        "rlm.list_subagents(",
        "rlm.inbox.count(",
        "agent_observe.",
        "rlm.session.messages(",
    ];
    // Existing identical-skeleton probes also count without a live job.
    const REPEAT_MARKERS: &[&str] = &[
        ".done()",
        ".running",
        ".poll()",
        ".tail(",
        "time.sleep(",
        "asyncio.sleep(",
    ];
    let blanked = blank_literals_and_comments(statement);
    if [
        "edit(",
        "apply_patch(",
        "rlm.spawn",
        "agent_message.send(",
        ".write",
        "open(",
    ]
    .iter()
    .any(|marker| blanked.contains(marker))
    {
        return false;
    }
    if !blanked.contains("bash(") {
        // Genuine blocking collect waits (>= 1s literal timeout) are not busy polls.
        if blanked.contains("rlm.collect(")
            && blanked.split(['(', ',', ')']).any(|arg| {
                arg.split_once('=').is_some_and(|(name, value)| {
                    name.trim() == "timeout_ms"
                        && value
                            .trim()
                            .replace('_', "")
                            .parse::<u64>()
                            .is_ok_and(|ms| ms >= 1_000)
                })
            })
        {
            return false;
        }
        if REPEAT_MARKERS.iter().any(|marker| blanked.contains(marker)) {
            return true;
        }
        // A probe may be assigned or displayed, but not fed into arbitrary work.
        let rhs = blanked
            .split_once('=')
            .filter(|(name, _)| name.trim().chars().all(|c| c.is_alphanumeric() || c == '_'))
            .map_or(blanked.as_str(), |(_, rhs)| rhs.trim());
        let call = print_call_argument(rhs)
            .map_or(rhs, |args| {
                let args = args
                    .split_once(',')
                    .filter(|(label, _)| is_literal_value(label.trim()))
                    .map_or(args, |(_, probe)| probe);
                args.rsplit_once(',')
                    .filter(|(_, label)| is_literal_value(label.trim()))
                    .map_or(args, |(probe, _)| probe)
            })
            .trim();
        let call = call
            .strip_prefix("len(")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(call);
        let call = call.strip_prefix("await ").unwrap_or(call).trim_start();
        return (call.starts_with("rlm.inbox.read(")
            || has_bg_work && CODE_MARKERS.iter().any(|marker| call.starts_with(marker)))
            && call
                .strip_suffix(')')
                .is_some_and(|body| !body.contains(')'));
    }
    bash_command_literals(statement)
        .iter()
        .any(|command| contains_shell_peek(command))
}

/// The statement with string-literal contents and comments removed, so
/// marker matching only sees executed code. Literal delimiters stay, so
/// structure (`bash('...')`) remains visible.
fn blank_literals_and_comments(statement: &str) -> String {
    let mut out = String::with_capacity(statement.len());
    let mut chars = statement.chars().peekable();
    let mut in_comment = false;
    while let Some(c) = chars.next() {
        if in_comment {
            if c == '\n' {
                in_comment = false;
            }
            continue;
        }
        match c {
            '#' => in_comment = true,
            '\'' | '"' => {
                out.push(c);
                while let Some(inner) = chars.next() {
                    if inner == '\\' {
                        if let Some(escaped) = chars.next() {
                            let _ = escaped;
                        }
                        continue;
                    }
                    if inner == c {
                        out.push(c);
                        break;
                    }
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// The string-literal arguments of the `bash(...)` calls in one
/// statement: the only place a shell peek (`ps`, `pgrep`, `ls /proc`)
/// counts as polling, since that text IS the command the shell runs.
fn bash_command_literals(statement: &str) -> Vec<String> {
    let mut commands = Vec::new();
    let bytes = statement.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if statement.is_char_boundary(i)
            && statement[i..].starts_with("bash")
            && statement[i + 4..].starts_with('(')
        {
            // Only the call's own identifier: `xbash(` is not `bash(`.
            let before_is_word = i > 0
                && statement[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if !before_is_word {
                i = collect_bash_argument_literals(statement, i + 4, &mut commands);
                continue;
            }
        }
        i += 1;
    }
    commands
}

/// Collect the string literals inside one `bash(...)` call starting at
/// `open` (the index of `(`); returns the index just past the matching
/// close paren.
fn collect_bash_argument_literals(
    statement: &str,
    open: usize,
    commands: &mut Vec<String>,
) -> usize {
    let mut depth = 0usize;
    let mut i = open;
    let bytes = statement.as_bytes();
    while i < bytes.len() {
        let c = bytes[i] as char;
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            '\'' | '"' => {
                let mut literal = String::new();
                let mut j = i + 1;
                while j < bytes.len() {
                    let inner = bytes[j] as char;
                    if inner == '\\' && j + 1 < bytes.len() {
                        literal.push(inner);
                        literal.push(bytes[j + 1] as char);
                        j += 2;
                        continue;
                    }
                    if inner == c {
                        break;
                    }
                    literal.push(inner);
                    j += 1;
                }
                commands.push(literal);
                i = j;
            }
            _ => {}
        }
        i += 1;
    }
    i
}

/// A shell command that only peeks at processes: `ls /proc`, `pgrep`, or
/// the `ps` command as a whole word (so "steps" and paths never match).
fn contains_shell_peek(command: &str) -> bool {
    if command.contains("ls /proc") || command.contains("pgrep") {
        return true;
    }
    command
        .split(|c: char| !c.is_alphanumeric())
        .any(|token| token == "ps")
}

/// The whole statement is a no-op: `pass`, `...`, or a bare literal
/// `print(...)` whose argument reads nothing.
fn is_no_op_statement(statement: &str) -> bool {
    if statement == "pass" || statement == "..." {
        return true;
    }
    if let Some(argument) = print_call_argument(statement) {
        return is_literal_print_argument(argument);
    }
    false
}

/// The argument text of a bare `print(...)` statement, or `None` when the
/// statement is anything else.
fn print_call_argument(statement: &str) -> Option<&str> {
    statement.strip_prefix("print(")?.strip_suffix(')')
}

/// A `print` argument that reads nothing: short string literals
/// (optionally f-prefixed) or numeric literals, possibly several
/// separated by top-level commas. Identifiers read state — even
/// digit-carrying ones like `result1` — so they are work.
fn is_literal_print_argument(argument: &str) -> bool {
    let argument = argument.trim();
    if argument.is_empty() {
        return true;
    }
    split_top_level_commas(argument)
        .iter()
        .all(|part| is_literal_value(part.trim()))
}

/// Split on commas outside string literals, so a literal containing a
/// comma stays one value.
fn split_top_level_commas(argument: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut chars = argument.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' | '"' => {
                current.push(c);
                while let Some(inner) = chars.next() {
                    current.push(inner);
                    if inner == '\\' {
                        if let Some(escaped) = chars.next() {
                            current.push(escaped);
                        }
                        continue;
                    }
                    if inner == c {
                        break;
                    }
                }
            }
            ',' => {
                parts.push(std::mem::take(&mut current));
            }
            _ => current.push(c),
        }
    }
    parts.push(current);
    parts
}

/// One `print` argument value that reads nothing: a short string literal
/// (an f-string is rejected wholesale: its replacement fields are runtime
/// expressions that read state) or a bare numeric literal.
fn is_literal_value(value: &str) -> bool {
    if value.starts_with('f') || value.starts_with('F') {
        return false;
    }
    let body = value;
    if let Some(quote) = body.chars().next() {
        if (quote == '\'' || quote == '"') && body.ends_with(quote) && body.len() >= 2 {
            let inner = &body[1..body.len() - 1];
            return inner.chars().count() <= SHORT_LITERAL_CHARS
                && !has_unescaped_quote(inner, quote);
        }
    }
    !value.is_empty() && value.chars().all(|c| c.is_ascii_digit())
}

/// Whether the literal body contains the delimiter outside an escape.
fn has_unescaped_quote(inner: &str, quote: char) -> bool {
    let mut escaped = false;
    for c in inner.chars() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == quote {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actions_for(codes: &[&str], has_bg_work: bool) -> Vec<SpinAction> {
        let mut detector = BusyWaitSpinDetector::new();
        codes
            .iter()
            .map(|code| detector.observe(code, has_bg_work))
            .collect()
    }

    #[test]
    fn normalize_collapses_idle_print_suffixes_to_one_skeleton() {
        assert_eq!(normalize_for_spin("print('idle-a')"), "print(<str>)");
        assert_eq!(normalize_for_spin("print('idle-b')"), "print(<str>)");
        assert_eq!(normalize_for_spin("print('idle-n30')"), "print(<str>)");
        assert_eq!(normalize_for_spin("print(\"idle-a\")"), "print(<str>)");
    }

    #[test]
    fn normalize_collapses_digit_suffixed_identifiers_and_numbers() {
        assert_eq!(normalize_for_spin("task6.done()"), "<n>.done()");
        assert_eq!(normalize_for_spin("task7.done()"), "<n>.done()");
        assert_eq!(normalize_for_spin("x1 = compute(2)"), "<n> = compute(<n>)");
        assert_eq!(normalize_for_spin("x2 = compute(3)"), "<n> = compute(<n>)");
    }

    #[test]
    fn normalize_keeps_long_literals_verbatim_and_collapses_whitespace() {
        let long = format!("print('{}')", "x".repeat(40));
        assert_eq!(normalize_for_spin(&long), long);
        assert_eq!(normalize_for_spin("print( 'a' )\n\n"), "print( <str> )");
    }

    #[test]
    fn is_polling_cell_requires_background_work_and_a_short_cell() {
        assert!(is_polling_cell("print('idle-a')", true));
        assert!(!is_polling_cell("print('idle-a')", false));
        assert!(is_polling_cell("pass", true));
        assert!(is_polling_cell("...", true));
        assert!(is_polling_cell("   ", true));
        assert!(!is_polling_cell(&"x".repeat(241), true));
    }

    #[test]
    fn is_polling_cell_classifies_the_probe_families() {
        assert!(is_polling_cell(
            "print(len(await rlm.inbox.read()), ... task6.done())",
            true
        ));
        assert!(is_polling_cell("await asyncio.sleep(5)", true));
        assert!(is_polling_cell("time.sleep(30)", true));
        assert!(is_polling_cell("h.poll()", true));
        assert!(is_polling_cell("print(h.running)", true));
        assert!(is_polling_cell("h.tail(10)", true));
        assert!(is_polling_cell("r = await bash('ps aux')", true));
        assert!(is_polling_cell("r = await bash('pgrep cargo')", true));
    }

    #[test]
    fn labeled_prints_accept_direct_probes_but_not_nested_analysis() {
        assert!(is_polling_cell(
            r#"print("inbox:", len(await rlm.inbox.read()))"#,
            true
        ));
        assert!(is_polling_cell(
            "print('children:', await rlm.collect(handles, timeout_ms=0), 'done')",
            true
        ));
        assert!(!is_polling_cell(
            "print('summary:', analyze(await rlm.session.messages()))",
            true
        ));
    }

    #[test]
    fn blocking_collects_are_not_status_polls() {
        for timeout in ["1_000", "30_000"] {
            let code =
                format!("rows = await rlm.collect(handles, timeout_ms = {timeout}, wait_any=True)");
            assert!(!is_polling_cell(&code, /*has_bg_work*/ true), "{code}");
        }
        assert!(is_polling_cell(
            "rows = await rlm.collect(handles, timeout_ms = 1, wait_any=True)",
            true,
        ));
    }

    #[test]
    fn alternating_status_polls_still_trip_spin_breaker() {
        let cells = [
            "print(h.poll())",
            "print(h.tail(5))",
            "print(h.poll())",
            "print(h.tail(5))",
            "print(h.poll())",
            "print(h.tail(5))",
            "print(h.poll())",
            "print(h.tail(5))",
        ];
        let actions = actions_for(&cells, true);
        assert!(actions.contains(&SpinAction::Warn), "{actions:?}");
        assert!(actions.contains(&SpinAction::EndTurn), "{actions:?}");
    }

    #[test]
    fn is_polling_cell_rejects_real_coding_cells() {
        assert!(!is_polling_cell("print(results.summary)", true));
        assert!(!is_polling_cell("df = load('data.csv')", true));
        assert!(!is_polling_cell(
            "await edit(path='a.py', old_str='x', new_str='y')",
            true
        ));
        // "steps " contains "ps " as a substring but is not the ps command.
        assert!(!is_polling_cell("steps = plan()", true));
    }

    #[test]
    fn polling_amid_edits_or_analysis_does_not_turn_work_into_probes() {
        assert_eq!(
            actions_for(&["await rlm.collect()"; 8], false),
            [SpinAction::None; 8]
        );
        for code in [
            "rows = await rlm.collect()\nawait edit(path, old, new)",
            "kids = await rlm.list_subagents()\nprint(analyze(kids))",
            "n = await rlm.inbox.count()\nfor path in paths: print(path.write_text(text))",
            "await apply_patch(make_patch(await rlm.collect()))",
            "summary = analyze(await rlm.session.messages(agent=worker))",
        ] {
            assert!(!is_polling_cell(code, true), "{code}");
        }
    }

    #[test]
    fn idle_print_streak_warns_at_four_and_ends_turn_at_six() {
        let codes: Vec<String> = ["a", "b", "c", "d", "e", "n30", "g"]
            .iter()
            .map(|suffix| format!("print('idle-{suffix}')"))
            .collect();
        let refs: Vec<&str> = codes.iter().map(String::as_str).collect();
        let actions = actions_for(&refs, true);
        assert_eq!(actions[0], SpinAction::None);
        assert_eq!(actions[1], SpinAction::None);
        assert_eq!(actions[2], SpinAction::None);
        assert_eq!(actions[3], SpinAction::Warn);
        assert_eq!(actions[4], SpinAction::None);
        assert_eq!(actions[5], SpinAction::EndTurn);
        assert_eq!(actions[6], SpinAction::None);
    }

    #[test]
    fn inbox_probe_streak_warns_at_four_and_ends_turn_at_six() {
        let probe = "print(len(await rlm.inbox.read()), ... task6.done())";
        let actions = actions_for(&[probe; 7], true);
        assert_eq!(actions[3], SpinAction::Warn);
        assert_eq!(actions[5], SpinAction::EndTurn);
        assert_eq!(actions[6], SpinAction::None);
    }

    #[test]
    fn identical_command_streak_ends_turn_even_without_background_work() {
        let command = "rr = await bash('ls /proc/8263/fd | wc -l')";
        let actions = actions_for(&[command; 8], false);
        assert_eq!(actions[3], SpinAction::None);
        assert_eq!(actions[4], SpinAction::Warn);
        assert_eq!(actions[6], SpinAction::EndTurn);
        assert_eq!(actions[7], SpinAction::None);
    }

    #[test]
    fn changing_only_a_sleep_duration_is_not_progress() {
        let mut detector = BusyWaitSpinDetector::new();
        let actions: Vec<_> = (1..=WARN_STREAK)
            .map(|n| {
                detector.observe(
                    &format!("await asyncio.sleep({n})"),
                    /*has_bg_work*/ true,
                )
            })
            .collect();
        assert_eq!(actions.last(), Some(&SpinAction::Warn));
    }

    #[test]
    fn differing_probe_targets_do_not_count_through_the_skeleton() {
        let mut detector = BusyWaitSpinDetector::new();
        for id in 0..END_STREAK {
            let code = format!("print(task{id}.done())");
            assert_eq!(
                detector.observe(&code, /*has_bg_work*/ true),
                SpinAction::None
            );
        }
    }

    #[test]
    fn advancing_transcript_pages_with_analysis_never_trip_the_window() {
        let cells = [
            "a = await rlm.session.messages(start=0,limit=2)",
            "b = await rlm.session.messages(start=2,limit=2)",
            "num = len(a) + len(b); print(num)",
            "c = await rlm.session.messages(start=4,limit=2)",
            "d = await rlm.session.messages(start=6,limit=2)",
            "print(sum(map(len, (c,d))))",
            "e = await rlm.session.messages(start=8,limit=2)",
        ];
        assert_eq!(
            actions_for(&cells, /*has_bg_work*/ true),
            [SpinAction::None; 7]
        );
    }

    #[test]
    fn same_code_with_advancing_results_is_not_spin() {
        let mut detector = BusyWaitSpinDetector::new();
        for first in 0..END_STREAK {
            let result = ExecuteResult {
                transcript_reads: vec![serde_json::json!({ "first": first })],
                ..ExecuteResult::default()
            };
            assert_eq!(
                detector.observe_result(
                    "rows = await rlm.session.messages(start=cursor)",
                    /*has_bg_work*/ true,
                    &result,
                ),
                SpinAction::None
            );
        }
    }

    #[test]
    fn ten_distinct_real_coding_cells_never_trip_the_breaker() {
        let real_cells = [
            "src = open('crates/pa-core/src/tools/ipython.rs').read()",
            "lines = src.split('\\n')",
            "print(len(lines))",
            "old = lines[270:296]",
            "counts = [len(line) for line in old]",
            "await edit(path='a.py', old_str='x', new_str='y')",
            "r = await bash('cargo build -p pa-core')",
            "print(r.exit_code)",
            "df = pd.read_csv('results.csv')",
            "print(df.shape)",
        ];
        let mut detector = BusyWaitSpinDetector::new();
        for code in real_cells {
            assert_eq!(detector.observe(code, true), SpinAction::None);
            assert_eq!(detector.streak(), 0);
        }
    }

    #[test]
    fn a_substantive_cell_resets_an_active_streak() {
        let mut detector = BusyWaitSpinDetector::new();
        assert_eq!(detector.observe("print('idle-a')", true), SpinAction::None);
        assert_eq!(detector.observe("print('idle-b')", true), SpinAction::None);
        assert_eq!(detector.observe("print('idle-c')", true), SpinAction::None);
        // Substantive: distinct real code resets the streak and the warning.
        assert_eq!(
            detector.observe("df = pd.read_csv('results.csv')", true),
            SpinAction::None
        );
        assert_eq!(detector.streak(), 0);
        assert_eq!(detector.observe("print('idle-d')", true), SpinAction::None);
        assert_eq!(detector.observe("print('idle-e')", true), SpinAction::None);
        assert_eq!(detector.observe("print('idle-f')", true), SpinAction::None);
        assert_eq!(detector.observe("print('idle-g')", true), SpinAction::Warn);
    }

    #[test]
    fn reset_clears_the_streak_for_a_new_turn() {
        let mut detector = BusyWaitSpinDetector::new();
        for _ in 0..5 {
            detector.observe("print('idle-a')", true);
        }
        detector.reset();
        assert_eq!(detector.streak(), 0);
        assert_eq!(detector.observe("print('idle-b')", true), SpinAction::None);
    }

    #[test]
    fn an_over_long_cell_never_counts_even_when_byte_identical() {
        let long_probe = format!("print('idle-{}')", "x".repeat(240));
        let actions = actions_for(&[long_probe.as_str(); 6], true);
        assert!(actions.iter().all(|action| *action == SpinAction::None));
    }

    #[test]
    fn a_multi_line_no_op_print_cell_classifies_as_polling() {
        assert!(is_polling_cell("print('idle-a')\nprint('idle-b')", true));
        assert!(is_polling_cell("pass\npass", true));
        assert!(is_polling_cell("print('a'); print(42)", true));
        // An f-string print is a runtime expression, never a no-op.
        assert!(!is_polling_cell("print(f'idle-{x}')", true));
        assert!(!is_polling_cell("print(len(a))\nprint(len(b))", true));
    }

    #[test]
    fn distinct_inspection_commands_never_count_as_identical_spin() {
        // Seven consecutive substantive inspection commands share the
        // `r = await bash(<str>)` skeleton but inspect distinct files:
        // none is a no-op or probe cell, so the identical-skeleton
        // fallback must not read them as spin — with or without
        // background work outstanding.
        let codes: Vec<String> = ["a", "b", "c", "d", "e", "f", "g"]
            .iter()
            .map(|name| format!("r = await bash('cat {name}.py')"))
            .collect();
        let refs: Vec<&str> = codes.iter().map(String::as_str).collect();
        for has_bg_work in [false, true] {
            let actions = actions_for(&refs, has_bg_work);
            assert!(
                actions.iter().all(|action| *action == SpinAction::None),
                "has_bg_work={has_bg_work}: {actions:?}"
            );
        }
    }

    #[test]
    fn markers_inside_literals_comments_and_mixed_cells_are_work() {
        // A marker inside replacement text, inside a path, or inside a
        // comment is data; a probe beside substantive statements is a
        // mixed cell. None of these classify as polling.
        assert!(!is_polling_cell(
            "await edit(path='a.py', old_str='time.sleep(1)', new_str='print(2)')",
            true
        ));
        assert!(!is_polling_cell(
            "src = open('scripts/ps_checker.py').read()",
            true
        ));
        assert!(!is_polling_cell(
            "# time.sleep(5), then check again\nresult = compute()",
            true
        ));
        assert!(!is_polling_cell(
            "time.sleep(5)\ndf = load('data.csv')",
            true
        ));
        assert!(!is_polling_cell(
            "df = load('data.csv'); time.sleep(5)",
            true
        ));
        assert!(!is_polling_cell("ps = fetch_status()", true));
        // The executed marker alone still classifies as a probe.
        assert!(is_polling_cell("time.sleep(5)", true));
        assert!(is_polling_cell("# just waiting\ntime.sleep(5)", true));
    }

    #[test]
    fn digit_identifiers_are_not_literal_print_arguments() {
        // `result1` and `item_2` are identifiers that read state, so
        // printing them is work; only real literals are no-op prints.
        assert!(!is_polling_cell("print(result1)", true));
        assert!(!is_polling_cell("print(item_2)", true));
        assert!(!is_polling_cell("print(result1, 'idle')", true));
        assert!(is_polling_cell("print(42)", true));
        assert!(is_polling_cell("print('idle-a')", true));
        assert!(is_polling_cell("print('a', 'b')", true));
        assert!(is_polling_cell("print('a,b')", true));
        // An escaped quote inside the literal keeps it a literal.
        assert!(is_polling_cell("print('it\\'s idle')", true));
    }

    #[test]
    fn fstring_print_arguments_are_runtime_expressions() {
        // A replacement field reads state, so an f-string print is work
        // even when the rest of the literal is constant: repeated state
        // inspections must not advance the spin detector.
        assert!(!is_polling_cell("print(f'{results.summary}')", true));
        assert!(!is_polling_cell("print(F'{results.summary}')", true));
        // A constant-output f-string is also treated as work (the
        // conservative direction: only unprefixed literals are no-ops).
        assert!(!is_polling_cell("print(f'idle-a')", true));
        assert!(is_polling_cell("print('idle-a')", true));
    }

    #[test]
    fn end_turn_consumes_streak_so_steered_probe_turn_can_run() {
        let mut detector = BusyWaitSpinDetector::new();
        for _ in 0..5 {
            detector.observe("print('idle-a')", true);
        }
        assert_eq!(
            detector.observe("print('idle-b')", true),
            SpinAction::EndTurn
        );
        assert_eq!(detector.streak(), 0);

        // Steered turns in the same run (e.g. <bash-done> notice or user steer)
        // naturally open with a probe cell and must not be force-ended immediately.
        for _ in 0..3 {
            assert_eq!(
                detector.observe("msgs = await rlm.inbox.read()", /*has_bg_work*/ true),
                SpinAction::None
            );
        }
        assert_eq!(detector.streak(), 3);
        assert_eq!(detector.observe("print('idle-c')", true), SpinAction::Warn);
        assert_eq!(detector.observe("print('idle-d')", true), SpinAction::None);
        assert_eq!(
            detector.observe("print('idle-e')", true),
            SpinAction::EndTurn
        );
        assert_eq!(detector.streak(), 0);
    }

    #[test]
    fn steered_message_start_clears_leftover_batch_streak_after_end_turn() {
        let mut detector = BusyWaitSpinDetector::new();
        for _ in 0..5 {
            detector.observe("print('idle-a')", true);
        }
        assert_eq!(
            detector.observe("print('idle-b')", true),
            SpinAction::EndTurn
        );
        // Simulate two leftover polling cells executing in the same tool batch after EndTurn.
        for _ in 0..2 {
            assert_eq!(
                detector.observe("h.poll()", /*has_bg_work*/ true),
                SpinAction::None
            );
        }
        assert_eq!(detector.streak(), 2);

        let assistant_ev = pa_agent::types::AgentEvent::MessageStart {
            message: pa_agent::types::AgentMessage::Custom(pa_agent::types::CustomAgentMessage {
                role: "assistant".to_string(),
                payload: serde_json::json!({}),
            }),
        };
        let tool_result_ev = pa_agent::types::AgentEvent::MessageStart {
            message: pa_agent::types::AgentMessage::Custom(pa_agent::types::CustomAgentMessage {
                role: "toolResult".to_string(),
                payload: serde_json::json!({}),
            }),
        };
        assert!(!should_reset_spin_detector(&assistant_ev));
        assert!(!should_reset_spin_detector(&tool_result_ev));

        let steered_user_ev = pa_agent::types::AgentEvent::MessageStart {
            message: pa_agent::types::AgentMessage::Custom(pa_agent::types::CustomAgentMessage {
                role: "custom".to_string(),
                payload: serde_json::json!({ "customType": "async_bash_completion" }),
            }),
        };
        assert!(should_reset_spin_detector(&steered_user_ev));
        if should_reset_spin_detector(&steered_user_ev) {
            detector.reset();
        }
        assert_eq!(detector.streak(), 0);

        // The woken turn can run probes cleanly without premature Warn/EndTurn.
        assert_eq!(
            detector.observe("msgs = await rlm.inbox.read()", true),
            SpinAction::None
        );
        assert_eq!(detector.observe("h.poll()", true), SpinAction::None);
        assert_eq!(detector.observe("h.tail(50)", true), SpinAction::None);
    }
}
