//! RFC 8259 Unicode line-separator escaping for NDJSON / JSONL emitters.
//!
//! `serde_json::to_string` emits `U+0085` (NEL), `U+2028` (Line Separator), and
//! `U+2029` (Paragraph Separator) verbatim inside JSON string literals. Strict
//! Unicode line splitters (such as Python's `str.splitlines()`) treat those
//! three code points as line breaks and split one NDJSON record across lines.
//! Escaping them to `\u0085`, `\u2028`, and `\u2029` produces valid RFC 8259
//! JSON that decodes identically while remaining strictly single-line.

use serde::Serialize;

const LINE_SEPARATORS: [char; 3] = ['\u{0085}', '\u{2028}', '\u{2029}'];

/// Escape raw `U+0085`, `U+2028`, and `U+2029` characters in a serialized JSON
/// string so it stays on a single line for every line splitter.
///
/// On the common path (no Unicode line separators present), returns `s`
/// untouched with zero allocation.
#[must_use]
pub fn escape_json_line_separators(s: String) -> String {
    if !s.contains(LINE_SEPARATORS) {
        return s;
    }
    let mut out = String::with_capacity(s.len() + 16);
    let mut last = 0;
    for (idx, matched) in s.match_indices(LINE_SEPARATORS) {
        out.push_str(&s[last..idx]);
        let escaped = match matched.chars().next() {
            Some('\u{0085}') => r"\u0085",
            Some('\u{2028}') => r"\u2028",
            Some('\u{2029}') => r"\u2029",
            _ => matched,
        };
        out.push_str(escaped);
        last = idx + matched.len();
    }
    out.push_str(&s[last..]);
    out
}

/// Serialize `value` to a single-line JSON string with RFC 8259 escaping for
/// `U+0085`, `U+2028`, and `U+2029`.
///
/// # Errors
///
/// Propagates any [`serde_json::Error`] from [`serde_json::to_string`].
pub fn to_json_line<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<String> {
    serde_json::to_string(value).map(escape_json_line_separators)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_path_returns_plain_json_without_reallocation() {
        let input = String::from(r#"{"text":"hello\nworld","emoji":"🚀"}"#);
        let ptr = input.as_ptr();
        let output = escape_json_line_separators(input);
        assert_eq!(output.as_ptr(), ptr);
        assert_eq!(output, r#"{"text":"hello\nworld","emoji":"🚀"}"#);
    }

    #[test]
    fn escapes_all_three_unicode_line_separators_and_round_trips() {
        let original = serde_json::json!({
            "nel": "a\u{0085}b",
            "ls": "c\u{2028}d",
            "ps": "e\u{2029}f",
            "all": "\u{0085}\u{2028}\u{2029}",
            "backslash_before": "\\\u{2028}",
        });
        let line = to_json_line(&original).expect("serialize json line");
        assert!(!line.contains('\u{0085}'));
        assert!(!line.contains('\u{2028}'));
        assert!(!line.contains('\u{2029}'));
        assert!(line.contains(r"\u0085"));
        assert!(line.contains(r"\u2028"));
        assert!(line.contains(r"\u2029"));
        let decoded: serde_json::Value = serde_json::from_str(&line).expect("valid RFC 8259 JSON");
        assert_eq!(decoded, original);
    }
}
