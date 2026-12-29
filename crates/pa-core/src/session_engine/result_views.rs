//! A provider-only view of one historical test run. The original row is the
//! only store; neither a reference nor a lookup awards verification credit.

use pa_agent::types::{ToolResultContent, ToolResultMessage};
use pa_types::ai::{UserContentBlock, PYTHON_TOOL_NAME};
use pa_types::session::{AgentMessage, FileEntry};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::kernel::shared::DEFAULT_MAX_OUTPUT_CHARS;
use crate::session::manager::SessionManager;

const MIN_OUTPUT_BYTES: usize = 2_048;
const MARKER: &str = "verifiedResult";

fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// Recheck the same evidence at admission, projection and lookup. In particular,
// a successful command in a cell does not make the cell's other output disposable.
fn binding(scope: &str, call_id: &str, id: &str, details: &Value) -> Option<String> {
    let [run] = details["shellOutcomes"].as_array()?.as_slice() else {
        return None;
    };
    let probe = run["probe"].as_str()?;
    let digest = run["outputDigest"].as_str()?;
    let stdout = details["stdout"].as_str()?;
    let bash = &details["bashCommands"];
    let command = bash["first"].as_str()?.trim();
    if scope.is_empty()
        || call_id.is_empty()
        || !lower_hex(id, 32)
        || !lower_hex(probe, 64)
        || !run["runner"].as_bool()?
        || !run["fresh"].as_bool()?
        || run["exitCode"].as_i64()? != 0
        || details["status"] != "ok"
        || details["kernelRestarted"].as_bool()?
        || !details["check"]["passed"].as_bool()?
        || details["check"]["probe"] != probe
        || bash["count"] != 1
        || bash["lines"] != 1
        || command.is_empty()
        || command.contains(['\r', '\n'])
        || !details.as_object()?.keys().all(|key| {
            matches!(
                key.as_str(),
                "status"
                    | "kernelRestarted"
                    | "durationMs"
                    | "stdout"
                    | "bashCommands"
                    | "check"
                    | "shellOutcomes"
                    | MARKER
            )
        })
        || stdout.chars().nth(DEFAULT_MAX_OUTPUT_CHARS).is_some()
    {
        return None;
    }
    // `print(result.output)` adds exactly one newline. Do not trim the output:
    // the stored and returned text must still include that newline.
    let matches_output =
        |s: &str| s.len() >= MIN_OUTPUT_BYTES && hex::encode(Sha256::digest(s)) == digest;
    if !matches_output(stdout) && !stdout.strip_suffix('\n').is_some_and(matches_output) {
        return None;
    }
    // Bash merges stderr into stdout. The digest identifies the printed bytes,
    // not whether they contain diagnostics. Err on the side of showing the
    // whole row; these vetoes never affect the verifier's verdict.
    let log = stdout.to_ascii_lowercase();
    let diagnostics = [
        "warn",
        "err",
        "fail",
        "fatal",
        "panic",
        "abort",
        "exception",
        "traceback",
        "partial",
        "truncat",
        "incomplete",
        "diagnostic",
    ];
    if log.chars().any(|c| c.is_control() && c != '\n')
        || diagnostics.iter().any(|marker| log.contains(marker))
    {
        return None;
    }
    // Session entry IDs can differ between the engine and its durable worker.
    // Bind the host nonce to length-delimited fields common to both copies.
    let mut hash = Sha256::new();
    for field in [scope, call_id, id, probe, digest, stdout] {
        hash.update((field.len() as u64).to_be_bytes());
        hash.update(field.as_bytes());
    }
    Some(hex::encode(hash.finalize()))
}

/// Called only for host-admitted checks, before the original result is persisted.
pub(super) fn stamp(scope: &str, call_id: &str, details: &mut Value) {
    if details.get(MARKER).is_some() {
        return;
    }
    let id = uuid::Uuid::new_v4().simple().to_string();
    if let Some(binding) = binding(scope, call_id, &id, details) {
        details[MARKER] = json!({"id": id, "binding": binding});
    }
}

fn verified_reference<'a>(
    scope: &str,
    call_id: &str,
    text: &str,
    details: &'a Value,
) -> Option<&'a str> {
    let marker = details.get(MARKER)?;
    let id = marker["id"].as_str()?;
    (details["stdout"] == text && marker["binding"] == binding(scope, call_id, id, details)?)
        .then_some(id)
}

/// A provider continuation may hold the pre-landing copy. In particular,
/// late messages can add metadata to the persisted row only. Index active
/// markers once per request, and never issue an unreadable reference.
struct Sources<'a> {
    scope: &'a str,
    by_id: std::collections::HashMap<&'a str, Option<&'a pa_types::ai::ToolResultMessage>>,
}

impl<'a> Sources<'a> {
    fn active(session: &'a SessionManager) -> Self {
        let mut by_id = std::collections::HashMap::new();
        for entry in session.active_branch_entries() {
            let FileEntry::Message {
                message: AgentMessage::ToolResult(row),
                ..
            } = entry
            else {
                continue;
            };
            let Some(id) = row.details.as_ref().and_then(|d| d[MARKER]["id"].as_str()) else {
                continue;
            };
            by_id
                .entry(id)
                .and_modify(|value| *value = None)
                .or_insert(Some(row));
        }
        Self {
            scope: session.get_session_id(),
            by_id,
        }
    }

    fn verified(&self, reference: &str) -> Option<(&'a pa_types::ai::ToolResultMessage, &'a str)> {
        let row = (*self.by_id.get(reference)?)?;
        let [UserContentBlock::Text(block)] = row.content.as_slice() else {
            return None;
        };
        if row.is_error
            || row.tool_name != PYTHON_TOOL_NAME
            || !row.rest.is_empty()
            || block.text_signature.is_some()
            || !block.rest.is_empty()
            || verified_reference(
                self.scope,
                &row.tool_call_id,
                &block.text,
                row.details.as_ref()?,
            ) != Some(reference)
        {
            return None;
        }
        Some((row, &block.text))
    }

    fn project(&self, row: &mut ToolResultMessage) {
        let [ToolResultContent::Text(block)] = row.content.as_mut_slice() else {
            return;
        };
        let Some(reference) = row.details.as_ref().and_then(|d| d[MARKER]["id"].as_str()) else {
            return;
        };
        let Some((stored, text)) = self.verified(reference) else {
            return;
        };
        if row.is_error
            || row.tool_name != PYTHON_TOOL_NAME
            || block.text_signature.is_some()
            || row.tool_call_id != stored.tool_call_id
            || row.details != stored.details
            || block.text != text
        {
            return;
        }
        let bytes = text.len();
        let chars = text.chars().count();
        block.text = format!(
            "[Test exited 0 on that run; {bytes} bytes, {chars} chars. Full output: await rlm.results.read(\"{reference}\"). Current status: await rlm.verify.status()]"
        );
        row.details = None;
    }
}

/// Only mutate the provider copy, never UI, history or the current verdict.
pub(super) async fn project(
    session: &tokio::sync::Mutex<SessionManager>,
    messages: &mut [pa_agent::types::Message],
) {
    if !messages.iter().any(|m| {
        matches!(m, pa_agent::types::Message::ToolResult(row)
        if row.details.as_ref().is_some_and(|details| details.get(MARKER).is_some()))
    }) {
        return;
    }
    let session = session.lock().await;
    let sources = Sources::active(&session);
    for message in messages {
        if let pa_agent::types::Message::ToolResult(row) = message {
            sources.project(row);
        }
    }
}

/// Look up only retained rows on this active branch; never reopen a path supplied by the caller.
pub(super) fn resolve<'a>(session: &'a SessionManager, reference: &str) -> Option<&'a str> {
    if !lower_hex(reference, 32) {
        return None;
    }
    Sources::active(session)
        .verified(reference)
        .map(|(_, text)| text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn details(output: &str, stdout: &str) -> Value {
        let probe = hex::encode(Sha256::digest("python3 -m unittest"));
        json!({
            "status": "ok", "kernelRestarted": false, "durationMs": 7, "stdout": stdout,
            "check": {"passed": true, "probe": probe},
            "bashCommands": {"first": "python3 -m unittest", "count": 1, "lines": 1},
            "shellOutcomes": [{"probe": probe, "runner": true, "fresh": true,
                "exitCode": 0, "outputDigest": hex::encode(Sha256::digest(output))}]
        })
    }

    fn result(scope: &str, output: &str, stdout: &str) -> ToolResultMessage {
        let mut details = details(output, stdout);
        stamp(scope, "call", &mut details);
        ToolResultMessage {
            tool_call_id: "call".to_owned(),
            tool_name: PYTHON_TOOL_NAME.to_owned(),
            content: vec![ToolResultContent::text(stdout)],
            details: Some(details),
            is_error: false,
            timestamp: 1,
        }
    }

    #[test]
    fn view_retrieves_exact_printed_text_only_on_the_original_branch() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("sessions");
        let mut session = SessionManager::persisted(tmp.path(), &dir);
        let before = session.append_session_info("before").unwrap();
        let output = "λ".repeat(MIN_OUTPUT_BYTES / 2);
        let stdout = format!("{output}\n");
        let mut row = result(session.get_session_id(), &output, &stdout);
        let reference = row.details.as_ref().unwrap()[MARKER]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let stored = |row: &ToolResultMessage| {
            AgentMessage::ToolResult(
                serde_json::from_value(serde_json::to_value(row).unwrap()).unwrap(),
            )
        };
        let original = stored(&row);
        session.append_message(original.clone()).unwrap();
        // A repeated call ID and identical bytes must not alias the earlier result.
        let repeated = result(session.get_session_id(), &output, &stdout);
        session.append_message(stored(&repeated)).unwrap();
        session.flush_now().unwrap();
        Sources::active(&session).project(&mut row);
        assert!(row.details.is_none());
        let [ToolResultContent::Text(view)] = row.content.as_slice() else {
            panic!("expected one compact result");
        };
        assert!(view.text.len() < output.len());
        assert!(view
            .text
            .contains(&format!("await rlm.results.read(\"{reference}\")")));
        let mut reopened =
            SessionManager::open(tmp.path(), &dir, session.get_session_file().unwrap());
        assert_eq!(resolve(&reopened, &reference), Some(stdout.as_str()));
        let mut foreign = SessionManager::in_memory(tmp.path());
        foreign.append_message(original.clone()).unwrap();
        assert_eq!(resolve(&foreign, &reference), None);
        reopened.append_message(original).unwrap();
        assert_eq!(resolve(&reopened, &reference), None);
        reopened.branch(&before);
        assert_eq!(resolve(&reopened, &reference), None);
    }

    #[test]
    fn only_one_fresh_matching_run_with_bounded_complete_stdout_is_admitted() {
        let output = "x".repeat(MIN_OUTPUT_BYTES);
        let base = details(&output, &output);
        let run = &base["shellOutcomes"][0];
        for (field, value) in [
            ("/status", json!("error")),
            ("/check/passed", json!(false)),
            ("/check/probe", json!("a".repeat(64))),
            ("/bashCommands", Value::Null),
            ("/bashCommands/count", json!(2)),
            ("/bashCommands/lines", json!(2)),
            (
                "/bashCommands/first",
                json!("python3 -m unittest\necho done"),
            ),
            ("/shellOutcomes", json!([run, run])),
            ("/shellOutcomes/0/runner", json!(false)),
            ("/shellOutcomes/0/fresh", json!(false)),
            ("/shellOutcomes/0/exitCode", Value::Null),
            ("/shellOutcomes/0/exitCode", json!(1)),
            ("/shellOutcomes/0/outputDigest", Value::Null),
            ("/stdout", json!(format!("{output}\nnotice"))),
        ] {
            let mut invalid = base.clone();
            *invalid.pointer_mut(field).unwrap() = value;
            stamp("session", "call", &mut invalid);
            assert!(invalid.get(MARKER).is_none(), "{field}");
        }
        for len in [MIN_OUTPUT_BYTES - 1, DEFAULT_MAX_OUTPUT_CHARS + 1] {
            let text = "x".repeat(len);
            let mut invalid = details(&text, &text);
            stamp("session", "call", &mut invalid);
            assert!(invalid.get(MARKER).is_none());
        }
    }

    #[test]
    fn matching_digest_does_not_hide_merged_diagnostics_or_terminal_controls() {
        let body = "x".repeat(MIN_OUTPUT_BYTES);
        for diagnostic in [
            "warning: unused import",
            "tests.py:9: DeprecationWarning: old API",
            "=== warnings summary ===",
            "[WARN]",
            "ERR",
            "Traceback (most recent call last):",
            "partial results",
            "\x1b[31mtext\x1b[0m",
            "progress\rdone",
        ] {
            let text = format!("{body}\n{diagnostic}");
            let mut data = details(&text, &text);
            stamp("session", "call", &mut data);
            assert!(data.get(MARKER).is_none(), "{diagnostic:?}");
        }
    }

    #[test]
    fn late_notes_errors_and_transplanted_markers_keep_the_original_row() {
        let text = "字".repeat(DEFAULT_MAX_OUTPUT_CHARS);
        let dir = tempfile::tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        let mut valid = result(session.get_session_id(), &text, &text);
        let stored = |row: &ToolResultMessage| {
            AgentMessage::ToolResult(
                serde_json::from_value(serde_json::to_value(row).unwrap()).unwrap(),
            )
        };
        session.append_message(stored(&valid)).unwrap();
        let mut note = valid.clone();
        note.content = vec![ToolResultContent::text(format!("{text}\nnotice"))];
        let mut extra = valid.clone();
        extra.content.push(ToolResultContent::text("guard"));
        let mut error = valid.clone();
        error.is_error = true;
        let mut mixed = valid.clone();
        mixed.details.as_mut().unwrap()["stderr"] = json!("warning");
        let mut changed = valid.clone();
        changed.tool_call_id.push('2');
        let other = "z".repeat(MIN_OUTPUT_BYTES);
        let mut transplant = result(session.get_session_id(), &other, &other);
        transplant.details.as_mut().unwrap()[MARKER] =
            valid.details.as_ref().unwrap()[MARKER].clone();
        for original in [note, extra, error, mixed, changed, transplant] {
            let mut view = original.clone();
            Sources::active(&session).project(&mut view);
            assert_eq!(view, original);
        }
        Sources::active(&session).project(&mut valid);
        assert!(valid.details.is_none());

        // The in-flight continuation can have the pre-landing copy, whereas
        // MessageEnd has already attached a late receipt to the stored row.
        let mut before_landing = result(session.get_session_id(), &text, &text);
        let mut landed = before_landing.clone();
        landed.details.as_mut().unwrap()["sentAgentMessages"] = json!([{"text":"new result"}]);
        session.append_message(stored(&landed)).unwrap();
        let original = before_landing.clone();
        Sources::active(&session).project(&mut before_landing);
        assert_eq!(before_landing, original);
    }
}
