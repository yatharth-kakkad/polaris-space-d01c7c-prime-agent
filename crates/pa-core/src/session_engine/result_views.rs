//! Provider-only views of historical tests and searches. The original row is the
//! only store; neither a reference nor a lookup awards verification credit.

use pa_agent::types::{ToolResultContent, ToolResultMessage};
use pa_types::ai::{UserContentBlock, PYTHON_TOOL_NAME};
use pa_types::session::{AgentMessage, FileEntry};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::kernel::shared::DEFAULT_MAX_OUTPUT_CHARS;
use crate::session::manager::SessionManager;

const MIN_OUTPUT_BYTES: usize = 2_048;
const SEARCH_VIEW_MARGIN: usize = 200;
const MARKER: &str = "verifiedResult";

fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn displayed(details: &Value) -> Option<&str> {
    match (details.get("stdout"), details.get("result")) {
        (Some(text), None) | (None, Some(text)) => text.as_str(),
        _ => None,
    }
}

fn single_command(details: &Value) -> Option<&Value> {
    let [run] = details["shellOutcomes"].as_array()?.as_slice() else {
        return None;
    };
    let bash = &details["bashCommands"];
    let command = bash["first"].as_str()?.trim();
    if !lower_hex(run["probe"].as_str()?, 64)
        || !run["fresh"].as_bool()?
        || run["exitCode"].as_i64()? != 0
        || bash["count"] != 1
        || bash["lines"] != 1
        || command.is_empty()
        || command.contains(['\r', '\n'])
    {
        return None;
    }
    Some(run)
}

// `print(result.output)` adds exactly one newline. Do not trim the output:
// the stored and returned text must still include that newline.
fn printed<'a>(stdout: &'a str, digest: &str) -> Option<&'a str> {
    let matches_output =
        |s: &str| s.len() >= MIN_OUTPUT_BYTES && hex::encode(Sha256::digest(s)) == digest;
    if matches_output(stdout) {
        Some(stdout)
    } else {
        stdout.strip_suffix('\n').filter(|s| matches_output(s))
    }
}

// Bash merges stderr into stdout. The digest identifies the printed bytes,
// not whether they contain diagnostics. These vetoes never affect a verdict.
fn has_diagnostics(text: &str) -> bool {
    let log = text.to_ascii_lowercase();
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
    log.chars().any(|c| c.is_control() && c != '\n')
        || diagnostics.iter().any(|marker| log.contains(marker))
}

// Session entry IDs can differ between the engine and its durable worker.
// Bind the host nonce to length-delimited fields common to both copies.
fn hash_fields(fields: &[&str]) -> String {
    let mut hash = Sha256::new();
    for field in fields {
        hash.update((field.len() as u64).to_be_bytes());
        hash.update(field.as_bytes());
    }
    hex::encode(hash.finalize())
}

fn search_metadata(details: &Value, text: &str) -> Option<String> {
    let outcome = &details["searchOutcome"];
    let digest = outcome["outputDigest"].as_str()?;
    let count = usize::try_from(outcome["count"].as_u64()?).ok()?;
    let preview = outcome["preview"].as_str()?;
    if details.get("check").is_some()
        || details.get("durationMs").is_some_and(|v| !v.is_u64())
        || outcome["complete"] != true
        || !lower_hex(digest, 64)
        || outcome["renderDigest"] != hex::encode(Sha256::digest(text))
        || !(1..=DEFAULT_MAX_OUTPUT_CHARS).contains(&count)
        || text.trim().is_empty()
        || text.contains('\u{fffd}')
        || preview.len() > 8_192
        || preview.trim().is_empty()
        || preview.contains('\u{fffd}')
        || has_diagnostics(preview)
    {
        return None;
    }
    // Only the kernel can observe the identity of a whole returned value. Bind
    // its exact repr above; do not parse Python or reconstruct it from snippets.
    let source = if details.get("stdout").is_some() {
        printed(text, digest)?
    } else {
        text
    };
    // Leave room for the count, sizes and retrieval call, even for UTF-8 text.
    if preview.len() + SEARCH_VIEW_MARGIN >= source.len()
        || preview.chars().count() + SEARCH_VIEW_MARGIN >= text.chars().count()
    {
        return None;
    }
    match outcome["kind"].as_str()? {
        "repo" => {
            let run = single_command(details)?;
            let bash = &details["bashCommands"];
            let files = usize::try_from(outcome["files"].as_u64()?).ok()?;
            if outcome.as_object()?.len() != 7
                || !(1..=count).contains(&files)
                || run.as_object()?.len() != 5
                || run["runner"] != false
                || run["outputDigest"] != digest
                || bash.as_object()?.len() != 3
                || bash["first"].as_str()?.len() > DEFAULT_MAX_OUTPUT_CHARS
                || preview.lines().count() > count.min(3)
            {
                return None;
            }
            for row in preview.lines() {
                let (path, rest) = row.split_once(':')?;
                let (number, _) = rest.split_once(':')?;
                if path.trim().is_empty() || number.parse::<u64>().ok()? == 0 {
                    return None;
                }
            }
        }
        "web" => {
            if outcome.as_object()?.len() != 6
                || count > 20
                || details.get("shellOutcomes").is_some()
                || details.get("bashCommands").is_some()
            {
                return None;
            }
            let mut lines = preview.lines().filter(|row| !row.is_empty());
            let header = lines.next()?;
            if header.starts_with("Results for query \"") && header.ends_with("\":") {
                for i in 0..count {
                    if (i > 0 && lines.next()? != "---")
                        || lines
                            .next()?
                            .strip_prefix(&format!("Result {i}: "))?
                            .trim()
                            .is_empty()
                        || lines.next()?.strip_prefix("URL: ")?.trim().is_empty()
                    {
                        return None;
                    }
                }
            } else {
                if header.strip_prefix("websearch / ")?.trim().is_empty() {
                    return None;
                }
                for _ in 0..count {
                    for prefix in ["## ", "URL: ", "Engines: "] {
                        if lines.next()?.strip_prefix(prefix)?.trim().is_empty() {
                            return None;
                        }
                    }
                }
            }
            if lines.next().is_some() {
                return None;
            }
        }
        _ => return None,
    }
    // Only clone after bounding every variable-sized field. JSON key order can
    // change on persistence; all values, including the render channel, matter.
    let mut bound = details.clone();
    bound.as_object_mut()?.remove(MARKER);
    bound.sort_all_objects();
    serde_json::to_string(&bound).ok()
}

// Recheck the same evidence at admission, projection and lookup. In particular,
// a successful command in a cell does not make the cell's other output disposable.
fn binding(scope: &str, call_id: &str, id: &str, details: &Value) -> Option<String> {
    let text = displayed(details)?;
    if scope.is_empty()
        || call_id.is_empty()
        || !lower_hex(id, 32)
        || details["status"] != "ok"
        || details["kernelRestarted"].as_bool()?
        || !details.as_object()?.keys().all(|key| {
            matches!(
                key.as_str(),
                "status"
                    | "kernelRestarted"
                    | "durationMs"
                    | "stdout"
                    | "result"
                    | "bashCommands"
                    | "check"
                    | "shellOutcomes"
                    | "searchOutcome"
                    | MARKER
            )
        })
        || text.len() < MIN_OUTPUT_BYTES
        || text.chars().nth(DEFAULT_MAX_OUTPUT_CHARS).is_some()
        || has_diagnostics(text)
    {
        return None;
    }
    if details.get("searchOutcome").is_some() {
        let metadata = search_metadata(details, text)?;
        return Some(hash_fields(&[scope, call_id, id, "search-v1", &metadata]));
    }
    // Preserve the original test receipt binding, including its field order.
    let run = single_command(details)?;
    let probe = run["probe"].as_str()?;
    let digest = run["outputDigest"].as_str()?;
    if details.get("stdout").is_none()
        || !run["runner"].as_bool()?
        || !details["check"]["passed"].as_bool()?
        || details["check"]["probe"] != probe
    {
        return None;
    }
    printed(text, digest)?;
    Some(hash_fields(&[scope, call_id, id, probe, digest, text]))
}

/// Called only for host-admitted checks or searches, before persistence.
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
    if marker.as_object()?.len() != 2
        || !lower_hex(marker["binding"].as_str()?, 64)
        || displayed(details)? != text
    {
        return None;
    }
    (marker["binding"] == binding(scope, call_id, id, details)?).then_some(id)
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
        let read = format!("await rlm.results.read(\"{reference}\")");
        let size = format!("{bytes} bytes, {chars} chars");
        block.text = if let Some(search) =
            stored.details.as_ref().and_then(|d| d.get("searchOutcome"))
        {
            let Some(preview) = search["preview"].as_str() else {
                return;
            };
            let count = &search["count"];
            let header = if let Some(files) = search.get("files") {
                format!("Repository search; matching lines: {count}, files: {files}")
            } else {
                format!("Web search; sources: {count}")
            };
            // Bare await would show a second repr, clipping a multiline result at the cap.
            format!("[{header}; {size}. Full output: print({read}, end=\"\")]\n{preview}")
        } else {
            format!("[Test exited 0 on that run; {size}. Full output: {read}. Current status: await rlm.verify.status()]")
        };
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

    fn search_details(kind: &str, suffix: &str) -> Value {
        let padding = "λ".repeat(MIN_OUTPUT_BYTES / 2);
        let (raw, preview, count) = if kind == "repo" {
            let sample = "src/a:1:needle\nsrc/a:2:needle\nsrc/b:1:needle";
            (
                format!("{sample}\nsrc/b:2:needle {padding}{suffix}\n"),
                sample.to_owned(),
                4,
            )
        } else {
            let card = "websearch / SearXNG / cached 3s ago\n\n## Title\nURL: https://example.org/\nEngines: brave\n";
            (
                format!("{card}Snippet: {padding}{suffix}\n\n"),
                format!("{card}\n"),
                1,
            )
        };
        let quoted = format!("'{}'", raw.replace('\n', "\\n"));
        let rendered = if kind == "repo" {
            format!("BashResult(exit_code=0, output={quoted}, duration=0.25)")
        } else {
            quoted
        };
        let digest = hex::encode(Sha256::digest(&raw));
        let mut data = json!({
            "status": "ok", "kernelRestarted": false, "durationMs": 5, "result": rendered,
            "searchOutcome": {"kind": kind, "complete": true, "count": count, "preview": preview,
                "outputDigest": digest, "renderDigest": hex::encode(Sha256::digest(&rendered))}
        });
        if kind == "repo" {
            data["searchOutcome"]["files"] = json!(2);
            data["bashCommands"] = json!({"first": "rg -nH needle src", "count": 1, "lines": 1});
            data["shellOutcomes"] = json!([{"runner": false, "probe": "a".repeat(64),
                "outputDigest": digest, "exitCode": 0, "fresh": true}]);
        }
        data
    }

    #[test]
    fn search_views_keep_the_exact_whole_return_and_bind_all_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        for kind in ["repo", "web"] {
            let mut data = search_details(kind, "");
            stamp(session.get_session_id(), "call", &mut data);
            let id = data[MARKER]["id"].as_str().expect("typed search reference");
            let text = data["result"].as_str().unwrap();
            let mut row = ToolResultMessage {
                tool_call_id: "call".to_owned(),
                tool_name: PYTHON_TOOL_NAME.to_owned(),
                content: vec![ToolResultContent::text(text)],
                details: Some(data.clone()),
                is_error: false,
                timestamp: 1,
            };
            session
                .append_message(AgentMessage::ToolResult(
                    serde_json::from_value(serde_json::to_value(&row).unwrap()).unwrap(),
                ))
                .unwrap();
            Sources::active(&session).project(&mut row);
            let [ToolResultContent::Text(view)] = row.content.as_slice() else {
                panic!("expected one search view");
            };
            assert!(row.details.is_none());
            assert!(view.text.len() < text.len());
            assert!(view
                .text
                .contains(data["searchOutcome"]["preview"].as_str().unwrap()));
            assert!(view
                .text
                .contains(&format!("await rlm.results.read(\"{id}\")")));
            assert_eq!(resolve(&session, id), Some(text));

            let mut changed = data.clone();
            changed["durationMs"] = json!(6);
            let mut transplant = search_details(kind, "other");
            transplant[MARKER] = data[MARKER].clone();
            for altered in [changed, transplant] {
                let displayed = altered["result"].as_str().unwrap();
                assert_eq!(
                    verified_reference(session.get_session_id(), "call", displayed, &altered),
                    None
                );
            }
        }
    }

    #[test]
    fn search_views_reject_mixed_receipts_diagnostics_and_inconsistent_shapes() {
        let repo = search_details("repo", "");
        let web = search_details("web", "");
        for (base, field, value) in [
            (&repo, "/shellOutcomes/0/runner", json!(true)),
            (&repo, "/shellOutcomes/0/fresh", json!(false)),
            (&repo, "/shellOutcomes/0/exitCode", json!(1)),
            (
                &repo,
                "/shellOutcomes/0/outputDigest",
                json!("b".repeat(64)),
            ),
            (&repo, "/shellOutcomes/0/warning", json!("notice")),
            (&repo, "/bashCommands/count", json!(2)),
            (&repo, "/searchOutcome/files", json!(5)),
            (&web, "/searchOutcome/files", json!(1)),
            (&web, "/searchOutcome/count", json!(21)),
            (&web, "/shellOutcomes", repo["shellOutcomes"].clone()),
        ] {
            let mut invalid = base.clone();
            let (parent, key) = field.rsplit_once('/').unwrap();
            invalid.pointer_mut(parent).unwrap()[key] = value;
            stamp("session", "call", &mut invalid);
            assert!(invalid.get(MARKER).is_none(), "{field}");
        }
        for base in [repo, web] {
            let kind = base["searchOutcome"]["kind"].as_str().unwrap();
            // A printed repr is not the raw command or web output, even if its
            // render digest matches the exact bytes of a valid whole return.
            let mut printed_repr = base.clone();
            printed_repr["stdout"] = printed_repr
                .as_object_mut()
                .unwrap()
                .remove("result")
                .unwrap();
            for mut invalid in [
                printed_repr,
                search_details(kind, "warning: noisy"),
                search_details(kind, "\u{fffd}"),
            ] {
                stamp("session", "call", &mut invalid);
                assert!(invalid.get(MARKER).is_none(), "{kind}");
            }
            for (parent, key, value) in [
                ("", "check", json!({"passed": true})),
                ("", "stderr", json!("notice")),
                ("", "stdout", json!("other")),
                ("/searchOutcome", "complete", json!(false)),
                ("/searchOutcome", "extra", json!(false)),
                ("/searchOutcome", "count", json!(0)),
                ("/searchOutcome", "preview", json!("other")),
                ("/searchOutcome", "renderDigest", json!("0".repeat(64))),
            ] {
                let mut invalid = base.clone();
                invalid.pointer_mut(parent).unwrap()[key] = value;
                stamp("session", "call", &mut invalid);
                assert!(invalid.get(MARKER).is_none(), "{kind}: {key}");
            }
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
