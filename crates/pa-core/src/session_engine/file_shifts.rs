//! Pending cross-session external file-change notifications for one session.
//!
//! When another live session modifies a workspace file that this session previously read,
//! `pa-daemon` pushes the change here without waking an idle session. The next admitted turn
//! (or the `after_tool_call` hook at the end of a running tool call) drains pending changes
//! into a hidden `<harness_notice kind="external_file_change">` notice.

use std::collections::{BTreeMap, HashMap, VecDeque};

use pa_agent::types::{AgentMessage, CustomAgentMessage, ToolResultContent};
use pa_types::ai::UserContent;
use pa_types::daemon::ExternalFileChange;
use pa_types::session::CustomMessage;

/// Custom message type for hidden cross-session file-change notifications.
pub const EXTERNAL_FILE_CHANGE_CUSTOM_TYPE: &str = "external_file_change";

/// Maximum file paths included in one drained notice batch.
pub const MAX_NOTIFIED_PATHS_PER_NOTICE: usize = 16;

/// Upper bound on remembered `(mtime_ns, size)` revision entries for deduplication.
const MAX_LAST_NOTIFIED_ENTRIES: usize = 512;

/// Coalesced pending cross-session file modifications for one session.
#[derive(Debug, Default)]
pub struct PendingFileShifts {
    pending: BTreeMap<String, ExternalFileChange>,
    last_notified: HashMap<String, (i64, u64)>,
    last_notified_order: VecDeque<String>,
}

impl PendingFileShifts {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record externally modified files, coalescing by path and deduplicating against
    /// the last notified `(mtime_ns, size)` revision.
    pub fn record_external_changes(&mut self, changes: Vec<ExternalFileChange>) {
        for change in changes {
            if change.path.is_empty() {
                continue;
            }
            let rev = (change.mtime_ns, change.size);
            if self.last_notified.get(&change.path) == Some(&rev) {
                continue;
            }
            self.pending.insert(change.path.clone(), change);
        }
    }

    /// Withdraw any pending notice for files this session just read or wrote itself.
    pub fn mark_self_activity(&mut self, written_paths: &[String], read_paths: &[String]) {
        for path in written_paths.iter().chain(read_paths.iter()) {
            self.pending.remove(path);
        }
    }

    /// Clear all pending and remembered state (e.g. on whole-session replacement).
    pub fn clear(&mut self) {
        self.pending.clear();
        self.last_notified.clear();
        self.last_notified_order.clear();
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn drain_batch(&mut self) -> Vec<ExternalFileChange> {
        let mut batch = Vec::new();
        while batch.len() < MAX_NOTIFIED_PATHS_PER_NOTICE {
            let Some((path, change)) = self.pending.pop_first() else {
                break;
            };
            let rev = (change.mtime_ns, change.size);
            if self.last_notified.insert(path.clone(), rev).is_none() {
                self.last_notified_order.push_back(path);
                while self.last_notified_order.len() > MAX_LAST_NOTIFIED_ENTRIES {
                    if let Some(oldest) = self.last_notified_order.pop_front() {
                        self.last_notified.remove(&oldest);
                    }
                }
            }
            batch.push(change);
        }
        batch
    }

    /// Drain up to [`MAX_NOTIFIED_PATHS_PER_NOTICE`] pending paths into a hidden
    /// (`display: false`) session [`CustomMessage`].
    pub fn take_custom_message(&mut self, timestamp: u64) -> Option<CustomMessage> {
        let batch = self.drain_batch();
        if batch.is_empty() {
            return None;
        }
        let paths: Vec<&str> = batch.iter().map(|c| c.path.as_str()).collect();
        let text = format_file_shift_notice(&batch);
        Some(CustomMessage {
            custom_type: EXTERNAL_FILE_CHANGE_CUSTOM_TYPE.to_string(),
            content: UserContent::Text(text),
            display: false,
            details: Some(serde_json::json!({ "paths": paths })),
            timestamp,
            rest: serde_json::Map::default(),
        })
    }

    /// Drain up to [`MAX_NOTIFIED_PATHS_PER_NOTICE`] pending paths into a hidden
    /// (`display: false`) loop [`AgentMessage::Custom`].
    ///
    /// # Panics
    ///
    /// Panics only if `CustomMessage` fails JSON serialization (infallible for string/JSON fields).
    pub fn take_context_row(&mut self, timestamp: u64) -> Option<AgentMessage> {
        let custom = self.take_custom_message(timestamp)?;
        Some(AgentMessage::Custom(CustomAgentMessage {
            role: "custom".to_string(),
            payload: serde_json::to_value(&custom)
                .expect("external file change payload serializes"),
        }))
    }

    /// Drain up to [`MAX_NOTIFIED_PATHS_PER_NOTICE`] pending paths into a compact
    /// `<harness_notice>` suffix suitable for `after_tool_call`.
    pub fn take_tool_result_note(&mut self) -> Option<String> {
        let batch = self.drain_batch();
        if batch.is_empty() {
            return None;
        }
        Some(format_file_shift_notice(&batch))
    }
}

/// Format a non-empty batch of external file changes into a `<harness_notice>` block.
#[must_use]
pub fn format_file_shift_notice(changes: &[ExternalFileChange]) -> String {
    let mut lines = Vec::with_capacity(changes.len() + 4);
    lines.push(format!(
        "<harness_notice kind=\"{EXTERNAL_FILE_CHANGE_CUSTOM_TYPE}\">"
    ));
    lines.push("Files you previously read were modified by another session:".to_string());
    for change in changes {
        let editor = change
            .editor_name
            .as_deref()
            .filter(|name| !name.is_empty())
            .or_else(|| (!change.editor_session_id.is_empty()).then_some(&change.editor_session_id))
            .unwrap_or("another session");
        lines.push(format!("- {} (edited by {editor})", change.path));
    }
    lines.push("Re-read before editing or reasoning from earlier snippets.".to_string());
    lines.push("</harness_notice>".to_string());
    lines.join("\n")
}

/// Append a file-shift notice to tool-result content blocks (matching `loop_guard`).
pub(crate) fn append_tool_result_note(
    content: &[ToolResultContent],
    note: &str,
) -> Vec<ToolResultContent> {
    let mut out = content.to_vec();
    if let Some(ToolResultContent::Text(last)) = out.last_mut() {
        if !last.text.is_empty() {
            last.text.push_str("\n\n");
        }
        last.text.push_str(note);
    } else {
        out.push(ToolResultContent::text(note));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(
        path: &str,
        mtime_ns: i64,
        size: u64,
        editor_name: Option<&str>,
    ) -> ExternalFileChange {
        ExternalFileChange {
            path: path.to_string(),
            mtime_ns,
            size,
            editor_session_id: "sess-a".to_string(),
            editor_name: editor_name.map(str::to_string),
        }
    }

    #[test]
    fn coalesces_deduplicates_by_revision_and_formats_hidden_row() {
        let mut shifts = PendingFileShifts::new();
        shifts.record_external_changes(vec![
            change("/repo/src/b.rs", 100, 10, Some("worker-a")),
            change("/repo/src/a.rs", 200, 20, None),
            // Newer edit to same path replaces the older pending revision.
            change("/repo/src/b.rs", 300, 30, Some("worker-b")),
        ]);
        assert_eq!(shifts.pending_len(), 2);

        let row = shifts.take_context_row(999).expect("should emit row");
        assert!(shifts.is_empty());

        let AgentMessage::Custom(custom) = row else {
            panic!("expected custom row");
        };
        assert_eq!(
            custom
                .payload
                .get("customType")
                .and_then(serde_json::Value::as_str),
            Some(EXTERNAL_FILE_CHANGE_CUSTOM_TYPE)
        );
        assert_eq!(
            custom
                .payload
                .get("display")
                .and_then(serde_json::Value::as_bool),
            Some(false)
        );
        let text = custom
            .payload
            .get("content")
            .and_then(serde_json::Value::as_str)
            .expect("text content");
        assert_eq!(
            text,
            "<harness_notice kind=\"external_file_change\">\n\
Files you previously read were modified by another session:\n\
- /repo/src/a.rs (edited by sess-a)\n\
- /repo/src/b.rs (edited by worker-b)\n\
Re-read before editing or reasoning from earlier snippets.\n\
</harness_notice>"
        );

        // Re-delivering the exact same (mtime_ns, size) is deduplicated.
        shifts.record_external_changes(vec![change("/repo/src/b.rs", 300, 30, Some("worker-b"))]);
        assert!(shifts.is_empty());
        assert!(shifts.take_context_row(1000).is_none());

        // A new revision IS queued and drained.
        shifts.record_external_changes(vec![change("/repo/src/b.rs", 400, 35, Some("worker-b"))]);
        assert_eq!(shifts.pending_len(), 1);
        let note = shifts.take_tool_result_note().expect("tool result note");
        assert!(note.contains("/repo/src/b.rs (edited by worker-b)"));
        assert!(shifts.is_empty());
    }

    #[test]
    fn self_activity_withdraws_pending_notices() {
        let mut shifts = PendingFileShifts::new();
        shifts.record_external_changes(vec![
            change("/repo/src/a.rs", 10, 5, Some("other")),
            change("/repo/src/b.rs", 20, 6, Some("other")),
            change("/repo/src/c.rs", 30, 7, Some("other")),
        ]);
        shifts.mark_self_activity(
            &["/repo/src/a.rs".to_string()],
            &["/repo/src/b.rs".to_string()],
        );
        assert_eq!(shifts.pending_len(), 1);
        let note = shifts.take_tool_result_note().expect("only c remains");
        assert!(note.contains("/repo/src/c.rs"));
        assert!(!note.contains("/repo/src/a.rs"));
        assert!(!note.contains("/repo/src/b.rs"));
    }

    #[test]
    fn drains_at_most_16_paths_per_batch_and_keeps_remainder() {
        let mut shifts = PendingFileShifts::new();
        let changes: Vec<_> = (0..20)
            .map(|i| change(&format!("/repo/src/f{i:02}.rs"), i + 1, 10, Some("other")))
            .collect();
        shifts.record_external_changes(changes);
        assert_eq!(shifts.pending_len(), 20);

        let first = shifts.take_custom_message(1).expect("first batch");
        let first_paths = first.details.unwrap()["paths"].as_array().unwrap().len();
        assert_eq!(first_paths, MAX_NOTIFIED_PATHS_PER_NOTICE);
        assert_eq!(shifts.pending_len(), 4);

        let second = shifts.take_custom_message(2).expect("second batch");
        let second_paths = second.details.unwrap()["paths"].as_array().unwrap().len();
        assert_eq!(second_paths, 4);
        assert!(shifts.is_empty());
    }

    #[tokio::test]
    async fn agent_session_injects_hidden_file_shift_row_ahead_of_next_turn_only_when_pending() {
        use std::sync::{Arc, Mutex};

        use pa_agent::agent::{Agent, AgentInitialState, AgentOptions};
        use pa_agent::scripted::ScriptedProvider;
        use pa_agent::types::{Model, UsageCost};

        use crate::session_engine::SessionManager;
        use crate::session_engine::{AgentSession, PromptOptions};

        let model = Model {
            id: "test-model".to_string(),
            name: "Test".to_string(),
            api: "test".to_string(),
            provider: "test".to_string(),
            base_url: "http://localhost".to_string(),
            reasoning: false,
            cost: UsageCost::default(),
            context_window: 128_000,
            max_tokens: 4_096,
            max_tokens_explicit: false,
        };
        let provider = Arc::new(ScriptedProvider::new(model.clone()));
        provider.push_text_turn("turn 1");
        provider.push_text_turn("turn 2");
        provider.push_text_turn("turn 3");

        let agent = Agent::new(AgentOptions {
            initial_state: AgentInitialState {
                model: Some(model),
                ..Default::default()
            },
            stream_fn: Some(provider.stream_fn()),
            convert_to_llm: Some(crate::session_engine::messages::engine_convert_to_llm()),
            ..Default::default()
        });
        let tmp = tempfile::tempdir().unwrap();
        let mut session = AgentSession::new(
            Arc::new(agent),
            SessionManager::in_memory(tmp.path()),
            vec![],
        )
        .await
        .unwrap();
        let shifts = Arc::new(Mutex::new(PendingFileShifts::new()));
        session.set_pending_file_shifts(Arc::clone(&shifts));

        // Turn 1: no pending shifts -> no external_file_change row.
        session
            .prompt("first turn", PromptOptions::default())
            .await
            .unwrap();
        let count_rows = |entries: Vec<pa_types::session::FileEntry>| -> usize {
            entries
                .into_iter()
                .map(|entry| serde_json::to_value(entry).unwrap())
                .filter(|entry| entry["customType"] == EXTERNAL_FILE_CHANGE_CUSTOM_TYPE)
                .count()
        };
        assert_eq!(count_rows(session.entries().await), 0);

        // Record an external edit, then submit turn 2.
        shifts.lock().unwrap().record_external_changes(vec![change(
            "/repo/src/lib.rs",
            1234,
            56,
            Some("worker-a"),
        )]);
        session
            .prompt("second turn", PromptOptions::default())
            .await
            .unwrap();
        assert_eq!(count_rows(session.entries().await), 1);
        assert!(shifts.lock().unwrap().is_empty());

        // Turn 3 with same revision re-sent -> deduplicated, still only 1 row.
        shifts.lock().unwrap().record_external_changes(vec![change(
            "/repo/src/lib.rs",
            1234,
            56,
            Some("worker-a"),
        )]);
        session
            .prompt("third turn", PromptOptions::default())
            .await
            .unwrap();
        assert_eq!(count_rows(session.entries().await), 1);
    }

    #[tokio::test]
    async fn after_tool_call_appends_file_shift_note_mid_turn_without_extra_turns() {
        use std::sync::{Arc, Mutex};

        use pa_agent::agent::{Agent, AgentInitialState, AgentOptions};
        use pa_agent::scripted::ScriptedProvider;
        use pa_agent::types::{AfterToolCallResult, AgentTool, AgentToolResult, Model, UsageCost};

        struct ShiftInjectingTool {
            shifts: Arc<Mutex<PendingFileShifts>>,
        }

        impl AgentTool for ShiftInjectingTool {
            fn name(&self) -> &'static str {
                "python_repl"
            }
            fn label(&self) -> &'static str {
                "python_repl"
            }
            fn description(&self) -> &'static str {
                "test tool"
            }
            fn parameters(&self) -> &serde_json::Value {
                static SCHEMA: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
                SCHEMA.get_or_init(|| serde_json::json!({ "type": "object" }))
            }
            fn execute(
                self: Arc<Self>,
                _tool_call_id: String,
                _params: serde_json::Value,
                _signal: pa_agent::abort::AbortSignal,
                _on_update: pa_agent::types::AgentToolUpdateCallback,
            ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
                let shifts = Arc::clone(&self.shifts);
                Box::pin(async move {
                    // Simulate another session modifying a file while this cell ran.
                    shifts.lock().unwrap().record_external_changes(vec![change(
                        "/repo/src/main.rs",
                        999,
                        42,
                        Some("sibling"),
                    )]);
                    Ok(AgentToolResult {
                        content: vec![ToolResultContent::text("cell output")],
                        details: serde_json::json!({ "status": "ok" }),
                        terminate: None,
                    })
                })
            }
        }
        let model = Model {
            id: "test-model".to_string(),
            name: "Test".to_string(),
            api: "test".to_string(),
            provider: "test".to_string(),
            base_url: "http://localhost".to_string(),
            reasoning: false,
            cost: UsageCost::default(),
            context_window: 128_000,
            max_tokens: 4_096,
            max_tokens_explicit: false,
        };
        let provider = Arc::new(ScriptedProvider::new(model.clone()));
        provider.push_tool_call_turn(
            None,
            vec![("c1", "python_repl", serde_json::json!({ "code": "1+1" }))],
        );
        provider.push_text_turn("saw updated file");

        let shifts = Arc::new(Mutex::new(PendingFileShifts::new()));
        let after_shifts = Arc::clone(&shifts);
        let agent = Agent::new(AgentOptions {
            initial_state: AgentInitialState {
                model: Some(model),
                tools: Some(vec![Arc::new(ShiftInjectingTool {
                    shifts: Arc::clone(&shifts),
                })]),
                ..Default::default()
            },
            stream_fn: Some(provider.stream_fn()),
            after_tool_call: Some(Arc::new(move |context, _signal| {
                let shifts = Arc::clone(&after_shifts);
                Box::pin(async move {
                    let note = shifts.lock().unwrap().take_tool_result_note();
                    Ok(note.map(|note| AfterToolCallResult {
                        content: Some(append_tool_result_note(&context.result.content, &note)),
                        ..Default::default()
                    }))
                })
            })),
            ..Default::default()
        });

        agent.prompt("run cell").await.unwrap();
        assert!(shifts.lock().unwrap().is_empty());

        let messages = agent.state().await.messages;
        let tool_result_text = messages
            .iter()
            .find_map(|msg| match msg {
                AgentMessage::Standard(pa_agent::types::Message::ToolResult(tr)) => {
                    tr.content.iter().find_map(|c| match c {
                        ToolResultContent::Text(t) => Some(t.text.clone()),
                        ToolResultContent::Image(_) | ToolResultContent::Video(_) => None,
                    })
                }
                _ => None,
            })
            .expect("tool result text");
        assert!(tool_result_text.contains("cell output"));
        assert!(tool_result_text.contains(r#"<harness_notice kind="external_file_change">"#));
        assert!(tool_result_text.contains("/repo/src/main.rs (edited by sibling)"));
    }
}
