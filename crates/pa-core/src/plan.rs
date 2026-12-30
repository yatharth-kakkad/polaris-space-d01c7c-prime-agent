//! Native durable session plan engine: validation, ID preservation, incremental
//! operations, JSONL persistence via `session_plan_state` custom entries, and
//! kernel host-request handling (`plan_write`, `plan_get`, `plan_clear`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use anyhow::{anyhow, bail, Result};
use pa_types::plan::{
    plan_warnings, PersistedPlanState, PlanCounts, PlanItem, PlanStepStatus, PlanUpdatedBy,
    SessionPlan, PLAN_MAX_ACTIVE_FORM, PLAN_MAX_CONTENT, PLAN_MAX_ID, PLAN_MAX_NOTE,
    PLAN_MAX_STEPS, PLAN_MAX_TITLE, PLAN_SCHEMA_VERSION, PLAN_STATE_CUSTOM_TYPE,
};
use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};

use crate::session::manager::SessionManager;

pub use pa_types::plan::{
    PersistedPlanState as PlanPersistedState, PlanItem as SessionPlanItem,
    PlanStepStatus as SessionPlanStepStatus, PlanUpdatedBy as SessionPlanUpdatedBy,
    SessionPlan as ActiveSessionPlan,
};

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

fn collapse_text(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Normalize a persisted plan state read from JSONL (recomputing `counts` and
/// ensuring schema version 2).
#[must_use]
pub fn normalize_persisted_plan_state(mut state: PersistedPlanState) -> PersistedPlanState {
    if let Some(plan) = state.plan.as_mut() {
        plan.schema = PLAN_SCHEMA_VERSION;
        plan.counts = PlanCounts::from_items(&plan.items);
        if state.revision < plan.revision {
            state.revision = plan.revision;
        }
    }
    state
}

/// Parse one persisted `session_plan_state` JSON payload, returning `None` if
/// malformed.
#[must_use]
pub fn parse_persisted_plan_state(data: &Value) -> Option<PersistedPlanState> {
    let parsed: PersistedPlanState = serde_json::from_value(data.clone()).ok()?;
    if let Some(plan) = &parsed.plan {
        if plan.items.is_empty() || plan.items.len() > PLAN_MAX_STEPS {
            return None;
        }
        if plan.items.iter().any(|item| item.content.trim().is_empty()) {
            return None;
        }
    }
    Some(normalize_persisted_plan_state(parsed))
}

/// Scan a session JSONL file in reverse along its active branch (following
/// `parentId` from the tail entry) and return the newest valid custom payload
/// matching `custom_type`.
#[derive(serde::Deserialize)]
struct CustomRowMeta {
    #[serde(rename = "type")]
    kind: String,
    id: Option<String>,
    #[serde(rename = "parentId")]
    parent_id: Option<String>,
    #[serde(rename = "customType")]
    custom_type: Option<String>,
}

const PLAN_TAIL_CHUNK_BYTES: usize = 65_536;
const PLAN_CACHE_CAPACITY: usize = 32;

struct CachedPlanEntry {
    path: PathBuf,
    file_len: u64,
    modified: Option<SystemTime>,
    tail_sha256: [u8; 32],
    plan: Option<SessionPlan>,
}

static PERSISTED_PLAN_CACHE: LazyLock<Mutex<VecDeque<CachedPlanEntry>>> =
    LazyLock::new(|| Mutex::new(VecDeque::with_capacity(PLAN_CACHE_CAPACITY)));

fn read_latest_active_branch_custom_from_open_file<T>(
    file: &mut std::fs::File,
    tail_offset: u64,
    initial_tail_chunk: Vec<u8>,
    chunk_bytes: usize,
    custom_type: &str,
    parse: impl Fn(&Value) -> Option<T>,
) -> Option<T> {
    let mut expected: Option<String> = None;
    let mut found_leaf = false;
    let mut inspect_line = |raw_line: &[u8]| -> ControlFlow<Option<T>> {
        let Some(first) = raw_line.iter().position(|b| !b.is_ascii_whitespace()) else {
            return ControlFlow::Continue(());
        };
        let last = raw_line
            .iter()
            .rposition(|b| !b.is_ascii_whitespace())
            .unwrap_or(first);
        let trimmed = &raw_line[first..=last];
        let Ok(meta) = serde_json::from_slice::<CustomRowMeta>(trimmed) else {
            return ControlFlow::Continue(());
        };
        if meta.kind == "session" {
            return ControlFlow::Break(None);
        }
        let Some(id) = meta.id else {
            return ControlFlow::Continue(());
        };
        if !found_leaf {
            found_leaf = true;
            expected = Some(id.clone());
        }
        if expected.as_deref() != Some(id.as_str()) {
            return ControlFlow::Continue(());
        }
        expected = meta.parent_id;
        if meta.kind == "custom" && meta.custom_type.as_deref() == Some(custom_type) {
            if let Ok(value) = serde_json::from_slice::<Value>(trimmed) {
                if let Some(parsed) = value.get("data").and_then(&parse) {
                    return ControlFlow::Break(Some(parsed));
                }
            }
        }
        if expected.is_none() {
            return ControlFlow::Break(None);
        }
        ControlFlow::Continue(())
    };

    let mut offset = tail_offset;
    let mut next_chunk = Some(initial_tail_chunk);
    let mut trailing_segments: Vec<Vec<u8>> = Vec::new();

    loop {
        let chunk = if let Some(initial) = next_chunk.take() {
            initial
        } else {
            if offset == 0 {
                break;
            }
            let start = offset.saturating_sub(chunk_bytes as u64);
            let len = (offset - start) as usize;
            file.seek(SeekFrom::Start(start)).ok()?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf).ok()?;
            offset = start;
            buf
        };

        let mut cursor = chunk.len();
        while let Some(nl_pos) = chunk[..cursor].iter().rposition(|&b| b == b'\n') {
            let head = &chunk[nl_pos + 1..cursor];
            let flow = if trailing_segments.is_empty() {
                inspect_line(head)
            } else {
                let total_len = head.len() + trailing_segments.iter().map(Vec::len).sum::<usize>();
                let mut assembled = Vec::with_capacity(total_len);
                assembled.extend_from_slice(head);
                for seg in trailing_segments.drain(..).rev() {
                    assembled.extend_from_slice(&seg);
                }
                inspect_line(&assembled)
            };
            if let ControlFlow::Break(done) = flow {
                return done;
            }
            cursor = nl_pos;
        }
        if cursor > 0 {
            trailing_segments.push(chunk[..cursor].to_vec());
        }
    }

    if !trailing_segments.is_empty() {
        let total_len = trailing_segments.iter().map(Vec::len).sum::<usize>();
        let mut assembled = Vec::with_capacity(total_len);
        for seg in trailing_segments.drain(..).rev() {
            assembled.extend_from_slice(&seg);
        }
        if let ControlFlow::Break(done) = inspect_line(&assembled) {
            return done;
        }
    }
    None
}

/// Read the latest active session plan persisted along the active branch of a
/// session JSONL file, respecting `plan: null` clear tombstones.
///
/// # Panics
///
/// Panics if an entry found while the plan cache is locked cannot be removed.
#[must_use]
pub fn read_persisted_plan_from_file(path: &Path) -> Option<SessionPlan> {
    let mut file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    let file_len = meta.len();
    if file_len == 0 {
        return None;
    }
    let modified = meta.modified().ok();
    let tail_offset = file_len.saturating_sub(PLAN_TAIL_CHUNK_BYTES as u64);
    let tail_len = (file_len - tail_offset) as usize;
    file.seek(SeekFrom::Start(tail_offset)).ok()?;
    let mut tail_chunk = vec![0u8; tail_len];
    file.read_exact(&mut tail_chunk).ok()?;
    let tail_sha256: [u8; 32] = Sha256::digest(&tail_chunk).into();

    {
        let mut cache = PERSISTED_PLAN_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(idx) = cache.iter().position(|entry| {
            entry.file_len == file_len
                && entry.modified == modified
                && entry.tail_sha256 == tail_sha256
                && entry.path == path
        }) {
            let hit = cache.remove(idx).expect("cached index");
            let plan = hit.plan.clone();
            cache.push_back(hit);
            return plan;
        }
    }

    let plan = read_latest_active_branch_custom_from_open_file(
        &mut file,
        tail_offset,
        tail_chunk,
        PLAN_TAIL_CHUNK_BYTES,
        PLAN_STATE_CUSTOM_TYPE,
        parse_persisted_plan_state,
    )
    .and_then(|state| state.plan);

    {
        let mut cache = PERSISTED_PLAN_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.retain(|entry| entry.path != path);
        if cache.len() >= PLAN_CACHE_CAPACITY {
            cache.pop_front();
        }
        cache.push_back(CachedPlanEntry {
            path: path.to_path_buf(),
            file_len,
            modified,
            tail_sha256,
            plan: plan.clone(),
        });
    }
    plan
}

/// Custom message type for the hidden (`display: false`) per-turn `<live-plan>`
/// grounding row delivered ahead of coordinator user turns when a plan is active.
pub const LIVE_PLAN_CONTEXT_CUSTOM_TYPE: &str = "live_plan_context";

/// Render the current session plan as a compact `<live-plan>` grounding block
/// for coordinator user turns (mirroring Polaris's live-plan context without
/// mutating the system prompt or breaking prefix caching).
#[must_use]
pub fn format_live_plan_context(plan: &SessionPlan, from_earlier_turn: bool) -> String {
    if plan.items.is_empty() {
        return String::new();
    }
    let updated_by = match plan.updated_by {
        PlanUpdatedBy::User => "user",
        PlanUpdatedBy::Agent => "agent",
    };
    let all_terminal = plan.items.iter().all(|item| {
        matches!(
            item.status,
            PlanStepStatus::Completed | PlanStepStatus::Skipped
        )
    });
    if all_terminal {
        let user_attr = if matches!(plan.updated_by, PlanUpdatedBy::User) {
            " updated-by=\"user\""
        } else {
            ""
        };
        return format!(
            "<live-plan revision=\"{}\" status=\"all-completed\"{user_attr}>All {} previous steps are finished. If this message requests any edits, fixes, revisions, or actionable work (even 1-2 steps), call `await rlm.plan.write([...])` first to start a fresh roadmap so progress and notifications track every task.</live-plan>",
            plan.revision,
            plan.items.len()
        );
    }

    let mut lines = vec![format!(
        "<live-plan revision=\"{}\" updated-by=\"{updated_by}\">",
        plan.revision
    )];
    for (index, item) in plan.items.iter().enumerate() {
        let suffix = item
            .note
            .as_deref()
            .filter(|note| !note.trim().is_empty())
            .map(|note| format!(" ({note})"))
            .unwrap_or_default();
        let status_label = match item.status {
            PlanStepStatus::Pending => "pending",
            PlanStepStatus::InProgress => "in_progress",
            PlanStepStatus::Completed => "completed",
            PlanStepStatus::Skipped => "skipped",
        };
        lines.push(format!(
            "{}. [{status_label}] {}{suffix}",
            index + 1,
            item.content
        ));
    }
    if matches!(plan.updated_by, PlanUpdatedBy::User) {
        lines.push(
            "The user updated this plan in Polaris; treat these statuses as current.".to_string(),
        );
    }
    if from_earlier_turn
        && plan
            .items
            .iter()
            .any(|item| item.status == PlanStepStatus::InProgress)
    {
        lines.push(
            "Note: in_progress step(s) remain from an earlier turn — verify or reconcile their status, or replace with a fresh list if this starts new work.".to_string(),
        );
    }
    for warning in plan_warnings(&plan.items, None) {
        lines.push(format!("Warning: {warning}"));
    }
    lines.push(
        "Mark each step done immediately when that task finishes — never batch completions at the end, since notifications fire per step and on completion (`await rlm.plan.done(n)` for parallel steps; `advance()` or `done(n, start_next=True)` for sequential work). For immediate steer work, use `await rlm.plan.insert_next(..., start=True)` (or `insert(pos, ..., start=True)`) before remaining pending steps; use `append(...)` for later work. Mark each step `in_progress` as soon as work starts (`await rlm.plan.start(n)` for queued steps). Preserve completed steps on steers, revise with `edit(...)`/`skip(...)`/`write([...])`, and reconcile every step before your final answer.".to_string(),
    );
    lines.push("</live-plan>".to_string());
    lines.join("\n")
}

/// Build the hidden (`display: false`) loop custom message carrying `<live-plan>`
/// ahead of a coordinator user prompt.
///
/// # Panics
///
/// Panics only if `CustomMessage` fails JSON serialization (infallible for string/JSON fields).
#[must_use]
pub fn live_plan_context_prompt_row(
    plan: &SessionPlan,
    from_earlier_turn: bool,
    timestamp: u64,
) -> pa_agent::types::AgentMessage {
    let text = format_live_plan_context(plan, from_earlier_turn);
    let custom = pa_types::session::CustomMessage {
        custom_type: LIVE_PLAN_CONTEXT_CUSTOM_TYPE.to_string(),
        content: pa_types::ai::UserContent::Text(text),
        display: false,
        details: Some(serde_json::json!({
            "revision": plan.revision,
            "updatedBy": match plan.updated_by {
                PlanUpdatedBy::User => "user",
                PlanUpdatedBy::Agent => "agent",
            },
        })),
        timestamp,
        rest: serde_json::Map::default(),
    };
    pa_agent::types::AgentMessage::Custom(pa_agent::types::CustomAgentMessage {
        role: "custom".to_string(),
        payload: serde_json::to_value(&custom).expect("live plan context payload serializes"),
    })
}

#[derive(Debug, Clone)]
struct DraftItem {
    id: Option<String>,
    title: Option<String>,
    content: String,
    status: PlanStepStatus,
    active_form: Option<String>,
    note: Option<String>,
    updated_at: Option<u64>,
}

fn optional_step_text(
    value: Option<&Value>,
    label: &str,
    field: &str,
    max: usize,
) -> Result<Option<String>> {
    let Some(raw) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let text = raw
        .as_str()
        .ok_or_else(|| anyhow!("{label} {field} must be a string."))?;
    let collapsed = collapse_text(text);
    if collapsed.chars().count() > max {
        bail!("{label} {field} exceeds {max} characters.");
    }
    Ok((!collapsed.is_empty()).then_some(collapsed))
}

fn normalize_step(value: &Value, label: &str) -> Result<DraftItem> {
    if let Some(raw) = value.as_str() {
        let content = collapse_text(raw);
        if content.is_empty() {
            bail!("{label} needs content.");
        }
        if content.chars().count() > PLAN_MAX_CONTENT {
            bail!("{label} exceeds {PLAN_MAX_CONTENT} characters; use a concise phrase.");
        }
        return Ok(DraftItem {
            id: None,
            title: None,
            content,
            status: PlanStepStatus::Pending,
            active_form: None,
            note: None,
            updated_at: None,
        });
    }
    let Some(obj) = value.as_object() else {
        bail!("{label} must be a string or an object.");
    };
    let content = obj
        .get("content")
        .and_then(Value::as_str)
        .map(collapse_text)
        .unwrap_or_default();
    if content.is_empty() {
        bail!("{label} needs content.");
    }
    if content.chars().count() > PLAN_MAX_CONTENT {
        bail!("{label} exceeds {PLAN_MAX_CONTENT} characters; use a concise phrase.");
    }
    let status = match obj.get("status") {
        None | Some(Value::Null) => PlanStepStatus::Pending,
        Some(raw) => {
            let slug = raw.as_str().ok_or_else(|| {
                anyhow!("{label} status must be pending, in_progress, completed or skipped.")
            })?;
            PlanStepStatus::parse(slug).ok_or_else(|| {
                anyhow!("{label} status must be pending, in_progress, completed or skipped.")
            })?
        }
    };
    let title = optional_step_text(obj.get("title"), label, "title", PLAN_MAX_TITLE)?;
    let active_form = optional_step_text(
        obj.get("activeForm").or_else(|| obj.get("active_form")),
        label,
        "active_form",
        PLAN_MAX_ACTIVE_FORM,
    )?;
    let note = optional_step_text(obj.get("note"), label, "note", PLAN_MAX_NOTE)?;
    let id = match obj.get("id") {
        None | Some(Value::Null) => None,
        Some(raw) => {
            let text = raw.as_str().ok_or_else(|| {
                anyhow!("{label} id must be a non-empty string up to {PLAN_MAX_ID} characters.")
            })?;
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.chars().count() > PLAN_MAX_ID {
                bail!("{label} id must be a non-empty string up to {PLAN_MAX_ID} characters.");
            }
            Some(trimmed.to_string())
        }
    };
    let updated_at = obj.get("updatedAt").and_then(Value::as_u64);
    Ok(DraftItem {
        id,
        title,
        content,
        status,
        active_form,
        note,
        updated_at,
    })
}

fn validate_plan_items(items: &Value) -> Result<Vec<DraftItem>> {
    let Some(array) = items.as_array() else {
        bail!("A plan has 1-{PLAN_MAX_STEPS} steps.");
    };
    if array.is_empty() || array.len() > PLAN_MAX_STEPS {
        bail!("A plan has 1-{PLAN_MAX_STEPS} steps.");
    }
    let mut plan = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        plan.push(normalize_step(item, &format!("Step {}", index + 1))?);
    }
    if array.iter().all(Value::is_string) {
        if let Some(first) = plan.first_mut() {
            first.status = PlanStepStatus::InProgress;
        }
    }
    Ok(plan)
}

fn normalize_steps(items: &Value, start_index: usize, start: bool) -> Result<Vec<DraftItem>> {
    let Some(array) = items.as_array() else {
        bail!("Name at least one step.");
    };
    if array.is_empty() {
        bail!("Name at least one step.");
    }
    array
        .iter()
        .enumerate()
        .map(|(offset, item)| {
            let mut step = normalize_step(item, &format!("Step {}", start_index + offset + 1))?;
            if start && !step.status.is_terminal() {
                step.status = PlanStepStatus::InProgress;
            }
            Ok(step)
        })
        .collect()
}

fn parse_step_indices(plan_len: usize, values: Option<&Value>) -> Result<Vec<usize>> {
    let Some(array) = values.and_then(Value::as_array) else {
        bail!("Name at least one step number.");
    };
    if array.is_empty() {
        bail!("Name at least one step number.");
    }
    let mut indices = Vec::with_capacity(array.len());
    for value in array {
        let Some(num) = value.as_u64() else {
            bail!("Step {value} does not exist; the plan has {plan_len} steps.");
        };
        let index = usize::try_from(num).unwrap_or(usize::MAX);
        if index < 1 || index > plan_len {
            bail!("Step {num} does not exist; the plan has {plan_len} steps.");
        }
        indices.push(index - 1);
    }
    Ok(indices)
}

fn note_numeric_id(id: &str, counter: &mut u64) {
    if let Some(rest) = id.strip_prefix('s') {
        if !rest.is_empty() && rest.len() <= 15 && rest.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(parsed) = rest.parse::<u64>() {
                *counter = (*counter).max(parsed);
            }
        }
    }
}

fn assign_ids(next: Vec<DraftItem>, previous: &[PlanItem], now: u64) -> Vec<PlanItem> {
    let mut prev_by_id: HashMap<&str, &PlanItem> = HashMap::new();
    let mut prev_by_content: HashMap<String, Vec<&PlanItem>> = HashMap::new();
    let mut counter: u64 = 0;
    for prev in previous {
        prev_by_id.insert(&prev.id, prev);
        note_numeric_id(&prev.id, &mut counter);
        prev_by_content
            .entry(prev.content.to_lowercase())
            .or_default()
            .push(prev);
    }
    for item in &next {
        if let Some(id) = item.id.as_deref() {
            note_numeric_id(id, &mut counter);
        }
    }
    let mut used: HashSet<String> = HashSet::new();
    let mut result = Vec::with_capacity(next.len());
    for item in next {
        let matched = if let Some(id) = item.id.as_deref().filter(|id| !used.contains(*id)) {
            prev_by_id.get(id).copied()
        } else if let Some(bucket) = prev_by_content.get_mut(&item.content.to_lowercase()) {
            bucket
                .iter()
                .position(|candidate| !used.contains(&candidate.id))
                .map(|pos| bucket.remove(pos))
        } else {
            None
        };
        let mut id = item
            .id
            .filter(|id| !used.contains(id))
            .or_else(|| matched.map(|m| m.id.clone()))
            .unwrap_or_default();
        while id.is_empty() || used.contains(&id) {
            counter += 1;
            id = format!("s{counter}");
        }
        used.insert(id.clone());
        let unchanged = matched.is_some_and(|prev| {
            prev.content == item.content
                && prev.title == item.title
                && prev.status == item.status
                && prev.active_form == item.active_form
                && prev.note == item.note
        });
        let updated_at = if unchanged {
            matched.and_then(|prev| prev.updated_at).or(Some(now))
        } else {
            Some(item.updated_at.unwrap_or(now))
        };
        result.push(PlanItem {
            id,
            title: item.title,
            content: item.content,
            status: item.status,
            active_form: item.active_form,
            note: item.note,
            updated_at,
        });
    }
    result
}

fn items_to_drafts(items: &[PlanItem]) -> Vec<DraftItem> {
    items
        .iter()
        .map(|item| DraftItem {
            id: Some(item.id.clone()),
            title: item.title.clone(),
            content: item.content.clone(),
            status: item.status,
            active_form: item.active_form.clone(),
            note: item.note.clone(),
            updated_at: item.updated_at,
        })
        .collect()
}

/// Session-scoped durable plan state driver.
pub struct PlanDriver {
    plan: Option<SessionPlan>,
    last_revision: u64,
    is_coordinator: bool,
}

impl PlanDriver {
    /// Build an empty driver (`is_coordinator == true` for depth 0).
    #[must_use]
    pub fn new(is_coordinator: bool) -> Self {
        Self {
            plan: None,
            last_revision: 0,
            is_coordinator,
        }
    }

    /// Rehydrate from the active branch of a [`SessionManager`].
    #[must_use]
    pub fn load_persisted(session: &SessionManager, is_coordinator: bool) -> Self {
        Self::from_persisted(session.active_plan_state(), is_coordinator)
    }

    /// Rehydrate from an already-loaded [`PersistedPlanState`].
    #[must_use]
    pub fn from_persisted(persisted: Option<PersistedPlanState>, is_coordinator: bool) -> Self {
        match persisted {
            Some(state) => {
                let normalized = normalize_persisted_plan_state(state);
                let last_revision = normalized
                    .revision
                    .max(normalized.plan.as_ref().map_or(0, |plan| plan.revision));
                Self {
                    plan: normalized.plan,
                    last_revision,
                    is_coordinator,
                }
            }
            None => Self::new(is_coordinator),
        }
    }

    /// Update coordinator permission (depth 0 vs child session).
    pub fn set_coordinator(&mut self, is_coordinator: bool) {
        self.is_coordinator = is_coordinator;
    }

    /// Whether this session is allowed to mutate the plan from kernel requests.
    #[must_use]
    pub fn is_coordinator(&self) -> bool {
        self.is_coordinator
    }

    /// Current active plan snapshot, if any.
    #[must_use]
    pub fn current(&self) -> Option<SessionPlan> {
        self.plan.clone().map(|mut plan| {
            plan.counts = PlanCounts::from_items(&plan.items);
            plan.warnings = plan_warnings(&plan.items, None);
            plan
        })
    }

    /// Cached on mutation and branch adoption. No plan text or warning allocation
    /// on the cell completion path.
    pub(crate) fn unfinished_steps(&self) -> usize {
        self.plan
            .as_ref()
            .map_or(0, |plan| plan.counts.pending + plan.counts.in_progress)
    }

    /// Latest monotonic revision (increments across both writes and clears).
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.last_revision
    }

    /// Reload state from a persisted snapshot (e.g. after branch navigation).
    pub fn adopt_persisted(&mut self, persisted: Option<PersistedPlanState>) {
        match persisted {
            Some(state) => {
                let normalized = normalize_persisted_plan_state(state);
                self.last_revision = self
                    .last_revision
                    .max(normalized.revision)
                    .max(normalized.plan.as_ref().map_or(0, |plan| plan.revision));
                self.plan = normalized.plan;
            }
            None => {
                self.plan = None;
            }
        }
    }

    /// Apply one plan mutation payload and persist to `session` when provided.
    ///
    /// Supports both full replacement (`op: "write"` or bare `items: [...]`) and
    /// atomic incremental operations (`done`, `start`, `move_to`, `advance`,
    /// `skip`, `append`, `insert`, `insert_next`, `edit`, `remove`, `set`, `clear`).
    ///
    /// # Errors
    ///
    /// Returns an error on validation failure, missing plan for incremental ops,
    /// or a session persistence failure.
    pub fn apply(
        &mut self,
        payload: &Value,
        updated_by: PlanUpdatedBy,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedPlanState> {
        let obj = payload.as_object();
        let op = obj
            .and_then(|map| map.get("op"))
            .and_then(Value::as_str)
            .unwrap_or("write");
        if op == "clear" {
            return self.clear(updated_by, session);
        }
        let mut insertion = None;
        let next_drafts = match op {
            "write" => {
                let items = obj
                    .and_then(|map| map.get("items"))
                    .ok_or_else(|| anyhow!("A plan has 1-{PLAN_MAX_STEPS} steps."))?;
                validate_plan_items(items)?
            }
            "set" => {
                let replace = obj
                    .and_then(|map| map.get("replace"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if let Some(existing) = &self.plan {
                    let all_terminal = existing.items.iter().all(|item| item.status.is_terminal());
                    if !all_terminal && !replace {
                        bail!(
                            "This conversation already has an active plan; update it with plan.write([...]) or incremental edits, or pass replace=True for a genuinely changed objective."
                        );
                    }
                }
                let items = obj
                    .and_then(|map| map.get("items"))
                    .ok_or_else(|| anyhow!("A plan has 1-{PLAN_MAX_STEPS} steps."))?;
                validate_plan_items(items)?
            }
            "advance" | "done" | "start" | "move_to" | "skip" | "append" | "insert"
            | "insert_next" | "edit" | "remove" => {
                let existing = self.plan.as_ref().ok_or_else(|| {
                    if matches!(op, "append" | "insert" | "insert_next") {
                        let action = if op == "append" { "append to" } else { "insert into" };
                        anyhow!(
                            "No active plan to {action} (the previous plan may have finished and been cleared); call rlm.plan.write([...]) to start a new plan."
                        )
                    } else {
                        anyhow!("There is no plan yet; write or set one first.")
                    }
                })?;
                let mut drafts = items_to_drafts(&existing.items);
                match op {
                    "advance" => {
                        let numbers = obj.and_then(|map| map.get("steps"));
                        if let Some(array) = numbers.and_then(Value::as_array) {
                            if array.is_empty() {
                                advance_default(&mut drafts);
                            } else {
                                if array.len() != 1 {
                                    bail!("Name one step to advance.");
                                }
                                let indices = parse_step_indices(drafts.len(), numbers)?;
                                let target = indices[0];
                                drafts[target].status = PlanStepStatus::Completed;
                                if let Some(next_idx) =
                                    drafts.iter().enumerate().position(|(idx, item)| {
                                        idx > target && item.status == PlanStepStatus::Pending
                                    })
                                {
                                    drafts[next_idx].status = PlanStepStatus::InProgress;
                                }
                            }
                        } else {
                            advance_default(&mut drafts);
                        }
                    }
                    "done" => {
                        let targets =
                            parse_step_indices(drafts.len(), obj.and_then(|map| map.get("steps")))?;
                        for &idx in &targets {
                            drafts[idx].status = PlanStepStatus::Completed;
                        }
                        let start_next = obj
                            .and_then(|map| map.get("startNext").or_else(|| map.get("start_next")))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        if start_next {
                            if let Some(&after) = targets.iter().max() {
                                let has_active_after = drafts
                                    .iter()
                                    .skip(after + 1)
                                    .any(|item| item.status == PlanStepStatus::InProgress);
                                if !has_active_after {
                                    if let Some(next_idx) =
                                        drafts.iter().enumerate().position(|(idx, item)| {
                                            idx > after && item.status == PlanStepStatus::Pending
                                        })
                                    {
                                        drafts[next_idx].status = PlanStepStatus::InProgress;
                                    }
                                }
                            }
                        }
                    }
                    "start" | "move_to" => {
                        let targets =
                            parse_step_indices(drafts.len(), obj.and_then(|map| map.get("steps")))?;
                        let target_set: HashSet<usize> = targets.iter().copied().collect();
                        let complete_previous = op == "move_to"
                            || obj
                                .and_then(|map| {
                                    map.get("completePrevious")
                                        .or_else(|| map.get("complete_previous"))
                                })
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                        if complete_previous {
                            for (idx, item) in drafts.iter_mut().enumerate() {
                                if item.status == PlanStepStatus::InProgress
                                    && !target_set.contains(&idx)
                                {
                                    item.status = PlanStepStatus::Completed;
                                }
                            }
                        }
                        for idx in targets {
                            drafts[idx].status = PlanStepStatus::InProgress;
                        }
                    }
                    "skip" => {
                        let targets =
                            parse_step_indices(drafts.len(), obj.and_then(|map| map.get("steps")))?;
                        let reason = match obj.and_then(|map| map.get("reason")) {
                            None | Some(Value::Null) => None,
                            Some(raw) => {
                                let text = raw
                                    .as_str()
                                    .ok_or_else(|| anyhow!("Skip reason must be a string."))?;
                                let clean = collapse_text(text);
                                if clean.chars().count() > PLAN_MAX_NOTE {
                                    bail!("Skip reason exceeds {PLAN_MAX_NOTE} characters.");
                                }
                                (!clean.is_empty()).then_some(clean)
                            }
                        };
                        for idx in targets {
                            if drafts[idx].status == PlanStepStatus::Completed {
                                bail!(
                                    "Step {} is already completed; use plan.write([...]) to change completed steps.",
                                    idx + 1
                                );
                            }
                            drafts[idx].status = PlanStepStatus::Skipped;
                            if let Some(note) = &reason {
                                drafts[idx].note = Some(note.clone());
                            }
                        }
                    }
                    "append" | "insert" | "insert_next" => {
                        if !drafts.is_empty() && drafts.iter().all(|item| item.status.is_terminal())
                        {
                            let action = if op == "append" {
                                "appending to"
                            } else {
                                "inserting into"
                            };
                            bail!(
                                "The previous plan is already finished; call rlm.plan.write([...]) to start a fresh plan instead of {action} a completed one."
                            );
                        }
                        let index = if op == "insert" {
                            let numbers = obj
                                .and_then(|map| map.get("steps"))
                                .and_then(Value::as_array)
                                .ok_or_else(|| anyhow!("Name one insertion position."))?;
                            if numbers.len() != 1 {
                                bail!("Name one insertion position.");
                            }
                            let pos = numbers[0]
                                .as_u64()
                                .and_then(|v| usize::try_from(v).ok())
                                .unwrap_or(0);
                            if pos < 1 || pos > drafts.len() + 1 {
                                bail!(
                                    "Insert at a position 1-{}; step {pos} does not exist.",
                                    drafts.len() + 1
                                );
                            }
                            pos - 1
                        } else if op == "insert_next" {
                            drafts
                                .iter()
                                .position(|step| step.status == PlanStepStatus::Pending)
                                .unwrap_or(drafts.len())
                        } else {
                            drafts.len()
                        };
                        let start = match payload.get("start") {
                            None => false,
                            Some(Value::Bool(start)) => *start,
                            Some(_) => bail!("start must be a boolean"),
                        };
                        let added = normalize_steps(
                            payload.get("items").unwrap_or(&Value::Null),
                            index,
                            start,
                        )?;
                        // Assign existing steps' IDs first so matching content or an explicit ID in
                        // a middle insertion cannot take a later step's identity.
                        insertion = Some((index, added.len()));
                        drafts.extend(added);
                    }
                    "edit" => {
                        let targets =
                            parse_step_indices(drafts.len(), obj.and_then(|map| map.get("steps")))?;
                        if targets.len() != 1 {
                            bail!("Name one step to edit.");
                        }
                        let target = targets[0];
                        let existing_item = &drafts[target];
                        let content = obj
                            .and_then(|map| map.get("content"))
                            .cloned()
                            .unwrap_or(Value::Null);
                        let title = obj
                            .and_then(|map| map.get("title"))
                            .cloned()
                            .or_else(|| existing_item.title.clone().map(Value::String));
                        let active_form = obj
                            .and_then(|map| {
                                map.get("activeForm").or_else(|| map.get("active_form"))
                            })
                            .cloned()
                            .or_else(|| existing_item.active_form.clone().map(Value::String));
                        let note = obj
                            .and_then(|map| map.get("note"))
                            .cloned()
                            .or_else(|| existing_item.note.clone().map(Value::String));
                        let mut edit_obj = serde_json::Map::new();
                        edit_obj.insert("content".to_string(), content);
                        if let Some(title) = title {
                            edit_obj.insert("title".to_string(), title);
                        }
                        edit_obj.insert(
                            "status".to_string(),
                            serde_json::to_value(existing_item.status)?,
                        );
                        if let Some(af) = active_form {
                            edit_obj.insert("activeForm".to_string(), af);
                        }
                        if let Some(n) = note {
                            edit_obj.insert("note".to_string(), n);
                        }
                        if let Some(id) = &existing_item.id {
                            edit_obj.insert("id".to_string(), Value::String(id.clone()));
                        }
                        drafts[target] = normalize_step(
                            &Value::Object(edit_obj),
                            &format!("Step {}", target + 1),
                        )?;
                    }
                    "remove" => {
                        let mut targets =
                            parse_step_indices(drafts.len(), obj.and_then(|map| map.get("steps")))?;
                        targets.sort_unstable();
                        targets.dedup();
                        for &idx in &targets {
                            match drafts[idx].status {
                                PlanStepStatus::Pending | PlanStepStatus::Skipped => {}
                                PlanStepStatus::InProgress => {
                                    bail!(
                                        "Step {} is in_progress; use plan.skip({}) or plan.write([...]) instead.",
                                        idx + 1,
                                        idx + 1
                                    );
                                }
                                PlanStepStatus::Completed => {
                                    bail!(
                                        "Step {} is completed; only pending or skipped steps can be removed.",
                                        idx + 1
                                    );
                                }
                            }
                        }
                        if drafts.len() <= targets.len() {
                            bail!("Keep at least one step; clear the plan instead.");
                        }
                        for idx in targets.into_iter().rev() {
                            drafts.remove(idx);
                        }
                    }
                    _ => unreachable!(),
                }
                if drafts.is_empty() || drafts.len() > PLAN_MAX_STEPS {
                    bail!("A plan has 1-{PLAN_MAX_STEPS} steps.");
                }
                drafts
            }
            other => bail!("Unknown plan operation \"{other}\"."),
        };

        let now = now_millis();
        let previous_items = self
            .plan
            .as_ref()
            .map_or(&[][..], |plan| plan.items.as_slice());
        let mut items = assign_ids(next_drafts, previous_items, now);
        if let Some((index, count)) = insertion {
            items[index..].rotate_right(count);
        }
        let counts = PlanCounts::from_items(&items);
        let warnings = plan_warnings(&items, self.plan.as_ref().map(|p| p.items.as_slice()));
        self.last_revision += 1;
        let revision = self.last_revision;
        let plan = SessionPlan {
            schema: PLAN_SCHEMA_VERSION,
            items,
            revision,
            updated_at: now,
            updated_by,
            counts,
            warnings,
        };
        let persisted = PersistedPlanState {
            plan: Some(plan.clone()),
            revision,
            updated_at: now,
            updated_by,
        };
        if let Some(session) = session {
            persist_plan_state(session, &persisted)?;
        }
        self.plan = Some(plan);
        Ok(persisted)
    }

    /// Clear the active plan and persist a tombstone record to `session` when provided.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting to the session file fails.
    pub fn clear(
        &mut self,
        updated_by: PlanUpdatedBy,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedPlanState> {
        let now = now_millis();
        self.last_revision += 1;
        let revision = self.last_revision;
        let persisted = PersistedPlanState {
            plan: None,
            revision,
            updated_at: now,
            updated_by,
        };
        if let Some(session) = session {
            persist_plan_state(session, &persisted)?;
        }
        self.plan = None;
        Ok(persisted)
    }
}

fn advance_default(drafts: &mut [DraftItem]) {
    if let Some(current) = drafts
        .iter()
        .position(|item| item.status == PlanStepStatus::InProgress)
    {
        drafts[current].status = PlanStepStatus::Completed;
        let other_active = drafts
            .iter()
            .any(|item| item.status == PlanStepStatus::InProgress);
        if !other_active {
            if let Some(next_idx) = drafts
                .iter()
                .enumerate()
                .position(|(idx, item)| idx > current && item.status == PlanStepStatus::Pending)
            {
                drafts[next_idx].status = PlanStepStatus::InProgress;
            }
        }
    } else if let Some(first_pending) = drafts
        .iter()
        .position(|item| item.status == PlanStepStatus::Pending)
    {
        drafts[first_pending].status = PlanStepStatus::InProgress;
    }
}

fn persist_plan_state(session: &mut SessionManager, state: &PersistedPlanState) -> Result<()> {
    let data = serde_json::to_value(state)?;
    session
        .append_custom_entry(PLAN_STATE_CUSTOM_TYPE, Some(data))
        .map_err(|error| anyhow!("failed to persist plan state: {error}"))?;
    session
        .flush_now()
        .map_err(|error| anyhow!("failed to flush plan state: {error}"))?;
    Ok(())
}

/// Outcome of handling one kernel `plan_*` host request.
#[derive(Debug, Clone)]
pub struct PlanHostOutcome {
    pub response: Value,
    pub mutation: Option<PersistedPlanState>,
}

/// Mutation arguments are positions, not stable IDs. Only disambiguate plans
/// where the two diverge, and never persist presentation fields in the ledger.
pub(crate) fn plan_tool_view(plan: Option<&SessionPlan>) -> Result<Value> {
    let Some(plan) = plan else {
        return Ok(Value::Null);
    };
    let mut view = serde_json::to_value(plan)?;
    if plan.items.iter().enumerate().any(|(i, item)| {
        item.id
            .strip_prefix('s')
            .and_then(|s| s.parse::<usize>().ok())
            != Some(i + 1)
    }) {
        if let Some(items) = view["items"].as_array_mut() {
            for (i, item) in items.iter_mut().enumerate() {
                item["step"] = json!(i + 1);
            }
        }
    }
    Ok(view)
}

/// Handle a kernel `plan_get` / `plan_write` / `plan_clear` host request.
///
/// Coordinator sessions (depth 0) may read and write; child sessions may read
/// via `plan_get` but are refused on `plan_write` and `plan_clear`.
///
/// # Errors
///
/// Returns an error when a child attempts to mutate the plan, the request type
/// is unknown, or plan validation / persistence fails.
pub fn handle_plan_host_request(
    request_type: &str,
    payload: &Value,
    driver: &mut PlanDriver,
    session: &mut SessionManager,
) -> Result<PlanHostOutcome> {
    match request_type {
        "plan_get" | "plan.get" => Ok(PlanHostOutcome {
            response: plan_tool_view(driver.current().as_ref())?,
            mutation: None,
        }),
        "plan_write" | "plan.write" => {
            if !driver.is_coordinator() {
                bail!(
                    "Only the coordinator session can modify the plan; child agents report progress to their parent instead."
                );
            }
            let persisted = driver.apply(payload, PlanUpdatedBy::Agent, Some(session))?;
            Ok(PlanHostOutcome {
                response: plan_tool_view(persisted.plan.as_ref())?,
                mutation: Some(persisted),
            })
        }
        "plan_clear" | "plan.clear" => {
            if !driver.is_coordinator() {
                bail!(
                    "Only the coordinator session can modify the plan; child agents report progress to their parent instead."
                );
            }
            let persisted = driver.clear(PlanUpdatedBy::Agent, Some(session))?;
            Ok(PlanHostOutcome {
                response: Value::Null,
                mutation: Some(persisted),
            })
        }
        _ => bail!("unknown plan request type \"{request_type}\""),
    }
}

/// Build the daemon RPC reply payload for `plan_get` / `plan_update` / `plan_clear`.
#[must_use]
pub fn plan_rpc_response(plan: Option<&SessionPlan>, revision: u64) -> Value {
    json!({
        "plan": plan,
        "revision": revision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn write_reload_update_and_clear_persist_in_jsonl() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        session.materialize_session_file(Some(dir.path().to_path_buf()));
        let file = session
            .get_session_file()
            .expect("persistent file")
            .to_path_buf();

        let mut driver = PlanDriver::load_persisted(&session, true);
        assert!(driver.current().is_none());

        // Write an all-string plan: step 1 starts in_progress automatically.
        let out = handle_plan_host_request(
            "plan_write",
            &json!({ "items": ["Inspect codebase", "Implement plan", "Run tests"] }),
            &mut driver,
            &mut session,
        )
        .unwrap();
        let written = out.mutation.expect("mutation").plan.expect("plan");
        assert_eq!(written.revision, 1);
        assert_eq!(written.items.len(), 3);
        assert_eq!(written.items[0].id, "s1");
        assert_eq!(written.items[0].status, PlanStepStatus::InProgress);
        assert_eq!(written.items[1].status, PlanStepStatus::Pending);
        assert_eq!(written.counts.in_progress, 1);
        assert_eq!(written.counts.pending, 2);

        // Reload from JSONL on disk into a fresh SessionManager and PlanDriver.
        let mut reopened = SessionManager::open(dir.path(), dir.path(), &file);
        let mut reloaded = PlanDriver::load_persisted(&reopened, true);
        let snap = reloaded.current().expect("reloaded plan");
        assert_eq!(snap.revision, 1);
        assert_eq!(snap.items[0].content, "Inspect codebase");
        assert_eq!(snap.items[0].id, "s1");

        // Advance step 1 -> completes step 1 and starts step 2; IDs preserved.
        let adv = handle_plan_host_request(
            "plan_write",
            &json!({ "op": "advance" }),
            &mut reloaded,
            &mut reopened,
        )
        .unwrap();
        let after_adv = adv.mutation.expect("mutation").plan.expect("plan");
        assert_eq!(after_adv.revision, 2);
        assert_eq!(after_adv.items[0].id, "s1");
        assert_eq!(after_adv.items[0].status, PlanStepStatus::Completed);
        assert_eq!(after_adv.items[1].id, "s2");
        assert_eq!(after_adv.items[1].status, PlanStepStatus::InProgress);

        // Clear plan -> persists tombstone with plan: None and monotonic revision.
        let cleared =
            handle_plan_host_request("plan_clear", &json!({}), &mut reloaded, &mut reopened)
                .unwrap();
        assert_eq!(cleared.response, Value::Null);
        let cleared_state = cleared.mutation.expect("clear mutation");
        assert!(cleared_state.plan.is_none());
        assert_eq!(cleared_state.revision, 3);

        // Reopen again: cleared plan stays None and revision stays 3.
        let reopened_again = SessionManager::open(dir.path(), dir.path(), &file);
        let reloaded_again = PlanDriver::load_persisted(&reopened_again, true);
        assert!(reloaded_again.current().is_none());
        assert_eq!(reloaded_again.revision(), 3);
    }

    #[test]
    fn child_session_can_read_but_cannot_write_or_clear_plan() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        let mut driver = PlanDriver::new(true);
        handle_plan_host_request(
            "plan_write",
            &json!({ "items": ["Step one"] }),
            &mut driver,
            &mut session,
        )
        .unwrap();

        driver.set_coordinator(false);
        let read = handle_plan_host_request("plan_get", &json!({}), &mut driver, &mut session)
            .expect("child read allowed");
        assert_eq!(read.response["items"][0]["content"], "Step one");

        let write_err = handle_plan_host_request(
            "plan_write",
            &json!({ "items": ["Child edit"] }),
            &mut driver,
            &mut session,
        )
        .expect_err("child write refused");
        assert!(write_err.to_string().contains("coordinator"));

        let clear_err =
            handle_plan_host_request("plan_clear", &json!({}), &mut driver, &mut session)
                .expect_err("child clear refused");
        assert!(clear_err.to_string().contains("coordinator"));
    }

    #[test]
    fn read_persisted_plan_from_file_respects_tombstones() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        session.materialize_session_file(Some(dir.path().to_path_buf()));
        let file = session.get_session_file().unwrap().to_path_buf();
        let mut driver = PlanDriver::new(true);

        assert!(read_persisted_plan_from_file(&file).is_none());

        driver
            .apply(
                &json!({ "items": ["First step", "Second step"] }),
                PlanUpdatedBy::Agent,
                Some(&mut session),
            )
            .unwrap();
        let read = read_persisted_plan_from_file(&file).expect("active plan");
        assert_eq!(read.items.len(), 2);
        assert_eq!(read.items[0].content, "First step");

        driver
            .clear(PlanUpdatedBy::Agent, Some(&mut session))
            .unwrap();
        assert!(read_persisted_plan_from_file(&file).is_none());
    }

    #[test]
    fn reverse_chunk_reader_handles_multibyte_utf8_oversized_rows_and_branching() {
        use std::io::Write as _;

        let dir = tempdir().unwrap();
        let file = dir.path().join("branched-large.jsonl");
        let oversized_blob = "é🚀日本語".repeat(12_000);
        let lines = [
            json!({ "type": "session", "id": "s0" }).to_string(),
            json!({
                "type": "custom",
                "id": "e1",
                "parentId": null,
                "customType": PLAN_STATE_CUSTOM_TYPE,
                "data": {
                    "plan": {
                        "schema": 2,
                        "revision": 1,
                        "updatedAt": 10,
                        "updatedBy": "agent",
                        "counts": { "total": 1, "pending": 0, "in_progress": 1, "completed": 0, "skipped": 0 },
                        "items": [{
                            "id": "step_1",
                            "content": "Active root step 🚀",
                            "status": "in_progress",
                            "updatedAt": 10
                        }]
                    },
                    "revision": 1,
                    "updatedAt": 10,
                    "updatedBy": "agent"
                }
            })
            .to_string(),
            json!({
                "type": "custom",
                "id": "abandoned",
                "parentId": "e1",
                "customType": PLAN_STATE_CUSTOM_TYPE,
                "data": {
                    "plan": null,
                    "revision": 2,
                    "updatedAt": 20,
                    "updatedBy": "agent"
                }
            })
            .to_string(),
            json!({
                "type": "message",
                "id": "e2",
                "parentId": "e1",
                "message": { "role": "user", "content": oversized_blob }
            })
            .to_string(),
            json!({
                "type": "message",
                "id": "e3",
                "parentId": "e2",
                "message": { "role": "assistant", "content": [] }
            })
            .to_string(),
        ];
        std::fs::write(&file, format!("{}\n", lines.join("\n"))).unwrap();

        let mut open = std::fs::File::open(&file).unwrap();
        let total = open.metadata().unwrap().len();
        let tail_off = total.saturating_sub(17);
        open.seek(SeekFrom::Start(tail_off)).unwrap();
        let mut tail = vec![0u8; (total - tail_off) as usize];
        open.read_exact(&mut tail).unwrap();
        let small_chunk_state = read_latest_active_branch_custom_from_open_file(
            &mut open,
            tail_off,
            tail,
            17,
            PLAN_STATE_CUSTOM_TYPE,
            parse_persisted_plan_state,
        )
        .and_then(|s| s.plan)
        .expect("plan found across tiny chunks");
        assert_eq!(small_chunk_state.items[0].content, "Active root step 🚀");

        let cached = read_persisted_plan_from_file(&file).expect("cached active plan");
        assert_eq!(cached.items[0].content, "Active root step 🚀");
        assert_eq!(read_persisted_plan_from_file(&file), Some(cached));

        let tombstone = json!({
            "type": "custom",
            "id": "e4",
            "parentId": "e3",
            "customType": PLAN_STATE_CUSTOM_TYPE,
            "data": { "plan": null, "revision": 3, "updatedAt": 30, "updatedBy": "agent" }
        });
        let mut append = std::fs::OpenOptions::new()
            .append(true)
            .open(&file)
            .unwrap();
        writeln!(append, "{tombstone}").unwrap();
        assert!(read_persisted_plan_from_file(&file).is_none());
    }

    #[test]
    fn done_start_next_is_idempotent_when_following_step_is_already_active() {
        let mut driver = PlanDriver::new(true);
        driver
            .apply(
                &json!({ "items": ["Step 1", "Step 2", "Step 3"] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap();

        let first = driver
            .apply(
                &json!({ "op": "done", "steps": [1], "startNext": true }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("active plan");
        assert_eq!(first.items[0].status, PlanStepStatus::Completed);
        assert_eq!(first.items[1].status, PlanStepStatus::InProgress);
        assert_eq!(first.items[2].status, PlanStepStatus::Pending);

        // Retrying done(1, start_next=True) must NOT skip step 2 and start step 3 too.
        let second = driver
            .apply(
                &json!({ "op": "done", "steps": [1], "startNext": true }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("active plan");
        assert_eq!(second.items[0].status, PlanStepStatus::Completed);
        assert_eq!(second.items[1].status, PlanStepStatus::InProgress);
        assert_eq!(second.items[2].status, PlanStepStatus::Pending);
        assert_eq!(second.counts.in_progress, 1);
    }

    #[test]
    fn format_live_plan_context_grounds_active_user_edited_and_completed_plans() {
        let mut driver = PlanDriver::new(true);
        let active = driver
            .apply(
                &json!({
                    "items": [
                        { "content": "Audit", "status": "completed" },
                        { "content": "Patch", "status": "in_progress", "note": "halfway" },
                        { "content": "Verify", "status": "pending" }
                    ]
                }),
                PlanUpdatedBy::User,
                None,
            )
            .unwrap()
            .plan
            .expect("active plan");

        let idle_ctx = format_live_plan_context(&active, true);
        assert!(idle_ctx.contains("<live-plan revision=\"1\" updated-by=\"user\">"));
        assert!(idle_ctx.contains("1. [completed] Audit"));
        assert!(idle_ctx.contains("2. [in_progress] Patch (halfway)"));
        assert!(idle_ctx.contains("3. [pending] Verify"));
        assert!(idle_ctx.contains("The user updated this plan in Polaris"));
        assert!(idle_ctx.contains("in_progress step(s) remain from an earlier turn"));
        assert!(idle_ctx.contains("</live-plan>"));

        let steer_ctx = format_live_plan_context(&active, false);
        assert!(!steer_ctx.contains("in_progress step(s) remain from an earlier turn"));

        let row = live_plan_context_prompt_row(&active, true, 123);
        let pa_agent::types::AgentMessage::Custom(custom) = row else {
            panic!("expected custom row");
        };
        assert_eq!(
            custom.payload.get("customType").and_then(Value::as_str),
            Some(LIVE_PLAN_CONTEXT_CUSTOM_TYPE)
        );
        assert_eq!(
            custom.payload.get("display").and_then(Value::as_bool),
            Some(false)
        );

        let completed = driver
            .apply(
                &json!({ "op": "done", "steps": [2, 3] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("completed plan");
        let done_ctx = format_live_plan_context(&completed, true);
        assert!(done_ctx.contains("status=\"all-completed\""));
        assert!(done_ctx.contains("All 3 previous steps are finished."));
    }

    fn apply_plan(driver: &mut PlanDriver, payload: &Value) -> SessionPlan {
        driver
            .apply(payload, PlanUpdatedBy::Agent, /*session*/ None)
            .unwrap()
            .plan
            .unwrap()
    }

    #[test]
    fn edits_preserve_or_replace_titles_without_changing_step_identity() {
        let mut driver = PlanDriver::new(/*is_coordinator*/ true);
        let before = apply_plan(
            &mut driver,
            &json!({"items": [{"title": "  Read   logs ", "content": "Check server errors"}]}),
        );
        let edit = json!({"op": "edit", "steps": [1], "content": "Trace server errors"});
        let edited = apply_plan(&mut driver, &edit);
        assert_eq!(edited.items[0].title.as_deref(), Some("Read logs"));
        let mut rename = edit;
        rename["title"] = json!("Trace failures");
        let renamed = apply_plan(&mut driver, &rename);
        assert_eq!(renamed.items[0].title.as_deref(), Some("Trace failures"));
        assert_eq!(renamed.items[0].id, before.items[0].id);
        rename["title"] = json!(" ");
        let cleared = apply_plan(&mut driver, &rename);
        assert_eq!(cleared.items[0].title, None);
    }

    #[test]
    fn additions_can_start_all_new_non_terminal_steps_in_one_revision() {
        use PlanStepStatus::{Completed, InProgress, Skipped};

        for (op, index) in [("append", 2), ("insert", 1), ("insert_next", 0)] {
            let mut driver = PlanDriver::new(/*is_coordinator*/ true);
            let before = apply_plan(&mut driver, &json!({ "items": [{"content": "A"}, "B"] }));
            let mut payload = json!({
                "op": op, "start": true,
                "items": [
                    "Fix",
                    {"title": "Verify", "content": "Check", "status": "pending"},
                    {"content": "Found", "status": "completed"},
                    {"content": "Obsolete", "status": "skipped"}
                ]
            });
            if op == "insert" {
                payload["steps"] = json!([2]);
            }
            let mut after = apply_plan(&mut driver, &payload);
            assert_eq!(after.revision, before.revision + 1);
            assert_eq!(after.items[index + 1].title.as_deref(), Some("Verify"));
            let added: Vec<_> = after
                .items
                .drain(index..index + 4)
                .map(|item| item.status)
                .collect();
            assert_eq!(added, [InProgress, InProgress, Completed, Skipped], "{op}");
            assert_eq!(after.items, before.items, "{op}");
        }
    }

    #[test]
    fn additions_reject_non_boolean_start_without_changing_the_plan_or_revision() {
        let mut driver = PlanDriver::new(/*is_coordinator*/ true);
        let before = apply_plan(&mut driver, &json!({ "items": ["Inspect", "Verify"] }));
        for request in [
            json!({ "op": "append", "items": ["Patch"], "start": 1 }),
            json!({ "op": "insert", "steps": [2], "items": ["Patch"], "start": "true" }),
            json!({ "op": "insert_next", "items": ["Patch"], "start": null }),
        ] {
            let error = driver
                .apply(&request, PlanUpdatedBy::Agent, /*session*/ None)
                .unwrap_err();
            assert_eq!(error.to_string(), "start must be a boolean");
            assert_eq!(driver.current().as_ref(), Some(&before));
            assert_eq!(driver.revision(), before.revision);
        }
    }

    #[test]
    fn reordered_plan_exposes_positions_without_changing_stable_ids() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        let mut driver = PlanDriver::new(/*is_coordinator*/ true);
        apply_plan(&mut driver, &json!({"items":["Inspect","Check"]}));
        let inserted = handle_plan_host_request(
            "plan_write",
            &json!({"op":"insert_next", "items":["Patch"]}),
            &mut driver,
            &mut session,
        )
        .unwrap();
        let view =
            handle_plan_host_request("plan_get", &json!({}), &mut driver, &mut session).unwrap();
        assert_eq!(inserted.response, view.response);
        let step = &view.response["items"][2];
        assert_eq!(step["id"], "s2");
        assert_eq!(step["step"], 3);
        let after = apply_plan(&mut driver, &json!({"op":"done", "steps":[step["step"]]}));
        assert_eq!(after.items[2].status, PlanStepStatus::Completed);
        assert_eq!(after.items[1].status, PlanStepStatus::Pending);
        assert!(serde_json::to_value(after).unwrap()["items"][2]
            .get("step")
            .is_none());
    }

    #[test]
    fn insert_next_before_pending_preserves_existing_ids_even_when_steps_repeat() {
        let mut driver = PlanDriver::new(/*is_coordinator*/ true);
        let before = apply_plan(
            &mut driver,
            &json!({"items": [
                {"content": "Inspect", "status": "completed"},
                {"content": "Optional", "status": "skipped"},
                {"content": "Patch", "status": "in_progress"},
                {"content": "Verify", "status": "pending"},
                {"content": "Ship", "id": "release"}
            ]}),
        );
        let after = apply_plan(
            &mut driver,
            &json!({
                "op": "insert_next", "start": true,
                "items": ["Verify", {"content": "Review", "id": "release"}]
            }),
        );
        assert_eq!(after.items[..3], before.items[..3]);
        assert_eq!(after.items[5..], before.items[3..]);
        let ids: HashSet<_> = after.items.iter().map(|item| &item.id).collect();
        assert_eq!(ids.len(), after.items.len());
        let added: Vec<_> = after.items[3..5]
            .iter()
            .map(|item| (item.content.as_str(), item.status))
            .collect();
        assert_eq!(
            added,
            [
                ("Verify", PlanStepStatus::InProgress),
                ("Review", PlanStepStatus::InProgress)
            ]
        );
        assert!(after.warnings.is_empty());
    }

    #[test]
    fn insert_next_appends_when_all_steps_are_running_and_honors_explicit_status() {
        let mut driver = PlanDriver::new(/*is_coordinator*/ true);
        let before = apply_plan(
            &mut driver,
            &json!({"items": [
                {"content": "Patch", "status": "in_progress"},
                {"content": "Review", "status": "in_progress"}
            ]}),
        );
        let after = apply_plan(
            &mut driver,
            &json!({
                "op": "insert_next",
                "items": [{"content": "Docs", "status": "in_progress"}, "Ship"]
            }),
        );
        assert_eq!(after.items[..2], before.items);
        assert_eq!(after.items[2].status, PlanStepStatus::InProgress);
        assert_eq!(after.items[3].status, PlanStepStatus::Pending);
    }

    #[test]
    fn additions_reject_completed_or_cleared_plans() {
        let mut driver = PlanDriver::new(true);

        // Cleared / absent plan gives a clear hint to start a new plan.
        let empty_err = driver
            .apply(
                &json!({ "op": "append", "items": [{ "content": "New step" }] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap_err()
            .to_string();
        assert!(empty_err.contains("No active plan to append to"));
        assert!(empty_err.contains("rlm.plan.write"));

        // Appending a string to a live plan queues it, unlike writing an all-string plan.
        driver
            .apply(
                &json!({
                    "items": [
                        { "content": "Step 1", "status": "completed" },
                        { "content": "Step 2", "status": "in_progress" }
                    ]
                }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap();
        let appended = driver
            .apply(
                &json!({ "op": "append", "items": ["Step 3"] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .unwrap();
        assert_eq!(appended.items.len(), 3);
        assert_eq!(appended.items[2].status, PlanStepStatus::Pending);

        // No operation can add steps once every step is completed or skipped.
        driver
            .apply(
                &json!({ "op": "done", "steps": [2] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap();
        driver
            .apply(
                &json!({ "op": "skip", "steps": [3], "reason": "not needed" }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap();

        for request in [
            json!({ "op": "append", "items": ["Next task"] }),
            json!({ "op": "insert", "steps": [4], "items": ["Next task"] }),
            json!({ "op": "insert_next", "items": ["Next task"], "start": true }),
        ] {
            let error = driver
                .apply(&request, PlanUpdatedBy::Agent, /*session*/ None)
                .unwrap_err()
                .to_string();
            assert!(error.contains("already finished"));
            assert!(error.contains("rlm.plan.write"));
        }

        // Writing a fresh plan still works cleanly.
        let fresh = driver
            .apply(
                &json!({ "op": "write", "items": [{ "content": "Fresh plan step" }] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .unwrap();
        assert_eq!(fresh.items.len(), 1);
        assert_eq!(fresh.items[0].content, "Fresh plan step");
    }

    #[test]
    fn one_and_two_step_plans_and_all_completed_guidance_work_cleanly() {
        let mut driver = PlanDriver::new(true);

        // 1-step roadmap works cleanly without any minimum-step restriction.
        let one_step = driver
            .apply(
                &json!({ "op": "write", "items": ["Fix typo in config parser"] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("1-step active plan");
        assert_eq!(one_step.items.len(), 1);
        assert_eq!(one_step.items[0].status, PlanStepStatus::InProgress);
        assert_eq!(one_step.counts.in_progress, 1);

        let one_active_ctx = format_live_plan_context(&one_step, false);
        assert!(one_active_ctx.contains("1. [in_progress] Fix typo in config parser"));
        assert!(one_active_ctx.contains("Mark each step done immediately when that task finishes"));
        assert!(one_active_ctx.contains("notifications fire per step and on completion"));
        assert!(one_active_ctx.contains("insert_next(..., start=True)"));
        assert!(one_active_ctx.contains("insert(pos, ..., start=True)"));
        assert!(one_active_ctx.contains("`append(...)` for later work"));
        assert!(one_active_ctx.contains("`in_progress` as soon as work starts"));

        let one_done = driver
            .apply(
                &json!({ "op": "done", "steps": [1] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("1-step completed plan");
        assert_eq!(one_done.counts.completed, 1);
        assert_eq!(one_done.counts.in_progress, 0);

        let one_done_ctx = format_live_plan_context(&one_done, true);
        assert!(one_done_ctx.contains("status=\"all-completed\""));
        assert!(one_done_ctx.contains(
            "All 1 previous steps are finished. If this message requests any edits, fixes, revisions, or actionable work (even 1-2 steps), call `await rlm.plan.write([...])` first to start a fresh roadmap so progress and notifications track every task."
        ));

        // 2-step follow-up revision roadmap right after a completed roadmap works cleanly.
        let two_step = driver
            .apply(
                &json!({
                    "op": "write",
                    "items": ["Apply requested copy edit", "Run targeted tests"]
                }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("2-step active plan");
        assert_eq!(two_step.items.len(), 2);
        assert_eq!(two_step.items[0].status, PlanStepStatus::InProgress);
        assert_eq!(two_step.items[1].status, PlanStepStatus::Pending);

        let mid = driver
            .apply(
                &json!({ "op": "done", "steps": [1], "startNext": true }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("2-step midpoint plan");
        assert_eq!(mid.items[0].status, PlanStepStatus::Completed);
        assert_eq!(mid.items[1].status, PlanStepStatus::InProgress);

        let two_done = driver
            .apply(
                &json!({ "op": "done", "steps": [2] }),
                PlanUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .plan
            .expect("2-step completed plan");
        assert_eq!(two_done.counts.completed, 2);
        assert_eq!(two_done.counts.in_progress, 0);

        let two_done_ctx = format_live_plan_context(&two_done, true);
        assert!(two_done_ctx.contains("status=\"all-completed\""));
        assert!(two_done_ctx.contains("All 2 previous steps are finished."));
        assert!(two_done_ctx.contains("even 1-2 steps"));
        assert!(two_done_ctx.contains("await rlm.plan.write([...])"));
    }
}
