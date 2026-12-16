//! Native durable declarative experiment board engine: validation, slug
//! enforcement, JSONL persistence via `session_experiment_board_state` custom
//! entries, and kernel host-request handling (`experiment_board_write`,
//! `experiment_board_get`, `experiment_board_clear`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use pa_types::experiment_board::{
    is_valid_experiment_slug, ExperimentBoard, ExperimentCounts, ExperimentDecision,
    ExperimentEntry, ExperimentEntryGit, ExperimentPrimaryMetric, ExperimentSource,
    ExperimentSourceState, ExperimentStatus, ExperimentUpdatedBy, PersistedExperimentBoardState,
    EXPERIMENT_BOARD_CUSTOM_TYPE, EXPERIMENT_BOARD_SCHEMA_VERSION, EXPERIMENT_MAX_DECISIONS,
    EXPERIMENT_MAX_DECISION_TEXT, EXPERIMENT_MAX_ENTRIES, EXPERIMENT_MAX_FILES, EXPERIMENT_MAX_ID,
    EXPERIMENT_MAX_LABEL, EXPERIMENT_MAX_METRICS, EXPERIMENT_MAX_NOTE, EXPERIMENT_MAX_OBJECTIVE,
};
use serde_json::{json, Map, Value};

use crate::session::manager::SessionManager;

pub use pa_types::experiment_board::{
    ExperimentBoard as ActiveExperimentBoard,
    PersistedExperimentBoardState as ExperimentBoardPersistedState,
};

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

fn collapse_text(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn validate_persisted_board(board: &ExperimentBoard) -> bool {
    let objective = board.objective.trim();
    if objective.is_empty() || objective.chars().count() > EXPERIMENT_MAX_OBJECTIVE {
        return false;
    }
    if board.entries.len() > EXPERIMENT_MAX_ENTRIES
        || board.decisions.len() > EXPERIMENT_MAX_DECISIONS
    {
        return false;
    }
    if board
        .baseline
        .as_deref()
        .is_some_and(|baseline| !is_valid_experiment_slug(baseline))
    {
        return false;
    }
    let mut seen_ids = HashSet::with_capacity(board.entries.len());
    for entry in &board.entries {
        if !is_valid_experiment_slug(&entry.id) || !seen_ids.insert(entry.id.as_str()) {
            return false;
        }
        if entry
            .parent
            .as_deref()
            .is_some_and(|parent| !is_valid_experiment_slug(parent) || parent == entry.id)
        {
            return false;
        }
    }
    true
}

/// Normalize a persisted experiment board state read from JSONL (recomputing
/// `counts` and ensuring schema version 2).
#[must_use]
pub fn normalize_persisted_experiment_board_state(
    mut state: PersistedExperimentBoardState,
) -> PersistedExperimentBoardState {
    if let Some(board) = state.board.as_mut() {
        board.schema = EXPERIMENT_BOARD_SCHEMA_VERSION;
        board.counts = ExperimentCounts::from_entries(&board.entries);
        if state.revision < board.revision {
            state.revision = board.revision;
        }
    }
    state
}

/// Parse one persisted `session_experiment_board_state` JSON payload, returning
/// `None` if malformed or out of bounds.
#[must_use]
pub fn parse_persisted_experiment_board_state(
    data: &Value,
) -> Option<PersistedExperimentBoardState> {
    let parsed: PersistedExperimentBoardState = serde_json::from_value(data.clone()).ok()?;
    if parsed
        .board
        .as_ref()
        .is_some_and(|board| !validate_persisted_board(board))
    {
        return None;
    }
    Some(normalize_persisted_experiment_board_state(parsed))
}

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

/// Scan a session JSONL file in reverse along its active branch (following
/// `parentId` from the tail entry) and return the newest valid custom payload
/// matching `custom_type`.
pub(crate) fn read_latest_active_branch_custom<T>(
    path: &Path,
    custom_type: &str,
    parse: impl Fn(&Value) -> Option<T>,
) -> Option<T> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut expected: Option<String> = None;
    let mut found_leaf = false;
    for line in raw.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(meta) = serde_json::from_str::<CustomRowMeta>(trimmed) else {
            continue;
        };
        if meta.kind == "session" {
            break;
        }
        let Some(id) = meta.id else {
            continue;
        };
        if !found_leaf {
            found_leaf = true;
            expected = Some(id.clone());
        }
        if expected.as_deref() != Some(id.as_str()) {
            continue;
        }
        expected = meta.parent_id;
        if meta.kind == "custom" && meta.custom_type.as_deref() == Some(custom_type) {
            if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
                if let Some(parsed) = value.get("data").and_then(&parse) {
                    return Some(parsed);
                }
            }
        }
        if expected.is_none() {
            break;
        }
    }
    None
}

/// Read the latest active experiment board persisted along the active branch of
/// a session JSONL file, respecting `board: null` clear tombstones.
#[must_use]
pub fn read_persisted_experiment_board_from_file(path: &Path) -> Option<ExperimentBoard> {
    read_latest_active_branch_custom(
        path,
        EXPERIMENT_BOARD_CUSTOM_TYPE,
        parse_persisted_experiment_board_state,
    )
    .and_then(|state| state.board)
}

fn parse_optional_trimmed_string(
    obj: &Map<String, Value>,
    keys: &[&str],
    label: &str,
    max_chars: usize,
) -> Result<Option<String>> {
    let raw = keys.iter().find_map(|key| obj.get(*key));
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| anyhow!("{label} must be a string."))?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            if trimmed.chars().count() > max_chars {
                bail!("{label} exceeds {max_chars} characters.");
            }
            Ok(Some(trimmed.to_string()))
        }
    }
}

fn parse_optional_collapsed_string(
    obj: &Map<String, Value>,
    keys: &[&str],
    label: &str,
    max_chars: usize,
) -> Result<Option<String>> {
    let raw = keys.iter().find_map(|key| obj.get(*key));
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| anyhow!("{label} must be a string."))?;
            let collapsed = collapse_text(text);
            if collapsed.is_empty() {
                return Ok(None);
            }
            if collapsed.chars().count() > max_chars {
                bail!("{label} exceeds {max_chars} characters.");
            }
            Ok(Some(collapsed))
        }
    }
}

fn parse_primary_metric(value: Option<&Value>) -> Result<Option<ExperimentPrimaryMetric>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    if let Some(key_raw) = raw.as_str() {
        let key = key_raw.trim();
        if key.is_empty() || key.chars().count() > EXPERIMENT_MAX_ID {
            bail!("primary_metric key must be a non-empty string up to {EXPERIMENT_MAX_ID} characters.");
        }
        return Ok(Some(ExperimentPrimaryMetric {
            key: key.to_string(),
            higher_is_better: true,
            unit: None,
        }));
    }
    let Some(obj) = raw.as_object() else {
        bail!("primary_metric must be a string or an object.");
    };
    let key =
        parse_optional_trimmed_string(obj, &["key"], "primary_metric key", EXPERIMENT_MAX_ID)?
            .ok_or_else(|| {
                anyhow!(
                    "primary_metric requires a non-empty \"key\" (e.g. {{\"key\": \"f1\", \"higher_is_better\": true, \"unit\": \"%\"}})."
                )
            })?;
    let higher_is_better =
        match obj
            .get("higherIsBetter")
            .or_else(|| obj.get("higher_is_better"))
        {
            Some(Value::Bool(flag)) => *flag,
            Some(Value::Null) | None => {
                match obj.get("direction") {
                    None | Some(Value::Null) => true,
                    Some(Value::String(raw_dir)) => {
                        match raw_dir.trim().to_ascii_lowercase().as_str() {
                    "lower" | "min" | "minimize" => false,
                    "higher" | "max" | "maximize" => true,
                    _ => bail!(
                        "primary_metric direction \"{raw_dir}\" must be \"higher\"/\"max\"/\"maximize\" or \"lower\"/\"min\"/\"minimize\"."
                    ),
                }
                    }
                    Some(_) => bail!(
                        "primary_metric direction must be a string (\"higher\" or \"lower\")."
                    ),
                }
            }
            Some(_) => bail!("primary_metric higherIsBetter must be a boolean."),
        };
    let unit = parse_optional_trimmed_string(obj, &["unit"], "primary_metric unit", 32)?;
    Ok(Some(ExperimentPrimaryMetric {
        key,
        higher_is_better,
        unit,
    }))
}

fn parse_source(value: Option<&Value>) -> Result<Option<ExperimentSource>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(obj) = raw.as_object() else {
        bail!("source must be an object.");
    };
    let path = parse_optional_trimmed_string(obj, &["path"], "source path", 512)?
        .ok_or_else(|| anyhow!("source requires a non-empty path."))?;
    let id_field = parse_optional_trimmed_string(
        obj,
        &["idField", "id_field"],
        "source idField",
        EXPERIMENT_MAX_ID,
    )?;
    let label_field = parse_optional_trimmed_string(
        obj,
        &["labelField", "label_field"],
        "source labelField",
        EXPERIMENT_MAX_ID,
    )?;
    let status_field = parse_optional_trimmed_string(
        obj,
        &["statusField", "status_field"],
        "source statusField",
        EXPERIMENT_MAX_ID,
    )?;
    let mut metrics = Vec::new();
    if let Some(raw_metrics) = obj.get("metrics").filter(|v| !v.is_null()) {
        let Some(array) = raw_metrics.as_array() else {
            bail!("source metrics must be an array of strings.");
        };
        if array.len() > EXPERIMENT_MAX_METRICS {
            bail!("source metrics supports at most {EXPERIMENT_MAX_METRICS} keys.");
        }
        let mut seen = HashSet::new();
        for item in array {
            let text = item
                .as_str()
                .ok_or_else(|| anyhow!("source metrics items must be strings."))?;
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.chars().count() > EXPERIMENT_MAX_ID {
                bail!("source metric key must be a non-empty string up to {EXPERIMENT_MAX_ID} characters.");
            }
            if seen.insert(trimmed.to_string()) {
                metrics.push(trimmed.to_string());
            }
        }
    }
    Ok(Some(ExperimentSource {
        path,
        id_field,
        label_field,
        metrics,
        status_field,
    }))
}

fn parse_source_state(value: Option<&Value>) -> Result<Option<ExperimentSourceState>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(obj) = raw.as_object() else {
        bail!("sourceState must be an object.");
    };
    let resolved_path = parse_optional_trimmed_string(
        obj,
        &["resolvedPath", "resolved_path"],
        "sourceState resolvedPath",
        1024,
    )?
    .ok_or_else(|| anyhow!("sourceState requires resolvedPath."))?;
    let exists = obj
        .get("exists")
        .and_then(Value::as_bool)
        .ok_or_else(|| anyhow!("sourceState requires boolean exists."))?;
    let row_count = match obj.get("rowCount").or_else(|| obj.get("row_count")) {
        None | Some(Value::Null) => 0,
        Some(raw_count) => raw_count
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow!("sourceState rowCount must be a non-negative integer."))?,
    };
    let updated_at = match obj.get("updatedAt").or_else(|| obj.get("updated_at")) {
        None | Some(Value::Null) => None,
        Some(raw_ts) => Some(
            raw_ts
                .as_u64()
                .ok_or_else(|| anyhow!("sourceState updatedAt must be an integer."))?,
        ),
    };
    let error = parse_optional_collapsed_string(obj, &["error"], "sourceState error", 500)?;
    Ok(Some(ExperimentSourceState {
        resolved_path,
        exists,
        row_count,
        updated_at,
        error,
    }))
}

fn parse_entry_git(value: Option<&Value>, label: &str) -> Result<Option<ExperimentEntryGit>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(obj) = raw.as_object() else {
        bail!("{label} git must be an object.");
    };
    let branch =
        parse_optional_trimmed_string(obj, &["branch"], &format!("{label} git.branch"), 200)?;
    let commit =
        parse_optional_trimmed_string(obj, &["commit"], &format!("{label} git.commit"), 64)?;
    let dirty = match obj.get("dirty") {
        None | Some(Value::Null) => 0,
        Some(raw_dirty) => raw_dirty
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow!("{label} git.dirty must be a non-negative integer."))?,
    };
    Ok(Some(ExperimentEntryGit {
        branch,
        commit,
        dirty,
    }))
}

fn parse_entry(value: &Value, index: usize) -> Result<ExperimentEntry> {
    let label_prefix = format!("Entry {}", index + 1);
    let Some(obj) = value.as_object() else {
        bail!("{label_prefix} must be an object.");
    };
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("{label_prefix} requires a slug id."))?;
    if !is_valid_experiment_slug(id) {
        bail!(
            "{label_prefix} id \"{id}\" must match /^[a-zA-Z0-9._/-]{{1,{EXPERIMENT_MAX_ID}}}$/."
        );
    }
    let label = parse_optional_collapsed_string(
        obj,
        &["label"],
        &format!("{label_prefix} label"),
        EXPERIMENT_MAX_LABEL,
    )?
    .unwrap_or_else(|| id.to_string());
    let parent = match obj.get("parent") {
        None | Some(Value::Null) => None,
        Some(raw) => {
            let text = raw
                .as_str()
                .ok_or_else(|| anyhow!("{label_prefix} parent must be a slug string or null."))?;
            if text.is_empty() {
                None
            } else {
                if !is_valid_experiment_slug(text) {
                    bail!(
                        "{label_prefix} parent \"{text}\" must match /^[a-zA-Z0-9._/-]{{1,{EXPERIMENT_MAX_ID}}}$/."
                    );
                }
                if text == id {
                    bail!("{label_prefix} parent cannot reference itself (\"{id}\").");
                }
                Some(text.to_string())
            }
        }
    };
    let status = match obj.get("status") {
        None | Some(Value::Null) => ExperimentStatus::Running,
        Some(raw) => {
            let slug = raw.as_str().ok_or_else(|| {
                anyhow!("{label_prefix} status must be running, done, kept, pruned, deferred or failed.")
            })?;
            ExperimentStatus::parse(slug).ok_or_else(|| {
                anyhow!("{label_prefix} status \"{slug}\" must be running, done, kept, pruned, deferred or failed.")
            })?
        }
    };
    let mut metrics = BTreeMap::new();
    if let Some(raw_metrics) = obj.get("metrics").filter(|v| !v.is_null()) {
        let Some(map) = raw_metrics.as_object() else {
            bail!("{label_prefix} metrics must be an object.");
        };
        if map.len() > EXPERIMENT_MAX_METRICS {
            bail!("{label_prefix} supports at most {EXPERIMENT_MAX_METRICS} metrics.");
        }
        for (metric_key, metric_val) in map {
            let trimmed_key = metric_key.trim();
            if trimmed_key.is_empty() || trimmed_key.chars().count() > EXPERIMENT_MAX_ID {
                bail!(
                    "{label_prefix} metric key must be a non-empty string up to {EXPERIMENT_MAX_ID} characters."
                );
            }
            match metric_val {
                Value::Null => {}
                Value::Number(_) | Value::String(_) | Value::Bool(_) => {
                    metrics.insert(trimmed_key.to_string(), metric_val.clone());
                }
                Value::Array(_) | Value::Object(_) => {
                    bail!("{label_prefix} metric \"{trimmed_key}\" must be a number, string, or boolean.");
                }
            }
        }
    }
    let mut files = Vec::new();
    if let Some(raw_files) = obj.get("files").filter(|v| !v.is_null()) {
        let Some(array) = raw_files.as_array() else {
            bail!("{label_prefix} files must be an array of strings.");
        };
        if array.len() > EXPERIMENT_MAX_FILES {
            bail!("{label_prefix} supports at most {EXPERIMENT_MAX_FILES} files.");
        }
        let mut seen = HashSet::new();
        for item in array {
            let text = item
                .as_str()
                .ok_or_else(|| anyhow!("{label_prefix} files items must be strings."))?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if seen.insert(trimmed.to_string()) {
                files.push(trimmed.to_string());
            }
        }
    }
    let worktree = parse_optional_trimmed_string(
        obj,
        &["worktree"],
        &format!("{label_prefix} worktree"),
        512,
    )?;
    let note = parse_optional_collapsed_string(
        obj,
        &["note"],
        &format!("{label_prefix} note"),
        EXPERIMENT_MAX_NOTE,
    )?;
    let from_source = match obj.get("fromSource").or_else(|| obj.get("from_source")) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => bail!("{label_prefix} fromSource must be a boolean."),
    };
    let git = parse_entry_git(obj.get("git"), &label_prefix)?;

    Ok(ExperimentEntry {
        id: id.to_string(),
        label,
        parent,
        status,
        metrics,
        files,
        worktree,
        note,
        from_source,
        git,
    })
}

fn parse_entries(value: Option<&Value>) -> Result<Vec<ExperimentEntry>> {
    let Some(raw) = value else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let Some(array) = raw.as_array() else {
        bail!("entries must be an array of at most {EXPERIMENT_MAX_ENTRIES} experiment entries.");
    };
    if array.len() > EXPERIMENT_MAX_ENTRIES {
        bail!("An experiment board supports at most {EXPERIMENT_MAX_ENTRIES} entries.");
    }
    let mut entries = Vec::with_capacity(array.len());
    let mut seen_ids = HashSet::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let entry = parse_entry(item, index)?;
        if !seen_ids.insert(entry.id.clone()) {
            bail!("Duplicate experiment entry id \"{}\".", entry.id);
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn parse_decisions(
    value: Option<&Value>,
    previous: Option<&[ExperimentDecision]>,
    now: u64,
) -> Result<Vec<ExperimentDecision>> {
    let Some(raw) = value else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let Some(array) = raw.as_array() else {
        bail!("decisions must be an array of at most {EXPERIMENT_MAX_DECISIONS} decisions.");
    };
    if array.len() > EXPERIMENT_MAX_DECISIONS {
        bail!("An experiment board supports at most {EXPERIMENT_MAX_DECISIONS} decisions.");
    }
    let mut prev_timestamps: HashMap<(&str, &str), u64> = HashMap::new();
    if let Some(prev) = previous {
        for decision in prev {
            prev_timestamps
                .entry((decision.choice.as_str(), decision.why.as_str()))
                .or_insert(decision.at);
        }
    }
    let mut decisions = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let label = format!("Decision {}", index + 1);
        let Some(obj) = item.as_object() else {
            bail!("{label} must be an object.");
        };
        let choice = parse_optional_collapsed_string(
            obj,
            &["choice"],
            &format!("{label} choice"),
            EXPERIMENT_MAX_DECISION_TEXT,
        )?
        .ok_or_else(|| anyhow!("{label} requires a non-empty choice."))?;
        let why = parse_optional_collapsed_string(
            obj,
            &["why"],
            &format!("{label} why"),
            EXPERIMENT_MAX_DECISION_TEXT,
        )?
        .unwrap_or_default();
        let at = match obj.get("at") {
            None | Some(Value::Null) => prev_timestamps
                .get(&(choice.as_str(), why.as_str()))
                .copied()
                .unwrap_or(now),
            Some(raw_at) => {
                let ts = raw_at
                    .as_u64()
                    .ok_or_else(|| anyhow!("{label} at must be an integer timestamp."))?;
                if ts == 0 {
                    prev_timestamps
                        .get(&(choice.as_str(), why.as_str()))
                        .copied()
                        .unwrap_or(now)
                } else {
                    ts
                }
            }
        };
        decisions.push(ExperimentDecision { choice, why, at });
    }
    Ok(decisions)
}

/// Session-scoped durable declarative experiment board driver.
pub struct ExperimentBoardDriver {
    board: Option<ExperimentBoard>,
    last_revision: u64,
    is_coordinator: bool,
    session_id: Option<String>,
    cwd: Option<String>,
}

impl ExperimentBoardDriver {
    /// Build an empty driver (`is_coordinator == true` for depth 0).
    #[must_use]
    pub fn new(is_coordinator: bool) -> Self {
        Self {
            board: None,
            last_revision: 0,
            is_coordinator,
            session_id: None,
            cwd: None,
        }
    }

    /// Rehydrate from the active branch of a [`SessionManager`].
    #[must_use]
    pub fn load_persisted(session: &SessionManager, is_coordinator: bool) -> Self {
        let mut driver =
            Self::from_persisted(session.active_experiment_board_state(), is_coordinator);
        let session_id = Some(session.get_session_id().to_string()).filter(|id| !id.is_empty());
        let cwd = Some(session.get_cwd().display().to_string()).filter(|dir| !dir.is_empty());
        driver.set_session_context(session_id, cwd);
        driver
    }

    /// Rehydrate from an already-loaded [`PersistedExperimentBoardState`].
    #[must_use]
    pub fn from_persisted(
        persisted: Option<PersistedExperimentBoardState>,
        is_coordinator: bool,
    ) -> Self {
        match persisted {
            Some(state) => {
                let normalized = normalize_persisted_experiment_board_state(state);
                let last_revision = normalized
                    .revision
                    .max(normalized.board.as_ref().map_or(0, |board| board.revision));
                let session_id = normalized
                    .board
                    .as_ref()
                    .and_then(|board| board.session.clone());
                let cwd = normalized
                    .board
                    .as_ref()
                    .and_then(|board| board.cwd.clone());
                Self {
                    board: normalized.board,
                    last_revision,
                    is_coordinator,
                    session_id,
                    cwd,
                }
            }
            None => Self::new(is_coordinator),
        }
    }

    /// Update coordinator permission (depth 0 vs child session).
    pub fn set_coordinator(&mut self, is_coordinator: bool) {
        self.is_coordinator = is_coordinator;
    }

    /// Update session identity context (`session`, `cwd`) stamped onto written boards.
    pub fn set_session_context(&mut self, session_id: Option<String>, cwd: Option<String>) {
        if let Some(id) = session_id.filter(|value| !value.is_empty()) {
            self.session_id = Some(id);
        }
        if let Some(dir) = cwd.filter(|value| !value.is_empty()) {
            self.cwd = Some(dir);
        }
    }

    /// Whether this session is allowed to mutate the board from kernel requests.
    #[must_use]
    pub fn is_coordinator(&self) -> bool {
        self.is_coordinator
    }

    /// Current active experiment board snapshot, if any.
    #[must_use]
    pub fn current(&self) -> Option<ExperimentBoard> {
        self.board.clone().map(|mut board| {
            board.schema = EXPERIMENT_BOARD_SCHEMA_VERSION;
            board.counts = ExperimentCounts::from_entries(&board.entries);
            board
        })
    }

    /// Latest monotonic revision (increments across both writes and clears).
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.last_revision
    }

    /// Reload state from a persisted snapshot (e.g. after branch navigation).
    pub fn adopt_persisted(&mut self, persisted: Option<PersistedExperimentBoardState>) {
        match persisted {
            Some(state) => {
                let normalized = normalize_persisted_experiment_board_state(state);
                self.last_revision = self
                    .last_revision
                    .max(normalized.revision)
                    .max(normalized.board.as_ref().map_or(0, |board| board.revision));
                self.board = normalized.board;
            }
            None => {
                self.board = None;
            }
        }
    }

    /// Apply one experiment board mutation payload and persist to `session` when provided.
    ///
    /// Supports:
    /// - Full declarative write (`op: "write"`, `{ board: { ... } }`, or bare `{ objective, ... }`)
    /// - Single-entry user/agent patch (`{ entryId / entry_id, status?, note? }`)
    /// - Clear (`op: "clear"`)
    ///
    /// # Errors
    ///
    /// Returns an error on validation failure, missing board/entry for entry
    /// updates, or a session persistence failure.
    pub fn apply(
        &mut self,
        payload: &Value,
        updated_by: ExperimentUpdatedBy,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedExperimentBoardState> {
        if let Some(sess) = session.as_deref() {
            if self.session_id.is_none() {
                let id = sess.get_session_id();
                if !id.is_empty() {
                    self.session_id = Some(id.to_string());
                }
            }
            if self.cwd.is_none() {
                let cwd = sess.get_cwd().display().to_string();
                if !cwd.is_empty() {
                    self.cwd = Some(cwd);
                }
            }
        }
        let Some(root_obj) = payload.as_object() else {
            bail!("Experiment board payload must be an object.");
        };
        if let Some(op) = root_obj.get("op").and_then(Value::as_str) {
            match op {
                "clear" => return self.clear(updated_by, session),
                "write" | "update" => {}
                other => bail!("Unknown experiment board operation \"{other}\"."),
            }
        }

        // Single-entry status/note update (`{ entryId, status?, note? }`).
        let has_board_wrapper = root_obj.get("board").is_some_and(Value::is_object);
        let has_objective = root_obj.contains_key("objective");
        let entry_id_opt = root_obj
            .get("entryId")
            .or_else(|| root_obj.get("entry_id"))
            .and_then(Value::as_str);
        if !has_board_wrapper && !has_objective {
            if let Some(entry_id) = entry_id_opt {
                return self.apply_entry_patch(root_obj, entry_id, updated_by, session);
            }
        }

        // Full declarative board write (either wrapped under `"board"` or top-level).
        let board_obj = if has_board_wrapper {
            root_obj
                .get("board")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow!("board must be an object."))?
        } else {
            root_obj
        };

        let objective = parse_optional_collapsed_string(
            board_obj,
            &["objective"],
            "Experiment board objective",
            EXPERIMENT_MAX_OBJECTIVE,
        )?
        .ok_or_else(|| anyhow!("Experiment board requires a non-empty objective."))?;

        let baseline = match board_obj.get("baseline") {
            None | Some(Value::Null) => None,
            Some(raw) => {
                let slug = raw.as_str().ok_or_else(|| {
                    anyhow!("Experiment board baseline must be a slug string or null.")
                })?;
                if slug.is_empty() {
                    None
                } else {
                    if !is_valid_experiment_slug(slug) {
                        bail!(
                            "Experiment board baseline \"{slug}\" must match /^[a-zA-Z0-9._/-]{{1,{EXPERIMENT_MAX_ID}}}$/."
                        );
                    }
                    Some(slug.to_string())
                }
            }
        };

        let primary_metric = parse_primary_metric(
            board_obj
                .get("primaryMetric")
                .or_else(|| board_obj.get("primary_metric")),
        )?;
        let source = parse_source(board_obj.get("source"))?;
        let source_state = parse_source_state(
            board_obj
                .get("sourceState")
                .or_else(|| board_obj.get("source_state")),
        )?;
        let entries = parse_entries(board_obj.get("entries"))?;
        let now = now_millis();
        let decisions = parse_decisions(
            board_obj.get("decisions"),
            self.board.as_ref().map(|b| b.decisions.as_slice()),
            now,
        )?;
        let session_field = parse_optional_trimmed_string(board_obj, &["session"], "session", 256)?
            .or_else(|| self.session_id.clone());
        let cwd_field = parse_optional_trimmed_string(board_obj, &["cwd"], "cwd", 1024)?
            .or_else(|| self.cwd.clone());

        let counts = ExperimentCounts::from_entries(&entries);
        self.last_revision += 1;
        let revision = self.last_revision;
        let board = ExperimentBoard {
            schema: EXPERIMENT_BOARD_SCHEMA_VERSION,
            session: session_field,
            cwd: cwd_field,
            objective,
            baseline,
            primary_metric,
            source,
            source_state,
            entries,
            decisions,
            revision,
            updated_at: now,
            updated_by,
            counts,
        };
        let persisted = PersistedExperimentBoardState {
            board: Some(board.clone()),
            revision,
            updated_at: now,
            updated_by,
        };
        if let Some(session) = session {
            persist_experiment_board_state(session, &persisted)?;
        }
        self.board = Some(board);
        Ok(persisted)
    }

    fn apply_entry_patch(
        &mut self,
        obj: &Map<String, Value>,
        entry_id: &str,
        updated_by: ExperimentUpdatedBy,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedExperimentBoardState> {
        if !is_valid_experiment_slug(entry_id) {
            bail!(
                "Entry id \"{entry_id}\" must match /^[a-zA-Z0-9._/-]{{1,{EXPERIMENT_MAX_ID}}}$/."
            );
        }
        let mut board = self
            .board
            .clone()
            .ok_or_else(|| anyhow!("There is no experiment board yet; write one first."))?;
        let existing_idx = board.entries.iter().position(|item| item.id == entry_id);
        let is_new = existing_idx.is_none();
        let entry = if let Some(idx) = existing_idx {
            &mut board.entries[idx]
        } else {
            if board.entries.len() >= EXPERIMENT_MAX_ENTRIES {
                bail!("An experiment board supports at most {EXPERIMENT_MAX_ENTRIES} entries.");
            }
            board.entries.push(ExperimentEntry {
                id: entry_id.to_string(),
                label: entry_id.to_string(),
                parent: None,
                status: ExperimentStatus::Running,
                metrics: BTreeMap::new(),
                files: Vec::new(),
                worktree: None,
                note: None,
                from_source: false,
                git: None,
            });
            board.entries.last_mut().expect("just pushed entry")
        };

        let mut mutated = false;
        if let Some(raw_status) = obj.get("status").filter(|v| !v.is_null()) {
            let slug = raw_status.as_str().ok_or_else(|| {
                anyhow!("Entry status must be running, done, kept, pruned, deferred or failed.")
            })?;
            let status = ExperimentStatus::parse(slug).ok_or_else(|| {
                anyhow!(
                    "Entry status \"{slug}\" must be running, done, kept, pruned, deferred or failed."
                )
            })?;
            entry.status = status;
            mutated = true;
        }
        if let Some(raw_note) = obj.get("note") {
            match raw_note {
                Value::Null => {
                    entry.note = None;
                }
                Value::String(text) => {
                    let collapsed = collapse_text(text);
                    if collapsed.chars().count() > EXPERIMENT_MAX_NOTE {
                        bail!("Entry note exceeds {EXPERIMENT_MAX_NOTE} characters.");
                    }
                    entry.note = (!collapsed.is_empty()).then_some(collapsed);
                }
                _ => bail!("Entry note must be a string or null."),
            }
            mutated = true;
        }
        if obj.contains_key("label") {
            let label = parse_optional_collapsed_string(
                obj,
                &["label"],
                "Entry label",
                EXPERIMENT_MAX_LABEL,
            )?
            .unwrap_or_else(|| entry_id.to_string());
            entry.label = label;
            mutated = true;
        }
        if let Some(raw_parent) = obj.get("parent") {
            entry.parent = match raw_parent {
                Value::Null => None,
                Value::String(text) if text.is_empty() => None,
                Value::String(text) => {
                    if !is_valid_experiment_slug(text) {
                        bail!(
                            "Entry parent \"{text}\" must match /^[a-zA-Z0-9._/-]{{1,{EXPERIMENT_MAX_ID}}}$/."
                        );
                    }
                    if text == entry_id {
                        bail!("Entry parent cannot reference itself (\"{entry_id}\").");
                    }
                    Some(text.clone())
                }
                _ => bail!("Entry parent must be a slug string or null."),
            };
            mutated = true;
        }
        if let Some(raw_metrics) = obj.get("metrics").filter(|v| !v.is_null()) {
            let Some(map) = raw_metrics.as_object() else {
                bail!("Entry metrics must be an object.");
            };
            let mut metrics = entry.metrics.clone();
            for (metric_key, metric_val) in map {
                let trimmed_key = metric_key.trim();
                if trimmed_key.is_empty() || trimmed_key.chars().count() > EXPERIMENT_MAX_ID {
                    bail!(
                        "Entry metric key must be a non-empty string up to {EXPERIMENT_MAX_ID} characters."
                    );
                }
                match metric_val {
                    Value::Null => {
                        metrics.remove(trimmed_key);
                    }
                    Value::Number(_) | Value::String(_) | Value::Bool(_) => {
                        metrics.insert(trimmed_key.to_string(), metric_val.clone());
                    }
                    Value::Array(_) | Value::Object(_) => {
                        bail!(
                            "Entry metric \"{trimmed_key}\" must be a number, string, or boolean."
                        );
                    }
                }
            }
            if metrics.len() > EXPERIMENT_MAX_METRICS {
                bail!("Entry supports at most {EXPERIMENT_MAX_METRICS} metrics.");
            }
            entry.metrics = metrics;
            mutated = true;
        }
        if let Some(raw_files) = obj.get("files") {
            let mut files = Vec::new();
            if !raw_files.is_null() {
                let Some(array) = raw_files.as_array() else {
                    bail!("Entry files must be an array of strings.");
                };
                if array.len() > EXPERIMENT_MAX_FILES {
                    bail!("Entry supports at most {EXPERIMENT_MAX_FILES} files.");
                }
                let mut seen = HashSet::new();
                for item in array {
                    let text = item
                        .as_str()
                        .ok_or_else(|| anyhow!("Entry files items must be strings."))?;
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if seen.insert(trimmed.to_string()) {
                        files.push(trimmed.to_string());
                    }
                }
            }
            entry.files = files;
            mutated = true;
        }
        if obj.contains_key("worktree") {
            entry.worktree =
                parse_optional_trimmed_string(obj, &["worktree"], "Entry worktree", 512)?;
            mutated = true;
        }
        if !is_new && !mutated {
            bail!(
                "Specify at least one field (status, note, label, parent, metrics, files, or worktree) to update an experiment entry."
            );
        }

        let now = now_millis();
        self.last_revision += 1;
        let revision = self.last_revision;
        board.schema = EXPERIMENT_BOARD_SCHEMA_VERSION;
        board.revision = revision;
        board.updated_at = now;
        board.updated_by = updated_by;
        board.counts = ExperimentCounts::from_entries(&board.entries);
        let persisted = PersistedExperimentBoardState {
            board: Some(board.clone()),
            revision,
            updated_at: now,
            updated_by,
        };
        if let Some(session) = session {
            persist_experiment_board_state(session, &persisted)?;
        }
        self.board = Some(board);
        Ok(persisted)
    }

    /// Clear the active experiment board and persist a tombstone record to `session` when provided.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting to the session file fails.
    pub fn clear(
        &mut self,
        updated_by: ExperimentUpdatedBy,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedExperimentBoardState> {
        let now = now_millis();
        self.last_revision += 1;
        let revision = self.last_revision;
        let persisted = PersistedExperimentBoardState {
            board: None,
            revision,
            updated_at: now,
            updated_by,
        };
        if let Some(session) = session {
            persist_experiment_board_state(session, &persisted)?;
        }
        self.board = None;
        Ok(persisted)
    }
}

fn persist_experiment_board_state(
    session: &mut SessionManager,
    state: &PersistedExperimentBoardState,
) -> Result<()> {
    let data = serde_json::to_value(state)?;
    session
        .append_custom_entry(EXPERIMENT_BOARD_CUSTOM_TYPE, Some(data))
        .map_err(|error| anyhow!("failed to persist experiment board state: {error}"))?;
    session
        .flush_now()
        .map_err(|error| anyhow!("failed to flush experiment board state: {error}"))?;
    Ok(())
}

/// Outcome of handling one kernel `experiment_board_*` host request.
#[derive(Debug, Clone)]
pub struct ExperimentBoardHostOutcome {
    pub response: Value,
    pub mutation: Option<PersistedExperimentBoardState>,
}

/// Handle a kernel `experiment_board_get` / `experiment_board_write` /
/// `experiment_board_clear` host request.
///
/// Coordinator sessions (depth 0) may read and write; child sessions may read
/// via `experiment_board_get` but are refused on write and clear.
///
/// # Errors
///
/// Returns an error when a child attempts to mutate the board, the request type
/// is unknown, or board validation / persistence fails.
pub fn handle_experiment_board_host_request(
    request_type: &str,
    payload: &Value,
    driver: &mut ExperimentBoardDriver,
    session: &mut SessionManager,
) -> Result<ExperimentBoardHostOutcome> {
    match request_type {
        "experiment_board_get" | "experiment_board.get" => {
            let response = match driver.current() {
                Some(board) => serde_json::to_value(board)?,
                None => Value::Null,
            };
            Ok(ExperimentBoardHostOutcome {
                response,
                mutation: None,
            })
        }
        "experiment_board_write" | "experiment_board.write" => {
            if !driver.is_coordinator() {
                bail!(
                    "Only the coordinator session can modify the experiment board; child agents report results to their parent instead."
                );
            }
            let persisted = driver.apply(payload, ExperimentUpdatedBy::Agent, Some(session))?;
            let response = match &persisted.board {
                Some(board) => serde_json::to_value(board)?,
                None => Value::Null,
            };
            Ok(ExperimentBoardHostOutcome {
                response,
                mutation: Some(persisted),
            })
        }
        "experiment_board_clear" | "experiment_board.clear" => {
            if !driver.is_coordinator() {
                bail!(
                    "Only the coordinator session can modify the experiment board; child agents report results to their parent instead."
                );
            }
            let persisted = driver.clear(ExperimentUpdatedBy::Agent, Some(session))?;
            Ok(ExperimentBoardHostOutcome {
                response: Value::Null,
                mutation: Some(persisted),
            })
        }
        _ => bail!("unknown experiment board request type \"{request_type}\""),
    }
}

/// Build the daemon RPC reply payload for `experiment_board_get` / `experiment_board_update`.
#[must_use]
pub fn experiment_board_rpc_response(board: Option<&ExperimentBoard>, revision: u64) -> Value {
    json!({
        "board": board,
        "revision": revision,
    })
}

/// Build the daemon RPC reply payload for `experiment_board_clear`.
#[must_use]
pub fn experiment_board_clear_rpc_response(revision: u64, cleared: bool) -> Value {
    json!({
        "board": Value::Null,
        "revision": revision,
        "cleared": cleared,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn write_reload_entry_patch_and_clear_persist_in_jsonl() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        session.materialize_session_file(Some(dir.path().to_path_buf()));
        let file = session
            .get_session_file()
            .expect("persistent file")
            .to_path_buf();

        let mut driver = ExperimentBoardDriver::load_persisted(&session, true);
        assert!(driver.current().is_none());

        let out = handle_experiment_board_host_request(
            "experiment_board_write",
            &json!({
                "objective": "Compare prompt harnesses on pass_rate",
                "baseline": "baseline",
                "primary_metric": { "key": "pass_rate", "higher_is_better": true, "unit": "%" },
                "source": {
                    "path": "runs/summary.json",
                    "id_field": "arm",
                    "label_field": "name",
                    "metrics": ["pass_rate", "cost_usd"],
                    "status_field": "status",
                },
                "entries": [
                    {
                        "id": "baseline",
                        "label": "Minimal ReAct",
                        "status": "kept",
                        "metrics": { "pass_rate": 0.667, "cost_usd": 7.64 },
                        "files": ["runs/summary.json"],
                        "note": "Cheapest baseline",
                    },
                    {
                        "id": "arm/retry-v1",
                        "parent": "baseline",
                        "status": "running",
                        "metrics": { "pass_rate": 0.71 },
                    }
                ],
                "decisions": [
                    { "choice": "Keep baseline", "why": "Strong cost/accuracy frontier" }
                ],
            }),
            &mut driver,
            &mut session,
        )
        .unwrap();
        let written = out.mutation.expect("mutation").board.expect("board");
        assert_eq!(written.revision, 1);
        assert_eq!(written.schema, EXPERIMENT_BOARD_SCHEMA_VERSION);
        assert_eq!(written.entries.len(), 2);
        assert_eq!(written.entries[1].label, "arm/retry-v1");
        assert_eq!(written.counts.kept, 1);
        assert_eq!(written.counts.running, 1);
        assert_eq!(written.counts.total, 2);
        assert!(written.session.is_some());
        assert!(written.cwd.is_some());

        // Reload from JSONL on disk into a fresh SessionManager and driver.
        let mut reopened = SessionManager::open(dir.path(), dir.path(), &file);
        let mut reloaded = ExperimentBoardDriver::load_persisted(&reopened, true);
        let snap = reloaded.current().expect("reloaded board");
        assert_eq!(snap.revision, 1);
        assert_eq!(snap.objective, "Compare prompt harnesses on pass_rate");
        assert_eq!(snap.entries[0].id, "baseline");

        // Patch a single entry status + note as user.
        let patched = reloaded
            .apply(
                &json!({
                    "entryId": "arm/retry-v1",
                    "status": "pruned",
                    "note": "Higher cost without gain",
                }),
                ExperimentUpdatedBy::User,
                Some(&mut reopened),
            )
            .unwrap();
        let after_patch = patched.board.expect("board after patch");
        assert_eq!(after_patch.revision, 2);
        assert_eq!(after_patch.updated_by, ExperimentUpdatedBy::User);
        assert_eq!(after_patch.entries[1].status, ExperimentStatus::Pruned);
        assert_eq!(
            after_patch.entries[1].note.as_deref(),
            Some("Higher cost without gain")
        );
        assert_eq!(after_patch.counts.pruned, 1);
        assert_eq!(after_patch.counts.running, 0);

        // Clear board -> persists tombstone with board: None and monotonic revision.
        let cleared = handle_experiment_board_host_request(
            "experiment_board_clear",
            &json!({}),
            &mut reloaded,
            &mut reopened,
        )
        .unwrap();
        assert_eq!(cleared.response, Value::Null);
        let cleared_state = cleared.mutation.expect("clear mutation");
        assert!(cleared_state.board.is_none());
        assert_eq!(cleared_state.revision, 3);

        // Reopen again: cleared board stays None and revision stays 3.
        let reopened_again = SessionManager::open(dir.path(), dir.path(), &file);
        let reloaded_again = ExperimentBoardDriver::load_persisted(&reopened_again, true);
        assert!(reloaded_again.current().is_none());
        assert_eq!(reloaded_again.revision(), 3);
    }

    #[test]
    fn validates_bounds_slugs_duplicates_and_self_parent() {
        let mut driver = ExperimentBoardDriver::new(true);

        // Too many entries (>64).
        let too_many_entries: Vec<Value> = (0..=EXPERIMENT_MAX_ENTRIES)
            .map(|i| json!({ "id": format!("arm-{i}") }))
            .collect();
        let err = driver
            .apply(
                &json!({ "objective": "Test bounds", "entries": too_many_entries }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("64"));

        // Too many decisions (>24).
        let too_many_decisions: Vec<Value> = (0..=EXPERIMENT_MAX_DECISIONS)
            .map(|i| json!({ "choice": format!("c{i}"), "why": "w" }))
            .collect();
        let err = driver
            .apply(
                &json!({ "objective": "Test bounds", "decisions": too_many_decisions }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("24"));

        // Invalid slug id.
        let err = driver
            .apply(
                &json!({ "objective": "Test slug", "entries": [{ "id": "bad slug!" }] }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("must match"));

        // Duplicate entry id.
        let err = driver
            .apply(
                &json!({
                    "objective": "Test dup",
                    "entries": [{ "id": "dup" }, { "id": "dup" }]
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("Duplicate"));

        // Self-parent rejected.
        let err = driver
            .apply(
                &json!({
                    "objective": "Test self parent",
                    "entries": [{ "id": "a", "parent": "a" }]
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("cannot reference itself"));

        // Objective exceeding 280 chars rejected.
        let long_obj = "x".repeat(EXPERIMENT_MAX_OBJECTIVE + 1);
        let err = driver
            .apply(
                &json!({ "objective": long_obj }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("280"));
    }

    #[test]
    fn child_session_can_read_but_cannot_write_or_clear_board() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        let mut driver = ExperimentBoardDriver::new(true);
        handle_experiment_board_host_request(
            "experiment_board_write",
            &json!({ "objective": "Track arms", "entries": [{ "id": "baseline" }] }),
            &mut driver,
            &mut session,
        )
        .unwrap();

        driver.set_coordinator(false);
        let read = handle_experiment_board_host_request(
            "experiment_board_get",
            &json!({}),
            &mut driver,
            &mut session,
        )
        .expect("child read allowed");
        assert_eq!(read.response["objective"], "Track arms");

        let write_err = handle_experiment_board_host_request(
            "experiment_board_write",
            &json!({ "objective": "Child edit" }),
            &mut driver,
            &mut session,
        )
        .expect_err("child write refused");
        assert!(write_err.to_string().contains("coordinator"));

        let clear_err = handle_experiment_board_host_request(
            "experiment_board_clear",
            &json!({}),
            &mut driver,
            &mut session,
        )
        .expect_err("child clear refused");
        assert!(clear_err.to_string().contains("coordinator"));
    }

    #[test]
    fn incremental_entry_update_merges_metrics_updates_fields_and_upserts_new_entries() {
        let mut driver = ExperimentBoardDriver::new(true);
        driver
            .apply(
                &json!({
                    "objective": "Tune model arms",
                    "entries": [
                        {
                            "id": "baseline",
                            "label": "Baseline",
                            "status": "kept",
                            "metrics": { "f1": 0.72, "cost": 1.2 },
                            "files": ["runs/base.json"],
                        }
                    ]
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap();

        // Update existing entry: merge metrics (null removes key), update label/files/worktree/note/status.
        let updated = driver
            .apply(
                &json!({
                    "entry_id": "baseline",
                    "status": "done",
                    "label": "Baseline v2",
                    "metrics": { "f1": 0.75, "latency_ms": 42, "cost": null },
                    "files": ["runs/base-v2.json", "runs/eval.csv"],
                    "worktree": "/tmp/wt-base",
                    "note": "Refreshed eval",
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .board
            .unwrap();
        let base = &updated.entries[0];
        assert_eq!(base.status, ExperimentStatus::Done);
        assert_eq!(base.label, "Baseline v2");
        assert_eq!(base.metrics.get("f1"), Some(&json!(0.75)));
        assert_eq!(base.metrics.get("latency_ms"), Some(&json!(42)));
        assert!(!base.metrics.contains_key("cost"));
        assert_eq!(base.files, vec!["runs/base-v2.json", "runs/eval.csv"]);
        assert_eq!(base.worktree.as_deref(), Some("/tmp/wt-base"));
        assert_eq!(base.note.as_deref(), Some("Refreshed eval"));

        // Upsert new entry with minimal payload (defaults status=running, label=id, from_source=false).
        let upserted = driver
            .apply(
                &json!({ "entry_id": "arm/new-1" }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .board
            .unwrap();
        assert_eq!(upserted.entries.len(), 2);
        let added = &upserted.entries[1];
        assert_eq!(added.id, "arm/new-1");
        assert_eq!(added.label, "arm/new-1");
        assert_eq!(added.status, ExperimentStatus::Running);
        assert!(!added.from_source);

        // Upsert new entry with parent + metrics + status.
        let upserted2 = driver
            .apply(
                &json!({
                    "entry_id": "arm/new-2",
                    "parent": "baseline",
                    "status": "kept",
                    "metrics": { "f1": 0.81 },
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap()
            .board
            .unwrap();
        assert_eq!(upserted2.entries.len(), 3);
        assert_eq!(upserted2.entries[2].parent.as_deref(), Some("baseline"));
        assert_eq!(upserted2.entries[2].status, ExperimentStatus::Kept);
        assert_eq!(upserted2.entries[2].metrics.get("f1"), Some(&json!(0.81)));

        // Validation guards on patch.
        assert!(driver
            .apply(
                &json!({ "entry_id": "baseline" }),
                ExperimentUpdatedBy::Agent,
                None
            )
            .is_err());
        assert!(driver
            .apply(
                &json!({ "entry_id": "baseline", "parent": "baseline" }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .is_err());
        assert!(driver
            .apply(
                &json!({ "entry_id": "bad slug!", "status": "done" }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .is_err());
        assert!(driver
            .apply(
                &json!({ "entry_id": "baseline", "metrics": { "nested": { "a": 1 } } }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .is_err());

        // Enforce EXPERIMENT_MAX_ENTRIES on upsert.
        let full_entries: Vec<Value> = (0..EXPERIMENT_MAX_ENTRIES)
            .map(|i| json!({ "id": format!("arm-{i}") }))
            .collect();
        driver
            .apply(
                &json!({ "objective": "Full board", "entries": full_entries }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap();
        let full_err = driver
            .apply(
                &json!({ "entry_id": "overflow-arm", "status": "running" }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        assert!(full_err.to_string().contains("64"));
    }

    #[test]
    fn primary_metric_missing_key_hint_and_direction_fallback() {
        let mut driver = ExperimentBoardDriver::new(true);

        // Missing key gives actionable hint.
        let err = driver
            .apply(
                &json!({
                    "objective": "Test pm",
                    "primary_metric": { "direction": "lower" }
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("\"key\""), "unexpected msg: {msg}");
        assert!(msg.contains("higher_is_better"), "unexpected msg: {msg}");

        // direction="lower" / "min" / "minimize" -> higher_is_better = false.
        for dir in ["lower", "min", "minimize", "LOWER"] {
            let board = driver
                .apply(
                    &json!({
                        "objective": "Minimize loss",
                        "primary_metric": { "key": "loss", "direction": dir }
                    }),
                    ExperimentUpdatedBy::Agent,
                    None,
                )
                .unwrap()
                .board
                .unwrap();
            assert!(!board.primary_metric.unwrap().higher_is_better);
        }

        // direction="higher" / "max" / "maximize" -> higher_is_better = true.
        for dir in ["higher", "max", "maximize"] {
            let board = driver
                .apply(
                    &json!({
                        "objective": "Maximize f1",
                        "primary_metric": { "key": "f1", "direction": dir }
                    }),
                    ExperimentUpdatedBy::Agent,
                    None,
                )
                .unwrap()
                .board
                .unwrap();
            assert!(board.primary_metric.unwrap().higher_is_better);
        }

        // Unknown direction errors rather than silently inverting.
        assert!(driver
            .apply(
                &json!({
                    "objective": "Bad direction",
                    "primary_metric": { "key": "loss", "direction": "sideways" }
                }),
                ExperimentUpdatedBy::Agent,
                None,
            )
            .is_err());
    }

    #[test]
    fn read_persisted_experiment_board_from_file_respects_tombstones_and_active_branch() {
        let dir = tempdir().unwrap();
        let mut session = SessionManager::in_memory(dir.path());
        session.materialize_session_file(Some(dir.path().to_path_buf()));
        let file = session.get_session_file().unwrap().to_path_buf();
        let mut driver = ExperimentBoardDriver::new(true);

        assert!(read_persisted_experiment_board_from_file(&file).is_none());

        driver
            .apply(
                &json!({ "objective": "Branch A board", "entries": [{ "id": "a" }] }),
                ExperimentUpdatedBy::Agent,
                Some(&mut session),
            )
            .unwrap();
        let read = read_persisted_experiment_board_from_file(&file).expect("active board");
        assert_eq!(read.objective, "Branch A board");

        // Clear writes a tombstone -> reader returns None.
        driver
            .clear(ExperimentUpdatedBy::Agent, Some(&mut session))
            .unwrap();
        assert!(read_persisted_experiment_board_from_file(&file).is_none());
    }
}
