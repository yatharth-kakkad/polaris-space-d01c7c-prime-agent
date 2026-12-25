//! Durable session verification obligations (`rlm.verify`), mirroring [`crate::plan`].
//!
//! Provides append-only, tamper-evident acceptance contracts and bounded clean-room
//! challenge tracking:
//! - Obligations are immutable once declared; silently overwriting a statement or
//!   substituting a probe hash is refused.
//! - Retiring an expectation requires an explicit audited waiver (`waive`).
//! - Mutating a watched file automatically transitions passing obligations to `stale`.
//! - Clean-room blind challenges are bounded per obligation and per session to
//!   prevent runaway agent-to-agent loops.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use pa_types::session::FileEntry;
use pa_types::verification::{
    CheckScope, ObligationStatus, PersistedVerificationState, SessionVerificationState,
    VerificationCounts, VerificationObligation, VERIFICATION_MAX_CHALLENGES_PER_OBLIGATION,
    VERIFICATION_MAX_CHALLENGES_PER_SESSION, VERIFICATION_MAX_ID, VERIFICATION_MAX_OBLIGATIONS,
    VERIFICATION_MAX_OBSERVATION, VERIFICATION_MAX_REASON, VERIFICATION_MAX_STATEMENT,
    VERIFICATION_MAX_WATCH_FILES, VERIFICATION_SCHEMA_VERSION, VERIFICATION_STATE_CUSTOM_TYPE,
};
use pa_types::JsonMap;
use serde_json::{json, Value};

use crate::session::manager::SessionManager;

/// Ambient obligation IDs created passively by the background observer when the agent
/// runs checks or edits files without explicitly calling `rlm.verify.expect(...)`.
pub const AMBIENT_INITIAL_REPRO_ID: &str = "ambient:initial_repro";
pub const AMBIENT_LAST_CHECK_ID: &str = "ambient:last_check";

const MAX_TRACKED_MUTATED_FILES: usize = 32;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn normalize_text(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        trimmed.chars().take(max_chars).collect()
    }
}

fn normalize_path_str(raw: &str) -> String {
    let s = raw
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string();
    if cfg!(target_os = "macos") {
        if let Some(rest) = s
            .strip_prefix("/private/tmp/")
            .map(|r| format!("/tmp/{r}"))
            .or_else(|| {
                s.strip_prefix("/private/var/folders/")
                    .map(|r| format!("/var/folders/{r}"))
            })
        {
            return rest;
        }
    }
    s
}

fn paths_match(watched: &str, mutated: &str) -> bool {
    let w = normalize_path_str(watched);
    let m = normalize_path_str(mutated);
    if w.is_empty() || m.is_empty() {
        return false;
    }
    if w == m {
        return true;
    }
    // Match a repo-relative watched path against an absolute path from file_guard (or vice versa).
    m.ends_with(&format!("/{w}")) || w.ends_with(&format!("/{m}"))
}

fn is_ephemeral_scratch_path(norm: &str, cwd: Option<&Path>) -> bool {
    // A checkout in a temporary directory is still the session's workspace.
    let temporary = norm.starts_with("/tmp/")
        || norm.starts_with("/private/tmp/")
        || norm.starts_with("/var/folders/")
        || norm.starts_with("/private/var/folders/");
    let path = Path::new(norm);
    let in_workspace = |root: &Path| {
        let norm_root = normalize_path_str(&root.to_string_lossy());
        path.starts_with(Path::new(&norm_root)) || path.starts_with(root)
    };
    norm.is_empty()
        || (temporary && !cwd.is_some_and(in_workspace))
        || norm.contains("/__pycache__/")
        || norm.contains("/.git/")
        || norm.contains("/.pytest_cache/")
        || norm.contains("/.mypy_cache/")
        || norm.contains("/.ruff_cache/")
        || norm.contains("/node_modules/")
        || norm.contains("/.prime/agent/")
        || norm.contains("/session-artifacts/")
        || norm.contains("/daemon-workers/")
        || norm.ends_with(".orphans.jsonl")
        || norm.ends_with(".jsonl.lock")
        || path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pyc") || ext.eq_ignore_ascii_case("pyo"))
}

fn short_display_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

// Passive observations don't know the task. Err on the side of not interrupting
// for documentation, data, or other non-code writes. Explicit watches always count.
fn is_code_file(path: &str) -> bool {
    const EXTENSIONS: &[&str] = &[
        "py", "pyi", "pyx", "ipynb", "rs", "c", "cc", "cpp", "cxx", "h", "hpp", "cu", "go", "java",
        "kt", "kts", "scala", "cs", "fs", "swift", "m", "mm", "js", "cjs", "mjs", "jsx", "ts",
        "tsx", "mts", "cts", "vue", "svelte", "html", "css", "scss", "dart", "rb", "php", "pl",
        "lua", "r", "jl", "sh", "bash", "zsh", "fish", "ps1", "bat", "cmd", "sql", "lean", "hs",
        "ml", "ex", "exs", "clj", "zig", "asm", "s", "f90", "sol", "gradle", "cmake",
    ];
    if let Some(ext) = Path::new(path).extension().and_then(|s| s.to_str()) {
        return EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str());
    }
    matches!(
        short_display_name(path),
        "Makefile" | "Dockerfile" | "Rakefile" | "Justfile"
    ) || (cfg!(unix) && crate::platform::perms::is_executable(Path::new(path)))
}

fn looks_mocked(code: &str) -> bool {
    let patterns = [
        "unittest.mock",
        "MagicMock",
        "monkeypatch",
        "patch.object(",
        "mock.patch(",
        "with patch(",
    ];
    patterns.iter().any(|p| code.contains(p))
}

/// True when a REPL cell only calls stateless LLM helpers (`rlm.query` / `rlm.map`)
/// without executing any local assertion, test runner, or shell check. Such prose/LLM
/// replies must never clear `unverified_files` or certify edited code as checked.
fn is_llm_only_query_cell(code: &str) -> bool {
    let uses_llm_query = code.contains("rlm.query(") || code.contains("rlm.map(");
    if !uses_llm_query {
        return false;
    }
    let exec_markers = [
        "assert ",
        "assert(",
        "pytest",
        "unittest",
        "cargo test",
        "npm test",
        "go test",
        "lean ",
        "lake build",
        "./ctest",
        "./brun",
        "bash(",
    ];
    !exec_markers.iter().any(|m| code.contains(m))
}

fn looks_like_check(code: &str, output: &str) -> bool {
    let code_markers = [
        "assert ",
        "assert(",
        "pytest",
        "unittest",
        "cargo test",
        "npm test",
        "go test",
        "lean ",
        "lake build",
        "./ctest",
        "./brun",
        "test_",
    ];
    if code_markers.iter().any(|m| code.contains(m)) {
        return true;
    }
    let out_markers = [
        "AssertionError",
        "Traceback (most recent call last):",
        "test result:",
        " passed",
        " failed",
        "FAILED",
        "Ran ",
    ];
    out_markers.iter().any(|m| output.contains(m))
}

fn output_indicates_failure(output: &str) -> bool {
    let markers = [
        "AssertionError",
        "Traceback (most recent call last):",
        "test result: FAILED",
        ": not found",
        "command not found",
        "SyntaxError:",
        "ImportError:",
        "ModuleNotFoundError:",
        "NameError:",
        "TypeError:",
        "ValueError:",
        "KeyError:",
        "AttributeError:",
        "IndexError:",
        "FAILED (",
        " failed,",
        " failed in ",
    ];
    markers.iter().any(|m| output.contains(m))
}

fn compact_failure_line(output: &str) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    let mut saw_sig = false;
    for line in output.lines() {
        let t = line.trim();
        if t.contains("FAILED")
            || t.contains("AssertionError")
            || t.contains("error[")
            || t.contains("panicked at")
        {
            t.hash(&mut hasher);
            saw_sig = true;
        }
    }
    let tag = if saw_sig {
        format!(" [#{:04x}]", hasher.finish() & 0xffff)
    } else {
        String::new()
    };
    let max_body = VERIFICATION_MAX_OBSERVATION.saturating_sub(tag.len());
    for line in output.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains("Error")
            || trimmed.contains("FAILED")
            || trimmed.contains("failed")
            || trimmed.contains("not found")
        {
            return format!("{}{}", normalize_text(trimmed, max_body), tag);
        }
    }
    output
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map_or_else(
            || "check failed".to_string(),
            |l| format!("{}{}", normalize_text(l, max_body), tag),
        )
}

fn parse_scope(raw: Option<&str>) -> Result<CheckScope> {
    match raw.map(str::trim) {
        None | Some("" | "real") => Ok(CheckScope::Real),
        Some("mock") => Ok(CheckScope::Mock),
        Some("static") => Ok(CheckScope::Static),
        Some(other) => {
            bail!("invalid verification scope \"{other}\"; expected real, mock, or static")
        }
    }
}

fn parse_watch_files(value: Option<&Value>) -> Result<Vec<String>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let Some(arr) = value.as_array() else {
        bail!("watch_files must be a list of file paths");
    };
    if arr.len() > VERIFICATION_MAX_WATCH_FILES {
        bail!("watch_files may contain at most {VERIFICATION_MAX_WATCH_FILES} entries");
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(path) = item.as_str() else {
            bail!("watch_files entries must be strings");
        };
        let norm = normalize_path_str(path);
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm);
        }
    }
    Ok(out)
}

/// Parse a persisted verification state payload from a session custom row.
#[must_use]
pub fn parse_persisted_verification_state(data: &Value) -> Option<PersistedVerificationState> {
    let mut persisted: PersistedVerificationState = serde_json::from_value(data.clone()).ok()?;
    if let Some(state) = persisted.state.as_mut() {
        state.counts = VerificationCounts::from_obligations(&state.obligations);
    }
    Some(persisted)
}

/// Read the latest persisted verification state from a durable session JSONL file
/// (used by child sessions performing read-only `rlm.verify.status()`).
#[must_use]
pub fn read_persisted_verification_from_file(path: &Path) -> Option<SessionVerificationState> {
    let content = std::fs::read_to_string(path).ok()?;
    for line in content.lines().rev() {
        if !line.contains(VERIFICATION_STATE_CUSTOM_TYPE) {
            continue;
        }
        let Ok(FileEntry::Custom { payload, .. }) = serde_json::from_str::<FileEntry>(line) else {
            continue;
        };
        if payload.custom_type != VERIFICATION_STATE_CUSTOM_TYPE {
            continue;
        }
        if let Some(data) = payload.data.as_ref() {
            if let Some(persisted) = parse_persisted_verification_state(data) {
                return persisted.state;
            }
        }
    }
    None
}

/// Code writes in the current user request. A document edit after a green
/// check can stale a passive watch, but is not itself a reason to interrupt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeEdits {
    None,
    Unchecked,
    Checked,
}

/// Stateful controller for one session's durable verification obligations.
pub struct VerificationDriver {
    state: Option<SessionVerificationState>,
    last_revision: u64,
    is_coordinator: bool,
    last_stop_gate_revision: Option<u64>,
    stop_gate_sent_this_request: bool,
    code_edits: CodeEdits,
    /// Session-mutated workspace files observed passively from `file_guard` activity.
    mutated_files: Vec<String>,
    /// Subset of `mutated_files` written since the last passing check.
    unverified_files: Vec<String>,
    /// Explicit obligations touched during the current user request.
    touched_obligations: std::collections::HashSet<String>,
    /// Optional host-supplied probe returning `true` when external user input
    /// (e.g. daemon steering/follow-up queue) is waiting and must veto a hidden
    /// verification continuation turn.
    pending_input_veto: Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl std::fmt::Debug for VerificationDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerificationDriver")
            .field("last_revision", &self.last_revision)
            .field("is_coordinator", &self.is_coordinator)
            .field("code_edits", &self.code_edits)
            .finish_non_exhaustive()
    }
}

impl Clone for VerificationDriver {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            last_revision: self.last_revision,
            is_coordinator: self.is_coordinator,
            last_stop_gate_revision: self.last_stop_gate_revision,
            stop_gate_sent_this_request: self.stop_gate_sent_this_request,
            code_edits: self.code_edits,
            mutated_files: self.mutated_files.clone(),
            unverified_files: self.unverified_files.clone(),
            touched_obligations: self.touched_obligations.clone(),
            pending_input_veto: self.pending_input_veto.clone(),
        }
    }
}

impl VerificationDriver {
    /// Create an empty verification driver.
    #[must_use]
    pub fn new(is_coordinator: bool) -> Self {
        Self {
            state: None,
            last_revision: 0,
            is_coordinator,
            last_stop_gate_revision: None,
            stop_gate_sent_this_request: false,
            code_edits: CodeEdits::None,
            mutated_files: Vec::new(),
            unverified_files: Vec::new(),
            touched_obligations: std::collections::HashSet::new(),
            pending_input_veto: None,
        }
    }

    /// Install a host-level pending-input veto (e.g. daemon steering/follow-up
    /// queue) so a queued user message is never bypassed by a hidden reminder.
    pub fn set_pending_input_veto(&mut self, veto: std::sync::Arc<dyn Fn() -> bool + Send + Sync>) {
        self.pending_input_veto = Some(veto);
    }

    #[must_use]
    pub(crate) fn has_pending_input_veto(&self) -> bool {
        self.pending_input_veto.as_ref().is_some_and(|f| f())
    }

    /// Rehydrate from the active branch of a [`SessionManager`].
    #[must_use]
    pub fn load_persisted(session: &SessionManager, is_coordinator: bool) -> Self {
        Self::from_persisted(session.active_verification_state(), is_coordinator)
    }

    /// Rehydrate from an already-loaded [`PersistedVerificationState`].
    #[must_use]
    pub fn from_persisted(
        persisted: Option<PersistedVerificationState>,
        is_coordinator: bool,
    ) -> Self {
        match persisted {
            Some(mut item) => {
                if let Some(state) = item.state.as_mut() {
                    state.counts = VerificationCounts::from_obligations(&state.obligations);
                }
                let last_revision = item
                    .revision
                    .max(item.state.as_ref().map_or(0, |s| s.revision));
                Self {
                    state: item.state,
                    last_revision,
                    ..Self::new(is_coordinator)
                }
            }
            None => Self::new(is_coordinator),
        }
    }

    /// Adopt a newly loaded state (e.g. after daemon reload or branch switch).
    pub fn adopt_persisted(&mut self, persisted: Option<PersistedVerificationState>) {
        let adopted = Self::from_persisted(persisted, self.is_coordinator);
        self.state = adopted.state;
        self.last_revision = self.last_revision.max(adopted.last_revision);
    }

    /// Update coordinator permission (depth 0 vs child).
    pub fn set_coordinator(&mut self, is_coordinator: bool) {
        self.is_coordinator = is_coordinator;
    }

    #[must_use]
    pub fn is_coordinator(&self) -> bool {
        self.is_coordinator
    }

    #[must_use]
    pub fn current(&self) -> Option<SessionVerificationState> {
        self.state.clone()
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.last_revision
    }

    /// Only an actual user message starts a fresh request, not a tool result,
    /// automatic continuation or a verification reminder itself.
    pub(crate) fn begin_request(&mut self) {
        self.code_edits = CodeEdits::None;
        self.stop_gate_sent_this_request = false;
        self.touched_obligations.clear();
    }

    /// Offer at most one follow-up per ledger revision AND per user request.
    /// A re-run can fail differently every time; it must never buy another turn.
    pub(crate) fn take_stop_gate(&mut self) -> Option<pa_agent::types::AgentMessage> {
        let state = self.state.as_ref()?;
        if !self.is_coordinator
            || self.stop_gate_sent_this_request
            || self.last_stop_gate_revision == Some(state.revision)
        {
            return None;
        }
        let mut checks = Vec::new();
        let mut files = Vec::new();
        for item in &state.obligations {
            if !matches!(
                item.status,
                ObligationStatus::Stale | ObligationStatus::Failed
            ) {
                continue;
            }
            if matches!(
                item.id.as_str(),
                AMBIENT_INITIAL_REPRO_ID | AMBIENT_LAST_CHECK_ID
            ) && (self.code_edits == CodeEdits::None
                || (item.status == ObligationStatus::Stale
                    && self.code_edits == CodeEdits::Checked))
            {
                continue;
            }
            if !matches!(
                item.id.as_str(),
                AMBIENT_INITIAL_REPRO_ID | AMBIENT_LAST_CHECK_ID
            ) && self.code_edits == CodeEdits::None
                && !self.touched_obligations.contains(&item.id)
            {
                continue;
            }
            checks.push(format!("{} {:?}", item.status.as_str(), item.id));
            for path in &item.watch_files {
                let name = if Path::new(path).is_absolute() {
                    short_display_name(path)
                } else {
                    path
                };
                if files.len() < 4 && !files.contains(&name) {
                    files.push(name);
                }
            }
        }
        if checks.is_empty() {
            return None;
        }
        let watches = if files.is_empty() {
            String::new()
        } else {
            format!("; watched {files:?}")
        };
        let text = format!(
            "Verification: {}{watches}.\nRe-run on the final revision, waive with `await rlm.verify.waive(id, reason)`, or explicitly report the unresolved blocker to the user.",
            checks.join("; ")
        );
        self.last_stop_gate_revision = Some(state.revision);
        self.stop_gate_sent_this_request = true;
        let row = pa_types::session::CustomMessage {
            custom_type: "verification_stop_gate".to_string(),
            content: pa_types::ai::UserContent::Text(text),
            display: false,
            details: Some(json!({"revision": state.revision})),
            timestamp: now_ms(),
            rest: JsonMap::new(),
        };
        Some(pa_agent::types::AgentMessage::Custom(
            pa_agent::types::CustomAgentMessage {
                role: "custom".to_string(),
                payload: serde_json::to_value(row).expect("verification notice serializes"),
            },
        ))
    }

    /// Fast O(1) check used to keep hot paths zero-overhead when no obligations exist.
    #[must_use]
    pub fn has_obligations(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|s| !s.obligations.is_empty())
    }

    /// Fast O(1) check indicating whether any explicit/ambient obligation or unverified
    /// file edit currently needs attention.
    #[must_use]
    pub fn has_attention_items(&self) -> bool {
        self.has_obligations() || !self.unverified_files.is_empty()
    }

    fn ensure_state_mut(&mut self, ts: u64) -> &mut SessionVerificationState {
        let next_rev = self.last_revision + 1;
        self.state.get_or_insert_with(|| SessionVerificationState {
            schema: VERIFICATION_SCHEMA_VERSION,
            obligations: Vec::new(),
            revision: next_rev,
            updated_at: ts,
            challenge_runs: 0,
            counts: VerificationCounts::default(),
            rest: JsonMap::new(),
        })
    }

    fn finalize_mutation(
        &mut self,
        ts: u64,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        self.last_revision += 1;
        let revision = self.last_revision;
        if let Some(state) = self.state.as_mut() {
            state.revision = revision;
            state.updated_at = ts;
            state.counts = VerificationCounts::from_obligations(&state.obligations);
        }
        let persisted = PersistedVerificationState {
            state: self.state.clone(),
            revision,
            updated_at: ts,
            rest: JsonMap::new(),
        };
        if let Some(session) = session {
            let data = serde_json::to_value(&persisted)?;
            session.append_custom_entry(VERIFICATION_STATE_CUSTOM_TYPE, Some(data))?;
        }
        Ok(persisted)
    }

    /// Declare an immutable verification obligation. Refuses silent overwrites of an
    /// existing active obligation with a different statement or probe hash.
    ///
    /// # Errors
    ///
    /// Returns an error if validation fails, an active obligation with the same id has a
    /// different statement or probe hash, the ledger is full, or persistence fails.
    pub fn declare(
        &mut self,
        payload: &Value,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let raw_id = payload
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if raw_id.is_empty() {
            bail!("obligation id must be a non-empty string");
        }
        let id = normalize_text(raw_id, VERIFICATION_MAX_ID);
        let raw_stmt = payload
            .get("statement")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if raw_stmt.is_empty() {
            bail!("obligation statement must be a non-empty string");
        }
        let statement = normalize_text(raw_stmt, VERIFICATION_MAX_STATEMENT);
        let scope = parse_scope(payload.get("scope").and_then(Value::as_str))?;
        let probe_hash = payload
            .get("probeHash")
            .or_else(|| payload.get("probe_hash"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_text(s, 64));
        let watch_files = parse_watch_files(
            payload
                .get("watchFiles")
                .or_else(|| payload.get("watch_files")),
        )?;
        let ts = now_ms();
        let state = self.ensure_state_mut(ts);

        if let Some(existing) = state.obligations.iter_mut().find(|o| o.id == id) {
            if existing.status != ObligationStatus::Waived {
                if existing.statement != statement {
                    bail!(
                        "Obligation \"{id}\" is immutable and already declared with a different statement; use waive(\"{id}\", reason) or declare a new id."
                    );
                }
                if let (Some(prev), Some(next)) = (&existing.probe_hash, &probe_hash) {
                    if prev != next {
                        bail!(
                            "Obligation \"{id}\" already locked a different probe hash; cannot silently substitute its check. Use waive(\"{id}\", reason) or declare a new id."
                        );
                    }
                }
                if existing.probe_hash.is_none() && probe_hash.is_some() {
                    existing.probe_hash = probe_hash;
                }
                for path in watch_files {
                    if !existing.watch_files.contains(&path)
                        && existing.watch_files.len() < VERIFICATION_MAX_WATCH_FILES
                    {
                        existing.watch_files.push(path);
                    }
                }
                existing.updated_at = ts;
                self.touched_obligations.insert(id);
                return self.finalize_mutation(ts, session);
            }
            bail!(
                "Obligation \"{id}\" was already waived; declare a distinct id for a revised contract."
            );
        }

        if state.obligations.len() >= VERIFICATION_MAX_OBLIGATIONS {
            bail!(
                "Session verification ledger is full (max {VERIFICATION_MAX_OBLIGATIONS} obligations)."
            );
        }

        state.obligations.push(VerificationObligation {
            id: id.clone(),
            statement,
            status: ObligationStatus::Pending,
            scope,
            probe_hash,
            watch_files,
            artifact_digest: None,
            last_result: None,
            waiver_reason: None,
            challenge_count: 0,
            created_at: ts,
            updated_at: ts,
            rest: JsonMap::new(),
        });
        self.touched_obligations.insert(id);
        self.finalize_mutation(ts, session)
    }

    /// Record an execution receipt for a declared obligation.
    /// Refuses silent probe-hash substitution and forces `Failed` when `had_traceback` is true.
    ///
    /// # Errors
    ///
    /// Returns an error if the obligation is missing or waived, the probe hash conflicts
    /// with the locked check, fields are invalid, or persistence fails.
    pub fn record(
        &mut self,
        payload: &Value,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let id = payload
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if id.is_empty() {
            bail!("obligation id must be a non-empty string");
        }
        let Some(passed) = payload.get("passed").and_then(Value::as_bool) else {
            bail!("record requires boolean field `passed`");
        };
        let had_traceback = payload
            .get("hadTraceback")
            .or_else(|| payload.get("had_traceback"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let scope_override = payload.get("scope").and_then(Value::as_str);
        let parsed_scope = match scope_override {
            Some(raw) => Some(parse_scope(Some(raw))?),
            None => None,
        };
        let probe_hash = payload
            .get("probeHash")
            .or_else(|| payload.get("probe_hash"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_text(s, 64));
        let artifact_digest = payload
            .get("artifactDigest")
            .or_else(|| payload.get("artifact_digest"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| normalize_text(s, 64));
        let observation = payload
            .get("observation")
            .and_then(Value::as_str)
            .map(|s| normalize_text(s, VERIFICATION_MAX_OBSERVATION))
            .filter(|s| !s.is_empty());

        let ts = now_ms();
        let Some(state) = self.state.as_mut() else {
            bail!("No verification obligations declared; call rlm.verify.expect(...) first.");
        };
        let Some(item) = state.obligations.iter_mut().find(|o| o.id == id) else {
            bail!("Unknown verification obligation \"{id}\"; declare it with rlm.verify.expect(...) first.");
        };
        if item.status == ObligationStatus::Waived {
            bail!("Obligation \"{id}\" has been waived and cannot be recorded as passed/failed.");
        }
        if let (Some(locked), Some(given)) = (&item.probe_hash, &probe_hash) {
            if locked != given {
                bail!(
                    "Probe hash mismatch for obligation \"{id}\": locked check cannot be silently substituted. Waive \"{id}\" with a reason or declare a new obligation."
                );
            }
        } else if item.probe_hash.is_none() && probe_hash.is_some() {
            item.probe_hash = probe_hash;
        }

        if let Some(scope) = parsed_scope {
            item.scope = scope;
        }
        let effective_passed = passed && !had_traceback;
        item.status = if effective_passed {
            ObligationStatus::Passed
        } else {
            ObligationStatus::Failed
        };
        let watched_for_clear = if effective_passed {
            Some(item.watch_files.clone())
        } else {
            None
        };
        item.artifact_digest = artifact_digest;
        let touched_id = item.id.clone();
        item.last_result = if had_traceback && passed {
            Some(match observation {
                Some(obs) => normalize_text(
                    &format!("forced failed (traceback observed): {obs}"),
                    VERIFICATION_MAX_OBSERVATION,
                ),
                None => "forced failed (traceback observed)".to_string(),
            })
        } else {
            observation
        };
        item.updated_at = ts;
        self.touched_obligations.insert(touched_id);
        if let Some(watched) = watched_for_clear {
            if watched.is_empty() {
                self.unverified_files.clear();
            } else {
                self.unverified_files
                    .retain(|u| !watched.iter().any(|w| paths_match(w, u)));
            }
        }
        self.finalize_mutation(ts, session)
    }

    /// Explicitly waive an obligation with a mandatory audited reason.
    ///
    /// # Errors
    ///
    /// Returns an error if the obligation is missing, the reason is shorter than 8
    /// characters, or persistence fails.
    pub fn waive(
        &mut self,
        payload: &Value,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let id = payload
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if id.is_empty() {
            bail!("obligation id must be a non-empty string");
        }
        let reason = normalize_text(
            payload.get("reason").and_then(Value::as_str).unwrap_or(""),
            VERIFICATION_MAX_REASON,
        );
        if reason.chars().count() < 8 {
            bail!("waive requires an explicit reason of at least 8 characters");
        }
        let ts = now_ms();
        let Some(state) = self.state.as_mut() else {
            bail!("No verification obligations declared.");
        };
        let Some(item) = state.obligations.iter_mut().find(|o| o.id == id) else {
            bail!("Unknown verification obligation \"{id}\".");
        };
        item.status = ObligationStatus::Waived;
        item.waiver_reason = Some(reason);
        item.updated_at = ts;
        self.finalize_mutation(ts, session)
    }

    /// Mark any `Passed` obligations watching any of `mutated_paths` as `Stale`.
    /// Returns `Ok(None)` immediately (zero disk/event churn) when nothing changed.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting the invalidated state fails.
    pub fn invalidate_paths(
        &mut self,
        mutated_paths: &[String],
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        if mutated_paths.is_empty() {
            return Ok(None);
        }
        let Some(state) = self.state.as_mut() else {
            return Ok(None);
        };
        let ts = now_ms();
        let mut changed = false;
        let mut invalidated_ids = Vec::new();
        for item in &mut state.obligations {
            if item.status != ObligationStatus::Passed || item.watch_files.is_empty() {
                continue;
            }
            let touched = item
                .watch_files
                .iter()
                .any(|w| mutated_paths.iter().any(|m| paths_match(w, m)));
            if touched {
                item.status = ObligationStatus::Stale;
                item.updated_at = ts;
                invalidated_ids.push(item.id.clone());
                changed = true;
            }
        }
        if !changed {
            return Ok(None);
        }
        self.touched_obligations.extend(invalidated_ids);
        Ok(Some(self.finalize_mutation(ts, session)?))
    }

    /// Admit a bounded clean-room blind challenge run, refusing loops past budget
    /// unless `override_limit` is explicitly set.
    ///
    /// # Errors
    ///
    /// Returns an error if the target obligation is unknown, the session or per-obligation
    /// challenge cap has been reached without `overrideLimit`, or persistence fails.
    pub fn challenge_begin(
        &mut self,
        payload: &Value,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let obligation_id = payload
            .get("obligationId")
            .or_else(|| payload.get("obligation_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let override_limit = payload
            .get("overrideLimit")
            .or_else(|| payload.get("override_limit"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ts = now_ms();
        let state = self.ensure_state_mut(ts);

        if !override_limit && state.challenge_runs >= VERIFICATION_MAX_CHALLENGES_PER_SESSION {
            bail!(
                "Clean-room challenge budget reached ({VERIFICATION_MAX_CHALLENGES_PER_SESSION} per session). Adjudicate locally or report remaining ambiguity instead of looping."
            );
        }
        if let Some(target_id) = &obligation_id {
            let Some(item) = state.obligations.iter_mut().find(|o| o.id == *target_id) else {
                bail!("Unknown verification obligation \"{target_id}\".");
            };
            if !override_limit && item.challenge_count >= VERIFICATION_MAX_CHALLENGES_PER_OBLIGATION
            {
                bail!(
                    "Clean-room challenge budget reached for obligation \"{target_id}\" ({VERIFICATION_MAX_CHALLENGES_PER_OBLIGATION} max). Adjudicate locally instead of looping."
                );
            }
            item.challenge_count += 1;
            item.updated_at = ts;
        }
        state.challenge_runs += 1;
        self.finalize_mutation(ts, session)
    }

    /// Clear all verification obligations for a fresh unrelated task.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting the cleared tombstone fails.
    pub fn clear(
        &mut self,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let ts = now_ms();
        self.state = None;
        self.code_edits = CodeEdits::None;
        self.mutated_files.clear();
        self.unverified_files.clear();
        self.finalize_mutation(ts, session)
    }

    /// Passively observe workspace file writes from `file_guard` activity:
    /// records mutated/unverified files and transitions any watching `Passed`
    /// obligations (explicit or ambient) to `Stale`.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting an invalidated state fails.
    pub fn observe_file_writes(
        &mut self,
        paths: &[String],
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        if !self.is_coordinator || paths.is_empty() {
            return Ok(None);
        }
        let mut workspace_writes = Vec::new();
        let cwd = session.as_deref().map(SessionManager::get_cwd);
        for raw in paths {
            let norm = normalize_path_str(raw);
            if is_ephemeral_scratch_path(&norm, cwd) {
                continue;
            }
            if is_code_file(&norm) {
                self.code_edits = CodeEdits::Unchecked;
            }
            if !self.mutated_files.iter().any(|p| paths_match(p, &norm))
                && self.mutated_files.len() < MAX_TRACKED_MUTATED_FILES
            {
                self.mutated_files.push(norm.clone());
            }
            if !self.unverified_files.iter().any(|p| paths_match(p, &norm))
                && self.unverified_files.len() < MAX_TRACKED_MUTATED_FILES
            {
                self.unverified_files.push(norm.clone());
            }
            workspace_writes.push(norm);
        }
        if workspace_writes.is_empty() {
            return Ok(None);
        }
        self.invalidate_paths(&workspace_writes, session)
    }

    /// Passively observe one `python_repl` cell completion in the background.
    ///
    /// Zero-overhead no-op on read-only non-check cells and on cells that already
    /// called `rlm.verify.*` explicitly. When the agent runs tests/assertions or
    /// hits tracebacks without explicitly registering obligations, keeps an ambient
    /// verification ledger synced automatically.
    ///
    /// # Errors
    ///
    /// Returns an error if persisting an ambient state update fails.
    pub fn observe_repl_execution(
        &mut self,
        code: &str,
        output: &str,
        is_error: bool,
        had_kernel_error: bool,
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        if !self.is_coordinator || code.contains("rlm.verify.") {
            return Ok(None);
        }
        let failed = is_error || had_kernel_error || output_indicates_failure(output);
        let is_check = looks_like_check(code, output);
        if !failed && is_llm_only_query_cell(code) {
            return Ok(None);
        }
        if !failed && (!is_check || self.mutated_files.is_empty()) {
            return Ok(None);
        }
        if failed && !is_check && self.mutated_files.is_empty() {
            return Ok(None);
        }

        let ts = now_ms();
        let mocked = looks_mocked(code);
        let scope = if mocked {
            CheckScope::Mock
        } else {
            CheckScope::Real
        };
        let watch_snapshot: Vec<String> = self
            .mutated_files
            .iter()
            .take(VERIFICATION_MAX_WATCH_FILES)
            .cloned()
            .collect();

        let (id, statement, status, observation) = if failed {
            let (id, statement) = if self.mutated_files.is_empty() {
                (
                    AMBIENT_INITIAL_REPRO_ID,
                    "Passively observed initial reproduction / check failure",
                )
            } else {
                (
                    AMBIENT_LAST_CHECK_ID,
                    "Passively observed post-edit check failure",
                )
            };
            (
                id,
                statement,
                ObligationStatus::Failed,
                compact_failure_line(output),
            )
        } else {
            self.unverified_files.clear();
            if scope == CheckScope::Real && self.code_edits == CodeEdits::Unchecked {
                self.code_edits = CodeEdits::Checked;
            }
            (
                AMBIENT_LAST_CHECK_ID,
                "Passively observed post-edit check",
                ObligationStatus::Passed,
                "ambient check passed".to_string(),
            )
        };

        // Unlike explicit receipts, a passive observation only earns a revision
        // if something other than the time of observation has changed.
        let state = self.ensure_state_mut(ts);
        let mut changed = false;
        if let Some(item) = state.obligations.iter_mut().find(|o| o.id == id) {
            let new_watches = !watch_snapshot.is_empty()
                && (item.watch_files.len() != watch_snapshot.len()
                    || watch_snapshot.iter().any(|p| !item.watch_files.contains(p)));
            if item.status != ObligationStatus::Waived
                && (item.status != status
                    || item.scope != scope
                    || item.last_result.as_deref() != Some(observation.as_str())
                    || new_watches)
            {
                item.status = status;
                item.scope = scope;
                item.last_result = Some(observation);
                if new_watches {
                    item.watch_files.clone_from(&watch_snapshot);
                }
                item.updated_at = ts;
                changed = true;
            }
        } else if state.obligations.len() < VERIFICATION_MAX_OBLIGATIONS {
            state.obligations.push(VerificationObligation {
                id: id.to_string(),
                statement: statement.to_string(),
                status,
                scope,
                probe_hash: None,
                watch_files: watch_snapshot.clone(),
                artifact_digest: None,
                last_result: Some(observation),
                waiver_reason: None,
                challenge_count: 0,
                created_at: ts,
                updated_at: ts,
                rest: JsonMap::new(),
            });
            changed = true;
        }
        // A real pass can still resolve the initial repro even if last_check
        // itself was unchanged, waived, or could not be added to a full ledger.
        if !failed && scope == CheckScope::Real {
            if let Some(repro) = state
                .obligations
                .iter_mut()
                .find(|o| o.id == AMBIENT_INITIAL_REPRO_ID && o.status.is_open())
            {
                repro.status = ObligationStatus::Passed;
                repro.scope = CheckScope::Real;
                repro.watch_files = watch_snapshot;
                repro.last_result = Some("post-edit real check passed".to_string());
                repro.updated_at = ts;
                changed = true;
            }
        }
        if !changed {
            return Ok(None);
        }
        Ok(Some(self.finalize_mutation(ts, session)?))
    }

    /// Compact warning summary when open or mock-only obligations remain; `None` when
    /// no obligations exist or every obligation is passed (non-mock) or waived.
    #[must_use]
    pub fn open_obligation_summary(&self) -> Option<String> {
        let mut base = open_obligation_summary_for(self.state.as_ref());
        if !self.unverified_files.is_empty() {
            let names: Vec<&str> = self
                .unverified_files
                .iter()
                .take(4)
                .map(|p| short_display_name(p))
                .collect();
            let suffix = format!(
                "Edited files not re-verified since last change: [{}].",
                names.join(", ")
            );
            base = Some(match base {
                Some(existing) => format!("{existing} {suffix}"),
                None => suffix,
            });
        }
        base
    }
}

/// Format a concise summary of open or mock-only obligations, or `None` when none remain.
#[must_use]
pub fn open_obligation_summary_for(state: Option<&SessionVerificationState>) -> Option<String> {
    let state = state?;
    if state.obligations.is_empty() {
        return None;
    }
    let failed: Vec<&str> = state
        .obligations
        .iter()
        .filter(|o| o.status == ObligationStatus::Failed)
        .map(|o| o.id.as_str())
        .collect();
    let stale_ids: Vec<&str> = state
        .obligations
        .iter()
        .filter(|o| o.status == ObligationStatus::Stale)
        .map(|o| o.id.as_str())
        .collect();
    let pending: Vec<&str> = state
        .obligations
        .iter()
        .filter(|o| o.status == ObligationStatus::Pending)
        .map(|o| o.id.as_str())
        .collect();
    let mock_only: Vec<&str> = state
        .obligations
        .iter()
        .filter(|o| o.status == ObligationStatus::Passed && o.scope == CheckScope::Mock)
        .map(|o| o.id.as_str())
        .collect();

    let mut parts = Vec::new();
    if !failed.is_empty() {
        parts.push(format!("{} failed [{}]", failed.len(), failed.join(", ")));
    }
    if !stale_ids.is_empty() {
        parts.push(format!(
            "{} stale [{}]",
            stale_ids.len(),
            stale_ids.join(", ")
        ));
    }
    if !pending.is_empty() {
        parts.push(format!(
            "{} pending [{}]",
            pending.len(),
            pending.join(", ")
        ));
    }
    if !mock_only.is_empty() {
        parts.push(format!(
            "{} mock-only [{}]",
            mock_only.len(),
            mock_only.join(", ")
        ));
    }
    if parts.is_empty() {
        return None;
    }
    Some(format!(
        "Verification obligations needing attention: {}.",
        parts.join("; ")
    ))
}

/// Outcome of handling one kernel `verify_*` host request.
#[derive(Debug, Clone)]
pub struct VerificationHostOutcome {
    pub response: Value,
    pub mutation: Option<PersistedVerificationState>,
    pub telemetry: Option<pa_telemetry::VerificationUpdated>,
}

fn telemetry_snapshot(
    action: pa_telemetry::VerificationAction,
    status: Option<&'static str>,
    scope: Option<&'static str>,
    state: Option<&SessionVerificationState>,
) -> pa_telemetry::VerificationUpdated {
    let (total, open, stale_count, challenges) = match state {
        Some(s) => (
            s.counts.total as u64,
            s.counts.open_count() as u64,
            s.counts.stale as u64,
            u64::from(s.challenge_runs),
        ),
        None => (0, 0, 0, 0),
    };
    pa_telemetry::VerificationUpdated {
        action,
        status,
        scope,
        total_obligations: total,
        open_obligations: open,
        stale_obligations: stale_count,
        challenge_runs: challenges,
    }
}

fn state_response(state: Option<&SessionVerificationState>) -> Result<Value> {
    let mut response = match state {
        Some(state) => serde_json::to_value(state)?,
        None => json!({
            "schema": VERIFICATION_SCHEMA_VERSION,
            "obligations": [],
            "revision": 0,
            "updatedAt": 0,
            "challengeRuns": 0,
            "counts": VerificationCounts::default(),
        }),
    };
    if let (Some(obj), Some(warn)) = (response.as_object_mut(), open_obligation_summary_for(state))
    {
        obj.insert("warning".to_string(), Value::String(warn));
    }
    Ok(response)
}

/// Handle a kernel `verify_*` host request.
///
/// Coordinator sessions (depth 0) may read and mutate; child sessions may read
/// via `verify_get` and are refused on mutations.
///
/// # Errors
///
/// Returns an error when a child attempts to mutate verification state, the request
/// type is unknown, or validation / persistence fails.
pub fn handle_verification_host_request(
    request_type: &str,
    payload: &Value,
    driver: &mut VerificationDriver,
    session: &mut SessionManager,
) -> Result<VerificationHostOutcome> {
    match request_type {
        "verify_get" | "verify.get" => {
            let current = driver.current();
            Ok(VerificationHostOutcome {
                response: state_response(current.as_ref())?,
                mutation: None,
                telemetry: None,
            })
        }
        "verify_declare" | "verify.declare" => {
            if !driver.is_coordinator() {
                bail!("Only the coordinator session can mutate verification obligations.");
            }
            let persisted = driver.declare(payload, Some(session))?;
            let scope = payload
                .get("scope")
                .and_then(Value::as_str)
                .and_then(|s| parse_scope(Some(s)).ok())
                .unwrap_or_default();
            let tel = telemetry_snapshot(
                pa_telemetry::VerificationAction::Declare,
                Some(ObligationStatus::Pending.as_str()),
                Some(scope.as_str()),
                persisted.state.as_ref(),
            );
            Ok(VerificationHostOutcome {
                response: state_response(persisted.state.as_ref())?,
                mutation: Some(persisted),
                telemetry: Some(tel),
            })
        }
        "verify_record" | "verify.record" => {
            if !driver.is_coordinator() {
                bail!("Only the coordinator session can mutate verification obligations.");
            }
            let persisted = driver.record(payload, Some(session))?;
            let id = payload.get("id").and_then(Value::as_str).unwrap_or("");
            let recorded = persisted
                .state
                .as_ref()
                .and_then(|s| s.obligations.iter().find(|o| o.id == id));
            let tel = telemetry_snapshot(
                pa_telemetry::VerificationAction::Record,
                recorded.map(|o| o.status.as_str()),
                recorded.map(|o| o.scope.as_str()),
                persisted.state.as_ref(),
            );
            Ok(VerificationHostOutcome {
                response: state_response(persisted.state.as_ref())?,
                mutation: Some(persisted),
                telemetry: Some(tel),
            })
        }
        "verify_invalidate" | "verify.invalidate" => {
            if !driver.is_coordinator() {
                bail!("Only the coordinator session can mutate verification obligations.");
            }
            let paths = parse_watch_files(payload.get("paths"))?;
            let mutation = driver.invalidate_paths(&paths, Some(session))?;
            let tel = mutation.as_ref().map(|p| {
                telemetry_snapshot(
                    pa_telemetry::VerificationAction::Invalidate,
                    Some(ObligationStatus::Stale.as_str()),
                    None,
                    p.state.as_ref(),
                )
            });
            let current = driver.current();
            Ok(VerificationHostOutcome {
                response: state_response(current.as_ref())?,
                mutation,
                telemetry: tel,
            })
        }
        "verify_waive" | "verify.waive" => {
            if !driver.is_coordinator() {
                bail!("Only the coordinator session can mutate verification obligations.");
            }
            let persisted = driver.waive(payload, Some(session))?;
            let tel = telemetry_snapshot(
                pa_telemetry::VerificationAction::Waive,
                Some(ObligationStatus::Waived.as_str()),
                None,
                persisted.state.as_ref(),
            );
            Ok(VerificationHostOutcome {
                response: state_response(persisted.state.as_ref())?,
                mutation: Some(persisted),
                telemetry: Some(tel),
            })
        }
        "verify_challenge_begin" | "verify.challenge_begin" => {
            if !driver.is_coordinator() {
                bail!(
                    "Only the coordinator session can launch clean-room verification challenges."
                );
            }
            let persisted = driver.challenge_begin(payload, Some(session))?;
            let tel = telemetry_snapshot(
                pa_telemetry::VerificationAction::Challenge,
                None,
                None,
                persisted.state.as_ref(),
            );
            Ok(VerificationHostOutcome {
                response: state_response(persisted.state.as_ref())?,
                mutation: Some(persisted),
                telemetry: Some(tel),
            })
        }
        "verify_clear" | "verify.clear" => {
            if !driver.is_coordinator() {
                bail!("Only the coordinator session can clear verification obligations.");
            }
            let persisted = driver.clear(Some(session))?;
            let tel = telemetry_snapshot(pa_telemetry::VerificationAction::Clear, None, None, None);
            Ok(VerificationHostOutcome {
                response: state_response(None)?,
                mutation: Some(persisted),
                telemetry: Some(tel),
            })
        }
        _ => bail!("unknown verification request type \"{request_type}\""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_obligation_blocks_silent_statement_and_probe_substitution() {
        let mut driver = VerificationDriver::new(true);
        driver
            .declare(
                &json!({
                    "id": "distance_repro",
                    "statement": "Point(2,0).distance(Point(1,0,2)) == sqrt(5)",
                    "probeHash": "sha256:orig111",
                    "watchFiles": ["sympy/geometry/point.py"]
                }),
                None,
            )
            .expect("initial declare");

        // Re-declaring with a weakened statement must fail.
        let stmt_err = driver
            .declare(
                &json!({
                    "id": "distance_repro",
                    "statement": "Point(2,0).distance(Point(1,0,2)) raises ValueError"
                }),
                None,
            )
            .unwrap_err();
        assert!(stmt_err.to_string().contains("immutable"));

        // Recording with a substituted probe hash must fail.
        let hash_err = driver
            .record(
                &json!({
                    "id": "distance_repro",
                    "passed": true,
                    "probeHash": "sha256:weak222"
                }),
                None,
            )
            .unwrap_err();
        assert!(hash_err.to_string().contains("Probe hash mismatch"));
    }

    #[test]
    fn traceback_forces_failure_and_file_edit_invalidates_passed_obligation() {
        let mut driver = VerificationDriver::new(true);
        driver
            .declare(
                &json!({
                    "id": "dims_invariant",
                    "statement": "d._dims matches calculate_dimensions(d._variables)",
                    "watchFiles": ["xarray/core/dataset.py"]
                }),
                None,
            )
            .unwrap();

        // Even if caller passes passed=true, hadTraceback=true forces Failed.
        let after_tb = driver
            .record(
                &json!({
                    "id": "dims_invariant",
                    "passed": true,
                    "hadTraceback": true,
                    "observation": "AssertionError on coords"
                }),
                None,
            )
            .unwrap();
        assert_eq!(
            after_tb.state.as_ref().unwrap().obligations[0].status,
            ObligationStatus::Failed
        );

        // Genuine pass transitions to Passed.
        let after_pass = driver
            .record(
                &json!({
                    "id": "dims_invariant",
                    "passed": true,
                    "scope": "real",
                    "observation": "all invariants green"
                }),
                None,
            )
            .unwrap();
        assert_eq!(
            after_pass.state.as_ref().unwrap().obligations[0].status,
            ObligationStatus::Passed
        );
        assert!(driver.open_obligation_summary().is_none());

        // Editing an unrelated file does nothing (zero churn).
        assert!(driver
            .invalidate_paths(&["/repo/README.md".to_string()], None)
            .unwrap()
            .is_none());

        // Editing the watched file via absolute path marks it Stale.
        let stale = driver
            .invalidate_paths(&["/repo/xarray/core/dataset.py".to_string()], None)
            .unwrap()
            .expect("should invalidate");
        assert_eq!(
            stale.state.as_ref().unwrap().obligations[0].status,
            ObligationStatus::Stale
        );
        assert!(driver
            .open_obligation_summary()
            .unwrap()
            .contains("1 stale [dims_invariant]"));
    }

    #[test]
    fn waive_requires_reason_and_challenge_budget_prevents_loops() {
        let mut driver = VerificationDriver::new(true);
        driver
            .declare(
                &json!({
                    "id": "opt_check",
                    "statement": "example expectation"
                }),
                None,
            )
            .unwrap();

        // Per-obligation cap of 2 prevents infinite challenge loops.
        driver
            .challenge_begin(&json!({"obligationId": "opt_check"}), None)
            .unwrap();
        driver
            .challenge_begin(&json!({"obligationId": "opt_check"}), None)
            .unwrap();
        let cap_err = driver
            .challenge_begin(&json!({"obligationId": "opt_check"}), None)
            .unwrap_err();
        assert!(cap_err.to_string().contains("budget reached"));

        // Waiving with a trivial reason fails; explicit reason succeeds and stays audited.
        assert!(driver
            .waive(&json!({"id": "opt_check", "reason": "nope"}), None)
            .is_err());
        let waived = driver
            .waive(
                &json!({"id": "opt_check", "reason": "Superseded by updated user contract"}),
                None,
            )
            .unwrap();
        assert_eq!(
            waived.state.as_ref().unwrap().obligations[0].status,
            ObligationStatus::Waived
        );
        assert!(driver.open_obligation_summary().is_none());
    }

    fn observe_check(
        driver: &mut VerificationDriver,
        output: &str,
        session: Option<&mut SessionManager>,
    ) {
        driver
            .observe_repl_execution(
                "assert solve()",
                output,
                /*is_error*/ false,
                /*had_kernel_error*/ false,
                session,
            )
            .unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn extensionless_workspace_files_count_only_if_executable() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("configure");
        std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
        assert!(!is_code_file(path.to_str().unwrap()));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(is_code_file(path.to_str().unwrap()));
    }

    #[test]
    fn failed_ambient_gate_is_bounded_by_both_revision_and_user_request() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let source = ["src/solver.py".to_string()];
        driver.observe_file_writes(&source, None).unwrap();
        observe_check(&mut driver, "AssertionError: original", None);
        let Some(pa_agent::types::AgentMessage::Custom(row)) = driver.take_stop_gate() else {
            panic!("expected hidden follow-up");
        };
        assert_eq!(row.payload["display"], false);
        assert!(driver.take_stop_gate().is_none());

        driver.begin_request();
        driver.observe_file_writes(&source, None).unwrap();
        assert!(driver.take_stop_gate().is_none(), "same failed revision");
        observe_check(&mut driver, "AssertionError: changed failure", None);
        assert!(driver.take_stop_gate().is_some());
        observe_check(&mut driver, "AssertionError: failed again", None);
        assert!(driver.take_stop_gate().is_none(), "no retry loop");
    }

    #[test]
    fn documentation_edits_only_gate_explicit_watches_on_the_coordinator() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let docs = ["README.md".to_string()];
        driver
            .observe_file_writes(&["solver.py".to_string(), docs[0].clone()], None)
            .unwrap();
        observe_check(&mut driver, "ok", None);
        driver.observe_file_writes(&docs, None).unwrap();
        assert_eq!(driver.current().unwrap().counts.stale, 1);
        assert!(driver.take_stop_gate().is_none());

        driver
            .declare(
                &json!({"id": "examples", "statement": "Examples run", "watchFiles": docs}),
                None,
            )
            .unwrap();
        driver
            .record(&json!({"id": "examples", "passed": true}), None)
            .unwrap();
        driver.observe_file_writes(&docs, None).unwrap();
        driver.set_coordinator(/*is_coordinator*/ false);
        assert!(driver.take_stop_gate().is_none());
        driver.set_coordinator(/*is_coordinator*/ true);
        let Some(pa_agent::types::AgentMessage::Custom(row)) = driver.take_stop_gate() else {
            panic!("expected follow-up for explicit documentation watch");
        };
        let text = row.payload["content"].as_str().unwrap();
        assert!(
            text.contains("examples")
                && text.contains("README.md")
                && !text.contains(AMBIENT_LAST_CHECK_ID)
        );
    }

    #[test]
    fn passive_repeats_only_commit_changes_to_the_check_or_its_watches() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = SessionManager::persisted(dir.path(), dir.path());
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let source = ["src/solver.py".to_string()];
        driver
            .observe_file_writes(&source, Some(&mut session))
            .unwrap();
        for _ in 0..2 {
            observe_check(&mut driver, "", Some(&mut session));
        }
        for _ in 0..2 {
            driver
                .observe_file_writes(&source, Some(&mut session))
                .unwrap();
        }
        for _ in 0..2 {
            observe_check(&mut driver, "AssertionError", Some(&mut session));
        }
        driver
            .observe_file_writes(&["src/extra.py".to_string()], Some(&mut session))
            .unwrap();
        observe_check(&mut driver, "AssertionError", Some(&mut session));
        session.flush_now().unwrap();
        let log = std::fs::read_to_string(session.get_session_file().unwrap()).unwrap();
        let history: Vec<_> = log
            .lines()
            .filter_map(|line| {
                let FileEntry::Custom { payload, .. } = serde_json::from_str(line).unwrap() else {
                    return None;
                };
                let state = parse_persisted_verification_state(&payload.data.unwrap())
                    .unwrap()
                    .state
                    .unwrap();
                let check = &state.obligations[0];
                Some((state.revision, check.status, check.watch_files.len()))
            })
            .collect();
        assert_eq!(
            history,
            [
                (1, ObligationStatus::Passed, 1),
                (2, ObligationStatus::Stale, 1),
                (3, ObligationStatus::Failed, 1),
                (4, ObligationStatus::Failed, 2),
            ]
        );
    }

    #[test]
    fn passive_observer_tracks_ambient_repro_mock_scope_and_post_edit_staleness() {
        let mut driver = VerificationDriver::new(true);

        // Pure read-only exploration creates zero obligations and zero warnings.
        assert!(driver
            .observe_repl_execution("print(1 + 1)", "2\n", false, false, None)
            .unwrap()
            .is_none());
        assert!(!driver.has_attention_items());
        assert!(driver.open_obligation_summary().is_none());

        // Pre-edit failing reproduction is captured passively as ambient:initial_repro.
        driver
            .observe_repl_execution(
                "assert solve(1) == 5",
                "AssertionError: expected 5 got 1",
                false,
                true,
                None,
            )
            .unwrap()
            .expect("captured ambient repro");
        assert!(driver
            .open_obligation_summary()
            .unwrap()
            .contains("1 failed [ambient:initial_repro]"));

        // File edit records unverified file.
        driver
            .observe_file_writes(&["/repo/solver.py".to_string()], None)
            .unwrap();
        assert!(driver
            .open_obligation_summary()
            .unwrap()
            .contains("solver.py"));

        // Mock-only passing check does NOT resolve ambient:initial_repro and flags mock-only.
        driver
            .observe_repl_execution(
                "from unittest.mock import patch\nwith patch('sub.run'): assert True",
                "ok\n",
                false,
                false,
                None,
            )
            .unwrap();
        let after_mock = driver.open_obligation_summary().unwrap();
        assert!(after_mock.contains("1 failed [ambient:initial_repro]"));
        assert!(after_mock.contains("1 mock-only [ambient:last_check]"));

        // Real passing check resolves both ambient:last_check and ambient:initial_repro.
        driver
            .observe_repl_execution("assert solve(1) == 5", "ok\n", false, false, None)
            .unwrap();
        assert!(driver.open_obligation_summary().is_none());

        // Subsequent edit automatically marks ambient checks Stale!
        driver
            .observe_file_writes(&["/repo/solver.py".to_string()], None)
            .unwrap()
            .expect("invalidated ambient checks");
        let after_edit = driver.open_obligation_summary().unwrap();
        assert!(after_edit.contains("2 stale [ambient:initial_repro, ambient:last_check]"));
    }

    #[test]
    fn passive_observer_ignores_internal_daemon_orphan_and_agent_metadata_files() {
        let mut driver = VerificationDriver::new(true);
        let meta_paths = vec![
            "/Users/dev/.prime/agent/sessions/abc.orphans.jsonl".to_string(),
            "/var/tmp/hb_work/agent/sessions/foo.orphans.jsonl".to_string(),
            "/Users/dev/.prime/agent/session-artifacts/s1/state.json".to_string(),
            "/Users/dev/.prime/agent/daemon-workers/w1.jsonl.lock".to_string(),
        ];
        assert!(driver
            .observe_file_writes(&meta_paths, None)
            .unwrap()
            .is_none());
        assert!(!driver.has_attention_items());
        assert!(driver.open_obligation_summary().is_none());
    }

    #[test]
    fn passive_observer_never_marks_code_checked_from_llm_only_rlm_query_prose() {
        let mut driver = VerificationDriver::new(true);
        driver
            .observe_file_writes(&["/repo/solver.py".to_string()], None)
            .unwrap();
        // Pure rlm.query prose saying "passed" must NOT clear unverified_files.
        assert!(driver
            .observe_repl_execution(
                "print(await rlm.query('Review solver.py'))",
                "All checks passed review.",
                false,
                false,
                None,
            )
            .unwrap()
            .is_none());
        assert!(driver.has_attention_items());
        assert!(driver
            .open_obligation_summary()
            .unwrap()
            .contains("Edited files not re-verified since last change: [solver.py]."));

        // Executing real local assertions on rlm.query-generated inputs DOES verify.
        let verified = driver
            .observe_repl_execution(
                "cases = await rlm.query('Edge cases', schema={'cases': {'type': 'array'}})\nassert len(cases['cases']) > 0",
                "ok",
                false,
                false,
                None,
            )
            .unwrap();
        assert!(verified.is_some());
        assert!(driver.open_obligation_summary().is_none());
    }
}
