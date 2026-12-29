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

#[cfg(test)]
mod ambient_tests;
pub(crate) mod runs;
mod watches;

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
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
const AMBIENT_CHECK_PREFIX: &str = "ambient:check:";
const AMBIENT_OVERFLOW: &str = "ambientOverflow";
const OVERFLOW_WARNING: &str =
    "verification ledger full; additional failed checks remain untracked";

const MAX_TRACKED_MUTATED_FILES: usize = 32;

pub(crate) fn is_ambient(item: &VerificationObligation) -> bool {
    matches!(
        item.id.as_str(),
        AMBIENT_INITIAL_REPRO_ID | AMBIENT_LAST_CHECK_ID
    ) || item.id.starts_with(AMBIENT_CHECK_PREFIX)
}

fn ambient_overflow(state: &SessionVerificationState) -> bool {
    state.rest.get(AMBIENT_OVERFLOW) == Some(&Value::Bool(true))
}

// At capacity only reclaim receipts that cannot be awaiting a watch refresh.
fn reusable_unwatched_pass(item: &VerificationObligation) -> bool {
    is_ambient(item)
        && item.status == ObligationStatus::Passed
        && item.scope == CheckScope::Real
        && item.watch_files.is_empty()
        && item.artifact_digest.is_none()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn normalize_text(raw: &str, max_chars: usize) -> String {
    raw.trim().chars().take(max_chars).collect()
}

fn obligation_id(payload: &Value) -> Result<&str> {
    let id = payload["id"].as_str().unwrap_or_default().trim();
    if id.is_empty() || id.chars().count() > VERIFICATION_MAX_ID {
        bail!(
            "obligation id must be a non-empty string of at most {VERIFICATION_MAX_ID} characters"
        );
    }
    Ok(id)
}

fn digest_field(payload: &Value, name: &str, alias: &str) -> Option<String> {
    payload
        .get(name)
        .or_else(|| payload.get(alias))?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| normalize_text(s, 80))
}

fn normalize_path_str(raw: &str) -> String {
    // Strip a path component, not two bytes: `.//file` is still relative.
    // Spaces and (on POSIX) backslashes can be part of the actual filename.
    let path = Path::new(raw);
    let path = path.strip_prefix(".").unwrap_or(path).to_string_lossy();
    let s = if cfg!(windows) {
        path.replace('\\', "/")
    } else {
        path.into_owned()
    };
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

fn extend_watches(tracked: &mut Vec<String>, paths: &[String], limit: usize) -> bool {
    let before = tracked.len();
    for path in paths {
        if tracked.len() >= limit {
            break;
        }
        if !tracked
            .iter()
            .any(|p| watches::paths_match(p, path, /*cwd*/ None))
        {
            tracked.push(path.clone());
        }
    }
    tracked.len() != before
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
        if norm.trim().is_empty() || norm == "." {
            bail!("watch_files entries must name files, not blank paths or the working directory");
        }
        if !out.contains(&norm) {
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
    read_checked_branch(path).ok().flatten()
}

/// Child reads must distinguish unavailable evidence from an empty ledger.
pub(crate) fn read_checked_branch(path: &Path) -> Result<Option<SessionVerificationState>> {
    let Some(mut state) = crate::session::window::read_verification_state(path)? else {
        return Ok(None);
    };
    for item in &mut state.obligations {
        // Only this copy changes. A child must never write the parent's file.
        if item.status == ObligationStatus::Passed && !runs::current_receipt(item, Path::new("")) {
            item.status = ObligationStatus::Stale;
        }
    }
    state.counts = VerificationCounts::from_obligations(&state.obligations);
    Ok(Some(state))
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
#[derive(Clone)]
pub struct VerificationDriver {
    state: Option<SessionVerificationState>,
    last_revision: u64,
    // Never accept in-flight work from a replaced or restored branch.
    pub(crate) binding: uuid::Uuid,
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

impl VerificationDriver {
    /// Create an empty verification driver.
    #[must_use]
    pub fn new(is_coordinator: bool) -> Self {
        Self {
            state: None,
            last_revision: 0,
            binding: uuid::Uuid::new_v4(),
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
        let mut driver = Self::new(is_coordinator);
        if let Some(persisted) = persisted {
            driver.last_revision = persisted.revision;
            driver.state = persisted.state;
            if let Some(state) = &mut driver.state {
                driver.last_revision = driver.last_revision.max(state.revision);
                state.counts = VerificationCounts::from_obligations(&state.obligations);
                // A resumed check can resolve the same failure without a fresh write.
                // Never inherit watch paths from the branch we just left.
                for item in state.obligations.iter().filter(|o| is_ambient(o)) {
                    extend_watches(
                        &mut driver.mutated_files,
                        &item.watch_files,
                        MAX_TRACKED_MUTATED_FILES,
                    );
                    if item.status.is_open() {
                        extend_watches(
                            &mut driver.unverified_files,
                            &item.watch_files,
                            MAX_TRACKED_MUTATED_FILES,
                        );
                    }
                }
            }
        }
        driver
    }

    /// Adopt the active branch while preserving the embedding's input veto.
    pub fn adopt_persisted(&mut self, persisted: Option<PersistedVerificationState>) {
        let mut adopted = Self::from_persisted(persisted, self.is_coordinator);
        adopted.last_revision = self.last_revision.max(adopted.last_revision);
        adopted.pending_input_veto = self.pending_input_veto.take();
        adopted.stop_gate_sent_this_request = self.stop_gate_sent_this_request;
        adopted.last_stop_gate_revision = self.last_stop_gate_revision;
        *self = adopted;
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
        if self.code_edits != CodeEdits::None && ambient_overflow(state) {
            checks.push(OVERFLOW_WARNING.to_string());
        }
        for item in &state.obligations {
            if !item.status.is_open()
                || (item.status == ObligationStatus::Pending
                    && !self.touched_obligations.contains(&item.id))
            {
                continue;
            }
            if is_ambient(item) {
                if self.code_edits == CodeEdits::None
                    || (item.status == ObligationStatus::Stale
                        && self.code_edits == CodeEdits::Checked)
                {
                    continue;
                }
            } else if self.code_edits == CodeEdits::None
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
            Self::persist(&persisted, session)?;
        }
        Ok(persisted)
    }

    pub(crate) fn persist(
        snapshot: &PersistedVerificationState,
        session: &mut SessionManager,
    ) -> Result<()> {
        session.append_custom_entry(
            VERIFICATION_STATE_CUSTOM_TYPE,
            Some(serde_json::to_value(snapshot)?),
        )?;
        Ok(())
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
        let id = obligation_id(payload)?.to_owned();
        if id.starts_with("ambient:") {
            bail!("Ambient checks are reserved for observed tool executions.");
        }
        let raw_stmt = payload
            .get("statement")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if raw_stmt.is_empty() {
            bail!("obligation statement must be a non-empty string");
        }
        if raw_stmt.chars().count() > VERIFICATION_MAX_STATEMENT {
            bail!("obligation statement must be at most {VERIFICATION_MAX_STATEMENT} characters");
        }
        let statement = raw_stmt.to_owned();
        let scope = parse_scope(payload.get("scope").and_then(Value::as_str))?;
        let probe_hash = digest_field(payload, "probeHash", "probe_hash");
        let watch_files = parse_watch_files(
            payload
                .get("watchFiles")
                .or_else(|| payload.get("watch_files")),
        )?;
        let cwd = payload.get("cwd");
        if cwd.is_some_and(|v| !v.as_str().is_some_and(|path| Path::new(path).is_absolute())) {
            bail!("Expected an absolute verification workspace.");
        }
        let ts = now_ms();
        let state = self.ensure_state_mut(ts);

        if let Some(existing) = state.obligations.iter_mut().find(|o| o.id == id) {
            if existing.status != ObligationStatus::Waived {
                if existing.scope != scope {
                    bail!("Verification scope mismatch for {id:?}.");
                }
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
                if let (Some(base), Some(cwd)) = (existing.rest.get(runs::WATCH_BASE), cwd) {
                    if base != cwd {
                        bail!("Verification workspace changed for {id:?}.");
                    }
                }
                let mut additions = watch_files;
                additions.retain(|path| !existing.watch_files.contains(path));
                if existing.watch_files.len() + additions.len() > VERIFICATION_MAX_WATCH_FILES {
                    bail!("watch_files may contain at most {VERIFICATION_MAX_WATCH_FILES} entries");
                }
                let mut extended = !additions.is_empty()
                    || (existing.probe_hash.is_none() && probe_hash.is_some());
                if let Some(cwd) = cwd.filter(|_| !existing.rest.contains_key(runs::WATCH_BASE)) {
                    existing.rest.insert(runs::WATCH_BASE.into(), cwd.clone());
                    extended = true;
                }
                existing.watch_files.extend(additions);
                if existing.probe_hash.is_none() {
                    existing.probe_hash = probe_hash;
                }
                if extended && existing.status == ObligationStatus::Passed {
                    existing.status = ObligationStatus::Stale;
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
            let Some(index) = state.obligations.iter().position(reusable_unwatched_pass) else {
                bail!(
                    "Session verification ledger is full (max {VERIFICATION_MAX_OBLIGATIONS} obligations)."
                );
            };
            state.obligations.remove(index);
        }

        let mut rest = JsonMap::new();
        if let Some(cwd) = cwd {
            rest.insert(runs::WATCH_BASE.into(), cwd.clone());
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
            rest,
        });
        self.touched_obligations.insert(id);
        self.finalize_mutation(ts, session)
    }

    /// Record a failure report. Only an observed run can supply a passing receipt.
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
        if payload["passed"] == true {
            bail!("A manual report cannot pass a check; run the declared probe with rlm.verify.run().");
        }
        self.record_execution(payload, session)
    }

    fn record_execution(
        &mut self,
        payload: &Value,
        session: Option<&mut SessionManager>,
    ) -> Result<PersistedVerificationState> {
        let id = obligation_id(payload)?;
        if id.starts_with("ambient:") {
            bail!("Ambient results are reserved for observed tool executions.");
        }
        let Some(passed) = payload.get("passed").and_then(Value::as_bool) else {
            bail!("record requires boolean field `passed`");
        };
        let had_traceback = payload
            .get("hadTraceback")
            .or_else(|| payload.get("had_traceback"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let parsed_scope = payload["scope"]
            .as_str()
            .map(|raw| parse_scope(Some(raw)))
            .transpose()?;
        let probe_hash = digest_field(payload, "probeHash", "probe_hash");
        let artifact_digest = digest_field(payload, "artifactDigest", "artifact_digest");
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
        if parsed_scope.is_some_and(|scope| scope != item.scope) {
            bail!("Verification scope mismatch for {id:?}.");
        }
        if passed && !had_traceback && item.probe_hash.is_some() && probe_hash.is_none() {
            bail!("Locked check for {id:?} requires its probe receipt; use await rlm.verify.run(name).");
        }
        if let (Some(locked), Some(given)) = (&item.probe_hash, &probe_hash) {
            if locked != given {
                bail!(
                    "Probe hash mismatch for obligation \"{id}\": locked check cannot be silently substituted. Waive \"{id}\" with a reason or declare a new obligation."
                );
            }
        }
        let effective_passed = passed && !had_traceback;
        item.status = if effective_passed {
            ObligationStatus::Passed
        } else {
            ObligationStatus::Failed
        };
        item.artifact_digest = artifact_digest;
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
        self.touched_obligations.insert(item.id.clone());
        if effective_passed && item.scope == CheckScope::Real {
            self.unverified_files
                .retain(|u| !watches::contains(item, u));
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
        let id = obligation_id(payload)?;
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
        if item.status == ObligationStatus::Waived {
            bail!("This check is already waived; its audit reason cannot be replaced.");
        }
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
        self.invalidate_matching(mutated_paths, /*code_write*/ false, session)
    }

    fn invalidate_matching(
        &mut self,
        mutated_paths: &[String],
        code_write: bool,
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        if mutated_paths.is_empty() {
            return Ok(None);
        }
        // Before the first edit an ambient check has no watch list. A new
        // source file can affect it just as much as a previously seen one.
        self.stale_where(
            |item| {
                (code_write && is_ambient(item))
                    || mutated_paths.iter().any(|m| watches::contains(item, m))
            },
            session,
        )
    }

    pub(crate) fn stale_where(
        &mut self,
        mut predicate: impl FnMut(&VerificationObligation) -> bool,
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        let Some(state) = self.state.as_mut() else {
            return Ok(None);
        };
        let ts = now_ms();
        let mut changed = false;
        for item in &mut state.obligations {
            if item.status == ObligationStatus::Waived || !predicate(item) {
                continue;
            }
            // A restored open check is relevant again when its watch is edited,
            // even though only a previous pass needs a durable status change.
            self.touched_obligations.insert(item.id.clone());
            if item.status == ObligationStatus::Passed {
                item.status = ObligationStatus::Stale;
                item.updated_at = ts;
                changed = true;
            }
        }
        if !changed {
            return Ok(None);
        }
        self.finalize_mutation(ts, session).map(Some)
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
        self.binding = uuid::Uuid::new_v4();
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
        let mut code_write = false;
        let cwd = session.as_deref().map(SessionManager::get_cwd);
        for raw in paths {
            let norm = normalize_path_str(raw);
            if is_ephemeral_scratch_path(&norm, cwd) {
                continue;
            }
            if is_code_file(&norm) {
                code_write = true;
                self.code_edits = CodeEdits::Unchecked;
            }
            for tracked in [&mut self.mutated_files, &mut self.unverified_files] {
                // Bounded recency, not the first 32 writes for the life of the chat.
                tracked.retain(|p| p != &norm);
                if tracked.len() == MAX_TRACKED_MUTATED_FILES {
                    tracked.remove(0);
                }
                tracked.push(norm.clone());
            }
        }
        // Explicit watches also cover paths outside the passive workspace.
        self.invalidate_matching(paths, code_write, session)
    }

    pub(crate) fn ambient_watches(&self) -> Vec<String> {
        let first = self
            .mutated_files
            .len()
            .saturating_sub(VERIFICATION_MAX_WATCH_FILES);
        self.mutated_files[first..].to_vec()
    }

    pub(crate) fn passed_runner(&self, probe: &str) -> bool {
        self.state.as_ref().is_some_and(|state| {
            state.obligations.iter().any(|o| {
                is_ambient(o)
                    && o.status == ObligationStatus::Passed
                    && o.scope == CheckScope::Real
                    && o.probe_hash.as_deref() == Some(probe)
            })
        })
    }

    /// Record a completed kernel check. Output is diagnostic only: model prose,
    /// pending snapshots and unexecuted test strings are never evidence of success.
    ///
    /// # Errors
    /// Returns an error if persisting the observation fails.
    pub fn observe_repl_execution(
        &mut self,
        code: &str,
        output: &str,
        check: &Value,
        is_error: bool,
        session: Option<&mut SessionManager>,
    ) -> Result<Option<PersistedVerificationState>> {
        if !self.is_coordinator || check["explicit"] == true {
            return Ok(None);
        }
        let (Some(passed), Some(probe)) = (check["passed"].as_bool(), check["probe"].as_str())
        else {
            return Ok(None);
        };
        let failed = is_error || !passed;
        // Before an edit a successful assertion can resolve its own failure,
        // but must not create a new check or displace another receipt.
        let resolve_only = !failed && self.mutated_files.is_empty() && check["runner"] != true;
        if probe.is_empty() || (resolve_only && !self.has_obligations()) {
            return Ok(None);
        }

        let ts = now_ms();
        let scope = if looks_mocked(code) {
            CheckScope::Mock
        } else {
            CheckScope::Real
        };
        let watch_snapshot = self.ambient_watches();
        let digest = check["artifactDigest"].as_str().map(str::to_owned);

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
                check["exitCode"].as_i64().map_or_else(
                    || compact_failure_line(output),
                    |exit| format!("exit {exit}"),
                ),
            )
        } else {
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
        // Keep the two original slots, but never displace an unresolved probe or
        // reuse a waiver. Additional failures recycle only completed passive slots.
        let primary = state.obligations.iter().position(|o| o.id == id);
        let matching = state.obligations.iter().position(|o| {
            is_ambient(o)
                && (failed || o.id != AMBIENT_INITIAL_REPRO_ID)
                && o.status != ObligationStatus::Waived
                && o.probe_hash.as_deref() == Some(probe)
                && (!failed || o.scope == scope)
        });
        let full = state.obligations.len() >= VERIFICATION_MAX_OBLIGATIONS;
        let slot = matching.or_else(|| {
            if full {
                let preferred = primary.filter(|&i| reusable_unwatched_pass(&state.obligations[i]));
                return preferred.or_else(|| {
                    state.obligations.iter().position(|o| {
                        (failed || o.id.starts_with(AMBIENT_CHECK_PREFIX))
                            && reusable_unwatched_pass(o)
                    })
                });
            }
            if primary.is_some_and(|i| {
                let status = state.obligations[i].status;
                status == ObligationStatus::Waived || (failed && status.is_open())
            }) {
                state.obligations.iter().position(|o| {
                    o.id.starts_with(AMBIENT_CHECK_PREFIX) && o.status == ObligationStatus::Passed
                })
            } else {
                primary
            }
        });
        let mut changed = false;
        let mut accepted = false;
        if let Some(index) = slot.filter(|_| !resolve_only) {
            let item = &mut state.obligations[index];
            let same_probe = item.probe_hash.as_deref() == Some(probe);
            accepted = item.status != ObligationStatus::Waived
                && (!item.status.is_open()
                    || (same_probe && (failed || scope == CheckScope::Real)));
            let new_watches = item.watch_files != watch_snapshot;
            if accepted
                && (item.status != status
                    || item.scope != scope
                    || !same_probe
                    || item.last_result.as_deref() != Some(observation.as_str())
                    || item.artifact_digest != digest
                    || new_watches)
            {
                item.status = status;
                statement.clone_into(&mut item.statement);
                item.scope = scope;
                item.probe_hash = Some(probe.to_owned());
                item.last_result = Some(observation);
                item.watch_files.clone_from(&watch_snapshot);
                item.artifact_digest.clone_from(&digest);
                item.updated_at = ts;
                changed = true;
            }
        } else if !full && !resolve_only {
            let id = if primary.is_some() {
                format!("{AMBIENT_CHECK_PREFIX}{}", state.obligations.len())
            } else {
                id.to_owned()
            };
            accepted = true;
            state.obligations.push(VerificationObligation {
                id,
                statement: statement.to_string(),
                status,
                scope,
                probe_hash: Some(probe.to_owned()),
                watch_files: watch_snapshot.clone(),
                artifact_digest: digest.clone(),
                last_result: Some(observation),
                waiver_reason: None,
                challenge_count: 0,
                created_at: ts,
                updated_at: ts,
                rest: JsonMap::new(),
            });
            changed = true;
        } else if failed && !ambient_overflow(state) {
            // The missing identities cannot safely be discharged by any later pass.
            state
                .rest
                .insert(AMBIENT_OVERFLOW.to_string(), Value::Bool(true));
            changed = true;
        }
        // The same command may also be the initial repro or have failed under mocks.
        if !failed && scope == CheckScope::Real {
            for repro in state.obligations.iter_mut().filter(|o| {
                is_ambient(o) && o.status.is_open() && o.probe_hash.as_deref() == Some(probe)
            }) {
                repro.status = ObligationStatus::Passed;
                repro.scope = CheckScope::Real;
                repro.watch_files.clone_from(&watch_snapshot);
                repro.artifact_digest.clone_from(&digest);
                repro.last_result = Some("real check passed".to_string());
                repro.updated_at = ts;
                accepted = true;
                changed = true;
            }
            if accepted
                && !ambient_overflow(state)
                && !state
                    .obligations
                    .iter()
                    .any(|o| is_ambient(o) && o.status.is_open())
            {
                self.unverified_files
                    .retain(|f| !watch_snapshot.contains(f));
                if self.unverified_files.is_empty() && self.code_edits == CodeEdits::Unchecked {
                    self.code_edits = CodeEdits::Checked;
                }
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
    let mut failed = Vec::new();
    let mut stale_ids = Vec::new();
    let mut pending = Vec::new();
    let mut mock_only = Vec::new();
    for item in &state.obligations {
        let group = match item.status {
            ObligationStatus::Failed => &mut failed,
            ObligationStatus::Stale => &mut stale_ids,
            ObligationStatus::Pending => &mut pending,
            ObligationStatus::Passed if item.scope == CheckScope::Mock => &mut mock_only,
            ObligationStatus::Passed | ObligationStatus::Waived => continue,
        };
        group.push(item.id.as_str());
    }
    let mut parts = Vec::new();
    if ambient_overflow(state) {
        parts.push(OVERFLOW_WARNING.to_string());
    }
    for (label, ids) in [
        ("failed", failed),
        ("stale", stale_ids),
        ("pending", pending),
        ("mock-only", mock_only),
    ] {
        if !ids.is_empty() {
            parts.push(format!("{} {label} [{}]", ids.len(), ids.join(", ")));
        }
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

pub(crate) fn telemetry_snapshot(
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

fn state_response(driver: &VerificationDriver) -> Result<Value> {
    let mut response = match driver.state.as_ref() {
        Some(state) => serde_json::to_value(state)?,
        None => json!({
            "schema": VERIFICATION_SCHEMA_VERSION,
            "obligations": [],
            "revision": driver.last_revision,
            "updatedAt": 0,
            "challengeRuns": 0,
            "counts": VerificationCounts::default(),
        }),
    };
    if let (Some(obj), Some(warn)) = (response.as_object_mut(), driver.open_obligation_summary()) {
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
    use pa_telemetry::VerificationAction;

    let require_coordinator = |operation: &str| -> Result<()> {
        if !driver.is_coordinator() {
            bail!("Only the coordinator session can {operation}.");
        }
        Ok(())
    };
    let mut status = None;
    let mut scope = None;
    let (action, mutation) = match request_type {
        "verify_get" | "verify.get" => {
            return Ok(VerificationHostOutcome {
                response: state_response(driver)?,
                mutation: None,
                telemetry: None,
            });
        }
        "verify_declare" | "verify.declare" => {
            require_coordinator("mutate verification obligations")?;
            let persisted = driver.declare(payload, Some(session))?;
            status = Some(ObligationStatus::Pending);
            scope = Some(parse_scope(payload["scope"].as_str())?);
            (VerificationAction::Declare, Some(persisted))
        }
        "verify_record" | "verify.record" => {
            require_coordinator("mutate verification obligations")?;
            let persisted = driver.record(payload, Some(session))?;
            let id = payload["id"].as_str().unwrap_or_default();
            if let Some(item) = persisted
                .state
                .as_ref()
                .and_then(|s| s.obligations.iter().find(|o| o.id == id))
            {
                status = Some(item.status);
                scope = Some(item.scope);
            }
            (VerificationAction::Record, Some(persisted))
        }
        "verify_invalidate" | "verify.invalidate" => {
            require_coordinator("mutate verification obligations")?;
            let paths = parse_watch_files(payload.get("paths"))?;
            status = Some(ObligationStatus::Stale);
            (
                VerificationAction::Invalidate,
                driver.invalidate_paths(&paths, Some(session))?,
            )
        }
        "verify_waive" | "verify.waive" => {
            require_coordinator("mutate verification obligations")?;
            status = Some(ObligationStatus::Waived);
            (
                VerificationAction::Waive,
                Some(driver.waive(payload, Some(session))?),
            )
        }
        "verify_challenge_begin" | "verify.challenge_begin" => {
            require_coordinator("launch clean-room verification challenges")?;
            (
                VerificationAction::Challenge,
                Some(driver.challenge_begin(payload, Some(session))?),
            )
        }
        "verify_clear" | "verify.clear" => {
            require_coordinator("clear verification obligations")?;
            if driver
                .state
                .as_ref()
                .is_some_and(|s| s.obligations.iter().any(|o| o.status.is_open()))
            {
                bail!(
                    "Resolve or explicitly waive outstanding checks before clearing verification."
                );
            }
            (
                VerificationAction::Clear,
                Some(driver.clear(Some(session))?),
            )
        }
        _ => bail!("unknown verification request type \"{request_type}\""),
    };
    let state = driver.state.as_ref();
    let telemetry = mutation.as_ref().map(|_| {
        telemetry_snapshot(
            action,
            status.map(ObligationStatus::as_str),
            scope.map(CheckScope::as_str),
            state,
        )
    });
    Ok(VerificationHostOutcome {
        response: state_response(driver)?,
        mutation,
        telemetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_types::session::FileEntry;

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
            .record_execution(
                &json!({
                    "id": "distance_repro",
                    "passed": true,
                    "probeHash": "sha256:weak222"
                }),
                None,
            )
            .unwrap_err();
        assert!(hash_err.to_string().contains("Probe hash mismatch"));
        let locked = driver.current();
        assert!(driver
            .record(&json!({"id":"distance_repro", "passed":true}), None)
            .is_err());
        assert_eq!(driver.current(), locked);
    }

    #[test]
    fn an_overlong_requirement_cannot_alias_a_locked_statement() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let statement = "x".repeat(VERIFICATION_MAX_STATEMENT);
        let mut lock = json!({"id":"build", "statement":statement});
        driver.declare(&lock, None).unwrap();
        lock["statement"] = json!(format!("{statement} without warnings"));
        assert!(driver.declare(&lock, None).is_err());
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
            .record_execution(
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
            .record_execution(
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
                &json!({"passed": !output.starts_with("AssertionError"), "probe":"solve"}),
                /*is_error*/ false,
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
    fn editing_a_restored_pending_watch_makes_its_stop_gate_eligible() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let pending = driver
            .declare(
                &json!({"id":"solver", "statement":"solver works", "watchFiles":["solver.rs"]}),
                None,
            )
            .unwrap();
        let mut resumed =
            VerificationDriver::from_persisted(Some(pending), /*is_coordinator*/ true);
        resumed
            .observe_file_writes(&["other.rs".into()], None)
            .unwrap();
        assert!(resumed.take_stop_gate().is_none());
        resumed
            .observe_file_writes(&["solver.rs".into()], None)
            .unwrap();
        assert!(resumed.take_stop_gate().is_some());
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
            .record_execution(&json!({"id": "examples", "passed": true}), None)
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
    fn a_different_pass_cannot_erase_a_failed_post_edit_check() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        driver
            .observe_file_writes(&["solver.py".into()], None)
            .unwrap();
        observe_check(&mut driver, "AssertionError", None);
        let failure = driver.current();
        for (code, probe) in [("assert other()", "other"), ("mock.patch('x')", "solve")] {
            driver
                .observe_repl_execution(
                    code,
                    "ok",
                    &json!({"passed":true, "probe":probe}),
                    /*is_error*/ false,
                    None,
                )
                .unwrap();
            assert_eq!(driver.current(), failure);
        }
        assert!(driver.take_stop_gate().is_some());
        observe_check(&mut driver, "ok", None);
        assert!(driver.open_obligation_summary().is_none());
    }

    #[test]
    fn matching_receipts_resolve_after_reload_and_keep_their_watches() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = SessionManager::persisted(dir.path(), dir.path());
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let files = ["src/solver.py".to_string()];
        driver
            .observe_file_writes(&files, Some(&mut session))
            .unwrap();
        observe_check(&mut driver, "AssertionError", Some(&mut session));
        session.flush_now().unwrap();
        let mut reopened =
            SessionManager::open(dir.path(), dir.path(), session.get_session_file().unwrap());
        let mut resumed =
            VerificationDriver::load_persisted(&reopened, /*is_coordinator*/ true);
        observe_check(&mut resumed, "ok", Some(&mut reopened));
        assert_eq!(resumed.current().unwrap().counts.passed, 1);
        resumed
            .observe_file_writes(&files, Some(&mut reopened))
            .unwrap();
        assert_eq!(resumed.current().unwrap().counts.stale, 1);
    }

    #[test]
    fn watch_extensions_are_atomic_at_the_limit() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let files: Vec<_> = (0..VERIFICATION_MAX_WATCH_FILES)
            .map(|n| format!("src/{n}.rs"))
            .collect();
        let lock = json!({"id":"build", "statement":"build completes", "watchFiles":files});
        driver.declare(&lock, None).unwrap();
        let original = driver.current();
        let extra = json!({"id":"build", "statement":"build completes", "probeHash":"new", "watchFiles":["extra.rs"]});
        assert!(driver.declare(&extra, None).is_err());
        assert_eq!(driver.current(), original);
    }

    #[test]
    fn extending_a_contract_requires_fresh_evidence() {
        let mut driver = VerificationDriver::new(/*is_coordinator*/ true);
        let contract = |file: &str| json!({"id":"solve", "statement":"solver is correct", "watchFiles":[file]});
        driver.declare(&contract("solver.py"), None).unwrap();
        driver
            .record_execution(&json!({"id":"solve", "passed":true}), None)
            .unwrap();
        driver.declare(&contract("solver.py"), None).unwrap();
        assert_eq!(driver.current().unwrap().counts.passed, 1);
        driver.declare(&contract("extra.py"), None).unwrap();
        assert_eq!(driver.current().unwrap().counts.stale, 1);
        assert!(driver.take_stop_gate().is_some());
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
            .observe_repl_execution("print(1 + 1)", "2\n", &Value::Null, false, None)
            .unwrap()
            .is_none());
        assert!(!driver.has_attention_items());
        assert!(driver.open_obligation_summary().is_none());

        // Pre-edit failing reproduction is captured passively as ambient:initial_repro.
        driver
            .observe_repl_execution(
                "assert solve(1) == 5",
                "AssertionError: expected 5 got 1",
                &json!({"passed":false, "probe":"repro"}),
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
                &json!({"passed":true, "probe":"repro"}),
                false,
                None,
            )
            .unwrap();
        let after_mock = driver.open_obligation_summary().unwrap();
        assert!(after_mock.contains("1 failed [ambient:initial_repro]"));
        assert!(after_mock.contains("1 mock-only [ambient:last_check]"));

        // A genuine but different check cannot close the original reproduction.
        driver
            .observe_repl_execution(
                "assert other()",
                "",
                &json!({"passed":true, "probe":"other"}),
                /*is_error*/ false,
                None,
            )
            .unwrap();
        assert_eq!(driver.current().unwrap().counts.failed, 1);

        // Real passing check resolves both ambient:last_check and ambient:initial_repro.
        driver
            .observe_repl_execution(
                "assert solve(1) == 5",
                "ok\n",
                &json!({"passed":true, "probe":"repro"}),
                false,
                None,
            )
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
                &Value::Null,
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

        // A separate executable check of the implementation can verify generated cases.
        let verified = driver
            .observe_repl_execution(
                "assert solve(case) == reference(case)",
                "ok",
                &json!({"passed":true, "probe":"case"}),
                false,
                None,
            )
            .unwrap();
        assert!(verified.is_some());
        assert!(driver.open_obligation_summary().is_none());
    }
}
