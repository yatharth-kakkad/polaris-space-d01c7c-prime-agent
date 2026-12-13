//! Durable session experiment board wire types, stored as
//! `session_experiment_board_state` custom entries in the session JSONL and
//! broadcast via `experiment_board_changed` daemon events.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Custom session JSONL entry `customType` for persisted experiment boards.
pub const EXPERIMENT_BOARD_CUSTOM_TYPE: &str = "session_experiment_board_state";

/// Current experiment board wire schema version.
pub const EXPERIMENT_BOARD_SCHEMA_VERSION: u32 = 2;

/// Maximum number of experiment entries allowed on one board.
pub const EXPERIMENT_MAX_ENTRIES: usize = 64;

/// Maximum number of decisions allowed on one board.
pub const EXPERIMENT_MAX_DECISIONS: usize = 24;

/// Maximum length of an experiment entry slug id (`/^[a-zA-Z0-9._/-]{1,80}$/`).
pub const EXPERIMENT_MAX_ID: usize = 80;

/// Maximum character length of a board's `objective`.
pub const EXPERIMENT_MAX_OBJECTIVE: usize = 280;

/// Maximum character length of an entry's `label`.
pub const EXPERIMENT_MAX_LABEL: usize = 160;

/// Maximum character length of an entry's `note`.
pub const EXPERIMENT_MAX_NOTE: usize = 500;

/// Maximum number of file references per entry.
pub const EXPERIMENT_MAX_FILES: usize = 32;

/// Maximum number of metrics per entry or source column list.
pub const EXPERIMENT_MAX_METRICS: usize = 32;

/// Maximum character length of a decision's `choice` or `why`.
pub const EXPERIMENT_MAX_DECISION_TEXT: usize = 280;

/// Validate an experiment entry slug id against `/^[a-zA-Z0-9._/-]{1,80}$/`.
#[must_use]
pub fn is_valid_experiment_slug(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= EXPERIMENT_MAX_ID
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'/' | b'-'))
}

/// Lifecycle status of one experiment entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentStatus {
    #[default]
    Running,
    Done,
    Kept,
    Pruned,
    Deferred,
    Failed,
}

impl ExperimentStatus {
    /// Whether this status is no longer actively running.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }

    /// Parse a wire slug into an [`ExperimentStatus`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "running" => Some(Self::Running),
            "done" => Some(Self::Done),
            "kept" => Some(Self::Kept),
            "pruned" => Some(Self::Pruned),
            "deferred" => Some(Self::Deferred),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Actor that performed the latest experiment board mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentUpdatedBy {
    #[default]
    Agent,
    User,
}

impl ExperimentUpdatedBy {
    /// Parse a wire slug into an [`ExperimentUpdatedBy`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "agent" => Some(Self::Agent),
            "user" => Some(Self::User),
            _ => None,
        }
    }
}

fn default_higher_is_better() -> bool {
    true
}

/// Primary comparison metric declaration for an experiment board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentPrimaryMetric {
    pub key: String,
    #[serde(default = "default_higher_is_better")]
    pub higher_is_better: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// Declarative file source backing an experiment board's entries/metrics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentSource {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_field: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_field: Option<String>,
}

/// Resolved ingestion state for an [`ExperimentSource`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentSourceState {
    pub resolved_path: String,
    pub exists: bool,
    #[serde(default)]
    pub row_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<u64>,
    #[serde(default)]
    pub error: Option<String>,
}

/// Git metadata associated with an experiment entry's worktree.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentEntryGit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default)]
    pub dirty: usize,
}

/// One experiment entry on a session's declarative experiment board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentEntry {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub status: ExperimentStatus,
    #[serde(default)]
    pub metrics: BTreeMap<String, Value>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default)]
    pub from_source: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git: Option<ExperimentEntryGit>,
}

/// One recorded engineering or research decision on the experiment board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentDecision {
    pub choice: String,
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub at: u64,
}

/// Per-status entry counts derived from a board's entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ExperimentCounts {
    pub running: usize,
    pub done: usize,
    pub kept: usize,
    pub pruned: usize,
    pub deferred: usize,
    pub failed: usize,
    pub total: usize,
}

impl ExperimentCounts {
    /// Compute status counts for a slice of experiment entries.
    #[must_use]
    pub fn from_entries(entries: &[ExperimentEntry]) -> Self {
        let mut counts = Self {
            total: entries.len(),
            ..Self::default()
        };
        for entry in entries {
            match entry.status {
                ExperimentStatus::Running => counts.running += 1,
                ExperimentStatus::Done => counts.done += 1,
                ExperimentStatus::Kept => counts.kept += 1,
                ExperimentStatus::Pruned => counts.pruned += 1,
                ExperimentStatus::Deferred => counts.deferred += 1,
                ExperimentStatus::Failed => counts.failed += 1,
            }
        }
        counts
    }
}

/// Active declarative experiment board snapshot for a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExperimentBoard {
    pub schema: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub objective: String,
    #[serde(default)]
    pub baseline: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_metric: Option<ExperimentPrimaryMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ExperimentSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_state: Option<ExperimentSourceState>,
    #[serde(default)]
    pub entries: Vec<ExperimentEntry>,
    #[serde(default)]
    pub decisions: Vec<ExperimentDecision>,
    pub revision: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub updated_by: ExperimentUpdatedBy,
    #[serde(default)]
    pub counts: ExperimentCounts,
}

/// Durable payload persisted inside a `session_experiment_board_state` JSONL custom entry.
/// `board: None` records an explicit clear so reloads do not resurrect a prior board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedExperimentBoardState {
    #[serde(default)]
    pub board: Option<ExperimentBoard>,
    pub revision: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub updated_by: ExperimentUpdatedBy,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn slug_validation_matches_contract() {
        assert!(is_valid_experiment_slug("baseline"));
        assert!(is_valid_experiment_slug("arm/v2.1_fast-01"));
        assert!(is_valid_experiment_slug(&"a".repeat(EXPERIMENT_MAX_ID)));
        assert!(!is_valid_experiment_slug(""));
        assert!(!is_valid_experiment_slug(
            &"a".repeat(EXPERIMENT_MAX_ID + 1)
        ));
        assert!(!is_valid_experiment_slug("has space"));
        assert!(!is_valid_experiment_slug("bad:colon"));
        assert!(!is_valid_experiment_slug("bad@char"));
    }

    #[test]
    fn persisted_experiment_board_state_roundtrips_with_contract_shape() {
        let mut metrics = BTreeMap::new();
        metrics.insert("pass_rate".to_string(), json!(0.667));
        metrics.insert("cost_usd".to_string(), json!(7.64));
        let entry = ExperimentEntry {
            id: "baseline".to_string(),
            label: "Minimal ReAct".to_string(),
            parent: None,
            status: ExperimentStatus::Kept,
            metrics,
            files: vec!["runs/summary.json".to_string()],
            worktree: Some("/tmp/wt-minimal".to_string()),
            note: Some("Tied #1, cheapest baseline".to_string()),
            from_source: false,
            git: Some(ExperimentEntryGit {
                branch: Some("main".to_string()),
                commit: Some("e1103dd".to_string()),
                dirty: 0,
            }),
        };
        let entries = vec![entry];
        let board = ExperimentBoard {
            schema: EXPERIMENT_BOARD_SCHEMA_VERSION,
            session: Some("sess-1".to_string()),
            cwd: Some("/tmp/repo".to_string()),
            objective: "Maximize pass_rate at lowest cost".to_string(),
            baseline: Some("baseline".to_string()),
            primary_metric: Some(ExperimentPrimaryMetric {
                key: "pass_rate".to_string(),
                higher_is_better: true,
                unit: Some("%".to_string()),
            }),
            source: Some(ExperimentSource {
                path: "runs/summary.json".to_string(),
                id_field: Some("arm".to_string()),
                label_field: Some("name".to_string()),
                metrics: vec!["pass_rate".to_string(), "cost_usd".to_string()],
                status_field: Some("status".to_string()),
            }),
            source_state: Some(ExperimentSourceState {
                resolved_path: "/tmp/repo/runs/summary.json".to_string(),
                exists: true,
                row_count: 12,
                updated_at: Some(1_797_140_000_000),
                error: None,
            }),
            counts: ExperimentCounts::from_entries(&entries),
            entries,
            decisions: vec![ExperimentDecision {
                choice: "Keep Minimal ReAct".to_string(),
                why: "Tied #1 with lowest cost".to_string(),
                at: 1_797_140_000_000,
            }],
            revision: 1,
            updated_at: 1_797_140_000_000,
            updated_by: ExperimentUpdatedBy::Agent,
        };
        let encoded_value = serde_json::to_value(&board).expect("to_value");
        assert_eq!(encoded_value["schema"], 2);
        assert_eq!(encoded_value["primaryMetric"]["higherIsBetter"], true);
        assert_eq!(encoded_value["source"]["idField"], "arm");
        assert_eq!(encoded_value["sourceState"]["rowCount"], 12);
        assert_eq!(encoded_value["sourceState"]["error"], Value::Null);
        assert_eq!(encoded_value["entries"][0]["parent"], Value::Null);
        assert_eq!(encoded_value["entries"][0]["fromSource"], false);
        assert_eq!(encoded_value["counts"]["kept"], 1);
        assert_eq!(encoded_value["counts"]["total"], 1);
        assert_eq!(encoded_value["updatedBy"], "agent");

        let persisted = PersistedExperimentBoardState {
            board: Some(board),
            revision: 1,
            updated_at: 1_797_140_000_000,
            updated_by: ExperimentUpdatedBy::Agent,
        };
        let encoded = serde_json::to_string(&persisted).expect("encode");
        let decoded: PersistedExperimentBoardState =
            serde_json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, persisted);
    }
}
