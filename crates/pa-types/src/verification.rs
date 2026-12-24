//! Durable session verification obligations, stored as `session_verification_state` custom entries
//! in the session JSONL and broadcast via `verification_changed` daemon events.

use serde::{Deserialize, Serialize};

use crate::JsonMap;

/// Custom session JSONL entry `customType` for persisted session verification state.
pub const VERIFICATION_STATE_CUSTOM_TYPE: &str = "session_verification_state";

/// Current verification wire schema version.
pub const VERIFICATION_SCHEMA_VERSION: u32 = 1;

/// Maximum number of obligations tracked per session.
pub const VERIFICATION_MAX_OBLIGATIONS: usize = 32;

/// Maximum character length of an obligation `id`.
pub const VERIFICATION_MAX_ID: usize = 64;

/// Maximum character length of an obligation `statement`.
pub const VERIFICATION_MAX_STATEMENT: usize = 320;

/// Maximum character length of an obligation `last_result` observation.
pub const VERIFICATION_MAX_OBSERVATION: usize = 240;

/// Maximum character length of an explicit `waiver_reason`.
pub const VERIFICATION_MAX_REASON: usize = 240;

/// Maximum number of watched files bound to one obligation.
pub const VERIFICATION_MAX_WATCH_FILES: usize = 16;

/// Default cap on clean-room blind challenges targeting the same obligation.
pub const VERIFICATION_MAX_CHALLENGES_PER_OBLIGATION: u32 = 2;

/// Default cap on clean-room blind challenges per session.
pub const VERIFICATION_MAX_CHALLENGES_PER_SESSION: u32 = 4;

/// Lifecycle status of one verification obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObligationStatus {
    Pending,
    Passed,
    Failed,
    Stale,
    Waived,
}

impl ObligationStatus {
    /// Wire string representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Stale => "stale",
            Self::Waived => "waived",
        }
    }

    /// Whether this obligation still requires verification before completion.
    #[must_use]
    pub fn is_open(self) -> bool {
        match self {
            Self::Pending | Self::Failed | Self::Stale => true,
            Self::Passed | Self::Waived => false,
        }
    }
}

/// Execution fidelity scope of a verification check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckScope {
    /// Exercised against the real runtime, files, or dependencies without mocking away the core boundary.
    #[default]
    Real,
    /// Substituted core external dependencies or boundaries with mocks/stubs.
    Mock,
    /// Static inspection, type checking, or symbolic check without runtime execution.
    Static,
}

impl CheckScope {
    /// Wire string representation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Mock => "mock",
            Self::Static => "static",
        }
    }
}

/// One immutable verification obligation tracked across edits and compaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationObligation {
    pub id: String,
    pub statement: String,
    pub status: ObligationStatus,
    #[serde(default)]
    pub scope: CheckScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiver_reason: Option<String>,
    #[serde(default)]
    pub challenge_count: u32,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(flatten)]
    pub rest: JsonMap,
}

/// Aggregate counts across a session's verification obligations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationCounts {
    pub pending: usize,
    pub passed: usize,
    pub failed: usize,
    pub stale: usize,
    pub waived: usize,
    pub mock_only: usize,
    pub total: usize,
}

impl VerificationCounts {
    /// Compute summary counts from a slice of obligations.
    #[must_use]
    pub fn from_obligations(obligations: &[VerificationObligation]) -> Self {
        let mut counts = Self {
            total: obligations.len(),
            ..Self::default()
        };
        for item in obligations {
            match item.status {
                ObligationStatus::Pending => counts.pending += 1,
                ObligationStatus::Passed => {
                    counts.passed += 1;
                    if item.scope == CheckScope::Mock {
                        counts.mock_only += 1;
                    }
                }
                ObligationStatus::Failed => counts.failed += 1,
                ObligationStatus::Stale => counts.stale += 1,
                ObligationStatus::Waived => counts.waived += 1,
            }
        }
        counts
    }

    /// Number of obligations that are pending, failed, or stale.
    #[must_use]
    pub fn open_count(self) -> usize {
        self.pending + self.failed + self.stale
    }
}

/// Current durable verification ledger for one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionVerificationState {
    pub schema: u32,
    #[serde(default)]
    pub obligations: Vec<VerificationObligation>,
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default)]
    pub challenge_runs: u32,
    #[serde(default)]
    pub counts: VerificationCounts,
    #[serde(flatten)]
    pub rest: JsonMap,
}

/// Custom-entry payload written to the session JSONL (`session_verification_state`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedVerificationState {
    #[serde(default)]
    pub state: Option<SessionVerificationState>,
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(flatten)]
    pub rest: JsonMap,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_state_roundtrips_losslessly() {
        let obligations = vec![
            VerificationObligation {
                id: "repro_distance".to_string(),
                statement: "Point(2,0).distance(Point(1,0,2)) == sqrt(5)".to_string(),
                status: ObligationStatus::Passed,
                scope: CheckScope::Real,
                probe_hash: Some("abc123".to_string()),
                watch_files: vec!["sympy/geometry/point.py".to_string()],
                artifact_digest: Some("def456".to_string()),
                last_result: Some("passed".to_string()),
                waiver_reason: None,
                challenge_count: 1,
                created_at: 100,
                updated_at: 200,
                rest: JsonMap::new(),
            },
            VerificationObligation {
                id: "mock_ftp".to_string(),
                statement: "FTP download list returns attempted names".to_string(),
                status: ObligationStatus::Passed,
                scope: CheckScope::Mock,
                probe_hash: None,
                watch_files: Vec::new(),
                artifact_digest: None,
                last_result: Some("6 mocked tests passed".to_string()),
                waiver_reason: None,
                challenge_count: 0,
                created_at: 110,
                updated_at: 210,
                rest: JsonMap::new(),
            },
            VerificationObligation {
                id: "stale_check".to_string(),
                statement: "dims match calculate_dimensions".to_string(),
                status: ObligationStatus::Stale,
                scope: CheckScope::Real,
                probe_hash: None,
                watch_files: vec!["xarray/core/dataset.py".to_string()],
                artifact_digest: None,
                last_result: None,
                waiver_reason: None,
                challenge_count: 0,
                created_at: 120,
                updated_at: 220,
                rest: JsonMap::new(),
            },
        ];
        let counts = VerificationCounts::from_obligations(&obligations);
        assert_eq!(counts.passed, 2);
        assert_eq!(counts.mock_only, 1);
        assert_eq!(counts.stale, 1);
        assert_eq!(counts.open_count(), 1);

        let persisted = PersistedVerificationState {
            state: Some(SessionVerificationState {
                schema: VERIFICATION_SCHEMA_VERSION,
                obligations,
                revision: 3,
                updated_at: 220,
                challenge_runs: 1,
                counts,
                rest: JsonMap::new(),
            }),
            revision: 3,
            updated_at: 220,
            rest: JsonMap::new(),
        };
        let json = serde_json::to_string(&persisted).expect("serialize");
        let decoded: PersistedVerificationState = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, persisted);
    }
}
