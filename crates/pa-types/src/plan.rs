//! Durable session plan wire types, stored as `session_plan_state` custom entries in the
//! session JSONL and broadcast via `plan_changed` daemon events.

use serde::{Deserialize, Serialize};

/// Custom session JSONL entry `customType` for persisted session plans.
pub const PLAN_STATE_CUSTOM_TYPE: &str = "session_plan_state";

/// Current plan wire schema version (matches Polaris schema v2).
pub const PLAN_SCHEMA_VERSION: u32 = 2;

/// Maximum number of steps allowed in a plan.
pub const PLAN_MAX_STEPS: usize = 24;

/// Maximum character length of a step's `content`.
pub const PLAN_MAX_CONTENT: usize = 240;

/// Maximum character length of a step's optional display title.
pub const PLAN_MAX_TITLE: usize = 80;

/// Maximum character length of a step's `activeForm`.
pub const PLAN_MAX_ACTIVE_FORM: usize = 240;

/// Maximum character length of a step's `note`.
pub const PLAN_MAX_NOTE: usize = 120;

/// Maximum character length of a step's `id`.
pub const PLAN_MAX_ID: usize = 64;

/// Lifecycle status of one plan step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStepStatus {
    Pending,
    InProgress,
    Completed,
    Skipped,
}

impl PlanStepStatus {
    /// Whether this status is terminal (`completed` or `skipped`).
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Skipped)
    }

    /// Parse a wire slug into a [`PlanStepStatus`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "pending" => Some(Self::Pending),
            "in_progress" => Some(Self::InProgress),
            "completed" => Some(Self::Completed),
            "skipped" => Some(Self::Skipped),
            _ => None,
        }
    }
}

/// Actor that performed the latest plan mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanUpdatedBy {
    #[default]
    Agent,
    User,
}

impl PlanUpdatedBy {
    /// Parse a wire slug into a [`PlanUpdatedBy`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "agent" => Some(Self::Agent),
            "user" => Some(Self::User),
            _ => None,
        }
    }
}

/// One step in a session plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanItem {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub content: String,
    pub status: PlanStepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<u64>,
}

/// Per-status step counts derived from a plan's items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PlanCounts {
    pub completed: usize,
    pub in_progress: usize,
    pub pending: usize,
    pub skipped: usize,
    pub total: usize,
}

impl PlanCounts {
    /// Compute status counts for a slice of plan items.
    #[must_use]
    pub fn from_items(items: &[PlanItem]) -> Self {
        let mut counts = Self {
            total: items.len(),
            ..Self::default()
        };
        for item in items {
            match item.status {
                PlanStepStatus::Completed => counts.completed += 1,
                PlanStepStatus::InProgress => counts.in_progress += 1,
                PlanStepStatus::Pending => counts.pending += 1,
                PlanStepStatus::Skipped => counts.skipped += 1,
            }
        }
        counts
    }
}

/// Active plan snapshot for a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionPlan {
    pub schema: u32,
    pub items: Vec<PlanItem>,
    pub revision: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub updated_by: PlanUpdatedBy,
    #[serde(default)]
    pub counts: PlanCounts,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Durable payload persisted inside a `session_plan_state` JSONL custom entry.
/// `plan: None` records an explicit clear so reloads do not resurrect a prior plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedPlanState {
    #[serde(default)]
    pub plan: Option<SessionPlan>,
    pub revision: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub updated_by: PlanUpdatedBy,
}

/// Compute non-fatal coherence warnings for a plan update.
#[must_use]
pub fn plan_warnings(items: &[PlanItem], previous_items: Option<&[PlanItem]>) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut last_progressed: Option<usize> = None;
    let mut last_completed: Option<usize> = None;
    for (index, item) in items.iter().enumerate() {
        match item.status {
            PlanStepStatus::Completed => {
                last_progressed = Some(index);
                last_completed = Some(index);
            }
            PlanStepStatus::InProgress => {
                last_progressed = Some(index);
            }
            PlanStepStatus::Pending | PlanStepStatus::Skipped => {}
        }
    }
    let mut stale_pending = Vec::new();
    let mut stale_active = Vec::new();
    for (index, item) in items.iter().enumerate() {
        match item.status {
            PlanStepStatus::Pending if last_progressed.is_some_and(|last| index < last) => {
                stale_pending.push((index + 1).to_string());
            }
            PlanStepStatus::InProgress if last_completed.is_some_and(|last| index < last) => {
                stale_active.push((index + 1).to_string());
            }
            PlanStepStatus::Pending
            | PlanStepStatus::InProgress
            | PlanStepStatus::Completed
            | PlanStepStatus::Skipped => {}
        }
    }
    if !stale_pending.is_empty() {
        warnings.push(format!(
            "Earlier step(s) [{}] are still pending while later step(s) progressed; reconcile their status if finished.",
            stale_pending.join(", ")
        ));
    }
    if !stale_active.is_empty() {
        warnings.push(format!(
            "Earlier step(s) [{}] are still in_progress while later step(s) are completed; mark finished steps completed or keep them active if still running.",
            stale_active.join(", ")
        ));
    }
    if let Some(prev) = previous_items.filter(|prev| !prev.is_empty()) {
        let prev_all_terminal = prev.iter().all(|item| item.status.is_terminal());
        if !prev_all_terminal {
            let next_contents: std::collections::HashSet<String> = items
                .iter()
                .map(|item| item.content.to_lowercase())
                .collect();
            let retained = prev
                .iter()
                .filter(|item| next_contents.contains(&item.content.to_lowercase()))
                .count();
            let dropped_completed = prev
                .iter()
                .filter(|item| {
                    item.status == PlanStepStatus::Completed
                        && !next_contents.contains(&item.content.to_lowercase())
                })
                .count();
            if retained > 0 && dropped_completed > 0 {
                warnings.push(format!(
                    "Dropped {dropped_completed} previously completed step(s) while retaining other steps; keep completed history on steers unless pivoting."
                ));
            }
        }
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_plan_state_roundtrips() {
        let item = PlanItem {
            id: "s1".to_string(),
            title: Some("Review".to_string()),
            content: "Inspect code".to_string(),
            status: PlanStepStatus::InProgress,
            active_form: Some("Inspecting code".to_string()),
            note: None,
            updated_at: Some(1_700_000_000_000),
        };
        let items = vec![item];
        let plan = SessionPlan {
            schema: PLAN_SCHEMA_VERSION,
            counts: PlanCounts::from_items(&items),
            warnings: plan_warnings(&items, None),
            items,
            revision: 1,
            updated_at: 1_700_000_000_000,
            updated_by: PlanUpdatedBy::Agent,
        };
        let persisted = PersistedPlanState {
            plan: Some(plan),
            revision: 1,
            updated_at: 1_700_000_000_000,
            updated_by: PlanUpdatedBy::Agent,
        };
        let encoded = serde_json::to_string(&persisted).expect("encode");
        let decoded: PersistedPlanState = serde_json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, persisted);
    }
}
