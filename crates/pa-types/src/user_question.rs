//! Native structured user-question wire types (`rlm.ask` / `ask_request`).
//!
//! Shared across the kernel host-request bridge (`pa-core`), the daemon
//! supervisor/worker RPC and broadcast events (`pa-daemon`), and clients
//! (Polaris UI, TUI, CLI).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One selectable option inside a [`UserQuestion`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserQuestionOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

fn default_allow_other() -> bool {
    true
}

/// One structured question presented to the user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserQuestion {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub options: Vec<UserQuestionOption>,
    #[serde(
        default,
        alias = "multi_select",
        alias = "allowMultiple",
        alias = "allow_multiple"
    )]
    pub multi_select: bool,
    #[serde(default = "default_allow_other", alias = "allow_other")]
    pub allow_other: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
}

/// Validated `ask_request` input from the Python kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserQuestionRequest {
    pub title: String,
    pub questions: Vec<UserQuestion>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "timeout_ms")]
    pub timeout_ms: Option<u64>,
}

/// One pending user question owned by a daemon session worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingUserQuestion {
    pub question_id: String,
    pub active_session_id: String,
    pub title: String,
    pub questions: Vec<UserQuestion>,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// One answer value: a single selected option id / string, or multiple ids for `multi_select`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UserQuestionAnswerValue {
    Single(String),
    Multiple(Vec<String>),
}

/// Terminal outcome of one [`PendingUserQuestion`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserQuestionResolution {
    #[serde(default)]
    pub answers: BTreeMap<String, UserQuestionAnswerValue>,
    #[serde(default)]
    pub custom: BTreeMap<String, String>,
    #[serde(default)]
    pub dismissed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn user_question_aliases_and_resolution_round_trip() {
        let parsed: UserQuestionRequest = serde_json::from_value(json!({
            "title": "Deploy target",
            "questions": [
                {
                    "id": "env",
                    "prompt": "Which environment?",
                    "options": [
                        { "id": "staging", "label": "Staging" },
                        { "id": "prod", "label": "Production", "description": "Live traffic" }
                    ],
                    "allowMultiple": true,
                    "allow_other": false,
                    "placeholder": "Pick one"
                }
            ],
            "timeout_ms": 60_000
        }))
        .expect("parse request");
        assert_eq!(parsed.title, "Deploy target");
        assert_eq!(parsed.timeout_ms, Some(60_000));
        assert!(parsed.questions[0].multi_select);
        assert!(!parsed.questions[0].allow_other);
        assert_eq!(parsed.questions[0].placeholder.as_deref(), Some("Pick one"));

        let resolution = UserQuestionResolution {
            answers: BTreeMap::from([
                (
                    "env".to_string(),
                    UserQuestionAnswerValue::Multiple(vec!["staging".to_string()]),
                ),
                (
                    "region".to_string(),
                    UserQuestionAnswerValue::Single("us-east".to_string()),
                ),
            ]),
            custom: BTreeMap::from([("notes".to_string(), "canary first".to_string())]),
            dismissed: false,
            reason: None,
        };
        let encoded = serde_json::to_value(&resolution).expect("serialize");
        let decoded: UserQuestionResolution = serde_json::from_value(encoded).expect("deserialize");
        assert_eq!(decoded, resolution);
    }
}
