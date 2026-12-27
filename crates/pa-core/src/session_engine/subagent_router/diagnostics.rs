//! A bounded description of a routing attempt, not a copy of the provider response.
use super::{RoutableCandidate, SubagentTier};
use serde::Serialize;

/// Local routing data. No task, generated reason, provider config or error text.
#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SubagentRouteReport {
    candidate_count: usize,
    candidates: Vec<Candidate>,
    pub(super) selected_tier: Option<SubagentTier>,
    pub(super) router_model: Option<String>,
    pub(super) latency_ms: u64,
    pub(super) router_input_tokens: Option<u64>,
    pub(super) router_output_tokens: Option<u64>,
    pub(super) router_cost_usd: Option<f64>,
    pub(super) fallback: Option<Fallback>,
}

#[derive(Serialize)]
struct Candidate {
    tier: SubagentTier,
    selector: Option<String>,
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Fallback {
    Disabled,
    NoCandidates,
    MissingConfig,
    Timeout,
    RequestFailed,
    InvalidReply,
    FirstCandidate,
}

impl From<tokio::time::error::Elapsed> for Fallback {
    fn from(_: tokio::time::error::Elapsed) -> Self {
        Self::Timeout
    }
}

impl From<reqwest::Error> for Fallback {
    fn from(error: reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::Timeout
        } else {
            Self::RequestFailed
        }
    }
}

/// Retain ordinary catalog selectors, not arbitrary custom URLs or credentials.
#[must_use]
pub fn diagnostic_selector(selector: &str) -> Option<&str> {
    (selector.len() <= 512
        && selector.contains('/')
        && selector.split('/').all(|part| {
            let lower = part.to_ascii_lowercase();
            !part.is_empty()
                && !lower.starts_with("sk-")
                && !lower.starts_with("sk_")
                && !lower.starts_with("bearer-")
                && part.bytes().all(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b'~' | b':')
                })
        }))
    .then_some(selector)
}

impl SubagentRouteReport {
    pub(super) fn set_candidates(&mut self, candidates: &[RoutableCandidate]) {
        // The UI allows eight selectors per tier. A larger custom configuration
        // still routes over its entire pool; bound only the local diagnostic copy.
        const MAX_RECORDED: usize = 24;
        self.candidate_count = candidates.len();
        self.candidates = candidates
            .iter()
            .take(MAX_RECORDED)
            .map(|c| Candidate {
                tier: c.tier,
                selector: diagnostic_selector(&c.selector()).map(str::to_owned),
            })
            .collect();
    }
}
