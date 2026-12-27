//! Task-aware model selection for ordinary subagents in Auto mode. An unset
//! mode honors `subagentRouting.enabled`; fixed selectors and Inherit bypass
//! routing. Spawn callers do not supply a model.
//!
//! Authenticated candidates are filtered by `allowedModels` and can include
//! scores from the stat-cached `model-benchmarks.json`. Selection uses direct
//! Jev, `OpenRouter` Decisions, or the configured SSE router. No decision means
//! the caller can fall back to the parent subject to the same allowlist.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use pa_types::ai::{
    minimum_reasoning, AssistantContentBlock, Context, Message, Model, ModelInput, StopReason,
    UserContent, UserMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::auth::AuthStorage;
use crate::models::{find_exact_model_reference_match, model_allowed, ModelRegistry};
use crate::session_engine::auxiliary_model::{resolve_auxiliary_model, AuxiliaryModelContext};
use crate::settings::{SettingsManager, SubagentRoutingSettings, SubagentRoutingTiers};

mod diagnostics;
use diagnostics::Fallback;
pub use diagnostics::{diagnostic_selector, SubagentRouteReport};

/// Filename of the optional benchmark snapshot inside `<agent_dir>`.
pub const MODEL_BENCHMARKS_FILENAME: &str = "model-benchmarks.json";

/// Upper bound on benchmark snapshot file size (2 MiB) to guard against runaway files.
const MAX_BENCHMARKS_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum number of characters from the subagent task prompt sent to the router.
const MAX_TASK_PROMPT_CHARS: usize = 3_000;

/// Maximum characters retained for the optional routing reason string.
const MAX_REASON_CHARS: usize = 160;

/// Token budget for non-reasoning router models.
const ROUTER_MAX_TOKENS_NON_REASONING: u64 = 160;

/// Token budget for reasoning router models (thinking tokens share `max_tokens`).
const ROUTER_MAX_TOKENS_REASONING: u64 = 1_024;

/// Default `TypeSafe` Jev API base URL (overridable via `TYPESAFE_BASE_URL`).
const DEFAULT_TYPESAFE_BASE_URL: &str = "https://api.typesafe.ai";

/// Default `TypeSafe` Jev model id when `routerModel` is unset and a `"typesafe"`
/// API key is present.
const DEFAULT_TYPESAFE_MODEL_ID: &str = "jev-latest";

/// Default `OpenRouter` Decisions API base URL (overridable via `OPENROUTER_DECISIONS_BASE_URL`).
const DEFAULT_OPENROUTER_DECISIONS_BASE_URL: &str = "https://openrouter.ai";

/// Default `OpenRouter` Decisions model id when `routerModel` is unset and an
/// `"openrouter"` API key is present (without a direct `"typesafe"` key).
const DEFAULT_OPENROUTER_JEV_MODEL_ID: &str = "typesafe/jev-1.16";

/// Instructions for Stage 1 (task-driven tier matching) in the single-shot System One / Decisions request.
const TYPESAFE_TIER_INSTRUCTIONS: &str = "Match the capability tier genuinely to what this \
subagent task requires. Do not downgrade genuinely hard, subtle, or high-stakes tasks just to cut \
cost, and do not assign 'high' to routine mechanical tasks where 'low' or 'mid' handles them \
cleanly. Base the decision on the actual work requested rather than incidental boilerplate \
keywords.";

const TIER_CRITERION_LOW: &str = "Routine, mechanical, or bounded read-only work: docs/changelog/\
README checks, formatting, simple lookups, counting, boilerplate edits, or straightforward \
summaries.";

const TIER_CRITERION_MID: &str = "Standard substantive engineering: single-subsystem code/UI/API \
work, targeted bug fixes, research, refactoring, or writing tests.";

const TIER_CRITERION_HIGH: &str = "Demanding reasoning, subtle debugging, concurrency/lifecycle/\
security/correctness work, cross-repo or multi-subsystem architecture, complex synthesis, or \
high-stakes audits where frontier capability measurably improves accuracy and efficiency.";

/// Instructions for Stage 2 (within-tier model affinity) in the same single-shot request.
const TYPESAFE_WITHIN_TIER_INSTRUCTIONS: &str = "Pick the single best model WITHIN this tier for \
this task's specialty (coding vs reasoning vs long-context/vision/knowledge vs cost).";

/// System prompt for the one-shot `pa_ai::complete_simple` SSE router path.
const SSE_ROUTER_SYSTEM_PROMPT: &str = "You are a fast subagent model router. Given a subagent \
task prompt and the configured candidate models grouped by [HIGH], [MID], and [LOW] tiers (with \
context window, capabilities, cost per 1M input/output tokens, and optional benchmark scores), \
pick the best single candidate model from the list.\n\
- Use [HIGH] for hard architecture, deep debugging, subtle proofs, or complex multi-file synthesis.\n\
- Use [MID] for standard implementation, code review, refactoring, or targeted research.\n\
- Use [LOW] for simple lookups, formatting, boilerplate, or lightweight extraction/summarization.\n\
Reply with strict JSON only (no markdown, no code fences, no extra prose):\n\
{\"tier\":\"high\"|\"mid\"|\"low\",\"model\":\"provider/id\",\"reason\":\"<=12 words\"}";

/// Complexity tier selected by the subagent router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubagentTier {
    High,
    Mid,
    Low,
}

impl SubagentTier {
    #[must_use]
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::High => "HIGH",
            Self::Mid => "MID",
            Self::Low => "LOW",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "high" => Some(Self::High),
            "mid" | "medium" => Some(Self::Mid),
            "low" => Some(Self::Low),
            _ => None,
        }
    }
}

/// Successful routing decision returned by [`route_subagent_model`].
#[derive(Debug, Clone)]
pub struct SubagentRouteDecision {
    pub tier: SubagentTier,
    pub model: Model,
    pub reason: Option<String>,
}

/// Optional per-model benchmark scores loaded from `<agent_dir>/model-benchmarks.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelBenchmarkScores {
    pub eci: Option<f64>,
    pub coding: Option<f64>,
    pub reasoning: Option<f64>,
    pub agentic: Option<f64>,
    pub knowledge: Option<f64>,
}

impl ModelBenchmarkScores {
    /// Compact key=value summary of finite scores, or `None` if all scores are absent.
    #[must_use]
    pub fn format_compact(&self) -> Option<String> {
        let mut parts = Vec::with_capacity(5);
        for (label, value) in [
            ("eci", self.eci),
            ("coding", self.coding),
            ("reasoning", self.reasoning),
            ("agentic", self.agentic),
            ("knowledge", self.knowledge),
        ] {
            if let Some(score) = value.filter(|v| v.is_finite()) {
                parts.push(format!("{label}={score:.1}"));
            }
        }
        (!parts.is_empty()).then(|| parts.join(" "))
    }
}

/// Deserialized `<agent_dir>/model-benchmarks.json` snapshot.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct BenchmarkSnapshot {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub updated_at: Option<String>,
    #[serde(default)]
    pub models: HashMap<String, ModelBenchmarkScores>,
    #[serde(default)]
    pub aliases: HashMap<String, String>,
}

impl BenchmarkSnapshot {
    /// Look up benchmark scores for a `"provider/model-id"` (or bare id) candidate.
    ///
    /// Order:
    /// 1. Exact key in `models` (falling back to ASCII case-insensitive match).
    /// 2. `aliases.get(bare_id)` (or `aliases.get(selector)`) -> target in `models`.
    /// 3. Normalized bare-id stripping trailing `-YYYY-MM-DD` or `-YYYYMMDD` date suffix
    ///    against `models` and `aliases`.
    #[must_use]
    pub fn lookup(&self, selector: &str) -> Option<&ModelBenchmarkScores> {
        fn push_unique(variants: &mut Vec<String>, v: String) {
            if !v.is_empty() && !variants.iter().any(|e| e.eq_ignore_ascii_case(&v)) {
                variants.push(v);
            }
        }

        let trimmed = selector.trim();
        if trimmed.is_empty() || self.models.is_empty() {
            return None;
        }

        // 1. Exact key in `models`.
        if let Some(scores) = self.get_model(trimmed) {
            return Some(scores);
        }

        let (provider_opt, bare_id) = match trimmed.split_once('/') {
            Some((provider, bare)) if !bare.is_empty() => (Some(provider), bare),
            _ => (None, trimmed),
        };

        // Build candidate bare-slug variants:
        // - full bare id, leaf slug after last `/` (handles Fireworks `accounts/fireworks/models/...`),
        // - Fireworks decimal-`p` normalized (`v4p1` -> `v4.1`, `5p3` -> `5.3`),
        // - Gemini generation-stripped (`gemini-4-helium` -> `gemini-helium`),
        // - plus date-suffix stripped forms (`-YYYYMMDD`, `-YYYY-MM-DD`, `-MMDD`).
        let mut variants: Vec<String> = Vec::new();
        push_unique(&mut variants, bare_id.to_string());
        if let Some((_, leaf)) = bare_id.rsplit_once('/') {
            push_unique(&mut variants, leaf.to_string());
        }
        for v in variants.clone() {
            let dot_norm = normalize_fireworks_p_decimals(&v);
            if dot_norm != v {
                push_unique(&mut variants, dot_norm);
            }
        }
        for v in variants.clone() {
            if let Some(gen_stripped) = strip_gemini_generation(&v) {
                push_unique(&mut variants, gen_stripped);
            }
        }
        for v in variants.clone() {
            if let Some(stripped) = strip_trailing_date_suffix(&v) {
                push_unique(&mut variants, stripped.to_string());
            }
            if let Some(stripped4) = strip_trailing_mmdd_suffix(&v) {
                push_unique(&mut variants, stripped4.to_string());
            }
        }

        // 2. Direct alias & provider-scoped lookup across normalized variants.
        for variant in &variants {
            if let Some(provider) = provider_opt {
                let key = format!("{provider}/{variant}");
                if let Some(scores) = self.get_model(&key) {
                    return Some(scores);
                }
            }
            if let Some(target) = self.get_alias(variant).or_else(|| self.get_alias(trimmed)) {
                if let Some(scores) = self.get_model(target) {
                    return Some(scores);
                }
            }
            if let Some(scores) = self.get_model(variant) {
                return Some(scores);
            }
        }

        // 3. Normalized bare-name scan across `models` (matches across providers e.g. fireworks -> deepseek/zhipuai).
        for variant in &variants {
            if let Some(scores) = self.find_by_normalized_bare(provider_opt, variant) {
                return Some(scores);
            }
        }
        None
    }

    fn get_model(&self, key: &str) -> Option<&ModelBenchmarkScores> {
        if let Some(scores) = self.models.get(key) {
            return Some(scores);
        }
        self.models
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v)
    }

    fn get_alias(&self, key: &str) -> Option<&str> {
        if let Some(target) = self.aliases.get(key) {
            return Some(target.as_str());
        }
        self.aliases
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }

    fn find_by_normalized_bare(
        &self,
        preferred_provider: Option<&str>,
        target_bare: &str,
    ) -> Option<&ModelBenchmarkScores> {
        let mut fallback = None;
        for (key, scores) in &self.models {
            let (key_provider, key_bare) = match key.split_once('/') {
                Some((p, b)) => (Some(p), b),
                None => (None, key.as_str()),
            };
            let normalized_key_bare = strip_trailing_date_suffix(key_bare).unwrap_or(key_bare);
            if normalized_key_bare.eq_ignore_ascii_case(target_bare) {
                if let (Some(pref), Some(kp)) = (preferred_provider, key_provider) {
                    if kp.eq_ignore_ascii_case(pref) {
                        return Some(scores);
                    }
                }
                if fallback.is_none() {
                    fallback = Some(scores);
                }
            }
        }
        fallback
    }
}

/// Strip a trailing `-YYYY-MM-DD` or `-YYYYMMDD` date suffix from a model id.
#[must_use]
/// Replace Fireworks-style version decimals (`v4p1` -> `v4.1`, `5p3` -> `5.3`)
/// only where `'p'` / `'P'` sits directly between two ASCII digits.
fn normalize_fireworks_p_decimals(slug: &str) -> String {
    let bytes = slug.as_bytes();
    let mut out = String::with_capacity(slug.len());
    for i in 0..bytes.len() {
        if (bytes[i] == b'p' || bytes[i] == b'P')
            && i > 0
            && i + 1 < bytes.len()
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
        {
            out.push('.');
        } else {
            out.push(bytes[i] as char);
        }
    }
    out
}

/// Normalize `gemini-4-helium` -> `gemini-helium` (some benchmark feeds omit the generation digit).
fn strip_gemini_generation(slug: &str) -> Option<String> {
    let lower = slug.to_ascii_lowercase();
    let rest = lower.strip_prefix("gemini-")?;
    let (gen_part, tail) = rest.split_once('-')?;
    if !gen_part.is_empty() && gen_part.chars().all(|c| c.is_ascii_digit()) && !tail.is_empty() {
        Some(format!("gemini-{tail}"))
    } else {
        None
    }
}

/// Strip a trailing `-MMDD` 4-digit snapshot suffix (e.g. `deepseek-v4.1-flash-1214` -> `deepseek-v4.1-flash`).
fn strip_trailing_mmdd_suffix(slug: &str) -> Option<&str> {
    let (prefix, suffix) = slug.rsplit_once('-')?;
    if !prefix.is_empty() && suffix.len() == 4 && suffix.bytes().all(|b| b.is_ascii_digit()) {
        Some(prefix)
    } else {
        None
    }
}

pub fn strip_trailing_date_suffix(id: &str) -> Option<&str> {
    let bytes = id.as_bytes();
    // `-YYYY-MM-DD` (11 bytes)
    if bytes.len() > 11 {
        let tail = &bytes[bytes.len() - 11..];
        if tail[0] == b'-'
            && tail[1..5].iter().all(u8::is_ascii_digit)
            && tail[5] == b'-'
            && tail[6..8].iter().all(u8::is_ascii_digit)
            && tail[8] == b'-'
            && tail[9..11].iter().all(u8::is_ascii_digit)
        {
            return Some(&id[..id.len() - 11]);
        }
    }
    // `-YYYYMMDD` (9 bytes)
    if bytes.len() > 9 {
        let tail = &bytes[bytes.len() - 9..];
        if tail[0] == b'-' && tail[1..9].iter().all(u8::is_ascii_digit) {
            return Some(&id[..id.len() - 9]);
        }
    }
    None
}

/// Stat fingerprint for the benchmark snapshot read-through cache.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    len: u64,
}

#[allow(clippy::unnecessary_wraps)]
#[cfg(unix)]
fn stat_identity(metadata: &fs::Metadata) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    Some(FileIdentity {
        dev: metadata.dev(),
        ino: metadata.ino(),
        mtime_sec: metadata.mtime(),
        mtime_nsec: metadata.mtime_nsec(),
        len: metadata.len(),
    })
}

#[cfg(windows)]
fn stat_identity(metadata: &fs::Metadata) -> Option<FileIdentity> {
    let modified = metadata.modified().ok()?;
    let since = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some(FileIdentity {
        dev: 0,
        ino: 0,
        mtime_sec: since.as_secs() as i64,
        mtime_nsec: i64::from(since.subsec_nanos()),
        len: metadata.len(),
    })
}

#[cfg(not(any(unix, windows)))]
fn stat_identity(_metadata: &fs::Metadata) -> Option<FileIdentity> {
    None
}

struct CachedBenchmarks {
    identity: FileIdentity,
    snapshot: Arc<BenchmarkSnapshot>,
}

static BENCHMARK_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedBenchmarks>>> = OnceLock::new();

fn benchmark_cache() -> &'static Mutex<HashMap<PathBuf, CachedBenchmarks>> {
    BENCHMARK_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Read `<agent_dir>/model-benchmarks.json` through a stat-validated in-memory cache.
///
/// Repeated calls when the file's stat identity (`mtime`, `len`, and `dev`/`ino` on Unix)
/// is unchanged perform zero disk reads. Missing, unreadable, oversized, or malformed
/// files degrade gracefully to an empty [`BenchmarkSnapshot`].
#[must_use]
pub fn load_benchmarks_cached(agent_dir: &Path) -> Arc<BenchmarkSnapshot> {
    load_benchmarks_from_path(&agent_dir.join(MODEL_BENCHMARKS_FILENAME))
}

/// Stat-cached reader for an arbitrary benchmark snapshot file path.
#[must_use]
pub fn load_benchmarks_from_path(path: &Path) -> Arc<BenchmarkSnapshot> {
    let Ok(metadata) = fs::metadata(path) else {
        let mut cache = benchmark_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.remove(path);
        return Arc::new(BenchmarkSnapshot::default());
    };
    let identity = stat_identity(&metadata);
    if let Some(id) = identity {
        let cache = benchmark_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = cache.get(path) {
            if entry.identity == id {
                return Arc::clone(&entry.snapshot);
            }
        }
    }

    let snapshot = if metadata.len() > MAX_BENCHMARKS_FILE_BYTES {
        Arc::new(BenchmarkSnapshot::default())
    } else {
        let parsed = fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<BenchmarkSnapshot>(&raw).ok())
            .unwrap_or_default();
        Arc::new(parsed)
    };

    if let Some(id) = identity {
        let mut cache = benchmark_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.insert(
            path.to_path_buf(),
            CachedBenchmarks {
                identity: id,
                snapshot: Arc::clone(&snapshot),
            },
        );
    }
    snapshot
}

/// One authenticated candidate model eligible for subagent routing.
#[derive(Debug, Clone)]
pub struct RoutableCandidate {
    pub tier: SubagentTier,
    pub model: Model,
    pub scores: Option<ModelBenchmarkScores>,
}

impl RoutableCandidate {
    #[must_use]
    pub fn selector(&self) -> String {
        format!("{}/{}", self.model.provider, self.model.id)
    }

    /// Compact one-line summary for the SSE routing prompt.
    #[must_use]
    pub fn format_prompt_line(&self) -> String {
        let ctx = format_context_window(self.model.context_window);
        let vision = if self.model.input.contains(&ModelInput::Image) {
            "yes"
        } else {
            "no"
        };
        let reasoning = if self.model.reasoning { "yes" } else { "no" };
        let cost = format_cost(&self.model);
        let mut line = format!(
            "- {} | ctx={ctx} vision={vision} reasoning={reasoning} cost={cost}",
            self.selector()
        );
        if let Some(scores_str) = self
            .scores
            .as_ref()
            .and_then(ModelBenchmarkScores::format_compact)
        {
            let _ = write!(line, " | {scores_str}");
        }
        line
    }

    /// Compact criterion value for `TypeSafe` Jev's `/v1/systemone` request body.
    #[must_use]
    pub fn format_typesafe_criterion(&self) -> String {
        let ctx = format_context_window(self.model.context_window);
        let vision = if self.model.input.contains(&ModelInput::Image) {
            "yes"
        } else {
            "no"
        };
        let reasoning = if self.model.reasoning { "yes" } else { "no" };
        let cost = format_cost(&self.model);
        let mut text = format!(
            "[{}] ctx {ctx}, vision={vision}, reasoning={reasoning}, cost {cost}",
            self.tier.as_tag()
        );
        if let Some(scores_str) = self
            .scores
            .as_ref()
            .and_then(ModelBenchmarkScores::format_compact)
        {
            let _ = write!(text, ", {scores_str}");
        }
        text
    }
}

fn format_context_window(tokens: u64) -> String {
    if tokens == 0 {
        "unknown".to_string()
    } else if tokens >= 1_000_000 && tokens.is_multiple_of(1_000_000) {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 {
        format!("{}k", tokens / 1_000)
    } else {
        tokens.to_string()
    }
}

fn format_cost(model: &Model) -> String {
    let input = model.cost.input.0;
    let output = model.cost.output.0;
    if !input.is_finite() || !output.is_finite() {
        "unknown".to_string()
    } else {
        format!("${input:.2}/${output:.2}/1M")
    }
}

/// Safely truncate a task prompt to `max_chars` Unicode scalar values.
#[must_use]
pub fn truncate_task_prompt(prompt: &str, max_chars: usize) -> String {
    let trimmed = prompt.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= max_chars {
        return trimmed.to_string();
    }
    if max_chars <= 20 {
        let keep = max_chars.saturating_sub(3);
        let mut out: String = chars.into_iter().take(keep).collect();
        out.push_str("...");
        return out;
    }
    let sep = "\n...\n";
    let avail = max_chars.saturating_sub(sep.len());
    let head = (avail * 3) / 4;
    let tail = avail.saturating_sub(head);
    let mut out = String::with_capacity(max_chars + 8);
    for ch in &chars[..head] {
        out.push(*ch);
    }
    out.push_str(sep);
    for ch in &chars[chars.len() - tail..] {
        out.push(*ch);
    }
    out
}

/// Collect configured tier candidates that exist in `searchable` (authenticated, non-stale
/// catalog models) and satisfy `allowlist` (when configured), deduplicated in tier order.
#[must_use]
pub fn collect_routable_candidates(
    tiers: &SubagentRoutingTiers,
    searchable: &[Model],
    allowlist: Option<&[String]>,
    benchmarks: &BenchmarkSnapshot,
) -> Vec<RoutableCandidate> {
    let mut seen = HashSet::new();
    let mut candidates = Vec::new();
    for (tier, refs) in [
        (SubagentTier::High, &tiers.high),
        (SubagentTier::Mid, &tiers.mid),
        (SubagentTier::Low, &tiers.low),
    ] {
        for raw_ref in refs {
            let trimmed = raw_ref.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(model) = find_exact_model_reference_match(trimmed, searchable) else {
                continue;
            };
            let selector = format!("{}/{}", model.provider, model.id);
            if let Some(patterns) = allowlist {
                if !model_allowed(&selector, patterns) {
                    continue;
                }
            }
            let key = selector.to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let scores = benchmarks.lookup(&selector).cloned();
            candidates.push(RoutableCandidate {
                tier,
                model: model.clone(),
                scores,
            });
        }
    }
    candidates
}

/// Build the compact, information-dense user prompt for the SSE router call.
#[must_use]
pub fn build_routing_prompt(task_prompt: &str, candidates: &[RoutableCandidate]) -> String {
    let truncated = truncate_task_prompt(task_prompt, MAX_TASK_PROMPT_CHARS);
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Task:\n{truncated}\n\nCandidates:");
    for tier in [SubagentTier::High, SubagentTier::Mid, SubagentTier::Low] {
        let mut group = candidates.iter().filter(|c| c.tier == tier).peekable();
        if group.peek().is_none() {
            continue;
        }
        let _ = writeln!(out, "[{}]", tier.as_tag());
        for candidate in group {
            let _ = writeln!(out, "{}", candidate.format_prompt_line());
        }
    }
    out.push_str(
        "\nReply with JSON only: {\"tier\":\"high\"|\"mid\"|\"low\",\"model\":\"provider/id\",\"reason\":\"<=12 words\"}",
    );
    out
}

/// Build a single-shot multi-question JSON request body for `TypeSafe` Jev
/// (`/v1/systemone` and `OpenRouter` `/api/v1/decisions`):
/// - `questions.tier` classifies task difficulty/cost tier (`low`/`mid`/`high`)
///   without letting high-tier benchmark numbers bias tier budgeting.
/// - `questions.pick_<tier>` (emitted for each tier with >=2 candidates) picks
///   the best specialty model strictly within that tier.
///
/// If only one tier is populated, emits a single `pick_<tier>` question directly.
#[must_use]
pub fn build_typesafe_route_request_body(
    jev_model: &str,
    task_prompt: &str,
    candidates: &[RoutableCandidate],
) -> Value {
    let truncated = truncate_task_prompt(task_prompt, MAX_TASK_PROMPT_CHARS);
    let mut questions = serde_json::Map::new();

    let populated_tiers: Vec<(SubagentTier, Vec<&RoutableCandidate>)> =
        [SubagentTier::Low, SubagentTier::Mid, SubagentTier::High]
            .into_iter()
            .filter_map(|tier| {
                let group: Vec<&RoutableCandidate> =
                    candidates.iter().filter(|c| c.tier == tier).collect();
                if group.is_empty() {
                    None
                } else {
                    Some((tier, group))
                }
            })
            .collect();

    if populated_tiers.len() >= 2 {
        let mut tier_criteria = serde_json::Map::new();
        for (tier, _) in &populated_tiers {
            let (key, desc) = match tier {
                SubagentTier::Low => ("low", TIER_CRITERION_LOW),
                SubagentTier::Mid => ("mid", TIER_CRITERION_MID),
                SubagentTier::High => ("high", TIER_CRITERION_HIGH),
            };
            tier_criteria.insert(key.to_string(), Value::String(desc.to_string()));
        }
        questions.insert(
            "tier".to_string(),
            json!({
                "type": "choice",
                "instructions": TYPESAFE_TIER_INSTRUCTIONS,
                "criteria": Value::Object(tier_criteria),
            }),
        );
    }

    for (tier, group) in &populated_tiers {
        if group.len() >= 2 || populated_tiers.len() == 1 {
            let mut model_criteria = serde_json::Map::new();
            for candidate in group {
                model_criteria.insert(
                    candidate.selector(),
                    Value::String(candidate.format_typesafe_criterion()),
                );
            }
            let q_key = match tier {
                SubagentTier::High => "pick_high",
                SubagentTier::Mid => "pick_mid",
                SubagentTier::Low => "pick_low",
            };
            questions.insert(
                q_key.to_string(),
                json!({
                    "type": "choice",
                    "instructions": TYPESAFE_WITHIN_TIER_INSTRUCTIONS,
                    "criteria": Value::Object(model_criteria),
                }),
            );
        }
    }

    json!({
        "model": jev_model,
        "state": truncated,
        "questions": Value::Object(questions),
    })
}

fn sanitize_reason(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    if collapsed.chars().count() <= MAX_REASON_CHARS {
        Some(collapsed)
    } else {
        let keep = MAX_REASON_CHARS.saturating_sub(3);
        let mut out: String = collapsed.chars().take(keep).collect();
        out.push_str("...");
        Some(out)
    }
}

fn match_candidate<'a>(
    reference: &str,
    candidates: &'a [RoutableCandidate],
    preferred_tier: Option<SubagentTier>,
) -> Option<&'a RoutableCandidate> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.to_ascii_lowercase();

    // Exact `provider/id` match (preferring `preferred_tier` if given).
    let exact_matches: Vec<&RoutableCandidate> = candidates
        .iter()
        .filter(|c| c.selector().to_ascii_lowercase() == normalized)
        .collect();
    if let Some(pref) = preferred_tier {
        if let Some(found) = exact_matches.iter().find(|c| c.tier == pref) {
            return Some(*found);
        }
    }
    if let Some(found) = exact_matches.first() {
        return Some(*found);
    }

    // Bare `model-id` match (unique across candidates, or unique within `preferred_tier`).
    let bare_matches: Vec<&RoutableCandidate> = candidates
        .iter()
        .filter(|c| c.model.id.to_ascii_lowercase() == normalized)
        .collect();
    if bare_matches.len() == 1 {
        return Some(bare_matches[0]);
    }
    if let Some(pref) = preferred_tier {
        let tier_bare: Vec<&RoutableCandidate> = bare_matches
            .into_iter()
            .filter(|c| c.tier == pref)
            .collect();
        if tier_bare.len() == 1 {
            return Some(tier_bare[0]);
        }
    }
    None
}

fn parse_json_object_with_repair(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end > start => &trimmed[start..=end],
        _ => return None,
    };
    let parsed = pa_ai::parse_json_with_repair(candidate).ok()?;
    parsed.is_object().then_some(parsed)
}

/// Parse and validate an SSE router JSON reply against `candidates`.
///
/// - If `model` matches an authenticated candidate (case-insensitive `provider/id` or unique bare
///   id), returns that candidate.
/// - If `model` is missing or not in `candidates`, but `tier` is valid and non-empty, picks that
///   tier's first authenticated candidate.
/// - Otherwise returns `None`.
#[must_use]
pub fn parse_route_decision(
    raw: &str,
    candidates: &[RoutableCandidate],
) -> Option<SubagentRouteDecision> {
    parse_sse_reply(raw, candidates, &mut SubagentRouteReport::default())
}

fn parse_sse_reply(
    raw: &str,
    candidates: &[RoutableCandidate],
    report: &mut SubagentRouteReport,
) -> Option<SubagentRouteDecision> {
    if candidates.is_empty() {
        return None;
    }
    let parsed = parse_json_object_with_repair(raw)?;
    let parsed_tier = parsed
        .get("tier")
        .and_then(Value::as_str)
        .and_then(SubagentTier::parse);
    let reason = parsed
        .get("reason")
        .and_then(Value::as_str)
        .and_then(sanitize_reason);

    if let Some(model_ref) = parsed.get("model").and_then(Value::as_str) {
        if let Some(candidate) = match_candidate(model_ref, candidates, parsed_tier) {
            return Some(SubagentRouteDecision {
                tier: candidate.tier,
                model: candidate.model.clone(),
                reason,
            });
        }
    }

    if let Some(tier) = parsed_tier {
        if let Some(first) = candidates.iter().find(|c| c.tier == tier) {
            report.fallback = Some(Fallback::FirstCandidate);
            return Some(SubagentRouteDecision {
                tier,
                model: first.model.clone(),
                reason,
            });
        }
    }

    None
}

/// Parse and validate a `TypeSafe` Jev `/v1/systemone` response JSON against `candidates`.
///
/// Accepts `answers.route.choice` as string (with `answers.route` string fallback) and validates
/// that the chosen key is present in the authenticated candidate pool.
#[must_use]
fn extract_choice_str(answer: &Value) -> Option<&str> {
    answer
        .get("choice")
        .and_then(Value::as_str)
        .or_else(|| answer.as_str())
}

#[must_use]
pub fn parse_typesafe_route_response(
    raw: &str,
    candidates: &[RoutableCandidate],
) -> Option<SubagentRouteDecision> {
    parse_typesafe_reply(raw, candidates, &mut SubagentRouteReport::default())
}

fn parse_typesafe_reply(
    raw: &str,
    candidates: &[RoutableCandidate],
    report: &mut SubagentRouteReport,
) -> Option<SubagentRouteDecision> {
    if candidates.is_empty() {
        return None;
    }
    let parsed = parse_json_object_with_repair(raw)?;
    if let Some(usage) = parsed.get("usage") {
        report.router_input_tokens = usage.get("input_tokens").and_then(Value::as_u64);
        report.router_output_tokens = usage.get("output_tokens").and_then(Value::as_u64);
    }
    let answers = parsed.get("answers")?;

    // 1. Two-stage single-shot response (`answers.tier` + optional `answers.pick_<tier>`).
    if let Some(tier_answer) = answers.get("tier") {
        let tier_str = extract_choice_str(tier_answer)?;
        let tier = SubagentTier::parse(tier_str)?;
        let tier_candidates: Vec<&RoutableCandidate> =
            candidates.iter().filter(|c| c.tier == tier).collect();
        if tier_candidates.is_empty() {
            return None;
        }
        let pick_key = match tier {
            SubagentTier::High => "pick_high",
            SubagentTier::Mid => "pick_mid",
            SubagentTier::Low => "pick_low",
        };
        let chosen = answers
            .get(pick_key)
            .and_then(extract_choice_str)
            .and_then(|choice| match_candidate(choice, candidates, Some(tier)))
            .filter(|c| c.tier == tier)
            .unwrap_or_else(|| {
                // With a single eligible model Jev isn't asked a pick question.
                if tier_candidates.len() > 1 || answers.get(pick_key).is_some() {
                    report.fallback = Some(Fallback::FirstCandidate);
                }
                tier_candidates[0]
            });
        return Some(SubagentRouteDecision {
            tier: chosen.tier,
            model: chosen.model.clone(),
            reason: None,
        });
    }

    // 2. Single-populated-tier response (`answers.pick_<tier>` without `tier`).
    for (tier, key) in [
        (SubagentTier::High, "pick_high"),
        (SubagentTier::Mid, "pick_mid"),
        (SubagentTier::Low, "pick_low"),
    ] {
        if let Some(pick_answer) = answers.get(key) {
            let choice = extract_choice_str(pick_answer)?;
            let candidate = match_candidate(choice, candidates, Some(tier))?;
            return Some(SubagentRouteDecision {
                tier: candidate.tier,
                model: candidate.model.clone(),
                reason: None,
            });
        }
    }

    // 3. Legacy single-question `answers.route` compatibility.
    let route_answer = answers.get("route")?;
    let choice = extract_choice_str(route_answer)?;
    let candidate = match_candidate(choice, candidates, None)?;
    let reason = route_answer
        .get("reason")
        .and_then(Value::as_str)
        .and_then(sanitize_reason);
    Some(SubagentRouteDecision {
        tier: candidate.tier,
        model: candidate.model.clone(),
        reason,
    })
}

fn strip_typesafe_prefix(selector: &str) -> Option<&str> {
    let trimmed = selector.trim();
    let prefix = "typesafe/";
    if trimmed.len() >= prefix.len() && trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
        let rest = trimmed[prefix.len()..].trim();
        Some(if rest.is_empty() {
            DEFAULT_TYPESAFE_MODEL_ID
        } else {
            rest
        })
    } else {
        None
    }
}

fn resolve_typesafe_api_key(auth: &mut AuthStorage) -> Option<String> {
    if let Some(key) = auth
        .get_api_key_with_source_token("typesafe", false)
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
    {
        return Some(key);
    }
    std::env::var("TYPESAFE_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
}

fn resolve_typesafe_base_url() -> String {
    std::env::var("TYPESAFE_BASE_URL")
        .ok()
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| DEFAULT_TYPESAFE_BASE_URL.to_string())
}

fn strip_openrouter_decision_prefix(selector: &str) -> Option<&str> {
    let trimmed = selector.trim();
    let prefix = "openrouter/";
    if trimmed.len() > prefix.len() && trimmed[..prefix.len()].eq_ignore_ascii_case(prefix) {
        let rest = trimmed[prefix.len()..].trim();
        let lower = rest.to_ascii_lowercase();
        if lower.starts_with("typesafe/jev") && !lower.contains("jev-router") {
            return Some(rest);
        }
    }
    None
}

fn resolve_openrouter_api_key(auth: &mut AuthStorage) -> Option<String> {
    if let Some(key) = auth
        .get_api_key_with_source_token("openrouter", false)
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
    {
        return Some(key);
    }
    std::env::var("OPENROUTER_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
}

fn resolve_openrouter_decisions_base_url() -> String {
    std::env::var("OPENROUTER_DECISIONS_BASE_URL")
        .ok()
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| DEFAULT_OPENROUTER_DECISIONS_BASE_URL.to_string())
}

fn openrouter_decisions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/api/v1/decisions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/api/v1") {
        format!("{trimmed}/decisions")
    } else {
        format!("{trimmed}/api/v1/decisions")
    }
}

fn typesafe_systemone_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/systemone") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/systemone")
    } else {
        format!("{trimmed}/v1/systemone")
    }
}

struct ResolvedSseRouterTarget {
    request_model: Model,
    api_key: Option<String>,
    headers: Option<BTreeMap<String, String>>,
}

enum RouterBackend {
    TypeSafe {
        base_url: String,
        api_key: String,
        jev_model: String,
    },
    CompleteSimple(Box<ResolvedSseRouterTarget>),
    Unavailable,
}

struct PreparedRoutePlan {
    candidates: Vec<RoutableCandidate>,
    backend: RouterBackend,
}

fn try_resolve_sse_model(
    selector: &str,
    searchable: &[Model],
    allowlist: Option<&[String]>,
    registry: &mut ModelRegistry,
) -> Option<ResolvedSseRouterTarget> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        return None;
    }
    let model = find_exact_model_reference_match(trimmed, searchable)?.clone();
    let canonical = format!("{}/{}", model.provider, model.id);
    if let Some(patterns) = allowlist {
        if !model_allowed(&canonical, patterns) {
            return None;
        }
    }
    let resolved = registry.get_api_key_and_headers(&model, model.headers.as_ref());
    if !resolved.ok {
        return None;
    }
    Some(ResolvedSseRouterTarget {
        request_model: resolved.request_model.unwrap_or(model),
        api_key: resolved.api_key,
        headers: resolved.headers,
    })
}

fn resolve_sse_router_target(
    aux_ctx: &AuxiliaryModelContext,
    settings: &SettingsManager,
    routing: &SubagentRoutingSettings,
    parent_model: Option<&str>,
    searchable: &[Model],
    allowlist: Option<&[String]>,
    registry: &mut ModelRegistry,
) -> Option<ResolvedSseRouterTarget> {
    // 1. Explicit `routing.router_model`.
    if let Some(router_ref) = routing
        .router_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(target) = try_resolve_sse_model(router_ref, searchable, allowlist, registry) {
            return Some(target);
        }
    }

    // 2. `auxiliaryModel` (via `resolve_auxiliary_model`).
    if let Some(aux_ref) = settings
        .get_auxiliary_model()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let parent_catalog_model = parent_model
            .and_then(|sel| find_exact_model_reference_match(sel, searchable))
            .cloned();
        if let Some(parent_ref_model) = parent_catalog_model {
            let aux_resolved =
                resolve_auxiliary_model(aux_ctx, "subagent routing", &parent_ref_model, None, None);
            let aux_canonical =
                format!("{}/{}", aux_resolved.model.provider, aux_resolved.model.id);
            let matched_aux = aux_canonical.eq_ignore_ascii_case(aux_ref)
                || aux_resolved.model.id.eq_ignore_ascii_case(aux_ref);
            if matched_aux {
                let auth = registry.get_api_key_and_headers(
                    &aux_resolved.model,
                    aux_resolved.model.headers.as_ref(),
                );
                if auth.ok {
                    return Some(ResolvedSseRouterTarget {
                        request_model: auth.request_model.unwrap_or(aux_resolved.model),
                        api_key: aux_resolved.api_key.or(auth.api_key),
                        headers: aux_resolved.headers.or(auth.headers),
                    });
                }
            }
        } else if let Some(target) = try_resolve_sse_model(aux_ref, searchable, allowlist, registry)
        {
            return Some(target);
        }
    }

    // 3. `decisionModel`.
    if let Some(decision_ref) = settings
        .settings()
        .decision_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(target) = try_resolve_sse_model(decision_ref, searchable, allowlist, registry) {
            return Some(target);
        }
    }

    // 4. `parent_model`.
    if let Some(parent_ref) = parent_model.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(target) = try_resolve_sse_model(parent_ref, searchable, allowlist, registry) {
            return Some(target);
        }
    }

    None
}

fn prepare_route_plan(
    cwd: &Path,
    agent_dir: &Path,
    parent_model: Option<&str>,
    routing: &SubagentRoutingSettings,
) -> Option<PreparedRoutePlan> {
    if !routing.enabled {
        return None;
    }

    let settings = SettingsManager::create(cwd, agent_dir);
    let allowlist = settings.get_allowed_models();
    let auth = AuthStorage::create(agent_dir);
    let mut registry = ModelRegistry::create(auth, agent_dir.join("models.json"));
    let searchable: Vec<Model> = registry
        .get_rlm_searchable_models()
        .into_iter()
        .cloned()
        .collect();
    if searchable.is_empty() {
        return None;
    }

    let benchmarks = load_benchmarks_cached(agent_dir);
    let candidates = collect_routable_candidates(
        &routing.tiers,
        &searchable,
        allowlist.as_deref(),
        &benchmarks,
    );
    if candidates.is_empty() {
        return None;
    }

    let explicit_router = routing
        .router_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // First-class System One / Decisions API paths:
    // - explicit `routerModel` starting with `"openrouter/typesafe/jev..."` -> OpenRouter `/api/v1/decisions`
    // - explicit `routerModel` starting with `"typesafe/"` -> direct TypeSafe `/v1/systemone`
    // - unset `routerModel`: prefer direct `"typesafe"` key, else `"openrouter"` key -> `typesafe/jev-1.16`
    if let Some(router_ref) = explicit_router {
        if let Some(or_jev_model) = strip_openrouter_decision_prefix(router_ref) {
            let Some(api_key) = resolve_openrouter_api_key(&mut registry.auth) else {
                return Some(PreparedRoutePlan {
                    candidates,
                    backend: RouterBackend::Unavailable,
                });
            };
            return Some(PreparedRoutePlan {
                candidates,
                backend: RouterBackend::TypeSafe {
                    base_url: openrouter_decisions_url(&resolve_openrouter_decisions_base_url()),
                    api_key,
                    jev_model: or_jev_model.to_string(),
                },
            });
        }
        if let Some(jev_model) = strip_typesafe_prefix(router_ref) {
            let Some(api_key) = resolve_typesafe_api_key(&mut registry.auth) else {
                return Some(PreparedRoutePlan {
                    candidates,
                    backend: RouterBackend::Unavailable,
                });
            };
            return Some(PreparedRoutePlan {
                candidates,
                backend: RouterBackend::TypeSafe {
                    base_url: typesafe_systemone_url(&resolve_typesafe_base_url()),
                    api_key,
                    jev_model: jev_model.to_string(),
                },
            });
        }
    } else if let Some(api_key) = resolve_typesafe_api_key(&mut registry.auth) {
        return Some(PreparedRoutePlan {
            candidates,
            backend: RouterBackend::TypeSafe {
                base_url: typesafe_systemone_url(&resolve_typesafe_base_url()),
                api_key,
                jev_model: DEFAULT_TYPESAFE_MODEL_ID.to_string(),
            },
        });
    } else if let Some(api_key) = resolve_openrouter_api_key(&mut registry.auth) {
        return Some(PreparedRoutePlan {
            candidates,
            backend: RouterBackend::TypeSafe {
                base_url: openrouter_decisions_url(&resolve_openrouter_decisions_base_url()),
                api_key,
                jev_model: DEFAULT_OPENROUTER_JEV_MODEL_ID.to_string(),
            },
        });
    }

    let aux_ctx = AuxiliaryModelContext {
        cwd: cwd.to_path_buf(),
        agent_dir: agent_dir.to_path_buf(),
    };
    let target = resolve_sse_router_target(
        &aux_ctx,
        &settings,
        routing,
        parent_model,
        &searchable,
        allowlist.as_deref(),
        &mut registry,
    );

    Some(PreparedRoutePlan {
        candidates,
        backend: target.map_or(RouterBackend::Unavailable, |target| {
            RouterBackend::CompleteSimple(Box::new(target))
        }),
    })
}

async fn route_via_typesafe_endpoint(
    base_url: &str,
    api_key: &str,
    jev_model: &str,
    task_prompt: &str,
    candidates: &[RoutableCandidate],
    deadline: tokio::time::Instant,
    report: &mut SubagentRouteReport,
) -> Result<SubagentRouteDecision, Fallback> {
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err(Fallback::Timeout);
    }

    let openrouter = base_url
        .trim_end_matches('/')
        .ends_with("/api/v1/decisions");
    let provider = if openrouter { "openrouter" } else { "typesafe" };
    report.router_model =
        diagnostic_selector(&format!("{provider}/{jev_model}")).map(str::to_owned);
    let url = if openrouter {
        base_url.trim().trim_end_matches('/').to_string()
    } else {
        typesafe_systemone_url(base_url)
    };
    let body = build_typesafe_route_request_body(jev_model, task_prompt, candidates);

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    let auth_header = reqwest::header::HeaderValue::from_str(&format!("Bearer {api_key}"))
        .map_err(|_| Fallback::MissingConfig)?;
    headers.insert(reqwest::header::AUTHORIZATION, auth_header);

    let response = tokio::time::timeout(
        remaining,
        pa_ai::utils::shared_http_client()
            .post(&url)
            .timeout(remaining)
            .headers(headers)
            .json(&body)
            .send(),
    )
    .await??;

    if !response.status().is_success() {
        return Err(Fallback::RequestFailed);
    }

    let body_remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if body_remaining.is_zero() {
        return Err(Fallback::Timeout);
    }
    let reply = tokio::time::timeout(body_remaining, response.text()).await??;
    parse_typesafe_reply(&reply, candidates, report).ok_or(Fallback::InvalidReply)
}

async fn route_via_complete_simple(
    target: ResolvedSseRouterTarget,
    task_prompt: &str,
    candidates: &[RoutableCandidate],
    session_id: Option<&str>,
    deadline: tokio::time::Instant,
    report: &mut SubagentRouteReport,
) -> Result<SubagentRouteDecision, Fallback> {
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err(Fallback::Timeout);
    }

    let model = &target.request_model;
    report.router_model =
        diagnostic_selector(&format!("{}/{}", model.provider, model.id)).map(str::to_owned);
    let prompt = build_routing_prompt(task_prompt, candidates);
    let context = Context {
        system_prompt: Some(SSE_ROUTER_SYSTEM_PROMPT.to_string()),
        messages: vec![Message::User(UserMessage {
            content: UserContent::Text(prompt),
            timestamp: 0,
            rest: serde_json::Map::default(),
        })],
        tools: None,
    };

    let reasoning = minimum_reasoning(&target.request_model);
    let max_tokens = if reasoning.is_some() {
        ROUTER_MAX_TOKENS_REASONING
    } else {
        ROUTER_MAX_TOKENS_NON_REASONING
    };

    let cancel = tokio_util::sync::CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();

    let mut stream_options =
        pa_ai::types::SimpleStreamOptions::from_base(pa_ai::types::StreamOptions {
            signal: Some(cancel),
            max_tokens: Some(max_tokens),
            timeout_ms: Some(u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX)),
            api_key: target.api_key,
            session_id: session_id.map(str::to_string),
            transport: Some(pa_ai::types::Transport::Sse),
            headers: target.headers.map(|headers| headers.into_iter().collect()),
            ..Default::default()
        });
    stream_options.reasoning = reasoning;

    let response = tokio::time::timeout(
        remaining,
        pa_ai::complete_simple(&target.request_model, &context, Some(stream_options)),
    )
    .await?
    .map_err(|_| Fallback::RequestFailed)?;

    // Missing usage and zero-priced models share a zero default; do not report
    // a free call without evidence. Positive totals may be catalog estimates.
    let cost = response.usage.cost.total.as_f64();
    if cost.is_finite() && cost > 0.0 {
        report.router_cost_usd = Some(cost);
    }
    let input_tokens = response
        .usage
        .input
        .saturating_add(response.usage.cache_read)
        .saturating_add(response.usage.cache_write);
    report.router_input_tokens = (input_tokens > 0).then_some(input_tokens);
    report.router_output_tokens = (response.usage.output > 0).then_some(response.usage.output);

    if matches!(
        response.stop_reason,
        StopReason::Error | StopReason::Aborted | StopReason::ToolUse
    ) {
        return Err(Fallback::RequestFailed);
    }

    let text = response
        .content
        .iter()
        .filter_map(|block| match block {
            AssistantContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");

    parse_sse_reply(&text, candidates, report).ok_or(Fallback::InvalidReply)
}

/// Route a subagent task prompt to one of the configured, authenticated tier candidates.
///
/// Fail-open: returns `None` if routing is disabled, no authenticated candidate exists,
/// no router backend/credential can be resolved, or the router call times out / errors /
/// returns an invalid choice.
pub async fn route_subagent_model(
    cwd: &Path,
    agent_dir: &Path,
    task_prompt: &str,
    parent_model: Option<&str>,
    routing: &SubagentRoutingSettings,
    session_id: Option<&str>,
) -> Option<SubagentRouteDecision> {
    route_subagent_model_with_report(
        cwd,
        agent_dir,
        task_prompt,
        parent_model,
        routing,
        session_id,
    )
    .await
    .0
}

/// Route once and return a diagnostic report alongside the unchanged decision.
/// Unsafe custom selector shapes are redacted; no prompt, credentials or reply are retained.
pub async fn route_subagent_model_with_report(
    cwd: &Path,
    agent_dir: &Path,
    task_prompt: &str,
    parent_model: Option<&str>,
    routing: &SubagentRoutingSettings,
    session_id: Option<&str>,
) -> (Option<SubagentRouteDecision>, SubagentRouteReport) {
    let started = std::time::Instant::now();
    let mut report = SubagentRouteReport::default();
    let result = try_route(
        cwd,
        agent_dir,
        task_prompt,
        parent_model,
        routing,
        session_id,
        &mut report,
    )
    .await;
    report.latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    match result {
        Ok(decision) => {
            report.selected_tier = Some(decision.tier);
            (Some(decision), report)
        }
        Err(failure) => {
            report.fallback = Some(failure);
            (None, report)
        }
    }
}

async fn try_route(
    cwd: &Path,
    agent_dir: &Path,
    task_prompt: &str,
    parent_model: Option<&str>,
    routing: &SubagentRoutingSettings,
    session_id: Option<&str>,
    report: &mut SubagentRouteReport,
) -> Result<SubagentRouteDecision, Fallback> {
    if !routing.enabled {
        return Err(Fallback::Disabled);
    }

    let timeout_ms = routing.effective_timeout_ms();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);

    let prep_cwd = cwd.to_path_buf();
    let prep_agent_dir = agent_dir.to_path_buf();
    let prep_parent = parent_model.map(str::to_string);
    let prep_routing = routing.clone();

    let prep_remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let plan = tokio::time::timeout(
        prep_remaining,
        tokio::task::spawn_blocking(move || {
            prepare_route_plan(
                &prep_cwd,
                &prep_agent_dir,
                prep_parent.as_deref(),
                &prep_routing,
            )
        }),
    )
    .await?
    .map_err(|_| Fallback::RequestFailed)?
    .ok_or(Fallback::NoCandidates)?;

    let result = match plan.backend {
        RouterBackend::Unavailable => Err(Fallback::MissingConfig),
        RouterBackend::TypeSafe {
            base_url,
            api_key,
            jev_model,
        } => {
            route_via_typesafe_endpoint(
                &base_url,
                &api_key,
                &jev_model,
                task_prompt,
                &plan.candidates,
                deadline,
                report,
            )
            .await
        }
        RouterBackend::CompleteSimple(target) => {
            route_via_complete_simple(
                *target,
                task_prompt,
                &plan.candidates,
                session_id,
                deadline,
                report,
            )
            .await
        }
    };
    // Report preparation must not consume the backend's decision deadline.
    report.set_candidates(&plan.candidates);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{
        Settings, DEFAULT_SUBAGENT_ROUTING_TIMEOUT_MS, MAX_SUBAGENT_ROUTING_TIMEOUT_MS,
        MIN_SUBAGENT_ROUTING_TIMEOUT_MS,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_model(
        provider: &str,
        id: &str,
        reasoning: bool,
        vision: bool,
        context_window: u64,
        cost_in: f64,
        cost_out: f64,
    ) -> Model {
        let mut inputs = vec!["text"];
        if vision {
            inputs.push("image");
        }
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "api": "openai-completions",
            "provider": provider,
            "baseUrl": "http://localhost:9",
            "reasoning": reasoning,
            "input": inputs,
            "cost": {
                "input": cost_in,
                "output": cost_out,
                "cacheRead": 0.0,
                "cacheWrite": 0.0
            },
            "contextWindow": context_window,
            "maxTokens": 8192
        }))
        .unwrap()
    }

    fn sample_candidates() -> Vec<RoutableCandidate> {
        vec![
            RoutableCandidate {
                tier: SubagentTier::High,
                model: sample_model(
                    "anthropic",
                    "claude-opus-4-6",
                    true,
                    true,
                    200_000,
                    15.0,
                    75.0,
                ),
                scores: Some(ModelBenchmarkScores {
                    eci: Some(142.3),
                    coding: Some(81.4),
                    reasoning: Some(79.2),
                    agentic: Some(74.8),
                    knowledge: Some(86.1),
                }),
            },
            RoutableCandidate {
                tier: SubagentTier::Mid,
                model: sample_model(
                    "anthropic",
                    "claude-sonnet-4-6",
                    true,
                    true,
                    200_000,
                    3.0,
                    15.0,
                ),
                scores: Some(ModelBenchmarkScores {
                    eci: Some(134.0),
                    coding: Some(77.5),
                    reasoning: None,
                    agentic: Some(71.0),
                    knowledge: None,
                }),
            },
            RoutableCandidate {
                tier: SubagentTier::Low,
                model: sample_model(
                    "google",
                    "gemini-2.5-flash",
                    false,
                    true,
                    1_000_000,
                    0.15,
                    0.6,
                ),
                scores: None,
            },
        ]
    }

    #[test]
    fn settings_subagent_routing_round_trip_defaults_and_clamping() {
        let json_str = r#"{
            "subagentRouting": {
                "enabled": true,
                "routerModel": "typesafe/jev-latest",
                "timeoutMs": 4500,
                "tiers": {
                    "high": ["anthropic/claude-opus-4-6"],
                    "mid": ["anthropic/claude-sonnet-4-6", "openai/gpt-5.4"],
                    "low": ["google/gemini-2.5-flash"]
                }
            }
        }"#;
        let parsed: Settings = serde_json::from_str(json_str).unwrap();
        let routing = parsed.subagent_routing.clone().expect("routing present");
        assert!(routing.enabled);
        assert_eq!(routing.router_model.as_deref(), Some("typesafe/jev-latest"));
        assert_eq!(routing.timeout_ms, Some(4500));
        assert_eq!(routing.effective_timeout_ms(), 4500);
        assert_eq!(routing.tiers.high, vec!["anthropic/claude-opus-4-6"]);
        assert_eq!(
            routing.tiers.mid,
            vec!["anthropic/claude-sonnet-4-6", "openai/gpt-5.4"]
        );
        assert_eq!(routing.tiers.low, vec!["google/gemini-2.5-flash"]);

        // Round-trip serialization preserves fields cleanly.
        let serialized = serde_json::to_string(&parsed).unwrap();
        let reparsed: Settings = serde_json::from_str(&serialized).unwrap();
        assert_eq!(reparsed.subagent_routing, parsed.subagent_routing);

        // Disabled & defaults & timeout clamping.
        let minimal: Settings = serde_json::from_str(r#"{"subagentRouting":{}}"#).unwrap();
        let def = minimal.subagent_routing.expect("empty object loads");
        assert!(!def.enabled);
        assert_eq!(def.router_model, None);
        assert_eq!(def.timeout_ms, None);
        assert_eq!(
            def.effective_timeout_ms(),
            DEFAULT_SUBAGENT_ROUTING_TIMEOUT_MS
        );
        assert_eq!(def.tiers.high, Vec::<String>::new());

        let too_low = SubagentRoutingSettings {
            timeout_ms: Some(10),
            ..Default::default()
        };
        assert_eq!(
            too_low.effective_timeout_ms(),
            MIN_SUBAGENT_ROUTING_TIMEOUT_MS
        );

        let too_high = SubagentRoutingSettings {
            timeout_ms: Some(99_999),
            ..Default::default()
        };
        assert_eq!(
            too_high.effective_timeout_ms(),
            MAX_SUBAGENT_ROUTING_TIMEOUT_MS
        );

        // Unset `subagentRouting` is omitted on serialize.
        let unset = Settings::default();
        let unset_val = serde_json::to_value(&unset).unwrap();
        assert!(unset_val.get("subagentRouting").is_none());
    }

    #[test]
    fn settings_manager_exposes_and_merges_subagent_routing() {
        let dir = tempfile::tempdir().unwrap();
        let agent_dir = dir.path().join("agent");
        let project_cwd = dir.path().join("project");
        fs::create_dir_all(&agent_dir).unwrap();
        fs::create_dir_all(project_cwd.join(".prime/agent")).unwrap();
        fs::write(
            agent_dir.join("settings.json"),
            r#"{
                "subagentRouting": {
                    "enabled": true,
                    "routerModel": "openai/gpt-5-mini",
                    "tiers": { "high": ["anthropic/claude-opus-4-6"] }
                }
            }"#,
        )
        .unwrap();
        // Project settings without subagentRouting must preserve global subagentRouting.
        fs::write(
            project_cwd.join(".prime/agent/settings.json"),
            r#"{"theme": "dark"}"#,
        )
        .unwrap();

        let mgr = SettingsManager::create(&project_cwd, &agent_dir);
        let routing = mgr.get_subagent_routing().expect("preserved from global");
        assert!(routing.enabled);
        assert_eq!(routing.router_model.as_deref(), Some("openai/gpt-5-mini"));
        assert_eq!(routing.tiers.high, vec!["anthropic/claude-opus-4-6"]);
    }

    #[test]
    fn benchmarks_lookup_exact_alias_date_strip_cache_and_corrupt_degradation() {
        let dir = tempfile::tempdir().unwrap();
        let bench_path = dir.path().join(MODEL_BENCHMARKS_FILENAME);

        // Missing file -> empty snapshot without error.
        let missing = load_benchmarks_cached(dir.path());
        assert!(missing.models.is_empty());

        // Valid benchmark file.
        let v1 = r#"{
            "schemaVersion": 1,
            "updatedAt": "2026-12-20T00:00:00Z",
            "models": {
                "anthropic/claude-opus-4-6": {
                    "eci": 142.3,
                    "coding": 81.4,
                    "reasoning": 79.2,
                    "agentic": 74.8,
                    "knowledge": 86.1
                }
            },
            "aliases": {
                "claude-opus-4-6": "anthropic/claude-opus-4-6"
            }
        }"#;
        fs::write(&bench_path, v1).unwrap();
        let snap1 = load_benchmarks_cached(dir.path());
        assert_eq!(snap1.schema_version, 1);

        // Exact key lookup.
        let exact = snap1
            .lookup("anthropic/claude-opus-4-6")
            .expect("exact hit");
        assert_eq!(exact.eci, Some(142.3));
        assert_eq!(exact.coding, Some(81.4));

        // Alias lookup (different provider, matching bare id).
        let aliased = snap1
            .lookup("prime-inference/claude-opus-4-6")
            .expect("alias hit");
        assert_eq!(aliased.eci, Some(142.3));

        // Date-stripped lookup: -YYYYMMDD and -YYYY-MM-DD.
        let dated_compact = snap1
            .lookup("anthropic/claude-opus-4-6-20260205")
            .expect("YYYYMMDD hit");
        assert_eq!(dated_compact.agentic, Some(74.8));

        let dated_dashed = snap1
            .lookup("prime-inference/claude-opus-4-6-2026-02-05")
            .expect("YYYY-MM-DD hit");
        assert_eq!(dated_dashed.knowledge, Some(86.1));

        // Repeated read hits the stat cache (same Arc pointer).
        let snap1_again = load_benchmarks_cached(dir.path());
        assert!(Arc::ptr_eq(&snap1, &snap1_again));

        // Updating file content (changing length) invalidates stat cache.
        let v2 = r#"{
            "schemaVersion": 1,
            "updatedAt": "2026-12-21T00:00:00Z",
            "models": {
                "anthropic/claude-opus-4-6": { "eci": 150.5, "coding": 90.0 }
            },
            "aliases": {}
        }"#;
        fs::write(&bench_path, v2).unwrap();
        let snap2 = load_benchmarks_cached(dir.path());
        assert!(!Arc::ptr_eq(&snap1, &snap2));
        assert_eq!(
            snap2.lookup("anthropic/claude-opus-4-6").unwrap().eci,
            Some(150.5)
        );

        // Corrupt JSON degrades gracefully to empty snapshot.
        fs::write(&bench_path, "{ not valid json !!!").unwrap();
        let corrupt = load_benchmarks_cached(dir.path());
        assert!(corrupt.models.is_empty());
        assert!(corrupt.lookup("anthropic/claude-opus-4-6").is_none());
    }

    #[test]
    fn compact_prompt_formatting_includes_catalog_facts_and_benchmarks() {
        let candidates = sample_candidates();
        let long_task = "x".repeat(3_500);
        let prompt = build_routing_prompt(&long_task, &candidates);

        assert!(prompt.contains("[HIGH]"));
        assert!(prompt.contains("[MID]"));
        assert!(prompt.contains("[LOW]"));
        assert!(prompt.contains(
            "- anthropic/claude-opus-4-6 | ctx=200k vision=yes reasoning=yes cost=$15.00/$75.00/1M | eci=142.3 coding=81.4 reasoning=79.2 agentic=74.8 knowledge=86.1"
        ));
        assert!(prompt.contains(
            "- anthropic/claude-sonnet-4-6 | ctx=200k vision=yes reasoning=yes cost=$3.00/$15.00/1M | eci=134.0 coding=77.5 agentic=71.0"
        ));
        assert!(prompt.contains(
            "- google/gemini-2.5-flash | ctx=1M vision=yes reasoning=no cost=$0.15/$0.60/1M"
        ));
        // Long prompt was safely truncated.
        assert!(prompt.contains("..."));
        assert!(prompt.len() < 4_200);
    }

    #[test]
    fn parse_route_decision_validates_models_tier_fallback_and_rejections() {
        let candidates = sample_candidates();

        // Valid exact model (even wrapped in markdown fence).
        let ok = parse_route_decision(
            "```json\n{\"tier\":\"high\",\"model\":\"anthropic/claude-opus-4-6\",\"reason\":\"deep architecture debugging\"}\n```",
            &candidates,
        )
        .expect("valid route");
        assert_eq!(ok.tier, SubagentTier::High);
        assert_eq!(ok.model.id, "claude-opus-4-6");
        assert_eq!(ok.reason.as_deref(), Some("deep architecture debugging"));

        // Case-insensitive bare model id match.
        let bare = parse_route_decision(
            r#"{"tier":"low","model":"GEMINI-2.5-FLASH","reason":"simple formatting"}"#,
            &candidates,
        )
        .expect("bare id route");
        assert_eq!(bare.tier, SubagentTier::Low);
        assert_eq!(bare.model.id, "gemini-2.5-flash");

        // Invalid / out-of-allowlist model with valid non-empty tier falls back to tier's first candidate.
        let fallback = parse_route_decision(
            r#"{"tier":"mid","model":"evil/not-configured","reason":"hallucinated model"}"#,
            &candidates,
        )
        .expect("tier fallback");
        assert_eq!(fallback.tier, SubagentTier::Mid);
        assert_eq!(fallback.model.id, "claude-sonnet-4-6");

        // Out-of-allowlist model with no valid tier is rejected cleanly -> None.
        assert!(parse_route_decision(
            r#"{"tier":"ultra","model":"evil/not-configured"}"#,
            &candidates,
        )
        .is_none());
        assert!(parse_route_decision(r#"{"model":"evil/not-configured"}"#, &candidates,).is_none());

        // Completely invalid JSON -> None.
        assert!(parse_route_decision("not json at all", &candidates).is_none());
        assert!(parse_route_decision("", &candidates).is_none());
    }

    #[test]
    fn collect_routable_candidates_filters_out_of_allowlist_and_unauthenticated() {
        let searchable = vec![
            sample_model(
                "anthropic",
                "claude-opus-4-6",
                true,
                true,
                200_000,
                15.0,
                75.0,
            ),
            sample_model(
                "google",
                "gemini-2.5-flash",
                false,
                true,
                1_000_000,
                0.15,
                0.6,
            ),
        ];
        let tiers = SubagentRoutingTiers {
            high: vec![
                "anthropic/claude-opus-4-6".to_string(),
                "openai/unauthenticated-model".to_string(),
            ],
            mid: vec![],
            low: vec!["google/gemini-2.5-flash".to_string()],
        };
        let allowlist = vec!["anthropic/*".to_string()];
        let candidates = collect_routable_candidates(
            &tiers,
            &searchable,
            Some(&allowlist),
            &BenchmarkSnapshot::default(),
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].selector(), "anthropic/claude-opus-4-6");
    }

    #[test]
    fn typesafe_request_body_and_response_parsing() {
        let mut candidates = sample_candidates();
        candidates.push(RoutableCandidate {
            tier: SubagentTier::Mid,
            model: sample_model("google", "gemini-4-carbon", true, true, 1_000_000, 1.0, 6.0),
            scores: Some(ModelBenchmarkScores {
                eci: Some(169.6),
                coding: Some(67.2),
                reasoning: Some(84.4),
                agentic: Some(62.0),
                knowledge: Some(88.2),
            }),
        });
        let body = build_typesafe_route_request_body(
            "typesafe/jev-1.16",
            "Refactor the daemon auth refresh loop and add regression tests",
            &candidates,
        );
        assert_eq!(body["model"], "typesafe/jev-1.16");
        assert_eq!(
            body["state"],
            "Refactor the daemon auth refresh loop and add regression tests"
        );
        assert_eq!(body["questions"]["tier"]["type"], "choice");
        let tier_criteria = body["questions"]["tier"]["criteria"].as_object().unwrap();
        assert_eq!(tier_criteria.len(), 3);
        assert!(tier_criteria.contains_key("low"));
        assert!(tier_criteria.contains_key("mid"));
        assert!(tier_criteria.contains_key("high"));
        assert!(body["questions"].get("pick_mid").is_some());
        assert!(body["questions"].get("pick_high").is_none());
        assert!(body["questions"].get("pick_low").is_none());
        let mid_criteria = body["questions"]["pick_mid"]["criteria"]
            .as_object()
            .unwrap();
        assert_eq!(mid_criteria.len(), 2);
        assert!(mid_criteria["google/gemini-4-carbon"]
            .as_str()
            .unwrap()
            .contains("eci=169.6"));

        let decision = parse_typesafe_route_response(
            r#"{"answers":{"tier":{"choice":"mid","confidence":0.94},"pick_mid":{"choice":"google/gemini-4-carbon","confidence":0.88}}}"#,
            &candidates,
        )
        .expect("valid two-stage choice");
        assert_eq!(decision.tier, SubagentTier::Mid);
        assert_eq!(decision.model.provider, "google");
        assert_eq!(decision.model.id, "gemini-4-carbon");

        let decision_low = parse_typesafe_route_response(
            r#"{"answers":{"tier":{"choice":"low","confidence":0.97}}}"#,
            &candidates,
        )
        .expect("sole low candidate");
        assert_eq!(decision_low.tier, SubagentTier::Low);
        assert_eq!(decision_low.model.id, "gemini-2.5-flash");

        let decision_str = parse_typesafe_route_response(
            r#"{"answers":{"route":"google/gemini-2.5-flash"}}"#,
            &candidates,
        )
        .expect("string route fallback");
        assert_eq!(decision_str.tier, SubagentTier::Low);
        assert_eq!(decision_str.model.id, "gemini-2.5-flash");

        assert!(parse_typesafe_route_response(
            r#"{"answers":{"route":{"choice":"openai/not-in-pool"}}}"#,
            &candidates,
        )
        .is_none());
        assert!(parse_typesafe_route_response("not json", &candidates).is_none());
    }

    #[test]
    fn benchmarks_lookup_matches_fireworks_p_decimals_and_gemini_generation_slugs() {
        let mut snap = BenchmarkSnapshot::default();
        snap.models.insert(
            "deepseek/deepseek-v4.1-flash-1214".into(),
            ModelBenchmarkScores {
                eci: None,
                coding: Some(67.3),
                reasoning: Some(91.1),
                agentic: Some(45.8),
                knowledge: None,
            },
        );
        snap.models.insert(
            "zhipuai/glm-5.3".into(),
            ModelBenchmarkScores {
                eci: Some(156.8),
                coding: Some(45.1),
                reasoning: Some(56.3),
                agentic: Some(56.6),
                knowledge: Some(66.3),
            },
        );
        snap.models.insert(
            "google/gemini-helium".into(),
            ModelBenchmarkScores {
                eci: Some(166.7),
                coding: Some(73.8),
                reasoning: Some(86.9),
                agentic: Some(72.0),
                knowledge: Some(76.3),
            },
        );
        let ds = snap
            .lookup("fireworks/accounts/fireworks/models/deepseek-v4p1-flash-1214")
            .expect("deepseek fireworks p-decimal match");
        assert_eq!(ds.coding, Some(67.3));
        let glm = snap
            .lookup("fireworks/accounts/fireworks/models/glm-5p3")
            .expect("glm fireworks p-decimal match");
        assert_eq!(glm.eci, Some(156.8));
        let hel = snap
            .lookup("google/gemini-4-helium")
            .expect("gemini generation-stripped match");
        assert_eq!(hel.eci, Some(166.7));
    }

    #[tokio::test]
    async fn typesafe_endpoint_end_to_end_and_fail_open() {
        let candidates = sample_candidates();
        let mut report = SubagentRouteReport::default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = socket.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            assert!(req.starts_with("POST /v1/systemone HTTP/1.1"));
            assert!(req
                .to_ascii_lowercase()
                .contains("authorization: bearer ts-test-key"));
            let resp_body = r#"{"usage":{"input_tokens":12,"output_tokens":0},"answers":{"route":{"choice":"anthropic/claude-opus-4-6","confidence":0.95}}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
        });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        let decision = route_via_typesafe_endpoint(
            &format!("http://{addr}"),
            "ts-test-key",
            "jev-1.16.0",
            "Design the distributed lock protocol",
            &candidates,
            deadline,
            &mut report,
        )
        .await
        .expect("end-to-end typesafe route");
        server.await.unwrap();

        assert_eq!(decision.tier, SubagentTier::High);
        assert_eq!(decision.model.id, "claude-opus-4-6");
        assert_eq!(report.fallback, None);
        assert_eq!(report.router_input_tokens, Some(12));
        assert_eq!(report.router_output_tokens, Some(0));
        assert_eq!(report.router_cost_usd, None);

        // The caller distinguishes an unavailable provider from an exhausted budget.
        let fail_open = route_via_typesafe_endpoint(
            "http://127.0.0.1:1",
            "ts-test-key",
            "jev-latest",
            "any task",
            &candidates,
            tokio::time::Instant::now() + Duration::from_millis(500),
            &mut report,
        )
        .await;
        assert_eq!(fail_open.unwrap_err(), Fallback::RequestFailed);

        let expired = route_via_typesafe_endpoint(
            "http://127.0.0.1:1",
            "ts-test-key",
            "jev-latest",
            "any task",
            &candidates,
            tokio::time::Instant::now(),
            &mut report,
        )
        .await;
        assert_eq!(expired.unwrap_err(), Fallback::Timeout);
    }

    #[test]
    fn diagnostics_distinguish_a_tier_default_from_a_single_valid_candidate() {
        let mut candidates = sample_candidates();
        let mut another = candidates[2].clone();
        another.tier = SubagentTier::Mid;
        candidates.push(another);
        let mut report = SubagentRouteReport::default();
        parse_typesafe_reply(r#"{"answers":{"tier":"high"}}"#, &candidates, &mut report)
            .expect("sole high candidate");
        assert_eq!(report.fallback, None);
        let decision = parse_typesafe_reply(
            r#"{"answers":{"tier":"mid","pick_mid":"unknown"}}"#,
            &candidates,
            &mut report,
        )
        .expect("bad pick falls back within the chosen tier");
        assert_eq!(decision.model.id, "claude-sonnet-4-6");
        assert_eq!(report.fallback, Some(Fallback::FirstCandidate));
        assert!(diagnostic_selector("custom/https://user:pass@host").is_none());
        assert!(diagnostic_selector("custom/sk-secret").is_none());
    }

    #[test]
    fn openrouter_decisions_prefix_and_url_normalize_cleanly() {
        assert_eq!(
            strip_openrouter_decision_prefix("openrouter/typesafe/jev-1.16"),
            Some("typesafe/jev-1.16")
        );
        assert_eq!(
            strip_openrouter_decision_prefix("openrouter/typesafe/jev-1.14"),
            Some("typesafe/jev-1.14")
        );
        assert_eq!(
            strip_openrouter_decision_prefix("openrouter/typesafe/jev-router"),
            None
        );
        assert_eq!(
            strip_openrouter_decision_prefix("openrouter/anthropic/claude-haiku-5.5"),
            None
        );
        assert_eq!(
            openrouter_decisions_url("https://openrouter.ai"),
            "https://openrouter.ai/api/v1/decisions"
        );
        assert_eq!(
            openrouter_decisions_url("https://openrouter.ai/api/v1/decisions/"),
            "https://openrouter.ai/api/v1/decisions"
        );
    }
}
