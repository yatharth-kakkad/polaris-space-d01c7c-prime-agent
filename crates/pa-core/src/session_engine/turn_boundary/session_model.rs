//! Native turn-boundary session model control: `rlm.session.get_model` and
//! `rlm.session.set_model`, reached by the kernel's `rlm.session` namespace
//! through `rlm.host_request`.
//!
//! - `rlm.session.get_model` is read-only and works in both coordinator
//!   (depth 0) and child sessions.
//! - `rlm.session.set_model` is coordinator-only (depth 0), validates targets
//!   against the live model catalog immediately, dynamically clamps thinking
//!   levels via [`pa_types::ai::clamp_thinking_level`] with zero hardcoded
//!   model names, applies immediately when idle, and schedules atomically onto
//!   the turn-boundary queue (merging multiple calls cleanly) when mid-turn.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use pa_types::ai::{
    clamp_thinking_level, get_supported_thinking_levels, thinking_level_from_str, Model,
    ModelThinkingLevel, ServiceTier,
};
use serde_json::{json, Map, Value};

use crate::kernel::rlm_runtime::{find_rlm_model_matches, RlmModelInfo};
use crate::kernel::shared::{host_handler, HostRequestHandlers};
use crate::models::{model_allowed, ModelAllowlistRefusal, ModelRegistry};

use super::super::provider_adapter::{json_round_trip, map_thinking_level, model_thinking_level};
use super::{ModelInfo, TurnBoundaryRequests};

const MODEL_ERROR_SUGGESTION_LIMIT: usize = 3;
const THINKING_LEVEL_LIST: &str = "off, minimal, low, medium, high, xhigh, max";
const SERVICE_TIER_LIST: &str = "auto, default, flex, scale, priority";

/// One pending session-model host call.
pub type SessionModelHostFuture<T> = Pin<Box<dyn Future<Output = anyhow::Result<T>> + Send>>;

/// Requested transition for the session's subagent default model override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentModelChange {
    /// Clear the override so spawned children inherit the session model.
    Clear,
    /// Pin the override to a resolved `provider/model-id` selector.
    Set(String),
}

impl SubagentModelChange {
    /// Convert into the stored `Option<String>` override (`None` for [`Self::Clear`]).
    #[must_use]
    pub fn into_option(self) -> Option<String> {
        match self {
            Self::Clear => None,
            Self::Set(selector) => Some(selector),
        }
    }
}

/// A scheduled session model / thinking / subagent / service-tier update
/// (`rlm.session.set_model`). Multiple calls in the same turn merge cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PendingModelChange {
    /// Resolved `(provider, model_id)` pair when a model switch was requested.
    pub model: Option<(String, String)>,
    /// Requested (and dynamically clamped to the target model) thinking level.
    pub thinking: Option<ModelThinkingLevel>,
    /// Subagent model override transition (`None` leaves it unchanged).
    pub subagent_model: Option<SubagentModelChange>,
    /// Session recursion max depth (`rlm_max_depth`).
    pub subagent_depth: Option<u64>,
    /// Requested service tier.
    pub service_tier: Option<ServiceTier>,
}

impl PendingModelChange {
    /// Whether no fields are scheduled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.thinking.is_none()
            && self.subagent_model.is_none()
            && self.subagent_depth.is_none()
            && self.service_tier.is_none()
    }

    /// Merge `incoming` onto `self`: every present field in `incoming` wins;
    /// absent fields preserve what was already scheduled.
    pub fn merge(&mut self, incoming: Self) {
        if incoming.model.is_some() {
            self.model = incoming.model;
        }
        if incoming.thinking.is_some() {
            self.thinking = incoming.thinking;
        }
        if incoming.subagent_model.is_some() {
            self.subagent_model = incoming.subagent_model;
        }
        if incoming.subagent_depth.is_some() {
            self.subagent_depth = incoming.subagent_depth;
        }
        if incoming.service_tier.is_some() {
            self.service_tier = incoming.service_tier;
        }
    }

    /// Serialize the scheduled fields into the wire `pending` JSON object.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        if let Some((provider, model_id)) = &self.model {
            map.insert("model".to_string(), json!(format!("{provider}/{model_id}")));
            map.insert("provider".to_string(), json!(provider));
            map.insert("model_id".to_string(), json!(model_id));
        }
        if let Some(thinking) = self.thinking {
            map.insert("thinking".to_string(), json!(thinking.wire_name()));
        }
        if let Some(subagent_model) = &self.subagent_model {
            let value = match subagent_model {
                SubagentModelChange::Clear => Value::Null,
                SubagentModelChange::Set(selector) => json!(selector),
            };
            map.insert("subagent_model".to_string(), value);
        }
        if let Some(depth) = self.subagent_depth {
            map.insert("subagent_depth".to_string(), json!(depth));
        }
        if let Some(tier) = self.service_tier {
            map.insert(
                "service_tier".to_string(),
                json!(service_tier_wire_name(tier)),
            );
        }
        Value::Object(map)
    }
}

/// Live session model & delegation state read from the host (or local runtime).
#[derive(Debug, Clone)]
pub struct SessionModelState {
    pub current_model: Option<Model>,
    pub provider: String,
    pub model_id: String,
    pub model_name: String,
    pub thinking: ModelThinkingLevel,
    pub available_thinking_levels: Vec<String>,
    pub subagent_model: Option<String>,
    pub subagent_depth: u64,
    pub service_tier: ServiceTier,
    pub busy: bool,
}

impl SessionModelState {
    /// Project the live state plus any scheduled turn-boundary change into the
    /// `rlm.session.get_model` wire snapshot.
    #[must_use]
    pub fn to_snapshot(&self, pending: Option<&PendingModelChange>) -> SessionModelSnapshot {
        let model = if self.provider.is_empty() {
            self.model_id.clone()
        } else {
            format!("{}/{}", self.provider, self.model_id)
        };
        let model_name = if self.model_name.is_empty() {
            self.model_id.clone()
        } else {
            self.model_name.clone()
        };
        SessionModelSnapshot {
            model,
            provider: self.provider.clone(),
            model_id: self.model_id.clone(),
            model_name,
            thinking: self.thinking.wire_name().to_string(),
            available_thinking_levels: self.available_thinking_levels.clone(),
            subagent_model: self.subagent_model.clone(),
            subagent_depth: self.subagent_depth,
            service_tier: service_tier_wire_name(self.service_tier).to_string(),
            busy: self.busy,
            pending: pending
                .filter(|change| !change.is_empty())
                .map(PendingModelChange::to_json),
        }
    }
}

/// Wire snapshot returned by `rlm.session.get_model()` and embedded as
/// `current` in `rlm.session.set_model()`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SessionModelSnapshot {
    pub model: String,
    pub provider: String,
    pub model_id: String,
    pub model_name: String,
    pub thinking: String,
    pub available_thinking_levels: Vec<String>,
    pub subagent_model: Option<String>,
    pub subagent_depth: u64,
    pub service_tier: String,
    pub busy: bool,
    pub pending: Option<Value>,
}

/// Embedding-supplied bridge for `rlm.session.get_model` /
/// `rlm.session.set_model`.
///
/// Daemon workers supply an implementation backed by `AgentSessionEngine`,
/// `SessionCore`, and the event pump so reads reflect authoritative live
/// daemon state and immediate idle mutations persist durable rows and emit
/// standard daemon events (`model_changed`, `thinking_level_changed`,
/// `service_tier_changed`, `session_state`) plus roster deltas. Standalone
/// `pa-core` sessions omit this bridge and manage local state directly.
pub trait SessionModelHost: Send + Sync {
    /// Snapshot the authoritative live session model state (without `pending`).
    fn snapshot(&self) -> SessionModelHostFuture<SessionModelState>;

    /// Apply a validated [`PendingModelChange`] immediately while the session
    /// is idle and return the updated live state.
    fn apply_immediately(
        &self,
        change: PendingModelChange,
    ) -> SessionModelHostFuture<SessionModelState>;
}

/// Registration-time configuration for `rlm.session.get_model` /
/// `rlm.session.set_model`.
#[derive(Debug, Clone)]
pub struct SessionModelConfig {
    pub rlm_depth: u32,
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub initial_subagent_model: Option<String>,
    pub initial_subagent_depth: u64,
    pub initial_service_tier: ServiceTier,
}

/// Local fallback state for standalone `pa-core` sessions without a daemon
/// [`SessionModelHost`].
#[derive(Debug, Clone)]
pub(super) struct LocalSessionModelState {
    pub(super) subagent_model: Option<String>,
    pub(super) subagent_depth: u64,
    pub(super) service_tier: ServiceTier,
}

impl Default for LocalSessionModelState {
    fn default() -> Self {
        Self {
            subagent_model: None,
            subagent_depth: u64::from(super::super::rlm_host::DEFAULT_RLM_MAX_DEPTH),
            service_tier: ServiceTier::Auto,
        }
    }
}

/// Wire name for [`ServiceTier`].
#[must_use]
pub fn service_tier_wire_name(tier: ServiceTier) -> &'static str {
    match tier {
        ServiceTier::Auto => "auto",
        ServiceTier::Default => "default",
        ServiceTier::Flex => "flex",
        ServiceTier::Scale => "scale",
        ServiceTier::Priority => "priority",
    }
}

/// Parse a service tier wire name (`auto`, `default`, `flex`, `scale`, `priority`).
#[must_use]
pub fn service_tier_from_str(name: &str) -> Option<ServiceTier> {
    match name {
        "auto" => Some(ServiceTier::Auto),
        "default" => Some(ServiceTier::Default),
        "flex" => Some(ServiceTier::Flex),
        "scale" => Some(ServiceTier::Scale),
        "priority" => Some(ServiceTier::Priority),
        _ => None,
    }
}

/// Dynamically clamp a requested thinking level against `model`'s declared
/// supported thinking levels using [`pa_types::ai::clamp_thinking_level`]
/// (zero hardcoded model names). Returns the effective level and an
/// explanatory note whenever clamping occurred.
#[must_use]
pub fn clamp_thinking_with_note(
    model: &Model,
    requested: ModelThinkingLevel,
) -> (ModelThinkingLevel, Option<String>) {
    let clamped = clamp_thinking_level(model, requested);
    if clamped == requested {
        return (clamped, None);
    }
    let supported = get_supported_thinking_levels(model)
        .into_iter()
        .map(ModelThinkingLevel::wire_name)
        .collect::<Vec<_>>()
        .join(", ");
    let note = format!(
        "Thinking level \"{}\" is not supported by \"{}/{}\" (supported: {}); clamped to \"{}\".",
        requested.wire_name(),
        model.provider,
        model.id,
        supported,
        clamped.wire_name(),
    );
    (clamped, Some(note))
}

/// Resolve a model selector (`provider/model-id` or unique short model id)
/// against the live credential-backed model catalog and enforce the
/// `allowedModels` allowlist.
///
/// # Errors
///
/// Returns an error when the model is unknown, its provider is unauthenticated,
/// or it is refused by `allowedModels`.
pub fn resolve_catalog_model(
    agent_dir: &Path,
    cwd: &Path,
    reference: &str,
) -> anyhow::Result<Model> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        anyhow::bail!("model must be a non-empty string");
    }
    let normalized = trimmed.to_lowercase();
    let auth = crate::auth::AuthStorage::create(agent_dir);
    let registry = ModelRegistry::create(auth, agent_dir.join("models.json"));
    let searchable = registry.get_rlm_searchable_models();

    let resolved = searchable
        .iter()
        .find(|model| format!("{}/{}", model.provider, model.id).to_lowercase() == normalized)
        .copied()
        .or_else(|| {
            let short_matches: Vec<&Model> = searchable
                .iter()
                .copied()
                .filter(|model| model.id.to_lowercase() == normalized)
                .collect();
            (short_matches.len() == 1).then(|| short_matches[0])
        })
        .cloned();

    let model = match resolved {
        Some(model) => model,
        None => {
            if let Some((provider, model_id)) = trimmed.split_once('/') {
                match registry.resolve_set_model_selection(provider, model_id) {
                    Ok(model) => model.clone(),
                    Err(error) => {
                        let candidates = rlm_model_infos(&searchable);
                        let close_matches = find_rlm_model_matches(
                            trimmed,
                            &candidates,
                            MODEL_ERROR_SUGGESTION_LIMIT,
                        );
                        if close_matches.is_empty()
                            || matches!(
                                error,
                                crate::models::SetModelSelectionError::ProviderUnauthenticated { .. }
                            )
                        {
                            return Err(anyhow::Error::new(error));
                        }
                        let selectors = close_matches
                            .iter()
                            .map(|item| format!("\"{}\"", item.selector))
                            .collect::<Vec<_>>()
                            .join(", ");
                        anyhow::bail!("{error}; close matches: {selectors}");
                    }
                }
            } else {
                let candidates = rlm_model_infos(&searchable);
                let close_matches =
                    find_rlm_model_matches(trimmed, &candidates, MODEL_ERROR_SUGGESTION_LIMIT);
                if close_matches.is_empty() {
                    anyhow::bail!(
                        "Model not found: {trimmed}. Use \"provider/model-id\" (call rlm.find_models() to list available models)."
                    );
                }
                let selectors = close_matches
                    .iter()
                    .map(|item| format!("\"{}\"", item.selector))
                    .collect::<Vec<_>>()
                    .join(", ");
                anyhow::bail!("Model not found: {trimmed}; close matches: {selectors}");
            }
        }
    };

    let settings = crate::settings::SettingsManager::create(cwd, agent_dir);
    if let Some(allowed) = settings.get_allowed_models() {
        let selector = format!("{}/{}", model.provider, model.id);
        if !model_allowed(&selector, &allowed) {
            return Err(anyhow::Error::new(ModelAllowlistRefusal { selector }));
        }
    }

    Ok(model)
}

fn rlm_model_infos(models: &[&Model]) -> Vec<RlmModelInfo> {
    models
        .iter()
        .map(|model| RlmModelInfo {
            provider: model.provider.clone(),
            id: model.id.clone(),
            name: if model.name.is_empty() {
                model.id.clone()
            } else {
                model.name.clone()
            },
        })
        .collect()
}

/// Look up a full [`Model`] definition for clamping/capabilities: prefers the
/// in-memory `fallback` when its `(provider, id)` matches, else checks the
/// registry catalog.
pub(super) fn lookup_model_for_capabilities(
    agent_dir: &Path,
    provider: &str,
    model_id: &str,
    fallback: Option<&Model>,
) -> Option<Model> {
    if let Some(model) = fallback {
        if model.provider == provider && model.id == model_id {
            return Some(model.clone());
        }
    }
    let auth = crate::auth::AuthStorage::create(agent_dir);
    let registry = ModelRegistry::create(auth, agent_dir.join("models.json"));
    registry
        .get_all()
        .iter()
        .find(|model| model.provider == provider && model.id == model_id)
        .cloned()
}

struct ParsedSetModelRequest {
    model: Option<String>,
    thinking: Option<ModelThinkingLevel>,
    subagent_model: Option<SubagentModelChange>,
    subagent_depth: Option<u64>,
    service_tier: Option<ServiceTier>,
}

fn parse_set_model_request(data: &Value) -> anyhow::Result<ParsedSetModelRequest> {
    let record = data
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("rlm.session.set_model payload must be an object"))?;

    let model = match record.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                anyhow::bail!("rlm.session.set_model model must be a non-empty string");
            }
            Some(trimmed.to_string())
        }
        Some(_) => anyhow::bail!("rlm.session.set_model model must be a string"),
    };

    let thinking = match record.get("thinking") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let normalized = raw.trim().to_lowercase();
            let parsed = thinking_level_from_str(&normalized).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid thinking level \"{raw}\". Valid values: {THINKING_LEVEL_LIST}"
                )
            })?;
            Some(parsed)
        }
        Some(_) => anyhow::bail!("rlm.session.set_model thinking must be a string"),
    };

    let subagent_model = match record.get("subagent_model") {
        None => None,
        Some(Value::Null) => Some(SubagentModelChange::Clear),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || matches!(
                    trimmed.to_lowercase().as_str(),
                    "inherit" | "default" | "none"
                )
            {
                Some(SubagentModelChange::Clear)
            } else if trimmed.eq_ignore_ascii_case("auto") {
                Some(SubagentModelChange::Set("auto".to_string()))
            } else {
                Some(SubagentModelChange::Set(trimmed.to_string()))
            }
        }
        Some(_) => anyhow::bail!(
            "rlm.session.set_model subagent_model must be a \"provider/model\" string, \"auto\", \"inherit\", or null"
        ),
    };

    let subagent_depth = match record.get("subagent_depth") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let depth = value.as_u64().ok_or_else(|| {
                anyhow::anyhow!(
                    "rlm.session.set_model subagent_depth must be a non-negative integer"
                )
            })?;
            Some(depth)
        }
    };

    let service_tier = match record.get("service_tier") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let normalized = raw.trim().to_lowercase();
            let parsed = service_tier_from_str(&normalized).ok_or_else(|| {
                anyhow::anyhow!("Invalid service_tier \"{raw}\". Valid values: {SERVICE_TIER_LIST}")
            })?;
            Some(parsed)
        }
        Some(_) => anyhow::bail!("rlm.session.set_model service_tier must be a string"),
    };

    if model.is_none()
        && thinking.is_none()
        && subagent_model.is_none()
        && subagent_depth.is_none()
        && service_tier.is_none()
    {
        anyhow::bail!(
            "rlm.session.set_model requires at least one field: model, thinking, subagent_model, subagent_depth, or service_tier"
        );
    }

    Ok(ParsedSetModelRequest {
        model,
        thinking,
        subagent_model,
        subagent_depth,
        service_tier,
    })
}

impl TurnBoundaryRequests {
    /// Bind the daemon's [`SessionModelHost`] bridge (first bind wins).
    pub fn bind_session_model_host(&self, host: Arc<dyn SessionModelHost>) {
        let _ = self.session_model_host.set(host);
    }

    /// Update the cached full [`Model`] metadata for standalone sessions.
    pub fn set_full_model(&self, model: Option<Model>) {
        *self
            .full_model
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = model;
    }

    /// Read the cached full [`Model`] metadata if available.
    #[must_use]
    pub fn full_model(&self) -> Option<Model> {
        self.full_model
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Take the pending session model change (the turn boundary consumes it once).
    pub async fn take_model_change(&self) -> Option<PendingModelChange> {
        self.model_change.lock().await.take()
    }

    /// Whether a session model change is scheduled for turn end.
    pub async fn model_change_pending(&self) -> bool {
        self.model_change
            .lock()
            .await
            .as_ref()
            .is_some_and(|pending| !pending.is_empty())
    }

    /// Inspect the pending session model change without consuming it.
    pub async fn scheduled_model_change(&self) -> Option<PendingModelChange> {
        self.model_change.lock().await.clone()
    }

    /// Merge a validated [`PendingModelChange`] into the turn-boundary slot.
    pub async fn schedule_model_change(&self, incoming: PendingModelChange) -> PendingModelChange {
        let mut slot = self.model_change.lock().await;
        if let Some(existing) = slot.as_mut() {
            existing.merge(incoming);
            existing.clone()
        } else {
            *slot = Some(incoming.clone());
            incoming
        }
    }

    /// Read the live [`SessionModelState`] from the bound daemon host, or from
    /// the standalone `pa-core` runtime when no daemon host is installed.
    async fn read_session_model_state(
        &self,
        agent_dir: &Path,
    ) -> anyhow::Result<SessionModelState> {
        if let Some(host) = self.session_model_host.get() {
            return host.snapshot().await;
        }
        let Some(runtime) = self.bound() else {
            anyhow::bail!("session runtime is not yet bound");
        };
        let agent_state = runtime.agent.run_status().await;
        let local = self
            .local_model_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let thinking = model_thinking_level(agent_state.thinking_level);
        let fallback_full = self.full_model();
        let provider = if runtime.model_info.provider.is_empty() {
            agent_state.model.provider.clone()
        } else {
            runtime.model_info.provider.clone()
        };
        let model_id = if runtime.model_info.id.is_empty() {
            agent_state.model.id.clone()
        } else {
            runtime.model_info.id.clone()
        };
        let current_model = {
            let agent_dir = agent_dir.to_path_buf();
            let lookup_provider = provider.clone();
            let lookup_id = model_id.clone();
            tokio::task::spawn_blocking(move || {
                lookup_model_for_capabilities(
                    &agent_dir,
                    &lookup_provider,
                    &lookup_id,
                    fallback_full.as_ref(),
                )
            })
            .await
            .ok()
            .flatten()
        };
        let (model_name, available_thinking_levels) = match &current_model {
            Some(model) => (
                if model.name.is_empty() {
                    model.id.clone()
                } else {
                    model.name.clone()
                },
                get_supported_thinking_levels(model)
                    .into_iter()
                    .map(|level| level.wire_name().to_string())
                    .collect(),
            ),
            None => (
                if agent_state.model.name.is_empty() {
                    model_id.clone()
                } else {
                    agent_state.model.name.clone()
                },
                if agent_state.model.reasoning {
                    vec![
                        "off".to_string(),
                        "minimal".to_string(),
                        "low".to_string(),
                        "medium".to_string(),
                        "high".to_string(),
                    ]
                } else {
                    vec!["off".to_string()]
                },
            ),
        };
        Ok(SessionModelState {
            current_model,
            provider,
            model_id,
            model_name,
            thinking,
            available_thinking_levels,
            subagent_model: local.subagent_model,
            subagent_depth: local.subagent_depth,
            service_tier: local.service_tier,
            busy: agent_state.is_streaming,
        })
    }

    /// Apply a [`PendingModelChange`] directly to the standalone `pa-core`
    /// runtime (used when no daemon [`SessionModelHost`] is installed).
    pub(super) async fn apply_local_model_change(
        &self,
        agent_dir: &Path,
        cwd: &Path,
        change: PendingModelChange,
    ) -> anyhow::Result<SessionModelState> {
        let Some(runtime) = self.bound() else {
            anyhow::bail!("session runtime is not yet bound");
        };
        let resolved_model = if let Some((provider, model_id)) = &change.model {
            let selector = format!("{provider}/{model_id}");
            let agent_dir_owned = agent_dir.to_path_buf();
            let cwd_owned = cwd.to_path_buf();
            let model = tokio::task::spawn_blocking(move || {
                resolve_catalog_model(&agent_dir_owned, &cwd_owned, &selector)
            })
            .await??;
            Some(model)
        } else {
            None
        };

        if let Some(model) = &resolved_model {
            let current_thinking =
                model_thinking_level(runtime.agent.run_status().await.thinking_level);
            let desired_thinking = change.thinking.unwrap_or(current_thinking);
            let effective_thinking = clamp_thinking_level(model, desired_thinking);
            let wire_model: pa_agent::types::Model =
                json_round_trip(model).ok_or_else(|| anyhow::anyhow!("model conversion failed"))?;
            runtime
                .agent
                .set_model_and_thinking_level(wire_model, map_thinking_level(effective_thinking))
                .await;
            {
                let mut session = runtime.session.lock().await;
                let _ = session.append_model_change(&model.provider, &model.id);
                if effective_thinking != current_thinking {
                    let _ = session.append_thinking_level_change(effective_thinking.wire_name());
                }
            }
            let model_info = ModelInfo {
                id: model.id.clone(),
                provider: model.provider.clone(),
                input: model.input.clone(),
            };
            self.set_full_model(Some(model.clone()));
            self.rebind_model_facts(
                model_info,
                (model.context_window > 0).then_some(model.context_window),
            );
        } else if let Some(thinking) = change.thinking {
            let current_state = self.read_session_model_state(agent_dir).await?;
            let effective_thinking = match &current_state.current_model {
                Some(model) => clamp_thinking_level(model, thinking),
                None => thinking,
            };
            runtime
                .agent
                .set_thinking_level(map_thinking_level(effective_thinking))
                .await;
            if effective_thinking != current_state.thinking {
                let mut session = runtime.session.lock().await;
                let _ = session.append_thinking_level_change(effective_thinking.wire_name());
            }
        }

        {
            let mut local = self
                .local_model_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(subagent_model) = change.subagent_model {
                local.subagent_model = subagent_model.into_option();
            }
            if let Some(depth) = change.subagent_depth {
                local.subagent_depth = depth;
            }
            if let Some(tier) = change.service_tier {
                local.service_tier = tier;
            }
        }

        self.read_session_model_state(agent_dir).await
    }

    /// Register `rlm.session.get_model` and `rlm.session.set_model` on the
    /// session's kernel host-request handlers.
    pub fn register_session_model_handlers(
        self: &Arc<Self>,
        handlers: &mut HostRequestHandlers,
        config: SessionModelConfig,
    ) {
        {
            let mut local = self
                .local_model_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            local
                .subagent_model
                .clone_from(&config.initial_subagent_model);
            local.subagent_depth = config.initial_subagent_depth;
            local.service_tier = config.initial_service_tier;
        }
        let _ = self
            .session_model_paths
            .set((config.cwd.clone(), config.agent_dir.clone()));

        let requests = Arc::downgrade(self);
        let get_agent_dir = config.agent_dir.clone();
        handlers.register(
            "rlm.session.get_model",
            host_handler(move |_payload| {
                let requests = requests.clone();
                let agent_dir = get_agent_dir.clone();
                Box::pin(async move {
                    let Some(requests) = requests.upgrade() else {
                        return Err(anyhow::anyhow!(
                            "the session ended before the request could be served"
                        ));
                    };
                    let state = requests.read_session_model_state(&agent_dir).await?;
                    let pending = requests.scheduled_model_change().await;
                    let snapshot = state.to_snapshot(pending.as_ref());
                    Ok(serde_json::to_value(snapshot)?)
                })
            }),
        );

        let requests = Arc::downgrade(self);
        let set_config = config;
        handlers.register(
            "rlm.session.set_model",
            host_handler(move |payload| {
                let requests = requests.clone();
                let config = set_config.clone();
                Box::pin(async move {
                    let Some(requests) = requests.upgrade() else {
                        return Err(anyhow::anyhow!(
                            "the session ended before the request could be served"
                        ));
                    };
                    if config.rlm_depth > 0 {
                        anyhow::bail!(
                            "rlm.session.set_model is only available in the coordinator session (depth 0); child agents may only read rlm.session.get_model()."
                        );
                    }
                    let parsed = parse_set_model_request(&payload.data)?;

                    // Validate target model(s) immediately against the live catalog.
                    let resolved_model = if let Some(reference) = parsed.model {
                        let agent_dir = config.agent_dir.clone();
                        let cwd = config.cwd.clone();
                        let model = tokio::task::spawn_blocking(move || {
                            resolve_catalog_model(&agent_dir, &cwd, &reference)
                        })
                        .await??;
                        Some(model)
                    } else {
                        None
                    };

                    let resolved_subagent_model = match parsed.subagent_model {
                        None => None,
                        Some(SubagentModelChange::Clear) => Some(SubagentModelChange::Clear),
                        Some(SubagentModelChange::Set(reference))
                            if reference.eq_ignore_ascii_case("auto") =>
                        {
                            Some(SubagentModelChange::Set("auto".to_string()))
                        }
                        Some(SubagentModelChange::Set(reference)) => {
                            let agent_dir = config.agent_dir.clone();
                            let cwd = config.cwd.clone();
                            let model = tokio::task::spawn_blocking(move || {
                                resolve_catalog_model(&agent_dir, &cwd, &reference)
                            })
                            .await??;
                            Some(SubagentModelChange::Set(format!(
                                "{}/{}",
                                model.provider, model.id
                            )))
                        }
                    };

                    let state = requests.read_session_model_state(&config.agent_dir).await?;
                    let existing_pending = if state.busy {
                        requests.scheduled_model_change().await
                    } else {
                        None
                    };

                    // Determine the effective target model for dynamic thinking clamping:
                    // newly requested model > already-scheduled pending model > current model.
                    let target_model: Option<Model> = if let Some(model) = &resolved_model {
                        Some(model.clone())
                    } else if let Some((provider, model_id)) = existing_pending
                        .as_ref()
                        .and_then(|pending| pending.model.as_ref())
                    {
                        let agent_dir = config.agent_dir.clone();
                        let provider = provider.clone();
                        let model_id = model_id.clone();
                        tokio::task::spawn_blocking(move || {
                            lookup_model_for_capabilities(&agent_dir, &provider, &model_id, None)
                        })
                        .await?
                    } else {
                        state.current_model.clone()
                    };

                    // Dynamic thinking clamping:
                    // 1) Explicit `thinking=` clamps against the effective target model.
                    // 2) Switching `model=` without explicit `thinking=` re-clamps any
                    //    pending thinking (or the session's current thinking) when unsupported.
                    let mut notes: Vec<String> = Vec::new();
                    let clamped_thinking = if let Some(requested_thinking) = parsed.thinking {
                        match &target_model {
                            Some(model) => {
                                let (clamped, note) =
                                    clamp_thinking_with_note(model, requested_thinking);
                                if let Some(note) = note {
                                    notes.push(note);
                                }
                                Some(clamped)
                            }
                            None => Some(requested_thinking),
                        }
                    } else if let Some(new_model) = &resolved_model {
                        let base_thinking = existing_pending
                            .as_ref()
                            .and_then(|pending| pending.thinking)
                            .unwrap_or(state.thinking);
                        let (clamped, note) = clamp_thinking_with_note(new_model, base_thinking);
                        if let Some(note) = note {
                            notes.push(note);
                            Some(clamped)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let incoming = PendingModelChange {
                        model: resolved_model
                            .as_ref()
                            .map(|model| (model.provider.clone(), model.id.clone())),
                        thinking: clamped_thinking,
                        subagent_model: resolved_subagent_model,
                        subagent_depth: parsed.subagent_depth,
                        service_tier: parsed.service_tier,
                    };

                    if state.busy {
                        let merged = requests.schedule_model_change(incoming).await;
                        notes.push(
                            "Changes are scheduled and will apply automatically when the current turn ends."
                                .to_string(),
                        );
                        let current = state.to_snapshot(Some(&merged));
                        let note = notes.join(" ");
                        return Ok(json!({
                            "status": "scheduled_on_turn_end",
                            "current": current,
                            "pending": merged.to_json(),
                            "note": note,
                        }));
                    }

                    // Idle: apply immediately and clear any stale pending state.
                    let _ = requests.take_model_change().await;
                    let updated_state = if let Some(host) = requests.session_model_host.get() {
                        host.apply_immediately(incoming).await?
                    } else {
                        requests
                            .apply_local_model_change(&config.agent_dir, &config.cwd, incoming)
                            .await?
                    };
                    let current = updated_state.to_snapshot(None);
                    let note: Value = if notes.is_empty() {
                        Value::Null
                    } else {
                        Value::String(notes.join(" "))
                    };
                    Ok(json!({
                        "status": "applied",
                        "current": current,
                        "pending": Value::Null,
                        "note": note,
                    }))
                })
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::shared::HostRequestPayload;
    use crate::session::manager::SessionManager;
    use crate::session_engine::tool_bridge::bridge_tool;
    use crate::session_engine::turn_boundary::TurnBoundaryRuntime;
    use crate::tools::tool_definition::ToolDefinition;
    use pa_agent::agent::{Agent, AgentInitialState, AgentOptions};
    use pa_agent::scripted::ScriptedProvider;
    use pa_agent::types::ThinkingLevel;
    use tokio::sync::Mutex;

    fn write_models_fixture(agent_dir: &Path) {
        std::fs::create_dir_all(agent_dir).unwrap();
        std::fs::write(
            agent_dir.join("models.json"),
            json!({
                "providers": {
                    "test-provider": {
                        "api": "openai-completions",
                        "baseUrl": "http://127.0.0.1:9/v1",
                        "apiKey": "sk-test",
                        "models": [
                            {
                                "id": "model-full",
                                "name": "Model Full",
                                "api": "openai-completions",
                                "reasoning": true,
                                "thinkingLevelMap": {
                                    "off": "none",
                                    "minimal": "minimal",
                                    "low": "low",
                                    "medium": "medium",
                                    "high": "high",
                                    "xhigh": "xhigh",
                                    "max": "max"
                                },
                                "input": ["text"],
                                "contextWindow": 200_000,
                                "maxTokens": 8_192
                            },
                            {
                                "id": "model-capped",
                                "name": "Model Capped",
                                "api": "openai-completions",
                                "reasoning": true,
                                "thinkingLevelMap": {
                                    "off": null,
                                    "minimal": null,
                                    "low": "low",
                                    "medium": "medium",
                                    "high": "high"
                                },
                                "input": ["text", "image"],
                                "contextWindow": 128_000,
                                "maxTokens": 4_096
                            },
                            {
                                "id": "model-plain",
                                "name": "Model Plain",
                                "api": "openai-completions",
                                "reasoning": false,
                                "input": ["text"],
                                "contextWindow": 64_000,
                                "maxTokens": 4_096
                            }
                        ]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
    }

    fn setup_harness(
        rlm_depth: u32,
        initial_thinking: ThinkingLevel,
        tools: Vec<Arc<dyn pa_agent::types::AgentTool>>,
        provider: Option<Arc<ScriptedProvider>>,
    ) -> (
        tempfile::TempDir,
        Arc<TurnBoundaryRequests>,
        HostRequestHandlers,
        Arc<Agent>,
        Arc<Mutex<SessionManager>>,
    ) {
        let dir = tempfile::TempDir::new().unwrap();
        let agent_dir = dir.path().join("agent");
        let cwd = dir.path().join("work");
        std::fs::create_dir_all(&cwd).unwrap();
        write_models_fixture(&agent_dir);

        let full_model = resolve_catalog_model(&agent_dir, &cwd, "test-provider/model-full")
            .expect("fixture model resolves");
        let wire_model: pa_agent::types::Model = json_round_trip(&full_model).expect("wire model");
        let provider =
            provider.unwrap_or_else(|| Arc::new(ScriptedProvider::new(wire_model.clone())));
        let agent = Arc::new(Agent::new(AgentOptions {
            initial_state: AgentInitialState {
                system_prompt: Some("sys".to_string()),
                model: Some(wire_model),
                thinking_level: Some(initial_thinking),
                tools: Some(tools),
                messages: None,
            },
            stream_fn: Some(provider.stream_fn()),
            ..Default::default()
        }));

        let session_dir = dir.path().join("sessions");
        std::fs::create_dir_all(&session_dir).unwrap();
        let mut session_mgr = SessionManager::in_memory(&cwd);
        session_mgr.materialize_session_file(Some(session_dir));
        let session = Arc::new(Mutex::new(session_mgr));

        let requests = Arc::new(TurnBoundaryRequests::new());
        requests.set_full_model(Some(full_model.clone()));
        let mut handlers = HostRequestHandlers::default();
        requests.register_session_model_handlers(
            &mut handlers,
            SessionModelConfig {
                rlm_depth,
                cwd,
                agent_dir,
                initial_subagent_model: None,
                initial_subagent_depth: 2,
                initial_service_tier: ServiceTier::Auto,
            },
        );
        requests.bind(TurnBoundaryRuntime {
            agent: Arc::clone(&agent),
            session: Arc::clone(&session),
            context_window: Some(full_model.context_window),
            model_info: ModelInfo {
                id: full_model.id,
                provider: full_model.provider,
                input: full_model.input,
            },
        });
        (dir, requests, handlers, agent, session)
    }

    async fn call(
        handlers: &HostRequestHandlers,
        name: &str,
        data: Value,
    ) -> anyhow::Result<Value> {
        let handler = handlers.get(name).expect("handler registered");
        handler(HostRequestPayload { data }).await
    }

    #[tokio::test]
    async fn get_model_works_for_coordinator_and_child_and_set_model_rejects_child() {
        let (_dir0, _req0, handlers0, _agent0, _sess0) =
            setup_harness(0, ThinkingLevel::High, vec![], None);
        let snap0 = call(&handlers0, "rlm.session.get_model", json!({}))
            .await
            .unwrap();
        assert_eq!(
            snap0,
            json!({
                "model": "test-provider/model-full",
                "provider": "test-provider",
                "model_id": "model-full",
                "model_name": "Model Full",
                "thinking": "high",
                "available_thinking_levels": ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
                "subagent_model": null,
                "subagent_depth": 2,
                "service_tier": "auto",
                "busy": false,
                "pending": null,
            })
        );

        let (_dir1, _req1, handlers1, _agent1, _sess1) =
            setup_harness(1, ThinkingLevel::Medium, vec![], None);
        let snap1 = call(&handlers1, "rlm.session.get_model", json!({}))
            .await
            .unwrap();
        assert_eq!(snap1["model"], "test-provider/model-full");
        assert_eq!(snap1["thinking"], "medium");

        let error = call(
            &handlers1,
            "rlm.session.set_model",
            json!({ "thinking": "high" }),
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("coordinator session (depth 0)"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn set_model_validates_catalog_allowlist_and_fields_immediately() {
        let (dir, _req, handlers, _agent, _sess) =
            setup_harness(0, ThinkingLevel::Medium, vec![], None);

        // Unknown model fails with clear error and close matches.
        let err = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "model": "test-provider/model-cap" }),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Model not found"), "{err}");
        assert!(
            err.to_string().contains("test-provider/model-capped"),
            "{err}"
        );

        // Invalid thinking level fails clearly.
        let err = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "thinking": "turbo" }),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Invalid thinking level"), "{err}");

        // Invalid service tier fails clearly.
        let err = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "service_tier": "ludicrous" }),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Invalid service_tier"), "{err}");

        // Empty payload fails clearly.
        let err = call(&handlers, "rlm.session.set_model", json!({}))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("requires at least one field"),
            "{err}"
        );

        // Allowlist refusal fails loudly.
        std::fs::write(
            dir.path().join("agent/settings.json"),
            json!({ "allowedModels": ["other/*"] }).to_string(),
        )
        .unwrap();
        let err = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "model": "test-provider/model-capped" }),
        )
        .await
        .unwrap_err();
        assert!(
            err.downcast_ref::<ModelAllowlistRefusal>().is_some(),
            "{err}"
        );
    }

    #[tokio::test]
    async fn set_model_applies_immediately_when_idle_with_dynamic_thinking_clamping() {
        let (_dir, _req, handlers, agent, session) =
            setup_harness(0, ThinkingLevel::Max, vec![], None);

        // model-capped supports only ["low", "medium", "high"]: "max" dynamically
        // clamps downward to "high" with an explanatory note.
        let reply = call(
            &handlers,
            "rlm.session.set_model",
            json!({
                "model": "test-provider/model-capped",
                "thinking": "max",
                "subagent_model": "test-provider/model-plain",
                "subagent_depth": 4,
                "service_tier": "priority",
            }),
        )
        .await
        .unwrap();
        assert_eq!(reply["status"], "applied");
        assert_eq!(reply["pending"], Value::Null);
        let note = reply["note"].as_str().expect("clamp note");
        assert!(note.contains("max") && note.contains("high"), "{note}");
        assert!(note.contains("low, medium, high"), "{note}");
        assert_eq!(reply["current"]["model"], "test-provider/model-capped");
        assert_eq!(reply["current"]["model_name"], "Model Capped");
        assert_eq!(reply["current"]["thinking"], "high");
        assert_eq!(
            reply["current"]["available_thinking_levels"],
            json!(["low", "medium", "high"])
        );
        assert_eq!(
            reply["current"]["subagent_model"],
            "test-provider/model-plain"
        );
        assert_eq!(reply["current"]["subagent_depth"], 4);
        assert_eq!(reply["current"]["service_tier"], "priority");
        assert_eq!(reply["current"]["busy"], false);

        // Agent state and durable session rows updated.
        let state = agent.state().await;
        assert_eq!(state.model.id, "model-capped");
        assert_eq!(state.thinking_level, ThinkingLevel::High);
        let session_guard = session.lock().await;
        let entries = session_guard.get_all_entries();
        assert!(entries.iter().any(|entry| matches!(
            entry,
            pa_types::session::FileEntry::ModelChange { payload: change, .. }
                if change.provider == "test-provider" && change.model_id == "model-capped"
        )));

        // Clearing subagent_model via "inherit" or null resets it to null.
        let cleared = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "subagent_model": "inherit" }),
        )
        .await
        .unwrap();
        assert_eq!(cleared["status"], "applied");
        assert_eq!(cleared["current"]["subagent_model"], Value::Null);

        // Setting subagent_model to "AUTO" normalizes case-insensitively to "auto".
        let auto_mode = call(
            &handlers,
            "rlm.session.set_model",
            json!({ "subagent_model": "AUTO" }),
        )
        .await
        .unwrap();
        assert_eq!(auto_mode["status"], "applied");
        assert_eq!(auto_mode["current"]["subagent_model"], "auto");
    }

    #[tokio::test]
    async fn set_model_schedules_and_merges_mid_turn_and_applies_at_boundary() {
        let dir = tempfile::TempDir::new().unwrap();
        let agent_dir = dir.path().join("agent");
        let cwd = dir.path().join("work");
        std::fs::create_dir_all(&cwd).unwrap();
        write_models_fixture(&agent_dir);

        let full_model = resolve_catalog_model(&agent_dir, &cwd, "test-provider/model-full")
            .expect("fixture model");
        let wire_model: pa_agent::types::Model = json_round_trip(&full_model).expect("wire model");
        let provider = Arc::new(ScriptedProvider::new(wire_model.clone()));
        provider.push_tool_call_turn(None, vec![("call-1", "mid_turn_probe", json!({}))]);
        provider.push_text_turn("done");

        let requests = Arc::new(TurnBoundaryRequests::new());
        requests.set_full_model(Some(full_model.clone()));
        let mut handlers = HostRequestHandlers::default();
        requests.register_session_model_handlers(
            &mut handlers,
            SessionModelConfig {
                rlm_depth: 0,
                cwd: cwd.clone(),
                agent_dir: agent_dir.clone(),
                initial_subagent_model: None,
                initial_subagent_depth: 2,
                initial_service_tier: ServiceTier::Auto,
            },
        );
        let handlers = Arc::new(handlers);
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let probe_handlers = Arc::clone(&handlers);
        let probe_captured = Arc::clone(&captured);
        let probe_tool = bridge_tool(ToolDefinition {
            name: "mid_turn_probe".to_string(),
            label: "mid_turn_probe".to_string(),
            description: "exercises mid-turn set_model merging".to_string(),
            prompt_snippet: String::new(),
            parameters: json!({ "type": "object", "properties": {} }),
            execution_mode: None,
            prepare_arguments: None,
            execute: Arc::new(move |_id, _params, _signal, _on_update| {
                let handlers = Arc::clone(&probe_handlers);
                let captured = Arc::clone(&probe_captured);
                Box::pin(async move {
                    // Call 1: switch model + subagent_depth mid-turn.
                    let r1 = call(
                        &handlers,
                        "rlm.session.set_model",
                        json!({ "model": "test-provider/model-capped", "subagent_depth": 3 }),
                    )
                    .await?;
                    // Call 2: request thinking="max" + subagent_model -> must dynamically
                    // clamp against the PENDING target model (model-capped -> high)!
                    let r2 = call(
                        &handlers,
                        "rlm.session.set_model",
                        json!({ "thinking": "max", "subagent_model": "test-provider/model-plain" }),
                    )
                    .await?;
                    // Call 3: override subagent_model back to inherit and set service_tier ->
                    // must preserve pending model, clamped thinking, and subagent_depth!
                    let r3 = call(
                        &handlers,
                        "rlm.session.set_model",
                        json!({ "subagent_model": null, "service_tier": "flex" }),
                    )
                    .await?;
                    let mid_get = call(&handlers, "rlm.session.get_model", json!({})).await?;
                    let mut out = captured.lock().await;
                    out.extend([r1, r2, r3, mid_get]);
                    Ok(crate::tools::tool_definition::ToolExecutionResult::text(
                        "ok",
                    ))
                })
            }),
        });

        let agent = Arc::new(Agent::new(AgentOptions {
            initial_state: AgentInitialState {
                system_prompt: Some("sys".to_string()),
                model: Some(wire_model),
                thinking_level: Some(ThinkingLevel::Medium),
                tools: Some(vec![probe_tool]),
                messages: None,
            },
            stream_fn: Some(provider.stream_fn()),
            ..Default::default()
        }));
        let mut session_mgr = SessionManager::in_memory(&cwd);
        let session_dir = dir.path().join("sessions");
        std::fs::create_dir_all(&session_dir).unwrap();
        session_mgr.materialize_session_file(Some(session_dir));
        let session = Arc::new(Mutex::new(session_mgr));
        requests.bind(TurnBoundaryRuntime {
            agent: Arc::clone(&agent),
            session: Arc::clone(&session),
            context_window: Some(full_model.context_window),
            model_info: ModelInfo {
                id: full_model.id,
                provider: full_model.provider,
                input: full_model.input,
            },
        });

        agent.prompt("run probe").await.unwrap();
        agent.wait_for_idle().await;

        let out = captured.lock().await;
        assert_eq!(out.len(), 4);
        let (r1, r2, r3, mid_get) = (&out[0], &out[1], &out[2], &out[3]);

        assert_eq!(r1["status"], "scheduled_on_turn_end");
        assert_eq!(r1["pending"]["model"], "test-provider/model-capped");
        assert_eq!(r1["pending"]["subagent_depth"], 3);

        assert_eq!(r2["status"], "scheduled_on_turn_end");
        assert_eq!(r2["pending"]["model"], "test-provider/model-capped");
        assert_eq!(r2["pending"]["thinking"], "high");
        assert_eq!(r2["pending"]["subagent_model"], "test-provider/model-plain");
        assert_eq!(r2["pending"]["subagent_depth"], 3);
        let r2_note = r2["note"].as_str().expect("r2 note");
        assert!(
            r2_note.contains("max") && r2_note.contains("high"),
            "{r2_note}"
        );

        assert_eq!(r3["status"], "scheduled_on_turn_end");
        assert_eq!(r3["pending"]["model"], "test-provider/model-capped");
        assert_eq!(r3["pending"]["thinking"], "high");
        assert_eq!(r3["pending"]["subagent_model"], Value::Null);
        assert_eq!(r3["pending"]["subagent_depth"], 3);
        assert_eq!(r3["pending"]["service_tier"], "flex");

        assert_eq!(mid_get["busy"], true);
        assert_eq!(mid_get["model"], "test-provider/model-full");
        assert_eq!(mid_get["pending"], r3["pending"]);

        // Now consume at turn boundary and verify atomic application.
        let pending = requests
            .take_model_change()
            .await
            .expect("pending model change scheduled");
        let applied = requests
            .apply_local_model_change(&agent_dir, &cwd, pending)
            .await
            .unwrap();
        assert_eq!(applied.provider, "test-provider");
        assert_eq!(applied.model_id, "model-capped");
        assert_eq!(applied.thinking, ModelThinkingLevel::High);
        assert_eq!(applied.subagent_model, None);
        assert_eq!(applied.subagent_depth, 3);
        assert_eq!(applied.service_tier, ServiceTier::Flex);
        assert!(!requests.model_change_pending().await);

        let after_get = call(&handlers, "rlm.session.get_model", json!({}))
            .await
            .unwrap();
        assert_eq!(after_get["model"], "test-provider/model-capped");
        assert_eq!(after_get["thinking"], "high");
        assert_eq!(after_get["subagent_depth"], 3);
        assert_eq!(after_get["service_tier"], "flex");
        assert_eq!(after_get["pending"], Value::Null);
    }
}
