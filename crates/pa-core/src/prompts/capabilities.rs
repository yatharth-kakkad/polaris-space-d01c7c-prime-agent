//! Presentation only: the kernel keeps its imports when the model changes.

use std::collections::BTreeSet;

use pa_types::ai::{ModelInput, PYTHON_TOOL_NAME};

use crate::skills::{Skill, SourceScope};

use super::layers::Feature;
use super::{BuildSystemPromptOptions, REFINE_SKILL_NAME};

/// Snapshot of the final host registrations and the client that can use them.
/// Live sessions supply their own facts; the presets are for previews and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // Independent capabilities, not mutually exclusive modes.
pub struct HostCapabilities {
    pub(crate) daemonless: bool,
    pub(crate) spawn: bool,
    pub(crate) create_session: bool,
    pub(crate) transcript: bool,
    pub(crate) family_transcript: bool,
    pub(crate) message: bool,
    pub(crate) observe: bool,
    pub(crate) progress_relay: bool,
    pub(crate) ask: bool,
    pub(crate) inbox: bool,
    pub(crate) set_model: bool,
    pub(crate) heartbeat: bool,
    pub(crate) compact: bool,
    pub(crate) refine: bool,
    pub(crate) local_harness: bool,
    pub(crate) persistent_shell: bool,
}

impl HostCapabilities {
    /// A saved interactive daemon session.
    #[must_use]
    pub const fn daemon() -> Self {
        Self {
            daemonless: false,
            spawn: true,
            create_session: true,
            transcript: true,
            family_transcript: true,
            message: true,
            observe: true,
            progress_relay: true,
            ask: true,
            inbox: true,
            set_model: true,
            heartbeat: true,
            compact: true,
            refine: true,
            local_harness: true,
            persistent_shell: cfg!(unix),
        }
    }

    /// Model an unsaved session with no local artifact directory.
    #[must_use]
    pub const fn unsaved(self) -> Self {
        Self {
            local_harness: false,
            refine: false,
            persistent_shell: false,
            ..self
        }
    }

    /// Print or JSON using the daemon, but without a question answering loop.
    #[must_use]
    pub const fn attached_print() -> Self {
        Self {
            ask: false,
            ..Self::daemon()
        }
    }

    /// An unsaved inline print run with in-process children and messaging.
    #[must_use]
    pub const fn headless_print() -> Self {
        Self {
            spawn: true,
            message: true,
            ..Self::bare()
        }
    }

    /// An unsaved embedding with no child host or optional controllers.
    #[must_use]
    pub const fn bare() -> Self {
        Self {
            daemonless: true,
            spawn: false,
            create_session: false,
            transcript: false,
            family_transcript: false,
            message: false,
            observe: false,
            progress_relay: false,
            ask: false,
            inbox: false,
            set_model: false,
            heartbeat: false,
            compact: true,
            refine: false,
            local_harness: false,
            persistent_shell: false,
        }
    }

    // Technical eligibility only. Digest delivery checks the live setting.
    pub(crate) fn can_refine(self, skill: &Skill) -> bool {
        self.refine
            && self.local_harness
            && skill.name == REFINE_SKILL_NAME
            && !skill.disable_model_invocation
            && callable(skill, "refine")
    }
}

impl Default for HostCapabilities {
    fn default() -> Self {
        Self::daemon()
    }
}

fn callable(skill: &Skill, import: &str) -> bool {
    skill.is_python()
        && skill.source_info.scope != SourceScope::Project
        && skill
            .python
            .as_ref()
            .is_some_and(|python| python.import_name == import)
}

/// The same decisions drive layer fragments, the XML inventory and role hints.
pub(super) struct PromptFeatures {
    pub has_ipython: bool,
    pub skills: Vec<Skill>,
    pub enabled: BTreeSet<Feature>,
}

impl PromptFeatures {
    pub fn resolve(options: &BuildSystemPromptOptions) -> Self {
        let has_ipython = options.selected_tools.contains(&PYTHON_TOOL_NAME);
        let host = options.host;
        let settings = options.settings;
        let refinements_enabled = settings.get_harness_refinements();
        let mut enabled = BTreeSet::new();
        let skills = options
            .skills
            .iter()
            .filter(|skill| {
                !skill.disable_model_invocation
                    && (options.rlm_depth == 0 || !skill.is_coordinator_only())
            })
            .filter(|skill| {
                // A same-name Markdown skill does not provide a callable module.
                let (feature, available) = match skill.name.as_str() {
                    "attach-image" => (
                        Feature::AttachImage,
                        options.model_input.contains(&ModelInput::Image)
                            && !settings.get_block_images()
                            && callable(skill, "attach_image"),
                    ),
                    "attach-video" => (
                        Feature::AttachVideo,
                        options.model_input.contains(&ModelInput::Video)
                            && callable(skill, "attach_video"),
                    ),
                    "edit" => (Feature::Edit, callable(skill, "edit")),
                    "apply-patch" => (Feature::ApplyPatch, callable(skill, "apply_patch")),
                    "agent-message" => (
                        Feature::Message,
                        host.message && callable(skill, "agent_message"),
                    ),
                    "agent-observe" => (
                        Feature::Observe,
                        host.observe && callable(skill, "agent_observe"),
                    ),
                    "rlm-heartbeat" => (
                        Feature::Heartbeat,
                        host.heartbeat && callable(skill, "rlm_heartbeat"),
                    ),
                    "goal" => (Feature::Goal, callable(skill, "goal")),
                    "artifact" => (Feature::Artifact, callable(skill, "artifact")),
                    "compact" => (
                        Feature::Compact,
                        host.compact
                            && settings
                                .settings()
                                .compaction
                                .as_ref()
                                .and_then(|c| c.agent_callable)
                                .unwrap_or(true)
                            && callable(skill, "compact"),
                    ),
                    REFINE_SKILL_NAME => (
                        Feature::Refine,
                        refinements_enabled && host.can_refine(skill),
                    ),
                    _ => return true,
                };
                if has_ipython && available {
                    enabled.insert(feature);
                    true
                } else {
                    false
                }
            })
            .cloned()
            .collect();
        if has_ipython {
            let spawn = host.spawn && !options.refine_child;
            let decision = spawn && !host.daemonless && enabled.contains(&Feature::Message);
            let inbox = host.inbox && settings.get_agent_inbox_enabled();
            for (feature, available) in [
                (Feature::PersistentShell, host.persistent_shell),
                (Feature::Inbox, inbox),
                (Feature::Ask, host.ask && options.rlm_depth == 0),
                (Feature::Noninteractive, !host.ask && options.rlm_depth == 0),
                (Feature::Spawn, spawn),
                (Feature::Decision, decision),
                (Feature::DecisionInbox, decision && inbox),
                (
                    Feature::CreateSession,
                    host.create_session && options.rlm_depth == 0,
                ),
                (Feature::Progress, host.progress_relay),
                (Feature::Harness, host.local_harness && refinements_enabled),
                (Feature::Transcript, host.transcript),
                (
                    Feature::FamilyTranscript,
                    host.transcript && host.family_transcript,
                ),
                (Feature::SetModel, host.set_model && options.rlm_depth == 0),
            ] {
                if available {
                    enabled.insert(feature);
                }
            }
        }
        Self {
            has_ipython,
            skills,
            enabled,
        }
    }
}
