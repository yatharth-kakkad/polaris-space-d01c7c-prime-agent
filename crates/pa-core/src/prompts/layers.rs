//! Compile role-only base text and ordered optional fragments from the same
//! Markdown. Only the base goes into the cacheable prefix. Tests and tooling
//! can also inspect the complete role catalog (all guards enabled).

use std::collections::BTreeSet;
use std::sync::LazyLock;

use anyhow::{ensure, Context};
use serde::de::IntoDeserializer;
use serde::Deserialize;

pub const CORE_LAYER: &str = include_str!("layers/core.md");
pub const USAGE_LAYER: &str = include_str!("layers/usage.md");
pub const OPINIONATED_LAYER: &str = include_str!("layers/opinionated.md");

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Feature {
    PersistentShell,
    Edit,
    ApplyPatch,
    AttachImage,
    AttachVideo,
    Inbox,
    Ask,
    Noninteractive,
    Spawn,
    Decision,
    DecisionInbox,
    CreateSession,
    Message,
    Observe,
    Progress,
    Harness,
    Refine,
    Compact,
    Transcript,
    FamilyTranscript,
    SetModel,
    Goal,
    Heartbeat,
    Artifact,
}

#[derive(Default)]
struct CompiledLayer {
    base: String,
    catalog: String,
    fragments: Vec<(Feature, String)>,
}

impl CompiledLayer {
    fn session_text(&self, heading: &str, enabled: &BTreeSet<Feature>) -> String {
        let mut out = String::new();
        for (feature, text) in &self.fragments {
            if enabled.contains(feature) {
                if out.is_empty() {
                    out.push_str(heading);
                }
                out.push_str("\n\n");
                out.push_str(text);
            }
        }
        out
    }
}

fn append_line(out: &mut String, line: &str) {
    if line.trim().is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
    } else {
        out.push_str(line);
        out.push('\n');
    }
}

// A feature may sit inside a role block, but guards cannot nest or cross.
// Validate markers even in text that the current role will not see.
fn compile_layer(raw: &str, is_child: bool) -> anyhow::Result<CompiledLayer> {
    let mut layer = CompiledLayer::default();
    let mut coordinator_only = false;
    let mut feature = None;
    let mut fragment = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        match trimmed {
            "<!-- coordinator-only:start -->" => {
                ensure!(!coordinator_only && feature.is_none(), "nested role guard");
                coordinator_only = true;
                continue;
            }
            "<!-- coordinator-only:end -->" => {
                ensure!(coordinator_only && feature.is_none(), "unmatched role end");
                coordinator_only = false;
                continue;
            }
            "<!-- /feature -->" => {
                let tag = feature.take().context("unmatched feature end")?;
                if !fragment.is_empty() {
                    layer.fragments.push((tag, fragment.trim_end().to_owned()));
                    fragment.clear();
                }
                continue;
            }
            _ => {}
        }
        if let Some(name) = trimmed
            .strip_prefix("<!-- feature:")
            .and_then(|s| s.strip_suffix(" -->"))
        {
            ensure!(feature.is_none(), "nested feature guard: {name}");
            feature = Some(Feature::deserialize(name.into_deserializer()).map_err(
                |err: serde::de::value::Error| anyhow::anyhow!("invalid prompt feature: {err}"),
            )?);
            continue;
        }
        let note = trimmed
            .strip_prefix("<!-- child-only:")
            .and_then(|s| s.strip_suffix("-->"));
        let child_line;
        let text = if let Some(inner) = note {
            ensure!(!coordinator_only, "child note in coordinator block");
            let indent = &line[..line.len() - line.trim_start().len()];
            child_line = format!("{indent}{}", inner.trim());
            child_line.as_str()
        } else {
            line
        };
        ensure!(
            !text.contains("<!--") && !text.contains("-->"),
            "unrecognized prompt marker: {line}"
        );
        if (is_child && coordinator_only) || (!is_child && note.is_some()) {
            continue;
        }
        append_line(&mut layer.catalog, text);
        if feature.is_some() {
            append_line(&mut fragment, text);
        } else {
            append_line(&mut layer.base, text);
        }
    }
    ensure!(
        !coordinator_only && feature.is_none(),
        "unclosed prompt guard"
    );
    layer.base.truncate(layer.base.trim_end().len());
    layer.catalog.truncate(layer.catalog.trim_end().len());
    Ok(layer)
}

fn compile_roles(raw: &str) -> [CompiledLayer; 2] {
    [false, true]
        .map(|is_child| compile_layer(raw, is_child).expect("invalid bundled prompt layer"))
}

static CORE: LazyLock<[CompiledLayer; 2]> = LazyLock::new(|| compile_roles(CORE_LAYER));
static USAGE: LazyLock<[CompiledLayer; 2]> = LazyLock::new(|| compile_roles(USAGE_LAYER));

/// The complete role catalog, including every guarded tool.
#[must_use]
pub fn core_layer(is_child: bool) -> &'static str {
    &CORE[usize::from(is_child)].catalog
}

/// The complete role catalog, including every guarded rule.
#[must_use]
pub fn usage_layer(is_child: bool) -> &'static str {
    &USAGE[usize::from(is_child)].catalog
}

/// Session-invariant part of the tool documentation.
#[must_use]
pub fn core_base(is_child: bool) -> &'static str {
    &CORE[usize::from(is_child)].base
}

/// Session-invariant part of the usage instructions.
#[must_use]
pub fn usage_base(is_child: bool) -> &'static str {
    &USAGE[usize::from(is_child)].base
}

pub(super) fn session_layers(
    is_child: bool,
    enabled: &BTreeSet<Feature>,
) -> [(&'static str, String); 2] {
    let role = usize::from(is_child);
    [
        (
            "session-tools",
            CORE[role].session_text("# Session tools", enabled),
        ),
        (
            "session-usage",
            USAGE[role].session_text("# Mandatory session rules", enabled),
        ),
    ]
}

/// Source file of one layer (breakdown provenance).
#[must_use]
pub fn layer_source(name: &str) -> Option<&'static str> {
    match name {
        "core" | "session-tools" => Some("prompts/layers/core.md"),
        "usage" | "session-usage" => Some("prompts/layers/usage.md"),
        "opinionated" => Some("prompts/layers/opinionated.md"),
        "model-prompts" => Some("prompts/layers/model_prompts.toml"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_and_feature_guards_partition_the_catalog() {
        let raw = "first\n\n<!-- coordinator-only:start -->\n<!-- feature:ask -->\nquestion\n<!-- /feature -->\n<!-- coordinator-only:end -->\n  <!-- child-only: note -->\n\nlast";
        let [root, child] = compile_roles(raw);
        assert_eq!(root.catalog, "first\n\nquestion\n\nlast");
        assert_eq!(root.base, "first\n\nlast");
        assert_eq!(child.base, "first\n\n  note\n\nlast");
        assert_eq!(child.base, child.catalog);
        let ask = BTreeSet::from([Feature::Ask]);
        assert_eq!(root.session_text("# Tools", &ask), "# Tools\n\nquestion");
        assert_eq!(child.session_text("# Tools", &ask), "");
        assert_eq!(root.session_text("# Tools", &BTreeSet::new()), "");
    }

    #[test]
    fn invalid_markers_fail_even_in_hidden_blocks() {
        for raw in [
            "<!-- feature:not-a-tool -->\n<!-- /feature -->",
            "<!-- feature:ask -->",
            "<!-- /feature -->",
            "<!-- feature:ask -->\n<!-- feature:spawn -->\n<!-- /feature -->\n<!-- /feature -->",
            "<!-- coordinator-only:start -->\n<!-- feature:ask -->\n<!-- coordinator-only:end -->\n<!-- /feature -->",
            "<!-- coordinator-only:end -->",
            "<!-- coordinator-only:start -->",
            "<!-- coordinator-only:start -->\n<!-- feature:typo -->\n<!-- /feature -->\n<!-- coordinator-only:end -->",
            "inline <!-- feature:ask -->",
        ] {
            for is_child in [false, true] {
                assert!(compile_layer(raw, is_child).is_err(), "{raw}");
            }
        }
    }

    #[test]
    fn guarded_tool_and_usage_fragments_move_together() {
        // Interactive supervisor, attached print, and inline print all admit
        // ordinary children; only the first has an answering client.
        for (ask, inbox) in [(true, true), (false, true), (false, false)] {
            let mut enabled = BTreeSet::from([Feature::Spawn]);
            if ask {
                enabled.insert(Feature::Ask);
            }
            if inbox {
                enabled.insert(Feature::Inbox);
            }
            let [(_, tools), (_, rules)] = session_layers(/*is_child*/ false, &enabled);
            assert_eq!(tools.contains("rlm.ask("), ask);
            assert_eq!(rules.contains("await rlm.ask(...)"), ask);
            assert_eq!(tools.contains("rlm.inbox.read("), inbox);
            assert!(tools.contains("rlm.spawn_many("));
            assert!(rules.contains("2+ disjoint deliverables"));
        }
    }

    #[test]
    fn compiled_layers_strip_all_html_markers() {
        for (name, text) in [
            ("core(coordinator)", core_layer(false)),
            ("core(child)", core_layer(true)),
            ("usage(coordinator)", usage_layer(false)),
            ("usage(child)", usage_layer(true)),
        ] {
            assert!(!text.contains("<!--"), "{name} leaked an HTML comment open");
            assert!(!text.contains("-->"), "{name} leaked an HTML comment close");
            assert!(
                !text.contains("coordinator-only:start") && !text.contains("child-only:"),
                "{name} leaked a directive marker"
            );
            assert!(
                !text.contains("\n\n\n"),
                "{name} left uncollapsed blank lines"
            );
        }
    }

    #[test]
    fn child_layers_omit_coordinator_only_blocks_and_keep_child_only_notes() {
        let coord_core = core_layer(false);
        let child_core = core_layer(true);
        assert!(coord_core.contains("rlm.ask("));
        assert!(coord_core.contains("## Goal"));
        assert!(coord_core.contains("## Heartbeat"));
        assert!(coord_core.contains("## Artifacts"));
        assert!(coord_core.contains("rlm.session.set_model("));
        assert!(coord_core.contains("rlm.create_session("));

        assert!(!child_core.contains("rlm.ask("));
        assert!(!child_core.contains("## Goal"));
        assert!(!child_core.contains("## Heartbeat"));
        assert!(!child_core.contains("## Artifacts"));
        assert!(!child_core.contains("rlm.session.set_model("));
        assert!(!child_core.contains("rlm.create_session("));
        assert!(child_core.contains("rlm.plan.show()"));
        assert!(child_core.contains("rlm.session.get_model()"));
        assert!(child_core.contains("rlm.skills.list()"));

        let coord_usage = usage_layer(false);
        let child_usage = usage_layer(true);
        assert!(coord_usage.contains("Rules for root agents (depth 0):"));
        assert!(!child_usage.contains("Rules for root agents (depth 0):"));
        assert!(!child_usage.contains("goal.complete()"));
    }

    #[test]
    fn coordinator_usage_layer_requires_rlm_ask_and_child_omits_it() {
        let coord_usage = usage_layer(false);
        let child_usage = usage_layer(true);
        assert!(
            coord_usage.contains("await rlm.ask(...)"),
            "coordinator usage layer must include the mandatory rlm.ask(...) rule"
        );
        assert!(
            !child_usage.contains("rlm.ask("),
            "child usage layer must never expose rlm.ask("
        );
    }

    #[test]
    fn coordinator_layers_require_roadmap_for_actionable_work_and_child_omits_write_rule() {
        let coord_core = core_layer(false);
        assert!(
            coord_core.contains("1-24 steps"),
            "coordinator core layer must document 1-24 roadmap steps"
        );
        assert!(
            !coord_core.contains("3-24 steps"),
            "coordinator core layer must not retain the old 3-24 step minimum"
        );
        assert!(
            coord_core.contains("Mandatory for any actionable work"),
            "coordinator core layer must mark rlm.plan.* mandatory for actionable work"
        );
        assert!(
            coord_core.contains("notifications fire per step"),
            "coordinator core layer must explain immediate per-step completion notifications"
        );

        let coord_usage = usage_layer(false);
        let child_usage = usage_layer(true);
        assert!(
            coord_usage.contains("await rlm.plan.write([...])"),
            "coordinator usage layer must require maintaining an active roadmap"
        );
        assert!(
            coord_usage.contains("1-24 steps"),
            "coordinator usage layer must reflect 1-24 steps"
        );
        assert!(
            !child_usage.contains("rlm.plan.write"),
            "child usage layer must never expose coordinator roadmap write rules"
        );
    }
}
