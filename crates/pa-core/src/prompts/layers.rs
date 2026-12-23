//! Static system-prompt layers assembled into the cache-stable prefix. Layers must never
//! contain session-specific values (the cache-safety guard test pins the boundary).
//!
//! `core.md` and `usage.md` use single-source-of-truth HTML comment markers
//! (`<!-- coordinator-only:start -->` / `<!-- coordinator-only:end -->` and
//! `<!-- child-only: ... -->`) compiled once into coordinator (depth 0) and
//! child (depth >= 1) static variants with all markers stripped.

use std::sync::LazyLock;

pub const CORE_LAYER: &str = include_str!("layers/core.md");
pub const USAGE_LAYER: &str = include_str!("layers/usage.md");
pub const OPINIONATED_LAYER: &str = include_str!("layers/opinionated.md");

const COORDINATOR_ONLY_START: &str = "<!-- coordinator-only:start -->";
const COORDINATOR_ONLY_END: &str = "<!-- coordinator-only:end -->";
const CHILD_ONLY_PREFIX: &str = "<!-- child-only:";
const HTML_COMMENT_SUFFIX: &str = "-->";

static CORE_COORDINATOR: LazyLock<String> = LazyLock::new(|| compile_layer(CORE_LAYER, false));
static CORE_CHILD: LazyLock<String> = LazyLock::new(|| compile_layer(CORE_LAYER, true));
static USAGE_COORDINATOR: LazyLock<String> = LazyLock::new(|| compile_layer(USAGE_LAYER, false));
static USAGE_CHILD: LazyLock<String> = LazyLock::new(|| compile_layer(USAGE_LAYER, true));

fn compile_layer(raw: &str, is_child: bool) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut in_coordinator_only = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == COORDINATOR_ONLY_START {
            in_coordinator_only = true;
            continue;
        }
        if trimmed == COORDINATOR_ONLY_END {
            in_coordinator_only = false;
            continue;
        }
        if let Some(inner) = trimmed
            .strip_prefix(CHILD_ONLY_PREFIX)
            .and_then(|rest| rest.strip_suffix(HTML_COMMENT_SUFFIX))
        {
            if is_child {
                let indent_len = line.len() - line.trim_start().len();
                out.push(format!("{}{}", &line[..indent_len], inner.trim()));
            }
            continue;
        }
        if is_child && in_coordinator_only {
            continue;
        }
        if trimmed.is_empty() && out.last().is_some_and(|prev| prev.trim().is_empty()) {
            continue;
        }
        out.push(line.to_string());
    }
    out.join("\n").trim().to_string()
}

/// Compiled `core.md` layer for coordinator (`is_child = false`) or child (`is_child = true`).
#[must_use]
pub fn core_layer(is_child: bool) -> &'static str {
    if is_child {
        CORE_CHILD.as_str()
    } else {
        CORE_COORDINATOR.as_str()
    }
}

/// Compiled `usage.md` layer for coordinator (`is_child = false`) or child (`is_child = true`).
#[must_use]
pub fn usage_layer(is_child: bool) -> &'static str {
    if is_child {
        USAGE_CHILD.as_str()
    } else {
        USAGE_COORDINATOR.as_str()
    }
}

/// Source file of one layer (breakdown provenance).
#[must_use]
pub fn layer_source(name: &str) -> Option<&'static str> {
    match name {
        "core" => Some("prompts/layers/core.md"),
        "usage" => Some("prompts/layers/usage.md"),
        "opinionated" => Some("prompts/layers/opinionated.md"),
        "model-prompts" => Some("prompts/layers/model_prompts.toml"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
