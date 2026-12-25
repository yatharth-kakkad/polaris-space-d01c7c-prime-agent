//! Layered system-prompt assembly: static layer files first (cacheable),
//! every session-specific value last. See the parent module docs.

use pa_types::ai::ModelInput;

use crate::resources::{ContextFile, LoadedResources};
use crate::settings::SettingsManager;
use crate::skills::{format_skills_for_prompt, Skill};

use super::capabilities::PromptFeatures;
use super::layers::{self, Feature};
use super::HostCapabilities;

/// The bundled skill the refinement trigger guidance keys on.
pub const REFINE_SKILL_NAME: &str = "refine";

/// Whether a prompt segment belongs to the cache-stable prefix or the
/// session-specific tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    /// Cacheable static prefix content (layer files, or a user replacement).
    Static,
    /// Session-specific tail content; must never leak into [`SegmentKind::Static`].
    Dynamic,
}

/// One named slice of the assembled prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSegment {
    /// Stable segment name (`core`, `usage`, `packages`, `environment`, ...).
    pub name: &'static str,
    pub kind: SegmentKind,
    /// Provenance: the layer file, or what generated the segment.
    pub source: &'static str,
    pub text: String,
}

impl PromptSegment {
    fn static_segment(name: &'static str, source: &'static str, text: String) -> Self {
        Self {
            name,
            kind: SegmentKind::Static,
            source,
            text,
        }
    }

    fn dynamic_segment(name: &'static str, source: &'static str, text: String) -> Self {
        Self {
            name,
            kind: SegmentKind::Dynamic,
            source,
            text,
        }
    }
}

/// The assembled prompt plus its per-layer breakdown. `cached_prefix_len` is
/// the byte length of the static prefix: `assembled[..cached_prefix_len]` is
/// byte-identical across every session that shares the same custom-prompt,
/// model-selection, and coordinator-vs-child (`rlm_depth > 0`) inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemPromptBreakdown {
    pub segments: Vec<PromptSegment>,
    pub assembled: String,
    pub cached_prefix_len: usize,
}

/// How a factory state's child hands its outputs back; selects the child
/// prompt's factory line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactoryChild {
    /// The factory reads the child's final message.
    FinalMessage,
    /// The state's `emit` contract declares outputs: the child calls
    /// `rlm.factory.emit`, and its final message is not read.
    Emit,
}

/// Inputs for one session's prompt. Only the role, `resources.system_prompt`
/// and `model_prompt_extras` select the cached prefix. All host, skill,
/// modality and settings decisions feed the dynamic tail.
pub struct BuildSystemPromptOptions<'a> {
    pub settings: &'a SettingsManager,
    /// The replacement prompt, the appended prompt, and the AGENTS.md
    /// context files.
    pub resources: &'a LoadedResources,
    /// The model-visible skills.
    pub skills: &'a [Skill],
    /// Active tools. Tool schemas carry tool descriptions outside the prompt.
    pub selected_tools: Vec<&'a str>,
    pub model_prompt_extras: Option<&'a str>,
    /// The session model's input modalities.
    pub model_input: &'a [ModelInput],
    pub cwd: String,
    /// Conversation log path.
    pub messages_path: Option<String>,
    /// Enabled user-configured generic MCP servers.
    pub generic_mcp_servers: Vec<String>,
    pub rlm_depth: u32,
    /// Set when this child runs one factory state: it hands its outputs to
    /// the factory, so it does not reply to the parent.
    pub factory_child: Option<FactoryChild>,
    /// Whether this child is a refinement child: its parent applies its
    /// final message as the refinement proposal.
    pub refine_child: bool,
    /// Runtime registrations and capabilities of the active client.
    pub host: HostCapabilities,
    /// Whether the `python_repl` cell wait budget is armed for this session
    /// (a completion lane exists): over-budget cells auto-background and
    /// their completion notice wakes the session. Without it, a daemonless
    /// session's cell-wait line keeps the long-blocking-work warning.
    pub cell_wait_budget: bool,
    /// Explicit delegation effort (`subagentEffort`): the prompt layer that
    /// states how readily this session spawns subagents. `None` and
    /// `Some(SubagentEffort::Off)` add no layer at all.
    pub subagent_effort: Option<pa_types::ai::SubagentEffort>,
}

/// Build the system prompt (assembled text only).
#[must_use]
pub fn build_system_prompt(options: &BuildSystemPromptOptions) -> String {
    system_prompt_breakdown(options).assembled
}

/// Build the system prompt with its per-layer breakdown.
#[must_use]
pub fn system_prompt_breakdown(options: &BuildSystemPromptOptions) -> SystemPromptBreakdown {
    let mut segments: Vec<PromptSegment> = Vec::new();

    let is_child = options.rlm_depth > 0;

    // The static prefix: the user's replacement prompt, or the layered files.
    let replacement = options
        .resources
        .system_prompt
        .as_deref()
        .filter(|text| !text.is_empty());
    if let Some(custom) = replacement {
        segments.push(PromptSegment::static_segment(
            "custom",
            "--system-prompt",
            custom.to_string(),
        ));
    } else {
        segments.push(PromptSegment::static_segment(
            "core",
            layers::layer_source("core").unwrap_or_default(),
            layers::core_base(is_child).to_string(),
        ));
        segments.push(PromptSegment::static_segment(
            "usage",
            layers::layer_source("usage").unwrap_or_default(),
            layers::usage_base(is_child).to_string(),
        ));
        segments.push(PromptSegment::static_segment(
            "opinionated",
            layers::layer_source("opinionated").unwrap_or_default(),
            layers::OPINIONATED_LAYER.trim().to_string(),
        ));
        if let Some(extras) = options.model_prompt_extras {
            segments.push(PromptSegment::static_segment(
                "model-prompts",
                layers::layer_source("model-prompts").unwrap_or_default(),
                extras.to_string(),
            ));
        }
    }
    let cached_prefix_len = segments
        .iter()
        .map(|segment| segment.text.len())
        .sum::<usize>()
        + 2 * segments.len().saturating_sub(1);

    // Resolve once per assembly, including after a model switch. Never put
    // host or model capability differences in the role-only static prefix.
    let features = PromptFeatures::resolve(options);
    let has_file_access = features.has_ipython || options.selected_tools.contains(&"bash");

    segments.push(PromptSegment::dynamic_segment(
        "packages",
        "kernel bootstrap defaults",
        packages_section(),
    ));

    if replacement.is_none() {
        for (name, text) in layers::session_layers(is_child, &features.enabled) {
            if !text.is_empty() {
                segments.push(PromptSegment::dynamic_segment(
                    name,
                    layers::layer_source(name).unwrap_or_default(),
                    text,
                ));
            }
        }
    }

    let context = context_files_section(&options.resources.agents_files);
    if !context.is_empty() {
        segments.push(PromptSegment::dynamic_segment(
            "project-context",
            "AGENTS.md discovery",
            context,
        ));
    }

    if has_file_access && !features.skills.is_empty() {
        let inventory = format_skills_for_prompt(&features.skills)
            .trim()
            .to_string();
        segments.push(PromptSegment::dynamic_segment(
            "skills-inventory",
            "skill discovery",
            inventory,
        ));
    }

    if features.has_ipython {
        let mcp = format_generic_mcp_guidance(&options.generic_mcp_servers);
        if !mcp.is_empty() {
            segments.push(PromptSegment::dynamic_segment(
                "mcp-servers",
                "generic MCP settings",
                mcp,
            ));
        }
    }

    segments.push(PromptSegment::dynamic_segment(
        "environment",
        "session configuration",
        environment_section(options, &features),
    ));

    let role = session_role_section(options, &features);
    if !role.is_empty() {
        segments.push(PromptSegment::dynamic_segment(
            "session-role",
            "RLM recursion state",
            role,
        ));
    }

    if let Some(section) = options
        .subagent_effort
        .filter(|_| features.enabled.contains(&Feature::Spawn))
        .and_then(subagent_effort_section)
    {
        segments.push(PromptSegment::dynamic_segment(
            "subagent-effort",
            "explicit subagent effort",
            section,
        ));
    }

    let appended = options.resources.append_system_prompt.join("\n\n");
    if !appended.is_empty() {
        segments.push(PromptSegment::dynamic_segment(
            "appended-prompt",
            "--append-system-prompt",
            appended,
        ));
    }

    let assembled = segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    SystemPromptBreakdown {
        segments,
        assembled,
        cached_prefix_len,
    }
}

fn packages_section() -> String {
    use crate::kernel::bootstrap::default_rlm_extra_import_labels;
    let mut lines = vec![format!(
        "Pre-installed Python packages: {}.",
        default_rlm_extra_import_labels().join(", ")
    )];
    lines.push(
        "Install additional packages with `uv pip install <pkg>` (this is a uv-managed venv with no pip module)."
            .to_string(),
    );
    lines.join("\n")
}

fn context_files_section(context_files: &[ContextFile]) -> String {
    if context_files.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "# Project Context".to_string(),
        String::new(),
        "Project-specific instructions and guidelines:".to_string(),
        String::new(),
    ];
    for file in context_files {
        lines.push(format!("## {}\n\n{}", file.path.display(), file.content));
    }
    lines.join("\n")
}

fn environment_section(options: &BuildSystemPromptOptions, features: &PromptFeatures) -> String {
    let cwd = options.cwd.replace('\\', "/");
    let messages_path = options
        .messages_path
        .clone()
        .unwrap_or_else(|| "not persisted".to_string())
        .replace('\\', "/");
    let mut lines = vec![
        format!("Current date: {}", today()),
        format!("Working directory: {cwd}"),
        format!("Conversation log: {messages_path}"),
    ];
    lines.push(if options.settings.get_block_images() {
        "Image input: images are disabled by settings.".to_string()
    } else if features.enabled.contains(&Feature::AttachImage) {
        "Image input: this model can see images; `attach_image` loads them into context."
            .to_string()
    } else if options.model_input.contains(&ModelInput::Image) {
        "Image input: this model can see images.".to_string()
    } else {
        "Image input: this model cannot see images.".to_string()
    });
    lines.join("\n")
}

fn subagent_effort_section(effort: pa_types::ai::SubagentEffort) -> Option<String> {
    let (lead, body) = match effort {
        pa_types::ai::SubagentEffort::Off => return None,
        pa_types::ai::SubagentEffort::Low => (
            "Delegate only for independent evidence, disjoint deliverables, or a shorter critical path than one local Python pass. Try homogeneous work locally first. Do not repeat a worker's assigned search or implementation.",
            "Work directly by default; spawn at most 1-2 focused workers via `rlm.spawn` only for clearly isolated, context-heavy work that qualifies."
        ),
        pa_types::ai::SubagentEffort::Medium => (
            "Use subagents for independent evidence, disjoint deliverables, or a shorter critical path than serial execution. Do not repeat a worker's assigned search or implementation.",
            "When a task or plan has 2+ independent parts, launch them together with `handles = await rlm.spawn_many([{\"name\": \"...\", \"prompt\": \"...\", \"isolate\": True}, ...])` (set `isolate=True` when parallel workers edit the same repo and merge with `rlm.sandbox.apply(handle)`). Keep single-step tasks local. Check results with `await rlm.collect(handles, timeout_ms=120000)` and share useful findings via `await rlm.board.post(topic, message)`."
        ),
        pa_types::ai::SubagentEffort::High => (
            "Proactively parallelize independent evidence, disjoint deliverables, and multi-part work to shorten the critical path. Do not repeat a worker's assigned search or implementation.",
            "Decompose multi-part tasks early: when a plan has 2+ disjoint deliverables, independent modules, or separate research/audit tracks, do not work through multi-part tasks sequentially in the root session. Launch the disjoint workers together via `rlm.spawn_many` (pass `isolate=True` whenever parallel workers edit the same repo and merge clean diffs with `rlm.sandbox.apply(handle)`); coordinate ownership with `await rlm.board.claim(key)` and share findings via `await rlm.board.post(topic, message)`. Use `await rlm.collect(handles, timeout_ms=120000)` for settlement, then synthesize and verify results. Keep trivial single-step tasks local."
        ),
    };
    // Explicit effort also renders with a custom system prompt, without usage.md.
    Some(format!("# Subagent effort: {effort}\n\n{lead}\n\n{body}"))
}

fn session_role_section(options: &BuildSystemPromptOptions, features: &PromptFeatures) -> String {
    let depth = options.rlm_depth;
    let mut lines = vec![format!(
        "Recursive agent depth: {depth}{}",
        if depth == 0 { " (root)" } else { " (not root)" }
    )];
    if options.host.daemonless {
        lines.push(if features.enabled.contains(&Feature::Spawn) {
            "This session has no daemon: heartbeats never fire, and a background `bash()` completion that lands while the run is still open wakes you with a queued completion notice; the run waits for your subagents and live background cells before it exits, but never for a lingering background command. Subagent replies and exit notices still wake you."
                .to_string()
        } else {
            "This session has no daemon: heartbeats never fire, and a background `bash()` completion that lands while the run is still open wakes you with a queued completion notice; the run waits for live background cells before it exits, but never for a lingering background command."
                .to_string()
        });
    }
    if features.has_ipython {
        let agent_inbox = features.enabled.contains(&Feature::Inbox);
        if agent_inbox {
            lines.push(
                "This session has an agent inbox: bash completions, agent messages, child exits, heartbeats, and factory milestones deliver inline at low volume and route to the pull-mode inbox under bursts or large swarms (announced by a `<harness_notice kind=\"inbox\" ...>` wake). When a notice says messages are waiting, read them with `msgs = await rlm.inbox.read()`. Your own `bash-done` messages need no reply; when nothing else needs action, end the turn silently."
                    .to_string(),
            );
        }
        let bash_wait_lead = match options.settings.get_bash_await_timeout_ms() {
            Some(ms) if ms % 1_000 == 0 => {
                let secs = ms / 1_000;
                let unit = if secs == 1 { "second" } else { "seconds" };
                format!("`await bash(cmd)` waits up to {secs} {unit} for the command to finish.")
            }
            Some(ms) => {
                format!("`await bash(cmd)` waits up to {ms} ms for the command to finish.")
            }
            None => "`await bash(cmd)` waits for the command to finish, tightening the wait window when multiple background jobs or subagents are active.".to_string(),
        };
        let completion_notice = if options.host.daemonless {
            "end the turn and wait for the harness completion notice — it arrives only while the run is still open; once you give your final answer, the run exits without waiting for a lingering background command and reaps its process group."
        } else if agent_inbox {
            "end the turn and wait for the harness completion notice (delivered inline at low volume, or via `rlm.inbox.read()` during high-concurrency bursts)."
        } else {
            "end the turn and wait for the harness completion notice."
        };
        lines.push(format!(
            "{bash_wait_lead} A completed result returns `BashResult` (`r.running` False, integer `r.exit_code`). If the command is still running when the wait window expires, it returns a `BashSnapshot` (`r.running` is True, `r.exit_code` is None, `r.output` is the output so far, and `r.handle` is the live handle) while the command keeps running; {completion_notice}"
        ));
        lines.push(
            if options.host.daemonless && !options.cell_wait_budget {
                "Do not run long blocking work in a cell; start long Python work as an asyncio task and check on it in later cells."
            } else if options.host.daemonless {
                "Long-running cells, awaiting a handle, and waits (`await asyncio.sleep(...)` or `time.sleep(...)`) keep the turn open. Prefer awaiting a handle or waiting for completion notices for background work, and prefer `await asyncio.sleep(...)` over blocking `time.sleep(...)`, because blocking code holds the kernel once the cell is backgrounded, so no other cell can run. A cell that outlives its wait budget auto-backgrounds (it keeps running; nothing is killed) and its completion notice is delivered when it finishes."
            } else if agent_inbox {
                "Long-running cells, awaiting a handle, and waits (`await asyncio.sleep(...)` or `time.sleep(...)`) keep the turn open. Prefer awaiting a handle or waiting for completion notices for background work, and prefer `await asyncio.sleep(...)` over blocking `time.sleep(...)`, because blocking code holds the kernel once the cell is backgrounded, so no other cell can run. A user message or incoming harness notice ends the wait early: the cell auto-backgrounds (it keeps running; nothing is killed) and its completion notice is delivered when it finishes (inline at low volume, or via `rlm.inbox.read()` during bursts). A cell that outlives its wait budget auto-backgrounds the same way."
            } else {
                "Long-running cells, awaiting a handle, and waits (`await asyncio.sleep(...)` or `time.sleep(...)`) keep the turn open. Prefer awaiting a handle or waiting for completion notices for background work, and prefer `await asyncio.sleep(...)` over blocking `time.sleep(...)`, because blocking code holds the kernel once the cell is backgrounded, so no other cell can run. A user message or another incoming message ends the wait early: the cell auto-backgrounds (it keeps running; nothing is killed) and its completion notice is delivered directly when it finishes. A cell that outlives its wait budget auto-backgrounds the same way."
            }
            .to_string(),
        );
    } else {
        lines.push(
            "This session has no Python REPL (`python_repl` tool): the programmatic tools described above are unavailable here."
                .to_string(),
        );
    }
    if depth > 0 {
        lines.push(
            "You are a child agent spawned by your parent agent. Task prompts are labeled `[task from parent]`."
                .to_string(),
        );
        if options.factory_child == Some(FactoryChild::FinalMessage) {
            lines.push(
                "Your final message is this state's output, which the factory reads; do not message the parent.".to_string(),
            );
        } else if options.factory_child == Some(FactoryChild::Emit) {
            lines.push(
                "Hand this state's outputs back with `await rlm.factory.emit(...)` before you finish; your final message is not read as output. Do not message the parent.".to_string(),
            );
            lines.push(
                "- `factory.emit(**outputs: Any) -> dict[str, Any]`: one call, one keyword per output port (`await rlm.factory.emit(verdict={...})`); every value is checked against the state's declared type before anything is kept, and a wrong value raises `FactoryEmitError` naming the field — fix it and call again".to_string(),
            );
            lines.push(
                "- `factory.inputs() -> dict[str, Any]`: this state's bound inputs (and the machine's params) as values".to_string(),
            );
        } else if options.refine_child {
            lines.push(
                "Your final message is the refinement proposal your parent applies; do not message the parent.".to_string(),
            );
        } else if features.enabled.contains(&Feature::Message) {
            lines.push(
                "When a task calls for an answer, reply explicitly with `await agent_message.send(message, receiver_role=\"parent\")`. Not every message or task needs a reply; continue cleanup after sending and go idle normally.".to_string(),
            );
        }
        if features.enabled.contains(&Feature::Progress) {
            lines.push(
                "For long-running work, report brief progress with `await rlm.progress_note('...')` (at most 512 UTF-16 code units, throttled to about one note per 10 seconds); the parent sees notes without needing a reply.".to_string(),
            );
        }
    }
    lines.join("\n")
}

fn today() -> String {
    // UTC date in YYYY-MM-DD form; the prompt is date context only.
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs() / 86_400);
    // Civil-from-days algorithm (Howard Hinnant).
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

fn format_generic_mcp_guidance(servers: &[String]) -> String {
    let mut enabled: Vec<&String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for server in servers {
        if seen.insert(server) {
            enabled.push(server);
        }
    }
    enabled.sort();
    if enabled.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "# Generic MCP Connections".to_string(),
        String::new(),
        "Generic MCP connections are accessed through the pre-imported Python `mcp` object in the Python REPL, not as top-level native tool namespaces or installed Python skills.".to_string(),
        format!(
            "Enabled generic MCP servers: {}.",
            enabled
                .iter()
                .map(|server| format!("`{server}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    ];
    for server in &enabled {
        lines.push(format!(
            "For `{server}`, first discover its tools with `await mcp.list_tools(\"{server}\")`, then call one with `await mcp.call_tool(\"{server}\", \"<tool>\", arguments)`."
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skills::{create_synthetic_source_info, SkillKind, SourceScope};
    use std::path::PathBuf;

    fn skill(name: &str, import: Option<&str>) -> Skill {
        Skill {
            name: name.to_string(),
            description: format!("Skill {name}"),
            prompt_summary: None,
            coordinator_only: false,
            file_path: PathBuf::from("/skills/SKILL.md"),
            base_dir: PathBuf::from("/skills"),
            source_info: create_synthetic_source_info("/skills", "user", SourceScope::User, None),
            disable_model_invocation: false,
            kind: if import.is_some() {
                SkillKind::Python
            } else {
                SkillKind::Markdown
            },
            python: import.map(|import_name| crate::skills::SkillPythonMetadata {
                import_name: import_name.to_string(),
                package_path: PathBuf::from("/skills"),
                pyproject_path: PathBuf::from("/skills/pyproject.toml"),
            }),
        }
    }

    /// Owns what the options borrow.
    struct Fixture {
        settings: SettingsManager,
        resources: LoadedResources,
        skills: Vec<Skill>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                settings: SettingsManager::in_memory(&crate::settings::Settings::default()),
                resources: LoadedResources::default(),
                skills: vec![
                    skill("web-search", Some("websearch")),
                    skill("refine", Some("refine")),
                    skill("agent-message", Some("agent_message")),
                ],
            }
        }

        fn options(&self) -> BuildSystemPromptOptions<'_> {
            BuildSystemPromptOptions {
                settings: &self.settings,
                resources: &self.resources,
                skills: &self.skills,
                selected_tools: vec![pa_types::ai::PYTHON_TOOL_NAME],
                model_prompt_extras: None,
                model_input: &[],
                cwd: "/w".to_string(),
                messages_path: Some("/log.jsonl".to_string()),
                generic_mcp_servers: Vec::new(),
                rlm_depth: 0,
                factory_child: None,
                refine_child: false,
                host: HostCapabilities::daemon(),
                cell_wait_budget: false,
                subagent_effort: None,
            }
        }
    }

    fn agents_file(content: &str) -> ContextFile {
        ContextFile {
            path: PathBuf::from("AGENTS.md"),
            content: content.to_string(),
        }
    }

    #[test]
    fn default_prompt_is_layered_with_static_prefix_first() {
        let breakdown = system_prompt_breakdown(&Fixture::new().options());
        let prompt = &breakdown.assembled;
        assert!(prompt.starts_with("# prime-agent harness"));
        assert_eq!(breakdown.segments[0].kind, SegmentKind::Static);
        assert_eq!(breakdown.segments[0].name, "core");
        let names: Vec<&str> = breakdown
            .segments
            .iter()
            .map(|segment| segment.name)
            .collect();
        assert_eq!(
            names[..6],
            [
                "core",
                "usage",
                "opinionated",
                "packages",
                "session-tools",
                "session-usage"
            ],
            "core/usage/opinionated layers, then the dynamic tail"
        );
        assert_eq!(
            &prompt[..breakdown.cached_prefix_len],
            format!(
                "{}\n\n{}\n\n{}",
                layers::core_base(/*is_child*/ false),
                layers::usage_base(/*is_child*/ false),
                layers::OPINIONATED_LAYER.trim()
            )
        );
        let tail = &prompt[breakdown.cached_prefix_len..];
        assert!(tail.contains("Working directory: /w"));
        assert!(tail.contains("Conversation log: /log.jsonl"));
        assert!(tail.contains("<available_skills>"));
        assert!(tail.contains("Recursive agent depth: 0 (root)"));
        assert!(tail.contains("Pre-installed Python packages: requests, httpx,"));
    }

    #[test]
    fn dynamic_tail_isolates_the_cached_prefix() {
        let base = Fixture::new();
        let mut with_context = Fixture::new();
        with_context.resources.agents_files = vec![agents_file("Rule one.")];
        let mut other_root = with_context.options();
        other_root.cwd = "/somewhere/else".to_string();
        other_root.messages_path = None;
        other_root.generic_mcp_servers = vec!["slack".to_string()];
        let left = system_prompt_breakdown(&base.options());
        let right = system_prompt_breakdown(&other_root);
        assert_eq!(
            left.assembled[..left.cached_prefix_len],
            right.assembled[..right.cached_prefix_len]
        );
        assert_eq!(left.cached_prefix_len, right.cached_prefix_len);
        assert!(right.assembled[right.cached_prefix_len..]
            .contains("Enabled generic MCP servers: `slack`"));

        let mut child_d1 = base.options();
        child_d1.rlm_depth = 1;
        let mut child_d2 = with_context.options();
        child_d2.rlm_depth = 2;
        child_d2.cwd = "/child/two".to_string();
        child_d2.generic_mcp_servers = vec!["slack".to_string()];
        let d1 = system_prompt_breakdown(&child_d1);
        let d2 = system_prompt_breakdown(&child_d2);
        assert_eq!(
            d1.assembled[..d1.cached_prefix_len],
            d2.assembled[..d2.cached_prefix_len],
            "sibling children across depths share a byte-identical static prefix"
        );
        assert!(
            d1.cached_prefix_len < left.cached_prefix_len,
            "child static prefix is slimmer than coordinator static prefix"
        );
        assert!(d2.assembled[d2.cached_prefix_len..]
            .contains("You are a child agent spawned by your parent agent."));
    }

    #[test]
    fn child_prompt_omits_coordinator_only_and_ui_skills() {
        let mut fixture = Fixture::new();
        let mut custom_coord = skill("custom-coord", None);
        custom_coord.coordinator_only = true;
        fixture.skills.extend([
            skill("goal", Some("goal")),
            skill("ponytail", None),
            skill("browser", Some("browser")),
            custom_coord,
        ]);

        let root_prompt = build_system_prompt(&fixture.options());
        assert!(root_prompt.contains("<name>refine</name>"));
        assert!(root_prompt.contains("<name>goal</name>"));
        assert!(root_prompt.contains("<name>ponytail</name>"));
        assert!(root_prompt.contains("<name>browser</name>"));
        assert!(root_prompt.contains("<name>custom-coord</name>"));
        assert!(root_prompt.contains("<name>web-search</name>"));
        assert!(root_prompt.contains("<name>agent-message</name>"));

        let mut child_opts = fixture.options();
        child_opts.rlm_depth = 1;
        let child_prompt = build_system_prompt(&child_opts);
        assert!(!child_prompt.contains("<name>refine</name>"));
        assert!(!child_prompt.contains("<name>goal</name>"));
        assert!(!child_prompt.contains("<name>ponytail</name>"));
        assert!(!child_prompt.contains("<name>browser</name>"));
        assert!(!child_prompt.contains("<name>custom-coord</name>"));
        assert!(child_prompt.contains("<name>web-search</name>"));
        assert!(child_prompt.contains("<name>agent-message</name>"));
    }

    #[test]
    fn subagent_effort_layer_matches_the_tier() {
        let cases = [
            (
                pa_types::ai::SubagentEffort::Low,
                "at most 1-2 focused workers via `rlm.spawn`",
            ),
            (
                pa_types::ai::SubagentEffort::Medium,
                "handles = await rlm.spawn_many(",
            ),
            (
                pa_types::ai::SubagentEffort::High,
                "do not work through multi-part tasks sequentially in the root session",
            ),
        ];
        for (effort, marker) in cases {
            let fixture = Fixture::new();
            let mut options = fixture.options();
            options.subagent_effort = Some(effort);
            let breakdown = system_prompt_breakdown(&options);
            let segment = breakdown
                .segments
                .iter()
                .find(|segment| segment.name == "subagent-effort")
                .expect("the effort layer renders");
            assert_eq!(segment.kind, SegmentKind::Dynamic);
            assert!(segment.text.contains(marker), "{}", segment.text);
            for condition in [
                "independent evidence",
                "disjoint deliverables",
                "critical path",
            ] {
                assert!(segment.text.contains(condition), "{effort}: {condition}");
            }
            assert!(segment
                .text
                .starts_with(&format!("# Subagent effort: {effort}\n\n")));
            assert!(
                breakdown.assembled[breakdown.cached_prefix_len..].contains(marker),
                "the effort layer stays in the dynamic tail"
            );
        }
    }

    #[test]
    fn subagent_effort_unset_and_off_add_no_layer() {
        let base = Fixture::new();
        let without = system_prompt_breakdown(&base.options());
        let mut with_off = base.options();
        with_off.subagent_effort = Some(pa_types::ai::SubagentEffort::Off);
        let off_breakdown = system_prompt_breakdown(&with_off);
        assert_eq!(
            off_breakdown, without,
            "subagent_effort=off must be byte-for-byte identical to unset"
        );
        assert!(!without
            .segments
            .iter()
            .any(|segment| segment.name == "subagent-effort"));

        let mut with = base.options();
        with.subagent_effort = Some(pa_types::ai::SubagentEffort::High);
        let with_layer = system_prompt_breakdown(&with);
        assert_eq!(
            without.cached_prefix_len, with_layer.cached_prefix_len,
            "the effort layer never touches the cached prefix"
        );
        let expected = format!(
            "{}\n\n{}",
            without.assembled,
            subagent_effort_section(pa_types::ai::SubagentEffort::High)
                .expect("high tier emits a prompt layer")
        );
        assert_eq!(
            with_layer.assembled, expected,
            "the effort layer is the only difference: one appended segment"
        );
    }

    #[test]
    fn delegation_rules_apply_before_effort_and_only_where_spawning_is_available() {
        let fixture = Fixture::new();
        let mut options = fixture.options();
        options.host = HostCapabilities::headless_print();
        let prompt = build_system_prompt(&options);
        for rule in [
            "one local Python pass",
            "File or item count alone is not a reason",
            "For homogeneous work, run a local pass first",
            "isolate=True",
            "the root advances unassigned work",
            "Do not duplicate a worker's assigned search or implementation",
            "verify key claims and integration points",
            "only to resolve a gap, failure, or conflict",
        ] {
            assert!(prompt.contains(rule), "missing delegation rule: {rule}");
        }

        options.subagent_effort = Some(pa_types::ai::SubagentEffort::High);
        options.rlm_depth = 1;
        options.refine_child = true;
        let refinement = build_system_prompt(&options);
        assert!(refinement.contains("Your final message is the refinement proposal"));
        options.host = HostCapabilities::bare();
        options.refine_child = false;
        for unavailable in [refinement, build_system_prompt(&options)] {
            assert!(!unavailable.contains("rlm.spawn"));
            assert!(!unavailable.contains("# Subagent effort"));
            assert!(!unavailable.contains("Before spawning"));
        }
    }

    #[test]
    fn attachments_require_visible_executable_skills_and_a_repl() {
        let mut fixture = Fixture::new();
        let mut disabled = skill("attach-image", Some("attach_image"));
        disabled.disable_model_invocation = true;
        let mut project = skill("attach-video", Some("attach_video"));
        project.source_info.scope = SourceScope::Project;
        for (tools, image, video) in [
            (vec!["python_repl"], disabled, project),
            (
                vec!["python_repl"],
                skill("attach-image", None),
                skill("attach-video", Some("other")),
            ),
            (
                vec!["bash"],
                skill("attach-image", Some("attach_image")),
                skill("attach-video", Some("attach_video")),
            ),
        ] {
            fixture.skills = vec![image, video];
            let mut options = fixture.options();
            options.selected_tools = tools;
            options.model_input = &[ModelInput::Image, ModelInput::Video];
            let prompt = build_system_prompt(&options);
            assert!(prompt.contains("Image input: this model can see images."));
            assert!(!prompt.contains("attach_image") && !prompt.contains("attach_video"));
            assert!(!prompt.contains("<available_skills>"));
        }
    }

    #[test]
    fn factory_child_gets_the_factory_line_instead_of_the_reply_line() {
        const REPLY: &str = "reply explicitly with `await agent_message.send(";
        const FINAL_MESSAGE: &str = "Your final message is this state's output";
        const EMIT: &str = "`await rlm.factory.emit(...)` before you finish";
        let fixture = Fixture::new();
        let mut child = fixture.options();
        child.rlm_depth = 1;
        let normal = build_system_prompt(&child);
        assert!(normal.contains(REPLY));
        assert!(!normal.contains(FINAL_MESSAGE) && !normal.contains(EMIT));
        child.factory_child = Some(FactoryChild::FinalMessage);
        let factory = build_system_prompt(&child);
        assert!(factory.contains(FINAL_MESSAGE));
        assert!(!factory.contains(REPLY) && !factory.contains(EMIT));
        child.factory_child = Some(FactoryChild::Emit);
        let emit = build_system_prompt(&child);
        assert!(emit.contains(EMIT));
        assert!(!emit.contains(REPLY) && !emit.contains(FINAL_MESSAGE));
    }

    #[test]
    fn custom_prompt_replaces_layers_keeps_tail() {
        let mut fixture = Fixture::new();
        fixture.resources.system_prompt = Some("Be terse.".to_string());
        fixture.resources.agents_files = vec![agents_file("Rule one.")];
        let mut options = fixture.options();
        options.model_prompt_extras = Some("Tier-2 guidance.");
        let breakdown = system_prompt_breakdown(&options);
        let prompt = &breakdown.assembled;
        assert!(prompt.starts_with("Be terse."));
        assert_eq!(breakdown.segments[0].name, "custom");
        assert!(prompt.contains("## AGENTS.md\n\nRule one."));
        assert!(prompt.contains("Working directory: /w"));
        assert!(prompt.contains("Current date: "));
        assert!(!prompt.contains("# prime-agent harness"));
        assert!(!prompt.contains("Tier-2 guidance."));
        assert!(breakdown
            .segments
            .iter()
            .all(|segment| !matches!(segment.name, "session-tools" | "session-usage")));
        assert!(!prompt.contains("rlm.ask("));
        assert!(!prompt.contains("rlm.spawn_many("));
    }

    #[test]
    fn mcp_servers_are_a_tail_segment() {
        let fixture = Fixture::new();
        let mut options = fixture.options();
        options.generic_mcp_servers = vec!["t".to_string(), "t".to_string()];
        let breakdown = system_prompt_breakdown(&options);
        let names: Vec<&str> = breakdown
            .segments
            .iter()
            .map(|segment| segment.name)
            .collect();
        assert!(names.contains(&"mcp-servers"));
        assert!(breakdown.assembled.contains("# Generic MCP Connections"));
        assert!(breakdown
            .assembled
            .contains("Enabled generic MCP servers: `t`."));
    }

    #[test]
    fn only_daemon_sessions_are_told_that_cells_auto_background() {
        let fixture = Fixture::new();
        assert!(build_system_prompt(&fixture.options()).contains("the cell auto-backgrounds"));
        let mut daemonless = fixture.options();
        daemonless.host = HostCapabilities::bare();
        let daemonless = build_system_prompt(&daemonless);
        assert!(
            !daemonless.contains("auto-backgrounds"),
            "no wait budget or wake is armed without a daemon"
        );
        assert!(daemonless.contains("Do not run long blocking work in a cell"));
    }

    #[test]
    fn daemonless_line_drops_the_stale_no_wake_claim() {
        // The line's one durable contract: it no longer tells daemonless
        // agents that background completions never wake them.
        let fixture = Fixture::new();
        let mut spawning = fixture.options();
        spawning.host = HostCapabilities::headless_print();
        assert!(!build_system_prompt(&spawning).contains("completions do not wake you"));

        let mut bare = fixture.options();
        bare.host = HostCapabilities::bare();
        assert!(!build_system_prompt(&bare).contains("completions do not wake you"));
    }

    #[test]
    fn the_cell_wait_line_names_where_the_completion_arrives() {
        const INBOX: &str = "its completion notice is delivered when it finishes (inline at low volume, or via `rlm.inbox.read()` during bursts)";
        const DIRECT: &str = "its completion notice is delivered directly when it finishes";
        let mut fixture = Fixture::new();
        let inbox = build_system_prompt(&fixture.options());
        assert!(inbox.contains(INBOX) && !inbox.contains(DIRECT));

        fixture.settings = SettingsManager::in_memory(&crate::settings::Settings {
            agent_inbox: Some(crate::settings::types::AgentInboxSettings {
                enabled: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        });
        let no_inbox = build_system_prompt(&fixture.options());
        assert!(!no_inbox.contains("rlm.inbox."));
        assert!(
            no_inbox.contains(DIRECT) && !no_inbox.contains(INBOX),
            "an inbox-disabled session gets direct completion notices"
        );
    }

    #[test]
    fn disabled_compaction_and_refinement_do_not_advertise_their_tools() {
        let mut fixture = Fixture::new();
        fixture.skills.push(skill("compact", Some("compact")));
        fixture.settings = SettingsManager::in_memory(&crate::settings::Settings {
            compaction: Some(crate::settings::types::CompactionSettings {
                agent_callable: Some(false),
                ..Default::default()
            }),
            harness_refinements: Some(false),
            ..Default::default()
        });
        let prompt = build_system_prompt(&fixture.options());
        assert!(prompt.contains("## Compaction"));
        for unavailable in [
            "compact.run(",
            "compact.status(",
            "refine.run(",
            "refine.status(",
            "<name>compact</name>",
            "<name>refine</name>",
        ] {
            assert!(!prompt.contains(unavailable), "unexpected {unavailable}");
        }
    }

    #[test]
    fn blocked_images_replace_the_vision_line_on_an_image_capable_model() {
        let mut fixture = Fixture::new();
        fixture
            .skills
            .push(skill("attach-image", Some("attach_image")));
        fixture.settings.set_block_images(true).unwrap();
        let mut options = fixture.options();
        options.model_input = &[ModelInput::Text, ModelInput::Image];
        let prompt = build_system_prompt(&options);
        assert!(prompt.contains("Image input: images are disabled by settings"));
        assert!(!prompt.contains("this model can see images"));
        assert!(!prompt.contains("attach_image"));
        assert!(!prompt.contains("<name>attach-image</name>"));
    }

    #[test]
    fn daemonless_cell_wait_line_keys_on_the_armed_budget() {
        // T-0328: a daemonless embedding with a completion lane arms the
        // cell wait budget, so its line must teach the auto-background
        // contract instead of the no-lane long-blocking-work warning.
        let fixture = Fixture::new();
        let mut budgeted = fixture.options();
        budgeted.host = HostCapabilities::headless_print();
        budgeted.cell_wait_budget = true;
        let budgeted_prompt = build_system_prompt(&budgeted);
        assert!(
            !budgeted_prompt.contains("Do not run long blocking work in a cell"),
            "the budgeted daemonless line must drop the no-lane warning: {budgeted_prompt}"
        );
        assert!(budgeted_prompt.contains("A cell that outlives its wait budget auto-backgrounds"));
        // The no-lane daemonless embedding keeps #3523's warning, and a
        // daemon session keeps its user-message wake claim.
        let mut bare = fixture.options();
        bare.host = HostCapabilities::bare();
        assert!(build_system_prompt(&bare).contains("Do not run long blocking work in a cell"));
        let mut daemon = fixture.options();
        daemon.cell_wait_budget = true;
        assert!(build_system_prompt(&daemon).contains("ends the wait early"));
    }

    #[test]
    fn model_prompt_extras_form_the_last_static_segment() {
        let fixture = Fixture::new();
        let mut options = fixture.options();
        options.model_prompt_extras = Some("Tier-2 guidance.");
        let breakdown = system_prompt_breakdown(&options);
        let names: Vec<&str> = breakdown
            .segments
            .iter()
            .map(|segment| segment.name)
            .collect();
        assert_eq!(
            names[..5],
            ["core", "usage", "opinionated", "model-prompts", "packages"],
            "extras are the last static segment, directly before the dynamic tail"
        );
    }
}
