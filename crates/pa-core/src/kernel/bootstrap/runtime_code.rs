//! The runtime bootstrap code injected into each kernel right after start or
//! restore: binds the `rlm`, `bash`, and MCP surfaces and pre-imports every
//! Python skill.

use std::fmt::Write as _;

use pa_types::skill_triggers::SkillTriggerSpec;

use super::{KernelPythonSkill, KernelSkillMetadata};

/// Shared Python wrapper helpers for callable skill modules (`await <skill>(...)`).
const PYTHON_SKILL_WRAPPER_HELPERS_CODE: &str = r#"
import inspect as _prime_agent_inspect
import types as _prime_agent_types

if "_PrimeAgentCallableSkillModule" not in globals():
    class _PrimeAgentCallableSkillModule(_prime_agent_types.ModuleType):
        async def __call__(self, *args, **kwargs):
            result = self.run(*args, **kwargs)
            if _prime_agent_inspect.isawaitable(result):
                return await result
            return result

if "_prime_agent_wrap_skill_module" not in globals():
    def _prime_agent_wrap_skill_module(module):
        run = getattr(module, "run", None)
        if not callable(run):
            return module
        if isinstance(module, _PrimeAgentCallableSkillModule):
            return module
        wrapped = _PrimeAgentCallableSkillModule(module.__name__)
        wrapped.__dict__.update(module.__dict__)
        try:
            wrapped.__signature__ = _prime_agent_inspect.signature(run)
        except Exception:
            pass
        doc = getattr(run, "__doc__", None)
        if doc:
            wrapped.__doc__ = doc
        _prime_agent_sys.modules[module.__name__] = wrapped
        return wrapped
"#;

/// Line the runtime bootstrap prints when one or more pre-imported Python skills failed to import.
/// The host scans the bootstrap cell's stdout for this marker.
pub const PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER: &str =
    "__PRIME_AGENT_PYTHON_SKILL_IMPORT_ERRORS__";

/// Failed skill imports reported by a bootstrap cell: `(import name, import error)` pairs in import
/// order (TS `UnavailablePythonSkills = Record<string, string>`).
pub type UnavailablePythonSkills = Vec<(String, String)>;

/// Extract the unavailable-skill report a bootstrap cell printed, or `None` when it printed none:
/// the marker must be followed by a JSON object with at least one non-empty string value.
#[must_use]
pub fn parse_unavailable_python_skills(stdout: &str) -> Option<UnavailablePythonSkills> {
    let at = stdout.find(PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER)?;
    let raw = stdout[at + PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER.len()..].trim();
    let parsed = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw).ok()?;
    let errors = parsed
        .into_iter()
        .filter_map(|(name, error)| {
            let error = error.as_str()?;
            (!error.is_empty()).then(|| (name, error.to_string()))
        })
        .collect::<UnavailablePythonSkills>();
    (!errors.is_empty()).then_some(errors)
}

const RLM_BOOTSTRAP_HEADER_CODE: &str =
    "import asyncio\nimport os as _prime_agent_os\n\n_prime_agent_os.environ[\"NO_COLOR\"] = \"1\"";

const RLM_BOOTSTRAP_RUNTIME_HEAD_CODE: &str = "
try:
    import rlm as _prime_agent_rlm_module
    rlm = _prime_agent_rlm_module.rlm
    bash = _prime_agent_rlm_module.bash
    import rlm.mcp as mcp
";

/// One line inside the bootstrap's try block, emitted only when the host
/// registered the [`crate::kernel::shared::BASH_COMPLETED_REQUEST_TYPE`]
/// handler: turns the runtime's bounded `await bash()` on. Without
/// the notice nothing wakes a cell that ended its turn on a degraded command,
/// so daemonless sessions keep the unbounded await.
const RLM_BOOTSTRAP_BASH_NOTICES_LINE_CODE: &str =
    "    _prime_agent_rlm_module._set_completion_notices_wired(True)\n";

const RLM_BOOTSTRAP_RUNTIME_TAIL_CODE: &str = r#"
except Exception as _prime_agent_rlm_error:
    _PRIME_AGENT_RLM_IMPORT_ERROR = str(_prime_agent_rlm_error)

    class _PrimeAgentMissingRlm:
        def _raise_missing(self):
            raise RuntimeError(
                "prime-agent-runtime is not installed in this kernel. "
                "Remove ~/.prime/agent/kernel-venv so prime-agent can rebuild it, or set "
                "PRIME_AGENT_KERNEL_PYTHON to a kernel environment with prime-agent-runtime installed. "
                f"Import error: {_PRIME_AGENT_RLM_IMPORT_ERROR}"
            )

        async def spawn(self, prompt, **kwargs):
            self._raise_missing()

        async def find_models(self, query="", limit=8):
            self._raise_missing()

        async def create_session(self, prompt, **kwargs):
            self._raise_missing()

        async def list_subagents(self):
            self._raise_missing()

        async def delete_subagent(self, target):
            self._raise_missing()

    rlm = _PrimeAgentMissingRlm()

    def bash(command, persistent=False):
        rlm._raise_missing()
"#;

/// The selected-source skill loader: when `package_path/src/<name>/__init__.py` exists, load
/// that file instead of whatever `import <name>` resolves first. The bootstrap, skill-trigger
/// injection, and readiness probe (`venv::probe`) all run this one definition, so they agree on
/// whether a skill loads.
pub(super) const SKILL_LOADER_CODE: &str = r#"
import importlib as _prime_agent_importlib
import importlib.util as _prime_agent_importlib_util
import os as _prime_agent_os
import sys as _prime_agent_sys

def _prime_agent_import_skill_module(name, package_path, *, allow_fallback=True):
    selected_init = _prime_agent_os.path.join(package_path, "src", name, "__init__.py")
    if not _prime_agent_os.path.isfile(selected_init):
        if not allow_fallback:
            raise ImportError(f"skill trigger source not found: {selected_init}")
        return _prime_agent_importlib.import_module(name)
    selected_real = _prime_agent_os.path.realpath(selected_init)
    if allow_fallback:
        try:
            existing_spec = _prime_agent_importlib_util.find_spec(name)
        except Exception:
            existing_spec = None
        if (
            existing_spec is not None
            and existing_spec.origin
            and _prime_agent_os.path.realpath(existing_spec.origin) == selected_real
        ):
            return _prime_agent_importlib.import_module(name)
    prefix = name + "."
    for loaded_name in list(_prime_agent_sys.modules):
        if loaded_name == name or loaded_name.startswith(prefix):
            _prime_agent_sys.modules.pop(loaded_name, None)
    spec = _prime_agent_importlib_util.spec_from_file_location(
        name,
        selected_init,
        submodule_search_locations=[_prime_agent_os.path.dirname(selected_init)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load selected skill source {selected_init}")
    module = _prime_agent_importlib_util.module_from_spec(spec)
    _prime_agent_sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        for loaded_name in list(_prime_agent_sys.modules):
            if loaded_name == name or loaded_name.startswith(prefix):
                _prime_agent_sys.modules.pop(loaded_name, None)
        raise
    return module
"#;

/// The code the session injects right after kernel start/restore: binds the `rlm`, `bash`, and MCP
/// surfaces, imports every Python skill. `bash_notices_wired` emits the bounded-await toggle only
/// when the host registers the bash completion notice.
#[must_use]
pub fn build_rlm_bootstrap_code(
    python_skills: &[KernelPythonSkill],
    bash_notices_wired: bool,
) -> String {
    build_rlm_bootstrap_code_with_skills(python_skills, &[], bash_notices_wired)
}

/// Same as [`build_rlm_bootstrap_code`], plus synchronous registration of
/// `skill_catalog` into `rlm.skills._register(...)` for on-demand skill lookup.
#[must_use]
pub(crate) fn build_rlm_bootstrap_code_with_skills(
    python_skills: &[KernelPythonSkill],
    skill_catalog: &[KernelSkillMetadata],
    bash_notices_wired: bool,
) -> String {
    let mut runtime_code = String::from(RLM_BOOTSTRAP_RUNTIME_HEAD_CODE);
    if bash_notices_wired {
        runtime_code.push_str(RLM_BOOTSTRAP_BASH_NOTICES_LINE_CODE);
    }
    let skills_json = serde_json::to_string(skill_catalog).unwrap_or_else(|_| "[]".to_string());
    let skills_json_literal =
        serde_json::to_string(&skills_json).unwrap_or_else(|_| "\"[]\"".to_string());
    let _ = writeln!(
        runtime_code,
        "    import json as _prime_agent_skills_json\n    if hasattr(rlm, \"skills\"):\n        rlm.skills._register(_prime_agent_skills_json.loads({skills_json_literal}))"
    );
    runtime_code.push_str(RLM_BOOTSTRAP_RUNTIME_TAIL_CODE);
    let base_code = format!("{RLM_BOOTSTRAP_HEADER_CODE}\n\n{runtime_code}");
    // TS: `[...new Set(pythonSkills.map(...))]` — first-seen order, so the pre-import loop follows
    // the session's skill discovery order. Carry each skill's selected `package_path` so an
    // explicit `PRIME_AGENT_KERNEL_PYTHON` interpreter cannot silently substitute an unrelated
    // installed package with the same import name (discussion #3971).
    let mut imports: Vec<(&str, String)> = Vec::new();
    for skill in python_skills {
        let import_name = skill.import_name.as_str();
        if !imports.iter().any(|(seen, _)| *seen == import_name) {
            imports.push((
                import_name,
                skill.package_path.to_string_lossy().into_owned(),
            ));
        }
    }
    if imports.is_empty() {
        return base_code;
    }
    let imports_json = serde_json::to_string(&imports).unwrap_or_else(|_| "[]".to_string());
    let loader_code = SKILL_LOADER_CODE.trim();
    let wrapper_helpers = PYTHON_SKILL_WRAPPER_HELPERS_CODE.trim();
    format!(
        r#"
{base_code}

{loader_code}

{wrapper_helpers}

class _PrimeAgentUnavailableSkill:
    def __init__(self, name, error):
        self.__name__ = name
        self._prime_agent_import_error = error
        self.__doc__ = f"Python skill {{name}} is unavailable: {{error}}"

    def _prime_agent_unavailable(self):
        return (
            f"Python skill {{self.__name__}} is unavailable in this kernel. "
            f"Import error: {{self._prime_agent_import_error}}"
        )

    def __getattr__(self, attribute):
        # Protocol probes (import's __spec__, pickling, copy) must see a missing attribute.
        if attribute.startswith("__") and attribute.endswith("__"):
            raise AttributeError(attribute)
        raise RuntimeError(self._prime_agent_unavailable())

    def __call__(self, *args, **kwargs):
        raise RuntimeError(self._prime_agent_unavailable())

    def __repr__(self):
        return f"<unavailable Python skill {{self.__name__!r}}: {{self._prime_agent_import_error}}>"

_PRIME_AGENT_SKILL_IMPORT_ERRORS = {{}}

for _prime_agent_skill_name, _prime_agent_skill_path in {imports_json}:
    try:
        globals()[_prime_agent_skill_name] = _prime_agent_wrap_skill_module(
            _prime_agent_import_skill_module(_prime_agent_skill_name, _prime_agent_skill_path)
        )
    except Exception as _prime_agent_skill_error:
        # An empty exception message would otherwise be dropped by the
        # host-side parser; fall back to the exception type name.
        _prime_agent_skill_error_text = (
            str(_prime_agent_skill_error) or type(_prime_agent_skill_error).__name__
        )
        _PRIME_AGENT_SKILL_IMPORT_ERRORS[_prime_agent_skill_name] = _prime_agent_skill_error_text
        globals()[_prime_agent_skill_name] = _prime_agent_sys.modules[_prime_agent_skill_name] = (
            _PrimeAgentUnavailableSkill(_prime_agent_skill_name, _prime_agent_skill_error_text)
        )

if _PRIME_AGENT_SKILL_IMPORT_ERRORS:
    import json as _prime_agent_json
    print(
        "{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}"
        + _prime_agent_json.dumps(_PRIME_AGENT_SKILL_IMPORT_ERRORS)
    )
"#
    )
    .trim()
    .to_string()
}

/// Build the Python cell code that injects one or more skill triggers directly from
/// `<packagePath>/src/<importName>/__init__.py` via `importlib.util.spec_from_file_location`
/// and `_prime_agent_wrap_skill_module`, without mutating `sys.path`, `kernel-venv`, or
/// `rlm.skills`.
#[must_use]
pub fn build_skill_trigger_inject_code(triggers: &[SkillTriggerSpec]) -> String {
    if triggers.is_empty() {
        return String::new();
    }
    let pairs: Vec<(&str, &str)> = triggers
        .iter()
        .map(|trigger| (trigger.import_name.as_str(), trigger.package_path.as_str()))
        .collect();
    let pairs_json = serde_json::to_string(&pairs).unwrap_or_else(|_| "[]".to_string());
    let loader_code = SKILL_LOADER_CODE.trim();
    let wrapper_helpers = PYTHON_SKILL_WRAPPER_HELPERS_CODE.trim();
    format!(
        r"
{loader_code}

{wrapper_helpers}

for _prime_agent_trigger_name, _prime_agent_trigger_path in {pairs_json}:
    try:
        globals()[_prime_agent_trigger_name] = _prime_agent_wrap_skill_module(
            _prime_agent_import_skill_module(
                _prime_agent_trigger_name,
                _prime_agent_trigger_path,
                allow_fallback=False,
            )
        )
    except Exception:
        globals().pop(_prime_agent_trigger_name, None)
        raise
"
    )
    .trim()
    .to_string()
}

/// Build the Python cell code that unloads a skill trigger by removing `import_name`
/// and any `import_name.*` submodules from `sys.modules` and popping `import_name`
/// from `globals()`.
#[must_use]
pub fn build_skill_trigger_unload_code(import_name: &str) -> String {
    let name_literal = serde_json::to_string(import_name).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        r#"
import sys as _prime_agent_sys

_prime_agent_unload_name = {name_literal}
_prime_agent_unload_prefix = _prime_agent_unload_name + "."
for _prime_agent_loaded_name in list(_prime_agent_sys.modules):
    if (
        _prime_agent_loaded_name == _prime_agent_unload_name
        or _prime_agent_loaded_name.startswith(_prime_agent_unload_prefix)
    ):
        _prime_agent_sys.modules.pop(_prime_agent_loaded_name, None)
globals().pop(_prime_agent_unload_name, None)
"#
    )
    .trim()
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn bootstrap_code_without_skills_binds_rlm() {
        let code = build_rlm_bootstrap_code(&[], false);
        assert!(code.contains("import rlm as _prime_agent_rlm_module"));
        assert!(!code.contains("_PrimeAgentUnavailableSkill"));
    }

    #[test]
    fn bootstrap_turns_the_bounded_bash_default_on_only_with_notices() {
        let daemonless = build_rlm_bootstrap_code(&[], false);
        let noticed = build_rlm_bootstrap_code(&[], true);
        assert!(
            noticed.contains("_set_completion_notices_wired(True)"),
            "the wired bootstrap must enable the bounded bash default: {noticed}"
        );
        assert!(
            !daemonless.contains("_set_completion_notices_wired"),
            "the daemonless bootstrap must not emit the toggle: {daemonless}"
        );
    }

    #[test]
    fn bootstrap_code_registers_skill_catalog_synchronously() {
        let dir = tempfile::tempdir().unwrap();
        let skill_dir = dir.path().join("demo-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        let skill_md = skill_dir.join("SKILL.md");
        std::fs::write(
            &skill_md,
            "---\nname: demo-skill\ndescription: Demo \"quoted\" skill.\n---\n# Demo\nBody text.",
        )
        .unwrap();
        let catalog = vec![KernelSkillMetadata {
            name: "demo-skill".into(),
            kind: "markdown".into(),
            description: "Demo \"quoted\" skill.".into(),
            file_path: skill_md.display().to_string(),
            base_dir: skill_dir.display().to_string(),
            python_import: None,
        }];
        let code = build_rlm_bootstrap_code_with_skills(&[], &catalog, false);
        assert!(code.contains("rlm.skills._register("), "{code}");
        assert!(code.contains("demo-skill"), "{code}");

        let runtime_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .join("prime-agent-runtime/src");
        let python = [
            std::env::var("HOME")
                .ok()
                .map(|h| format!("{h}/.prime/agent/kernel-venv/bin/python")),
            Some("python3.11".into()),
            Some("python3.12".into()),
        ]
        .into_iter()
        .flatten()
        .find(|bin| {
            std::process::Command::new(bin)
                .args([
                    "-I",
                    "-B",
                    "-c",
                    "import sys; assert sys.version_info >= (3, 11)",
                ])
                .status()
                .is_ok_and(|status| status.success())
        });
        let Some(python) = python else {
            return;
        };
        let script = format!(
            "import sys\nsys.path.insert(0, {runtime:?})\n{code}\n\
             assert [s['name'] for s in rlm.skills.list()] == ['demo-skill']\n\
             assert [s['name'] for s in rlm.skills.search('quoted')] == ['demo-skill']\n\
             assert rlm.skills.info('demo-skill')['base_dir'] == {base_dir:?}\n\
             body = rlm.skills.read('demo-skill')\n\
             assert 'References are relative to ' in body and '# Demo\\nBody text.' in body\n\
             print('OK_SKILLS_BOOTSTRAP')\n",
            runtime = runtime_src.to_string_lossy(),
            base_dir = skill_dir.display().to_string(),
        );
        let output = std::process::Command::new(python)
            .args(["-I", "-B", "-c", &script])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("OK_SKILLS_BOOTSTRAP"));
    }

    #[test]
    fn bootstrap_code_imports_skills() {
        let skills = vec![KernelPythonSkill {
            name: "edit".into(),
            import_name: "edit".into(),
            package_path: PathBuf::from("/pkg/edit"),
            pyproject_path: PathBuf::from("/pkg/edit/pyproject.toml"),
        }];
        let code = build_rlm_bootstrap_code(&skills, false);
        assert!(code.contains("_prime_agent_import_skill_module"));
        assert!(code.contains(r#""edit""#));
        assert!(code.contains("/pkg/edit"));
        assert!(code.contains("_PrimeAgentUnavailableSkill"));
    }

    #[test]
    fn bootstrap_binds_skill_import_to_selected_source_over_installed_homonym() {
        let Some(python) = ["python3.11", "python3"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .args(["-I", "-B", "-c", "pass"])
                .status()
                .is_ok_and(|status| status.success())
        }) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let site = dir.path().join("site");
        std::fs::create_dir_all(site.join("homonym")).unwrap();
        std::fs::write(
            site.join("homonym/__init__.py"),
            "def run():
    return 'installed-homonym'
",
        )
        .unwrap();

        let skill_dir = dir.path().join("selected-skill");
        std::fs::create_dir_all(skill_dir.join("src/homonym")).unwrap();
        std::fs::write(
            skill_dir.join("src/homonym/helper.py"),
            "VALUE = 'selected-source'
",
        )
        .unwrap();
        std::fs::write(
            skill_dir.join("src/homonym/__init__.py"),
            "from .helper import VALUE
def run():
    return VALUE
",
        )
        .unwrap();

        let skill = KernelPythonSkill {
            name: "homonym".into(),
            import_name: "homonym".into(),
            package_path: skill_dir.clone(),
            pyproject_path: skill_dir.join("pyproject.toml"),
        };
        let bootstrap = build_rlm_bootstrap_code(&[skill], false);
        let script = format!(
            "import sys
sys.path.insert(0, {site:?})
{bootstrap}
assert homonym.run() == 'selected-source', homonym.run()
assert _PRIME_AGENT_SKILL_IMPORT_ERRORS == {{}}, _PRIME_AGENT_SKILL_IMPORT_ERRORS
print('OK_SELECTED')
",
            site = site.to_string_lossy(),
        );
        let output = std::process::Command::new(python)
            .args(["-I", "-B", "-c", &script])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stdout: {}
stderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("OK_SELECTED"));
    }

    #[test]
    fn bootstrap_reports_selected_source_dependency_error_instead_of_falling_back_to_homonym() {
        let Some(python) = ["python3.11", "python3"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .args(["-I", "-B", "-c", "pass"])
                .status()
                .is_ok_and(|status| status.success())
        }) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let site = dir.path().join("site");
        std::fs::create_dir_all(site.join("homonym")).unwrap();
        std::fs::write(
            site.join("homonym/__init__.py"),
            "def run():
    return 'installed-homonym'
",
        )
        .unwrap();

        let skill_dir = dir.path().join("broken-skill");
        std::fs::create_dir_all(skill_dir.join("src/homonym")).unwrap();
        std::fs::write(
            skill_dir.join("src/homonym/__init__.py"),
            "import _nonexistent_dep_t0112
def run():
    return 'selected-source'
",
        )
        .unwrap();

        let skill = KernelPythonSkill {
            name: "homonym".into(),
            import_name: "homonym".into(),
            package_path: skill_dir.clone(),
            pyproject_path: skill_dir.join("pyproject.toml"),
        };
        let bootstrap = build_rlm_bootstrap_code(&[skill], false);
        let script = format!(
            "import sys
sys.path.insert(0, {site:?})
{bootstrap}
assert isinstance(homonym, _PrimeAgentUnavailableSkill), type(homonym)
assert 'homonym' in _PRIME_AGENT_SKILL_IMPORT_ERRORS
assert '_nonexistent_dep_t0112' in _PRIME_AGENT_SKILL_IMPORT_ERRORS['homonym']
assert isinstance(sys.modules['homonym'], _PrimeAgentUnavailableSkill)
print('OK_UNAVAILABLE')
",
            site = site.to_string_lossy(),
        );
        let output = std::process::Command::new(python)
            .args(["-I", "-B", "-c", &script])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stdout: {}
stderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("OK_UNAVAILABLE"));
    }

    /// The TS #2381 parser table: marker+JSON, noise-prefixed marker, no marker, non-JSON payload
    /// all land where the host-side report decides notice vs silence.
    #[test]
    fn parse_unavailable_python_skills_table() {
        let cases: Vec<(String, Option<UnavailablePythonSkills>)> = vec![
            (
                format!(
                    "{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}{{\"websearch\":\"No module named 'websearch'\"}}\n"
                ),
                Some(vec![("websearch".into(), "No module named 'websearch'".into())]),
            ),
            (
                format!("noise\n{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}{{\"edit\":\"boom\"}}"),
                Some(vec![("edit".into(), "boom".into())]),
            ),
            ("some unrelated kernel output".to_string(), None),
            (format!("{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}not json"), None),
            (format!("{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}{{}}"), None),
        ];
        for (stdout, expected) in cases {
            assert_eq!(
                parse_unavailable_python_skills(&stdout),
                expected,
                "{stdout}"
            );
        }
    }

    #[test]
    fn parse_unavailable_python_skills_drops_non_string_and_empty_values() {
        // Non-string values and empty messages drop (TS keeps only
        // non-empty string entries); ordering follows the marker's JSON.
        let stdout = format!(
            "{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}{{\"edit\":\"boom\",\"null_skill\":null,\"list_skill\":[1],\"empty_skill\":\"\",\"websearch\":\"No module named 'websearch'\"}}"
        );
        assert_eq!(
            parse_unavailable_python_skills(&stdout),
            Some(vec![
                ("edit".into(), "boom".into()),
                ("websearch".into(), "No module named 'websearch'".into()),
            ])
        );
        // A report whose every value drops stays silent.
        let stdout = format!("{PYTHON_SKILL_IMPORT_ERROR_REPORT_MARKER}{{\"empty_skill\":\"\"}}");
        assert_eq!(parse_unavailable_python_skills(&stdout), None);
    }

    #[test]
    fn skill_trigger_inject_and_unload_run_outside_sys_path_and_never_touch_rlm_skills() {
        let Some(python) = ["python3", "python"].into_iter().find(|bin| {
            std::process::Command::new(bin)
                .arg("--version")
                .output()
                .is_ok_and(|out| out.status.success())
        }) else {
            return;
        };

        let dir = tempfile::tempdir().unwrap();
        let pkg_dir = dir.path().join("staged-offload");
        let mod_dir = pkg_dir.join("src").join("offload");
        std::fs::create_dir_all(&mod_dir).unwrap();
        std::fs::write(
            mod_dir.join("helper.py"),
            "def label(x):\n    return f'offloaded:{x}'\n",
        )
        .unwrap();
        std::fs::write(
            mod_dir.join("__init__.py"),
            "from offload.helper import label\n\nasync def run(x):\n    \"\"\"Run offload.\"\"\"\n    return label(x)\n",
        )
        .unwrap();

        let spec = SkillTriggerSpec {
            trigger_id: "offload".to_string(),
            import_name: "offload".to_string(),
            package_path: pkg_dir.to_string_lossy().into_owned(),
            mode: pa_types::skill_triggers::SkillTriggerMode::Session,
            inherit_children: true,
        };
        let inject = build_skill_trigger_inject_code(std::slice::from_ref(&spec));
        let unload = build_skill_trigger_unload_code("offload");

        assert!(inject.contains("spec_from_file_location"));
        assert!(inject.contains("_prime_agent_wrap_skill_module"));
        assert!(!inject.contains("rlm.skills"));

        let driver = format!(
            r#"
import asyncio, sys, types
sys_path_before = list(sys.path)
registered_skills = []
class _FakeSkills:
    def _register(self, items):
        registered_skills.extend(items)
    def list(self):
        return list(registered_skills)
rlm = types.SimpleNamespace(skills=_FakeSkills())

{inject}

assert list(sys.path) == sys_path_before, f"sys.path mutated: {{sys.path}}"
assert rlm.skills.list() == [], f"rlm.skills polluted: {{rlm.skills.list()}}"
assert "offload" in globals()
assert "offload" in sys.modules
assert "offload.helper" in sys.modules
assert asyncio.run(offload("job-1")) == "offloaded:job-1"
assert offload.__doc__ == "Run offload."

{unload}

assert "offload" not in globals()
assert "offload" not in sys.modules
assert "offload.helper" not in sys.modules
print("OK")
"#
        );

        let output = std::process::Command::new(python)
            .arg("-I")
            .arg("-c")
            .arg(&driver)
            .output()
            .expect("run python");
        assert!(
            output.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "OK");
    }
}
