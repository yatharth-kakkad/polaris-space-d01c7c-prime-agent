//! Skill Trigger wire and domain types: per-session Python direct skills injected
//! on demand via daemon RPC (`activate_skill_trigger` / `deactivate_skill_trigger` /
//! `list_skill_triggers`), kept strictly isolated from `~/.prime/agent/skills/**` and
//! `kernel-venv`.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Maximum length in characters for `triggerId` and `importName`.
pub const MAX_SKILL_TRIGGER_IDENT_LEN: usize = 64;

/// Lifetime mode for an activated skill trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillTriggerMode {
    /// Active until deactivated or kernel restart; never re-injected across restarts
    /// and never inherited by spawned children.
    #[default]
    OneShot,
    /// Persists on the session's kernel provisioner across kernel restarts and
    /// compaction restores; may be inherited by spawned children when `inheritChildren` is true.
    Session,
}

/// Wire and provisioner specification for one activated skill trigger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkillTriggerSpec {
    pub trigger_id: String,
    pub import_name: String,
    pub package_path: String,
    #[serde(default)]
    pub mode: SkillTriggerMode,
    #[serde(default)]
    pub inherit_children: bool,
}

impl SkillTriggerSpec {
    /// Normalize invariants on a trigger spec: `one_shot` triggers are never inherited by children.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        if self.mode == SkillTriggerMode::OneShot {
            self.inherit_children = false;
        }
        self
    }

    /// Whether this trigger should be propagated to spawned RLM child sessions.
    #[must_use]
    pub fn is_inheritable(&self) -> bool {
        self.mode == SkillTriggerMode::Session && self.inherit_children
    }

    /// Validate `triggerId`, `importName`, and `packagePath` strictly.
    ///
    /// # Errors
    ///
    /// Returns a human-readable validation error if any field violates the trigger contract
    /// or `src/<importName>/__init__.py` does not exist under `packagePath`.
    pub fn validate(&self) -> Result<(), String> {
        validate_trigger_id(&self.trigger_id)?;
        validate_import_name(&self.import_name)?;
        validate_package_path(&self.package_path, &self.import_name)?;
        Ok(())
    }
}

/// Validate a skill trigger identifier (`[a-z0-9_-]+`, 1..=64 chars).
///
/// # Errors
///
/// Returns an error when `trigger_id` is empty, exceeds 64 characters, or contains
/// characters outside `[a-z0-9_-]`.
pub fn validate_trigger_id(trigger_id: &str) -> Result<(), String> {
    if trigger_id.is_empty() {
        return Err("triggerId must not be empty".to_string());
    }
    if trigger_id.len() > MAX_SKILL_TRIGGER_IDENT_LEN {
        return Err(format!(
            "triggerId exceeds maximum length of {MAX_SKILL_TRIGGER_IDENT_LEN} characters"
        ));
    }
    if !trigger_id
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "Invalid triggerId \"{trigger_id}\": must match ^[a-z0-9_-]+$"
        ));
    }
    Ok(())
}

/// Python 3 keywords plus reserved harness/core-stdlib names that a skill trigger
/// must never shadow in the kernel namespace.
const RESERVED_IMPORT_NAMES: &[&str] = &[
    // Python 3 keywords
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    // Harness runtime & critical Python stdlib modules
    "rlm",
    "bash",
    "mcp",
    "os",
    "sys",
    "builtins",
    "asyncio",
    "importlib",
    "inspect",
    "types",
    "json",
    "IPython",
    "ipykernel",
];

/// Validate a Python import name (`^[A-Za-z_][A-Za-z0-9_]*$`, 1..=64 chars, no dunder/reserved).
///
/// # Errors
///
/// Returns an error when `import_name` is empty, exceeds 64 characters, is not an ASCII
/// Python identifier, is a dunder/internal name, or collides with a Python keyword or
/// reserved harness/stdlib name.
pub fn validate_import_name(import_name: &str) -> Result<(), String> {
    if import_name.is_empty() {
        return Err("importName must not be empty".to_string());
    }
    if import_name.len() > MAX_SKILL_TRIGGER_IDENT_LEN {
        return Err(format!(
            "importName exceeds maximum length of {MAX_SKILL_TRIGGER_IDENT_LEN} characters"
        ));
    }
    let bytes = import_name.as_bytes();
    let valid_start = bytes[0].is_ascii_alphabetic() || bytes[0] == b'_';
    let valid_rest = bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
    if !valid_start || !valid_rest {
        return Err(format!(
            "Invalid importName \"{import_name}\": must match ^[A-Za-z_][A-Za-z0-9_]*$"
        ));
    }
    if import_name.starts_with("__") || import_name.ends_with("__") {
        return Err(format!(
            "Invalid importName \"{import_name}\": dunder names are not allowed"
        ));
    }
    if import_name.starts_with("_prime_agent") {
        return Err(format!(
            "Invalid importName \"{import_name}\": reserved internal prefix"
        ));
    }
    if RESERVED_IMPORT_NAMES.contains(&import_name) {
        return Err(format!(
            "Invalid importName \"{import_name}\": reserved Python or runtime identifier"
        ));
    }
    Ok(())
}

/// Validate that `package_path` is an existing absolute directory containing
/// `src/<import_name>/__init__.py`.
///
/// # Errors
///
/// Returns an error when `package_path` is empty, relative, does not exist as a directory,
/// or lacks `src/<import_name>/__init__.py`.
pub fn validate_package_path(package_path: &str, import_name: &str) -> Result<(), String> {
    if package_path.is_empty() {
        return Err("packagePath must not be empty".to_string());
    }
    let root = Path::new(package_path);
    if !root.is_absolute() {
        return Err(format!(
            "Invalid packagePath \"{package_path}\": must be an absolute path"
        ));
    }
    if !root.is_dir() {
        return Err(format!(
            "Invalid packagePath \"{package_path}\": directory does not exist"
        ));
    }
    let init_file = root.join("src").join(import_name).join("__init__.py");
    if !init_file.is_file() {
        return Err(format!(
            "Invalid packagePath \"{package_path}\": missing {}",
            init_file.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_trigger_package(dir: &Path, import_name: &str) -> String {
        let pkg_dir = dir.join(format!("pkg-{import_name}"));
        let mod_dir = pkg_dir.join("src").join(import_name);
        std::fs::create_dir_all(&mod_dir).unwrap();
        std::fs::write(mod_dir.join("__init__.py"), "def run(): return 'ok'\n").unwrap();
        pkg_dir.to_string_lossy().into_owned()
    }

    #[test]
    fn valid_spec_passes_and_normalizes_one_shot_inheritance() {
        let dir = tempfile::tempdir().unwrap();
        let pkg = write_trigger_package(dir.path(), "offload");
        let spec = SkillTriggerSpec {
            trigger_id: "offload-gpu_1".to_string(),
            import_name: "offload".to_string(),
            package_path: pkg,
            mode: SkillTriggerMode::OneShot,
            inherit_children: true,
        };
        assert_eq!(spec.validate(), Ok(()));
        let normalized = spec.normalized();
        assert!(!normalized.inherit_children);
        assert!(!normalized.is_inheritable());

        let session_spec = SkillTriggerSpec {
            mode: SkillTriggerMode::Session,
            inherit_children: true,
            ..normalized
        };
        assert!(session_spec.is_inheritable());
    }

    #[test]
    fn rejects_invalid_trigger_ids() {
        for bad in [
            "",
            "UpperCase",
            "has space",
            "bad/slash",
            "a.b",
            &"a".repeat(65),
        ] {
            assert!(
                validate_trigger_id(bad).is_err(),
                "triggerId {bad:?} should fail validation"
            );
        }
        assert!(validate_trigger_id(&"a".repeat(64)).is_ok());
    }

    #[test]
    fn rejects_invalid_and_reserved_import_names() {
        for bad in [
            "",
            "123abc",
            "bad-hyphen",
            "has.dot",
            "__init__",
            "__main__",
            "foo__",
            "_prime_agent_wrap",
            "rlm",
            "bash",
            "mcp",
            "os",
            "sys",
            "builtins",
            "import",
            "async",
            &"x".repeat(65),
        ] {
            assert!(
                validate_import_name(bad).is_err(),
                "importName {bad:?} should fail validation"
            );
        }
        assert!(validate_import_name("offload").is_ok());
        assert!(validate_import_name("_helper_1").is_ok());
    }

    #[test]
    fn rejects_relative_missing_or_incomplete_package_paths() {
        let dir = tempfile::tempdir().unwrap();
        assert!(validate_package_path("", "offload").is_err());
        assert!(validate_package_path("relative/path", "offload").is_err());
        assert!(validate_package_path(
            &dir.path().join("does-not-exist").to_string_lossy(),
            "offload"
        )
        .is_err());

        // Existing dir without src/<importName>/__init__.py fails.
        let incomplete = dir.path().join("incomplete");
        std::fs::create_dir_all(incomplete.join("src").join("offload")).unwrap();
        assert!(validate_package_path(&incomplete.to_string_lossy(), "offload").is_err());
    }

    #[test]
    fn spec_json_uses_camel_case_and_snake_case_mode() {
        let spec = SkillTriggerSpec {
            trigger_id: "offload".to_string(),
            import_name: "offload".to_string(),
            package_path: "/tmp/offload".to_string(),
            mode: SkillTriggerMode::Session,
            inherit_children: true,
        };
        let value = serde_json::to_value(&spec).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "triggerId": "offload",
                "importName": "offload",
                "packagePath": "/tmp/offload",
                "mode": "session",
                "inheritChildren": true,
            })
        );
        let parsed: SkillTriggerSpec = serde_json::from_value(serde_json::json!({
            "triggerId": "offload",
            "importName": "offload",
            "packagePath": "/tmp/offload",
        }))
        .unwrap();
        assert_eq!(parsed.mode, SkillTriggerMode::OneShot);
        assert!(!parsed.inherit_children);
    }
}
