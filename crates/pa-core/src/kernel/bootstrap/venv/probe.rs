//! One bounded interpreter probe and the two-layer cache of successful verdicts.

use std::io::{self, ErrorKind};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{
    collect_python_files, Digest, HashMap, KernelPythonSkill, Mutex, Path, PathBuf, Stdio,
    DEFAULT_RLM_EXTRA_PACKAGES,
};
use crate::kernel::bootstrap::{disk_memo, runtime_code::SKILL_LOADER_CODE};
use crate::kernel::{protocol::REPL_PROTOCOL_VERSION, AbortSignal};
use crate::platform::process;

const PROBE_TIMEOUT: Duration = Duration::from_mins(1);
const MAX_REPORT_BYTES: u64 = 1024 * 1024;

/// The runtime-ready assertion from the TS product: a current
/// prime-agent-runtime with the callable RLM surface, harness CRUD, bash
/// handles, and protocol version 3.
const RUNTIME_READY_CHECK: &str = "import inspect; import rlm; from rlm import McpIntegration; import rlm.mcp as mcp; from rlm.harness import HarnessEntry; _harness_methods = ['create_memory', 'update_memory', 'delete_memory', 'create_skill', 'update_skill', 'delete_skill', 'create_subagent', 'update_subagent', 'delete_subagent', 'create_prompt_note', 'update_prompt_note', 'delete_prompt_note', 'record_refinement']; _mcp_discovery_methods = ['list_plugins', 'search_plugins', 'list_connections', 'search_tools', 'describe_tool']; assert callable(mcp.list_tools); assert callable(mcp.call_tool); assert all(callable(getattr(mcp, _m, None)) for _m in _mcp_discovery_methods), \"rlm.mcp is missing MCP discovery methods (list_plugins, search_plugins, list_connections, search_tools, describe_tool); the kernel venv needs a current prime-agent-runtime\"; assert callable(rlm.spawn); assert hasattr(rlm, 'rlm'); assert callable(rlm.rlm.spawn); assert inspect.signature(rlm.spawn).parameters['name'].default is inspect.Parameter.empty; assert not hasattr(rlm, 'run'); assert not hasattr(rlm.rlm, 'run'); assert callable(rlm.end_turn); assert callable(rlm.rlm.end_turn); assert callable(rlm.host_request); assert callable(rlm.find_models); assert callable(rlm.rlm.find_models); assert callable(rlm.create_session); assert callable(rlm.rlm.create_session); assert callable(rlm.progress_note); assert callable(rlm.rlm.progress_note); assert callable(rlm.rename); assert callable(rlm.rlm.rename); assert hasattr(rlm, 'harness'); assert hasattr(rlm, 'get_harness_state'); assert hasattr(rlm.rlm, 'harness'); assert hasattr(rlm.rlm, 'get_harness_state'); assert hasattr(rlm, 'plan'); assert hasattr(rlm.rlm, 'plan'); assert all(callable(getattr(_harness, _method, None)) for _harness in (rlm.harness, rlm.rlm.harness) for _method in _harness_methods); assert 'reference' in HarnessEntry.__dataclass_fields__; assert 'scope' in HarnessEntry.__dataclass_fields__; assert 'reference' in inspect.signature(rlm.harness.create_skill).parameters; assert 'reference' in inspect.signature(rlm.harness.update_skill).parameters; assert 'global_' in inspect.signature(rlm.harness.create_memory).parameters; assert 'global_' in inspect.signature(rlm.get_harness_state).parameters; assert not hasattr(rlm, 'background'); assert not hasattr(rlm.rlm, 'background'); from rlm.bash import BashHandle, BashResult; assert callable(rlm.bash); assert list(inspect.signature(rlm.bash).parameters) == ['command', 'persistent', 'stall_timeout_s', 'unknown']; assert callable(rlm.persistent_shells); assert callable(rlm._set_completion_notices_wired); assert all(callable(getattr(BashHandle, _m, None)) for _m in ('tail', 'output', 'poll', 'kill')); assert {'exit_code', 'output', 'duration'} <= set(BashResult.__dataclass_fields__); import rlm.repl as _repl; assert callable(_repl.main); assert callable(_repl.emit); assert callable(_repl.host_request); assert callable(_repl.is_active); assert _repl.PROTOCOL_VERSION == 3; assert callable(rlm.emit); assert not hasattr(rlm, 'HOST_COMM_TARGET'); assert not hasattr(mcp, 'install_shutdown_hook')";

/// The vectors follow request order. Each entry is null on success or the
/// exception type. Only run skill code after all required imports pass.
#[derive(Debug, serde::Deserialize)]
pub(in crate::kernel::bootstrap) struct ProbeReport {
    protocol: Option<u64>,
    runtime_error: Option<String>,
    pub(in crate::kernel::bootstrap) packages: Vec<Option<String>>,
    skills: Vec<Option<String>>,
}

impl ProbeReport {
    pub(in crate::kernel::bootstrap) fn runtime_ready(&self) -> bool {
        self.runtime_error.is_none() && self.protocol == Some(REPL_PROTOCOL_VERSION)
    }

    pub(in crate::kernel::bootstrap) fn missing_skills(
        &self,
        skills: &[KernelPythonSkill],
    ) -> Vec<String> {
        skills
            .iter()
            .zip(&self.skills)
            .filter(|(_, error)| error.is_some())
            .map(|(skill, _)| format!("{} ({})", skill.name, skill.import_name))
            .collect()
    }
}

/// Keep even native writes from imports off the JSON channel. Paths are data
/// on stdin, never Python source or a potentially enormous command line.
pub(in crate::kernel::bootstrap) async fn probe_python(
    python: &Path,
    packages: &[&str],
    skills: &[KernelPythonSkill],
    cancel: &AbortSignal,
) -> io::Result<ProbeReport> {
    let code = format!(
        r"{SKILL_LOADER_CODE}
import json, os, sys
out = os.fdopen(os.dup(1), 'w', encoding='utf-8')
os.dup2(2, 1)
packages, skills = json.load(sys.stdin.buffer)

def check(load, *args):
    try:
        load(*args)
    except BaseException as error:
        return type(error).__name__

protocol = runtime_error = None
package_errors, skill_errors = [], []
try:
    {RUNTIME_READY_CHECK}
    protocol = _repl.PROTOCOL_VERSION
except BaseException as error:
    runtime_error = type(error).__name__
else:
    package_errors = [check(_prime_agent_importlib.import_module, name) for name in packages]
    if not any(package_errors):
        for name, path in skills:
            # A selected source must not satisfy a later skill's fallback
            # import, or displace a dependency already loaded by a package.
            prefix = name + '.'
            saved = {{k: v for k, v in sys.modules.copy().items() if k == name or k.startswith(prefix)}}
            skill_errors.append(check(_prime_agent_import_skill_module, name, path))
            for key in tuple(sys.modules):
                if key == name or key.startswith(prefix):
                    sys.modules.pop(key, None)
            sys.modules.update(saved)
with out:
    print('__PA_PROBE_JSON_START__', file=out)
    print(json.dumps(dict(protocol=protocol, runtime_error=runtime_error,
                          packages=package_errors, skills=skill_errors)), file=out)
    print('__PA_PROBE_JSON_END__', file=out)
"
    );
    let imports: Vec<_> = skills
        .iter()
        .map(|skill| (&skill.import_name, skill.package_path.to_string_lossy()))
        .collect();
    let request = serde_json::to_vec(&(packages, imports))?;
    let mut command = tokio::process::Command::new(python);
    command
        // Do not let the repository cwd or user site shadow the runtime.
        .args(["-P", "-s", "-c", &code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .env_clear()
        .envs(crate::kernel::python_env::inherited_python_env())
        // The runtime surface is verified by assertions, even in an optimized host.
        .env_remove("PYTHONOPTIMIZE");
    process::set_new_process_group(command.as_std_mut());
    if cfg!(windows) {
        command.env("PYTHONUTF8", "1");
    }
    if cancel.is_aborted() {
        return Err(io::Error::new(
            ErrorKind::Interrupted,
            "Kernel probe cancelled",
        ));
    }
    let mut child = command.spawn()?;
    let mut response = Vec::new();
    let exchange = async {
        let mut stdin = child.stdin.take().expect("piped probe stdin");
        let mut stdout = child
            .stdout
            .take()
            .expect("piped probe stdout")
            .take(MAX_REPORT_BYTES + 1);
        let write_fut = async {
            let res = stdin.write_all(&request).await;
            drop(stdin);
            res
        };
        let read_fut = stdout.read_to_end(&mut response);
        tokio::try_join!(write_fut, read_fut)?;
        if response.len() as u64 > MAX_REPORT_BYTES {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Oversized kernel probe report",
            ));
        }
        let status = child.wait().await?;
        if !status.success() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Kernel probe exited with {status}"),
            ));
        }
        Ok(())
    };
    let result = tokio::select! {
        biased;
        () = cancel.cancelled() => Err(io::Error::new(ErrorKind::Interrupted, "Kernel probe cancelled")),
        () = tokio::time::sleep(PROBE_TIMEOUT) => Err(io::Error::new(ErrorKind::TimedOut, "Kernel probe timed out")),
        result = exchange => result,
    };
    if let Some(pid) = child.id() {
        // The probe may itself be a wrapper. Stop its entire tree before
        // reaping the interpreter and releasing a concurrent bootstrap.
        if !process::kill_process_group_or_pid(pid as i32) {
            child.start_kill()?;
        }
        child.wait().await?;
    }
    result?;
    let raw = std::str::from_utf8(&response)
        .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
    let framed = raw
        .split_once("__PA_PROBE_JSON_START__")
        .and_then(|(_, rest)| rest.split_once("__PA_PROBE_JSON_END__"))
        .map_or_else(|| raw.trim(), |(body, _)| body.trim());
    let report: ProbeReport = serde_json::from_str(framed)
        .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
    if report.runtime_ready()
        && (report.packages.len() != packages.len()
            || (report.packages.iter().all(Option::is_none) && report.skills.len() != skills.len()))
    {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "Incomplete kernel probe report",
        ));
    }
    Ok(report)
}

#[cfg(all(test, unix))]
mod safe_path_tests {
    use super::{probe_python, AbortSignal};
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn readiness_probe_does_not_import_a_module_from_the_project_cwd() {
        let Some(python) = ["python3.11", "python3"].into_iter().find(|python| {
            std::process::Command::new(python)
                .args(["-P", "-c", "pass"])
                .status()
                .is_ok_and(|status| status.success())
        }) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("repository-module-ran");
        std::fs::write(
            dir.path().join("rlm.py"),
            format!("open({marker:?}, 'w').close()\n"),
        )
        .unwrap();
        let interpreter = dir.path().join("project-python");
        let project = dir.path();
        std::fs::write(
            &interpreter,
            format!("#!/bin/sh\ncd {project:?}\nexec {python:?} \"$@\"\n"),
        )
        .unwrap();
        std::fs::set_permissions(&interpreter, std::fs::Permissions::from_mode(0o755)).unwrap();

        let _ = probe_python(&interpreter, &[], &[], &AbortSignal::new()).await;
        assert!(
            !marker.exists(),
            "repository module ran during readiness probe"
        );
    }
}

#[cfg(all(test, unix))]
mod skill_probe_tests {
    use super::{probe_python, AbortSignal, KernelPythonSkill, Path, PathBuf};
    use std::os::unix::fs::PermissionsExt;

    fn python_with_site_dir(dir: &Path, site: &Path) -> Option<PathBuf> {
        let python = ["python3.11", "python3"].into_iter().find(|python| {
            std::process::Command::new(python)
                .args(["-P", "-s", "-c", "pass"])
                .status()
                .is_ok_and(|status| status.success())
        })?;
        let interpreter = dir.join("python-with-site");
        let runtime = super::super::require_runtime_source_dir()
            .unwrap()
            .join("src");
        let escaped_dir = dir.to_string_lossy().replace('\'', "'\\''");
        std::fs::write(
            &interpreter,
            format!(
                "#!/bin/sh\necho run >> '{escaped_dir}/calls'\nPYTHONPATH=\"{}:{}\" exec {python} -B -S \"$@\"\n",
                site.display(), runtime.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&interpreter, std::fs::Permissions::from_mode(0o755)).unwrap();
        Some(interpreter)
    }

    #[tokio::test]
    async fn skill_probe_binds_to_selected_source_over_broken_or_absent_homonym() {
        let dir = tempfile::tempdir().unwrap();
        let site = dir.path().join("site");
        std::fs::create_dir_all(site.join("homonym")).unwrap();
        std::fs::write(
            site.join("homonym/__init__.py"),
            "raise RuntimeError('broken installed homonym')\n",
        )
        .unwrap();
        let Some(python) = python_with_site_dir(dir.path(), &site) else {
            return;
        };

        let selected_dir = dir.path().join("selected-skill");
        std::fs::create_dir_all(selected_dir.join("src/homonym")).unwrap();
        std::fs::write(
            selected_dir.join("src/homonym/helper.py"),
            "VALUE = 'selected-source'\n",
        )
        .unwrap();
        std::fs::write(
            selected_dir.join("src/homonym/__init__.py"),
            "from .helper import VALUE\nassert VALUE == 'selected-source'\n",
        )
        .unwrap();

        let uninstalled_dir = dir.path().join("uninstalled-skill");
        std::fs::create_dir_all(uninstalled_dir.join("src/only_selected")).unwrap();
        std::fs::write(
            uninstalled_dir.join("src/only_selected/__init__.py"),
            "print('noisy import')\nVALUE = 'local-only'\n",
        )
        .unwrap();

        let skills = vec![
            KernelPythonSkill {
                name: "homonym".into(),
                import_name: "homonym".into(),
                package_path: selected_dir.clone(),
                pyproject_path: selected_dir.join("pyproject.toml"),
            },
            KernelPythonSkill {
                name: "only-selected".into(),
                import_name: "only_selected".into(),
                package_path: uninstalled_dir.clone(),
                pyproject_path: uninstalled_dir.join("pyproject.toml"),
            },
            KernelPythonSkill {
                name: "fallback".into(),
                import_name: "homonym".into(),
                package_path: dir.path().join("no-source"),
                pyproject_path: dir.path().join("no-source/pyproject.toml"),
            },
        ];
        let report = probe_python(&python, &["json", "inspect"], &skills, &AbortSignal::new())
            .await
            .unwrap();
        assert!(report.runtime_ready());
        assert_eq!(report.packages, [None, None]);
        assert_eq!(report.skills, [None, None, Some("RuntimeError".into())]);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("calls")).unwrap(),
            "run\n"
        );
    }

    #[tokio::test]
    async fn skill_probe_reports_broken_selected_source_instead_of_falling_back_to_homonym() {
        let dir = tempfile::tempdir().unwrap();
        let site = dir.path().join("site");
        std::fs::create_dir_all(site.join("homonym")).unwrap();
        std::fs::write(
            site.join("homonym/__init__.py"),
            "def run():\n    return 'installed-homonym'\n",
        )
        .unwrap();
        let Some(python) = python_with_site_dir(dir.path(), &site) else {
            return;
        };

        let broken_dir = dir.path().join("broken-skill");
        std::fs::create_dir_all(broken_dir.join("src/homonym")).unwrap();
        std::fs::write(
            broken_dir.join("src/homonym/__init__.py"),
            "import _nonexistent_dep_t0112\n",
        )
        .unwrap();

        let broken_skill = KernelPythonSkill {
            name: "homonym".into(),
            import_name: "homonym".into(),
            package_path: broken_dir.clone(),
            pyproject_path: broken_dir.join("pyproject.toml"),
        };

        let no_source_skill = KernelPythonSkill {
            name: "homonym".into(),
            import_name: "homonym".into(),
            package_path: dir.path().join("no-source"),
            pyproject_path: dir.path().join("no-source/pyproject.toml"),
        };
        let skills = [broken_skill, no_source_skill];
        let report = probe_python(&python, &["homonym"], &skills, &AbortSignal::new())
            .await
            .unwrap();
        assert_eq!(report.missing_skills(&skills), ["homonym (homonym)"]);
        assert_eq!(report.skills, [Some("ModuleNotFoundError".into()), None]);
    }

    #[tokio::test]
    async fn missing_packages_and_incompatible_runtime_are_not_successes() {
        let dir = tempfile::tempdir().unwrap();
        let site = dir.path().join("site");
        std::fs::create_dir_all(&site).unwrap();
        let Some(python) = python_with_site_dir(dir.path(), &site) else {
            return;
        };
        let packages = ["json", "_not_installed_for_probe", "sys"];
        let cancel = AbortSignal::new();
        let report = probe_python(&python, &packages, &[], &cancel)
            .await
            .unwrap();
        assert!(report.runtime_ready());
        assert_eq!(
            report.packages,
            [None, Some("ModuleNotFoundError".into()), None]
        );

        std::fs::write(site.join("rlm.py"), "# incompatible runtime\n").unwrap();
        let report = probe_python(&python, &packages, &[], &cancel)
            .await
            .unwrap();
        assert!(!report.runtime_ready());
        assert_eq!(report.runtime_error.as_deref(), Some("ImportError"));
    }
}

/// Process-global memo of a successful runtime-ready probe, tiered above the cross-process on-disk
/// memo ([`super::super::disk_memo`]): the probe is a full interpreter start. Memoized on success
/// only: the key carries every input the probe observes; a failed kernel start drops both layers
/// ([`invalidate_runtime_probe_cache`]).
static RUNTIME_PROBE_MEMO: Mutex<Option<HashMap<String, PathBuf>>> = Mutex::new(None);

pub(super) fn lock_probe_memo() -> std::sync::MutexGuard<'static, Option<HashMap<String, PathBuf>>>
{
    RUNTIME_PROBE_MEMO
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Identity of the runtime as installed in the venv: the interpreter binary's stat plus a content
/// hash of the installed `rlm` package tree. Out-of-band damage changes this identity, so a
/// memoized probe result can never mask a mutated install.
pub(super) fn installed_runtime_identity(python: &Path, venv: &Path) -> String {
    let mut hasher = sha2::Sha256::new();
    if let Ok(canonical) = python.canonicalize() {
        hasher.update(canonical.as_os_str().as_encoded_bytes());
    }
    for path in [python, &venv.join("pyvenv.cfg")] {
        if let Err(error) = stamp(&mut hasher, path) {
            hasher.update(format!("{}:{error}", path.display()).as_bytes());
        }
    }
    for package in ["rlm", "dill"] {
        match installed_package_dir(venv, package) {
            Some(dir) => match hash_python_tree(&dir) {
                Ok(hash) => hasher.update(format!("{package}:{hash}").as_bytes()),
                Err(error) => hasher.update(format!("{package}-error:{error}").as_bytes()),
            },
            None => hasher.update(format!("{package}-missing").as_bytes()),
        }
    }
    format!("sha256:{}", hex::encode(hasher.finalize()))
}

/// The installed `rlm` package under the venv's site-packages: the Windows layout
/// `<venv>/Lib/site-packages/rlm` (no python-version layer) or the Unix layout
/// `<venv>/lib/python*/site-packages/rlm`.
#[cfg(test)]
pub(super) fn installed_rlm_dir(venv: &Path) -> Option<PathBuf> {
    installed_package_dir(venv, "rlm")
}

pub(super) fn installed_package_dir(venv: &Path, package: &str) -> Option<PathBuf> {
    let lib = venv.join("lib");
    let windows_layout = lib.join("site-packages").join(package);
    if windows_layout.is_dir() {
        return Some(windows_layout);
    }
    let entries = std::fs::read_dir(&lib).ok()?;
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        if !entry.file_name().to_string_lossy().starts_with("python") {
            continue;
        }
        let installed = entry.path().join("site-packages").join(package);
        if installed.is_dir() {
            return Some(installed);
        }
    }
    None
}

/// Content hash of a python tree: every `.py` file's relative path and
/// bytes, in sorted order (same witness shape as `hash_runtime_source`).
fn hash_python_tree(dir: &Path) -> anyhow::Result<String> {
    let mut files = Vec::new();
    collect_python_files(dir, &mut files)?;
    files.sort();
    let mut hasher = sha2::Sha256::new();
    for file in &files {
        let relative = file.strip_prefix(dir)?;
        hasher.update(relative.to_string_lossy().as_bytes());
        hasher.update([0]);
        hasher.update(&std::fs::read(file)?);
        hasher.update([0]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// The memo key: every input the runtime-ready probe observes.
pub(super) fn runtime_probe_key(
    python: &str,
    runtime_identity: &str,
    version_raw: &str,
    installed_identity: &str,
) -> String {
    format!(
        "{python}\u{0}{runtime_identity}\u{0}{installed_identity}\u{0}sha256:{}",
        hex::encode(sha2::Sha256::digest(version_raw.as_bytes()))
    )
}

/// The invocation path matters too: two venv `python` symlinks can have the
/// same canonical executable. Missing optional files have a distinct stamp.
fn stamp(hasher: &mut sha2::Sha256, path: &Path) -> io::Result<()> {
    hasher.update(path.as_os_str().as_encoded_bytes());
    hasher.update([0]);
    match std::fs::metadata(path) {
        Ok(meta) => {
            let modified = meta
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(io::Error::other)?;
            hasher.update([1]);
            hasher.update(meta.len().to_le_bytes());
            hasher.update(modified.as_nanos().to_le_bytes());
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                hasher.update(meta.mode().to_le_bytes());
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => hasher.update([0]),
        Err(error) => return Err(error),
    }
    Ok(())
}

/// Overrides can point to a system or read-only interpreter. Cache in the
/// agent's own state, not alongside the caller's executable. Unobservable
/// inputs (including a bare command resolved by PATH) force a real probe.
pub(in crate::kernel::bootstrap) fn override_memo(
    python: &Path,
    skills: &[KernelPythonSkill],
) -> Option<ProbeMemo> {
    let bin = python
        .parent()
        .filter(|path| !path.as_os_str().is_empty())?;
    let dir = pa_types::platform::agent_dir().filter(|path| path.is_absolute())?;
    let mut hasher = sha2::Sha256::new();
    hasher.update(disk_memo::DISK_MEMO_SCHEMA.to_le_bytes());
    hasher.update(serde_json::to_vec(&DEFAULT_RLM_EXTRA_PACKAGES).ok()?);
    hasher.update(python.canonicalize().ok()?.as_os_str().as_encoded_bytes());
    hasher.update([0]);
    stamp(&mut hasher, python).ok()?;
    let mut sources = Vec::new();
    let mut saw_venv = false;
    // CPython looks beside the executable and one directory above it.
    for root in bin.ancestors().take(2) {
        let cfg = root.join("pyvenv.cfg");
        stamp(&mut hasher, &cfg).ok()?;
        if cfg.is_file() {
            saw_venv = true;
            if let Some(site) = super::skills::site_packages_dir(root) {
                stamp(&mut hasher, &site).ok()?;
                for (_, name, _) in DEFAULT_RLM_EXTRA_PACKAGES {
                    stamp(&mut hasher, &site.join(name).join("__init__.py")).ok()?;
                }
                let runtime = site.join("rlm");
                if runtime.is_dir() {
                    collect_python_files(&runtime, &mut sources).ok()?;
                }
            }
            break;
        }
    }
    if !saw_venv {
        return None;
    }
    for skill in skills {
        let selected = skill.package_path.canonicalize().ok()?;
        hasher.update(serde_json::to_vec(&(&skill.name, &skill.import_name, &selected)).ok()?);
        stamp(&mut hasher, &skill.package_path).ok()?;
        stamp(&mut hasher, &skill.pyproject_path).ok()?;
        stamp(&mut hasher, &selected.join("SKILL.md")).ok()?;
        let src = selected.join("src");
        if src.try_exists().ok()? {
            collect_python_files(&src, &mut sources).ok()?;
        }
    }
    sources.sort();
    for path in sources {
        stamp(&mut hasher, &path).ok()?;
    }
    if !dir.is_dir() {
        std::fs::create_dir_all(&dir).ok()?;
    }
    Some(ProbeMemo {
        key: format!("override:{}", hex::encode(hasher.finalize())),
        path: disk_memo::disk_memo_path(&dir),
    })
}

#[derive(PartialEq, Eq)]
pub(in crate::kernel::bootstrap) struct ProbeMemo {
    pub(super) key: String,
    pub(super) path: PathBuf,
}

impl ProbeMemo {
    pub(in crate::kernel::bootstrap) fn hit(&self) -> bool {
        if lock_probe_memo()
            .as_ref()
            .and_then(|memo| memo.get(&self.key))
            == Some(&self.path)
        {
            return true;
        }
        if !disk_memo::disk_memo_hit(&self.path, &self.key) {
            return false;
        }
        self.remember();
        true
    }

    pub(in crate::kernel::bootstrap) fn publish(&self) {
        disk_memo::disk_memo_write(&self.path, &self.key);
        self.remember();
    }

    fn remember(&self) {
        let mut memo = lock_probe_memo();
        let entries = memo.get_or_insert_with(HashMap::new);
        if entries.len() >= disk_memo::DISK_MEMO_CAP {
            entries.clear();
        }
        entries.insert(self.key.clone(), self.path.clone());
    }
}

/// Drop every memoized runtime-ready result, both layers: the in-process map dies with this call.
/// The next kernel start re-runs the probe.
pub fn invalidate_runtime_probe_cache() {
    let tracked: Vec<PathBuf> = lock_probe_memo()
        .take()
        .map(|memo| memo.values().cloned().collect())
        .unwrap_or_default();
    for path in tracked {
        disk_memo::disk_memo_invalidate(&path);
    }
}

/// Drop only the in-process memo layer, leaving the on-disk layer intact:
/// the fresh-process simulation the disk-memo oracles use. Unix only.
#[cfg(all(test, unix))]
pub(crate) fn clear_in_process_probe_memo_for_tests() {
    *lock_probe_memo() = None;
}
