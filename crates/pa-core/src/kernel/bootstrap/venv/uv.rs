//! The uv discovery concern: the PATH/PATHEXT executable search and the `ensure_uv` resolution.

use super::{anyhow, home_dir, Path, PathBuf};
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::io::Read;

#[cfg(windows)]
const UV_INSTALL_COMMAND: &str =
    "powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"";
#[cfg(not(windows))]
const UV_INSTALL_COMMAND: &str = "curl -LsSf https://astral.sh/uv/install.sh | sh";

fn find_executable(name: &str, path_value: &OsStr, project: Option<&Path>) -> Option<PathBuf> {
    // The bare name on Unix; PATHEXT extension candidates on Windows
    // (TS `findExecutable` -> `windowsExecutableCandidates`).
    #[cfg(windows)]
    let candidates = windows_executable_candidates(name, std::env::var("PATHEXT").ok().as_deref());
    #[cfg(not(windows))]
    let candidates = vec![name.to_string()];
    for dir in std::env::split_paths(path_value) {
        // Relative or repository-contained PATH entries can select a
        // checked-in executable before any user action. An ancestor is safe
        // when the selected binary itself stays outside the project.
        if !crate::kernel::python_env::safe_executable_path(&dir, project) {
            continue;
        }
        for candidate in &candidates {
            let full_path = dir.join(candidate);
            if crate::kernel::python_env::safe_executable_path(&full_path, project)
                && full_path.is_file()
                && is_executable(&full_path)
            {
                return Some(full_path);
            }
        }
    }
    None
}

/// The extension order `windowsExecutableCandidates` uses when `PATHEXT`
/// yields nothing usable.
#[cfg(any(windows, test))]
const WINDOWS_PATHEXT_DEFAULT: [&str; 4] = [".COM", ".EXE", ".BAT", ".CMD"];

/// The bare name followed by the supported PATHEXT extensions, in `PATHEXT` order, else the TS
/// default order. A name that already ends in a default extension is never suffixed again.
#[cfg(any(windows, test))]
pub(super) fn windows_executable_candidates(name: &str, pathext: Option<&str>) -> Vec<String> {
    let extensions = pathext
        .unwrap_or("")
        .split(';')
        .map(str::trim)
        .map(str::to_lowercase)
        .filter(|ext| {
            WINDOWS_PATHEXT_DEFAULT
                .iter()
                .any(|default| default.eq_ignore_ascii_case(ext))
        })
        .collect::<Vec<_>>();
    let lower_name = name.to_lowercase();
    if WINDOWS_PATHEXT_DEFAULT
        .iter()
        .any(|ext| lower_name.ends_with(&ext.to_lowercase()))
    {
        return vec![name.to_string()];
    }
    let defaults: Vec<String> = WINDOWS_PATHEXT_DEFAULT
        .iter()
        .map(std::string::ToString::to_string)
        .collect();
    let source: &[String] = if extensions.is_empty() {
        &defaults
    } else {
        &extensions
    };
    let mut seen = std::collections::HashSet::from([lower_name]);
    let mut candidates = vec![name.to_string()];
    for ext in source {
        let candidate = format!("{name}{ext}");
        if seen.insert(candidate.to_lowercase()) {
            candidates.push(candidate);
        }
    }
    candidates
}

fn is_executable(path: &Path) -> bool {
    crate::platform::perms::is_executable(path)
}

const MAX_WORKSPACE_UV_BYTES: u64 = 128 * 1024 * 1024;
const HOME_UV_SUBDIRS: [&str; 2] = [".local/bin", ".cargo/bin"];

fn explicit_uv_override(env_name: &str, raw: &str, home: Option<&Path>) -> anyhow::Result<String> {
    let path = if raw == "~" {
        home.map_or_else(home_dir, Path::to_path_buf)
    } else if let Some(rest) = raw.strip_prefix("~/") {
        home.map_or_else(home_dir, Path::to_path_buf).join(rest)
    } else {
        PathBuf::from(raw)
    };
    if !path.is_absolute() {
        return Err(anyhow!("{env_name} must be an absolute path: {raw}"));
    }
    if !path.is_file() || !is_executable(&path) {
        return Err(anyhow!(
            "{env_name} does not point to an executable file: {}",
            path.display()
        ));
    }
    Ok(path.to_string_lossy().to_string())
}

// The desktop host may supply either an explicit path or a signed-digest JSON
// receipt (`{"path": "...", "sha256": "..."}`) for an installed `uv` it
// resolved outside repository discovery.
fn workspace_uv_override(raw: &str, home: Option<&Path>) -> anyhow::Result<String> {
    if !raw.starts_with('{') {
        return explicit_uv_override("PRIME_WORKSPACE_UV", raw, home);
    }
    let receipt: serde_json::Value = serde_json::from_str(raw)?;
    let executable = receipt["path"]
        .as_str()
        .ok_or_else(|| anyhow!("Invalid workspace uv path"))?;
    let expected = receipt["sha256"]
        .as_str()
        .ok_or_else(|| anyhow!("Invalid workspace uv digest"))?;
    let path = Path::new(executable);
    if !path.is_absolute()
        || expected.len() != 64
        || !expected.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(anyhow!("Invalid workspace uv receipt"));
    }
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() > MAX_WORKSPACE_UV_BYTES || !is_executable(path) {
        return Err(anyhow!(
            "The installed workspace uv is not an executable file"
        ));
    }
    let mut source = std::fs::File::open(path)?.take(MAX_WORKSPACE_UV_BYTES + 1);
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = source.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    if !hex::encode(digest.finalize()).eq_ignore_ascii_case(expected) {
        return Err(anyhow!(
            "The installed uv changed after Prime started; reconnect through Prime UI before retrying"
        ));
    }
    Ok(executable.to_owned())
}

#[cfg(not(windows))]
const STANDARD_SYSTEM_UV_CANDIDATES: [&str; 2] = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"];
#[cfg(windows)]
const STANDARD_SYSTEM_UV_CANDIDATES: [&str; 0] = [];

fn resolve_uv(
    project: Option<&Path>,
    prime_agent_uv: Option<&str>,
    prime_workspace_uv: Option<&str>,
    path_env: Option<&OsStr>,
    system_candidates: &[PathBuf],
    home: Option<&Path>,
    account_home: Option<&Path>,
) -> anyhow::Result<String> {
    if let Some(raw) = prime_agent_uv.map(str::trim).filter(|raw| !raw.is_empty()) {
        return explicit_uv_override("PRIME_AGENT_UV", raw, home);
    }
    if let Some(raw) = prime_workspace_uv
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
    {
        return workspace_uv_override(raw, home);
    }
    if let Some(from_path) = path_env.and_then(|path| find_executable("uv", path, project)) {
        return Ok(from_path.to_string_lossy().to_string());
    }
    for candidate in system_candidates {
        if candidate.is_absolute()
            && crate::kernel::python_env::safe_executable_path(candidate, project)
            && candidate.is_file()
            && is_executable(candidate)
        {
            return Ok(candidate.to_string_lossy().to_string());
        }
    }
    let uv_name = if cfg!(windows) { "uv.exe" } else { "uv" };
    if let Some(home_path) = home {
        for subdir in HOME_UV_SUBDIRS {
            let candidate = home_path.join(subdir).join(uv_name);
            if (crate::kernel::python_env::safe_executable_path(&candidate, project)
                || crate::kernel::python_env::safe_home_uv_with_home(
                    &candidate,
                    project,
                    Some(home_path),
                    account_home,
                ))
                && candidate.is_file()
                && is_executable(&candidate)
            {
                return Ok(candidate.to_string_lossy().to_string());
            }
        }
    }
    Err(anyhow!(
        "uv is required to set up the Python kernel. Install uv yourself: {UV_INSTALL_COMMAND}"
    ))
}

/// Find `uv` via explicit env overrides (`PRIME_AGENT_UV`, `PRIME_WORKSPACE_UV`),
/// `PATH`, or standard install locations (`/opt/homebrew/bin/uv`, `/usr/local/bin/uv`,
/// `~/.local/bin/uv`, `~/.cargo/bin/uv`; `.exe` on Windows). Returns `Err` with
/// install guidance when missing: the Rust binary never auto-installs.
pub(crate) fn ensure_uv(project: Option<&Path>) -> anyhow::Result<String> {
    let prime_agent_uv = std::env::var("PRIME_AGENT_UV").ok();
    let prime_workspace_uv = std::env::var("PRIME_WORKSPACE_UV").ok();
    let path_env = std::env::var_os("PATH");
    let system_candidates: Vec<PathBuf> = STANDARD_SYSTEM_UV_CANDIDATES
        .iter()
        .map(PathBuf::from)
        .collect();
    let home = pa_types::platform::home_dir();
    let account_home = crate::kernel::python_env::account_home();
    resolve_uv(
        project,
        prime_agent_uv.as_deref(),
        prime_workspace_uv.as_deref(),
        path_env.as_deref(),
        &system_candidates,
        home.as_deref(),
        account_home.as_deref(),
    )
}

#[cfg(all(test, unix))]
mod safe_uv_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn uv_search_skips_repository_paths_and_allows_safe_ancestor_directory() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        let alias = root.path().join("alias");
        let trusted = root.path().join("trusted");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&alias).unwrap();
        std::fs::create_dir_all(&trusted).unwrap();
        for path in [project.join("uv"), trusted.join("uv")] {
            std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        symlink(project.join("uv"), alias.join("uv")).unwrap();
        let path = std::env::join_paths([Path::new("."), &project, &alias, &trusted]).unwrap();
        assert_eq!(
            find_executable("uv", &path, Some(&project)),
            Some(trusted.join("uv"))
        );

        let ancestor_uv = root.path().join("uv");
        std::fs::write(&ancestor_uv, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&ancestor_uv, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = std::env::join_paths([root.path()]).unwrap();
        assert_eq!(
            find_executable("uv", &path, Some(&project)),
            Some(ancestor_uv)
        );
    }

    #[test]
    fn uv_search_skips_sibling_directory_in_repository() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("repo");
        let project = repo.join("app");
        let sibling = repo.join("tools");
        let trusted = root.path().join("trusted");
        for dir in [&project, &sibling, &trusted] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::create_dir(repo.join(".git")).unwrap();
        std::fs::write(repo.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        for path in [sibling.join("uv"), trusted.join("uv")] {
            std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path = std::env::join_paths([&sibling, &trusted]).unwrap();
        assert_eq!(
            find_executable("uv", &path, Some(&project)),
            Some(trusted.join("uv"))
        );
    }

    #[test]
    fn uv_search_skips_enclosing_checkout_but_keeps_external_tool() {
        let root = tempfile::tempdir().unwrap();
        let outer = root.path().join("outer");
        let inner = outer.join("inner");
        let outer_tools = outer.join("tools");
        let trusted = root.path().join("trusted");
        for dir in [&inner, &outer_tools, &trusted] {
            std::fs::create_dir_all(dir).unwrap();
        }
        for checkout in [&outer, &inner] {
            std::fs::create_dir(checkout.join(".git")).unwrap();
        }
        for path in [outer_tools.join("uv"), trusted.join("uv")] {
            std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path = std::env::join_paths([&outer_tools, &trusted]).unwrap();
        assert_eq!(
            find_executable("uv", &path, Some(&inner)),
            Some(trusted.join("uv"))
        );
    }

    #[test]
    fn uv_search_accepts_installed_tool_from_unmarked_filesystem_root() {
        let root = tempfile::tempdir().unwrap();
        let filesystem_root = root.path().ancestors().last().unwrap();
        if filesystem_root.join(".git").exists() {
            return;
        }
        let trusted = root.path().join("trusted");
        std::fs::create_dir(&trusted).unwrap();
        let uv = trusted.join("uv");
        std::fs::write(&uv, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = std::env::join_paths([Path::new("."), &trusted]).unwrap();
        assert_eq!(
            find_executable("uv", &path, Some(filesystem_root)),
            Some(uv)
        );
    }

    fn write_executable(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn stripped_path_probes_standard_locations_and_rejects_cwd_relative_uv() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let project = home.join("project");
        let stripped_bin = root.path().join("stripped-bin");
        let homebrew_uv = root.path().join("opt/homebrew/bin/uv");
        let local_uv = home.join(".local/bin/uv");
        let cargo_uv = home.join(".cargo/bin/uv");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&stripped_bin).unwrap();
        // Planted project-local uv must never be executed.
        write_executable(&project.join("uv"), b"#!/bin/sh\nexit 0\n");

        let stripped_path = std::env::join_paths([Path::new("."), &stripped_bin]).unwrap();
        // Without any standard candidate present, cwd-relative / project uv is ignored.
        assert!(resolve_uv(
            Some(&project),
            None,
            None,
            Some(&stripped_path),
            std::slice::from_ref(&homebrew_uv),
            Some(&home),
            Some(&home),
        )
        .is_err());

        // Homebrew / system standard location wins when PATH is stripped (Finder launch).
        write_executable(&homebrew_uv, b"#!/bin/sh\nexit 0\n");
        assert_eq!(
            resolve_uv(
                Some(&project),
                None,
                None,
                Some(&stripped_path),
                std::slice::from_ref(&homebrew_uv),
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            homebrew_uv.to_string_lossy()
        );

        // Falls through to ~/.cargo/bin/uv and ~/.local/bin/uv even when cwd == $HOME.
        std::fs::remove_file(&homebrew_uv).unwrap();
        write_executable(&cargo_uv, b"#!/bin/sh\nexit 0\n");
        assert_eq!(
            resolve_uv(
                Some(&home),
                None,
                None,
                Some(&stripped_path),
                std::slice::from_ref(&homebrew_uv),
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            cargo_uv.to_string_lossy()
        );

        write_executable(&local_uv, b"#!/bin/sh\nexit 0\n");
        assert_eq!(
            resolve_uv(
                Some(&home),
                None,
                None,
                Some(&stripped_path),
                std::slice::from_ref(&homebrew_uv),
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            local_uv.to_string_lossy()
        );
    }

    #[test]
    fn env_overrides_honor_explicit_paths_and_verified_workspace_receipts() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let uv = home.join(".local/bin/uv");
        let bytes = b"#!/bin/sh\nexit 0\n";
        write_executable(&uv, bytes);

        // PRIME_AGENT_UV honors an explicit absolute or tilde-expanded executable path.
        assert_eq!(
            resolve_uv(
                Some(&home),
                Some("~/.local/bin/uv"),
                None,
                None,
                &[],
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            uv.to_string_lossy()
        );
        // Cwd-relative overrides are rejected.
        assert!(resolve_uv(
            Some(&home),
            Some("./uv"),
            None,
            None,
            &[],
            Some(&home),
            Some(&home),
        )
        .is_err());

        // PRIME_WORKSPACE_UV accepts a plain absolute executable path or a signed JSON receipt.
        assert_eq!(
            resolve_uv(
                Some(&home),
                Some(""),
                Some(&uv.to_string_lossy()),
                None,
                &[],
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            uv.to_string_lossy()
        );
        let receipt = serde_json::json!({"path": uv, "sha256": hex::encode(Sha256::digest(bytes))})
            .to_string();
        assert_eq!(
            resolve_uv(
                Some(&home),
                None,
                Some(&receipt),
                None,
                &[],
                Some(&home),
                Some(&home),
            )
            .unwrap(),
            uv.to_string_lossy()
        );

        // Tampered bytes, symlinks, and relative receipt paths are rejected.
        std::fs::write(&uv, b"#!/bin/sh\nexit 7\n").unwrap();
        assert!(workspace_uv_override(&receipt, Some(&home)).is_err());
        std::fs::remove_file(&uv).unwrap();
        std::os::unix::fs::symlink("/usr/bin/true", &uv).unwrap();
        assert!(workspace_uv_override(&receipt, Some(&home)).is_err());
        assert!(workspace_uv_override(r#"{"path":"./uv","sha256":"bad"}"#, Some(&home)).is_err());
        assert!(workspace_uv_override("./uv", Some(&home)).is_err());
    }
}
