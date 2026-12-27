//! The managed install-root layout: `bin/prime-agent` and `bin/previous` symlinks into
//! `releases/<version>-<platform>-<sha256>/`, the `.managed` marker, and the `.activation-state`
//! rollback pointer. Divergence: the release payload is the Rust asset list, never the TS one.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};

/// The release platforms the update flow knows; the manifest ignores
/// unknown entries, so future platforms pass through unvalidated.
pub const KNOWN_PLATFORMS: &[&str] = &[
    "darwin-arm64",
    "darwin-x64",
    "linux-arm64",
    "linux-x64",
    "win32-x64",
];

/// The TS release-platform alias of the running build (baseline/musl variants
/// cannot be distinguished at runtime; the plain alias matches the download).
#[must_use]
pub fn current_platform_alias() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "darwin-arm64"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "darwin-x64"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "linux-arm64"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "linux-x64"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "win32-x64"
    }
}

/// One symlink target under the install root: the release directory name,
/// version, platform, and archive sha256 parsed from the launcher-link shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallTarget {
    pub root: PathBuf,
    pub launcher: PathBuf,
    pub executable: PathBuf,
    pub release_dir: PathBuf,
    pub version: String,
    pub platform: String,
    pub sha256: String,
}

/// A validated installation plus its download base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installation {
    pub target: InstallTarget,
    pub base_url: String,
}

impl Installation {
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.target.root
    }
    #[must_use]
    pub fn executable(&self) -> &Path {
        &self.target.executable
    }
    #[must_use]
    pub fn version(&self) -> &str {
        &self.target.version
    }
}

/// The marker file proving the root belongs to the Prime Agent installer layout.
pub const MANAGED_MARKER: &str = "prime-agent-native-v1";

/// The payload every staged release must carry.
pub const RELEASE_ASSETS: &[&str] = &[
    "prime-agent",
    "prime-agent-runtime",
    "skills",
    "LICENSE",
    "README.md",
];

/// The launcher symlink names under `<root>/bin/`.
pub const CURRENT_LAUNCHER: &str = "prime-agent";
pub const PREVIOUS_LAUNCHER: &str = "previous";

/// Read the install root of `executable`'s managed layout: the executable resolves
/// through `<root>/bin/<link>`; the root is `<root>/.managed`'s directory.
#[must_use]
pub fn install_root_of(executable: &Path) -> Option<PathBuf> {
    let resolved = executable.canonicalize().ok()?;
    // The resolved executable is <root>/releases/<name>/prime-agent: walk up
    // through the release directory to `releases`, then one more level.
    let releases = resolved.parent()?.parent()?;
    if !releases.ends_with("releases") {
        return None;
    }
    let root = releases.parent()?;
    let marker = std::fs::read_to_string(root.join(".managed")).ok()?;
    if marker.trim() != MANAGED_MARKER {
        return None;
    }
    Some(root.to_path_buf())
}

/// Parse one launcher's symlink into a validated [`InstallTarget`]: the
/// link must point at `../releases/<version>-<platform>-<sha256>/prime-agent`,
/// the payload must exist, and `.archive-sha256` must match the recorded digest.
fn read_target(root: &Path, link: &str) -> Result<InstallTarget> {
    if !matches!(link, CURRENT_LAUNCHER | PREVIOUS_LAUNCHER) {
        anyhow::bail!("unsupported launcher link {link:?}");
    }
    let launcher = root.join("bin").join(link);
    let target_text = std::fs::read_link(&launcher)
        .with_context(|| format!("read the {} launcher at {}", link, launcher.display()))?;
    let target = parse_release_link(&target_text).ok_or_else(|| {
        anyhow!(
            "launcher {link} does not target a managed release: {}",
            target_text.display()
        )
    })?;
    let release_dir = root.join("releases").join(release_directory_name(&target));
    let executable = release_dir.join("prime-agent");
    validate_release_dir(&release_dir, &target.sha256)?;
    Ok(InstallTarget {
        root: root.to_path_buf(),
        launcher,
        executable,
        release_dir,
        version: target.version,
        platform: target.platform,
        sha256: target.sha256,
    })
}

/// The version of a release directory name (the launcher-link parse over the
/// same shape; `None` for anything that is not a managed release name).
#[must_use]
pub fn release_version_of(directory_name: &str) -> Option<String> {
    parse_release_link(Path::new(&format!(
        "../releases/{directory_name}/prime-agent"
    )))
    .map(|link| link.version)
}

/// The `releases/` directory name of a parsed link (`<version>-<platform>-<sha256>`).
fn release_directory_name(link: &ReleaseLink) -> String {
    format!("{}-{}-{}", link.version, link.platform, link.sha256)
}

/// The release a running executable lives in: its release directory and the version parsed from the
/// directory name — the updater's baseline anchor, never a launcher that can point elsewhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningRelease {
    pub release_dir: PathBuf,
    pub version: String,
}

/// # Errors
///
/// Returns an error when the executable cannot be resolved or does not
/// live in a managed release directory.
pub fn running_release(executable: &Path) -> Result<RunningRelease> {
    let resolved = executable
        .canonicalize()
        .with_context(|| format!("resolve {}", executable.display()))?;
    let directory = resolved
        .parent()
        .and_then(|parent| parent.file_name())
        .map(|name| name.to_string_lossy().to_string())
        .ok_or_else(|| {
            anyhow!(
                "{} does not live in a release directory",
                resolved.display()
            )
        })?;
    let version = release_version_of(&directory).ok_or_else(|| {
        anyhow!(
            "{} runs from release directory {directory:?}, which is not a managed release name (<version>-<platform>-<sha256>)",
            resolved.display()
        )
    })?;
    let release_dir = resolved
        .parent()
        .ok_or_else(|| anyhow!("{} has no parent directory", resolved.display()))?
        .to_path_buf();
    Ok(RunningRelease {
        release_dir,
        version,
    })
}

/// Whether an install source is one the release layout accepts (`https://` URL
/// with no embedded whitespace or control characters).
#[must_use]
pub fn install_source_is_valid(source: &str) -> bool {
    let trimmed = source.trim_matches(|c| matches!(c, ' ' | '\r' | '\n'));
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return false;
    }
    let Ok(parsed) = url::Url::parse(trimmed) else {
        return false;
    };
    parsed.scheme() == "https" && parsed.host().is_some()
}

pub use crate::platform::fs::sync_directory;

/// The parsed shape of a launcher link target.
struct ReleaseLink {
    version: String,
    platform: String,
    sha256: String,
}

/// Parse `../releases/<version>-<platform>-<sha256>/prime-agent` (TS `NATIVE_RELEASE_DIRECTORY`):
/// strip the digest from the right, then match the longest known platform suffix (the TS layout
/// allows an optional 6-character build id after the digest, which must be accepted too).
fn parse_release_link(target: &Path) -> Option<ReleaseLink> {
    let text = target.to_str()?;
    if !text.starts_with("../releases/") || !text.ends_with("/prime-agent") {
        return None;
    }
    let directory = &text["../releases/".len()..text.len() - "/prime-agent".len()];
    if directory.contains('/')
        || directory.contains('\\')
        || directory.contains("..")
        || directory.bytes().any(|b| b.is_ascii_control())
    {
        return None;
    }
    let digest_start = directory.rfind('-')?;
    let mut sha256 = &directory[digest_start + 1..];
    if sha256.len() > 64 + 1 + 6 {
        // Strip the TS build-id suffix: `<64 hex>.<6 alnum>`.
        let (digest, suffix) = sha256.split_once('.')?;
        if suffix.len() != 6 || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        sha256 = digest;
    }
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let head = &directory[..digest_start];
    let mut platforms: Vec<&str> = KNOWN_PLATFORMS.to_vec();
    platforms.sort_by_key(|platform| std::cmp::Reverse(platform.len()));
    let platform = platforms.into_iter().find(|platform| {
        head.strip_suffix(&format!("-{platform}"))
            .is_some_and(|version| !version.is_empty())
    })?;
    let version = head.strip_suffix(&format!("-{platform}"))?;
    if version.is_empty()
        || version == "."
        || version.contains('/')
        || version.contains('\\')
        || version.contains("..")
        || !version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'))
    {
        return None;
    }
    Some(ReleaseLink {
        version: version.to_string(),
        platform: platform.to_string(),
        sha256: sha256.to_string(),
    })
}

/// Validate a release directory's payload and archive digest (the Rust payload list).
pub(super) fn validate_release_dir(release_dir: &Path, archive_sha256: &str) -> Result<()> {
    for asset in RELEASE_ASSETS {
        let path = release_dir.join(asset);
        if !path.exists() {
            anyhow::bail!(
                "release {} is damaged: {asset} is missing",
                release_dir.display()
            );
        }
    }
    let recorded = std::fs::read_to_string(release_dir.join(".archive-sha256"))
        .with_context(|| format!("read the archive digest of {}", release_dir.display()))?;
    if recorded.trim() != archive_sha256 {
        anyhow::bail!(
            "release {} is damaged: the archive digest does not match its name",
            release_dir.display()
        );
    }
    let source = std::fs::read_to_string(release_dir.join(".install-source"))
        .with_context(|| format!("read the install source of {}", release_dir.display()))?;
    if !install_source_is_valid(&source) {
        anyhow::bail!(
            "release {} has an invalid install source {source:?}",
            release_dir.display()
        );
    }
    Ok(())
}

fn write_sidecar_if_missing(
    path: &Path,
    make_content: impl FnOnce() -> String,
) -> std::io::Result<bool> {
    use std::io::Write as _;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing symlink sidecar {}", path.display()),
            ));
        }
        Ok(_) => return Ok(false),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    let content = make_content();
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    match opts.open(path) {
        Ok(mut file) => {
            if let Err(err) = file.write_all(content.as_bytes()) {
                let _ = std::fs::remove_file(path);
                return Err(err);
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(err) => Err(err),
    }
}

/// Repair missing `.archive-sha256` / `.install-source` sidecars on an otherwise
/// intact managed release pointed to by `bin/<link>`.
///
/// Strictly fail-closed:
/// - Requires `root/.managed` and a valid `../releases/<ver>-<plat>-<sha256>/prime-agent` link.
/// - Requires every asset in `RELEASE_ASSETS` to already exist in the release directory.
/// - Requires `fallback_source` to pass `install_source_is_valid`.
/// - Only writes a sidecar when its file is absent (`NotFound`); never overwrites an existing
///   mismatched digest or invalid source.
///
/// # Errors
///
/// Returns an error if the launcher target, assets, or fallback source fail validation or writing fails.
pub fn repair_missing_sidecars(root: &Path, link: &str, fallback_source: &str) -> Result<bool> {
    if !matches!(link, CURRENT_LAUNCHER | PREVIOUS_LAUNCHER) {
        anyhow::bail!("unsupported launcher link {link:?}");
    }
    if !install_source_is_valid(fallback_source) {
        anyhow::bail!("invalid fallback install source {fallback_source:?}");
    }
    let source = fallback_source.trim_matches(|c| matches!(c, ' ' | '\r' | '\n'));
    let managed_path = root.join(".managed");
    if !std::fs::symlink_metadata(&managed_path).is_ok_and(|meta| meta.file_type().is_file()) {
        anyhow::bail!(
            "{} is not a managed prime-agent install root",
            root.display()
        );
    }
    let managed_marker = {
        use std::io::Read as _;
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        let file = opts
            .open(&managed_path)
            .with_context(|| format!("read {}", managed_path.display()))?;
        let mut buf = String::new();
        file.take(4096)
            .read_to_string(&mut buf)
            .with_context(|| format!("read {}", managed_path.display()))?;
        buf
    };
    if managed_marker.trim() != MANAGED_MARKER {
        anyhow::bail!(
            "{} does not carry the {MANAGED_MARKER} managed marker",
            managed_path.display()
        );
    }
    let launcher = root.join("bin").join(link);
    let raw_target = std::fs::read_link(&launcher)
        .with_context(|| format!("read launcher symlink {}", launcher.display()))?;
    let parsed = parse_release_link(&raw_target).ok_or_else(|| {
        anyhow!(
            "launcher {} target {} is not a managed release link",
            launcher.display(),
            raw_target.display()
        )
    })?;
    let releases_dir = root.join("releases");
    if !std::fs::symlink_metadata(&releases_dir).is_ok_and(|meta| meta.file_type().is_dir()) {
        anyhow::bail!(
            "refusing to repair release under non-directory {}",
            releases_dir.display()
        );
    }
    let linked_release = releases_dir.join(release_directory_name(&parsed));
    if !std::fs::symlink_metadata(&linked_release).is_ok_and(|meta| meta.file_type().is_dir()) {
        anyhow::bail!(
            "refusing to repair symlinked or missing release directory {}",
            linked_release.display()
        );
    }
    for asset in RELEASE_ASSETS {
        if !linked_release.join(asset).exists() {
            anyhow::bail!(
                "refusing to repair damaged release {}: {asset} is missing",
                linked_release.display()
            );
        }
    }
    let mut repaired = false;
    let sha_path = linked_release.join(".archive-sha256");
    if write_sidecar_if_missing(&sha_path, || format!("{}\n", parsed.sha256))
        .with_context(|| format!("write {}", sha_path.display()))?
    {
        repaired = true;
    }
    let src_path = linked_release.join(".install-source");
    if write_sidecar_if_missing(&src_path, || {
        let inherited = read_installation(root, PREVIOUS_LAUNCHER)
            .ok()
            .map(|prev| prev.base_url)
            .filter(|prev| install_source_is_valid(prev));
        let chosen = inherited.as_deref().unwrap_or(source);
        format!("{chosen}\n")
    })
    .with_context(|| format!("write {}", src_path.display()))?
    {
        repaired = true;
    }
    Ok(repaired)
}

/// Read the active installation (`bin/prime-agent`). Falls back to
/// `bin/previous` when the active link is missing (the coordinator's
/// rollback planning path).
///
/// # Errors
///
/// Returns an error when the launcher link or `.install-source` cannot be read or validated.
pub fn read_installation(root: &Path, link: &str) -> Result<Installation> {
    let target = read_target(root, link)?;
    let base_url = std::fs::read_to_string(target.release_dir.join(".install-source"))
        .context("read the install source")?
        .trim()
        .to_string();
    Ok(Installation { target, base_url })
}

/// The rollback installation: the `.activation-state` record wins when
/// present — trusting the bare `previous` link alone would be ambiguous
/// after a partial repoint.
///
/// # Errors
///
/// Returns an error when the rollback record or fallback `previous` cannot be read.
pub fn read_rollback_installation(root: &Path) -> Result<Installation> {
    let state_path = root.join(".activation-state");
    if !state_path.exists() {
        return read_installation(root, PREVIOUS_LAUNCHER);
    }
    let state = std::fs::read_to_string(&state_path)
        .with_context(|| format!("read {}", state_path.display()))?;
    // `<current-target>\n<previous-target>\n` (the coordinator's activation
    // writes exactly this shape).
    let mut lines = state.lines();
    let _current = lines
        .next()
        .ok_or_else(|| anyhow!("the activation state at {} is empty", state_path.display()))?;
    let previous = lines.next().ok_or_else(|| {
        anyhow!(
            "the activation state at {} is truncated",
            state_path.display()
        )
    })?;
    // The state's second line is the previous launcher's TARGET text: parse it and never re-read a
    // link - a rollback must not depend on links a partial swap may not have written yet.
    let target = parse_release_link(Path::new(previous)).ok_or_else(|| {
        anyhow!(
            "the previous target recorded in {} is not a release",
            state_path.display()
        )
    })?;
    let release_dir = root.join("releases").join(release_directory_name(&target));
    validate_release_dir(&release_dir, &target.sha256)?;
    let base_url = std::fs::read_to_string(release_dir.join(".install-source"))?
        .trim()
        .to_string();
    let executable = release_dir.join("prime-agent");
    Ok(Installation {
        target: InstallTarget {
            root: root.to_path_buf(),
            launcher: root.join("bin").join(PREVIOUS_LAUNCHER),
            executable,
            release_dir,
            version: target.version,
            platform: target.platform,
            sha256: target.sha256,
        },
        base_url,
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A minimal managed fixture: `.managed`, one release with the full
    /// payload, and a `bin/<link>` pointing at it.
    fn fixture(root: &Path, link: &str, version: &str, sha256: &str) {
        let release = format!("{version}-linux-x64-{sha256}");
        let release_dir = root.join("releases").join(&release);
        std::fs::create_dir_all(&release_dir).unwrap();
        for asset in RELEASE_ASSETS {
            let path = release_dir.join(asset);
            if asset.contains('.') {
                std::fs::write(&path, "x").unwrap();
            } else {
                std::fs::create_dir_all(&path).unwrap();
            }
        }
        std::fs::write(release_dir.join(".archive-sha256"), sha256).unwrap();
        std::fs::write(release_dir.join(".install-source"), "https://example.com").unwrap();
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::write(root.join(".managed"), MANAGED_MARKER).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            format!("../releases/{release}/prime-agent"),
            root.join("bin").join(link),
        )
        .unwrap();
    }

    #[test]
    fn reads_and_validates_a_managed_installation() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let sha = "a".repeat(64);
        fixture(root, CURRENT_LAUNCHER, "0.2.0", &sha);
        let installation = read_installation(root, CURRENT_LAUNCHER).unwrap();
        assert_eq!(installation.version(), "0.2.0");
        assert_eq!(installation.base_url, "https://example.com");
        assert!(installation
            .executable()
            .ends_with("releases/0.2.0-linux-x64-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/prime-agent"));
        assert_eq!(installation.target.platform, "linux-x64");
    }

    #[test]
    fn rejects_a_damaged_release() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let sha = "b".repeat(64);
        fixture(root, CURRENT_LAUNCHER, "0.2.0", &sha);
        let release_dir = root.join("releases").join(format!("0.2.0-linux-x64-{sha}"));
        std::fs::remove_file(release_dir.join("README.md")).unwrap();
        assert!(read_installation(root, CURRENT_LAUNCHER).is_err());
    }

    #[test]
    fn repairs_missing_sidecars_on_intact_release_and_never_repairs_damaged_or_tampered() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let sha = "e".repeat(64);
        fixture(root, CURRENT_LAUNCHER, "0.10.8-polaris.2", &sha);
        let release_dir = root
            .join("releases")
            .join(format!("0.10.8-polaris.2-linux-x64-{sha}"));
        std::fs::remove_file(release_dir.join(".archive-sha256")).unwrap();
        std::fs::remove_file(release_dir.join(".install-source")).unwrap();
        assert!(read_installation(root, CURRENT_LAUNCHER).is_err());

        // Non-HTTPS/invalid fallback must be rejected fail-closed.
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "ftp://bad.example").is_err());

        // Valid fallback repairs missing sidecars and unblocks read_installation.
        let repaired = repair_missing_sidecars(
            root,
            CURRENT_LAUNCHER,
            "https://github.com/yatharth-kakkad/prime-agent",
        )
        .unwrap();
        assert!(repaired);
        let inst = read_installation(root, CURRENT_LAUNCHER).unwrap();
        assert_eq!(
            inst.base_url,
            "https://github.com/yatharth-kakkad/prime-agent"
        );

        // Second call is a no-op.
        assert!(
            !repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://other.example/ignored")
                .unwrap()
        );
        assert_eq!(
            read_installation(root, CURRENT_LAUNCHER).unwrap().base_url,
            "https://github.com/yatharth-kakkad/prime-agent"
        );

        // Tampered/mismatched .archive-sha256 is NEVER overwritten.
        std::fs::write(release_dir.join(".archive-sha256"), "0".repeat(64)).unwrap();
        let _ = repair_missing_sidecars(
            root,
            CURRENT_LAUNCHER,
            "https://github.com/yatharth-kakkad/prime-agent",
        );
        assert!(read_installation(root, CURRENT_LAUNCHER).is_err());

        // Truly damaged release (missing README.md) is NEVER repaired.
        let sha2 = "f".repeat(64);
        let dir2 = tempfile::tempdir().unwrap();
        fixture(dir2.path(), CURRENT_LAUNCHER, "0.10.8-polaris.2", &sha2);
        let rdir2 = dir2
            .path()
            .join("releases")
            .join(format!("0.10.8-polaris.2-linux-x64-{sha2}"));
        std::fs::remove_file(rdir2.join("README.md")).unwrap();
        std::fs::remove_file(rdir2.join(".install-source")).unwrap();
        assert!(repair_missing_sidecars(
            dir2.path(),
            CURRENT_LAUNCHER,
            "https://github.com/yatharth-kakkad/prime-agent"
        )
        .is_err());
    }

    #[test]
    fn activation_state_wins_over_the_bare_previous_link() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let old_sha = "c".repeat(64);
        let new_sha = "d".repeat(64);
        fixture(root, PREVIOUS_LAUNCHER, "0.1.0", &old_sha);
        fixture(root, CURRENT_LAUNCHER, "0.2.0", &new_sha);
        std::fs::write(
            root.join(".activation-state"),
            format!(
                "../releases/0.2.0-linux-x64-{new_sha}/prime-agent\n../releases/0.1.0-linux-x64-{old_sha}/prime-agent\n"
            ),
        )
        .unwrap();
        let rollback = read_rollback_installation(root).unwrap();
        assert_eq!(rollback.version(), "0.1.0");
    }

    #[test]
    fn rollback_without_state_uses_the_previous_link() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let old_sha = "e".repeat(64);
        fixture(root, PREVIOUS_LAUNCHER, "0.1.0", &old_sha);
        let rollback = read_rollback_installation(root).unwrap();
        assert_eq!(rollback.version(), "0.1.0");
    }

    #[test]
    fn anchors_the_running_release_directory() {
        let dir = tempfile::tempdir().unwrap();
        let release = format!("0.1.0-linux-x64-{}", "a".repeat(64));
        // running_release returns a canonical path; macOS temp dirs sit behind the /var symlink.
        let release_dir = dir.path().canonicalize().unwrap().join(&release);
        std::fs::create_dir_all(&release_dir).unwrap();
        let exe = release_dir.join("prime-agent");
        std::fs::write(&exe, "binary").unwrap();
        let running = running_release(&exe).unwrap();
        assert_eq!(running.version, "0.1.0");
        assert_eq!(running.release_dir, release_dir);
        // A hand-named dogfood directory is not a managed release name.
        let dogfood = dir.path().join("0.10.0-rust-64f66e3d");
        std::fs::create_dir_all(&dogfood).unwrap();
        let stray = dogfood.join("prime-agent");
        std::fs::write(&stray, "binary").unwrap();
        assert!(running_release(&stray).is_err());
    }

    #[test]
    fn install_sources_must_be_https_without_control_chars() {
        assert!(install_source_is_valid("https://example.com"));
        assert!(install_source_is_valid(" https://example.com/releases\n"));
        assert!(!install_source_is_valid(" http://example.com "));
        assert!(!install_source_is_valid("http://127.0.0.1:8080"));
        assert!(!install_source_is_valid(
            "https://example.com\nhttps://evil.example"
        ));
        assert!(!install_source_is_valid("https://example.com/\x00"));
        assert!(!install_source_is_valid(
            "https://example.com/path\twith-tab"
        ));
        assert!(!install_source_is_valid("https://"));
        assert!(!install_source_is_valid("file:///tmp/payload"));
        assert!(!install_source_is_valid("example.com"));
    }

    #[test]
    fn parses_release_link_shapes_only() {
        let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(parse_release_link(Path::new(&format!(
            "../releases/1.2.3-linux-x64-{sha}/prime-agent"
        )))
        .is_some());
        assert!(parse_release_link(Path::new(&format!(
            "../releases/0.10.8-polaris.2-linux-x64-{sha}/prime-agent"
        )))
        .is_some());
        for traversal in [
            format!("../releases/../../outside-linux-x64-{sha}/prime-agent"),
            format!("../releases/1.2.3/../../evil-linux-x64-{sha}/prime-agent"),
            format!("../releases/1.2.3\\..\\evil-linux-x64-{sha}/prime-agent"),
            format!("../releases/1..2-linux-x64-{sha}/prime-agent"),
            format!("../releases/..-linux-x64-{sha}/prime-agent"),
        ] {
            assert!(
                parse_release_link(Path::new(&traversal)).is_none(),
                "must reject traversal link {traversal}"
            );
        }
        assert!(
            parse_release_link(Path::new("../releases/1.2.3-other-thing/prime-agent")).is_none()
        );
        assert!(parse_release_link(Path::new("/opt/somewhere/else/prime-agent")).is_none());
        assert!(
            parse_release_link(Path::new("../releases/1.2.3-linux-x64-short/prime-agent"))
                .is_none()
        );
    }

    #[test]
    fn repair_missing_sidecars_hardens_symlinks_marker_and_launcher_names() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let sha = "a".repeat(64);
        fixture(root, CURRENT_LAUNCHER, "0.2.0", &sha);
        let release_dir = root.join("releases").join(format!("0.2.0-linux-x64-{sha}"));
        std::fs::remove_file(release_dir.join(".archive-sha256")).unwrap();
        std::fs::remove_file(release_dir.join(".install-source")).unwrap();

        // Unsupported launcher name is rejected even if a symlink exists there.
        std::os::unix::fs::symlink(
            format!("../releases/0.2.0-linux-x64-{sha}/prime-agent"),
            root.join("bin").join("../evil"),
        )
        .ok();
        assert!(repair_missing_sidecars(root, "../other", "https://example.com").is_err());
        assert!(read_installation(root, "other").is_err());

        // Wrong `.managed` marker content is rejected.
        std::fs::write(root.join(".managed"), "wrong-marker").unwrap();
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://example.com").is_err());

        // Symlinked `.managed` file is rejected even when its target carries MANAGED_MARKER.
        let fake_marker = dir.path().join("fake-managed");
        std::fs::write(&fake_marker, MANAGED_MARKER).unwrap();
        std::fs::remove_file(root.join(".managed")).unwrap();
        std::os::unix::fs::symlink(&fake_marker, root.join(".managed")).unwrap();
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://example.com").is_err());
        std::fs::remove_file(root.join(".managed")).unwrap();
        std::fs::write(root.join(".managed"), MANAGED_MARKER).unwrap();

        // Dangling symlink at `.archive-sha256` or `.install-source` must fail closed without creating target.
        let victim = dir.path().join("outside-victim");
        std::os::unix::fs::symlink(&victim, release_dir.join(".install-source")).unwrap();
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://example.com").is_err());
        assert!(
            !victim.exists(),
            "dangling symlink target must never be written"
        );
        std::fs::remove_file(release_dir.join(".install-source")).unwrap();

        // Symlinked release directory is rejected.
        let moved_release = dir.path().join("moved-release");
        std::fs::rename(&release_dir, &moved_release).unwrap();
        std::os::unix::fs::symlink(&moved_release, &release_dir).unwrap();
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://example.com").is_err());
        std::fs::remove_file(&release_dir).unwrap();
        std::fs::rename(&moved_release, &release_dir).unwrap();

        // Valid repair writes 0o600 sidecars.
        assert!(repair_missing_sidecars(root, CURRENT_LAUNCHER, "https://example.com").unwrap());
        let mode = std::fs::symlink_metadata(release_dir.join(".install-source"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
}
