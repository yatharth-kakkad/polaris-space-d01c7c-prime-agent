//! The python-skill manifest concern: the pyproject parsing, and the normalization that
//! deduplicates and resolves sibling-local dependencies.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::{Digest, KernelPythonSkill, Path};

/// One normalized skill as recorded in the bootstrap version file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BootstrapPythonSkill {
    pub(super) import_name: String,
    pub(super) package_path: String,
    pub(super) pyproject_path: String,
    pub(super) pyproject_hash: String,
}

pub(super) fn file_content_hash(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => format!("sha256:{}", hex::encode(sha2::Sha256::digest(&bytes))),
        Err(_) => "unreadable".to_string(),
    }
}

fn read_toml_project_section(pyproject_path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(pyproject_path).ok()?;
    let mut start = None;
    for (index, line) in text.lines().enumerate() {
        if line.trim() == "[project]" {
            start = Some(index + 1);
            break;
        }
    }
    let start = start?;
    let mut section = String::new();
    for line in text.lines().skip(start) {
        let trimmed = line.trim_start();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            break;
        }
        section.push_str(line);
        section.push('\n');
    }
    Some(section)
}

pub(super) fn read_python_skill_project_name(skill: &BootstrapPythonSkill) -> String {
    let section = read_toml_project_section(Path::new(&skill.pyproject_path));
    let name = section.and_then(|text| {
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed
                .strip_prefix("name")
                .and_then(|r| r.trim_start().strip_prefix('='))
            {
                let value = rest.trim().trim_matches(|c| c == '"' || c == '\'');
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
        None
    });
    name.unwrap_or_else(|| skill.import_name.replace('_', "-"))
}

/// The identity uv replaces distributions by: project names are compared
/// case-insensitively with `-`/`_` equivalent.
pub(super) fn normalize_project_name(name: &str) -> String {
    name.replace('_', "-").to_lowercase()
}

fn parse_dependency_package_name(dependency: &str) -> Option<String> {
    let without_marker = dependency.split(';').next()?.trim();
    if without_marker.is_empty() {
        return None;
    }
    let name: String = without_marker
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        .collect();
    if name.is_empty() {
        return None;
    }
    Some(name.replace('_', "-").to_lowercase())
}

/// Names in the `[project] dependencies` array, tolerating quotes/escapes.
pub(super) fn read_python_skill_dependency_names(skill: &BootstrapPythonSkill) -> Vec<String> {
    let Some(section) = read_toml_project_section(Path::new(&skill.pyproject_path)) else {
        return Vec::new();
    };
    let mut dependencies = Vec::new();
    let mut in_dependencies = false;
    for line in section.lines() {
        let trimmed = line.trim();
        if in_dependencies {
            if trimmed.starts_with(']') {
                break;
            }
            for raw in trimmed.split(',') {
                let candidate = raw.trim().trim_matches(|c| c == '"' || c == '\'');
                if candidate.is_empty() {
                    continue;
                }
                if let Some(name) = parse_dependency_package_name(candidate) {
                    dependencies.push(name);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("dependencies") {
            if rest.trim_start().starts_with('=') {
                in_dependencies = true;
            }
        }
    }
    dependencies
}

pub(crate) fn to_bootstrap_skill(skill: &KernelPythonSkill) -> BootstrapPythonSkill {
    BootstrapPythonSkill {
        import_name: skill.import_name.clone(),
        package_path: skill.package_path.to_string_lossy().to_string(),
        pyproject_path: skill.pyproject_path.to_string_lossy().to_string(),
        pyproject_hash: file_content_hash(&skill.pyproject_path),
    }
}

/// Deduplicate skills (by importName + packagePath), resolve sibling-local
/// dependencies, and sort deterministically — matching `normalizePythonSkills`.
pub(crate) fn normalize_python_skills(
    python_skills: &[KernelPythonSkill],
) -> Vec<BootstrapPythonSkill> {
    fn add_skill(by_key: &mut Vec<(String, BootstrapPythonSkill)>, skill: BootstrapPythonSkill) {
        let key = format!("{}\u{0}{}", skill.import_name, skill.package_path);
        if by_key.iter().any(|(existing, _)| *existing == key) {
            return;
        }
        for dependency_name in read_python_skill_dependency_names(&skill) {
            if let Some(sibling) = resolve_sibling_python_skill_dependency(&skill, &dependency_name)
            {
                add_skill(by_key, sibling);
            }
        }
        by_key.push((key, skill));
    }
    let mut by_key: Vec<(String, BootstrapPythonSkill)> = Vec::new();
    for skill in python_skills {
        add_skill(&mut by_key, to_bootstrap_skill(skill));
    }
    let mut skills: Vec<BootstrapPythonSkill> = by_key.into_iter().map(|(_, s)| s).collect();
    skills.sort_by(|a, b| {
        a.package_path
            .cmp(&b.package_path)
            .then(a.import_name.cmp(&b.import_name))
    });
    skills
}

fn resolve_sibling_python_skill_dependency(
    skill: &BootstrapPythonSkill,
    dependency_name: &str,
) -> Option<BootstrapPythonSkill> {
    let siblings_dir = Path::new(&skill.package_path).parent()?;
    for entry in std::fs::read_dir(siblings_dir).ok()? {
        let entry = entry.ok()?;
        if !entry.file_type().ok()?.is_dir() {
            continue;
        }
        let package_path = entry.path();
        let pyproject_path = package_path.join("pyproject.toml");
        if !pyproject_path.exists() {
            continue;
        }
        let candidate = BootstrapPythonSkill {
            import_name: entry.file_name().to_string_lossy().replace('-', "_"),
            package_path: package_path.to_string_lossy().to_string(),
            pyproject_path: pyproject_path.to_string_lossy().to_string(),
            pyproject_hash: file_content_hash(&pyproject_path),
        };
        if normalize_project_name(&read_python_skill_project_name(&candidate)) == dependency_name {
            return Some(candidate);
        }
    }
    None
}

/// Normalize a Python distribution name for `.dist-info` lookup: collapse runs
/// of `-`, `_`, and `.` into `_` and lowercase (PEP 503 / PEP 427).
fn normalize_dist_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut last_sep = false;
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !last_sep {
                out.push('_');
                last_sep = true;
            }
        } else {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            last_sep = false;
        }
    }
    out
}

/// Resolve `path` through symlinks even when its trailing component(s) no longer
/// exist on disk (for example after a skill directory was moved away).
fn canonicalize_with_missing(path: &Path) -> PathBuf {
    let mut missing = Vec::new();
    let mut current = path;
    loop {
        if let Ok(mut resolved) = std::fs::canonicalize(current) {
            for component in missing.into_iter().rev() {
                resolved.push(component);
            }
            return resolved;
        }
        let (Some(parent), Some(name)) = (current.parent(), current.file_name()) else {
            return path.to_path_buf();
        };
        missing.push(name);
        if parent.as_os_str().is_empty() {
            return path.to_path_buf();
        }
        current = parent;
    }
}

/// The venv's `site-packages` directory: Windows (`Lib/site-packages`,
/// `lib/site-packages`) or Unix (`lib/python*/site-packages`).
pub(super) fn site_packages_dir(venv: &Path) -> Option<PathBuf> {
    for rel in ["Lib", "lib"] {
        let candidate = venv.join(rel).join("site-packages");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    let entries = std::fs::read_dir(venv.join("lib")).ok()?;
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        if !entry.file_name().to_string_lossy().starts_with("python") {
            continue;
        }
        let candidate = entry.path().join("site-packages");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

#[derive(serde::Deserialize)]
struct DirectUrl {
    url: String,
    #[serde(default)]
    dir_info: Option<DirectUrlDirInfo>,
}

#[derive(serde::Deserialize)]
struct DirectUrlDirInfo {
    #[serde(default)]
    editable: bool,
}

fn read_editable_direct_url_path(dist_info: &Path) -> Option<PathBuf> {
    let raw = std::fs::read_to_string(dist_info.join("direct_url.json")).ok()?;
    let parsed: DirectUrl = serde_json::from_str(&raw).ok()?;
    if !parsed.dir_info.is_some_and(|info| info.editable) {
        return None;
    }
    url::Url::parse(&parsed.url)
        .ok()
        .and_then(|url| url.to_file_path().ok())
}

fn read_dist_metadata_name(dist_info: &Path, fallback: &str) -> String {
    if let Ok(text) = std::fs::read_to_string(dist_info.join("METADATA")) {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("Name:") {
                let value = rest.trim();
                if !value.is_empty() {
                    return value.to_string();
                }
            }
        }
    }
    fallback.replace('_', "-")
}

fn record_entry_path(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('"') {
        let end = rest.find('"')?;
        return Some(&rest[..end]);
    }
    trimmed.split(',').next().filter(|value| !value.is_empty())
}

fn pth_file_points_to_package(site_packages: &Path, pth_path: &Path, expected_pkg: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(pth_path) else {
        return false;
    };
    let mut saw_directive = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        saw_directive = true;
        if trimmed.starts_with("import ") || trimmed.starts_with("import\t") {
            continue;
        }
        let raw = Path::new(trimmed);
        let target = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            site_packages.join(raw)
        };
        if !target.is_dir() {
            return false;
        }
        if !crate::skills::loader::canonicalize_path(&target).starts_with(expected_pkg) {
            return false;
        }
    }
    saw_directive
}

/// One scan of `site-packages/*.dist-info` shared across all skills in a single
/// readiness or sync pass.
pub(super) struct SitePackagesEditableIndex {
    site_packages: PathBuf,
    dist_infos_by_name: HashMap<String, Vec<PathBuf>>,
    editable_dists: Vec<(String, PathBuf)>,
}

impl SitePackagesEditableIndex {
    pub(super) fn scan(venv: &Path) -> Option<Self> {
        let site_packages = site_packages_dir(venv)?;
        let mut dist_infos_by_name: HashMap<String, Vec<PathBuf>> = HashMap::new();
        let mut editable_dists: Vec<(String, PathBuf)> = Vec::new();
        let entries = std::fs::read_dir(&site_packages).ok()?;
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let file_name = entry.file_name().to_string_lossy().into_owned();
            let Some(stem) = file_name.strip_suffix(".dist-info") else {
                continue;
            };
            let Some((raw_dist, _version)) = stem.split_once('-') else {
                continue;
            };
            let normalized = normalize_dist_name(raw_dist);
            let dist_info = entry.path();
            if let Some(target) = read_editable_direct_url_path(&dist_info) {
                let dist_name = read_dist_metadata_name(&dist_info, raw_dist);
                editable_dists.push((dist_name, canonicalize_with_missing(&target)));
            }
            dist_infos_by_name
                .entry(normalized)
                .or_default()
                .push(dist_info);
        }
        Some(Self {
            site_packages,
            dist_infos_by_name,
            editable_dists,
        })
    }

    /// True when `skill` has a single editable `.dist-info` in `site-packages`
    /// whose `direct_url.json` and recorded `.pth` file(s) point at `skill`'s
    /// current canonical package directory.
    pub(super) fn skill_link_current(&self, skill: &BootstrapPythonSkill) -> bool {
        let expected_pkg = crate::skills::loader::canonicalize_path(Path::new(&skill.package_path));
        if !expected_pkg.is_dir() {
            return false;
        }
        let dist_key = normalize_dist_name(&read_python_skill_project_name(skill));
        let Some(matches) = self.dist_infos_by_name.get(&dist_key) else {
            return false;
        };
        if matches.len() != 1 {
            return false;
        }
        let dist_info = &matches[0];
        let Some(direct_url_path) = read_editable_direct_url_path(dist_info) else {
            return false;
        };
        if !direct_url_path.is_dir()
            || crate::skills::loader::canonicalize_path(&direct_url_path) != expected_pkg
        {
            return false;
        }
        let Ok(record) = std::fs::read_to_string(dist_info.join("RECORD")) else {
            return false;
        };
        let pth_entries: Vec<&str> = record
            .lines()
            .filter_map(record_entry_path)
            .filter(|entry| {
                Path::new(entry)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pth"))
            })
            .collect();
        if pth_entries.is_empty() {
            return false;
        }
        pth_entries.iter().all(|rel| {
            let pth_path = self.site_packages.join(rel);
            pth_path.is_file()
                && pth_file_points_to_package(&self.site_packages, &pth_path, &expected_pkg)
        })
    }

    /// Editable distribution names still installed in `site-packages` whose
    /// `direct_url.json` points to a recorded skill directory that no longer
    /// exists on disk (excluding distributions already being reinstalled).
    pub(super) fn stale_dists_for_removed_paths(
        &self,
        removed_skills: &[BootstrapPythonSkill],
        installing_projects: &HashSet<String>,
    ) -> Vec<String> {
        if removed_skills.is_empty() {
            return Vec::new();
        }
        let removed_paths: HashSet<PathBuf> = removed_skills
            .iter()
            .map(|skill| canonicalize_with_missing(Path::new(&skill.package_path)))
            .collect();
        let mut stale = Vec::new();
        for (dist_name, target) in &self.editable_dists {
            if !removed_paths.contains(target) {
                continue;
            }
            if installing_projects.contains(&normalize_project_name(dist_name)) {
                continue;
            }
            if !stale.contains(dist_name) {
                stale.push(dist_name.clone());
            }
        }
        stale
    }
}

/// True when every skill in `python_skills` has a live editable link in `venv`
/// pointing at its current canonical package directory. When `venv` has no
/// `site-packages` directory (synthetic tests), defer to `.bootstrap-version`.
pub(super) fn editable_skill_links_current(
    venv: &Path,
    python_skills: &[BootstrapPythonSkill],
) -> bool {
    if python_skills.is_empty() {
        return true;
    }
    let Some(index) = SitePackagesEditableIndex::scan(venv) else {
        return true;
    };
    python_skills
        .iter()
        .all(|skill| index.skill_link_current(skill))
}
