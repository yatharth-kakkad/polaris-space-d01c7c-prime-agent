//! Discovery only: one latest project observation per saved session and cwd.
//! Like the Python writer, skip a missing, busy or unsafe registry. An
//! observation never grants cleanup rights or changes a command's result.

use std::fs::File;
use std::io::Write;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rustix::fs::{self, AtFlags, FileType, FlockOperation, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::process::geteuid;
use serde_json::{json, Value};
use uuid::Uuid;

const MAX_RECORD: usize = 16 * 1024;
const MARKERS: [&str; 6] = [
    ".git",
    "Cargo.toml",
    "pyproject.toml",
    "package.json",
    "go.mod",
    "CMakeLists.txt",
];

pub(super) struct Project {
    pub(super) agent: PathBuf,
    pub(super) session: String,
    pub(super) cwd: PathBuf,
}

pub(super) struct Job {
    agent: PathBuf,
    name: String,
    record: Value,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Outcome {
    Retained,
    Interrupted,
}

// Resolve system aliases above the root, never a redirected final component.
fn root(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    Some(path.parent()?.canonicalize().ok()?.join(path.file_name()?))
}

fn same(a: &Stat, b: &Stat) -> bool {
    a.st_dev == b.st_dev && a.st_ino == b.st_ino
}

fn directory(parent: impl AsFd, name: &Path) -> Option<(OwnedFd, Stat)> {
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW;
    let fd = fs::openat(&parent, name, flags, Mode::empty()).ok()?;
    let info = fs::fstat(&fd).ok()?;
    let entry = fs::statat(&parent, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    same(&info, &entry).then_some((fd, info))
}

/// Publish before spawning. The pid identifies the dispatching worker, not a
/// claim that all subprocesses share its lifetime.
pub(super) async fn begin(project: Option<Project>) -> Option<Job> {
    let Project {
        agent,
        session,
        cwd,
    } = project?;
    tokio::task::spawn_blocking(move || {
        let project = root(&cwd)?;
        let path = project.to_str()?;
        if session.is_empty()
            || session.len() > 128
            || !session
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            || path.len() > 4096
            || path.chars().any(char::is_control)
        {
            return None;
        }
        let (dir, info) = directory(fs::CWD, &project)?;
        if !MARKERS.into_iter().any(|name| {
            fs::statat(&dir, name, AtFlags::SYMLINK_NOFOLLOW).is_ok_and(|marker| {
                let kind = FileType::from_raw_mode(marker.st_mode);
                kind == FileType::RegularFile || (name == ".git" && kind == FileType::Directory)
            })
        }) {
            return None;
        }
        let pid = std::process::id();
        let key = crate::paths::hash_key(&format!("{session}\0{path}"), 64);
        let job = Job {
            agent: root(&agent)?,
            name: format!("{key}.json"),
            record: json!({
                "version": 2, "jobId": Uuid::new_v4().simple().to_string(), "session": session,
                "project": path, "path": path, "device": info.st_dev, "inode": info.st_ino,
                "kind": "project", "state": "running", "updatedAt": crate::util::now_ms(),
                "pid": pid, "processStart": crate::lease::get_process_start_id(pid),
            }),
        };
        job.publish(/*previous*/ None)?;
        Some(job)
    })
    .await
    .ok()?
}

fn private_file(info: &Stat) -> bool {
    FileType::from_raw_mode(info.st_mode) == FileType::RegularFile
        && Mode::from_raw_mode(info.st_mode) == (Mode::RUSR | Mode::WUSR)
        && info.st_uid == geteuid().as_raw()
        && info.st_nlink == 1
        && usize::try_from(info.st_size).is_ok_and(|size| size <= MAX_RECORD)
}

fn check_record(parent: &OwnedFd, name: &str, file: &File, expected: &[u8]) -> Option<()> {
    let entry = fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    if !private_file(&entry) || !same(&entry, &fs::fstat(file).ok()?) {
        return None;
    }
    let mut bytes = vec![0; expected.len() + 1];
    let read = file.read_at(&mut bytes, 0).ok()?;
    (&bytes[..read] == expected).then_some(())
}

impl Job {
    pub(super) async fn settle(mut self, outcome: Outcome) {
        // A concurrent launch, a removed record, or a failed finalization must
        // leave the current observation alone. Shell results are independent.
        let _ = tokio::task::spawn_blocking(move || {
            let previous = serde_json::to_vec(&self.record).ok()?;
            self.record["state"] = json!(outcome);
            self.record["updatedAt"] = json!(crate::util::now_ms());
            self.publish(Some(&previous))
        })
        .await;
    }

    fn publish(&self, previous: Option<&[u8]>) -> Option<()> {
        let payload = serde_json::to_vec(&self.record).ok()?;
        let (mut dir, agent) = directory(fs::CWD, &self.agent)?;
        let uid = geteuid().as_raw();
        if payload.len() > MAX_RECORD || agent.st_uid != uid || agent.st_mode & 0o022 != 0 {
            return None;
        }
        for part in ["build-outputs", "v2", "observed"] {
            if previous.is_none() {
                match fs::mkdirat(&dir, part, Mode::RWXU) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(_) => return None,
                }
            }
            let (child, info) = directory(&dir, Path::new(part))?;
            if info.st_uid != uid || Mode::from_raw_mode(info.st_mode) != Mode::RWXU {
                return None;
            }
            dir = child;
        }
        // Shared with the Python writer. Never wait behind another job.
        fs::flock(&dir, FlockOperation::NonBlockingLockExclusive).ok()?;
        let flags = OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
        let destination = || fs::statat(&dir, &self.name, AtFlags::SYMLINK_NOFOLLOW);
        let original = match destination() {
            Ok(info) if private_file(&info) => Some(info),
            Err(Errno::NOENT) if previous.is_none() => None,
            _ => return None,
        };
        if let Some(expected) = previous {
            let old = File::from(
                fs::openat(&dir, &self.name, flags | OFlags::RDONLY, Mode::empty()).ok()?,
            );
            check_record(&dir, &self.name, &old, expected)?;
        }

        let tmp = format!(".{}.tmp", Uuid::new_v4().simple());
        let mut stage = File::from(
            fs::openat(
                &dir,
                &tmp,
                flags | OFlags::RDWR | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR,
            )
            .ok()?,
        );
        let published = (|| {
            stage.write_all(&payload).ok()?;
            check_record(&dir, &tmp, &stage, &payload)?;
            match (original, destination()) {
                (Some(old), Ok(now)) if private_file(&now) && same(&old, &now) => {}
                (None, Err(Errno::NOENT)) => {}
                _ => return None,
            }
            fs::renameat(&dir, &tmp, &dir, &self.name).ok()
        })();
        if published.is_none() {
            let entry = fs::statat(&dir, &tmp, AtFlags::SYMLINK_NOFOLLOW).ok()?;
            if same(&entry, &fs::fstat(&stage).ok()?) {
                fs::unlinkat(&dir, &tmp, AtFlags::empty()).ok()?;
            }
        }
        published
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};

    fn project(root: &Path) -> Project {
        let cwd = root.join("project");
        std::fs::create_dir_all(cwd.join(".git")).unwrap();
        Project {
            agent: root.to_owned(),
            session: "test".into(),
            cwd,
        }
    }

    #[tokio::test]
    async fn an_earlier_shell_cannot_settle_a_later_job() {
        let dir = tempfile::tempdir().unwrap();
        pa_core::platform::perms::restrict_dir(dir.path()).unwrap();
        let first = begin(Some(project(dir.path()))).await.unwrap();
        let next = begin(Some(project(dir.path()))).await.unwrap();
        let bucket = dir.path().join("build-outputs/v2/observed");
        first.settle(Outcome::Interrupted).await;
        let record = std::fs::read(bucket.join(&next.name)).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&record).unwrap(),
            next.record
        );

        let held = File::open(&bucket).unwrap();
        fs::flock(&held, FlockOperation::NonBlockingLockExclusive).unwrap();
        assert!(begin(Some(project(dir.path()))).await.is_none());
        assert_eq!(std::fs::read(bucket.join(next.name)).unwrap(), record);
    }

    #[tokio::test]
    async fn unsafe_directories_and_redirected_records_are_not_used() {
        let dir = tempfile::tempdir().unwrap();
        pa_core::platform::perms::restrict_dir(dir.path()).unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let outputs = dir.path().join("build-outputs");
        symlink(elsewhere.path(), &outputs).unwrap();
        assert!(begin(Some(project(dir.path()))).await.is_none());
        assert!(!elsewhere.path().join("v2").exists());

        std::fs::remove_file(&outputs).unwrap();
        std::fs::create_dir(&outputs).unwrap();
        std::fs::set_permissions(&outputs, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(begin(Some(project(dir.path()))).await.is_none());
        assert!(!outputs.join("v2").exists());

        pa_core::platform::perms::restrict_dir(&outputs).unwrap();
        let job = begin(Some(project(dir.path()))).await.unwrap();
        let path = outputs.join("v2/observed").join(&job.name);
        let target = elsewhere.path().join("preserve");
        std::fs::rename(&path, &target).unwrap();
        symlink(&target, &path).unwrap();
        let before = std::fs::read(&target).unwrap();
        job.settle(Outcome::Retained).await;
        assert!(begin(Some(project(dir.path()))).await.is_none());
        assert!(path.is_symlink());
        assert_eq!(std::fs::read(&target).unwrap(), before);
    }
}
