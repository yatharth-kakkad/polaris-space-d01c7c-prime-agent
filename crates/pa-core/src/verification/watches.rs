//! Host-side content receipts for an obligation's declared file watches.

use std::fs::{self, File};
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use anyhow::{anyhow, ensure, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{normalize_path_str, runs, VerificationObligation};

pub(super) fn contains(item: &VerificationObligation, path: &str) -> bool {
    let cwd = item.rest.get(runs::WATCH_BASE).and_then(Value::as_str);
    item.watch_files.iter().any(|w| paths_match(w, path, cwd))
}

pub(super) fn paths_match(watched: &str, mutated: &str, cwd: Option<&str>) -> bool {
    let watched = normalize_path_str(watched);
    let mutated = normalize_path_str(mutated);
    if watched.is_empty() || mutated.is_empty() {
        return false;
    }
    // Compare components without changing the persisted digest inputs. Path
    // ignores repeated separators and internal `.` but keeps `..` across links.
    let (w, m) = (Path::new(&watched), Path::new(&mutated));
    if w.is_absolute() == m.is_absolute() {
        return w == m;
    }
    let (absolute, relative) = if w.is_absolute() { (w, m) } else { (m, w) };
    let Some(cwd) = cwd else {
        // Passive and legacy watches have no locked base.
        return absolute.ends_with(relative);
    };
    let resolved = Path::new(cwd).join(relative);
    absolute == Path::new(&normalize_path_str(&resolved.to_string_lossy()))
}

/// Keep the original Python framing, but return the entire SHA-256 digest.
pub(super) fn digest(cwd: &Path, files: &[String]) -> Result<Option<String>> {
    if files.is_empty() {
        return Ok(None);
    }
    let mut sorted: Vec<_> = files.iter().collect();
    sorted.sort_unstable();
    let mut aggregate = Sha256::new();
    let mut buffer = [0_u8; 8192];
    let mut options = File::options();
    options.read(true);
    // A FIFO swapped in after the path check must not block open before the handle check.
    #[cfg(unix)]
    options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    let read_error = |err: io::Error| anyhow!("cannot read watched file: {}", err.kind());
    for rel in sorted {
        aggregate.update(rel.as_bytes());
        aggregate.update(b"\0");
        let path = cwd.join(rel);
        match fs::metadata(&path) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => aggregate.update(b"M"),
            Err(err) => return Err(read_error(err)),
            Ok(meta) => {
                ensure!(meta.is_file(), "expected a regular file to watch");
                let file = options.open(path).map_err(read_error)?;
                let opened = file.metadata().map_err(read_error)?;
                ensure!(opened.is_file(), "watched path changed while opening");
                // Read one byte beyond the observed size to reject growing or truncated files.
                let mut source = file.take(opened.len().saturating_add(1));
                let mut content = Sha256::new();
                loop {
                    let n = source.read(&mut buffer).map_err(read_error)?;
                    if n == 0 {
                        break;
                    }
                    content.update(&buffer[..n]);
                }
                ensure!(
                    source.limit() == 1,
                    "watched file size changed while reading"
                );
                aggregate.update(b"F:");
                aggregate.update(content.finalize());
            }
        }
        aggregate.update(b"\n");
    }
    Ok(Some(format!("files:{}", hex::encode(aggregate.finalize()))))
}

#[cfg(test)]
mod tests {
    use super::digest;
    use crate::verification::parse_watch_files;
    use serde_json::json;

    #[test]
    fn watches_sorted_names_missing_paths_and_file_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        assert_eq!(digest(cwd, &[]).unwrap(), None);
        let files = ["z.bin".to_string(), "absent".to_string()];
        let mut bytes = [0xff; 8193];
        std::fs::write(cwd.join("z.bin"), bytes).unwrap();
        let initial = digest(cwd, &files).unwrap();
        // Python hashlib reference for these inputs, including the missing-file marker.
        assert_eq!(
            initial.as_deref(),
            Some("files:42d4cf81b9daf54f22afdda08c3c557672e8d63f45deca69ba89f172da249750")
        );
        bytes[8192] = 0;
        std::fs::write(cwd.join("z.bin"), bytes).unwrap();
        assert_ne!(digest(cwd, &files).unwrap(), initial);
    }

    #[test]
    fn declared_watches_track_the_literal_relative_file() {
        let dir = tempfile::tempdir().unwrap();
        for (raw, name) in [
            (".//subject", "subject"),
            ("././other", "other"),
            #[cfg(unix)]
            (" subject ", " subject "),
            #[cfg(unix)]
            (r"data\value", r"data\value"),
        ] {
            let files = parse_watch_files(Some(&json!([raw]))).unwrap();
            let path = dir.path().join(name);
            assert_eq!(dir.path().join(&files[0]), path);
            let missing = digest(dir.path(), &files).unwrap();
            std::fs::write(path, "ready").unwrap();
            assert_ne!(digest(dir.path(), &files).unwrap(), missing);
        }
    }

    #[test]
    fn unsupported_watches_are_not_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        for invalid in ["", "  ", ".", "./", "././"] {
            assert!(parse_watch_files(Some(&json!(["subject", invalid]))).is_err());
        }
        for path in [".", "bad\0name"] {
            assert!(digest(dir.path(), &[path.to_string()]).is_err());
        }
        #[cfg(unix)]
        assert!(digest(dir.path(), &["/dev/null".to_string()]).is_err());
    }
}
