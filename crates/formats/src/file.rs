//! Atomic writes and size-limited reads for model and vocabulary files.
//!
//! These are the only implementations: the async versions in
//! [`async_io`](crate::async_io) run them on Tokio's blocking pool, so both
//! paths behave identically.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use maplebpe_core::Error;
use maplebpe_core::error::io_at;
use maplebpe_core::limits::MAX_MODEL_FILE_BYTES;

/// Distinguishes temporary files created by this process at the same instant.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fresh temporary names to try before giving up.
const TEMP_ATTEMPTS: u32 = 64;

/// Read chunk size.
const CHUNK_BYTES: usize = 64 * 1024;

/// Write `contents` to `path`.
///
/// The text goes to a new temporary file in the same directory, is flushed to
/// disk, and is then renamed over `path`. Readers see either the old file or
/// the new one, never a partial write.
///
/// The temporary file is created exclusively, so an existing file or symlink
/// at that name is never opened or truncated. When `path` already exists, its
/// permissions are copied to the temporary file before any data is written.
/// Directory targets and paths ending in a separator are refused.
pub fn atomic_write(path: &Path, contents: &str) -> Result<(), Error> {
    let (parent, file_name) = split_target(path)?;
    let existing_permissions = match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => {
            return Err(Error::Model(format!(
                "{} is a directory, not a file",
                path.display()
            )));
        }
        Ok(meta) => Some(meta.permissions()),
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => return Err(io_at(path, err)),
    };

    let (temporary, mut file) = create_temporary(parent, file_name)?;
    let written = (|| -> Result<(), Error> {
        if let Some(permissions) = existing_permissions {
            file.set_permissions(permissions)
                .map_err(|err| io_at(&temporary, err))?;
        }
        file.write_all(contents.as_bytes())
            .map_err(|err| io_at(&temporary, err))?;
        file.sync_all().map_err(|err| io_at(&temporary, err))
    })();
    // Close before renaming: some platforms refuse to rename an open file.
    drop(file);
    if let Err(err) =
        written.and_then(|()| std::fs::rename(&temporary, path).map_err(|err| io_at(path, err)))
    {
        let _ = std::fs::remove_file(&temporary);
        return Err(err);
    }
    sync_directory(parent)
}

/// The directory to write into and the file name, refusing paths that name a
/// directory.
fn split_target(path: &Path) -> Result<(&Path, &std::ffi::OsStr), Error> {
    let ends_with_separator = path
        .as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|&byte| byte == b'/' || (cfg!(windows) && byte == b'\\'));
    let file_name = path.file_name().filter(|_| !ends_with_separator);
    let Some(file_name) = file_name else {
        return Err(Error::Model(format!(
            "{} does not name a file",
            path.display()
        )));
    };
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    Ok((parent, file_name))
}

/// Create a new, uniquely named temporary file next to the target.
fn create_temporary(parent: &Path, file_name: &std::ffi::OsStr) -> Result<(PathBuf, File), Error> {
    let mut last_error = None;
    for _ in 0..TEMP_ATTEMPTS {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let count = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = OsString::from(".");
        name.push(file_name);
        name.push(format!(".{}.{count}.{nanos}.tmp", std::process::id()));
        let temporary = parent.join(name);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        // New files are owner-only. A file that is replaced keeps its existing
        // permissions (copied before any data is written; see `atomic_write`).
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => last_error = Some(err),
            Err(err) => return Err(io_at(&temporary, err)),
        }
    }
    let err = last_error.unwrap_or_else(|| ErrorKind::AlreadyExists.into());
    Err(io_at(parent, err))
}

/// Flush the directory entry for the rename to disk.
///
/// Filesystems that cannot sync a directory report it as unsupported or
/// invalid; that is not a failure of the write.
#[cfg(unix)]
fn sync_directory(dir: &Path) -> Result<(), Error> {
    let handle = File::open(dir).map_err(|err| io_at(dir, err))?;
    match handle.sync_all() {
        Ok(()) => Ok(()),
        Err(err) if matches!(err.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported) => {
            Ok(())
        }
        Err(err) => Err(io_at(dir, err)),
    }
}

/// Directories cannot be opened for syncing on this platform; the rename is
/// already durable once the file data is synced.
#[cfg(not(unix))]
fn sync_directory(_dir: &Path) -> Result<(), Error> {
    Ok(())
}

/// Read a UTF-8 file of at most `max` bytes.
///
/// The limit is enforced while reading, so an oversized or endless file is
/// refused without being loaded.
pub fn read_limited(path: &Path, max: u64) -> Result<String, Error> {
    read_bounded(path, max, None)
}

/// A byte budget shared by several concurrent reads, with a flag that stops
/// them all once any one of them fails.
#[derive(Debug, Default)]
pub(crate) struct SharedBudget {
    used: AtomicU64,
    limit: u64,
    stop: AtomicBool,
}

impl SharedBudget {
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            limit,
            stop: AtomicBool::new(false),
        }
    }

    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Count `bytes` against the budget.
    fn take(&self, bytes: u64, path: &Path) -> Result<(), Error> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(Error::Model(format!(
                "reading {} was stopped because another read failed",
                path.display()
            )));
        }
        let before = self.used.fetch_add(bytes, Ordering::Relaxed);
        match before.checked_add(bytes) {
            Some(total) if total <= self.limit => Ok(()),
            _ => {
                self.stop();
                Err(Error::Model(format!(
                    "input exceeds the {}-byte total limit (while reading {})",
                    self.limit,
                    path.display()
                )))
            }
        }
    }
}

/// Read a UTF-8 file of at most `max` bytes, also counting every chunk against
/// `budget` when one is given.
pub(crate) fn read_bounded(
    path: &Path,
    max: u64,
    budget: Option<&SharedBudget>,
) -> Result<String, Error> {
    let file = File::open(path).map_err(|err| io_at(path, err))?;
    let bytes = read_stream(file, max, budget, path)?;
    String::from_utf8(bytes)
        .map_err(|_| Error::Model(format!("{} is not valid UTF-8", path.display())))
}

/// Read all of `reader` into memory, refusing more than `max` bytes.
///
/// `label` names the source in error messages.
pub(crate) fn read_stream(
    mut reader: impl Read,
    max: u64,
    budget: Option<&SharedBudget>,
    label: &Path,
) -> Result<Vec<u8>, Error> {
    let mut buf = Vec::new();
    let mut chunk = vec![0u8; CHUNK_BYTES];
    loop {
        let read = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => read,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(io_at(label, err)),
        };
        let next = (buf.len() as u64)
            .checked_add(read as u64)
            .ok_or(Error::CountOverflow)?;
        if next > max {
            return Err(Error::Model(format!(
                "{} exceeds the {max}-byte limit",
                label.display()
            )));
        }
        if let Some(budget) = budget {
            budget.take(read as u64, label)?;
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    Ok(buf)
}

/// Read a model or vocabulary file under the standard size limit.
pub fn read_model_file(path: &Path) -> Result<String, Error> {
    read_limited(path, MAX_MODEL_FILE_BYTES)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{SharedBudget, atomic_write, read_bounded, read_limited};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("maplebpe-formats-file-{}", std::process::id()))
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn atomic_write_replaces_and_refuses_directories() {
        let dir = scratch("atomic");
        let path = dir.join("out.kdl");
        atomic_write(&path, "one").unwrap();
        atomic_write(&path, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
        assert!(atomic_write(&dir, "x").is_err(), "existing directory");
        let trailing = PathBuf::from(format!("{}/", dir.join("new").display()));
        assert!(atomic_write(&trailing, "x").is_err(), "trailing separator");
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftovers, 0, "no temporary files are left behind");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_keeps_the_existing_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("permissions");
        let path = dir.join("secret.kdl");
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        atomic_write(&path, "new").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_creates_new_files_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("new-mode");
        let path = dir.join("fresh.kdl");
        atomic_write(&path, "new").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_budget_caps_the_total_across_files() {
        let dir = scratch("budget");
        let a = dir.join("a.txt");
        let b = dir.join("b.txt");
        std::fs::write(&a, "12345").unwrap();
        std::fs::write(&b, "67890").unwrap();
        let budget = SharedBudget::new(8);
        assert!(read_bounded(&a, 100, Some(&budget)).is_ok());
        assert!(read_bounded(&b, 100, Some(&budget)).is_err());
        assert!(read_limited(&a, 4).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
