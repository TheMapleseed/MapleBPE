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
use maplebpe_core::error::{display_path, io_at};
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
    atomic_write_with(path, contents, Existing::Replace)
}

/// What [`atomic_write_with`] does when something already exists at the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Existing {
    /// Replace an existing file, keeping its permissions (see [`atomic_write`]).
    Replace,
    /// Fail with an [`Error::Io`] of kind [`ErrorKind::AlreadyExists`] if
    /// anything (a file, a directory, or a symlink, even a dangling one) is at
    /// the target.
    Refuse,
}

/// Like [`atomic_write`], choosing what happens to an existing target.
///
/// With [`Existing::Refuse`] the target name is first claimed by creating it
/// exclusively (owner-only on Unix), and the finished temporary file is then
/// renamed over that claim. Checking for the file and writing it is
/// therefore one step: a file that appears at the target while the contents
/// are being written is never replaced. Until the rename, the claimed target
/// is an empty file; if the write fails, the claim is removed.
pub fn atomic_write_with(path: &Path, contents: &str, existing: Existing) -> Result<(), Error> {
    let (parent, file_name) = split_target(path)?;
    let existing_permissions = match existing {
        Existing::Refuse => {
            claim_new(path)?;
            None
        }
        Existing::Replace => match std::fs::metadata(path) {
            Ok(meta) if meta.is_dir() => {
                return Err(Error::Model(format!(
                    "{} is a directory, not a file",
                    display_path(path)
                )));
            }
            Ok(meta) => Some(meta.permissions()),
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => return Err(io_at(path, err)),
        },
    };
    let release_claim = || {
        if existing == Existing::Refuse {
            let _ = std::fs::remove_file(path);
        }
    };

    let (temporary, mut file) = match create_temporary(parent, file_name) {
        Ok(created) => created,
        Err(err) => {
            release_claim();
            return Err(err);
        }
    };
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
        release_claim();
        return Err(err);
    }
    sync_directory(parent)
}

/// Create `path` exclusively, failing if anything is already there. Symlinks
/// are not followed, so a dangling one counts as existing.
fn claim_new(path: &Path) -> Result<(), Error> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map(drop).map_err(|err| io_at(path, err))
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
            display_path(path)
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
                display_path(path)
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
                    display_path(path)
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
        .map_err(|_| Error::Model(format!("{} is not valid UTF-8", display_path(path))))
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
                display_path(label)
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
    fn refusing_to_replace_is_checked_when_the_file_is_created() {
        use super::{Existing, atomic_write_with};
        use std::io::ErrorKind;
        let dir = scratch("refuse");
        let path = dir.join("model.kdl");
        atomic_write_with(&path, "first", Existing::Refuse).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first");
        let refused = atomic_write_with(&path, "second", Existing::Refuse).unwrap_err();
        assert!(
            matches!(&refused, maplebpe_core::Error::Io { source, .. } if source.kind() == ErrorKind::AlreadyExists),
            "{refused}"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first");
        assert!(atomic_write_with(&dir, "x", Existing::Refuse).is_err());
        atomic_write_with(&path, "third", Existing::Replace).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "third");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fresh = dir.join("fresh.kdl");
            atomic_write_with(&fresh, "new", Existing::Refuse).unwrap();
            let mode = std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            // A dangling symlink counts as existing and is left alone.
            let link = dir.join("dangling.kdl");
            std::os::unix::fs::symlink(dir.join("nowhere"), &link).unwrap();
            assert!(atomic_write_with(&link, "x", Existing::Refuse).is_err());
            assert!(!dir.join("nowhere").exists());
            assert!(
                std::fs::symlink_metadata(&link)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
        }
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftovers, 0);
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
