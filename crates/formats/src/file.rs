//! Atomic writes and size-limited reads for model and vocabulary files.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use tok_core::Error;
use tok_core::error::io_at;
use tok_core::limits::MAX_MODEL_FILE_BYTES;

/// Write `contents` to `path`.
///
/// The text goes to a temporary file in the same directory, is flushed to
/// disk, and is then renamed over `path`. Readers see either the old file or
/// the new one, never a partial write.
pub fn atomic_write(path: &Path, contents: &str) -> Result<(), Error> {
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .ok_or_else(|| Error::Model(format!("cannot write to {}", path.display())))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let mut temporary_name = std::ffi::OsString::from(".");
    temporary_name.push(file_name);
    temporary_name.push(format!(".{}.{nanos}.tmp", std::process::id()));
    let temporary = parent.join(temporary_name);

    let write_result = (|| -> Result<(), Error> {
        let mut file = File::create(&temporary).map_err(|err| io_at(&temporary, err))?;
        file.write_all(contents.as_bytes())
            .map_err(|err| io_at(&temporary, err))?;
        file.sync_all().map_err(|err| io_at(&temporary, err))?;
        std::fs::rename(&temporary, path).map_err(|err| io_at(path, err))?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    write_result
}

/// Read a UTF-8 file of at most `max` bytes.
///
/// The limit is enforced while reading, so an oversized or endless file is
/// refused without being loaded.
pub fn read_limited(path: &Path, max: u64) -> Result<String, Error> {
    let mut file = File::open(path).map_err(|err| io_at(path, err))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let read = file.read(&mut chunk).map_err(|err| io_at(path, err))?;
        if read == 0 {
            break;
        }
        let next = (buf.len() as u64)
            .checked_add(read as u64)
            .ok_or(Error::CountOverflow)?;
        if next > max {
            return Err(Error::Model(format!(
                "{} exceeds the {max}-byte file limit",
                path.display()
            )));
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    String::from_utf8(buf)
        .map_err(|_| Error::Model(format!("{} is not valid UTF-8", path.display())))
}

/// Read a model or vocabulary file under the standard size limit.
pub fn read_model_file(path: &Path) -> Result<String, Error> {
    read_limited(path, MAX_MODEL_FILE_BYTES)
}
