//! Asynchronous Tokio I/O and non-blocking compute helpers.
//!
//! Every file read enforces byte limits while streaming, every write is atomic
//! via temporary-file rename, concurrent multi-file reads bound open file
//! descriptors with a [`Semaphore`], and CPU-heavy parsing or tokenization
//! runs off the Tokio reactor via [`tokio::task::spawn_blocking`] (backed by
//! Rayon for batch and parallel work).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use tok_bpe::Bpe;
use tok_char::CharTokenizer;
use tok_core::error::io_at;
use tok_core::limits::MAX_MODEL_FILE_BYTES;
use tok_core::{Error, Tokenizer};

use crate::{Loaded, bpe_to_kdl, char_to_kdl, model_kdl};

/// Maximum number of files opened simultaneously by [`read_files_concurrently`],
/// preventing file-descriptor exhaustion on large file lists.
const MAX_CONCURRENT_FILES: usize = 32;

/// Read a UTF-8 file of at most `max` bytes asynchronously.
///
/// The size cap is enforced incrementally as bytes arrive, so an oversized or
/// endless stream is rejected before exhausting memory.
pub async fn read_limited_async(path: &Path, max: u64) -> Result<String, Error> {
    let mut file = File::open(path).await.map_err(|err| io_at(path, err))?;
    let mut buf = Vec::new();
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut chunk)
            .await
            .map_err(|err| io_at(path, err))?;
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

/// Read a model or vocabulary file asynchronously under the standard size limit.
pub async fn read_model_file_async(path: &Path) -> Result<String, Error> {
    read_limited_async(path, MAX_MODEL_FILE_BYTES).await
}

/// Read multiple UTF-8 files concurrently on Tokio, each bounded by `max_each`
/// bytes, returning their contents in the exact order of `paths`.
pub async fn read_files_concurrently(
    paths: &[PathBuf],
    max_each: u64,
) -> Result<Vec<String>, Error> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if paths.len() == 1 {
        return Ok(vec![read_limited_async(&paths[0], max_each).await?]);
    }

    let limiter = Arc::new(Semaphore::new(MAX_CONCURRENT_FILES));
    let mut set: JoinSet<Result<(usize, String), Error>> = JoinSet::new();
    for (index, path) in paths.iter().cloned().enumerate() {
        let limiter = Arc::clone(&limiter);
        set.spawn(async move {
            let _permit = limiter
                .acquire_owned()
                .await
                .map_err(|_| Error::Internal("file-read semaphore closed"))?;
            let text = read_limited_async(&path, max_each).await?;
            Ok((index, text))
        });
    }

    let mut slots: Vec<Option<String>> = vec![None; paths.len()];
    while let Some(joined) = set.join_next().await {
        let (index, text) =
            joined.map_err(|_| Error::Internal("async file-read task failed"))??;
        slots[index] = Some(text);
    }

    slots
        .into_iter()
        .map(|slot| slot.ok_or(Error::Internal("missing concurrent file result")))
        .collect()
}

/// Write `contents` atomically to `path` using Tokio file I/O.
pub async fn atomic_write_async(path: &Path, contents: &str) -> Result<(), Error> {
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

    let write_result = async {
        let mut file = File::create(&temporary)
            .await
            .map_err(|err| io_at(&temporary, err))?;
        file.write_all(contents.as_bytes())
            .await
            .map_err(|err| io_at(&temporary, err))?;
        file.sync_all()
            .await
            .map_err(|err| io_at(&temporary, err))?;
        tokio::fs::rename(&temporary, path)
            .await
            .map_err(|err| io_at(path, err))?;
        if let Ok(dir) = File::open(parent).await {
            let _ = dir.sync_all().await;
        }
        Ok(())
    }
    .await;

    if write_result.is_err() {
        let _ = tokio::fs::remove_file(&temporary).await;
    }
    write_result
}

/// Read and validate a model file asynchronously, parsing on Tokio's blocking
/// pool so large models do not stall async I/O tasks.
pub async fn load_async(path: impl AsRef<Path>) -> Result<Loaded, Error> {
    let text = read_model_file_async(path.as_ref()).await?;
    tokio::task::spawn_blocking(move || model_kdl::load(&text))
        .await
        .map_err(|_| Error::Internal("model parse task failed"))?
}

/// Format and write a BPE model to `path` as KDL asynchronously.
pub async fn save_bpe_async(path: impl AsRef<Path>, model: &Bpe) -> Result<(), Error> {
    let kdl = bpe_to_kdl(model);
    atomic_write_async(path.as_ref(), &kdl).await
}

/// Format and write a character-level model to `path` as KDL asynchronously.
pub async fn save_char_async(path: impl AsRef<Path>, model: &CharTokenizer) -> Result<(), Error> {
    let kdl = char_to_kdl(model);
    atomic_write_async(path.as_ref(), &kdl).await
}

/// Encode `text` on Tokio's blocking pool (using [`Bpe::encode_parallel`] for
/// large BPE inputs) without blocking async tasks.
pub async fn encode_bpe_async(
    model: Arc<Bpe>,
    text: String,
    threads: usize,
) -> Result<Vec<u32>, Error> {
    tokio::task::spawn_blocking(move || model.encode_parallel(&text, threads))
        .await
        .map_err(|_| Error::Internal("async encode task failed"))?
}

/// Encode a batch of texts off the Tokio reactor, dispatching onto Rayon's
/// work-stealing pool.
pub async fn encode_batch_async<T>(
    tokenizer: Arc<T>,
    texts: Vec<String>,
    threads: usize,
) -> Result<Vec<Result<Vec<u32>, Error>>, Error>
where
    T: Tokenizer + 'static,
{
    tokio::task::spawn_blocking(move || {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        tokenizer.encode_batch(&refs, threads)
    })
    .await
    .map_err(|_| Error::Internal("async batch encode task failed"))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use tok_bpe::{Bpe, Tokenizer};

    use super::{
        encode_batch_async, encode_bpe_async, load_async, read_files_concurrently,
        read_limited_async, save_bpe_async,
    };
    use crate::Loaded;

    fn scratch(name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/async-format-tests")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn async_save_load_and_encode_round_trip() {
        let dir = scratch("round-trip");
        let path = dir.join("model.kdl");
        let model = Bpe::train("red red red blue green", 280, &["<e>"]).unwrap();
        save_bpe_async(&path, &model).await.unwrap();

        let Loaded::Bpe(loaded) = load_async(&path).await.unwrap() else {
            panic!("expected BPE model");
        };
        assert_eq!(*loaded, model);

        let arc = Arc::new(*loaded);
        let ids = encode_bpe_async(Arc::clone(&arc), "red blue".to_owned(), 2)
            .await
            .unwrap();
        assert_eq!(ids, model.encode("red blue").unwrap());

        let batch = encode_batch_async(arc, vec!["red".to_owned(), "blue".to_owned()], 2)
            .await
            .unwrap();
        assert_eq!(batch[0].as_ref().unwrap(), &model.encode("red").unwrap());
        assert_eq!(batch[1].as_ref().unwrap(), &model.encode("blue").unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn concurrent_reads_preserve_input_order_and_limits() {
        let dir = scratch("concurrent");
        let mut paths = Vec::new();
        for i in 0..8 {
            let p = dir.join(format!("part-{i}.txt"));
            std::fs::write(&p, format!("chunk-{i}")).unwrap();
            paths.push(p);
        }
        let got = read_files_concurrently(&paths, 1024).await.unwrap();
        let expected: Vec<String> = (0..8).map(|i| format!("chunk-{i}")).collect();
        assert_eq!(got, expected);

        assert!(read_limited_async(&paths[0], 3).await.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
