//! Asynchronous Tokio I/O and non-blocking compute helpers.
//!
//! File reads and atomic writes run the synchronous implementations (such as
//! [`crate::atomic_write`]) on Tokio's blocking pool, so the async and sync paths share
//! one set of limits and checks. Concurrent multi-file reads keep at most
//! [`MAX_CONCURRENT_FILES`] files open and share one total byte budget.
//! CPU-heavy parsing, serialization, and tokenization run off the Tokio
//! reactor via [`tokio::task::spawn_blocking`] (backed by Rayon for batch and
//! parallel work).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::task::JoinSet;

use maplebpe_bpe::Bpe;
use maplebpe_char::CharTokenizer;
use maplebpe_core::limits::MAX_MODEL_FILE_BYTES;
use maplebpe_core::{Error, Tokenizer};

use crate::file::{Existing, SharedBudget, atomic_write_with, read_bounded, read_stream};
use crate::{Loaded, bpe_to_kdl, char_to_kdl, model_kdl};

/// Maximum number of files read at the same time by [`read_files_concurrently`],
/// preventing file-descriptor exhaustion on large file lists.
pub const MAX_CONCURRENT_FILES: usize = 32;

/// Run `job` on Tokio's blocking pool, reporting a panic or cancellation as an
/// [`Error::Internal`] instead of unwinding into the caller.
async fn blocking<T: Send + 'static>(
    what: &'static str,
    job: impl FnOnce() -> Result<T, Error> + Send + 'static,
) -> Result<T, Error> {
    match tokio::task::spawn_blocking(job).await {
        Ok(result) => result,
        Err(err) if err.is_panic() => Err(Error::Internal(panicked(what))),
        Err(_) => Err(Error::Internal(cancelled(what))),
    }
}

fn panicked(what: &'static str) -> &'static str {
    match what {
        "read" => "a file-read task panicked",
        "write" => "a file-write task panicked",
        "parse" => "a model-parse task panicked",
        "serialize" => "a model-serialize task panicked",
        "encode" => "an encode task panicked",
        _ => "a background task panicked",
    }
}

fn cancelled(what: &'static str) -> &'static str {
    match what {
        "read" => "a file-read task was cancelled",
        "write" => "a file-write task was cancelled",
        "parse" => "a model-parse task was cancelled",
        "serialize" => "a model-serialize task was cancelled",
        "encode" => "an encode task was cancelled",
        _ => "a background task was cancelled",
    }
}

/// Read a UTF-8 file of at most `max` bytes asynchronously.
///
/// The size cap is enforced incrementally as bytes arrive, so an oversized or
/// endless stream is rejected before exhausting memory.
pub async fn read_limited_async(path: &Path, max: u64) -> Result<String, Error> {
    let path = path.to_path_buf();
    blocking("read", move || read_bounded(&path, max, None)).await
}

/// Read standard input as UTF-8, refusing more than `max` bytes.
pub async fn read_stdin_limited_async(max: u64) -> Result<String, Error> {
    blocking("read", move || {
        let label = Path::new("standard input");
        let bytes = read_stream(std::io::stdin().lock(), max, None, label)?;
        String::from_utf8(bytes)
            .map_err(|_| Error::Model("standard input is not valid UTF-8".to_owned()))
    })
    .await
}

/// Read a model or vocabulary file asynchronously under the standard size limit.
pub async fn read_model_file_async(path: &Path) -> Result<String, Error> {
    read_limited_async(path, MAX_MODEL_FILE_BYTES).await
}

/// Read multiple UTF-8 files concurrently, each bounded by `max_each` bytes and
/// all together by `max_total` bytes, returning their contents in the exact
/// order of `paths`.
///
/// At most [`MAX_CONCURRENT_FILES`] reads are in flight. On the first failure
/// the remaining reads are told to stop and are awaited before the error is
/// returned, so no file handle outlives the call.
pub async fn read_files_concurrently(
    paths: &[PathBuf],
    max_each: u64,
    max_total: u64,
) -> Result<Vec<String>, Error> {
    let budget = Arc::new(SharedBudget::new(max_total));
    let mut set: JoinSet<Result<(usize, String), Error>> = JoinSet::new();
    let mut queue = paths.iter().cloned().enumerate();
    let mut slots: Vec<Option<String>> = vec![None; paths.len()];

    let spawn_next = |set: &mut JoinSet<_>, queue: &mut dyn Iterator<Item = (usize, PathBuf)>| {
        if let Some((index, path)) = queue.next() {
            let budget = Arc::clone(&budget);
            set.spawn_blocking(move || {
                read_bounded(&path, max_each, Some(&budget)).map(|text| (index, text))
            });
        }
    };
    for _ in 0..MAX_CONCURRENT_FILES {
        spawn_next(&mut set, &mut queue);
    }

    let mut failure = None;
    while let Some(joined) = set.join_next().await {
        let outcome = match joined {
            Ok(result) => result,
            Err(err) if err.is_panic() => Err(Error::Internal(panicked("read"))),
            Err(_) => Err(Error::Internal(cancelled("read"))),
        };
        match outcome {
            Ok((index, text)) => {
                if let Some(slot) = slots.get_mut(index) {
                    *slot = Some(text);
                }
                spawn_next(&mut set, &mut queue);
            }
            Err(err) => {
                budget.stop();
                failure = Some(err);
                break;
            }
        }
    }
    if let Some(err) = failure {
        set.shutdown().await;
        return Err(err);
    }

    slots
        .into_iter()
        .map(|slot| slot.ok_or(Error::Internal("missing concurrent file result")))
        .collect()
}

/// Write `contents` atomically to `path` on Tokio's blocking pool.
///
/// Same behaviour as [`crate::atomic_write`].
pub async fn atomic_write_async(path: &Path, contents: &str) -> Result<(), Error> {
    atomic_write_with_async(path, contents, Existing::Replace).await
}

/// Write `contents` atomically to `path` on Tokio's blocking pool, choosing
/// what happens to an existing target.
///
/// Same behaviour as [`crate::atomic_write_with`].
pub async fn atomic_write_with_async(
    path: &Path,
    contents: &str,
    existing: Existing,
) -> Result<(), Error> {
    let path = path.to_path_buf();
    let contents = contents.to_owned();
    blocking("write", move || {
        atomic_write_with(&path, &contents, existing)
    })
    .await
}

/// Read and validate a model file asynchronously, parsing on Tokio's blocking
/// pool so large models do not stall async I/O tasks. Like [`crate::load`], the
/// result has secure settings whatever the file's `security` node says.
pub async fn load_async(path: impl AsRef<Path>) -> Result<Loaded, Error> {
    let text = read_model_file_async(path.as_ref()).await?;
    blocking("parse", move || model_kdl::load(&text)).await
}

/// Like [`load_async`], but honouring the file's `security` node (see
/// [`crate::load_trusted`]). Only for files the caller trusts.
pub async fn load_trusted_async(path: impl AsRef<Path>) -> Result<Loaded, Error> {
    let text = read_model_file_async(path.as_ref()).await?;
    blocking("parse", move || model_kdl::load_trusted(&text)).await
}

/// Format and write a BPE model to `path` as KDL asynchronously.
///
/// Formatting runs on Tokio's blocking pool on a copy of the model, so a large
/// vocabulary does not stall async tasks.
pub async fn save_bpe_async(path: impl AsRef<Path>, model: &Bpe) -> Result<(), Error> {
    save_bpe_with_async(path, model, Existing::Replace).await
}

/// Like [`save_bpe_async`], choosing what happens to an existing target (see
/// [`crate::atomic_write_with`]).
pub async fn save_bpe_with_async(
    path: impl AsRef<Path>,
    model: &Bpe,
    existing: Existing,
) -> Result<(), Error> {
    let model = model.clone();
    let kdl = blocking("serialize", move || Ok(bpe_to_kdl(&model))).await?;
    atomic_write_with_async(path.as_ref(), &kdl, existing).await
}

/// Format and write a character-level model to `path` as KDL asynchronously.
///
/// Formatting runs on Tokio's blocking pool on a copy of the model.
pub async fn save_char_async(path: impl AsRef<Path>, model: &CharTokenizer) -> Result<(), Error> {
    save_char_with_async(path, model, Existing::Replace).await
}

/// Like [`save_char_async`], choosing what happens to an existing target (see
/// [`crate::atomic_write_with`]).
pub async fn save_char_with_async(
    path: impl AsRef<Path>,
    model: &CharTokenizer,
    existing: Existing,
) -> Result<(), Error> {
    let model = model.clone();
    let kdl = blocking("serialize", move || Ok(char_to_kdl(&model))).await?;
    atomic_write_with_async(path.as_ref(), &kdl, existing).await
}

/// Encode `text` on Tokio's blocking pool (using [`Bpe::encode_parallel`] for
/// large BPE inputs) without blocking async tasks.
pub async fn encode_bpe_async(
    model: Arc<Bpe>,
    text: String,
    threads: usize,
) -> Result<Vec<u32>, Error> {
    blocking("encode", move || model.encode_parallel(&text, threads)).await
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
    blocking("encode", move || {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        Ok(tokenizer.encode_batch(&refs, threads))
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use maplebpe_bpe::{Bpe, Tokenizer};

    use super::{
        atomic_write_async, encode_batch_async, encode_bpe_async, load_async,
        read_files_concurrently, read_limited_async, save_bpe_async, save_char_async,
    };
    use crate::Loaded;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("maplebpe-formats-async-{}", std::process::id()))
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

        let char_model = maplebpe_char::CharTokenizer::train(
            "hello world",
            &maplebpe_char::Config::new(40, &[]),
        )
        .unwrap();
        let char_path = dir.join("char.kdl");
        save_char_async(&char_path, &char_model).await.unwrap();
        let Loaded::Char(loaded_char) = load_async(&char_path).await.unwrap() else {
            panic!("expected char model");
        };
        assert_eq!(loaded_char, char_model);

        assert!(atomic_write_async(&dir, "x").await.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn concurrent_reads_preserve_order_and_enforce_both_limits() {
        let dir = scratch("concurrent");
        let mut paths = Vec::new();
        for i in 0..80 {
            let p = dir.join(format!("part-{i}.txt"));
            std::fs::write(&p, format!("chunk-{i:02}")).unwrap();
            paths.push(p);
        }
        let got = read_files_concurrently(&paths, 1024, u64::MAX)
            .await
            .unwrap();
        let expected: Vec<String> = (0..80).map(|i| format!("chunk-{i:02}")).collect();
        assert_eq!(got, expected);

        assert!(read_limited_async(&paths[0], 3).await.is_err());
        assert!(read_files_concurrently(&paths, 3, u64::MAX).await.is_err());
        assert!(read_files_concurrently(&paths, 1024, 100).await.is_err());
        paths.push(dir.join("missing.txt"));
        assert!(
            read_files_concurrently(&paths, 1024, u64::MAX)
                .await
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
