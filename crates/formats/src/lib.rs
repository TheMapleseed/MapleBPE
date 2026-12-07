//! Reading and writing tokenizers.
//!
//! * KDL model files, this workspace's own format: [`bpe_to_kdl`],
//!   [`char_to_kdl`], and [`load`]. KDL is preferred over JSON and YAML.
//! * Hugging Face `tokenizer.json` for byte-level BPE: [`hf`].
//! * tiktoken vocabulary files: [`tiktoken`].
//!
//! Every reader validates what it reads and refuses anything it cannot
//! reproduce exactly. Every file read is size-limited, and every write goes
//! through a temporary file and a rename.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::path::Path;

use maplebpe_bpe::Bpe;
use maplebpe_char::CharTokenizer;
use maplebpe_core::Error;

mod base64;
mod bytelevel;
mod file;
mod kdl;
mod model_kdl;
mod tokens;

pub mod async_io;
pub mod hf;
pub mod tiktoken;

pub use async_io::{
    MAX_CONCURRENT_FILES, atomic_write_async, encode_batch_async, encode_bpe_async, load_async,
    read_files_concurrently, read_limited_async, read_model_file_async, read_stdin_limited_async,
    save_bpe_async, save_char_async,
};
pub use file::{atomic_write, read_limited, read_model_file};
pub use model_kdl::{
    BPE_VERSION, CHAR_VERSION, bpe_from_kdl, bpe_to_kdl, char_from_kdl, char_to_kdl,
};

/// A tokenizer loaded from a model file of either kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loaded {
    /// A byte-level BPE model.
    Bpe(Box<Bpe>),
    /// A character-level model.
    Char(CharTokenizer),
}

/// Read a model file of either kind.
pub fn load(path: impl AsRef<Path>) -> Result<Loaded, Error> {
    let text = read_model_file(path.as_ref())?;
    model_kdl::load(&text)
}

/// Read a model of either kind from KDL text already in memory.
///
/// The text is validated exactly as [`load`] validates a file; only the size
/// limit on reading differs, because the caller already holds the text.
pub fn load_str(text: &str) -> Result<Loaded, Error> {
    model_kdl::load(text)
}

/// Write a BPE model to `path` as KDL.
pub fn save_bpe(path: impl AsRef<Path>, model: &Bpe) -> Result<(), Error> {
    atomic_write(path.as_ref(), &bpe_to_kdl(model))
}

/// Write a character-level model to `path` as KDL.
pub fn save_char(path: impl AsRef<Path>, model: &CharTokenizer) -> Result<(), Error> {
    atomic_write(path.as_ref(), &char_to_kdl(model))
}

#[cfg(test)]
mod tests {
    use super::{Loaded, load, save_bpe, save_char};
    use maplebpe_bpe::{Bpe, Tokenizer};
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("maplebpe-formats-lib-{}", std::process::id()))
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn save_then_load_round_trips_through_disk() {
        let dir = scratch("save-load");
        let path = dir.join("model.kdl");
        let model = Bpe::train("red red red blue", 300, &["<e>"]).unwrap();
        save_bpe(&path, &model).unwrap();
        let Loaded::Bpe(loaded) = load(&path).unwrap() else {
            panic!("expected a BPE model");
        };
        assert_eq!(*loaded, model);
        assert_eq!(loaded.encode("red").unwrap(), model.encode("red").unwrap());

        let char_path = dir.join("char.kdl");
        let char_model = maplebpe_char::CharTokenizer::train(
            "hello world",
            &maplebpe_char::Config::new(40, &[]),
        )
        .unwrap();
        save_char(&char_path, &char_model).unwrap();
        let Loaded::Char(loaded_char) = load(&char_path).unwrap() else {
            panic!("expected a char model");
        };
        assert_eq!(loaded_char, char_model);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_str_reads_both_kinds_and_refuses_garbage() {
        let bpe = Bpe::train("red red red blue", 300, &["<e>"]).unwrap();
        let Loaded::Bpe(loaded) = super::load_str(&super::bpe_to_kdl(&bpe)).unwrap() else {
            panic!("expected a BPE model");
        };
        assert_eq!(*loaded, bpe);

        let chars = maplebpe_char::CharTokenizer::train(
            "hello world",
            &maplebpe_char::Config::new(40, &[]),
        )
        .unwrap();
        let Loaded::Char(loaded_chars) = super::load_str(&super::char_to_kdl(&chars)).unwrap()
        else {
            panic!("expected a char model");
        };
        assert_eq!(loaded_chars, chars);

        assert!(super::load_str("").is_err());
        assert!(super::load_str("not a model at all").is_err());
    }

    #[test]
    fn oversized_files_are_refused_before_loading() {
        let dir = scratch("oversized");
        let path = dir.join("big.kdl");
        std::fs::write(&path, vec![b' '; 4096]).unwrap();
        let limited = super::read_limited(&path, 1024);
        assert!(limited.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
