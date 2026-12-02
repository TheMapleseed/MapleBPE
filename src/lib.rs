//! Byte-level byte pair encoding, implemented from scratch.
//!
//! The base vocabulary is the 256 byte values. Text is first split by a
//! Unicode-aware pretokenizer, then the learned merges are applied inside each
//! piece. Decoding concatenates token bytes, so every UTF-8 string round-trips.
//!
//! Training follows SuperBPE (Liu et al., 2025). Subwords are learned first,
//! with merges kept inside words. The last 10% of the vocabulary is then
//! learned as superwords, which may span up to four words. The recommended
//! [`Config::new`] uses this schedule. [`Transition::Never`] gives plain BPE.
//!
//! Models are written as KDL. Byte tokens are not stored; a merge's bytes are
//! the concatenation of the two tokens it joins, and that is checked on load.
//!
//! ```
//! use bpe::Bpe;
//!
//! let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
//! let ids = model.encode("ab").unwrap();
//! assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod error;
mod limits;
mod model;
mod persist;
mod pretokenize;
mod train;

pub use error::Error;
pub use limits::{
    BYTE_VOCAB, MAX_MODEL_FILE_BYTES, MAX_SPECIAL_TOKENS, MAX_SUPERWORD_WORDS, MAX_TOKEN_BYTES,
    MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
pub use model::Bpe;
pub use pretokenize::{Pretokenizer, pretokenize};
pub use train::{Config, StopReason, Training, Transition};
