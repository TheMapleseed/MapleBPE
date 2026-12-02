//! Byte-level byte pair encoding, implemented from scratch.
//!
//! The base vocabulary is the 256 byte values. Training counts adjacent pairs
//! in a pretokenized corpus and repeatedly merges the most frequent one.
//! Encoding applies those merges, earliest first. Decoding concatenates the
//! bytes of each token, so every UTF-8 string round-trips, including bytes
//! that are not a whole character on their own.
//!
//! Models are written as KDL. Byte tokens are not stored; a merge's bytes are
//! the concatenation of the two tokens it joins, and that is checked on load.
//!
//! ```
//! use bpe::Bpe;
//!
//! let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
//! let ids = model.encode("ab");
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
    BYTE_VOCAB, MAX_MODEL_FILE_BYTES, MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE,
    MAX_VOCAB_STORAGE,
};
pub use model::Bpe;
pub use pretokenize::pretokenize;
pub use train::{StopReason, Training};
