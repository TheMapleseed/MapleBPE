//! Byte-level byte pair encoding, implemented from scratch.
//!
//! The base vocabulary is the 256 byte values. Text is first split by a
//! Unicode-aware pretokenizer, then the learned merges are applied inside each
//! piece. Decoding concatenates token bytes, so every UTF-8 string round-trips.
//!
//! Training follows SuperBPE (Liu et al., 2025). Subwords are learned first,
//! with merges kept inside words. The last 10% of the vocabulary is then
//! learned as superwords, which may span up to [`MAX_SUPERWORD_WORDS`] words.
//! The recommended [`Config::new`] uses this schedule.
//! [`Transition::Never`] gives plain BPE.
//!
//! Training, batch encoding, and [`Bpe::encode_parallel`] use Rayon's
//! work-stealing thread pool, and results do not depend on the thread count.
//!
//! ```
//! use maplebpe_bpe::{Bpe, Tokenizer};
//!
//! let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
//! let ids = model.encode("ab").unwrap();
//! assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cl100k;
mod classes;
mod merge;
mod model;
mod pretokenize;
mod scan;
mod scanners;
mod train;

pub use maplebpe_core::Tokenizer;
pub use model::{Bpe, Merge, Parts};
pub use pretokenize::{Pretokenizer, pretokenize};
pub use train::{Config, MAX_SUPERWORD_WORDS, StopReason, Training, Transition};
