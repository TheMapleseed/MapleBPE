//! MapleBPE: a tokenizer written from scratch in safe Rust.
//!
//! This is the one crate most programs need. It re-exports the pieces that
//! live in the smaller `maplebpe-*` crates:
//!
//! * [`maplebpe::bpe`](crate::bpe): byte-level BPE, including SuperBPE training.
//! * [`maplebpe::char`](crate::char): a character-level tokenizer.
//! * [`maplebpe::core`](crate::core): the [`Tokenizer`] trait, [`Error`], and the
//!   security policy.
//! * `formats` (on by default): KDL model files, Hugging Face
//!   `tokenizer.json`, and tiktoken vocabularies.
//!
//! Invisible and formatting characters are rejected by default, in training
//! data and in every input that is encoded. See [`HiddenPolicy`] and
//! [`Security`] to change that for input you trust.
//!
//! ```
//! use maplebpe::{Bpe, Tokenizer};
//!
//! let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
//! let ids = model.encode("ab").unwrap();
//! assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");
//! ```
//!
//! Hidden characters are refused rather than tokenized:
//!
//! ```
//! use maplebpe::{Bpe, Error, Tokenizer};
//!
//! let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
//! // A zero-width space between the letters.
//! let refused = model.encode("a\u{200B}b");
//! assert!(matches!(refused, Err(Error::HiddenCharacter { .. })));
//! ```
//!
//! # Features
//!
//! * `formats` (default): enables the `formats` module. Turn it off with
//!   `default-features = false` for a smaller dependency tree when you only
//!   train and encode in memory.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use maplebpe_bpe as bpe;
pub use maplebpe_char as char;
pub use maplebpe_core as core;
#[cfg(feature = "formats")]
pub use maplebpe_formats as formats;

pub use maplebpe_bpe::{Bpe, Pretokenizer};
pub use maplebpe_char::CharTokenizer;
pub use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer};
