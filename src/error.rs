//! Failures returned by training, encoding, decoding, and model IO.

use std::path::PathBuf;

/// A recoverable failure from this crate.
#[derive(Debug)]
pub enum Error {
    /// `vocab_size` did not leave room for the byte vocabulary and special tokens.
    VocabTooSmall {
        /// Smallest legal vocabulary for this set of special tokens.
        minimum: usize,
        /// The size that was requested.
        requested: usize,
    },
    /// `vocab_size` was above [`crate::MAX_VOCAB_SIZE`].
    VocabTooLarge {
        /// The crate's vocabulary cap.
        maximum: usize,
        /// The size that was requested.
        requested: usize,
    },
    /// The superword transition point was outside the usable vocabulary range.
    SuperwordTransition {
        /// Smallest legal transition: the byte and special tokens.
        minimum: usize,
        /// Largest legal transition: the full vocabulary size.
        maximum: usize,
        /// The transition that was requested.
        requested: usize,
    },
    /// A special token was `""`.
    EmptySpecialToken,
    /// The same special token was listed twice.
    DuplicateSpecialToken(String),
    /// A special token was longer than [`crate::MAX_TOKEN_BYTES`].
    SpecialTokenTooLong {
        /// Length of the rejected token, in bytes.
        len: usize,
        /// The crate's per-token cap.
        maximum: usize,
    },
    /// More special tokens were listed than [`crate::MAX_SPECIAL_TOKENS`].
    TooManySpecialTokens {
        /// How many were listed.
        count: usize,
        /// The crate's cap.
        maximum: usize,
    },
    /// A frequency or a byte length overflowed `u64` / `usize`.
    CountOverflow,
    /// `ids` contained a token id this model does not define.
    UnknownToken(u32),
    /// Decoded bytes were not valid UTF-8.
    InvalidUtf8 {
        /// Byte index of the first invalid sequence, matching `std`'s UTF-8 error.
        valid_up_to: usize,
    },
    /// A pretokenizer regex failed while splitting input, for example by
    /// exceeding its backtracking limit.
    Pretokenize(String),
    /// A model file was empty, malformed, or inconsistent.
    Model(String),
    /// A bug in this crate, not a bad input.
    Internal(&'static str),
    /// A filesystem operation failed.
    Io {
        /// Path the operation was aimed at.
        path: PathBuf,
        /// The underlying OS error.
        source: std::io::Error,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::VocabTooSmall { minimum, requested } => write!(
                f,
                "vocabulary size {requested} is below the minimum {minimum} (256 byte tokens plus special tokens)"
            ),
            Error::VocabTooLarge { maximum, requested } => {
                write!(
                    f,
                    "vocabulary size {requested} is above the maximum {maximum}"
                )
            }
            Error::SuperwordTransition {
                minimum,
                maximum,
                requested,
            } => write!(
                f,
                "superword transition {requested} must be between {minimum} and {maximum}"
            ),
            Error::EmptySpecialToken => write!(f, "special tokens must not be empty"),
            Error::DuplicateSpecialToken(token) => {
                write!(f, "duplicate special token {token:?}")
            }
            Error::SpecialTokenTooLong { len, maximum } => {
                write!(f, "special token is {len} bytes; the maximum is {maximum}")
            }
            Error::TooManySpecialTokens { count, maximum } => {
                write!(
                    f,
                    "{count} special tokens were given; the maximum is {maximum}"
                )
            }
            Error::CountOverflow => write!(f, "a count or byte length overflowed"),
            Error::UnknownToken(id) => write!(f, "unknown token id {id}"),
            Error::InvalidUtf8 { valid_up_to } => {
                write!(f, "decoded bytes are not valid UTF-8 at byte {valid_up_to}")
            }
            Error::Pretokenize(message) => write!(f, "pretokenizer failed: {message}"),
            Error::Model(message) => write!(f, "{message}"),
            Error::Internal(message) => write!(f, "internal error: {message}"),
            Error::Io { path, source } => {
                write!(f, "could not access {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub(crate) fn io_at(path: &std::path::Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
