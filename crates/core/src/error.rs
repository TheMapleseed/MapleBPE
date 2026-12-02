//! The error type shared by every crate in the workspace.

use std::path::PathBuf;

/// A recoverable failure.
#[derive(Debug)]
pub enum Error {
    /// `vocab_size` did not leave room for the byte vocabulary and special tokens.
    VocabTooSmall {
        /// Smallest legal vocabulary for this set of special tokens.
        minimum: usize,
        /// The size that was requested.
        requested: usize,
    },
    /// `vocab_size` was above [`crate::limits::MAX_VOCAB_SIZE`].
    VocabTooLarge {
        /// The crate's vocabulary cap.
        maximum: usize,
        /// The size that was requested.
        requested: usize,
    },
    /// The superword transition point was outside the usable vocabulary range.
    SuperwordTransition {
        /// Smallest legal transition.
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
    /// A special token was longer than [`crate::limits::MAX_TOKEN_BYTES`].
    SpecialTokenTooLong {
        /// Length of the rejected token, in bytes.
        len: usize,
        /// The crate's per-token cap.
        maximum: usize,
    },
    /// More special tokens were listed than [`crate::limits::MAX_SPECIAL_TOKENS`].
    TooManySpecialTokens {
        /// How many were listed.
        count: usize,
        /// The crate's cap.
        maximum: usize,
    },
    /// Input contained an invisible, formatting, or private-use character and
    /// the policy rejects it.
    HiddenCharacter {
        /// Unicode scalar value of the character.
        codepoint: u32,
        /// Byte offset of the character in the input.
        byte_offset: usize,
    },
    /// Input stacked more than [`crate::hidden::MAX_COMBINING_MARKS`]
    /// combining marks in a row and the policy rejects it.
    CombiningMarkRun {
        /// Byte offset of the first mark past the limit.
        byte_offset: usize,
        /// The per-run cap.
        maximum: usize,
    },
    /// A frequency or a byte length overflowed.
    CountOverflow,
    /// `ids` contained a token id this tokenizer does not define.
    UnknownToken(u32),
    /// Decoded bytes were not valid UTF-8.
    InvalidUtf8 {
        /// Byte index of the first invalid sequence.
        valid_up_to: usize,
    },
    /// A pretokenizer regex failed while splitting input, for example by
    /// exceeding its backtracking limit.
    Pretokenize(String),
    /// A model or interchange file is malformed or internally inconsistent.
    Model(String),
    /// A valid input that this library does not support.
    Unsupported(String),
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
                write!(f, "duplicate special token {}", preview(token))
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
            Error::HiddenCharacter {
                codepoint,
                byte_offset,
            } => {
                let kind = char::from_u32(*codepoint)
                    .and_then(crate::hidden::describe)
                    .unwrap_or("hidden or invisible character");
                write!(
                    f,
                    "{kind} U+{codepoint:04X} at byte {byte_offset} is not allowed by the hidden-character policy"
                )
            }
            Error::CombiningMarkRun {
                byte_offset,
                maximum,
            } => write!(
                f,
                "more than {maximum} combining marks in a row at byte {byte_offset} are not allowed by the hidden-character policy"
            ),
            Error::CountOverflow => write!(f, "a count or byte length overflowed"),
            Error::UnknownToken(id) => write!(f, "unknown token id {id}"),
            Error::InvalidUtf8 { valid_up_to } => {
                write!(f, "decoded bytes are not valid UTF-8 at byte {valid_up_to}")
            }
            Error::Pretokenize(message) => write!(f, "pretokenizer failed: {message}"),
            Error::Model(message) => write!(f, "{message}"),
            Error::Unsupported(message) => write!(f, "unsupported: {message}"),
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

/// Quote untrusted `text` for an error message, escaped and cut to at most
/// [`MAX_ERROR_PREVIEW_BYTES`](crate::limits::MAX_ERROR_PREVIEW_BYTES) bytes.
///
/// Long input is shortened at a character boundary and the total length is
/// appended, so a huge malformed file cannot balloon an error message.
#[must_use]
pub fn preview(text: &str) -> String {
    let limit = crate::limits::MAX_ERROR_PREVIEW_BYTES;
    if text.len() <= limit {
        return format!("{text:?}");
    }
    let mut cut = limit;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{:?}... ({} bytes)", &text[..cut], text.len())
}

/// Wrap an I/O error with the path it came from.
pub fn io_at(path: &std::path::Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}
