//! Hard limits that keep training and model loading bounded.

/// Number of single-byte tokens. Token ids `0..=255` are those bytes.
pub const BYTE_VOCAB: usize = 256;

/// Largest vocabulary a model is allowed to have, including byte tokens,
/// special tokens, and merges.
pub const MAX_VOCAB_SIZE: usize = 1_048_576;

/// Largest byte string a single token may hold.
///
/// Training stops instead of creating a longer token. A model file that
/// would produce a longer token is rejected.
pub const MAX_TOKEN_BYTES: usize = 65_536;

/// Largest number of special tokens a model may declare.
pub const MAX_SPECIAL_TOKENS: usize = 4_096;

/// Largest accepted model file, in bytes.
pub const MAX_MODEL_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Largest total of all token byte-strings stored in one model.
pub const MAX_VOCAB_STORAGE: usize = 64 * 1024 * 1024;

/// Most whitespace-separated words one superword token may span.
///
/// SuperBPE caps this at four. Longer multi-word strings are more likely to
/// memorize rare text, so they are never learned.
pub const MAX_SUPERWORD_WORDS: usize = 4;
