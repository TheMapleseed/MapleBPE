//! Hard limits that keep training, encoding, and file loading bounded.

/// Number of single-byte tokens.
pub const BYTE_VOCAB: usize = 256;

/// Largest vocabulary a model may have, including byte tokens, specials, and merges.
pub const MAX_VOCAB_SIZE: usize = 1_048_576;

/// Largest byte string a single token may hold.
pub const MAX_TOKEN_BYTES: usize = 65_536;

/// Largest number of special tokens a tokenizer may declare.
pub const MAX_SPECIAL_TOKENS: usize = 4_096;

/// Largest accepted model or interchange file, in bytes.
pub const MAX_MODEL_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// Largest total of all token byte strings stored in one tokenizer.
pub const MAX_VOCAB_STORAGE: usize = 256 * 1024 * 1024;

/// Most worker threads a single call may use.
pub const MAX_THREADS: usize = 64;
