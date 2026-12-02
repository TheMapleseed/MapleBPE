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

/// Default cap on one text input (a file to encode or decode, or stdin).
///
/// Callers that trust their input may pass a larger limit explicitly.
pub const DEFAULT_MAX_INPUT_BYTES: u64 = 1024 * 1024 * 1024;

/// Default cap on a whole training corpus, summed over every file.
///
/// Callers that trust their input may pass a larger limit explicitly.
pub const DEFAULT_MAX_CORPUS_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Most worker threads an explicit thread count may request.
///
/// A thread count of `0` always means "every core the machine reports" and is
/// not limited by this value.
pub const MAX_THREADS: usize = 1024;

/// Most bytes of untrusted text quoted inside an error message.
pub const MAX_ERROR_PREVIEW_BYTES: usize = 96;
