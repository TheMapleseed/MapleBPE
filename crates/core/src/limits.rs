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

/// Default cap on the bytes one `decode` call may produce.
///
/// A token holds up to [`MAX_TOKEN_BYTES`] bytes while an id is four, so a
/// short list of ids can name an enormous output. `decode` refuses to allocate
/// more than this; callers that need more pass their own cap to
/// [`Tokenizer::decode_limited`](crate::Tokenizer::decode_limited). It matches
/// [`DEFAULT_MAX_INPUT_BYTES`], the most text that is encoded by default.
pub const MAX_DECODE_BYTES: usize = 1024 * 1024 * 1024;

/// Longest unbroken run of text, one pretokenizer match, that `encode` will
/// merge.
///
/// Merging a piece costs memory in proportion to its length (about 36 bytes
/// per input byte in the worst case, per worker thread), and a piece cannot be
/// split without changing the result. Ordinary text has pieces of a few bytes;
/// only a single run of letters, or with the superword pretokenizer a single
/// line with no digits, punctuation or newline, can reach this size. Longer
/// runs are refused with [`Error::PieceTooLong`](crate::Error::PieceTooLong)
/// instead of exhausting memory.
pub const MAX_PIECE_BYTES: usize = 16 * 1024 * 1024;

/// Most worker threads an explicit thread count may request.
///
/// A thread count of `0` always means "every core the machine reports" and is
/// not limited by this value.
pub const MAX_THREADS: usize = 1024;

/// Most bytes of untrusted text quoted inside an error message.
pub const MAX_ERROR_PREVIEW_BYTES: usize = 96;
