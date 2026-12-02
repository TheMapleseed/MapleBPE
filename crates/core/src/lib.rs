//! Shared foundations for the tokenizer libraries.
//!
//! * [`Tokenizer`] is the trait every tokenizer in this workspace implements.
//! * [`HiddenPolicy`] decides what happens to invisible and formatting
//!   characters in input text. The default rejects them.
//! * [`SpecialToken`] and [`split_specials`] handle special tokens such as
//!   `<|endoftext|>`.
//! * [`parallel`] provides deterministic multithreaded map and sharding helpers.
//! * [`unicode`] provides Unicode property tables shared by the scanners and
//!   the hidden-character policy.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod hidden;
pub mod limits;
pub mod parallel;
pub mod security;
pub mod spaces;
pub mod special;
pub mod unicode;

pub use error::Error;
pub use hidden::HiddenPolicy;
pub use security::Security;
pub use special::{
    CleanSegment, Segment, SpecialToken, clean_segments, split_specials, validate_contents,
};

/// A tokenizer: text to token ids and back.
///
/// Implementations must be `Send + Sync` so batches can be encoded across
/// threads.
pub trait Tokenizer: Send + Sync {
    /// Encode `text` to token ids, applying this tokenizer's security policy.
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error>;

    /// Concatenate the bytes of `ids`.
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error>;

    /// Number of defined tokens.
    fn vocab_size(&self) -> usize;

    /// Bytes for token `id`, if it is defined.
    fn token_bytes(&self, id: u32) -> Option<&[u8]>;

    /// Decode and require valid UTF-8.
    fn decode_to_string(&self, ids: &[u32]) -> Result<String, Error> {
        let bytes = self.decode(ids)?;
        String::from_utf8(bytes).map_err(|err| Error::InvalidUtf8 {
            valid_up_to: err.utf8_error().valid_up_to(),
        })
    }

    /// Encode many texts across `threads` workers. `0` picks a count from the
    /// machine. Results come back in input order.
    fn encode_batch(&self, texts: &[&str], threads: usize) -> Vec<Result<Vec<u32>, Error>> {
        parallel::map(texts, threads, |text| self.encode(text))
    }
}
