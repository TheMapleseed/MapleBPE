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

    /// Concatenate the bytes of `ids`, producing at most
    /// [`limits::MAX_DECODE_BYTES`] bytes. Use
    /// [`decode_limited`](Self::decode_limited) for a different cap.
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error>;

    /// Concatenate the bytes of `ids`, refusing to produce more than
    /// `max_bytes`.
    ///
    /// The output size is worked out and checked before anything is
    /// allocated, and the allocation is fallible, so ids that name a huge
    /// output (a token is up to [`limits::MAX_TOKEN_BYTES`] bytes, an id is
    /// four) give [`Error::OutputTooLarge`] instead of exhausting memory.
    fn decode_limited(&self, ids: &[u32], max_bytes: usize) -> Result<Vec<u8>, Error> {
        let too_large = || Error::OutputTooLarge { maximum: max_bytes };
        let mut size = 0usize;
        for &id in ids {
            let token = self.token_bytes(id).ok_or(Error::UnknownToken(id))?;
            size = size.checked_add(token.len()).ok_or(Error::CountOverflow)?;
            if size > max_bytes {
                return Err(too_large());
            }
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| too_large())?;
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownToken(id))?);
        }
        Ok(out)
    }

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

    /// Decode, require valid UTF-8, and apply `policy` to the result.
    ///
    /// Encoding checks input, but ids can come from anywhere, such as a
    /// language model's output, and the 256 byte tokens can spell any byte
    /// sequence. So decoded text can hold hidden characters (tag-character
    /// "ASCII smuggling", bidirectional overrides, zero-width payloads) or
    /// stacked combining marks that no encoded input contained. Use this for
    /// decoded text that a person or another system will read.
    ///
    /// [`HiddenPolicy::Reject`] fails with [`Error::HiddenCharacter`] or
    /// [`Error::CombiningMarkRun`], whose byte offset refers to the decoded
    /// text. [`HiddenPolicy::Strip`] removes what it would reject.
    /// [`HiddenPolicy::Allow`] is [`decode_to_string`](Self::decode_to_string).
    fn decode_checked(&self, ids: &[u32], policy: HiddenPolicy) -> Result<String, Error> {
        let text = self.decode_to_string(ids)?;
        match hidden::apply(&text, policy)? {
            std::borrow::Cow::Borrowed(_) => Ok(text),
            std::borrow::Cow::Owned(cleaned) => Ok(cleaned),
        }
    }

    /// Encode many texts across `threads` workers. `0` picks a count from the
    /// machine. Results come back in input order.
    fn encode_batch(&self, texts: &[&str], threads: usize) -> Vec<Result<Vec<u32>, Error>> {
        parallel::map(texts, threads, |text| self.encode(text))
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, HiddenPolicy, Tokenizer, limits};

    /// Two tokens: id 0 is one byte, id 1 is the longest token allowed.
    struct Stub {
        long: Vec<u8>,
    }

    impl Stub {
        fn new() -> Self {
            Self {
                long: vec![b'x'; limits::MAX_TOKEN_BYTES],
            }
        }
    }

    impl Tokenizer for Stub {
        fn encode(&self, _text: &str) -> Result<Vec<u32>, Error> {
            Ok(Vec::new())
        }
        fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
            self.decode_limited(ids, limits::MAX_DECODE_BYTES)
        }
        fn vocab_size(&self) -> usize {
            2
        }
        fn token_bytes(&self, id: u32) -> Option<&[u8]> {
            match id {
                0 => Some(b"a"),
                1 => Some(&self.long),
                _ => None,
            }
        }
    }

    #[test]
    fn decode_limited_stops_at_the_cap_before_allocating() {
        let stub = Stub::new();
        // 16 long tokens name 1 MiB of output from 64 bytes of ids.
        let ids = vec![1u32; 16];
        let exact = 16 * limits::MAX_TOKEN_BYTES;
        assert_eq!(stub.decode_limited(&ids, exact).unwrap().len(), exact);
        assert!(matches!(
            stub.decode_limited(&ids, exact - 1),
            Err(Error::OutputTooLarge { maximum }) if maximum == exact - 1
        ));
        assert!(stub.decode_limited(&[], 0).unwrap().is_empty());
    }

    #[test]
    fn a_small_list_of_ids_cannot_demand_an_enormous_decode() {
        let stub = Stub::new();
        // 4 MB of ids would name 64 GiB; the default cap refuses it, and the
        // size check runs without ever reserving that much.
        let ids = vec![1u32; 1_000_000];
        assert!(matches!(
            stub.decode(&ids),
            Err(Error::OutputTooLarge { maximum }) if maximum == limits::MAX_DECODE_BYTES
        ));
        // An unknown id is still reported as such.
        assert!(matches!(stub.decode(&[0, 7]), Err(Error::UnknownToken(7))));
        assert_eq!(stub.decode(&[0, 0, 0]).unwrap(), b"aaa");
    }

    /// One token per byte value, so any byte sequence can be decoded.
    struct Bytes {
        table: Vec<[u8; 1]>,
    }

    impl Bytes {
        fn new() -> Self {
            Self {
                table: (0..=255u8).map(|byte| [byte]).collect(),
            }
        }

        fn ids(text: &str) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
    }

    impl Tokenizer for Bytes {
        fn encode(&self, _text: &str) -> Result<Vec<u32>, Error> {
            Ok(Vec::new())
        }
        fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
            self.decode_limited(ids, limits::MAX_DECODE_BYTES)
        }
        fn vocab_size(&self) -> usize {
            256
        }
        fn token_bytes(&self, id: u32) -> Option<&[u8]> {
            self.table.get(id as usize).map(<[u8; 1]>::as_slice)
        }
    }

    #[test]
    fn decode_checked_applies_the_policy_to_the_decoded_text() {
        let bytes = Bytes::new();
        // Tag characters spelling "hi" after visible text: ASCII smuggling.
        let smuggled = Bytes::ids("ok\u{E0068}\u{E0069}");
        assert!(matches!(
            bytes.decode_checked(&smuggled, HiddenPolicy::Reject),
            Err(Error::HiddenCharacter {
                codepoint: 0xE0068,
                byte_offset: 2
            })
        ));
        assert_eq!(
            bytes
                .decode_checked(&smuggled, HiddenPolicy::Strip)
                .unwrap(),
            "ok"
        );
        assert_eq!(
            bytes
                .decode_checked(&smuggled, HiddenPolicy::Allow)
                .unwrap(),
            "ok\u{E0068}\u{E0069}"
        );
        let stacked = Bytes::ids(&format!("e{}", "\u{301}".repeat(40)));
        assert!(matches!(
            bytes.decode_checked(&stacked, HiddenPolicy::Reject),
            Err(Error::CombiningMarkRun { .. })
        ));
        assert_eq!(
            bytes
                .decode_checked(&Bytes::ids("plain é"), HiddenPolicy::Reject)
                .unwrap(),
            "plain é"
        );
        assert!(matches!(
            bytes.decode_checked(&[0xFF], HiddenPolicy::Allow),
            Err(Error::InvalidUtf8 { valid_up_to: 0 })
        ));
    }
}
