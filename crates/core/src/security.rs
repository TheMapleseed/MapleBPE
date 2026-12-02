//! Security settings stored with every tokenizer.

use crate::hidden::HiddenPolicy;

/// How a tokenizer treats untrusted input.
///
/// The defaults are the safe ones: reject hidden characters, and treat text
/// that looks like a special token (such as `<|endoftext|>`) as ordinary text.
/// Special tokens in input could otherwise inject control tokens into a
/// prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Security {
    /// What to do with invisible and formatting characters.
    pub hidden: HiddenPolicy,
    /// Whether [`Tokenizer::encode`](crate::Tokenizer::encode) turns special-token
    /// strings in the input into their token ids. When `false`, they are
    /// tokenized as plain text.
    pub parse_specials: bool,
}
