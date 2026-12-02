//! Security settings stored with every tokenizer.

use std::borrow::Cow;

use crate::error::Error;
use crate::hidden::{self, HiddenPolicy};
use crate::spaces;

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
    /// Whether visible space lookalikes such as U+00A0 are replaced with
    /// U+0020 before tokenizing (see [`spaces`]). Off by default.
    pub fold_spaces: bool,
}

impl Security {
    /// Whether these settings are weaker than [`Security::default`]: hidden
    /// characters are allowed or stripped, or special tokens are parsed.
    ///
    /// Space folding only rewrites visible spaces and never lets a hidden
    /// character through, so it does not count as weaker.
    ///
    /// Callers that load models from untrusted sources can use this to refuse
    /// or warn about a model that relaxes the defaults.
    #[must_use]
    pub fn relaxes_defaults(&self) -> bool {
        self.hidden != HiddenPolicy::Reject || self.parse_specials
    }

    /// Apply the hidden-character policy to `text`, then fold space lookalikes
    /// if enabled. Error offsets refer to `text` as given.
    pub fn clean<'a>(&self, text: &'a str) -> Result<Cow<'a, str>, Error> {
        let checked = hidden::apply(text, self.hidden)?;
        Ok(if self.fold_spaces {
            spaces::fold_cow(checked)
        } else {
            checked
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Security;
    use crate::HiddenPolicy;

    #[test]
    fn clean_checks_hidden_characters_before_folding() {
        let folding = Security {
            fold_spaces: true,
            ..Security::default()
        };
        assert_eq!(folding.clean("a\u{A0}b").unwrap(), "a b");
        assert!(folding.clean("a\u{A0}\u{200B}b").is_err());
        assert_eq!(Security::default().clean("a\u{A0}b").unwrap(), "a\u{A0}b");

        let strip_and_fold = Security {
            hidden: HiddenPolicy::Strip,
            fold_spaces: true,
            ..Security::default()
        };
        assert_eq!(strip_and_fold.clean("a\u{200B}\u{3000}b").unwrap(), "a b");
        assert!(strip_and_fold.relaxes_defaults());
        assert!(!folding.relaxes_defaults());
    }
}
