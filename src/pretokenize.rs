//! Pretokenizers: the split applied before any merge.
//!
//! Two splits are provided. Both are Unicode-aware: letters are `\p{L}`,
//! numbers are `\p{N}`, and combining marks are `\p{M}`, so a mark stays
//! attached to the letter it modifies.
//!
//! * [`Pretokenizer::Subword`] is an o200k-style split. English contractions
//!   match case-insensitively, and every digit is its own piece. No merge can
//!   cross a word, number, punctuation run, or whitespace boundary.
//! * [`Pretokenizer::Superword`] is the SuperBPE stage-2 split. It cuts out
//!   only digits, punctuation runs, and newline runs. Letters and the spaces
//!   between them stay in one piece, so merges may join words.
//!
//! Matches and the gaps between them cover the input exactly, so the pieces
//! always concatenate back to the original text.

use std::sync::OnceLock;

use fancy_regex::Regex;

use crate::error::Error;

const SUBWORD_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

const SUPERWORD_PATTERN: &str = concat!(
    r"\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}']+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"| +(?!\S)",
);

static SUBWORD_RE: OnceLock<Result<Regex, String>> = OnceLock::new();
static SUPERWORD_RE: OnceLock<Result<Regex, String>> = OnceLock::new();

/// A named pretokenization rule. The name is what a model file records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pretokenizer {
    /// Whole words, numbers digit by digit, and punctuation. Used for plain
    /// BPE and for the first SuperBPE stage.
    Subword,
    /// Words may join across spaces. Used for the SuperBPE second stage and
    /// for encoding models trained with it.
    Superword,
}

impl Pretokenizer {
    /// Name written to model files.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Pretokenizer::Subword => "subword",
            Pretokenizer::Superword => "superword",
        }
    }

    /// Look up a pretokenizer by the name stored in a model file.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "subword" => Some(Pretokenizer::Subword),
            "superword" => Some(Pretokenizer::Superword),
            _ => None,
        }
    }

    /// Split `text` into pieces. The pieces concatenate back to `text`.
    pub fn split(self, text: &str) -> Result<Vec<&str>, Error> {
        let regex = self.regex()?;
        let mut pieces = Vec::new();
        let mut last = 0;
        for found in regex.find_iter(text) {
            let found = found.map_err(|err| Error::Pretokenize(err.to_string()))?;
            if found.start() > last {
                pieces.push(&text[last..found.start()]);
            }
            if found.end() > found.start() {
                pieces.push(&text[found.start()..found.end()]);
            }
            last = found.end();
        }
        if last < text.len() {
            pieces.push(&text[last..]);
        }
        Ok(pieces)
    }

    fn regex(self) -> Result<&'static Regex, Error> {
        let (slot, pattern) = match self {
            Pretokenizer::Subword => (&SUBWORD_RE, SUBWORD_PATTERN),
            Pretokenizer::Superword => (&SUPERWORD_RE, SUPERWORD_PATTERN),
        };
        slot.get_or_init(|| Regex::new(pattern).map_err(|err| err.to_string()))
            .as_ref()
            .map_err(|message| Error::Pretokenize(message.clone()))
    }
}

/// Split `text` with the subword pretokenizer.
pub fn pretokenize(text: &str) -> Result<Vec<&str>, Error> {
    Pretokenizer::Subword.split(text)
}

#[cfg(test)]
mod tests {
    use super::Pretokenizer::{Subword, Superword};
    use super::{Pretokenizer, pretokenize};

    fn expect(kind: Pretokenizer, text: &str, pieces: &[&str]) {
        let got = kind.split(text).unwrap();
        assert_eq!(got, pieces, "{kind:?} split of {text:?}");
        assert_eq!(got.concat(), text, "pieces must cover {text:?}");
    }

    #[test]
    fn subword_split_keeps_words_whole_and_digits_apart() {
        expect(Subword, "", &[]);
        expect(Subword, "hello", &["hello"]);
        expect(Subword, "hello world", &["hello", " world"]);
        expect(Subword, "hello  world", &["hello", " ", " world"]);
        expect(Subword, "hello, world!", &["hello", ",", " world", "!"]);
        expect(Subword, "It's", &["It's"]);
        expect(Subword, "DON'T", &["DON'T"]);
        expect(Subword, "I'll", &["I'll"]);
        expect(Subword, "123", &["1", "2", "3"]);
        expect(Subword, " 42", &[" ", "4", "2"]);
        expect(Subword, "\nhello", &["\n", "hello"]);
        expect(Subword, "a\nb", &["a", "\n", "b"]);
        expect(Subword, "...", &["..."]);
        expect(Subword, " ...", &[" ..."]);
        expect(Subword, "end ", &["end", " "]);
        expect(Subword, "foo\tbar", &["foo", "\tbar"]);
        expect(Subword, "héllo", &["héllo"]);
        expect(Subword, "你好", &["你好"]);
        expect(Subword, "①②", &["①", "②"]);
        expect(Subword, "a👋", &["a", "👋"]);
        expect(Subword, "👋👋", &["👋👋"]);
    }

    #[test]
    fn combining_marks_stay_inside_their_word() {
        // "e" followed by U+0301 COMBINING ACUTE ACCENT, then "x".
        expect(Subword, "e\u{301}x", &["e\u{301}x"]);
        expect(Superword, "e\u{301}x", &["e\u{301}x"]);
    }

    #[test]
    fn superword_split_lets_words_and_spaces_stay_together() {
        expect(Superword, "hello world", &["hello world"]);
        expect(Superword, "hello, world!", &["hello", ",", " world", "!"]);
        expect(Superword, "it's fine", &["it's fine"]);
        expect(Superword, "123", &["1", "2", "3"]);
        expect(Superword, "a\nb", &["a", "\n", "b"]);
        expect(Superword, "end ", &["end", " "]);
    }

    #[test]
    fn default_pretokenize_is_the_subword_split() {
        let text = "It's 2024.\nDon't  stop—please.\t ";
        assert_eq!(pretokenize(text).unwrap(), Subword.split(text).unwrap());
    }

    #[test]
    fn names_round_trip() {
        for kind in [Subword, Superword] {
            assert_eq!(Pretokenizer::from_name(kind.name()), Some(kind));
        }
        assert_eq!(Pretokenizer::from_name("regex-from-file"), None);
    }
}
