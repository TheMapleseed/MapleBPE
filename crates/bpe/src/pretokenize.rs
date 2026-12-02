//! Pretokenizers: the split applied before any merge.
//!
//! Every pretokenizer is Unicode-aware: letters are `\p{L}`, numbers are
//! `\p{N}`, and combining marks are `\p{M}`, so a mark stays attached to the
//! letter it modifies.
//!
//! * [`Pretokenizer::Subword`]: o200k-style. Contractions are case-insensitive
//!   and every digit is its own piece. No merge crosses a word, number,
//!   punctuation run, or whitespace boundary.
//! * [`Pretokenizer::Superword`]: the SuperBPE stage-2 split. It cuts out only
//!   digits, punctuation runs, and newline runs, so merges may join words.
//! * [`Pretokenizer::Gpt2`]: the GPT-2 pattern, used by Hugging Face
//!   `ByteLevel` pre-tokenizers.
//! * [`Pretokenizer::Cl100k`]: the cl100k pattern used by tiktoken.
//!
//! Matches and the gaps between them cover the input exactly, so the pieces
//! always concatenate back to the original text.

use std::sync::OnceLock;

use fancy_regex::Regex;
use tok_core::Error;

pub(crate) const SUBWORD_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub(crate) const SUPERWORD_PATTERN: &str = concat!(
    r"\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}']+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"| +(?!\S)",
);

pub(crate) const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub(crate) const CL100K_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

type Compiled = Result<Regex, String>;

static SUBWORD_RE: OnceLock<Compiled> = OnceLock::new();
static SUPERWORD_RE: OnceLock<Compiled> = OnceLock::new();
static GPT2_RE: OnceLock<Compiled> = OnceLock::new();
static CL100K_RE: OnceLock<Compiled> = OnceLock::new();

/// A named pretokenization rule. The name is what model files record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pretokenizer {
    /// Whole words, numbers digit by digit, and punctuation.
    Subword,
    /// Words may join across spaces (SuperBPE stage 2).
    Superword,
    /// The GPT-2 pattern.
    Gpt2,
    /// The cl100k pattern.
    Cl100k,
}

impl Pretokenizer {
    /// Every pretokenizer, in a fixed order.
    pub const ALL: [Pretokenizer; 4] = [
        Pretokenizer::Subword,
        Pretokenizer::Superword,
        Pretokenizer::Gpt2,
        Pretokenizer::Cl100k,
    ];

    /// Name written to model files and accepted on the command line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Pretokenizer::Subword => "subword",
            Pretokenizer::Superword => "superword",
            Pretokenizer::Gpt2 => "gpt2",
            Pretokenizer::Cl100k => "cl100k",
        }
    }

    /// Look up a pretokenizer by name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// The regular expression this pretokenizer splits with.
    #[must_use]
    pub const fn pattern(self) -> &'static str {
        match self {
            Pretokenizer::Subword => SUBWORD_PATTERN,
            Pretokenizer::Superword => SUPERWORD_PATTERN,
            Pretokenizer::Gpt2 => GPT2_PATTERN,
            Pretokenizer::Cl100k => CL100K_PATTERN,
        }
    }

    /// Split `text` into pieces using the byte-accelerated scanner. The pieces
    /// concatenate back to `text` and match [`Self::split_regex`] exactly.
    pub fn split(self, text: &str) -> Result<Vec<&str>, Error> {
        let mut pieces = Vec::with_capacity(text.len() / 4);
        self.for_each_piece(text, |piece| pieces.push(piece));
        Ok(pieces)
    }

    /// Split `text` by running [`Self::pattern`] through the `fancy-regex`
    /// engine directly. Produces the exact same pieces as [`Self::split`].
    pub fn split_regex(self, text: &str) -> Result<Vec<&str>, Error> {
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

    /// Call `emit` with each piece of `text`, in order, without allocating a
    /// slice vector.
    #[inline]
    pub(crate) fn for_each_piece<'a>(self, text: &'a str, emit: impl FnMut(&'a str)) {
        match self {
            Pretokenizer::Cl100k => crate::cl100k::split(text, emit),
            Pretokenizer::Gpt2 => crate::scanners::split_gpt2(text, emit),
            Pretokenizer::Subword => crate::scanners::split_subword(text, emit),
            Pretokenizer::Superword => crate::scanners::split_superword(text, emit),
        }
    }

    fn regex(self) -> Result<&'static Regex, Error> {
        let slot = match self {
            Pretokenizer::Subword => &SUBWORD_RE,
            Pretokenizer::Superword => &SUPERWORD_RE,
            Pretokenizer::Gpt2 => &GPT2_RE,
            Pretokenizer::Cl100k => &CL100K_RE,
        };
        slot.get_or_init(|| Regex::new(self.pattern()).map_err(|err| err.to_string()))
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
    use super::Pretokenizer::{Cl100k, Gpt2, Subword, Superword};
    use super::{Pretokenizer, pretokenize};

    fn expect(kind: Pretokenizer, text: &str, pieces: &[&str]) {
        let got = kind.split(text).unwrap();
        let via_regex = kind.split_regex(text).unwrap();
        assert_eq!(got, pieces, "{kind:?} split of {text:?}");
        assert_eq!(got, via_regex, "{kind:?} scanner vs regex on {text:?}");
        assert_eq!(got.concat(), text, "pieces must cover {text:?}");
    }

    #[test]
    fn subword_keeps_words_whole_and_digits_apart() {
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
        expect(Subword, "e\u{301}x", &["e\u{301}x"]);
        expect(Superword, "e\u{301}x", &["e\u{301}x"]);
    }

    #[test]
    fn superword_lets_words_and_spaces_stay_together() {
        expect(Superword, "hello world", &["hello world"]);
        expect(Superword, "hello, world!", &["hello", ",", " world", "!"]);
        expect(Superword, "it's fine", &["it's fine"]);
        expect(Superword, "123", &["1", "2", "3"]);
        expect(Superword, "a\nb", &["a", "\n", "b"]);
        expect(Superword, "end ", &["end", " "]);
    }

    #[test]
    fn gpt2_and_cl100k_follow_their_published_patterns() {
        expect(Gpt2, "Hello world", &["Hello", " world"]);
        expect(Gpt2, "don't", &["don", "'t"]);
        expect(Cl100k, "1234", &["123", "4"]);
        expect(Cl100k, "hello world", &["hello", " world"]);
    }

    #[test]
    fn default_pretokenize_is_the_subword_split() {
        let text = "It's 2024.\nDon't  stop—please.\t ";
        assert_eq!(pretokenize(text).unwrap(), Subword.split(text).unwrap());
    }

    #[test]
    fn names_round_trip() {
        for kind in Pretokenizer::ALL {
            assert_eq!(Pretokenizer::from_name(kind.name()), Some(kind));
        }
        assert_eq!(Pretokenizer::from_name("regex-from-file"), None);
    }
}
