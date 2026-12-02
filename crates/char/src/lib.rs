//! Character-level tokenization.
//!
//! Each token is one Unicode scalar value. Training keeps the most frequent
//! characters that fit the vocabulary, ranked by count and then by code point,
//! so training is deterministic.
//!
//! Id layout: special tokens come first, then the unknown token (if any), then
//! characters in rank order.
//!
//! Characters outside the vocabulary encode to the unknown token. A tokenizer
//! without an unknown token refuses such text instead of dropping it.
//!
//! Hidden and invisible characters (see [`tok_core::hidden`]) never become
//! vocabulary entries, whatever the policy. The policy decides only whether
//! such characters in input are rejected, stripped, or passed through.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use tok_core::limits::MAX_VOCAB_SIZE;
use tok_core::special::{Segment, split_specials, validate_contents};
use tok_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer, hidden, parallel};

/// Corpus bytes per counting shard, as in the BPE trainer.
const TARGET_SHARD_BYTES: usize = 256 * 1024;

/// Default unknown-token text.
pub const DEFAULT_UNK: &str = "<unk>";

/// Training settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config<'a> {
    /// Total tokens: specials, the unknown token, and characters.
    pub vocab_size: usize,
    /// Special tokens, placed first in id order.
    pub special_tokens: &'a [&'a str],
    /// Text of the unknown token, or `None` to refuse unseen characters.
    pub unk: Option<&'a str>,
    /// How hidden or invisible characters in the corpus are handled.
    pub hidden: HiddenPolicy,
    /// Worker threads for counting. `0` picks automatically.
    pub threads: usize,
}

impl<'a> Config<'a> {
    /// Settings with the default `<unk>` token, rejecting hidden characters.
    #[must_use]
    pub const fn new(vocab_size: usize, special_tokens: &'a [&'a str]) -> Self {
        Self {
            vocab_size,
            special_tokens,
            unk: Some(DEFAULT_UNK),
            hidden: HiddenPolicy::Reject,
            threads: 0,
        }
    }
}

/// Everything a [`CharTokenizer`] is made of. Use [`CharTokenizer::from_parts`]
/// to validate it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts {
    /// Character tokens as `(id, character)`.
    pub chars: Vec<(u32, char)>,
    /// Special tokens.
    pub specials: Vec<SpecialToken>,
    /// The unknown token, if any.
    pub unk: Option<SpecialToken>,
    /// Security settings.
    pub security: Security,
}

/// A validated character-level tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharTokenizer {
    tokens: Vec<Option<Vec<u8>>>,
    lookup: HashMap<char, u32>,
    specials: Vec<SpecialToken>,
    unk: Option<SpecialToken>,
    security: Security,
    vocab_size: usize,
}

impl CharTokenizer {
    /// Validate `parts` and build a tokenizer.
    ///
    /// Ids must be unique and below [`MAX_VOCAB_SIZE`]. Characters must be
    /// distinct and not hidden. Special and unknown token texts must be
    /// distinct and pass the special-token checks.
    pub fn from_parts(parts: Parts) -> Result<Self, Error> {
        let Parts {
            chars,
            specials,
            unk,
            security,
        } = parts;

        let contents: Vec<&str> = specials.iter().map(|s| s.content.as_str()).collect();
        validate_contents(&contents)?;
        let mut all_texts: HashSet<&str> = contents.iter().copied().collect();
        if let Some(unk) = &unk {
            if unk.content.is_empty() || hidden::apply(&unk.content, HiddenPolicy::Reject).is_err()
            {
                return Err(Error::Model(
                    "unknown token text must be non-empty and free of hidden characters".to_owned(),
                ));
            }
            if !all_texts.insert(unk.content.as_str()) {
                return Err(Error::Model(format!(
                    "unknown token text {:?} is also a special token",
                    unk.content
                )));
            }
        }
        if all_texts.len() != contents.len() + usize::from(unk.is_some()) {
            return Err(Error::Model("duplicate special token text".to_owned()));
        }

        let mut ids = HashSet::new();
        let mut tokens: Vec<Option<Vec<u8>>> = Vec::new();
        let mut put = |id: u32, bytes: Vec<u8>| -> Result<(), Error> {
            if id as usize >= MAX_VOCAB_SIZE {
                return Err(Error::Model(format!(
                    "token id {id} is above the maximum {MAX_VOCAB_SIZE}"
                )));
            }
            if !ids.insert(id) {
                return Err(Error::Model(format!("token id {id} is used twice")));
            }
            let slot = id as usize;
            if tokens.len() <= slot {
                tokens.resize(slot + 1, None);
            }
            tokens[slot] = Some(bytes);
            Ok(())
        };

        let mut lookup = HashMap::with_capacity(chars.len());
        for &(id, ch) in &chars {
            if hidden::is_hidden(ch) {
                return Err(Error::Model(format!(
                    "character U+{:04X} is hidden and cannot be a vocabulary entry",
                    u32::from(ch)
                )));
            }
            if lookup.insert(ch, id).is_some() {
                return Err(Error::Model(format!(
                    "character {ch:?} appears twice in the vocabulary"
                )));
            }
            let mut buf = [0u8; 4];
            put(id, ch.encode_utf8(&mut buf).as_bytes().to_vec())?;
        }
        for special in &specials {
            put(special.id, special.content.as_bytes().to_vec())?;
        }
        if let Some(unk) = &unk {
            put(unk.id, unk.content.as_bytes().to_vec())?;
        }

        let vocab_size = ids.len();
        Ok(Self {
            tokens,
            lookup,
            specials,
            unk,
            security,
            vocab_size,
        })
    }

    /// Train a tokenizer on `text`.
    ///
    /// Counting runs across `config.threads` workers and the result does not
    /// depend on the thread count. Characters are ranked by count (highest
    /// first), then by code point, and the top ones fill the vocabulary.
    pub fn train(text: &str, config: &Config<'_>) -> Result<Self, Error> {
        let text = hidden::apply(text, config.hidden)?;
        if config.vocab_size > MAX_VOCAB_SIZE {
            return Err(Error::VocabTooLarge {
                maximum: MAX_VOCAB_SIZE,
                requested: config.vocab_size,
            });
        }
        let specials = validate_contents(config.special_tokens)?;
        let unk_text = config.unk.map(str::to_owned);
        let reserved = specials.len() + usize::from(unk_text.is_some());
        if config.vocab_size < reserved {
            return Err(Error::VocabTooSmall {
                minimum: reserved,
                requested: config.vocab_size,
            });
        }
        let wanted = config.vocab_size - reserved;

        let counts = count_chars(&text, config.threads)?;
        let mut ranked: Vec<(char, u64)> = counts
            .into_iter()
            .filter(|(ch, _)| !hidden::is_hidden(*ch))
            .collect();
        ranked.sort_by_key(|&(ch, count)| (Reverse(count), ch));
        ranked.truncate(wanted);

        let mut next_id = 0u32;
        let mut take = || -> Result<u32, Error> {
            let id = next_id;
            next_id = next_id
                .checked_add(1)
                .ok_or(Error::Internal("token id overflow"))?;
            Ok(id)
        };
        let mut special_out = Vec::with_capacity(specials.len());
        for content in specials {
            special_out.push(SpecialToken {
                id: take()?,
                content,
            });
        }
        let unk = match unk_text {
            Some(content) => Some(SpecialToken {
                id: take()?,
                content,
            }),
            None => None,
        };
        let mut chars_out = Vec::with_capacity(ranked.len());
        for (ch, _) in ranked {
            chars_out.push((take()?, ch));
        }

        Self::from_parts(Parts {
            chars: chars_out,
            specials: special_out,
            unk,
            security: Security {
                hidden: config.hidden,
                parse_specials: false,
            },
        })
    }

    /// Vocabulary size, counting every defined id.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Id of `ch`, if it is a vocabulary character.
    #[must_use]
    pub fn char_id(&self, ch: char) -> Option<u32> {
        self.lookup.get(&ch).copied()
    }

    /// Id of the unknown token, if configured.
    #[must_use]
    pub fn unk_id(&self) -> Option<u32> {
        self.unk.as_ref().map(|unk| unk.id)
    }

    /// Text of the unknown token, if configured.
    #[must_use]
    pub fn unk_text(&self) -> Option<&str> {
        self.unk.as_ref().map(|unk| unk.content.as_str())
    }

    /// Every character token as `(id, character)`, in id order.
    #[must_use]
    pub fn characters(&self) -> Vec<(u32, char)> {
        let mut out: Vec<(u32, char)> = self.lookup.iter().map(|(&ch, &id)| (id, ch)).collect();
        out.sort_unstable();
        out
    }

    /// Special tokens.
    #[must_use]
    pub fn special_tokens(&self) -> &[SpecialToken] {
        &self.specials
    }

    /// Security settings.
    #[must_use]
    pub fn security(&self) -> Security {
        self.security
    }

    /// Every defined token as `(id, bytes)`, in id order.
    pub fn tokens(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.tokens.iter().enumerate().filter_map(|(id, token)| {
            token
                .as_deref()
                .map(|bytes| (u32::try_from(id).unwrap_or(u32::MAX), bytes))
        })
    }

    /// Encode `text`, turning special-token strings into ids even when
    /// [`Security::parse_specials`] is off. Only for text you control.
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_impl(text, true)
    }

    fn encode_impl(&self, text: &str, parse_specials: bool) -> Result<Vec<u32>, Error> {
        let text = hidden::apply(text, self.security.hidden)?;
        let mut ids = Vec::with_capacity(text.len());
        if parse_specials && !self.specials.is_empty() {
            for segment in split_specials(&text, &self.specials) {
                match segment {
                    Segment::Text(piece) => self.encode_chars(piece, &mut ids)?,
                    Segment::Special(id) => ids.push(id),
                }
            }
        } else {
            self.encode_chars(&text, &mut ids)?;
        }
        Ok(ids)
    }

    fn encode_chars(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Error> {
        for ch in text.chars() {
            match self.lookup.get(&ch) {
                Some(&id) => out.push(id),
                None => match &self.unk {
                    Some(unk) => out.push(unk.id),
                    None => {
                        return Err(Error::Unsupported(format!(
                            "character U+{:04X} is not in the vocabulary and there is no unknown token",
                            u32::from(ch)
                        )));
                    }
                },
            }
        }
        Ok(())
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_impl(text, self.security.parse_specials)
    }

    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        for &id in ids {
            let token = self.token_bytes(id).ok_or(Error::UnknownToken(id))?;
            out.extend_from_slice(token);
        }
        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens
            .get(id as usize)
            .and_then(|token| token.as_deref())
    }
}

/// Count characters across shards. Summing is order-independent, and the
/// result is ordered by code point.
fn count_chars(text: &str, threads: usize) -> Result<BTreeMap<char, u64>, Error> {
    let parts = text.len().div_ceil(TARGET_SHARD_BYTES).max(1);
    let shards = parallel::shard_at_newlines(text, parts);
    let counted = parallel::map(&shards, threads, |&shard| {
        let mut counts: HashMap<char, u64> = HashMap::new();
        for ch in shard.chars() {
            // A shard has fewer chars than bytes, and bytes fit in usize, so
            // one character's count can never exceed u64::MAX.
            *counts.entry(ch).or_insert(0) += 1;
        }
        counts
    });
    let mut total: BTreeMap<char, u64> = BTreeMap::new();
    for part in counted {
        for (ch, count) in part {
            let slot = total.entry(ch).or_insert(0);
            *slot = slot.checked_add(count).ok_or(Error::CountOverflow)?;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::{CharTokenizer, Config, DEFAULT_UNK, Parts};
    use tok_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer};

    fn train(text: &str, vocab: usize, specials: &[&str]) -> CharTokenizer {
        CharTokenizer::train(text, &Config::new(vocab, specials)).unwrap()
    }

    #[test]
    fn most_frequent_characters_get_the_first_ids() {
        let model = train("aaab", 10, &[]);
        // Specials: none. Unk is configured, so it takes id 0.
        assert_eq!(model.unk_id(), Some(0));
        assert_eq!(model.char_id('a'), Some(1));
        assert_eq!(model.char_id('b'), Some(2));
    }

    #[test]
    fn ties_break_by_code_point() {
        let model = train("ba", 10, &[]);
        assert_eq!(model.char_id('a'), Some(1));
        assert_eq!(model.char_id('b'), Some(2));
    }

    #[test]
    fn round_trips_known_text_and_maps_unknown_to_unk() {
        let model = train("hello world", 20, &[]);
        let ids = model.encode("hello").unwrap();
        assert_eq!(model.decode_to_string(&ids).unwrap(), "hello");

        let unseen = model.encode("héllo").unwrap();
        assert_eq!(model.unk_id(), Some(0));
        assert_eq!(unseen[1], 0);
        assert_eq!(
            model.decode_to_string(&unseen).unwrap(),
            format!("h{DEFAULT_UNK}llo")
        );
    }

    #[test]
    fn without_unk_unseen_characters_are_refused() {
        let config = Config {
            unk: None,
            ..Config::new(10, &[])
        };
        let model = CharTokenizer::train("abc", &config).unwrap();
        assert!(matches!(model.encode("abz"), Err(Error::Unsupported(_))));
        assert_eq!(model.encode("abc").unwrap().len(), 3);
    }

    #[test]
    fn specials_come_first_and_are_literal_by_default() {
        let model = train("ab <s>", 20, &["<s>"]);
        assert_eq!(model.special_tokens()[0].id, 0);
        assert_eq!(model.unk_id(), Some(1));
        assert!(!model.encode("<s>").unwrap().contains(&0));
        assert_eq!(model.encode_with_specials("<s>").unwrap()[0], 0);
    }

    #[test]
    fn vocabulary_is_truncated_to_the_budget() {
        let model = train("abcdefgh", 4, &[]);
        // Four slots: unk plus three characters.
        assert_eq!(model.vocab_size(), 4);
        assert_eq!(model.char_id('a'), Some(1));
        assert_eq!(model.char_id('h'), None);
    }

    #[test]
    fn budget_below_reserved_tokens_is_rejected() {
        let error = CharTokenizer::train("abc", &Config::new(1, &["<s>"])).unwrap_err();
        assert!(matches!(error, Error::VocabTooSmall { minimum: 2, .. }));
    }

    #[test]
    fn hidden_characters_are_never_vocabulary_entries() {
        let config = Config {
            hidden: HiddenPolicy::Allow,
            ..Config::new(20, &[])
        };
        let model = CharTokenizer::train("a\u{200B}a", &config).unwrap();
        assert_eq!(model.char_id('\u{200B}'), None);
        let rejected = CharTokenizer::train("a\u{200B}a", &Config::new(20, &[]));
        assert!(matches!(rejected, Err(Error::HiddenCharacter { .. })));
    }

    #[test]
    fn stripping_policy_removes_hidden_characters_from_input() {
        let config = Config {
            hidden: HiddenPolicy::Strip,
            ..Config::new(20, &[])
        };
        let model = CharTokenizer::train("ab\u{200B}ab", &config).unwrap();
        let ids = model.encode("a\u{200B}b").unwrap();
        assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");
    }

    #[test]
    fn from_parts_rejects_duplicate_ids_and_characters() {
        let dup_id = Parts {
            chars: vec![(0, 'a'), (0, 'b')],
            specials: vec![],
            unk: None,
            security: Security::default(),
        };
        assert!(matches!(
            CharTokenizer::from_parts(dup_id),
            Err(Error::Model(_))
        ));

        let dup_char = Parts {
            chars: vec![(0, 'a'), (1, 'a')],
            specials: vec![],
            unk: None,
            security: Security::default(),
        };
        assert!(matches!(
            CharTokenizer::from_parts(dup_char),
            Err(Error::Model(_))
        ));
    }

    #[test]
    fn from_parts_rejects_unk_colliding_with_a_special() {
        let parts = Parts {
            chars: vec![],
            specials: vec![SpecialToken {
                id: 0,
                content: "<x>".to_owned(),
            }],
            unk: Some(SpecialToken {
                id: 1,
                content: "<x>".to_owned(),
            }),
            security: Security::default(),
        };
        assert!(matches!(
            CharTokenizer::from_parts(parts),
            Err(Error::Model(_))
        ));
    }

    #[test]
    fn training_is_deterministic_across_thread_counts() {
        let text = "the quick brown fox jumps over the lazy dog\n".repeat(20_000);
        let one = CharTokenizer::train(
            &text,
            &Config {
                threads: 1,
                ..Config::new(64, &["<s>"])
            },
        )
        .unwrap();
        let many = CharTokenizer::train(
            &text,
            &Config {
                threads: 4,
                ..Config::new(64, &["<s>"])
            },
        )
        .unwrap();
        assert_eq!(one, many);
    }
}
