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
//! Hidden and invisible characters (see [`maplebpe_core::hidden`]) never become
//! vocabulary entries, whatever the policy. The policy decides only whether
//! such characters in input are rejected, stripped, or passed through.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use maplebpe_core::error::preview;
use maplebpe_core::limits::{MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE};
use maplebpe_core::special::{CleanSegment, clean_segments, validate_contents};
use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer, hidden, parallel};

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
    /// Whether space lookalikes are folded to U+0020 in the corpus and in
    /// every input the trained model encodes (see [`maplebpe_core::spaces`]).
    pub fold_spaces: bool,
    /// Worker threads for counting. `0` picks automatically.
    pub threads: usize,
}

impl<'a> Config<'a> {
    /// Settings with the default `<unk>` token, rejecting hidden characters,
    /// without space folding.
    #[must_use]
    pub const fn new(vocab_size: usize, special_tokens: &'a [&'a str]) -> Self {
        Self {
            vocab_size,
            special_tokens,
            unk: Some(DEFAULT_UNK),
            hidden: HiddenPolicy::Reject,
            fold_spaces: false,
            threads: 0,
        }
    }

    /// The security settings recorded in the trained model.
    #[must_use]
    pub const fn security(&self) -> Security {
        Security {
            hidden: self.hidden,
            parse_specials: false,
            fold_spaces: self.fold_spaces,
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
    /// distinct and pass the special-token checks (non-empty, at most
    /// [`MAX_TOKEN_BYTES`](maplebpe_core::limits::MAX_TOKEN_BYTES), no hidden
    /// characters), and all token bytes together must fit
    /// [`MAX_VOCAB_STORAGE`].
    pub fn from_parts(parts: Parts) -> Result<Self, Error> {
        let Parts {
            chars,
            specials,
            unk,
            security,
        } = parts;

        let contents: Vec<&str> = specials.iter().map(|s| s.content.as_str()).collect();
        validate_contents(&contents)?;
        if let Some(unk) = &unk {
            validate_unk(&unk.content, &contents)?;
        }
        let storage = contents
            .iter()
            .map(|content| content.len())
            .chain(unk.iter().map(|unk| unk.content.len()))
            .chain(chars.iter().map(|&(_, ch)| ch.len_utf8()))
            .try_fold(0usize, usize::checked_add)
            .ok_or(Error::CountOverflow)?;
        if storage > MAX_VOCAB_STORAGE {
            return Err(Error::Model(format!(
                "token storage exceeds {MAX_VOCAB_STORAGE} bytes"
            )));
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
        if config.vocab_size > MAX_VOCAB_SIZE {
            return Err(Error::VocabTooLarge {
                maximum: MAX_VOCAB_SIZE,
                requested: config.vocab_size,
            });
        }
        let specials = validate_contents(config.special_tokens)?;
        if let Some(unk) = config.unk {
            validate_unk(unk, config.special_tokens)?;
        }
        let text = config.security().clean(text)?;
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
            security: config.security(),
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

    /// This tokenizer with `security` in place of the settings it was built
    /// or loaded with.
    ///
    /// Use this to enforce your own policy on a model from an untrusted
    /// source, whose file may relax the defaults.
    #[must_use]
    pub fn with_security(mut self, security: Security) -> Self {
        self.security = security;
        self
    }

    /// Encode a single document across up to `threads` Rayon workers (`0`
    /// uses every core), returning the exact same ids as [`Tokenizer::encode`].
    ///
    /// Characters are encoded independently, so large texts are split at any
    /// character boundary. Short inputs are encoded on the calling thread.
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        self.encode_parallel_into(text, threads, &mut out)?;
        Ok(out)
    }

    /// Like [`encode_parallel`](Self::encode_parallel), writing into `out` and
    /// reusing its existing capacity. On error `out` is left empty.
    pub fn encode_parallel_into(
        &self,
        text: &str,
        threads: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        self.encode_impl(text, self.security.parse_specials, threads, out)
    }

    /// Encode `text` into `out` across all available cores, reusing `out`'s
    /// existing capacity. On error `out` is left empty.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Error> {
        self.encode_parallel_into(text, 0, out)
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
    /// [`Security::parse_specials`] is off. Uses all available cores on large
    /// inputs. Only for text you control.
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        self.encode_impl(text, true, 0, &mut out)?;
        Ok(out)
    }

    fn encode_impl(
        &self,
        text: &str,
        parse_specials: bool,
        threads: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        let security = Security {
            parse_specials,
            ..self.security
        };
        let segments = match clean_segments(text, security, &self.specials) {
            Ok(segments) => segments,
            Err(err) => {
                out.clear();
                return Err(err);
            }
        };
        let text_len: usize = segments
            .iter()
            .map(|segment| match segment {
                CleanSegment::Text(piece) => piece.len(),
                CleanSegment::Special(_) => 0,
            })
            .sum();
        let workers = parallel::worker_count(threads, text_len);
        if workers <= 1 || text_len < parallel::MIN_SHARD_BYTES {
            out.clear();
            out.reserve(text_len);
            for segment in &segments {
                match segment {
                    CleanSegment::Text(piece) => {
                        if let Err(err) = self.encode_chars(piece, out) {
                            out.clear();
                            return Err(err);
                        }
                    }
                    CleanSegment::Special(id) => out.push(*id),
                }
            }
            return Ok(());
        }
        let mut shards: Vec<Result<&str, u32>> = Vec::new();
        for segment in &segments {
            match segment {
                CleanSegment::Text(piece) => shards.extend(
                    parallel::shard_at_chars(piece, workers.saturating_mul(4))
                        .into_iter()
                        .map(Ok),
                ),
                CleanSegment::Special(id) => shards.push(Err(*id)),
            }
        }
        let encode = |shard: &Result<&str, u32>| -> Result<Vec<u32>, Error> {
            match *shard {
                Ok(piece) => {
                    let mut ids = Vec::with_capacity(piece.len());
                    self.encode_chars(piece, &mut ids)?;
                    Ok(ids)
                }
                Err(id) => Ok(vec![id]),
            }
        };
        let results = if shards.len() <= 1 {
            shards.iter().map(encode).collect::<Vec<_>>()
        } else {
            parallel::map(&shards, threads, encode)
        };
        let mut parts = Vec::with_capacity(results.len());
        for result in results {
            match result {
                Ok(ids) => parts.push(ids),
                Err(err) => {
                    out.clear();
                    return Err(err);
                }
            }
        }
        parallel::flatten_into(&parts, threads, out);
        Ok(())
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
        self.encode_parallel(text, 0)
    }

    fn encode_batch(&self, texts: &[&str], threads: usize) -> Vec<Result<Vec<u32>, Error>> {
        if texts.len() == 1 {
            return vec![self.encode_parallel(texts[0], threads)];
        }
        parallel::map(texts, threads, |text| self.encode_parallel(text, threads))
    }

    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut size = 0usize;
        for &id in ids {
            let token = self.token_bytes(id).ok_or(Error::UnknownToken(id))?;
            size = size.checked_add(token.len()).ok_or(Error::CountOverflow)?;
        }
        let mut out = Vec::with_capacity(size);
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownToken(id))?);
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

/// Check the unknown token's text like a special token, and require it to
/// differ from every special.
fn validate_unk(unk: &str, specials: &[&str]) -> Result<(), Error> {
    validate_contents(&[unk])?;
    if specials.contains(&unk) {
        return Err(Error::Model(format!(
            "unknown token text {} is also a special token",
            preview(unk)
        )));
    }
    Ok(())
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
    use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer};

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

    #[test]
    fn unknown_token_text_is_checked_like_a_special() {
        for bad in [
            "",
            "<\u{200B}unk>",
            &"u".repeat(maplebpe_core::limits::MAX_TOKEN_BYTES + 1),
        ] {
            let config = Config {
                unk: Some(bad),
                ..Config::new(10, &[])
            };
            assert!(CharTokenizer::train("abc", &config).is_err(), "{bad:?}");
            let parts = Parts {
                chars: vec![(1, 'a')],
                specials: vec![],
                unk: Some(SpecialToken {
                    id: 0,
                    content: bad.to_owned(),
                }),
                security: Security::default(),
            };
            assert!(CharTokenizer::from_parts(parts).is_err(), "{bad:?}");
        }
        let colliding = Config {
            unk: Some("<s>"),
            ..Config::new(10, &["<s>"])
        };
        assert!(CharTokenizer::train("abc", &colliding).is_err());
    }

    #[test]
    fn stripping_never_forms_a_special_token() {
        let mut model = train("ab <s>", 20, &["<s>"]);
        model = model.with_security(Security {
            hidden: HiddenPolicy::Strip,
            parse_specials: true,
            ..Security::default()
        });
        assert_eq!(model.encode("<s>").unwrap(), vec![0]);
        let smuggled = model.encode("<\u{200B}s>").unwrap();
        assert!(!smuggled.contains(&0), "{smuggled:?}");
        assert_eq!(model.decode_to_string(&smuggled).unwrap(), "<s>");
    }

    #[test]
    fn space_folding_keeps_lookalikes_out_of_the_vocabulary() {
        let config = Config {
            fold_spaces: true,
            ..Config::new(20, &[])
        };
        let model = CharTokenizer::train("a\u{A0}b\u{3000}c d", &config).unwrap();
        assert!(model.security().fold_spaces);
        assert!(
            model
                .tokens()
                .all(|(_, bytes)| bytes != "\u{A0}".as_bytes() && bytes != "\u{3000}".as_bytes())
        );
        assert_eq!(
            model.encode("a\u{2009}b").unwrap(),
            model.encode("a b").unwrap()
        );
    }

    #[test]
    fn with_security_overrides_the_trained_policy() {
        let config = Config {
            hidden: HiddenPolicy::Allow,
            ..Config::new(20, &[])
        };
        let relaxed = CharTokenizer::train("ab", &config).unwrap();
        assert!(relaxed.encode("a\u{200B}").is_ok());
        let enforced = relaxed.with_security(Security::default());
        assert!(matches!(
            enforced.encode("a\u{200B}"),
            Err(Error::HiddenCharacter { .. })
        ));
    }

    #[test]
    fn parallel_encoding_matches_sequential_encoding() {
        let text = "héllo wörld <s> 你好 🙂\u{A0}z\u{3000}\n".repeat(20_000);
        let trained = train(&text[..4000], 40, &["<s>"]);
        for parse_specials in [false, true] {
            for hidden in [HiddenPolicy::Reject, HiddenPolicy::Strip] {
                for fold_spaces in [false, true] {
                    let model = trained.clone().with_security(Security {
                        hidden,
                        parse_specials,
                        fold_spaces,
                    });
                    let expected = model.encode(&text).unwrap();
                    for threads in [0, 1, 3, 8] {
                        assert_eq!(
                            model.encode_parallel(&text, threads).unwrap(),
                            expected,
                            "specials={parse_specials} {hidden:?} fold={fold_spaces} \
                             threads={threads}"
                        );
                    }
                }
            }
        }
        let strict = CharTokenizer::train(
            "abc",
            &Config {
                unk: None,
                ..Config::new(10, &[])
            },
        )
        .unwrap();
        let mut unseen = "abc".repeat(100_000);
        unseen.push('z');
        assert!(strict.encode_parallel(&unseen, 0).is_err());
    }
}
