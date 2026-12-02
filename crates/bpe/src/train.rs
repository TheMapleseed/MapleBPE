//! Vocabulary training, with an optional SuperBPE superword stage.
//!
//! Training runs in up to two stages (SuperBPE, Liu et al. 2025):
//!
//! 1. **Subword stage.** The corpus is split with [`Pretokenizer::Subword`],
//!    so no merge crosses a word, number, punctuation, or whitespace boundary.
//! 2. **Superword stage.** The corpus is re-split with
//!    [`Pretokenizer::Superword`] and training resumes from the stage-1
//!    vocabulary. Merges may now join words across spaces, up to
//!    [`MAX_SUPERWORD_WORDS`] words per token.
//!
//! Training is deterministic. Equal pair counts resolve to the smaller left
//! token id, then the smaller right token id. Counting and word encoding run
//! on newline-aligned shards whose number depends only on the corpus length,
//! so the thread count changes speed but never the model.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fmt;

use tok_core::limits::{
    BYTE_VOCAB, MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
use tok_core::special::validate_contents;
use tok_core::{Error, HiddenPolicy, Security, SpecialToken, hidden, parallel};

use crate::merge::{MergeTable, Scratch};
use crate::model::{Bpe, Merge, Parts};
use crate::pretokenize::Pretokenizer;

/// Most words one superword token may span.
pub const MAX_SUPERWORD_WORDS: usize = 4;

/// Corpus bytes per counting shard. The shard count is `len / this`, so it
/// depends on the input only, never on the thread count.
const TARGET_SHARD_BYTES: usize = 256 * 1024;

/// Why training stopped adding merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The vocabulary reached the requested size.
    VocabSizeReached,
    /// No pair in the corpus can be merged under the active pretokenizer.
    NoPairsRemaining,
    /// The next merge would build a token longer than [`MAX_TOKEN_BYTES`].
    MergeExceedsTokenLimit {
        /// Length the rejected token would have had.
        bytes: usize,
    },
    /// The next merge would push stored token bytes past [`MAX_VOCAB_STORAGE`].
    VocabStorageLimit,
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StopReason::VocabSizeReached => write!(f, "requested vocabulary size reached"),
            StopReason::NoPairsRemaining => write!(f, "no mergeable pairs left"),
            StopReason::MergeExceedsTokenLimit { bytes } => write!(
                f,
                "next merge would be {bytes} bytes, over the {MAX_TOKEN_BYTES}-byte token limit"
            ),
            StopReason::VocabStorageLimit => write!(
                f,
                "vocabulary storage limit of {MAX_VOCAB_STORAGE} bytes reached"
            ),
        }
    }
}

/// When the SuperBPE superword stage begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    /// Plain BPE. Subword pretokens for the whole run.
    Never,
    /// Start the superword stage once the vocabulary holds this many tokens.
    At(usize),
    /// Start at 90% of the vocabulary. The SuperBPE paper's strongest
    /// downstream run used a transition at 180k of a 200k vocabulary.
    Modern,
}

/// Training settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config<'a> {
    /// Total tokens, including the 256 byte tokens, specials, and merges.
    pub vocab_size: usize,
    /// Tokens that are never split or merged, in id order from 256.
    pub special_tokens: &'a [&'a str],
    /// When the superword stage begins.
    pub transition: Transition,
    /// How hidden or invisible characters in the corpus are handled.
    pub hidden: HiddenPolicy,
    /// Worker threads for counting and encoding. `0` picks automatically.
    pub threads: usize,
}

impl<'a> Config<'a> {
    /// The recommended configuration: SuperBPE with [`Transition::Modern`],
    /// rejecting hidden characters, with automatic threading.
    #[must_use]
    pub const fn new(vocab_size: usize, special_tokens: &'a [&'a str]) -> Self {
        Self {
            vocab_size,
            special_tokens,
            transition: Transition::Modern,
            hidden: HiddenPolicy::Reject,
            threads: 0,
        }
    }
}

/// A trained model and the reason merging stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Training {
    /// The model produced by this run.
    pub model: Bpe,
    /// Why no further merges were added.
    pub stop: StopReason,
}

struct Word {
    ids: Vec<u32>,
    freq: u64,
}

/// Heap order is count, then the smaller left id, then the smaller right id.
///
/// `BinaryHeap` pops the greatest value, so the id comparisons are reversed:
/// a smaller id outranks a larger id when counts match.
#[derive(Clone, Copy, Eq, PartialEq)]
struct Cand {
    count: u64,
    left: u32,
    right: u32,
}

impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

struct Pairs {
    stats: HashMap<(u32, u32), u64>,
    index: HashMap<(u32, u32), HashSet<usize>>,
    heap: BinaryHeap<Cand>,
}

impl Pairs {
    fn new() -> Self {
        Self {
            stats: HashMap::new(),
            index: HashMap::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn observe(&mut self, word_idx: usize, ids: &[u32], freq: u64) -> Result<(), Error> {
        for (pair, occurrences) in pair_counts(ids)? {
            let add = occurrences.checked_mul(freq).ok_or(Error::CountOverflow)?;
            if add == 0 {
                continue;
            }
            let next = self
                .stats
                .get(&pair)
                .copied()
                .unwrap_or(0)
                .checked_add(add)
                .ok_or(Error::CountOverflow)?;
            self.stats.insert(pair, next);
            self.index.entry(pair).or_default().insert(word_idx);
        }
        Ok(())
    }

    fn refill(&mut self) {
        self.heap.clear();
        for (&(left, right), &count) in &self.stats {
            self.heap.push(Cand { count, left, right });
        }
    }

    /// Pop the best pair that is current and allowed.
    ///
    /// Every pair in `stats` always has a heap entry with its current count.
    /// Stale entries are discarded. A pair rejected by `blocked` is discarded
    /// too: pair bytes never change, so it stays blocked.
    fn best_pair(&mut self, blocked: impl Fn((u32, u32)) -> bool) -> Option<(u32, u32)> {
        if self.stats.is_empty() {
            self.heap.clear();
            return None;
        }
        if self.heap.len() > self.stats.len().saturating_mul(4).max(64) {
            self.refill();
        }
        while let Some(cand) = self.heap.pop() {
            let pair = (cand.left, cand.right);
            if self.stats.get(&pair) != Some(&cand.count) {
                continue;
            }
            if blocked(pair) {
                continue;
            }
            return Some(pair);
        }
        None
    }

    fn affected(&self, pair: (u32, u32)) -> Vec<usize> {
        self.index
            .get(&pair)
            .map(|words| words.iter().copied().collect())
            .unwrap_or_default()
    }

    fn retarget(&mut self, word: &mut Word, word_idx: usize, merge: Merge) -> Result<(), Error> {
        let old_counts = pair_counts(&word.ids)?;
        let new_ids = apply_merge(&word.ids, merge.left, merge.right, merge.id);
        let new_counts = pair_counts(&new_ids)?;

        let mut keys = HashSet::with_capacity(old_counts.len() + new_counts.len());
        keys.extend(old_counts.keys().copied());
        keys.extend(new_counts.keys().copied());

        for pair in keys {
            let before = old_counts.get(&pair).copied().unwrap_or(0);
            let after = new_counts.get(&pair).copied().unwrap_or(0);
            if before == after {
                continue;
            }
            let before_w = before.checked_mul(word.freq).ok_or(Error::CountOverflow)?;
            let after_w = after.checked_mul(word.freq).ok_or(Error::CountOverflow)?;
            self.apply_change(pair, before_w, after_w, word_idx, after > 0)?;
        }

        word.ids = new_ids;
        Ok(())
    }

    fn apply_change(
        &mut self,
        pair: (u32, u32),
        before_w: u64,
        after_w: u64,
        word_idx: usize,
        after_present: bool,
    ) -> Result<(), Error> {
        let current = self.stats.get(&pair).copied().unwrap_or(0);
        let without = current
            .checked_sub(before_w)
            .ok_or(Error::Internal("pair count underflow while merging"))?;
        let next = without.checked_add(after_w).ok_or(Error::CountOverflow)?;
        if next == 0 {
            self.stats.remove(&pair);
            self.index.remove(&pair);
            return Ok(());
        }

        self.stats.insert(pair, next);
        self.heap.push(Cand {
            count: next,
            left: pair.0,
            right: pair.1,
        });
        let set = self.index.entry(pair).or_default();
        if after_present {
            set.insert(word_idx);
        } else {
            set.remove(&word_idx);
            if set.is_empty() {
                self.index.remove(&pair);
            }
        }
        Ok(())
    }
}

impl Bpe {
    /// Train with the recommended configuration (SuperBPE, modern transition).
    ///
    /// `vocab_size` includes the 256 byte tokens and every special token.
    /// The returned model may be smaller than `vocab_size` when the corpus
    /// runs out of mergeable pairs, or when the next merge would break a
    /// size limit. Use [`train_detailed`](Self::train_detailed) to read why.
    pub fn train(text: &str, vocab_size: usize, special_tokens: &[&str]) -> Result<Self, Error> {
        Ok(Self::train_with(text, &Config::new(vocab_size, special_tokens))?.model)
    }

    /// Train with the recommended configuration and report why merging stopped.
    pub fn train_detailed(
        text: &str,
        vocab_size: usize,
        special_tokens: &[&str],
    ) -> Result<Training, Error> {
        Self::train_with(text, &Config::new(vocab_size, special_tokens))
    }

    /// Train with explicit settings.
    pub fn train_with(text: &str, config: &Config<'_>) -> Result<Training, Error> {
        let text = hidden::apply(text, config.hidden)?;
        let specials = validate(config.vocab_size, config.special_tokens)?;
        let base = BYTE_VOCAB + specials.len();
        let transition = resolve_transition(config, base)?;
        let vocab_size = config.vocab_size;
        let threads = config.threads;

        let mut vocab = byte_vocab();
        for special in &specials {
            vocab.push(special.as_bytes().to_vec());
        }
        let mut storage = stored_bytes(&vocab)?;
        let mut merges: Vec<Merge> = Vec::new();
        let mut pretokenizer = Pretokenizer::Subword;
        let (mut words, mut pairs) =
            build_state(&text, pretokenizer, &MergeTable::identity(), threads)?;

        let stop = loop {
            if vocab.len() >= vocab_size {
                break StopReason::VocabSizeReached;
            }
            if pretokenizer == Pretokenizer::Subword
                && transition.is_some_and(|at| vocab.len() >= at)
            {
                (words, pairs) = enter_superword(&text, &merges, threads)?;
                pretokenizer = Pretokenizer::Superword;
            }

            let picked = pairs.best_pair(|pair| {
                pretokenizer == Pretokenizer::Superword && superword_too_long(&vocab, pair)
            });
            let Some((left, right)) = picked else {
                // Subword pairs ran out before the transition. Move on to the
                // superword stage rather than stopping early.
                if pretokenizer == Pretokenizer::Subword && transition.is_some() {
                    (words, pairs) = enter_superword(&text, &merges, threads)?;
                    pretokenizer = Pretokenizer::Superword;
                    continue;
                }
                break StopReason::NoPairsRemaining;
            };

            let left_bytes = vocab
                .get(left as usize)
                .ok_or(Error::Internal("merge referenced a missing left token"))?;
            let right_bytes = vocab
                .get(right as usize)
                .ok_or(Error::Internal("merge referenced a missing right token"))?;
            let new_len = left_bytes
                .len()
                .checked_add(right_bytes.len())
                .ok_or(Error::CountOverflow)?;
            if new_len > MAX_TOKEN_BYTES {
                break StopReason::MergeExceedsTokenLimit { bytes: new_len };
            }
            let new_storage = storage.checked_add(new_len).ok_or(Error::CountOverflow)?;
            if new_storage > MAX_VOCAB_STORAGE {
                break StopReason::VocabStorageLimit;
            }

            let new_id = u32::try_from(vocab.len())
                .map_err(|_| Error::Internal("token id did not fit in u32"))?;
            let mut token = Vec::with_capacity(new_len);
            token.extend_from_slice(left_bytes);
            token.extend_from_slice(right_bytes);
            vocab.push(token);
            storage = new_storage;

            let affected = pairs.affected((left, right));
            if affected.is_empty() {
                return Err(Error::Internal("selected pair had no words"));
            }
            let merge = Merge {
                left,
                right,
                id: new_id,
            };
            for word_idx in affected {
                let word = words
                    .get_mut(word_idx)
                    .ok_or(Error::Internal("word index was out of range"))?;
                pairs.retarget(word, word_idx, merge)?;
            }
            if pairs.stats.contains_key(&(left, right)) {
                return Err(Error::Internal("merged pair was still present"));
            }
            merges.push(merge);
        };

        let mut byte_ids = [0u32; BYTE_VOCAB];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = u32::try_from(byte).map_err(|_| Error::Internal("byte id overflow"))?;
        }
        let mut special_out = Vec::with_capacity(specials.len());
        for (index, content) in specials.into_iter().enumerate() {
            let id = u32::try_from(BYTE_VOCAB + index)
                .map_err(|_| Error::Internal("special id did not fit in u32"))?;
            special_out.push(SpecialToken { id, content });
        }
        let model = Bpe::from_parts(Parts {
            tokens: vocab.into_iter().map(Some).collect(),
            byte_ids,
            specials: special_out,
            merges,
            pretokenizer,
            security: Security {
                hidden: config.hidden,
                parse_specials: false,
            },
        })?;
        Ok(Training { model, stop })
    }
}

fn resolve_transition(config: &Config<'_>, base: usize) -> Result<Option<usize>, Error> {
    match config.transition {
        Transition::Never => Ok(None),
        Transition::At(at) => {
            if at < base || at > config.vocab_size {
                return Err(Error::SuperwordTransition {
                    minimum: base,
                    maximum: config.vocab_size,
                    requested: at,
                });
            }
            Ok(Some(at))
        }
        Transition::Modern => {
            // Too small a vocabulary has no room for a superword stage.
            let at = config.vocab_size / 10 * 9;
            Ok((at >= base).then_some(at))
        }
    }
}

fn validate(vocab_size: usize, special_tokens: &[&str]) -> Result<Vec<String>, Error> {
    if special_tokens.len() > MAX_SPECIAL_TOKENS {
        return Err(Error::TooManySpecialTokens {
            count: special_tokens.len(),
            maximum: MAX_SPECIAL_TOKENS,
        });
    }
    if vocab_size > MAX_VOCAB_SIZE {
        return Err(Error::VocabTooLarge {
            maximum: MAX_VOCAB_SIZE,
            requested: vocab_size,
        });
    }
    let minimum = BYTE_VOCAB.saturating_add(special_tokens.len());
    if vocab_size < minimum {
        return Err(Error::VocabTooSmall {
            minimum,
            requested: vocab_size,
        });
    }
    validate_contents(special_tokens)
}

/// Build the superword-stage state: re-split the corpus with the superword
/// pretokenizer and re-encode each piece with the merges learned so far.
fn enter_superword(
    text: &str,
    merges: &[Merge],
    threads: usize,
) -> Result<(Vec<Word>, Pairs), Error> {
    let table = MergeTable::build(
        MergeTable::identity().byte_ids,
        merges.iter().map(|m| (m.left, m.right, m.id)),
    )?;
    build_state(text, Pretokenizer::Superword, &table, threads)
}

/// A pair is blocked when its merged token would span more than
/// [`MAX_SUPERWORD_WORDS`] words.
fn superword_too_long(vocab: &[Vec<u8>], (left, right): (u32, u32)) -> bool {
    let (Some(left), Some(right)) = (vocab.get(left as usize), vocab.get(right as usize)) else {
        return true;
    };
    let spaces = left
        .iter()
        .chain(right.iter())
        .filter(|byte| byte.is_ascii_whitespace())
        .count();
    // N words are separated by N - 1 spaces.
    spaces + 1 > MAX_SUPERWORD_WORDS
}

fn byte_vocab() -> Vec<Vec<u8>> {
    (0..BYTE_VOCAB).map(|byte| vec![byte as u8]).collect()
}

fn stored_bytes(vocab: &[Vec<u8>]) -> Result<usize, Error> {
    let mut total = 0usize;
    for token in vocab {
        total = total.checked_add(token.len()).ok_or(Error::CountOverflow)?;
    }
    Ok(total)
}

/// Number of counting shards for `text`. Depends on length only.
fn shard_count(text: &str) -> usize {
    text.len().div_ceil(TARGET_SHARD_BYTES).max(1)
}

/// Split one shard with `pretokenizer` and count each distinct piece.
fn count_pieces(shard: &str, pretokenizer: Pretokenizer) -> Result<HashMap<&str, u64>, Error> {
    let mut counts: HashMap<&str, u64> = HashMap::new();
    let mut overflow = false;
    pretokenizer.for_each_piece(shard, |piece| {
        if overflow {
            return;
        }
        let slot = counts.entry(piece).or_insert(0);
        match slot.checked_add(1) {
            Some(next) => *slot = next,
            None => overflow = true,
        }
    });
    if overflow {
        return Err(Error::CountOverflow);
    }
    Ok(counts)
}

/// Split `text` with `pretokenizer`, count each distinct piece, and encode
/// each piece with `table`. Counting and encoding run across `threads` on
/// Rayon. `BTreeMap` keeps word order deterministic.
fn build_state(
    text: &str,
    pretokenizer: Pretokenizer,
    table: &MergeTable,
    threads: usize,
) -> Result<(Vec<Word>, Pairs), Error> {
    let shards = parallel::shard_at_newlines(text, shard_count(text));
    let counted = parallel::map(&shards, threads, |&shard| count_pieces(shard, pretokenizer));

    let mut frequencies: BTreeMap<&str, u64> = BTreeMap::new();
    for part in counted {
        for (piece, count) in part? {
            let slot = frequencies.entry(piece).or_insert(0);
            *slot = slot.checked_add(count).ok_or(Error::CountOverflow)?;
        }
    }

    let entries: Vec<(&str, u64)> = frequencies.into_iter().collect();
    let encoded = parallel::map_with_init(
        &entries,
        threads,
        Scratch::default,
        |scratch, &(piece, _)| {
            let mut ids = Vec::with_capacity(piece.len());
            table.encode_into(piece.as_bytes(), scratch, &mut ids);
            ids
        },
    );

    let mut words = Vec::with_capacity(entries.len());
    let mut pairs = Pairs::new();
    for ((_, freq), ids) in entries.into_iter().zip(encoded) {
        let word_idx = words.len();
        pairs.observe(word_idx, &ids, freq)?;
        words.push(Word { ids, freq });
    }
    pairs.refill();
    Ok((words, pairs))
}

fn pair_counts(ids: &[u32]) -> Result<HashMap<(u32, u32), u64>, Error> {
    let mut counts: HashMap<(u32, u32), u64> = HashMap::new();
    for window in ids.windows(2) {
        let count = counts.entry((window[0], window[1])).or_insert(0);
        *count = (*count).checked_add(1).ok_or(Error::CountOverflow)?;
    }
    Ok(counts)
}

fn apply_merge(ids: &[u32], left: u32, right: u32, new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut index = 0;
    while index < ids.len() {
        if index + 1 < ids.len() && ids[index] == left && ids[index + 1] == right {
            out.push(new_id);
            index += 2;
        } else {
            out.push(ids[index]);
            index += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{StopReason, Transition};
    use crate::model::{Bpe, Merge};
    use crate::pretokenize::Pretokenizer;
    use tok_core::limits::{MAX_TOKEN_BYTES, MAX_VOCAB_SIZE};
    use tok_core::{Error, Tokenizer};

    fn plain(text: &str, vocab_size: usize, specials: &[&str]) -> Bpe {
        let config = super::Config {
            vocab_size,
            special_tokens: specials,
            transition: Transition::Never,
            hidden: tok_core::HiddenPolicy::Reject,
            threads: 1,
        };
        Bpe::train_with(text, &config).unwrap().model
    }

    fn merge(left: u32, right: u32, id: u32) -> Merge {
        Merge { left, right, id }
    }

    #[test]
    fn first_merge_is_the_most_frequent_pair() {
        let model = plain("ab ab ab", 300, &[]);
        assert_eq!(model.merges()[0], merge(97, 98, 256));
        assert_eq!(model.token_bytes(256), Some(&b"ab"[..]));
        assert_eq!(model.encode("ab").unwrap(), vec![256]);
        assert_eq!(model.encode(" ab").unwrap(), vec![257]);
        assert_eq!(model.encode("ab ab").unwrap(), vec![256, 257]);
        assert_eq!(model.decode_to_string(&[256, 257]).unwrap(), "ab ab");
    }

    #[test]
    fn equal_frequencies_break_ties_by_token_id() {
        let model = plain("ab\nac", 300, &[]);
        assert_eq!(model.merges()[0], merge(97, 98, 256));
        assert_eq!(model.merges()[1], merge(97, 99, 257));
    }

    #[test]
    fn overlapping_run_merges_left_to_right() {
        let model = plain("aaaa", 258, &[]);
        assert_eq!(model.token_bytes(256), Some(&b"aa"[..]));
        assert_eq!(model.token_bytes(257), Some(&b"aaaa"[..]));
        assert_eq!(model.encode("aaaa").unwrap(), vec![257]);
        assert_eq!(model.encode("aaa").unwrap(), vec![256, u32::from(b'a')]);
    }

    #[test]
    fn specials_take_ids_before_merges() {
        let model = plain("aaaa", 259, &["<s>"]);
        assert_eq!(model.special_tokens()[0].content, "<s>");
        assert_eq!(model.special_tokens()[0].id, 256);
        assert_eq!(model.encode_with_specials("<s>").unwrap(), vec![256]);
        assert_eq!(model.encode("aaaa").unwrap(), vec![258]);
        assert_eq!(model.decode_to_string(&[258, 256]).unwrap(), "aaaa<s>");
    }

    #[test]
    fn training_is_deterministic() {
        let text = "low low low lower newest widest";
        let left = Bpe::train(text, 400, &["<e>"]).unwrap();
        let right = Bpe::train(text, 400, &["<e>"]).unwrap();
        assert_eq!(left, right);
    }

    #[test]
    fn empty_corpus_learns_nothing() {
        let trained = Bpe::train_detailed("", 300, &[]).unwrap();
        assert_eq!(trained.stop, StopReason::NoPairsRemaining);
        assert_eq!(trained.model.vocab_size(), 256);
        assert!(trained.model.merges().is_empty());
        assert_eq!(trained.model.encode("Z").unwrap(), vec![u32::from(b'Z')]);
    }

    #[test]
    fn exact_vocab_request_is_reached_when_pairs_remain() {
        let trained = Bpe::train_detailed("ab ab ab", 257, &[]).unwrap();
        assert_eq!(trained.stop, StopReason::VocabSizeReached);
        assert_eq!(trained.model.vocab_size(), 257);
    }

    #[test]
    fn modern_default_uses_the_superword_pretokenizer() {
        let text = "the cat sat on the mat and the dog sat too ".repeat(20);
        let model = Bpe::train(&text, 500, &[]).unwrap();
        assert_eq!(model.pretokenizer(), Pretokenizer::Superword);
    }

    #[test]
    fn long_token_stops_on_the_byte_cap_and_still_round_trips() {
        let text = "a".repeat(MAX_TOKEN_BYTES * 2);
        let trained = Bpe::train_detailed(&text, MAX_VOCAB_SIZE, &[]).unwrap();
        assert_eq!(
            trained.stop,
            StopReason::MergeExceedsTokenLimit {
                bytes: MAX_TOKEN_BYTES * 2
            }
        );
        let ids = trained.model.encode(&text).unwrap();
        assert_eq!(trained.model.decode_to_string(&ids).unwrap(), text);
    }

    #[test]
    fn rejects_a_vocabulary_that_cannot_hold_the_base_tokens() {
        let error = Bpe::train("hi", 256, &["<e>"]).unwrap_err();
        assert!(matches!(
            error,
            Error::VocabTooSmall {
                minimum: 257,
                requested: 256
            }
        ));
    }

    #[test]
    fn hidden_characters_in_the_corpus_are_rejected_by_default() {
        let error = Bpe::train("a\u{200B}b", 300, &[]).unwrap_err();
        assert!(matches!(error, Error::HiddenCharacter { .. }));
    }

    #[test]
    fn sharding_does_not_change_pretokenization() {
        let line = "It's 2024 — “quotes”, a\nb!\n/x \n\tend\n";
        let text = line.repeat(20_000);
        for kind in [Pretokenizer::Subword, Pretokenizer::Superword] {
            let whole = kind.split(&text).unwrap();
            let shards = tok_core::parallel::shard_at_newlines(&text, 7);
            assert!(shards.len() > 1, "test text must shard");
            let mut joined = Vec::new();
            for shard in shards {
                joined.extend(kind.split(shard).unwrap());
            }
            assert_eq!(joined, whole, "{kind:?}");
        }
    }
}
