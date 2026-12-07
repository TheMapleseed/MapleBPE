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

use maplebpe_core::limits::{
    BYTE_VOCAB, MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
use maplebpe_core::special::validate_contents;
use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken, parallel};

use crate::merge::{IDENTITY_BYTE_IDS, MergeTable, Scratch};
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
    /// Whether space lookalikes are folded to U+0020 in the corpus and in
    /// every input the trained model encodes (see [`maplebpe_core::spaces`]).
    pub fold_spaces: bool,
    /// Worker threads for counting and encoding. `0` picks automatically.
    pub threads: usize,
}

impl<'a> Config<'a> {
    /// The recommended configuration: SuperBPE with [`Transition::Modern`],
    /// rejecting hidden characters, without space folding, with automatic
    /// threading.
    #[must_use]
    pub const fn new(vocab_size: usize, special_tokens: &'a [&'a str]) -> Self {
        Self {
            vocab_size,
            special_tokens,
            transition: Transition::Modern,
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

/// Pair counts, the words each pair may occur in, and a max-heap of candidates.
///
/// `index` may list a word that no longer holds the pair (re-targeting such a
/// word changes nothing); it never misses a word that does.
struct Pairs {
    stats: HashMap<(u32, u32), u64>,
    index: HashMap<(u32, u32), HashSet<usize>>,
    heap: BinaryHeap<Cand>,
    /// Pairs refused by the `blocked` test. Pair bytes never change, so they
    /// stay refused and are kept out of the heap.
    blocked: HashSet<(u32, u32)>,
}

impl Pairs {
    fn new() -> Self {
        Self {
            stats: HashMap::new(),
            index: HashMap::new(),
            heap: BinaryHeap::new(),
            blocked: HashSet::new(),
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
            if !self.blocked.contains(&(left, right)) {
                self.heap.push(Cand { count, left, right });
            }
        }
    }

    /// Pop the best pair that is current and allowed.
    ///
    /// Every allowed pair in `stats` always has a heap entry with its current
    /// count. Stale entries are discarded. A pair rejected by `blocked` is
    /// remembered and never offered again: pair bytes never change, so it
    /// stays blocked.
    fn best_pair(&mut self, blocked: impl Fn((u32, u32)) -> bool) -> Option<(u32, u32)> {
        if self.stats.is_empty() {
            self.heap.clear();
            return None;
        }
        let live = self.stats.len().saturating_sub(self.blocked.len());
        if self.heap.len() > live.saturating_mul(4).max(64) {
            self.refill();
        }
        while let Some(cand) = self.heap.pop() {
            let pair = (cand.left, cand.right);
            if self.stats.get(&pair) != Some(&cand.count) || self.blocked.contains(&pair) {
                continue;
            }
            if blocked(pair) {
                self.blocked.insert(pair);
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

    /// Apply `merge` to `word` in place and update the pair counts.
    ///
    /// Only pairs next to a merged occurrence change, so the word is walked
    /// once and only those changes are recorded, rather than recounting every
    /// pair of the word before and after. Changes are measured against the
    /// word as already rewritten up to that point, so back-to-back occurrences
    /// (`a a a a` merging `a a`) are counted exactly once.
    fn retarget(&mut self, word: &mut Word, word_idx: usize, merge: Merge) -> Result<(), Error> {
        let Merge { left, right, id } = merge;
        let ids = &mut word.ids;
        let mut delta: HashMap<(u32, u32), i64> = HashMap::new();
        let mut bump = |pair: (u32, u32), by: i64| *delta.entry(pair).or_insert(0) += by;
        let (mut read, mut write) = (0usize, 0usize);
        while read < ids.len() {
            if read + 1 < ids.len() && ids[read] == left && ids[read + 1] == right {
                if let Some(&prev) = write.checked_sub(1).and_then(|at| ids.get(at)) {
                    bump((prev, left), -1);
                    bump((prev, id), 1);
                }
                bump((left, right), -1);
                if let Some(&next) = ids.get(read + 2) {
                    bump((right, next), -1);
                    bump((id, next), 1);
                }
                ids[write] = id;
                read += 2;
            } else {
                ids[write] = ids[read];
                read += 1;
            }
            write += 1;
        }
        ids.truncate(write);

        for (pair, change) in delta {
            if change == 0 {
                continue;
            }
            let weighted = change
                .unsigned_abs()
                .checked_mul(word.freq)
                .ok_or(Error::CountOverflow)?;
            if change > 0 {
                self.apply_change(pair, 0, weighted, word_idx, true)?;
            } else {
                self.apply_change(pair, weighted, 0, word_idx, false)?;
            }
        }
        Ok(())
    }

    fn apply_change(
        &mut self,
        pair: (u32, u32),
        before_w: u64,
        after_w: u64,
        word_idx: usize,
        gained: bool,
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
        if !self.blocked.contains(&pair) {
            self.heap.push(Cand {
                count: next,
                left: pair.0,
                right: pair.1,
            });
        }
        if gained {
            self.index.entry(pair).or_default().insert(word_idx);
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
        let text = config.security().clean(text)?;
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
        if storage > MAX_VOCAB_STORAGE {
            return Err(Error::Model(format!(
                "token storage exceeds {MAX_VOCAB_STORAGE} bytes"
            )));
        }
        let mut merges: Vec<Merge> = Vec::new();
        let mut pretokenizer = Pretokenizer::Subword;
        // With no room for merges, skip splitting and counting the corpus.
        let (mut words, mut pairs) = if vocab.len() >= vocab_size {
            (Vec::new(), Pairs::new())
        } else {
            build_state(&text, pretokenizer, &MergeTable::identity(), threads)?
        };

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

        let mut special_out = Vec::with_capacity(specials.len());
        for (index, content) in specials.into_iter().enumerate() {
            let id = u32::try_from(BYTE_VOCAB + index)
                .map_err(|_| Error::Internal("special id did not fit in u32"))?;
            special_out.push(SpecialToken { id, content });
        }
        let model = Bpe::from_parts_with_threads(
            Parts {
                tokens: vocab.into_iter().map(Some).collect(),
                byte_ids: IDENTITY_BYTE_IDS,
                specials: special_out,
                merges,
                pretokenizer,
                security: config.security(),
            },
            threads,
        )?;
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
        IDENTITY_BYTE_IDS,
        merges.iter().map(|m| (m.left, m.right, m.id)),
    )?;
    build_state(text, Pretokenizer::Superword, &table, threads)
}

/// A pair is blocked when its merged token would span more than
/// [`MAX_SUPERWORD_WORDS`] words.
///
/// A word is a maximal run of non-whitespace characters, using Unicode
/// whitespace (so no-break and ideographic spaces separate words too). The
/// two halves are joined before decoding, so a character split across them
/// is still recognized; bytes that are not valid UTF-8 count as word text.
fn superword_too_long(vocab: &[Vec<u8>], (left, right): (u32, u32)) -> bool {
    let (Some(left), Some(right)) = (vocab.get(left as usize), vocab.get(right as usize)) else {
        return true;
    };
    let mut joined = Vec::with_capacity(left.len() + right.len());
    joined.extend_from_slice(left);
    joined.extend_from_slice(right);
    let mut words = 0usize;
    let mut in_word = false;
    for ch in String::from_utf8_lossy(&joined).chars() {
        let space = ch.is_whitespace();
        if !space && !in_word {
            words += 1;
            if words > MAX_SUPERWORD_WORDS {
                return true;
            }
        }
        in_word = !space;
    }
    false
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
        |scratch, &(piece, _)| -> Result<Vec<u32>, Error> {
            let mut ids = Vec::with_capacity(piece.len());
            table.encode_into(piece.as_bytes(), scratch, &mut ids);
            // The scratch is limited only by what the merge engine can
            // address; a piece beyond that must not be silently dropped.
            scratch.check_not_oversized()?;
            Ok(ids)
        },
    );

    let mut words = Vec::with_capacity(entries.len());
    let mut pairs = Pairs::new();
    for ((_, freq), ids) in entries.into_iter().zip(encoded) {
        let ids = ids?;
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

#[cfg(test)]
mod tests {
    use super::{Pairs, StopReason, Transition, Word, pair_counts};
    use crate::model::{Bpe, Merge};
    use crate::pretokenize::Pretokenizer;
    use maplebpe_core::limits::{MAX_TOKEN_BYTES, MAX_VOCAB_SIZE};
    use maplebpe_core::{Error, Tokenizer};

    fn plain(text: &str, vocab_size: usize, specials: &[&str]) -> Bpe {
        let config = super::Config {
            vocab_size,
            special_tokens: specials,
            transition: Transition::Never,
            threads: 1,
            ..super::Config::new(vocab_size, specials)
        };
        Bpe::train_with(text, &config).unwrap().model
    }

    fn merge(left: u32, right: u32, id: u32) -> Merge {
        Merge { left, right, id }
    }

    /// Reference: merge left to right into a new vector.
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

    #[test]
    fn incremental_retarget_matches_a_full_recount() {
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        for _ in 0..2000 {
            let mut ids = Vec::new();
            for _ in 0..(state % 24) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ids.push((state % 3) as u32);
            }
            let (left, right) = ((state % 2) as u32, ((state >> 8) % 3) as u32);
            let freq = 1 + state % 5;
            let mut pairs = Pairs::new();
            pairs.observe(0, &ids, freq).unwrap();
            let mut word = Word {
                ids: ids.clone(),
                freq,
            };
            pairs.retarget(&mut word, 0, merge(left, right, 9)).unwrap();

            let expected_ids = apply_merge(&ids, left, right, 9);
            assert_eq!(word.ids, expected_ids, "{ids:?} merging ({left}, {right})");
            let mut expected = Pairs::new();
            expected.observe(0, &expected_ids, freq).unwrap();
            assert_eq!(
                pairs.stats, expected.stats,
                "{ids:?} merging ({left}, {right})"
            );
            for pair in pair_counts(&expected_ids).unwrap().keys() {
                assert!(pairs.index[pair].contains(&0), "index misses {pair:?}");
            }
        }
    }

    #[test]
    fn superword_limit_counts_unicode_spaces_as_word_breaks() {
        let vocab = vec![
            "a\u{00A0}b\u{00A0}c".as_bytes().to_vec(),
            "\u{00A0}d\u{00A0}e".as_bytes().to_vec(),
            b" a b".to_vec(),
            b" c d".to_vec(),
        ];
        assert!(super::superword_too_long(&vocab, (0, 1)), "five words");
        assert!(!super::superword_too_long(&vocab, (2, 3)), "four words");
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
            let shards = maplebpe_core::parallel::shard_at_newlines(&text, 7);
            assert!(shards.len() > 1, "test text must shard");
            let mut joined = Vec::new();
            for shard in shards {
                joined.extend(kind.split(shard).unwrap());
            }
            assert_eq!(joined, whole, "{kind:?}");
        }
    }
}
