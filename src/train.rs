//! Vocabulary training.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::error::Error;
use crate::limits::{
    BYTE_VOCAB, MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
use crate::model::Bpe;
use crate::pretokenize::pretokenize;

/// Why training stopped adding merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The vocabulary reached the requested size.
    VocabSizeReached,
    /// Every adjacent pair in the corpus has already been merged.
    NoPairsRemaining,
    /// The next merge would build a token longer than [`MAX_TOKEN_BYTES`](crate::MAX_TOKEN_BYTES).
    MergeExceedsTokenLimit {
        /// Length the rejected token would have had.
        bytes: usize,
    },
    /// The next merge would push stored token bytes past [`MAX_VOCAB_STORAGE`](crate::MAX_VOCAB_STORAGE).
    VocabStorageLimit,
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StopReason::VocabSizeReached => write!(f, "requested vocabulary size reached"),
            StopReason::NoPairsRemaining => write!(f, "no pairs left to merge"),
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

/// Heap order is frequency, then the smaller left id, then the smaller right id.
///
/// `BinaryHeap` pops the greatest value, so the id comparisons are reversed:
/// a smaller id outranks a larger id when frequencies match. That tie break
/// does not depend on hash-map iteration order.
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

#[derive(Clone, Copy)]
struct Merge {
    left: u32,
    right: u32,
    new_id: u32,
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

    fn best_pair(&mut self) -> Option<(u32, u32)> {
        if self.stats.is_empty() {
            self.heap.clear();
            return None;
        }
        if self.heap.is_empty() || self.heap.len() > self.stats.len().saturating_mul(4).max(64) {
            self.refill();
        }
        loop {
            let Some(cand) = self.heap.pop() else {
                self.refill();
                let cand = self.heap.pop()?;
                if self.stats.get(&(cand.left, cand.right)) == Some(&cand.count) {
                    return Some((cand.left, cand.right));
                }
                continue;
            };
            if self.stats.get(&(cand.left, cand.right)) == Some(&cand.count) {
                return Some((cand.left, cand.right));
            }
        }
    }

    fn affected(&self, pair: (u32, u32)) -> Vec<usize> {
        self.index
            .get(&pair)
            .map(|words| words.iter().copied().collect())
            .unwrap_or_default()
    }

    fn retarget(&mut self, word: &mut Word, word_idx: usize, merge: Merge) -> Result<(), Error> {
        let old_counts = pair_counts(&word.ids)?;
        let new_ids = apply_merge(&word.ids, merge.left, merge.right, merge.new_id);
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
    /// Train on `text`.
    ///
    /// `vocab_size` includes the 256 byte tokens and every special token.
    /// Special tokens are never produced by a merge. Training is deterministic:
    /// equal pair frequencies resolve to the smaller left token id, then the
    /// smaller right token id.
    ///
    /// The returned model may be smaller than `vocab_size` when the corpus
    /// runs out of pairs, or when the next merge would break a size limit.
    /// Use [`train_detailed`](Self::train_detailed) to read that reason.
    pub fn train(text: &str, vocab_size: usize, special_tokens: &[&str]) -> Result<Self, Error> {
        Ok(Self::train_detailed(text, vocab_size, special_tokens)?.model)
    }

    /// Train and report why merging stopped.
    pub fn train_detailed(
        text: &str,
        vocab_size: usize,
        special_tokens: &[&str],
    ) -> Result<Training, Error> {
        let specials = validate(vocab_size, special_tokens)?;
        let (mut words, mut pairs) = collect_words(text)?;

        let mut vocab = byte_vocab();
        for special in &specials {
            vocab.push(special.as_bytes().to_vec());
        }
        let mut storage = stored_bytes(&vocab)?;
        let mut merge_order = Vec::new();

        let stop = loop {
            if vocab.len() >= vocab_size {
                break StopReason::VocabSizeReached;
            }
            let Some((left, right)) = pairs.best_pair() else {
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
                new_id,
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
            merge_order.push((left, right));
        };

        let model = Bpe::from_parts(vocab, merge_order, specials)?;
        Ok(Training { model, stop })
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

    let mut specials = Vec::with_capacity(special_tokens.len());
    let mut seen = HashSet::with_capacity(special_tokens.len());
    for token in special_tokens {
        if token.is_empty() {
            return Err(Error::EmptySpecialToken);
        }
        if token.len() > MAX_TOKEN_BYTES {
            return Err(Error::SpecialTokenTooLong {
                len: token.len(),
                maximum: MAX_TOKEN_BYTES,
            });
        }
        if !seen.insert(*token) {
            return Err(Error::DuplicateSpecialToken((*token).to_owned()));
        }
        specials.push((*token).to_owned());
    }
    Ok(specials)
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

fn collect_words(text: &str) -> Result<(Vec<Word>, Pairs), Error> {
    let mut frequencies: HashMap<Vec<u32>, u64> = HashMap::new();
    for piece in pretokenize(text) {
        let ids: Vec<u32> = piece.bytes().map(u32::from).collect();
        let count = frequencies.entry(ids).or_insert(0);
        *count = (*count).checked_add(1).ok_or(Error::CountOverflow)?;
    }

    let mut words = Vec::with_capacity(frequencies.len());
    let mut pairs = Pairs::new();
    for (ids, freq) in frequencies {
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
    use super::StopReason;
    use crate::Bpe;
    use crate::limits::{MAX_TOKEN_BYTES, MAX_VOCAB_SIZE};

    #[test]
    fn first_merge_is_the_most_frequent_pair() {
        let model = Bpe::train("ab ab ab", 300, &[]).unwrap();
        assert_eq!(model.merges()[0], (u32::from(b'a'), u32::from(b'b')));
        assert_eq!(model.token(256), Some(&b"ab"[..]));
        assert_eq!(model.encode("ab"), vec![256]);
        assert_eq!(model.encode(" ab"), vec![257]);
        assert_eq!(model.encode("ab ab"), vec![256, 257]);
        assert_eq!(model.decode_to_string(&[256, 257]).unwrap(), "ab ab");
    }

    #[test]
    fn equal_frequencies_break_ties_by_token_id() {
        let model = Bpe::train("ab\nac", 300, &[]).unwrap();
        assert_eq!(model.merges()[0], (u32::from(b'a'), u32::from(b'b')));
        assert_eq!(model.merges()[1], (u32::from(b'a'), u32::from(b'c')));
    }

    #[test]
    fn overlapping_run_merges_left_to_right() {
        let model = Bpe::train("aaaa", 258, &[]).unwrap();
        assert_eq!(model.token(256), Some(&b"aa"[..]));
        assert_eq!(model.token(257), Some(&b"aaaa"[..]));
        assert_eq!(model.encode("aaaa"), vec![257]);
        assert_eq!(model.encode("aaa"), vec![256, u32::from(b'a')]);
    }

    #[test]
    fn specials_take_ids_before_merges() {
        let model = Bpe::train("aaaa", 259, &["<s>"]).unwrap();
        assert_eq!(model.special_tokens(), &["<s>".to_owned()]);
        assert_eq!(model.encode("<s>"), vec![256]);
        assert_eq!(model.encode("aaaa"), vec![258]);
        assert_eq!(model.decode_to_string(&[258, 256]).unwrap(), "aaaa<s>");
    }

    #[test]
    fn training_is_deterministic() {
        let left = Bpe::train("low low low lower newest widest", 400, &["<e>"]).unwrap();
        let right = Bpe::train("low low low lower newest widest", 400, &["<e>"]).unwrap();
        assert_eq!(left, right);
    }

    #[test]
    fn empty_corpus_learns_nothing() {
        let trained = Bpe::train_detailed("", 300, &[]).unwrap();
        assert_eq!(trained.stop, StopReason::NoPairsRemaining);
        assert_eq!(trained.model.vocab_size(), 256);
        assert!(trained.model.merges().is_empty());
        assert_eq!(trained.model.encode("Z"), vec![u32::from(b'Z')]);
    }

    #[test]
    fn exact_vocab_request_is_reached_when_pairs_remain() {
        let trained = Bpe::train_detailed("ab ab ab", 257, &[]).unwrap();
        assert_eq!(trained.stop, StopReason::VocabSizeReached);
        assert_eq!(trained.model.vocab_size(), 257);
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
        assert_eq!(
            trained
                .model
                .decode_to_string(&trained.model.encode(&text))
                .unwrap(),
            text
        );
    }

    #[test]
    fn rejects_a_vocabulary_that_cannot_hold_the_base_tokens() {
        let error = Bpe::train("hi", 256, &["<e>"]).unwrap_err();
        assert!(matches!(
            error,
            crate::Error::VocabTooSmall {
                minimum: 257,
                requested: 256
            }
        ));
    }
}
