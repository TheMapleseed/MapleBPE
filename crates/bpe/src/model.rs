//! The byte-level BPE tokenizer: a validated model with encode and decode.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};

use maplebpe_core::error::preview;
use maplebpe_core::limits::{
    BYTE_VOCAB, MAX_PIECE_BYTES, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
use maplebpe_core::special::{CleanSegment, clean_segments, validate_contents};
use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken, Tokenizer, parallel};

use crate::merge::{MergeTable, STACK_LIMIT, Scratch, hash_bytes, short_eq};
use crate::pretokenize::Pretokenizer;

/// Shards and documents at or above this size use the 24 KiB stack-resident
/// zero-copy [`DocSlot`] cache; smaller slices use the persistent per-thread
/// [`InlineSlot`] cache without stack-zeroing cost.
const DOC_CACHE_MIN_BYTES: usize = 8 * 1024;
/// Power-of-two slot count for [`DocSlot`] (`1024 * 24 = 24 KiB`, L1-resident).
const DOC_CACHE_LEN: usize = 1024;

/// Power-of-two slot count for the per-worker multi-token cache (`1024 * 52 = 52 KiB`).
const BATCH_CACHE_LEN: usize = 1024;
const INLINE_BYTES: usize = 24;
const INLINE_IDS: usize = 6;

/// Batch items at or above this size are sharded across workers when cores are free.
const LARGE_BATCH_ITEM_BYTES: usize = 64 * 1024;

/// Process-unique identifier assigned to each constructed [`Bpe`] merge table,
/// so thread-local worker caches stay warm across splits and calls on the same
/// model while resetting cleanly when switched to another model.
static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

/// One merge: adjacent tokens `left` and `right` become token `id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Merge {
    /// Id of the left token.
    pub left: u32,
    /// Id of the right token.
    pub right: u32,
    /// Id of the merged token.
    pub id: u32,
}

/// Everything a [`Bpe`] is made of. Use [`Bpe::from_parts`] to validate it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts {
    /// Bytes of every token, indexed by id. `None` marks an undefined id.
    pub tokens: Vec<Option<Vec<u8>>>,
    /// Id of each single-byte token.
    pub byte_ids: [u32; 256],
    /// Special tokens.
    pub specials: Vec<SpecialToken>,
    /// Merges in priority order.
    pub merges: Vec<Merge>,
    /// How text is split before merging.
    pub pretokenizer: Pretokenizer,
    /// Security settings.
    pub security: Security,
}

/// A validated byte-level BPE tokenizer.
///
/// Token ids need not be contiguous, so a tokenizer imported from tiktoken or
/// Hugging Face keeps the ids its vocabulary assigned. Merge priority is the
/// order of [`merges`](Self::merges).
#[derive(Clone)]
pub struct Bpe {
    model_id: u64,
    tokens: Vec<Option<Vec<u8>>>,
    specials: Vec<SpecialToken>,
    merges: Vec<Merge>,
    table: MergeTable,
    pretokenizer: Pretokenizer,
    security: Security,
    vocab_size: usize,
}

impl PartialEq for Bpe {
    fn eq(&self, other: &Self) -> bool {
        self.vocab_size == other.vocab_size
            && self.pretokenizer == other.pretokenizer
            && self.security == other.security
            && self.specials == other.specials
            && self.merges == other.merges
            && self.tokens == other.tokens
            && self.table == other.table
    }
}

impl Eq for Bpe {}

impl fmt::Debug for Bpe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bpe")
            .field("vocab_size", &self.vocab_size)
            .field("merges", &self.merges.len())
            .field("specials", &self.specials.len())
            .field("pretokenizer", &self.pretokenizer)
            .field("security", &self.security)
            .finish()
    }
}

/// Direct-mapped zero-copy cache entry for multi-token pieces inside a large shard.
#[derive(Clone, Copy)]
struct DocSlot<'a> {
    piece: &'a [u8],
    start: u32,
    len: u16,
}

impl DocSlot<'_> {
    const EMPTY: Self = Self {
        piece: &[],
        start: 0,
        len: 0,
    };
}

/// Owned inline cache entry reused across shards, splits, and calls on a worker thread.
#[derive(Clone, Copy)]
struct InlineSlot {
    byte_len: u8,
    id_len: u8,
    bytes: [u8; INLINE_BYTES],
    ids: [u32; INLINE_IDS],
}

impl InlineSlot {
    const EMPTY: Self = Self {
        byte_len: 0,
        id_len: 0,
        bytes: [0; INLINE_BYTES],
        ids: [0; INLINE_IDS],
    };
}

/// Per-thread state reused across Rayon work-stealing splits and across calls.
struct BatchWorker {
    model_id: u64,
    scratch: Scratch,
    /// Exactly [`BATCH_CACHE_LEN`] slots, indexed by a masked hash.
    slots: Box<[InlineSlot]>,
}

impl BatchWorker {
    fn new() -> Self {
        Self {
            model_id: 0,
            scratch: Scratch::with_limit(MAX_PIECE_BYTES),
            slots: vec![InlineSlot::EMPTY; BATCH_CACHE_LEN].into_boxed_slice(),
        }
    }

    #[inline]
    fn prepare(&mut self, model_id: u64) {
        if self.model_id != model_id {
            for slot in &mut self.slots {
                slot.byte_len = 0;
            }
            self.model_id = model_id;
        }
    }
}

thread_local! {
    static LOCAL_WORKER: Cell<Option<Box<BatchWorker>>> = const { Cell::new(None) };
}

/// RAII lease on the calling OS thread's [`BatchWorker`].
///
/// Acquiring takes the `Box<BatchWorker>` out of thread-local storage in a
/// single pointer swap (falling back to a fresh box only if re-entered), and
/// dropping returns it so stolen Rayon splits and subsequent calls inherit a
/// warm cache without re-allocating or re-zeroing 52 KiB.
struct WorkerGuard {
    worker: Option<Box<BatchWorker>>,
}

impl WorkerGuard {
    #[inline]
    fn acquire(model_id: u64) -> Self {
        // `try_with` rather than `with`: thread-locals are inaccessible while
        // the thread is being torn down, and a panic there would abort.
        let mut worker = LOCAL_WORKER
            .try_with(Cell::take)
            .ok()
            .flatten()
            .unwrap_or_else(|| Box::new(BatchWorker::new()));
        worker.prepare(model_id);
        Self {
            worker: Some(worker),
        }
    }
}

impl Deref for WorkerGuard {
    type Target = BatchWorker;

    #[inline]
    fn deref(&self) -> &Self::Target {
        // `self.worker` is `Some` for the entire lifetime until `Drop`.
        self.worker.as_deref().unwrap_or_else(|| unreachable!())
    }
}

impl DerefMut for WorkerGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.worker.as_deref_mut().unwrap_or_else(|| unreachable!())
    }
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            worker.scratch.trim();
            // If the thread-local is already destroyed, `worker` is dropped
            // with the closure instead of being returned to the cache.
            let _ = LOCAL_WORKER.try_with(|cell| {
                if cell.get_mut_or_keep_empty() {
                    cell.set(Some(worker));
                }
            });
        }
    }
}

trait CellSlotExt<T> {
    fn get_mut_or_keep_empty(&self) -> bool;
}

impl<T> CellSlotExt<Option<T>> for Cell<Option<T>> {
    #[inline]
    fn get_mut_or_keep_empty(&self) -> bool {
        match self.take() {
            Some(existing) => {
                self.set(Some(existing));
                false
            }
            None => true,
        }
    }
}

/// One unit of work for [`Bpe::encode_parallel`].
#[derive(Clone, Copy)]
enum Shard<'a> {
    Text(&'a str),
    Special(u32),
}

impl Bpe {
    /// Validate `parts` and build a tokenizer.
    ///
    /// Checks byte tokens, special tokens, and merges against the token table.
    /// Every defined token must be non-empty. Each merged token must equal the
    /// concatenation of its parents, and no merge may use a special token.
    /// Ids must be unique across bytes, specials, and merges. Every defined
    /// token must be reachable.
    pub fn from_parts(parts: Parts) -> Result<Self, Error> {
        Self::from_parts_with_threads(parts, 0)
    }

    /// [`from_parts`](Self::from_parts), verifying the fast-path vocabulary on
    /// up to `threads` workers (`0` uses every core).
    pub(crate) fn from_parts_with_threads(parts: Parts, threads: usize) -> Result<Self, Error> {
        let Parts {
            tokens,
            byte_ids,
            specials,
            merges,
            pretokenizer,
            security,
        } = parts;

        if tokens.len() > MAX_VOCAB_SIZE {
            return Err(Error::Model(format!(
                "vocabulary has {} ids; the maximum is {MAX_VOCAB_SIZE}",
                tokens.len()
            )));
        }
        let mut storage = 0usize;
        for token in tokens.iter().flatten() {
            if token.is_empty() {
                return Err(Error::Model("a defined token is empty".to_owned()));
            }
            if token.len() > MAX_TOKEN_BYTES {
                return Err(Error::Model(format!(
                    "a token is {} bytes; the maximum is {MAX_TOKEN_BYTES}",
                    token.len()
                )));
            }
            storage = storage
                .checked_add(token.len())
                .ok_or(Error::CountOverflow)?;
        }
        if storage > MAX_VOCAB_STORAGE {
            return Err(Error::Model(format!(
                "token storage exceeds {MAX_VOCAB_STORAGE} bytes"
            )));
        }

        let defined = |id: u32| tokens.get(id as usize).and_then(|token| token.as_deref());

        let mut byte_set = HashSet::with_capacity(BYTE_VOCAB);
        for (byte, &id) in byte_ids.iter().enumerate() {
            if defined(id) != Some(std::slice::from_ref(&(byte as u8))) {
                return Err(Error::Model(format!(
                    "byte {byte} is not defined as token {id}"
                )));
            }
            byte_set.insert(id);
        }
        if byte_set.len() != BYTE_VOCAB {
            return Err(Error::Model("two bytes share a token id".to_owned()));
        }

        let contents: Vec<&str> = specials.iter().map(|s| s.content.as_str()).collect();
        validate_contents(&contents)?;
        let mut special_ids = HashSet::with_capacity(specials.len());
        for special in &specials {
            if !special_ids.insert(special.id) || byte_set.contains(&special.id) {
                return Err(Error::Model(format!(
                    "special token id {} is used twice",
                    special.id
                )));
            }
            if defined(special.id) != Some(special.content.as_bytes()) {
                return Err(Error::Model(format!(
                    "special token {} is not defined as token {}",
                    preview(&special.content),
                    special.id
                )));
            }
        }

        let mut merge_ids = HashSet::with_capacity(merges.len());
        let mut pairs = HashSet::with_capacity(merges.len());
        let mut expected = Vec::new();
        for merge in &merges {
            if byte_set.contains(&merge.id)
                || special_ids.contains(&merge.id)
                || !merge_ids.insert(merge.id)
            {
                return Err(Error::Model(format!("merge id {} is used twice", merge.id)));
            }
            if special_ids.contains(&merge.left) || special_ids.contains(&merge.right) {
                return Err(Error::Model(format!(
                    "merge {} uses a special token, and special tokens are never merged",
                    merge.id
                )));
            }
            let (Some(left), Some(right)) = (defined(merge.left), defined(merge.right)) else {
                return Err(Error::Model(format!(
                    "merge {} uses an undefined token",
                    merge.id
                )));
            };
            expected.clear();
            expected.extend_from_slice(left);
            expected.extend_from_slice(right);
            if defined(merge.id) != Some(expected.as_slice()) {
                return Err(Error::Model(format!(
                    "token {} is not the concatenation of its parents",
                    merge.id
                )));
            }
            if !pairs.insert((merge.left, merge.right)) {
                return Err(Error::Model(format!(
                    "duplicate merge of tokens {} and {}",
                    merge.left, merge.right
                )));
            }
        }

        for (id, token) in tokens.iter().enumerate() {
            let id = u32::try_from(id).map_err(|_| Error::Internal("token id overflow"))?;
            if token.is_some()
                && !(byte_set.contains(&id) || special_ids.contains(&id) || merge_ids.contains(&id))
            {
                return Err(Error::Model(format!(
                    "token {id} is defined but unreachable"
                )));
            }
        }

        let mut table =
            MergeTable::build(byte_ids, merges.iter().map(|m| (m.left, m.right, m.id)))?;
        let merged_ids: Vec<u32> = merges.iter().map(|m| m.id).collect();
        table.populate_exact(&merged_ids, &tokens, threads);
        let vocab_size = tokens.iter().filter(|token| token.is_some()).count();
        Ok(Self {
            model_id: NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            tokens,
            specials,
            merges,
            table,
            pretokenizer,
            security,
            vocab_size,
        })
    }

    /// Fill in the bytes of every merged token from the base tokens and the merges.
    ///
    /// `base` holds the bytes of the byte and special tokens. Merges may appear
    /// in any order. Parents are resolved first, so a cycle, or a merge that uses
    /// an undefined token, is an error.
    pub fn derive_tokens(
        mut base: Vec<Option<Vec<u8>>>,
        merges: &[Merge],
    ) -> Result<Vec<Option<Vec<u8>>>, Error> {
        if base.len() > MAX_VOCAB_SIZE {
            return Err(Error::Model(format!(
                "vocabulary has {} ids; the maximum is {MAX_VOCAB_SIZE}",
                base.len()
            )));
        }
        let mut highest = base.len();
        for id in merges.iter().flat_map(|m| [m.left, m.right, m.id]) {
            let slot = usize::try_from(id)
                .ok()
                .filter(|&slot| slot < MAX_VOCAB_SIZE)
                .ok_or_else(|| {
                    Error::Model(format!(
                        "token id {id} is above the maximum {}",
                        MAX_VOCAB_SIZE - 1
                    ))
                })?;
            highest = highest.max(slot + 1);
        }
        base.resize(highest, None);

        let mut waiting: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut remaining = vec![0usize; merges.len()];
        let mut ready = VecDeque::new();
        for (index, merge) in merges.iter().enumerate() {
            for parent in [merge.left, merge.right] {
                if base[parent as usize].is_none() {
                    waiting.entry(parent).or_default().push(index);
                    remaining[index] += 1;
                }
            }
            if remaining[index] == 0 {
                ready.push_back(index);
            }
        }

        let mut storage = base
            .iter()
            .flatten()
            .try_fold(0usize, |total, token| total.checked_add(token.len()))
            .ok_or(Error::CountOverflow)?;
        let mut done = 0usize;
        while let Some(index) = ready.pop_front() {
            let merge = merges[index];
            if base[merge.id as usize].is_some() {
                return Err(Error::Model(format!("token {} is defined twice", merge.id)));
            }
            let (Some(left), Some(right)) = (
                base[merge.left as usize].as_deref(),
                base[merge.right as usize].as_deref(),
            ) else {
                return Err(Error::Internal("merge became ready before its parents"));
            };
            let length = left
                .len()
                .checked_add(right.len())
                .ok_or(Error::CountOverflow)?;
            if length > MAX_TOKEN_BYTES {
                return Err(Error::Model(format!(
                    "merge {} would be {length} bytes; the maximum is {MAX_TOKEN_BYTES}",
                    merge.id
                )));
            }
            storage = storage.checked_add(length).ok_or(Error::CountOverflow)?;
            if storage > MAX_VOCAB_STORAGE {
                return Err(Error::Model(format!(
                    "token storage exceeds {MAX_VOCAB_STORAGE} bytes"
                )));
            }
            let mut bytes = Vec::with_capacity(length);
            bytes.extend_from_slice(left);
            bytes.extend_from_slice(right);
            base[merge.id as usize] = Some(bytes);
            done += 1;
            if let Some(waiters) = waiting.remove(&merge.id) {
                for waiter in waiters {
                    remaining[waiter] -= 1;
                    if remaining[waiter] == 0 {
                        ready.push_back(waiter);
                    }
                }
            }
        }
        if done != merges.len() {
            return Err(Error::Model(
                "merges form a cycle or use an undefined token".to_owned(),
            ));
        }
        Ok(base)
    }

    /// Number of defined tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Merges in priority order.
    #[must_use]
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    /// Special tokens.
    #[must_use]
    pub fn special_tokens(&self) -> &[SpecialToken] {
        &self.specials
    }

    /// The pretokenizer this tokenizer splits text with.
    #[must_use]
    pub fn pretokenizer(&self) -> Pretokenizer {
        self.pretokenizer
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

    /// Id of the single-byte token for `byte`.
    #[must_use]
    pub fn byte_id(&self, byte: u8) -> u32 {
        self.table.byte_ids[usize::from(byte)]
    }

    /// Id of every single-byte token, indexed by byte value.
    #[must_use]
    pub fn byte_ids(&self) -> [u32; 256] {
        self.table.byte_ids
    }

    /// Every defined token as `(id, bytes)`, in id order.
    pub fn tokens(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.tokens.iter().enumerate().filter_map(|(id, token)| {
            token
                .as_deref()
                .map(|bytes| (u32::try_from(id).unwrap_or(u32::MAX), bytes))
        })
    }

    /// Encode the bytes of one pretoken with the merges, skipping
    /// pretokenization, special-token parsing, and the hidden-character check.
    ///
    /// This is for verifying imported vocabularies. Ordinary input should go
    /// through [`Tokenizer::encode`].
    ///
    /// Fails with [`Error::PieceTooLong`] only for a piece of about 4 GiB or
    /// more, which the merge engine cannot address; tokens are far shorter.
    pub fn encode_piece(&self, bytes: &[u8]) -> Result<Vec<u32>, Error> {
        self.table.encode(bytes)
    }

    /// Encode `text`, turning special-token strings into ids even when
    /// [`Security::parse_specials`] is off. Uses all available cores on large
    /// inputs.
    ///
    /// Use this only for text you control, such as a chat template. Input from
    /// users should go through [`Tokenizer::encode`].
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        self.encode_impl(text, true, 0, &mut out)?;
        Ok(out)
    }

    /// Encode a single document across up to `threads` Rayon workers (`0`
    /// uses every core), returning the exact same ids as [`Tokenizer::encode`].
    ///
    /// Large documents are split where no pretokenizer match can cross the
    /// cut: after a newline followed by a letter or digit for `Subword`,
    /// `Superword`, and `Cl100k` (falling back to word-space boundaries on
    /// single-line text for `Cl100k` and `Subword`), and before a space that
    /// follows an ASCII letter for `Gpt2`. With special-token parsing on, the
    /// text between specials is split the same way. Short inputs are encoded
    /// on the calling thread without Rayon dispatch overhead.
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
    ///
    /// Behaves exactly like [`Tokenizer::encode`] (hidden-character policy,
    /// special-token handling, and multithreaded sharding included), without
    /// allocating a fresh output vector per call.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Error> {
        self.encode_parallel_into(text, 0, out)
    }

    fn split_for_parallel<'a>(&self, piece: &'a str, parts: usize) -> Vec<&'a str> {
        match self.pretokenizer {
            Pretokenizer::Gpt2 => parallel::shard_at_word_spaces(piece, parts),
            Pretokenizer::Superword => parallel::shard_at_newlines(piece, parts),
            Pretokenizer::Cl100k | Pretokenizer::Subword => {
                let shards = parallel::shard_at_newlines(piece, parts);
                if shards.len() > 1 {
                    shards
                } else {
                    parallel::shard_at_word_spaces(piece, parts)
                }
            }
        }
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

        // Fast path: when no special tokens need scanning and hidden characters
        // are not stripped, shard first so each worker checks security, folds
        // spaces if enabled, and encodes its shard in a single cache-hot pass.
        if (!security.parse_specials || self.specials.is_empty())
            && security.hidden != HiddenPolicy::Strip
        {
            let workers = parallel::worker_count(threads, text.len());
            if workers > 1 && text.len() >= parallel::MIN_SHARD_BYTES {
                let raw_shards = self.split_for_parallel(text, workers.saturating_mul(4));
                if raw_shards.len() > 1 {
                    let mut indexed = Vec::with_capacity(raw_shards.len());
                    let mut base = 0usize;
                    for shard in raw_shards {
                        indexed.push((base, shard));
                        base += shard.len();
                    }
                    let encoded = parallel::map_with_init(
                        &indexed,
                        threads,
                        || WorkerGuard::acquire(self.model_id),
                        |worker, &(byte_base, shard)| -> Result<Vec<u32>, Error> {
                            let cleaned = security.clean_at(shard, byte_base)?;
                            let mut ids = Vec::with_capacity(cleaned.len() / 2);
                            self.encode_text_worker(&cleaned, worker, &mut ids)?;
                            Ok(ids)
                        },
                    );
                    let mut parts = Vec::with_capacity(encoded.len());
                    for result in encoded {
                        match result {
                            Ok(ids) => parts.push(ids),
                            Err(err) => {
                                out.clear();
                                return Err(err);
                            }
                        }
                    }
                    parallel::flatten_into(&parts, threads, out);
                    return Ok(());
                }
            }

            let cleaned = match security.clean(text) {
                Ok(cleaned) => cleaned,
                Err(err) => {
                    out.clear();
                    return Err(err);
                }
            };
            out.clear();
            out.reserve(cleaned.len() / 2);
            let mut worker = WorkerGuard::acquire(self.model_id);
            if let Err(err) = self.encode_text_worker(&cleaned, &mut worker, out) {
                out.clear();
                return Err(err);
            }
            return Ok(());
        }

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
        let part_budget = workers.saturating_mul(4);
        let mut shards = Vec::new();
        for segment in &segments {
            match segment {
                CleanSegment::Text(piece) if workers > 1 => {
                    shards.extend(
                        self.split_for_parallel(piece, part_budget)
                            .into_iter()
                            .map(Shard::Text),
                    );
                }
                CleanSegment::Text(piece) => shards.push(Shard::Text(piece)),
                CleanSegment::Special(id) => shards.push(Shard::Special(*id)),
            }
        }
        if workers <= 1 || shards.len() <= 1 {
            out.clear();
            out.reserve(text_len / 2);
            let mut worker = WorkerGuard::acquire(self.model_id);
            for &shard in &shards {
                if let Err(err) = self.encode_shard_worker(shard, &mut worker, out) {
                    out.clear();
                    return Err(err);
                }
            }
            return Ok(());
        }
        let encoded = parallel::map_with_init(
            &shards,
            threads,
            || WorkerGuard::acquire(self.model_id),
            |worker, &shard| -> Result<Vec<u32>, Error> {
                let mut ids = Vec::new();
                self.encode_shard_worker(shard, worker, &mut ids)?;
                Ok(ids)
            },
        );
        let mut parts = Vec::with_capacity(encoded.len());
        for result in encoded {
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

    fn encode_shard_worker(
        &self,
        shard: Shard<'_>,
        worker: &mut BatchWorker,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        match shard {
            Shard::Text(piece) => {
                ids.reserve(piece.len() / 2);
                self.encode_text_worker(piece, worker, ids)
            }
            Shard::Special(id) => {
                ids.push(id);
                Ok(())
            }
        }
    }

    /// Apply the security settings (hidden-character policy, space folding,
    /// and special-token parsing) to `text`, encoding each text segment with
    /// `encode_text` and appending each special id to `ids`.
    ///
    /// A rejected input appends nothing.
    fn encode_segments(
        &self,
        text: &str,
        parse_specials: bool,
        ids: &mut Vec<u32>,
        mut encode_text: impl FnMut(&str, &mut Vec<u32>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let security = Security {
            parse_specials,
            ..self.security
        };
        for segment in clean_segments(text, security, &self.specials)? {
            match segment {
                CleanSegment::Text(piece) => encode_text(&piece, ids)?,
                CleanSegment::Special(id) => ids.push(id),
            }
        }
        Ok(())
    }

    fn encode_with_worker(&self, text: &str, worker: &mut BatchWorker) -> Result<Vec<u32>, Error> {
        let mut out = Vec::with_capacity(text.len() / 3);
        self.encode_segments(
            text,
            self.security.parse_specials,
            &mut out,
            |piece, ids| self.encode_text_worker(piece, worker, ids),
        )?;
        Ok(out)
    }

    /// Encode already-checked `text`, appending to `out`.
    ///
    /// Fails with [`Error::PieceTooLong`] if one unbroken run of text is
    /// longer than [`MAX_PIECE_BYTES`](maplebpe_core::limits::MAX_PIECE_BYTES);
    /// `out` may then hold a partial result and the caller must discard it.
    fn encode_text_worker(
        &self,
        text: &str,
        worker: &mut BatchWorker,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        self.encode_text_pieces(text, worker, out);
        worker.scratch.check_not_oversized()
    }

    fn encode_text_pieces(&self, text: &str, worker: &mut BatchWorker, out: &mut Vec<u32>) {
        if text.len() >= DOC_CACHE_MIN_BYTES {
            self.encode_text_doc(text, &mut worker.scratch, out);
            return;
        }
        self.pretokenizer.for_each_piece(text, |piece| {
            let bytes = piece.as_bytes();
            if bytes.len() < 3 || bytes.len() > STACK_LIMIT {
                self.table.encode_into(bytes, &mut worker.scratch, out);
                return;
            }
            let h = hash_bytes(bytes);
            if let Some(id) = self.table.exact_get(bytes, h) {
                out.push(id);
                return;
            }
            if bytes.len() > INLINE_BYTES {
                self.table.encode_short(bytes, out);
                return;
            }
            let slot = &mut worker.slots[(h as usize) & (BATCH_CACHE_LEN - 1)];
            if usize::from(slot.byte_len) == bytes.len()
                && short_eq(&slot.bytes[..bytes.len()], bytes)
            {
                out.extend_from_slice(&slot.ids[..usize::from(slot.id_len)]);
                return;
            }
            let start = out.len();
            self.table.encode_short(bytes, out);
            let produced = out.len() - start;
            if produced > 0 && produced <= INLINE_IDS {
                slot.byte_len = bytes.len() as u8;
                slot.id_len = produced as u8;
                slot.bytes[..bytes.len()].copy_from_slice(bytes);
                slot.ids[..produced].copy_from_slice(&out[start..]);
            }
        });
    }

    fn encode_text_doc(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<u32>) {
        let mut cache = [DocSlot::EMPTY; DOC_CACHE_LEN];
        self.pretokenizer.for_each_piece(text, |piece| {
            let bytes = piece.as_bytes();
            if bytes.len() < 3 || bytes.len() > STACK_LIMIT {
                self.table.encode_into(bytes, scratch, out);
                return;
            }
            let h = hash_bytes(bytes);
            if let Some(id) = self.table.exact_get(bytes, h) {
                out.push(id);
                return;
            }
            let slot = &mut cache[(h as usize) & (DOC_CACHE_LEN - 1)];
            if slot.len > 0 && short_eq(slot.piece, bytes) {
                let start = slot.start as usize;
                let end = start + usize::from(slot.len);
                out.extend_from_within(start..end);
                return;
            }
            let start = out.len();
            self.table.encode_short(bytes, out);
            let produced = out.len() - start;
            if let (Ok(start_u32), Ok(len_u16)) = (u32::try_from(start), u16::try_from(produced))
                && len_u16 > 0
            {
                *slot = DocSlot {
                    piece: bytes,
                    start: start_u32,
                    len: len_u16,
                };
            }
        });
    }
}

impl Tokenizer for Bpe {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_parallel(text, 0)
    }

    fn encode_batch(&self, texts: &[&str], threads: usize) -> Vec<Result<Vec<u32>, Error>> {
        if texts.len() == 1 {
            return vec![self.encode_parallel(texts[0], threads)];
        }
        let workers = parallel::worker_count(threads, texts.len().max(1));
        let shard_large = texts.len() < workers.saturating_mul(2);
        parallel::map_with_init(
            texts,
            threads,
            || WorkerGuard::acquire(self.model_id),
            |worker, text| {
                if shard_large && text.len() >= LARGE_BATCH_ITEM_BYTES {
                    self.encode_parallel(text, threads)
                } else {
                    self.encode_with_worker(text, worker)
                }
            },
        )
    }

    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        self.decode_limited(ids, maplebpe_core::limits::MAX_DECODE_BYTES)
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

#[cfg(test)]
mod tests {
    use super::{Bpe, Merge, Parts};
    use crate::pretokenize::Pretokenizer;
    use maplebpe_core::{HiddenPolicy, Security, SpecialToken, Tokenizer};

    fn identity_bytes() -> Vec<Option<Vec<u8>>> {
        (0..=255u8).map(|b| Some(vec![b])).collect()
    }

    /// A tiny tokenizer: bytes, `ab` = 256, `abc` = 257 (built as `ab`+`c`).
    fn tiny(security: Security) -> Bpe {
        let mut tokens = identity_bytes();
        tokens.push(Some(b"ab".to_vec()));
        tokens.push(Some(b"abc".to_vec()));
        tokens.push(Some(b"<e>".to_vec()));
        let mut byte_ids = [0u32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = b as u32;
        }
        Bpe::from_parts(Parts {
            tokens,
            byte_ids,
            specials: vec![SpecialToken {
                id: 258,
                content: "<e>".to_owned(),
            }],
            merges: vec![
                Merge {
                    left: 97,
                    right: 98,
                    id: 256,
                },
                Merge {
                    left: 256,
                    right: 99,
                    id: 257,
                },
            ],
            pretokenizer: Pretokenizer::Subword,
            security,
        })
        .unwrap_or_else(|err| panic!("fixture must validate: {err}"))
    }

    #[test]
    fn merges_apply_in_priority_order() {
        let bpe = tiny(Security::default());
        assert_eq!(bpe.encode("abc").unwrap(), vec![257]);
        assert_eq!(bpe.decode_to_string(&[257]).unwrap(), "abc");
    }

    #[test]
    fn cached_and_parallel_encoding_match_piece_by_piece() {
        let line = "fn example() { let abc = ab + abc; }\n";
        let text = line.repeat(4000);
        let model = Bpe::train(&text, 320, &[]).unwrap();
        let expected = model.encode(&text).unwrap();
        for threads in [0, 1, 2, 8] {
            assert_eq!(
                model.encode_parallel(&text, threads).unwrap(),
                expected,
                "threads={threads}"
            );
        }
        let lines: Vec<&str> = text.lines().collect();
        let batch = model.encode_batch(&lines, 4);
        for (line_str, got) in lines.iter().zip(batch) {
            assert_eq!(got.unwrap(), model.encode(line_str).unwrap());
        }
    }

    #[test]
    fn special_text_is_literal_unless_parsing_is_enabled() {
        let literal = tiny(Security::default());
        assert!(!literal.encode("<e>").unwrap().contains(&258));
        let parsed = tiny(Security {
            hidden: HiddenPolicy::Reject,
            parse_specials: true,
            ..Security::default()
        });
        assert_eq!(parsed.encode("<e>").unwrap(), vec![258]);
        assert_eq!(literal.encode_with_specials("<e>").unwrap(), vec![258]);
    }

    #[test]
    fn hidden_characters_follow_the_policy() {
        let reject = tiny(Security::default());
        assert!(reject.encode("a\u{200B}b").is_err());
        let strip = tiny(Security {
            hidden: HiddenPolicy::Strip,
            ..Security::default()
        });
        assert_eq!(
            strip.encode("a\u{200B}b").unwrap(),
            strip.encode("ab").unwrap()
        );
    }

    #[test]
    fn space_folding_follows_the_setting() {
        let plain = tiny(Security::default());
        assert_ne!(
            plain.encode("a\u{A0}b").unwrap(),
            plain.encode("a b").unwrap()
        );
        let folding = tiny(Security {
            fold_spaces: true,
            ..Security::default()
        });
        for lookalike in ["\u{A0}", "\u{2009}", "\u{202F}", "\u{3000}"] {
            assert_eq!(
                folding.encode(&format!("a{lookalike}b")).unwrap(),
                folding.encode("a b").unwrap(),
                "{lookalike:?}"
            );
        }
        assert!(folding.encode("a\u{A0}\u{200B}b").is_err());
    }

    #[test]
    fn derive_tokens_resolves_out_of_order_merges() {
        let base: Vec<Option<Vec<u8>>> = identity_bytes();
        let merges = [
            Merge {
                left: 256,
                right: 99,
                id: 257,
            },
            Merge {
                left: 97,
                right: 98,
                id: 256,
            },
        ];
        let tokens = Bpe::derive_tokens(base, &merges).unwrap();
        assert_eq!(tokens[257].as_deref(), Some(&b"abc"[..]));
    }

    #[test]
    fn derive_tokens_rejects_cycles() {
        let merges = [Merge {
            left: 256,
            right: 97,
            id: 256,
        }];
        assert!(Bpe::derive_tokens(identity_bytes(), &merges).is_err());
    }

    #[test]
    fn derive_tokens_rejects_ids_at_the_top_of_the_range() {
        let merges = [Merge {
            left: 97,
            right: 98,
            id: u32::MAX,
        }];
        assert!(Bpe::derive_tokens(identity_bytes(), &merges).is_err());
    }

    fn parts_with(tokens: Vec<Option<Vec<u8>>>, merges: Vec<Merge>) -> Parts {
        let mut byte_ids = [0u32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = b as u32;
        }
        Parts {
            tokens,
            byte_ids,
            specials: vec![SpecialToken {
                id: 256,
                content: "<e>".to_owned(),
            }],
            merges,
            pretokenizer: Pretokenizer::Subword,
            security: Security::default(),
        }
    }

    #[test]
    fn from_parts_rejects_merges_of_special_tokens_and_empty_tokens() {
        let mut tokens = identity_bytes();
        tokens.push(Some(b"<e>".to_vec()));
        tokens.push(Some(b"<e>a".to_vec()));
        let special_parent = Merge {
            left: 256,
            right: 97,
            id: 257,
        };
        let message = Bpe::from_parts(parts_with(tokens, vec![special_parent]))
            .unwrap_err()
            .to_string();
        assert!(message.contains("special"), "{message}");

        let mut tokens = identity_bytes();
        tokens.push(Some(b"<e>".to_vec()));
        tokens.push(Some(Vec::new()));
        let empty = Merge {
            left: 257,
            right: 257,
            id: 257,
        };
        let message = Bpe::from_parts(parts_with(tokens, vec![empty]))
            .unwrap_err()
            .to_string();
        assert!(message.contains("empty"), "{message}");
    }

    #[test]
    fn with_security_overrides_the_loaded_policy() {
        let relaxed = tiny(Security {
            hidden: HiddenPolicy::Allow,
            parse_specials: true,
            ..Security::default()
        });
        assert!(relaxed.encode("a\u{200B}").is_ok());
        let enforced = relaxed.with_security(Security::default());
        assert!(enforced.encode("a\u{200B}").is_err());
        assert!(!enforced.encode("<e>").unwrap().contains(&258));
    }

    #[test]
    fn stripping_never_forms_a_special_token() {
        let strip = tiny(Security {
            hidden: HiddenPolicy::Strip,
            parse_specials: true,
            ..Security::default()
        });
        assert_eq!(strip.encode("<e>").unwrap(), vec![258]);
        let smuggled = strip.encode("<\u{200B}e>").unwrap();
        assert!(!smuggled.contains(&258), "{smuggled:?}");
        assert_eq!(strip.decode_to_string(&smuggled).unwrap(), "<e>");
    }

    /// `model` rebuilt with a different pretokenizer.
    fn with_pretokenizer(model: &Bpe, pretokenizer: Pretokenizer) -> Bpe {
        let mut tokens = vec![None; model.tokens().count()];
        for (id, bytes) in model.tokens() {
            tokens[id as usize] = Some(bytes.to_vec());
        }
        Bpe::from_parts(Parts {
            tokens,
            byte_ids: model.byte_ids(),
            specials: model.special_tokens().to_vec(),
            merges: model.merges().to_vec(),
            pretokenizer,
            security: model.security(),
        })
        .unwrap()
    }

    #[test]
    fn an_unbroken_run_beyond_the_piece_limit_is_refused_on_every_path() {
        use maplebpe_core::Error;
        use maplebpe_core::limits::MAX_PIECE_BYTES;

        let huge = "a".repeat(MAX_PIECE_BYTES + 1);
        let is_refused = |result: &Result<Vec<u32>, Error>| matches!(result, Err(Error::PieceTooLong { maximum }) if *maximum == MAX_PIECE_BYTES);

        let plain = tiny(Security::default());
        assert!(is_refused(&plain.encode(&huge)));
        assert!(is_refused(&plain.encode_parallel(&huge, 1)));
        assert!(is_refused(&plain.encode_parallel(&huge, 4)));
        assert!(is_refused(&plain.encode_with_specials(&huge)));
        let batch = plain.encode_batch(&[huge.as_str(), "abc", huge.as_str()], 2);
        assert!(is_refused(&batch[0]));
        assert_eq!(batch[1].as_ref().unwrap(), &vec![257]);
        assert!(is_refused(&batch[2]));

        // The segment paths (special-token parsing, hidden-character
        // stripping) are limited the same way.
        let parsing = tiny(Security {
            parse_specials: true,
            ..Security::default()
        });
        assert!(is_refused(&parsing.encode(&format!("<e>{huge}"))));
        let stripping = tiny(Security {
            hidden: HiddenPolicy::Strip,
            ..Security::default()
        });
        assert!(is_refused(&stripping.encode(&huge)));

        // Refusing leaves nothing behind: the buffer is empty, and the same
        // thread encodes ordinary text correctly straight afterwards.
        let mut out = vec![9, 9];
        assert!(plain.encode_into(&huge, &mut out).is_err());
        assert!(out.is_empty());
        assert_eq!(plain.encode("abc").unwrap(), vec![257]);
        assert_eq!(
            plain.encode_parallel("abc abc", 4).unwrap(),
            vec![257, 32, 257]
        );
    }

    #[test]
    fn encode_into_leaves_the_buffer_empty_on_error() {
        let model = tiny(Security::default());
        let mut out = vec![1, 2, 3];
        assert!(model.encode_into("a\u{200B}", &mut out).is_err());
        assert!(out.is_empty());
        model.encode_into("abc", &mut out).unwrap();
        assert_eq!(out, vec![257]);
    }

    #[test]
    fn parallel_encoding_matches_for_every_pretokenizer_and_with_specials() {
        let line = "Hello World, it's 2026! naïve café\tlet  x = ab+abc;  <e> 你好 \u{00A0}end\n";
        let text = line.repeat(6000);
        let single_line =
            "Hello World, it's 2026! naïve café let x = ab+abc; <e> 你好 end ".repeat(6000);
        let trained = Bpe::train(&text, 400, &["<e>"]).unwrap();
        for pretokenizer in Pretokenizer::ALL {
            let rebuilt = with_pretokenizer(&trained, pretokenizer);
            for sample in [&text, &single_line] {
                for parse_specials in [false, true] {
                    for hidden in [HiddenPolicy::Reject, HiddenPolicy::Strip] {
                        for fold_spaces in [false, true] {
                            let model = rebuilt.clone().with_security(Security {
                                hidden,
                                parse_specials,
                                fold_spaces,
                            });
                            let expected = model.encode_parallel(sample, 1).unwrap();
                            assert_eq!(model.encode(sample).unwrap(), expected);
                            let mut reused = vec![999u32; 32];
                            model.encode_into(sample, &mut reused).unwrap();
                            assert_eq!(reused, expected);
                            for threads in [0, 1, 3, 8] {
                                assert_eq!(
                                    model.encode_parallel(sample, threads).unwrap(),
                                    expected,
                                    "{pretokenizer:?} specials={parse_specials} {hidden:?} \
                                     fold={fold_spaces} threads={threads}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The parallel fast path checks each shard on its own. That is only
    /// sound because every cut follows an ASCII character, which ends any run
    /// of combining marks; this pins the result to the single-thread check
    /// for hidden characters and mark stacks placed right at every cut.
    #[test]
    fn parallel_checks_match_the_single_thread_checks_next_to_every_cut() {
        let multi = "Hello World, it's 2026! naïve café\tlet x = ab;\n".repeat(1800);
        let single = "Hello World, it's 2026! naïve café let x = ab; ".repeat(1800);
        let stack = "\u{301}".repeat(maplebpe_core::hidden::MAX_COMBINING_MARKS + 1);
        let trained = Bpe::train("Hello World, it's 2026! naïve café ab;\n", 300, &[]).unwrap();
        for pretokenizer in Pretokenizer::ALL {
            let model = with_pretokenizer(&trained, pretokenizer);
            for sample in [&multi, &single] {
                let mut end = 0;
                let cuts: Vec<usize> = model
                    .split_for_parallel(sample, 32)
                    .iter()
                    .map(|shard| {
                        end += shard.len();
                        end
                    })
                    .collect();
                if pretokenizer == Pretokenizer::Superword && sample == &single {
                    // Superword shards only at newlines.
                    assert_eq!(cuts.len(), 1);
                    continue;
                }
                assert!(cuts.len() > 2, "{pretokenizer:?} did not shard");
                for &cut in &cuts[..cuts.len() - 1] {
                    for near in [cut - 1, cut] {
                        let at = (near..).find(|&i| sample.is_char_boundary(i)).unwrap();
                        for insert in [stack.as_str(), "\u{200B}"] {
                            let text = format!("{}{insert}{}", &sample[..at], &sample[at..]);
                            let sequential = model.encode_parallel(&text, 1).unwrap_err();
                            let parallel = model.encode_parallel(&text, 8).unwrap_err();
                            assert_eq!(
                                parallel.to_string(),
                                sequential.to_string(),
                                "{pretokenizer:?} cut={cut} at={at}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_rejection_reports_the_earliest_hidden_character_offset() {
        let chunk = "plain ascii line for sharding across workers\n".repeat(1200);
        let mut bad = String::new();
        bad.push_str(&chunk);
        let expected_offset = bad.len() + 5;
        bad.push_str("hello\u{200B}world\n");
        bad.push_str(&chunk);
        bad.push_str("later\u{202E}hidden\n");
        let model = Bpe::train("plain ascii line for sharding across workers\n", 300, &[]).unwrap();
        let mut out = vec![42u32; 16];
        let err = model.encode_into(&bad, &mut out).unwrap_err();
        assert!(out.is_empty());
        assert!(
            matches!(
                err,
                maplebpe_core::Error::HiddenCharacter {
                    codepoint: 0x200B,
                    byte_offset
                } if byte_offset == expected_offset
            ),
            "unexpected error: {err:?}"
        );
    }
}
