//! The byte-level BPE tokenizer: a validated model with encode and decode.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use tok_core::error::preview;
use tok_core::limits::{BYTE_VOCAB, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE};
use tok_core::special::{CleanSegment, clean_segments, validate_contents};
use tok_core::{Error, Security, SpecialToken, Tokenizer, parallel};

use crate::merge::{MergeTable, STACK_LIMIT, Scratch, hash_bytes, short_eq};
use crate::pretokenize::Pretokenizer;

/// Minimum text size before `encode` uses the multi-token piece cache, a
/// fixed array on the stack.
const DOC_CACHE_MIN_TEXT_BYTES: usize = 512;
/// Power-of-two slot count for the multi-token piece cache (`1024 * 24 = 24 KiB`, L1-resident).
const DOC_CACHE_LEN: usize = 1024;

/// Power-of-two slot count for the per-worker batch multi-token cache (`1024 * 52 = 52 KiB`).
const BATCH_CACHE_LEN: usize = 1024;
const INLINE_BYTES: usize = 24;
const INLINE_IDS: usize = 6;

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
#[derive(Clone, PartialEq, Eq)]
pub struct Bpe {
    tokens: Vec<Option<Vec<u8>>>,
    specials: Vec<SpecialToken>,
    merges: Vec<Merge>,
    table: MergeTable,
    pretokenizer: Pretokenizer,
    security: Security,
    vocab_size: usize,
}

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

/// Direct-mapped cache entry for multi-token pieces during document encoding.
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

/// Owned inline cache entry reused across items on one Rayon worker thread.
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

/// Per-worker state reused across `encode_batch` items on Rayon.
struct BatchWorker {
    scratch: Scratch,
    /// Exactly [`BATCH_CACHE_LEN`] slots, indexed by a masked hash.
    slots: Box<[InlineSlot]>,
}

impl BatchWorker {
    fn new() -> Self {
        Self {
            scratch: Scratch::default(),
            slots: vec![InlineSlot::EMPTY; BATCH_CACHE_LEN].into_boxed_slice(),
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
    #[must_use]
    pub fn encode_piece(&self, bytes: &[u8]) -> Vec<u32> {
        self.table.encode(bytes)
    }

    /// Encode `text`, turning special-token strings into ids even when
    /// [`Security::parse_specials`] is off.
    ///
    /// Use this only for text you control, such as a chat template. Input from
    /// users should go through [`Tokenizer::encode`].
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_impl(text, true)
    }

    /// Encode a single document across up to `threads` Rayon workers (`0`
    /// uses every core), returning the exact same ids as [`Tokenizer::encode`].
    ///
    /// Large documents are split where no pretokenizer match can cross the
    /// cut: after a newline followed by a letter or digit for `Subword`,
    /// `Superword`, and `Cl100k`, and before a space that follows a letter for
    /// `Gpt2`. With special-token parsing on, the text between specials is
    /// split the same way. Short inputs are encoded on the calling thread.
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Result<Vec<u32>, Error> {
        let segments = clean_segments(text, self.security, &self.specials)?;
        let text_len: usize = segments
            .iter()
            .map(|segment| match segment {
                CleanSegment::Text(piece) => piece.len(),
                CleanSegment::Special(_) => 0,
            })
            .sum();
        let workers = parallel::worker_count(threads, text_len);
        let parts = workers.saturating_mul(4);
        let mut shards = Vec::new();
        for segment in &segments {
            match segment {
                CleanSegment::Text(piece) if workers > 1 => {
                    let split = match self.pretokenizer {
                        Pretokenizer::Gpt2 => parallel::shard_at_word_spaces(piece, parts),
                        _ => parallel::shard_at_newlines(piece, parts),
                    };
                    shards.extend(split.into_iter().map(Shard::Text));
                }
                CleanSegment::Text(piece) => shards.push(Shard::Text(piece)),
                CleanSegment::Special(id) => shards.push(Shard::Special(*id)),
            }
        }
        if workers <= 1 || shards.len() <= 1 {
            let mut ids = Vec::with_capacity(text_len / 3);
            for shard in &shards {
                self.encode_shard(*shard, &mut ids);
            }
            return Ok(ids);
        }
        let encoded = parallel::map(&shards, threads, |&shard| {
            let mut ids = Vec::new();
            self.encode_shard(shard, &mut ids);
            ids
        });
        let total: usize = encoded.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for part in encoded {
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    fn encode_shard(&self, shard: Shard<'_>, ids: &mut Vec<u32>) {
        match shard {
            Shard::Text(piece) => {
                ids.reserve(piece.len() / 3);
                self.encode_text(piece, ids);
            }
            Shard::Special(id) => ids.push(id),
        }
    }

    fn encode_impl(&self, text: &str, parse_specials: bool) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_segments(text, parse_specials, &mut ids, |piece, out| {
            self.encode_text(piece, out);
        })?;
        Ok(ids)
    }

    /// Encode `text` into `out`, which is cleared first and whose capacity is
    /// reused. On error `out` is left empty.
    ///
    /// Behaves exactly like [`Tokenizer::encode`] (hidden-character policy and
    /// special-token handling included), but lets a caller encode many documents
    /// without allocating a new vector for each one.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Error> {
        out.clear();
        self.encode_segments(text, self.security.parse_specials, out, |piece, ids| {
            self.encode_text(piece, ids);
        })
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
        mut encode_text: impl FnMut(&str, &mut Vec<u32>),
    ) -> Result<(), Error> {
        let security = Security {
            parse_specials,
            ..self.security
        };
        for segment in clean_segments(text, security, &self.specials)? {
            match segment {
                CleanSegment::Text(piece) => encode_text(&piece, ids),
                CleanSegment::Special(id) => ids.push(id),
            }
        }
        Ok(())
    }

    fn encode_text(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch = Scratch::default();
        if text.len() < DOC_CACHE_MIN_TEXT_BYTES {
            self.pretokenizer.for_each_piece(text, |piece| {
                self.table.encode_into(piece.as_bytes(), &mut scratch, out);
            });
            return;
        }

        let mut cache = [DocSlot::EMPTY; DOC_CACHE_LEN];
        self.pretokenizer.for_each_piece(text, |piece| {
            let bytes = piece.as_bytes();
            if bytes.len() < 3 || bytes.len() > STACK_LIMIT {
                self.table.encode_into(bytes, &mut scratch, out);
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

    fn encode_with_worker(&self, text: &str, worker: &mut BatchWorker) -> Result<Vec<u32>, Error> {
        let mut out = Vec::with_capacity(text.len() / 3);
        self.encode_segments(
            text,
            self.security.parse_specials,
            &mut out,
            |piece, ids| {
                self.encode_text_worker(piece, worker, ids);
            },
        )?;
        Ok(out)
    }

    fn encode_text_worker(&self, text: &str, worker: &mut BatchWorker, out: &mut Vec<u32>) {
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
            if usize::from(slot.byte_len) == bytes.len() && &slot.bytes[..bytes.len()] == bytes {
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
}

impl Tokenizer for Bpe {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode_impl(text, self.security.parse_specials)
    }

    fn encode_batch(&self, texts: &[&str], threads: usize) -> Vec<Result<Vec<u32>, Error>> {
        parallel::map_with_init(texts, threads, BatchWorker::new, |worker, text| {
            self.encode_with_worker(text, worker)
        })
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

#[cfg(test)]
mod tests {
    use super::{Bpe, Merge, Parts};
    use crate::pretokenize::Pretokenizer;
    use tok_core::{HiddenPolicy, Security, SpecialToken, Tokenizer};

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
        let trained = Bpe::train(&text, 400, &["<e>"]).unwrap();
        for pretokenizer in Pretokenizer::ALL {
            let rebuilt = with_pretokenizer(&trained, pretokenizer);
            for parse_specials in [false, true] {
                for hidden in [HiddenPolicy::Reject, HiddenPolicy::Strip] {
                    for fold_spaces in [false, true] {
                        let model = rebuilt.clone().with_security(Security {
                            hidden,
                            parse_specials,
                            fold_spaces,
                        });
                        let expected = model.encode(&text).unwrap();
                        for threads in [0, 1, 3, 8] {
                            assert_eq!(
                                model.encode_parallel(&text, threads).unwrap(),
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
