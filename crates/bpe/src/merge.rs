//! The merge table and the pretoken encoder that uses it.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasher, Hasher};

use maplebpe_core::limits::MAX_PIECE_BYTES;
use maplebpe_core::{Error, parallel};

/// Maximum pretoken byte length handled entirely on the stack without touching
/// heap scratch buffers. Covers virtually all natural-language and code words.
pub(crate) const STACK_LIMIT: usize = 32;

/// Sentinel rank meaning two adjacent tokens cannot merge.
const NO_RANK: u32 = u32::MAX;

/// Byte `b` has token id `b`.
pub(crate) const IDENTITY_BYTE_IDS: [u32; 256] = {
    let mut ids = [0u32; 256];
    let mut byte = 0;
    while byte < 256 {
        ids[byte] = byte as u32;
        byte += 1;
    }
    ids
};

/// Fast SplitMix-finalized byte hash sampling 8-byte head, middle, and tail words.
#[inline]
pub(crate) fn hash_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let mix = if len >= 8 {
        let head = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let t = len - 8;
        let tail = u64::from_le_bytes([
            bytes[t],
            bytes[t + 1],
            bytes[t + 2],
            bytes[t + 3],
            bytes[t + 4],
            bytes[t + 5],
            bytes[t + 6],
            bytes[t + 7],
        ]);
        let base = head ^ tail.rotate_left(31);
        if len > 16 {
            let m = (len >> 1) - 4;
            let mid = u64::from_le_bytes([
                bytes[m],
                bytes[m + 1],
                bytes[m + 2],
                bytes[m + 3],
                bytes[m + 4],
                bytes[m + 5],
                bytes[m + 6],
                bytes[m + 7],
            ]);
            base ^ mid.rotate_left(17)
        } else {
            base
        }
    } else if len >= 4 {
        let head = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
        let t = len - 4;
        let tail = u32::from_le_bytes([bytes[t], bytes[t + 1], bytes[t + 2], bytes[t + 3]]) as u64;
        (head << 32) | tail
    } else if len == 3 {
        (u64::from(bytes[0]) << 16) | (u64::from(bytes[1]) << 8) | u64::from(bytes[2])
    } else {
        let mut h = 0u64;
        for &b in bytes {
            h = (h << 8) | u64::from(b);
        }
        h
    };
    let mut z = mix ^ ((len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Load 8 bytes starting at `at` as a little-endian word, if they exist.
#[inline(always)]
pub(crate) fn load_word(bytes: &[u8], at: usize) -> Option<u64> {
    let end = at.checked_add(8)?;
    let chunk: [u8; 8] = bytes.get(at..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(chunk))
}

/// Byte-slice equality that stays inline for the short pieces this crate
/// compares, avoiding a `memcmp` call per candidate.
#[inline(always)]
pub(crate) fn short_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while let (Some(x), Some(y)) = (load_word(a, i), load_word(b, i)) {
        if x != y {
            return false;
        }
        i += 8;
    }
    let tail_a = a.get(i..).unwrap_or(&[]);
    let tail_b = b.get(i..).unwrap_or(&[]);
    tail_a.iter().zip(tail_b).all(|(x, y)| x == y)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactSlot {
    /// `0` marks an empty bucket; occupied buckets store `((hash >> 32) as u32) | 1`.
    tag: u32,
    offset: u32,
    id: u32,
    len: u32,
}

impl ExactSlot {
    const EMPTY: Self = Self {
        tag: 0,
        offset: 0,
        id: 0,
        len: 0,
    };
}

/// Flat open-addressed table mapping verified `3..=STACK_LIMIT` vocabulary
/// byte strings directly to their single merged token id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExactVocab {
    arena: Box<[u8]>,
    slots: Box<[ExactSlot]>,
    mask: usize,
}

impl ExactVocab {
    #[inline]
    fn get(&self, bytes: &[u8], hash: u64) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let tag = ((hash >> 32) as u32) | 1;
        let len = bytes.len() as u32;
        let mut idx = (hash as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.tag == 0 {
                return None;
            }
            if slot.tag == tag && slot.len == len {
                let start = slot.offset as usize;
                let end = start + bytes.len();
                if self
                    .arena
                    .get(start..end)
                    .is_some_and(|stored| short_eq(stored, bytes))
                {
                    return Some(slot.id);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Priority (`rank`, smaller merges first) and resulting token `id` of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairVal {
    rank: u32,
    id: u32,
}

/// Fast SplitMix64 integer hasher for packed `(left, right)` `u64` keys.
#[derive(Clone, Copy, Default)]
struct U64Hasher(u64);

impl Hasher for U64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut x = self.0;
        for &b in bytes {
            x = (x ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 = x;
    }

    #[inline]
    fn write_u64(&mut self, key: u64) {
        let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
}

/// Stateless builder for [`U64Hasher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct U64BuildHasher;

impl BuildHasher for U64BuildHasher {
    type Hasher = U64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U64Hasher(0)
    }
}

#[inline]
const fn pack_pair(left: u32, right: u32) -> u64 {
    (left as u64) << 32 | (right as u64)
}

/// Sentinel for "no neighbour" in [`Node`] links.
const NO_LINK: u32 = u32::MAX;

/// Token value of a node that has been merged into its left neighbour. No real
/// token id is this large: vocabularies are capped far below `u32::MAX`.
const DEAD: u32 = u32::MAX;

/// One byte of a long piece in a doubly linked list. Twelve bytes: a long piece
/// costs this plus up to three eight-byte heap entries per input byte.
#[derive(Clone, Copy)]
struct Node {
    token: u32,
    prev: u32,
    next: u32,
}

/// The largest piece the 32-bit links of [`Node`] can address.
const MAX_ADDRESSABLE_PIECE: usize = (u32::MAX - 2) as usize;

/// Maximum retained capacity in [`Scratch`] before trimming back down so a
/// single huge pretoken cannot leave megabytes pinned in thread-local storage.
const MAX_RETAINED_SCRATCH: usize = 4096;

/// Reusable heap buffers for the rare pretokens longer than [`STACK_LIMIT`].
///
/// A scratch refuses pieces longer than its `max_piece` instead of allocating
/// for them: [`encode_long`](MergeTable::encode_long) skips the piece, sets a
/// flag, and the caller reads it with [`take_oversized`](Self::take_oversized)
/// and turns it into an error. A caller that never reads the flag must use a
/// scratch whose limit it knows cannot be exceeded.
pub(crate) struct Scratch {
    nodes: Vec<Node>,
    heap: BinaryHeap<(Reverse<u32>, Reverse<u32>)>,
    max_piece: usize,
    oversized: bool,
}

impl Default for Scratch {
    /// A scratch limited only by what the node links can address.
    fn default() -> Self {
        Self::with_limit(MAX_ADDRESSABLE_PIECE)
    }
}

impl Scratch {
    /// A scratch that refuses pieces longer than `max_piece` bytes.
    pub(crate) fn with_limit(max_piece: usize) -> Self {
        Self {
            nodes: Vec::new(),
            heap: BinaryHeap::new(),
            max_piece: max_piece.min(MAX_ADDRESSABLE_PIECE),
            oversized: false,
        }
    }

    /// Whether a piece was refused since the last call, clearing the flag.
    pub(crate) fn take_oversized(&mut self) -> bool {
        std::mem::take(&mut self.oversized)
    }

    /// [`take_oversized`](Self::take_oversized) as a `Result`: an error naming
    /// the limit if a piece was refused since the last call.
    pub(crate) fn check_not_oversized(&mut self) -> Result<(), Error> {
        if self.take_oversized() {
            Err(Error::PieceTooLong {
                maximum: self.max_piece,
            })
        } else {
            Ok(())
        }
    }

    /// Drop oversized buffers accumulated during an unusually long pretoken.
    pub(crate) fn trim(&mut self) {
        if self.nodes.capacity() > MAX_RETAINED_SCRATCH {
            self.nodes = Vec::new();
        }
        if self.heap.capacity() > MAX_RETAINED_SCRATCH {
            self.heap = BinaryHeap::new();
        }
    }
}

/// Byte ids, a flat 2-byte lookup table, and the general pair-to-merge map.
///
/// `rank` is a pair's priority: a lower rank merges first. For models read
/// from files, rank is the merge's position in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MergeTable {
    pub(crate) byte_ids: [u32; 256],
    /// Direct `(b0 << 8) | b1` table for initial adjacent byte pairs, populated
    /// whenever the model has at least one merge. `rank == NO_RANK` means the
    /// two byte tokens do not merge.
    two_byte: Option<Box<[PairVal; 65_536]>>,
    /// Verified single-token fast path for `3..=STACK_LIMIT` byte pieces.
    exact: ExactVocab,
    pairs: HashMap<u64, PairVal, U64BuildHasher>,
}

impl MergeTable {
    /// Byte `b` has id `b`, and there are no merges.
    pub(crate) fn identity() -> Self {
        Self {
            byte_ids: IDENTITY_BYTE_IDS,
            two_byte: None,
            exact: ExactVocab::default(),
            pairs: HashMap::with_hasher(U64BuildHasher),
        }
    }

    /// Build from `(left, right, id)` triples in priority order.
    pub(crate) fn build(
        byte_ids: [u32; 256],
        merges: impl IntoIterator<Item = (u32, u32, u32)>,
    ) -> Result<Self, Error> {
        let iter = merges.into_iter();
        let (lower, _) = iter.size_hint();
        let mut pairs = HashMap::with_capacity_and_hasher(lower, U64BuildHasher);
        for (rank, (left, right, id)) in iter.enumerate() {
            let rank = u32::try_from(rank).map_err(|_| Error::Internal("merge rank overflow"))?;
            if rank == NO_RANK {
                return Err(Error::Internal("merge rank reached sentinel"));
            }
            if pairs
                .insert(pack_pair(left, right), PairVal { rank, id })
                .is_some()
            {
                return Err(Error::Model(format!(
                    "duplicate merge of tokens {left} and {right}"
                )));
            }
        }

        let two_byte = if pairs.is_empty() {
            None
        } else {
            let empty = PairVal {
                rank: NO_RANK,
                id: 0,
            };
            let mut table: Box<[PairVal; 65_536]> = vec![empty; 65_536]
                .into_boxed_slice()
                .try_into()
                .map_err(|_| Error::Internal("two-byte table has the wrong length"))?;
            for b0 in 0..256usize {
                let id0 = byte_ids[b0];
                let row = b0 << 8;
                for b1 in 0..256usize {
                    if let Some(&val) = pairs.get(&pack_pair(id0, byte_ids[b1])) {
                        table[row | b1] = val;
                    }
                }
            }
            Some(table)
        };

        Ok(Self {
            byte_ids,
            two_byte,
            exact: ExactVocab::default(),
            pairs,
        })
    }

    /// Populate the verified single-token lookup table for `3..=STACK_LIMIT`
    /// merged tokens. Only tokens whose byte sequence genuinely merges back to
    /// `[id]` under priority order are inserted.
    ///
    /// Verification runs on up to `threads` workers (`0` uses every core).
    pub(crate) fn populate_exact(
        &mut self,
        merged_ids: &[u32],
        tokens: &[Option<Vec<u8>>],
        threads: usize,
    ) {
        let candidates: Vec<(u32, &[u8])> = merged_ids
            .iter()
            .filter_map(|&id| {
                let bytes = tokens.get(id as usize)?.as_deref()?;
                (3..=STACK_LIMIT)
                    .contains(&bytes.len())
                    .then_some((id, bytes))
            })
            .collect();
        if candidates.is_empty() {
            return;
        }

        let keep: Vec<bool> = if candidates.len() >= 2048 {
            parallel::map_with_init(
                &candidates,
                threads,
                || Vec::with_capacity(STACK_LIMIT),
                |buf, &(id, bytes)| {
                    buf.clear();
                    self.encode_short(bytes, buf);
                    buf.as_slice() == [id]
                },
            )
        } else {
            let mut buf = Vec::with_capacity(STACK_LIMIT);
            candidates
                .iter()
                .map(|&(id, bytes)| {
                    buf.clear();
                    self.encode_short(bytes, &mut buf);
                    buf.as_slice() == [id]
                })
                .collect()
        };

        let mut count = 0usize;
        let mut total_bytes = 0usize;
        for (&(_, bytes), &ok) in candidates.iter().zip(&keep) {
            if ok {
                count += 1;
                total_bytes = total_bytes.saturating_add(bytes.len());
            }
        }
        if count == 0 || u32::try_from(total_bytes).is_err() {
            return;
        }

        let cap = count
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(0);
        if cap == 0 {
            return;
        }
        let mask = cap - 1;
        let mut arena = Vec::with_capacity(total_bytes);
        let mut slots = vec![ExactSlot::EMPTY; cap];

        for (&(id, bytes), &ok) in candidates.iter().zip(&keep) {
            if !ok {
                continue;
            }
            let h = hash_bytes(bytes);
            let tag = ((h >> 32) as u32) | 1;
            let len = bytes.len() as u32;
            let mut idx = (h as usize) & mask;
            let mut duplicate = false;
            while slots[idx].tag != 0 {
                let existing = slots[idx];
                if existing.tag == tag && existing.len == len {
                    let s = existing.offset as usize;
                    if &arena[s..s + bytes.len()] == bytes {
                        duplicate = true;
                        break;
                    }
                }
                idx = (idx + 1) & mask;
            }
            if duplicate {
                continue;
            }
            let offset = arena.len() as u32;
            arena.extend_from_slice(bytes);
            slots[idx] = ExactSlot {
                tag,
                offset,
                id,
                len,
            };
        }

        self.exact = ExactVocab {
            arena: arena.into_boxed_slice(),
            slots: slots.into_boxed_slice(),
            mask,
        };
    }

    #[inline]
    pub(crate) fn exact_get(&self, bytes: &[u8], hash: u64) -> Option<u32> {
        self.exact.get(bytes, hash)
    }

    #[inline]
    fn lookup(&self, left: u32, right: u32) -> Option<PairVal> {
        self.pairs.get(&pack_pair(left, right)).copied()
    }

    /// Encode one pretoken into a fresh vector. Fails only for a piece longer
    /// than the node links can address (just under 4 GiB).
    pub(crate) fn encode(&self, bytes: &[u8]) -> Result<Vec<u32>, Error> {
        let mut out = Vec::with_capacity(bytes.len().min(MAX_PIECE_BYTES));
        let mut scratch = Scratch::default();
        self.encode_into(bytes, &mut scratch, &mut out);
        scratch.check_not_oversized()?;
        Ok(out)
    }

    /// Encode one pretoken, appending its token ids directly to `out`.
    ///
    /// Pieces up to [`STACK_LIMIT`] bytes run in a fixed stack array with zero
    /// heap allocations; longer pieces reuse `scratch`. Both paths resolve
    /// lowest rank first and break ties leftmost-first.
    #[inline]
    pub(crate) fn encode_into(&self, bytes: &[u8], scratch: &mut Scratch, out: &mut Vec<u32>) {
        match bytes {
            [] => {}
            [only] => out.push(self.byte_ids[usize::from(*only)]),
            [b0, b1] => {
                if let Some(two) = &self.two_byte {
                    let entry = two[(usize::from(*b0) << 8) | usize::from(*b1)];
                    if entry.rank != NO_RANK {
                        out.push(entry.id);
                    } else {
                        out.push(self.byte_ids[usize::from(*b0)]);
                        out.push(self.byte_ids[usize::from(*b1)]);
                    }
                } else {
                    out.push(self.byte_ids[usize::from(*b0)]);
                    out.push(self.byte_ids[usize::from(*b1)]);
                }
            }
            short if short.len() <= STACK_LIMIT => {
                if let Some(id) = self.exact.get(short, hash_bytes(short)) {
                    out.push(id);
                } else {
                    self.encode_short(short, out);
                }
            }
            long => self.encode_long(long, scratch, out),
        }
    }

    /// Encode a `3..=STACK_LIMIT` piece on the stack, without consulting the
    /// exact-token table (callers that already missed it skip a second probe).
    ///
    /// Pieces outside that range are routed to the general encoder instead,
    /// so any length is safe.
    #[inline]
    pub(crate) fn encode_short(&self, bytes: &[u8], out: &mut Vec<u32>) {
        #[derive(Clone, Copy)]
        struct Slot {
            token: u32,
            rank: u32,
            merged: u32,
        }

        if bytes.len() > STACK_LIMIT {
            self.encode_long(bytes, &mut Scratch::default(), out);
            return;
        }
        if bytes.len() < 3 {
            // Lengths 0..=2 never reach `encode_short` from `encode_into`.
            self.encode_into(bytes, &mut Scratch::default(), out);
            return;
        }

        let Some(two) = &self.two_byte else {
            out.extend(bytes.iter().map(|&b| self.byte_ids[usize::from(b)]));
            return;
        };

        let mut n = bytes.len();
        let mut slots = [Slot {
            token: 0,
            rank: NO_RANK,
            merged: 0,
        }; STACK_LIMIT];

        let mut min_rank = NO_RANK;
        let mut min_idx = 0usize;
        for i in 0..n - 1 {
            let b0 = usize::from(bytes[i]);
            let b1 = usize::from(bytes[i + 1]);
            let entry = two[(b0 << 8) | b1];
            slots[i] = Slot {
                token: self.byte_ids[b0],
                rank: entry.rank,
                merged: entry.id,
            };
            if entry.rank < min_rank {
                min_rank = entry.rank;
                min_idx = i;
            }
        }
        slots[n - 1].token = self.byte_ids[usize::from(bytes[n - 1])];

        if min_rank == NO_RANK {
            out.extend(slots[..n].iter().map(|slot| slot.token));
            return;
        }

        while min_rank != NO_RANK {
            slots[min_idx].token = slots[min_idx].merged;
            if min_idx + 2 < n {
                slots.copy_within(min_idx + 2..n, min_idx + 1);
            }
            n -= 1;
            if n == 1 {
                out.push(slots[0].token);
                return;
            }

            if min_idx + 1 < n {
                if let Some(pair) = self.lookup(slots[min_idx].token, slots[min_idx + 1].token) {
                    slots[min_idx].rank = pair.rank;
                    slots[min_idx].merged = pair.id;
                } else {
                    slots[min_idx].rank = NO_RANK;
                }
            } else {
                slots[min_idx].rank = NO_RANK;
            }

            if min_idx > 0 {
                let prev = min_idx - 1;
                if let Some(pair) = self.lookup(slots[prev].token, slots[min_idx].token) {
                    slots[prev].rank = pair.rank;
                    slots[prev].merged = pair.id;
                } else {
                    slots[prev].rank = NO_RANK;
                }
            }

            min_rank = NO_RANK;
            for (i, slot) in slots[..n - 1].iter().enumerate() {
                if slot.rank < min_rank {
                    min_rank = slot.rank;
                    min_idx = i;
                }
            }
        }

        out.extend(slots[..n].iter().map(|slot| slot.token));
    }

    fn encode_long(&self, bytes: &[u8], scratch: &mut Scratch, out: &mut Vec<u32>) {
        if bytes.len() > scratch.max_piece {
            // Refused before anything is allocated; the caller reports it.
            scratch.oversized = true;
            return;
        }
        // `max_piece` is at most `MAX_ADDRESSABLE_PIECE`, so every index below
        // fits in a `u32` and is never `NO_LINK`.
        let last = bytes.len() - 1;
        scratch.nodes.clear();
        scratch
            .nodes
            .extend(bytes.iter().enumerate().map(|(index, byte)| Node {
                token: self.byte_ids[usize::from(*byte)],
                prev: if index == 0 {
                    NO_LINK
                } else {
                    index as u32 - 1
                },
                next: if index == last {
                    NO_LINK
                } else {
                    index as u32 + 1
                },
            }));

        scratch.heap.clear();
        for index in 0..last {
            if let Some(pair) =
                self.lookup(scratch.nodes[index].token, scratch.nodes[index + 1].token)
            {
                scratch
                    .heap
                    .push((Reverse(pair.rank), Reverse(index as u32)));
            }
        }

        while let Some((Reverse(rank), Reverse(left))) = scratch.heap.pop() {
            let left_i = left as usize;
            if scratch.nodes[left_i].token == DEAD {
                continue;
            }
            let right = scratch.nodes[left_i].next;
            if right == NO_LINK {
                continue;
            }
            let right_i = right as usize;
            if scratch.nodes[right_i].token == DEAD {
                continue;
            }
            let Some(current) =
                self.lookup(scratch.nodes[left_i].token, scratch.nodes[right_i].token)
            else {
                continue;
            };
            if current.rank != rank {
                continue;
            }

            let merged = current.id;
            let left_prev = scratch.nodes[left_i].prev;
            let right_next = scratch.nodes[right_i].next;
            scratch.nodes[left_i].token = merged;
            scratch.nodes[left_i].next = right_next;
            scratch.nodes[right_i] = Node {
                token: DEAD,
                prev: NO_LINK,
                next: NO_LINK,
            };
            if right_next != NO_LINK {
                scratch.nodes[right_next as usize].prev = left;
            }

            if left_prev != NO_LINK {
                let prev_token = scratch.nodes[left_prev as usize].token;
                if let Some(neighbor) = self.lookup(prev_token, merged) {
                    scratch
                        .heap
                        .push((Reverse(neighbor.rank), Reverse(left_prev)));
                }
            }
            if right_next != NO_LINK {
                let next_token = scratch.nodes[right_next as usize].token;
                if let Some(neighbor) = self.lookup(merged, next_token) {
                    scratch.heap.push((Reverse(neighbor.rank), Reverse(left)));
                }
            }
        }

        let mut cursor = 0u32;
        while cursor != NO_LINK {
            let node = scratch.nodes[cursor as usize];
            out.push(node.token);
            cursor = node.next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MergeTable, Scratch};

    #[test]
    fn overlapping_runs_merge_left_to_right() {
        let table = MergeTable::build(identity_bytes(), [(97, 97, 256), (256, 97, 257)]).unwrap();
        assert_eq!(table.encode(b"aaa").unwrap(), vec![257]);
        assert_eq!(table.encode(b"aaaa").unwrap(), vec![256, 256]);
    }

    #[test]
    fn short_and_long_paths_agree_across_the_stack_threshold() {
        let table = MergeTable::build(
            identity_bytes(),
            [
                (97, 98, 256),
                (98, 99, 257),
                (256, 99, 258),
                (97, 97, 259),
                (259, 258, 260),
            ],
        )
        .unwrap();
        let mut scratch = Scratch::default();
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for len in 1..=80 {
            let mut input = Vec::with_capacity(len);
            for _ in 0..len {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                input.push(b'a' + (state % 4) as u8);
            }
            let mut via_short_or_auto = Vec::new();
            table.encode_into(&input, &mut scratch, &mut via_short_or_auto);
            let mut via_long = Vec::new();
            if input.len() >= 2 {
                table.encode_long(&input, &mut scratch, &mut via_long);
                assert_eq!(via_short_or_auto, via_long, "mismatch at len={len}");
            }
        }
    }

    /// Lowest rank first, leftmost on ties, one merge at a time: slow, and
    /// obviously what BPE means.
    fn reference_encode(table: &MergeTable, bytes: &[u8]) -> Vec<u32> {
        let mut tokens: Vec<u32> = bytes
            .iter()
            .map(|&b| table.byte_ids[usize::from(b)])
            .collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for (index, pair) in tokens.windows(2).enumerate() {
                if let Some(found) = table.lookup(pair[0], pair[1])
                    && best.is_none_or(|(rank, _, _)| found.rank < rank)
                {
                    best = Some((found.rank, index, found.id));
                }
            }
            let Some((_, index, id)) = best else {
                return tokens;
            };
            tokens[index] = id;
            tokens.remove(index + 1);
        }
    }

    #[test]
    fn long_pieces_match_a_plain_reference_implementation() {
        let table = MergeTable::build(
            identity_bytes(),
            [
                (97, 98, 256),
                (98, 99, 257),
                (256, 99, 258),
                (97, 97, 259),
                (259, 258, 260),
                (260, 260, 261),
                (99, 99, 262),
                (262, 97, 263),
            ],
        )
        .unwrap();
        let mut scratch = Scratch::default();
        let mut state: u64 = 0x0DDB_1A5E_5BAD_5EED;
        for len in [33usize, 64, 100, 257, 600, 1500] {
            for _ in 0..8 {
                let mut input = Vec::with_capacity(len);
                for _ in 0..len {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    input.push(b'a' + (state % 3) as u8);
                }
                let mut got = Vec::new();
                table.encode_into(&input, &mut scratch, &mut got);
                assert_eq!(got, reference_encode(&table, &input), "len={len}");
                assert!(!scratch.take_oversized());
            }
        }
    }

    #[test]
    fn a_piece_over_the_limit_is_refused_without_allocating() {
        let table = MergeTable::build(identity_bytes(), [(97, 97, 256)]).unwrap();
        let mut scratch = Scratch::with_limit(100);

        let at_limit = vec![b'a'; 100];
        let mut out = Vec::new();
        table.encode_into(&at_limit, &mut scratch, &mut out);
        assert_eq!(out, vec![256; 50]);
        assert!(scratch.check_not_oversized().is_ok());

        let over = vec![b'a'; 101];
        let mut out = Vec::new();
        let capacity_before = scratch.nodes.capacity();
        table.encode_into(&over, &mut scratch, &mut out);
        assert!(out.is_empty());
        assert_eq!(scratch.nodes.capacity(), capacity_before);
        assert!(matches!(
            scratch.check_not_oversized(),
            Err(maplebpe_core::Error::PieceTooLong { maximum: 100 })
        ));
        // The flag is cleared by being read, so the next piece is unaffected.
        assert!(scratch.check_not_oversized().is_ok());
        let mut out = Vec::new();
        table.encode_into(&at_limit, &mut scratch, &mut out);
        assert_eq!(out.len(), 50);
    }

    #[test]
    fn node_and_heap_entries_stay_small() {
        // Memory per input byte of a long piece is the sum of these; see
        // `limits::MAX_PIECE_BYTES`.
        assert_eq!(std::mem::size_of::<super::Node>(), 12);
        assert_eq!(
            std::mem::size_of::<(std::cmp::Reverse<u32>, std::cmp::Reverse<u32>)>(),
            8
        );
    }

    #[test]
    fn duplicate_pairs_are_rejected() {
        assert!(MergeTable::build(identity_bytes(), [(97, 98, 256), (97, 98, 257)]).is_err());
    }

    #[test]
    fn exact_vocab_skips_preempted_merges() {
        // Rank 0 merges (a, b) -> 256 before rank 1 can form (b, c) -> 257,
        // so "abc" must encode to [256, 99], never [258], while "abd" -> [259].
        let mut table = MergeTable::build(
            identity_bytes(),
            [
                (97, 98, 256),
                (98, 99, 257),
                (97, 257, 258),
                (256, 100, 259),
            ],
        )
        .unwrap();
        let mut tokens: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        tokens.push(Some(b"ab".to_vec()));
        tokens.push(Some(b"bc".to_vec()));
        tokens.push(Some(b"abc".to_vec()));
        tokens.push(Some(b"abd".to_vec()));
        table.populate_exact(&[256, 257, 258, 259], &tokens, 0);
        assert_eq!(table.encode(b"abc").unwrap(), vec![256, 99]);
        assert_eq!(table.encode(b"abd").unwrap(), vec![259]);
    }

    fn identity_bytes() -> [u32; 256] {
        let mut ids = [0u32; 256];
        for (byte, slot) in ids.iter_mut().enumerate() {
            *slot = byte as u32;
        }
        ids
    }
}
