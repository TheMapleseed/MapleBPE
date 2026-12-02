//! The trained model, plus encoding and decoding.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::Error;
use crate::limits::BYTE_VOCAB;
use crate::pretokenize::Pretokenizer;

/// A byte-level byte-pair encoder.
///
/// Token ids `0..=255` are the raw bytes. Special tokens, if any, occupy the
/// next ids in declaration order. Learned merges follow, in the order they
/// were learned. A merge's token id is its priority: a smaller id was learned
/// earlier and is applied first.
///
/// The model also records the [`Pretokenizer`] it was trained with, so text is
/// always split the same way at training and inference time.
#[derive(Clone, PartialEq, Eq)]
pub struct Bpe {
    pub(crate) vocab: Vec<Vec<u8>>,
    pub(crate) merges: HashMap<(u32, u32), u32>,
    pub(crate) merge_order: Vec<(u32, u32)>,
    pub(crate) specials: Vec<String>,
    pub(crate) pretokenizer: Pretokenizer,
}

impl std::fmt::Debug for Bpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bpe")
            .field("vocab_size", &self.vocab.len())
            .field("pretokenizer", &self.pretokenizer)
            .field("merges", &self.merge_order)
            .field("specials", &self.specials)
            .finish()
    }
}

impl Bpe {
    pub(crate) fn from_parts(
        vocab: Vec<Vec<u8>>,
        merge_order: Vec<(u32, u32)>,
        specials: Vec<String>,
        pretokenizer: Pretokenizer,
    ) -> Result<Self, Error> {
        let expected = BYTE_VOCAB
            .checked_add(specials.len())
            .and_then(|len| len.checked_add(merge_order.len()))
            .ok_or(Error::Internal("vocabulary length overflowed"))?;
        if vocab.len() != expected {
            return Err(Error::Internal(
                "vocabulary length does not match its parts",
            ));
        }

        let mut merges = HashMap::with_capacity(merge_order.len());
        let base = BYTE_VOCAB + specials.len();
        for (offset, pair) in merge_order.iter().enumerate() {
            let id = u32::try_from(base + offset)
                .map_err(|_| Error::Internal("merge id did not fit in u32"))?;
            if merges.insert(*pair, id).is_some() {
                return Err(Error::Model(format!(
                    "duplicate merge of tokens {} and {}",
                    pair.0, pair.1
                )));
            }
        }

        Ok(Self {
            vocab,
            merges,
            merge_order,
            specials,
            pretokenizer,
        })
    }

    /// Number of tokens, including the 256 byte tokens, specials, and merges.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Learned pairs in training order.
    ///
    /// The token created by `merges()[i]` has id `256 + special_tokens().len() + i`.
    #[must_use]
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merge_order
    }

    /// Special tokens in id order.
    ///
    /// The first special token has id 256.
    #[must_use]
    pub fn special_tokens(&self) -> &[String] {
        &self.specials
    }

    /// The pretokenizer this model splits text with.
    #[must_use]
    pub fn pretokenizer(&self) -> Pretokenizer {
        self.pretokenizer
    }

    /// Bytes represented by `id`, if the model defines that id.
    #[must_use]
    pub fn token(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(Vec::as_slice)
    }

    /// Encode `text` to token ids.
    ///
    /// Special tokens are matched longest-first and are never split. The text
    /// between them is pretokenized with this model's [`Pretokenizer`] and then
    /// merged.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        if self.specials.is_empty() {
            self.encode_text(text, &mut ids)?;
            return Ok(ids);
        }

        let mut cursor = 0;
        while cursor < text.len() {
            if let Some((len, id)) = self.match_special(text, cursor) {
                ids.push(id);
                cursor += len;
                continue;
            }
            let start = cursor;
            cursor += 1;
            while cursor < text.len() && self.match_special(text, cursor).is_none() {
                cursor += 1;
            }
            self.encode_text(&text[start..cursor], &mut ids)?;
        }
        Ok(ids)
    }

    /// Concatenate the bytes of `ids`.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut size = 0usize;
        for id in ids {
            let token = self.token(*id).ok_or(Error::UnknownToken(*id))?;
            size = size.checked_add(token.len()).ok_or(Error::CountOverflow)?;
        }
        let mut out = Vec::with_capacity(size);
        for id in ids {
            let token = self.token(*id).ok_or(Error::UnknownToken(*id))?;
            out.extend_from_slice(token);
        }
        Ok(out)
    }

    /// [`decode`](Self::decode) and require valid UTF-8.
    pub fn decode_to_string(&self, ids: &[u32]) -> Result<String, Error> {
        let bytes = self.decode(ids)?;
        String::from_utf8(bytes).map_err(|err| Error::InvalidUtf8 {
            valid_up_to: err.utf8_error().valid_up_to(),
        })
    }

    fn encode_text(&self, text: &str, out: &mut Vec<u32>) -> Result<(), Error> {
        for piece in self.pretokenizer.split(text)? {
            out.extend(encode_bytes(piece.as_bytes(), &self.merges));
        }
        Ok(())
    }

    fn match_special(&self, text: &str, pos: usize) -> Option<(usize, u32)> {
        let tail = text.get(pos..)?;
        let mut best: Option<(usize, u32)> = None;
        for (index, special) in self.specials.iter().enumerate() {
            if tail.starts_with(special.as_str()) {
                let len = special.len();
                let id = u32::try_from(BYTE_VOCAB + index).ok()?;
                match best {
                    Some((best_len, _)) if len <= best_len => {}
                    _ => best = Some((len, id)),
                }
            }
        }
        best
    }
}

/// Apply learned merges to one pretoken.
///
/// Each byte is a node in a doubly linked list. A heap yields the earliest
/// merge that is still present. Merging writes the new id into the left node
/// and unlinks the right node, which is the standard left-to-right rule for
/// an overlapping pair such as `aaa`.
pub(crate) fn encode_bytes(bytes: &[u8], merges: &HashMap<(u32, u32), u32>) -> Vec<u32> {
    if bytes.is_empty() {
        return Vec::new();
    }
    if bytes.len() == 1 {
        return vec![u32::from(bytes[0])];
    }

    struct Node {
        token: u32,
        prev: Option<usize>,
        next: Option<usize>,
        live: bool,
    }

    let last = bytes.len() - 1;
    let mut nodes: Vec<Node> = bytes
        .iter()
        .enumerate()
        .map(|(index, byte)| Node {
            token: u32::from(*byte),
            prev: index.checked_sub(1),
            next: if index == last { None } else { Some(index + 1) },
            live: true,
        })
        .collect();

    let mut heap: BinaryHeap<(Reverse<u32>, Reverse<usize>)> = BinaryHeap::new();
    for index in 0..last {
        if let Some(&rank) = merges.get(&(nodes[index].token, nodes[index + 1].token)) {
            heap.push((Reverse(rank), Reverse(index)));
        }
    }

    while let Some((Reverse(rank), Reverse(left_i))) = heap.pop() {
        if !nodes[left_i].live {
            continue;
        }
        let Some(right_i) = nodes[left_i].next else {
            continue;
        };
        if !nodes[right_i].live {
            continue;
        }
        let left_token = nodes[left_i].token;
        let right_token = nodes[right_i].token;
        let Some(&current) = merges.get(&(left_token, right_token)) else {
            continue;
        };
        if current != rank {
            continue;
        }

        let left_prev = nodes[left_i].prev;
        let right_next = nodes[right_i].next;
        nodes[left_i].token = rank;
        nodes[left_i].next = right_next;
        nodes[right_i].live = false;
        nodes[right_i].prev = None;
        nodes[right_i].next = None;
        if let Some(next_i) = right_next {
            nodes[next_i].prev = Some(left_i);
        }

        if let Some(prev_i) = left_prev {
            let prev_token = nodes[prev_i].token;
            if let Some(&neighbor) = merges.get(&(prev_token, rank)) {
                heap.push((Reverse(neighbor), Reverse(prev_i)));
            }
        }
        if let Some(next_i) = right_next {
            let next_token = nodes[next_i].token;
            if let Some(&neighbor) = merges.get(&(rank, next_token)) {
                heap.push((Reverse(neighbor), Reverse(left_i)));
            }
        }
    }

    let mut out = Vec::new();
    let mut cursor = Some(0usize);
    while let Some(index) = cursor {
        debug_assert!(nodes[index].live);
        out.push(nodes[index].token);
        cursor = nodes[index].next;
    }
    out
}
