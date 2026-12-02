//! The merge table and the pretoken encoder that uses it.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use tok_core::Error;

/// Byte ids plus the pair-to-merge lookup.
///
/// `rank` is a pair's priority: a lower rank merges first. For models read
/// from files, rank is the merge's position in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MergeTable {
    pub(crate) byte_ids: [u32; 256],
    pub(crate) pairs: HashMap<(u32, u32), (u32, u32)>,
}

impl MergeTable {
    /// Byte `b` has id `b`, and there are no merges.
    pub(crate) fn identity() -> Self {
        let mut byte_ids = [0u32; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = byte as u32;
        }
        Self {
            byte_ids,
            pairs: HashMap::new(),
        }
    }

    /// Build from `(left, right, id)` triples in priority order.
    pub(crate) fn build(
        byte_ids: [u32; 256],
        merges: impl IntoIterator<Item = (u32, u32, u32)>,
    ) -> Result<Self, Error> {
        let mut pairs = HashMap::new();
        for (rank, (left, right, id)) in merges.into_iter().enumerate() {
            let rank = u32::try_from(rank).map_err(|_| Error::Internal("merge rank overflow"))?;
            if pairs.insert((left, right), (rank, id)).is_some() {
                return Err(Error::Model(format!(
                    "duplicate merge of tokens {left} and {right}"
                )));
            }
        }
        Ok(Self { byte_ids, pairs })
    }

    /// Encode one pretoken.
    ///
    /// Bytes form a linked list. A heap yields the lowest-ranked adjacent pair,
    /// and ties go to the leftmost position. Merging writes the new id into the
    /// left node and unlinks the right node. For an overlapping run such as
    /// `aaa`, this gives the standard left-to-right result.
    pub(crate) fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        match bytes {
            [] => return Vec::new(),
            [only] => return vec![self.byte_ids[usize::from(*only)]],
            _ => {}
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
                token: self.byte_ids[usize::from(*byte)],
                prev: index.checked_sub(1),
                next: if index == last { None } else { Some(index + 1) },
                live: true,
            })
            .collect();

        let mut heap: BinaryHeap<(Reverse<u32>, Reverse<usize>)> = BinaryHeap::new();
        for index in 0..last {
            if let Some(&(rank, _)) = self
                .pairs
                .get(&(nodes[index].token, nodes[index + 1].token))
            {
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
            let Some(&(current_rank, merged)) =
                self.pairs.get(&(nodes[left_i].token, nodes[right_i].token))
            else {
                continue;
            };
            if current_rank != rank {
                continue;
            }

            let left_prev = nodes[left_i].prev;
            let right_next = nodes[right_i].next;
            nodes[left_i].token = merged;
            nodes[left_i].next = right_next;
            nodes[right_i].live = false;
            nodes[right_i].prev = None;
            nodes[right_i].next = None;
            if let Some(next_i) = right_next {
                nodes[next_i].prev = Some(left_i);
            }

            if let Some(prev_i) = left_prev {
                let prev_token = nodes[prev_i].token;
                if let Some(&(neighbor, _)) = self.pairs.get(&(prev_token, merged)) {
                    heap.push((Reverse(neighbor), Reverse(prev_i)));
                }
            }
            if let Some(next_i) = right_next {
                let next_token = nodes[next_i].token;
                if let Some(&(neighbor, _)) = self.pairs.get(&(merged, next_token)) {
                    heap.push((Reverse(neighbor), Reverse(left_i)));
                }
            }
        }

        let mut out = Vec::new();
        let mut cursor = Some(0usize);
        while let Some(index) = cursor {
            out.push(nodes[index].token);
            cursor = nodes[index].next;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::MergeTable;

    #[test]
    fn overlapping_runs_merge_left_to_right() {
        let table = MergeTable::build(identity_bytes(), [(97, 97, 256), (256, 97, 257)]).unwrap();
        assert_eq!(table.encode(b"aaa"), vec![257]);
        assert_eq!(table.encode(b"aaaa"), vec![256, 256]);
    }

    #[test]
    fn duplicate_pairs_are_rejected() {
        assert!(MergeTable::build(identity_bytes(), [(97, 98, 256), (97, 98, 257)]).is_err());
    }

    fn identity_bytes() -> [u32; 256] {
        let mut ids = [0u32; 256];
        for (byte, slot) in ids.iter_mut().enumerate() {
            *slot = byte as u32;
        }
        ids
    }
}
