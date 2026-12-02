//! tiktoken vocabulary files: one `base64-token rank` pair per line.
//!
//! tiktoken does not store merges. A token's rank is its merge priority, and
//! a multi-byte token is built from two lower-ranked tokens. Import recovers
//! the merges by picking, for each token, the split whose larger half has the
//! smallest rank. It then re-encodes every token from its own bytes and
//! requires the result to be that token's rank. If any token fails, the import
//! is refused rather than guessed.
//!
//! The pretokenizer is not in the file, so the caller supplies it.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use tok_bpe::{Bpe, Merge, Parts, Pretokenizer};
use tok_core::limits::{BYTE_VOCAB, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE};
use tok_core::{Error, Security, SpecialToken};

use crate::base64;

/// Read a tiktoken vocabulary.
///
/// `specials` are added on top of the file. Their ids must not be used by
/// the file, and tiktoken files normally omit them.
pub fn import(
    text: &str,
    pretokenizer: Pretokenizer,
    specials: Vec<SpecialToken>,
) -> Result<Bpe, Error> {
    let mut entries: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut ranks = HashSet::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let at = |message: &str| Error::Model(format!("line {}: {message}", number + 1));
        let mut fields = line.split(' ');
        let (Some(token), Some(rank), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(at("expected `base64-token rank`"));
        };
        let bytes = base64::decode(token).map_err(|err| at(&err.to_string()))?;
        if bytes.is_empty() || bytes.len() > MAX_TOKEN_BYTES {
            return Err(at("token must be between 1 and the maximum token length"));
        }
        if rank.is_empty() || !rank.bytes().all(|b| b.is_ascii_digit()) {
            return Err(at("rank must be a decimal integer"));
        }
        let rank: u32 = rank.parse().map_err(|_| at("rank is out of range"))?;
        if rank as usize >= MAX_VOCAB_SIZE {
            return Err(at("rank is above the vocabulary maximum"));
        }
        if !ranks.insert(rank) {
            return Err(at("rank is listed twice"));
        }
        if entries.len() >= MAX_VOCAB_SIZE {
            return Err(at("vocabulary is too large"));
        }
        entries.push((rank, bytes));
    }
    entries.sort_by_key(|(rank, _)| *rank);

    let mut by_bytes: HashMap<&[u8], u32> = HashMap::with_capacity(entries.len());
    for (rank, bytes) in &entries {
        if by_bytes.insert(bytes.as_slice(), *rank).is_some() {
            return Err(Error::Model(format!(
                "two tokens share the bytes of rank {rank}"
            )));
        }
    }

    // Byte tokens are the single-byte entries. They need not be the identity.
    let mut byte_ids = [0u32; BYTE_VOCAB];
    for (byte, slot) in byte_ids.iter_mut().enumerate() {
        *slot = *by_bytes.get(&[byte as u8][..]).ok_or_else(|| {
            Error::Model(format!(
                "the vocabulary has no single-byte token for byte {byte:#04x}"
            ))
        })?;
    }

    // Recover merges. Each multi-byte token is split the way tiktoken itself
    // would split it while only ranks below the token's own rank are allowed.
    let mut merges = Vec::new();
    for (rank, bytes) in &entries {
        if bytes.len() < 2 {
            continue;
        }
        let (left, right) = recover_split(bytes, *rank, &by_bytes).ok_or_else(|| {
            Error::Model(format!(
                "token {rank} cannot be split into two lower-ranked tokens"
            ))
        })?;
        merges.push(Merge {
            left,
            right,
            id: *rank,
        });
    }

    // Base tokens are the bytes and specials. Merged bytes are derived.
    let mut base: Vec<Option<Vec<u8>>> = vec![None; 256];
    for (byte, &id) in byte_ids.iter().enumerate() {
        place(&mut base, id, vec![byte as u8])?;
    }
    for special in &specials {
        if by_bytes.contains_key(special.content.as_bytes()) || ranks.contains(&special.id) {
            return Err(Error::Model(format!(
                "special token {:?} collides with the vocabulary",
                special.content
            )));
        }
        place(&mut base, special.id, special.content.as_bytes().to_vec())?;
    }
    let tokens = Bpe::derive_tokens(base, &merges)?;
    let model = Bpe::from_parts(Parts {
        tokens,
        byte_ids,
        specials,
        merges,
        pretokenizer,
        security: Security::default(),
    })?;

    // Every token must encode to its own rank, or the merges do not match.
    for (rank, bytes) in &entries {
        if model.encode_piece(bytes) != [*rank] {
            return Err(Error::Unsupported(format!(
                "token {rank} does not re-encode to its rank from the recovered merges"
            )));
        }
    }
    Ok(model)
}

/// Write `model` as a tiktoken vocabulary.
///
/// Refused unless ranks can reproduce the model: each merge must produce a
/// token ranked above both of its parts, and merges must be in rank order.
/// Special tokens are not written, because tiktoken files do not hold them.
/// The pretokenizer is not written either. Record it separately.
pub fn export(model: &Bpe) -> Result<String, Error> {
    let specials: HashSet<u32> = model.special_tokens().iter().map(|s| s.id).collect();
    let mut previous = None;
    for merge in model.merges() {
        if specials.contains(&merge.left) || specials.contains(&merge.right) {
            return Err(Error::Unsupported(
                "a merge uses a special token, which a tiktoken file cannot express".to_owned(),
            ));
        }
        if merge.left >= merge.id || merge.right >= merge.id {
            return Err(Error::Unsupported(format!(
                "merge {} uses a part ranked above it",
                merge.id
            )));
        }
        if previous.is_some_and(|last| merge.id <= last) {
            return Err(Error::Unsupported(
                "merges are not in rank order; tiktoken would encode differently".to_owned(),
            ));
        }
        previous = Some(merge.id);
    }

    let mut out = String::new();
    for (id, bytes) in model.tokens() {
        if specials.contains(&id) {
            continue;
        }
        let _ = writeln!(out, "{} {id}", base64::encode(bytes));
    }
    Ok(out)
}

/// Longest token whose merge is recovered. Recovery is quadratic in the token
/// length, so a hostile file could otherwise force very long work. Real
/// vocabularies use far shorter tokens.
const MAX_RECOVERED_TOKEN_BYTES: usize = 256;

/// Find the two tokens whose merge produces `bytes`, ranked `rank`.
///
/// This follows tiktoken's encoder: starting from single bytes, repeatedly
/// join the adjacent pair whose concatenation has the lowest rank, considering
/// only ranks below `rank`. If exactly two pieces remain, they are the parts.
fn recover_split(bytes: &[u8], rank: u32, by_bytes: &HashMap<&[u8], u32>) -> Option<(u32, u32)> {
    if bytes.len() > MAX_RECOVERED_TOKEN_BYTES {
        return None;
    }
    // `cuts` holds the start offset of every piece, then the end offset.
    let mut cuts: Vec<usize> = (0..=bytes.len()).collect();
    loop {
        let mut lowest: Option<(u32, usize)> = None;
        for i in 0..cuts.len() - 2 {
            let joined = &bytes[cuts[i]..cuts[i + 2]];
            if let Some(&joined_rank) = by_bytes.get(joined)
                && joined_rank < rank
                && lowest.is_none_or(|(best, _)| joined_rank < best)
            {
                lowest = Some((joined_rank, i));
            }
        }
        let Some((_, i)) = lowest else { break };
        cuts.remove(i + 1);
    }
    if cuts.len() != 3 {
        return None;
    }
    let left = *by_bytes.get(&bytes[cuts[0]..cuts[1]])?;
    let right = *by_bytes.get(&bytes[cuts[1]..cuts[2]])?;
    Some((left, right))
}

fn place(base: &mut Vec<Option<Vec<u8>>>, id: u32, bytes: Vec<u8>) -> Result<(), Error> {
    if id as usize >= MAX_VOCAB_SIZE {
        return Err(Error::Model(format!("token id {id} is above the maximum")));
    }
    let slot = id as usize;
    if base.len() <= slot {
        base.resize(slot + 1, None);
    }
    if base[slot].is_some() {
        return Err(Error::Model(format!("token id {id} is used twice")));
    }
    base[slot] = Some(bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MAX_RECOVERED_TOKEN_BYTES, export, import, recover_split};
    use std::collections::HashMap;
    use tok_bpe::{Bpe, Pretokenizer, Tokenizer};
    use tok_core::SpecialToken;

    /// A tiny tiktoken-style file: all bytes, then `ab`=256, `abc`=257.
    fn sample() -> String {
        let mut text = String::new();
        for byte in 0..=255u8 {
            text.push_str(&format!("{} {}\n", crate::base64::encode(&[byte]), byte));
        }
        text.push_str(&format!("{} 256\n", crate::base64::encode(b"ab")));
        text.push_str(&format!("{} 257\n", crate::base64::encode(b"abc")));
        text
    }

    #[test]
    fn imports_and_recovers_merges_from_ranks() {
        let model = import(&sample(), Pretokenizer::Subword, vec![]).unwrap();
        assert_eq!(model.encode("abc").unwrap(), vec![257]);
        assert_eq!(model.merges().len(), 2);
    }

    #[test]
    fn recovery_joins_the_lowest_ranked_pair_first() {
        // "bc" (rank 3) is lower than "ab" (rank 4), so tiktoken builds
        // "abc" from "a" and "bc", not from "ab" and "c".
        let mut by_bytes: HashMap<&[u8], u32> = HashMap::new();
        by_bytes.insert(b"a", 0);
        by_bytes.insert(b"b", 1);
        by_bytes.insert(b"c", 2);
        by_bytes.insert(b"bc", 3);
        by_bytes.insert(b"ab", 4);
        assert_eq!(recover_split(b"abc", 5, &by_bytes), Some((0, 3)));
    }

    #[test]
    fn recovery_refuses_overlong_tokens() {
        let by_bytes: HashMap<&[u8], u32> = HashMap::new();
        let long = vec![b'a'; MAX_RECOVERED_TOKEN_BYTES + 1];
        assert_eq!(recover_split(&long, u32::MAX, &by_bytes), None);
    }

    #[test]
    fn export_then_import_reproduces_the_encoding() {
        let original = import(&sample(), Pretokenizer::Subword, vec![]).unwrap();
        let text = export(&original).unwrap();
        let restored = import(&text, Pretokenizer::Subword, vec![]).unwrap();
        for probe in ["abc", "ab abc", "xyz"] {
            assert_eq!(
                restored.encode(probe).unwrap(),
                original.encode(probe).unwrap()
            );
        }
    }

    #[test]
    fn specials_are_added_outside_the_file() {
        let specials = vec![SpecialToken {
            id: 300,
            content: "<|end|>".to_owned(),
        }];
        let model = import(&sample(), Pretokenizer::Subword, specials).unwrap();
        assert_eq!(model.encode_with_specials("<|end|>").unwrap(), vec![300]);
        let exported = export(&model).unwrap();
        assert!(!exported.contains(&crate::base64::encode(b"<|end|>")));
    }

    #[test]
    fn a_file_missing_a_single_byte_token_is_refused() {
        // Byte `z` (122) is absent, so no token can be built from it.
        let text = sample()
            .lines()
            .filter(|line| !line.ends_with(" 122"))
            .collect::<Vec<_>>()
            .join("\n");
        let message = import(&text, Pretokenizer::Subword, vec![])
            .unwrap_err()
            .to_string();
        assert!(message.contains("byte 0x7a"), "{message}");
    }

    #[test]
    fn malformed_lines_are_refused() {
        assert!(import("not-base64! 1\n", Pretokenizer::Subword, vec![]).is_err());
        assert!(import("YQ== x\n", Pretokenizer::Subword, vec![]).is_err());
        assert!(import("YQ==\n", Pretokenizer::Subword, vec![]).is_err());
    }

    #[test]
    fn export_refuses_merges_out_of_rank_order() {
        use tok_bpe::{Merge, Parts};
        use tok_core::Security;
        let base: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        let mut byte_ids = [0u32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = b as u32;
        }
        // Listed out of rank order: 257 before 256.
        let merges = vec![
            Merge {
                left: 98,
                right: 99,
                id: 257,
            },
            Merge {
                left: 97,
                right: 98,
                id: 256,
            },
            Merge {
                left: 256,
                right: 99,
                id: 258,
            },
        ];
        let tokens = Bpe::derive_tokens(base, &merges).unwrap();
        let model = Bpe::from_parts(Parts {
            tokens,
            byte_ids,
            specials: vec![],
            merges,
            pretokenizer: Pretokenizer::Subword,
            security: Security::default(),
        })
        .unwrap();
        assert!(export(&model).is_err());
    }
}
