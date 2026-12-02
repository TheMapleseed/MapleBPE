//! Standard base64 (RFC 4648, with `=` padding), as used by tiktoken files.
//!
//! Decoding is strict. It rejects characters outside the alphabet, misplaced
//! or missing padding, and non-canonical trailing bits.

use tok_core::Error;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode `bytes` as padded base64.
#[must_use]
pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(char::from(ALPHABET[(n >> 18) as usize & 63]));
        out.push(char::from(ALPHABET[(n >> 12) as usize & 63]));
        out.push(if chunk.len() > 1 {
            char::from(ALPHABET[(n >> 6) as usize & 63])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(ALPHABET[n as usize & 63])
        } else {
            '='
        });
    }
    out
}

/// Decode padded base64 strictly.
pub fn decode(text: &str) -> Result<Vec<u8>, Error> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(invalid("length is not a multiple of four"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let groups = bytes.len() / 4;
    for (index, group) in bytes.chunks_exact(4).enumerate() {
        let last = index + 1 == groups;
        let pad = group.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 0 && (!last || pad > 2) {
            return Err(invalid("misplaced padding"));
        }
        let data = &group[..4 - pad];
        if data.contains(&b'=') {
            return Err(invalid("misplaced padding"));
        }
        let mut n = 0u32;
        for &symbol in data {
            n = (n << 6) | u32::from(value(symbol)?);
        }
        n <<= 6 * pad as u32;
        let produced = 3 - pad;
        let triple = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        // After the shift, the low bits hold unused data bits followed by
        // zeros. Those data bits must be zero, so each text has one encoding.
        let trailing_mask: u32 = match pad {
            0 => 0,
            1 => 0xFF,
            _ => 0xFFFF,
        };
        if n & trailing_mask != 0 {
            return Err(invalid("non-canonical trailing bits"));
        }
        out.extend_from_slice(&triple[..produced]);
    }
    Ok(out)
}

fn value(symbol: u8) -> Result<u8, Error> {
    match symbol {
        b'A'..=b'Z' => Ok(symbol - b'A'),
        b'a'..=b'z' => Ok(symbol - b'a' + 26),
        b'0'..=b'9' => Ok(symbol - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(invalid("character outside the base64 alphabet")),
    }
}

fn invalid(reason: &str) -> Error {
    Error::Model(format!("invalid base64: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::{decode, encode};

    #[test]
    fn known_vectors() {
        let cases: [(&[u8], &str); 6] = [
            (b"", ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"hello world", "aGVsbG8gd29ybGQ="),
        ];
        for (raw, text) in cases {
            assert_eq!(encode(raw), text);
            assert_eq!(decode(text).unwrap(), raw);
        }
    }

    #[test]
    fn every_byte_round_trips() {
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(decode(&encode(&all)).unwrap(), all);
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(decode("Zg=").is_err());
        assert!(decode("Z===").is_err());
        assert!(decode("Zm9v!").is_err());
        assert!(decode("Zh==").is_err(), "non-zero padding bits");
        assert!(decode("Z=g=").is_err());
    }
}
