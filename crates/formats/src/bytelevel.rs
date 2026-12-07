//! The GPT-2 "byte-level" alphabet.
//!
//! Hugging Face byte-level vocabularies write each byte as one printable
//! character. Printable bytes map to themselves. The rest map to code points
//! from U+0100 upward, in byte order.

use std::collections::HashMap;
use std::sync::OnceLock;

use maplebpe_core::Error;

struct Tables {
    to_char: [char; 256],
    to_byte: HashMap<char, u8>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut printable: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut codes = printable.clone();
        let mut next = 0u32;
        for byte in 0..256u32 {
            if !printable.contains(&byte) {
                printable.push(byte);
                codes.push(256 + next);
                next += 1;
            }
        }
        let mut to_char = ['\0'; 256];
        let mut to_byte = HashMap::with_capacity(256);
        for (byte, code) in printable.iter().zip(codes.iter()) {
            let ch = char::from_u32(*code).unwrap_or('\u{fffd}');
            to_char[*byte as usize] = ch;
            to_byte.insert(ch, *byte as u8);
        }
        Tables { to_char, to_byte }
    })
}

/// The character that stands for `byte`.
#[must_use]
pub fn byte_char(byte: u8) -> char {
    tables().to_char[usize::from(byte)]
}

/// Write `bytes` in the byte-level alphabet.
#[must_use]
pub fn encode(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| byte_char(b)).collect()
}

/// Read a byte-level string back into bytes. Any character outside the
/// alphabet is an error.
pub fn decode(text: &str) -> Result<Vec<u8>, Error> {
    let table = &tables().to_byte;
    text.chars()
        .map(|ch| {
            table.get(&ch).copied().ok_or_else(|| {
                Error::Model(format!(
                    "character U+{:04X} is not in the byte-level alphabet",
                    u32::from(ch)
                ))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{byte_char, decode, encode};

    #[test]
    fn printable_bytes_map_to_themselves() {
        assert_eq!(byte_char(b'a'), 'a');
        assert_eq!(byte_char(b'!'), '!');
    }

    #[test]
    fn space_and_newline_map_outside_ascii() {
        assert_eq!(byte_char(b' '), 'Ġ');
        assert_eq!(byte_char(b'\n'), 'Ċ');
    }

    #[test]
    fn every_byte_round_trips() {
        let all: Vec<u8> = (0..=255).collect();
        let text = encode(&all);
        assert_eq!(text.chars().count(), 256);
        assert_eq!(decode(&text).unwrap(), all);
    }

    #[test]
    fn foreign_characters_are_rejected() {
        assert!(decode("中").is_err());
        // U+00E9 is a printable byte-level character (byte 0xE9), not foreign.
        assert_eq!(decode("é").unwrap(), vec![0xE9]);
    }
}
