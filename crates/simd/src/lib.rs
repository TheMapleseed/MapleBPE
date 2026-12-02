//! Byte-class run scanning with SIMD fast paths.
//!
//! Each public function returns where a run of bytes of one ASCII class ends,
//! starting from a given offset. The classes are the ones the pretokenizers and
//! the hidden-character scan need:
//!
//! * [`letters_end`]: ASCII letters `[A-Za-z]`.
//! * [`other_end`]: ASCII bytes that are not `\s`, not letters, and not digits
//!   (the `[^\s\p{L}\p{N}]` class restricted to ASCII).
//! * [`visible_end`]: visible ASCII (`0x20..=0x7E`) plus tab, line feed, and
//!   carriage return.
//!
//! A byte of `0x80` or more is never in any of these classes, so a run stops
//! at the first non-ASCII byte. Callers decode that character themselves.
//!
//! # Unsafe code
//!
//! This crate is the only place in the workspace where `unsafe` is allowed. It
//! is confined to the `neon` (aarch64) and `sse2` (x86_64) modules, where each
//! intrinsic call sits next to the slice bounds it relies on. NEON is part of
//! the aarch64 baseline and SSE2 part of the x86_64 baseline, so the intrinsics
//! need no runtime feature check. The `scalar` module is the reference the SIMD
//! code is tested against, and it is what other targets use.
//!
//! Every public function is safe and total: for any `start`, it returns a value
//! in `start..=bytes.len()` (or `start` itself when `start` is past the end).

#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

mod scalar;

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon;

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod sse2;

#[cfg(target_arch = "aarch64")]
use neon as arch;
#[cfg(target_arch = "x86_64")]
use sse2 as arch;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use scalar as arch;

/// End of the ASCII-letter run that starts at `start`.
#[must_use]
pub fn letters_end(bytes: &[u8], start: usize) -> usize {
    arch::letters_end(bytes, start)
}

/// End of the ASCII "other" run (`[^\s\p{L}\p{N}]` on ASCII) starting at `start`.
#[must_use]
pub fn other_end(bytes: &[u8], start: usize) -> usize {
    arch::other_end(bytes, start)
}

/// End of the visible-ASCII run (`0x20..=0x7E`, tab, LF, CR) starting at `start`.
#[must_use]
pub fn visible_end(bytes: &[u8], start: usize) -> usize {
    arch::visible_end(bytes, start)
}

#[cfg(test)]
mod tests {
    use super::{letters_end, other_end, scalar, visible_end};

    type Scan = fn(&[u8], usize) -> usize;

    const PAIRS: [(&str, Scan, Scan); 3] = [
        ("letters", letters_end, scalar::letters_end),
        ("other", other_end, scalar::other_end),
        ("visible", visible_end, scalar::visible_end),
    ];

    /// Every byte value, placed at every position of a buffer that is otherwise
    /// filled with each representative byte, so each lane of each block is hit.
    #[test]
    fn every_byte_value_at_every_position_matches_scalar() {
        let fillers = [b'a', b'Z', b'7', b' ', b'.', b'\n', 0x00, 0x80, 0x7F];
        for &(name, fast, reference) in &PAIRS {
            for filler in fillers {
                for byte in 0u8..=255 {
                    for at in 0..40 {
                        let mut bytes = vec![filler; 40];
                        bytes[at] = byte;
                        for start in 0..=bytes.len() {
                            assert_eq!(
                                fast(&bytes, start),
                                reference(&bytes, start),
                                "{name}: filler {filler:#04x}, byte {byte:#04x} at {at}, start {start}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Pseudo-random buffers of every length up to a few blocks, from every start.
    #[test]
    fn random_buffers_match_scalar() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in 0..=70 {
            for _ in 0..200 {
                let bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                for &(name, fast, reference) in &PAIRS {
                    for start in 0..=len {
                        assert_eq!(
                            fast(&bytes, start),
                            reference(&bytes, start),
                            "{name}: {bytes:?} from {start}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn starts_past_the_end_return_the_start() {
        let bytes = b"abc";
        assert_eq!(letters_end(bytes, 3), 3);
        assert_eq!(letters_end(bytes, 10), 10);
        assert_eq!(other_end(bytes, 99), 99);
        assert_eq!(visible_end(bytes, 99), 99);
    }

    #[test]
    fn runs_stop_where_the_class_ends() {
        assert_eq!(letters_end(b"hello world", 0), 5);
        assert_eq!(letters_end("x\u{e9}y".as_bytes(), 0), 1);
        assert_eq!(other_end(b"!?.  a", 0), 3);
        assert_eq!(visible_end(b"ab\tcd\x01", 0), 5);
        assert_eq!(visible_end("ab\u{e9}".as_bytes(), 0), 2);
    }
}
