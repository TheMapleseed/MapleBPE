//! Run scanners shared by the hand-written pretokenizers.
//!
//! Each helper walks ASCII bytes directly and decodes UTF-8 only at
//! non-ASCII positions, so common text never pays for character decoding.

use crate::classes::{is_ascii_other, is_ascii_space, is_letter, is_other, is_space};
use crate::merge::load_word;

/// The character starting at byte `at`, if `at` is a char boundary inside
/// `text`.
#[inline]
pub(crate) fn char_at(text: &str, at: usize) -> Option<char> {
    text.get(at..)?.chars().next()
}

/// End of the run starting at `end` whose ASCII bytes satisfy `ascii_pred`
/// and whose other characters satisfy `char_pred`.
///
/// `ascii_pred` must be false for every byte `>= 0x80`, as the `u8::is_ascii_*`
/// predicates are; non-ASCII positions are decided by `char_pred` alone.
#[inline]
pub(crate) fn scan_pred(
    text: &str,
    bytes: &[u8],
    mut end: usize,
    ascii_pred: impl Fn(&u8) -> bool,
    char_pred: impl Fn(char) -> bool,
) -> usize {
    loop {
        while end < bytes.len() && ascii_pred(&bytes[end]) {
            debug_assert!(bytes[end] < 0x80, "ascii_pred accepted a non-ASCII byte");
            end += 1;
        }
        if end >= bytes.len() || bytes[end] < 0x80 {
            return end;
        }
        let Some(ch) = char_at(text, end) else {
            return end;
        };
        if !char_pred(ch) {
            return end;
        }
        end += ch.len_utf8();
    }
}

/// End of the `\p{L}` run starting at `end`, taking ASCII letters eight bytes
/// at a time.
#[inline]
pub(crate) fn run_letters(text: &str, bytes: &[u8], mut end: usize) -> usize {
    loop {
        end = ascii_letters_end(bytes, end);
        if end >= bytes.len() || bytes[end] < 0x80 {
            return end;
        }
        let Some(ch) = char_at(text, end) else {
            return end;
        };
        if !is_letter(ch) {
            return end;
        }
        end += ch.len_utf8();
    }
}

/// End of the `[^\s\p{L}\p{N}]` run starting at `end`.
#[inline]
pub(crate) fn run_other(text: &str, bytes: &[u8], end: usize) -> usize {
    scan_pred(text, bytes, end, |&b| is_ascii_other(b), is_other)
}

const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
const FOLD_CASE: u64 = 0x2020_2020_2020_2020;
/// Adds `0x80 - b'a'` to every byte: the high bit survives iff the byte is `>= b'a'`.
const GE_A: u64 = 0x1F1F_1F1F_1F1F_1F1F;
/// Adds `0x80 - (b'z' + 1)`: the high bit survives iff the byte is `> b'z'`.
const GT_Z: u64 = 0x0505_0505_0505_0505;

/// End of the run of ASCII letters starting at `end`, eight bytes at a time.
///
/// For ASCII bytes, `b | 0x20` lies in `a..=z` exactly when `b` is an ASCII
/// letter. The SWAR range test runs on whole words, and any word that contains
/// a non-ASCII byte falls back to the byte loop.
#[inline]
pub(crate) fn ascii_letters_end(bytes: &[u8], mut end: usize) -> usize {
    while let Some(word) = load_word(bytes, end) {
        if word & HIGH_BITS != 0 {
            break;
        }
        let lower = word | FOLD_CASE;
        let ge = lower.wrapping_add(GE_A);
        let past_z = lower.wrapping_add(GT_Z);
        let non_letter = HIGH_BITS & !(ge & !past_z);
        if non_letter != 0 {
            return end + (non_letter.trailing_zeros() / 8) as usize;
        }
        end += 8;
    }
    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
        end += 1;
    }
    end
}

/// A maximal `\s+` run, as found by [`space_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpaceRun {
    /// End of the run.
    pub(crate) end: usize,
    /// Start of the run's last character, or the run's start if it is empty.
    pub(crate) last_char_start: usize,
    /// End of the last `\r` or `\n` in the run, if it has one.
    pub(crate) last_newline_end: Option<usize>,
}

impl SpaceRun {
    /// Resolve `\s+(?!\S)|\s+` for a run that began at `start` in a text of
    /// `len` bytes: the whole run at the end of the text, otherwise the run
    /// minus its last character so that character can lead the next piece.
    #[inline]
    pub(crate) fn trailing_or_all(self, start: usize, len: usize) -> usize {
        if self.end == len || self.last_char_start <= start {
            self.end
        } else {
            self.last_char_start
        }
    }
}

/// Scan the `\s` run that begins at `start`, in one pass.
#[inline]
pub(crate) fn space_run(text: &str, bytes: &[u8], start: usize) -> SpaceRun {
    let mut run = SpaceRun {
        end: start,
        last_char_start: start,
        last_newline_end: None,
    };
    while run.end < bytes.len() {
        let b = bytes[run.end];
        if b < 0x80 {
            if !is_ascii_space(b) {
                break;
            }
            run.last_char_start = run.end;
            run.end += 1;
            if b == b'\r' || b == b'\n' {
                run.last_newline_end = Some(run.end);
            }
        } else {
            let Some(ch) = char_at(text, run.end) else {
                break;
            };
            if !is_space(ch) {
                break;
            }
            run.last_char_start = run.end;
            run.end += ch.len_utf8();
        }
    }
    run
}

#[cfg(test)]
mod tests {
    use super::{ascii_letters_end, run_letters, scan_pred, space_run};
    use crate::classes::is_letter;

    #[test]
    fn ascii_letter_runs_match_a_byte_loop_at_every_offset() {
        // Exhaustive over each ASCII byte, placed at every position of a word
        // longer than one SWAR chunk, so every lane of the word test is covered.
        fn naive(bytes: &[u8], mut end: usize) -> usize {
            while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            end
        }
        for byte in 0u8..0x80 {
            for offset in 0..20 {
                let mut bytes = vec![b'q'; 40];
                bytes[offset] = byte;
                for start in 0..=offset {
                    assert_eq!(
                        ascii_letters_end(&bytes, start),
                        naive(&bytes, start),
                        "byte {byte:#04x} at {offset}, start {start}"
                    );
                }
            }
        }
    }

    #[test]
    fn letter_runs_match_the_generic_scanner() {
        for text in [
            "abcdefghij klm",
            "héllo wörld",
            "Straße中文x1",
            "ǅx\u{301}y",
            "a",
        ] {
            let bytes = text.as_bytes();
            for start in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
                assert_eq!(
                    run_letters(text, bytes, start),
                    scan_pred(text, bytes, start, u8::is_ascii_alphabetic, is_letter),
                    "{text:?} from {start}"
                );
            }
        }
    }

    #[test]
    fn space_runs_record_their_last_character_and_newline() {
        let text = "a \t\n\u{a0} b";
        let run = space_run(text, text.as_bytes(), 1);
        assert_eq!(run.end, 7);
        assert_eq!(run.last_char_start, 7 - ' '.len_utf8());
        assert_eq!(run.last_newline_end, Some(4));
        assert_eq!(run.trailing_or_all(1, text.len()), 6);
        let empty = space_run(text, text.as_bytes(), 0);
        assert_eq!((empty.end, empty.last_newline_end), (0, None));
    }
}
