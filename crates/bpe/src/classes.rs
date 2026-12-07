//! Unicode character classes for the hand-written pretokenizers.
//!
//! The tables come from [`maplebpe_core::unicode`], built from the same Unicode data the regex engines use,
//! so these classes match `\p{L}`, `\p{N}`, `\p{M}`, `\s`, and the subword
//! letter subsets exactly. ASCII takes an inline fast path and never touches
//! the tables.

use maplebpe_core::unicode::CharClass;

static LETTERS: CharClass = CharClass::new(r"\p{L}");
static NUMBERS: CharClass = CharClass::new(r"\p{N}");
static SPACES: CharClass = CharClass::new(r"\s");
static MARKS: CharClass = CharClass::new(r"\p{M}");
static SUBWORD_UPPER: CharClass = CharClass::new(r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]");
static SUBWORD_LOWER: CharClass = CharClass::new(r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]");

/// `\p{L}`: any letter.
#[inline]
#[must_use]
pub(crate) fn is_letter(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    LETTERS.contains(ch)
}

/// `[^\s\p{L}\p{N}]`: the "other" class shared by the GPT-2 and cl100k patterns.
#[inline]
#[must_use]
pub(crate) fn is_other(ch: char) -> bool {
    !is_space(ch) && !is_letter(ch) && !is_number(ch)
}

/// `\p{N}`: any number, including digits of other scripts.
#[inline]
#[must_use]
pub(crate) fn is_number(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_digit();
    }
    NUMBERS.contains(ch)
}

/// `\s`: Unicode White_Space.
#[inline]
#[must_use]
pub(crate) fn is_space(ch: char) -> bool {
    if ch.is_ascii() {
        return is_ascii_space(ch as u8);
    }
    SPACES.contains(ch)
}

/// `\p{M}`: any combining mark.
#[inline]
#[must_use]
pub(crate) fn is_mark(ch: char) -> bool {
    if ch.is_ascii() {
        return false;
    }
    MARKS.contains(ch)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`.
#[inline]
#[must_use]
pub(crate) fn is_subword_upper(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_uppercase();
    }
    SUBWORD_UPPER.contains(ch)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`.
#[inline]
#[must_use]
pub(crate) fn is_subword_lower(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_lowercase();
    }
    SUBWORD_LOWER.contains(ch)
}

/// ASCII bytes that match `\s`.
#[inline]
#[must_use]
pub(crate) const fn is_ascii_space(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
}

/// ASCII bytes that are neither `\s`, `\p{L}`, nor `\p{N}` (valid for bytes `< 0x80`).
#[inline]
#[must_use]
pub(crate) const fn is_ascii_other(byte: u8) -> bool {
    byte < 0x80 && !is_ascii_space(byte) && !byte.is_ascii_alphabetic() && !byte.is_ascii_digit()
}

/// Length in bytes of a case-insensitive English contraction (`(?i:'s|'t|'re|'ve|'m|'ll|'d)`)
/// at the start of `rest`, or `None`.
///
/// Includes `\u{017F}` (Latin small letter long s), which Unicode case folding
/// maps to `'s'`.
#[inline]
#[must_use]
pub(crate) fn icase_contraction_len(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.first().copied() != Some(b'\'') {
        return None;
    }
    if let Some(&b1) = bytes.get(1)
        && b1 < 0x80
    {
        let lower1 = b1.to_ascii_lowercase();
        if matches!(lower1, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
        if let Some(&b2) = bytes.get(2)
            && b2 < 0x80
            && matches!(
                (lower1, b2.to_ascii_lowercase()),
                (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
            )
        {
            return Some(3);
        }
        return None;
    }
    let mut chars = rest.chars();
    chars.next()?;
    let second = chars.next()?;
    if second == '\u{017F}' {
        return Some(1 + second.len_utf8());
    }
    None
}

#[cfg(test)]
mod tests {
    use fancy_regex::Regex;

    use super::{is_letter, is_mark, is_number, is_space, is_subword_lower, is_subword_upper};

    /// Every Unicode scalar value, in order, with surrogates excluded.
    fn all_chars() -> impl Iterator<Item = char> {
        (0u32..=0x10FFFF).filter_map(char::from_u32)
    }

    /// Check one predicate against the regex it must equal, over every
    /// scalar value. One regex pass covers all characters at once.
    fn assert_matches_regex(pattern: &str, predicate: fn(char) -> bool) {
        let regex = Regex::new(pattern).unwrap();
        let all: String = all_chars().collect();
        let mut matched = Vec::new();
        for found in regex.find_iter(&all) {
            let found = found.unwrap();
            matched.push(found.as_str().chars().next().unwrap());
        }
        let expected: Vec<char> = all_chars().filter(|&ch| predicate(ch)).collect();
        assert_eq!(matched, expected, "predicate disagrees with {pattern}");
    }

    #[test]
    fn classes_match_their_regex_properties() {
        assert_matches_regex(r"\p{L}", is_letter);
        assert_matches_regex(r"\p{N}", is_number);
        assert_matches_regex(r"\s", is_space);
        assert_matches_regex(r"\p{M}", is_mark);
        assert_matches_regex(r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", is_subword_upper);
        assert_matches_regex(r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", is_subword_lower);
    }
}
