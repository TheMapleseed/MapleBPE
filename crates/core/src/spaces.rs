//! Opt-in folding of space lookalikes.
//!
//! Unicode has many visible space characters besides U+0020: no-break,
//! en, em, thin, hair, narrow no-break, ideographic and others. They render
//! like a space but are different bytes, so `a\u{00A0}b` and `a b` tokenize
//! differently. That lets text slip past filters that match on plain spaces,
//! and it spends vocabulary on near-duplicate tokens.
//!
//! Folding replaces every space separator (general category `Zs`) other than
//! U+0020 with U+0020. It is off by default because some text uses these
//! characters on purpose, such as French punctuation spacing and CJK layout.
//! When a model enables it, training and encoding both fold, so the model only
//! ever sees plain spaces.

use std::borrow::Cow;

/// Whether `ch` is a space separator (`Zs`) other than U+0020.
#[inline]
#[must_use]
pub const fn is_space_lookalike(ch: char) -> bool {
    matches!(
        ch,
        '\u{00A0}'                  // no-break space
        | '\u{1680}'                // ogham space mark
        | '\u{2000}'
            ..='\u{200A}'   // en quad through hair space
        | '\u{202F}'                // narrow no-break space
        | '\u{205F}'                // medium mathematical space
        | '\u{3000}' // ideographic space
    )
}

/// Whether `byte` can start the UTF-8 encoding of a space lookalike.
#[inline]
const fn may_start_lookalike(byte: u8) -> bool {
    matches!(byte, 0xC2 | 0xE1 | 0xE2 | 0xE3)
}

/// Byte offset of the first space lookalike in `text`, if any.
fn first_lookalike(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while let Some(skip) = bytes[index..].iter().position(|&b| may_start_lookalike(b)) {
        index += skip;
        let ch = text.get(index..)?.chars().next()?;
        if is_space_lookalike(ch) {
            return Some(index);
        }
        index += ch.len_utf8();
    }
    None
}

/// Replace every space lookalike in `text` with U+0020.
///
/// Returns the text unchanged when it has none, so the common case does not
/// allocate. Every lookalike is two or three bytes, so the result is never
/// longer than the input.
#[must_use]
pub fn fold(text: &str) -> Cow<'_, str> {
    let Some(first) = first_lookalike(text) else {
        return Cow::Borrowed(text);
    };
    let mut folded = String::with_capacity(text.len());
    folded.push_str(text.get(..first).unwrap_or_default());
    for ch in text.get(first..).unwrap_or_default().chars() {
        folded.push(if is_space_lookalike(ch) { ' ' } else { ch });
    }
    Cow::Owned(folded)
}

/// [`fold`] for text that may already be owned, reusing it when nothing
/// changes.
#[must_use]
pub fn fold_cow(text: Cow<'_, str>) -> Cow<'_, str> {
    match text {
        Cow::Borrowed(borrowed) => fold(borrowed),
        Cow::Owned(owned) => match fold(&owned) {
            Cow::Borrowed(_) => Cow::Owned(owned),
            Cow::Owned(folded) => Cow::Owned(folded),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{fold, fold_cow, is_space_lookalike, may_start_lookalike};
    use crate::unicode::CharClass;

    #[test]
    fn lookalikes_are_exactly_the_space_separators_other_than_space() {
        static SPACE_SEPARATORS: CharClass = CharClass::new(r"\p{Zs}");
        for ch in (0u32..=0x10FFFF).filter_map(char::from_u32) {
            assert_eq!(
                is_space_lookalike(ch),
                ch != ' ' && SPACE_SEPARATORS.contains(ch),
                "{ch:?}"
            );
        }
    }

    #[test]
    fn every_lookalike_starts_with_a_scanned_lead_byte() {
        for ch in (0u32..=0x10FFFF)
            .filter_map(char::from_u32)
            .filter(|&ch| is_space_lookalike(ch))
        {
            let mut buf = [0u8; 4];
            let lead = ch.encode_utf8(&mut buf).as_bytes()[0];
            assert!(may_start_lookalike(lead), "{ch:?}");
        }
    }

    #[test]
    fn folding_replaces_lookalikes_and_nothing_else() {
        let text = "a\u{00A0}b\u{2009}c\u{3000}d \u{202F}e é 中 \u{2028}\u{200B}";
        assert_eq!(fold(text), "a b c d  e é 中 \u{2028}\u{200B}");
    }

    #[test]
    fn text_without_lookalikes_is_borrowed() {
        for text in ["plain text", "Größe ¢ 中文 \u{2010}", ""] {
            assert!(matches!(fold(text), Cow::Borrowed(_)), "{text:?}");
        }
        let owned: Cow<'_, str> = Cow::Owned("already owned".to_owned());
        assert_eq!(fold_cow(owned), "already owned");
        assert_eq!(fold_cow(Cow::Owned("x\u{A0}y".to_owned())), "x y");
    }
}
