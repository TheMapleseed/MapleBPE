//! Unicode property tables.
//!
//! Tables come from `regex-syntax`, the crate the regex engines in this
//! workspace use, so a [`CharClass`] holds exactly the characters its pattern
//! matches under the same Unicode version. Each table is built on first use.
//! Basic Multilingual Plane characters are answered from an 8 KiB bitmap, and
//! supplementary-plane characters by binary search.

use std::cmp::Ordering;
use std::sync::OnceLock;

use regex_syntax::ParserBuilder;
use regex_syntax::hir::{Class, HirKind};

/// Code points below this are answered from the bitmap.
const BMP_END: u32 = 0x1_0000;
const BMP_WORDS: usize = (BMP_END / 64) as usize;

/// The characters matched by one regex character class, such as `\p{M}`.
#[derive(Debug)]
pub struct CharClass {
    pattern: &'static str,
    table: OnceLock<Table>,
}

#[derive(Debug)]
struct Table {
    /// Every range of the class, sorted and non-overlapping.
    ranges: Box<[(char, char)]>,
    /// One bit per Basic Multilingual Plane code point.
    bmp: Box<[u64]>,
    /// The parts of `ranges` at or above [`BMP_END`].
    supplementary: Box<[(char, char)]>,
}

impl Table {
    fn new(ranges: Box<[(char, char)]>) -> Self {
        let mut bmp = vec![0u64; BMP_WORDS].into_boxed_slice();
        let mut supplementary = Vec::new();
        for &(start, end) in &ranges {
            let (start, end) = (u32::from(start), u32::from(end));
            for code in start..=end.min(BMP_END - 1) {
                bmp[(code / 64) as usize] |= 1 << (code % 64);
            }
            if end >= BMP_END {
                let from = char::from_u32(start.max(BMP_END)).unwrap_or(char::MAX);
                let to = char::from_u32(end).unwrap_or(char::MAX);
                supplementary.push((from, to));
            }
        }
        Self {
            ranges,
            bmp,
            supplementary: supplementary.into_boxed_slice(),
        }
    }

    #[inline]
    fn contains(&self, ch: char) -> bool {
        let code = u32::from(ch);
        if code < BMP_END {
            return self.bmp[(code / 64) as usize] & (1 << (code % 64)) != 0;
        }
        self.supplementary
            .binary_search_by(|&(start, end)| {
                if end < ch {
                    Ordering::Less
                } else if start > ch {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            })
            .is_ok()
    }
}

impl CharClass {
    /// A class for `pattern`, which must be a single Unicode character class
    /// (`\p{..}`, `\s`, or a bracketed set of them). The table is built lazily.
    #[must_use]
    pub const fn new(pattern: &'static str) -> Self {
        Self {
            pattern,
            table: OnceLock::new(),
        }
    }

    /// The pattern this class was built from.
    #[must_use]
    pub const fn pattern(&self) -> &'static str {
        self.pattern
    }

    /// Sorted, non-overlapping inclusive ranges of the class. Empty when the
    /// pattern is not a single Unicode class.
    #[must_use]
    pub fn ranges(&self) -> &[(char, char)] {
        &self.table().ranges
    }

    /// Whether `ch` is in the class.
    #[inline]
    #[must_use]
    pub fn contains(&self, ch: char) -> bool {
        self.table().contains(ch)
    }

    #[inline]
    fn table(&self) -> &Table {
        self.table.get_or_init(|| Table::new(build(self.pattern)))
    }
}

fn build(pattern: &str) -> Box<[(char, char)]> {
    let Ok(hir) = ParserBuilder::new().unicode(true).build().parse(pattern) else {
        return Box::default();
    };
    match hir.kind() {
        HirKind::Class(Class::Unicode(class)) => class
            .ranges()
            .iter()
            .map(|range| (range.start(), range.end()))
            .collect(),
        // A class of one character, such as `\p{Zl}`, parses as a literal.
        HirKind::Literal(literal) => {
            let mut chars = std::str::from_utf8(&literal.0).unwrap_or_default().chars();
            match (chars.next(), chars.next()) {
                (Some(only), None) => Box::new([(only, only)]),
                _ => Box::default(),
            }
        }
        _ => Box::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::CharClass;

    #[test]
    fn classes_answer_membership_from_their_tables() {
        static MARKS: CharClass = CharClass::new(r"\p{M}");
        assert!(MARKS.contains('\u{301}'));
        assert!(MARKS.contains('\u{FE20}'));
        assert!(!MARKS.contains('a'));
        assert!(!MARKS.contains('中'));
        assert_eq!(MARKS.pattern(), r"\p{M}");
        let ranges = MARKS.ranges();
        assert!(ranges.windows(2).all(|pair| pair[0].1 < pair[1].0));
    }

    #[test]
    fn bitmap_and_range_lookups_agree_for_every_character() {
        static CLASSES: [CharClass; 3] = [
            CharClass::new(r"\p{M}"),
            CharClass::new(r"\p{L}"),
            CharClass::new(r"[\p{Cf}\p{Co}]"),
        ];
        for class in &CLASSES {
            let ranges = class.ranges();
            let mut next = 0;
            for ch in (0u32..=0x10FFFF).filter_map(char::from_u32) {
                while next < ranges.len() && ranges[next].1 < ch {
                    next += 1;
                }
                let expected = next < ranges.len() && ranges[next].0 <= ch;
                assert_eq!(class.contains(ch), expected, "{} {ch:?}", class.pattern());
            }
        }
    }

    #[test]
    fn single_character_classes_are_not_empty() {
        static LINE_SEPARATOR: CharClass = CharClass::new(r"\p{Zl}");
        assert_eq!(LINE_SEPARATOR.ranges(), &[('\u{2028}', '\u{2028}')]);
        assert!(LINE_SEPARATOR.contains('\u{2028}'));
    }

    #[test]
    fn non_class_patterns_build_an_empty_table() {
        static NOT_A_CLASS: CharClass = CharClass::new("ab");
        static INVALID: CharClass = CharClass::new(r"\p{NoSuchProperty}");
        assert!(NOT_A_CLASS.ranges().is_empty());
        assert!(INVALID.ranges().is_empty());
    }
}
