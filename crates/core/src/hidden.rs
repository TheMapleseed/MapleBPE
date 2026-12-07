//! Hidden-character policy.
//!
//! Invisible and formatting characters are a common way to smuggle text past
//! reviewers, filters, and language models. A tokenizer keeps them as distinct
//! tokens, so a model can read what a person reviewing the text cannot see:
//!
//! * Unicode tag characters (U+E0000..=U+E007F) mirror ASCII one to one
//!   ("ASCII smuggling"), and carry hidden prompt injections and phishing text.
//! * Variation selectors (VS1..=VS256) can encode arbitrary bytes, and appending
//!   them changes how a prompt tokenizes without changing how it looks.
//! * Zero-width characters and invisible operators (U+200B, U+200C, U+2062,
//!   U+2064, ...) can encode binary payloads ("Sneaky Bits").
//! * Bidirectional controls reorder what is displayed relative to what is
//!   stored ("Trojan Source", CVE-2021-42574; see UTS #55).
//! * Blank-rendering letters and symbols, such as the Hangul fillers and
//!   U+2800 BRAILLE PATTERN BLANK, look like spaces but match neither `\s` nor
//!   the default-ignorable property, so property-based filters miss them.
//!
//! By default every tokenizer in this workspace rejects such characters in both
//! input text and training corpora.
//!
//! [`is_hidden`] covers, and a test checks against the Unicode data, every
//! character in the general categories `Cc` (except tab, line feed and
//! carriage return), `Cf`, `Co`, `Zl` and `Zp`, and in the properties
//! `Default_Ignorable_Code_Point`, `Variation_Selector` and
//! `Noncharacter_Code_Point`, which together are the invisible and
//! non-text classes UTS #39 restricts in identifiers. On top of those it adds
//! the blank-rendering characters U+2800, U+16FE4 and U+1D159.
//!
//! Text is also limited to [`MAX_COMBINING_MARKS`] combining marks in a row.
//! Longer stacks ("Zalgo" text) break filters and layout and have no
//! linguistic use: UAX #15 picks the same bound for its Stream-Safe Text
//! Format as "significantly beyond what is required for any linguistic or
//! technical usage".
//!
//! A carriage return (U+000D) is allowed only when it is immediately followed
//! by a line feed (Windows `\r\n`). A lone CR moves a terminal cursor to the
//! start of the line and can hide what was written before it; Unix `\n` and
//! Windows `\r\n` are unaffected.
//!
//! Visible space lookalikes such as U+00A0 NO-BREAK SPACE and U+3000
//! IDEOGRAPHIC SPACE are ordinary `\s` whitespace, which every pretokenizer
//! already treats as whitespace, so they are not hidden.

use std::borrow::Cow;
use std::sync::OnceLock;

use crate::error::Error;
use crate::unicode::CharClass;

/// Most combining marks (`\p{M}`) allowed in a row: the UAX #15 stream-safe
/// bound on consecutive non-starters.
pub const MAX_COMBINING_MARKS: usize = 30;

static COMBINING_MARKS: CharClass = CharClass::new(r"\p{M}");

/// Byte lookup table: `true` for visible ASCII (`\t`, `\n`, `\r`, `0x20..=0x7E`),
/// `false` for ASCII controls (`0x00..=0x1F` except `\t\n\r`, plus `0x7F`) and
/// all UTF-8 multi-byte bytes (`0x80..=0xFF`).
const ASCII_VISIBLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b'\t' as usize] = true;
    table[b'\n' as usize] = true;
    table[b'\r' as usize] = true;
    let mut byte = 0x20usize;
    while byte <= 0x7E {
        table[byte] = true;
        byte += 1;
    }
    table
};

/// What to do with hidden characters in input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HiddenPolicy {
    /// Fail with [`Error::HiddenCharacter`]. This is the default.
    #[default]
    Reject,
    /// Remove hidden characters before tokenizing.
    Strip,
    /// Allow hidden characters through unchanged. Use only when the input is trusted.
    Allow,
}

impl HiddenPolicy {
    /// Name used in model files and on the command line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            HiddenPolicy::Reject => "reject",
            HiddenPolicy::Strip => "strip",
            HiddenPolicy::Allow => "allow",
        }
    }

    /// Parse a policy name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "reject" => Some(HiddenPolicy::Reject),
            "strip" => Some(HiddenPolicy::Strip),
            "allow" => Some(HiddenPolicy::Allow),
            _ => None,
        }
    }
}

/// Whether `ch` is an invisible, formatting, control, private-use, or
/// noncharacter code point. Tab, line feed, and carriage return are allowed.
#[must_use]
pub fn is_hidden(ch: char) -> bool {
    if ch.is_ascii() {
        return !ASCII_VISIBLE[ch as usize];
    }
    if ch.is_control() {
        return true;
    }
    let code = u32::from(ch);
    if (code & 0xFFFE) == 0xFFFE || (0xFDD0..=0xFDEF).contains(&code) {
        return true;
    }
    matches!(
        code,
        0x00AD                  // soft hyphen
        | 0x034F                // combining grapheme joiner
        | 0x0600..=0x0605       // arabic number signs and format marks
        | 0x061C                // arabic letter mark
        | 0x06DD                // arabic end of ayah
        | 0x070F                // syriac abbreviation mark
        | 0x0890..=0x0891       // arabic pound and piastre marks above
        | 0x08E2                // arabic disputed end of ayah
        | 0x115F | 0x1160       // hangul choseong / jungseong fillers
        | 0x17B4 | 0x17B5       // khmer inherent vowels
        | 0x180B..=0x180F       // mongolian variation selectors and vowel separator
        | 0x200B..=0x200F       // zero-width space, joiners, direction marks
        | 0x2028 | 0x2029       // line and paragraph separators
        | 0x202A..=0x202E       // bidirectional embedding and override
        | 0x2060..=0x206F       // word joiner, invisible operators, deprecated format
        | 0x2800                // braille pattern blank
        | 0x3164                // hangul filler
        | 0xFE00..=0xFE0F       // variation selectors
        | 0xFEFF                // byte order mark / zero-width no-break space
        | 0xFFA0                // halfwidth hangul filler
        | 0xFFF0..=0xFFF8       // reserved default-ignorable specials
        | 0xFFF9..=0xFFFB       // interlinear annotation controls
        | 0x110BD | 0x110CD     // kaithi number signs
        | 0x13430..=0x1343F     // egyptian hieroglyph format controls
        | 0x16FE4               // khitan small script filler (blank glyph)
        | 0x1BCA0..=0x1BCA3     // shorthand format controls
        | 0x1D159               // musical symbol null notehead (blank glyph)
        | 0x1D173..=0x1D17A     // musical format controls
        | 0xE000..=0xF8FF       // private use
        | 0xE0000..=0xE0FFF     // tags, variation selectors supplement, reserved default-ignorables
        | 0xF0000..=0x10FFFF    // supplementary private use areas and planes 15-16
    )
}

/// What kind of hidden character `ch` is, for error messages and reports, or
/// `None` when [`is_hidden`] is false.
#[must_use]
pub fn describe(ch: char) -> Option<&'static str> {
    if !is_hidden(ch) {
        return None;
    }
    let code = u32::from(ch);
    Some(match code {
        _ if ch.is_control() => "control character",
        _ if (code & 0xFFFE) == 0xFFFE || (0xFDD0..=0xFDEF).contains(&code) => "noncharacter",
        0xE0000..=0xE007F => "Unicode tag character (ASCII smuggling)",
        0x180B..=0x180D | 0x180F | 0xFE00..=0xFE0F | 0xE0100..=0xE01EF => "variation selector",
        0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069 => "bidirectional control",
        0x200B..=0x200D | 0x2060..=0x2064 | 0xFEFF | 0x034F => "zero-width character",
        0x2028 | 0x2029 => "line or paragraph separator",
        0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x2800 | 0x3164 | 0xFFA0 | 0x16FE4 | 0x1D159 => {
            "blank-rendering character"
        }
        0xE000..=0xF8FF | 0xF0000..=0x10FFFF => "private-use character",
        0xE0080..=0xE00FF | 0xE01F0..=0xE0FFF | 0xFFF0..=0xFFF8 | 0x2065 => {
            "reserved default-ignorable code point"
        }
        _ => "invisible format character",
    })
}

/// `text` with every control character (newlines and tabs included) and every
/// [`is_hidden`] character written as `\u{..}`, so it can be shown in a
/// one-line message, log, or terminal without moving the cursor, sending
/// terminal escape sequences, reordering what follows, or hiding anything.
///
/// Returns the text unchanged, without allocating, when nothing needs escaping.
#[must_use]
pub fn escape_for_display(text: &str) -> Cow<'_, str> {
    let needs_escape = |ch: char| ch.is_control() || is_hidden(ch);
    let Some(first) = text.find(needs_escape) else {
        return Cow::Borrowed(text);
    };
    let mut shown = String::with_capacity(text.len() + 8);
    shown.push_str(&text[..first]);
    for ch in text[first..].chars() {
        if needs_escape(ch) {
            shown.push_str(&format!("\\u{{{:x}}}", u32::from(ch)));
        } else {
            shown.push(ch);
        }
    }
    Cow::Owned(shown)
}

/// Whether `ch` is a combining mark (`\p{M}`). Marks start at U+0300, so
/// earlier characters skip the table.
#[inline]
fn is_combining_mark(ch: char) -> bool {
    u32::from(ch) >= 0x300 && COMBINING_MARKS.contains(ch)
}

/// The first thing in a text that the policy does not allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Finding {
    /// A character for which [`is_hidden`] is true.
    Hidden { byte_offset: usize, ch: char },
    /// The combining mark that makes a run longer than [`MAX_COMBINING_MARKS`].
    Stacked { byte_offset: usize },
    /// A carriage return not followed by a line feed.
    LoneCr { byte_offset: usize },
    /// The scan stopped somewhere other than a character boundary. The text
    /// is refused under every checking policy rather than passed unchecked.
    Lost,
}

impl Finding {
    const fn byte_offset(self) -> Option<usize> {
        match self {
            Finding::Hidden { byte_offset, .. }
            | Finding::Stacked { byte_offset }
            | Finding::LoneCr { byte_offset } => Some(byte_offset),
            Finding::Lost => None,
        }
    }

    fn into_error(self) -> Error {
        match self {
            Finding::Hidden { byte_offset, ch } => Error::HiddenCharacter {
                codepoint: u32::from(ch),
                byte_offset,
            },
            Finding::Stacked { byte_offset } => Error::CombiningMarkRun {
                byte_offset,
                maximum: MAX_COMBINING_MARKS,
            },
            Finding::LoneCr { byte_offset } => Error::LoneCarriageReturn { byte_offset },
            Finding::Lost => Error::Internal("hidden-character scan lost its place in the text"),
        }
    }
}

/// One bit per Basic Multilingual Plane code point: set when the character is
/// hidden or a combining mark, the only characters the scan must look at.
static NOTABLE_BMP: OnceLock<Box<[u64]>> = OnceLock::new();

fn notable_bmp() -> &'static [u64] {
    NOTABLE_BMP.get_or_init(|| {
        let mut bits = vec![0u64; 0x1_0000 / 64].into_boxed_slice();
        for ch in (0u32..0x1_0000).filter_map(char::from_u32) {
            if is_hidden(ch) || is_combining_mark(ch) {
                let code = u32::from(ch);
                bits[(code / 64) as usize] |= 1 << (code % 64);
            }
        }
        bits
    })
}

/// Whether `ch` may be hidden or a combining mark. False means it is neither.
#[inline]
fn is_notable(table: &[u64], ch: char) -> bool {
    let code = u32::from(ch);
    match table.get((code / 64) as usize) {
        Some(word) => word & (1 << (code % 64)) != 0,
        None => true,
    }
}

/// Whether `byte` is visible ASCII that the bulk skip may jump over. Carriage
/// return is excluded so each `\r` is inspected: only `\r\n` is allowed.
#[inline]
const fn skippable_ascii(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | 0x20..=0x7E)
}

/// End of the visible ASCII run starting at `index`, 16 bytes at a time via a
/// branchless inner loop that LLVM auto-vectorizes. Stops before a carriage
/// return so the lone-CR rule can look at what follows it.
#[inline]
fn skip_visible_ascii(bytes: &[u8], mut index: usize) -> usize {
    let (chunks, _) = bytes[index..].as_chunks::<16>();
    for chunk in chunks {
        let mut ok = true;
        for &b in chunk {
            ok &= skippable_ascii(b);
        }
        if !ok {
            break;
        }
        index += 16;
    }
    while index < bytes.len() && skippable_ascii(bytes[index]) {
        index += 1;
    }
    index
}

/// First hidden character or over-long combining-mark run in `text`, if any.
///
/// Visible ASCII is skipped in bulk. Each stretch of other characters is
/// decoded once, and Basic Multilingual Plane characters that are neither
/// hidden nor marks are dismissed with one bit test. ASCII is never a
/// combining mark, so any visible ASCII ends the current run.
fn first_finding(text: &str) -> Option<Finding> {
    let bytes = text.as_bytes();
    let notable = notable_bmp();
    let mut index = 0;
    let mut marks = 0usize;
    while index < bytes.len() {
        let after_ascii = skip_visible_ascii(bytes, index);
        if after_ascii > index {
            marks = 0;
            index = after_ascii;
        }
        let Some(rest) = text.get(index..) else {
            return Some(Finding::Lost);
        };
        let mut consumed = rest.len();
        for (offset, ch) in rest.char_indices() {
            if ch == '\r' {
                marks = 0;
                let next = rest.as_bytes().get(offset + 1).copied();
                if next != Some(b'\n') {
                    return Some(Finding::LoneCr {
                        byte_offset: index + offset,
                    });
                }
                continue;
            }
            if ch.is_ascii() && ASCII_VISIBLE[ch as usize] {
                consumed = offset;
                break;
            }
            if !is_notable(notable, ch) {
                marks = 0;
                continue;
            }
            let byte_offset = index + offset;
            if is_hidden(ch) {
                return Some(Finding::Hidden { byte_offset, ch });
            }
            if is_combining_mark(ch) {
                marks += 1;
                if marks > MAX_COMBINING_MARKS {
                    return Some(Finding::Stacked { byte_offset });
                }
            } else {
                marks = 0;
            }
        }
        index += consumed;
    }
    None
}

/// Apply `policy` to `text`.
///
/// [`HiddenPolicy::Reject`] fails on the first hidden character, on a lone
/// carriage return, or on a run of more than [`MAX_COMBINING_MARKS`] combining
/// marks. [`HiddenPolicy::Strip`] removes hidden characters, lone carriage
/// returns, and every mark past the limit in each run.
///
/// Returns the text unchanged when there is nothing to reject or remove, so
/// the common case does not allocate.
pub fn apply(text: &str, policy: HiddenPolicy) -> Result<Cow<'_, str>, Error> {
    let found = match policy {
        HiddenPolicy::Allow => None,
        HiddenPolicy::Reject | HiddenPolicy::Strip => first_finding(text),
    };
    let Some(finding) = found else {
        return Ok(Cow::Borrowed(text));
    };
    let Some(byte_offset) = finding
        .byte_offset()
        .filter(|_| policy == HiddenPolicy::Strip)
    else {
        return Err(finding.into_error());
    };
    let Some(clean_prefix) = text.get(..byte_offset) else {
        return Err(Finding::Lost.into_error());
    };
    // The prefix holds no hidden characters, so its trailing marks are the
    // start of the run that the rest of the text continues.
    let mut marks = clean_prefix
        .chars()
        .rev()
        .take_while(|&c| is_combining_mark(c))
        .take(MAX_COMBINING_MARKS)
        .count();
    let notable = notable_bmp();
    let mut cleaned = String::with_capacity(text.len());
    cleaned.push_str(clean_prefix);
    let Some(rest) = text.get(byte_offset..) else {
        return Err(Finding::Lost.into_error());
    };
    let bytes = rest.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(ch) = rest[pos..].chars().next() else {
            return Err(Finding::Lost.into_error());
        };
        let width = ch.len_utf8();
        if ch == '\r' {
            marks = 0;
            if bytes.get(pos + 1) == Some(&b'\n') {
                cleaned.push('\r');
            }
            pos += width;
            continue;
        }
        if !is_notable(notable, ch) {
            marks = 0;
            cleaned.push(ch);
            pos += width;
            continue;
        }
        if is_hidden(ch) {
            pos += width;
            continue;
        }
        if is_combining_mark(ch) {
            marks += 1;
            if marks > MAX_COMBINING_MARKS {
                pos += width;
                continue;
            }
        } else {
            marks = 0;
        }
        cleaned.push(ch);
        pos += width;
    }
    Ok(Cow::Owned(cleaned))
}

#[cfg(test)]
mod tests {
    use super::{HiddenPolicy, MAX_COMBINING_MARKS, apply, describe, is_hidden};
    use crate::unicode::CharClass;

    /// Every scalar value in `class`, which must not be empty.
    fn members(class: &CharClass) -> Vec<char> {
        let chars: Vec<char> = class
            .ranges()
            .iter()
            .flat_map(|&(start, end)| start..=end)
            .collect();
        assert!(!chars.is_empty(), "{} is empty", class.pattern());
        chars
    }

    /// The invisible and non-text classes the table must cover.
    static COVERED: [CharClass; 8] = [
        CharClass::new(r"[\p{Cc}--[\t\n\r]]"),
        CharClass::new(r"\p{Cf}"),
        CharClass::new(r"\p{Co}"),
        CharClass::new(r"\p{Zl}"),
        CharClass::new(r"\p{Zp}"),
        CharClass::new(r"\p{Default_Ignorable_Code_Point}"),
        CharClass::new(r"\p{Variation_Selector}"),
        CharClass::new(r"\p{Noncharacter_Code_Point}"),
    ];

    /// Hidden characters outside every [`COVERED`] class: visible-category
    /// characters that render as blank space.
    const BLANK_RENDERING: &[char] = &['\u{2800}', '\u{16FE4}', '\u{1D159}'];

    #[test]
    fn every_invisible_unicode_class_is_hidden() {
        for class in &COVERED {
            for ch in members(class) {
                assert!(
                    is_hidden(ch),
                    "U+{:04X} is in {} but not hidden",
                    u32::from(ch),
                    class.pattern()
                );
            }
        }
    }

    #[test]
    fn every_hidden_character_is_in_a_covered_class() {
        let unexplained: Vec<String> = (0u32..=0x10FFFF)
            .filter_map(char::from_u32)
            .filter(|&ch| is_hidden(ch))
            .filter(|ch| !BLANK_RENDERING.contains(ch))
            .filter(|&ch| !COVERED.iter().any(|class| class.contains(ch)))
            .map(|ch| format!("U+{:04X}", u32::from(ch)))
            .collect();
        assert!(
            unexplained.is_empty(),
            "hidden but in no covered class: {unexplained:?}"
        );
        for &ch in BLANK_RENDERING {
            assert!(is_hidden(ch), "{ch:?} should be hidden");
        }
    }

    #[test]
    fn every_hidden_character_has_a_description() {
        for ch in (0u32..=0x10FFFF).filter_map(char::from_u32) {
            assert_eq!(describe(ch).is_some(), is_hidden(ch), "{ch:?}");
        }
        assert_eq!(
            describe('\u{E0041}'),
            Some("Unicode tag character (ASCII smuggling)")
        );
        assert_eq!(describe('\u{202E}'), Some("bidirectional control"));
        assert_eq!(describe('\u{E0100}'), Some("variation selector"));
        assert_eq!(describe('\u{2800}'), Some("blank-rendering character"));
        assert_eq!(describe('\u{16FE4}'), Some("blank-rendering character"));
        assert_eq!(describe('\u{2062}'), Some("zero-width character"));
        assert_eq!(describe('a'), None);
    }

    #[test]
    fn ordinary_text_is_never_hidden() {
        for ch in "aZ 09.,!?\t\n\r é 你 👋 ñ \u{a0}\u{3000}\u{2009}⠁".chars() {
            assert!(!is_hidden(ch), "{ch:?} should be visible");
        }
    }

    #[test]
    fn smuggling_characters_are_hidden() {
        for code in [
            0x200B, 0x200C, 0x200D, 0x202E, 0x2066, 0x2062, 0x2064, 0xFEFF, 0xFE0F, 0xE0041,
            0xE0100, 0x00AD, 0x0007, 0x007F, 0xE000, 0xFFFF, 0x1FFFE, 0x0085, 0x0600, 0x06DD,
            0x070F, 0x0890, 0x08E2, 0x2028, 0x2029, 0xFFF0, 0x110BD, 0x110CD, 0x13430, 0x1343F,
            0x1D159, 0x2800, 0x115F, 0x1160, 0x3164, 0xFFA0, 0xE0001, 0xE007F, 0xE0080, 0xE01F0,
            0xE0FFF, 0x16FE4,
        ] {
            let ch = char::from_u32(code).unwrap();
            assert!(is_hidden(ch), "U+{code:04X} should be hidden");
        }
    }

    #[test]
    fn a_carriage_return_is_allowed_only_before_a_line_feed() {
        assert!(matches!(
            apply("a\r\nb", HiddenPolicy::Reject).unwrap(),
            std::borrow::Cow::Borrowed("a\r\nb")
        ));
        assert!(matches!(
            apply("a\rb", HiddenPolicy::Reject).unwrap_err(),
            crate::Error::LoneCarriageReturn { byte_offset: 1 }
        ));
        assert!(matches!(
            apply("a\r", HiddenPolicy::Reject).unwrap_err(),
            crate::Error::LoneCarriageReturn { byte_offset: 1 }
        ));
        assert_eq!(
            apply("a\rb\r\nc\r", HiddenPolicy::Strip).unwrap(),
            "ab\r\nc"
        );
        assert_eq!(apply("a\rb", HiddenPolicy::Allow).unwrap(), "a\rb");
        // Windows line endings mixed with Unix ones stay.
        let mixed = "line\r\nline\nline\r\n";
        assert_eq!(apply(mixed, HiddenPolicy::Reject).unwrap(), mixed);
    }

    #[test]
    fn combining_marks_are_limited_per_run() {
        let at_limit = format!("e{}x", "\u{301}".repeat(MAX_COMBINING_MARKS));
        assert!(matches!(
            apply(&at_limit, HiddenPolicy::Reject).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));

        let stacked = format!("e{}x", "\u{301}".repeat(MAX_COMBINING_MARKS + 5));
        let error = apply(&stacked, HiddenPolicy::Reject).unwrap_err();
        let offset = 1 + MAX_COMBINING_MARKS * '\u{301}'.len_utf8();
        assert!(matches!(
            error,
            crate::Error::CombiningMarkRun { byte_offset, maximum }
                if byte_offset == offset && maximum == MAX_COMBINING_MARKS
        ));
        assert_eq!(apply(&stacked, HiddenPolicy::Strip).unwrap(), at_limit);
        assert_eq!(apply(&stacked, HiddenPolicy::Allow).unwrap(), stacked);

        // Two separate runs, each at the limit, are fine.
        let two_runs = format!("{at_limit} {at_limit}");
        assert_eq!(apply(&two_runs, HiddenPolicy::Reject).unwrap(), two_runs);
    }

    #[test]
    fn strip_counts_marks_across_removed_hidden_characters() {
        // Removing the zero-width space joins both halves into one stack.
        let half = "\u{301}".repeat(20);
        let text = format!("e{half}\u{200B}{half}x");
        let cleaned = apply(&text, HiddenPolicy::Strip).unwrap();
        assert_eq!(
            cleaned,
            format!("e{}x", "\u{301}".repeat(MAX_COMBINING_MARKS))
        );
        // Stripping happens after a long clean prefix that ends inside a run.
        let text = format!(
            "e{}{}\u{200B}x",
            "\u{301}".repeat(MAX_COMBINING_MARKS),
            "\u{302}"
        );
        assert_eq!(
            apply(&text, HiddenPolicy::Strip).unwrap(),
            format!("e{}x", "\u{301}".repeat(MAX_COMBINING_MARKS))
        );
    }

    #[test]
    fn notable_bitmap_flags_exactly_hidden_characters_and_marks() {
        let table = super::notable_bmp();
        for ch in (0u32..0x1_0000).filter_map(char::from_u32) {
            assert_eq!(
                super::is_notable(table, ch),
                is_hidden(ch) || super::is_combining_mark(ch),
                "{ch:?}"
            );
        }
        assert!(super::is_notable(table, '\u{E0041}'));
        assert!(super::is_notable(table, '😀'));
    }

    #[test]
    fn findings_report_the_first_offending_offset_in_mixed_text() {
        let text = format!("日本 {}x é\u{301} 中\u{2800}", "abc".repeat(20));
        let error = apply(&text, HiddenPolicy::Reject).unwrap_err();
        let offset = text.find('\u{2800}').unwrap();
        assert!(matches!(
            error,
            crate::Error::HiddenCharacter { codepoint: 0x2800, byte_offset } if byte_offset == offset
        ));
        let tag = format!("{}\u{E0041}", "中".repeat(50));
        assert!(matches!(
            apply(&tag, HiddenPolicy::Reject).unwrap_err(),
            crate::Error::HiddenCharacter {
                codepoint: 0xE0041,
                byte_offset: 150
            }
        ));
    }

    #[test]
    fn mark_runs_reset_after_ascii_chunks() {
        let marks = "\u{301}".repeat(MAX_COMBINING_MARKS);
        let text = format!("a{marks}{}b{marks}", "z".repeat(40));
        assert_eq!(apply(&text, HiddenPolicy::Reject).unwrap(), text);
    }

    #[test]
    fn reject_reports_the_first_hidden_character() {
        let error = apply("ab\u{200B}cd", HiddenPolicy::Reject).unwrap_err();
        assert!(matches!(
            error,
            crate::Error::HiddenCharacter {
                codepoint: 0x200B,
                byte_offset: 2
            }
        ));
    }

    #[test]
    fn strip_removes_only_hidden_characters() {
        let cleaned = apply("a\u{200B}b\u{E0041}c", HiddenPolicy::Strip).unwrap();
        assert_eq!(cleaned, "abc");
    }

    #[test]
    fn allow_passes_everything_through() {
        let text = "a\u{202E}b";
        assert_eq!(apply(text, HiddenPolicy::Allow).unwrap(), text);
    }

    #[test]
    fn clean_text_is_borrowed_not_copied() {
        let text = "clean text with é and 你好";
        assert!(matches!(
            apply(text, HiddenPolicy::Reject).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn the_combining_mark_table_is_built_from_unicode_data() {
        // An empty table would silently switch the stacked-mark limit off.
        let marks = members(&super::COMBINING_MARKS);
        assert!(marks.len() > 2000, "only {} combining marks", marks.len());
        for ch in [
            '\u{300}',
            '\u{36F}',
            '\u{903}',
            '\u{20DD}',
            '\u{1D165}',
            '\u{E01EF}',
        ] {
            assert!(super::is_combining_mark(ch), "{ch:?}");
        }
        assert!(!super::is_combining_mark('a'));
    }

    #[test]
    fn a_lost_scan_is_refused_by_every_checking_policy() {
        assert!(matches!(
            super::Finding::Lost.into_error(),
            crate::Error::Internal(_)
        ));
        assert_eq!(super::Finding::Lost.byte_offset(), None);
    }

    #[test]
    fn display_escaping_neutralizes_terminal_and_hidden_characters() {
        let plain = "models/rust superword.kdl é 你";
        assert!(matches!(
            super::escape_for_display(plain),
            std::borrow::Cow::Borrowed(_)
        ));
        let hostile = "a\u{1b}]0;title\u{7}\nb\r\u{202E}c\u{E0041}\u{2800}\u{85}";
        let shown = super::escape_for_display(hostile);
        assert_eq!(
            shown,
            "a\\u{1b}]0;title\\u{7}\\u{a}b\\u{d}\\u{202e}c\\u{e0041}\\u{2800}\\u{85}"
        );
        assert!(!shown.chars().any(|ch| ch.is_control() || is_hidden(ch)));
    }

    #[test]
    fn policy_names_round_trip() {
        for policy in [
            HiddenPolicy::Reject,
            HiddenPolicy::Strip,
            HiddenPolicy::Allow,
        ] {
            assert_eq!(HiddenPolicy::from_name(policy.name()), Some(policy));
        }
        assert_eq!(HiddenPolicy::from_name("ignore"), None);
    }
}
