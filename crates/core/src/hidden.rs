//! Hidden-character policy.
//!
//! Invisible and formatting characters are a common way to smuggle text past
//! reviewers and filters: zero-width spaces, bidirectional overrides, Unicode
//! tag characters, and variation selectors that can hide payloads inside
//! ordinary-looking strings. By default every tokenizer in this workspace
//! rejects such characters in both input text and training corpora.
//!
//! The set is a fixed list of ranges. The standard library does not expose
//! Unicode general categories, so this list is curated rather than exhaustive.
//! It covers the classes that matter for smuggling: format controls (`Cf`),
//! control characters other than tab, carriage return and line feed, variation
//! selectors, tag characters, private-use areas, and noncharacters.

use std::borrow::Cow;

use crate::error::Error;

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
        | 0x061C                // arabic letter mark
        | 0x115F | 0x1160       // hangul choseong / jungseong fillers
        | 0x17B4 | 0x17B5       // khmer inherent vowels
        | 0x180B..=0x180F       // mongolian variation selectors and vowel separator
        | 0x200B..=0x200F       // zero-width space, joiners, direction marks
        | 0x202A..=0x202E       // bidirectional embedding and override
        | 0x2060..=0x206F       // word joiner, invisible operators, deprecated format
        | 0x3164                // hangul filler
        | 0xFE00..=0xFE0F       // variation selectors
        | 0xFEFF                // byte order mark / zero-width no-break space
        | 0xFFA0                // halfwidth hangul filler
        | 0xFFF9..=0xFFFB      // interlinear annotation controls
        | 0x1BCA0..=0x1BCA3     // shorthand format controls
        | 0x1D173..=0x1D17A     // musical format controls
        | 0xE000..=0xF8FF       // private use
        | 0xE0000..=0xE007F     // tag characters
        | 0xE0100..=0xE01EF     // variation selectors supplement
        | 0xF0000..=0x10FFFF    // supplementary private use areas and planes 15-16
    )
}

/// First `(byte_offset, char)` in `text` that satisfies [`is_hidden`], if any.
///
/// Visible ASCII runs are skipped 16 bytes at a time via a branchless inner
/// loop that LLVM auto-vectorizes, falling back to character decoding only at
/// control or multi-byte UTF-8 positions.
fn first_hidden(text: &str) -> Option<(usize, char)> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let (chunks, _) = bytes[index..].as_chunks::<16>();
        let mut skipped = 0usize;
        for chunk in chunks {
            let mut ok = true;
            for &b in chunk {
                ok &= (0x20..0x7F).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t';
            }
            if !ok {
                break;
            }
            skipped += 16;
        }
        index += skipped;
        if index >= bytes.len() {
            break;
        }
        if ASCII_VISIBLE[usize::from(bytes[index])] {
            index += 1;
            continue;
        }
        let ch = text.get(index..)?.chars().next()?;
        if is_hidden(ch) {
            return Some((index, ch));
        }
        index += ch.len_utf8();
    }
    None
}

/// Apply `policy` to `text`.
///
/// Returns the text unchanged when it has no hidden characters, so the common
/// case does not allocate.
pub fn apply(text: &str, policy: HiddenPolicy) -> Result<Cow<'_, str>, Error> {
    if policy == HiddenPolicy::Allow {
        return Ok(Cow::Borrowed(text));
    }
    let Some((byte_offset, ch)) = first_hidden(text) else {
        return Ok(Cow::Borrowed(text));
    };
    match policy {
        HiddenPolicy::Reject => Err(Error::HiddenCharacter {
            codepoint: u32::from(ch),
            byte_offset,
        }),
        HiddenPolicy::Strip => {
            let mut cleaned = String::with_capacity(text.len());
            cleaned.push_str(&text[..byte_offset]);
            let rest_start = byte_offset + ch.len_utf8();
            if let Some(rest) = text.get(rest_start..) {
                cleaned.extend(rest.chars().filter(|&c| !is_hidden(c)));
            }
            Ok(Cow::Owned(cleaned))
        }
        HiddenPolicy::Allow => Ok(Cow::Borrowed(text)),
    }
}

#[cfg(test)]
mod tests {
    use super::{HiddenPolicy, apply, is_hidden};

    #[test]
    fn ordinary_text_is_never_hidden() {
        for ch in "aZ 09.,!?\t\n\r é 你 👋 ñ".chars() {
            assert!(!is_hidden(ch), "{ch:?} should be visible");
        }
    }

    #[test]
    fn smuggling_characters_are_hidden() {
        for code in [
            0x200B, 0x200D, 0x202E, 0x2066, 0xFEFF, 0xFE0F, 0xE0041, 0xE0100, 0x00AD, 0x0007,
            0x007F, 0xE000, 0xFFFF, 0x1FFFE,
        ] {
            let ch = char::from_u32(code).unwrap();
            assert!(is_hidden(ch), "U+{code:04X} should be hidden");
        }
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
