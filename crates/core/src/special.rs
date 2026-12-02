//! Special tokens: validation and matching.

use std::collections::HashSet;

use crate::error::Error;
use crate::hidden::is_hidden;
use crate::limits::{MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES};

/// A token whose content is matched literally and never merged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialToken {
    /// Token id.
    pub id: u32,
    /// The exact text the token stands for.
    pub content: String,
}

/// A piece of input after special tokens have been located.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment<'a> {
    /// Ordinary text, to be tokenized normally.
    Text(&'a str),
    /// A special token, already resolved to its id.
    Special(u32),
}

/// Check special-token strings and return owned copies.
///
/// Rejects empty strings, strings over [`MAX_TOKEN_BYTES`], duplicates, too
/// many entries, and strings containing hidden characters.
pub fn validate_contents(contents: &[&str]) -> Result<Vec<String>, Error> {
    if contents.len() > MAX_SPECIAL_TOKENS {
        return Err(Error::TooManySpecialTokens {
            count: contents.len(),
            maximum: MAX_SPECIAL_TOKENS,
        });
    }
    let mut seen = HashSet::with_capacity(contents.len());
    let mut owned = Vec::with_capacity(contents.len());
    for &content in contents {
        if content.is_empty() {
            return Err(Error::EmptySpecialToken);
        }
        if content.len() > MAX_TOKEN_BYTES {
            return Err(Error::SpecialTokenTooLong {
                len: content.len(),
                maximum: MAX_TOKEN_BYTES,
            });
        }
        if let Some((byte_offset, ch)) = content.char_indices().find(|(_, ch)| is_hidden(*ch)) {
            return Err(Error::HiddenCharacter {
                codepoint: u32::from(ch),
                byte_offset,
            });
        }
        if !seen.insert(content) {
            return Err(Error::DuplicateSpecialToken(content.to_owned()));
        }
        owned.push(content.to_owned());
    }
    Ok(owned)
}

/// Split `text` at every occurrence of a special token.
///
/// At each position the longest matching special wins. Matching is literal and
/// never crosses a character boundary.
#[must_use]
pub fn split_specials<'a>(text: &'a str, specials: &[SpecialToken]) -> Vec<Segment<'a>> {
    let mut segments = Vec::new();
    let mut position = 0;
    while position < text.len() {
        let mut best: Option<(usize, usize, u32)> = None;
        for special in specials {
            if special.content.is_empty() {
                continue;
            }
            if let Some(relative) = text[position..].find(special.content.as_str()) {
                let start = position + relative;
                let len = special.content.len();
                let better = match best {
                    None => true,
                    Some((best_start, best_len, _)) => {
                        start < best_start || (start == best_start && len > best_len)
                    }
                };
                if better {
                    best = Some((start, len, special.id));
                }
            }
        }
        match best {
            None => {
                segments.push(Segment::Text(&text[position..]));
                break;
            }
            Some((start, len, id)) => {
                if start > position {
                    segments.push(Segment::Text(&text[position..start]));
                }
                segments.push(Segment::Special(id));
                position = start + len;
            }
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::{Segment, SpecialToken, split_specials, validate_contents};

    fn special(id: u32, content: &str) -> SpecialToken {
        SpecialToken {
            id,
            content: content.to_owned(),
        }
    }

    #[test]
    fn longest_special_wins_at_the_same_position() {
        let specials = [special(1, "<|e|>"), special(2, "<|e|>extra")];
        let segments = split_specials("a<|e|>extra b", &specials);
        assert_eq!(
            segments,
            vec![Segment::Text("a"), Segment::Special(2), Segment::Text(" b")]
        );
    }

    #[test]
    fn no_specials_means_one_text_segment() {
        assert_eq!(split_specials("plain", &[]), vec![Segment::Text("plain")]);
    }

    #[test]
    fn validation_rejects_bad_specials() {
        assert!(validate_contents(&[""]).is_err());
        assert!(validate_contents(&["<e>", "<e>"]).is_err());
        assert!(validate_contents(&["<e>\u{200B}"]).is_err());
        assert_eq!(validate_contents(&["<e>"]).unwrap(), vec!["<e>".to_owned()]);
    }
}
