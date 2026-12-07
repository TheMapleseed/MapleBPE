//! Special tokens: validation and matching.

use std::borrow::Cow;
use std::collections::HashSet;

use crate::error::Error;
use crate::hidden::{HiddenPolicy, apply};
use crate::limits::{MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES};
use crate::security::Security;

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
/// many entries, and strings that [`HiddenPolicy::Reject`] refuses: hidden
/// characters or more than
/// [`MAX_COMBINING_MARKS`](crate::hidden::MAX_COMBINING_MARKS) combining
/// marks in a row.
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
        apply(content, HiddenPolicy::Reject)?;
        if !seen.insert(content) {
            return Err(Error::DuplicateSpecialToken(content.to_owned()));
        }
        owned.push(content.to_owned());
    }
    Ok(owned)
}

/// Split `text` at every occurrence of a special token.
///
/// The earliest match wins, and at the same position the longest special wins.
/// Matching is literal and never crosses a character boundary.
///
/// Each special's next occurrence is cached and searched again only once the
/// scan has moved past it, and specials that no longer occur are dropped. Every
/// special is therefore scanned forward through the text about once, instead
/// of from every match position to the end.
#[must_use]
pub fn split_specials<'a>(text: &'a str, specials: &[SpecialToken]) -> Vec<Segment<'a>> {
    let find_from = |content: &str, from: usize| {
        text.get(from..)
            .and_then(|rest| rest.find(content))
            .map(|relative| from + relative)
    };
    // `(next start, content length, id, content)` for each special still present.
    let mut pending: Vec<(usize, usize, u32, &str)> = specials
        .iter()
        .filter(|special| !special.content.is_empty())
        .filter_map(|special| {
            let content = special.content.as_str();
            find_from(content, 0).map(|start| (start, content.len(), special.id, content))
        })
        .collect();

    let mut segments = Vec::new();
    let mut position = 0;
    while position < text.len() {
        let best = pending
            .iter()
            .map(|&(start, len, id, _)| (start, len, id))
            .reduce(|best, candidate| {
                if candidate.0 < best.0 || (candidate.0 == best.0 && candidate.1 > best.1) {
                    candidate
                } else {
                    best
                }
            });
        let Some((start, len, id)) = best else {
            segments.push(Segment::Text(&text[position..]));
            break;
        };
        if start > position {
            segments.push(Segment::Text(&text[position..start]));
        }
        segments.push(Segment::Special(id));
        position = start + len;
        pending.retain_mut(|entry| {
            if entry.0 >= position {
                return true;
            }
            match find_from(entry.3, position) {
                Some(next) => {
                    entry.0 = next;
                    true
                }
                None => false,
            }
        });
    }
    segments
}

/// A segment of input after the hidden-character policy has been applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CleanSegment<'a> {
    /// Ordinary text, borrowed from the input unless characters were stripped.
    Text(Cow<'a, str>),
    /// A special token, already resolved to its id.
    Special(u32),
}

/// Clean `text` with `security` (see [`Security::clean`]) and, when
/// [`Security::parse_specials`] is set, locate special tokens.
///
/// When cleaning rewrites text ([`HiddenPolicy::Strip`] or
/// [`Security::fold_spaces`]), specials are located in the original text and
/// only the text between them is cleaned. Cleaning first could join
/// `<|end` + U+200B + `oftext|>` into a special token that was never in the
/// input, or turn a lookalike space into the plain space a special token
/// contains. [`HiddenPolicy::Reject`] checks the whole text before splitting,
/// so a rejected input yields no segments at all.
pub fn clean_segments<'a>(
    text: &'a str,
    security: Security,
    specials: &[SpecialToken],
) -> Result<Vec<CleanSegment<'a>>, Error> {
    if !security.parse_specials || specials.is_empty() {
        return Ok(vec![CleanSegment::Text(security.clean(text)?)]);
    }
    if security.hidden == HiddenPolicy::Strip || security.fold_spaces {
        let per_segment = if security.hidden == HiddenPolicy::Reject {
            apply(text, HiddenPolicy::Reject)?;
            Security {
                hidden: HiddenPolicy::Allow,
                ..security
            }
        } else {
            security
        };
        return split_specials(text, specials)
            .into_iter()
            .map(|segment| match segment {
                Segment::Text(piece) => per_segment.clean(piece).map(CleanSegment::Text),
                Segment::Special(id) => Ok(CleanSegment::Special(id)),
            })
            .collect();
    }
    // Reject and Allow return the input itself, so the segments borrow it.
    Ok(match apply(text, security.hidden)? {
        Cow::Borrowed(checked) => split_specials(checked, specials)
            .into_iter()
            .map(|segment| to_clean(segment, Cow::Borrowed))
            .collect(),
        Cow::Owned(rewritten) => split_specials(&rewritten, specials)
            .into_iter()
            .map(|segment| to_clean(segment, |piece: &str| Cow::Owned(piece.to_owned())))
            .collect(),
    })
}

fn to_clean<'a, 'b>(
    segment: Segment<'b>,
    text: impl FnOnce(&'b str) -> Cow<'a, str>,
) -> CleanSegment<'a> {
    match segment {
        Segment::Text(piece) => CleanSegment::Text(text(piece)),
        Segment::Special(id) => CleanSegment::Special(id),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CleanSegment, HiddenPolicy, Security, Segment, SpecialToken, clean_segments,
        split_specials, validate_contents,
    };

    fn parsing(hidden: HiddenPolicy) -> Security {
        Security {
            hidden,
            parse_specials: true,
            ..Security::default()
        }
    }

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

    /// The original quadratic algorithm, kept as the reference.
    fn naive_split<'a>(text: &'a str, specials: &[SpecialToken]) -> Vec<Segment<'a>> {
        let mut segments = Vec::new();
        let mut position = 0;
        while position < text.len() {
            let mut best: Option<(usize, usize, u32)> = None;
            for special in specials {
                if let Some(relative) = text[position..].find(special.content.as_str()) {
                    let start = position + relative;
                    let len = special.content.len();
                    let better = best.is_none_or(|(best_start, best_len, _)| {
                        start < best_start || (start == best_start && len > best_len)
                    });
                    if better {
                        best = Some((start, len, special.id));
                    }
                }
            }
            let Some((start, len, id)) = best else {
                segments.push(Segment::Text(&text[position..]));
                break;
            };
            if start > position {
                segments.push(Segment::Text(&text[position..start]));
            }
            segments.push(Segment::Special(id));
            position = start + len;
        }
        segments
    }

    #[test]
    fn cached_search_matches_the_reference_on_random_text() {
        let specials = [
            special(1, "<a>"),
            special(2, "<a>b"),
            special(3, "aa"),
            special(4, "a"),
            special(5, "é<"),
            special(6, "never"),
        ];
        let alphabet = ['<', 'a', '>', 'b', 'é', ' '];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..3000 {
            let mut text = String::new();
            for _ in 0..(state % 40) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                text.push(alphabet[(state % alphabet.len() as u64) as usize]);
            }
            assert_eq!(
                split_specials(&text, &specials),
                naive_split(&text, &specials),
                "{text:?}"
            );
        }
    }

    #[test]
    fn stripping_cannot_form_a_special_token() {
        let specials = [special(9, "<|end|>")];
        let segments = clean_segments(
            "<|en\u{200B}d|> <|end|>",
            parsing(HiddenPolicy::Strip),
            &specials,
        )
        .unwrap();
        assert_eq!(
            segments,
            vec![
                CleanSegment::Text("<|end|> ".into()),
                CleanSegment::Special(9)
            ],
            "the smuggled special stays text; the real one is parsed"
        );
    }

    #[test]
    fn reject_checks_the_whole_text_before_splitting() {
        let specials = [special(9, "<|end|>")];
        assert!(
            clean_segments("<|end|>\u{200B}", parsing(HiddenPolicy::Reject), &specials).is_err()
        );
        let plain = clean_segments("a<|end|>", Security::default(), &specials).unwrap();
        assert_eq!(plain, vec![CleanSegment::Text("a<|end|>".into())]);
    }

    #[test]
    fn folding_cannot_form_a_special_token() {
        let specials = [special(9, "<|end of text|>")];
        for hidden in [
            HiddenPolicy::Reject,
            HiddenPolicy::Strip,
            HiddenPolicy::Allow,
        ] {
            let security = Security {
                fold_spaces: true,
                ..parsing(hidden)
            };
            let segments = clean_segments(
                "<|end\u{A0}of text|>\u{3000}<|end of text|>",
                security,
                &specials,
            )
            .unwrap();
            assert_eq!(
                segments,
                vec![
                    CleanSegment::Text("<|end of text|> ".into()),
                    CleanSegment::Special(9)
                ],
                "{hidden:?}"
            );
        }
        let reject_and_fold = Security {
            fold_spaces: true,
            ..parsing(HiddenPolicy::Reject)
        };
        assert!(clean_segments("<|end of text|>\u{200B}", reject_and_fold, &specials).is_err());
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
        let stacked = format!(
            "<e{}>",
            "\u{301}".repeat(crate::hidden::MAX_COMBINING_MARKS + 1)
        );
        assert!(matches!(
            validate_contents(&[stacked.as_str()]),
            Err(crate::Error::CombiningMarkRun { .. })
        ));
        let at_limit = format!(
            "<e{}>",
            "\u{301}".repeat(crate::hidden::MAX_COMBINING_MARKS)
        );
        assert!(validate_contents(&[at_limit.as_str()]).is_ok());
        assert_eq!(validate_contents(&["<e>"]).unwrap(), vec!["<e>".to_owned()]);
    }
}
