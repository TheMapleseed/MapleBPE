//! Byte-accelerated scanners for the `Gpt2`, `Subword`, and `Superword`
//! pretokenizers, each verified against its `fancy-regex` pattern.

use crate::cl100k::{char_at, finish_whitespace, run_newlines};
use crate::classes::{
    icase_contraction_len, is_ascii_other, is_ascii_space, is_letter, is_mark, is_number, is_space,
    is_subword_lower, is_subword_upper,
};

/// Split `text` according to [`crate::Pretokenizer::Gpt2`].
pub(crate) fn split_gpt2<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut start = 0;
    while start < text.len() {
        let end = gpt2_piece_end(text, start);
        emit(&text[start..end]);
        start = end;
    }
}

/// Split `text` according to [`crate::Pretokenizer::Subword`].
pub(crate) fn split_subword<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut start = 0;
    while start < text.len() {
        let end = subword_piece_end(text, start);
        emit(&text[start..end]);
        start = end;
    }
}

/// Split `text` according to [`crate::Pretokenizer::Superword`].
pub(crate) fn split_superword<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let bytes = text.as_bytes();
    let mut last = 0;
    let mut pos = 0;
    while pos < bytes.len() {
        let b = bytes[pos];
        // Fast skip over letters and apostrophes, which never begin a match in
        // SUPERWORD_PATTERN.
        if b.is_ascii_alphabetic() || b == b'\'' {
            pos += 1;
            continue;
        }
        if let Some(match_end) = superword_match_at(text, bytes, pos) {
            if pos > last {
                emit(&text[last..pos]);
            }
            if match_end > pos {
                emit(&text[pos..match_end]);
            }
            last = match_end;
            pos = match_end;
        } else if b < 0x80 {
            pos += 1;
        } else {
            pos += char_at(text, pos).map_or(1, char::len_utf8);
        }
    }
    if last < bytes.len() {
        emit(&text[last..]);
    }
}

// ---------------------------------------------------------------------------
// GPT-2 scanner
// ---------------------------------------------------------------------------

#[inline]
fn gpt2_piece_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let b0 = bytes[start];

    // 1. `'s|'t|'re|'ve|'m|'ll|'d` (case-sensitive)
    if b0 == b'\''
        && let Some(len) = gpt2_contraction_len(&bytes[start..])
    {
        return start + len;
    }

    // 2. ` ?\p{L}+`
    if b0 < 0x80 {
        if b0.is_ascii_alphabetic() {
            return scan_pred(text, bytes, start + 1, u8::is_ascii_alphabetic, is_letter);
        }
        if b0 == b' '
            && let Some(&b1) = bytes.get(start + 1)
        {
            if b1.is_ascii_alphabetic() {
                return scan_pred(text, bytes, start + 2, u8::is_ascii_alphabetic, is_letter);
            }
            if b1 >= 0x80 && char_at(text, start + 1).is_some_and(is_letter) {
                return scan_pred(text, bytes, start + 1, u8::is_ascii_alphabetic, is_letter);
            }
        }

        // 3. ` ?\p{N}+`
        if b0.is_ascii_digit() {
            return scan_pred(text, bytes, start + 1, u8::is_ascii_digit, is_number);
        }
        if b0 == b' '
            && let Some(&b1) = bytes.get(start + 1)
        {
            if b1.is_ascii_digit() {
                return scan_pred(text, bytes, start + 2, u8::is_ascii_digit, is_number);
            }
            if b1 >= 0x80 && char_at(text, start + 1).is_some_and(is_number) {
                return scan_pred(text, bytes, start + 1, u8::is_ascii_digit, is_number);
            }
        }

        // 4. ` ?[^\s\p{L}\p{N}]+`
        let body = if b0 == b' ' { start + 1 } else { start };
        if let Some(&bb) = bytes.get(body) {
            if is_ascii_other(bb) {
                return scan_pred(text, bytes, body + 1, |c| is_ascii_other(*c), is_gpt2_other);
            }
            if bb >= 0x80 && char_at(text, body).is_some_and(is_gpt2_other) {
                return scan_pred(text, bytes, body, |c| is_ascii_other(*c), is_gpt2_other);
            }
        }

        // 5-6. `\s+(?!\S)|\s+`
        return gpt2_whitespace(text, bytes, start);
    }

    let Some(first) = char_at(text, start) else {
        return text.len();
    };
    if is_letter(first) {
        return scan_pred(
            text,
            bytes,
            start + first.len_utf8(),
            u8::is_ascii_alphabetic,
            is_letter,
        );
    }
    if is_number(first) {
        return scan_pred(
            text,
            bytes,
            start + first.len_utf8(),
            u8::is_ascii_digit,
            is_number,
        );
    }
    if is_gpt2_other(first) {
        return scan_pred(
            text,
            bytes,
            start + first.len_utf8(),
            |c| is_ascii_other(*c),
            is_gpt2_other,
        );
    }
    gpt2_whitespace(text, bytes, start)
}

#[inline]
fn gpt2_contraction_len(rest: &[u8]) -> Option<usize> {
    let b1 = *rest.get(1)?;
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    let b2 = *rest.get(2)?;
    matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')).then_some(3)
}

#[inline]
fn is_gpt2_other(ch: char) -> bool {
    !is_space(ch) && !is_letter(ch) && !is_number(ch)
}

#[inline]
fn gpt2_whitespace(text: &str, bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    let mut prev_start = start;
    while end < bytes.len() {
        let b = bytes[end];
        if b < 0x80 {
            if !is_ascii_space(b) {
                break;
            }
            prev_start = end;
            end += 1;
        } else {
            let Some(ch) = char_at(text, end) else { break };
            if !is_space(ch) {
                break;
            }
            prev_start = end;
            end += ch.len_utf8();
        }
    }
    if end == bytes.len() {
        return end;
    }
    if prev_start > start {
        return prev_start;
    }
    end
}

// ---------------------------------------------------------------------------
// Subword scanner
// ---------------------------------------------------------------------------

#[inline]
fn subword_piece_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let b0 = bytes[start];

    // Fast ASCII path for lowercase and Titlecase words (` let`, `fn`, `Self`).
    if b0.is_ascii_lowercase() {
        let end = scan_subword_lower(text, bytes, start + 1);
        return with_icase_contraction(text, end);
    }
    if b0 == b' '
        && let Some(&b1) = bytes.get(start + 1)
        && b1.is_ascii_lowercase()
    {
        let end = scan_subword_lower(text, bytes, start + 2);
        return with_icase_contraction(text, end);
    }

    let Some(first) = char_at(text, start) else {
        return text.len();
    };
    let after_first = start + first.len_utf8();
    let can_prefix = !matches!(first, '\r' | '\n') && !is_letter(first) && !is_number(first);

    // Alt 1: `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?`
    if can_prefix && let Some(end) = subword_alt1_body(text, bytes, after_first) {
        return with_icase_contraction(text, end);
    }
    if let Some(end) = subword_alt1_body(text, bytes, start) {
        return with_icase_contraction(text, end);
    }

    // Alt 2: `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?`
    if can_prefix && let Some(end) = subword_alt2_body(text, bytes, after_first) {
        return with_icase_contraction(text, end);
    }
    if let Some(end) = subword_alt2_body(text, bytes, start) {
        return with_icase_contraction(text, end);
    }

    // Alt 3: `\p{N}` (single digit)
    if is_number(first) {
        return after_first;
    }

    // Alt 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*`
    let body = if first == ' ' { after_first } else { start };
    if char_at(text, body).is_some_and(is_subword_punct) {
        let end = scan_pred(text, bytes, body, |c| is_ascii_other(*c), is_subword_punct);
        return run_newlines_and_slashes(bytes, end);
    }

    // Alts 5-7: `\s*[\r\n]+|\s+(?!\S)|\s+`
    finish_whitespace(text, bytes, start)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` starting at `pos`.
#[inline]
fn subword_alt1_body(text: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let mut a_end = pos;
    let mut last_b_end = None;
    while a_end < bytes.len() {
        let b = bytes[a_end];
        if b < 0x80 {
            if !b.is_ascii_uppercase() {
                break;
            }
            a_end += 1;
        } else {
            let Some(ch) = char_at(text, a_end) else {
                break;
            };
            if !is_subword_upper(ch) {
                break;
            }
            a_end += ch.len_utf8();
            if is_subword_lower(ch) {
                last_b_end = Some(a_end);
            }
        }
    }
    if a_end < bytes.len() {
        let b = bytes[a_end];
        if b.is_ascii_lowercase() {
            return Some(scan_subword_lower(text, bytes, a_end + 1));
        }
        if b >= 0x80
            && let Some(ch) = char_at(text, a_end)
            && is_subword_lower(ch)
        {
            return Some(scan_subword_lower(text, bytes, a_end + ch.len_utf8()));
        }
    }
    last_b_end
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*` starting at `pos`.
#[inline]
fn subword_alt2_body(text: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let a_end = scan_pred(text, bytes, pos, u8::is_ascii_uppercase, is_subword_upper);
    if a_end == pos {
        return None;
    }
    Some(scan_subword_lower(text, bytes, a_end))
}

#[inline]
fn scan_subword_lower(text: &str, bytes: &[u8], from: usize) -> usize {
    scan_pred(text, bytes, from, u8::is_ascii_lowercase, is_subword_lower)
}

#[inline]
fn with_icase_contraction(text: &str, end: usize) -> usize {
    match text.get(end..).and_then(icase_contraction_len) {
        Some(len) => end + len,
        None => end,
    }
}

#[inline]
fn is_subword_punct(ch: char) -> bool {
    !is_space(ch) && !is_letter(ch) && !is_mark(ch) && !is_number(ch)
}

#[inline]
fn run_newlines_and_slashes(bytes: &[u8], mut end: usize) -> usize {
    while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n' | b'/') {
        end += 1;
    }
    end
}

// ---------------------------------------------------------------------------
// Superword scanner
// ---------------------------------------------------------------------------

/// Match `SUPERWORD_PATTERN` anchored at `pos`, or return `None` if no
/// alternative matches there.
#[inline]
fn superword_match_at(text: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let b0 = bytes[pos];
    if b0 < 0x80 {
        // Alt 1: `\p{N}`
        if b0.is_ascii_digit() {
            return Some(pos + 1);
        }
        // Alt 2: ` ?[^\s\p{L}\p{M}\p{N}']+[\r\n/]*`
        if is_ascii_super_punct(b0) {
            let end = scan_super_punct(text, bytes, pos + 1);
            return Some(run_newlines_and_slashes(bytes, end));
        }
        if b0 == b' '
            && let Some(&b1) = bytes.get(pos + 1)
        {
            if is_ascii_super_punct(b1) {
                let end = scan_super_punct(text, bytes, pos + 2);
                return Some(run_newlines_and_slashes(bytes, end));
            }
            if b1 >= 0x80 && char_at(text, pos + 1).is_some_and(is_super_punct) {
                let end = scan_super_punct(text, bytes, pos + 1);
                return Some(run_newlines_and_slashes(bytes, end));
            }
        }
        // Alt 3: `\s*[\r\n]+`
        if b0 == b'\r' || b0 == b'\n' {
            return Some(last_newline_in_space_run(text, bytes, pos).unwrap_or(pos + 1));
        }
        if is_ascii_space(b0) {
            if let Some(nl_end) = last_newline_in_space_run(text, bytes, pos) {
                return Some(nl_end);
            }
            // Alt 4: ` +(?!\S)`
            if b0 == b' ' {
                return space_lookahead_match(text, bytes, pos);
            }
        }
        return None;
    }

    let ch = char_at(text, pos)?;
    if is_letter(ch) || is_mark(ch) {
        return None;
    }
    if is_number(ch) {
        return Some(pos + ch.len_utf8());
    }
    if is_super_punct(ch) {
        let end = scan_super_punct(text, bytes, pos + ch.len_utf8());
        return Some(run_newlines_and_slashes(bytes, end));
    }
    // Non-ASCII whitespace: only Alt 3 (`\s*[\r\n]+`) can start here.
    let _ = run_newlines;
    last_newline_in_space_run(text, bytes, pos)
}

#[inline]
const fn is_ascii_super_punct(b: u8) -> bool {
    is_ascii_other(b) && b != b'\''
}

#[inline]
fn is_super_punct(ch: char) -> bool {
    ch != '\'' && !is_space(ch) && !is_letter(ch) && !is_mark(ch) && !is_number(ch)
}

#[inline]
fn scan_super_punct(text: &str, bytes: &[u8], from: usize) -> usize {
    scan_pred(
        text,
        bytes,
        from,
        |c| is_ascii_super_punct(*c),
        is_super_punct,
    )
}

/// End of the last `[\r\n]` inside the whitespace run beginning at `pos`, if any.
#[inline]
fn last_newline_in_space_run(text: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let mut end = pos;
    let mut last_nl = None;
    while end < bytes.len() {
        let b = bytes[end];
        if b < 0x80 {
            if !is_ascii_space(b) {
                break;
            }
            end += 1;
            if b == b'\r' || b == b'\n' {
                last_nl = Some(end);
            }
        } else {
            let Some(ch) = char_at(text, end) else { break };
            if !is_space(ch) {
                break;
            }
            end += ch.len_utf8();
        }
    }
    last_nl
}

/// Match ` +(?!\S)` anchored at `pos`, where `bytes[pos] == b' '` and the
/// surrounding whitespace run contains no `\r` or `\n`.
#[inline]
fn space_lookahead_match(text: &str, bytes: &[u8], pos: usize) -> Option<usize> {
    let mut sp_end = pos + 1;
    while sp_end < bytes.len() && bytes[sp_end] == b' ' {
        sp_end += 1;
    }
    let followed_by_non_space = if sp_end == bytes.len() {
        false
    } else if bytes[sp_end] < 0x80 {
        !is_ascii_space(bytes[sp_end])
    } else {
        !char_at(text, sp_end).is_some_and(is_space)
    };
    if !followed_by_non_space {
        Some(sp_end)
    } else if sp_end - pos >= 2 {
        Some(sp_end - 1)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Shared byte+char run helper
// ---------------------------------------------------------------------------

#[inline]
fn scan_pred(
    text: &str,
    bytes: &[u8],
    mut end: usize,
    ascii_pred: impl Fn(&u8) -> bool,
    char_pred: impl Fn(char) -> bool,
) -> usize {
    while end < bytes.len() && bytes[end] < 0x80 && ascii_pred(&bytes[end]) {
        end += 1;
    }
    while end < bytes.len() && bytes[end] >= 0x80 {
        let Some(ch) = char_at(text, end) else { break };
        if !char_pred(ch) {
            break;
        }
        end += ch.len_utf8();
        while end < bytes.len() && bytes[end] < 0x80 && ascii_pred(&bytes[end]) {
            end += 1;
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use fancy_regex::Regex;

    use crate::pretokenize::{GPT2_PATTERN, SUBWORD_PATTERN, SUPERWORD_PATTERN};

    use super::{split_gpt2, split_subword, split_superword};

    fn regex_pieces(regex: &Regex, text: &str) -> Vec<String> {
        let mut pieces = Vec::new();
        let mut last = 0;
        for found in regex.find_iter(text) {
            let found = found.unwrap();
            if found.start() > last {
                pieces.push(text[last..found.start()].to_owned());
            }
            if found.end() > found.start() {
                pieces.push(found.as_str().to_owned());
            }
            last = found.end();
        }
        if last < text.len() {
            pieces.push(text[last..].to_owned());
        }
        pieces
    }

    struct CompiledRegexes {
        gpt2: Regex,
        subword: Regex,
        superword: Regex,
    }

    impl CompiledRegexes {
        fn new() -> Self {
            Self {
                gpt2: Regex::new(GPT2_PATTERN).unwrap(),
                subword: Regex::new(SUBWORD_PATTERN).unwrap(),
                superword: Regex::new(SUPERWORD_PATTERN).unwrap(),
            }
        }
    }

    fn check_all(re: &CompiledRegexes, text: &str) {
        let mut gpt2 = Vec::new();
        split_gpt2(text, |p| gpt2.push(p.to_owned()));
        assert_eq!(gpt2, regex_pieces(&re.gpt2, text), "gpt2 on {text:?}");

        let mut sub = Vec::new();
        split_subword(text, |p| sub.push(p.to_owned()));
        assert_eq!(sub, regex_pieces(&re.subword, text), "subword on {text:?}");

        let mut sup = Vec::new();
        split_superword(text, |p| sup.push(p.to_owned()));
        assert_eq!(
            sup,
            regex_pieces(&re.superword, text),
            "superword on {text:?}"
        );
    }

    #[test]
    fn tricky_edge_cases_match_regexes() {
        let re = CompiledRegexes::new();
        for text in [
            "",
            "hello world",
            "hello  world",
            "HTMLParser fooBar ALLCAPS",
            "\u{0301}A",
            "\u{0301}a",
            "\u{0301}1",
            "\u{0301}'s",
            "你好ABC 你好abc",
            "\t  a",
            "  \t a",
            " \n a\r\nb",
            "I'm DON'T 'ſ 're 'VE 'll 'd",
            "a/b/c\n\n//  ",
            "123456 \u{0663}\u{ff10}",
            "e\u{301}\u{301}x 👋👋",
        ] {
            check_all(&re, text);
        }
    }

    #[test]
    fn random_unicode_and_ascii_matches_all_three_regexes() {
        const ALPHABET: &[&str] = &[
            "a", "b", "A", "Z", "é", "中", "ß", "ǅ", "1", "9", "٣", "\u{2160}", "\u{ff10}", " ",
            "  ", "   ", "\t", "\n", "\r", "\r\n", "\u{a0}", "\u{2028}", "\u{3000}", "'", "s", "S",
            "\u{17F}", "re", "RE", "ve", "ll", "d", "t", "m", "!", "?", "/", "//", "-", "\u{301}",
            "\u{200d}", "🙂", "+", "_",
        ];
        let re = CompiledRegexes::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let len = (next() % 36) as usize;
            let mut text = String::new();
            for _ in 0..len {
                let pick = (next() % ALPHABET.len() as u64) as usize;
                text.push_str(ALPHABET[pick]);
            }
            check_all(&re, &text);
        }
    }
}
