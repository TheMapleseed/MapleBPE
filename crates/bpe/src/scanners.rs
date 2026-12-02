//! Byte-accelerated scanners for the `Gpt2`, `Subword`, and `Superword`
//! pretokenizers, each verified against its `fancy-regex` pattern.

use crate::cl100k::finish_whitespace;
use crate::classes::{
    icase_contraction_len, is_ascii_other, is_ascii_space, is_letter, is_mark, is_number, is_other,
    is_space, is_subword_lower, is_subword_upper,
};
use crate::scan::{char_at, run_letters, run_other, scan_pred, space_run};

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
    let mut no_newline_until = 0;
    while pos < bytes.len() {
        let b = bytes[pos];
        // Fast skip over letters and apostrophes, which never begin a match in
        // SUPERWORD_PATTERN.
        if b.is_ascii_alphabetic() || b == b'\'' {
            pos += 1;
            continue;
        }
        if let Some(match_end) = superword_match_at(text, bytes, pos, &mut no_newline_until) {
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
            return run_letters(text, bytes, start + 1);
        }
        if b0 == b' '
            && let Some(&b1) = bytes.get(start + 1)
        {
            if b1.is_ascii_alphabetic() {
                return run_letters(text, bytes, start + 2);
            }
            if b1 >= 0x80
                && let Some(next) = char_at(text, start + 1)
                && is_letter(next)
            {
                return run_letters(text, bytes, start + 1 + next.len_utf8());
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
            if b1 >= 0x80
                && let Some(next) = char_at(text, start + 1)
                && is_number(next)
            {
                let after = start + 1 + next.len_utf8();
                return scan_pred(text, bytes, after, u8::is_ascii_digit, is_number);
            }
        }

        // 4. ` ?[^\s\p{L}\p{N}]+`
        let body = if b0 == b' ' { start + 1 } else { start };
        if let Some(&bb) = bytes.get(body) {
            if is_ascii_other(bb) {
                return run_other(text, bytes, body + 1);
            }
            if bb >= 0x80
                && let Some(next) = char_at(text, body)
                && is_other(next)
            {
                return run_other(text, bytes, body + next.len_utf8());
            }
        }

        // 5-6. `\s+(?!\S)|\s+`
        return gpt2_whitespace(text, bytes, start);
    }

    let Some(first) = char_at(text, start) else {
        return text.len();
    };
    if is_letter(first) {
        return run_letters(text, bytes, start + first.len_utf8());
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
    if is_other(first) {
        return run_other(text, bytes, start + first.len_utf8());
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

/// Resolve `\s+(?!\S)|\s+` starting at `start`.
#[inline]
fn gpt2_whitespace(text: &str, bytes: &[u8], start: usize) -> usize {
    space_run(text, bytes, start).trailing_or_all(start, bytes.len())
}

// ---------------------------------------------------------------------------
// Subword scanner
// ---------------------------------------------------------------------------

#[inline]
fn subword_piece_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let b0 = bytes[start];

    // Fast ASCII path for lowercase words (`let`, ` fn`). Other starts,
    // including Titlecase (`Self`), take the general path below.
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
///
/// `no_newline_until` is the end of the last whitespace run found to hold no
/// `\r` or `\n`. Every later position inside that run ends at the same place,
/// so Alt 3 is skipped there instead of rescanning the run from each position,
/// which would be quadratic on a long run of tabs or Unicode spaces.
#[inline]
fn superword_match_at(
    text: &str,
    bytes: &[u8],
    pos: usize,
    no_newline_until: &mut usize,
) -> Option<usize> {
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
            if b1 >= 0x80
                && let Some(next) = char_at(text, pos + 1)
                && is_super_punct(next)
            {
                let end = scan_super_punct(text, bytes, pos + 1 + next.len_utf8());
                return Some(run_newlines_and_slashes(bytes, end));
            }
        }
        // Alt 3: `\s*[\r\n]+`
        if b0 == b'\r' || b0 == b'\n' {
            return Some(
                space_run(text, bytes, pos)
                    .last_newline_end
                    .unwrap_or(pos + 1),
            );
        }
        if is_ascii_space(b0) {
            if let Some(nl_end) = newline_in_run(text, bytes, pos, no_newline_until) {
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
    newline_in_run(text, bytes, pos, no_newline_until)
}

/// Alt 3 at `pos`, skipping the scan inside a run already known to hold no
/// newline and remembering the end of a run that turns out to hold none.
#[inline]
fn newline_in_run(
    text: &str,
    bytes: &[u8],
    pos: usize,
    no_newline_until: &mut usize,
) -> Option<usize> {
    if pos < *no_newline_until {
        return None;
    }
    let run = space_run(text, bytes, pos);
    if run.last_newline_end.is_none() {
        *no_newline_until = run.end;
    }
    run.last_newline_end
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

#[cfg(test)]
mod tests {
    use crate::Pretokenizer;

    use super::{split_gpt2, split_subword, split_superword};

    fn check_one<'a>(
        pretokenizer: Pretokenizer,
        split: impl Fn(&'a str, &mut dyn FnMut(&'a str)),
        text: &'a str,
    ) {
        let mut pieces = Vec::new();
        split(text, &mut |piece| pieces.push(piece));
        assert_eq!(
            pieces,
            pretokenizer.split_regex(text).unwrap(),
            "{} on {text:?}",
            pretokenizer.name()
        );
    }

    fn check_all(text: &str) {
        check_one(Pretokenizer::Gpt2, |t, emit| split_gpt2(t, emit), text);
        check_one(
            Pretokenizer::Subword,
            |t, emit| split_subword(t, emit),
            text,
        );
        check_one(
            Pretokenizer::Superword,
            |t, emit| split_superword(t, emit),
            text,
        );
    }

    #[test]
    fn tricky_edge_cases_match_regexes() {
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
            check_all(text);
        }
    }

    #[test]
    fn long_newline_free_whitespace_runs_match_regexes() {
        for unit in ["\t", "\u{a0}", " \t", "\t ", "\u{3000} ", "  \t", "x\t"] {
            for tail in ["", "a", "\n", " b", "\t\n"] {
                check_all(&format!("{}{tail}", unit.repeat(300)));
            }
        }
    }

    #[test]
    fn superword_whitespace_runs_scan_in_linear_time() {
        // 400 KB of tabs took over 30 seconds when every position rescanned
        // the run; now it is one pass.
        let text = "\t".repeat(400_000) + " \u{a0}".repeat(100_000).as_str();
        let started = std::time::Instant::now();
        let mut pieces = 0usize;
        split_superword(&text, |_| pieces += 1);
        assert!(pieces > 0);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn random_unicode_and_ascii_matches_all_three_regexes() {
        const ALPHABET: &[&str] = &[
            "a", "b", "A", "Z", "é", "中", "ß", "ǅ", "1", "9", "٣", "\u{2160}", "\u{ff10}", " ",
            "  ", "   ", "\t", "\n", "\r", "\r\n", "\u{a0}", "\u{2028}", "\u{3000}", "'", "s", "S",
            "\u{17F}", "re", "RE", "ve", "ll", "d", "t", "m", "!", "?", "/", "//", "-", "\u{301}",
            "\u{200d}", "🙂", "+", "_",
        ];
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
            check_all(&text);
        }
    }
}
