//! A byte-accelerated pretokenizer equal to the cl100k pattern.
//!
//! The regex form is in `pretokenize.rs`. Regex matching takes the first
//! alternative that matches at the current position, and each quantifier is
//! greedy. This scanner tries the same alternatives in the same order, taking
//! direct byte loops over ASCII runs so common text avoids UTF-8 decoding and
//! regex engine dispatch.

use crate::classes::{
    icase_contraction_len, is_ascii_other, is_ascii_space, is_letter, is_number, is_space,
};

/// Call `emit` for each piece of `text`, in order. The pieces concatenate back
/// to `text`, and none is empty.
pub(crate) fn split<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut start = 0;
    while start < text.len() {
        let end = piece_end(text, start);
        emit(&text[start..end]);
        start = end;
    }
}

const TAG_LETTER: u8 = 0;
const TAG_SPACE: u8 = 1;
const TAG_PUNCT: u8 = 2;
const TAG_APOS: u8 = 3;
const TAG_DIGIT: u8 = 4;
const TAG_NL: u8 = 5;
const TAG_WS: u8 = 6;
const TAG_UTF8: u8 = 7;

const BYTE_TAG: [u8; 256] = {
    let mut t = [TAG_UTF8; 256];
    let mut b = 0usize;
    while b < 128 {
        let byte = b as u8;
        t[b] = if byte.is_ascii_alphabetic() {
            TAG_LETTER
        } else if byte == b' ' {
            TAG_SPACE
        } else if byte == b'\'' {
            TAG_APOS
        } else if byte.is_ascii_digit() {
            TAG_DIGIT
        } else if byte == b'\n' || byte == b'\r' {
            TAG_NL
        } else if matches!(byte, b'\t' | 0x0B | 0x0C) {
            TAG_WS
        } else {
            TAG_PUNCT
        };
        b += 1;
    }
    t
};

/// End of the piece that begins at `start`. `start` is a char boundary `< text.len()`.
#[inline]
fn piece_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let b0 = bytes[start];

    match BYTE_TAG[usize::from(b0)] {
        TAG_LETTER => run_letters(text, bytes, start + 1),
        TAG_SPACE => {
            if let Some(&b1) = bytes.get(start + 1) {
                match BYTE_TAG[usize::from(b1)] {
                    TAG_LETTER => return run_letters(text, bytes, start + 2),
                    TAG_PUNCT | TAG_APOS => {
                        let end = run_other(text, bytes, start + 2);
                        return run_newlines(bytes, end);
                    }
                    TAG_SPACE => {
                        let mut sp = start + 2;
                        while sp < bytes.len() && bytes[sp] == b' ' {
                            sp += 1;
                        }
                        if sp == bytes.len() {
                            return sp;
                        }
                        if bytes[sp] < 0x80 && !is_ascii_space(bytes[sp]) {
                            return sp - 1;
                        }
                        return finish_whitespace(text, bytes, start);
                    }
                    TAG_UTF8 => {
                        if let Some(ch) = char_at(text, start + 1) {
                            if is_letter(ch) {
                                return run_letters(text, bytes, start + 1 + ch.len_utf8());
                            }
                            if is_other(ch) {
                                let end = run_other(text, bytes, start + 1 + ch.len_utf8());
                                return run_newlines(bytes, end);
                            }
                        }
                    }
                    _ => {}
                }
            }
            finish_whitespace(text, bytes, start)
        }
        TAG_PUNCT => {
            if let Some(&b1) = bytes.get(start + 1) {
                if BYTE_TAG[usize::from(b1)] == TAG_LETTER {
                    return run_letters(text, bytes, start + 2);
                }
                if b1 >= 0x80 && char_at(text, start + 1).is_some_and(is_letter) {
                    return run_letters(text, bytes, start + 1);
                }
            }
            let end = run_other(text, bytes, start + 1);
            run_newlines(bytes, end)
        }
        TAG_APOS => {
            if let Some(len) = icase_contraction_len(&text[start..]) {
                return start + len;
            }
            if let Some(&b1) = bytes.get(start + 1) {
                if BYTE_TAG[usize::from(b1)] == TAG_LETTER {
                    return run_letters(text, bytes, start + 2);
                }
                if b1 >= 0x80 && char_at(text, start + 1).is_some_and(is_letter) {
                    return run_letters(text, bytes, start + 1);
                }
            }
            let end = run_other(text, bytes, start + 1);
            run_newlines(bytes, end)
        }
        TAG_DIGIT => run_numbers_3(text, bytes, start + 1, 1),
        TAG_NL => {
            if let Some(&b1) = bytes.get(start + 1)
                && b1 < 0x80
                && !is_ascii_space(b1)
            {
                return start + 1;
            }
            finish_whitespace(text, bytes, start)
        }
        TAG_WS => {
            if let Some(&b1) = bytes.get(start + 1) {
                if BYTE_TAG[usize::from(b1)] == TAG_LETTER {
                    return run_letters(text, bytes, start + 2);
                }
                if b1 >= 0x80 && char_at(text, start + 1).is_some_and(is_letter) {
                    return run_letters(text, bytes, start + 1);
                }
            }
            finish_whitespace(text, bytes, start)
        }
        _ => {
            let Some(first) = char_at(text, start) else {
                return text.len();
            };
            if is_letter(first) {
                return run_letters(text, bytes, start + first.len_utf8());
            }
            if !is_number(first) {
                let after = start + first.len_utf8();
                if char_at(text, after).is_some_and(is_letter) {
                    return run_letters(text, bytes, after);
                }
            }
            if is_number(first) {
                return run_numbers_3(text, bytes, start + first.len_utf8(), 1);
            }
            if is_other(first) {
                let end = run_other(text, bytes, start + first.len_utf8());
                return run_newlines(bytes, end);
            }
            finish_whitespace(text, bytes, start)
        }
    }
}

#[inline]
fn run_letters(text: &str, bytes: &[u8], mut end: usize) -> usize {
    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
        end += 1;
    }
    while end < bytes.len() && bytes[end] >= 0x80 {
        let Some(ch) = char_at(text, end) else { break };
        if !is_letter(ch) {
            break;
        }
        end += ch.len_utf8();
        while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
    }
    end
}

#[inline]
fn run_numbers_3(text: &str, bytes: &[u8], mut end: usize, mut taken: usize) -> usize {
    while taken < 3 && end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_digit() {
            end += 1;
            taken += 1;
        } else if b >= 0x80 {
            let Some(ch) = char_at(text, end) else { break };
            if !is_number(ch) {
                break;
            }
            end += ch.len_utf8();
            taken += 1;
        } else {
            break;
        }
    }
    end
}

#[inline]
fn run_other(text: &str, bytes: &[u8], mut end: usize) -> usize {
    while end < bytes.len() && is_ascii_other(bytes[end]) {
        end += 1;
    }
    while end < bytes.len() && bytes[end] >= 0x80 {
        let Some(ch) = char_at(text, end) else { break };
        if !is_other(ch) {
            break;
        }
        end += ch.len_utf8();
        while end < bytes.len() && is_ascii_other(bytes[end]) {
            end += 1;
        }
    }
    end
}

#[inline]
pub(crate) fn run_newlines(bytes: &[u8], mut end: usize) -> usize {
    while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
        end += 1;
    }
    end
}

/// Resolve `\s*[\r\n]+|\s+(?!\S)|\s+` starting at `start` in a single pass.
#[inline]
pub(crate) fn finish_whitespace(text: &str, bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    let mut last_newline = None;
    let mut prev_start = start;
    while end < bytes.len() {
        let b = bytes[end];
        if b < 0x80 {
            if !is_ascii_space(b) {
                break;
            }
            prev_start = end;
            end += 1;
            if b == b'\r' || b == b'\n' {
                last_newline = Some(end);
            }
        } else {
            let Some(ch) = char_at(text, end) else { break };
            if !is_space(ch) {
                break;
            }
            prev_start = end;
            end += ch.len_utf8();
        }
    }
    if let Some(nl_end) = last_newline {
        return nl_end;
    }
    if end == bytes.len() {
        return end;
    }
    if prev_start > start {
        return prev_start;
    }
    end
}

#[inline]
fn is_other(ch: char) -> bool {
    !is_space(ch) && !is_letter(ch) && !is_number(ch)
}

#[inline]
pub(crate) fn char_at(text: &str, at: usize) -> Option<char> {
    text.get(at..)?.chars().next()
}

#[cfg(test)]
mod tests {
    use fancy_regex::Regex;

    use crate::pretokenize::CL100K_PATTERN;

    use super::split;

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

    fn scanner_pieces(text: &str) -> Vec<String> {
        let mut pieces = Vec::new();
        split(text, |piece| pieces.push(piece.to_owned()));
        pieces
    }

    fn assert_same(regex: &Regex, text: &str) {
        assert_eq!(
            scanner_pieces(text),
            regex_pieces(regex, text),
            "scanner and regex disagree on {text:?}"
        );
    }

    #[test]
    fn hand_picked_cases() {
        let regex = Regex::new(CL100K_PATTERN).unwrap();
        for text in [
            "",
            "hello world",
            "I'm here, we'll see: they're 'd 'S 'ſ 'st",
            "a  \n  b",
            "x\r\ny\n\n  z",
            "  leading and trailing   ",
            "123456789 1,234.5",
            "fn main() { println!(\"hi\"); }",
            "日本語のテキスト and 中文 и текст",
            "emoji 🙂🙂 and marks e\u{301}\u{301}x",
            "tab\tsep\u{a0}nbsp\u{2028}line",
            "!!!\n\n???  ",
            "\u{2160}\u{0663}\u{ff10} ǅx",
        ] {
            assert_same(&regex, text);
        }
    }

    #[test]
    fn random_text_matches_the_regex() {
        const ALPHABET: &[&str] = &[
            "a", "Z", "é", "中", "ß", "ǅ", "1", "9", "٣", "\u{2160}", "\u{ff10}", " ", "  ", "\t",
            "\n", "\r", "\r\n", "\u{a0}", "\u{2028}", "\u{3000}", "'", "s", "S", "\u{17F}", "re",
            "ve", "ll", "d", "t", "m", "!", "?", "/", "-", "\u{301}", "\u{200d}", "🙂", "+", "_",
        ];
        let regex = Regex::new(CL100K_PATTERN).unwrap();
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let len = (next() % 40) as usize;
            let mut text = String::new();
            for _ in 0..len {
                let pick = (next() % ALPHABET.len() as u64) as usize;
                text.push_str(ALPHABET[pick]);
            }
            assert_same(&regex, &text);
        }
    }

    #[test]
    fn pieces_concatenate_back_to_the_input() {
        let text = "a  \n  b 'll 123 ??? \t end\u{a0}";
        let joined: String = scanner_pieces(text).concat();
        assert_eq!(joined, text);
    }
}
