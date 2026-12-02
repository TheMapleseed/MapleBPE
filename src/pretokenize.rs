//! Pretokenizer used by both training and encoding.
//!
//! The split follows the same shape as the GPT-2 byte-level pattern:
//!
//! 1. ASCII contractions `'s`, `'t`, `'m`, `'d`, `'ll`, `'re`, `'ve`
//! 2. an optional ASCII space, then Unicode letters
//! 3. an optional ASCII space, then Unicode numbers
//! 4. an optional ASCII space, then a run of other non-whitespace
//! 5. a whitespace run
//!
//! Letter, number, and whitespace classes are `char::is_alphabetic`,
//! `char::is_numeric`, and `char::is_whitespace`. The optional prefix is a
//! single ASCII space, matching the ` ?` in that pattern. Pieces concatenate
//! back to the input.

/// Split `text` into the pieces BPE trains and encodes on.
///
/// The pieces are non-empty and concatenate to `text`.
#[must_use]
pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut pieces = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        let start = chars[index].0;
        let mut end = next_end(&chars, index);
        if end <= index {
            // Every scalar belongs to one class. This keeps a logic bug from
            // spinning forever, and still covers the input.
            end = index + 1;
        }
        let byte_end = chars
            .get(end)
            .map(|(offset, _)| *offset)
            .unwrap_or(text.len());
        pieces.push(&text[start..byte_end]);
        index = end;
    }
    pieces
}

fn next_end(chars: &[(usize, char)], index: usize) -> usize {
    if let Some(end) = take_contraction(chars, index) {
        return end;
    }
    if let Some(end) = take_spaced(chars, index, char::is_alphabetic) {
        return end;
    }
    if let Some(end) = take_spaced(chars, index, char::is_numeric) {
        return end;
    }
    if let Some(end) = take_spaced(chars, index, is_other) {
        return end;
    }
    if let Some(end) = take_whitespace(chars, index) {
        return end;
    }
    index
}

fn is_other(ch: char) -> bool {
    !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric()
}

fn take_contraction(chars: &[(usize, char)], index: usize) -> Option<usize> {
    if chars.get(index)?.1 != '\'' {
        return None;
    }
    let first = chars.get(index + 1)?.1;
    let second = chars.get(index + 2).map(|(_, ch)| *ch);
    match (first, second) {
        ('l', Some('l')) | ('v', Some('e')) | ('r', Some('e')) => Some(index + 3),
        ('s' | 't' | 'm' | 'd', _) => Some(index + 2),
        _ => None,
    }
}

fn take_spaced(chars: &[(usize, char)], index: usize, class: fn(char) -> bool) -> Option<usize> {
    let mut cursor = index;
    if chars.get(cursor)?.1 == ' ' {
        let next = chars.get(cursor + 1)?;
        if !class(next.1) {
            return None;
        }
        cursor += 1;
    }
    if !class(chars.get(cursor)?.1) {
        return None;
    }
    cursor += 1;
    while chars.get(cursor).is_some_and(|(_, ch)| class(*ch)) {
        cursor += 1;
    }
    Some(cursor)
}

fn take_whitespace(chars: &[(usize, char)], index: usize) -> Option<usize> {
    if !chars.get(index)?.1.is_whitespace() {
        return None;
    }
    let mut cursor = index + 1;
    while chars.get(cursor).is_some_and(|(_, ch)| ch.is_whitespace()) {
        cursor += 1;
    }
    Some(cursor)
}

#[cfg(test)]
mod tests {
    use super::pretokenize;

    fn expect(text: &str, pieces: &[&str]) {
        let got = pretokenize(text);
        assert_eq!(got, pieces, "split of {text:?}");
        assert_eq!(got.concat(), text, "pieces must cover {text:?}");
    }

    #[test]
    fn splits_like_the_byte_level_pattern() {
        expect("", &[]);
        expect("hello", &["hello"]);
        expect("hello world", &["hello", " world"]);
        expect(" hello", &[" hello"]);
        expect("hello  world", &["hello", "  ", "world"]);
        expect("a  b", &["a", "  ", "b"]);
        expect("hello, world!", &["hello", ",", " world", "!"]);
        expect("it's", &["it", "'s"]);
        expect("I'll", &["I", "'ll"]);
        expect("don't", &["don", "'t"]);
        expect("123", &["123"]);
        expect(" 42", &[" 42"]);
        expect("\nhello", &["\n", "hello"]);
        expect("a\nb", &["a", "\n", "b"]);
        expect("...", &["..."]);
        expect(" ...", &[" ..."]);
        expect("end ", &["end", " "]);
        expect("héllo", &["héllo"]);
        expect("你好", &["你好"]);
        expect("foo\tbar", &["foo", "\t", "bar"]);
        expect("①②③", &["①②③"]);
        expect("a👋", &["a", "👋"]);
        expect("👋👋", &["👋👋"]);
    }

    #[test]
    fn pieces_cover_mixed_text() {
        let text = "It's 2024.\nDon't  stop—please.\t ";
        let pieces = pretokenize(text);
        assert_eq!(pieces.concat(), text);
        assert!(pieces.iter().all(|piece| !piece.is_empty()));
    }
}
