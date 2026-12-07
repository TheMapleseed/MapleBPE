//! A small KDL reader and writer, covering the subset the model files use.
//!
//! Supported: nodes with string or integer arguments and `key=value`
//! properties, `{ }` child blocks, `//` line comments, newline or `;` node
//! terminators, and quoted strings with `\\ \" \n \r \t \b \f \/ \u{...}`
//! escapes. A leading byte-order mark is skipped.
//!
//! Reading is bounded: nesting depth, node count, arguments and properties
//! per node, identifier length, and string length are all capped, so a hostile
//! file cannot exhaust memory or the stack. Values must be separated by
//! whitespace and every node must end at a newline, `;`, `}`, a comment, or
//! the end of the file.

use std::fmt::Write as _;

use maplebpe_core::Error;
use maplebpe_core::limits::{MAX_SPECIAL_TOKENS, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE};

/// Deepest block nesting a model file may use.
const MAX_DEPTH: usize = 4;

/// Most nodes a model file may contain. Every merge, special token, byte
/// mapping, and character is one node, so the cap follows the vocabulary cap.
const MAX_NODES: usize = 2 * MAX_VOCAB_SIZE + 2 * MAX_SPECIAL_TOKENS + 1024;

/// Most positional arguments one node may carry. Model nodes use at most one.
const MAX_ARGS: usize = 16;

/// Most properties one node may carry. Model nodes use at most three.
const MAX_PROPS: usize = 16;

/// Longest node or property name.
const MAX_IDENT_BYTES: usize = 64;

/// Longest decoded string value: strings hold special-token text.
const MAX_STRING_BYTES: usize = MAX_TOKEN_BYTES;

/// A node argument or property value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Value {
    /// A quoted string.
    String(String),
    /// A non-negative integer.
    Int(u32),
}

/// One node: `name args... key=value... { children }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Node {
    pub(crate) name: String,
    pub(crate) args: Vec<Value>,
    pub(crate) props: Vec<(String, Value)>,
    pub(crate) children: Vec<Node>,
}

/// Parse a document with a single root node.
pub(crate) fn parse_document(input: &str) -> Result<Node, Error> {
    let mut parser = Parser::new(input);
    let root = parser.parse_document()?;
    Ok(root)
}

/// Writes indented KDL text.
#[derive(Default)]
pub(crate) struct Writer {
    out: String,
    depth: usize,
}

impl Writer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Write a comment line.
    pub(crate) fn comment(&mut self, text: &str) {
        self.indent();
        let _ = writeln!(self.out, "// {text}");
    }

    /// Write `line` and open a block.
    pub(crate) fn open(&mut self, line: &str) {
        self.indent();
        let _ = writeln!(self.out, "{line} {{");
        self.depth += 1;
    }

    /// Close the innermost block.
    pub(crate) fn close(&mut self) {
        self.depth = self.depth.saturating_sub(1);
        self.indent();
        self.out.push_str("}\n");
    }

    /// Write one complete node line.
    pub(crate) fn line(&mut self, line: &str) {
        self.indent();
        self.out.push_str(line);
        self.out.push('\n');
    }

    pub(crate) fn finish(self) -> String {
        self.out
    }

    fn indent(&mut self) {
        for _ in 0..self.depth {
            self.out.push_str("    ");
        }
    }
}

/// Append `value` as a quoted, escaped KDL string.
pub(crate) fn quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other if other.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", u32::from(other));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    nodes: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let pos = if input.starts_with('\u{feff}') { 3 } else { 0 };
        Self {
            input,
            pos,
            nodes: 0,
        }
    }

    fn parse_document(&mut self) -> Result<Node, Error> {
        self.skip_gaps();
        if self.eof() {
            return Err(self.err("empty model file"));
        }
        let node = self.parse_node(0)?;
        self.skip_gaps();
        if !self.eof() {
            return Err(self.err("unexpected trailing content"));
        }
        Ok(node)
    }

    fn parse_node(&mut self, depth: usize) -> Result<Node, Error> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(self.err("model file has too many nodes"));
        }
        let name = self.parse_ident()?;
        self.expect_separator()?;
        let mut args = Vec::new();
        let mut props = Vec::new();
        let mut children = Vec::new();
        loop {
            self.skip_horizontal();
            match self.peek() {
                None | Some(b'\n' | b';' | b'}') => break,
                Some(b'/') if self.starts_with("//") => {
                    self.consume_line_comment();
                    break;
                }
                Some(b'{') => {
                    self.pos += 1;
                    if depth + 1 > MAX_DEPTH {
                        return Err(self.err("blocks are nested too deeply"));
                    }
                    children = self.parse_children(depth + 1)?;
                    self.expect_node_end()?;
                    break;
                }
                Some(b'"' | b'0'..=b'9') => {
                    if args.len() >= MAX_ARGS {
                        return Err(self.err("node has too many arguments"));
                    }
                    args.push(self.parse_value()?);
                    self.expect_separator()?;
                }
                Some(b'A'..=b'Z' | b'a'..=b'z' | b'_') => {
                    if props.len() >= MAX_PROPS {
                        return Err(self.err("node has too many properties"));
                    }
                    let key = self.parse_ident()?;
                    self.skip_horizontal();
                    if self.peek() != Some(b'=') {
                        return Err(self.err("expected '=' after a property name"));
                    }
                    self.pos += 1;
                    self.skip_horizontal();
                    props.push((key, self.parse_value()?));
                    self.expect_separator()?;
                }
                Some(byte) => {
                    return Err(self.err(&format!("unexpected byte {byte:#x}")));
                }
            }
        }
        self.skip_horizontal();
        if self.peek() == Some(b';') {
            self.pos += 1;
        }
        Ok(Node {
            name,
            args,
            props,
            children,
        })
    }

    fn parse_children(&mut self, depth: usize) -> Result<Vec<Node>, Error> {
        let mut children = Vec::new();
        loop {
            self.skip_gaps();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(children);
            }
            if self.eof() {
                return Err(self.err("unclosed '{'"));
            }
            children.push(self.parse_node(depth)?);
        }
    }

    fn parse_value(&mut self) -> Result<Value, Error> {
        match self.peek() {
            Some(b'"') => Ok(Value::String(self.parse_string()?)),
            Some(b'0'..=b'9') => Ok(Value::Int(self.parse_u32()?)),
            _ => Err(self.err("expected a string or an integer")),
        }
    }

    fn parse_ident(&mut self) -> Result<String, Error> {
        let start = self.pos;
        if !matches!(self.peek(), Some(b'A'..=b'Z' | b'a'..=b'z' | b'_')) {
            return Err(self.err("expected an identifier"));
        }
        self.pos += 1;
        while matches!(
            self.peek(),
            Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-')
        ) {
            self.pos += 1;
            if self.pos - start > MAX_IDENT_BYTES {
                return Err(self.err("identifier is too long"));
            }
        }
        Ok(self.input[start..self.pos].to_owned())
    }

    /// After a name or value: whitespace, a block, a comment, or the end of
    /// the node must follow, so `a"b"` or `id=1x` are not read as two tokens.
    fn expect_separator(&self) -> Result<(), Error> {
        match self.peek() {
            None | Some(b' ' | b'\t' | b'\r' | b'\n' | b';' | b'}' | b'{') => Ok(()),
            Some(b'/') if self.starts_with("//") => Ok(()),
            Some(_) => Err(self.err("expected whitespace after a value")),
        }
    }

    /// After a child block: only the end of the node may follow.
    fn expect_node_end(&mut self) -> Result<(), Error> {
        self.skip_horizontal();
        match self.peek() {
            None | Some(b'\n' | b';' | b'}') => Ok(()),
            Some(b'/') if self.starts_with("//") => Ok(()),
            Some(_) => Err(self.err("expected the end of the node after '}'")),
        }
    }

    fn parse_u32(&mut self) -> Result<u32, Error> {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected an integer"));
        }
        let text = &self.input[start..self.pos];
        if text.len() > 1 && text.starts_with('0') {
            return Err(self.err("integers cannot have a leading zero"));
        }
        text.parse::<u32>()
            .map_err(|_| self.err("integer is out of range"))
    }

    fn parse_string(&mut self) -> Result<String, Error> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected a string"));
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let rest = self
                .input
                .get(self.pos..)
                .ok_or_else(|| self.err("unterminated string"))?;
            let ch = rest
                .chars()
                .next()
                .ok_or_else(|| self.err("unterminated string"))?;
            match ch {
                '"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                '\\' => {
                    self.pos += 1;
                    out.push(self.parse_escape()?);
                }
                '\n' | '\r' => return Err(self.err("raw newline in a string")),
                other => {
                    out.push(other);
                    self.pos += other.len_utf8();
                }
            }
            if out.len() > MAX_STRING_BYTES {
                return Err(self.err("string is too long"));
            }
        }
    }

    fn parse_escape(&mut self) -> Result<char, Error> {
        let rest = self
            .input
            .get(self.pos..)
            .ok_or_else(|| self.err("truncated escape"))?;
        let ch = rest
            .chars()
            .next()
            .ok_or_else(|| self.err("truncated escape"))?;
        self.pos += ch.len_utf8();
        match ch {
            '\\' => Ok('\\'),
            '"' => Ok('"'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'b' => Ok('\u{0008}'),
            'f' => Ok('\u{000c}'),
            '/' => Ok('/'),
            'u' => self.parse_unicode_escape(),
            _ => Err(self.err("unknown string escape")),
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, Error> {
        if self.peek() != Some(b'{') {
            return Err(self.err("expected '{' after \\u"));
        }
        self.pos += 1;
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')) {
            self.pos += 1;
            if self.pos - start > 6 {
                return Err(self.err("unicode escape is too long"));
            }
        }
        if self.pos == start {
            return Err(self.err("unicode escape is empty"));
        }
        if self.peek() != Some(b'}') {
            return Err(self.err("expected '}' after a unicode escape"));
        }
        let hex = &self.input[start..self.pos];
        self.pos += 1;
        let code = u32::from_str_radix(hex, 16).map_err(|_| self.err("invalid unicode escape"))?;
        char::from_u32(code).ok_or_else(|| self.err("unicode escape is not a scalar value"))
    }

    fn skip_gaps(&mut self) {
        loop {
            self.skip_horizontal();
            if self.peek() == Some(b'\n') {
                self.pos += 1;
                continue;
            }
            if self.starts_with("//") {
                self.consume_line_comment();
                continue;
            }
            break;
        }
    }

    fn consume_line_comment(&mut self) {
        while self.peek().is_some() && self.peek() != Some(b'\n') {
            self.pos += 1;
        }
    }

    fn skip_horizontal(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r')) {
            self.pos += 1;
        }
    }

    fn starts_with(&self, prefix: &str) -> bool {
        self.input
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(prefix))
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn eof(&self) -> bool {
        self.pos >= self.input.len()
    }

    fn err(&self, message: &str) -> Error {
        let mut line = 1usize;
        let mut column = 1usize;
        for (offset, ch) in self.input.char_indices() {
            if offset >= self.pos {
                break;
            }
            if ch == '\n' {
                line += 1;
                column = 1;
            } else {
                column += 1;
            }
        }
        Error::Model(format!("line {line}, column {column}: {message}"))
    }
}

#[cfg(test)]
mod tests {
    use super::{Value, parse_document, quoted};

    #[test]
    fn parses_nested_nodes_with_args_and_props() {
        let node =
            parse_document("root version=3 {\n    item \"a\\n\" id=7 // note\n    empty { }\n}\n")
                .unwrap();
        assert_eq!(node.name, "root");
        assert_eq!(node.props, vec![("version".to_owned(), Value::Int(3))]);
        assert_eq!(node.children.len(), 2);
        assert_eq!(node.children[0].args, vec![Value::String("a\n".to_owned())]);
        assert_eq!(node.children[0].props[0].1, Value::Int(7));
    }

    #[test]
    fn quoting_round_trips_through_the_parser() {
        let value = "say \"hi\"\\\n\t\u{1}end";
        let text = format!("n {}\n", quoted(value));
        let node = parse_document(&text).unwrap();
        assert_eq!(node.args, vec![Value::String(value.to_owned())]);
    }

    #[test]
    fn accepts_crlf_and_a_byte_order_mark() {
        let node = parse_document("\u{feff}root {\r\n    a 1\r\n}\r\n").unwrap();
        assert_eq!(node.children[0].args, vec![Value::Int(1)]);
    }

    #[test]
    fn rejects_leading_zeros_and_overflow() {
        assert!(parse_document("n 007").is_err());
        assert!(parse_document("n 4294967296").is_err());
    }

    #[test]
    fn rejects_excessive_nesting() {
        let text = "a {".repeat(8) + &"}".repeat(8);
        assert!(parse_document(&text).is_err());
    }

    #[test]
    fn rejects_values_without_separators() {
        assert!(parse_document("n \"a\"\"b\"").is_err());
        assert!(parse_document("n id=1x").is_err());
        assert!(parse_document("n\"a\"").is_err());
        assert!(parse_document("root {\n    a { } b\n}").is_err());
        assert!(parse_document("root {\n    a 1; b 2\n}").is_ok());
        assert!(parse_document("n 1 // trailing\n").is_ok());
    }

    #[test]
    fn rejects_oversized_nodes_names_and_strings() {
        let many_args = format!("n{}", " 1".repeat(17));
        assert!(parse_document(&many_args).is_err());
        let many_props: String = (0..17).map(|i| format!(" p{i}=1")).collect();
        assert!(parse_document(&format!("n{many_props}")).is_err());
        assert!(parse_document(&"n".repeat(65)).is_err());
        let long = format!("n \"{}\"", "x".repeat(65_537));
        assert!(parse_document(&long).is_err());
    }

    #[test]
    fn errors_report_a_position() {
        let message = parse_document("root {\n  x @\n}\n")
            .unwrap_err()
            .to_string();
        assert!(message.starts_with("line 2, column"), "{message}");
    }
}
