//! KDL model files.
//!
//! Version 2 stores the pretokenizer, special tokens, and merges. Byte tokens
//! `0..=255` are implicit: token id `n` is the single byte `n`. Each merge's
//! bytes are the concatenation of its two parents, checked when the file is
//! read.
//!
//! ```kdl
//! bpe version=2 {
//!     pretokenizer "superword"
//!     specials {
//!         special "<|endoftext|>" id=256
//!     }
//!     merges {
//!         merge left=97 right=98 id=257
//!     }
//! }
//! ```
//!
//! The pretokenizer is one of a fixed set of names. A model file cannot
//! supply its own regular expression.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{Error, io_at};
use crate::limits::{
    BYTE_VOCAB, MAX_MODEL_FILE_BYTES, MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, MAX_VOCAB_STORAGE,
};
use crate::model::Bpe;
use crate::pretokenize::Pretokenizer;

/// Format version written by [`Bpe::to_kdl`].
const FORMAT_VERSION: u32 = 2;

impl Bpe {
    /// Serialize this model as KDL.
    #[must_use]
    pub fn to_kdl(&self) -> String {
        let mut out =
            String::with_capacity(self.merge_order.len() * 40 + self.specials.len() * 32 + 128);
        out.push_str("// Byte-level byte pair encoding model\n");
        out.push_str(&format!("bpe version={FORMAT_VERSION} {{\n"));
        out.push_str("    pretokenizer ");
        push_string(&mut out, self.pretokenizer.name());
        out.push('\n');
        out.push_str("    specials {\n");
        for (index, special) in self.specials.iter().enumerate() {
            out.push_str("        special ");
            push_string(&mut out, special);
            out.push_str(" id=");
            out.push_str(&format!("{}\n", BYTE_VOCAB + index));
        }
        out.push_str("    }\n");
        out.push_str("    merges {\n");
        let base = BYTE_VOCAB + self.specials.len();
        for (index, (left, right)) in self.merge_order.iter().enumerate() {
            out.push_str(&format!(
                "        merge left={left} right={right} id={}\n",
                base + index
            ));
        }
        out.push_str("    }\n");
        out.push_str("}\n");
        out
    }

    /// Read a model from the KDL produced by [`to_kdl`](Self::to_kdl).
    pub fn from_kdl(text: &str) -> Result<Self, Error> {
        let mut parser = Parser::new(text);
        let root = parser.parse_document()?;
        compile(root)
    }

    /// Write the model to `path`, replacing it only after the new contents are on disk.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        atomic_write(path.as_ref(), &self.to_kdl())
    }

    /// Read a model from `path`.
    ///
    /// The file must be at most [`MAX_MODEL_FILE_BYTES`](crate::MAX_MODEL_FILE_BYTES) bytes.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let text = read_limited(path, MAX_MODEL_FILE_BYTES)?;
        Self::from_kdl(&text)
    }
}

fn push_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other if other.is_control() => {
                out.push_str(&format!("\\u{{{:x}}}", u32::from(other)));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

fn atomic_write(path: &Path, contents: &str) -> Result<(), Error> {
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .ok_or_else(|| Error::Model(format!("cannot write to {}", path.display())))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let mut temporary_name = std::ffi::OsString::from(".");
    temporary_name.push(file_name);
    temporary_name.push(format!(".{}.{nanos}.tmp", std::process::id()));
    let temporary = parent.join(temporary_name);

    let write_result = (|| -> Result<(), Error> {
        let mut file = File::create(&temporary).map_err(|err| io_at(&temporary, err))?;
        file.write_all(contents.as_bytes())
            .map_err(|err| io_at(&temporary, err))?;
        file.sync_all().map_err(|err| io_at(&temporary, err))?;
        std::fs::rename(&temporary, path).map_err(|err| io_at(path, err))?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    write_result
}

fn read_limited(path: &Path, max: u64) -> Result<String, Error> {
    let mut file = File::open(path).map_err(|err| io_at(path, err))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let read = file.read(&mut chunk).map_err(|err| io_at(path, err))?;
        if read == 0 {
            break;
        }
        let next = buf.len() as u64 + read as u64;
        if next > max {
            return Err(Error::Model(format!(
                "{} exceeds the {max}-byte model file limit",
                path.display()
            )));
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    String::from_utf8(buf)
        .map_err(|_| Error::Model(format!("{} is not valid UTF-8", path.display())))
}

fn compile(root: Node) -> Result<Bpe, Error> {
    if root.name != "bpe" {
        return Err(Error::Model(format!(
            "root node must be `bpe`, found `{}`",
            root.name
        )));
    }
    if !root.args.is_empty() {
        return Err(Error::Model("`bpe` takes no arguments".to_owned()));
    }
    only_props(&root, &["version"])?;
    let version = prop_u32(&root, "version")?;
    if version == 1 {
        return Err(Error::Model(
            "version 1 models do not record a pretokenizer; retrain the model".to_owned(),
        ));
    }
    if version != FORMAT_VERSION {
        return Err(Error::Model(format!("unsupported model version {version}")));
    }

    let mut pretokenizer_node = None;
    let mut specials_node = None;
    let mut merges_node = None;
    for child in root.children {
        match child.name.as_str() {
            "pretokenizer" => assign_once(&mut pretokenizer_node, child, "pretokenizer")?,
            "specials" => assign_once(&mut specials_node, child, "specials")?,
            "merges" => assign_once(&mut merges_node, child, "merges")?,
            other => {
                return Err(Error::Model(format!("unexpected node `{other}` in `bpe`")));
            }
        }
    }
    let pretokenizer_node = pretokenizer_node
        .ok_or_else(|| Error::Model("`bpe` is missing `pretokenizer`".to_owned()))?;
    let specials_node =
        specials_node.ok_or_else(|| Error::Model("`bpe` is missing `specials`".to_owned()))?;
    let merges_node =
        merges_node.ok_or_else(|| Error::Model("`bpe` is missing `merges`".to_owned()))?;
    let pretokenizer = parse_pretokenizer(&pretokenizer_node)?;
    reject_leaf_extras(&specials_node)?;
    reject_leaf_extras(&merges_node)?;

    let mut vocab = (0..BYTE_VOCAB)
        .map(|byte| vec![byte as u8])
        .collect::<Vec<_>>();
    let mut storage = BYTE_VOCAB;
    let mut specials = Vec::with_capacity(specials_node.children.len());
    for (index, child) in specials_node.children.into_iter().enumerate() {
        if child.name != "special" {
            return Err(Error::Model(format!(
                "expected `special`, found `{}`",
                child.name
            )));
        }
        if !child.children.is_empty() {
            return Err(Error::Model("`special` cannot contain children".to_owned()));
        }
        only_props(&child, &["id"])?;
        if child.args.len() != 1 {
            return Err(Error::Model(
                "`special` needs exactly one string argument".to_owned(),
            ));
        }
        let text = match &child.args[0] {
            Value::String(text) => text.clone(),
            Value::Int(_) => {
                return Err(Error::Model("`special` needs a string argument".to_owned()));
            }
        };
        if text.is_empty() {
            return Err(Error::Model("special token must not be empty".to_owned()));
        }
        let id = prop_u32(&child, "id")?;
        let expected = u32::try_from(BYTE_VOCAB + index)
            .map_err(|_| Error::Model("special token id overflowed".to_owned()))?;
        if id != expected {
            return Err(Error::Model(format!(
                "special token id {id} was expected to be {expected}"
            )));
        }
        if text.len() > MAX_TOKEN_BYTES {
            return Err(Error::Model(format!(
                "special token is {} bytes; the maximum is {MAX_TOKEN_BYTES}",
                text.len()
            )));
        }
        if specials.iter().any(|existing: &String| existing == &text) {
            return Err(Error::Model(format!("duplicate special token {text:?}")));
        }
        storage = push_token(&mut vocab, text.as_bytes(), storage)?;
        specials.push(text);
    }

    let mut merge_order = Vec::with_capacity(merges_node.children.len());
    for child in merges_node.children {
        if child.name != "merge" {
            return Err(Error::Model(format!(
                "expected `merge`, found `{}`",
                child.name
            )));
        }
        if !child.args.is_empty() || !child.children.is_empty() {
            return Err(Error::Model(
                "`merge` takes only left, right, and id properties".to_owned(),
            ));
        }
        only_props(&child, &["left", "right", "id"])?;
        let left = prop_u32(&child, "left")?;
        let right = prop_u32(&child, "right")?;
        let id = prop_u32(&child, "id")?;
        let expected = u32::try_from(vocab.len())
            .map_err(|_| Error::Model("merge id overflowed".to_owned()))?;
        if id != expected {
            return Err(Error::Model(format!(
                "merge id {id} was expected to be {expected}"
            )));
        }
        if left as usize >= vocab.len() || right as usize >= vocab.len() {
            return Err(Error::Model(format!(
                "merge {id} references a token that has not been defined"
            )));
        }
        let mut bytes = vocab[left as usize].clone();
        bytes.extend_from_slice(&vocab[right as usize]);
        if bytes.len() > MAX_TOKEN_BYTES {
            return Err(Error::Model(format!(
                "merge {id} is {} bytes; the maximum is {MAX_TOKEN_BYTES}",
                bytes.len()
            )));
        }
        storage = push_token(&mut vocab, &bytes, storage)?;
        merge_order.push((left, right));
    }

    if vocab.len() > MAX_VOCAB_SIZE {
        return Err(Error::Model(format!(
            "model vocabulary {} exceeds the maximum {MAX_VOCAB_SIZE}",
            vocab.len()
        )));
    }
    Bpe::from_parts(vocab, merge_order, specials, pretokenizer)
}

fn parse_pretokenizer(node: &Node) -> Result<Pretokenizer, Error> {
    if !node.props.is_empty() || !node.children.is_empty() || node.args.len() != 1 {
        return Err(Error::Model(
            "`pretokenizer` takes exactly one string argument".to_owned(),
        ));
    }
    let Value::String(name) = &node.args[0] else {
        return Err(Error::Model(
            "`pretokenizer` takes a string argument".to_owned(),
        ));
    };
    Pretokenizer::from_name(name)
        .ok_or_else(|| Error::Model(format!("unknown pretokenizer {name:?}")))
}

fn push_token(vocab: &mut Vec<Vec<u8>>, bytes: &[u8], storage: usize) -> Result<usize, Error> {
    let storage = storage
        .checked_add(bytes.len())
        .ok_or(Error::CountOverflow)?;
    if storage > MAX_VOCAB_STORAGE {
        return Err(Error::Model(format!(
            "model token storage exceeds {MAX_VOCAB_STORAGE} bytes"
        )));
    }
    vocab.push(bytes.to_vec());
    Ok(storage)
}

fn assign_once(slot: &mut Option<Node>, node: Node, name: &str) -> Result<(), Error> {
    if slot.is_some() {
        return Err(Error::Model(format!("duplicate `{name}` node")));
    }
    *slot = Some(node);
    Ok(())
}

fn reject_leaf_extras(node: &Node) -> Result<(), Error> {
    if !node.args.is_empty() || !node.props.is_empty() {
        return Err(Error::Model(format!(
            "`{}` takes no arguments or properties",
            node.name
        )));
    }
    Ok(())
}

fn only_props(node: &Node, allowed: &[&str]) -> Result<(), Error> {
    for (name, _) in &node.props {
        if !allowed.contains(&name.as_str()) {
            return Err(Error::Model(format!(
                "unexpected property `{name}` on `{}`",
                node.name
            )));
        }
    }
    Ok(())
}

fn prop_u32(node: &Node, name: &str) -> Result<u32, Error> {
    let mut found = None;
    for (key, value) in &node.props {
        if key == name {
            if found.is_some() {
                return Err(Error::Model(format!(
                    "duplicate property `{name}` on `{}`",
                    node.name
                )));
            }
            match value {
                Value::Int(number) => found = Some(*number),
                Value::String(_) => {
                    return Err(Error::Model(format!(
                        "property `{name}` on `{}` must be an integer",
                        node.name
                    )));
                }
            }
        }
    }
    found.ok_or_else(|| Error::Model(format!("missing property `{name}` on `{}`", node.name)))
}

struct Node {
    name: String,
    args: Vec<Value>,
    props: Vec<(String, Value)>,
    children: Vec<Node>,
}

enum Value {
    String(String),
    Int(u32),
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let pos = if input.starts_with('\u{feff}') { 3 } else { 0 };
        Self { input, pos }
    }

    fn parse_document(&mut self) -> Result<Node, Error> {
        self.skip_gaps();
        if self.eof() {
            return Err(self.err("empty model"));
        }
        let node = self.parse_node()?;
        self.skip_gaps();
        if !self.eof() {
            return Err(self.err("unexpected trailing content"));
        }
        Ok(node)
    }

    fn parse_node(&mut self) -> Result<Node, Error> {
        let name = self.parse_ident()?;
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
                    children = self.parse_children()?;
                    break;
                }
                Some(b'"') => args.push(Value::String(self.parse_string()?)),
                Some(b'0'..=b'9') => args.push(Value::Int(self.parse_u32()?)),
                Some(b'A'..=b'Z' | b'a'..=b'z' | b'_') => {
                    let key = self.parse_ident()?;
                    self.skip_horizontal();
                    if self.peek() != Some(b'=') {
                        return Err(self.err("expected '=' after a property name"));
                    }
                    self.pos += 1;
                    self.skip_horizontal();
                    props.push((key, self.parse_value()?));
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

    fn parse_children(&mut self) -> Result<Vec<Node>, Error> {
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
            children.push(self.parse_node()?);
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
        }
        Ok(self.input[start..self.pos].to_owned())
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
    use super::Bpe;
    use crate::pretokenize::Pretokenizer;

    #[test]
    fn kdl_round_trip_preserves_the_model() {
        let special = "say \"hi\"\\\n\t";
        let model = Bpe::train("ab ab ab\nac", 280, &[special, "<e>"]).unwrap();
        let restored = Bpe::from_kdl(&model.to_kdl()).unwrap();
        assert_eq!(model, restored);
        let text = "ab <e> ab";
        assert_eq!(restored.encode(text).unwrap(), model.encode(text).unwrap());
    }

    #[test]
    fn round_trip_keeps_the_pretokenizer() {
        let text = "the cat sat on the mat and the dog sat too ".repeat(20);
        let model = Bpe::train(&text, 500, &[]).unwrap();
        assert_eq!(model.pretokenizer(), Pretokenizer::Superword);
        let restored = Bpe::from_kdl(&model.to_kdl()).unwrap();
        assert_eq!(restored.pretokenizer(), Pretokenizer::Superword);
        assert!(model.to_kdl().contains("pretokenizer \"superword\""));
    }

    #[test]
    fn parser_accepts_crlf_comments_and_blank_lines() {
        let model = Bpe::train("zz zz", 260, &[]).unwrap();
        let kdl = model.to_kdl().replace('\n', "\r\n");
        assert_eq!(Bpe::from_kdl(&kdl).unwrap(), model);
    }

    #[test]
    fn parser_rejects_a_broken_merge_chain() {
        let text = r#"
            bpe version=2 {
                pretokenizer "subword"
                specials { }
                merges {
                    merge left=97 right=97 id=256
                    merge left=256 right=256 id=999
                }
            }
        "#;
        let error = Bpe::from_kdl(text).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("expected to be 257"), "{message}");
    }

    #[test]
    fn parser_rejects_an_unknown_pretokenizer() {
        let text = r#"
            bpe version=2 {
                pretokenizer "my-own-regex"
                specials { }
                merges { }
            }
        "#;
        let message = Bpe::from_kdl(text).unwrap_err().to_string();
        assert!(message.contains("unknown pretokenizer"), "{message}");
    }

    #[test]
    fn parser_rejects_version_one_with_a_retrain_hint() {
        let text = "bpe version=1 {\n    specials { }\n    merges { }\n}\n";
        let message = Bpe::from_kdl(text).unwrap_err().to_string();
        assert!(message.contains("retrain"), "{message}");
    }

    #[test]
    fn parser_rejects_an_unknown_version() {
        let text =
            "bpe version=3 {\n    pretokenizer \"subword\"\n    specials { }\n    merges { }\n}\n";
        assert!(
            Bpe::from_kdl(text)
                .unwrap_err()
                .to_string()
                .contains("version")
        );
    }
}
