//! KDL model files for byte-level BPE and character-level tokenizers.
//!
//! BPE, version 3:
//!
//! ```kdl
//! bpe version=3 {
//!     pretokenizer "subword"
//!     security hidden="reject" parse-specials=0  // fold-spaces=1 when enabled
//!     byte-ids { byte value=0 id=0 }        // only when not the identity
//!     specials { special "<|endoftext|>" id=256 }
//!     merges { merge left=97 right=98 id=257 }
//! }
//! ```
//!
//! Each merged token's bytes are the concatenation of its parents, so they
//! are derived on load rather than stored. Version 2 files, which have no
//! `security` node, load with secure defaults.
//!
//! Character-level, version 1:
//!
//! ```kdl
//! char-model version=1 {
//!     security hidden="reject" parse-specials=0
//!     unk id=0 "<unk>"
//!     specials { special "<s>" id=1 }
//!     characters { character id=2 code=97 }
//! }
//! ```
//!
//! The pretokenizer is one of a fixed set of names. A model file cannot
//! supply its own regular expression.

use maplebpe_bpe::{Bpe, Merge, Parts as BpeParts, Pretokenizer};
use maplebpe_char::{CharTokenizer, Parts as CharParts};
use maplebpe_core::error::preview;
use maplebpe_core::limits::{BYTE_VOCAB, MAX_SPECIAL_TOKENS, MAX_VOCAB_SIZE};
use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken};

use crate::Loaded;
use crate::kdl::{Node, Value, Writer, parse_document, quoted};
use crate::tokens::place;

/// Format version written for BPE models.
pub const BPE_VERSION: u32 = 3;
/// Format version written for character models.
pub const CHAR_VERSION: u32 = 1;

/// Serialize a BPE model.
#[must_use]
pub fn bpe_to_kdl(model: &Bpe) -> String {
    let mut w = Writer::new();
    w.comment("Byte-level BPE model");
    w.open(&format!("bpe version={BPE_VERSION}"));
    w.line(&format!(
        "pretokenizer {}",
        quoted(model.pretokenizer().name())
    ));
    write_security(&mut w, model.security());

    let byte_ids = model.byte_ids();
    let identity = byte_ids
        .iter()
        .enumerate()
        .all(|(byte, &id)| id as usize == byte);
    if !identity {
        w.open("byte-ids");
        for (byte, id) in byte_ids.iter().enumerate() {
            w.line(&format!("byte value={byte} id={id}"));
        }
        w.close();
    }

    w.open("specials");
    for special in model.special_tokens() {
        w.line(&format!(
            "special {} id={}",
            quoted(&special.content),
            special.id
        ));
    }
    w.close();

    w.open("merges");
    for merge in model.merges() {
        w.line(&format!(
            "merge left={} right={} id={}",
            merge.left, merge.right, merge.id
        ));
    }
    w.close();
    w.close();
    w.finish()
}

/// Serialize a character-level model.
#[must_use]
pub fn char_to_kdl(model: &CharTokenizer) -> String {
    let mut w = Writer::new();
    w.comment("Character-level model");
    w.open(&format!("char-model version={CHAR_VERSION}"));
    write_security(&mut w, model.security());
    if let (Some(id), Some(text)) = (model.unk_id(), model.unk_text()) {
        w.line(&format!("unk id={id} {}", quoted(text)));
    }

    w.open("specials");
    for special in model.special_tokens() {
        w.line(&format!(
            "special {} id={}",
            quoted(&special.content),
            special.id
        ));
    }
    w.close();

    w.open("characters");
    for (id, ch) in model.characters() {
        w.line(&format!("character id={id} code={}", u32::from(ch)));
    }
    w.close();
    w.close();
    w.finish()
}

/// The security a model file is allowed to impose without the caller's say-so.
///
/// A model file is untrusted input, and its `security` node decides how
/// untrusted *text* is encoded. Allowing or stripping hidden characters, or
/// parsing special tokens out of text, weakens the defaults, so those two
/// settings are always reset to their secure values here. Space folding is
/// kept: it only normalizes lookalike spaces, it never admits anything, and a
/// model trained with it produces different ids without it.
const fn enforced(requested: Security) -> Security {
    Security {
        hidden: HiddenPolicy::Reject,
        parse_specials: false,
        fold_spaces: requested.fold_spaces,
    }
}

fn apply_enforced(loaded: Loaded) -> Loaded {
    match loaded {
        Loaded::Bpe(model) => {
            let security = enforced(model.security());
            Loaded::Bpe(Box::new(model.with_security(security)))
        }
        Loaded::Char(model) => {
            let security = enforced(model.security());
            Loaded::Char(model.with_security(security))
        }
    }
}

/// Read a model of either kind from KDL text, **honouring the file's own
/// `security` node**, including one that allows hidden characters or parses
/// special tokens. Only for files the caller trusts.
pub fn load_trusted(text: &str) -> Result<Loaded, Error> {
    let root = parse_document(text)?;
    match root.name.as_str() {
        "bpe" => compile_bpe(&root).map(|model| Loaded::Bpe(Box::new(model))),
        "char-model" => compile_char(&root).map(Loaded::Char),
        other => Err(Error::Model(format!(
            "unknown model root `{other}`; expected `bpe` or `char-model`"
        ))),
    }
}

/// Read a model of either kind from KDL text, always with secure settings:
/// whatever the file's `security` node asks for, hidden characters are
/// rejected and special tokens are not parsed out of text. The file is still
/// fully validated, `security` node included.
pub fn load(text: &str) -> Result<Loaded, Error> {
    load_trusted(text).map(apply_enforced)
}

fn into_bpe(loaded: Loaded) -> Result<Bpe, Error> {
    match loaded {
        Loaded::Bpe(model) => Ok(*model),
        Loaded::Char(_) => Err(Error::Model("expected a `bpe` model".to_owned())),
    }
}

fn into_char(loaded: Loaded) -> Result<CharTokenizer, Error> {
    match loaded {
        Loaded::Char(model) => Ok(model),
        Loaded::Bpe(_) => Err(Error::Model("expected a `char-model` model".to_owned())),
    }
}

/// Read a BPE model from KDL text, always with secure settings (see
/// [`load_str`](crate::load_str)).
pub fn bpe_from_kdl(text: &str) -> Result<Bpe, Error> {
    into_bpe(load(text)?)
}

/// Read a BPE model from KDL text, honouring the file's `security` node (see
/// [`load_str_trusted`](crate::load_str_trusted)). Only for files the caller
/// trusts.
pub fn bpe_from_kdl_trusted(text: &str) -> Result<Bpe, Error> {
    into_bpe(load_trusted(text)?)
}

/// Read a character-level model from KDL text, always with secure settings
/// (see [`load_str`](crate::load_str)).
pub fn char_from_kdl(text: &str) -> Result<CharTokenizer, Error> {
    into_char(load(text)?)
}

/// Read a character-level model from KDL text, honouring the file's
/// `security` node (see [`load_str_trusted`](crate::load_str_trusted)). Only
/// for files the caller trusts.
pub fn char_from_kdl_trusted(text: &str) -> Result<CharTokenizer, Error> {
    into_char(load_trusted(text)?)
}

/// `fold-spaces=1` is written only when folding is on, so files of models
/// without it are unchanged, and readers that predate it refuse the property
/// rather than silently encoding differently.
fn write_security(w: &mut Writer, security: Security) {
    let fold = if security.fold_spaces {
        " fold-spaces=1"
    } else {
        ""
    };
    w.line(&format!(
        "security hidden={} parse-specials={}{fold}",
        quoted(security.hidden.name()),
        u8::from(security.parse_specials)
    ));
}

fn compile_bpe(root: &Node) -> Result<Bpe, Error> {
    reject_root_args(root)?;
    only_props(root, &["version"])?;
    let version = prop_u32(root, "version")?;
    match version {
        2 | BPE_VERSION => {}
        1 => {
            return Err(Error::Model(
                "version 1 models do not record a pretokenizer; retrain the model".to_owned(),
            ));
        }
        other => {
            return Err(Error::Model(format!(
                "unsupported bpe model version {other}"
            )));
        }
    }

    let mut pretokenizer = None;
    let mut security = None;
    let mut byte_ids_node = None;
    let mut specials_node = None;
    let mut merges_node = None;
    for child in &root.children {
        match child.name.as_str() {
            "pretokenizer" => assign_once(&mut pretokenizer, child, "pretokenizer")?,
            "security" if version >= BPE_VERSION => assign_once(&mut security, child, "security")?,
            "byte-ids" if version >= BPE_VERSION => {
                assign_once(&mut byte_ids_node, child, "byte-ids")?;
            }
            "specials" => assign_once(&mut specials_node, child, "specials")?,
            "merges" => assign_once(&mut merges_node, child, "merges")?,
            other => {
                return Err(Error::Model(format!("unexpected node `{other}` in `bpe`")));
            }
        }
    }
    let pretokenizer = parse_pretokenizer(require(pretokenizer, "pretokenizer", "bpe")?)?;
    let security = match security {
        Some(node) => parse_security(node)?,
        None => Security::default(),
    };
    let specials_node = require(specials_node, "specials", "bpe")?;
    let merges_node = require(merges_node, "merges", "bpe")?;
    reject_leaf_extras(specials_node)?;
    reject_leaf_extras(merges_node)?;

    let byte_ids = match byte_ids_node {
        Some(node) => parse_byte_ids(node)?,
        None => identity_byte_ids(),
    };

    let specials = parse_specials(specials_node)?;
    check_count(merges_node, MAX_VOCAB_SIZE, "merges")?;
    let mut merges = Vec::with_capacity(merges_node.children.len());
    for child in &merges_node.children {
        merges.push(parse_merge(child)?);
    }

    // Base tokens are the bytes and specials. Merged tokens are derived from
    // them, so the file never has to state their bytes.
    let mut base: Vec<Option<Vec<u8>>> = Vec::new();
    for (byte, &id) in byte_ids.iter().enumerate() {
        place(&mut base, id, vec![byte as u8])?;
    }
    for special in &specials {
        place(&mut base, special.id, special.content.as_bytes().to_vec())?;
    }
    let tokens = Bpe::derive_tokens(base, &merges)?;

    Bpe::from_parts(BpeParts {
        tokens,
        byte_ids,
        specials,
        merges,
        pretokenizer,
        security,
    })
}

fn compile_char(root: &Node) -> Result<CharTokenizer, Error> {
    reject_root_args(root)?;
    only_props(root, &["version"])?;
    let version = prop_u32(root, "version")?;
    if version != CHAR_VERSION {
        return Err(Error::Model(format!(
            "unsupported char-model version {version}"
        )));
    }

    let mut security = None;
    let mut unk_node = None;
    let mut specials_node = None;
    let mut characters_node = None;
    for child in &root.children {
        match child.name.as_str() {
            "security" => assign_once(&mut security, child, "security")?,
            "unk" => assign_once(&mut unk_node, child, "unk")?,
            "specials" => assign_once(&mut specials_node, child, "specials")?,
            "characters" => assign_once(&mut characters_node, child, "characters")?,
            other => {
                return Err(Error::Model(format!(
                    "unexpected node `{other}` in `char-model`"
                )));
            }
        }
    }
    let security = match security {
        Some(node) => parse_security(node)?,
        None => Security::default(),
    };
    let specials_node = require(specials_node, "specials", "char-model")?;
    let characters_node = require(characters_node, "characters", "char-model")?;
    reject_leaf_extras(specials_node)?;
    reject_leaf_extras(characters_node)?;

    let unk = match unk_node {
        Some(node) => {
            only_props(node, &["id"])?;
            if !node.children.is_empty() || node.args.len() != 1 {
                return Err(Error::Model(
                    "`unk` takes one string argument and an id".to_owned(),
                ));
            }
            let content = string_arg(&node.args[0], "unk")?;
            Some(SpecialToken {
                id: checked_id(prop_u32(node, "id")?)?,
                content,
            })
        }
        None => None,
    };

    let specials = parse_specials(specials_node)?;
    check_count(characters_node, MAX_VOCAB_SIZE, "characters")?;
    let mut chars = Vec::with_capacity(characters_node.children.len());
    for child in &characters_node.children {
        if child.name != "character" {
            return Err(Error::Model(format!(
                "expected `character`, found `{}`",
                child.name
            )));
        }
        if !child.args.is_empty() || !child.children.is_empty() {
            return Err(Error::Model(
                "`character` takes only id and code properties".to_owned(),
            ));
        }
        only_props(child, &["id", "code"])?;
        let id = checked_id(prop_u32(child, "id")?)?;
        let code = prop_u32(child, "code")?;
        let ch = char::from_u32(code).ok_or_else(|| {
            Error::Model(format!(
                "character code {code} is not a Unicode scalar value"
            ))
        })?;
        chars.push((id, ch));
    }

    CharTokenizer::from_parts(CharParts {
        chars,
        specials,
        unk,
        security,
    })
}

fn identity_byte_ids() -> [u32; BYTE_VOCAB] {
    let mut ids = [0u32; BYTE_VOCAB];
    for (byte, slot) in ids.iter_mut().enumerate() {
        *slot = byte as u32;
    }
    ids
}

fn parse_byte_ids(node: &Node) -> Result<[u32; BYTE_VOCAB], Error> {
    reject_leaf_extras(node)?;
    let mut ids: [Option<u32>; BYTE_VOCAB] = [None; BYTE_VOCAB];
    for child in &node.children {
        if child.name != "byte" {
            return Err(Error::Model(format!(
                "expected `byte`, found `{}`",
                child.name
            )));
        }
        if !child.args.is_empty() || !child.children.is_empty() {
            return Err(Error::Model(
                "`byte` takes only value and id properties".to_owned(),
            ));
        }
        only_props(child, &["value", "id"])?;
        let value = prop_u32(child, "value")?;
        let byte = usize::try_from(value)
            .ok()
            .filter(|&b| b < BYTE_VOCAB)
            .ok_or_else(|| Error::Model(format!("byte value {value} is out of range")))?;
        if ids[byte].is_some() {
            return Err(Error::Model(format!("byte {byte} is listed twice")));
        }
        ids[byte] = Some(checked_id(prop_u32(child, "id")?)?);
    }
    let mut out = [0u32; BYTE_VOCAB];
    for (byte, slot) in ids.iter().enumerate() {
        out[byte] = slot.ok_or_else(|| Error::Model(format!("byte {byte} is missing")))?;
    }
    Ok(out)
}

/// Refuse a block with more than `maximum` children before allocating for it.
fn check_count(node: &Node, maximum: usize, what: &str) -> Result<(), Error> {
    if node.children.len() > maximum {
        return Err(Error::Model(format!(
            "{} {what}; the maximum is {maximum}",
            node.children.len()
        )));
    }
    Ok(())
}

fn parse_specials(node: &Node) -> Result<Vec<SpecialToken>, Error> {
    check_count(node, MAX_SPECIAL_TOKENS, "special tokens")?;
    node.children.iter().map(parse_special).collect()
}

fn parse_special(child: &Node) -> Result<SpecialToken, Error> {
    if child.name != "special" {
        return Err(Error::Model(format!(
            "expected `special`, found `{}`",
            child.name
        )));
    }
    if !child.children.is_empty() {
        return Err(Error::Model("`special` cannot contain children".to_owned()));
    }
    only_props(child, &["id"])?;
    if child.args.len() != 1 {
        return Err(Error::Model(
            "`special` needs exactly one string argument".to_owned(),
        ));
    }
    let content = string_arg(&child.args[0], "special")?;
    Ok(SpecialToken {
        id: checked_id(prop_u32(child, "id")?)?,
        content,
    })
}

fn parse_merge(child: &Node) -> Result<Merge, Error> {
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
    only_props(child, &["left", "right", "id"])?;
    Ok(Merge {
        left: checked_id(prop_u32(child, "left")?)?,
        right: checked_id(prop_u32(child, "right")?)?,
        id: checked_id(prop_u32(child, "id")?)?,
    })
}

fn parse_pretokenizer(node: &Node) -> Result<Pretokenizer, Error> {
    if !node.props.is_empty() || !node.children.is_empty() || node.args.len() != 1 {
        return Err(Error::Model(
            "`pretokenizer` takes exactly one string argument".to_owned(),
        ));
    }
    let name = string_arg(&node.args[0], "pretokenizer")?;
    Pretokenizer::from_name(&name)
        .ok_or_else(|| Error::Model(format!("unknown pretokenizer {}", preview(&name))))
}

fn parse_security(node: &Node) -> Result<Security, Error> {
    if !node.args.is_empty() || !node.children.is_empty() {
        return Err(Error::Model(
            "`security` takes only hidden, parse-specials, and fold-spaces properties".to_owned(),
        ));
    }
    only_props(node, &["hidden", "parse-specials", "fold-spaces"])?;
    let hidden = match prop(node, "hidden")? {
        None => HiddenPolicy::Reject,
        Some(Value::String(name)) => HiddenPolicy::from_name(name).ok_or_else(|| {
            Error::Model(format!(
                "unknown hidden-character policy {}; use reject, strip, or allow",
                preview(name)
            ))
        })?,
        Some(Value::Int(_)) => {
            return Err(Error::Model("`hidden` must be a string".to_owned()));
        }
    };
    let parse_specials = match prop(node, "parse-specials")? {
        None | Some(Value::Int(0)) => false,
        Some(Value::Int(1)) => true,
        Some(_) => {
            return Err(Error::Model("`parse-specials` must be 0 or 1".to_owned()));
        }
    };
    let fold_spaces = match prop(node, "fold-spaces")? {
        None | Some(Value::Int(0)) => false,
        Some(Value::Int(1)) => true,
        Some(_) => {
            return Err(Error::Model("`fold-spaces` must be 0 or 1".to_owned()));
        }
    };
    Ok(Security {
        hidden,
        parse_specials,
        fold_spaces,
    })
}

/// The root's name has already been matched by [`load`]; only arguments are
/// left to refuse.
fn reject_root_args(root: &Node) -> Result<(), Error> {
    if !root.args.is_empty() {
        return Err(Error::Model(format!("`{}` takes no arguments", root.name)));
    }
    Ok(())
}

fn checked_id(id: u32) -> Result<u32, Error> {
    if id as usize >= MAX_VOCAB_SIZE {
        return Err(Error::Model(format!(
            "token id {id} is above the maximum {}",
            MAX_VOCAB_SIZE - 1
        )));
    }
    Ok(id)
}

fn string_arg(value: &Value, what: &str) -> Result<String, Error> {
    match value {
        Value::String(text) if !text.is_empty() => Ok(text.clone()),
        Value::String(_) => Err(Error::Model(format!("`{what}` must not be empty"))),
        Value::Int(_) => Err(Error::Model(format!("`{what}` needs a string argument"))),
    }
}

fn assign_once<'a>(slot: &mut Option<&'a Node>, node: &'a Node, name: &str) -> Result<(), Error> {
    if slot.is_some() {
        return Err(Error::Model(format!("duplicate `{name}` node")));
    }
    *slot = Some(node);
    Ok(())
}

fn require<'a>(node: Option<&'a Node>, name: &str, parent: &str) -> Result<&'a Node, Error> {
    node.ok_or_else(|| Error::Model(format!("`{parent}` is missing `{name}`")))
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

fn prop<'a>(node: &'a Node, name: &str) -> Result<Option<&'a Value>, Error> {
    let mut found = None;
    for (key, value) in &node.props {
        if key == name {
            if found.is_some() {
                return Err(Error::Model(format!(
                    "duplicate property `{name}` on `{}`",
                    node.name
                )));
            }
            found = Some(value);
        }
    }
    Ok(found)
}

fn prop_u32(node: &Node, name: &str) -> Result<u32, Error> {
    match prop(node, name)? {
        Some(Value::Int(number)) => Ok(*number),
        Some(Value::String(_)) => Err(Error::Model(format!(
            "property `{name}` on `{}` must be an integer",
            node.name
        ))),
        None => Err(Error::Model(format!(
            "missing property `{name}` on `{}`",
            node.name
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bpe_from_kdl, bpe_from_kdl_trusted, bpe_to_kdl, char_from_kdl, char_from_kdl_trusted,
        char_to_kdl, load, load_trusted,
    };
    use crate::Loaded;
    use maplebpe_bpe::{Bpe, Tokenizer};
    use maplebpe_char::{CharTokenizer, Config};
    use maplebpe_core::{HiddenPolicy, Security};

    #[test]
    fn bpe_round_trip_preserves_the_model() {
        let special = "say \"hi\"\\\n\t";
        let model = Bpe::train("ab ab ab\nac", 280, &[special, "<e>"]).unwrap();
        let restored = bpe_from_kdl(&bpe_to_kdl(&model)).unwrap();
        assert_eq!(model, restored);
        let text = "ab <e> ab";
        assert_eq!(restored.encode(text).unwrap(), model.encode(text).unwrap());
    }

    #[test]
    fn round_trip_keeps_pretokenizer_and_security() {
        let text = "the cat sat on the mat and the dog sat too ".repeat(20);
        let model = Bpe::train(&text, 500, &[]).unwrap();
        let kdl = bpe_to_kdl(&model);
        assert!(kdl.contains("pretokenizer \"superword\""));
        assert!(kdl.contains("security hidden=\"reject\" parse-specials=0"));
        let restored = bpe_from_kdl(&kdl).unwrap();
        assert_eq!(
            restored.pretokenizer(),
            maplebpe_bpe::Pretokenizer::Superword
        );
        assert_eq!(restored.security(), Security::default());
        assert!(!kdl.contains("fold-spaces"));
    }

    #[test]
    fn space_folding_round_trips_for_both_model_kinds() {
        let folding = Security {
            fold_spaces: true,
            ..Security::default()
        };
        let bpe = Bpe::train("ab ab ab", 260, &[])
            .unwrap()
            .with_security(folding);
        let kdl = bpe_to_kdl(&bpe);
        assert!(kdl.contains("security hidden=\"reject\" parse-specials=0 fold-spaces=1"));
        let restored = bpe_from_kdl(&kdl).unwrap();
        assert_eq!(restored.security(), folding);
        assert_eq!(
            restored.encode("ab\u{A0}ab").unwrap(),
            restored.encode("ab ab").unwrap()
        );

        let config = Config {
            fold_spaces: true,
            ..Config::new(20, &[])
        };
        let char_model = CharTokenizer::train("a b", &config).unwrap();
        let restored = char_from_kdl(&char_to_kdl(&char_model)).unwrap();
        assert_eq!(restored, char_model);
        assert!(restored.security().fold_spaces);

        for bad in ["fold-spaces=2", "fold-spaces=\"yes\""] {
            let text = kdl.replace("fold-spaces=1", bad);
            assert!(bpe_from_kdl(&text).is_err(), "{bad}");
        }
    }

    #[test]
    fn version_two_files_load_with_secure_defaults() {
        let text = r#"
            bpe version=2 {
                pretokenizer "subword"
                specials { special "<e>" id=256 }
                merges { merge left=97 right=98 id=257 }
            }
        "#;
        let model = bpe_from_kdl(text).unwrap();
        assert_eq!(model.security(), Security::default());
        // Specials are literal by default, so `<e>` encodes as its bytes.
        assert_eq!(model.encode("ab<e>").unwrap(), vec![257, 60, 101, 62]);
        assert_eq!(model.encode_with_specials("ab<e>").unwrap(), vec![257, 256]);
        assert_eq!(model.token_bytes(257), Some(&b"ab"[..]));
    }

    #[test]
    fn hand_written_merges_must_chain_correctly() {
        let text = r#"
            bpe version=3 {
                pretokenizer "subword"
                security hidden="reject" parse-specials=0
                specials { }
                merges {
                    merge left=97 right=97 id=256
                    merge left=256 right=256 id=257
                }
            }
        "#;
        let model = bpe_from_kdl(text).unwrap();
        assert_eq!(model.token_bytes(257), Some(&b"aaaa"[..]));

        // A merge that uses a token nothing defines is rejected.
        let broken = text.replace("left=256 right=256", "left=300 right=256");
        assert!(bpe_from_kdl(&broken).is_err());
    }

    #[test]
    fn specials_are_atomic_and_the_longest_match_wins() {
        let text = r#"
            bpe version=3 {
                pretokenizer "subword"
                security hidden="reject" parse-specials=1
                specials {
                    special "<|e|>" id=256
                    special "<|e|>extra" id=257
                }
                merges { merge left=97 right=98 id=258 }
            }
        "#;
        let model = bpe_from_kdl_trusted(text).unwrap();
        assert_eq!(model.encode("ab<|e|>ab").unwrap(), vec![258, 256, 258]);
        assert_eq!(model.encode("<|e|>extra").unwrap(), vec![257]);
    }

    /// A file that asks for hidden characters to be allowed and for special
    /// tokens to be parsed out of text.
    const RELAXED_BPE: &str = r#"
        bpe version=3 {
            pretokenizer "subword"
            security hidden="allow" parse-specials=1 fold-spaces=1
            specials { special "<|e|>" id=256 }
            merges { merge left=97 right=98 id=257 }
        }
    "#;

    const RELAXED_CHAR: &str = r#"
        char-model version=1 {
            security hidden="strip" parse-specials=1
            unk id=0 "<unk>"
            specials { special "<s>" id=1 }
            characters { character id=2 code=97 }
        }
    "#;

    #[test]
    fn default_loaders_ignore_a_file_that_relaxes_security() {
        let model = bpe_from_kdl(RELAXED_BPE).unwrap();
        // Hidden characters stay rejected and specials stay literal text...
        assert_eq!(model.security().hidden, HiddenPolicy::Reject);
        assert!(!model.security().relaxes_defaults());
        assert!(model.encode("a\u{200B}b").is_err());
        assert_eq!(model.encode("ab<|e|>").unwrap()[0], 257);
        assert!(!model.encode("ab<|e|>").unwrap().contains(&256));
        // ...while space folding, which changes ids and admits nothing, is kept.
        assert!(model.security().fold_spaces);

        let chars = char_from_kdl(RELAXED_CHAR).unwrap();
        assert_eq!(chars.security(), Security::default());
        assert!(chars.encode("a\u{200B}a").is_err());

        match load(RELAXED_BPE).unwrap() {
            Loaded::Bpe(model) => assert!(!model.security().relaxes_defaults()),
            Loaded::Char(_) => panic!("expected a BPE model"),
        }
        match load(RELAXED_CHAR).unwrap() {
            Loaded::Char(model) => assert!(!model.security().relaxes_defaults()),
            Loaded::Bpe(_) => panic!("expected a character model"),
        }
    }

    #[test]
    fn trusted_loaders_honour_the_file() {
        let model = bpe_from_kdl_trusted(RELAXED_BPE).unwrap();
        assert_eq!(model.security().hidden, HiddenPolicy::Allow);
        assert!(model.security().parse_specials);
        assert!(model.encode("ab<|e|>").unwrap().contains(&256));

        let chars = char_from_kdl_trusted(RELAXED_CHAR).unwrap();
        assert_eq!(chars.security().hidden, HiddenPolicy::Strip);
        assert!(chars.security().parse_specials);

        match load_trusted(RELAXED_BPE).unwrap() {
            Loaded::Bpe(model) => assert!(model.security().relaxes_defaults()),
            Loaded::Char(_) => panic!("expected a BPE model"),
        }
    }

    #[test]
    fn default_loaders_still_validate_the_security_node() {
        for bad in [
            r#"security hidden="sometimes" parse-specials=0"#,
            r#"security hidden="reject" parse-specials=7"#,
            r#"security hidden="reject" parse-specials=0 extra=1"#,
        ] {
            let text = RELAXED_BPE.replace(
                r#"security hidden="allow" parse-specials=1 fold-spaces=1"#,
                bad,
            );
            assert!(bpe_from_kdl(&text).is_err(), "{bad}");
        }
    }

    #[test]
    fn non_identity_byte_ids_round_trip() {
        // Byte 0 gets id 255 and byte 255 gets id 0, as a vocabulary with a
        // different layout would have. Each byte's token sits at its own id.
        let mut byte_ids = [0u32; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = byte as u32;
        }
        byte_ids.swap(0, 255);
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None; 256];
        for (byte, &id) in byte_ids.iter().enumerate() {
            tokens[id as usize] = Some(vec![byte as u8]);
        }
        let model = Bpe::from_parts(maplebpe_bpe::Parts {
            tokens,
            byte_ids,
            specials: vec![],
            merges: vec![],
            pretokenizer: maplebpe_bpe::Pretokenizer::Subword,
            security: Security::default(),
        })
        .unwrap();
        let kdl = bpe_to_kdl(&model);
        assert!(kdl.contains("byte-ids"));
        let restored = bpe_from_kdl(&kdl).unwrap();
        assert_eq!(restored, model);
        assert_eq!(restored.byte_id(0), 255);
    }

    #[test]
    fn huge_ids_are_rejected_before_allocation() {
        let text = r#"
            bpe version=3 {
                pretokenizer "subword"
                specials { special "<e>" id=4000000000 }
                merges { }
            }
        "#;
        assert!(bpe_from_kdl(text).is_err());
    }

    #[test]
    fn unknown_pretokenizer_and_old_versions_are_rejected() {
        let unknown =
            "bpe version=3 {\n pretokenizer \"regex-from-file\"\n specials { }\n merges { }\n}\n";
        assert!(
            bpe_from_kdl(unknown)
                .unwrap_err()
                .to_string()
                .contains("unknown pretokenizer")
        );
        let v1 = "bpe version=1 {\n specials { }\n merges { }\n}\n";
        assert!(
            bpe_from_kdl(v1)
                .unwrap_err()
                .to_string()
                .contains("retrain")
        );
        let v9 = "bpe version=9 {\n pretokenizer \"subword\"\n specials { }\n merges { }\n}\n";
        assert!(bpe_from_kdl(v9).is_err());
    }

    #[test]
    fn char_round_trip_preserves_the_model() {
        let config = Config {
            hidden: HiddenPolicy::Strip,
            ..Config::new(40, &["<s>"])
        };
        let model = CharTokenizer::train("hello world, héllo 你好", &config).unwrap();
        let kdl = char_to_kdl(&model);
        assert!(kdl.contains("char-model version=1"));
        // The model was trained to strip hidden characters, so only the
        // trusted loader gives that back; the default loader never does.
        let restored = char_from_kdl_trusted(&kdl).unwrap();
        assert_eq!(restored, model);
        let ids = restored.encode("hello").unwrap();
        assert_eq!(restored.decode_to_string(&ids).unwrap(), "hello");

        let secure = char_from_kdl(&kdl).unwrap();
        assert_eq!(secure.security().hidden, HiddenPolicy::Reject);
        assert_eq!(secure.encode("hello").unwrap(), ids);
        assert_eq!(secure, model.with_security(Security::default()));
    }

    #[test]
    fn bpe_loader_rejects_char_files() {
        let model = CharTokenizer::train("abc", &Config::new(10, &[])).unwrap();
        assert!(bpe_from_kdl(&char_to_kdl(&model)).is_err());
    }

    /// A damaged model file must produce an error, never a panic. Every
    /// truncation point and every single-character replacement is tried.
    #[test]
    fn damaged_model_files_never_panic() {
        let model = Bpe::train("ab ab ab cd cd\nef", 280, &["<e>"]).unwrap();
        let text = bpe_to_kdl(&model);
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(text.len()))
            .collect();
        for &cut in &boundaries {
            let _ = bpe_from_kdl(&text[..cut]);
        }
        for (index, ch) in text.char_indices() {
            if ch == '#' {
                continue;
            }
            let mut damaged = String::with_capacity(text.len());
            damaged.push_str(&text[..index]);
            damaged.push('#');
            damaged.push_str(&text[index + ch.len_utf8()..]);
            let _ = bpe_from_kdl(&damaged);
        }
    }
}
