//! Hugging Face `tokenizer.json` files for byte-level BPE.
//!
//! Import accepts only configurations this library reproduces exactly. A
//! file with a normalizer, a template post-processor, byte fallback, unknown
//! pre-tokenizers, or anything else that changes encoding is refused with an
//! explanation. Pre-tokenizer regexes are matched against the library's fixed
//! presets, and a file never supplies a regex that gets compiled.
//!
//! Added tokens are imported as special tokens. They are literal text by
//! default, as with every model here. Call `encode_with_specials` to match
//! them, as Hugging Face does for its own added tokens.

use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

use tok_bpe::{Bpe, Merge, Parts, Pretokenizer, Tokenizer};
use tok_core::limits::{BYTE_VOCAB, MAX_VOCAB_SIZE};
use tok_core::{Error, Security, SpecialToken};

use crate::bytelevel;

/// Read a `tokenizer.json` byte-level BPE model.
pub fn import(text: &str) -> Result<Bpe, Error> {
    let root: Value = serde_json::from_str(text)
        .map_err(|err| Error::Model(format!("tokenizer.json is not valid JSON: {err}")))?;
    let root = object(&root, "tokenizer.json")?;

    null_or_absent(
        root,
        "normalizer",
        "normalizers change the text before encoding",
    )?;
    let pretokenizer = parse_pre_tokenizer(root.get("pre_tokenizer"))?;
    check_post_processor(root.get("post_processor"))?;
    check_decoder(root.get("decoder"))?;

    let model = object(
        root.get("model")
            .ok_or_else(|| Error::Model("tokenizer.json has no `model`".to_owned()))?,
        "model",
    )?;
    let kind = model.get("type").and_then(Value::as_str);
    if kind != Some("BPE") {
        return Err(Error::Unsupported(format!(
            "model type {kind:?} is not supported; only BPE"
        )));
    }
    for key in [
        "dropout",
        "unk_token",
        "continuing_subword_prefix",
        "end_of_word_suffix",
    ] {
        null_or_absent(model, key, "this option changes BPE encoding")?;
    }
    for key in ["fuse_unk", "byte_fallback", "ignore_merges"] {
        false_or_absent(model, key)?;
    }

    // Vocabulary: token text to id, and id to text.
    let vocab = object(
        model
            .get("vocab")
            .ok_or_else(|| Error::Model("model has no `vocab`".to_owned()))?,
        "vocab",
    )?;
    let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
    let mut texts: HashMap<u32, &str> = HashMap::with_capacity(vocab.len());
    for (text, id) in vocab {
        let id = id_value(id, "vocabulary id")?;
        if ids.insert(text.as_str(), id).is_some() || texts.insert(id, text.as_str()).is_some() {
            return Err(Error::Model(format!("vocabulary id {id} is used twice")));
        }
    }
    let max_id = texts.keys().copied().max().map_or(0, |id| id as usize + 1);

    // Byte tokens.
    let mut base: Vec<Option<Vec<u8>>> = vec![None; max_id.max(BYTE_VOCAB)];
    let mut byte_ids = [0u32; BYTE_VOCAB];
    for (byte, slot) in byte_ids.iter_mut().enumerate() {
        let symbol = bytelevel::byte_char(byte as u8).to_string();
        let id = *ids.get(symbol.as_str()).ok_or_else(|| {
            Error::Model(format!(
                "the byte-level vocabulary has no token for byte {byte:#04x}"
            ))
        })?;
        *slot = id;
        place(&mut base, id, vec![byte as u8])?;
    }

    // Added tokens become specials. Each must agree with the vocabulary.
    let mut specials = Vec::new();
    let mut special_ids = HashSet::new();
    if let Some(added) = root.get("added_tokens") {
        let added = added
            .as_array()
            .ok_or_else(|| Error::Model("`added_tokens` must be an array".to_owned()))?;
        for entry in added {
            let entry = object(entry, "added token")?;
            let content = entry
                .get("content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .ok_or_else(|| Error::Model("added token needs non-empty `content`".to_owned()))?;
            let id = id_value(
                entry
                    .get("id")
                    .ok_or_else(|| Error::Model("added token needs an `id`".to_owned()))?,
                "added token id",
            )?;
            if entry.get("normalized").and_then(Value::as_bool) == Some(true) {
                return Err(Error::Unsupported(
                    "normalized added tokens need a normalizer, which is not supported".to_owned(),
                ));
            }
            match texts.get(&id) {
                Some(existing) if *existing != content => {
                    return Err(Error::Model(format!(
                        "added token {content:?} disagrees with vocabulary id {id}"
                    )));
                }
                _ => {}
            }
            if !special_ids.insert(id) {
                return Err(Error::Model(format!("added token id {id} is used twice")));
            }
            place(&mut base, id, content.as_bytes().to_vec())?;
            specials.push(SpecialToken {
                id,
                content: content.to_owned(),
            });
        }
    }

    // Merges, in priority order.
    let merge_list = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Model("model has no `merges` array".to_owned()))?;
    let mut merges = Vec::with_capacity(merge_list.len());
    for entry in merge_list {
        let (left_text, right_text) = match entry {
            Value::String(pair) => {
                let (left, right) = pair.split_once(' ').ok_or_else(|| {
                    Error::Model(format!("merge {pair:?} must contain one space"))
                })?;
                if right.contains(' ') {
                    return Err(Error::Model(format!("merge {pair:?} has too many parts")));
                }
                (left, right)
            }
            Value::Array(pair) if pair.len() == 2 => {
                let left = pair[0]
                    .as_str()
                    .ok_or_else(|| Error::Model("merge parts must be strings".to_owned()))?;
                let right = pair[1]
                    .as_str()
                    .ok_or_else(|| Error::Model("merge parts must be strings".to_owned()))?;
                (left, right)
            }
            _ => return Err(Error::Model("each merge must be a pair".to_owned())),
        };
        let left = lookup(&ids, left_text)?;
        let right = lookup(&ids, right_text)?;
        let merged = format!("{left_text}{right_text}");
        let id = lookup(&ids, &merged)?;
        merges.push(Merge { left, right, id });
    }

    let derived = Bpe::derive_tokens(base, &merges)?;

    // Every vocabulary entry must match the bytes its merges produce.
    for (text, &id) in &ids {
        if special_ids.contains(&id) {
            continue;
        }
        let expected = bytelevel::decode(text)?;
        match derived.get(id as usize).and_then(Option::as_deref) {
            Some(bytes) if bytes == expected.as_slice() => {}
            _ => {
                return Err(Error::Model(format!(
                    "vocabulary entry {text:?} does not match the bytes its merges produce"
                )));
            }
        }
    }

    Bpe::from_parts(Parts {
        tokens: derived,
        byte_ids,
        specials,
        merges,
        pretokenizer,
        security: Security::default(),
    })
}

/// Write `model` as a `tokenizer.json` byte-level BPE model.
///
/// Refused when the ids are not contiguous from zero, or when a merge uses a
/// special token, since Hugging Face merges only vocabulary text.
pub fn export(model: &Bpe) -> Result<String, Error> {
    let count = model.vocab_size();
    let largest = model.tokens().map(|(id, _)| id as usize).max().unwrap_or(0);
    if count == 0 || largest + 1 != count {
        return Err(Error::Unsupported(
            "Hugging Face vocabularies need contiguous ids starting at zero".to_owned(),
        ));
    }

    let specials: HashMap<u32, &str> = model
        .special_tokens()
        .iter()
        .map(|special| (special.id, special.content.as_str()))
        .collect();
    let text_of = |id: u32, bytes: &[u8]| -> String {
        match specials.get(&id) {
            Some(content) => (*content).to_owned(),
            None => bytelevel::encode(bytes),
        }
    };

    let mut vocab = Map::new();
    for (id, bytes) in model.tokens() {
        let key = text_of(id, bytes);
        if vocab.insert(key.clone(), json!(id)).is_some() {
            return Err(Error::Unsupported(format!(
                "two tokens share the text {key:?}"
            )));
        }
    }

    let mut merges = Vec::with_capacity(model.merges().len());
    for merge in model.merges() {
        if specials.contains_key(&merge.left) || specials.contains_key(&merge.right) {
            return Err(Error::Unsupported(
                "a merge uses a special token, which Hugging Face cannot express".to_owned(),
            ));
        }
        let left = model
            .token_bytes(merge.left)
            .ok_or(Error::Internal("merge references an undefined token"))?;
        let right = model
            .token_bytes(merge.right)
            .ok_or(Error::Internal("merge references an undefined token"))?;
        merges.push(json!([bytelevel::encode(left), bytelevel::encode(right)]));
    }

    let mut added = Vec::with_capacity(model.special_tokens().len());
    for special in model.special_tokens() {
        added.push(json!({
            "id": special.id,
            "content": special.content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        }));
    }

    let root = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer_json(model.pretokenizer()),
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true,
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        },
    });
    serde_json::to_string_pretty(&root)
        .map_err(|err| Error::Model(format!("cannot serialize tokenizer.json: {err}")))
}

fn pre_tokenizer_json(kind: Pretokenizer) -> Value {
    match kind {
        Pretokenizer::Gpt2 => json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true,
        }),
        other => json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": other.pattern() },
                    "behavior": "Isolated",
                    "invert": false,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false,
                },
            ],
        }),
    }
}

fn parse_pre_tokenizer(value: Option<&Value>) -> Result<Pretokenizer, Error> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Err(Error::Unsupported(
            "a tokenizer without a pre-tokenizer is not supported".to_owned(),
        ));
    };
    let node = object(value, "pre_tokenizer")?;
    match node.get("type").and_then(Value::as_str) {
        Some("ByteLevel") if flag(node, "use_regex", true)? => Ok(Pretokenizer::Gpt2),
        Some("Sequence") => {
            let steps = node
                .get("pretokenizers")
                .and_then(Value::as_array)
                .filter(|steps| steps.len() == 2)
                .ok_or_else(|| {
                    Error::Unsupported(
                        "only Sequence of [Split, ByteLevel] is supported".to_owned(),
                    )
                })?;
            let split = object(&steps[0], "pre_tokenizer step")?;
            let level = object(&steps[1], "pre_tokenizer step")?;
            if split.get("type").and_then(Value::as_str) != Some("Split")
                || level.get("type").and_then(Value::as_str) != Some("ByteLevel")
                || flag(level, "use_regex", true)?
            {
                return Err(Error::Unsupported(
                    "only Sequence of [Split, ByteLevel(use_regex=false)] is supported".to_owned(),
                ));
            }
            if split.get("behavior").and_then(Value::as_str) != Some("Isolated")
                || flag(split, "invert", false)?
            {
                return Err(Error::Unsupported(
                    "only the Isolated, non-inverted Split behavior is supported".to_owned(),
                ));
            }
            let pattern = split
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Unsupported("Split needs a Regex pattern".to_owned()))?;
            Pretokenizer::ALL
                .into_iter()
                .find(|kind| kind.pattern() == pattern)
                .ok_or_else(|| {
                    Error::Unsupported(
                        "this Split pattern is not one of the built-in pretokenizers".to_owned(),
                    )
                })
        }
        other => Err(Error::Unsupported(format!(
            "pre-tokenizer {other:?} is not supported"
        ))),
    }
}

fn check_post_processor(value: Option<&Value>) -> Result<(), Error> {
    match value.filter(|value| !value.is_null()) {
        None => Ok(()),
        Some(value) => match object(value, "post_processor")?
            .get("type")
            .and_then(Value::as_str)
        {
            Some("ByteLevel") => Ok(()),
            other => Err(Error::Unsupported(format!(
                "post-processor {other:?} may add tokens; only ByteLevel is supported"
            ))),
        },
    }
}

fn check_decoder(value: Option<&Value>) -> Result<(), Error> {
    match value.filter(|value| !value.is_null()) {
        None => Ok(()),
        Some(value) => match object(value, "decoder")?
            .get("type")
            .and_then(Value::as_str)
        {
            Some("ByteLevel") => Ok(()),
            other => Err(Error::Unsupported(format!(
                "decoder {other:?} is not supported; only ByteLevel"
            ))),
        },
    }
}

fn object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, Error> {
    value
        .as_object()
        .ok_or_else(|| Error::Model(format!("`{what}` must be an object")))
}

fn null_or_absent(map: &Map<String, Value>, key: &str, why: &str) -> Result<(), Error> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(_) => Err(Error::Unsupported(format!("`{key}` is set; {why}"))),
    }
}

fn false_or_absent(map: &Map<String, Value>, key: &str) -> Result<(), Error> {
    match map.get(key) {
        None | Some(Value::Bool(false)) => Ok(()),
        Some(_) => Err(Error::Unsupported(format!(
            "`{key}` is enabled; this changes BPE encoding"
        ))),
    }
}

fn flag(map: &Map<String, Value>, key: &str, default: bool) -> Result<bool, Error> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(Error::Model(format!("`{key}` must be true or false"))),
    }
}

fn id_value(value: &Value, what: &str) -> Result<u32, Error> {
    let number = value
        .as_u64()
        .ok_or_else(|| Error::Model(format!("{what} must be a non-negative integer")))?;
    let id = u32::try_from(number).map_err(|_| Error::Model(format!("{what} is too large")))?;
    if id as usize >= MAX_VOCAB_SIZE {
        return Err(Error::Model(format!(
            "{what} {id} is above the maximum {}",
            MAX_VOCAB_SIZE - 1
        )));
    }
    Ok(id)
}

fn lookup(ids: &HashMap<&str, u32>, text: &str) -> Result<u32, Error> {
    ids.get(text).copied().ok_or_else(|| {
        Error::Model(format!(
            "merge uses {text:?}, which is not in the vocabulary"
        ))
    })
}

fn place(base: &mut Vec<Option<Vec<u8>>>, id: u32, bytes: Vec<u8>) -> Result<(), Error> {
    let slot = id as usize;
    if base.len() <= slot {
        base.resize(slot + 1, None);
    }
    if base[slot].is_some() {
        return Err(Error::Model(format!("token id {id} is used twice")));
    }
    base[slot] = Some(bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{export, import};
    use tok_bpe::{Bpe, Pretokenizer, Tokenizer};

    fn sample_json() -> String {
        // Vocabulary: all 256 byte tokens (ids 0..255 in byte-level order),
        // then "he" = 256 and "hel" = 257, merged from h+e and he+l.
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u8 {
            let key = crate::bytelevel::byte_char(byte).to_string();
            vocab.insert(key, serde_json::json!(byte));
        }
        vocab.insert("he".to_owned(), serde_json::json!(256));
        vocab.insert("hel".to_owned(), serde_json::json!(257));
        serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
            "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": ["h e", "he l"],
            }
        })
        .to_string()
    }

    #[test]
    fn imports_a_byte_level_model() {
        let model = import(&sample_json()).unwrap();
        assert_eq!(model.pretokenizer(), Pretokenizer::Gpt2);
        assert_eq!(model.encode("hel").unwrap(), vec![257]);
        assert_eq!(model.encode("hello").unwrap(), vec![257, 108, 111]);
        assert_eq!(model.decode_to_string(&[257]).unwrap(), "hel");
    }

    #[test]
    fn export_then_import_reproduces_encodings() {
        let original = import(&sample_json()).unwrap();
        let text = export(&original).unwrap();
        let restored: Bpe = import(&text).unwrap();
        for probe in ["hel", "hello world", "héllo 你好"] {
            assert_eq!(
                restored.encode(probe).unwrap(),
                original.encode(probe).unwrap()
            );
        }
    }

    #[test]
    fn refuses_configurations_that_change_encoding() {
        let mut value: serde_json::Value = serde_json::from_str(&sample_json()).unwrap();
        value["normalizer"] = serde_json::json!({ "type": "Lowercase" });
        let error = import(&value.to_string()).unwrap_err();
        assert!(error.to_string().contains("normalizer"), "{error}");

        let mut value: serde_json::Value = serde_json::from_str(&sample_json()).unwrap();
        value["model"]["byte_fallback"] = serde_json::json!(true);
        assert!(import(&value.to_string()).is_err());

        let mut value: serde_json::Value = serde_json::from_str(&sample_json()).unwrap();
        value["pre_tokenizer"] = serde_json::json!({ "type": "Whitespace" });
        assert!(import(&value.to_string()).is_err());
    }

    #[test]
    fn a_vocabulary_entry_no_merge_can_produce_is_refused() {
        let mut value: serde_json::Value = serde_json::from_str(&sample_json()).unwrap();
        value["model"]["vocab"]["zz"] = serde_json::json!(258);
        assert!(import(&value.to_string()).is_err());
    }

    #[test]
    fn unknown_pattern_is_not_compiled() {
        let mut value: serde_json::Value = serde_json::from_str(&sample_json()).unwrap();
        value["pre_tokenizer"] = serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                { "type": "Split", "pattern": { "Regex": "(a+)+$" }, "behavior": "Isolated", "invert": false },
                { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false }
            ]
        });
        let error = import(&value.to_string()).unwrap_err();
        assert!(error.to_string().contains("built-in"), "{error}");
    }

    #[test]
    fn malformed_json_is_an_error() {
        assert!(import("{ not json").is_err());
    }
}
