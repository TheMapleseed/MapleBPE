//! The Hugging Face `tokenizer.json` text that the benchmark gives to the
//! `tokenizers` crate, built in memory from a MapleBPE model.
//!
//! This lives here, and not in a library crate, because only the benchmark
//! needs it: Hugging Face's loader takes its configuration as JSON. The shipped
//! libraries, the CLI, and both bindings read and write KDL and tiktoken files
//! only. The benchmark checks every implementation's ids against the others
//! before timing, so an export that disagreed with the model would be caught.

use std::collections::HashMap;

use maplebpe_bpe::{Bpe, Pretokenizer, Tokenizer};
use serde_json::{Map, Value, json};

/// The character class of `Security::fold_spaces`, as a regex. The code points
/// are escaped so the file shows them instead of blank space.
const FOLD_PATTERN: &str = r"[\x{00A0}\x{1680}\x{2000}-\x{200A}\x{202F}\x{205F}\x{3000}]";

/// The GPT-2 byte-level alphabet: printable bytes map to themselves and the
/// rest map to code points from U+0100 upward, in byte order.
fn byte_level_table() -> [char; 256] {
    let mut printable: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes = printable.clone();
    let mut next = 0u32;
    for byte in 0..256u32 {
        if !printable.contains(&byte) {
            printable.push(byte);
            codes.push(256 + next);
            next += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (byte, code) in printable.iter().zip(codes.iter()) {
        if let Some(slot) = usize::try_from(*byte).ok().and_then(|i| table.get_mut(i)) {
            *slot = char::from_u32(*code).unwrap_or('\u{fffd}');
        }
    }
    table
}

/// Write `bytes` in the byte-level alphabet.
fn byte_level(table: &[char; 256], bytes: &[u8]) -> String {
    bytes.iter().map(|&b| table[usize::from(b)]).collect()
}

/// Write `model` as a `tokenizer.json` byte-level BPE model.
///
/// Refused when the ids are not contiguous from zero, or when a merge uses a
/// special token, since Hugging Face merges only vocabulary text.
pub fn export(model: &Bpe) -> Result<String, String> {
    let count = model.vocab_size();
    let largest = model.tokens().map(|(id, _)| id as usize).max().unwrap_or(0);
    if count == 0 || largest + 1 != count {
        return Err("Hugging Face vocabularies need contiguous ids starting at zero".to_owned());
    }

    let table = byte_level_table();
    let specials: HashMap<u32, &str> = model
        .special_tokens()
        .iter()
        .map(|special| (special.id, special.content.as_str()))
        .collect();

    let mut vocab = Map::new();
    for (id, bytes) in model.tokens() {
        let key = match specials.get(&id) {
            Some(content) => (*content).to_owned(),
            None => byte_level(&table, bytes),
        };
        if vocab.insert(key.clone(), json!(id)).is_some() {
            return Err(format!("two tokens share the text {key:?}"));
        }
    }

    let mut merges = Vec::with_capacity(model.merges().len());
    for merge in model.merges() {
        if specials.contains_key(&merge.left) || specials.contains_key(&merge.right) {
            return Err("a merge uses a special token, which Hugging Face cannot express".to_owned());
        }
        let left = model
            .token_bytes(merge.left)
            .ok_or("merge references an undefined token")?;
        let right = model
            .token_bytes(merge.right)
            .ok_or("merge references an undefined token")?;
        merges.push(json!([byte_level(&table, left), byte_level(&table, right)]));
    }

    let added: Vec<Value> = model
        .special_tokens()
        .iter()
        .map(|special| {
            json!({
                "id": special.id,
                "content": special.content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();

    let root = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": if model.security().fold_spaces { fold_normalizer() } else { Value::Null },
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
    serde_json::to_string_pretty(&root).map_err(|err| format!("cannot serialize tokenizer.json: {err}"))
}

/// The normalizer that does exactly what `Security::fold_spaces` does.
fn fold_normalizer() -> Value {
    json!({
        "type": "Replace",
        "pattern": { "Regex": FOLD_PATTERN },
        "content": " ",
    })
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
