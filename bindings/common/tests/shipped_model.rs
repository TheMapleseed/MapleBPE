//! Checks on the shipped model, `models/rust-superword.kdl`.
//!
//! It is the only model the repository ships, so these tests pin what callers
//! rely on: it loads under the default security without the trust flag, it has
//! the full vocabulary, it round-trips text, and it refuses hidden characters.
//! They live here, not in a published crate, because the model is not part of
//! any package.

use maplebpe_bindings_core::{ErrorKind, Model, ModelKind};
use std::path::PathBuf;
use std::sync::OnceLock;

/// The vocabulary size the shipped model is trained to.
const VOCAB_SIZE: usize = 1_048_576;

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/rust-superword.kdl")
}

/// Load the model once for the whole test binary; parsing it takes a moment.
fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let path = model_path();
        let head = std::fs::read(&path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
        assert!(
            !head.starts_with(b"version https://git-lfs"),
            "{} is a Git LFS pointer, not the model; run `git lfs pull` \
             (in CI, check out with `lfs: true`)",
            path.display()
        );
        // `false`: the model must load without the trust flag.
        Model::load(&path, false).expect("the shipped model loads under the default security")
    })
}

#[test]
fn loads_without_the_trust_flag_with_the_full_vocabulary() {
    let model = model();
    assert_eq!(model.kind(), ModelKind::Bpe);
    assert_eq!(model.vocab_size(), VOCAB_SIZE);
}

#[test]
fn round_trips_code_and_non_ascii_text() {
    let model = model();
    for text in [
        "fn main() { println!(\"hello\"); }\n",
        "pub(crate) const MAX: usize = 1_048_576; // limit\n",
        "héllo wörld, 你好, 😀\ttabs and\r\nnewlines\n",
        "",
    ] {
        let ids = model.encode(text).unwrap();
        assert_eq!(model.decode_string(&ids).unwrap(), text);
        assert!(
            ids.iter().all(|&id| (id as usize) < VOCAB_SIZE),
            "every id is inside the vocabulary"
        );
    }
}

#[test]
fn refuses_hidden_characters() {
    let model = model();
    for (what, text) in [
        ("zero-width space", "a\u{200B}b"),
        ("variation selector", "x\u{FE0F}y"),
        ("bidirectional override", "p\u{202E}q"),
        ("soft hyphen", "z\u{00AD}z"),
        ("byte order mark", "\u{FEFF}start"),
        ("control character", "bell\u{0007}"),
        ("Unicode tag character", "tag\u{E0041}"),
        ("private use", "pua\u{E000}"),
    ] {
        let err = model
            .encode(text)
            .expect_err(&format!("{what} must be refused"));
        assert_eq!(err.kind, ErrorKind::HiddenCharacter, "{what}");
        assert!(
            err.codepoint.is_some(),
            "{what}: the code point is reported"
        );
    }
}

/// The training text had hidden characters removed and the trainer ran with
/// `--hidden reject`, so no merged token can hold one. Single-byte tokens are
/// skipped: the byte vocabulary has every byte, controls included.
#[test]
fn no_merged_token_contains_a_hidden_character() {
    let model = model();
    let mut checked = 0usize;
    for id in 0..u32::try_from(VOCAB_SIZE).unwrap() {
        let Some(bytes) = model.token_bytes(id) else {
            continue;
        };
        if bytes.len() < 2 {
            continue;
        }
        let text = String::from_utf8_lossy(bytes);
        let hidden = text
            .chars()
            .find(|&ch| maplebpe_core::hidden::is_hidden(ch));
        assert!(hidden.is_none(), "token {id} holds {hidden:?}");
        checked += 1;
    }
    assert!(
        checked > VOCAB_SIZE / 2,
        "only {checked} tokens were checked"
    );
}

#[test]
fn refuses_a_hidden_character_anywhere_in_a_batch() {
    let model = model();
    let err = model
        .encode_batch(&["fine", "also fine", "bad\u{200B}", "fine"], 0)
        .expect_err("a batch with one hidden character must be refused");
    assert_eq!(err.kind, ErrorKind::HiddenCharacter);
    assert_eq!(err.index, Some(2), "the failing item is identified");
}

#[test]
fn decoding_an_id_outside_the_vocabulary_is_an_error() {
    let model = model();
    let err = model
        .decode(&[u32::try_from(VOCAB_SIZE).unwrap()])
        .unwrap_err();
    assert_eq!(err.kind, ErrorKind::UnknownToken);
}
