//! Integration tests for training, encoding, and the model's invariants.

use maplebpe_bpe::{
    Bpe, Config, MAX_SUPERWORD_WORDS, Merge, Parts, Pretokenizer, StopReason, Tokenizer,
    Transition, pretokenize,
};
use maplebpe_core::limits::MAX_VOCAB_SIZE;
use maplebpe_core::{Error, HiddenPolicy, Security, SpecialToken};

/// Deterministic pseudo-English with enough distinct words that the subword
/// stage fills its vocabulary before the transition. Common function words
/// recur, so superwords form across spaces.
fn varied_corpus() -> String {
    const SYLLABLES: [&str; 12] = [
        "ka", "lo", "mi", "ren", "tu", "sha", "pe", "dor", "vi", "zan", "qu", "el",
    ];
    const FUNCTION_WORDS: [&str; 5] = ["the", "of", "in", "and", "a"];
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut text = String::new();
    for _ in 0..3000 {
        for word in 0..8 {
            if word > 0 {
                text.push(' ');
            }
            if next() % 3 == 0 {
                text.push_str(FUNCTION_WORDS[(next() % 5) as usize]);
            } else {
                for _ in 0..=(next() % 2) {
                    text.push_str(SYLLABLES[(next() % 12) as usize]);
                }
            }
        }
        text.push_str(". ");
    }
    text
}

fn train_with(text: &str, vocab_size: usize, transition: Transition) -> Bpe {
    let config = Config {
        vocab_size,
        special_tokens: &[],
        transition,
        hidden: HiddenPolicy::Reject,
        fold_spaces: false,
        threads: 2,
    };
    Bpe::train_with(text, &config).unwrap().model
}

/// Byte tokens 0..=255 as the base vocabulary.
fn byte_tokens() -> Vec<Option<Vec<u8>>> {
    (0..=255u8).map(|b| Some(vec![b])).collect()
}

fn identity_ids() -> [u32; 256] {
    let mut ids = [0u32; 256];
    for (b, slot) in ids.iter_mut().enumerate() {
        *slot = b as u32;
    }
    ids
}

fn merge(left: u32, right: u32, id: u32) -> Merge {
    Merge { left, right, id }
}

#[test]
fn round_trip_covers_unicode_whitespace_and_specials() {
    let samples = [
        "",
        "a",
        "hello",
        "hello world",
        "hello  world",
        "It's 2024.\nDon't stop.",
        "héllo héllo",
        "你好 你好",
        "line\r\nline\tend ",
        "👋 wave",
        "ab<|e|>ab <|e|>",
        "byte edge",
        "e\u{301}clair",
    ];
    let model = Bpe::train(
        "hello world hello héllo 你好 It's don't ab ab\n",
        800,
        &["<|e|>"],
    )
    .unwrap();
    for sample in samples {
        let ids = model.encode(sample).unwrap();
        assert_eq!(model.decode_to_string(&ids).unwrap(), sample, "{sample:?}");
    }
}

#[test]
fn control_characters_are_rejected_by_default() {
    let model = Bpe::train("ab ab", 300, &[]).unwrap();
    assert!(matches!(
        model.encode("byte \u{7f} edge"),
        Err(Error::HiddenCharacter {
            codepoint: 0x7f,
            ..
        })
    ));
}

#[test]
fn pretoken_pieces_cover_the_training_text() {
    let text = "low low lower newest widest";
    assert_eq!(pretokenize(text).unwrap().concat(), text);
    let superwords = Pretokenizer::Superword.split(text).unwrap();
    assert_eq!(superwords.concat(), text);
}

#[test]
fn hand_written_merges_prefer_the_earlier_pair() {
    let mut tokens = byte_tokens();
    tokens.push(Some(b"aa".to_vec())); // 256
    tokens.push(Some(b"aaa".to_vec())); // 257
    let model = Bpe::from_parts(Parts {
        tokens,
        byte_ids: identity_ids(),
        specials: vec![],
        merges: vec![merge(97, 97, 256), merge(256, 97, 257)],
        pretokenizer: Pretokenizer::Subword,
        security: Security::default(),
    })
    .unwrap();
    assert_eq!(model.token_bytes(256), Some(&b"aa"[..]));
    assert_eq!(model.token_bytes(257), Some(&b"aaa"[..]));
    assert_eq!(model.encode("aaa").unwrap(), vec![257]);
    // The earlier pair `aa` outranks `aa`+`a`, so four a's become two `aa` tokens.
    assert_eq!(model.encode("aaaa").unwrap(), vec![256, 256]);
}

#[test]
fn specials_are_atomic_and_the_longest_match_wins() {
    let mut tokens = byte_tokens();
    tokens.push(Some(b"ab".to_vec())); // 256 (merge)
    tokens.push(Some(b"<|e|>".to_vec())); // 257
    tokens.push(Some(b"<|e|>extra".to_vec())); // 258
    let model = Bpe::from_parts(Parts {
        tokens,
        byte_ids: identity_ids(),
        specials: vec![
            SpecialToken {
                id: 257,
                content: "<|e|>".to_owned(),
            },
            SpecialToken {
                id: 258,
                content: "<|e|>extra".to_owned(),
            },
        ],
        merges: vec![merge(97, 98, 256)],
        pretokenizer: Pretokenizer::Subword,
        security: Security {
            hidden: HiddenPolicy::Reject,
            parse_specials: true,
            fold_spaces: false,
        },
    })
    .unwrap();
    assert_eq!(model.encode("ab<|e|>ab").unwrap(), vec![256, 257, 256]);
    assert_eq!(model.encode("<|e|>extra").unwrap(), vec![258]);
    let ids = model.encode("ab<|e|>extra").unwrap();
    assert_eq!(model.decode_to_string(&ids).unwrap(), "ab<|e|>extra");
}

#[test]
fn specials_are_literal_text_unless_parsing_is_enabled() {
    let model = Bpe::train("a <|e|> b", 300, &["<|e|>"]).unwrap();
    assert!(!model.encode("<|e|>").unwrap().contains(&256));
    assert_eq!(model.encode_with_specials("<|e|>").unwrap(), vec![256]);
}

#[test]
fn from_parts_rejects_inconsistent_models() {
    // A merge whose id is not the concatenation of its parents.
    let mut tokens = byte_tokens();
    tokens.push(Some(b"xy".to_vec()));
    let bad = Parts {
        tokens,
        byte_ids: identity_ids(),
        specials: vec![],
        merges: vec![merge(97, 98, 256)],
        pretokenizer: Pretokenizer::Subword,
        security: Security::default(),
    };
    assert!(matches!(Bpe::from_parts(bad), Err(Error::Model(_))));

    // A defined token that no merge or special reaches.
    let mut tokens = byte_tokens();
    tokens.push(Some(b"zz".to_vec()));
    let orphan = Parts {
        tokens,
        byte_ids: identity_ids(),
        specials: vec![],
        merges: vec![],
        pretokenizer: Pretokenizer::Subword,
        security: Security::default(),
    };
    assert!(matches!(Bpe::from_parts(orphan), Err(Error::Model(_))));
}

#[test]
fn hidden_characters_follow_the_policy_on_encode() {
    let model = Bpe::train("ab ab ab", 300, &[]).unwrap();
    assert!(matches!(
        model.encode("a\u{200B}b"),
        Err(Error::HiddenCharacter { .. })
    ));

    let mut tokens = byte_tokens();
    tokens.push(Some(b"ab".to_vec()));
    let strip = Bpe::from_parts(Parts {
        tokens,
        byte_ids: identity_ids(),
        specials: vec![],
        merges: vec![merge(97, 98, 256)],
        pretokenizer: Pretokenizer::Subword,
        security: Security {
            hidden: HiddenPolicy::Strip,
            parse_specials: false,
            fold_spaces: false,
        },
    })
    .unwrap();
    assert_eq!(strip.encode("a\u{200B}b").unwrap(), vec![256]);
}

#[test]
fn decode_reports_unknown_ids_and_invalid_utf8() {
    let model = Bpe::train("", 256, &[]).unwrap();
    assert!(matches!(
        model.decode(&[256]),
        Err(Error::UnknownToken(256))
    ));
    assert!(matches!(
        model.decode_to_string(&[0xff]),
        Err(Error::InvalidUtf8 { .. })
    ));
    assert_eq!(model.decode(&[0xff]).unwrap(), vec![0xff]);
}

#[test]
fn vocabulary_request_above_the_cap_is_rejected() {
    let error = Bpe::train("a", MAX_VOCAB_SIZE + 1, &[]).unwrap_err();
    assert!(matches!(error, Error::VocabTooLarge { .. }));
}

#[test]
fn duplicate_and_empty_specials_are_rejected() {
    assert!(matches!(
        Bpe::train("a", 258, &[""]).unwrap_err(),
        Error::EmptySpecialToken
    ));
    assert!(matches!(
        Bpe::train("a", 258, &["<e>", "<e>"]).unwrap_err(),
        Error::DuplicateSpecialToken(_)
    ));
}

#[test]
fn tiny_corpus_stops_when_pairs_run_out() {
    let trained = Bpe::train_detailed("q", 1000, &[]).unwrap();
    assert_eq!(trained.stop, StopReason::NoPairsRemaining);
    assert_eq!(trained.model.encode("q").unwrap(), vec![u32::from(b'q')]);
}

#[test]
fn modern_default_is_superword_and_plain_bpe_is_subword() {
    let text = "in the middle of the night ".repeat(100);
    let modern = Bpe::train(&text, 600, &[]).unwrap();
    assert_eq!(modern.pretokenizer(), Pretokenizer::Superword);

    let plain = train_with(&text, 600, Transition::Never);
    assert_eq!(plain.pretokenizer(), Pretokenizer::Subword);
}

#[test]
fn superword_tokens_span_at_most_the_word_cap() {
    let text = varied_corpus();
    let model = train_with(&text, 600, Transition::At(400));
    assert_eq!(model.pretokenizer(), Pretokenizer::Superword);

    let mut multiword = 0;
    for id in 400..model.vocab_size() as u32 {
        let token = model.token_bytes(id).unwrap();
        let spaces = token
            .iter()
            .filter(|byte| byte.is_ascii_whitespace())
            .count();
        assert!(
            spaces < MAX_SUPERWORD_WORDS,
            "token {id} spans more than {MAX_SUPERWORD_WORDS} words"
        );
        if spaces > 0 {
            multiword += 1;
        }
    }
    assert!(multiword > 0, "expected at least one multi-word superword");
}

#[test]
fn superwords_shorten_the_encoding() {
    let text = varied_corpus();
    let plain = train_with(&text, 600, Transition::Never);
    let modern = train_with(&text, 600, Transition::At(400));
    let probe = "in the middle of the night, in the middle of the day";
    let plain_len = plain.encode(probe).unwrap().len();
    let modern_len = modern.encode(probe).unwrap().len();
    assert!(
        modern_len < plain_len,
        "superword encoding ({modern_len}) should beat subword ({plain_len})"
    );
}

#[test]
fn subword_only_never_learns_a_multiword_token() {
    let text = varied_corpus();
    let model = train_with(&text, 600, Transition::Never);
    for id in 256..model.vocab_size() as u32 {
        let token = model.token_bytes(id).unwrap();
        let body = token.strip_prefix(b" ").unwrap_or(token);
        if body.iter().any(|byte| !byte.is_ascii_whitespace()) {
            assert!(!body.contains(&b' '), "token {id} spans words");
        }
    }
}

#[test]
fn transition_must_fit_the_vocabulary() {
    let config = Config {
        vocab_size: 300,
        special_tokens: &[],
        transition: Transition::At(10),
        hidden: HiddenPolicy::Reject,
        fold_spaces: false,
        threads: 1,
    };
    assert!(matches!(
        Bpe::train_with("a", &config),
        Err(Error::SuperwordTransition { .. })
    ));
}

#[test]
fn digits_are_encoded_one_per_piece() {
    let model = Bpe::train("1234 1234 1234", 300, &[]).unwrap();
    assert_eq!(model.encode("1234").unwrap(), vec![49, 50, 51, 52]);
}

#[test]
fn thread_count_changes_speed_not_the_model() {
    // Three copies make the corpus large enough to split into several shards.
    let text = varied_corpus().repeat(3);
    let train = |threads: usize| {
        let config = Config {
            vocab_size: 700,
            special_tokens: &["<|e|>"],
            transition: Transition::Modern,
            hidden: HiddenPolicy::Reject,
            fold_spaces: false,
            threads,
        };
        Bpe::train_with(&text, &config).unwrap().model
    };
    let single = train(1);
    assert_eq!(train(4), single);
    assert_eq!(train(0), single);

    let probes: Vec<String> = (0..64)
        .map(|i| format!("in the middle of the night {i}, and a lo{i}"))
        .collect();
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let sequential: Vec<Vec<u32>> = refs.iter().map(|t| single.encode(t).unwrap()).collect();
    let batched: Vec<Vec<u32>> = single
        .encode_batch(&refs, 4)
        .into_iter()
        .map(|result| result.unwrap())
        .collect();
    assert_eq!(batched, sequential);
}

#[test]
fn derive_tokens_resolves_merges_given_out_of_order() {
    let base: Vec<Option<Vec<u8>>> = byte_tokens();
    let merges = [merge(256, 99, 257), merge(97, 98, 256)];
    let tokens = Bpe::derive_tokens(base, &merges).unwrap();
    assert_eq!(tokens[257].as_deref(), Some(&b"abc"[..]));
}
