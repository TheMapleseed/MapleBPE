use std::path::PathBuf;

use bpe::{
    Bpe, Config, Error, MAX_SUPERWORD_WORDS, MAX_VOCAB_SIZE, Pretokenizer, StopReason, Transition,
    pretokenize,
};

fn scratch_dir(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bpe-tests");
    let dir = base.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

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
    };
    Bpe::train_with(text, &config).unwrap().model
}

/// Tokens learned after the transition point must span at most four words.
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
        "byte \u{7f} edge",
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
fn pretoken_pieces_cover_the_training_text() {
    let text = "low low lower newest widest";
    assert_eq!(pretokenize(text).unwrap().concat(), text);
    let superwords = Pretokenizer::Superword.split(text).unwrap();
    assert_eq!(superwords.concat(), text);
}

#[test]
fn hand_written_merges_prefer_the_earlier_pair() {
    let text = r#"
        bpe version=2 {
            pretokenizer "subword"
            specials { }
            merges {
                merge left=97 right=97 id=256
                merge left=256 right=97 id=257
            }
        }
    "#;
    let model = Bpe::from_kdl(text).unwrap();
    assert_eq!(model.token(256), Some(&b"aa"[..]));
    assert_eq!(model.token(257), Some(&b"aaa"[..]));
    assert_eq!(model.encode("aaa").unwrap(), vec![257]);
    // The earlier pair `aa` outranks `aa`+`a`, so four a's become two `aa` tokens.
    assert_eq!(model.encode("aaaa").unwrap(), vec![256, 256]);
}

#[test]
fn specials_are_atomic_and_the_longest_match_wins() {
    let text = r#"
        bpe version=2 {
            pretokenizer "subword"
            specials {
                special "<|e|>" id=256
                special "<|e|>extra" id=257
            }
            merges {
                merge left=97 right=98 id=258
            }
        }
    "#;
    let model = Bpe::from_kdl(text).unwrap();
    assert_eq!(model.encode("ab<|e|>ab").unwrap(), vec![258, 256, 258]);
    assert_eq!(model.encode("<|e|>extra").unwrap(), vec![257]);
    let ids = model.encode("ab<|e|>extra").unwrap();
    assert_eq!(model.decode_to_string(&ids).unwrap(), "ab<|e|>extra");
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
fn save_and_load_round_trip() {
    let dir = scratch_dir("save-load");
    let path = dir.join("model.kdl");
    let model = Bpe::train("red red red blue", 300, &["<e>"]).unwrap();
    model.save(&path).unwrap();
    let loaded = Bpe::load(&path).unwrap();
    assert_eq!(loaded, model);
    let _ = std::fs::remove_dir_all(&dir);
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
        let token = model.token(id).unwrap();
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
        let token = model.token(id).unwrap();
        let body = token.strip_prefix(b" ").unwrap_or(token);
        if body.iter().any(|byte| !byte.is_ascii_whitespace()) {
            assert!(!body.contains(&b' '), "token {id} spans words");
        }
    }
}

#[test]
fn superword_model_round_trips_through_disk() {
    let dir = scratch_dir("superword-save");
    let path = dir.join("model.kdl");
    let text = "in the middle of the night ".repeat(100);
    let model = train_with(&text, 500, Transition::At(400));
    model.save(&path).unwrap();
    let loaded = Bpe::load(&path).unwrap();
    assert_eq!(loaded.pretokenizer(), Pretokenizer::Superword);
    assert_eq!(loaded, model);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn transition_must_fit_the_vocabulary() {
    let config = Config {
        vocab_size: 300,
        special_tokens: &[],
        transition: Transition::At(10),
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
