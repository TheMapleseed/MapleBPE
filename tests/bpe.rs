use std::path::PathBuf;

use bpe::{Bpe, Error, MAX_VOCAB_SIZE, StopReason, pretokenize};

fn scratch_dir(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bpe-tests");
    let dir = base.join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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
        "byte \u{7f} edge",
    ];
    let model = Bpe::train(
        "hello world hello héllo 你好 It's don't ab ab\n",
        800,
        &["<|e|>"],
    )
    .unwrap();
    for sample in samples {
        let ids = model.encode(sample);
        assert_eq!(model.decode_to_string(&ids).unwrap(), sample, "{sample:?}");
    }
}

#[test]
fn pretoken_pieces_cover_the_training_text() {
    let text = "low low lower newest widest";
    assert_eq!(pretokenize(text).concat(), text);
}

#[test]
fn hand_written_merges_prefer_the_earlier_pair() {
    let text = r#"
        bpe version=1 {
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
    assert_eq!(model.encode("aaa"), vec![257]);
    // The earlier pair `aa` outranks `aa`+`a`, so four a's become two `aa` tokens.
    assert_eq!(model.encode("aaaa"), vec![256, 256]);
}

#[test]
fn specials_are_atomic_and_the_longest_match_wins() {
    let text = r#"
        bpe version=1 {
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
    assert_eq!(model.encode("ab<|e|>ab"), vec![258, 256, 258]);
    assert_eq!(model.encode("<|e|>extra"), vec![257]);
    assert_eq!(
        model
            .decode_to_string(&model.encode("ab<|e|>extra"))
            .unwrap(),
        "ab<|e|>extra"
    );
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
    std::fs::create_dir_all(&dir).unwrap();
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
    assert_eq!(trained.model.encode("q"), vec![u32::from(b'q')]);
}
