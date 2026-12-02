//! End-to-end tests of the `bpe` binary.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bpe"))
}

fn temp_dir(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/cli-tests");
    let dir = base.join(format!(
        "{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().unwrap()
}

fn run_with_stdin(args: &[&str], stdin: &[u8]) -> Output {
    let mut child = bin()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(stdin).unwrap();
    child.wait_with_output().unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn assert_ok(output: &Output) {
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn train_encode_and_decode_round_trip() {
    let dir = temp_dir("roundtrip");
    let model = dir.join("model.kdl");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "ab ab ab cd").unwrap();

    let trained = run(&[
        "train",
        "--vocab-size",
        "300",
        "--special",
        "<e>",
        "--output",
        path_str(&model),
        path_str(&corpus),
    ]);
    assert_ok(&trained);
    assert!(trained.stdout.is_empty());

    let encoded = run(&["encode", "--model", path_str(&model), "--text", "ab <e> cd"]);
    assert_ok(&encoded);
    let ids = stdout(&encoded);

    let decoded = run(&["decode", "--model", path_str(&model), "--ids", ids.trim()]);
    assert_ok(&decoded);
    assert_eq!(decoded.stdout, b"ab <e> cd");

    let listed = run(&["vocab", "--model", path_str(&model)]);
    assert_ok(&listed);
    let listing = stdout(&listed);
    assert!(listing.contains("specials 1"), "{listing}");
    assert!(listing.contains("<e>"), "{listing}");
    assert!(listing.contains("hidden reject"), "{listing}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encode_reads_stdin_and_bad_usage_is_exit_code_two() {
    let dir = temp_dir("stdin");
    let model = dir.join("model.kdl");
    let trained = run_with_stdin(
        &["train", "--vocab-size", "270", "--output", path_str(&model)],
        b"hi hi",
    );
    assert_ok(&trained);

    let encoded = run_with_stdin(&["encode", "--model", path_str(&model)], b"hi");
    assert_ok(&encoded);
    let decoded = run_with_stdin(&["decode", "--model", path_str(&model)], &encoded.stdout);
    assert_ok(&decoded);
    assert_eq!(decoded.stdout, b"hi");

    let missing = run(&["train", "--output", "x.kdl"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("vocab-size"));

    let help = run(&["--help"]);
    assert_ok(&help);
    assert!(stdout(&help).contains("byte-level"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hidden_characters_are_refused_by_default() {
    let dir = temp_dir("hidden");
    let model = dir.join("model.kdl");
    assert_ok(&run_with_stdin(
        &["train", "--vocab-size", "280", "--output", path_str(&model)],
        b"plain text plain text",
    ));
    let encoded = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--text",
        "zero\u{200B}width",
    ]);
    assert_eq!(encoded.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&encoded.stderr).contains("U+200B"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn char_model_round_trips_and_marks_unknown_characters() {
    let dir = temp_dir("char");
    let model = dir.join("char.kdl");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "hello world").unwrap();
    assert_ok(&run(&[
        "char-train",
        "--vocab-size",
        "30",
        "--output",
        path_str(&model),
        path_str(&corpus),
    ]));

    let encoded = run(&["encode", "--model", path_str(&model), "--text", "hel"]);
    assert_ok(&encoded);
    let decoded = run(&[
        "decode",
        "--model",
        path_str(&model),
        "--ids",
        stdout(&encoded).trim(),
    ]);
    assert_ok(&decoded);
    assert_eq!(decoded.stdout, b"hel");

    let unseen = run(&["encode", "--model", path_str(&model), "--text", "é"]);
    assert_ok(&unseen);
    let unk_decoded = run(&[
        "decode",
        "--model",
        path_str(&model),
        "--ids",
        stdout(&unseen).trim(),
    ]);
    assert_eq!(unk_decoded.stdout, b"<unk>");

    let listed = run(&["vocab", "--model", path_str(&model)]);
    assert!(stdout(&listed).contains("kind char"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn batch_encoding_prints_one_line_per_input_line() {
    let dir = temp_dir("batch");
    let model = dir.join("model.kdl");
    let lines = dir.join("lines.txt");
    assert_ok(&run_with_stdin(
        &["train", "--vocab-size", "280", "--output", path_str(&model)],
        b"the cat sat on the mat",
    ));
    std::fs::write(&lines, "the cat\nsat on\nthe mat\n").unwrap();

    let batch = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--batch",
        path_str(&lines),
    ]);
    assert_ok(&batch);
    let batched: Vec<String> = stdout(&batch).lines().map(str::to_owned).collect();
    assert_eq!(batched.len(), 3);

    for (index, line) in ["the cat", "sat on", "the mat"].iter().enumerate() {
        let single = run(&["encode", "--model", path_str(&model), "--text", line]);
        assert_ok(&single);
        assert_eq!(batched[index], stdout(&single).trim_end());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hugging_face_export_then_import_keeps_encodings() {
    let dir = temp_dir("hf");
    let model = dir.join("model.kdl");
    let exported = dir.join("tokenizer.json");
    let imported = dir.join("imported.kdl");
    assert_ok(&run_with_stdin(
        &[
            "train",
            "--vocab-size",
            "300",
            "--special",
            "<|end|>",
            "--output",
            path_str(&model),
        ],
        "the cat sat on the mat, the dog sat too. "
            .repeat(40)
            .as_bytes(),
    ));
    assert_ok(&run(&[
        "export",
        "--format",
        "hf",
        "--model",
        path_str(&model),
        "--output",
        path_str(&exported),
    ]));
    assert_ok(&run(&[
        "import",
        "--format",
        "hf",
        "--input",
        path_str(&exported),
        "--output",
        path_str(&imported),
    ]));
    for probe in ["the cat", "dog sat too.", "héllo 你好"] {
        let original = run(&["encode", "--model", path_str(&model), "--text", probe]);
        let restored = run(&["encode", "--model", path_str(&imported), "--text", probe]);
        assert_ok(&original);
        assert_ok(&restored);
        assert_eq!(stdout(&original), stdout(&restored), "{probe:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tiktoken_export_then_import_keeps_encodings() {
    let dir = temp_dir("tiktoken");
    let model = dir.join("model.kdl");
    let exported = dir.join("vocab.tiktoken");
    let imported = dir.join("imported.kdl");
    assert_ok(&run_with_stdin(
        &[
            "train",
            "--subword-only",
            "--vocab-size",
            "320",
            "--output",
            path_str(&model),
        ],
        "in the middle of the night, and the day. "
            .repeat(60)
            .as_bytes(),
    ));
    assert_ok(&run(&[
        "export",
        "--format",
        "tiktoken",
        "--model",
        path_str(&model),
        "--output",
        path_str(&exported),
    ]));
    // tiktoken files do not record the pretokenizer, so import must be told.
    let missing = run(&[
        "import",
        "--format",
        "tiktoken",
        "--input",
        path_str(&exported),
        "--output",
        path_str(&imported),
    ]);
    assert_eq!(missing.status.code(), Some(2));
    assert_ok(&run(&[
        "import",
        "--format",
        "tiktoken",
        "--pretokenizer",
        "subword",
        "--input",
        path_str(&exported),
        "--output",
        path_str(&imported),
    ]));
    for probe in ["in the middle", "the night, and", "a b c"] {
        let original = run(&["encode", "--model", path_str(&model), "--text", probe]);
        let restored = run(&["encode", "--model", path_str(&imported), "--text", probe]);
        assert_ok(&original);
        assert_ok(&restored);
        assert_eq!(stdout(&original), stdout(&restored), "{probe:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unknown_format_and_missing_files_fail_cleanly() {
    let dir = temp_dir("errors");
    let bad = run(&[
        "import",
        "--format",
        "sentencepiece",
        "--input",
        "x",
        "--output",
        "y",
    ]);
    assert_eq!(bad.status.code(), Some(2));

    let missing = run(&["vocab", "--model", path_str(&dir.join("absent.kdl"))]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("absent.kdl"));
    let _ = std::fs::remove_dir_all(&dir);
}
