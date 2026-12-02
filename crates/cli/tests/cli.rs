//! End-to-end tests of the `bpe` binary.

use std::io::Write;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bpe"))
}

/// A scratch directory under Cargo's integration-test temp directory,
/// removed when dropped, including when a test fails.
struct TempDir(PathBuf);

impl Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(name: &str) -> TempDir {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "cli-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn train_small(dir: &Path, extra: &[&str]) -> PathBuf {
    let model = dir.join("model.kdl");
    let mut args = vec!["train", "--vocab-size", "280", "--output", path_str(&model)];
    args.extend_from_slice(extra);
    assert_ok(&run_with_stdin(
        &args,
        b"the cat sat on the mat, the cat sat",
    ));
    model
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
}

#[test]
fn space_folding_is_recorded_and_applied_when_encoding() {
    let dir = temp_dir("fold");
    let model = dir.join("model.kdl");
    let corpus = "a\u{A0}plain\u{3000}text and plain text ".repeat(20);
    assert_ok(&run_with_stdin(
        &[
            "train",
            "--fold-spaces",
            "--vocab-size",
            "300",
            "--output",
            path_str(&model),
        ],
        corpus.as_bytes(),
    ));
    let kdl = std::fs::read_to_string(&model).unwrap();
    assert!(kdl.contains("fold-spaces=1"), "{kdl}");

    let encode = |text: &str| {
        let output = run(&["encode", "--model", path_str(&model), "--text", text]);
        assert_ok(&output);
        stdout(&output)
    };
    assert_eq!(encode("plain\u{2009}text"), encode("plain text"));

    let tiktoken = run(&[
        "export",
        "--format",
        "tiktoken",
        "--model",
        path_str(&model),
        "--output",
        path_str(&dir.join("vocab.tiktoken")),
    ]);
    assert_eq!(tiktoken.status.code(), Some(1));
    assert!(
        stderr(&tiktoken).contains("space lookalikes"),
        "{}",
        stderr(&tiktoken)
    );

    let char_model = dir.join("char.kdl");
    assert_ok(&run_with_stdin(
        &[
            "char-train",
            "--fold-spaces",
            "--vocab-size",
            "30",
            "--output",
            path_str(&char_model),
        ],
        corpus.as_bytes(),
    ));
    assert!(
        std::fs::read_to_string(&char_model)
            .unwrap()
            .contains("fold-spaces=1")
    );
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
}

#[test]
fn a_bad_model_with_stdin_left_open_exits_promptly() {
    let dir = temp_dir("stdin-open");
    let absent = dir.join("absent.kdl");
    let started = Instant::now();
    let mut child = bin()
        .args(["encode", "--model", path_str(&absent)])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let held_open = child.stdin.take();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            panic!("bpe kept waiting on an open stdin after the model failed to load");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(held_open);
    assert_eq!(status.code(), Some(1));
}

#[test]
fn input_size_limits_apply_to_stdin_files_and_corpora() {
    let dir = temp_dir("limits");
    let model = train_small(&dir, &[]);
    let big = dir.join("big.txt");
    std::fs::write(&big, "x".repeat(4096)).unwrap();

    let piped = run_with_stdin(
        &[
            "encode",
            "--model",
            path_str(&model),
            "--max-input-bytes",
            "1K",
        ],
        &[b'a'; 4096],
    );
    assert_eq!(piped.status.code(), Some(1), "{}", stderr(&piped));
    let file = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--file",
        path_str(&big),
        "--max-input-bytes",
        "1K",
    ]);
    assert_eq!(file.status.code(), Some(1), "{}", stderr(&file));
    let corpus = run(&[
        "train",
        "--vocab-size",
        "260",
        "--output",
        path_str(&dir.join("m2.kdl")),
        "--max-input-bytes",
        "6K",
        path_str(&big),
        path_str(&big),
    ]);
    assert_eq!(corpus.status.code(), Some(1), "{}", stderr(&corpus));
    assert!(!dir.join("m2.kdl").exists());
    assert_ok(&run(&[
        "encode",
        "--model",
        path_str(&model),
        "--file",
        path_str(&big),
        "--max-input-bytes",
        "4K",
    ]));
}

#[test]
fn outputs_that_would_destroy_an_input_or_are_directories_are_refused() {
    let dir = temp_dir("outputs");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "ab ab ab cd").unwrap();
    let same = run(&[
        "train",
        "--vocab-size",
        "260",
        "--output",
        path_str(&corpus),
        path_str(&corpus),
    ]);
    assert_eq!(same.status.code(), Some(1));
    assert!(stderr(&same).contains("destroy"), "{}", stderr(&same));
    assert_eq!(std::fs::read_to_string(&corpus).unwrap(), "ab ab ab cd");

    let into_dir = run(&[
        "train",
        "--vocab-size",
        "260",
        "--output",
        path_str(&dir),
        path_str(&corpus),
    ]);
    assert_eq!(into_dir.status.code(), Some(1));
    let trailing = format!("{}/new/", dir.display());
    let slash = run(&[
        "train",
        "--vocab-size",
        "260",
        "--output",
        &trailing,
        path_str(&corpus),
    ]);
    assert_eq!(slash.status.code(), Some(1));
    assert!(!dir.join("new").exists());

    let model = train_small(&dir, &[]);
    let export = run(&[
        "export",
        "--format",
        "hf",
        "--model",
        path_str(&model),
        "--output",
        path_str(&model),
    ]);
    assert_eq!(export.status.code(), Some(1));
    assert!(std::fs::read_to_string(&model).unwrap().contains("bpe"));
}

#[test]
fn batch_failures_leave_stdout_empty() {
    let dir = temp_dir("batch-fail");
    let model = train_small(&dir, &[]);
    let lines = dir.join("lines.txt");
    std::fs::write(&lines, "the cat\nzero\u{200B}width\nthe mat\n").unwrap();
    let batch = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--batch",
        path_str(&lines),
    ]);
    assert_eq!(batch.status.code(), Some(1));
    assert!(batch.stdout.is_empty(), "{:?}", stdout(&batch));
    assert!(stderr(&batch).contains("line 2"), "{}", stderr(&batch));
}

#[test]
fn relaxed_model_security_needs_explicit_trust() {
    let dir = temp_dir("trust");
    let model = train_small(&dir, &["--hidden", "strip"]);
    let refused = run(&["encode", "--model", path_str(&model), "--text", "the cat"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(
        stderr(&refused).contains("--trust-model-security"),
        "{}",
        stderr(&refused)
    );
    let trusted = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--trust-model-security",
        "--text",
        "the\u{200B} cat",
    ]);
    assert_ok(&trusted);
    let plain = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--trust-model-security",
        "--text",
        "the cat",
    ]);
    assert_eq!(stdout(&trusted), stdout(&plain));
}

#[test]
fn data_errors_exit_one_and_usage_errors_exit_two() {
    let dir = temp_dir("exit-codes");
    let model = train_small(&dir, &[]);
    let bad_stdin = run_with_stdin(&["decode", "--model", path_str(&model)], b"12 abc");
    assert_eq!(bad_stdin.status.code(), Some(1), "{}", stderr(&bad_stdin));
    let bad_arg = run(&["decode", "--model", path_str(&model), "--ids", "12 abc"]);
    assert_eq!(bad_arg.status.code(), Some(2));
    let unknown_id = run(&["decode", "--model", path_str(&model), "--ids", "1 999999"]);
    assert_eq!(unknown_id.status.code(), Some(1));
    assert!(unknown_id.stdout.is_empty());

    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "hello").unwrap();
    let char_model = dir.join("char.kdl");
    assert_ok(&run(&[
        "char-train",
        "--vocab-size",
        "20",
        "--output",
        path_str(&char_model),
        path_str(&corpus),
    ]));
    let export = run(&[
        "export",
        "--format",
        "hf",
        "--model",
        path_str(&char_model),
        "--output",
        path_str(&dir.join("out.json")),
    ]);
    assert_eq!(export.status.code(), Some(1));

    for args in [
        &["help", "--bogus"][..],
        &["vocab", "--model", "m.kdl", "--all=1"],
        &["vocab", "--model", "m.kdl", "--all", "--all"],
        &["encode", "--model", "m.kdl", "--file", ""],
        &["encode", "--model", "m.kdl", "--max-input-bytes", "0"],
    ] {
        assert_eq!(run(args).status.code(), Some(2), "{args:?}");
    }
}

#[test]
fn decode_to_a_pipe_keeps_exact_bytes() {
    let dir = temp_dir("decode-raw");
    let model = train_small(&dir, &[]);
    let decoded = run(&[
        "decode",
        "--model",
        path_str(&model),
        "--ids",
        "27 91 50 74 255",
    ]);
    assert_ok(&decoded);
    assert_eq!(decoded.stdout, b"\x1b[2J\xff");
    let raw = run(&[
        "decode",
        "--model",
        path_str(&model),
        "--raw",
        "--ids",
        "27",
    ]);
    assert_ok(&raw);
    assert_eq!(raw.stdout, b"\x1b");
}

#[test]
fn closed_stdout_is_not_an_error_or_a_panic() {
    let dir = temp_dir("pipe");
    let model = train_small(&dir, &[]);
    for args in [
        vec!["help"],
        vec!["vocab", "--all", "--model", path_str(&model)],
    ] {
        let mut child = bin()
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let output = child.wait_with_output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(0),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(!stderr(&output).contains("panicked"), "{}", stderr(&output));
    }
}

#[test]
fn char_models_encode_in_parallel_like_sequentially() {
    let dir = temp_dir("char-parallel");
    let corpus = dir.join("corpus.txt");
    let text = "héllo wörld 你好\n".repeat(30_000);
    std::fs::write(&corpus, &text).unwrap();
    let model = dir.join("char.kdl");
    assert_ok(&run(&[
        "char-train",
        "--vocab-size",
        "40",
        "--output",
        path_str(&model),
        path_str(&corpus),
    ]));
    let all = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--file",
        path_str(&corpus),
    ]);
    let one = run(&[
        "encode",
        "--model",
        path_str(&model),
        "--threads",
        "1",
        "--file",
        path_str(&corpus),
    ]);
    assert_ok(&all);
    assert_ok(&one);
    assert_eq!(all.stdout, one.stdout);
}

#[test]
fn vocab_lists_merges_only_with_all() {
    let dir = temp_dir("vocab-merges");
    let model = train_small(&dir, &[]);

    let brief = run(&["vocab", "--model", path_str(&model)]);
    assert_ok(&brief);
    assert!(!stdout(&brief).contains("# merges"), "{}", stdout(&brief));
    assert!(!stdout(&brief).contains("# tokens"));

    let full = run(&["vocab", "--model", path_str(&model), "--all"]);
    assert_ok(&full);
    assert!(stdout(&full).contains("# tokens"));
    assert!(stdout(&full).contains("# merges"));
}

#[test]
fn existing_outputs_need_force_to_be_replaced() {
    let dir = temp_dir("force");
    let model = train_small(&dir, &[]);
    let before = std::fs::read(&model).unwrap();

    let refused = run_with_stdin(
        &["train", "--vocab-size", "280", "--output", path_str(&model)],
        b"different text entirely",
    );
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("--force"), "{}", stderr(&refused));
    assert_eq!(std::fs::read(&model).unwrap(), before, "model was changed");

    let forced = run_with_stdin(
        &[
            "train",
            "--force",
            "--vocab-size",
            "280",
            "--output",
            path_str(&model),
        ],
        b"different text entirely",
    );
    assert_ok(&forced);
    assert_ne!(std::fs::read(&model).unwrap(), before);
}

#[test]
fn export_and_import_also_need_force() {
    let dir = temp_dir("force-export");
    let model = train_small(&dir, &[]);
    let out = dir.join("out.json");
    std::fs::write(&out, "existing").unwrap();

    let refused = run(&[
        "export",
        "--format",
        "hf",
        "--model",
        path_str(&model),
        "--output",
        path_str(&out),
    ]);
    assert!(!refused.status.success());
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "existing");

    assert_ok(&run(&[
        "export",
        "--force",
        "--format",
        "hf",
        "--model",
        path_str(&model),
        "--output",
        path_str(&out),
    ]));
    assert_ne!(std::fs::read_to_string(&out).unwrap(), "existing");
}
