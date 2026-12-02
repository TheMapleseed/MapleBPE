use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_bpe"))
}

fn temp_dir() -> std::path::PathBuf {
    let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bpe-tests");
    let dir = base.join(format!(
        "cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn train_encode_and_decode_round_trip() {
    let dir = temp_dir();
    let model = dir.join("model.kdl");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "ab ab ab cd").unwrap();

    let trained = bin()
        .args([
            "train",
            "--vocab-size",
            "300",
            "--special",
            "<e>",
            "--output",
            model.to_str().unwrap(),
            corpus.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        trained.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&trained.stderr)
    );
    assert!(trained.stdout.is_empty());

    let encode = bin()
        .args([
            "encode",
            "--model",
            model.to_str().unwrap(),
            "--text",
            "ab <e> cd",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let encoded = encode.wait_with_output().unwrap();
    assert!(
        encoded.status.success(),
        "{}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    let ids = String::from_utf8(encoded.stdout).unwrap();

    let decode = bin()
        .args([
            "decode",
            "--model",
            model.to_str().unwrap(),
            "--ids",
            ids.trim(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let decoded = decode.wait_with_output().unwrap();
    assert!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    assert_eq!(decoded.stdout, b"ab <e> cd");

    let vocab = bin()
        .args(["vocab", "--model", model.to_str().unwrap()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let listed = vocab.wait_with_output().unwrap();
    assert!(
        listed.status.success(),
        "{}",
        String::from_utf8_lossy(&listed.stderr)
    );
    let listing = String::from_utf8(listed.stdout).unwrap();
    assert!(listing.contains("specials 1"), "{listing}");
    assert!(listing.contains("<e>"), "{listing}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encode_reads_stdin_and_bad_usage_fails() {
    let dir = temp_dir();
    let model = dir.join("model.kdl");
    let mut train = bin()
        .args([
            "train",
            "--vocab-size",
            "270",
            "--output",
            model.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    train.stdin.as_mut().unwrap().write_all(b"hi hi").unwrap();
    let trained = train.wait_with_output().unwrap();
    assert!(
        trained.status.success(),
        "{}",
        String::from_utf8_lossy(&trained.stderr)
    );

    let mut encode = bin()
        .args(["encode", "--model", model.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    encode.stdin.as_mut().unwrap().write_all(b"hi").unwrap();
    let encoded = encode.wait_with_output().unwrap();
    assert!(
        encoded.status.success(),
        "{}",
        String::from_utf8_lossy(&encoded.stderr)
    );

    let mut decode = bin()
        .args(["decode", "--model", model.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    decode
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&encoded.stdout)
        .unwrap();
    let decoded = decode.wait_with_output().unwrap();
    assert!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    assert_eq!(decoded.stdout, b"hi");

    let missing = bin().args(["train", "--output", "x.kdl"]).output().unwrap();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("vocab-size"));

    let help = bin().args(["--help"]).output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("byte-level"));

    let _ = std::fs::remove_dir_all(&dir);
}
