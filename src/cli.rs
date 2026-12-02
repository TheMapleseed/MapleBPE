//! Command line for training, encoding, decoding, and inspecting a model.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bpe::{Bpe, Config, Error, Training, Transition};

const USAGE: &str = "\
bpe — byte-level byte pair encoding (SuperBPE)

Usage:
  bpe train --vocab-size <N> --output <model.kdl>
            [--special <token>]... [--subword-only | --superword-after <N>]
            [file...]
  bpe encode --model <model.kdl> [--text <string> | --file <path>]
  bpe decode --model <model.kdl> [--ids <ints> | --file <path>]
  bpe vocab --model <model.kdl> [--all]
  bpe help

Train reads the given UTF-8 files, or stdin when no files are given.
Multiple files are concatenated with a newline between them.

By default training is SuperBPE: subwords are learned first, then the last
10% of the vocabulary is learned as superwords (up to 4 words each).
  --subword-only         plain BPE, no superwords
  --superword-after <N>  start the superword stage once N tokens exist

Encode and decode read stdin when no text, file, or ids are given.
Encode prints space-separated token ids. Decode prints raw bytes.
The vocabulary size counts the 256 byte tokens, the special tokens, and the merges.
";

pub fn run() -> Result<(), Fail> {
    let args = unicode_args()?;
    match parse(&args)? {
        Command::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Command::Train {
            vocab_size,
            output,
            specials,
            files,
            transition,
        } => train(vocab_size, &output, &specials, &files, transition),
        Command::Encode { model, input } => encode(&model, input),
        Command::Decode { model, input } => decode(&model, input),
        Command::Vocab { model, all } => vocab(&model, all),
    }
}

fn train(
    vocab_size: usize,
    output: &Path,
    specials: &[String],
    files: &[PathBuf],
    transition: Transition,
) -> Result<(), Fail> {
    let text = if files.is_empty() {
        read_stdin_text()?
    } else {
        let mut combined = String::new();
        for (index, path) in files.iter().enumerate() {
            if index > 0 {
                combined.push('\n');
            }
            combined.push_str(&read_text(path)?);
        }
        combined
    };
    let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
    let config = Config {
        vocab_size,
        special_tokens: &special_refs,
        transition,
    };
    let trained = Bpe::train_with(&text, &config)?;
    trained.model.save(output)?;
    report(&trained, output);
    Ok(())
}

fn report(trained: &Training, output: &Path) {
    let model = &trained.model;
    eprintln!(
        "vocab size {}\nmerges {}\nspecials {}\npretokenizer {}\nstopped: {}\nwrote {}",
        model.vocab_size(),
        model.merges().len(),
        model.special_tokens().len(),
        model.pretokenizer().name(),
        trained.stop,
        output.display()
    );
}

fn encode(path: &Path, input: Input) -> Result<(), Fail> {
    let model = Bpe::load(path)?;
    let text = match input {
        Input::Stdin => read_stdin_text()?,
        Input::Text(text) => text,
        Input::File(path) => read_text(&path)?,
        Input::Ids(_) => {
            return Err(Fail::Usage(
                "encode takes --text or --file, not --ids".to_owned(),
            ));
        }
    };
    write_ids(&model.encode(&text)?)
}

fn decode(path: &Path, input: Input) -> Result<(), Fail> {
    let model = Bpe::load(path)?;
    let raw = match input {
        Input::Stdin => read_stdin_text()?,
        Input::Ids(text) => text,
        Input::File(path) => read_text(&path)?,
        Input::Text(_) => {
            return Err(Fail::Usage(
                "decode takes --ids or --file, not --text".to_owned(),
            ));
        }
    };
    let ids = parse_ids(&raw)?;
    let bytes = model.decode(&ids)?;
    let mut out = std::io::stdout().lock();
    out.write_all(&bytes)?;
    out.flush()?;
    Ok(())
}

fn vocab(path: &Path, all: bool) -> Result<(), Fail> {
    let model = Bpe::load(path)?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "vocab size {}\nmerges {}\nspecials {}\npretokenizer {}",
        model.vocab_size(),
        model.merges().len(),
        model.special_tokens().len(),
        model.pretokenizer().name()
    )?;
    if all {
        writeln!(out, "\n# byte tokens")?;
        for id in 0..bpe::BYTE_VOCAB {
            let bytes = model
                .token(id as u32)
                .ok_or(Error::UnknownToken(id as u32))?;
            writeln!(out, "{id:>6}  {}", display_token(bytes))?;
        }
    } else {
        writeln!(out, "\n# byte tokens 0..=255 are the raw bytes")?;
    }
    if !model.special_tokens().is_empty() {
        writeln!(out, "\n# special tokens")?;
        for (index, special) in model.special_tokens().iter().enumerate() {
            writeln!(
                out,
                "{:>6}  {}",
                bpe::BYTE_VOCAB + index,
                display_token(special.as_bytes())
            )?;
        }
    }
    if !model.merges().is_empty() {
        writeln!(out, "\n# merges")?;
        let base = bpe::BYTE_VOCAB + model.special_tokens().len();
        for (index, pair) in model.merges().iter().enumerate() {
            let id = base + index;
            let bytes = model
                .token(id as u32)
                .ok_or(Error::UnknownToken(id as u32))?;
            writeln!(
                out,
                "{id:>6}  {}  <=  {} {}",
                display_token(bytes),
                pair.0,
                pair.1
            )?;
        }
    }
    Ok(())
}

fn display_token(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) if text.chars().all(|ch| !ch.is_control()) => {
            let mut out = String::from("\"");
            for ch in text.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '"' => out.push_str("\\\""),
                    other => out.push(other),
                }
            }
            out.push('"');
            out
        }
        _ => bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

fn write_ids(ids: &[u32]) -> Result<(), Fail> {
    let mut out = std::io::stdout().lock();
    for (index, id) in ids.iter().enumerate() {
        if index > 0 {
            write!(out, " ")?;
        }
        write!(out, "{id}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn parse_ids(text: &str) -> Result<Vec<u32>, Fail> {
    let mut ids = Vec::new();
    for raw in text.split(|ch: char| ch.is_whitespace() || ch == ',') {
        if raw.is_empty() {
            continue;
        }
        let id = raw
            .parse::<u32>()
            .map_err(|_| Fail::Usage(format!("`{raw}` is not a token id")))?;
        ids.push(id);
    }
    Ok(ids)
}

fn read_text(path: &Path) -> Result<String, Fail> {
    let bytes = std::fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    String::from_utf8(bytes)
        .map_err(|_| Fail::Usage(format!("{} is not valid UTF-8", path.display())))
}

fn read_stdin_text() -> Result<String, Fail> {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf)?;
    String::from_utf8(buf).map_err(|_| Fail::Usage("stdin is not valid UTF-8".to_owned()))
}

fn unicode_args() -> Result<Vec<String>, Fail> {
    let mut args = Vec::new();
    for (index, arg) in std::env::args_os().enumerate() {
        if index == 0 {
            continue;
        }
        match arg.into_string() {
            Ok(text) => args.push(text),
            Err(raw) => {
                return Err(Fail::Usage(format!(
                    "argument {index} is not valid Unicode: {}",
                    raw.to_string_lossy()
                )));
            }
        }
    }
    Ok(args)
}

fn parse(args: &[String]) -> Result<Command, Fail> {
    if args.is_empty() {
        return Ok(Command::Help);
    }
    match args[0].as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "train" => parse_train(&args[1..]),
        "encode" => parse_encode(&args[1..]),
        "decode" => parse_decode(&args[1..]),
        "vocab" => parse_vocab(&args[1..]),
        other => Err(Fail::Usage(format!("unknown command `{other}`\n\n{USAGE}"))),
    }
}

fn parse_train(args: &[String]) -> Result<Command, Fail> {
    let mut vocab_size = None;
    let mut output = None;
    let mut specials = Vec::new();
    let mut files = Vec::new();
    let mut subword_only = false;
    let mut superword_after = None;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            files.extend(args[index + 1..].iter().map(PathBuf::from));
            break;
        }
        if is_help(arg) {
            return Ok(Command::Help);
        }
        if let Some(value) = flag_value(args, &mut index, "--vocab-size")? {
            set_once(
                &mut vocab_size,
                parse_usize(&value, "vocab-size")?,
                "vocab-size",
            )?;
        } else if let Some(value) = flag_value(args, &mut index, "--output")? {
            if value.is_empty() {
                return Err(Fail::Usage("--output needs a path".to_owned()));
            }
            set_once(&mut output, PathBuf::from(value), "output")?;
        } else if let Some(value) = flag_value(args, &mut index, "--special")? {
            if value.is_empty() {
                return Err(Fail::Usage("--special needs a token".to_owned()));
            }
            specials.push(value);
        } else if let Some(value) = flag_value(args, &mut index, "--superword-after")? {
            set_once(
                &mut superword_after,
                parse_usize(&value, "superword-after")?,
                "superword-after",
            )?;
        } else if arg == "--subword-only" {
            if subword_only {
                return Err(Fail::Usage("--subword-only was given twice".to_owned()));
            }
            subword_only = true;
        } else if arg.starts_with('-') {
            return Err(Fail::Usage(format!("unknown flag `{arg}`")));
        } else {
            files.push(PathBuf::from(arg));
        }
        index += 1;
    }
    let vocab_size =
        vocab_size.ok_or_else(|| Fail::Usage("--vocab-size is required".to_owned()))?;
    let output = output.ok_or_else(|| Fail::Usage("--output is required".to_owned()))?;
    let transition = match (subword_only, superword_after) {
        (true, Some(_)) => {
            return Err(Fail::Usage(
                "--subword-only and --superword-after cannot be combined".to_owned(),
            ));
        }
        (true, None) => Transition::Never,
        (false, Some(at)) => Transition::At(at),
        (false, None) => Transition::Modern,
    };
    Ok(Command::Train {
        vocab_size,
        output,
        specials,
        files,
        transition,
    })
}

fn parse_encode(args: &[String]) -> Result<Command, Fail> {
    let mut model = None;
    let mut input = Input::Stdin;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if is_help(arg) {
            return Ok(Command::Help);
        }
        if let Some(value) = flag_value(args, &mut index, "--model")? {
            require_nonempty(&value, "--model needs a path")?;
            set_once(&mut model, PathBuf::from(value), "model")?;
        } else if let Some(value) = flag_value(args, &mut index, "--text")? {
            set_input(&mut input, Input::Text(value))?;
        } else if let Some(value) = flag_value(args, &mut index, "--file")? {
            require_nonempty(&value, "--file needs a path")?;
            set_input(&mut input, Input::File(PathBuf::from(value)))?;
        } else {
            return Err(Fail::Usage(format!("unexpected argument `{arg}`")));
        }
        index += 1;
    }
    let model = model.ok_or_else(|| Fail::Usage("--model is required".to_owned()))?;
    Ok(Command::Encode { model, input })
}

fn parse_decode(args: &[String]) -> Result<Command, Fail> {
    let mut model = None;
    let mut input = Input::Stdin;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if is_help(arg) {
            return Ok(Command::Help);
        }
        if let Some(value) = flag_value(args, &mut index, "--model")? {
            require_nonempty(&value, "--model needs a path")?;
            set_once(&mut model, PathBuf::from(value), "model")?;
        } else if let Some(value) = flag_value(args, &mut index, "--ids")? {
            set_input(&mut input, Input::Ids(value))?;
        } else if let Some(value) = flag_value(args, &mut index, "--file")? {
            require_nonempty(&value, "--file needs a path")?;
            set_input(&mut input, Input::File(PathBuf::from(value)))?;
        } else {
            return Err(Fail::Usage(format!("unexpected argument `{arg}`")));
        }
        index += 1;
    }
    let model = model.ok_or_else(|| Fail::Usage("--model is required".to_owned()))?;
    Ok(Command::Decode { model, input })
}

fn parse_vocab(args: &[String]) -> Result<Command, Fail> {
    let mut model = None;
    let mut all = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if is_help(arg) {
            return Ok(Command::Help);
        }
        if let Some(value) = flag_value(args, &mut index, "--model")? {
            require_nonempty(&value, "--model needs a path")?;
            set_once(&mut model, PathBuf::from(value), "model")?;
        } else if arg == "--all" {
            if all {
                return Err(Fail::Usage("--all was given twice".to_owned()));
            }
            all = true;
        } else {
            return Err(Fail::Usage(format!("unexpected argument `{arg}`")));
        }
        index += 1;
    }
    let model = model.ok_or_else(|| Fail::Usage("--model is required".to_owned()))?;
    Ok(Command::Vocab { model, all })
}

/// Read `--flag value` or `--flag=value` when `args[*index]` is that flag.
///
/// Returns `Ok(None)` when the current argument is a different flag, leaving
/// `index` unchanged. On a match, `index` still points at the flag; the caller
/// advances past it.
fn flag_value(args: &[String], index: &mut usize, flag: &str) -> Result<Option<String>, Fail> {
    let arg = args[*index].as_str();
    let equals = format!("{flag}=");
    if let Some(value) = arg.strip_prefix(&equals) {
        return Ok(Some(value.to_owned()));
    }
    if arg != flag {
        return Ok(None);
    }
    if *index + 1 >= args.len() {
        return Err(Fail::Usage(format!("{flag} needs a value")));
    }
    *index += 1;
    Ok(Some(args[*index].clone()))
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), Fail> {
    if slot.is_some() {
        return Err(Fail::Usage(format!("--{flag} was given twice")));
    }
    *slot = Some(value);
    Ok(())
}

fn set_input(slot: &mut Input, value: Input) -> Result<(), Fail> {
    if !matches!(slot, Input::Stdin) {
        return Err(Fail::Usage(
            "pass only one of --text, --file, or --ids".to_owned(),
        ));
    }
    *slot = value;
    Ok(())
}

fn require_nonempty(value: &str, message: &str) -> Result<(), Fail> {
    if value.is_empty() {
        Err(Fail::Usage(message.to_owned()))
    } else {
        Ok(())
    }
}

fn parse_usize(text: &str, flag: &str) -> Result<usize, Fail> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Fail::Usage(format!(
            "--{flag} expects a non-negative integer"
        )));
    }
    text.parse::<usize>()
        .map_err(|_| Fail::Usage(format!("--{flag} is out of range")))
}

fn is_help(arg: &str) -> bool {
    arg == "--help" || arg == "-h"
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Train {
        vocab_size: usize,
        output: PathBuf,
        specials: Vec<String>,
        files: Vec<PathBuf>,
        transition: Transition,
    },
    Encode {
        model: PathBuf,
        input: Input,
    },
    Decode {
        model: PathBuf,
        input: Input,
    },
    Vocab {
        model: PathBuf,
        all: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum Input {
    Stdin,
    Text(String),
    File(PathBuf),
    Ids(String),
}

#[derive(Debug)]
pub enum Fail {
    Bpe(Error),
    Usage(String),
    Io(std::io::Error),
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fail::Bpe(error) => write!(f, "{error}"),
            Fail::Usage(message) => write!(f, "{message}"),
            Fail::Io(error) => write!(f, "{error}"),
        }
    }
}

impl From<Error> for Fail {
    fn from(error: Error) -> Self {
        Fail::Bpe(error)
    }
}

impl From<std::io::Error> for Fail {
    fn from(error: std::io::Error) -> Self {
        Fail::Io(error)
    }
}

pub fn exit_code(result: Result<(), Fail>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, Input, parse};
    use bpe::Transition;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    #[test]
    fn parses_train_flags_and_files() {
        let command = parse(&args(&[
            "train",
            "--vocab-size",
            "512",
            "--special",
            "<e>",
            "--special=<pad>",
            "--output=model.kdl",
            "a.txt",
            "--",
            "--odd-name.txt",
        ]))
        .unwrap();
        match command {
            Command::Train {
                vocab_size,
                output,
                specials,
                files,
                transition,
            } => {
                assert_eq!(vocab_size, 512);
                assert_eq!(output.as_os_str(), "model.kdl");
                assert_eq!(specials, vec!["<e>".to_owned(), "<pad>".to_owned()]);
                assert_eq!(files.len(), 2);
                assert_eq!(files[1].as_os_str(), "--odd-name.txt");
                assert_eq!(transition, Transition::Modern);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn transition_flags_select_the_schedule() {
        let base = ["train", "--vocab-size", "512", "--output", "m.kdl"];
        let mut subword = base.to_vec();
        subword.push("--subword-only");
        let mut at = base.to_vec();
        at.extend(["--superword-after", "400"]);
        let mut both = base.to_vec();
        both.extend(["--subword-only", "--superword-after", "400"]);

        assert!(matches!(
            parse(&args(&subword)).unwrap(),
            Command::Train {
                transition: Transition::Never,
                ..
            }
        ));
        assert!(matches!(
            parse(&args(&at)).unwrap(),
            Command::Train {
                transition: Transition::At(400),
                ..
            }
        ));
        assert!(
            parse(&args(&both))
                .unwrap_err()
                .to_string()
                .contains("cannot be combined")
        );
    }

    #[test]
    fn parses_encode_text_that_looks_like_a_flag() {
        let command = parse(&args(&["encode", "--model", "m.kdl", "--text", "--help"])).unwrap();
        assert_eq!(
            command,
            Command::Encode {
                model: "m.kdl".into(),
                input: Input::Text("--help".to_owned()),
            }
        );
    }

    #[test]
    fn rejects_a_duplicate_vocab_size() {
        let error = parse(&args(&[
            "train",
            "--vocab-size",
            "10",
            "--vocab-size",
            "12",
            "--output",
            "m.kdl",
        ]))
        .unwrap_err();
        assert!(error.to_string().contains("twice"), "{error}");
    }

    #[test]
    fn help_flag_on_a_command_is_help() {
        let command = parse(&args(&["train", "--help"])).unwrap();
        assert_eq!(command, Command::Help);
    }
}
