//! Command-line parsing. Unknown flags, repeated single-value flags, and
//! stray positional arguments are usage errors.

use std::fmt;
use std::path::PathBuf;

use tok_bpe::{Pretokenizer, Transition};
use tok_core::limits::MAX_THREADS;
use tok_core::{Error, HiddenPolicy};

/// Full usage text, printed by `bpe help`.
pub const USAGE: &str = "\
bpe: tokenizers written from scratch (byte-level BPE, character-level)

Usage:
  bpe train --vocab-size <N> --output <model.kdl> [options] [file...]
      Train byte-level BPE with SuperBPE. Reads the files, or stdin when none
      are given. Options:
        --special <text>       special token, repeatable (literal text by default)
        --subword-only         plain BPE, no superwords
        --superword-after <N>  start the superword stage once N tokens exist
        --hidden <policy>      reject (default), strip, or allow hidden characters
        --threads <N>          worker threads; 0 picks automatically

  bpe char-train --vocab-size <N> --output <model.kdl> [options] [file...]
      Train a character-level model. Options:
        --special <text>       special token, repeatable
        --unk <text>           unknown-token text (default <unk>)
        --no-unk               refuse characters outside the vocabulary
        --hidden <policy>      reject (default), strip, or allow
        --threads <N>          worker threads; 0 picks automatically

  bpe encode --model <model.kdl> [--text <s> | --file <path> | --batch <path>]
      Print token ids. With --batch, each line of the file is encoded
      separately and printed on its own line, using multiple threads.
      Reads stdin when no input is given.

  bpe decode --model <model.kdl> [--ids <list> | --file <path>]
      Print the raw bytes of the given ids. Reads stdin when no input is given.

  bpe vocab --model <model.kdl> [--all]
      Describe a model. --all lists every token.

  bpe import --format <hf|tiktoken> --input <path> --output <model.kdl>
             [--pretokenizer <name>] [--special <text>=<id>]...
      Convert a Hugging Face tokenizer.json (byte-level BPE) or a tiktoken
      vocabulary into a model file. tiktoken needs --pretokenizer, since its
      files do not record one. Imports are refused unless they reproduce the
      source exactly.

  bpe export --format <hf|tiktoken> --model <model.kdl> --output <path>
      Write a BPE model as a Hugging Face tokenizer.json or tiktoken file.

  bpe help

Pretokenizers: subword, superword, gpt2, cl100k.
Vocabulary sizes count the byte tokens, special tokens, unknown token, and merges.
";

/// A parsed command.
#[derive(Debug)]
pub enum Command {
    /// Print the usage text.
    Help,
    /// Train a BPE model.
    Train(TrainArgs),
    /// Train a character-level model.
    CharTrain(CharTrainArgs),
    /// Encode text.
    Encode(EncodeArgs),
    /// Decode ids.
    Decode(DecodeArgs),
    /// Describe a model.
    Vocab(VocabArgs),
    /// Import a foreign vocabulary.
    Import(ImportArgs),
    /// Export a BPE model.
    Export(ExportArgs),
}

/// Arguments of `train`.
#[derive(Debug)]
pub struct TrainArgs {
    /// Total vocabulary size.
    pub vocab_size: usize,
    /// Model file to write.
    pub output: PathBuf,
    /// Special tokens.
    pub specials: Vec<String>,
    /// Corpus files. Empty means stdin.
    pub files: Vec<PathBuf>,
    /// Superword schedule.
    pub transition: Transition,
    /// Hidden-character policy.
    pub hidden: HiddenPolicy,
    /// Worker threads.
    pub threads: usize,
}

/// The unknown-token choice for `char-train`.
#[derive(Debug, PartialEq, Eq)]
pub enum Unk {
    /// Use `<unk>`.
    Default,
    /// Use the given text.
    Text(String),
    /// No unknown token.
    Off,
}

/// Arguments of `char-train`.
#[derive(Debug)]
pub struct CharTrainArgs {
    /// Total vocabulary size.
    pub vocab_size: usize,
    /// Model file to write.
    pub output: PathBuf,
    /// Special tokens.
    pub specials: Vec<String>,
    /// Corpus files. Empty means stdin.
    pub files: Vec<PathBuf>,
    /// Unknown-token choice.
    pub unk: Unk,
    /// Hidden-character policy.
    pub hidden: HiddenPolicy,
    /// Worker threads.
    pub threads: usize,
}

/// Where a command reads its input from.
#[derive(Debug)]
pub enum Input {
    /// Standard input.
    Stdin,
    /// Literal text.
    Text(String),
    /// A file.
    File(PathBuf),
    /// Comma- or space-separated token ids.
    Ids(String),
    /// A file of lines to encode separately.
    Batch(PathBuf),
}

/// Arguments of `encode`.
#[derive(Debug)]
pub struct EncodeArgs {
    /// Model file.
    pub model: PathBuf,
    /// Input to encode.
    pub input: Input,
}

/// Arguments of `decode`.
#[derive(Debug)]
pub struct DecodeArgs {
    /// Model file.
    pub model: PathBuf,
    /// Ids to decode.
    pub input: Input,
}

/// Arguments of `vocab`.
#[derive(Debug)]
pub struct VocabArgs {
    /// Model file.
    pub model: PathBuf,
    /// List every token.
    pub all: bool,
}

/// Foreign formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Hugging Face `tokenizer.json`.
    Hf,
    /// tiktoken vocabulary.
    Tiktoken,
}

/// Arguments of `import`.
#[derive(Debug)]
pub struct ImportArgs {
    /// Source format.
    pub format: Format,
    /// Source file.
    pub input: PathBuf,
    /// Model file to write.
    pub output: PathBuf,
    /// Pretokenizer, required for tiktoken.
    pub pretokenizer: Option<Pretokenizer>,
    /// Special tokens as `(text, id)`.
    pub specials: Vec<(String, u32)>,
}

/// Arguments of `export`.
#[derive(Debug)]
pub struct ExportArgs {
    /// Target format.
    pub format: Format,
    /// Model file.
    pub model: PathBuf,
    /// File to write.
    pub output: PathBuf,
}

/// Why the command stopped.
#[derive(Debug)]
pub enum Fail {
    /// The command line was wrong. Exit code 2.
    Usage(String),
    /// The operation failed. Exit code 1.
    Failed(Error),
    /// Writing to the terminal failed. Exit code 1.
    Io(std::io::Error),
}

impl Fail {
    /// Process exit code for this failure.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        match self {
            Fail::Usage(_) => 2,
            Fail::Failed(_) | Fail::Io(_) => 1,
        }
    }
}

impl fmt::Display for Fail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fail::Usage(message) => write!(f, "{message} (see `bpe help`)"),
            Fail::Failed(error) => write!(f, "{error}"),
            Fail::Io(error) => write!(f, "{error}"),
        }
    }
}

impl From<Error> for Fail {
    fn from(error: Error) -> Self {
        Fail::Failed(error)
    }
}

impl From<std::io::Error> for Fail {
    fn from(error: std::io::Error) -> Self {
        Fail::Io(error)
    }
}

/// Parse the arguments after the program name.
pub fn parse(args: &[String]) -> Result<Command, Fail> {
    let Some((name, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match name.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "train" => parse_train(rest),
        "char-train" => parse_char_train(rest),
        "encode" => parse_encode(rest),
        "decode" => parse_decode(rest),
        "vocab" => parse_vocab(rest),
        "import" => parse_import(rest),
        "export" => parse_export(rest),
        other => Err(Fail::Usage(format!("unknown command `{other}`"))),
    }
}

/// Options gathered from a command line.
struct Scanned {
    valued: Vec<(String, String)>,
    switches: Vec<String>,
    positionals: Vec<String>,
}

impl Scanned {
    fn one(&self, name: &str) -> Result<Option<&str>, Fail> {
        let mut found = None;
        for (key, value) in &self.valued {
            if key == name {
                if found.is_some() {
                    return Err(Fail::Usage(format!("--{name} was given twice")));
                }
                found = Some(value.as_str());
            }
        }
        Ok(found)
    }

    fn all(&self, name: &str) -> Vec<&str> {
        self.valued
            .iter()
            .filter(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
            .collect()
    }

    fn has(&self, name: &str) -> bool {
        self.switches.iter().any(|switch| switch == name)
    }

    fn reject_positionals(&self) -> Result<(), Fail> {
        match self.positionals.first() {
            Some(arg) => Err(Fail::Usage(format!("unexpected argument `{arg}`"))),
            None => Ok(()),
        }
    }
}

/// Scan `args` against the valued and switch options a command accepts.
fn scan(args: &[String], valued: &[&str], switches: &[&str]) -> Result<Scanned, Fail> {
    let mut out = Scanned {
        valued: Vec::new(),
        switches: Vec::new(),
        positionals: Vec::new(),
    };
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            out.positionals.extend(args[index + 1..].iter().cloned());
            break;
        }
        if arg == "--help" || arg == "-h" {
            out.switches.push("help".to_owned());
        } else if let Some(body) = arg.strip_prefix("--") {
            let (name, inline) = match body.split_once('=') {
                Some((name, value)) => (name, Some(value.to_owned())),
                None => (body, None),
            };
            if valued.contains(&name) {
                let value = match inline {
                    Some(value) => value,
                    None => {
                        index += 1;
                        args.get(index)
                            .cloned()
                            .ok_or_else(|| Fail::Usage(format!("--{name} needs a value")))?
                    }
                };
                out.valued.push((name.to_owned(), value));
            } else if switches.contains(&name) && inline.is_none() {
                out.switches.push(name.to_owned());
            } else {
                return Err(Fail::Usage(format!("unknown flag `--{name}`")));
            }
        } else if arg.starts_with('-') && arg.len() > 1 {
            return Err(Fail::Usage(format!("unknown flag `{arg}`")));
        } else {
            out.positionals.push(arg.to_owned());
        }
        index += 1;
    }
    Ok(out)
}

fn required_path(scanned: &Scanned, name: &str) -> Result<PathBuf, Fail> {
    match scanned.one(name)? {
        Some(value) if !value.is_empty() => Ok(PathBuf::from(value)),
        Some(_) => Err(Fail::Usage(format!("--{name} needs a path"))),
        None => Err(Fail::Usage(format!("--{name} is required"))),
    }
}

fn parse_count(text: &str, name: &str) -> Result<usize, Fail> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Fail::Usage(format!("--{name} must be a whole number")));
    }
    text.parse()
        .map_err(|_| Fail::Usage(format!("--{name} is too large")))
}

fn parse_threads(scanned: &Scanned) -> Result<usize, Fail> {
    let threads = match scanned.one("threads")? {
        Some(text) => parse_count(text, "threads")?,
        None => 0,
    };
    if threads > MAX_THREADS {
        return Err(Fail::Usage(format!(
            "--threads must be at most {MAX_THREADS}"
        )));
    }
    Ok(threads)
}

fn parse_hidden(scanned: &Scanned) -> Result<HiddenPolicy, Fail> {
    match scanned.one("hidden")? {
        Some(name) => HiddenPolicy::from_name(name).ok_or_else(|| {
            Fail::Usage(format!(
                "--hidden must be reject, strip, or allow, not `{name}`"
            ))
        }),
        None => Ok(HiddenPolicy::Reject),
    }
}

fn parse_pretokenizer(name: &str) -> Result<Pretokenizer, Fail> {
    Pretokenizer::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = Pretokenizer::ALL.iter().map(|kind| kind.name()).collect();
        Fail::Usage(format!(
            "unknown pretokenizer `{name}`; choose one of {}",
            names.join(", ")
        ))
    })
}

fn parse_train(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(
        args,
        &[
            "vocab-size",
            "output",
            "special",
            "superword-after",
            "hidden",
            "threads",
        ],
        &["subword-only"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    let vocab_size = parse_count(
        scanned
            .one("vocab-size")?
            .ok_or_else(|| Fail::Usage("--vocab-size is required".to_owned()))?,
        "vocab-size",
    )?;
    let output = required_path(&scanned, "output")?;
    let transition = match (scanned.has("subword-only"), scanned.one("superword-after")?) {
        (true, Some(_)) => {
            return Err(Fail::Usage(
                "--subword-only and --superword-after cannot be combined".to_owned(),
            ));
        }
        (true, None) => Transition::Never,
        (false, Some(text)) => Transition::At(parse_count(text, "superword-after")?),
        (false, None) => Transition::Modern,
    };
    Ok(Command::Train(TrainArgs {
        vocab_size,
        output,
        specials: non_empty_all(&scanned, "special")?,
        files: scanned.positionals.iter().map(PathBuf::from).collect(),
        transition,
        hidden: parse_hidden(&scanned)?,
        threads: parse_threads(&scanned)?,
    }))
}

fn parse_char_train(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(
        args,
        &[
            "vocab-size",
            "output",
            "special",
            "unk",
            "hidden",
            "threads",
        ],
        &["no-unk"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    let vocab_size = parse_count(
        scanned
            .one("vocab-size")?
            .ok_or_else(|| Fail::Usage("--vocab-size is required".to_owned()))?,
        "vocab-size",
    )?;
    let unk = match (scanned.has("no-unk"), scanned.one("unk")?) {
        (true, Some(_)) => {
            return Err(Fail::Usage(
                "--no-unk and --unk cannot be combined".to_owned(),
            ));
        }
        (true, None) => Unk::Off,
        (false, Some("")) => return Err(Fail::Usage("--unk needs text".to_owned())),
        (false, Some(text)) => Unk::Text(text.to_owned()),
        (false, None) => Unk::Default,
    };
    Ok(Command::CharTrain(CharTrainArgs {
        vocab_size,
        output: required_path(&scanned, "output")?,
        specials: non_empty_all(&scanned, "special")?,
        files: scanned.positionals.iter().map(PathBuf::from).collect(),
        unk,
        hidden: parse_hidden(&scanned)?,
        threads: parse_threads(&scanned)?,
    }))
}

fn parse_encode(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(args, &["model", "text", "file", "batch"], &[])?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    let model = required_path(&scanned, "model")?;
    let input = one_input(&scanned, &["text", "file", "batch"])?;
    let input = match input {
        Some(("text", value)) => Input::Text(value.to_owned()),
        Some(("file", value)) => Input::File(PathBuf::from(value)),
        Some(("batch", value)) => Input::Batch(PathBuf::from(value)),
        _ => Input::Stdin,
    };
    Ok(Command::Encode(EncodeArgs { model, input }))
}

fn parse_decode(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(args, &["model", "ids", "file"], &[])?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    let model = required_path(&scanned, "model")?;
    let input = match one_input(&scanned, &["ids", "file"])? {
        Some(("ids", value)) => Input::Ids(value.to_owned()),
        Some(("file", value)) => Input::File(PathBuf::from(value)),
        _ => Input::Stdin,
    };
    Ok(Command::Decode(DecodeArgs { model, input }))
}

fn parse_vocab(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(args, &["model"], &["all"])?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    Ok(Command::Vocab(VocabArgs {
        model: required_path(&scanned, "model")?,
        all: scanned.has("all"),
    }))
}

fn parse_import(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(
        args,
        &["format", "input", "output", "pretokenizer", "special"],
        &[],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    let format = parse_format(&scanned)?;
    let pretokenizer = match scanned.one("pretokenizer")? {
        Some(name) => Some(parse_pretokenizer(name)?),
        None => None,
    };
    let mut specials = Vec::new();
    for raw in scanned.all("special") {
        let (text, id) = raw
            .rsplit_once('=')
            .ok_or_else(|| Fail::Usage(format!("--special `{raw}` must be TEXT=ID")))?;
        if text.is_empty() {
            return Err(Fail::Usage("--special needs text before `=`".to_owned()));
        }
        let id = u32::try_from(parse_count(id, "special")?)
            .map_err(|_| Fail::Usage("--special id is too large".to_owned()))?;
        specials.push((text.to_owned(), id));
    }
    if format == Format::Hf && (pretokenizer.is_some() || !specials.is_empty()) {
        return Err(Fail::Usage(
            "Hugging Face files record their pretokenizer and specials; drop --pretokenizer and --special"
                .to_owned(),
        ));
    }
    if format == Format::Tiktoken && pretokenizer.is_none() {
        return Err(Fail::Usage(
            "--pretokenizer is required for tiktoken files".to_owned(),
        ));
    }
    Ok(Command::Import(ImportArgs {
        format,
        input: required_path(&scanned, "input")?,
        output: required_path(&scanned, "output")?,
        pretokenizer,
        specials,
    }))
}

fn parse_export(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(args, &["format", "model", "output"], &[])?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    Ok(Command::Export(ExportArgs {
        format: parse_format(&scanned)?,
        model: required_path(&scanned, "model")?,
        output: required_path(&scanned, "output")?,
    }))
}

fn parse_format(scanned: &Scanned) -> Result<Format, Fail> {
    match scanned.one("format")? {
        Some("hf") => Ok(Format::Hf),
        Some("tiktoken") => Ok(Format::Tiktoken),
        Some(other) => Err(Fail::Usage(format!(
            "--format must be hf or tiktoken, not `{other}`"
        ))),
        None => Err(Fail::Usage("--format is required".to_owned())),
    }
}

/// At most one of the named input flags may be given.
fn one_input<'a>(
    scanned: &'a Scanned,
    names: &[&'static str],
) -> Result<Option<(&'static str, &'a str)>, Fail> {
    let mut chosen = None;
    for &name in names {
        if let Some(value) = scanned.one(name)? {
            if chosen.is_some() {
                return Err(Fail::Usage(format!(
                    "choose only one of {}",
                    names
                        .iter()
                        .map(|n| format!("--{n}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            chosen = Some((name, value));
        }
    }
    Ok(chosen)
}

fn non_empty_all(scanned: &Scanned, name: &str) -> Result<Vec<String>, Fail> {
    scanned
        .all(name)
        .into_iter()
        .map(|value| {
            if value.is_empty() {
                Err(Fail::Usage(format!("--{name} needs a value")))
            } else {
                Ok(value.to_owned())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Command, Fail, parse};

    fn args(text: &[&str]) -> Vec<String> {
        text.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn train_requires_vocab_size_and_output() {
        let error = parse(&args(&["train", "--output", "x.kdl"])).unwrap_err();
        assert!(matches!(error, Fail::Usage(message) if message.contains("vocab-size")));
    }

    #[test]
    fn repeated_single_flags_are_rejected() {
        let error = parse(&args(&[
            "train",
            "--vocab-size",
            "300",
            "--vocab-size",
            "400",
            "--output",
            "m.kdl",
        ]))
        .unwrap_err();
        assert!(matches!(error, Fail::Usage(_)));
    }

    #[test]
    fn unknown_flags_are_rejected_not_ignored() {
        let error = parse(&args(&["encode", "--model", "m.kdl", "--bogus"])).unwrap_err();
        assert!(matches!(error, Fail::Usage(message) if message.contains("--bogus")));
    }

    #[test]
    fn equals_form_and_double_dash_work() {
        let Command::Train(train) = parse(&args(&[
            "train",
            "--vocab-size=300",
            "--output=m.kdl",
            "--",
            "-weird-name.txt",
        ]))
        .unwrap() else {
            panic!("expected train");
        };
        assert_eq!(train.vocab_size, 300);
        assert_eq!(train.files[0].to_str(), Some("-weird-name.txt"));
    }

    #[test]
    fn tiktoken_import_needs_a_pretokenizer() {
        let error = parse(&args(&[
            "import",
            "--format",
            "tiktoken",
            "--input",
            "v.tiktoken",
            "--output",
            "m.kdl",
        ]))
        .unwrap_err();
        assert!(matches!(error, Fail::Usage(message) if message.contains("pretokenizer")));
    }

    #[test]
    fn specials_split_on_the_last_equals_sign() {
        let Command::Import(import) = parse(&args(&[
            "import",
            "--format",
            "tiktoken",
            "--input",
            "v.tiktoken",
            "--output",
            "m.kdl",
            "--pretokenizer",
            "cl100k",
            "--special",
            "a=b=100257",
        ]))
        .unwrap() else {
            panic!("expected import");
        };
        assert_eq!(import.specials, vec![("a=b".to_owned(), 100257)]);
    }

    #[test]
    fn help_is_available_everywhere() {
        assert!(matches!(
            parse(&args(&["train", "--help"])).unwrap(),
            Command::Help
        ));
        assert!(matches!(parse(&args(&[])).unwrap(), Command::Help));
    }
}
