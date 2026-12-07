//! Command-line parsing. Unknown flags, repeated flags, values given to
//! switches, empty paths, and stray positional arguments are usage errors.

use std::fmt;
use std::path::PathBuf;

use maplebpe_bpe::{Pretokenizer, Transition};
use maplebpe_core::limits::{DEFAULT_MAX_CORPUS_BYTES, DEFAULT_MAX_INPUT_BYTES, MAX_THREADS};
use maplebpe_core::{Error, HiddenPolicy};

/// Full usage text, printed by `bpe help`.
pub const USAGE: &str = "\
bpe: tokenizers written from scratch (byte-level BPE, character-level)

Usage:
  bpe train --vocab-size <N> --output <model.kdl> [options] [file...]
      Train byte-level BPE with SuperBPE. Reads the files, or stdin when none
      are given. Options:
        --special <text>          special token, repeatable (literal text by default)
        --subword-only            plain BPE, no superwords
        --superword-after <N>     start the superword stage once N tokens exist
        --hidden <policy>         reject (default), strip, or allow hidden characters
        --fold-spaces             fold space lookalikes (U+00A0, U+3000, ...) to a
                                  plain space when training and encoding
        --threads <N>             worker threads; 0 (default) uses every core
        --max-input-bytes <SIZE>  corpus size limit (default 8G)

  bpe char-train --vocab-size <N> --output <model.kdl> [options] [file...]
      Train a character-level model. Options:
        --special <text>          special token, repeatable
        --unk <text>              unknown-token text (default <unk>)
        --no-unk                  refuse characters outside the vocabulary
        --hidden <policy>         reject (default), strip, or allow
        --fold-spaces             fold space lookalikes to a plain space
        --threads <N>             worker threads; 0 (default) uses every core
        --max-input-bytes <SIZE>  corpus size limit (default 8G)

  bpe encode --model <model.kdl> [--text <s> | --file <path> | --batch <path>]
      Print token ids. With --batch, each line of the file is encoded
      separately and printed on its own line. Reads stdin when no input is
      given. Options:
        --threads <N>             worker threads; 0 (default) uses every core
        --max-input-bytes <SIZE>  input size limit (default 1G)
        --trust-model-security    use a model file that relaxes the default
                                  security (allows or strips hidden characters,
                                  or parses special tokens); refused otherwise

  bpe decode --model <model.kdl> [--ids <list> | --file <path>]
      Print the bytes of the given ids. Reads stdin when no input is given.
      On a terminal, control, hidden, and invalid UTF-8 bytes are shown
      escaped; pipes and files get the exact bytes. Options:
        --raw                     write the exact bytes to a terminal too
        --check-hidden <POLICY>   apply reject or strip to the decoded text
                                  (hidden characters and lone carriage returns)
        --max-input-bytes <SIZE>  input size limit (default 1G)

  bpe vocab --model <model.kdl> [--all]
      Describe a model. --all also lists every token, and for BPE models every
      merge.

  bpe import --format tiktoken --input <path> --output <model.kdl>
             --pretokenizer <name> [--special <text>=<id>]...
      Convert a tiktoken vocabulary into a model file. --pretokenizer is
      required, since tiktoken files do not record one. Imports are refused
      unless they reproduce the source exactly.

  bpe export --format tiktoken --model <model.kdl> --output <path>
      Write a BPE model as a tiktoken file. Exports are refused unless the
      target library would encode the same.

  bpe help

Pretokenizers: subword, superword, gpt2, cl100k.
Vocabulary sizes count the byte tokens, special tokens, unknown token, and merges.
Sizes are bytes, or a whole number followed by K, M, G, or T (powers of 1024).
--output must name a file in an existing directory, and may not be one of
the command's inputs. An existing --output file is refused unless --force is
given (train, char-train, import, export).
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
    /// Replace the output file if it exists.
    pub force: bool,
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
    /// Fold space lookalikes to U+0020, recorded in the model.
    pub fold_spaces: bool,
    /// Worker threads. `0` uses every core.
    pub threads: usize,
    /// Corpus size limit in bytes.
    pub max_input_bytes: u64,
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
    /// Replace the output file if it exists.
    pub force: bool,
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
    /// Fold space lookalikes to U+0020, recorded in the model.
    pub fold_spaces: bool,
    /// Worker threads. `0` uses every core.
    pub threads: usize,
    /// Corpus size limit in bytes.
    pub max_input_bytes: u64,
}

/// Where `encode` reads its input from.
#[derive(Debug)]
pub enum EncodeInput {
    /// Standard input.
    Stdin,
    /// Literal text.
    Text(String),
    /// A file encoded as one document.
    File(PathBuf),
    /// A file of lines to encode separately.
    Batch(PathBuf),
}

/// Arguments of `encode`.
#[derive(Debug)]
pub struct EncodeArgs {
    /// Model file.
    pub model: PathBuf,
    /// Input to encode.
    pub input: EncodeInput,
    /// Worker threads. `0` uses every core.
    pub threads: usize,
    /// Input size limit in bytes.
    pub max_input_bytes: u64,
    /// Accept a model whose security settings relax the defaults.
    pub trust_model_security: bool,
}

/// Where `decode` reads its ids from.
#[derive(Debug)]
pub enum DecodeInput {
    /// Standard input.
    Stdin,
    /// Comma- or space-separated ids given on the command line.
    Ids(String),
    /// A file of comma- or space-separated ids.
    File(PathBuf),
}

/// Arguments of `decode`.
#[derive(Debug)]
pub struct DecodeArgs {
    /// Model file.
    pub model: PathBuf,
    /// Ids to decode.
    pub input: DecodeInput,
    /// Write exact bytes even when stdout is a terminal.
    pub raw: bool,
    /// Apply this policy to the decoded text, or `None` to leave it unchecked.
    pub check_hidden: Option<HiddenPolicy>,
    /// Input size limit in bytes.
    pub max_input_bytes: u64,
}

/// Arguments of `vocab`.
#[derive(Debug)]
pub struct VocabArgs {
    /// Model file.
    pub model: PathBuf,
    /// List every token.
    pub all: bool,
}

/// Foreign formats for `export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// tiktoken vocabulary.
    Tiktoken,
}

/// Source format of `import`, with the settings only that format needs.
#[derive(Debug, PartialEq, Eq)]
pub enum ImportFormat {
    /// tiktoken vocabulary, which records neither.
    Tiktoken {
        /// Pretokenizer to pair with the vocabulary.
        pretokenizer: Pretokenizer,
        /// Special tokens as `(text, id)`.
        specials: Vec<(String, u32)>,
    },
}

/// Arguments of `import`.
#[derive(Debug)]
pub struct ImportArgs {
    /// Replace the output file if it exists.
    pub force: bool,
    /// Source format.
    pub format: ImportFormat,
    /// Source file.
    pub input: PathBuf,
    /// Model file to write.
    pub output: PathBuf,
}

/// Arguments of `export`.
#[derive(Debug)]
pub struct ExportArgs {
    /// Replace the output file if it exists.
    pub force: bool,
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
    /// Writing to stdout failed. Exit code 1.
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

    /// Whether stdout was closed by its reader (for example `bpe vocab | head`).
    /// That ends the command early but is not an error worth reporting.
    #[must_use]
    pub fn is_broken_pipe(&self) -> bool {
        matches!(self, Fail::Io(error) if error.kind() == std::io::ErrorKind::BrokenPipe)
    }
}

impl fmt::Display for Fail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fail::Usage(message) => write!(f, "{message} (see `bpe help`)"),
            Fail::Failed(error) => write!(f, "{error}"),
            Fail::Io(error) => write!(f, "writing output: {error}"),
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
        "help" | "--help" | "-h" => match rest.first() {
            None => Ok(Command::Help),
            Some(extra) => Err(Fail::Usage(format!(
                "help takes no arguments, got `{}`",
                printable(extra)
            ))),
        },
        "train" => parse_train(rest),
        "char-train" => parse_char_train(rest),
        "encode" => parse_encode(rest),
        "decode" => parse_decode(rest),
        "vocab" => parse_vocab(rest),
        "import" => parse_import(rest),
        "export" => parse_export(rest),
        other => Err(Fail::Usage(format!(
            "unknown command `{}`",
            printable(other)
        ))),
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
            Some(arg) => Err(Fail::Usage(format!(
                "unexpected argument `{}`",
                printable(arg)
            ))),
            None => Ok(()),
        }
    }

    /// Positional arguments as file paths, none of them empty.
    fn files(&self) -> Result<Vec<PathBuf>, Fail> {
        self.positionals
            .iter()
            .map(|arg| {
                if arg.is_empty() {
                    Err(Fail::Usage("an input file path is empty".to_owned()))
                } else {
                    Ok(PathBuf::from(arg))
                }
            })
            .collect()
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
            } else if switches.contains(&name) {
                if inline.is_some() {
                    return Err(Fail::Usage(format!("--{name} does not take a value")));
                }
                if out.switches.iter().any(|seen| seen == name) {
                    return Err(Fail::Usage(format!("--{name} was given twice")));
                }
                out.switches.push(name.to_owned());
            } else {
                return Err(Fail::Usage(format!("unknown flag `--{}`", printable(name))));
            }
        } else if arg.starts_with('-') && arg.len() > 1 {
            return Err(Fail::Usage(format!("unknown flag `{}`", printable(arg))));
        } else {
            out.positionals.push(arg.to_owned());
        }
        index += 1;
    }
    Ok(out)
}

fn required_path(scanned: &Scanned, name: &str) -> Result<PathBuf, Fail> {
    match optional_path(scanned, name)? {
        Some(path) => Ok(path),
        None => Err(Fail::Usage(format!("--{name} is required"))),
    }
}

fn optional_path(scanned: &Scanned, name: &str) -> Result<Option<PathBuf>, Fail> {
    match scanned.one(name)? {
        Some("") => Err(Fail::Usage(format!("--{name} needs a path"))),
        Some(value) => Ok(Some(PathBuf::from(value))),
        None => Ok(None),
    }
}

fn parse_count(text: &str, name: &str) -> Result<usize, Fail> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Fail::Usage(format!("--{name} must be a whole number")));
    }
    text.parse()
        .map_err(|_| Fail::Usage(format!("--{name} is too large")))
}

/// A byte size: digits, optionally followed by `K`, `M`, `G`, or `T`
/// (powers of 1024). Zero is refused.
fn parse_size(text: &str, name: &str) -> Result<u64, Fail> {
    let (digits, shift) = match text.as_bytes().last() {
        Some(b'K' | b'k') => (&text[..text.len() - 1], 10),
        Some(b'M' | b'm') => (&text[..text.len() - 1], 20),
        Some(b'G' | b'g') => (&text[..text.len() - 1], 30),
        Some(b'T' | b't') => (&text[..text.len() - 1], 40),
        _ => (text, 0),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Fail::Usage(format!(
            "--{name} must be a whole number of bytes, optionally followed by K, M, G, or T"
        )));
    }
    let too_large = || Fail::Usage(format!("--{name} is too large"));
    let value: u64 = digits.parse().map_err(|_| too_large())?;
    let value = value.checked_mul(1u64 << shift).ok_or_else(too_large)?;
    if value == 0 {
        return Err(Fail::Usage(format!("--{name} must be at least 1 byte")));
    }
    Ok(value)
}

fn parse_max_input(scanned: &Scanned, default: u64) -> Result<u64, Fail> {
    match scanned.one("max-input-bytes")? {
        Some(text) => parse_size(text, "max-input-bytes"),
        None => Ok(default),
    }
}

fn parse_threads(scanned: &Scanned) -> Result<usize, Fail> {
    let threads = match scanned.one("threads")? {
        Some(text) => parse_count(text, "threads")?,
        None => 0,
    };
    if threads > MAX_THREADS {
        return Err(Fail::Usage(format!(
            "--threads must be at most {MAX_THREADS} (0 uses every core)"
        )));
    }
    Ok(threads)
}

fn parse_hidden(scanned: &Scanned) -> Result<HiddenPolicy, Fail> {
    match scanned.one("hidden")? {
        Some(name) => HiddenPolicy::from_name(name).ok_or_else(|| {
            Fail::Usage(format!(
                "--hidden must be reject, strip, or allow, not `{}`",
                printable(name)
            ))
        }),
        None => Ok(HiddenPolicy::Reject),
    }
}

fn parse_pretokenizer(name: &str) -> Result<Pretokenizer, Fail> {
    Pretokenizer::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = Pretokenizer::ALL.iter().map(|kind| kind.name()).collect();
        Fail::Usage(format!(
            "unknown pretokenizer `{}`; choose one of {}",
            printable(name),
            names.join(", ")
        ))
    })
}

fn parse_vocab_size(scanned: &Scanned) -> Result<usize, Fail> {
    parse_count(
        scanned
            .one("vocab-size")?
            .ok_or_else(|| Fail::Usage("--vocab-size is required".to_owned()))?,
        "vocab-size",
    )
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
            "max-input-bytes",
        ],
        &["subword-only", "fold-spaces", "force"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    let vocab_size = parse_vocab_size(&scanned)?;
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
        force: scanned.has("force"),
        vocab_size,
        output,
        specials: non_empty_all(&scanned, "special")?,
        files: scanned.files()?,
        transition,
        hidden: parse_hidden(&scanned)?,
        fold_spaces: scanned.has("fold-spaces"),
        threads: parse_threads(&scanned)?,
        max_input_bytes: parse_max_input(&scanned, DEFAULT_MAX_CORPUS_BYTES)?,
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
            "max-input-bytes",
        ],
        &["no-unk", "fold-spaces", "force"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    let vocab_size = parse_vocab_size(&scanned)?;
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
        force: scanned.has("force"),
        vocab_size,
        output: required_path(&scanned, "output")?,
        specials: non_empty_all(&scanned, "special")?,
        files: scanned.files()?,
        unk,
        hidden: parse_hidden(&scanned)?,
        fold_spaces: scanned.has("fold-spaces"),
        threads: parse_threads(&scanned)?,
        max_input_bytes: parse_max_input(&scanned, DEFAULT_MAX_CORPUS_BYTES)?,
    }))
}

fn parse_encode(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(
        args,
        &[
            "model",
            "text",
            "file",
            "batch",
            "threads",
            "max-input-bytes",
        ],
        &["trust-model-security"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    let model = required_path(&scanned, "model")?;
    one_input(&scanned, &["text", "file", "batch"])?;
    let input = if let Some(text) = scanned.one("text")? {
        EncodeInput::Text(text.to_owned())
    } else if let Some(path) = optional_path(&scanned, "file")? {
        EncodeInput::File(path)
    } else if let Some(path) = optional_path(&scanned, "batch")? {
        EncodeInput::Batch(path)
    } else {
        EncodeInput::Stdin
    };
    Ok(Command::Encode(EncodeArgs {
        model,
        input,
        threads: parse_threads(&scanned)?,
        max_input_bytes: parse_max_input(&scanned, DEFAULT_MAX_INPUT_BYTES)?,
        trust_model_security: scanned.has("trust-model-security"),
    }))
}

fn parse_decode(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(
        args,
        &["model", "ids", "file", "max-input-bytes", "check-hidden"],
        &["raw"],
    )?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    let model = required_path(&scanned, "model")?;
    one_input(&scanned, &["ids", "file"])?;
    let input = if let Some(ids) = scanned.one("ids")? {
        DecodeInput::Ids(ids.to_owned())
    } else if let Some(path) = optional_path(&scanned, "file")? {
        DecodeInput::File(path)
    } else {
        DecodeInput::Stdin
    };
    let check_hidden = match scanned.one("check-hidden")? {
        None => None,
        Some("reject") => Some(HiddenPolicy::Reject),
        Some("strip") => Some(HiddenPolicy::Strip),
        Some("allow") => {
            return Err(Fail::Usage(
                "--check-hidden allow does nothing; omit --check-hidden, or use reject or strip"
                    .to_owned(),
            ));
        }
        Some(name) => {
            return Err(Fail::Usage(format!(
                "--check-hidden must be reject or strip, not `{}`",
                printable(name)
            )));
        }
    };
    Ok(Command::Decode(DecodeArgs {
        model,
        input,
        raw: scanned.has("raw"),
        check_hidden,
        max_input_bytes: parse_max_input(&scanned, DEFAULT_MAX_INPUT_BYTES)?,
    }))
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
        &["force"],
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
        let (text, id) = raw.rsplit_once('=').ok_or_else(|| {
            Fail::Usage(format!("--special `{}` must be TEXT=ID", printable(raw)))
        })?;
        if text.is_empty() {
            return Err(Fail::Usage("--special needs text before `=`".to_owned()));
        }
        let id = u32::try_from(parse_count(id, "special")?)
            .map_err(|_| Fail::Usage("--special id is too large".to_owned()))?;
        specials.push((text.to_owned(), id));
    }
    let format = match (format, pretokenizer) {
        (Format::Tiktoken, Some(pretokenizer)) => ImportFormat::Tiktoken {
            pretokenizer,
            specials,
        },
        (Format::Tiktoken, None) => {
            return Err(Fail::Usage(
                "--pretokenizer is required for tiktoken files".to_owned(),
            ));
        }
    };
    Ok(Command::Import(ImportArgs {
        force: scanned.has("force"),
        format,
        input: required_path(&scanned, "input")?,
        output: required_path(&scanned, "output")?,
    }))
}

fn parse_export(args: &[String]) -> Result<Command, Fail> {
    let scanned = scan(args, &["format", "model", "output"], &["force"])?;
    if scanned.has("help") {
        return Ok(Command::Help);
    }
    scanned.reject_positionals()?;
    Ok(Command::Export(ExportArgs {
        force: scanned.has("force"),
        format: parse_format(&scanned)?,
        model: required_path(&scanned, "model")?,
        output: required_path(&scanned, "output")?,
    }))
}

fn parse_format(scanned: &Scanned) -> Result<Format, Fail> {
    match scanned.one("format")? {
        Some("tiktoken") => Ok(Format::Tiktoken),
        Some(other) => Err(Fail::Usage(format!(
            "--format must be tiktoken, not `{}`",
            printable(other)
        ))),
        None => Err(Fail::Usage("--format is required".to_owned())),
    }
}

/// At most one of the named input flags may be given.
fn one_input(scanned: &Scanned, names: &[&str]) -> Result<(), Fail> {
    let mut given = 0usize;
    for &name in names {
        if scanned.one(name)?.is_some() {
            given += 1;
        }
    }
    if given > 1 {
        return Err(Fail::Usage(format!(
            "choose only one of {}",
            names
                .iter()
                .map(|n| format!("--{n}"))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Ok(())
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

/// `text` with control and hidden characters escaped, cut to a short preview,
/// so an argument echoed in an error cannot drive the terminal.
fn printable(text: &str) -> String {
    let escaped = maplebpe_core::error::preview(text);
    escaped
        .strip_prefix('"')
        .and_then(|rest| rest.rsplit_once('"'))
        .map_or_else(|| escaped.clone(), |(inner, tail)| format!("{inner}{tail}"))
}

#[cfg(test)]
mod tests {
    use super::{Command, DecodeInput, EncodeInput, Fail, ImportFormat, parse};

    fn args(text: &[&str]) -> Vec<String> {
        text.iter().map(|s| (*s).to_owned()).collect()
    }

    fn usage_error(text: &[&str]) -> String {
        match parse(&args(text)) {
            Err(Fail::Usage(message)) => message,
            other => panic!("expected a usage error for {text:?}, got {other:?}"),
        }
    }

    #[test]
    fn train_requires_vocab_size_and_output() {
        assert!(usage_error(&["train", "--output", "x.kdl"]).contains("vocab-size"));
    }

    #[test]
    fn repeated_single_flags_are_rejected() {
        usage_error(&[
            "train",
            "--vocab-size",
            "300",
            "--vocab-size",
            "400",
            "--output",
            "m.kdl",
        ]);
    }

    #[test]
    fn unknown_flags_are_rejected_not_ignored() {
        assert!(usage_error(&["encode", "--model", "m.kdl", "--bogus"]).contains("--bogus"));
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
        let message = usage_error(&[
            "import",
            "--format",
            "tiktoken",
            "--input",
            "v.tiktoken",
            "--output",
            "m.kdl",
        ]);
        assert!(message.contains("pretokenizer"));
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
        let ImportFormat::Tiktoken { specials, .. } = import.format;
        assert_eq!(specials, vec![("a=b".to_owned(), 100257)]);
    }

    #[test]
    fn help_is_available_everywhere_but_takes_no_arguments() {
        assert!(matches!(
            parse(&args(&["train", "--help"])).unwrap(),
            Command::Help
        ));
        assert!(matches!(parse(&args(&[])).unwrap(), Command::Help));
        assert!(matches!(parse(&args(&["help"])).unwrap(), Command::Help));
        assert!(usage_error(&["help", "--bogus"]).contains("--bogus"));
        assert!(usage_error(&["--help", "train"]).contains("train"));
    }

    #[test]
    fn switches_take_no_value_and_appear_once() {
        assert!(
            usage_error(&["vocab", "--model", "m.kdl", "--all=true"])
                .contains("does not take a value")
        );
        assert!(usage_error(&["vocab", "--model", "m.kdl", "--all", "--all"]).contains("twice"));
    }

    #[test]
    fn empty_paths_are_usage_errors() {
        assert!(usage_error(&["encode", "--model", "m.kdl", "--file", ""]).contains("--file"));
        assert!(usage_error(&["encode", "--model", "m.kdl", "--batch", ""]).contains("--batch"));
        assert!(usage_error(&["decode", "--model", "m.kdl", "--file", ""]).contains("--file"));
        usage_error(&["train", "--vocab-size", "300", "--output", "m.kdl", ""]);
    }

    #[test]
    fn inputs_are_exclusive_and_typed_per_command() {
        usage_error(&["encode", "--model", "m", "--text", "a", "--file", "f"]);
        usage_error(&["decode", "--model", "m", "--ids", "1", "--file", "f"]);
        usage_error(&["decode", "--model", "m", "--text", "a"]);
        usage_error(&["encode", "--model", "m", "--ids", "1"]);
        let Command::Encode(encode) =
            parse(&args(&["encode", "--model", "m", "--batch", "b"])).unwrap()
        else {
            panic!("expected encode");
        };
        assert!(matches!(encode.input, EncodeInput::Batch(_)));
        let Command::Decode(decode) = parse(&args(&["decode", "--model", "m"])).unwrap() else {
            panic!("expected decode");
        };
        assert!(matches!(decode.input, DecodeInput::Stdin));
    }

    #[test]
    fn sizes_accept_binary_suffixes_and_refuse_zero_and_overflow() {
        let Command::Encode(encode) = parse(&args(&[
            "encode",
            "--model",
            "m",
            "--max-input-bytes",
            "3M",
        ]))
        .unwrap() else {
            panic!("expected encode");
        };
        assert_eq!(encode.max_input_bytes, 3 << 20);
        for bad in [
            "0",
            "0K",
            "",
            "K",
            "12Q",
            "-1",
            "99999999999999999999",
            "16777216T",
        ] {
            usage_error(&["encode", "--model", "m", "--max-input-bytes", bad]);
        }
    }

    #[test]
    fn echoed_arguments_are_escaped() {
        let message = usage_error(&["\u{1b}[31mred"]);
        assert!(!message.contains('\u{1b}'), "{message}");
    }
}
