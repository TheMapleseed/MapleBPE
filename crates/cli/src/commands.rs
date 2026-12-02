//! Runs parsed commands.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use tok_bpe::{Bpe, Config as BpeConfig, Training};
use tok_char::{CharTokenizer, Config as CharConfig};
use tok_core::error::io_at;
use tok_core::{Error, Tokenizer};
use tok_formats::Loaded;

use crate::args::{
    CharTrainArgs, Command, DecodeArgs, EncodeArgs, ExportArgs, Fail, Format, ImportArgs, Input,
    TrainArgs, Unk, VocabArgs,
};

/// Execute `command`.
pub fn run(command: Command) -> Result<(), Fail> {
    match command {
        Command::Help => {
            print!("{}", crate::args::USAGE);
            Ok(())
        }
        Command::Train(args) => train(args),
        Command::CharTrain(args) => char_train(args),
        Command::Encode(args) => encode(args),
        Command::Decode(args) => decode(args),
        Command::Vocab(args) => vocab(args),
        Command::Import(args) => import(args),
        Command::Export(args) => export(args),
    }
}

fn train(args: TrainArgs) -> Result<(), Fail> {
    let text = read_corpus(&args.files)?;
    let specials: Vec<&str> = args.specials.iter().map(String::as_str).collect();
    let config = BpeConfig {
        vocab_size: args.vocab_size,
        special_tokens: &specials,
        transition: args.transition,
        hidden: args.hidden,
        threads: args.threads,
    };
    let trained = Bpe::train_with(&text, &config)?;
    tok_formats::save_bpe(&args.output, &trained.model)?;
    report_bpe(&trained, &args.output);
    Ok(())
}

fn char_train(args: CharTrainArgs) -> Result<(), Fail> {
    let text = read_corpus(&args.files)?;
    let specials: Vec<&str> = args.specials.iter().map(String::as_str).collect();
    let unk = match &args.unk {
        Unk::Default => Some(tok_char::DEFAULT_UNK),
        Unk::Text(text) => Some(text.as_str()),
        Unk::Off => None,
    };
    let config = CharConfig {
        vocab_size: args.vocab_size,
        special_tokens: &specials,
        unk,
        hidden: args.hidden,
        threads: args.threads,
    };
    let model = CharTokenizer::train(&text, &config)?;
    tok_formats::save_char(&args.output, &model)?;
    eprintln!(
        "vocab size {}\nspecials {}\nunknown token {}\nwrote {}",
        model.vocab_size(),
        model.special_tokens().len(),
        model.unk_text().unwrap_or("none"),
        args.output.display()
    );
    Ok(())
}

fn encode(args: EncodeArgs) -> Result<(), Fail> {
    let loaded = tok_formats::load(&args.model)?;
    let tokenizer = as_tokenizer(&loaded);
    let text = match args.input {
        Input::Batch(path) => return encode_batch(tokenizer, &path),
        Input::Stdin => read_stdin_text()?,
        Input::Text(text) => text,
        Input::File(path) => read_text(&path)?,
        Input::Ids(_) => {
            return Err(Fail::Usage("encode does not take --ids".to_owned()));
        }
    };
    let ids = tokenizer.encode(&text)?;
    let mut out = std::io::stdout().lock();
    write_ids(&mut out, &ids)?;
    out.flush()?;
    Ok(())
}

/// Encode each line of `path` separately, across worker threads. Output
/// order follows the input.
fn encode_batch(tokenizer: &dyn Tokenizer, path: &Path) -> Result<(), Fail> {
    let text = read_text(path)?;
    let lines: Vec<&str> = text.lines().collect();
    let results = tokenizer.encode_batch(&lines, 0);
    let mut out = std::io::stdout().lock();
    for (number, result) in results.into_iter().enumerate() {
        let ids = result
            .map_err(|error| Fail::Failed(Error::Model(format!("line {}: {error}", number + 1))))?;
        write_ids(&mut out, &ids)?;
    }
    out.flush()?;
    Ok(())
}

fn decode(args: DecodeArgs) -> Result<(), Fail> {
    let loaded = tok_formats::load(&args.model)?;
    let raw = match args.input {
        Input::Stdin => read_stdin_text()?,
        Input::Ids(text) => text,
        Input::File(path) => read_text(&path)?,
        Input::Text(_) | Input::Batch(_) => {
            return Err(Fail::Usage("decode takes --ids or --file".to_owned()));
        }
    };
    let ids = parse_ids(&raw)?;
    let bytes = as_tokenizer(&loaded).decode(&ids)?;
    let mut out = std::io::stdout().lock();
    out.write_all(&bytes)?;
    out.flush()?;
    Ok(())
}

fn vocab(args: VocabArgs) -> Result<(), Fail> {
    let loaded = tok_formats::load(&args.model)?;
    let mut out = std::io::stdout().lock();
    match &loaded {
        Loaded::Bpe(model) => {
            writeln!(
                out,
                "kind bpe\nvocab size {}\nmerges {}\nspecials {}\npretokenizer {}\nhidden {}\nparse-specials {}",
                model.vocab_size(),
                model.merges().len(),
                model.special_tokens().len(),
                model.pretokenizer().name(),
                model.security().hidden.name(),
                model.security().parse_specials,
            )?;
            write_specials(&mut out, model.special_tokens())?;
            if args.all {
                writeln!(out, "\n# tokens")?;
                for (id, bytes) in model.tokens() {
                    writeln!(out, "{id:>8}  {}", display_token(bytes))?;
                }
            }
            if !model.merges().is_empty() {
                writeln!(out, "\n# merges")?;
                for merge in model.merges() {
                    let bytes = model.token_bytes(merge.id).unwrap_or(&[]);
                    writeln!(
                        out,
                        "{:>8}  {}  <=  {} {}",
                        merge.id,
                        display_token(bytes),
                        merge.left,
                        merge.right
                    )?;
                }
            }
        }
        Loaded::Char(model) => {
            writeln!(
                out,
                "kind char\nvocab size {}\nspecials {}\nunknown token {}\nhidden {}\nparse-specials {}",
                model.vocab_size(),
                model.special_tokens().len(),
                model
                    .unk_text()
                    .map_or_else(|| "none".to_owned(), display_plain),
                model.security().hidden.name(),
                model.security().parse_specials,
            )?;
            write_specials(&mut out, model.special_tokens())?;
            if args.all {
                writeln!(out, "\n# characters")?;
                for (id, ch) in model.characters() {
                    writeln!(out, "{id:>8}  {}", display_plain(&ch.to_string()))?;
                }
            }
        }
    }
    Ok(())
}

fn import(args: ImportArgs) -> Result<(), Fail> {
    let text = tok_formats::read_model_file(&args.input)?;
    let model = match args.format {
        Format::Hf => tok_formats::hf::import(&text)?,
        Format::Tiktoken => {
            let pretokenizer = args
                .pretokenizer
                .ok_or_else(|| Fail::Usage("--pretokenizer is required".to_owned()))?;
            let specials = args
                .specials
                .into_iter()
                .map(|(content, id)| tok_core::SpecialToken { id, content })
                .collect();
            tok_formats::tiktoken::import(&text, pretokenizer, specials)?
        }
    };
    tok_formats::save_bpe(&args.output, &model)?;
    report_bpe_model(&model, &args.output);
    Ok(())
}

fn export(args: ExportArgs) -> Result<(), Fail> {
    let loaded = tok_formats::load(&args.model)?;
    let Loaded::Bpe(model) = loaded else {
        return Err(Fail::Usage(
            "only byte-level BPE models can be exported".to_owned(),
        ));
    };
    let text = match args.format {
        Format::Hf => tok_formats::hf::export(&model)?,
        Format::Tiktoken => {
            let text = tok_formats::tiktoken::export(&model)?;
            eprintln!(
                "note: tiktoken files hold no pretokenizer or specials; record `{}` and {} special token(s) separately",
                model.pretokenizer().name(),
                model.special_tokens().len()
            );
            text
        }
    };
    tok_formats::atomic_write(&args.output, &text)?;
    eprintln!("wrote {}", args.output.display());
    Ok(())
}

fn as_tokenizer(loaded: &Loaded) -> &dyn Tokenizer {
    match loaded {
        Loaded::Bpe(model) => model.as_ref(),
        Loaded::Char(model) => model,
    }
}

fn report_bpe(trained: &Training, output: &Path) {
    eprintln!("stopped: {}", trained.stop);
    report_bpe_model(&trained.model, output);
}

fn report_bpe_model(model: &Bpe, output: &Path) {
    eprintln!(
        "vocab size {}\nmerges {}\nspecials {}\npretokenizer {}\nwrote {}",
        model.vocab_size(),
        model.merges().len(),
        model.special_tokens().len(),
        model.pretokenizer().name(),
        output.display()
    );
}

fn write_specials(out: &mut impl Write, specials: &[tok_core::SpecialToken]) -> Result<(), Fail> {
    writeln!(out, "\n# specials")?;
    for special in specials {
        writeln!(
            out,
            "{:>8}  {}",
            special.id,
            display_plain(&special.content)
        )?;
    }
    Ok(())
}

/// Read training files, or stdin when there are none. Files are joined with
/// a newline between them.
fn read_corpus(files: &[PathBuf]) -> Result<String, Fail> {
    if files.is_empty() {
        return read_stdin_text();
    }
    let mut combined = String::new();
    for (index, path) in files.iter().enumerate() {
        if index > 0 {
            combined.push('\n');
        }
        combined.push_str(&read_text(path)?);
    }
    Ok(combined)
}

fn read_text(path: &Path) -> Result<String, Fail> {
    let bytes = std::fs::read(path).map_err(|source| Fail::Failed(io_at(path, source)))?;
    String::from_utf8(bytes).map_err(|_| {
        Fail::Failed(Error::Model(format!(
            "{} is not valid UTF-8",
            path.display()
        )))
    })
}

fn read_stdin_text() -> Result<String, Fail> {
    let mut buf = Vec::new();
    std::io::stdin().read_to_end(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|_| Fail::Failed(Error::Model("stdin is not valid UTF-8".to_owned())))
}

fn write_ids(out: &mut impl Write, ids: &[u32]) -> Result<(), Fail> {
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

/// Show bytes as a quoted string when they are printable UTF-8, else as hex.
fn display_token(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => display_plain(text),
        Err(_) => bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Quote `text`, escaping control characters so output cannot be spoofed by
/// hidden or terminal-control characters.
fn display_plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other if other.is_control() || tok_core::hidden::is_hidden(other) => {
                out.push_str(&format!("\\u{{{:x}}}", u32::from(other)));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
