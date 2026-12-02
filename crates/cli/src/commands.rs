//! Runs parsed commands on Tokio (for concurrent async I/O) and Rayon (for
//! parallel CPU tokenization and training).

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use tokio::io::AsyncReadExt;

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
pub async fn run(command: Command) -> Result<(), Fail> {
    match command {
        Command::Help => {
            print!("{}", crate::args::USAGE);
            Ok(())
        }
        Command::Train(args) => train(args).await,
        Command::CharTrain(args) => char_train(args).await,
        Command::Encode(args) => encode(args).await,
        Command::Decode(args) => decode(args).await,
        Command::Vocab(args) => vocab(args).await,
        Command::Import(args) => import(args).await,
        Command::Export(args) => export(args).await,
    }
}

async fn train(args: TrainArgs) -> Result<(), Fail> {
    let text = read_corpus(&args.files).await?;
    let TrainArgs {
        vocab_size,
        output,
        specials,
        transition,
        hidden,
        threads,
        ..
    } = args;

    let trained = blocking(move || {
        let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let config = BpeConfig {
            vocab_size,
            special_tokens: &special_refs,
            transition,
            hidden,
            threads,
        };
        Bpe::train_with(&text, &config)
    })
    .await?;

    tok_formats::save_bpe_async(&output, &trained.model).await?;
    report_bpe(&trained, &output);
    Ok(())
}

async fn char_train(args: CharTrainArgs) -> Result<(), Fail> {
    let text = read_corpus(&args.files).await?;
    let CharTrainArgs {
        vocab_size,
        output,
        specials,
        unk,
        hidden,
        threads,
        ..
    } = args;

    let model = blocking(move || {
        let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let unk_str = match &unk {
            Unk::Default => Some(tok_char::DEFAULT_UNK),
            Unk::Text(value) => Some(value.as_str()),
            Unk::Off => None,
        };
        let config = CharConfig {
            vocab_size,
            special_tokens: &special_refs,
            unk: unk_str,
            hidden,
            threads,
        };
        CharTokenizer::train(&text, &config)
    })
    .await?;

    tok_formats::save_char_async(&output, &model).await?;
    eprintln!(
        "vocab size {}\nspecials {}\nunknown token {}\nwrote {}",
        model.vocab_size(),
        model.special_tokens().len(),
        model.unk_text().unwrap_or("none"),
        output.display()
    );
    Ok(())
}

async fn encode(args: EncodeArgs) -> Result<(), Fail> {
    match args.input {
        Input::Batch(path) => encode_batch(&args.model, &path).await,
        Input::Ids(_) => Err(Fail::Usage("encode does not take --ids".to_owned())),
        Input::File(path) => {
            let (loaded, text) = tokio::try_join!(load_model(&args.model), read_text(&path))?;
            let ids = encode_loaded(loaded, text).await?;
            write_single_line(&ids)
        }
        Input::Stdin => {
            let (loaded, text) = tokio::try_join!(load_model(&args.model), read_stdin_text())?;
            let ids = encode_loaded(loaded, text).await?;
            write_single_line(&ids)
        }
        Input::Text(text) => {
            let loaded = load_model(&args.model).await?;
            let ids = encode_loaded(loaded, text).await?;
            write_single_line(&ids)
        }
    }
}

async fn encode_loaded(loaded: Loaded, text: String) -> Result<Vec<u32>, Fail> {
    blocking(move || match loaded {
        Loaded::Bpe(model) => model.encode_parallel(&text, 0),
        Loaded::Char(model) => model.encode(&text),
    })
    .await
}

/// Encode each line of `path` separately across Rayon workers while overlapping
/// model load with input reading on Tokio. Output order follows the input.
async fn encode_batch(model_path: &Path, path: &Path) -> Result<(), Fail> {
    let (loaded, text) = tokio::try_join!(load_model(model_path), read_text(path))?;
    let results = blocking(move || {
        let lines: Vec<&str> = text.lines().collect();
        Ok(as_tokenizer(&loaded).encode_batch(&lines, 0))
    })
    .await?;

    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(64 * 1024, stdout.lock());
    for (number, result) in results.into_iter().enumerate() {
        let ids = result
            .map_err(|error| Fail::Failed(Error::Model(format!("line {}: {error}", number + 1))))?;
        write_ids(&mut out, &ids)?;
    }
    out.flush()?;
    Ok(())
}

async fn decode(args: DecodeArgs) -> Result<(), Fail> {
    let (loaded, raw) = match args.input {
        Input::Stdin => tokio::try_join!(load_model(&args.model), read_stdin_text())?,
        Input::Ids(text) => (load_model(&args.model).await?, text),
        Input::File(path) => tokio::try_join!(load_model(&args.model), read_text(&path))?,
        Input::Text(_) | Input::Batch(_) => {
            return Err(Fail::Usage("decode takes --ids or --file".to_owned()));
        }
    };
    let ids = parse_ids(&raw)?;
    let bytes = blocking(move || as_tokenizer(&loaded).decode(&ids)).await?;
    let mut out = std::io::stdout().lock();
    out.write_all(&bytes)?;
    out.flush()?;
    Ok(())
}

async fn vocab(args: VocabArgs) -> Result<(), Fail> {
    let loaded = load_model(&args.model).await?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(64 * 1024, stdout.lock());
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
    out.flush()?;
    Ok(())
}

async fn import(args: ImportArgs) -> Result<(), Fail> {
    let text = tok_formats::read_model_file_async(&args.input).await?;
    let ImportArgs {
        format,
        output,
        pretokenizer,
        specials,
        ..
    } = args;

    let model = match format {
        Format::Hf => blocking(move || tok_formats::hf::import(&text)).await?,
        Format::Tiktoken => {
            let pretokenizer =
                pretokenizer.ok_or_else(|| Fail::Usage("--pretokenizer is required".to_owned()))?;
            let specials: Vec<tok_core::SpecialToken> = specials
                .into_iter()
                .map(|(content, id)| tok_core::SpecialToken { id, content })
                .collect();
            blocking(move || tok_formats::tiktoken::import(&text, pretokenizer, specials)).await?
        }
    };
    tok_formats::save_bpe_async(&output, &model).await?;
    report_bpe_model(&model, &output);
    Ok(())
}

async fn export(args: ExportArgs) -> Result<(), Fail> {
    let loaded = load_model(&args.model).await?;
    let Loaded::Bpe(model) = loaded else {
        return Err(Fail::Usage(
            "only byte-level BPE models can be exported".to_owned(),
        ));
    };
    let format = args.format;
    let output = args.output;
    let pretokenizer_name = model.pretokenizer().name();
    let special_count = model.special_tokens().len();

    let text = blocking(move || match format {
        Format::Hf => tok_formats::hf::export(&model),
        Format::Tiktoken => tok_formats::tiktoken::export(&model),
    })
    .await?;

    if format == Format::Tiktoken {
        eprintln!(
            "note: tiktoken files hold no pretokenizer or specials; record `{pretokenizer_name}` and {special_count} special token(s) separately"
        );
    }
    tok_formats::atomic_write_async(&output, &text).await?;
    eprintln!("wrote {}", output.display());
    Ok(())
}

async fn load_model(path: &Path) -> Result<Loaded, Fail> {
    Ok(tok_formats::load_async(path).await?)
}

async fn blocking<T, F>(job: F) -> Result<T, Fail>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, Error> + Send + 'static,
{
    let outcome = tokio::task::spawn_blocking(job)
        .await
        .map_err(|_| Fail::Failed(Error::Internal("worker task panicked")))?;
    Ok(outcome?)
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

/// Read training files concurrently on Tokio, or stdin when none are given.
/// Files are joined with a newline in argument order.
async fn read_corpus(files: &[PathBuf]) -> Result<String, Fail> {
    if files.is_empty() {
        return read_stdin_text().await;
    }
    let parts = tok_formats::read_files_concurrently(files, u64::MAX).await?;
    let total_len: usize = parts.iter().map(String::len).sum::<usize>() + parts.len();
    let mut combined = String::with_capacity(total_len);
    for (index, part) in parts.into_iter().enumerate() {
        if index > 0 {
            combined.push('\n');
        }
        combined.push_str(&part);
    }
    Ok(combined)
}

async fn read_text(path: &Path) -> Result<String, Fail> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|source| Fail::Failed(io_at(path, source)))?;
    String::from_utf8(bytes).map_err(|_| {
        Fail::Failed(Error::Model(format!(
            "{} is not valid UTF-8",
            path.display()
        )))
    })
}

async fn read_stdin_text() -> Result<String, Fail> {
    let mut buf = Vec::new();
    tokio::io::stdin().read_to_end(&mut buf).await?;
    String::from_utf8(buf)
        .map_err(|_| Fail::Failed(Error::Model("stdin is not valid UTF-8".to_owned())))
}

fn write_single_line(ids: &[u32]) -> Result<(), Fail> {
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(64 * 1024, stdout.lock());
    write_ids(&mut out, ids)?;
    out.flush()?;
    Ok(())
}

fn write_ids(out: &mut impl Write, ids: &[u32]) -> Result<(), Fail> {
    let mut digits = [0u8; 10];
    for (index, &id) in ids.iter().enumerate() {
        if index > 0 {
            out.write_all(b" ")?;
        }
        out.write_all(format_u32(id, &mut digits))?;
    }
    out.write_all(b"\n")?;
    Ok(())
}

#[inline]
fn format_u32(mut value: u32, buf: &mut [u8; 10]) -> &[u8] {
    if value == 0 {
        buf[9] = b'0';
        return &buf[9..];
    }
    let mut pos = 10;
    while value > 0 {
        pos -= 1;
        buf[pos] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    &buf[pos..]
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
