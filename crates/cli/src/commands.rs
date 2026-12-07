//! Runs parsed commands on Tokio (for concurrent async I/O) and Rayon (for
//! parallel CPU tokenization and training, on every core by default).

use std::io::{BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};

use maplebpe_bpe::{Bpe, Config as BpeConfig, Training};
use maplebpe_char::{CharTokenizer, Config as CharConfig};
use maplebpe_core::error::{display_path, io_at, preview};
use maplebpe_core::{Error, Security, Tokenizer};
use maplebpe_formats::{Existing, Loaded};

use crate::args::{
    CharTrainArgs, Command, DecodeArgs, DecodeInput, EncodeArgs, EncodeInput, ExportArgs, Fail,
    Format, ImportArgs, ImportFormat, TrainArgs, Unk, VocabArgs,
};

/// Capacity of the buffered stdout writer.
const OUTPUT_BUFFER_BYTES: usize = 64 * 1024;

/// Execute `command`.
pub async fn run(command: Command) -> Result<(), Fail> {
    match command {
        Command::Help => write_stdout(crate::args::USAGE.as_bytes()),
        Command::Train(args) => train(args).await,
        Command::CharTrain(args) => char_train(args).await,
        Command::Encode(args) => encode(args).await,
        Command::Decode(args) => decode(args).await,
        Command::Vocab(args) => vocab(args).await,
        Command::Import(args) => import(args).await,
        Command::Export(args) => export(args).await,
    }
}

/// Print a status line on stderr. A closed stderr has nowhere to report to,
/// so write errors are ignored rather than turned into a panic.
pub fn status(message: &str) {
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(message.as_bytes());
    let _ = err.write_all(b"\n");
    let _ = err.flush();
}

async fn train(args: TrainArgs) -> Result<(), Fail> {
    let TrainArgs {
        force,
        vocab_size,
        output,
        specials,
        files,
        transition,
        hidden,
        fold_spaces,
        threads,
        max_input_bytes,
    } = args;
    check_output(&output, &files, force).await?;
    let text = read_corpus(&files, max_input_bytes).await?;

    let trained = blocking(move || {
        let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let config = BpeConfig {
            vocab_size,
            special_tokens: &special_refs,
            transition,
            hidden,
            fold_spaces,
            threads,
        };
        Bpe::train_with(&text, &config)
    })
    .await?;

    maplebpe_formats::save_bpe_with_async(&output, &trained.model, existing(force)).await?;
    report_bpe(&trained, &output);
    Ok(())
}

async fn char_train(args: CharTrainArgs) -> Result<(), Fail> {
    let CharTrainArgs {
        force,
        vocab_size,
        output,
        specials,
        files,
        unk,
        hidden,
        fold_spaces,
        threads,
        max_input_bytes,
    } = args;
    check_output(&output, &files, force).await?;
    let text = read_corpus(&files, max_input_bytes).await?;

    let model = blocking(move || {
        let special_refs: Vec<&str> = specials.iter().map(String::as_str).collect();
        let unk_str = match &unk {
            Unk::Default => Some(maplebpe_char::DEFAULT_UNK),
            Unk::Text(value) => Some(value.as_str()),
            Unk::Off => None,
        };
        let config = CharConfig {
            vocab_size,
            special_tokens: &special_refs,
            unk: unk_str,
            hidden,
            fold_spaces,
            threads,
        };
        CharTokenizer::train(&text, &config)
    })
    .await?;

    maplebpe_formats::save_char_with_async(&output, &model, existing(force)).await?;
    status(&format!(
        "vocab size {}\nspecials {}\nunknown token {}\nwrote {}",
        model.vocab_size(),
        model.special_tokens().len(),
        model
            .unk_text()
            .map_or_else(|| "none".to_owned(), display_plain),
        display_path(&output)
    ));
    Ok(())
}

async fn encode(args: EncodeArgs) -> Result<(), Fail> {
    let EncodeArgs {
        model,
        input,
        threads,
        max_input_bytes: max,
        trust_model_security: trust,
    } = args;
    let (loaded, text, batch) = match input {
        EncodeInput::Batch(path) => {
            let (loaded, text) = tokio::try_join!(load_model(&model), read_text(&path, max))?;
            (loaded, text, true)
        }
        EncodeInput::File(path) => {
            let (loaded, text) = tokio::try_join!(load_model(&model), read_text(&path, max))?;
            (loaded, text, false)
        }
        EncodeInput::Stdin => {
            let (loaded, text) = tokio::try_join!(load_model(&model), read_stdin_text(max))?;
            (loaded, text, false)
        }
        EncodeInput::Text(text) => {
            check_length(text.len(), max, "--text")?;
            (load_model(&model).await?, text, false)
        }
    };
    check_model_security(&model, security_of(&loaded), trust)?;
    if batch {
        encode_batch(loaded, text, threads).await
    } else {
        let ids = blocking(move || match loaded {
            Loaded::Bpe(model) => model.encode_parallel(&text, threads),
            Loaded::Char(model) => model.encode_parallel(&text, threads),
        })
        .await?;
        write_single_line(&ids)
    }
}

/// Model files are untrusted input. One that relaxes the default security
/// (hidden characters allowed or stripped, special tokens parsed) changes how
/// untrusted text is encoded, so it is used only when the caller says so.
fn check_model_security(path: &Path, security: Security, trust: bool) -> Result<(), Fail> {
    if trust || !security.relaxes_defaults() {
        return Ok(());
    }
    Err(Fail::Failed(Error::Unsupported(format!(
        "{} relaxes the default security (hidden {}, parse-specials {}); pass \
         --trust-model-security if you trust this model file",
        display_path(path),
        security.hidden.name(),
        security.parse_specials
    ))))
}

/// Encode each line separately across Rayon workers. Every line is checked
/// before anything is written, so a failure leaves stdout empty. Output order
/// follows the input.
async fn encode_batch(loaded: Loaded, text: String, threads: usize) -> Result<(), Fail> {
    let encoded = blocking(move || {
        let lines: Vec<&str> = text.lines().collect();
        as_tokenizer(&loaded)
            .encode_batch(&lines, threads)
            .into_iter()
            .enumerate()
            .map(|(number, result)| {
                result.map_err(|error| Error::Model(format!("line {}: {error}", number + 1)))
            })
            .collect::<Result<Vec<Vec<u32>>, Error>>()
    })
    .await?;

    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());
    for ids in &encoded {
        write_ids(&mut out, ids)?;
    }
    out.flush()?;
    Ok(())
}

async fn decode(args: DecodeArgs) -> Result<(), Fail> {
    let DecodeArgs {
        model,
        input,
        raw,
        check_hidden,
        max_input_bytes: max,
    } = args;
    let (loaded, ids) = match input {
        DecodeInput::Stdin => {
            let (loaded, text) = tokio::try_join!(load_model(&model), read_stdin_text(max))?;
            (loaded, parse_ids(&text, IdSource::Data("stdin"))?)
        }
        DecodeInput::File(path) => {
            let (loaded, text) = tokio::try_join!(load_model(&model), read_text(&path, max))?;
            (
                loaded,
                parse_ids(&text, IdSource::Data(&display_path(&path)))?,
            )
        }
        DecodeInput::Ids(text) => {
            check_length(text.len(), max, "--ids")?;
            let ids = parse_ids(&text, IdSource::Argument)?;
            (load_model(&model).await?, ids)
        }
    };
    let escape = !raw && std::io::stdout().is_terminal();
    let escaped = blocking(move || {
        let tokenizer = as_tokenizer(&loaded);
        if let Some(policy) = check_hidden {
            let text = tokenizer.decode_checked(&ids, policy)?;
            stream_decoded_bytes(text.as_bytes(), escape)
        } else {
            stream_decoded(tokenizer, &ids, escape)
        }
    })
    .await?;
    if escaped > 0 {
        status(&format!(
            "note: {escaped} control, hidden, or invalid byte sequence(s) were shown escaped; pass --raw for the exact bytes"
        ));
    }
    Ok(())
}

/// Write the bytes of `ids` to stdout one token at a time, so output size
/// does not depend on memory. Every id is checked first, so an unknown id
/// leaves stdout empty. Returns how many sequences were escaped.
fn stream_decoded(tokenizer: &dyn Tokenizer, ids: &[u32], escape: bool) -> Result<usize, Fail> {
    if let Some(&unknown) = ids.iter().find(|&&id| tokenizer.token_bytes(id).is_none()) {
        return Err(Fail::Failed(Error::UnknownToken(unknown)));
    }
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());
    let mut escaper = TerminalEscaper::default();
    for &id in ids {
        let bytes = tokenizer
            .token_bytes(id)
            .ok_or(Fail::Failed(Error::UnknownToken(id)))?;
        if escape {
            escaper.push(bytes, &mut out)?;
        } else {
            out.write_all(bytes)?;
        }
    }
    escaper.finish(&mut out)?;
    out.flush()?;
    Ok(escaper.escaped)
}

/// Write already-decoded `bytes` to stdout, with the same terminal escaping
/// as [`stream_decoded`]. Used after `--check-hidden` has accepted the text.
fn stream_decoded_bytes(bytes: &[u8], escape: bool) -> Result<usize, Fail> {
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());
    let mut escaper = TerminalEscaper::default();
    if escape {
        escaper.push(bytes, &mut out)?;
        escaper.finish(&mut out)?;
    } else {
        out.write_all(bytes)?;
    }
    out.flush()?;
    Ok(escaper.escaped)
}

/// Shows decoded bytes safely on a terminal: printable text, newlines, and
/// tabs pass through; control characters, hidden characters (including
/// bidirectional overrides), and invalid UTF-8 are written as escapes. UTF-8
/// sequences split across tokens are joined before they are checked.
#[derive(Default)]
struct TerminalEscaper {
    pending: Vec<u8>,
    escaped: usize,
}

impl TerminalEscaper {
    fn push(&mut self, bytes: &[u8], out: &mut impl Write) -> std::io::Result<()> {
        self.pending.extend_from_slice(bytes);
        let mut pos = 0;
        loop {
            match std::str::from_utf8(&self.pending[pos..]) {
                Ok(text) => {
                    self.escaped += write_escaped(text, out)?;
                    pos = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid_end = pos + error.valid_up_to();
                    let valid = std::str::from_utf8(&self.pending[pos..valid_end])
                        .map_err(|_| std::io::Error::other("UTF-8 prefix check failed"))?;
                    self.escaped += write_escaped(valid, out)?;
                    match error.error_len() {
                        Some(len) => {
                            for &byte in &self.pending[valid_end..valid_end + len] {
                                write!(out, "\\x{byte:02x}")?;
                                self.escaped += 1;
                            }
                            pos = valid_end + len;
                        }
                        None => {
                            pos = valid_end;
                            break;
                        }
                    }
                }
            }
        }
        self.pending.drain(..pos);
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write) -> std::io::Result<()> {
        for &byte in &self.pending {
            write!(out, "\\x{byte:02x}")?;
            self.escaped += 1;
        }
        self.pending.clear();
        Ok(())
    }
}

/// Write `text` with every character that [`needs_escape`] shown as
/// `\u{..}`. Returns how many were escaped.
fn write_escaped(text: &str, out: &mut impl Write) -> std::io::Result<usize> {
    let mut start = 0;
    let mut escaped = 0;
    for (index, ch) in text.char_indices() {
        if needs_escape(ch) {
            out.write_all(&text.as_bytes()[start..index])?;
            write!(out, "\\u{{{:x}}}", u32::from(ch))?;
            escaped += 1;
            start = index + ch.len_utf8();
        }
    }
    out.write_all(&text.as_bytes()[start..])?;
    Ok(escaped)
}

fn needs_escape(ch: char) -> bool {
    (ch.is_control() && ch != '\n' && ch != '\t') || maplebpe_core::hidden::is_hidden(ch)
}

async fn vocab(args: VocabArgs) -> Result<(), Fail> {
    let loaded = load_model(&args.model).await?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());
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
            if args.all && !model.merges().is_empty() {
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
    let ImportArgs {
        force,
        format,
        input,
        output,
    } = args;
    check_output(&output, std::slice::from_ref(&input), force).await?;
    let text = maplebpe_formats::read_model_file_async(&input).await?;

    let model = match format {
        ImportFormat::Tiktoken {
            pretokenizer,
            specials,
        } => {
            let specials: Vec<maplebpe_core::SpecialToken> = specials
                .into_iter()
                .map(|(content, id)| maplebpe_core::SpecialToken { id, content })
                .collect();
            blocking(move || maplebpe_formats::tiktoken::import(&text, pretokenizer, specials))
                .await?
        }
    };
    maplebpe_formats::save_bpe_with_async(&output, &model, existing(force)).await?;
    report_bpe_model(&model, &output);
    Ok(())
}

async fn export(args: ExportArgs) -> Result<(), Fail> {
    let ExportArgs {
        force,
        format,
        model,
        output,
    } = args;
    check_output(&output, std::slice::from_ref(&model), force).await?;
    let loaded = load_model(&model).await?;
    let Loaded::Bpe(model) = loaded else {
        return Err(Fail::Failed(Error::Unsupported(
            "only byte-level BPE models can be exported".to_owned(),
        )));
    };
    let pretokenizer_name = model.pretokenizer().name();
    let special_count = model.special_tokens().len();

    let text = blocking(move || match format {
        Format::Tiktoken => maplebpe_formats::tiktoken::export(&model),
    })
    .await?;

    match format {
        Format::Tiktoken => status(&format!(
            "note: tiktoken files hold no pretokenizer or specials; record `{pretokenizer_name}` and {special_count} special token(s) separately"
        )),
    }
    maplebpe_formats::atomic_write_with_async(&output, &text, existing(force)).await?;
    status(&format!("wrote {}", display_path(&output)));
    Ok(())
}

/// Without `--force`, the output is written only if nothing is there when
/// the file is created, so a file that appears during the work survives.
const fn existing(force: bool) -> Existing {
    if force {
        Existing::Replace
    } else {
        Existing::Refuse
    }
}

/// Check `output` before any expensive work: it must name a file (no trailing
/// separator, not a directory) in an existing directory, and must not be the
/// same file as any of `inputs`, which writing would destroy. An existing file
/// is replaced only when `force` is set.
async fn check_output(output: &Path, inputs: &[PathBuf], force: bool) -> Result<(), Fail> {
    let output = output.to_path_buf();
    let inputs = inputs.to_vec();
    blocking(move || check_output_now(&output, &inputs, force)).await
}

fn check_output_now(output: &Path, inputs: &[PathBuf], force: bool) -> Result<(), Fail> {
    let refuse = |reason: String| Err(Fail::Failed(Error::Unsupported(reason)));
    if ends_with_separator(output) {
        return refuse(format!(
            "--output {} names a directory; give a file path",
            display_path(output)
        ));
    }
    match std::fs::metadata(output) {
        Ok(meta) if meta.is_dir() => {
            return refuse(format!(
                "--output {} is a directory; give a file path",
                display_path(output)
            ));
        }
        Ok(_) => {
            for input in inputs {
                if same_file(output, input) {
                    return refuse(format!(
                        "--output {} is also the input {}; writing it would destroy the input",
                        display_path(output),
                        display_path(input)
                    ));
                }
            }
            if !force {
                return refuse(format!(
                    "--output {} already exists; pass --force to replace it",
                    display_path(output)
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(Fail::Failed(io_at(output, error))),
    }
    let parent = match output.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    match std::fs::metadata(parent) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => refuse(format!("{} is not a directory", display_path(parent))),
        Err(error) => Err(Fail::Failed(io_at(parent, error))),
    }
}

fn ends_with_separator(path: &Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    matches!(bytes.last(), Some(b'/')) || (cfg!(windows) && matches!(bytes.last(), Some(b'\\')))
}

/// Whether two existing paths are the same file, following symlinks and
/// hard links.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (std::fs::metadata(a), std::fs::metadata(b)) {
            (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }
}

/// Load a model with the settings its file asks for. Callers must pass the
/// result through [`check_model_security`] before encoding with it, which
/// refuses a file that relaxes the defaults unless the user trusts it.
async fn load_model(path: &Path) -> Result<Loaded, Fail> {
    Ok(maplebpe_formats::load_trusted_async(path).await?)
}

/// Run CPU work on Tokio's blocking pool, reporting a panic or cancellation
/// as an error instead of unwinding through the CLI.
async fn blocking<T, E, F>(job: F) -> Result<T, Fail>
where
    T: Send + 'static,
    E: Send + 'static,
    Fail: From<E>,
    F: FnOnce() -> Result<T, E> + Send + 'static,
{
    let outcome = tokio::task::spawn_blocking(job).await.map_err(|error| {
        Fail::Failed(Error::Internal(if error.is_panic() {
            "worker task panicked"
        } else {
            "worker task was cancelled"
        }))
    })?;
    Ok(outcome?)
}

fn as_tokenizer(loaded: &Loaded) -> &dyn Tokenizer {
    match loaded {
        Loaded::Bpe(model) => model.as_ref(),
        Loaded::Char(model) => model,
    }
}

fn security_of(loaded: &Loaded) -> Security {
    match loaded {
        Loaded::Bpe(model) => model.security(),
        Loaded::Char(model) => model.security(),
    }
}

fn report_bpe(trained: &Training, output: &Path) {
    status(&format!("stopped: {}", trained.stop));
    report_bpe_model(&trained.model, output);
}

fn report_bpe_model(model: &Bpe, output: &Path) {
    status(&format!(
        "vocab size {}\nmerges {}\nspecials {}\npretokenizer {}\nwrote {}",
        model.vocab_size(),
        model.merges().len(),
        model.special_tokens().len(),
        model.pretokenizer().name(),
        display_path(output)
    ));
}

fn write_specials(
    out: &mut impl Write,
    specials: &[maplebpe_core::SpecialToken],
) -> Result<(), Fail> {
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
/// Files are joined with a newline in argument order. `max` bounds each file
/// and the corpus as a whole.
async fn read_corpus(files: &[PathBuf], max: u64) -> Result<String, Fail> {
    if files.is_empty() {
        return read_stdin_text(max).await;
    }
    let mut parts = maplebpe_formats::read_files_concurrently(files, max, max).await?;
    if parts.len() == 1 {
        return Ok(parts.swap_remove(0));
    }
    let total_len = parts
        .iter()
        .map(String::len)
        .try_fold(parts.len(), usize::checked_add)
        .ok_or(Fail::Failed(Error::CountOverflow))?;
    let mut combined = String::with_capacity(total_len);
    for (index, part) in parts.into_iter().enumerate() {
        if index > 0 {
            combined.push('\n');
        }
        combined.push_str(&part);
    }
    Ok(combined)
}

async fn read_text(path: &Path, max: u64) -> Result<String, Fail> {
    Ok(maplebpe_formats::read_limited_async(path, max).await?)
}

async fn read_stdin_text(max: u64) -> Result<String, Fail> {
    Ok(maplebpe_formats::read_stdin_limited_async(max).await?)
}

fn check_length(len: usize, max: u64, what: &str) -> Result<(), Fail> {
    if u64::try_from(len).map_or(true, |len| len > max) {
        return Err(Fail::Failed(Error::Unsupported(format!(
            "{what} is {len} bytes, above the {max}-byte limit (raise it with --max-input-bytes)"
        ))));
    }
    Ok(())
}

fn write_stdout(bytes: &[u8]) -> Result<(), Fail> {
    let mut out = std::io::stdout().lock();
    out.write_all(bytes)?;
    out.flush()?;
    Ok(())
}

fn write_single_line(ids: &[u32]) -> Result<(), Fail> {
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());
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

/// Where decode ids came from: a bad id on the command line is a usage
/// error, while a bad id in a file or stdin is bad data.
enum IdSource<'a> {
    Argument,
    Data(&'a str),
}

fn parse_ids(text: &str, source: IdSource<'_>) -> Result<Vec<u32>, Fail> {
    let mut ids = Vec::new();
    for raw in text.split(|ch: char| ch.is_whitespace() || ch == ',') {
        if raw.is_empty() {
            continue;
        }
        let Ok(id) = raw.parse::<u32>() else {
            return Err(match source {
                IdSource::Argument => {
                    Fail::Usage(format!("--ids: {} is not a token id", preview(raw)))
                }
                IdSource::Data(origin) => Fail::Failed(Error::Model(format!(
                    "{origin}: {} is not a token id",
                    preview(raw)
                ))),
            });
        };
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
            other if other.is_control() || maplebpe_core::hidden::is_hidden(other) => {
                out.push_str(&format!("\\u{{{:x}}}", u32::from(other)));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::{IdSource, TerminalEscaper, check_output_now, parse_ids};
    use crate::args::Fail;

    fn escape(tokens: &[&[u8]]) -> (String, usize) {
        let mut escaper = TerminalEscaper::default();
        let mut out = Vec::new();
        for token in tokens {
            escaper.push(token, &mut out).unwrap();
        }
        escaper.finish(&mut out).unwrap();
        (String::from_utf8(out).unwrap(), escaper.escaped)
    }

    #[test]
    fn terminal_escaping_neutralizes_controls_and_keeps_text() {
        assert_eq!(escape(&[b"plain\ttext\n"]), ("plain\ttext\n".to_owned(), 0));
        let (shown, count) = escape(&[b"\x1b[31mred\x1b[0m"]);
        assert_eq!(shown, "\\u{1b}[31mred\\u{1b}[0m");
        assert_eq!(count, 2);
        let (shown, _) = escape(&["a\u{202E}b\r".as_bytes()]);
        assert_eq!(shown, "a\\u{202e}b\\u{d}");
    }

    #[test]
    fn terminal_escaping_joins_utf8_split_across_tokens() {
        let snowman = "☃".as_bytes();
        let (shown, count) = escape(&[&snowman[..1], &snowman[1..2], &snowman[2..]]);
        assert_eq!((shown.as_str(), count), ("☃", 0));
        let (shown, count) = escape(&[b"a\xff", &snowman[..2]]);
        assert_eq!(shown, "a\\xff\\xe2\\x98");
        assert_eq!(count, 3);
    }

    #[test]
    fn bad_ids_are_usage_errors_only_on_the_command_line() {
        assert!(matches!(
            parse_ids("1 x", IdSource::Argument),
            Err(Fail::Usage(_))
        ));
        let Err(Fail::Failed(error)) = parse_ids("1,\u{1b}[2J", IdSource::Data("stdin")) else {
            panic!("expected a data error");
        };
        assert!(!error.to_string().contains('\u{1b}'));
        assert_eq!(
            parse_ids(" 1, 2\n3 ", IdSource::Argument).unwrap(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn output_paths_are_checked_before_work() {
        let dir = std::env::temp_dir().join(format!("maplebpe-cli-output-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("input.txt");
        std::fs::write(&input, "x").unwrap();
        let inputs = [input.clone()];

        assert!(check_output_now(&dir.join("fresh.kdl"), &inputs, false).is_ok());
        assert!(check_output_now(&input, &inputs, false).is_err());
        // Forcing never permits overwriting an input.
        assert!(check_output_now(&input, &inputs, true).is_err());
        assert!(check_output_now(&dir, &inputs, true).is_err());
        let mut trailing = dir.join("fresh").into_os_string();
        trailing.push("/");
        assert!(check_output_now(std::path::Path::new(&trailing), &inputs, false).is_err());
        assert!(check_output_now(&dir.join("missing/m.kdl"), &inputs, false).is_err());
        // An existing output is refused unless --force is given.
        let existing = dir.join("existing.kdl");
        std::fs::write(&existing, "old").unwrap();
        assert!(check_output_now(&existing, &inputs, false).is_err());
        assert!(check_output_now(&existing, &inputs, true).is_ok());
        #[cfg(unix)]
        {
            let link = dir.join("link.txt");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&input, &link).unwrap();
            assert!(check_output_now(&link, &inputs, true).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
