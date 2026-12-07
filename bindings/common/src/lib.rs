//! Shared logic for the Python and TypeScript bindings.
//!
//! Both bindings are thin layers over [`Model`]. Everything that decides what
//! is allowed lives here, once, so the two languages cannot drift apart:
//!
//! * a model file that relaxes the default security settings is refused
//!   unless the caller says it trusts the model;
//! * texts, corpora, and thread counts are bounded by the same limits the
//!   command-line tool uses;
//! * saving never replaces an existing file unless asked to;
//! * every failure is classified into an [`ErrorKind`] with a stable code, so
//!   each language can raise a specific exception type.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;
use std::path::Path;

use maplebpe_bpe::Bpe;
use maplebpe_char::{CharTokenizer, Config as CharConfig};
pub use maplebpe_core::HiddenPolicy;
use maplebpe_core::limits::{DEFAULT_MAX_CORPUS_BYTES, DEFAULT_MAX_INPUT_BYTES, MAX_THREADS};
use maplebpe_core::{Error, Security, Tokenizer};
use maplebpe_formats::{
    Existing, Loaded, bpe_to_kdl, char_to_kdl, load_str_trusted, load_trusted, save_bpe_with,
    save_char_with,
};

/// What went wrong, in terms a caller can act on.
///
/// The [`code`](Self::code) strings are part of the public contract of both
/// bindings. Do not change them without a major version bump.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Input held an invisible or formatting character the policy rejects.
    HiddenCharacter,
    /// Input stacked too many combining marks in a row.
    CombiningMarkRun,
    /// An id passed to decode is not defined by the model.
    UnknownToken,
    /// Decoded bytes were not valid UTF-8.
    InvalidUtf8,
    /// A model file or text is malformed or internally inconsistent.
    InvalidModel,
    /// A model file relaxes the default security settings and was not trusted.
    UntrustedModel,
    /// An argument was out of range or unusable.
    InvalidArgument,
    /// An input or the work it implies exceeded a hard limit.
    LimitExceeded,
    /// A filesystem operation failed.
    Io,
    /// A valid request this library does not support.
    Unsupported,
    /// A bug in this library, not a bad input.
    Internal,
}

impl ErrorKind {
    /// Stable, machine-readable name of this kind.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            ErrorKind::HiddenCharacter => "HIDDEN_CHARACTER",
            ErrorKind::CombiningMarkRun => "COMBINING_MARK_RUN",
            ErrorKind::UnknownToken => "UNKNOWN_TOKEN",
            ErrorKind::InvalidUtf8 => "INVALID_UTF8",
            ErrorKind::InvalidModel => "INVALID_MODEL",
            ErrorKind::UntrustedModel => "UNTRUSTED_MODEL",
            ErrorKind::InvalidArgument => "INVALID_ARGUMENT",
            ErrorKind::LimitExceeded => "LIMIT_EXCEEDED",
            ErrorKind::Io => "IO",
            ErrorKind::Unsupported => "UNSUPPORTED",
            ErrorKind::Internal => "INTERNAL",
        }
    }
}

/// A classified failure.
///
/// The message is safe to show: untrusted text inside it is escaped and cut
/// short by the library that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingError {
    /// What kind of failure this is.
    pub kind: ErrorKind,
    /// Human-readable description.
    pub message: String,
    /// Unicode scalar value of the offending character, for hidden characters.
    pub codepoint: Option<u32>,
    /// Byte offset of the problem in the input, when there is one.
    pub byte_offset: Option<usize>,
    /// Position of the failing text in a batch, when the call was a batch.
    pub index: Option<usize>,
}

impl BindingError {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            codepoint: None,
            byte_offset: None,
            index: None,
        }
    }

    fn at_index(mut self, index: usize) -> Self {
        self.message = format!("item {index}: {}", self.message);
        self.index = Some(index);
        self
    }

    /// An argument was out of range or unusable.
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BindingError {}

impl From<Error> for BindingError {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        let (kind, codepoint, byte_offset) = match &error {
            Error::HiddenCharacter {
                codepoint,
                byte_offset,
            } => (
                ErrorKind::HiddenCharacter,
                Some(*codepoint),
                Some(*byte_offset),
            ),
            Error::CombiningMarkRun { byte_offset, .. } => {
                (ErrorKind::CombiningMarkRun, None, Some(*byte_offset))
            }
            // Same class of failure as a hidden character: the policy refuses
            // the text. The code point is CR so callers can tell them apart.
            Error::LoneCarriageReturn { byte_offset } => {
                (ErrorKind::HiddenCharacter, Some(0x000D), Some(*byte_offset))
            }
            Error::UnknownToken(_) => (ErrorKind::UnknownToken, None, None),
            Error::InvalidUtf8 { valid_up_to } => {
                (ErrorKind::InvalidUtf8, None, Some(*valid_up_to))
            }
            Error::VocabTooSmall { .. }
            | Error::VocabTooLarge { .. }
            | Error::SuperwordTransition { .. }
            | Error::EmptySpecialToken
            | Error::DuplicateSpecialToken(_)
            | Error::SpecialTokenTooLong { .. }
            | Error::TooManySpecialTokens { .. } => (ErrorKind::InvalidArgument, None, None),
            Error::CountOverflow
            | Error::OutputTooLarge { .. }
            | Error::PieceTooLong { .. }
            | Error::Pretokenize(_) => (ErrorKind::LimitExceeded, None, None),
            Error::Model(_) => (ErrorKind::InvalidModel, None, None),
            Error::Unsupported(_) => (ErrorKind::Unsupported, None, None),
            Error::Internal(_) => (ErrorKind::Internal, None, None),
            Error::Io { .. } => (ErrorKind::Io, None, None),
        };
        Self {
            kind,
            message,
            codepoint,
            byte_offset,
            index: None,
        }
    }
}

/// Which family of tokenizer a [`Model`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Byte-level BPE.
    Bpe,
    /// Character-level.
    Char,
}

impl ModelKind {
    /// The name used in both bindings: `"bpe"` or `"char"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ModelKind::Bpe => "bpe",
            ModelKind::Char => "char",
        }
    }

    /// Parse `"bpe"` or `"char"`.
    pub fn parse(name: &str) -> Result<Self, BindingError> {
        match name {
            "bpe" => Ok(ModelKind::Bpe),
            "char" => Ok(ModelKind::Char),
            other => Err(BindingError::invalid_argument(format!(
                "kind must be \"bpe\" or \"char\", not {}",
                maplebpe_core::error::preview(other)
            ))),
        }
    }
}

/// A loaded or trained tokenizer of either kind.
///
/// A `Model` is immutable once built and is `Send + Sync`, so a binding can
/// share it between threads and release its language runtime's global lock
/// while encoding.
#[derive(Debug, Clone)]
pub struct Model {
    inner: Loaded,
}

impl Model {
    fn tokenizer(&self) -> &dyn Tokenizer {
        match &self.inner {
            Loaded::Bpe(model) => model.as_ref(),
            Loaded::Char(model) => model,
        }
    }

    fn security(&self) -> Security {
        match &self.inner {
            Loaded::Bpe(model) => model.security(),
            Loaded::Char(model) => model.security(),
        }
    }

    /// Wrap a loaded model, refusing one that weakens the default security
    /// unless `trust_model_security` is set.
    fn admit(inner: Loaded, trust_model_security: bool) -> Result<Self, BindingError> {
        let model = Self { inner };
        if !trust_model_security && model.security().relaxes_defaults() {
            return Err(BindingError::new(
                ErrorKind::UntrustedModel,
                "this model file allows or strips hidden characters, or parses special \
                 tokens, which weakens the default security; pass trust_model_security \
                 only if you trust where the file came from",
            ));
        }
        Ok(model)
    }

    /// Read a model file of either kind.
    ///
    /// The file is size-limited and fully validated. A model whose security
    /// settings are weaker than the defaults is refused unless
    /// `trust_model_security` is true.
    pub fn load(path: &Path, trust_model_security: bool) -> Result<Self, BindingError> {
        Self::admit(load_trusted(path)?, trust_model_security)
    }

    /// Read a model of either kind from KDL text, with the same checks as
    /// [`load`](Self::load).
    pub fn from_kdl(text: &str, trust_model_security: bool) -> Result<Self, BindingError> {
        if text.len() as u64 > maplebpe_core::limits::MAX_MODEL_FILE_BYTES {
            return Err(BindingError::new(
                ErrorKind::LimitExceeded,
                format!(
                    "model text is {} bytes; the maximum is {}",
                    text.len(),
                    maplebpe_core::limits::MAX_MODEL_FILE_BYTES
                ),
            ));
        }
        Self::admit(load_str_trusted(text)?, trust_model_security)
    }

    /// Train a model from `text` with the recommended configuration.
    ///
    /// Hidden characters in `text` are rejected. `threads` is not a
    /// parameter: training uses every core and produces the same model for
    /// any thread count.
    pub fn train(
        kind: ModelKind,
        text: &str,
        vocab_size: usize,
        specials: &[&str],
    ) -> Result<Self, BindingError> {
        if text.len() as u64 > DEFAULT_MAX_CORPUS_BYTES {
            return Err(BindingError::new(
                ErrorKind::LimitExceeded,
                format!(
                    "training text is {} bytes; the maximum is {DEFAULT_MAX_CORPUS_BYTES}",
                    text.len()
                ),
            ));
        }
        let inner = match kind {
            ModelKind::Bpe => Loaded::Bpe(Box::new(Bpe::train(text, vocab_size, specials)?)),
            ModelKind::Char => Loaded::Char(CharTokenizer::train(
                text,
                &CharConfig::new(vocab_size, specials),
            )?),
        };
        Ok(Self { inner })
    }

    /// Which family this model belongs to.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        match &self.inner {
            Loaded::Bpe(_) => ModelKind::Bpe,
            Loaded::Char(_) => ModelKind::Char,
        }
    }

    /// Number of defined tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer().vocab_size()
    }

    /// Bytes of token `id`, if it is defined.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokenizer().token_bytes(id)
    }

    /// The model as KDL text.
    #[must_use]
    pub fn to_kdl(&self) -> String {
        match &self.inner {
            Loaded::Bpe(model) => bpe_to_kdl(model),
            Loaded::Char(model) => char_to_kdl(model),
        }
    }

    /// Write the model to `path` as KDL.
    ///
    /// The write is atomic. An existing file (or symlink, even a dangling
    /// one) is left alone and reported as an error unless `overwrite` is
    /// true; that check happens when the file is created, so a file that
    /// appears while the model is being written is not replaced either. New
    /// files are readable only by their owner on Unix.
    pub fn save(&self, path: &Path, overwrite: bool) -> Result<(), BindingError> {
        let existing = if overwrite {
            Existing::Replace
        } else {
            Existing::Refuse
        };
        let saved = match &self.inner {
            Loaded::Bpe(model) => save_bpe_with(path, model, existing),
            Loaded::Char(model) => save_char_with(path, model, existing),
        };
        match saved {
            Err(Error::Io { source, .. })
                if existing == Existing::Refuse
                    && source.kind() == std::io::ErrorKind::AlreadyExists =>
            {
                Err(BindingError::new(
                    ErrorKind::Io,
                    format!(
                        "{} already exists; pass overwrite to replace it",
                        maplebpe_core::error::preview(&path.to_string_lossy())
                    ),
                ))
            }
            other => Ok(other?),
        }
    }

    /// Encode one text, applying the model's security policy.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, BindingError> {
        check_input_len(text, None)?;
        Ok(self.tokenizer().encode(text)?)
    }

    /// Encode many texts across `threads` workers (`0` means every core).
    ///
    /// Results are in input order. If any text fails, the first failure in
    /// input order is returned with its position in `index`.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        threads: usize,
    ) -> Result<Vec<Vec<u32>>, BindingError> {
        check_threads(threads)?;
        for (index, text) in texts.iter().enumerate() {
            check_input_len(text, Some(index))?;
        }
        self.tokenizer()
            .encode_batch(texts, threads)
            .into_iter()
            .enumerate()
            .map(|(index, result)| {
                result.map_err(|error| BindingError::from(error).at_index(index))
            })
            .collect()
    }

    /// Concatenate the bytes of `ids`.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, BindingError> {
        Ok(self.tokenizer().decode(ids)?)
    }

    /// Concatenate the bytes of `ids` and require valid UTF-8.
    pub fn decode_string(&self, ids: &[u32]) -> Result<String, BindingError> {
        Ok(self.tokenizer().decode_to_string(ids)?)
    }

    /// Decode, require valid UTF-8, and apply `policy` to the result.
    ///
    /// Encoding already checks input. Decoded text can still hold hidden
    /// characters or a lone carriage return when the ids come from elsewhere
    /// (for example a language-model output), because the byte tokens can
    /// spell any byte sequence. Use this when a person or another system will
    /// read the result.
    pub fn decode_checked(
        &self,
        ids: &[u32],
        policy: HiddenPolicy,
    ) -> Result<String, BindingError> {
        Ok(self.tokenizer().decode_checked(ids, policy)?)
    }
}

/// Parse `"reject"`, `"strip"`, or `"allow"`.
pub fn parse_hidden_policy(name: &str) -> Result<HiddenPolicy, BindingError> {
    HiddenPolicy::from_name(name).ok_or_else(|| {
        BindingError::invalid_argument(format!(
            "hidden must be \"reject\", \"strip\", or \"allow\", not {}",
            maplebpe_core::error::preview(name)
        ))
    })
}

fn check_threads(threads: usize) -> Result<(), BindingError> {
    if threads > MAX_THREADS {
        return Err(BindingError::invalid_argument(format!(
            "threads must be at most {MAX_THREADS} (0 uses every core)"
        )));
    }
    Ok(())
}

fn check_input_len(text: &str, index: Option<usize>) -> Result<(), BindingError> {
    if text.len() as u64 > DEFAULT_MAX_INPUT_BYTES {
        let error = BindingError::new(
            ErrorKind::LimitExceeded,
            format!(
                "text is {} bytes; the maximum is {DEFAULT_MAX_INPUT_BYTES}",
                text.len()
            ),
        );
        return Err(match index {
            Some(index) => error.at_index(index),
            None => error,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BindingError, ErrorKind, Model, ModelKind};
    use maplebpe_bpe::Bpe;
    use maplebpe_core::{HiddenPolicy, Security};
    use maplebpe_formats::{Loaded, bpe_to_kdl};
    use std::path::PathBuf;

    const CORPUS: &str = "the cat sat on the mat. the cat ate the rat. ";

    fn trained(kind: ModelKind) -> Model {
        Model::train(kind, &CORPUS.repeat(20), 300, &["<e>"]).unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("maplebpe-bindings-core-{}", std::process::id()))
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn both_kinds_round_trip_text() {
        for kind in [ModelKind::Bpe, ModelKind::Char] {
            let model = trained(kind);
            assert_eq!(model.kind(), kind);
            let ids = model.encode("the cat sat").unwrap();
            assert_eq!(model.decode_string(&ids).unwrap(), "the cat sat");
            assert_eq!(model.decode(&ids).unwrap(), b"the cat sat");
            assert!(model.vocab_size() > 0);
        }
    }

    #[test]
    fn hidden_characters_are_classified_with_position() {
        let model = trained(ModelKind::Bpe);
        let error = model.encode("a\u{200B}b").unwrap_err();
        assert_eq!(error.kind, ErrorKind::HiddenCharacter);
        assert_eq!(error.codepoint, Some(0x200B));
        assert_eq!(error.byte_offset, Some(1));
        assert_eq!(error.kind.code(), "HIDDEN_CHARACTER");
    }

    #[test]
    fn batch_results_keep_order_and_failures_name_their_item() {
        let model = trained(ModelKind::Bpe);
        let texts = ["the cat", "the mat", "the rat"];
        let batch = model.encode_batch(&texts, 0).unwrap();
        for (text, ids) in texts.iter().zip(&batch) {
            assert_eq!(&model.encode(text).unwrap(), ids);
        }
        let error = model
            .encode_batch(&["fine", "bad\u{202E}", "also bad\u{200B}"], 2)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::HiddenCharacter);
        assert_eq!(error.index, Some(1));
        assert!(error.message.starts_with("item 1:"));
    }

    #[test]
    fn thread_counts_are_bounded() {
        let model = trained(ModelKind::Bpe);
        let error = model.encode_batch(&["x"], usize::MAX).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidArgument);
        assert!(model.encode_batch(&["x"], 1024).is_ok());
    }

    #[test]
    fn decode_failures_are_classified() {
        let model = trained(ModelKind::Bpe);
        assert_eq!(
            model.decode(&[u32::MAX]).unwrap_err().kind,
            ErrorKind::UnknownToken
        );
        // 0xC3 alone is half of a two-byte UTF-8 sequence.
        let error = model.decode_string(&[0xC3]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidUtf8);
        assert!(model.decode(&[0xC3]).is_ok());
    }

    #[test]
    fn training_arguments_are_validated() {
        let error = Model::train(ModelKind::Bpe, CORPUS, 10, &[]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidArgument);
        let error = Model::train(ModelKind::Bpe, "a\u{200B}b", 300, &[]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::HiddenCharacter);
        let error = Model::train(ModelKind::Bpe, CORPUS, 300, &["<e>", "<e>"]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidArgument);
    }

    #[test]
    fn kind_names_parse_strictly() {
        assert_eq!(ModelKind::parse("bpe").unwrap(), ModelKind::Bpe);
        assert_eq!(ModelKind::parse("char").unwrap(), ModelKind::Char);
        for bad in ["", "BPE", "Char", "bpe ", "\u{1b}[31m"] {
            let error: BindingError = ModelKind::parse(bad).unwrap_err();
            assert_eq!(error.kind, ErrorKind::InvalidArgument);
            assert!(!error.message.contains('\u{1b}'));
        }
        assert_eq!(ModelKind::Bpe.as_str(), "bpe");
        assert_eq!(ModelKind::Char.as_str(), "char");
    }

    #[test]
    fn kdl_text_round_trips_for_both_kinds() {
        for kind in [ModelKind::Bpe, ModelKind::Char] {
            let model = trained(kind);
            let restored = Model::from_kdl(&model.to_kdl(), false).unwrap();
            assert_eq!(restored.kind(), kind);
            assert_eq!(
                restored.encode("the cat").unwrap(),
                model.encode("the cat").unwrap()
            );
        }
        assert_eq!(
            Model::from_kdl("garbage", false).unwrap_err().kind,
            ErrorKind::InvalidModel
        );
    }

    #[test]
    fn a_model_that_weakens_security_needs_explicit_trust() {
        let weak = Bpe::train(&CORPUS.repeat(20), 300, &[])
            .unwrap()
            .with_security(Security {
                hidden: HiddenPolicy::Strip,
                ..Security::default()
            });
        let text = bpe_to_kdl(&weak);
        let refused = Model::from_kdl(&text, false).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::UntrustedModel);
        assert_eq!(refused.kind.code(), "UNTRUSTED_MODEL");

        let trusted = Model::from_kdl(&text, true).unwrap();
        // Stripping is what the trusted model asked for.
        assert_eq!(
            trusted.encode("the\u{200B} cat").unwrap(),
            trusted.encode("the cat").unwrap()
        );

        let dir = scratch("untrusted");
        let path = dir.join("weak.kdl");
        std::fs::write(&path, &text).unwrap();
        assert_eq!(
            Model::load(&path, false).unwrap_err().kind,
            ErrorKind::UntrustedModel
        );
        assert!(Model::load(&path, true).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_refuses_to_replace_unless_asked_and_load_reads_it_back() {
        let dir = scratch("save");
        let path = dir.join("model.kdl");
        let model = trained(ModelKind::Bpe);
        model.save(&path, false).unwrap();

        let error = model.save(&path, false).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Io);
        assert!(error.message.contains("already exists"));
        model.save(&path, true).unwrap();

        let loaded = Model::load(&path, false).unwrap();
        assert_eq!(
            loaded.encode("the cat").unwrap(),
            model.encode("the cat").unwrap()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "new model files are owner-only");
        }

        assert_eq!(
            Model::load(&dir.join("missing.kdl"), false)
                .unwrap_err()
                .kind,
            ErrorKind::Io
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn error_codes_are_stable() {
        let expected = [
            (ErrorKind::HiddenCharacter, "HIDDEN_CHARACTER"),
            (ErrorKind::CombiningMarkRun, "COMBINING_MARK_RUN"),
            (ErrorKind::UnknownToken, "UNKNOWN_TOKEN"),
            (ErrorKind::InvalidUtf8, "INVALID_UTF8"),
            (ErrorKind::InvalidModel, "INVALID_MODEL"),
            (ErrorKind::UntrustedModel, "UNTRUSTED_MODEL"),
            (ErrorKind::InvalidArgument, "INVALID_ARGUMENT"),
            (ErrorKind::LimitExceeded, "LIMIT_EXCEEDED"),
            (ErrorKind::Io, "IO"),
            (ErrorKind::Unsupported, "UNSUPPORTED"),
            (ErrorKind::Internal, "INTERNAL"),
        ];
        for (kind, code) in expected {
            assert_eq!(kind.code(), code);
        }
    }

    #[test]
    fn combining_mark_runs_are_classified() {
        let model = trained(ModelKind::Bpe);
        let stacked = format!("e{}", "\u{301}".repeat(40));
        let error = model.encode(&stacked).unwrap_err();
        assert_eq!(error.kind, ErrorKind::CombiningMarkRun);
        assert!(error.byte_offset.is_some());
        let _: Loaded = maplebpe_formats::load_str(&model.to_kdl()).unwrap();
    }

    #[test]
    fn decode_checked_refuses_hidden_output_and_lone_carriage_returns() {
        let model = trained(ModelKind::Bpe);
        // Byte tokens spell any sequence; a tag character is hidden output.
        let smuggled: Vec<u32> = "ok\u{E0068}".bytes().map(u32::from).collect();
        let error = model
            .decode_checked(&smuggled, HiddenPolicy::Reject)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::HiddenCharacter);
        assert_eq!(error.codepoint, Some(0xE0068));
        assert_eq!(
            model
                .decode_checked(&smuggled, HiddenPolicy::Strip)
                .unwrap(),
            "ok"
        );
        let lone_cr: Vec<u32> = b"a\rb".iter().map(|&b| u32::from(b)).collect();
        let error = model
            .decode_checked(&lone_cr, HiddenPolicy::Reject)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::HiddenCharacter);
        assert_eq!(error.codepoint, Some(0x000D));
        assert!(model.encode("a\rb").is_err());
        assert!(model.encode("a\r\nb").is_ok());
    }
}
