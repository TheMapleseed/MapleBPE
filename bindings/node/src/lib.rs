//! The native half of the `maplebpe` npm package.
//!
//! This addon is private. The public, strictly typed API is the TypeScript
//! layer in `ts/`, which validates every argument before it reaches this
//! file. Everything that decides what is allowed lives in
//! `maplebpe-bindings-core`.
//!
//! # Error convention
//!
//! A failure is thrown as an `Error` whose `code` is the stable code string
//! from `maplebpe-bindings-core`, and whose message has the form
//! `"<codepoint>|<byteOffset>|<index>|<text>"`. A missing number is empty.
//! The TypeScript layer parses this into typed error classes and removes the
//! prefix, so callers never see it.
//!
//! # Numbers and ids
//!
//! Ids cross the boundary as `Uint32Array` and bytes as `Uint8Array`, so a
//! value outside `0..=2^32-1` cannot be silently truncated on the way in.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::path::Path;

use maplebpe_bindings_core::{BindingError, Model as CoreModel, ModelKind, parse_hidden_policy};
use napi::bindgen_prelude::{Uint8Array, Uint32Array};
use napi::{Error, Result};
use napi_derive::napi;

/// Turn a classified failure into a thrown JavaScript error.
fn fail(error: &BindingError) -> Error<String> {
    let number = |value: Option<u64>| value.map(|n| n.to_string()).unwrap_or_default();
    let reason = format!(
        "{}|{}|{}|{}",
        number(error.codepoint.map(u64::from)),
        number(error.byte_offset.map(|n| n as u64)),
        number(error.index.map(|n| n as u64)),
        error.message
    );
    Error::new(error.kind.code().to_string(), reason)
}

fn as_str_slice(texts: &[String]) -> Vec<&str> {
    texts.iter().map(String::as_str).collect()
}

/// A trained or loaded tokenizer. Immutable once built.
#[napi]
pub struct Model {
    inner: CoreModel,
}

#[napi]
impl Model {
    /// Train a model from `text`. `kind` is `"bpe"` or `"char"`.
    #[napi(factory)]
    pub fn train(
        kind: String,
        text: String,
        vocab_size: u32,
        specials: Vec<String>,
    ) -> Result<Self, String> {
        let kind = ModelKind::parse(&kind).map_err(|e| fail(&e))?;
        let inner = CoreModel::train(kind, &text, vocab_size as usize, &as_str_slice(&specials))
            .map_err(|e| fail(&e))?;
        Ok(Self { inner })
    }

    /// Read a model file.
    #[napi(factory)]
    pub fn load(path: String, trust_model_security: bool) -> Result<Self, String> {
        let inner =
            CoreModel::load(Path::new(&path), trust_model_security).map_err(|e| fail(&e))?;
        Ok(Self { inner })
    }

    /// Read a model from KDL text.
    #[napi(factory)]
    pub fn from_kdl(text: String, trust_model_security: bool) -> Result<Self, String> {
        let inner = CoreModel::from_kdl(&text, trust_model_security).map_err(|e| fail(&e))?;
        Ok(Self { inner })
    }

    /// `"bpe"` or `"char"`.
    #[napi(getter)]
    pub fn kind(&self) -> &'static str {
        self.inner.kind().as_str()
    }

    /// Number of defined tokens.
    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        // A vocabulary is bounded far below `u32::MAX` by the core library.
        u32::try_from(self.inner.vocab_size()).unwrap_or(u32::MAX)
    }

    /// Bytes of token `token_id`, or `null` if it is not defined.
    #[napi]
    pub fn token_bytes(&self, token_id: u32) -> Option<Uint8Array> {
        self.inner
            .token_bytes(token_id)
            .map(|bytes| Uint8Array::from(bytes.to_vec()))
    }

    /// The model as KDL text.
    #[napi]
    pub fn to_kdl(&self) -> String {
        self.inner.to_kdl()
    }

    /// Write the model to `path`.
    #[napi]
    pub fn save(&self, path: String, overwrite: bool) -> Result<(), String> {
        self.inner
            .save(Path::new(&path), overwrite)
            .map_err(|e| fail(&e))
    }

    /// Encode one text.
    #[napi]
    pub fn encode(&self, text: String) -> Result<Uint32Array, String> {
        self.inner
            .encode(&text)
            .map(Uint32Array::from)
            .map_err(|e| fail(&e))
    }

    /// Encode many texts across `threads` workers (`0` means every core).
    #[napi]
    pub fn encode_batch(
        &self,
        texts: Vec<String>,
        threads: u32,
    ) -> Result<Vec<Uint32Array>, String> {
        self.inner
            .encode_batch(&as_str_slice(&texts), threads as usize)
            .map(|batch| batch.into_iter().map(Uint32Array::from).collect())
            .map_err(|e| fail(&e))
    }

    /// Concatenate the bytes of `ids`.
    #[napi]
    pub fn decode(&self, ids: Uint32Array) -> Result<Uint8Array, String> {
        self.inner
            .decode(&ids)
            .map(Uint8Array::from)
            .map_err(|e| fail(&e))
    }

    /// Concatenate the bytes of `ids` and require valid UTF-8.
    #[napi]
    pub fn decode_str(&self, ids: Uint32Array) -> Result<String, String> {
        self.inner.decode_string(&ids).map_err(|e| fail(&e))
    }

    /// Decode, require valid UTF-8, and apply the hidden-character policy
    /// named by `hidden` (`"reject"`, `"strip"`, or `"allow"`).
    #[napi]
    pub fn decode_checked(&self, ids: Uint32Array, hidden: String) -> Result<String, String> {
        let policy = parse_hidden_policy(&hidden).map_err(|e| fail(&e))?;
        self.inner
            .decode_checked(&ids, policy)
            .map_err(|e| fail(&e))
    }
}

/// Version of the native addon, which equals the package version.
#[napi]
pub fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
