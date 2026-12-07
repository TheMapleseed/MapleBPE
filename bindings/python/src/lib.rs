//! The native half of the `maplebpe` Python package.
//!
//! This module is private (`maplebpe._native`). The public, typed API is the
//! pure-Python layer in `python/maplebpe`, which validates arguments and
//! presents `Tokenizer` and the exception classes. Everything that decides
//! what is allowed lives in `maplebpe-bindings-core`.
//!
//! The crate forbids `unsafe`. Exceptions are therefore defined in Python
//! (`maplebpe.errors`), because PyO3's exception macros expand to `unsafe`
//! code. Rust builds them by calling `maplebpe.errors.build_error`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::path::PathBuf;

use maplebpe_bindings_core::{BindingError, Model as CoreModel, ModelKind, parse_hidden_policy};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Turn a classified failure into the matching Python exception.
fn raise(py: Python<'_>, error: &BindingError) -> PyErr {
    let built = py
        .import("maplebpe.errors")
        .and_then(|module| module.getattr("build_error"))
        .and_then(|factory| {
            factory.call1((
                error.kind.code(),
                error.message.as_str(),
                error.codepoint,
                error.byte_offset,
                error.index,
            ))
        });
    match built {
        Ok(exception) => PyErr::from_value(exception),
        // The factory could not run (a broken installation): surface that.
        Err(failure) => failure,
    }
}

/// A trained or loaded tokenizer. Immutable, so it is safe to share between
/// Python threads.
#[pyclass(frozen, module = "maplebpe._native")]
struct Model {
    inner: CoreModel,
}

#[pymethods]
impl Model {
    /// Train a model from `text`.
    #[staticmethod]
    #[pyo3(signature = (kind, text, vocab_size, specials))]
    fn train(
        py: Python<'_>,
        kind: &str,
        text: &str,
        vocab_size: usize,
        specials: Vec<String>,
    ) -> PyResult<Self> {
        let kind = ModelKind::parse(kind).map_err(|error| raise(py, &error))?;
        let specials: Vec<&str> = specials.iter().map(String::as_str).collect();
        let inner = py
            .detach(|| CoreModel::train(kind, text, vocab_size, &specials))
            .map_err(|error| raise(py, &error))?;
        Ok(Self { inner })
    }

    /// Read a model file.
    #[staticmethod]
    #[pyo3(signature = (path, trust_model_security))]
    fn load(py: Python<'_>, path: PathBuf, trust_model_security: bool) -> PyResult<Self> {
        let inner = py
            .detach(|| CoreModel::load(&path, trust_model_security))
            .map_err(|error| raise(py, &error))?;
        Ok(Self { inner })
    }

    /// Read a model from KDL text.
    #[staticmethod]
    #[pyo3(signature = (text, trust_model_security))]
    fn from_kdl(py: Python<'_>, text: &str, trust_model_security: bool) -> PyResult<Self> {
        let inner = py
            .detach(|| CoreModel::from_kdl(text, trust_model_security))
            .map_err(|error| raise(py, &error))?;
        Ok(Self { inner })
    }

    /// `"bpe"` or `"char"`.
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().as_str()
    }

    /// Number of defined tokens.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Bytes of token `token_id`, or `None` if it is not defined.
    fn token_bytes<'py>(&self, py: Python<'py>, token_id: u32) -> Option<Bound<'py, PyBytes>> {
        self.inner
            .token_bytes(token_id)
            .map(|bytes| PyBytes::new(py, bytes))
    }

    /// The model as KDL text.
    fn to_kdl(&self, py: Python<'_>) -> String {
        py.detach(|| self.inner.to_kdl())
    }

    /// Write the model to `path`.
    #[pyo3(signature = (path, overwrite))]
    fn save(&self, py: Python<'_>, path: PathBuf, overwrite: bool) -> PyResult<()> {
        py.detach(|| self.inner.save(&path, overwrite))
            .map_err(|error| raise(py, &error))
    }

    /// Encode one text.
    fn encode(&self, py: Python<'_>, text: &str) -> PyResult<Vec<u32>> {
        py.detach(|| self.inner.encode(text))
            .map_err(|error| raise(py, &error))
    }

    /// Encode many texts across `threads` workers (`0` means every core).
    #[pyo3(signature = (texts, threads))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        threads: usize,
    ) -> PyResult<Vec<Vec<u32>>> {
        let borrowed: Vec<&str> = texts.iter().map(String::as_str).collect();
        py.detach(|| self.inner.encode_batch(&borrowed, threads))
            .map_err(|error| raise(py, &error))
    }

    /// Concatenate the bytes of `ids`.
    fn decode<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.inner.decode(&ids))
            .map_err(|error| raise(py, &error))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Concatenate the bytes of `ids` and require valid UTF-8.
    fn decode_str(&self, py: Python<'_>, ids: Vec<u32>) -> PyResult<String> {
        py.detach(|| self.inner.decode_string(&ids))
            .map_err(|error| raise(py, &error))
    }

    /// Decode, require valid UTF-8, and apply the hidden-character policy
    /// named by `hidden` (`"reject"`, `"strip"`, or `"allow"`).
    #[pyo3(signature = (ids, hidden))]
    fn decode_checked(&self, py: Python<'_>, ids: Vec<u32>, hidden: &str) -> PyResult<String> {
        let policy = parse_hidden_policy(hidden).map_err(|error| raise(py, &error))?;
        py.detach(|| self.inner.decode_checked(&ids, policy))
            .map_err(|error| raise(py, &error))
    }
}

/// The compiled extension module.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Model>()?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
