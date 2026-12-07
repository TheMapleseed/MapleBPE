"""The public :class:`Tokenizer`.

A thin, strict layer over the native model. It checks argument types before
anything crosses into Rust, so a bare ``str`` is never mistaken for a list of
texts and ``bytes`` are never mistaken for a list of token ids. What is
allowed (hidden characters, untrusted model files, size and thread limits) is
decided once, in Rust, and is identical in the TypeScript package.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal

from . import _native
from .errors import InvalidArgumentError

__all__ = ["Kind", "Tokenizer"]

Kind = Literal["bpe", "char"]
"""The two tokenizer families: byte-level BPE and character-level."""


def _texts(name: str, value: Sequence[str]) -> list[str]:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(
            f"{name} must be a sequence of str, not a bare {type(value).__name__}"
        )
    return list(value)


def _ids(value: Sequence[int]) -> list[int]:
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"ids must be a sequence of int, not {type(value).__name__}"
        )
    return list(value)


class Tokenizer:
    """A byte-level BPE or character-level tokenizer.

    Build one with :meth:`train`, :meth:`load`, or :meth:`from_kdl`. A
    tokenizer is immutable and safe to share between threads; encoding and
    decoding release the interpreter lock, so threads can run in parallel.

    Invisible and formatting characters are rejected by default, in training
    text and in everything encoded; see :class:`maplebpe.HiddenCharacterError`.
    """

    __slots__ = ("_model",)

    _model: _native.Model

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "Tokenizer cannot be constructed directly; use Tokenizer.train, "
            "Tokenizer.load, or Tokenizer.from_kdl"
        )

    @classmethod
    def _from_model(cls, model: _native.Model) -> Tokenizer:
        tokenizer = object.__new__(cls)
        tokenizer._model = model
        return tokenizer

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        *,
        specials: Sequence[str] = (),
        kind: Kind = "bpe",
    ) -> Tokenizer:
        """Train a tokenizer on ``text``.

        ``vocab_size`` counts the 256 byte tokens, the special tokens, and the
        merges. ``specials`` are tokens that are never split or merged. Byte
        level BPE uses the SuperBPE schedule. Training uses every core and
        produces the same model for any thread count.
        """
        return cls._from_model(
            _native.Model.train(kind, text, vocab_size, _texts("specials", specials))
        )

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trust_model_security: bool = False,
    ) -> Tokenizer:
        """Read a model file (``.kdl``).

        The file is size-limited and fully validated. A model that allows or
        strips hidden characters, or that parses special tokens, raises
        :class:`maplebpe.UntrustedModelError` unless ``trust_model_security``
        is true.
        """
        return cls._from_model(_native.Model.load(path, trust_model_security))

    @classmethod
    def from_kdl(
        cls, text: str, *, trust_model_security: bool = False
    ) -> Tokenizer:
        """Read a model from KDL text, with the same checks as :meth:`load`."""
        return cls._from_model(_native.Model.from_kdl(text, trust_model_security))

    @property
    def kind(self) -> Kind:
        """``"bpe"`` or ``"char"``."""
        kind = self._model.kind
        if kind == "bpe":
            return "bpe"
        return "char"

    @property
    def vocab_size(self) -> int:
        """Number of defined tokens."""
        return self._model.vocab_size

    def encode(self, text: str) -> list[int]:
        """Turn ``text`` into token ids."""
        return self._model.encode(text)

    def encode_batch(self, texts: Sequence[str], *, threads: int = 0) -> list[list[int]]:
        """Encode many texts across ``threads`` workers (0 means every core).

        Results are in input order. If any text fails, the error for the first
        failing text is raised and its ``index`` says which one it was.
        """
        return self._model.encode_batch(_texts("texts", texts), threads)

    def decode(self, ids: Sequence[int]) -> bytes:
        """Concatenate the bytes of ``ids``. Never fails on invalid UTF-8."""
        return self._model.decode(_ids(ids))

    def decode_str(self, ids: Sequence[int]) -> str:
        """Concatenate the bytes of ``ids`` and require valid UTF-8."""
        return self._model.decode_str(_ids(ids))

    def decode_checked(
        self,
        ids: Sequence[int],
        *,
        hidden: Literal["reject", "strip", "allow"] = "reject",
    ) -> str:
        """Decode to text and apply the hidden-character policy.

        Encoding already refuses hidden characters in input. Decoded text can
        still hold them when ``ids`` come from elsewhere (for example a
        language-model output), because the byte tokens can spell any sequence.
        ``hidden`` is ``"reject"`` (default), ``"strip"``, or ``"allow"``.
        """
        if hidden not in ("reject", "strip", "allow"):
            raise InvalidArgumentError(
                f"hidden must be 'reject', 'strip', or 'allow', not {hidden!r}"
            )
        return self._model.decode_checked(_ids(ids), hidden)

    def token_bytes(self, token_id: int) -> bytes | None:
        """Bytes of one token, or ``None`` if the id is not defined."""
        return self._model.token_bytes(token_id)

    def to_kdl(self) -> str:
        """The model as KDL text."""
        return self._model.to_kdl()

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Write the model to ``path`` as KDL.

        The write is atomic. An existing file is not replaced unless
        ``overwrite`` is true; new files are readable only by their owner on
        Unix.
        """
        self._model.save(path, overwrite)

    def __repr__(self) -> str:
        return f"Tokenizer(kind={self.kind!r}, vocab_size={self.vocab_size})"
