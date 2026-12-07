"""MapleBPE: a strict, fast tokenizer.

Byte-level BPE with SuperBPE training and a character-level tokenizer, backed
by a Rust implementation that uses every core and rejects hidden Unicode by
default.

    >>> from maplebpe import Tokenizer
    >>> tokenizer = Tokenizer.train("ab ab ab", 260)
    >>> tokenizer.decode_str(tokenizer.encode("ab"))
    'ab'
"""

from __future__ import annotations

from . import _native
from .errors import (
    CombiningMarkRunError,
    DecodeError,
    HiddenCharacterError,
    InternalError,
    InvalidArgumentError,
    InvalidUtf8Error,
    IoError,
    LimitExceededError,
    MapleBpeError,
    ModelError,
    UnknownTokenError,
    UnsupportedError,
    UntrustedModelError,
)
from .tokenizer import Kind, Tokenizer

__version__: str = _native.__version__

__all__ = [
    "CombiningMarkRunError",
    "DecodeError",
    "HiddenCharacterError",
    "InternalError",
    "InvalidArgumentError",
    "InvalidUtf8Error",
    "IoError",
    "Kind",
    "LimitExceededError",
    "MapleBpeError",
    "ModelError",
    "Tokenizer",
    "UnknownTokenError",
    "UnsupportedError",
    "UntrustedModelError",
    "__version__",
]
