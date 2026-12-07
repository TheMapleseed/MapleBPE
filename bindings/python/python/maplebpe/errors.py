"""Exceptions raised by maplebpe.

Every error maplebpe raises on purpose derives from :class:`MapleBpeError`.
Each carries a stable ``code`` string, so callers can branch on it without
parsing messages. Where it fits, an exception also derives from the matching
built-in (``ValueError`` for bad arguments and bad model files), so ordinary
``except ValueError`` handlers keep working.

The classes live in Python rather than in the native module so the native
crate can stay free of ``unsafe`` code; the native side builds them through
:func:`build_error`.
"""

from __future__ import annotations

__all__ = [
    "CombiningMarkRunError",
    "DecodeError",
    "HiddenCharacterError",
    "InternalError",
    "InvalidArgumentError",
    "InvalidUtf8Error",
    "IoError",
    "LimitExceededError",
    "MapleBpeError",
    "ModelError",
    "UnknownTokenError",
    "UnsupportedError",
    "UntrustedModelError",
    "build_error",
]


class MapleBpeError(Exception):
    """Base class for every error maplebpe raises on purpose."""

    code: str = "INTERNAL"
    """Stable machine-readable name of this error kind."""

    codepoint: int | None
    """Unicode scalar value of the offending character, when there is one."""

    byte_offset: int | None
    """Byte offset of the problem in the input, when there is one."""

    index: int | None
    """Position of the failing text in a batch, when the call was a batch."""

    def __init__(
        self,
        message: str,
        *,
        codepoint: int | None = None,
        byte_offset: int | None = None,
        index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.codepoint = codepoint
        self.byte_offset = byte_offset
        self.index = index

    @property
    def message(self) -> str:
        """The human-readable description."""
        return str(self.args[0]) if self.args else ""


class HiddenCharacterError(MapleBpeError):
    """Input held an invisible or formatting character the policy rejects."""

    code = "HIDDEN_CHARACTER"


class CombiningMarkRunError(HiddenCharacterError):
    """Input stacked too many combining marks in a row."""

    code = "COMBINING_MARK_RUN"


class DecodeError(MapleBpeError, ValueError):
    """Token ids could not be turned back into text."""

    code = "DECODE"


class UnknownTokenError(DecodeError):
    """An id passed to decode is not defined by the model."""

    code = "UNKNOWN_TOKEN"


class InvalidUtf8Error(DecodeError):
    """Decoded bytes were not valid UTF-8. ``decode`` returns the raw bytes."""

    code = "INVALID_UTF8"


class ModelError(MapleBpeError, ValueError):
    """A model file or text is malformed or internally inconsistent."""

    code = "INVALID_MODEL"


class UntrustedModelError(ModelError):
    """A model relaxes the default security settings and was not trusted.

    Pass ``trust_model_security=True`` only if you trust where it came from.
    """

    code = "UNTRUSTED_MODEL"


class InvalidArgumentError(MapleBpeError, ValueError):
    """An argument was out of range or unusable."""

    code = "INVALID_ARGUMENT"


class LimitExceededError(MapleBpeError):
    """An input or the work it implies exceeded a hard limit."""

    code = "LIMIT_EXCEEDED"


class IoError(MapleBpeError):
    """A filesystem operation failed."""

    code = "IO"


class UnsupportedError(MapleBpeError):
    """A valid request that this library does not support."""

    code = "UNSUPPORTED"


class InternalError(MapleBpeError):
    """A bug in maplebpe, not a bad input. Please report it."""

    code = "INTERNAL"


_BY_CODE: dict[str, type[MapleBpeError]] = {
    cls.code: cls
    for cls in (
        HiddenCharacterError,
        CombiningMarkRunError,
        DecodeError,
        UnknownTokenError,
        InvalidUtf8Error,
        ModelError,
        UntrustedModelError,
        InvalidArgumentError,
        LimitExceededError,
        IoError,
        UnsupportedError,
        InternalError,
    )
}


def build_error(
    code: str,
    message: str,
    codepoint: int | None,
    byte_offset: int | None,
    index: int | None,
) -> MapleBpeError:
    """Build the exception for a native error. Called from the native module."""
    cls = _BY_CODE.get(code, InternalError)
    return cls(message, codepoint=codepoint, byte_offset=byte_offset, index=index)
