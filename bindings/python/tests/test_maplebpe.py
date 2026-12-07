"""Behavioural tests for the maplebpe Python package."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

import maplebpe
from maplebpe import (
    CombiningMarkRunError,
    DecodeError,
    HiddenCharacterError,
    InvalidArgumentError,
    InvalidUtf8Error,
    IoError,
    MapleBpeError,
    ModelError,
    Tokenizer,
    UnknownTokenError,
    UntrustedModelError,
)

CORPUS = "the cat sat on the mat. the cat ate the rat. " * 20


@pytest.fixture(scope="module")
def bpe() -> Tokenizer:
    return Tokenizer.train(CORPUS, 300, specials=["<e>"])


@pytest.fixture(scope="module")
def chars() -> Tokenizer:
    return Tokenizer.train(CORPUS, 300, kind="char")


def test_version_and_exports() -> None:
    assert isinstance(maplebpe.__version__, str)
    assert maplebpe.__version__.count(".") == 2
    for name in maplebpe.__all__:
        assert hasattr(maplebpe, name), name


@pytest.mark.parametrize("fixture", ["bpe", "chars"])
def test_round_trip_for_both_kinds(fixture: str, request: pytest.FixtureRequest) -> None:
    tokenizer: Tokenizer = request.getfixturevalue(fixture)
    ids = tokenizer.encode("the cat sat")
    assert all(isinstance(i, int) for i in ids)
    assert tokenizer.decode_str(ids) == "the cat sat"
    assert tokenizer.decode(ids) == b"the cat sat"
    assert tokenizer.vocab_size > 0
    assert tokenizer.kind == ("bpe" if fixture == "bpe" else "char")


def test_repr_and_direct_construction(bpe: Tokenizer) -> None:
    assert repr(bpe) == f"Tokenizer(kind='bpe', vocab_size={bpe.vocab_size})"
    with pytest.raises(TypeError, match="cannot be constructed directly"):
        Tokenizer()


def test_special_tokens_are_plain_text_by_default(bpe: Tokenizer) -> None:
    # The model declares "<e>", but parsing specials is off unless the model
    # file turns it on, so "<e>" in user text is just text.
    ids = bpe.encode("a <e> b")
    assert bpe.decode_str(ids) == "a <e> b"
    assert len(ids) > 3


def test_hidden_characters_are_rejected_with_details(bpe: Tokenizer) -> None:
    with pytest.raises(HiddenCharacterError) as raised:
        bpe.encode("a\u200bb")
    error = raised.value
    assert error.code == "HIDDEN_CHARACTER"
    assert error.codepoint == 0x200B
    assert error.byte_offset == 1
    assert error.index is None
    assert isinstance(error, MapleBpeError)
    assert "U+200B" in error.message


def test_combining_mark_runs_are_a_hidden_character_error(bpe: Tokenizer) -> None:
    with pytest.raises(CombiningMarkRunError) as raised:
        bpe.encode("e" + "\u0301" * 40)
    assert isinstance(raised.value, HiddenCharacterError)
    assert raised.value.code == "COMBINING_MARK_RUN"


def test_batches_keep_order_and_report_the_failing_item(bpe: Tokenizer) -> None:
    texts = ["the cat", "the mat", "the rat"]
    assert bpe.encode_batch(texts) == [bpe.encode(t) for t in texts]
    assert bpe.encode_batch(texts, threads=1) == bpe.encode_batch(texts, threads=4)
    assert bpe.encode_batch([]) == []
    with pytest.raises(HiddenCharacterError) as raised:
        bpe.encode_batch(["fine", "bad\u202e", "worse\u200b"], threads=2)
    assert raised.value.index == 1
    assert raised.value.message.startswith("item 1:")


def test_thread_counts_are_bounded(bpe: Tokenizer) -> None:
    assert bpe.encode_batch(["x"], threads=1024) == [bpe.encode("x")]
    with pytest.raises(InvalidArgumentError):
        bpe.encode_batch(["x"], threads=1025)
    with pytest.raises(OverflowError):
        bpe.encode_batch(["x"], threads=-1)


def test_decode_failures_are_typed(bpe: Tokenizer) -> None:
    with pytest.raises(UnknownTokenError):
        bpe.decode([2**32 - 1])
    with pytest.raises(InvalidUtf8Error) as raised:
        bpe.decode_str([0xC3])
    assert isinstance(raised.value, DecodeError)
    assert isinstance(raised.value, ValueError)
    assert bpe.decode([0xC3]) == b"\xc3"


def test_decode_checked_refuses_hidden_output(bpe: Tokenizer) -> None:
    # Byte tokens spell any sequence, including a Unicode tag character.
    smuggled = list(b"ok\xf3\xa0\x81\xa8")  # U+E0068
    with pytest.raises(HiddenCharacterError) as raised:
        bpe.decode_checked(smuggled)
    assert raised.value.codepoint == 0xE0068
    assert bpe.decode_checked(smuggled, hidden="strip") == "ok"
    with pytest.raises(HiddenCharacterError) as raised:
        bpe.decode_checked(list(b"a\rb"))
    assert raised.value.codepoint == 0x000D
    assert bpe.encode("a\r\nb")  # Windows CRLF is fine
    with pytest.raises(InvalidArgumentError):
        bpe.decode_checked([97], hidden="nope")  # type: ignore[arg-type]


def test_ids_out_of_range_use_standard_python_errors(bpe: Tokenizer) -> None:
    with pytest.raises(OverflowError):
        bpe.decode([-1])
    with pytest.raises(OverflowError):
        bpe.decode([2**32])
    with pytest.raises(TypeError):
        bpe.decode(["a"])  # type: ignore[list-item]


def test_bare_strings_and_bytes_are_never_treated_as_sequences(bpe: Tokenizer) -> None:
    with pytest.raises(TypeError, match="not a bare str"):
        bpe.encode_batch("abc")
    with pytest.raises(TypeError, match="not a bare str"):
        Tokenizer.train(CORPUS, 300, specials="<e>")
    with pytest.raises(TypeError, match="not bytes"):
        bpe.decode(b"abc")  # bytes is a Sequence[int], so only the runtime refuses it
    with pytest.raises(TypeError, match="not str"):
        bpe.decode_str("abc")  # type: ignore[arg-type]


def test_token_bytes(bpe: Tokenizer) -> None:
    assert bpe.token_bytes(97) == b"a"
    assert bpe.token_bytes(2**32 - 1) is None
    with pytest.raises(OverflowError):
        bpe.token_bytes(-1)


def test_training_arguments_are_validated() -> None:
    with pytest.raises(InvalidArgumentError):
        Tokenizer.train(CORPUS, 10)
    with pytest.raises(InvalidArgumentError):
        Tokenizer.train(CORPUS, 300, specials=["<e>", "<e>"])
    with pytest.raises(InvalidArgumentError, match="kind must be"):
        Tokenizer.train(CORPUS, 300, kind="word")  # type: ignore[arg-type]
    with pytest.raises(HiddenCharacterError):
        Tokenizer.train("a\u200bb", 300)


def test_kdl_text_round_trips(bpe: Tokenizer, chars: Tokenizer) -> None:
    for tokenizer in (bpe, chars):
        restored = Tokenizer.from_kdl(tokenizer.to_kdl())
        assert restored.kind == tokenizer.kind
        assert restored.encode("the cat") == tokenizer.encode("the cat")
    with pytest.raises(ModelError):
        Tokenizer.from_kdl("not a model")
    with pytest.raises(ValueError):
        Tokenizer.from_kdl("")


def test_save_and_load(bpe: Tokenizer, tmp_path: Path) -> None:
    path = tmp_path / "model.kdl"
    bpe.save(path)
    with pytest.raises(IoError, match="already exists"):
        bpe.save(path)
    bpe.save(path, overwrite=True)
    loaded = Tokenizer.load(path)
    assert loaded.encode("the cat") == bpe.encode("the cat")
    assert Tokenizer.load(str(path)).vocab_size == bpe.vocab_size
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600, "new model files are owner-only"
    with pytest.raises(IoError):
        Tokenizer.load(tmp_path / "missing.kdl")


def test_a_model_that_weakens_security_needs_explicit_trust(tmp_path: Path) -> None:
    # Hand-edit a saved model so it strips hidden characters instead of
    # rejecting them, the way a hostile model file would.
    source = Tokenizer.train(CORPUS, 300)
    text = source.to_kdl()
    assert 'hidden="reject"' in text
    weakened = text.replace('hidden="reject"', 'hidden="strip"', 1)
    assert weakened != text

    with pytest.raises(UntrustedModelError) as raised:
        Tokenizer.from_kdl(weakened)
    assert raised.value.code == "UNTRUSTED_MODEL"
    assert isinstance(raised.value, ModelError)

    trusted = Tokenizer.from_kdl(weakened, trust_model_security=True)
    assert trusted.encode("the\u200b cat") == trusted.encode("the cat")

    path = tmp_path / "weak.kdl"
    path.write_text(weakened, encoding="utf-8")
    with pytest.raises(UntrustedModelError):
        Tokenizer.load(path)
    assert Tokenizer.load(path, trust_model_security=True).kind == "bpe"


def test_unicode_text_round_trips(bpe: Tokenizer) -> None:
    text = "naïve café 你好 🙂 \u00a0 end"
    assert bpe.decode_str(bpe.encode(text)) == text


def test_encoding_runs_in_parallel_threads(bpe: Tokenizer) -> None:
    expected = bpe.encode(CORPUS)
    results: list[list[int]] = []
    lock = threading.Lock()

    def work() -> None:
        ids = bpe.encode(CORPUS)
        with lock:
            results.append(ids)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 8
    assert all(ids == expected for ids in results)


def test_large_inputs_match_across_thread_counts(bpe: Tokenizer) -> None:
    big = CORPUS * 200
    lines = [line for line in big.split(". ") if line]
    assert bpe.encode_batch(lines, threads=1) == bpe.encode_batch(lines, threads=8)
    assert bpe.decode_str(bpe.encode(big)) == big
