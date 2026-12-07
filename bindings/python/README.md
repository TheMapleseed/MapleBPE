# maplebpe (Python)

A strict, fast tokenizer for Python, backed by a Rust implementation.
Byte-level BPE with [SuperBPE](https://arxiv.org/abs/2503.13423) training and a
character-level tokenizer. Large inputs are encoded across every core, and the
output is identical for any thread count.

Invisible and formatting characters (zero-width characters, Unicode tag
characters, bidirectional controls, and similar) are **rejected by default**, in
training text and in everything you encode.

```python
from maplebpe import Tokenizer, HiddenCharacterError

tokenizer = Tokenizer.train(open("corpus.txt", encoding="utf-8").read(), 32_000)
ids = tokenizer.encode("hello world")
assert tokenizer.decode_str(ids) == "hello world"

tokenizer.save("model.kdl")
tokenizer = Tokenizer.load("model.kdl")

try:
    tokenizer.encode("looks\u200bfine")  # a zero-width space
except HiddenCharacterError as error:
    print(error.code, hex(error.codepoint or 0), error.byte_offset)
```

## API

| | |
|---|---|
| `Tokenizer.train(text, vocab_size, *, specials=(), kind="bpe")` | Train a model. `kind` is `"bpe"` or `"char"`. |
| `Tokenizer.load(path, *, trust_model_security=False)` | Read a `.kdl` model file. |
| `Tokenizer.from_kdl(text, *, trust_model_security=False)` | Read a model from KDL text. |
| `encode(text)` / `encode_batch(texts, *, threads=0)` | Token ids. `threads=0` uses every core. |
| `decode(ids)` / `decode_str(ids)` | Bytes, or text that must be valid UTF-8. |
| `token_bytes(id)`, `vocab_size`, `kind` | Inspect the model. |
| `save(path, *, overwrite=False)` / `to_kdl()` | Write the model as KDL. |

The package is fully typed (`py.typed`) and checked with `mypy --strict`.

## Security defaults

- **Hidden characters raise `HiddenCharacterError`.** It carries `codepoint`,
  `byte_offset`, and, for a batch, the `index` of the failing text.
- **A model file cannot quietly weaken the checks.** A model that allows or
  strips hidden characters, or parses special tokens, raises
  `UntrustedModelError` unless you pass `trust_model_security=True`.
- **Everything is bounded.** Model files, texts, training corpora, and thread
  counts have hard limits and raise `LimitExceededError` or
  `InvalidArgumentError`.
- **`save` never replaces a file** unless you pass `overwrite=True`. Writes are
  atomic, and new files are readable only by their owner on Unix.
- **No `unsafe` code.** The native extension is compiled with
  `#![forbid(unsafe_code)]`.

Every error derives from `MapleBpeError` and has a stable `code` string.

## Building

The supported platform is Linux on x86_64. The package is built with
[maturin](https://www.maturin.rs), and one `abi3` wheel works on every Python
from 3.9 on.

```sh
pip install maturin
maturin develop          # build and install into the active virtualenv
maturin build --release  # build a wheel into target/wheels
```

Licensed GPL-3.0-or-later. Source: <https://github.com/TheMapleseed/MapleBPE>
