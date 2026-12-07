# maplebpe

A tokenizer written from scratch in safe Rust. Byte-level BPE with
[SuperBPE](https://arxiv.org/abs/2503.13423) training, a character-level
tokenizer, and strict handling of invisible Unicode: hidden characters are
rejected by default in training data and in every input.

```rust
use maplebpe::{Bpe, Tokenizer};

let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
let ids = model.encode("ab").unwrap();
assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");
```

The `formats` feature (on by default) reads and writes KDL model files,
Hugging Face `tokenizer.json`, and tiktoken vocabularies. Large inputs are
encoded across every core, and the output is identical for every thread count.

Every crate published from this project uses `#![forbid(unsafe_code)]`.

This crate re-exports the smaller crates: `maplebpe-core`, `maplebpe-bpe`,
`maplebpe-char`, and `maplebpe-formats`. For a command-line tool, install
`maplebpe-cli` (the binary is `bpe`).

Benchmarks, the security model, and the Python and TypeScript packages are
described in the [project README](https://github.com/TheMapleseed/MapleBPE).

Licensed GPL-3.0-or-later.
