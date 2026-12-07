# maplebpe-formats

Reads and writes MapleBPE tokenizers: KDL model files, Hugging Face
`tokenizer.json` (byte-level BPE), and tiktoken vocabularies.

Every reader validates what it reads and refuses anything it cannot reproduce
exactly. Every file read is size-limited, and every write goes through a
temporary file and a rename.

Most programs should depend on [`maplebpe`](https://crates.io/crates/maplebpe)
instead, which re-exports this crate behind its default `formats` feature.

Licensed GPL-3.0-or-later. Source: <https://github.com/TheMapleseed/MapleBPE>
