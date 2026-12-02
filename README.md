# MapleBPE

A tokenizer written from scratch in Rust. It supports byte-level BPE (with
SuperBPE two-stage training) and character-level tokenization, and it reads
and writes Hugging Face `tokenizer.json` and OpenAI tiktoken vocabularies.

- **Native model format:** KDL (`.kdl`).
- **Security by default:** invisible, smuggling, control, private-use, tag, and
  variation-selector characters are rejected unless you choose otherwise.
  Special tokens are literal text unless you enable parsing.
- **Safe Rust:** every crate uses `#![forbid(unsafe_code)]`. Model files are
  size-capped and validated before use.
- **Parallel by default:** training and encoding use Rayon. The CLI runs on a
  Tokio runtime for file and stream I/O.

## Crates

| Crate | Purpose |
|---|---|
| `tok-core` | Shared traits, hidden-character policy, special tokens, parallel helpers |
| `tok-bpe` | Byte-level BPE: training, merge engine, pretokenizers |
| `tok-char` | Character-level tokenizer |
| `tok-formats` | KDL, Hugging Face, tiktoken, and async I/O |
| `tok-cli` | The `bpe` command-line tool |
| `bench/` | Out-of-workspace benchmark against other tokenizers |

## Usage

```sh
cargo build --release -p tok-cli

# Train a SuperBPE model
bpe train --vocab-size 32000 --output model.kdl corpus.txt

# Encode and decode
bpe encode --model model.kdl --text "hello world"
bpe decode --model model.kdl --ids 15339,1917

# Import an OpenAI tiktoken vocabulary, then export it to Hugging Face format
bpe import --format tiktoken --pretokenizer cl100k \
    --input cl100k_base.tiktoken --output cl100k.kdl
bpe export --format hf --model cl100k.kdl --output cl100k.json
```

Run `bpe help` for every command and option.

## Shipped models

`models/` contains two byte-level SuperBPE models trained on the Rust `core`
and `std` source code. They are licensed under GPL-3.0-or-later, and the
training data is attributed in [NOTICE](NOTICE). Rebuild them with
`scripts/train-rust-std.sh`.

| File | Vocabulary |
|---|---|
| `models/rust-std-superword-32k.kdl` | 32,000 |
| `models/rust-std-superword-128k.kdl` | 128,000 |

## Benchmarks

Encoding throughput on `cl100k_base` (100,256 tokens), using a 2.41 MB corpus
of 68,950 lines. Every implementation produced the same 637,758 token ids
before timing. The numbers are the median of 5 runs after a warm-up.

Test machine: 10-core Apple Silicon Mac, Rust 1.100.1, release build.

**Single thread**

| Implementation | Throughput | Median time |
|---|---:|---:|
| Hugging Face `tokenizers` | 845 MB/s | 2.8 ms |
| **MapleBPE `encode`** | **240 MB/s** | **10.0 ms** |
| tiktoken-rs | 33 MB/s | 73.8 ms |
| minbpe-style reference (naive) | 22 MB/s | 111.1 ms |

**Ten threads**

| Implementation | Throughput | Median time |
|---|---:|---:|
| **MapleBPE `encode_parallel`** (one large document) | **959 MB/s** | **2.5 ms** |
| **MapleBPE `encode_batch`** (line by line) | **638 MB/s** | **3.8 ms** |
| Hugging Face `tokenizers` batch | 303 MB/s | 7.9 ms |
| tiktoken-rs batch | 45 MB/s | 54.1 ms |

In these runs, MapleBPE is faster than tiktoken-rs on single-thread and batch
encoding, and faster than Hugging Face `tokenizers` on batch encoding. Hugging
Face is faster on a single thread (about 3.5x).

Not yet measured:
- The naive reference with multiple threads.
- Hugging Face's document-level parallel encoding. The multi-thread
  single-document comparison is therefore incomplete.

MapleBPE also checks every input for hidden characters, which the baseline
configurations used here do not do.

### Reproducing the benchmark

```sh
# 1. Get the tiktoken vocabulary
curl -LO https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

# 2. Convert it to MapleBPE and Hugging Face formats
cargo run -q --release -p tok-cli -- import --format tiktoken --pretokenizer cl100k \
    --input cl100k_base.tiktoken --output cl100k.kdl
cargo run -q --release -p tok-cli -- export --format hf --model cl100k.kdl --output cl100k.json

# 3. Run the benchmark on any UTF-8 text file
cd bench
cargo run --release -- ../cl100k.kdl ../cl100k_base.tiktoken ../cl100k.json corpus.txt 5
```

The benchmark runs outside the main workspace and has its own lock file. It
checks that every implementation agrees before it times anything, so a
mismatch stops the run before any numbers are printed.

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
scripts/evaluate.sh <train-corpus> <held-out-corpus> [vocab-size]
```

`scripts/evaluate.sh` checks thread-count determinism, exact round-trips on
held-out text, batch and single-line parity, hidden-character rejection,
corruption handling for damaged model files, and the character model.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
