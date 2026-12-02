# MapleBPE

A tokenizer written from scratch in Rust. It supports byte-level BPE (with
SuperBPE two-stage training) and character-level tokenization, and it reads
and writes Hugging Face `tokenizer.json` and OpenAI tiktoken vocabularies.

- **Native model format:** KDL (`.kdl`).
- **Security by default:** invisible, smuggling, control, private-use, tag, and
  variation-selector characters are rejected unless you choose otherwise (see
  [Hidden characters](#hidden-characters)). Special tokens are literal text
  unless you enable parsing.
- **Safe Rust:** every crate, including the benchmark, uses
  `#![forbid(unsafe_code)]`. Model files are size-capped and validated before
  use.
- **Untrusted input is bounded:** stdin, input files, and training corpora are
  read under size limits (1 GiB for encode and decode, 8 GiB for training; raise
  them with `--max-input-bytes`). Decoding streams its output, so its memory
  does not grow with the output size.
- **Untrusted model files cannot weaken security:** `bpe encode` refuses a model
  file that allows or strips hidden characters or parses special tokens unless
  you pass `--trust-model-security`. Libraries can enforce their own policy
  with `with_security`.
- **Safe terminal output:** on a terminal, `bpe decode` shows control, hidden,
  and invalid UTF-8 bytes as escapes (`--raw` turns this off). Pipes and files
  always get the exact bytes.
- **Safe writes:** `--output` is checked before any work starts. It must be a
  file in an existing directory and may not be one of the command's inputs.
  An existing file is refused unless `--force` is given (train, char-train,
  import, export). Files are written atomically, and new files are owner-only
  (mode 0600 on Unix); an existing file keeps its permissions.
- **Every core by default:** training, batch encoding, and single-document
  encoding use all cores through Rayon (`--threads 0`, the default). This
  covers every pretokenizer (GPT-2 included) and character models, and the
  output is identical for every thread count. The CLI runs on a Tokio runtime
  for file and stream I/O.

## Hidden characters

Tokenizers keep invisible characters as tokens, so a model can read text that
a person reviewing the input cannot see. Training defaults to `--hidden reject`
and records the policy in the model, so by default every training corpus and
every encoded input is refused if it contains any of these:

| Class | Examples | Abuse |
|---|---|---|
| Unicode tag characters | U+E0000..U+E007F | ASCII smuggling: an invisible copy of any ASCII text |
| Variation selectors | U+FE00..U+FE0F, U+E0100..U+E01EF | Byte smuggling, invisible jailbreak suffixes |
| Zero-width characters and invisible operators | U+200B..U+200D, U+2060..U+2064, U+FEFF | Binary encodings such as "Sneaky Bits" |
| Bidirectional controls | U+202A..U+202E, U+2066..U+2069 | Trojan Source reordering (CVE-2021-42574) |
| Blank-rendering characters | U+2800, U+3164, U+115F, U+1160, U+FFA0 | Look like spaces, but are not `\s` or default-ignorable |
| Controls, format characters, private use, noncharacters | `Cc`, `Cf`, `Co`, U+FFFE | Hidden markup and unrenderable data |
| More than 30 combining marks in a row | "Zalgo" stacks | Filter evasion; the UAX #15 stream-safe limit |

A test checks the table against the Unicode data in both directions. It must
cover every character in `Cc` (except tab, line feed and carriage return), `Cf`,
`Co`, `Zl`, `Zp`, `Default_Ignorable_Code_Point`, `Variation_Selector` and
`Noncharacter_Code_Point`. It also checks that nothing outside those classes is
hidden except the blank-rendering characters listed above. Rejection errors name
the class, for example
`Unicode tag character (ASCII smuggling) U+E0049 at byte 4`.

`--hidden strip` removes these characters, and any mark past the 30th in a run.
`--hidden allow` turns the check off for trusted input. `bpe encode` refuses
models trained with either unless you pass `--trust-model-security`.

Visible space lookalikes are not hidden: U+00A0 no-break space, U+1680,
U+2000..U+200A (en, em, thin, hair and others), U+202F, U+205F and U+3000.
They are ordinary `\s` whitespace, and some text uses them on purpose, as in
French punctuation spacing and CJK layout. They can still split one word into
different tokens or slip past filters that match plain spaces. Training with
`--fold-spaces` replaces every space separator (`Zs`) other than U+0020 with
U+0020, in the corpus and in every input the model encodes. The setting is
stored in the model (`fold-spaces=1` on its `security` node). Hugging Face
export reproduces it with a `Replace` normalizer, and tiktoken export is
refused because tiktoken cannot fold. Special tokens are found in the original
text, so folding cannot form one.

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
cargo build --release -p tok-cli   # the binary is ./target/release/bpe
cargo install --path crates/cli    # or put `bpe` on your PATH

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

Benchmarks use the `cl100k_base` vocabulary (100,256 tokens) on a 2.41 MB
corpus of 71,805 lines. Before any timing, every implementation must produce
the same token ids. The batch comparison also checks ids line by line against
Hugging Face and tiktoken-rs.

Test machine: 10-core Apple Silicon Mac, Rust 1.100.1, release build.

### Method

Speed on this machine changes by up to 2x within a single session, so separate
runs cannot be compared. The benchmark instead alternates the two
implementations in the same process, 15 times, and reports the median ratio of
each pair. Each library runs with its own parallelism enabled. Do not set
`TOKENIZERS_PARALLELISM=false` when timing batch encoding, because that
limits Hugging Face's threads.

### Results

**Single thread** (`encode_into` with a reused output buffer, for both libraries)

Paired median time ratio (MapleBPE / Hugging Face): **2.88x**. Hugging Face is
about 2.9x faster on a single thread. Absolute throughput on this machine
varied between runs by more than 2x, so only the ratio is reported.

We are behind here.

**Batch, 10 threads** (one line per item, ids verified identical)

| Comparison | Paired median time ratio | Result |
|---|---:|---|
| MapleBPE `encode_batch` vs Hugging Face `tokenizers` batch | 0.54 | MapleBPE **1.84x faster** |
| MapleBPE `encode_batch` vs tiktoken-rs batch | 0.07 | MapleBPE **14.5x faster** |

**Single large document, 10 threads** (MapleBPE `encode_parallel`)

About 1,010 MB/s in the latest run, from a separate run because it is not part of the paired
comparison. Hugging Face's API takes a batch of inputs and does not offer a
single-document parallel mode, so there is no like-for-like comparison.

### What this means

- In batch encoding, MapleBPE is faster than both Hugging Face `tokenizers`
  and tiktoken-rs on this benchmark.
- On a single thread, Hugging Face is faster, by about 2.9x.
- This is not a claim that MapleBPE is the fastest tokenizer overall. The
  single-thread gap is open, and the naive minbpe-style reference was not run
  in the paired comparison.
- MapleBPE also checks every input for hidden characters, which the baseline
  configurations used here do not do.
- The numbers above come from the latest run (15 paired rounds). Earlier runs
  on the same corpus gave batch ratios of 1.9x to 2.0x against Hugging Face and
  12.8x to 14.5x against tiktoken-rs, and single-thread ratios of 2.85x to 3.1x
  slower than Hugging Face.

### Reproducing the benchmark

```sh
# 1. Get the tiktoken vocabulary
curl -LO https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

# 2. Convert it to a .kdl model
cargo run -q --release -p tok-cli -- import --format tiktoken --pretokenizer cl100k \
    --input cl100k_base.tiktoken --output cl100k.kdl

# 3. Run the benchmark on any UTF-8 text file (leave TOKENIZERS_PARALLELISM unset).
#    The Hugging Face tokenizer is built in memory from the .kdl model.
cd bench
cargo run --release -- ../cl100k.kdl ../cl100k_base.tiktoken corpus.txt 15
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
held-out text, parity between all-core and one-thread encoding, batch and
single-line parity, rejection of each hidden-character class (zero-width, tag,
bidirectional, variation selector, blank-rendering, stacked marks), opt-in
space folding, refusal (exit code 1) of
damaged model files, and the character model.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
