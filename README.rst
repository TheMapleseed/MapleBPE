========
MapleBPE
========

.. image:: MapleBPE.jpeg
   :alt: MapleBPE encoder tokenizer: input text split into bytes, merged by BPE, looked up in the vocabulary, and emitted as token ids
   :width: 100%

A tokenizer written from scratch in Rust, built to **chew through documents
fast**. Give it one large document and it spreads the work across every core,
with identical output for any thread count. It is also strict about what text it
is willing to read. Use it from **Rust**, **Python**, **TypeScript**, or the
command line.

It trains and runs byte-level BPE (including
`SuperBPE <https://arxiv.org/abs/2503.13423>`_ training) and a simple
character-level tokenizer. It reads and writes OpenAI tiktoken
vocabularies, so you can bring a model in, check it, and send it back out. Its
own model files are KDL. The libraries, the command-line tool and both bindings
do not read or write JSON; only the benchmark crate builds JSON, in memory, to
feed Hugging Face's ``tokenizers`` for comparison.

Speed at a glance
=================

Time ratios against the other libraries on the same machine, same vocabulary
(``cl100k_base``), and same 2.41 MB corpus. Every library must produce identical
token ids before any timing counts. The target is **Linux on x86_64**, and the
only x86_64 figures so far come from an **emulated** run; see the warning below.

.. list-table::
   :header-rows: 1
   :widths: 38 24 24 14

   * - What
     - x86_64, **emulated** (2 runs)
     - Apple Silicon, native (4 runs)
     - Bare-metal x86_64
   * - One large document, all cores, vs Hugging Face
     - **2.04x** and **2.13x** faster
     - 1.90x to 2.08x faster
     - not measured
   * - Batch of lines, 10 threads, vs Hugging Face
     - 1.85x and 2.11x faster
     - 2.18x to 2.28x faster
     - not measured
   * - Batch of lines, 10 threads, vs tiktoken-rs
     - 8.7x and 9.1x faster
     - 11.7x to 15.0x faster
     - not measured
   * - Single thread, vs Hugging Face
     - 1.83x and 1.91x **slower**
     - 3.10x to 3.13x **slower**
     - not measured
   * - One large document throughput, 10 threads
     - about 650 MB/s
     - about 1,250 MB/s
     - not measured

.. warning::

   The "emulated" column is the project's x86_64 binary running on an Apple
   Silicon Mac through Rosetta (the CPU reports itself as ``VirtualApple``). It
   is real x86_64 machine code and the correctness check passed on it, but
   Rosetta translates instructions, so its timings are not what an x86_64
   processor would give. It is the only x86_64 reading we have, and it is shown
   because it is the closest to the target, not because it can be trusted. The
   last column stays empty until ``scripts/bench.sh`` runs on real hardware.

The goal is document throughput, and in every run that has been measured, the
many-core document and batch paths beat Hugging Face and tiktoken-rs. One thread
is where MapleBPE loses, on every platform measured. The `Benchmarks`_ section
below has the method, every run, and the caveats.

Benchmarks
==========

MapleBPE targets **Linux on x86_64**. That is the platform CI runs on, and the
one its benchmark numbers are meant to describe.

**No bare-metal x86_64 measurements have been recorded yet.** This section will
lead with them once ``scripts/bench.sh`` has run on real hardware; see
`Reproduce it`_. Until then, the figures are the emulated x86_64 runs and the
Apple Silicon reference runs below. The platform changes the picture more than
you might expect: the emulated x86_64 runs showed a single-thread gap of about
1.9x where Apple Silicon showed 3.1x. Do not assume ratios carry over from one
platform to another.

**Method.** Every run compares MapleBPE with Hugging Face ``tokenizers`` and
tiktoken-rs on the ``cl100k_base`` vocabulary (100,256 tokens) and a 2.41 MB
corpus of 71,805 lines. Before any timing, every library must produce exactly
the same token ids as the others. A mismatch stops the run before it prints a
number. Speed on a shared or laptop machine drifts by as much as 2x within a
session, so the benchmark alternates two libraries in the same process, 15
times, and reports the median time ratio of the pairs. A ratio below 1.0 means
MapleBPE is faster. Leave ``TOKENIZERS_PARALLELISM`` unset when you time batch
encoding.

Two caveats apply on any machine:

- **MapleBPE does extra work.** It checks every input for hidden characters.
  Hugging Face and tiktoken-rs do not, so the comparison favours them slightly.
- **The large-input wins need several cores.** Pinned to one thread, MapleBPE
  was slower than Hugging Face on every machine measured so far. Closing that
  gap is open work; see `TODO.kdl <TODO.kdl>`_.

x86_64 under emulation (Rosetta)
--------------------------------

The x86_64 build run in a ``linux/amd64`` container on an Apple Silicon Mac
(Linux kernel x86_64, Rust 1.100.1, release build, 10 threads). Rosetta
translated the instructions, and the container reported no AVX2. Correctness is
real: on both runs all three libraries produced the same 648,571 tokens, and
the batch ids matched on every line. The timings are not trustworthy in
absolute terms, and the run-to-run spread is wider than on native hardware
(batch against Hugging Face moved from 1.85x to 2.11x).

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Comparison (median of 15 interleaved pairs)
     - Run 1
     - Run 2
   * - One large document, all cores, vs Hugging Face
     - 2.04x faster
     - 2.13x faster
   * - Batch of lines, 10 threads, vs Hugging Face
     - 1.85x faster
     - 2.11x faster
   * - Batch of lines, 10 threads, vs tiktoken-rs
     - 8.68x faster
     - 9.09x faster
   * - Single thread, vs Hugging Face
     - 1.83x slower
     - 1.91x slower

Throughput in megabytes per second (higher is better), run 1 and run 2:

.. list-table::
   :header-rows: 1

   * - Implementation
     - 1 thread
     - 10 threads, batch
     - 10 threads, one document
   * - MapleBPE
     - 170 and 149
     - 521 and 457
     - 646 and 649
   * - Hugging Face ``tokenizers``
     - 299 and 306
     - 171 and 180
     - (one thread)
   * - tiktoken-rs
     - 22 and 22
     - 39 and 38
     - (one thread)
   * - naive minbpe (reference)
     - 13 and 14
     - n/a
     - n/a

The hidden-character scan ran at about 2.2 to 2.3 GB/s here.

Reference: Apple Silicon (not the target platform)
--------------------------------------------------

Measured on a 10-core Apple Silicon Mac (Rust 1.100.1, release build). These are
kept as a record and a sanity check, not as the project's performance.

- **Many cores: MapleBPE was faster.** About 2x faster than Hugging Face on one
  large document, 2.2x to 2.3x on a batch of lines, and 12x to 15x faster than
  tiktoken-rs.
- **One core: MapleBPE was slower.** About 3.1x slower than Hugging Face.

Each row is the median time ratio of 15 interleaved pairs, repeated in four
separate runs.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Comparison
     - Run 1
     - Run 2
     - Run 3
     - Run 4
   * - One large document, all cores, vs Hugging Face
     - 1.90x faster
     - 1.96x faster
     - 2.08x faster
     - 1.99x faster
   * - Batch of lines, 10 threads, vs Hugging Face
     - 2.18x faster
     - 2.27x faster
     - 2.28x faster
     - 2.28x faster
   * - Batch of lines, 10 threads, vs tiktoken-rs
     - 13.4x faster
     - 13.0x faster
     - 15.0x faster
     - 11.7x faster
   * - Single thread, vs Hugging Face
     - 3.10x slower
     - 3.11x slower
     - 3.13x slower
     - 3.10x slower

Throughput from the middle run, so you can see the absolute scale (megabytes per
second; higher is better):

.. list-table::
   :header-rows: 1

   * - Implementation
     - 1 thread
     - 10 threads, batch
     - 10 threads, one document
   * - MapleBPE
     - 243
     - 649
     - 1,250
   * - Hugging Face ``tokenizers``
     - 419
     - 208
     - (one thread)
   * - tiktoken-rs
     - 32
     - 36
     - (one thread)
   * - naive minbpe (reference)
     - 19
     - n/a
     - n/a

Notes on these runs:

- Run 4 was taken while the machine was visibly busier (MapleBPE's one-thread
  rate fell from about 243 to 165 MB/s) and the ratios barely moved. That is why
  the benchmark reports ratios.
- Hugging Face's batch mode was slower than its single thread on this corpus
  with its own threading turned on. That is how the library behaved, not a
  mistake in the harness.
- About three quarters of single-thread encode time is the merge step. The
  hidden-character scan runs at roughly 2.4 to 2.9 GB/s and is not the
  bottleneck.

Reproduce it
------------

On Linux x86_64 bare metal, one command does everything below and records the
machine it ran on:

.. code-block:: sh

   scripts/bench.sh corpus.txt          # any UTF-8 text file; 15 pairs, 3 runs

It downloads the vocabulary and checks its SHA-256, builds the model and the
benchmark, and writes a results file. It refuses to run on a virtual machine, an
emulated or translated CPU (such as Rosetta), or any other platform, because
timings from those say nothing about the real hardware. The steps by hand:

.. code-block:: sh

   # 1. Get the tiktoken vocabulary
   curl -LO https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

   # 2. Convert it to a .kdl model
   cargo run -q --release -p maplebpe-cli -- import --format tiktoken --pretokenizer cl100k \
       --input cl100k_base.tiktoken --output cl100k.kdl

   # 3. Run the benchmark on any UTF-8 text file (leave TOKENIZERS_PARALLELISM unset)
   cd bench
   cargo run --release -- ../cl100k.kdl ../cl100k_base.tiktoken corpus.txt 15

The benchmark lives outside the main workspace and has its own lock file. The
absolute numbers depend on your corpus and machine; the ratios are what carry
over.

Why you might want it
=====================

- **It is built for many cores.** Large inputs are spread across every core, and
  the output is the same for any thread count. See `Benchmarks`_ for what has and
  has not been measured on x86_64.
- **It does not read invisible text.** Zero-width characters, Unicode tag
  characters, bidirectional controls and similar tricks are rejected by default,
  in training data and in anything you encode. A tokenizer that keeps those
  characters lets a model read text that a human reviewer cannot see. See
  `Hidden characters`_.
- **No hand-written unsafe code.** Every Rust crate uses
  ``#![forbid(unsafe_code)]``, except the Node addon, which uses
  ``#![deny(unsafe_code)]`` because the glue generated by napi-rs contains
  ``unsafe``. See `Using it from TypeScript`_.
- **Hostile files are expected.** Model files are size-capped and validated.
  Input is read under size limits. A model file cannot quietly turn the security
  checks off.
- **Same answer every time.** Output is identical for every thread count.
- **Models are KDL.** The native model format is `KDL <https://kdl.dev>`_, which
  is easy to read and diff.
- **Strict wrappers.** The Python and TypeScript packages are fully typed
  (``mypy --strict`` and TypeScript ``strict``), share one implementation of the
  security rules, and raise the same typed errors with the same codes.

Supported platform
==================

**Linux on x86_64.** It is the only platform CI builds and tests on, the only one
the Node addon is built for (``maplebpe.linux-x64.node``), and the one the
benchmarks are for. The Rust code has no architecture-specific paths, so it will
likely build elsewhere, but nothing else is tested or supported, and the Node
package declares ``os: linux`` and ``cpu: x64`` so npm refuses it on other
systems.

Try it
======

You need Rust 1.88 or newer. The project uses edition 2024.

.. code-block:: sh

   git clone https://github.com/TheMapleseed/MapleBPE
   cd MapleBPE
   cargo build --release -p maplebpe-cli      # the binary is ./target/release/bpe

Use the shipped model, a 1,048,576-token vocabulary trained on Rust code:

.. code-block:: sh

   bpe encode --model models/rust-superword.kdl --text "fn main() {}"
   # prints token ids; feed them back in to get the text again
   bpe decode --model models/rust-superword.kdl --ids <the ids from above>

Or train your own on any UTF-8 text:

.. code-block:: sh

   bpe train --vocab-size 32000 --output model.kdl corpus.txt
   bpe encode --model model.kdl --text "hello world"

``bpe help`` lists every command and option.

Using it from Rust
==================

The workspace is set up to publish as crates.io packages, and ``cargo package``
verifies every one. Until a release is published, depend on it by git:

.. code-block:: toml

   [dependencies]
   maplebpe = { git = "https://github.com/TheMapleseed/MapleBPE" }

Once published, ``cargo add maplebpe`` and ``cargo install maplebpe-cli`` are the
equivalents.

.. code-block:: rust

   use maplebpe::{Bpe, Tokenizer};

   let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
   let ids = model.encode("ab").unwrap();
   assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");

``maplebpe`` is a facade that re-exports the pieces: ``maplebpe::bpe``,
``maplebpe::char``, ``maplebpe::core``, and (with the default ``formats``
feature) ``maplebpe::formats``. To reuse one output buffer across calls, use
``Bpe::encode_into``. To save or load a model file, use
``maplebpe::formats::save_bpe`` and ``maplebpe::formats::load``.

Encoding spreads large inputs across every core by default. If you need to cap
it, ``Bpe::encode_parallel_into(text, threads, &mut out)`` takes a thread count,
and ``0`` means all cores.

Using it from Python
====================

.. code-block:: sh

   pip install maturin
   cd bindings/python
   maturin develop --release     # builds the extension into the active virtualenv

One ``abi3`` wheel per platform works on Python 3.9 and later
(``maturin build --release`` makes it). The package ships ``py.typed`` and passes
``mypy --strict``.

.. code-block:: python

   from maplebpe import Tokenizer, HiddenCharacterError

   tokenizer = Tokenizer.train(open("corpus.txt", encoding="utf-8").read(), 32_000)
   ids = tokenizer.encode("hello world")
   assert tokenizer.decode_str(ids) == "hello world"

   tokenizer.save("model.kdl")
   tokenizer = Tokenizer.load("model.kdl")

   try:
       tokenizer.encode("looks\u200bfine")      # a zero-width space
   except HiddenCharacterError as error:
       print(error.code, error.codepoint, error.byte_offset)

The GIL is released while native code runs, so encoding scales across Python
threads. See `bindings/python/README.md <bindings/python/README.md>`_ for the
full API.

Using it from TypeScript
========================

.. code-block:: sh

   cd bindings/node
   npm install
   npm run build     # compiles the native addon, then the TypeScript
   npm test

Node 20 or newer. The package has no runtime dependencies and ships its own type
declarations. It is built with ``strict``, ``noUncheckedIndexedAccess`` and
``exactOptionalPropertyTypes``.

.. code-block:: ts

   import { Tokenizer, HiddenCharacterError } from "maplebpe";
   import { readFileSync } from "node:fs";

   const tokenizer = Tokenizer.train(readFileSync("corpus.txt", "utf8"), 32_000);
   const ids = tokenizer.encode("hello world");      // Uint32Array
   tokenizer.decodeString(ids);                       // "hello world"

   try {
     tokenizer.encode("looks\u200bfine");
   } catch (error) {
     if (error instanceof HiddenCharacterError) {
       console.log(error.code, error.codepoint, error.byteOffset);
     }
   }

The TypeScript layer checks every argument before it reaches native code, so an
id of ``2**32`` is refused instead of wrapping around to ``0``, and text with a
lone surrogate is refused instead of being silently rewritten. Calls run on the
calling thread; use ``encodeBatch`` or a worker thread for very large inputs. See
`bindings/node/README.md <bindings/node/README.md>`_ for the full API.

Both bindings are thin layers over one shared Rust crate
(``bindings/common``). It decides what is allowed (untrusted models, limits, no
accidental overwrite, error classification) so the two languages cannot drift
apart. Every error has a stable code: ``HIDDEN_CHARACTER``,
``COMBINING_MARK_RUN``, ``UNKNOWN_TOKEN``, ``INVALID_UTF8``, ``INVALID_MODEL``,
``UNTRUSTED_MODEL``, ``INVALID_ARGUMENT``, ``LIMIT_EXCEEDED``, ``IO``,
``UNSUPPORTED``, and ``INTERNAL``.

What the command line can do
============================

.. list-table::
   :header-rows: 1

   * - Command
     - What it does
   * - ``bpe train``
     - Train a byte-level BPE model with SuperBPE
   * - ``bpe char-train``
     - Train a character-level model
   * - ``bpe encode``
     - Turn text into token ids (a string, a file, or one line at a time)
   * - ``bpe decode``
     - Turn token ids back into bytes
   * - ``bpe vocab``
     - Describe a model, and list every token and merge with ``--all``
   * - ``bpe import``
     - Convert a tiktoken vocabulary into a ``.kdl`` model
   * - ``bpe export``
     - Write a BPE model out as a tiktoken file

Four pretokenizers are available: ``subword``, ``superword``, ``gpt2`` and
``cl100k``.

Import and export are strict on purpose. An import is refused unless it
reproduces the source exactly, and an export is refused unless the target
library would encode the same way.

.. code-block:: sh

   # Bring in the OpenAI cl100k vocabulary, then write it back out
   bpe import --format tiktoken --pretokenizer cl100k \
       --input cl100k_base.tiktoken --output cl100k.kdl
   bpe export --format tiktoken --model cl100k.kdl --output cl100k_copy.tiktoken

Hidden characters
=================

Some characters are invisible or look like something they are not. Attackers
use them to hide instructions in text, smuggle data past reviewers, or make code
say one thing and do another. By default MapleBPE refuses any training corpus or
encoded input that contains them, and the error names the class and the
position, for example ``Unicode tag character (ASCII smuggling) U+E0049 at byte 4``.

.. list-table::
   :header-rows: 1

   * - Class
     - Examples
     - Abuse
   * - Unicode tag characters
     - ``U+E0000..U+E007F``
     - ASCII smuggling: an invisible copy of any ASCII text
   * - Variation selectors
     - ``U+FE00..U+FE0F``, ``U+E0100..U+E01EF``
     - Byte smuggling, invisible jailbreak suffixes
   * - Zero-width characters and invisible operators
     - ``U+200B..U+200D``, ``U+2060..U+2064``, ``U+FEFF``
     - Binary encodings such as "Sneaky Bits"
   * - Bidirectional controls
     - ``U+202A..U+202E``, ``U+2066..U+2069``
     - Trojan Source reordering (CVE-2021-42574)
   * - Blank-rendering characters
     - ``U+2800``, ``U+3164``, ``U+115F``, ``U+1160``, ``U+FFA0``
     - Look like spaces, but are not ``\s`` or default-ignorable
   * - Controls, format characters, private use, noncharacters
     - ``Cc``, ``Cf``, ``Co``, ``U+FFFE``
     - Hidden markup and unrenderable data
   * - More than 30 combining marks in a row
     - "Zalgo" stacks
     - Filter evasion; the UAX #15 stream-safe limit

A test checks this table against the Unicode data in both directions, so it
cannot quietly fall out of date.

You can change the policy when you train a model, and the choice is stored in
the model:

- ``--hidden reject`` is the default. Refuse the input.
- ``--hidden strip`` removes these characters, and any combining mark past the
  30th in a run.
- ``--hidden allow`` turns the check off. Use it only for input you trust.

Space lookalikes
----------------

Characters such as U+00A0 (no-break space), U+2009 (thin space) and U+3000
(ideographic space) are visible whitespace, so they are not blocked. Real text
uses them on purpose, in French punctuation and CJK layout, for example. They
can still split one word into different tokens or slip past a filter that
matches only plain spaces. If that matters to you, train with ``--fold-spaces``.
It replaces every space separator (``Zs``) other than U+0020 with a plain space,
both in the corpus and in everything the model later encodes. Special tokens are
found in the original text before folding, so folding can never create one.
tiktoken export is refused, because tiktoken cannot fold.

Safety defaults
===============

Beyond hidden characters, MapleBPE assumes that files and arguments can be
hostile:

- **Special tokens are plain text by default.** A string like ``<|endoftext|>``
  in user input is not turned into a control token unless you ask for that.
- **Untrusted models cannot weaken the checks.** ``bpe encode`` refuses a model
  file that allows or strips hidden characters, or that parses special tokens,
  unless you pass ``--trust-model-security``. The Python and TypeScript packages
  do the same unless you pass ``trust_model_security=True`` or
  ``trustModelSecurity: true``. Rust libraries can set their own policy with
  ``Bpe::with_security``.
- **Input is bounded.** Encode and decode read up to 1 GiB, and training reads up
  to 8 GiB. Raise the limit with ``--max-input-bytes`` (for example ``3M``).
  Decoding streams its output, so its memory does not grow with the result.
- **Terminal output is escaped.** On a terminal, ``bpe decode`` shows control
  characters, hidden characters and invalid UTF-8 as escapes, so decoded text
  cannot drive your terminal. Pipes and files get the exact bytes. Use ``--raw``
  to turn the escaping off.
- **Writes are careful.** ``--output`` is checked before any work starts. It must
  be a file in an existing directory and cannot be one of the command's inputs.
  An existing file is refused unless you pass ``--force`` (``overwrite`` in the
  bindings). Files are written atomically, and new files are owner-only (mode
  0600 on Unix).
- **Error messages are safe to print.** Command-line arguments that are echoed
  back in an error have control and hidden characters escaped.

Shipped model
=============

There is one shipped model, ``models/rust-superword.kdl``: a byte-level SuperBPE
vocabulary of **1,048,576 tokens** (the library's current maximum), trained on
the Rust standard library and 1,555 permissively licensed crates. It is a good
fit for tokenizing Rust code, and less so for prose. It refuses hidden
characters like every default model. Its training text had 11,405 hidden characters
removed before training (so its vocabulary holds none), and the trainer ran with
the default ``--hidden reject``, which refuses any that were missed.

Why one big vocabulary: on code the model has never seen, a bigger vocabulary
means fewer tokens for the same text. This is a held-out experiment (10.7 MB of
Rust from files left out of training, trained with the same method on a slightly
different crate mix), not the shipped model itself:

.. list-table::
   :header-rows: 1

   * - Vocabulary
     - Tokens for the held-out text
     - Bytes per token
   * - 32,000
     - 3,183,462
     - 3.53
   * - 128,000
     - 3,044,387
     - 3.70
   * - 256,000
     - 3,004,204
     - 3.74
   * - 512,000
     - 2,973,648
     - 3.78
   * - 1,000,000
     - 2,907,108
     - 3.87

The standard library alone cannot fill a vocabulary this large (it runs out of
useful merges near 174,000, and nothing is gained past 128,000), which is why the
model also trains on crates.

Speed: a bigger table is a bigger working set, and encoding got slower as the
vocabulary grew in the same experiment, from about 306 MB/s on all cores at
32,000 to somewhere between 163 and 292 MB/s at about a million, with noise
between runs. These are single-machine numbers on Apple Silicon, not the
bare-metal x86_64 target, so measure it with ``scripts/bench.sh`` on the
hardware you care about.

What it was trained on is written down in ``models/training-data.kdl``: every
crate's name, version, license, and archive sha256. Every crate has a
permissive license (MIT, Apache-2.0, BSD, ISC, Zlib, Unlicense, 0BSD, CC0,
Unicode). The model itself is licensed GPL-3.0-or-later, and the credits are in
`NOTICE <NOTICE>`_.

To rebuild it, install the ``rust-src`` component of the toolchain named in the
manifest (``rustup component add rust-src``) and run
``scripts/train-model.sh``. It downloads each crate from crates.io over HTTPS,
refuses any archive whose sha256 differs from the manifest, and trains. With the
archives already cached, the whole run took about 80 seconds on an Apple Silicon
laptop; budget a few GB of memory. A run from an empty cache (all 1,555 archives downloaded and checked) produced a byte-identical model.
``scripts/select-training-crates.sh`` regenerates the manifest from a local
Cargo registry when you want to change the crate list.

How the project is laid out
===========================

.. list-table::
   :header-rows: 1

   * - Package
     - Purpose
   * - ``maplebpe``
     - The crate to depend on: re-exports everything below
   * - ``maplebpe-core``
     - Shared traits, the hidden-character policy, special tokens, parallel helpers
   * - ``maplebpe-bpe``
     - Byte-level BPE: training, the merge engine, pretokenizers
   * - ``maplebpe-char``
     - The character-level tokenizer
   * - ``maplebpe-formats``
     - KDL and tiktoken formats, and async file I/O
   * - ``maplebpe-cli``
     - The ``bpe`` command-line tool
   * - ``bindings/common``
     - The security and error logic shared by both bindings (not published)
   * - ``bindings/python``
     - The ``maplebpe`` Python package (PyO3 and maturin)
   * - ``bindings/node``
     - The ``maplebpe`` npm package (napi-rs and TypeScript)
   * - ``bench/``
     - The benchmark against other tokenizers (outside the workspace)

The two bindings and ``bench/`` build on their own, outside the main workspace,
so ``cargo build --workspace`` never needs a Python or Node toolchain.

Publishing the crates
---------------------

Publish in dependency order, waiting for each to appear on the index:

.. code-block:: sh

   cargo publish -p maplebpe-core
   cargo publish -p maplebpe-bpe
   cargo publish -p maplebpe-char
   cargo publish -p maplebpe-formats
   cargo publish -p maplebpe
   cargo publish -p maplebpe-cli

Run ``cargo package --workspace --exclude maplebpe-bindings-core`` first. (The
shared binding crate is never published, so it is left out.) It builds every
crate from its packaged files, exactly as crates.io will. Each crate has its own
``README.md``, because crates.io renders only Markdown.

Contributing and checks
=======================

``.github/workflows/ci.yml`` runs all of this on Ubuntu 24.04 (x86_64): formatting,
clippy with warnings denied, the tests on stable and on the minimum Rust version
(1.88), docs, packaging, the dependency audit, ``scripts/evaluate.sh``, and both
bindings (Python 3.9 and 3.13, Node 20 and 22). It also builds the
``linux-x64`` Node addon. Every action is pinned to a commit SHA.

Before sending a change, run:

.. code-block:: sh

   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
   scripts/evaluate.sh <train-corpus> <held-out-corpus> [vocab-size]
   scripts/check-bindings.sh

``scripts/evaluate.sh`` is the end-to-end check. It trains a model and then
verifies:

- the same output for every thread count;
- exact round trips on held-out text;
- all-core and one-thread encoding agree;
- batch and single-line encoding agree;
- each hidden-character class is rejected, and space folding works when asked;
- damaged model files are refused with exit code 1;
- the character model.

``scripts/check-bindings.sh`` builds and tests both wrappers. It checks that the
versions agree, that the binding sources contain no hand-written ``unsafe``, and
that each package passes rustfmt, clippy with warnings denied, its test suite,
and strict type checking (``mypy --strict`` and ``tsc``). It refuses to run
anywhere but Linux x86_64; ``ALLOW_ANY_PLATFORM=1`` overrides that for local
development on another machine, and its results do not count as support.

Speed changes are judged by interleaved A/B runs, never by comparing separate
runs. A change that does not clearly win is reverted and written down in
`TODO.kdl <TODO.kdl>`_.

License
=======

GPL-3.0-or-later. See `LICENSE <LICENSE>`_ and `NOTICE <NOTICE>`_.
