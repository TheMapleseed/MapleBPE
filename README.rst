========
MapleBPE
========

A tokenizer written from scratch in Rust, with no unsafe code and a strong
opinion about what text it is willing to read.

MapleBPE trains and runs byte-level BPE (including
`SuperBPE <https://arxiv.org/abs/2503.13423>`_ training) and a simple
character-level tokenizer. It can read and write Hugging Face ``tokenizer.json``
files and OpenAI tiktoken vocabularies, so you can bring a model in, check it,
and send it back out.

Why you might want it
=====================

- **It is fast on many cores.** On a 10-core Apple Silicon Mac it encodes a
  large document about 2x faster than Hugging Face ``tokenizers``, and a batch
  of lines about 2.4x to 2.7x faster. It also does more work per call, because
  it checks every input for hidden characters. The `Benchmarks`_ section has the
  numbers and caveats, including the one place where it is slower.
- **It does not read invisible text.** Zero-width characters, Unicode tag
  characters, bidirectional controls and similar tricks are rejected by default,
  in training data and in anything you encode. A tokenizer that keeps those
  characters lets a model read text that a human reviewer cannot see. See
  `Hidden characters`_.
- **Safe Rust all the way down.** Every crate uses ``#![forbid(unsafe_code)]``.
- **Hostile files are expected.** Model files are size-capped and validated.
  Input is read under size limits. A model file cannot quietly turn the security
  checks off.
- **Same answer every time.** Output is identical for every thread count.
- **Models are KDL.** The native model format is `KDL <https://kdl.dev>`_, which
  is easy to read and diff.

Try it
======

You need Rust 1.88 or newer. The project uses edition 2024.

.. code-block:: sh

   git clone https://github.com/TheMapleseed/MapleBPE
   cd MapleBPE
   cargo build --release -p tok-cli      # the binary is ./target/release/bpe

Use one of the shipped models, trained on the Rust standard library:

.. code-block:: sh

   bpe encode --model models/rust-std-superword-32k.kdl --text "fn main() {}"
   # prints token ids; feed them back in to get the text again
   bpe decode --model models/rust-std-superword-32k.kdl --ids <the ids from above>

Or train your own on any UTF-8 text:

.. code-block:: sh

   bpe train --vocab-size 32000 --output model.kdl corpus.txt
   bpe encode --model model.kdl --text "hello world"

``bpe help`` lists every command and option.

Using it from Rust
==================

The crates are not published to crates.io (``publish = false``), so depend on
them by path or by git:

.. code-block:: toml

   [dependencies]
   tok-bpe = { git = "https://github.com/TheMapleseed/MapleBPE" }

.. code-block:: rust

   use tok_bpe::{Bpe, Tokenizer};

   let model = Bpe::train("ab ab ab", 260, &[]).unwrap();
   let ids = model.encode("ab").unwrap();
   assert_eq!(model.decode_to_string(&ids).unwrap(), "ab");

To reuse one output buffer across calls, use ``Bpe::encode_into``. To save or
load a model file, use ``tok_formats::save_bpe`` and ``tok_formats::load``.

Encoding spreads large inputs across every core by default. If you need to cap
it, ``Bpe::encode_parallel_into(text, threads, &mut out)`` takes a thread count,
and ``0`` means all cores.

What it can do
==============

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
     - Convert a Hugging Face ``tokenizer.json`` or a tiktoken vocabulary into a
       ``.kdl`` model
   * - ``bpe export``
     - Write a BPE model out as Hugging Face or tiktoken

Four pretokenizers are available: ``subword``, ``superword``, ``gpt2`` and
``cl100k``.

Import and export are strict on purpose. An import is refused unless it
reproduces the source exactly, and an export is refused unless the target
library would encode the same way.

.. code-block:: sh

   # Bring in the OpenAI cl100k vocabulary, then hand it to Hugging Face tooling
   bpe import --format tiktoken --pretokenizer cl100k \
       --input cl100k_base.tiktoken --output cl100k.kdl
   bpe export --format hf --model cl100k.kdl --output cl100k.json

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
Hugging Face export reproduces the folding with a ``Replace`` normalizer.
tiktoken export is refused, because tiktoken cannot fold.

Safety defaults
===============

Beyond hidden characters, MapleBPE assumes that files and arguments can be
hostile:

- **Special tokens are plain text by default.** A string like ``<|endoftext|>``
  in user input is not turned into a control token unless you ask for that.
- **Untrusted models cannot weaken the checks.** ``bpe encode`` refuses a model
  file that allows or strips hidden characters, or that parses special tokens,
  unless you pass ``--trust-model-security``. Libraries can set their own policy
  with ``Bpe::with_security``.
- **Input is bounded.** Encode and decode read up to 1 GiB, and training reads up
  to 8 GiB. Raise the limit with ``--max-input-bytes`` (for example ``3M``).
  Decoding streams its output, so its memory does not grow with the result.
- **Terminal output is escaped.** On a terminal, ``bpe decode`` shows control
  characters, hidden characters and invalid UTF-8 as escapes, so decoded text
  cannot drive your terminal. Pipes and files get the exact bytes. Use ``--raw``
  to turn the escaping off.
- **Writes are careful.** ``--output`` is checked before any work starts. It must
  be a file in an existing directory and cannot be one of the command's inputs.
  An existing file is refused unless you pass ``--force``. Files are written
  atomically, and new files are owner-only (mode 0600 on Unix).
- **Error messages are safe to print.** Command-line arguments that are echoed
  back in an error have control and hidden characters escaped.

Shipped models
==============

``models/`` has two byte-level SuperBPE models trained on the source of Rust's
``core`` and ``std`` libraries. They are a good fit for tokenizing Rust code, and
less so for prose.

.. list-table::
   :header-rows: 1

   * - File
     - Vocabulary
   * - ``models/rust-std-superword-32k.kdl``
     - 32,000
   * - ``models/rust-std-superword-128k.kdl``
     - 128,000

They are licensed GPL-3.0-or-later, and the training data is credited in
`NOTICE <NOTICE>`_. To rebuild them, install the ``rust-src`` component
(``rustup component add rust-src``) and run ``scripts/train-rust-std.sh``.

Benchmarks
==========

All numbers below come from this machine: a 10-core Apple Silicon Mac with Rust
1.100.1 and a release build. They compare against the ``cl100k_base`` vocabulary
(100,256 tokens) on a 2.41 MB corpus of 71,805 lines. Before any timing, every
library has to produce exactly the same token ids as the others, and a mismatch
stops the run before it prints a single number.

**How it is measured.** Speed on a laptop drifts a lot, by as much as 2x within
one session, so separate runs cannot be compared. The benchmark instead
alternates the two libraries in the same process 15 times and reports the median
ratio of each pair. Each library runs with its own threading turned on, so leave
``TOKENIZERS_PARALLELISM`` unset when you time batch encoding.

**One large document**, using ``encode_into`` with a reused buffer (MapleBPE
spreads the work across all 10 cores by default, Hugging Face runs on one):

.. list-table::
   :header-rows: 1

   * - Corpus
     - Time ratio (MapleBPE / Hugging Face)
     - Result
   * - 2.41 MB document
     - 0.49
     - MapleBPE **2.04x faster**
   * - 24.1 MB document
     - 0.42
     - MapleBPE **2.39x faster**

**A batch of lines on 10 threads:**

.. list-table::
   :header-rows: 1

   * - Comparison
     - Time ratio (2.41 MB / 24.1 MB)
     - Result
   * - MapleBPE vs Hugging Face ``tokenizers``
     - 0.41 / 0.38
     - MapleBPE **2.44x to 2.65x faster**
   * - MapleBPE vs tiktoken-rs
     - 0.06 / 0.05
     - MapleBPE **15.9x to 19.3x faster**

**Pinned to a single thread, MapleBPE is slower.** With
``encode_parallel_into(..., 1, ...)`` against Hugging Face, the time ratio is
about 3.1, so Hugging Face is roughly 3x faster on one core. Closing that gap is
open work, and `TODO.kdl <TODO.kdl>`_ records every attempt, including the ones
that did not pay off.

Two fair caveats. Hugging Face and tiktoken-rs are not checking for hidden
characters in these runs and MapleBPE is, so MapleBPE is doing extra work. And
the large-input wins depend on having several cores to spread across.

Reproduce it
------------

.. code-block:: sh

   # 1. Get the tiktoken vocabulary
   curl -LO https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

   # 2. Convert it to a .kdl model
   cargo run -q --release -p tok-cli -- import --format tiktoken --pretokenizer cl100k \
       --input cl100k_base.tiktoken --output cl100k.kdl

   # 3. Run the benchmark on any UTF-8 text file (leave TOKENIZERS_PARALLELISM unset)
   cd bench
   cargo run --release -- ../cl100k.kdl ../cl100k_base.tiktoken corpus.txt 15

The benchmark lives outside the main workspace and has its own lock file.

How the project is laid out
===========================

.. list-table::
   :header-rows: 1

   * - Crate
     - Purpose
   * - ``tok-core``
     - Shared traits, the hidden-character policy, special tokens, parallel helpers
   * - ``tok-bpe``
     - Byte-level BPE: training, the merge engine, pretokenizers
   * - ``tok-char``
     - The character-level tokenizer
   * - ``tok-formats``
     - KDL, Hugging Face and tiktoken formats, and async file I/O
   * - ``tok-cli``
     - The ``bpe`` command-line tool
   * - ``bench/``
     - The benchmark against other tokenizers (outside the workspace)

Contributing and checks
=======================

Before sending a change, run:

.. code-block:: sh

   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   scripts/evaluate.sh <train-corpus> <held-out-corpus> [vocab-size]

``scripts/evaluate.sh`` is the end-to-end check. It trains a model and then
verifies:

- the same output for every thread count;
- exact round trips on held-out text;
- all-core and one-thread encoding agree;
- batch and single-line encoding agree;
- each hidden-character class is rejected, and space folding works when asked;
- damaged model files are refused with exit code 1;
- the character model.

Speed changes are judged by interleaved A/B runs, never by comparing separate
runs. A change that does not clearly win is reverted and written down in
`TODO.kdl <TODO.kdl>`_.

License
=======

GPL-3.0-or-later. See `LICENSE <LICENSE>`_ and `NOTICE <NOTICE>`_.
