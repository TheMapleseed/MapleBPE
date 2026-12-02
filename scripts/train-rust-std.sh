#!/usr/bin/env bash
# Train the released models from the Rust standard library source.
#
# Requires the rust-src component (rustup component add rust-src). The
# training text is the core and std crates, concatenated in sorted path order.
# Two code points that only appear inside emoji sequences in doc comments
# (U+FE0F variation selector and U+200D joiner) are removed from the training
# text. They are not removed from the models' input policy, which still
# refuses them.
#
# Output: models/rust-std-superword-32k.kdl and models/rust-std-superword-128k.kdl
#
# Usage: scripts/train-rust-std.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SYSROOT="$(rustc --print sysroot)"
LIBRARY="$SYSROOT/lib/rustlib/src/rust/library"
if [[ ! -d "$LIBRARY/core/src" || ! -d "$LIBRARY/std/src" ]]; then
    echo "rust-src is missing; run: rustup component add rust-src" >&2
    exit 2
fi

echo "rustc: $(rustc --version)"
cargo build -q --release -p tok-cli
BIN="$ROOT/target/release/bpe"
if [[ ! -x "$BIN" ]]; then
    BIN="$(cargo build -q --release -p tok-cli --message-format=json \
        | sed -n 's/.*"executable":"\([^"]*\/bpe\)".*/\1/p' | head -n 1)"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bpe-train.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# Concatenate every .rs file under the given directories in a fixed order.
concat_sources() {
    find "$@" -name '*.rs' | LC_ALL=C sort | while IFS= read -r file; do
        cat "$file"
        printf '\n'
    done
}

concat_sources "$LIBRARY/core/src" "$LIBRARY/std/src" \
    | perl -CSD -pe 's/[\x{FE0F}\x{200D}]//g' > "$WORK/train.txt"

mkdir -p models
"$BIN" train --vocab-size 32000 --output models/rust-std-superword-32k.kdl "$WORK/train.txt"
"$BIN" train --vocab-size 128000 --output models/rust-std-superword-128k.kdl "$WORK/train.txt"

echo "done"
