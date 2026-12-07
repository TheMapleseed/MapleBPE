#!/usr/bin/env bash
# Train the released models from the Rust standard library source.
#
# Requires the rust-src component (rustup component add rust-src). The
# training text is the core and std crates, concatenated in sorted path order.
# Format-control code points that only appear in doc comments are removed from
# the training text: U+FE0F variation selector and U+200D joiner (inside emoji
# sequences), and U+06DD Arabic end of ayah and U+13430..U+1343F Egyptian
# hieroglyph format controls (in the `char::is_format_control` examples). They
# are not removed from the models' input policy, which still refuses them.
#
# Output: models/rust-std-superword-32k.kdl and models/rust-std-superword-128k.kdl
#
# Usage: scripts/train-rust-std.sh

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$ROOT"

SYSROOT="$(rustc --print sysroot)"
LIBRARY="$SYSROOT/lib/rustlib/src/rust/library"
if [[ ! -d "$LIBRARY/core/src" || ! -d "$LIBRARY/std/src" ]]; then
    echo "rust-src is missing; run: rustup component add rust-src" >&2
    exit 2
fi

echo "rustc: $(rustc --version)"

# Build once and read Cargo's whole JSON output into a variable, so no writer
# can get SIGPIPE. The executable path comes from Cargo, which stays correct
# when CARGO_TARGET_DIR points somewhere else.
BUILD_OUTPUT="$(cargo build -q --release -p maplebpe-cli --message-format=json-render-diagnostics)"
BIN="$(printf '%s\n' "$BUILD_OUTPUT" \
    | awk -F'"executable":"' 'NF > 1 && found == "" { split($2, rest, "\""); if (rest[1] ~ /\/bpe$/) found = rest[1] } END { print found }')"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
    echo "could not find the bpe binary after building" >&2
    exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bpe-train.XXXXXX")"
cleanup() { rm -rf -- "${WORK:?}"; }
# Run cleanup on every exit path. INT and TERM turn into an exit with the
# conventional status, so the EXIT trap runs once and the script stops.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Concatenate every regular .rs file under the given directories in a fixed
# order. NUL-separated names survive any character a path can contain.
concat_sources() {
    find "$@" -type f -name '*.rs' -print0 | LC_ALL=C sort -z | while IFS= read -r -d '' file; do
        cat -- "$file"
        printf '\n'
    done
}

concat_sources "$LIBRARY/core/src" "$LIBRARY/std/src" \
    | perl -CSD -pe 's/[\x{FE0F}\x{200D}\x{06DD}\x{13430}-\x{1343F}]//g' > "$WORK/train.txt"

mkdir -p models
"$BIN" train --force --vocab-size 32000 --output models/rust-std-superword-32k.kdl -- "$WORK/train.txt"
"$BIN" train --force --vocab-size 128000 --output models/rust-std-superword-128k.kdl -- "$WORK/train.txt"

echo "done"
