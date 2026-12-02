#!/usr/bin/env bash
# Evaluate trained tokenizers end to end.
#
# Usage: scripts/evaluate.sh <train-corpus> <held-out-corpus> [vocab-size]
#
# The held-out corpus must not overlap the training corpus. The script trains
# models, checks that they behave correctly, prints token counts, and exits
# non-zero if any check fails.

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 <train-corpus> <held-out-corpus> [vocab-size]" >&2
    exit 2
fi

TRAIN="$1"
HELDOUT="$2"
VOCAB="${3:-32000}"

for file in "$TRAIN" "$HELDOUT"; do
    if [[ ! -f "$file" ]]; then
        echo "not a file: $file" >&2
        exit 2
    fi
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
cargo build -q --release -p tok-cli

BIN="$ROOT/target/release/bpe"
if [[ ! -x "$BIN" ]]; then
    # Shared target directories (for example CARGO_TARGET_DIR) put the binary elsewhere.
    BIN="$(cargo build -q --release -p tok-cli --message-format=json \
        | sed -n 's/.*"executable":"\([^"]*\/bpe\)".*/\1/p' | head -n 1)"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bpe-eval.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

failures=0
pass() { printf 'PASS  %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; failures=$((failures + 1)); }

# Compare two files byte for byte.
same() { cmp -s "$1" "$2"; }

# Token count for a file of space-separated ids.
count_ids() { wc -w < "$1" | tr -d ' '; }

echo "== training ($VOCAB entries)"
"$BIN" train --vocab-size "$VOCAB" --output "$WORK/superword.kdl" "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --subword-only --output "$WORK/subword.kdl" "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --threads 1 --output "$WORK/serial.kdl" "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --threads 8 --output "$WORK/parallel.kdl" "$TRAIN" >/dev/null

echo "== determinism"
if same "$WORK/serial.kdl" "$WORK/parallel.kdl" && same "$WORK/superword.kdl" "$WORK/parallel.kdl"; then
    pass "model is identical with 1 and 8 threads"
else
    fail "model differs between thread counts"
fi

echo "== held-out round trip"
for model in superword subword; do
    "$BIN" encode --model "$WORK/$model.kdl" --file "$HELDOUT" > "$WORK/$model.ids"
    "$BIN" decode --model "$WORK/$model.kdl" --file "$WORK/$model.ids" > "$WORK/$model.decoded"
    if same "$HELDOUT" "$WORK/$model.decoded"; then
        pass "$model model decodes held-out text exactly"
    else
        fail "$model model does not reproduce held-out text"
    fi
done

echo "== token counts on held-out text ($(wc -c < "$HELDOUT") bytes)"
sub_count="$(count_ids "$WORK/subword.ids")"
sw_count="$(count_ids "$WORK/superword.ids")"
printf '      subword    %s tokens\n' "$sub_count"
printf '      superword  %s tokens\n' "$sw_count"

echo "== batch encoding matches single-line encoding"
head -n 200 "$HELDOUT" > "$WORK/lines.txt"
"$BIN" encode --model "$WORK/superword.kdl" --batch "$WORK/lines.txt" > "$WORK/batch.out"
: > "$WORK/single.out"
while IFS= read -r line || [[ -n "$line" ]]; do
    "$BIN" encode --model "$WORK/superword.kdl" --text "$line" >> "$WORK/single.out"
done < "$WORK/lines.txt"
if same "$WORK/batch.out" "$WORK/single.out"; then
    pass "200 lines encode identically in batch and one at a time"
else
    fail "batch output differs from single-line output"
fi

echo "== hidden characters are refused"
zwsp="$(printf 'a\342\200\213b')"
if "$BIN" encode --model "$WORK/superword.kdl" --text "$zwsp" >/dev/null 2>&1; then
    fail "zero-width space was accepted"
else
    pass "zero-width space is refused"
fi

echo "== damaged model files are refused without crashing"
size="$(wc -c < "$WORK/superword.kdl" | tr -d ' ')"
bad=0
for ((cut = 0; cut < size; cut += 997)); do
    if [[ "$cut" -eq 0 ]]; then
        : > "$WORK/cut.kdl"
    else
        head -c "$cut" "$WORK/superword.kdl" > "$WORK/cut.kdl"
    fi
    set +e
    "$BIN" vocab --model "$WORK/cut.kdl" >/dev/null 2>&1
    status=$?
    set -e
    if [[ $status -ne 0 && $status -ne 1 ]]; then
        bad=$((bad + 1))
    fi
done
if [[ $bad -eq 0 ]]; then
    pass "truncated model files exit cleanly at every sampled length"
else
    fail "$bad truncated model file(s) crashed the program"
fi

echo "== character model"
"$BIN" char-train --vocab-size 2000 --output "$WORK/char.kdl" "$TRAIN" >/dev/null
head -n 2000 "$TRAIN" > "$WORK/sample.txt"
"$BIN" encode --model "$WORK/char.kdl" --file "$WORK/sample.txt" > "$WORK/char.ids"
"$BIN" decode --model "$WORK/char.kdl" --file "$WORK/char.ids" > "$WORK/char.decoded"
if same "$WORK/sample.txt" "$WORK/char.decoded"; then
    pass "character model round-trips text it was trained on"
else
    fail "character model does not round-trip its training text"
fi

echo
if [[ $failures -eq 0 ]]; then
    echo "all checks passed"
else
    echo "$failures check(s) failed"
    exit 1
fi
