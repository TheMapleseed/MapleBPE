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

# Absolute path of an existing file, so it stays valid after `cd`.
absolute_file() {
    if [[ ! -f "$1" ]]; then
        echo "not a file: $1" >&2
        exit 2
    fi
    printf '%s/%s\n' "$(cd -- "$(dirname -- "$1")" && pwd)" "$(basename -- "$1")"
}

TRAIN="$(absolute_file "$1")"
HELDOUT="$(absolute_file "$2")"
VOCAB="${3:-32000}"
if [[ ! "$VOCAB" =~ ^[0-9]+$ ]]; then
    echo "vocab size must be a whole number: $VOCAB" >&2
    exit 2
fi

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$ROOT"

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

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bpe-eval.XXXXXX")"
cleanup() { rm -rf -- "${WORK:?}"; }
# Run cleanup on every exit path. INT and TERM turn into an exit with the
# conventional status, so the EXIT trap runs once and the script stops.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

failures=0
pass() { printf 'PASS  %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; failures=$((failures + 1)); }

# Compare two files byte for byte.
same() { cmp -s -- "$1" "$2"; }

# Token count for a file of space-separated ids.
count_ids() { wc -w < "$1" | tr -d ' '; }

echo "== training ($VOCAB entries)"
"$BIN" train --vocab-size "$VOCAB" --output "$WORK/superword.kdl" -- "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --subword-only --output "$WORK/subword.kdl" -- "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --threads 1 --output "$WORK/serial.kdl" -- "$TRAIN" >/dev/null
"$BIN" train --vocab-size "$VOCAB" --threads 8 --output "$WORK/parallel.kdl" -- "$TRAIN" >/dev/null

echo "== determinism"
if same "$WORK/serial.kdl" "$WORK/parallel.kdl" && same "$WORK/superword.kdl" "$WORK/parallel.kdl"; then
    pass "model is identical with 1, 8, and all threads"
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

echo "== parallel encoding matches single-threaded encoding"
"$BIN" encode --model "$WORK/superword.kdl" --threads 1 --file "$HELDOUT" > "$WORK/serial.ids"
if same "$WORK/superword.ids" "$WORK/serial.ids"; then
    pass "all-core and one-thread encodings are identical"
else
    fail "all-core encoding differs from one-thread encoding"
fi

echo "== token counts on held-out text ($(wc -c < "$HELDOUT" | tr -d ' ') bytes)"
sub_count="$(count_ids "$WORK/subword.ids")"
sw_count="$(count_ids "$WORK/superword.ids")"
printf '      subword    %s tokens\n' "$sub_count"
printf '      superword  %s tokens\n' "$sw_count"

echo "== batch encoding matches single-line encoding"
head -n 200 -- "$HELDOUT" > "$WORK/lines.txt"
"$BIN" encode --model "$WORK/superword.kdl" --batch "$WORK/lines.txt" > "$WORK/batch.out"
: > "$WORK/single.out"
while IFS= read -r line || [[ -n "$line" ]]; do
    # `bpe encode --batch` splits lines like Rust's str::lines, which also
    # drops a trailing carriage return.
    line="${line%$'\r'}"
    "$BIN" encode --model "$WORK/superword.kdl" --text "$line" >> "$WORK/single.out"
done < "$WORK/lines.txt"
if same "$WORK/batch.out" "$WORK/single.out"; then
    pass "200 lines encode identically in batch and one at a time"
else
    fail "batch output differs from single-line output"
fi

echo "== hidden characters are refused"
refuse() {
    if "$BIN" encode --model "$WORK/superword.kdl" --text "$2" >/dev/null 2>&1; then
        fail "$1 was accepted"
    else
        pass "$1 is refused"
    fi
}
refuse "zero-width space" "$(printf 'a\342\200\213b')"
refuse "Unicode tag text (ASCII smuggling)" "$(printf 'a\363\240\201\211\363\240\201\207b')"
refuse "right-to-left override" "$(printf 'a\342\200\256b')"
refuse "variation selector supplement" "$(printf 'a\363\240\204\200b')"
refuse "braille pattern blank" "$(printf 'a\342\240\200b')"
refuse "31 stacked combining marks" "$(printf 'e'; i=0; while [ "$i" -lt 31 ]; do printf '\314\201'; i=$((i + 1)); done)"
refuse "lone carriage return" "$(printf 'a\rb')"
# Windows CRLF is allowed; a lone CR is not.
if ! "$BIN" encode --model "$WORK/superword.kdl" --text "$(printf 'a\r\nb')" >/dev/null 2>&1; then
    fail "Windows CRLF was refused"
else
    pass "Windows CRLF is accepted"
fi
# Decoded text can be checked the same way.
ids="$("$BIN" encode --model "$WORK/superword.kdl" --text "ok")"
if "$BIN" decode --model "$WORK/superword.kdl" --ids "$ids" --check-hidden reject >/dev/null 2>&1; then
    pass "decode --check-hidden accepts clean text"
else
    fail "decode --check-hidden refused clean text"
fi

echo "== damaged model files are refused without crashing"
size="$(wc -c < "$WORK/superword.kdl" | tr -d ' ')"
# Cuts inside the trailing newlines leave a complete model, so they are not
# damage; $(...) drops exactly those newlines.
content="$(printf '%s' "$(cat -- "$WORK/superword.kdl")" | wc -c | tr -d ' ')"
accepted=0
crashed=0
for ((cut = 0; cut < content; cut += 997)); do
    if [[ "$cut" -eq 0 ]]; then
        : > "$WORK/cut.kdl"
    else
        head -c "$cut" -- "$WORK/superword.kdl" > "$WORK/cut.kdl"
    fi
    set +e
    "$BIN" vocab --model "$WORK/cut.kdl" >/dev/null 2>&1
    status=$?
    set -e
    if [[ $status -eq 0 ]]; then
        accepted=$((accepted + 1))
    elif [[ $status -ne 1 ]]; then
        crashed=$((crashed + 1))
    fi
done
if [[ $accepted -eq 0 && $crashed -eq 0 ]]; then
    pass "truncated model files are refused with exit code 1 at every sampled length (of $size bytes)"
else
    fail "truncated model files: $accepted accepted, $crashed crashed"
fi

echo "== space folding (opt-in)"
"$BIN" train --fold-spaces --subword-only --vocab-size 400 --output "$WORK/fold.kdl" -- "$TRAIN" >/dev/null
# U+00A0 no-break space, U+3000 ideographic space, U+2009 thin space.
nbsp_ids="$("$BIN" encode --model "$WORK/fold.kdl" --text "$(printf 'let\302\240x\343\200\200=\342\200\211%s' 1)")"
space_ids="$("$BIN" encode --model "$WORK/fold.kdl" --text 'let x = 1')"
plain_ids="$("$BIN" encode --model "$WORK/superword.kdl" --text "$(printf 'let\302\240x')")"
plain_space_ids="$("$BIN" encode --model "$WORK/superword.kdl" --text 'let x')"
if [ "$nbsp_ids" = "$space_ids" ] && [ "$plain_ids" != "$plain_space_ids" ]; then
    pass "a folding model encodes space lookalikes as spaces; the default model does not"
else
    fail "space folding is not applied exactly when the model enables it"
fi
if "$BIN" export --format tiktoken --model "$WORK/fold.kdl" --output "$WORK/fold.tiktoken" >/dev/null 2>&1; then
    fail "a folding model was exported to tiktoken, which cannot fold"
else
    pass "a folding model is not exported to tiktoken"
fi

echo "== character model"
"$BIN" char-train --vocab-size 2000 --output "$WORK/char.kdl" -- "$TRAIN" >/dev/null
head -n 2000 -- "$TRAIN" > "$WORK/sample.txt"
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
