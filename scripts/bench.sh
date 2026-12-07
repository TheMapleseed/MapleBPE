#!/usr/bin/env bash
# Reproduce the README benchmark on Linux x86_64 bare metal.
#
# Usage: scripts/bench.sh <corpus.txt> [iterations] [runs]
#
#   corpus.txt  any UTF-8 text file (the README numbers use 2.41 MB, 71,805 lines)
#   iterations  interleaved pairs per measurement (default 15)
#   runs        how many times to repeat the whole benchmark (default 3)
#
# Speed numbers are only worth publishing from real hardware, so the script
# refuses to run on anything else: not Linux, not x86_64, an emulated CPU, or
# a virtual machine. It records the platform in the results file so a reader
# can see what produced them. The README's only figures so far are Apple
# Silicon reference runs; this script is how to produce the real x86_64 ones.
#
# Environment:
#   ALLOW_VIRTUALIZED=1   run inside a VM anyway (results are marked as such)
#   ALLOW_ANY_PLATFORM=1  run on a non-x86_64 or non-Linux host (marked as such;
#                         for trying the script, never for publishing numbers)
#   OUT=<file>            results file (default: bench-results-<host>-<date>.txt)

set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "usage: $0 <corpus.txt> [iterations] [runs]" >&2
    exit 2
fi
if [[ ! -f "$1" ]]; then
    echo "not a file: $1" >&2
    exit 2
fi
CORPUS="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
ITERATIONS="${2:-15}"
RUNS="${3:-3}"
for value in "$ITERATIONS" "$RUNS"; do
    if [[ ! "$value" =~ ^[0-9]+$ || "$value" -lt 1 ]]; then
        echo "iterations and runs must be whole numbers of at least 1" >&2
        exit 2
    fi
done

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$ROOT"

# The OpenAI cl100k_base vocabulary, pinned by hash (the value tiktoken checks).
VOCAB_URL="https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
VOCAB_SHA256="223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"

fail() { printf 'error: %s\n' "$1" >&2; exit 1; }

# --- is this the right kind of machine? --------------------------------------
STATUS="bare-metal x86_64 Linux"
OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" || "$ARCH" != "x86_64" ]]; then
    [[ "${ALLOW_ANY_PLATFORM:-}" == "1" ]] \
        || fail "this is $OS $ARCH; the benchmark needs Linux x86_64 (ALLOW_ANY_PLATFORM=1 overrides, for trying only)"
    STATUS="NOT x86_64 Linux ($OS $ARCH): do not publish these numbers"
elif [[ -r /proc/cpuinfo ]]; then
    if grep -qiE 'model name.*(VirtualApple|QEMU|Rosetta)' /proc/cpuinfo; then
        fail "the CPU is emulated or translated (see /proc/cpuinfo); run this on real x86_64 hardware"
    fi
    VIRT="none"
    if command -v systemd-detect-virt >/dev/null 2>&1; then
        VIRT="$(systemd-detect-virt 2>/dev/null || true)"
        VIRT="${VIRT:-none}"
    fi
    if [[ "$VIRT" != "none" ]] || grep -qw hypervisor /proc/cpuinfo; then
        [[ "${ALLOW_VIRTUALIZED:-}" == "1" ]] \
            || fail "this machine is virtualized (${VIRT}); use bare metal, or ALLOW_VIRTUALIZED=1 to run anyway"
        STATUS="virtualized x86_64 Linux (${VIRT}): timings are noisier than bare metal"
    fi
fi

if [[ -r /proc/loadavg ]]; then
    LOAD="$(cut -d ' ' -f 1 /proc/loadavg)"
    awk -v l="$LOAD" 'BEGIN { exit !(l > 0.5) }' \
        && echo "warning: load average is $LOAD; close other programs for clean numbers" >&2
fi

# --- results file and platform record ----------------------------------------
OUT="${OUT:-$ROOT/bench-results-$(hostname -s 2>/dev/null || echo host)-$(date +%Y%m%d-%H%M%S).txt}"
WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
unset TOKENIZERS_PARALLELISM

{
    echo "MapleBPE benchmark"
    echo "status:      $STATUS"
    echo "date:        $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit:      $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$ROOT" diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
    echo "kernel:      $(uname -srm)"
    echo "cpu threads: $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
    if command -v lscpu >/dev/null 2>&1; then
        lscpu | grep -E '^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU max MHz|Flags)' \
            | sed -E 's/^(Flags:[[:space:]]*).*(avx2).*$/\1(includes avx2)/' | sed -E 's/[[:space:]]+/ /g'
    fi
    echo "rustc:       $(rustc --version)"
    echo "corpus:      $(basename -- "$CORPUS"), $(wc -c < "$CORPUS" | tr -d ' ') bytes, $(awk 'END { print NR }' "$CORPUS") lines"
    echo "settings:    $ITERATIONS interleaved pairs per measurement, $RUNS runs"
    echo
} | tee "$OUT"

# --- model and benchmark ------------------------------------------------------
echo "fetching the cl100k_base vocabulary" >&2
curl -fsSL --proto '=https' --tlsv1.2 -o "$WORK/cl100k_base.tiktoken" "$VOCAB_URL"
if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "$WORK/cl100k_base.tiktoken" | cut -d ' ' -f 1)"
else
    ACTUAL="$(shasum -a 256 "$WORK/cl100k_base.tiktoken" | cut -d ' ' -f 1)"
fi
[[ "$ACTUAL" == "$VOCAB_SHA256" ]] || fail "the vocabulary download does not match its published hash"

echo "building and converting the model" >&2
cargo run -q --release --locked -p maplebpe-cli -- import --format tiktoken --pretokenizer cl100k \
    --input "$WORK/cl100k_base.tiktoken" --output "$WORK/cl100k.kdl"

echo "building the benchmark" >&2
(cd bench && cargo build -q --release --locked)

for run in $(seq 1 "$RUNS"); do
    {
        echo "== run $run of $RUNS"
        (cd bench && cargo run -q --release --locked -- \
            "$WORK/cl100k.kdl" "$WORK/cl100k_base.tiktoken" "$CORPUS" "$ITERATIONS")
        echo
    } 2>&1 | tee -a "$OUT"
done

echo "results written to $OUT" >&2
