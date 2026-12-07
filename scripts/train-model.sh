#!/usr/bin/env bash
# Train the shipped model: one SuperBPE vocabulary over the Rust standard
# library and the permissively licensed crates listed in models/training-data.kdl.
#
# What it does:
#   1. Reads models/training-data.kdl (the crate list, their sha256 hashes, and
#      the size limits).
#   2. Downloads each crate archive from crates.io over HTTPS, or takes it from
#      the cache, and refuses any archive whose sha256 differs from the manifest.
#      Every archive is copied into a private work directory first, and the hash
#      check and the extraction both use that copy, so nobody who can write to
#      the cache can swap the file between the two. A download reaches the
#      cache only after its hash matched.
#   3. Checks each archive before unpacking (only regular files and directories
#      inside the crate's own folder, no ".." and a bounded unpacked size),
#      extracts only the .rs files, applies the size limits, and concatenates
#      them in a fixed order, after the Rust standard library source (core and
#      std from the rust-src component; the toolchain must match the manifest).
#   4. Removes hidden characters from the training text (the same set as
#      is_hidden in crates/core/src/hidden.rs, counted and reported). This only
#      changes what the model learns from. It does not change the model's input
#      policy: the trainer then runs with --hidden reject, so it refuses any
#      hidden character that survived, and the model is written as
#      hidden="reject", like every default model.
#
# Output: the path given by MODEL_OUT (default models/rust-superword.kdl).
#
# Environment:
#   VOCAB_SIZE            vocabulary size (default 1048576, the library maximum)
#   MODEL_OUT             where to write the model
#   MAPLEBPE_CRATE_CACHE  directory of <name>-<version>.crate files, downloaded
#                         into when a file is missing (default target/training-crates;
#                         ~/.cargo/registry/cache/<index>/ works too)
#   ALLOW_TOOLCHAIN_DRIFT=1  train even if rustc differs from the manifest
#
# Usage: scripts/train-model.sh

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$ROOT"

MANIFEST="$ROOT/models/training-data.kdl"
VOCAB_SIZE="${VOCAB_SIZE:-1048576}"
MODEL_OUT="${MODEL_OUT:-$ROOT/models/rust-superword.kdl}"
CACHE="${MAPLEBPE_CRATE_CACHE:-$ROOT/target/training-crates}"

[[ -f "$MANIFEST" ]] || { echo "missing $MANIFEST; run scripts/select-training-crates.sh" >&2; exit 2; }
[[ "$VOCAB_SIZE" =~ ^[0-9]+$ ]] || { echo "VOCAB_SIZE must be a number" >&2; exit 2; }

# --- the Rust standard library source --------------------------------------

rustc_now="$(rustc --version)"
rustc_manifest="$(sed -n 's/^    std toolchain="\([^"]*\)"$/\1/p' "$MANIFEST")"
if [[ "$rustc_now" != "$rustc_manifest" && "${ALLOW_TOOLCHAIN_DRIFT:-0}" != 1 ]]; then
    echo "toolchain differs from the manifest:" >&2
    echo "  installed: $rustc_now" >&2
    echo "  manifest:  $rustc_manifest" >&2
    echo "install that toolchain, or set ALLOW_TOOLCHAIN_DRIFT=1 to train anyway" >&2
    exit 2
fi
LIBRARY="$(rustc --print sysroot)/lib/rustlib/src/rust/library"
if [[ ! -d "$LIBRARY/core/src" || ! -d "$LIBRARY/std/src" ]]; then
    echo "rust-src is missing; run: rustup component add rust-src" >&2
    exit 2
fi
echo "rustc: $rustc_now"

# --- the trainer ------------------------------------------------------------

# Read Cargo's whole JSON output into a variable, so no writer can get SIGPIPE.
# The executable path comes from Cargo, which stays correct when CARGO_TARGET_DIR
# points somewhere else.
BUILD_OUTPUT="$(cargo build -q --locked --release -p maplebpe-cli --message-format=json-render-diagnostics)"
BIN="$(printf '%s\n' "$BUILD_OUTPUT" \
    | awk -F'"executable":"' 'NF > 1 && found == "" { split($2, rest, "\""); if (rest[1] ~ /\/bpe$/) found = rest[1] } END { print found }')"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
    echo "could not find the bpe binary after building" >&2
    exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bpe-train.XXXXXX")"
# The cache file being written, so a failure never leaves a half-written one.
CACHE_TMP=""
STAGED_MODEL=""
cleanup() {
    rm -rf -- "${WORK:?}"
    [[ -z "$CACHE_TMP" ]] || rm -f -- "$CACHE_TMP"
    [[ -z "$STAGED_MODEL" ]] || rm -f -- "$STAGED_MODEL"
}
# Run cleanup on every exit path. INT and TERM turn into an exit with the
# conventional status, so the EXIT trap runs once and the script stops.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --- the crates -------------------------------------------------------------

MAX_FILE_BYTES="$(sed -n 's/^    limits max-file-bytes=\([0-9]*\) max-crate-bytes=[0-9]*$/\1/p' "$MANIFEST")"
MAX_CRATE_BYTES="$(sed -n 's/^    limits max-file-bytes=[0-9]* max-crate-bytes=\([0-9]*\)$/\1/p' "$MANIFEST")"
[[ "$MAX_FILE_BYTES" =~ ^[0-9]+$ && "$MAX_CRATE_BYTES" =~ ^[0-9]+$ ]] \
    || { echo "the manifest has no usable limits line" >&2; exit 2; }

mkdir -p -- "$CACHE"
# An absolute path cannot be mistaken for an option by chmod, whose handling of
# "--" differs between systems.
CACHE="$(cd -- "$CACHE" && pwd -P)"

# Every .rs file under $1, in a fixed order, skipping symlinks (find -type f)
# and files over the limits.
#
# find runs from inside $1 and sees only paths relative to it. The skip for
# build output ("target") must not be able to match the part of the path that
# leads to $1, for example a TMPDIR or a toolchain directory with "target" in
# it, which would silently drop every file. The relative paths sort exactly as
# the full ones did, because they share one prefix.
emit_crate() {
    (
        cd -- "$1"
        find . -type f -name '*.rs' -not -path '*/target/*' -print0 | LC_ALL=C sort -z \
            | perl -0e '
                my ($max_file, $max_crate) = @ARGV;
                my $total = 0;
                while (defined(my $path = <STDIN>)) {
                    chomp $path;
                    my $size = -s $path;
                    next if !defined $size || $size > $max_file || $total + $size + 1 > $max_crate;
                    open(my $in, "<:raw", $path) or next;
                    my $body = do { local $/; <$in> };
                    close $in;
                    print STDOUT $body, "\n";
                    $total += $size + 1;
                }' "$MAX_FILE_BYTES" "$MAX_CRATE_BYTES"
    )
}

# Refuse an archive that is anything but a plain crate: every entry must be a
# regular file or a directory (no symlinks, hard links or devices), must sit
# inside "$2/" (the crate's own folder), and must not climb out with "..", and
# the unpacked size must stay under MAX_UNPACKED_BYTES. A list of the .rs files
# to extract is written to $3. Hashes pin the bytes of the crates in the
# manifest today; this protects the next manifest.
MAX_ARCHIVE_BYTES=134217728
MAX_UNPACKED_BYTES=536870912
check_archive() {
    local archive="$1" top="$2" members="$3" kinds names kind member unpacked
    kinds="$(tar -tvzf "$archive")" || return 1
    while IFS= read -r kind; do
        [[ -z "$kind" || "$kind" =~ ^[-d] ]] || return 1
    done <<< "$kinds"
    names="$(tar -tzf "$archive")" || return 1
    : > "$members"
    while IFS= read -r member; do
        [[ -n "$member" ]] || continue
        [[ "$member" == "$top/"* || "$member" == "$top" ]] || return 1
        [[ "/$member/" != */../* ]] || return 1
        if [[ "$member" == *.rs ]]; then
            printf '%s\n' "$member" >> "$members"
        fi
    done <<< "$names"
    # The archive is gzip; count what it unpacks to, stopping early on a bomb.
    unpacked="$({ gzip -dc < "$archive" || true; } | head -c $((MAX_UNPACKED_BYTES + 1)) | wc -c | tr -d ' ')"
    ((unpacked <= MAX_UNPACKED_BYTES)) || return 1
}

# Remove every hidden character from stdin, writing the rest to stdout and the
# count to stderr. The set is the one is_hidden in crates/core/src/hidden.rs
# uses; keep the two in step. The trainer runs with --hidden reject afterwards,
# so a character missed here fails the build instead of reaching the model.
# Input must be valid UTF-8; anything else stops the script.
strip_hidden() {
    local program
    IFS= read -r -d '' program <<'PERL' || true
use strict;
use warnings;

my @ranges = (
    [0x00, 0x08], [0x0B, 0x0B], [0x0C, 0x0C], [0x0E, 0x1F], [0x7F, 0x9F],   # controls; tab, LF, CR kept
    [0xAD, 0xAD], [0x34F, 0x34F], [0x600, 0x605], [0x61C, 0x61C], [0x6DD, 0x6DD],
    [0x70F, 0x70F], [0x890, 0x891], [0x8E2, 0x8E2],
    [0x115F, 0x1160], [0x17B4, 0x17B5], [0x180B, 0x180F], [0x200B, 0x200F],
    [0x2028, 0x2029], [0x202A, 0x202E], [0x2060, 0x206F], [0x2800, 0x2800],
    [0x3164, 0x3164], [0xFE00, 0xFE0F], [0xFEFF, 0xFEFF], [0xFFA0, 0xFFA0],
    [0xFFF0, 0xFFF8], [0xFFF9, 0xFFFB], [0xFDD0, 0xFDEF],
    [0x110BD, 0x110BD], [0x110CD, 0x110CD], [0x13430, 0x1343F], [0x16FE4, 0x16FE4],
    [0x1BCA0, 0x1BCA3],
    [0x1D159, 0x1D159], [0x1D173, 0x1D17A],
    [0xE000, 0xF8FF], [0xE0000, 0xE0FFF], [0xF0000, 0x10FFFF],
);
# Noncharacters: the last two code points of every plane.
push @ranges, map { [ ($_ << 16) | 0xFFFE, ($_ << 16) | 0xFFFF ] } 0 .. 16;

my $class = join '', map {
    $_->[0] == $_->[1]
        ? sprintf("\\x{%X}", $_->[0])
        : sprintf("\\x{%X}-\\x{%X}", $_->[0], $_->[1])
} @ranges;
my $hidden = qr/[$class]/;

my $removed = 0;
while (my $line = <STDIN>) {
    # utf8::decode accepts every code point Rust accepts, noncharacters included,
    # and returns false on malformed bytes. A line ends at LF, which never falls
    # inside a UTF-8 sequence, so each line is decoded on its own.
    my $text = $line;
    utf8::decode($text) or die "training text is not valid UTF-8 (input line $.)\n";
    $removed += ($text =~ s/$hidden//g);
    # A lone CR (not part of CRLF) is refused by the Rust filter; strip it here
    # so the trainer does not fail on the same corpus.
    $removed += ($text =~ s/\r(?!\n)//g);
    utf8::encode($text);
    print STDOUT $text;
}
print STDERR "removed $removed hidden characters from the training text\n";
PERL
    perl -e "$program"
}

echo "adding the Rust standard library"
emit_crate "$LIBRARY/core/src" > "$WORK/raw.txt"
emit_crate "$LIBRARY/std/src" >> "$WORK/raw.txt"

count=0
empty=0
while IFS= read -r line; do
    if [[ ! "$line" =~ ^\ \ \ \ crate\ name=\"([A-Za-z0-9_-]+)\"\ version=\"([0-9A-Za-z.+-]+)\"\ license=\"[^\"]*\"\ sha256=\"([0-9a-f]{64})\"$ ]]; then
        # A crate line that does not parse must stop the run: skipping it would
        # quietly train on less than the manifest says.
        if [[ "$line" =~ ^[[:space:]]*crate[[:space:]] ]]; then
            printf 'malformed crate line in the manifest: %q\n' "$line" >&2
            exit 2
        fi
        continue
    fi
    name="${BASH_REMATCH[1]}"
    version="${BASH_REMATCH[2]}"
    want="${BASH_REMATCH[3]}"
    cached="$CACHE/$name-$version.crate"

    # Work on a private copy. The hash is checked on this copy and the archive
    # is unpacked from this copy, so a change to the cache file after the check
    # cannot reach the corpus.
    copy="$WORK/archive.crate"
    rm -f -- "$copy"
    fetched=0
    if [[ -f "$cached" ]]; then
        size="$(wc -c < "$cached" | tr -d ' ')"
        if ((size > MAX_ARCHIVE_BYTES)); then
            echo "cached archive for $name $version is over $MAX_ARCHIVE_BYTES bytes" >&2
            exit 1
        fi
        cp -- "$cached" "$copy"
    else
        curl --fail --silent --show-error --location --proto '=https' --tlsv1.2 \
            --retry 3 --connect-timeout 30 --max-time 600 --max-filesize "$MAX_ARCHIVE_BYTES" \
            --user-agent 'maplebpe-training (https://github.com/TheMapleseed/MapleBPE)' \
            --output "$copy" "https://static.crates.io/crates/$name/$name-$version.crate" < /dev/null
        fetched=1
    fi
    have="$(shasum -a 256 -- "$copy" | cut -d' ' -f1)"
    if [[ "$have" != "$want" ]]; then
        echo "sha256 mismatch for $name $version" >&2
        echo "  manifest: $want" >&2
        echo "  archive:  $have" >&2
        exit 1
    fi
    if ((fetched)); then
        # Only a verified download enters the cache, through a file this run
        # created exclusively, and the rename replaces rather than follows
        # whatever is at the final name.
        CACHE_TMP="$(mktemp "$CACHE/.download.XXXXXX")"
        cp -- "$copy" "$CACHE_TMP"
        chmod 644 "$CACHE_TMP"
        mv -- "$CACHE_TMP" "$cached"
        CACHE_TMP=""
    fi

    if ! check_archive "$copy" "$name-$version" "$WORK/members.txt"; then
        echo "refusing $name $version: the archive is not a plain crate (only regular files and directories under $name-$version/, no .., at most $MAX_UNPACKED_BYTES bytes unpacked)" >&2
        exit 1
    fi
    dest="$WORK/crates/$name-$version"
    mkdir -p -- "$dest"
    before="$(wc -c < "$WORK/raw.txt" | tr -d ' ')"
    if [[ -s "$WORK/members.txt" ]]; then
        tar -xzf "$copy" -C "$dest" --no-same-owner -T "$WORK/members.txt"
        chmod -R u+rwX "$dest"
        emit_crate "$dest" >> "$WORK/raw.txt"
    fi
    after="$(wc -c < "$WORK/raw.txt" | tr -d ' ')"
    if ((after == before)); then
        empty=$((empty + 1))
    fi
    rm -rf -- "$dest"
    count=$((count + 1))
done < "$MANIFEST"
((count > 0)) || { echo "the manifest lists no crates" >&2; exit 2; }
echo "added $count crates ($empty contributed no text)"
# Nearly every crate has source. If many added nothing, something is wrong with
# the extraction or the filters, and training on what is left would be quietly
# worse than the manifest says.
if ((empty * 20 > count)); then
    echo "more than 5% of the crates contributed no text; stopping" >&2
    exit 1
fi

strip_hidden < "$WORK/raw.txt" > "$WORK/train.txt"
echo "corpus: $(wc -c < "$WORK/train.txt" | tr -d ' ') bytes, sha256 $(shasum -a 256 < "$WORK/train.txt" | cut -d' ' -f1)"

# --- training ---------------------------------------------------------------

# --hidden reject is the default, written out so the intent is visible. The
# trainer checks every byte of the corpus and fails on the first hidden character.
"$BIN" train --force --hidden reject --vocab-size "$VOCAB_SIZE" --output "$WORK/model.kdl" -- "$WORK/train.txt"

# The result must carry the default security and refuse a hidden character.
grep -qxF '    security hidden="reject" parse-specials=0' "$WORK/model.kdl" \
    || { echo "the trained model does not have the default security line" >&2; exit 1; }
"$BIN" encode --model "$WORK/model.kdl" --text 'fn main() {}' > /dev/null
if "$BIN" encode --model "$WORK/model.kdl" --text $'a\xe2\x80\x8bb' > /dev/null 2>&1; then
    echo "the trained model accepted a hidden character" >&2
    exit 1
fi

# Replace the output in one step. The model is first copied next to its final
# place, since $WORK may be on another filesystem and a move across filesystems
# is not atomic, and then renamed over the old file, so an interruption leaves
# either the old model or the whole new one.
[[ ! -d "$MODEL_OUT" ]] || { echo "MODEL_OUT is a directory: $MODEL_OUT" >&2; exit 2; }
mkdir -p -- "$(dirname -- "$MODEL_OUT")"
OUT_DIR="$(cd -- "$(dirname -- "$MODEL_OUT")" && pwd -P)"
FINAL="$OUT_DIR/$(basename -- "$MODEL_OUT")"
STAGED_MODEL="$(mktemp "$OUT_DIR/.model.XXXXXX")"
cp -- "$WORK/model.kdl" "$STAGED_MODEL"
chmod 644 "$STAGED_MODEL"
mv -- "$STAGED_MODEL" "$FINAL"
STAGED_MODEL=""
echo "wrote $FINAL"
echo "done"
