#!/usr/bin/env bash
# Write models/training-data.kdl: the crates the shipped model is trained on.
#
# Selection rules, applied to the crates in the local Cargo registry cache
# (one, the newest version, per crate name):
#
#   * Only archives from a crates.io index are considered (the registry
#     directories named index.crates.io-*). Private registries, alternative
#     registries, and the temporary registries `cargo package` creates are
#     never read, so nothing outside crates.io can enter a public model.
#   * The crate must also be unpacked in the registry's src directory, which
#     is the case for the crates Cargo has actually built on this machine. Its
#     archive alone is not enough: the cache also holds archives of crates that
#     only some platforms use. (The unpacked copy is used for this check only;
#     nothing is read from it.)
#   * Every license named in the crate's `license` expression must be on the
#     permissive allow list below. A crate with no license field, or with any
#     license not on the list (MPL, LGPL, GPL, unknown), is left out.
#   * The crate's name, version and license are read from the Cargo.toml inside
#     the very archive that is hashed, never from a separately extracted copy,
#     so the license on record is the license of the bytes whose SHA-256 is
#     recorded. scripts/train-model.sh refuses any archive whose hash differs.
#
# Environment:
#   MANIFEST_OUT  where to write the manifest (default models/training-data.kdl)
#
# The result is a manifest that anyone can check: crate name, version,
# license, and archive hash. It is the single source of truth for what the
# model was trained on. Re-run this only when the training set should change;
# the output is sorted, so the same registry gives the same file.
#
# Usage: scripts/select-training-crates.sh

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
OUT="${MANIFEST_OUT:-$ROOT/models/training-data.kdl}"

ALLOWED=" MIT MIT-0 Apache-2.0 LLVM-exception BSD-2-Clause BSD-3-Clause ISC Zlib Unlicense 0BSD CC0-1.0 Unicode-3.0 Unicode-DFS-2016 "

# Per-file and per-crate size limits. Generated bindings (operating-system
# headers, cloud API clients) are enormous and repetitive; without limits they
# would outweigh hand-written code. They are recorded in the manifest so the
# training script applies exactly what the manifest says.
MAX_FILE_BYTES=1048576
MAX_CRATE_BYTES=4194304

REGISTRY="${CARGO_HOME:-$HOME/.cargo}/registry"
# Only crates.io's own index. The pattern is the directory Cargo creates for
# https://index.crates.io/; other registries get other names.
shopt -s nullglob
cache_dirs=("$REGISTRY"/cache/index.crates.io-*/)
src_dirs=("$REGISTRY"/src/index.crates.io-*/)
shopt -u nullglob
if ((${#cache_dirs[@]} == 0 || ${#src_dirs[@]} == 0)); then
    echo "no crates.io registry found under $REGISTRY" >&2
    exit 2
fi

# Whether a crate (name-version) has been unpacked by Cargo.
is_unpacked() {
    local dir
    for dir in "${src_dirs[@]}"; do
        [[ -d "$dir$1" ]] && return 0
    done
    return 1
}

STD_RUSTC="$(rustc --version)"

# Permissive means every license token is on the allow list. Filename expansion
# is off while the expression is split, so a token such as "*" stays a word
# instead of expanding to the names of files in the current directory.
license_allowed() {
    local expression="$1" token verdict=0
    [[ -n "$expression" ]] || return 1
    set -f
    for token in $(printf '%s' "$expression" | tr '()/+' '    '); do
        case "$token" in
            OR | AND | WITH) continue ;;
        esac
        if [[ "$ALLOWED" != *" $token "* ]]; then
            verdict=1
            break
        fi
    done
    set +f
    return "$verdict"
}

# Read a top-level [package] key from a normalized registry Cargo.toml.
package_field() {
    perl -ne '
        if (/^\[package\]/) { $in = 1; next }
        if (/^\[/) { $in = 0 }
        if ($in && /^'"$2"'\s*=\s*"([^"]*)"/) { print $1; exit }
    ' "$1"
}

TMP="$(mktemp "${TMPDIR:-/tmp}/training-crates.XXXXXX")"
TOML="$(mktemp "${TMPDIR:-/tmp}/training-toml.XXXXXX")"
trap 'rm -f -- "${TMP:?}" "${TOML:?}"' EXIT

MAX_TOML_BYTES=1048576
selected=0
skipped_license=0
skipped_unreadable=0
skipped_not_built=0
shopt -s nullglob
for cache in "${cache_dirs[@]}"; do
    for archive in "$cache"*.crate; do
        [[ -f "$archive" ]] || continue
        stem="$(basename -- "$archive" .crate)"
        if ! is_unpacked "$stem"; then
            skipped_not_built=$((skipped_not_built + 1))
            continue
        fi
        # The manifest of the crate is read out of the archive itself. A
        # crates.io archive holds everything under "<name>-<version>/".
        if ! tar -xzOf "$archive" -- "$stem/Cargo.toml" > "$TOML" 2> /dev/null; then
            skipped_unreadable=$((skipped_unreadable + 1))
            continue
        fi
        size="$(wc -c < "$TOML" | tr -d ' ')"
        if ((size == 0 || size > MAX_TOML_BYTES)); then
            skipped_unreadable=$((skipped_unreadable + 1))
            continue
        fi
        name="$(package_field "$TOML" name)"
        version="$(package_field "$TOML" version)"
        # Names and versions end up in a file name and a URL; accept only the
        # characters crates.io itself allows. The archive's own name must agree
        # with what its Cargo.toml says, or the file is not what it claims.
        [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ && "$version" =~ ^[0-9][0-9A-Za-z.+-]*$ ]] || {
            skipped_unreadable=$((skipped_unreadable + 1))
            continue
        }
        [[ "$stem" == "$name-$version" ]] || {
            skipped_unreadable=$((skipped_unreadable + 1))
            continue
        }
        case "$name" in maplebpe | maplebpe-*) continue ;; esac
        license="$(package_field "$TOML" license)"
        if ! license_allowed "$license"; then
            skipped_license=$((skipped_license + 1))
            continue
        fi
        hash="$(shasum -a 256 -- "$archive" | cut -d' ' -f1)"
        printf '%s\t%s\t%s\t%s\n' "$name" "$version" "$license" "$hash" >> "$TMP"
        selected=$((selected + 1))
    done
done
shopt -u nullglob

# Newest version of each crate: sort by name, then version (natural order), and
# keep the last line of each name.
mkdir -p -- "$ROOT/models"
{
    printf '// Training data for the shipped model. Generated by scripts/select-training-crates.sh.\n'
    printf '// Every crate is permissively licensed; see the license on each line.\n'
    printf '// scripts/train-model.sh downloads each archive, checks its sha256, and\n'
    printf '// refuses a mismatch.\n'
    printf 'training-data version=1 {\n'
    printf '    std toolchain="%s"\n' "$STD_RUSTC"
    printf '    limits max-file-bytes=%d max-crate-bytes=%d\n' "$MAX_FILE_BYTES" "$MAX_CRATE_BYTES"
    LC_ALL=C sort -t$'\t' -k1,1 -k2,2V "$TMP" \
        | awk -F'\t' '{ last[$1] = $0 } END { for (n in last) print last[n] }' \
        | LC_ALL=C sort -t$'\t' -k1,1 \
        | awk -F'\t' '{ printf "    crate name=\"%s\" version=\"%s\" license=\"%s\" sha256=\"%s\"\n", $1, $2, $3, $4 }'
    printf '}\n'
} > "$OUT"

echo "wrote $OUT"
echo "selected $(grep -c '^    crate ' "$OUT") crates; left out $skipped_license (license), $skipped_not_built (not built on this machine), $skipped_unreadable (archive unreadable or inconsistent)"
