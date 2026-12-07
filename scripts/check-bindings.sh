#!/usr/bin/env bash
# Build and test the Python and TypeScript bindings.
#
# Usage: scripts/check-bindings.sh
#
# Needs cargo, Node 20+ with npm, and Python 3.9+ with the venv module.
# Set MAPLEBPE_VENV to a virtualenv that already has maturin, pytest and mypy
# to skip creating one; otherwise a temporary virtualenv is built and removed.
#
# The script checks, in order:
#   1. the versions of every package agree;
#   2. the binding sources contain no hand-written `unsafe`;
#   3. the shared crate, the Python package, and the Node package each pass
#      rustfmt, clippy with warnings denied, and their own test suites;
#   4. Python is type-checked with `mypy --strict` and TypeScript with `tsc`
#      in strict mode.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$ROOT"

step() { printf '\n== %s\n' "$1"; }
fail() { printf 'error: %s\n' "$1" >&2; exit 1; }

# The bindings support Linux on x86_64 only (the npm package declares os and
# cpu, so npm refuses to install it anywhere else). ALLOW_ANY_PLATFORM=1 lets
# a developer on another machine run the checks anyway; it makes npm ignore
# the platform declaration, and its results say nothing about support.
PLATFORM="$(uname -s)-$(uname -m)"
NPM_FORCE=""
if [[ "$PLATFORM" != "Linux-x86_64" ]]; then
    [[ "${ALLOW_ANY_PLATFORM:-}" == "1" ]] \
        || fail "this is $PLATFORM; the bindings are supported on Linux-x86_64 only (ALLOW_ANY_PLATFORM=1 overrides, for development)"
    printf 'warning: running on %s, which is not supported; results do not count\n' "$PLATFORM" >&2
    NPM_FORCE="--force"
fi

# --- 1. versions -------------------------------------------------------------
step "versions agree"
cargo_version() { sed -n 's/^version = "\(.*\)"$/\1/p' "$1" | head -n 1; }
WORKSPACE_VERSION="$(cargo_version Cargo.toml)"
[[ -n "$WORKSPACE_VERSION" ]] || fail "cannot read the workspace version"
# Workspace members inherit the version; the two out-of-workspace bindings
# state it themselves and must match.
grep -q '^version.workspace = true$' bindings/common/Cargo.toml \
    || fail "bindings/common/Cargo.toml must inherit the workspace version"
for manifest in bindings/python/Cargo.toml bindings/node/Cargo.toml; do
    [[ "$(cargo_version "$manifest")" == "$WORKSPACE_VERSION" ]] \
        || fail "$manifest is not version $WORKSPACE_VERSION"
done
NODE_VERSION="$(sed -n 's/^  "version": "\(.*\)",$/\1/p' bindings/node/package.json)"
[[ "$NODE_VERSION" == "$WORKSPACE_VERSION" ]] \
    || fail "bindings/node/package.json is version $NODE_VERSION, not $WORKSPACE_VERSION"
echo "all at $WORKSPACE_VERSION"

# --- 2. unsafe policy --------------------------------------------------------
step "no hand-written unsafe in the bindings"
# Matches code, not prose: `unsafe` followed by a block, fn, impl, or trait,
# and any attribute that allows the lint.
if grep -rnE '(^|[^[:alnum:]_])unsafe[[:space:]]*(\{|fn[[:space:]]|impl|trait)|allow\([^)]*unsafe_code' \
    bindings/common/src bindings/python/src bindings/node/src bindings/node/build.rs; then
    fail "unsafe code found in a binding"
fi
grep -q 'forbid(unsafe_code)' bindings/common/src/lib.rs || fail "bindings/common must forbid unsafe_code"
grep -q 'forbid(unsafe_code)' bindings/python/src/lib.rs || fail "bindings/python must forbid unsafe_code"
grep -q 'deny(unsafe_code)' bindings/node/src/lib.rs || fail "bindings/node must deny unsafe_code"
echo "none"

# --- 3a. shared crate --------------------------------------------------------
step "shared binding crate"
(
    cd bindings/common
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo test
)

# --- 3b. Python --------------------------------------------------------------
step "Python package"
CLEANUP=""
if [[ -n "${MAPLEBPE_VENV:-}" ]]; then
    VENV="$MAPLEBPE_VENV"
    [[ -x "$VENV/bin/maturin" && -x "$VENV/bin/pytest" && -x "$VENV/bin/mypy" ]] \
        || fail "MAPLEBPE_VENV needs maturin, pytest, and mypy installed"
else
    VENV="$(mktemp -d)"
    CLEANUP="$VENV"
    trap '[[ -n "$CLEANUP" ]] && rm -rf -- "$CLEANUP"' EXIT
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --quiet --upgrade pip
    "$VENV/bin/pip" install --quiet maturin pytest mypy
fi
(
    cd bindings/python
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH" maturin develop --release
    PATH="$VENV/bin:$PATH" mypy
    PATH="$VENV/bin:$PATH" pytest -q
)

# --- 3c. TypeScript ----------------------------------------------------------
step "TypeScript package"
(
    cd bindings/node
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    # shellcheck disable=SC2086  # NPM_FORCE is empty or a single flag
    npm ci --ignore-scripts --no-audit --no-fund $NPM_FORCE
    npm run build
    npm test
)

step "all binding checks passed"
