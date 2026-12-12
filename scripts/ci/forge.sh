#!/bin/sh
# CI's cargo: a released Forge, so the build store carries what did not
# change from one run to the next.
#
#   scripts/ci/forge.sh [+toolchain] build|test|clippy ... [cargo args]
#
# Environment:
#   CI_FORGE_HOME   the unpacked release (bin/forge, backend/)
#   CI_FORGE_STORE  the store the runs share
#
# The release only stands in for cargo and adds the store: `--llvm` keeps
# rustc's own code generation, so what is tested is this checkout, compiled
# the way plain cargo compiles it. The programs cargo starts (`test`, `run`)
# go through clean_env.rs, which takes Forge's variables back out: the tests
# see the environment plain cargo gives them, never the release's.
#
# Without a release at CI_FORGE_HOME, this is plain cargo.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)

if [ -z "${CI_FORGE_HOME:-}" ] || [ ! -x "$CI_FORGE_HOME/bin/forge" ]; then
    echo "::warning::no Forge release at CI_FORGE_HOME (${CI_FORGE_HOME:-unset}): building with plain cargo" >&2
    exec cargo "$@"
fi
: "${CI_FORGE_STORE:?CI_FORGE_STORE is not set}"

toolchain=
case "${1:-}" in
    +*) toolchain=$1; shift ;;
esac

# Cargo's runner for the host: clean_env.rs in front of every test program.
host=$(rustc -vV | sed -n 's/^host: //p')
[ -n "$host" ] || { echo "ci/forge.sh: rustc -vV names no host" >&2; exit 1; }
runner=$CI_FORGE_HOME/clean-env
if [ ! -x "$runner" ] || [ "$ROOT/scripts/ci/clean_env.rs" -nt "$runner" ]; then
    rustc --edition 2024 -O "$ROOT/scripts/ci/clean_env.rs" -o "$runner.$$"
    mv -f "$runner.$$" "$runner"
fi
CI_FORGE_RUNNER_VAR=CARGO_TARGET_$(printf '%s' "$host" | tr 'abcdefghijklmnopqrstuvwxyz.-' 'ABCDEFGHIJKLMNOPQRSTUVWXYZ__')_RUNNER
CI_FORGE_PATH=$PATH
export CI_FORGE_RUNNER_VAR CI_FORGE_PATH
export "$CI_FORGE_RUNNER_VAR=$runner"

# The rustup proxy sets both for a plain `cargo`; Forge starts the
# toolchain's cargo itself.
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
export CARGO_HOME RUSTUP_HOME

FORGE_HOME=$CI_FORGE_HOME
FORGE_STORE=$CI_FORGE_STORE
# No CPU budget to share: a runner has one build. The scheduler hands each
# rustc its threads a few at a time, and the large test crates that are left
# once the store has answered for the libraries need all the cores at once.
FORGE_SCHEDULER=0
export FORGE_HOME FORGE_STORE FORGE_SCHEDULER
# shellcheck disable=SC2086 # empty or one word
exec "$CI_FORGE_HOME/bin/forge" $toolchain --llvm "$@"
