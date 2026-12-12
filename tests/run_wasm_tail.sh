#!/bin/sh
# WebAssembly tail calls end to end: tests/rust/wasm_tail.rs (`become`,
# ten million calls deep) compiled for wasm32-unknown-unknown with
# `-Ctarget-feature=+tail-call` by LLVM and by Forge, linked by rust-lld and
# called from Node (tests/wasm/tail_calls.mjs). Both builds must return the
# same values, and Forge's must hold a `return_call` for each of LLVM's and
# name the callee of every `become` that names one (no pass may share the
# call between arms or functions: -O3 merges tails, -Os functions).
#
#   tests/run_wasm_tail.sh            # -O0, -O3 and -Os
#   OPTS=3 tests/run_wasm_tail.sh     # one level
#
# The same for tests/rust/wasm_tail_attr.rs, whose functions enable
# `tail-call` themselves (`#[target_feature]`) in a crate built without the
# flag, where only a `become` is a tail call (-O0, -O3, -Os and -Oz).
#
# Then what Forge refuses instead of growing the stack: a `become` without
# the feature, and one whose callee cannot return in its caller's place.
#
# Needs `node` and the nightly's wasm32-unknown-unknown std
# (`rustup target add wasm32-unknown-unknown`).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-tail}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
# `__stack_pointer` is exported for the harness, which checks that every
# call leaves it where it was.
RUSTC="$RUSTC_BIN +${TOOLCHAIN:-nightly} --edition=2021 -Cpanic=abort -Cstrip=debuginfo -Awarnings --target wasm32-unknown-unknown --crate-type=cdylib -Clink-arg=--export=__stack_pointer"
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
rm -rf "$OUT"
mkdir -p "$OUT"
for opt in ${OPTS:-0 3 s}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC -Copt-level="$opt" -Ctarget-feature=+tail-call "$@" "$ROOT/tests/rust/wasm_tail.rs" -o "$OUT/tail-$backend-$opt.wasm"
    done
    result=$(node --no-warnings "$ROOT/tests/wasm/tail_calls.mjs" "$OUT/tail-llvm-$opt.wasm" "$OUT/tail-forge-$opt.wasm")
    echo "wasm32-unknown-unknown tail calls O$opt: $result"
done
for opt in ${OPTS:-0 3 s z}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC -Copt-level="$opt" "$@" "$ROOT/tests/rust/wasm_tail_attr.rs" -o "$OUT/attr-$backend-$opt.wasm"
    done
    result=$(node --no-warnings "$ROOT/tests/wasm/tail_calls.mjs" "$OUT/attr-llvm-$opt.wasm" "$OUT/attr-forge-$opt.wasm" per_function)
    echo "wasm32-unknown-unknown tail calls of #[target_feature] functions O$opt: $result"
done

# Forge must fail to compile `$1` (a crate in $OUT) with `$2` flags, saying `$3`.
refuses() {
    # shellcheck disable=SC2086
    if $RUSTC -Copt-level=3 $2 "-Zcodegen-backend=$PLUGIN" "$OUT/$1.rs" -o "$OUT/$1.wasm" 2> "$OUT/$1.err"; then
        echo "$1: compiled, expected an error" >&2
        exit 1
    fi
    if ! grep -q "$3" "$OUT/$1.err"; then
        echo "$1: expected \"$3\", got:" >&2
        cat "$OUT/$1.err" >&2
        exit 1
    fi
    echo "wasm32-unknown-unknown $1: refused ($3)"
}
# Without the feature a `become` would be a call that keeps its caller's
# frame: an error, as with LLVM.
refuses_without_feature() {
    cp "$ROOT/tests/rust/wasm_tail.rs" "$OUT/no-feature.rs"
    refuses no-feature "$1" "explicit tail calls need -Ctarget-feature=+tail-call on wasm32"
}
refuses_without_feature ""
refuses_without_feature "-Ctarget-feature=+tail-call,-tail-call"
# A private function returns its two values on the operand stack, a function
# pointer's target through a hidden pointer: no `return_call` between them.
cat > "$OUT/mismatch.rs" <<'RS'
#![feature(explicit_tail_calls)]
#![allow(incomplete_features)]
type F = fn(u32) -> (u32, u32);
static TABLE: [F; 2] = [twice, through];
#[inline(never)]
fn through(x: u32) -> (u32, u32) {
    become std::hint::black_box(TABLE[(x & 1) as usize])(x >> 1)
}
fn twice(x: u32) -> (u32, u32) {
    (x, x)
}
#[no_mangle]
pub extern "C" fn entry(x: u32) -> u32 {
    let (a, b) = through(x);
    a ^ b
}
RS
refuses mismatch "-Ctarget-feature=+tail-call" "guaranteed tail call could not be honored"
echo "wasm tail calls: all builds match"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
