#!/bin/sh
# Relaxed SIMD end to end: tests/rust/wasm_relaxed_simd.rs (the 20 relaxed
# SIMD functions of `core::arch::wasm32`) compiled by LLVM and by Forge for
# wasm32-wasip1, linked by rust-lld and executed in Node. Forge's module must
# print what LLVM's prints, also where engines may differ: both hold the
# same instructions with the same operands. It must hold each of the 20
# instructions as often as LLVM's, and its object must declare
# `+relaxed-simd` and `+simd128`.
#
#   tests/run_wasm_relaxed_simd.sh            # -O0 and -O3
#   OPTS=3 tests/run_wasm_relaxed_simd.sh     # one level
#
# The feature is enabled by `-Ctarget-feature=+relaxed-simd`, then by the
# `#[target_feature(enable = "relaxed-simd")]` of the test's functions
# alone. Without either, an instruction is an error.
#
# Needs `node` and the nightly's wasm32-wasip1 std
# (`rustup target add wasm32-wasip1`). The modules are also validated by
# `wasm-tools` and run in `wasmtime` when these are installed.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-relaxed-simd}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
RUSTC="$RUSTC_BIN +${TOOLCHAIN:-nightly} --edition=2021 --target wasm32-wasip1 -Cpanic=abort -Cstrip=debuginfo -Awarnings"
SRC=$ROOT/tests/rust/wasm_relaxed_simd.rs
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
rm -rf "$OUT"
mkdir -p "$OUT"
relaxed_ops() { node --no-warnings "$ROOT/tests/wasm/simd_ops.mjs" "$1" relaxed; }
features() { node --no-warnings "$ROOT/tests/wasm/target_features.mjs" "$1"; }

for opt in ${OPTS:-0 3}; do
    for mode in flag attribute; do
        feature=
        [ "$mode" = attribute ] || feature=-Ctarget-feature=+relaxed-simd
        name=relaxed-$mode-$opt
        for backend in llvm forge; do
            set --
            [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
            # shellcheck disable=SC2086
            $RUSTC -Copt-level="$opt" $feature "$@" "$SRC" -o "$OUT/$name-$backend.wasm"
            # shellcheck disable=SC2086
            $RUSTC -Copt-level="$opt" $feature "$@" -Ccodegen-units=1 --emit=obj "$SRC" -o "$OUT/$name-$backend.o"
            node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$OUT/$name-$backend.wasm" > "$OUT/$name-$backend.txt"
            if command -v wasm-tools > /dev/null; then
                wasm-tools validate "$OUT/$name-$backend.wasm"
            fi
            if command -v wasmtime > /dev/null; then
                wasmtime run "$OUT/$name-$backend.wasm" > "$OUT/$name-$backend.wasmtime.txt"
            fi
        done
        cmp "$OUT/$name-llvm.txt" "$OUT/$name-forge.txt"
        if command -v wasmtime > /dev/null; then
            cmp "$OUT/$name-llvm.wasmtime.txt" "$OUT/$name-forge.wasmtime.txt"
        fi
        # `cfg(target_feature)` follows the command line.
        on=false
        [ "$mode" = attribute ] || on=true
        if [ "$(sed -n 1p "$OUT/$name-forge.txt")" != "relaxed-simd: $on, simd128: $on" ]; then
            echo "wasm32-wasip1 $name: cfg(target_feature) is \"$(sed -n 1p "$OUT/$name-forge.txt")\"" >&2
            exit 1
        fi
        # Each of the 20 instructions, as often as in LLVM's module.
        ops=$(relaxed_ops "$OUT/$name-forge.wasm")
        case " $ops " in *" 0 "*)
            echo "wasm32-wasip1 $name: relaxed SIMD instructions are missing ($ops)" >&2
            exit 1 ;;
        esac
        if [ "$ops" != "$(relaxed_ops "$OUT/$name-llvm.wasm")" ]; then
            echo "wasm32-wasip1 $name: relaxed SIMD instructions $ops, LLVM's $(relaxed_ops "$OUT/$name-llvm.wasm")" >&2
            exit 1
        fi
        # The object says what its code needs, as LLVM's does.
        for f in +relaxed-simd +simd128; do
            for backend in llvm forge; do
                if ! features "$OUT/$name-$backend.o" | grep -qx -e "$f"; then
                    echo "wasm32-wasip1 $name: the $backend object does not declare $f" >&2
                    exit 1
                fi
            done
        done
        echo "wasm32-wasip1 $name: LLVM and Forge match (relaxed SIMD instructions: $ops)"
    done
done

# Without the feature LLVM cannot select the instruction ("LLVM ERROR:
# Cannot select: intrinsic %llvm.wasm.relaxed.madd"); Forge says which
# feature is missing.
cat > "$OUT/no_feature.rs" <<'RS'
#![feature(link_llvm_intrinsics, repr_simd, simd_ffi)]
#![allow(internal_features, improper_ctypes)]
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F32x4([f32; 4]);
unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.wasm.relaxed.madd.v4f32"]
    fn madd(a: F32x4, b: F32x4, c: F32x4) -> F32x4;
}
#[target_feature(enable = "simd128")]
#[no_mangle]
pub fn f(a: F32x4, b: F32x4, c: F32x4) -> F32x4 {
    unsafe { madd(a, b, c) }
}
RS
# shellcheck disable=SC2086
if $RUSTC --crate-type=lib -Copt-level=0 "-Zcodegen-backend=$PLUGIN" --emit=obj "$OUT/no_feature.rs" -o "$OUT/no_feature.o" 2> "$OUT/no_feature.err"; then
    echo "wasm32-wasip1: a relaxed SIMD instruction compiled without relaxed-simd" >&2
    exit 1
fi
if ! grep -q 'requires the `relaxed-simd` target feature' "$OUT/no_feature.err"; then
    cat "$OUT/no_feature.err" >&2
    exit 1
fi
echo "wasm32-wasip1: a relaxed SIMD instruction without relaxed-simd is an error"
echo "wasm relaxed SIMD: all builds match"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
