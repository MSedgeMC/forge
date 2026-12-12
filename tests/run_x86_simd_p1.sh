#!/bin/sh
# Differential runtime-detection and execution test for x86-64 SIMD Phase 1B +
# Phase 2E: verifies SSE3, PCLMULQDQ, SSSE3, SSE4.1, SSE4.2, BMI1, BMI2, AVX,
# AVX2, FMA and F16C are unmasked (AVX-512 F only where the OS saves the ZMM
# state, the AVX-512 extensions beyond the default group masked) and match
# LLVM at O0-O3.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-simd-p1}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
REQUIRE_P1=${REQUIRE_P1:-}
if [ -z "$REQUIRE_P1" ] && [ "$TARGET" = "x86_64-unknown-linux-gnu" ]; then
    REQUIRE_P1=1
fi
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_simd_p1.rs" -o "$OUT/llvm-$opt"
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_simd_p1.rs" -o "$OUT/forge-$opt"
    if [ "$REQUIRE_P1" = "1" ]; then
        "$OUT/llvm-$opt" --require-p1 > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" --assert-forge-mask --require-p1 > "$OUT/forge-$opt.txt"
    else
        "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" --assert-forge-mask > "$OUT/forge-$opt.txt"
    fi
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86 SIMD Phase 1B $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
done
