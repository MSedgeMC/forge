#!/bin/sh
# Carry-less multiplies and CRC-style folds against a scalar model, and the
# run-time detection of VPCLMULQDQ: LLVM and Forge must detect it on the same
# CPUs. Forge's build runs the 256-bit form as one VEX.256 instruction when
# the CPU has it, and the 512-bit form as one EVEX.512 instruction, with the
# XORs of the AVX512VL fold fused into `vpternlogq`, so it runs them
# (--run-512) only when the CPU has AVX-512F, AVX512VL and VPCLMULQDQ
# (tests/x86_host.sh). Its FORGE_NO_V256=1 FORGE_NO_V512=1 build
# multiplies each 128-bit lane with PCLMULQDQ, so it runs everything on any
# CPU with AVX (--run-256, --run-512).
#
# RUNNER runs the binaries (an emulator for a CPU the host does not have;
# HOST_AVX512=1 when it has AVX-512).
# REQUIRE_VPCLMULQDQ=1 fails when the 256-bit instruction did not run.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-vpclmulqdq}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
RUNNER=${RUNNER:-}
REQUIRE_VPCLMULQDQ=${REQUIRE_VPCLMULQDQ:-0}
SRC=$ROOT/tests/rust/x86_vpclmulqdq.rs
. "$ROOT/tests/x86_host.sh"
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"

require=
if [ "$REQUIRE_VPCLMULQDQ" = "1" ]; then
    require=--require-vpclmulqdq
fi
zmm=
if host_has avx512f avx512vl vpclmulqdq; then
    zmm=--run-512
fi
detected() {
    sed -n 's/.* vpclmulqdq=\([a-z]*\) .*/\1/p' "$1"
}

for opt in ${OPTS:-0 1 2 3}; do
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "$SRC" -o "$OUT/llvm-$opt"
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-$opt"
    # shellcheck disable=SC2086
    FORGE_NO_V256=1 FORGE_NO_V512=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-nov256-$opt"

    # shellcheck disable=SC2086
    $RUNNER "$OUT/llvm-$opt" $require > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-$opt" --assert-forge-mask $zmm $require > "$OUT/forge-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-nov256-$opt" --assert-forge-mask --run-256 --run-512 $require > "$OUT/forge-nov256-$opt.txt"
    for build in forge forge-nov256; do
        if [ "$(detected "$OUT/llvm-$opt.txt")" != "$(detected "$OUT/$build-$opt.txt")" ]; then
            echo "VPCLMULQDQ detection differs at O$opt: LLVM $(cat "$OUT/llvm-$opt.txt"), $build $(cat "$OUT/$build-$opt.txt")" >&2
            exit 1
        fi
    done
    echo "x86 VPCLMULQDQ $TARGET O$opt: LLVM $(cat "$OUT/llvm-$opt.txt")"
    echo "x86 VPCLMULQDQ $TARGET O$opt: Forge $(cat "$OUT/forge-$opt.txt")"
    echo "x86 VPCLMULQDQ $TARGET O$opt: Forge without V256 $(cat "$OUT/forge-nov256-$opt.txt")"
done

# FORGE_X86_EXPOSE=avx,avx2,fma,ext hides AVX-512 again; VPCLMULQDQ stays.
# shellcheck disable=SC2086
FORGE_X86_EXPOSE=avx,avx2,fma,ext "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 ${RUSTFLAGS_EXTRA:-} \
    "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-rollback-2"
# shellcheck disable=SC2086
$RUNNER "$OUT/forge-rollback-2" --assert-forge-mask --avx512-hidden $require > "$OUT/forge-rollback-2.txt"
if [ "$(detected "$OUT/llvm-2.txt")" != "$(detected "$OUT/forge-rollback-2.txt")" ]; then
    echo "VPCLMULQDQ detection differs with FORGE_X86_EXPOSE=avx,avx2,fma,ext: $(cat "$OUT/forge-rollback-2.txt")" >&2
    exit 1
fi
echo "x86 VPCLMULQDQ $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,ext: $(cat "$OUT/forge-rollback-2.txt")"

# FORGE_X86_EXPOSE=none hides AVX, and VPCLMULQDQ with it.
# shellcheck disable=SC2086
FORGE_X86_EXPOSE=none "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 ${RUSTFLAGS_EXTRA:-} \
    "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-masked-2"
# shellcheck disable=SC2086
$RUNNER "$OUT/forge-masked-2" --assert-masked > "$OUT/forge-masked-2.txt"
echo "x86 VPCLMULQDQ $TARGET masked: $(cat "$OUT/forge-masked-2.txt")"

# The 256-bit form is one VEX.256 instruction, unless V256 is off.
if command -v objdump >/dev/null 2>&1; then
    for build in forge-2 forge-nov256-2; do
        objdump -d -M intel "$OUT/$build" > "$OUT/$build.asm" 2>/dev/null \
            || objdump -d --x86-asm-syntax=intel "$OUT/$build" > "$OUT/$build.asm"
        if grep -q '<bad>' "$OUT/$build.asm"; then
            echo "invalid instruction encoding found in $OUT/$build.asm" >&2
            exit 1
        fi
    done
    # GNU objdump prints alias mnemonics (vpclmullqlqdq..vpclmulhqhqdq) for
    # immediates 0x00/0x01/0x10/0x11, whereas llvm-objdump prints vpclmulqdq.
    if ! grep -Eq '[[:space:]]vpclmul(qdq|[lh]q[lh]qdq)[[:space:]].*ymm' "$OUT/forge-2.asm"; then
        echo "expected a VEX.256 vpclmulqdq in $OUT/forge-2.asm" >&2
        exit 1
    fi
    if grep -Eq '[[:space:]]vpclmul(qdq|[lh]q[lh]qdq)[[:space:]].*ymm' "$OUT/forge-nov256-2.asm"; then
        echo "unexpected VEX.256 vpclmulqdq in $OUT/forge-nov256-2.asm" >&2
        exit 1
    fi
    # The 512-bit multiplies are EVEX.512 instructions, and the XORs of the
    # AVX512VL fold one `vpternlogq $0x96` (the 512-bit fold's operands
    # still pass through stack slots, so its XORs stay `vpxorq`); without
    # V512 there is no `zmm`, `k` or EVEX.
    own_asm "$OUT/forge-2.asm" x86_vpclmulqdq > "$OUT/forge-2.own.asm"
    own_asm "$OUT/forge-nov256-2.asm" x86_vpclmulqdq > "$OUT/forge-nov256-2.own.asm"
    for want in 'vpclmul(qdq|[lh]q[lh]qdq)[[:space:]]+zmm' 'vpternlogq[[:space:]]+ymm.*0x96'; do
        if ! grep -Eq "[[:space:]]$want" "$OUT/forge-2.own.asm"; then
            echo "expected $want in $OUT/forge-2.own.asm" >&2
            exit 1
        fi
    done
    if grep -Eq 'zmm|vpternlog|\{k[0-7]\}|kmov' "$OUT/forge-nov256-2.own.asm"; then
        echo "unexpected AVX-512 instruction in $OUT/forge-nov256-2.own.asm" >&2
        exit 1
    fi
    echo "x86 VPCLMULQDQ disassembly check: OK"
fi
