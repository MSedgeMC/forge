#!/bin/sh
# The AVX-512 intrinsics Forge models exactly (tier 2) without another test:
# the masked F16C conversions and VAES. tests/rust/x86_avx512_tier2.rs checks
# each against F16C and AES-NI lane by lane and prints a digest of every
# result; on a CPU with AVX512F, AVX512VL, F16C and VAES, LLVM's build (the
# real instructions), Forge's default build and its FORGE_NO_V512=1 build
# must print the same digest. Forge masks VAES (and AVX-512 by default) in
# CPUID, so its builds run with --emulated (tests/x86_host.sh).
#
# RUNNER runs the binaries; HOST_AVX512=1 or 0 overrides the host check.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-tier2}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
RUNNER=${RUNNER:-}
SRC=$ROOT/tests/rust/x86_avx512_tier2.rs
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"

full=0
if host_has avx512f avx512vl f16c vaes; then
    full=1
fi
emulated=
if [ "$full" = 1 ]; then
    emulated=--emulated
fi
# The FORGE_NO_V512=1 build needs AVX, F16C and AES-NI only.
nov512=
if [ "$full" = 1 ] || host_has avx f16c aes; then
    nov512=--emulated
fi

digest() {
    sed -n 's/.* digest=\([0-9a-f]*\)$/\1/p' "$1"
}

for opt in ${OPTS:-0 1 2 3}; do
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "$SRC" -o "$OUT/llvm-$opt"
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-$opt"
    # shellcheck disable=SC2086
    FORGE_NO_V512=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-nov512-$opt"

    # shellcheck disable=SC2086
    $RUNNER "$OUT/llvm-$opt" $emulated > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-$opt" $emulated > "$OUT/forge-$opt.txt"
    # shellcheck disable=SC2086
    $RUNNER "$OUT/forge-nov512-$opt" $nov512 > "$OUT/forge-nov512-$opt.txt"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: LLVM $(cat "$OUT/llvm-$opt.txt")"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: Forge $(cat "$OUT/forge-$opt.txt")"
    echo "x86 AVX-512 tier 2 $TARGET O$opt: Forge without V512 $(cat "$OUT/forge-nov512-$opt.txt")"
    if [ "$full" = 1 ]; then
        for build in forge forge-nov512; do
            if [ "$(digest "$OUT/llvm-$opt.txt")" != "$(digest "$OUT/$build-$opt.txt")" ]; then
                echo "$build differs from LLVM at O$opt" >&2
                exit 1
            fi
        done
        if grep -q 'f16c=0\|vaes=0' "$OUT/llvm-$opt.txt"; then
            echo "a group did not run at O$opt" >&2
            exit 1
        fi
    fi
done
