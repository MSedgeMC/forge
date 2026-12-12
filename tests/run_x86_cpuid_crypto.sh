#!/bin/sh
# Direct execution test for x86-64 CPUID masking (Phase 1, Phase 2 AVX/AVX2/FMA
# with F16C, the AVX-512 F/DQ/IFMA/BW/VL group and the extensions group
# unmasked, the rest kept masked; docs/x86-64-cpu-features.md) and native
# AES-NI / SHA-NI / CRC32C codegen. A build with
# FORGE_X86_EXPOSE=avx,avx2,fma,ext must mask the AVX-512 group again, and one
# with FORGE_X86_EXPOSE=avx,avx2,fma,avx512 the extensions group.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-cpuid-crypto}
TARGET=${TARGET:-x86_64-apple-darwin}
if [ "$(uname -m)" = "arm64" ]; then
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/x86_cpuid_crypto.rs" -o "$OUT/$backend-$opt"
        if [ "$backend" = forge ]; then
            "$OUT/$backend-$opt" --assert-forge-mask --require-aes --run-crc32c > "$OUT/$backend-$opt.txt"
        else
            "$OUT/$backend-$opt" --require-aes --run-crc32c > "$OUT/$backend-$opt.txt"
        fi
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86-64 CPUID + crypto $TARGET O$opt: LLVM and Forge match ($(cat "$OUT/forge-$opt.txt"))"
done

FORGE_X86_EXPOSE=avx,avx2,fma,ext "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 \
    "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_cpuid_crypto.rs" -o "$OUT/forge-rollback-2"
"$OUT/forge-rollback-2" --assert-forge-mask --avx512-hidden --require-aes --run-crc32c > "$OUT/forge-rollback-2.txt"
echo "x86-64 CPUID + crypto $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,ext: AVX-512 masked ($(cat "$OUT/forge-rollback-2.txt"))"

FORGE_X86_EXPOSE=avx,avx2,fma,avx512 "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level=2 \
    "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_cpuid_crypto.rs" -o "$OUT/forge-no-ext-2"
"$OUT/forge-no-ext-2" --assert-forge-mask --ext-hidden --require-aes --run-crc32c > "$OUT/forge-no-ext-2.txt"
echo "x86-64 CPUID + crypto $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,avx512: extensions masked ($(cat "$OUT/forge-no-ext-2.txt"))"
