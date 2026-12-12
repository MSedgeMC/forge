#!/bin/sh
# IFMA 52-bit multiply-adds against a known answer and a scalar model. LLVM's
# build runs them when the CPU has AVX512-IFMA or AVX-IFMA. Forge's default
# build lowers the AVX512-IFMA forms to `vpmadd52{l,h}uq` (128 and 256 bits
# with AVX512VL), so it runs them when the CPU has AVX512-IFMA and AVX512-VL
# (tests/x86_host.sh); its FORGE_NO_V512=1 build emulates them and runs them
# on any CPU (--emulated), as it does the AVX-IFMA forms.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-ifma}
TARGET=${TARGET:-x86_64-apple-darwin}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"
zmm=
if host_has avx512ifma avx512vl; then
    zmm=--emulated
fi
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_ifma.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_ifma.rs" -o "$OUT/forge-$opt"
    FORGE_NO_V512=1 "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_ifma.rs" -o "$OUT/forge-nov512-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    # shellcheck disable=SC2086 # $zmm is empty or one word
    forge_out=$("$OUT/forge-$opt" $zmm)
    nov512_out=$("$OUT/forge-nov512-$opt" --emulated)
    echo "IFMA $TARGET O$opt: LLVM $llvm_out, Forge $forge_out, Forge without V512 $nov512_out"
done

# The AVX512-IFMA forms are one instruction each, at every width; without
# V512 there is no `vpmadd52` and no `zmm`.
if command -v objdump >/dev/null 2>&1; then
    for build in forge-2 forge-nov512-2; do
        objdump -d -M intel "$OUT/$build" > "$OUT/$build.asm" 2>/dev/null \
            || objdump -d --x86-asm-syntax=intel "$OUT/$build" > "$OUT/$build.asm"
        own_asm "$OUT/$build.asm" x86_ifma > "$OUT/$build.own.asm"
    done
    for reg in zmm ymm xmm; do
        for op in vpmadd52luq vpmadd52huq; do
            if ! grep -Eq "[[:space:]]$op[[:space:]]+$reg" "$OUT/forge-2.own.asm"; then
                echo "expected $op $reg in $OUT/forge-2.own.asm" >&2
                exit 1
            fi
        done
    done
    if grep -Eq 'vpmadd52|zmm' "$OUT/forge-nov512-2.own.asm"; then
        echo "unexpected vpmadd52 or zmm in $OUT/forge-nov512-2.own.asm" >&2
        exit 1
    fi
    echo "IFMA disassembly check: OK"
fi
