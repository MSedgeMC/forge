#!/bin/sh
# Differential compilation, disassembly, and execution test for the AVX-512
# `zmm` data path (PR 2: moves, spills, constants, lane-wise operations, the
# `__m512` C ABI, `FORGE_NO_V512` parity). The program enables AVX-512 per
# function and never asks the CPU.
#
# Every opt level is built three ways (LLVM, Forge, Forge with
# `FORGE_NO_V512=1`) and disassembled:
#   * Forge's `avx512p1_*` functions decode cleanly and use `zmm`;
#   * with `FORGE_NO_V512=1` they have no `zmm` outside the two functions
#     whose C signature passes `__m512` in `zmm` registers.
# The three programs run and must print the same line when the host has
# AVX-512 (`REQUIRE_AVX512=1` makes a host without it an error instead of a
# skip).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
case "$(uname -s)" in
    Darwin) DEFAULT_TARGET=x86_64-apple-darwin; DYLIB=dylib ;;
    *) DEFAULT_TARGET=x86_64-unknown-linux-gnu; DYLIB=so ;;
esac
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$DYLIB}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-p1}
TARGET=${TARGET:-$DEFAULT_TARGET}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
REQUIRE_AVX512=${REQUIRE_AVX512:-0}
SRC="$ROOT/tests/rust/x86_avx512_p1.rs"
mkdir -p "$OUT"

# `llvm-objdump`: $LLVM_OBJDUMP, on PATH, or the toolchain's llvm-tools.
OBJDUMP=${LLVM_OBJDUMP:-}
if [ -z "$OBJDUMP" ]; then
    if command -v llvm-objdump >/dev/null 2>&1; then
        OBJDUMP=llvm-objdump
    else
        SYSROOT=$("$RUSTC" "+$TOOLCHAIN" --print sysroot)
        for f in "$SYSROOT"/lib/rustlib/*/bin/llvm-objdump; do
            [ -x "$f" ] && OBJDUMP=$f && break
        done
    fi
fi

host_has_avx512() {
    case "$(uname -s)" in
        Darwin) [ "$(sysctl -n hw.optional.avx512f 2>/dev/null || echo 0)" = "1" ] ;;
        *) grep -qw avx512f /proc/cpuinfo 2>/dev/null ;;
    esac
}

# The instructions of the `avx512p1_*` functions of $1 whose names do (or,
# with -v, do not) match $2, up to each function's literal pool: the
# lowest address one of its instructions reads RIP-relative.
funcs() {
    awk -v want="$2" -v invert="${3:-}" '
        function hex(s,   i, v, c) {
            v = 0
            s = tolower(s)
            sub(/^0x/, "", s)
            for (i = 1; i <= length(s); i++) {
                c = index("0123456789abcdef", substr(s, i, 1))
                if (c == 0) break
                v = v * 16 + c - 1
            }
            return v
        }
        function flush(   i) {
            for (i = 1; i <= n; i++) if (addr[i] < lim) print text[i]
            n = 0; lim = 1e300; pend = 0
        }
        BEGIN { flush() }
        />:$/ {
            flush()
            name = $0; sub(/.*</, "", name); sub(/>:$/, "", name); sub(/^_/, "", name)
            on = (name ~ /^avx512p1_/) && ((name ~ want) != (invert == "-v"))
            next
        }
        on && /^ *[0-9a-f]+:/ {
            a = $1; sub(/:$/, "", a); a = hex(a)
            if (pend) { if (a + disp < lim) lim = a + disp; pend = 0 }
            n++; addr[n] = a; text[n] = $0
            if (match($0, /\[rip [+-] 0x[0-9a-f]+\]/)) {
                d = substr($0, RSTART, RLENGTH)
                neg = (d ~ /rip -/)
                sub(/.*0x/, "", d); sub(/\]/, "", d)
                disp = neg ? -hex(d) : hex(d)
                pend = 1
            }
        }
        END { flush() }' "$1"
}

disasm() {
    "$OBJDUMP" -d --no-show-raw-insn --x86-asm-syntax=intel --mattr=+avx512f,+avx512bw,+avx512dq,+avx512vl "$1" > "$2"
}

RUN=0
if host_has_avx512; then
    RUN=1
elif [ "$REQUIRE_AVX512" = "1" ]; then
    echo "this host has no AVX-512 and REQUIRE_AVX512=1" >&2
    exit 1
fi

for opt in ${OPTS:-0 1 2 3}; do
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$SRC" -o "$OUT/llvm-$opt"
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-$opt"
    FORGE_NO_V512=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-nov512-$opt"

    if [ -n "$OBJDUMP" ]; then
        disasm "$OUT/forge-$opt" "$OUT/forge-$opt.asm"
        disasm "$OUT/forge-nov512-$opt" "$OUT/forge-nov512-$opt.asm"
        for asm in "$OUT/forge-$opt.asm" "$OUT/forge-nov512-$opt.asm"; do
            if funcs "$asm" . | grep -Eq '<unknown>|\(bad\)'; then
                echo "undecodable instruction in $asm" >&2
                exit 1
            fi
        done
        if ! funcs "$OUT/forge-$opt.asm" '^avx512p1_(int32|float|pressure)$' | grep -Eq '[^_a-z]zmm[0-9]'; then
            echo "expected zmm code in $OUT/forge-$opt.asm" >&2
            exit 1
        fi
        if funcs "$OUT/forge-nov512-$opt.asm" '^avx512p1_abi_' -v | grep -Eq '[^_a-z]zmm[0-9]'; then
            echo "FORGE_NO_V512=1 left zmm code outside the __m512 ABI functions in $OUT/forge-nov512-$opt.asm:" >&2
            funcs "$OUT/forge-nov512-$opt.asm" '^avx512p1_abi_' -v | grep -E '[^_a-z]zmm[0-9]' | head -20 >&2
            exit 1
        fi
    fi

    if [ "$RUN" = "1" ]; then
        "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
        "$OUT/forge-$opt" > "$OUT/forge-$opt.txt"
        "$OUT/forge-nov512-$opt" > "$OUT/forge-nov512-$opt.txt"
        cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
        cmp "$OUT/llvm-$opt.txt" "$OUT/forge-nov512-$opt.txt"
        echo "x86 AVX-512 P1 $TARGET O$opt: $(cat "$OUT/forge-$opt.txt")"
    else
        echo "x86 AVX-512 P1 $TARGET O$opt: built and disassembled (no AVX-512 on this host, not run)"
    fi
done

# The single-instruction `zmm` forms at O2.
if [ -n "$OBJDUMP" ]; then
    for mnem in vmovdqu64 vpaddd vpsubq vpmulld vpmuludq vpminsd vpmaxuq vpsrad vpsraq vaddps vdivpd vsqrtps vcvtdq2ps vcvtudq2ps vpaddb vpmullw vpmullq vpternlogq vpcmpltd vpcmpeqb; do
        if ! funcs "$OUT/forge-2.asm" . | grep -Eq "[[:space:]]${mnem}[[:space:]].*zmm"; then
            echo "expected '$mnem' on zmm in $OUT/forge-2.asm" >&2
            exit 1
        fi
    done
    echo "x86 AVX-512 P1 disassembly check: OK"
fi
