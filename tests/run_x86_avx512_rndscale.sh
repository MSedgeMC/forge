#!/bin/sh
# `vrndscale` (`_mm*_roundscale_{ps,pd,ss,sd}`, the masked, zero-masked and
# `_round` forms): tests/rust/x86_avx512_rndscale.rs checks every lane
# against a scalar model and prints a hash of every result.
#
# Every opt level builds the program three ways: LLVM; Forge with its
# defaults (the native `vrndscalep{s,d}`); and Forge with FORGE_NO_V512=1
# (the exact model, no zmm, opmask or EVEX code, which runs anywhere with
# `--emulated`). With AVX512F and VL on the host (`REQUIRE_AVX512=1` makes
# their absence an error), all three run and must print the same line.
# Elsewhere the FORGE_NO_V512=1 build runs and the others are only built.
#
# With an llvm-objdump, also checked: the Forge builds decode cleanly, the
# FORGE_NO_V512=1 builds have no zmm, opmask, `{k}` or `vrndscale`
# instruction, and the default Forge build at O2 uses `vrndscaleps` and
# `vrndscalepd` on zmm, ymm and xmm registers and under a mask.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
case "$(uname -s)" in
    Darwin) DEFAULT_TARGET=x86_64-apple-darwin; DYLIB=dylib ;;
    *) DEFAULT_TARGET=x86_64-unknown-linux-gnu; DYLIB=so ;;
esac
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$DYLIB}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-rndscale}
TARGET=${TARGET:-$DEFAULT_TARGET}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
REQUIRE_AVX512=${REQUIRE_AVX512:-0}
SRC=$ROOT/tests/rust/x86_avx512_rndscale.rs
. "$ROOT/tests/x86_host.sh"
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

# The instructions of the program's own functions and of the `core_arch`
# intrinsics compiled into it, up to each function's literal pool: the
# lowest address past it that one of its instructions reads RIP-relative
# (pool bytes can decode as anything).
funcs() {
    awk '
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
            name = $0; sub(/.*</, "", name); sub(/>:$/, "", name)
            on = (name ~ /x86_avx512_rndscale/) || (name ~ /core_arch/)
            next
        }
        on && /^ *[0-9a-f]+:/ {
            a = $1; sub(/:$/, "", a); a = hex(a)
            if (pend) { if (disp > 0 && a + disp < lim) lim = a + disp; pend = 0 }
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
if host_has avx512f avx512vl; then
    RUN=1
elif [ "$REQUIRE_AVX512" = "1" ]; then
    echo "this host lacks AVX512F or AVX512VL and REQUIRE_AVX512=1" >&2
    exit 1
fi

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

    if [ -n "$OBJDUMP" ]; then
        for build in forge forge-nov512; do
            disasm "$OUT/$build-$opt" "$OUT/$build-$opt.asm"
            if funcs "$OUT/$build-$opt.asm" | grep -Eq '<unknown>|\(bad\)'; then
                echo "undecodable instruction in $OUT/$build-$opt.asm" >&2
                exit 1
            fi
        done
        bad='[^_a-z]zmm[0-9]|\{k[0-7]\}|[[:space:]]k[a-z]+[bwdq][[:space:]]|vrndscale'
        if funcs "$OUT/forge-nov512-$opt.asm" | grep -Eq "$bad"; then
            echo "FORGE_NO_V512=1 left zmm, opmask or vrndscale code in $OUT/forge-nov512-$opt.asm:" >&2
            funcs "$OUT/forge-nov512-$opt.asm" | grep -E "$bad" | head -20 >&2
            exit 1
        fi
    fi

    nov512_out=$("$OUT/forge-nov512-$opt" --emulated)
    case "$nov512_out" in
        *"match the model"*) ;;
        *) echo "FORGE_NO_V512=1 O$opt printed '$nov512_out'" >&2; exit 1 ;;
    esac
    if [ "$RUN" = "1" ]; then
        llvm_out=$("$OUT/llvm-$opt")
        forge_out=$("$OUT/forge-$opt")
        case "$llvm_out" in
            *"match the model"*) ;;
            *) echo "O$opt did not run on an AVX-512 host: '$llvm_out'" >&2; exit 1 ;;
        esac
        if [ "$llvm_out" != "$forge_out" ] || [ "$llvm_out" != "$nov512_out" ]; then
            echo "O$opt differs: LLVM '$llvm_out', Forge '$forge_out', Forge without V512 '$nov512_out'" >&2
            exit 1
        fi
        echo "x86 AVX-512 rndscale $TARGET O$opt: $forge_out (LLVM, Forge and Forge without V512 agree)"
    else
        echo "x86 AVX-512 rndscale $TARGET O$opt: Forge without V512: $nov512_out (no AVX-512 here: LLVM and Forge built, not run)"
    fi
done

# The native forms at O2.
if [ -n "$OBJDUMP" ] && [ -f "$OUT/forge-2.asm" ]; then
    for pat in 'vrndscaleps[[:space:]]+zmm' 'vrndscalepd[[:space:]]+zmm' 'vrndscaleps[[:space:]]+ymm' \
        'vrndscalepd[[:space:]]+ymm' 'vrndscaleps[[:space:]]+xmm' 'vrndscalepd[[:space:]]+xmm' \
        'vrndscalep[sd][[:space:]]+zmm[0-9]+[[:space:]]*\{k1\}'; do
        if ! funcs "$OUT/forge-2.asm" | grep -Eq "$pat"; then
            echo "expected '$pat' in $OUT/forge-2.asm" >&2
            exit 1
        fi
    done
    echo "x86 AVX-512 rndscale disassembly check: OK"
fi
