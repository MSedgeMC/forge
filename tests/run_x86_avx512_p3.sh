#!/bin/sh
# AVX-512 instruction families (PR 3): shuffles, opmasks and masked memory
# (with guard pages), narrowing, compress/expand, ternary logic and shifts,
# each checked against a scalar model by tests/rust/x86_avx512_*.rs.
#
# Every opt level builds each program three ways:
#   * LLVM;
#   * Forge with its defaults, so the program detects the host's AVX-512
#     like LLVM's does;
#   * Forge with FORGE_NO_V512=1, which has no zmm, opmask or EVEX code
#     and runs anywhere (`--emulated`).
# With AVX-512 F, BW, DQ and VL on the host (`REQUIRE_AVX512=1` makes their
# absence an error), all three run and must print the same hash. Elsewhere
# the FORGE_NO_V512=1 build runs and the others are only built.
#
# Also checked: a default Forge build shows the host's AVX-512 to std_detect
# while FORGE_X86_EXPOSE=avx,avx2,fma,ext hides it; the Forge builds decode
# cleanly; the FORGE_NO_V512=1 builds have no zmm, opmask or `{k}`
# instruction; and the Forge builds at O2 use the native EVEX forms.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
case "$(uname -s)" in
    Darwin) DEFAULT_TARGET=x86_64-apple-darwin; DYLIB=dylib ;;
    *) DEFAULT_TARGET=x86_64-unknown-linux-gnu; DYLIB=so ;;
esac
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$DYLIB}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-p3}
TARGET=${TARGET:-$DEFAULT_TARGET}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
REQUIRE_AVX512=${REQUIRE_AVX512:-0}
ROLLBACK=avx,avx2,fma,ext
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

# The instructions of the test's own functions (`p3_*`) and of the
# `core_arch` intrinsics compiled into the program, up to each function's
# literal pool: the lowest address past it that one of its instructions
# reads RIP-relative (pool bytes can decode as reads far behind).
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
            name = $0; sub(/.*</, "", name); sub(/>:$/, "", name); sub(/^_/, "", name)
            on = (name ~ /^p3_/) || (name ~ /core_arch/)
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

build() { # build NAME SRC OPT [VAR=VALUE...]
    name=$1 src=$2 opt=$3
    shift 3
    case "$name" in
        llvm-*) env "$@" "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$src" -o "$OUT/$name" ;;
        *) env "$@" "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
            "-Zcodegen-backend=$PLUGIN" "$src" -o "$OUT/$name" ;;
    esac
}

RUN=0
if host_has avx512f avx512bw avx512dq avx512vl; then
    RUN=1
elif [ "$REQUIRE_AVX512" = "1" ]; then
    echo "this host lacks AVX-512 F, BW, DQ or VL and REQUIRE_AVX512=1" >&2
    exit 1
fi

for prog in shuffle mask narrow compress ternlog; do
    SRC="$ROOT/tests/rust/x86_avx512_$prog.rs"
    for opt in ${OPTS:-0 1 2 3}; do
        build "llvm-$prog-$opt" "$SRC" "$opt"
        build "forge-$prog-$opt" "$SRC" "$opt"
        build "forge-nov512-$prog-$opt" "$SRC" "$opt" FORGE_NO_V512=1

        if [ -n "$OBJDUMP" ]; then
            disasm "$OUT/forge-$prog-$opt" "$OUT/forge-$prog-$opt.asm"
            disasm "$OUT/forge-nov512-$prog-$opt" "$OUT/forge-nov512-$prog-$opt.asm"
            for asm in "$OUT/forge-$prog-$opt.asm" "$OUT/forge-nov512-$prog-$opt.asm"; do
                if funcs "$asm" | grep -Eq '<unknown>|\(bad\)'; then
                    echo "undecodable instruction in $asm" >&2
                    exit 1
                fi
            done
            if funcs "$OUT/forge-nov512-$prog-$opt.asm" | grep -Eq '[^_a-z]zmm[0-9]|\{k[0-7]\}|[[:space:]]k[a-z]+[bwdq][[:space:]]'; then
                echo "FORGE_NO_V512=1 left zmm or opmask code in $OUT/forge-nov512-$prog-$opt.asm:" >&2
                funcs "$OUT/forge-nov512-$prog-$opt.asm" | grep -E '[^_a-z]zmm[0-9]|\{k[0-7]\}|[[:space:]]k[a-z]+[bwdq][[:space:]]' | head -20 >&2
                exit 1
            fi
        fi

        nov512_out=$("$OUT/forge-nov512-$prog-$opt" --emulated)
        case "$nov512_out" in
            *hash*) ;;
            *) echo "FORGE_NO_V512=1 $prog O$opt printed '$nov512_out'" >&2; exit 1 ;;
        esac
        if [ "$RUN" = "1" ]; then
            llvm_out=$("$OUT/llvm-$prog-$opt")
            forge_out=$("$OUT/forge-$prog-$opt")
            if [ "$llvm_out" != "$forge_out" ] || [ "$llvm_out" != "$nov512_out" ]; then
                echo "$prog O$opt differs: LLVM '$llvm_out', Forge '$forge_out', Forge without V512 '$nov512_out'" >&2
                exit 1
            fi
            case "$llvm_out" in
                *hash*) ;;
                *) echo "$prog O$opt did not run on an AVX-512 host: '$llvm_out'" >&2; exit 1 ;;
            esac
            echo "x86 AVX-512 P3 $TARGET O$opt: $forge_out (LLVM, Forge and Forge without V512 agree)"
        else
            echo "x86 AVX-512 P3 $TARGET O$opt: Forge without V512 $nov512_out (no AVX-512 on this host: LLVM and Forge built, not run)"
        fi
    done
done

# A default build shows the host's AVX-512 in CPUID and std_detect;
# FORGE_X86_EXPOSE=avx,avx2,fma,ext masks it again.
build forge-hidden-mask-2 "$ROOT/tests/rust/x86_avx512_mask.rs" 2 FORGE_X86_EXPOSE=$ROLLBACK
hidden=$("$OUT/forge-hidden-mask-2" --detect)
exposed=$("$OUT/forge-mask-2" --detect)
want=false
[ "$RUN" = "1" ] && want=true
if [ "$hidden" != "avx512 detected: false" ] || [ "$exposed" != "avx512 detected: $want" ]; then
    echo "AVX-512 detection: default Forge '$exposed', FORGE_X86_EXPOSE=$ROLLBACK '$hidden' (want $want, false)" >&2
    exit 1
fi
echo "x86 AVX-512 P3 detection: $want by default, hidden with FORGE_X86_EXPOSE=$ROLLBACK"

# The native EVEX forms at O2.
if [ -n "$OBJDUMP" ] && [ -f "$OUT/forge-shuffle-2.asm" ]; then
    check() { # check PROG MNEMONIC...
        prog=$1
        shift
        for mnem in "$@"; do
            if ! funcs "$OUT/forge-$prog-2.asm" | grep -Eq "[[:space:]]${mnem}[[:space:]]"; then
                echo "expected '$mnem' in $OUT/forge-$prog-2.asm" >&2
                exit 1
            fi
        done
    }
    check shuffle vpermi2d vpermi2q vpermd vpermw vshufi64x2 vpshufb
    check mask vpblendmb vpblendmw vpblendmd vpblendmq vmovdqu8 vmovdqu16 vmovdqu32 vcmpunordps kmovq
    check narrow vpmovqb vpmovsdb vpmovsqw vpmovusqd vpmovusdw vpackssdw vpmaddubsw vpsadbw vpmulhrsw
    check compress vpcompressd vpcompressq vcompressps vcompresspd vpexpandd vpexpandq vexpandps
    check ternlog vpternlogd vpternlogq vpsllvw vpsravq vpsravw vpsrlvd vpsllvd
    if ! funcs "$OUT/forge-mask-2.asm" | grep -Eq 'vmovdqu8[[:space:]].*\{k1\}'; then
        echo "expected masked 'vmovdqu8 ... {k1}' in $OUT/forge-mask-2.asm" >&2
        exit 1
    fi
    echo "x86 AVX-512 P3 disassembly check: OK"
fi
