#!/bin/sh
# WebAssembly exception handling end to end: Rust code built with
# `-Cpanic=unwind` for wasm32 by LLVM and by Forge, linked by rust-lld and
# run in Node. Landing pads are `try_table`s, a panic is the `throw` of the
# `__cpp_exception` tag, and every Forge build must do what its LLVM build
# does.
#
#   tests/run_wasm_eh.sh              # -O0 to -O3 and -Os
#   OPTS=3 tests/run_wasm_eh.sh       # one level
#   STD=0 tests/run_wasm_eh.sh        # without the standard library builds
#
# 1. wasm32-unknown-unknown, `no_std`: tests/rust/wasm_eh.rs, whose exports
#    tests/wasm/eh_calls.mjs calls in both builds (catches, nested catches,
#    cleanups, rethrows, a panic that must abort, one that leaves the
#    module), checking that each leaves `__stack_pointer` where it was. Then
#    the same with tail calls (`become` under and after a catch), with
#    Forge's whole-program step (`FORGE_LTO=1`), and with `atomics` and a
#    shared memory. The Forge object must hold what the LLVM one holds: the
#    import and the symbol of the tag, relocations of its uses, the
#    `exception-handling` target feature, and only the instructions of
#    WebAssembly 3.0 (no `try` / `catch` / `rethrow` / `delegate`).
#    The crate defines the tag in `global_asm!`, as std's `unwind` does:
#    Forge needs no assembler for it (a `clang` and a `cc` that fail are
#    never run).
# 2. What Forge answers for `cfg(target_feature = "exception-handling")`,
#    as LLVM does; an object built without the feature holds none of it,
#    and unwinding without the feature is refused.
# 3. wasm32-wasip1, std: tests/rust/wasm_eh_std.rs with a standard library
#    that unwinds too (`cargo -Zbuild-std=std,panic_unwind`, compiled by
#    the backend under test: std's own `throw` and landing pads are
#    Forge's), at every level and with `FORGE_LTO=1`. Each build must print
#    what LLVM's prints.
#
# Needs `node` with `try_table` and `exnref` (Node 22 and later; older ones
# with `--experimental-wasm-exnref`, which the script adds by itself), the
# nightly's wasm32-unknown-unknown and wasm32-wasip1 std, and its
# `rust-src` for 3.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-eh}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
CARGO_BIN=${CARGO_BIN:-$([ -x "$HOME/.cargo/bin/cargo" ] && echo "$HOME/.cargo/bin/cargo" || command -v cargo)}
PRINT="$RUSTC_BIN +${TOOLCHAIN:-nightly} --target wasm32-unknown-unknown"
BASE="$PRINT --edition=2021 -Cstrip=debuginfo -Awarnings --crate-type=cdylib"
# `__stack_pointer` is exported for the harness, which checks that every
# call leaves it where it was, and the tag to tell its exceptions.
RUSTC="$BASE -Cpanic=unwind -Clink-arg=--export=__stack_pointer -Clink-arg=--export=__cpp_exception"
OPTS=${OPTS:-0 1 2 3 s}
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN (cargo build --release -p rustc_codegen_forge --target-dir target-plugin)"; exit 2; }
unset RUSTFLAGS FORGE_LTO CARGO_ENCODED_RUSTFLAGS RUSTC_WRAPPER CARGO_BUILD_TARGET

# Node runs `try_table` and `exnref` since V8 12.4, behind a flag in the
# engines that did not enable it yet: a module of one function,
# `block (try_table (catch_all 0))`, tells.
PROBE='process.exit(WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,13,1,11,0,2,64,31,64,1,2,0,11,11,11]))?0:1)'
NODE="node --no-warnings"
if ! $NODE -e "$PROBE" 2>/dev/null; then
    NODE="$NODE --experimental-wasm-exnref"
    $NODE -e "$PROBE" 2>/dev/null || { echo "node $(node --version) does not run WebAssembly try_table / exnref (Node 22 or later)"; exit 2; }
fi
rm -rf "$OUT"
mkdir -p "$OUT"
info() { $NODE "$ROOT/tests/wasm/eh_info.mjs" "$1"; }
fail() { echo "$1" >&2; exit 1; }

# 1. `no_std`: build "$1" at -O"$2" with the flags that follow by both
# backends, and call every export of the two modules.
calls() {
    name=$1 opt=$2
    shift 2
    for backend in llvm forge; do
        flag=""
        [ "$backend" = llvm ] || flag="-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC -Copt-level="$opt" $flag "$@" "$ROOT/tests/rust/wasm_eh.rs" -o "$OUT/$name-$backend-$opt.wasm"
    done
    $NODE "$ROOT/tests/wasm/eh_calls.mjs" "$OUT/$name-llvm-$opt.wasm" "$OUT/$name-forge-$opt.wasm"
}
# The linked Forge module "$1" unwinds with WebAssembly 3.0 instructions only.
modern() {
    info "$1" > "$1.info"
    grep -q '^op try_table ' "$1.info" || fail "$1: no try_table"
    grep -q '^op throw ' "$1.info" || fail "$1: no throw"
    grep -q '^feature +exception-handling$' "$1.info" || fail "$1: no exception-handling target feature"
    ! grep -q '^legacy ' "$1.info" || fail "$1: instructions of the legacy exception handling proposal"
}
SHARED="-Ctarget-feature=+atomics,+bulk-memory -Clink-arg=--shared-memory -Clink-arg=--import-memory -Clink-arg=--max-memory=2097152"
for opt in $OPTS; do
    echo "wasm32-unknown-unknown unwinding O$opt: $(calls eh "$opt")"
    modern "$OUT/eh-forge-$opt.wasm"
    echo "wasm32-unknown-unknown unwinding and tail calls O$opt: $(calls tail "$opt" --cfg tail_calls -Ctarget-feature=+tail-call)"
    modern "$OUT/tail-forge-$opt.wasm"

    # The whole-program step of one crate, against the LLVM build above.
    # shellcheck disable=SC2086
    FORGE_LTO=1 $RUSTC -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/wasm_eh.rs" -o "$OUT/lto-forge-$opt.wasm"
    echo "wasm32-unknown-unknown unwinding FORGE_LTO=1 O$opt: $($NODE "$ROOT/tests/wasm/eh_calls.mjs" "$OUT/eh-llvm-$opt.wasm" "$OUT/lto-forge-$opt.wasm")"
    modern "$OUT/lto-forge-$opt.wasm"

    # The objects: the tag is imported (`--cfg import_tag`), as by any crate
    # but the one that defines it.
    for backend in llvm forge; do
        flag=""
        [ "$backend" = llvm ] || flag="-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC -Copt-level="$opt" -Ccodegen-units=1 --emit=obj --cfg import_tag $flag "$ROOT/tests/rust/wasm_eh.rs" -o "$OUT/eh-$backend-$opt.o"
        info "$OUT/eh-$backend-$opt.o" > "$OUT/eh-$backend-$opt.all"
        # How many catches and uses of the tag there are is each optimizer's
        # business: the tag, its symbol and the feature are not.
        grep -e '^feature ' -e '^tag ' -e '^tag-symbol ' "$OUT/eh-$backend-$opt.all" > "$OUT/eh-$backend-$opt.info"
        grep -q '^tag-relocs [1-9]' "$OUT/eh-$backend-$opt.all" || fail "unwinding O$opt: no R_WASM_TAG_INDEX_LEB in the $backend object"
        ! grep -q '^legacy ' "$OUT/eh-$backend-$opt.all" || fail "unwinding O$opt: legacy exception handling in the $backend object"
    done
    if ! cmp -s "$OUT/eh-llvm-$opt.info" "$OUT/eh-forge-$opt.info"; then
        echo "wasm32-unknown-unknown unwinding O$opt: the LLVM (<) and the Forge (>) objects differ" >&2
        diff "$OUT/eh-llvm-$opt.info" "$OUT/eh-forge-$opt.info" >&2 || true
        exit 1
    fi
    for fact in '^feature +exception-handling$' '^tag import env.__cpp_exception (i32)$' '^tag-symbol undefined 0x10$'; do
        grep -q "$fact" "$OUT/eh-forge-$opt.info" || fail "unwinding O$opt: no $fact in the Forge object"
    done
    echo "wasm32-unknown-unknown unwinding O$opt: the LLVM and the Forge object import the same tag ($(grep -c . "$OUT/eh-forge-$opt.info") facts)"

    # The prebuilt `core` of wasm32-unknown-unknown has no `atomics`, which
    # the linker only accepts unchecked; at -O0 too much of it is linked.
    [ "$opt" != 0 ] || continue
    # shellcheck disable=SC2086
    echo "wasm32-unknown-unknown unwinding with atomics O$opt: $(calls shared "$opt" $SHARED -Clink-arg=--no-check-features)"
    modern "$OUT/shared-forge-$opt.wasm"
done

# The tag is defined in `global_asm!`. Forge writes the object of that
# assembly itself: no C compiler has to know wasm32 (Apple's clang may not),
# so one that fails changes nothing.
NOCC="$OUT/no-cc"
mkdir -p "$NOCC"
printf '#!/bin/sh\necho "$0 $*: the assembly of a tag needs no assembler" >&2\nexit 1\n' > "$NOCC/clang"
chmod +x "$NOCC/clang"
cp "$NOCC/clang" "$NOCC/cc"
# shellcheck disable=SC2086
env "PATH=$NOCC:$PATH" "CC_wasm32_unknown_unknown=$NOCC/cc" $RUSTC -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/wasm_eh.rs" -o "$OUT/no-cc-forge-$opt.wasm"
info "$OUT/no-cc-forge-$opt.wasm" | grep -q '^tag defined (i32)$' || fail "unwinding O$opt: the module does not define the tag"
echo "wasm32-unknown-unknown unwinding without an assembler O$opt: $($NODE "$ROOT/tests/wasm/eh_calls.mjs" "$OUT/eh-llvm-$opt.wasm" "$OUT/no-cc-forge-$opt.wasm")"

# 2. `cfg(target_feature = "exception-handling")` is LLVM's answer: on for
# the feature, for `bleeding-edge` and for code that unwinds, the last
# mention of the feature winning.
for flags in "" "-Cpanic=unwind" "-Ctarget-feature=+exception-handling" "-Ctarget-cpu=bleeding-edge" \
    "-Ctarget-feature=+exception-handling,-exception-handling" "-Ctarget-cpu=bleeding-edge -Ctarget-feature=-exception-handling" \
    "-Ctarget-feature=-exception-handling -Ctarget-feature=+exception-handling" "-Cpanic=unwind -Ctarget-feature=+exception-handling"; do
    cfg() {
        # shellcheck disable=SC2086
        $PRINT --print cfg $flags "$@" | grep -e 'exception-handling' -e '^panic=' || true
    }
    want=$(cfg)
    got=$(cfg "-Zcodegen-backend=$PLUGIN")
    [ "$want" = "$got" ] || fail "cfg with '$flags': LLVM says '$want', Forge '$got'"
done
echo "wasm32-unknown-unknown cfg(target_feature = \"exception-handling\"): as LLVM's"

# Without unwinding an object holds nothing of exception handling.
# shellcheck disable=SC2086
$BASE -Cpanic=abort -Copt-level=3 -Ccodegen-units=1 --emit=obj "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/wasm_exports.rs" -o "$OUT/plain-forge.o"
info "$OUT/plain-forge.o" > "$OUT/plain-forge.info"
if grep -q -e '^feature ' -e '^tag ' -e '^tag-symbol ' -e '^tag-relocs [1-9]' -e '^op ' -e '^clause ' -e '^legacy ' "$OUT/plain-forge.info"; then
    cat "$OUT/plain-forge.info" >&2
    fail "wasm32-unknown-unknown exports: exception handling in an object built with -Cpanic=abort"
fi
echo "wasm32-unknown-unknown exports: nothing of exception handling with -Cpanic=abort"

# Forge must refuse to unwind with the flags "$1": there is no other way to
# unwind on wasm32.
refuses() {
    # shellcheck disable=SC2086
    if $BASE -Cpanic=unwind -Copt-level=3 $1 "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/wasm_eh.rs" -o "$OUT/refused.wasm" 2> "$OUT/refused.err"; then
        fail "unwinding with '$1': compiled, expected an error"
    fi
    if ! grep -q 'wasm32 panic=unwind needs the `exception-handling` target feature' "$OUT/refused.err"; then
        cat "$OUT/refused.err" >&2
        fail "unwinding with '$1': not the expected error"
    fi
    echo "wasm32-unknown-unknown unwinding with '$1': refused"
}
refuses "-Ctarget-feature=-exception-handling"
refuses "-Ctarget-cpu=bleeding-edge -Ctarget-feature=+exception-handling,-exception-handling"

# 3. std: one standard library per backend, built once at the release
# profile's level; the program is rebuilt at each level.
if [ "${STD:-1}" != 0 ]; then
    STD_DIR="$OUT/std"
    mkdir -p "$STD_DIR"
    cat > "$STD_DIR/Cargo.toml" <<TOML
[package]
name = "eh-std"
version = "0.0.0"
edition = "2021"
[[bin]]
name = "eh-std"
path = "$ROOT/tests/rust/wasm_eh_std.rs"
[workspace]
[profile.release]
debug = false
TOML
    # Forge compiles the target's crates but `compiler_builtins`, whose
    # build script takes its `f16` and `f128` routines from the cfgs of
    # rustc's own backend (`forge build` leaves it to LLVM too), and
    # `proc_macro`, which nothing links.
    cat > "$STD_DIR/forge-rustc" <<'SH'
#!/bin/sh
rustc=$1
shift
case " $* " in
    *" --crate-name compiler_builtins "* | *" --crate-name proc_macro "*) exec "$rustc" "$@" ;;
    *" --target wasm32-wasip1 "*) exec "$rustc" "$@" "-Zcodegen-backend=$FORGE_PLUGIN" ;;
    *) exec "$rustc" "$@" ;;
esac
SH
    chmod +x "$STD_DIR/forge-rustc"
    # build <name> <opt> [VAR=value...]: the program at -O<opt> in the
    # target directory <name>, by Forge unless <name> is `llvm`.
    build() {
        dir=$1 level=$2
        shift 2
        [ "$dir" = llvm ] || set -- "$@" "RUSTC_WRAPPER=$STD_DIR/forge-rustc" "FORGE_PLUGIN=$PLUGIN" FORGE_TIME=1
        # A number, or the string `s` or `z`.
        case $level in [0-3]) value=$level ;; *) value="\"$level\"" ;; esac
        (cd "$STD_DIR" && env "$@" RUSTFLAGS="-Cpanic=unwind" "$CARGO_BIN" "+${TOOLCHAIN:-nightly}" build -q --release --target wasm32-wasip1 \
            -Zbuild-std=std,panic_unwind --config "profile.release.package.eh-std.opt-level=$value" --target-dir "$STD_DIR/$dir") \
            > "$STD_DIR/$dir-$level.log" 2>&1 || { cat "$STD_DIR/$dir-$level.log" >&2; fail "wasm32-wasip1 std unwinding O$level: the $dir build failed"; }
        cp "$STD_DIR/$dir/wasm32-wasip1/release/eh-std.wasm" "$STD_DIR/$dir-$level.wasm"
    }
    run() { $NODE "$ROOT/tests/wasm/run_wasi.mjs" "$1" > "$1.txt" 2> "$1.err" || { cat "$1.txt" "$1.err" >&2; fail "$1: failed"; }; }
    for opt in $OPTS; do
        build llvm "$opt"
        run "$STD_DIR/llvm-$opt.wasm"
        grep -q '^hooks [1-9]' "$STD_DIR/llvm-$opt.wasm.txt" || fail "wasm32-wasip1 std unwinding O$opt: the LLVM build caught nothing"
        for name in forge forge-lto; do
            if [ "$name" = forge ]; then build forge "$opt"; else build forge-lto "$opt" FORGE_LTO=1; fi
            run "$STD_DIR/$name-$opt.wasm"
            if ! cmp -s "$STD_DIR/llvm-$opt.wasm.txt" "$STD_DIR/$name-$opt.wasm.txt"; then
                echo "wasm32-wasip1 std unwinding O$opt: LLVM (<) and $name (>) differ" >&2
                diff "$STD_DIR/llvm-$opt.wasm.txt" "$STD_DIR/$name-$opt.wasm.txt" >&2 || true
                exit 1
            fi
            modern "$STD_DIR/$name-$opt.wasm"
        done
        # The program is its own whole program at -O0.
        [ "$opt" = 0 ] || grep -q "whole program of" "$STD_DIR/forge-lto-$opt.log" || fail "wasm32-wasip1 std unwinding O$opt: no whole-program step with FORGE_LTO=1"
        echo "wasm32-wasip1 std unwinding O$opt: Forge and FORGE_LTO=1 print what LLVM prints ($(wc -l < "$STD_DIR/llvm-$opt.wasm.txt" | tr -d ' ') lines)"
    done
fi
echo "wasm exception handling: all builds match"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
