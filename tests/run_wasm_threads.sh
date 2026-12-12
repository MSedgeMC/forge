#!/bin/sh
# WebAssembly threads end to end: Rust programs compiled by Forge with the
# `atomics` feature, linked by rust-lld for a shared memory and run in Node,
# one Worker per thread. Every program must print what its LLVM build
# prints, on every run.
#
#   tests/run_wasm_threads.sh                  # -O0 and -O3, 5 runs each
#   OPTS=3 tests/run_wasm_threads.sh           # one level
#   REPS=50 ITERS=1000000 tests/run_wasm_threads.sh   # the stress run
#
# 1. wasm32-wasip1-threads: tests/rust/wasm_threads.rs (std threads, locks,
#    channels, every atomic under contention, wait / notify, thread-locals
#    and their destructors) under tests/wasm/wasi_threads.mjs.
# 2. wasm32-unknown-unknown with `+atomics,+bulk-memory`:
#    tests/rust/wasm_atomics.rs, a `no_std` cdylib. Its Forge object must
#    hold what the LLVM one holds (the threads instructions, the
#    thread-local segments, symbols and relocations, the target features),
#    its module the same `__tls_size` and `__tls_align`, and its exports
#    must compute the same values from several Workers
#    (tests/wasm/diff_threads.mjs).
# 3. Without `atomics` an object holds none of this.
#
# wasmtime no longer runs wasi-threads, hence Node. Needs `node` and the
# nightly's wasm32-wasip1-threads and wasm32-unknown-unknown std
# (`rustup target add wasm32-wasip1-threads wasm32-unknown-unknown`);
# `SYSROOT=dir` takes them from another sysroot.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-threads}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
RUSTC="$RUSTC_BIN +${TOOLCHAIN:-nightly} --edition=2021 -Cpanic=abort -Cstrip=debuginfo -Awarnings"
[ -z "${SYSROOT:-}" ] || RUSTC="$RUSTC --sysroot $SYSROOT"
REPS=${REPS:-5}
ITERS=${ITERS:-20000}
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN (cargo build --release -p rustc_codegen_forge --target-dir target-plugin)"; exit 2; }
rm -rf "$OUT"
mkdir -p "$OUT"
info() { node --no-warnings "$ROOT/tests/wasm/threads_info.mjs" "$1"; }
# LLVM also declares these two, which say nothing of threads.
features() { grep -v -e '^feature +bulk-memory-opt$' -e '^feature +multivalue$' "$1"; }
SHARED="-Ctarget-feature=+atomics,+bulk-memory"
LINK="-Clink-arg=--shared-memory -Clink-arg=--import-memory -Clink-arg=--max-memory=2097152
-Clink-arg=--export=__wasm_init_tls -Clink-arg=--export=__tls_size -Clink-arg=--export=__tls_align
-Clink-arg=--export=__tls_base -Clink-arg=--export=__heap_base"
for opt in ${OPTS:-0 3}; do
    # 1. std threads.
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC --target wasm32-wasip1-threads -Copt-level="$opt" "$@" "$ROOT/tests/rust/wasm_threads.rs" -o "$OUT/threads-$backend-$opt.wasm"
    done
    info "$OUT/threads-forge-$opt.wasm" > "$OUT/threads-forge-$opt.info"
    grep -q '^memory shared imported ' "$OUT/threads-forge-$opt.info"
    node --no-warnings "$ROOT/tests/wasm/wasi_threads.mjs" "$OUT/threads-llvm-$opt.wasm" "$ITERS" > "$OUT/threads-llvm-$opt.txt"
    grep -q '^done$' "$OUT/threads-llvm-$opt.txt"
    i=0
    while [ "$i" -lt "$REPS" ]; do
        i=$((i + 1))
        node --no-warnings "$ROOT/tests/wasm/wasi_threads.mjs" "$OUT/threads-forge-$opt.wasm" "$ITERS" > "$OUT/threads-forge-$opt.txt"
        cmp "$OUT/threads-llvm-$opt.txt" "$OUT/threads-forge-$opt.txt"
    done
    echo "wasm32-wasip1-threads threads O$opt: LLVM and Forge match on $REPS runs ($(wc -l < "$OUT/threads-llvm-$opt.txt" | tr -d ' ') lines)"

    # 2. The objects of the `no_std` probe.
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC --target wasm32-unknown-unknown --crate-type=cdylib -Copt-level="$opt" $SHARED -Ccodegen-units=1 --emit=obj "$@" \
            "$ROOT/tests/rust/wasm_atomics.rs" -o "$OUT/atomics-$backend-$opt.o"
        # The memory an object imports and its anonymous constants are the
        # backend's own business.
        info "$OUT/atomics-$backend-$opt.o" | grep -v -e '^memory ' -e '^segment \.rodata' > "$OUT/atomics-$backend-$opt.all"
        features "$OUT/atomics-$backend-$opt.all" > "$OUT/atomics-$backend-$opt.info"
        # The optimizers do not unroll the same loops: past -O0 only which
        # instructions appear is compared, not how many times.
        [ "$opt" = 0 ] || sed -i.bak 's/^\(op [^ ]*\) .*/\1/' "$OUT/atomics-$backend-$opt.info"
    done
    if ! cmp -s "$OUT/atomics-llvm-$opt.info" "$OUT/atomics-forge-$opt.info"; then
        echo "wasm32-unknown-unknown atomics O$opt: the LLVM (<) and the Forge (>) objects differ" >&2
        diff "$OUT/atomics-llvm-$opt.info" "$OUT/atomics-forge-$opt.info" >&2 || true
        exit 1
    fi
    for fact in '^feature +atomics$' '^op memory.atomic.wait32' '^op i32.atomic.rmw8.cmpxchg_u' '^segment \.tdata\..* tls$' '^segment \.tbss\..* tls$' '^tls-symbols 2$'; do
        grep -q "$fact" "$OUT/atomics-forge-$opt.info" || { echo "wasm32-unknown-unknown atomics O$opt: no $fact in the Forge object" >&2; exit 1; }
    done
    if grep -q '^feature -shared-mem$' "$OUT/atomics-forge-$opt.info"; then
        echo "wasm32-unknown-unknown atomics O$opt: an object with atomics refuses a shared memory" >&2
        exit 1
    fi
    echo "wasm32-unknown-unknown atomics O$opt: the LLVM and the Forge object hold the same $(grep -c '^op ' "$OUT/atomics-forge-$opt.info") threads instructions, thread-local segments and features"

    # 3. Without `atomics`: no threads instruction, plain data, and an
    # object that refuses a shared memory.
    # shellcheck disable=SC2086
    $RUSTC --target wasm32-unknown-unknown --crate-type=cdylib -Copt-level="$opt" -Ccodegen-units=1 --emit=obj "-Zcodegen-backend=$PLUGIN" \
        "$ROOT/tests/rust/wasm_exports.rs" -o "$OUT/plain-forge-$opt.o"
    info "$OUT/plain-forge-$opt.o" > "$OUT/plain-forge-$opt.info"
    grep -q '^feature -shared-mem$' "$OUT/plain-forge-$opt.info"
    if grep -q -e '^feature +atomics$' -e '^op ' -e ' tls$' -e '^tls-symbols [1-9]' -e '^tls-relocs [1-9]' "$OUT/plain-forge-$opt.info"; then
        echo "wasm32-unknown-unknown exports O$opt: threads in an object built without atomics" >&2
        exit 1
    fi
    echo "wasm32-unknown-unknown exports O$opt: nothing of threads without atomics"

    # The prebuilt `core` of wasm32-unknown-unknown has no `atomics`: the
    # linker refuses it in a shared memory, and at -O0 some of it is linked.
    [ "$opt" != 0 ] || continue
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        # shellcheck disable=SC2086
        $RUSTC --target wasm32-unknown-unknown --crate-type=cdylib -Copt-level="$opt" $SHARED $LINK "$@" \
            "$ROOT/tests/rust/wasm_atomics.rs" -o "$OUT/atomics-$backend-$opt.wasm"
        info "$OUT/atomics-$backend-$opt.wasm" | grep -e '^memory ' -e '^export ' > "$OUT/atomics-$backend-$opt.linked"
    done
    cmp "$OUT/atomics-llvm-$opt.linked" "$OUT/atomics-forge-$opt.linked"
    grep -q '^export __tls_size 16$' "$OUT/atomics-forge-$opt.linked"
    grep -q '^export __tls_align 8$' "$OUT/atomics-forge-$opt.linked"
    grep -q '^memory shared imported ' "$OUT/atomics-forge-$opt.linked"
    echo "wasm32-unknown-unknown atomics O$opt: $(node --no-warnings "$ROOT/tests/wasm/diff_threads.mjs" "$OUT/atomics-llvm-$opt.wasm" "$OUT/atomics-forge-$opt.wasm")"
done
echo "wasm threads: all programs match"
[ -n "${KEEP:-}" ] || rm -rf "$OUT"
