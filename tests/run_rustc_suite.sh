#!/bin/sh
# Run the official Rust standard library (`core`, `alloc`, `std`) and compiler
# UI (`rust-lang/rust` `tests/ui` via upstream `compiletest`) test suites
# against a built `librustc_codegen_forge.{so,dylib}` plugin.
#
# Standard library tests (`core`, `alloc`, `std`) build a matched Forge
# sysroot (`library/sysroot` with `panic = "unwind"`) from the installed
# `rust-src` component and run the upstream test harnesses compiled by Forge.
# Compiler UI tests shallow-clone `rust-lang/rust` at the exact commit of the
# pinned nightly toolchain, build upstream `compiletest`, and run `tests/ui`
# with `--override-codegen-backend=<plugin>`.
#
# Usage:
#   tests/run_rustc_suite.sh [OPTIONS]
#
# Options:
#   --suite <core|alloc|std|ui|all>   Suite(s) to run (default: all)
#   --plugin <path>                   Path to librustc_codegen_forge.{so,dylib}
#   --ui-mode <default|static|both>   compiletest linking mode for tests/ui (default: default)
#   --ui-filter <pattern>             Optional substring filter for tests/ui
#   --rust-checkout <dir>             Reuse an existing rust-lang/rust checkout
#   --jobs <N>                        Parallel jobs for compiletest (default: CPU count)
#   --timeout <secs>                  Per-test execution timeout for tests/ui (default: 30)
#   --workdir <dir>                   Working directory (default: temp dir, removed on exit)
#   --keep-workdir                    Preserve the working directory on exit
#   --summary-md <path>               Write a Markdown pass-rate summary to <path>
#   --allow-ui-failures               Exit 0 when only tests/ui fails (core/alloc/std still gate)
#   -h, --help                        Show this help
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)

usage() {
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

SUITE="all"
PLUGIN_ARG="${PLUGIN:-}"
UI_MODE="default"
UI_FILTER=""
RUST_CHECKOUT="${RUST_SRC_CHECKOUT:-}"
JOBS=""
TEST_TIMEOUT=30
WORKDIR=""
KEEP_WORKDIR=0
SUMMARY_MD=""
ALLOW_UI_FAILURES=0

while [ $# -gt 0 ]; do
    case "$1" in
        --suite)
            SUITE="${2:?missing value for --suite}"
            shift 2
            ;;
        --plugin)
            PLUGIN_ARG="${2:?missing value for --plugin}"
            shift 2
            ;;
        --ui-mode)
            UI_MODE="${2:?missing value for --ui-mode}"
            shift 2
            ;;
        --ui-filter)
            UI_FILTER="${2:?missing value for --ui-filter}"
            shift 2
            ;;
        --rust-checkout)
            RUST_CHECKOUT="${2:?missing value for --rust-checkout}"
            shift 2
            ;;
        --jobs)
            JOBS="${2:?missing value for --jobs}"
            shift 2
            ;;
        --timeout)
            TEST_TIMEOUT="${2:?missing value for --timeout}"
            shift 2
            ;;
        --workdir)
            WORKDIR="${2:?missing value for --workdir}"
            shift 2
            ;;
        --keep-workdir)
            KEEP_WORKDIR=1
            shift
            ;;
        --summary-md)
            SUMMARY_MD="${2:?missing value for --summary-md}"
            shift 2
            ;;
        --allow-ui-failures)
            ALLOW_UI_FAILURES=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'error: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$SUITE" in
    core|alloc|std|ui|all) ;;
    *)
        printf 'error: --suite must be one of core, alloc, std, ui, all (got %s)\n' "$SUITE" >&2
        exit 2
        ;;
esac

case "$UI_MODE" in
    default|static|both) ;;
    *)
        printf 'error: --ui-mode must be one of default, static, both (got %s)\n' "$UI_MODE" >&2
        exit 2
        ;;
esac

case "$TEST_TIMEOUT" in
    ''|*[!0-9]*)
        printf 'error: --timeout must be a positive integer (got %s)\n' "$TEST_TIMEOUT" >&2
        exit 2
        ;;
    0)
        printf 'error: --timeout must be a positive integer (got %s)\n' "$TEST_TIMEOUT" >&2
        exit 2
        ;;
esac

if [ -z "$JOBS" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS=$(nproc)
    elif command -v sysctl >/dev/null 2>&1; then
        JOBS=$(sysctl -n hw.ncpu 2>/dev/null || printf '4')
    else
        JOBS=4
    fi
fi

case "$JOBS" in
    ''|*[!0-9]*|0)
        printf 'error: --jobs must be a positive integer (got %s)\n' "$JOBS" >&2
        exit 2
        ;;
esac

UNAME_S=$(uname -s)
if [ "$UNAME_S" = "Darwin" ]; then
    PLUGIN_EXT="dylib"
else
    PLUGIN_EXT="so"
fi

if [ -n "$PLUGIN_ARG" ]; then
    PLUGIN_PATH="$PLUGIN_ARG"
else
    PLUGIN_PATH="$ROOT/target-plugin/release/librustc_codegen_forge.$PLUGIN_EXT"
fi

if [ ! -f "$PLUGIN_PATH" ]; then
    printf 'error: Forge backend plugin not found at %s\n' "$PLUGIN_PATH" >&2
    printf 'Build it first with:\n' >&2
    printf '  cargo build --release --locked -p rustc_codegen_forge --target-dir target-plugin\n' >&2
    exit 1
fi
PLUGIN_PATH=$(cd "$(dirname "$PLUGIN_PATH")" && pwd)/$(basename "$PLUGIN_PATH")

if command -v cargo >/dev/null 2>&1; then
    CARGO_BIN=$(command -v cargo)
    RUSTC_BIN=$(command -v rustc)
else
    CARGO_BIN="$HOME/.cargo/bin/cargo"
    RUSTC_BIN="$HOME/.cargo/bin/rustc"
fi

if [ ! -x "$CARGO_BIN" ] || [ ! -x "$RUSTC_BIN" ]; then
    printf 'error: cargo/rustc not found on PATH or in %s/.cargo/bin\n' "$HOME" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    printf 'error: python3 is required to parse test summaries\n' >&2
    exit 1
fi

TOOLCHAIN="${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}"
if [ -z "$TOOLCHAIN" ]; then
    printf 'error: could not determine toolchain channel from rust-toolchain.toml\n' >&2
    exit 1
fi

RUSTC_VV=$("$RUSTC_BIN" "+$TOOLCHAIN" -vV)
TARGET=$(printf '%s\n' "$RUSTC_VV" | sed -n 's/^host: //p')
RUSTC_COMMIT=$(printf '%s\n' "$RUSTC_VV" | sed -n 's/^commit-hash: //p')
RUSTC_RELEASE=$(printf '%s\n' "$RUSTC_VV" | sed -n 's/^release: //p')
ORIG_SYSROOT=$("$RUSTC_BIN" "+$TOOLCHAIN" --print sysroot)
RUST_SRC_LIB="$ORIG_SYSROOT/lib/rustlib/src/rust/library"
US=$(printf '\037')

encode_rustflags() {
    _encoded=""
    for _flag in "$@"; do
        if [ -z "$_encoded" ]; then
            _encoded="$_flag"
        else
            _encoded="${_encoded}${US}${_flag}"
        fi
    done
    printf '%s' "$_encoded"
}

if [ ! -d "$RUST_SRC_LIB" ]; then
    printf 'error: rust-src component not installed at %s\n' "$RUST_SRC_LIB" >&2
    printf 'Install it with: rustup component add --toolchain %s rust-src\n' "$TOOLCHAIN" >&2
    exit 1
fi

# On Linux, compiler_builtins global_asm! uses Intel syntax with `//` comments
# which GNU as rejects when invoked via gcc; clang's integrated assembler
# handles them like LLVM.
if [ "$UNAME_S" = "Linux" ] && [ -z "${CC:-}" ] && command -v clang >/dev/null 2>&1; then
    export CC="clang"
    export CXX="${CXX:-clang++}"
    printf 'note: setting CC=clang for Linux global_asm! assembly\n'
fi

CREATED_WORKDIR=0
if [ -z "$WORKDIR" ]; then
    WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/forge-rustc-suite.XXXXXX")
    CREATED_WORKDIR=1
else
    mkdir -p "$WORKDIR"
fi
WORKDIR=$(cd "$WORKDIR" && pwd)
LOGS_DIR="$WORKDIR/logs"
mkdir -p "$LOGS_DIR"

# shellcheck disable=SC2329 # invoked via trap
cleanup() {
    if [ "$KEEP_WORKDIR" -eq 0 ] && [ "$CREATED_WORKDIR" -eq 1 ]; then
        rm -rf "$WORKDIR"
    elif [ "$KEEP_WORKDIR" -eq 0 ]; then
        rm -rf "$WORKDIR/libsrc" "$WORKDIR/forge-sysroot" "$WORKDIR/target-stdlib" \
            "$WORKDIR/target-coretests" "$WORKDIR/target-alloctests" \
            "$WORKDIR/clean-sysroot" "$WORKDIR/ui-helpers" \
            "$WORKDIR/ui-build-default" "$WORKDIR/ui-build-static"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Forge official rustc test suite runner\n'
printf '  toolchain : %s (%s, %s)\n' "$TOOLCHAIN" "$RUSTC_RELEASE" "$RUSTC_COMMIT"
printf '  target    : %s\n' "$TARGET"
printf '  plugin    : %s\n' "$PLUGIN_PATH"
printf '  suite     : %s\n' "$SUITE"
printf '  workdir   : %s\n' "$WORKDIR"

FORGE_SYSROOT="$WORKDIR/forge-sysroot"
LIBSRC_COPY="$WORKDIR/libsrc"
STDLIB_BUILT=0

ensure_forge_sysroot() {
    if [ "$STDLIB_BUILT" -eq 1 ]; then
        return 0
    fi
    printf '\n==> Building Forge-compiled sysroot (panic=unwind, rlib)...\n'
    rm -rf "$LIBSRC_COPY" "$FORGE_SYSROOT"
    cp -R "$RUST_SRC_LIB" "$LIBSRC_COPY"
    # Patch std crate-type to rlib (matching -Zbuild-std) so libstd does not
    # try to link a shared library during stdlib test setup.
    python3 - "$LIBSRC_COPY/std/Cargo.toml" <<'PY'
import sys
path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    text = f.read()
old = 'crate-type = ["dylib", "rlib"]'
new = 'crate-type = ["rlib"]'
if old not in text:
    sys.stderr.write(f"error: expected {old!r} in {path}\n")
    sys.exit(1)
text = text.replace(old, new, 1)
with open(path, "w", encoding="utf-8") as f:
    f.write(text)
PY

    COMMON_STD_FLAGS=$(encode_rustflags \
        "-Zcodegen-backend=$PLUGIN_PATH" \
        "--cap-lints=allow" \
        "-Zforce-unstable-if-unmarked" \
        "--cfg" "backtrace_in_libstd")
    CARGO_ENCODED_RUSTFLAGS="$COMMON_STD_FLAGS" \
        "$CARGO_BIN" "+$TOOLCHAIN" build --release --locked \
        --manifest-path "$LIBSRC_COPY/Cargo.toml" \
        -p sysroot --features panic-unwind,backtrace \
        --target "$TARGET" \
        --target-dir "$WORKDIR/target-stdlib"

    mkdir -p "$FORGE_SYSROOT/lib/rustlib/$TARGET/lib"
    find "$WORKDIR/target-stdlib/$TARGET/release" \( -name 'lib*.rlib' -o -name 'lib*.rmeta' \) \
        -exec cp {} "$FORGE_SYSROOT/lib/rustlib/$TARGET/lib/" \;
    RLIB_COUNT=$(find "$FORGE_SYSROOT/lib/rustlib/$TARGET/lib" -maxdepth 1 -name '*.rlib' | wc -l | tr -d ' ')
    printf '    built %s Forge-compiled sysroot rlibs\n' "$RLIB_COUNT"
    STDLIB_BUILT=1
}

STDLIB_FAILED=0
UI_FAILED=0

run_core() {
    ensure_forge_sysroot
    printf '\n==> Running official libcore tests (coretests + corebenches)...\n'
    LOG="$LOGS_DIR/core.log"
    FLAGS=$(encode_rustflags \
        "--sysroot=$FORGE_SYSROOT" \
        "-Zcodegen-backend=$PLUGIN_PATH" \
        "--cap-lints=allow")
    set +e
    CARGO_ENCODED_RUSTFLAGS="$FLAGS" \
        "$CARGO_BIN" "+$TOOLCHAIN" test --release --locked \
        --manifest-path "$LIBSRC_COPY/Cargo.toml" \
        -p coretests --tests \
        --target "$TARGET" \
        --target-dir "$WORKDIR/target-coretests" \
        --no-fail-fast >"$LOG" 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        STDLIB_FAILED=1
        printf '    coretests exited with status %s (see %s)\n' "$RC" "$LOG" >&2
    fi
}

run_alloc() {
    ensure_forge_sysroot
    printf '\n==> Running official liballoc tests (alloctests + allocbenches)...\n'
    LOG="$LOGS_DIR/alloc.log"
    FLAGS=$(encode_rustflags \
        "--sysroot=$FORGE_SYSROOT" \
        "-Zcodegen-backend=$PLUGIN_PATH" \
        "--cap-lints=allow")
    set +e
    CARGO_ENCODED_RUSTFLAGS="$FLAGS" \
        "$CARGO_BIN" "+$TOOLCHAIN" test --release --locked \
        --manifest-path "$LIBSRC_COPY/Cargo.toml" \
        -p alloctests --lib --tests \
        --target "$TARGET" \
        --target-dir "$WORKDIR/target-alloctests" \
        --no-fail-fast >"$LOG" 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        STDLIB_FAILED=1
        printf '    alloctests exited with status %s (see %s)\n' "$RC" "$LOG" >&2
    fi
}

run_std() {
    ensure_forge_sysroot
    printf '\n==> Running official libstd tests (std unit + integration + stdbenches)...\n'
    LOG="$LOGS_DIR/std.log"
    FLAGS=$(encode_rustflags \
        "--sysroot=$FORGE_SYSROOT" \
        "-Zcodegen-backend=$PLUGIN_PATH" \
        "--cap-lints=allow" \
        "-Zforce-unstable-if-unmarked" \
        "--cfg" "backtrace_in_libstd")
    set +e
    CARGO_ENCODED_RUSTFLAGS="$FLAGS" \
        "$CARGO_BIN" "+$TOOLCHAIN" test --release --locked \
        --manifest-path "$LIBSRC_COPY/Cargo.toml" \
        -p std --lib --tests \
        --features panic-unwind,backtrace \
        --target "$TARGET" \
        --target-dir "$WORKDIR/target-stdlib" \
        --no-fail-fast >"$LOG" 2>&1
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        STDLIB_FAILED=1
        printf '    std tests exited with status %s (see %s)\n' "$RC" "$LOG" >&2
    fi
}

RUST_DIR=""

prepare_ui() {
    if [ -n "$RUST_CHECKOUT" ]; then
        RUST_DIR=$(cd "$RUST_CHECKOUT" && pwd)
        printf '\n==> Reusing rust-lang/rust checkout at %s\n' "$RUST_DIR"
    else
        RUST_DIR="$WORKDIR/rust"
        printf '\n==> Shallow-cloning rust-lang/rust at %s...\n' "$RUSTC_COMMIT"
        mkdir -p "$RUST_DIR"
        (
            cd "$RUST_DIR"
            git init -q
            git remote add origin https://github.com/rust-lang/rust.git
            git fetch -q --depth 1 origin "$RUSTC_COMMIT"
            git checkout -q --detach FETCH_HEAD
        )
    fi

    printf '==> Compiling rust_test_helpers and upstream compiletest...\n'
    HELPERS_DIR="$WORKDIR/ui-helpers"
    mkdir -p "$HELPERS_DIR"
    "${CC:-cc}" -c -fPIC "$RUST_DIR/tests/auxiliary/rust_test_helpers.c" \
        -o "$HELPERS_DIR/rust_test_helpers.o"
    ar rcs "$HELPERS_DIR/librust_test_helpers.a" "$HELPERS_DIR/rust_test_helpers.o"

    "$CARGO_BIN" "+$TOOLCHAIN" build --release --locked \
        --manifest-path "$RUST_DIR/src/tools/compiletest/Cargo.toml" \
        --target-dir "$WORKDIR/compiletest-target"

    # Build a clean sysroot view that symlinks std libraries and rust-src while
    # excluding rustc-dev-only .rmeta files (which otherwise cause duplicate
    # crate candidate errors for `extern crate libc` UI tests).
    CLEAN_SYSROOT="$WORKDIR/clean-sysroot"
    rm -rf "$CLEAN_SYSROOT"
    mkdir -p "$CLEAN_SYSROOT/lib/rustlib/$TARGET/lib"
    ln -s "$ORIG_SYSROOT/bin" "$CLEAN_SYSROOT/bin"
    ln -s "$ORIG_SYSROOT/lib/rustlib/src" "$CLEAN_SYSROOT/lib/rustlib/src"
    if [ -d "$ORIG_SYSROOT/lib/rustlib/$TARGET/bin" ]; then
        ln -s "$ORIG_SYSROOT/lib/rustlib/$TARGET/bin" "$CLEAN_SYSROOT/lib/rustlib/$TARGET/bin"
    fi
    for f in "$ORIG_SYSROOT/lib/rustlib/$TARGET/lib"/*; do
        base=$(basename "$f")
        case "$base" in
            *.rmeta)
                stem="${base%.rmeta}"
                if [ -f "$ORIG_SYSROOT/lib/rustlib/$TARGET/lib/$stem.rlib" ] \
                    || [ -f "$ORIG_SYSROOT/lib/rustlib/$TARGET/lib/$stem.so" ] \
                    || [ -f "$ORIG_SYSROOT/lib/rustlib/$TARGET/lib/$stem.dylib" ]; then
                    ln -s "$f" "$CLEAN_SYSROOT/lib/rustlib/$TARGET/lib/$base"
                fi
                ;;
            *)
                ln -s "$f" "$CLEAN_SYSROOT/lib/rustlib/$TARGET/lib/$base"
                ;;
        esac
    done

    RUNNER_SCRIPT="$WORKDIR/run-with-timeout.sh"
    if [ "$UNAME_S" = "Darwin" ]; then
        # SIP strips DYLD_* from the environment of every protected program,
        # /bin/sh and /usr/bin/timeout among them: a shell runner loses the
        # DYLD_LIBRARY_PATH compiletest sets, and every `-C prefer-dynamic`
        # run test fails to load libstd. A compiled runner keeps it, and
        # exits like `timeout`: 124 after the timeout, else as the test did.
        RUNNER_SCRIPT="$WORKDIR/run-with-timeout"
        "${CC:-cc}" -O2 -DTIMEOUT="$TEST_TIMEOUT" -o "$RUNNER_SCRIPT" -x c - <<'C'
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

static pid_t child;
static volatile sig_atomic_t expired;

static void expire(int sig) {
    (void)sig;
    expired = 1;
    kill(-child, SIGKILL);
}

int main(int argc, char **argv) {
    int status;
    if (argc < 2 || (child = fork()) < 0)
        return 125;
    if (child == 0) {
        setpgid(0, 0);
        execvp(argv[1], argv + 1);
        _exit(127);
    }
    setpgid(child, child);
    signal(SIGALRM, expire);
    alarm(TIMEOUT);
    while (waitpid(child, &status, 0) < 0)
        if (errno != EINTR)
            return 125;
    if (expired)
        return 124;
    if (WIFSIGNALED(status)) {
        signal(WTERMSIG(status), SIG_DFL);
        raise(WTERMSIG(status));
    }
    return WEXITSTATUS(status);
}
C
        return
    fi
    if command -v timeout >/dev/null 2>&1; then
        TIMEOUT_CMD="timeout ${TEST_TIMEOUT}s"
    elif command -v gtimeout >/dev/null 2>&1; then
        TIMEOUT_CMD="gtimeout ${TEST_TIMEOUT}s"
    else
        TIMEOUT_CMD=""
    fi
    if [ -n "$TIMEOUT_CMD" ]; then
        printf '#!/bin/sh\nexec %s "$@"\n' "$TIMEOUT_CMD" >"$RUNNER_SCRIPT"
    else
        printf '#!/bin/sh\nexec "$@"\n' >"$RUNNER_SCRIPT"
    fi
    chmod +x "$RUNNER_SCRIPT"
}

run_ui_variant() {
    VARIANT="$1"
    BUILD_ROOT="$WORKDIR/ui-build-$VARIANT"
    rm -rf "$BUILD_ROOT"
    mkdir -p "$BUILD_ROOT/ui"

    JSONL="$LOGS_DIR/ui-$VARIANT.jsonl"
    STDERR_LOG="$LOGS_DIR/ui-$VARIANT.stderr"

    printf '\n==> Running official tests/ui (%s, jobs=%s, timeout=%ss)...\n' \
        "$VARIANT" "$JOBS" "$TEST_TIMEOUT"

    set -- \
        --compile-lib-path "$ORIG_SYSROOT/lib" \
        --run-lib-path "$WORKDIR/clean-sysroot/lib/rustlib/$TARGET/lib" \
        --rustc-path "$ORIG_SYSROOT/bin/rustc" \
        --python python3 \
        --src-root "$RUST_DIR" \
        --src-test-suite-root "$RUST_DIR/tests/ui" \
        --build-root "$BUILD_ROOT" \
        --build-test-suite-root "$BUILD_ROOT/ui" \
        --sysroot-base "$WORKDIR/clean-sysroot" \
        --stage 1 \
        --stage-id "stage1-$TARGET" \
        --mode ui \
        --suite ui \
        --cc "${CC:-cc}" \
        --cxx "${CXX:-c++}" \
        --cflags "" \
        --cxxflags "" \
        --llvm-components "" \
        --channel nightly \
        --nightly-branch main \
        --git-merge-commit-email bors@rust-lang.org \
        --minicore-path "$RUST_DIR/tests/auxiliary/minicore.rs" \
        --jobs "$JOBS" \
        --host "$TARGET" \
        --target "$TARGET" \
        --runner "$RUNNER_SCRIPT" \
        "--target-rustcflags=-Lnative=$WORKDIR/ui-helpers" \
        --override-codegen-backend "$PLUGIN_PATH"

    if [ "$VARIANT" = "static" ]; then
        set -- "$@" "--target-rustcflags=-Cprefer-dynamic=no"
    fi

    if [ -n "$UI_FILTER" ]; then
        set -- "$@" -- "$UI_FILTER"
    fi

    set +e
    "$WORKDIR/compiletest-target/release/compiletest" "$@" >"$JSONL" 2>"$STDERR_LOG"
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        UI_FAILED=1
    fi
    rm -rf "$BUILD_ROOT"
}

run_ui() {
    prepare_ui
    case "$UI_MODE" in
        default)
            run_ui_variant default
            ;;
        static)
            run_ui_variant static
            ;;
        both)
            run_ui_variant default
            run_ui_variant static
            ;;
    esac
}

case "$SUITE" in
    core) run_core ;;
    alloc) run_alloc ;;
    std) run_std ;;
    ui) run_ui ;;
    all)
        run_core
        run_alloc
        run_std
        run_ui
        ;;
esac

python3 - "$LOGS_DIR" "$RUST_DIR" "$TOOLCHAIN" "$RUSTC_COMMIT" "$TARGET" "$SUMMARY_MD" <<'PY'
import json
import os
import re
import sys
from collections import Counter, defaultdict

logs_dir, rust_dir, toolchain, commit, target, summary_md = sys.argv[1:7]

lines = []
lines.append("# Official rustc & stdlib test suite results")
lines.append("")
lines.append(f"- Toolchain: `{toolchain}` (`{commit[:9]}`)")
lines.append(f"- Target: `{target}`")
lines.append("")
lines.append("| Suite | Passed | Failed | Ignored | Executed | Pass rate |")
lines.append("|---|---:|---:|---:|---:|---:|")

def parse_cargo_log(path):
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    passed = failed = ignored = harnesses = 0
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;", txt):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
        harnesses += 1
    return passed, failed, ignored, harnesses

for label, fname in (("`libcore` (`coretests`)", "core.log"),
                     ("`liballoc` (`alloctests`)", "alloc.log"),
                     ("`libstd` (`std`)", "std.log")):
    p = os.path.join(logs_dir, fname)
    if not os.path.exists(p):
        continue
    ok, fail, ign, _ = parse_cargo_log(p)
    ex = ok + fail
    rate = f"{100.0 * ok / ex:.2f}%" if ex else "n/a"
    lines.append(f"| {label} | {ok} | {fail} | {ign} | {ex} | {rate} |")

def classify_mode(name):
    if not rust_dir:
        return "unknown"
    rel = name.split("] ", 1)[-1].split("#", 1)[0]
    full = os.path.join(rust_dir, rel)
    try:
        txt = open(full, "r", encoding="utf-8", errors="ignore").read()
    except OSError:
        return "unknown"
    for k in ("run-pass", "run-fail", "run-crash", "build-pass", "build-fail", "check-pass", "check-fail"):
        if re.search(rf"//@.*?\b{k}\b", txt):
            return k
    return "ui-default"

def classify_failure(name, stdout):
    if not stdout:
        return "empty stdout"
    # `known-bug` tests that pass only while the compiler contradicts itself
    # about the addresses of two locals (rust-lang/rust#107975).
    if "tests/ui/codegen/equal-pointers-unequal/" in name:
        return "Expected: upstream known-bug test asserts an LLVM miscompilation (#107975)"
    if "test did not exit with success!" in stdout or "test run failed!" in stdout or "test did not fail as expected" in stdout:
        if "signal: 11" in stdout or "SIGSEGV" in stdout:
            return "Runtime: SIGSEGV"
        if "signal: 4" in stdout or "SIGILL" in stdout:
            return "Runtime: SIGILL"
        if "signal: 6" in stdout or "SIGABRT" in stdout:
            return "Runtime: SIGABRT"
        if "code=Some(124)" in stdout or "exit status: 124" in stdout:
            return "Runtime: timeout"
        return "Runtime: panic / assertion / exit-code mismatch"
    if "undefined symbol: __rustc::__rdl_alloc" in stdout or "undefined symbol: __rustc::__rust_alloc" in stdout:
        return "Linker: missing __rdl_alloc under -C prefer-dynamic"
    if "cannot satisfy dependencies so `std` only shows up once" in stdout:
        return "Harness: -Cprefer-dynamic=no vs dylib aux crate"
    if any(w in name for w in ("allow-partial-mitigations", "target_modifiers/", "sanitizer", "cfi-", "kcfi")):
        return "LLVM-only: sanitizers / CFI / control-flow-guard"
    if "C-variadic functions are not supported" in stdout or "variadic call for non-C ABI" in stdout or "defining C-variadic functions is not supported" in stdout:
        return "Unsupported: C-variadic functions"
    if "4-byte SIMD vectors" in stdout or "SIMD intrinsic" in stdout:
        return "Unsupported: SIMD width/intrinsic"
    if "tests/ui/eii/" in name:
        return "Linker/codegen: EII symbol linkage"
    if "calling convention" in stdout and "is not supported" in stdout:
        return "Unsupported: calling convention"
    if "inline assembly is not supported" in stdout or "unsupported global_asm!" in stdout or "the system assembler failed" in stdout:
        return "Unsupported: inline/global asm"
    if "internal compiler error" in stdout or "the compiler unexpectedly panicked" in stdout:
        return "Compiler ICE / panic"
    if "Saved the actual stderr" in stdout or "actual stderr differed" in stdout or "ui test did not emit an error" in stdout:
        return "Diagnostic diff"
    return "Other failure"

ui_details = []
for variant in ("default", "static"):
    p = os.path.join(logs_dir, f"ui-{variant}.jsonl")
    if not os.path.exists(p):
        continue
    ok = fail = ign = 0
    cg_ok = cg_fail = cg_ign = 0
    buckets = Counter()
    for raw in open(p, "r", encoding="utf-8", errors="replace"):
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        ev = json.loads(raw)
        if ev.get("type") != "test":
            continue
        e = ev.get("event")
        if e not in ("ok", "failed", "ignored"):
            continue
        mode = classify_mode(ev["name"])
        is_cg = mode in ("run-pass", "run-fail", "run-crash", "build-pass")
        if e == "ok":
            ok += 1
            if is_cg:
                cg_ok += 1
        elif e == "ignored":
            ign += 1
            if is_cg:
                cg_ign += 1
        else:
            fail += 1
            if is_cg:
                cg_fail += 1
            buckets[classify_failure(ev["name"], ev.get("stdout", ""))] += 1
    ex = ok + fail
    rate = f"{100.0 * ok / ex:.2f}%" if ex else "n/a"
    lines.append(f"| `tests/ui` ({variant}) | {ok} | {fail} | {ign} | {ex} | {rate} |")
    cg_ex = cg_ok + cg_fail
    if cg_ex:
        cg_rate = f"{100.0 * cg_ok / cg_ex:.2f}%"
        lines.append(f"| `tests/ui` ({variant}, codegen+exec) | {cg_ok} | {cg_fail} | {cg_ign} | {cg_ex} | {cg_rate} |")
    if buckets:
        ui_details.append((variant, buckets))

if ui_details:
    lines.append("")
    for variant, buckets in ui_details:
        lines.append(f"## Top `tests/ui` ({variant}) failure categories")
        lines.append("")
        for reason, cnt in buckets.most_common(12):
            lines.append(f"- **{cnt}**: {reason}")
        lines.append("")

report = "\n".join(lines) + "\n"
print("\n" + report)
if summary_md:
    parent = os.path.dirname(summary_md)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(report)
PY

if [ "$STDLIB_FAILED" -ne 0 ]; then
    exit 1
fi
if [ "$UI_FAILED" -ne 0 ] && [ "$ALLOW_UI_FAILURES" -eq 0 ]; then
    exit 1
fi
exit 0
