# Official rustc and standard library test suites

Forge is tested directly against the upstream Rust standard library suites (`core`, `alloc`, `std`) and the `rust-lang/rust` compiler UI suite (`tests/ui`, driven by upstream `compiletest`) at the exact pinned nightly commit from [`rust-toolchain.toml`](../rust-toolchain.toml).

## Baseline measurements

Measured on **2026-12-11** against the `v0.2.0` release candidate (`main` at `79eb21bc`, #1150) with `librustc_codegen_forge.so` (release build), in one offline run of `tests/run_rustc_suite.sh --suite all --ui-mode both`:

- **Toolchain:** `nightly-2026-11-13` (`rustc 1.102.0-nightly`, commit `8eb778d04094d3af4b26580cab327e0413eb1e02`, `2026-11-12`)
- **Host / target:** `x86_64-unknown-linux-gnu` (AMD Ryzen 7 PRO 8700GE, Zen 4, 16 threads, Ubuntu 24.04 container, `CC=clang`)
- **GitHub Actions:** the [`rustc-tests.yml`](../.github/workflows/rustc-tests.yml) run at the same commit ([run 48737597661](https://github.com/0xtlt/forge/actions/runs/48737597661), `x86_64-unknown-linux-gnu`) reports the same Forge counts for every suite and mode, with the same failure categories.

Every count, and every failing test, is the same as on 2026-12-10 (`1b063eb`, #1123): exposing AVX-512 to run-time feature detection by default (#1148) changed no result.

### Standard library suites (`core`, `alloc`, `std`)

All standard library tests below run in `--release` mode (`panic = "unwind"`) against a Forge-compiled sysroot (`library/sysroot` built with `-Zcodegen-backend=librustc_codegen_forge.so`, `crate-type = ["rlib"]`), so both the library under test and the test binaries are compiled by Forge.

| Suite | Harnesses | Passed | Failed | Ignored | Pass rate |
|---|---:|---:|---:|---:|---:|
| `libcore` (`coretests` + `corebenches` in test mode) | 2 | 3,484 | 0 | 2 | **100.00%** |
| `liballoc` (`alloctests` lib + tests + `allocbenches`) | 5 | 2,585 | 0 | 0 | **100.00%** |
| `libstd` (`std` unit + integration + `stdbenches`) | 30* | 986 | 0 | 2 | **100.00%** |
| **Total stdlib** | **37*** | **7,055** | **0** | **4** | **100.00%** |

\* `libstd` also builds and passes the `harness = false` integration binary `tests/pipe_subprocess.rs` (bringing total passing items to 987 for `libstd` and 7,056 overall). The 4 ignored tests are ignored upstream (`shortest_f32_exhaustive_equivalence_test`, `shortest_f64_hard_random_equivalence_test`, `fs::tests::recursive_rmdir_toctou`, `oneshot::recv_timeout_before_send`).

Notes from the stdlib runs:

- **Linux `global_asm!` assembler:** `compiler_builtins` emits Intel-syntax `global_asm!` (`___rust_probestack`) containing `//` line comments. Default GNU `as` (invoked through `gcc`) rejects `//` comments; setting `CC=clang` uses Clang's integrated assembler and builds the full sysroot cleanly.
- **`libstd` shared library (`dylib`):** Linking `libstd.so` (`-shared`) on Linux x86-64 currently fails with `R_X86_64_PC32` relocations against non-hidden symbols in `libcore.rlib`. Patching `std/Cargo.toml` to `crate-type = ["rlib"]` (matching `-Zbuild-std`) builds and passes all `libstd` tests cleanly.
- **Unoptimized debug mode:** In `--release` mode all 3,484 `coretests` and 2,585 `alloctests` pass. In unoptimized debug mode, 3 `alloctests` fail due to cross-CGU constant `&str`/`RawWakerVTable` pointer identity (`str::const_str_ptr`, `task::test_waker_will_wake_clone`, `task::test_local_waker_will_wake_clone`), and 6 `usize::MAX` zero-sized slice tests in `coretests` time out without optimization (as noted by upstream's own comment in `library/coretests/tests/slice.rs`).

### Compiler UI suite (`rust-lang/rust` `tests/ui`, 22,954 tests)

Run with unmodified upstream `compiletest` built from commit `8eb778d04`, 16 parallel jobs, 30s per-test execution timeout, `librust_test_helpers.a`, and a clean sysroot view (symlinking `lib/rustlib/src` and excluding `rustc-dev`-only `.rmeta` duplicates).

| Configuration | Passed | Failed | Ignored | Executed | Overall pass rate | Codegen + exec (`run-*`, `build-pass`) | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLVM baseline (`rustc 1.102.0-nightly`) | 22,098 | 38 | 818 | 22,136 | 99.83% | 4,805 / 4,809 (99.92%) | 83.6 s |
| Forge (unmodified `compiletest`, `-C prefer-dynamic`) | 21,994 | 142 | 818 | 22,136 | **99.36%** | 4,742 / 4,809 (98.61%) | 75.3 s |
| Forge (`-C prefer-dynamic=no`, static `std`) | 21,587 | 549 | 818 | 22,136 | **97.52%** | 4,371 / 4,809 (90.89%) | 85.3 s |
| Forge (LLVM-passing tests passing in default **or** static mode) | 21,994 | 104 | — | 22,098 | **99.53%** | 4,742 / 4,805 (98.69%) | — |

The LLVM baseline row, the combined default-or-static row, and the cross-mode overlap analysis below come from a separate baseline comparison run alongside `tests/run_rustc_suite.sh --suite all --ui-mode both`.

The 38 tests that fail on the LLVM baseline also fail with Forge in both modes, and static mode passes no test that default mode fails. The combined row is therefore the default row without those 38 tests.

The previous baseline (`56f29b7`, 2026-12-09) had default mode at 95.74% (82.82% codegen + exec), static mode at 97.01% (89.35%) and the combined row at 98.82% (96.30%). Most of the default-mode gain comes from one fix: the `undefined symbol: __rustc::__rdl_alloc` link failure under `-C prefer-dynamic`, which failed 688 tests in that baseline, does not occur in this run.

Per-mode breakdown of the 22,136 executed `tests/ui` tests (22,954 total minus 818 ignored):

| UI test directive | LLVM baseline | Forge (`default`) | Forge (`static`) |
|---|---:|---:|---:|
| `run-pass` | 3,956 / 3,960 (99.90%) | 3,913 / 3,960 (98.81%) | 3,588 / 3,960 (90.61%) |
| `run-fail` | 187 / 187 (100.00%) | 185 / 187 (98.93%) | 184 / 187 (98.40%) |
| `run-crash` | 92 / 92 (100.00%) | 92 / 92 (100.00%) | 92 / 92 (100.00%) |
| `build-pass` | 570 / 570 (100.00%) | 552 / 570 (96.84%) | 507 / 570 (88.95%) |
| `build-fail` | 236 / 245 (96.33%) | 227 / 245 (92.65%) | 218 / 245 (88.98%) |
| `check-pass` | 4,722 / 4,732 (99.79%) | 4,701 / 4,732 (99.34%) | 4,698 / 4,732 (99.28%) |
| `check-fail` (explicit directive) | 296 / 296 (100.00%) | 290 / 296 (97.97%) | 290 / 296 (97.97%) |
| Default UI error tests (implicit `check-fail`) | 12,039 / 12,054 (99.88%) | 12,034 / 12,054 (99.83%) | 12,010 / 12,054 (99.63%) |

#### Root-cause breakdown of `tests/ui` failures

1. **Static-mode auxiliary dylib conflict (`409` tests in `static` mode):** With `-C prefer-dynamic=no`, `compiletest` still compiles `aux-build` crates as `dylib`s against `libstd.so`, causing rustc to reject mixing dynamic and static `std` (`cannot satisfy dependencies so std only shows up once`). `tests/run_rustc_suite.sh` puts 409 static-mode failures in this bucket. It is a harness conflict, not a code generation failure: 407 tests fail in static mode only, and every other static-mode failure also fails in default mode. Default mode is the better measure of the two since the allocator-shim fix.
2. **`104` LLVM-passing tests fail in both modes** (the same 104 tests in default and in static mode):
   - **61** — LLVM-specific sanitizer / CFI / kCFI / Control Flow Guard target-modifier tests (`sanitizer/`, `allow-partial-mitigations/`, `target_modifiers/`).
   - **12** — `tests/ui/codegen/equal-pointers-unequal/*` (0 / 12 pass), expected: these `known-bug` tests (rust-lang/rust#107975) record what LLVM does with the addresses of two locals whose scopes ended. 9 of them pass only when the compiler contradicts itself (`a == b` folded to `false`, then both locals given one address); Forge gives every comparison the same answer. The 3 `inline2.rs` tests assert that both locals share one address, and Forge gives each local its own stack slot.
   - **6** — Tests of LLVM's own diagnostics for intrinsics, targets and passes (`codegen/unknown-llvm-intrinsic.rs`, `codegen/incorrect-llvm-intrinsic-signature.rs`, `codegen/incorrect-arch-intrinsic.rs`, `codegen/custom-target-invalid-llvm-target.rs`, `compile-flags/invalid/invalid-llvm-passes.rs`, `target-feature/missing-plusminus-llvm.rs`).
   - **6** — LTO tests: `-C lto` requested on a `staticlib` or a `cdylib` (`codegen/virtual-function-elimination/basic.rs`, `lto/lto-global-allocator.rs`) or on an incremental build (`lto/debuginfo-lto-alloc.rs`), which Forge refuses, plus `lto/issue-100772.rs`, `lto/issue-105637.rs` and `lto/lto-duplicate-symbols.rs`.
   - **5** — Explicit LLVM-only CLI/remark tests (`-Cllvm-args`, `-Zremark`): `codegen/llvm-args-invalid-flag.rs` and the 4 revisions of `codegen/remark-flag-functionality.rs`. The other 6 of the 11 `--emit=llvm-ir` / `-Cllvm-args` / remark tests pass.
   - **4** — Unsupported calling conventions (`abi/rust-preserve-none-cc.rs`, `abi/rust-tail-cc.rs#x64`, `explicit-tail-calls/tailcc-no-signature-restriction.rs#x86_64`, `extern/extern-vectorcall.rs#x64`).
   - **3** — The remaining `asm/` failures (71 / 74 pass): `asm/global-asm-isnt-really-a-mir-body.rs#cfi` (a CFI revision), `asm/normalize-offsets-for-crlf.rs` and `asm/x86_64/type-check-3.rs` (diagnostic differences).
   - **2** — Runtime exit-code mismatches (exit code 101 where the test expects success): `backtrace/dylib-dep.rs`, `runtime/backtrace-debuginfo.rs`.
   - **5** — Other individual failures: `codegen/cfguard-run.rs`, `intrinsics/not-overridden.rs`, `layout/size-of-val-raw-too-big-64.rs#full-debuginfo`, `rmeta/no_optimized_mir.rs`, `traits/next-solver/normalize/old-solver-hr-alias-norm-not-idempotent-129372.rs#old`.
3. **`38` tests fail on the LLVM baseline too** in this container (9 in `thir-print/`, 8 in `symbol-names/`, and others), and with Forge in both modes. They are counted in the Forge rows above.

The script's own classifier reports no compiler ICE, no `SIGSEGV`, `SIGILL` or `SIGABRT`, and no timeout in either mode.

Areas that were failure buckets in the previous baseline:

- **C-variadic functions** (`c-variadic/`, `abi/variadic-ffi.rs`): 23 / 23 pass in both modes.
- **Explicit tail calls** (`explicit-tail-calls/`): 45 / 46 pass. `recursion-etc.rs`, which overflowed its stack in the previous baseline, passes. The remaining failure is the `tailcc` calling-convention test listed above.
- **SIMD** (`simd/`): 77 / 77 pass in default mode (74 / 77 in static mode).
- **Externally implementable items** (`eii/`): 80 / 81 pass in default mode. The remaining test (`eii/cfg_on_eii.rs`) fails on the LLVM baseline too.

### Native `aarch64-apple-darwin` (Apple M4 Pro)

Measured on **2026-12-11** at the same commit with `librustc_codegen_forge.dylib` (release build) on an Apple M4 Pro (macOS 27.2.1): the same `rust-lang/rust` commit and upstream `compiletest`, 14 jobs, 30 s timeout, `librust_test_helpers.a` and clean sysroot view. The LLVM baseline uses the same `compiletest`, sysroot view and helpers, without `--override-codegen-backend`.

| Suite | Passed | Failed | Ignored | Pass rate |
|---|---:|---:|---:|---:|
| `libcore` (`coretests` + `corebenches`) | 3,484 | 0 | 2 | **100.00%** |
| `liballoc` (`alloctests` + `allocbenches`, 5 harnesses) | 2,584 | 0 | 0 | **100.00%** |
| `libstd` (30 harnesses + `pipe_subprocess`) | 960 | 0 | 7 | **100.00%** |
| **Total stdlib** | **7,028** | **0** | **9** | **100.00%** |

`tests/ui` (22,954 tests, 984 ignored on this target, 21,970 executed):

| Configuration | Passed | Failed | Pass rate | Codegen + exec (`run-*`, `build-pass`) | Wall time |
|---|---:|---:|---:|---:|---:|
| LLVM baseline | 21,931 | 39 | 99.82% | 4,720 / 4,725 (99.89%) | 183.1 s |
| Forge (`-C prefer-dynamic`) | 21,866 | 104 | **99.53%** | 4,685 / 4,725 (99.15%) | 174.3 s |
| Forge (`-C prefer-dynamic=no`, static `std`) | 21,463 | 507 | **97.69%** | 4,318 / 4,725 (91.39%) | 180.3 s |
| Forge (LLVM-passing tests passing in default **or** static mode) | 21,865 | 66 | **99.70%** | 4,684 / 4,720 (99.24%) | — |

Of the 66 LLVM-passing tests that fail in both modes, 9 are specific to this target: 6 SVE scalable-vector tests (`scalable-vectors/*`) and 3 Objective-C class and selector statics (`darwin-objc/*`, a link error). The others fall in the categories of the Linux run: 21 sanitizer / CFI / Control Flow Guard tests, the 12 `equal-pointers-unequal` tests, 6 tests of LLVM's own diagnostics, 5 `-Cllvm-args` / `-Zremark` tests, 4 LTO tests, 2 calling conventions, 2 backtrace tests that exit with 101, 1 `asm/` type check and 4 others.

On macOS, `tests/run_rustc_suite.sh` builds its `tests/ui` runner from C. SIP strips `DYLD_LIBRARY_PATH` from protected programs, `/bin/sh` and `/usr/bin/timeout` among them, so the shell runner used on Linux made every `-C prefer-dynamic` run test fail to load `libstd`: 81.29% passing with LLVM, 81.09% with Forge. The numbers above come from a run with an equivalent runner outside SIP (a Python script with the same 30 s timeout), made before the script had its own.

## Reproducing locally

Build the release backend plugin and run [`tests/run_rustc_suite.sh`](../tests/run_rustc_suite.sh):

```sh
cargo build --release --locked -p rustc_codegen_forge --target-dir target-plugin

# Run core, alloc, std, and tests/ui (default compiletest mode)
tests/run_rustc_suite.sh --suite all

# The baseline above: every suite, tests/ui in both modes
tests/run_rustc_suite.sh --suite all --ui-mode both

# Run only standard library suites (fast, ~30-60s, no rust-lang/rust clone needed)
tests/run_rustc_suite.sh --suite core
tests/run_rustc_suite.sh --suite alloc
tests/run_rustc_suite.sh --suite std

# Run tests/ui in both default and static modes, or filter a subdirectory
tests/run_rustc_suite.sh --suite ui --ui-mode both
tests/run_rustc_suite.sh --suite ui --ui-mode static --ui-filter numbers-arithmetic/
```

The script cleans up its temporary working directory automatically on exit (pass `--keep-workdir` to inspect logs). For an offline run, fetch the standard library's dependencies first: `cargo fetch --locked --manifest-path "$(rustc --print sysroot)/lib/rustlib/src/rust/library/Cargo.toml"`.

## CI schedule

[`.github/workflows/rustc-tests.yml`](../.github/workflows/rustc-tests.yml) runs `tests/run_rustc_suite.sh` weekly (Sundays at 04:00 UTC) and on manual `workflow_dispatch` triggers. It is intentionally excluded from pull-request CI to keep PR feedback fast. Standard library suites (`core`, `alloc`, `std`) fail the job on any regression, while `tests/ui` publishes its pass-rate breakdown to the workflow summary and uploads `rustc-tests-summary.md` as an artifact.
