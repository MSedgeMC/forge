# Cross-compilation

`forge` compiles these targets with the Forge backend. Pass `--target <triple>` to any build command, or use [`forge cross`](#forge-cross) and [`forge dist`](#forge-dist) with short names. `forge` also reads Cargo's `build.target` and `CARGO_BUILD_TARGET`.

## Supported targets

Each target needs its standard library in the plugin's toolchain:

```sh
rustup target add --toolchain nightly-2026-11-13 <triple>
```

| Target | Short name | What else you need |
|---|---|---|
| `aarch64-apple-darwin` | `macos-arm64` | Native on Apple Silicon |
| `x86_64-apple-darwin` | `macos-x64` | Xcode (runs under Rosetta 2 on Apple Silicon) |
| `aarch64-unknown-linux-musl` | `linux-arm64` | **Nothing**: static binary linked with the bundled `rust-lld` |
| `x86_64-unknown-linux-musl` | `linux-x64` | **Nothing**: static binary linked with the bundled `rust-lld` |
| `aarch64-unknown-linux-gnu` | `linux-arm64-gnu` | Native on Linux. From a Mac, a Linux linker (see below) |
| `x86_64-unknown-linux-gnu` | `linux-x64-gnu` | Native on Linux. From a Mac, a Linux linker (see below) |
| `wasm32-unknown-unknown` | `wasm`, `wasm32` | `panic = "abort"`, or [unwinding](#unwinding) with `exception-handling` (see [WebAssembly](#webassembly)) |
| `wasm32-wasip1` | `wasi`, `wasip1` | `panic = "abort"` |
| `wasm32-wasip1-threads` | — | `panic = "abort"`. Threads over a shared memory (see [WebAssembly](#webassembly)) |
| `wasm32-wasip2` | `wasip2` | `panic = "abort"`. The output is a component (see [WASI 0.2 components](#wasi-02-components)) |
| `aarch64-linux-android` | — | Android NDK, API level 29 or later |
| `aarch64-apple-ios` / `aarch64-apple-ios-sim` | — | Xcode's iOS SDK |
| `aarch64-apple-ios-macabi` | — | Xcode's macOS SDK (Mac Catalyst) |
| `aarch64-apple-tvos` / `aarch64-apple-tvos-sim` | — | Xcode's tvOS SDK |
| `aarch64-apple-watchos` / `aarch64-apple-watchos-sim` | — | Xcode's watchOS SDK. The device target needs watchOS 26 or later |
| `aarch64-apple-visionos` / `aarch64-apple-visionos-sim` | — | Xcode's visionOS SDK |

That is 20 targets. Two more are **experimental** and need `FORGE_EXPERIMENTAL_WINDOWS=1`:

| Target | Short name | What else you need |
|---|---|---|
| `x86_64-pc-windows-msvc` | `windows-x64`, `windows-msvc`, `windows` | Windows SDK import libraries when cross-linking |
| `x86_64-pc-windows-gnu` | `windows-gnu` | A MinGW-w64 toolchain |

The backend can also compile `aarch64-pc-windows-msvc` behind the same flag, through plain Cargo with `-Zcodegen-backend` (`forge` does not route it). Panic unwinding is not supported there yet. Details: [Engineering notes → Windows ARM64 MSVC](engineering-notes.md#windows-arm64-msvc).

Short names without an architecture use the host's: `macos`, `linux` / `linux-musl`, `linux-gnu`, and `host`. `all-desktop` expands to `macos-arm64`, `macos-x64`, `linux-x64`, `linux-arm64` and `windows-x64`.

During cross-compilation, build scripts and proc-macros (and their dependencies) are compiled for the host with LLVM, because they run inside the compiler.

## Static Linux binaries (musl)

```sh
rustup target add --toolchain nightly-2026-11-13 x86_64-unknown-linux-musl
forge build --release --target x86_64-unknown-linux-musl
```

When the target differs from the host and you have not set a linker, `forge` links with rustc's bundled `rust-lld` (`-Clinker=rust-lld -Clinker-flavor=ld.lld`) and the target's self-contained CRT, libc and libunwind from rustup. You don't need Docker or a cross GCC. An explicit `-Clinker` or `-Clink-self-contained=no` turns this off.

## Linux glibc from a Mac

`aarch64-unknown-linux-gnu` and `x86_64-unknown-linux-gnu` link against the system's glibc, so they need a Linux linker. The repository's scripts use a container:

```sh
. scripts/linux/env.sh                                # sets the container's linker
forge build --release --target aarch64-unknown-linux-gnu
```

On a Linux host, these are native targets and need nothing else. x86-64 code needs an x86-64-v2 CPU (SSE4.2, POPCNT).

## Windows

Set `FORGE_EXPERIMENTAL_WINDOWS=1` for both x64 targets.

- **`x86_64-pc-windows-msvc`**: when you cross-link from macOS or Linux without an explicit `-Clinker`, `forge` passes `-Clinker=rust-lld` (`lld-link` flavor). Linking still needs the Windows SDK's import libraries, as any cross-link to MSVC does. `panic=unwind` uses MSVC C++ EH (`__CxxFrameHandler3` funclets), like rustc+LLVM.
- **`x86_64-pc-windows-gnu`**: needs MinGW-w64. `panic=unwind` works (SEH with the MinGW personality). This target can also **host** Forge: `forge.exe` and `rustc_codegen_forge.dll` run on Windows x64.

Windows host setup, packaging and test scripts are in [Engineering notes → Windows x64 GNU](engineering-notes.md#windows-x64-gnu).

## WebAssembly

```toml
# Cargo.toml
[profile.release]
panic = "abort"
```

```sh
rustup target add --toolchain nightly-2026-11-13 wasm32-unknown-unknown wasm32-wasip1
forge build --release --target wasm32-wasip1
forge dist --targets wasm,wasi
```

Four WebAssembly targets are supported:

| Target | Output | Notes |
|---|---|---|
| `wasm32-unknown-unknown` | Core module | No system interface |
| `wasm32-wasip1` | Core module | WASI 0.1 |
| `wasm32-wasip1-threads` | Core module with a shared memory | WASI 0.1 with wasi-threads: threads and atomics (see [Threads](#threads)) |
| `wasm32-wasip2` | Component | WASI 0.2 and the Component Model (see [WASI 0.2 components](#wasi-02-components)) |

### WASI 0.2 components

`wasm32-wasip2` builds a WebAssembly **component** (WASI 0.2), not a core module:

```sh
rustup target add --toolchain nightly-2026-11-13 wasm32-wasip2
forge build --release --target wasm32-wasip2
wasmtime run target/wasm32-wasip2/release/app.wasm
```

- **Linker.** The toolchain's own `wasm-component-ld` links the objects with `wasm-ld` and wraps the module into the component. Nothing to install, and `forge` adds no linker flag.
- **Running.** A component needs a runtime with the component model, such as [`wasmtime`](https://wasmtime.dev). Node's WASI only runs `wasm32-wasip1` modules. `forge doctor` reports a missing standard library and a missing `wasmtime`.
- **Static links only.** The target is `relocation-model=pic` by default and still links statically, which is what Forge's objects are for. A unit whose link arguments ask for a position-independent link (`-shared`, `--pie` or `--experimental-pic` in `-C link-arg`) is compiled with LLVM. `--no-llvm-fallback` fails the build instead and names the argument.
- **Size.** `forge size` reads a component as the core modules in it. The post-link shrinking of `wasm32-wasip1` and `wasm32-unknown-unknown` modules is not applied to a component.
- `tests/run_wasip2.sh` builds the `wasm32-wasip1` test programs as components with LLVM and with Forge and compares their output under `wasmtime`.

The `forge-wasm` crate compiles Forge IR directly into relocatable WebAssembly objects (Linking Convention v2), which `wasm-ld` / `rust-lld -flavor wasm` link. Limitations:

- Units without `-Cpanic=abort` (including tests) are compiled with LLVM unless the `exception-handling` feature is on (see [Unwinding](#unwinding)), and `forge` prints a note when that happens.
- WebAssembly 2.0 is the minimum (see below). Four [WebAssembly 3.0 features](#webassembly-30-features) are supported on top of it.

### WebAssembly 2.0 only

Forge targets **WebAssembly 2.0**, the default feature set of rustc's `wasm32-unknown-unknown` and `wasm32-wasip1` targets: `bulk-memory`, `sign-ext`, `nontrapping-fptoint`, `multivalue`, `mutable-globals` and `reference-types`. Its code always uses them. `simd128` is opt-in with `-Ctarget-feature=+simd128`.

Legacy **WebAssembly 1.0 (MVP)** is not supported: Forge has no code generation without those features. A unit that asks for less than WebAssembly 2.0 is not compiled by Forge. It asks for it with any of:

- `-Ctarget-cpu=mvp`, unless `-Ctarget-feature` turns every feature above back on;
- `-Ctarget-cpu=lime1`, which has neither `bulk-memory` nor `reference-types`, unless `-Ctarget-feature=+bulk-memory,+reference-types` turns them on;
- a `-Ctarget-cpu` LLVM does not know for WebAssembly (`native`, a typo). LLVM ignores the name and enables no feature, so it counts as `mvp`;
- `-Ctarget-feature` turning off `bulk-memory`, `bulk-memory-opt`, `sign-ext`, `nontrapping-fptoint`, `multivalue`, `mutable-globals`, `reference-types` or `call-indirect-overlong`. The last mention of a feature wins, as with LLVM: `-bulk-memory,+bulk-memory` leaves it on.

What happens then depends on how Forge runs:

- **`forge`** compiles that unit with LLVM, which follows the flags. `--no-llvm-fallback` fails the build instead and names the feature.
- **`rustc_codegen_forge` loaded directly** (`-Zcodegen-backend=...`) stops with an error: ``wasm32 without `bulk-memory` (-Ctarget-cpu=mvp) requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)``.

The error names what asked: `-Ctarget-cpu=lime1`, `-Ctarget-feature=-sign-ext`, or `target cpu mvp` for a target whose own CPU is `mvp` (`wasm32v1-none`).

The default flags, `-Ctarget-cpu=generic`, `-Ctarget-cpu=bleeding-edge` and `-Ctarget-feature=+simd128` / `-simd128` all stay on Forge.

### WebAssembly 3.0 features

On top of the WebAssembly 2.0 baseline, Forge generates code for four features of WebAssembly 3.0. Each one is off until a flag, a target or a `#[target_feature]` attribute turns it on, as with LLVM:

| Feature | What Forge emits | Turned on by | Test script |
|---|---|---|---|
| `relaxed-simd` | The 20 relaxed SIMD instructions of `core::arch::wasm32` | `-Ctarget-feature=+relaxed-simd`, `-Ctarget-cpu=bleeding-edge`, or `#[target_feature(enable = "relaxed-simd")]` | `tests/run_wasm_relaxed_simd.sh` |
| `tail-call` | `return_call` and `return_call_indirect`, which `become` needs | `-Ctarget-feature=+tail-call`, `-Ctarget-cpu=bleeding-edge`, or `#[target_feature(enable = "tail-call")]` | `tests/run_wasm_tail.sh` |
| `atomics` | The threads instructions, a shared memory and thread-local segments (see [Threads](#threads)) | `wasm32-wasip1-threads`, `-Ctarget-feature=+atomics`, `-Ctarget-cpu=bleeding-edge`, or `#[target_feature(enable = "atomics")]` | `tests/run_wasm_threads.sh` |
| `exception-handling` | `try_table`, `throw` and `throw_ref` with `exnref`, for `-Cpanic=unwind` (see [Unwinding](#unwinding)) | `-Ctarget-feature=+exception-handling` or `-Ctarget-cpu=bleeding-edge` | `tests/run_wasm_eh.sh` |

Without `tail-call`, a `become` on wasm32 is an error: Forge does not compile it as a call that grows the stack. Each script compares Forge's build with LLVM's in Node.

### Threads

With the `atomics` target feature Forge emits the instructions of the WebAssembly threads proposal (`i32.atomic.rmw.add`, `memory.atomic.wait32`, ...), thread-local segments (`.tdata`, `.tbss`) addressed through `__tls_base`, and objects the linker accepts in a shared memory. The feature is on for `wasm32-wasip1-threads`, with `-Ctarget-feature=+atomics`, with `-Ctarget-cpu=bleeding-edge`, and in a crate that holds a `#[target_feature(enable = "atomics")]` function. Without it nothing changes: plain loads and stores, and an object that refuses a shared memory.

```sh
rustup target add --toolchain nightly-2026-11-13 wasm32-wasip1-threads
forge build --release --target wasm32-wasip1-threads
```

- `wasm32-wasip1-threads` needs a runtime with wasi-threads. `wasmtime` no longer has it; `tests/wasm/wasi_threads.mjs` runs such a module in Node, one Worker per thread.
- The prebuilt std of `wasm32-unknown-unknown` has no `atomics`, and the linker refuses to put it in a shared memory: there `--shared-memory` needs `no_std` or `-Zbuild-std`, as with LLVM.
- Atomics are at most 64 bits wide (`max-atomic-width`), as with LLVM.

### Unwinding

With the `exception-handling` target feature Forge compiles wasm32 code that unwinds (`-Cpanic=unwind`): landing pads are the `try_table` blocks of WebAssembly 3.0 (never the `try` / `catch` / `delegate` of the earlier proposal), a panic is the `throw` of the `__cpp_exception` tag with the address of the exception, cleanups end in `throw_ref`, and `catch_unwind` takes the exceptions of the tag only. An exception of the embedder's (a JavaScript `Error`, another tag) runs every cleanup it unwinds through, inlined under a `catch_unwind` or around one, and goes past, the same object as it came. Every landing pad restores `__stack_pointer` first, so the frames an exception unwound are released. The objects import the tag as LLVM's do (`env.__cpp_exception`, `R_WASM_TAG_INDEX_LEB`), and link with LLVM's.

```sh
RUSTFLAGS="-Cpanic=unwind -Ctarget-feature=+exception-handling" \
  forge build --release --target wasm32-wasip1 -Zbuild-std=std,panic_unwind
```

- The feature is on with `-Ctarget-feature=+exception-handling` or `-Ctarget-cpu=bleeding-edge`, the last `+exception-handling` / `-exception-handling` winning. `forge` gives a unit that unwinds without one of them to LLVM, as before (`--no-llvm-fallback` fails the build instead).
- The prebuilt std of the wasm32 targets aborts on a panic: a program only unwinds with a std built for it (`-Zbuild-std=std,panic_unwind`), as with LLVM. `FORGE_BUILD_STD=1` adds `panic_unwind` when the build unwinds.
- The crate that defines the tag does it in `global_asm!` (std's `unwind`: `.globl`, `.tagtype` and a label). Forge writes the object of such assembly itself: no C compiler that knows wasm32 is needed. Other wasm32 `global_asm!` still goes to the system assembler (`clang`).
- The module needs an engine with `try_table` and `exnref` (Node 22 or later runs them).
- `tests/run_wasm_eh.sh` compares Forge builds with LLVM builds in Node: a `no_std` crate (with tail calls, `atomics` and `FORGE_LTO=1` too) and a std program, at every optimization level.

## Apple platforms

```sh
rustup target add --toolchain nightly-2026-11-13 aarch64-apple-ios aarch64-apple-ios-sim
IPHONEOS_DEPLOYMENT_TARGET=17.2 forge build --release --target aarch64-apple-ios
```

| Device target | Simulator target | Deployment variable |
|---|---|---|
| `aarch64-apple-ios` | `aarch64-apple-ios-sim` | `IPHONEOS_DEPLOYMENT_TARGET` |
| `aarch64-apple-tvos` | `aarch64-apple-tvos-sim` | `TVOS_DEPLOYMENT_TARGET` |
| `aarch64-apple-visionos` | `aarch64-apple-visionos-sim` | `XROS_DEPLOYMENT_TARGET` |
| `aarch64-apple-watchos` | `aarch64-apple-watchos-sim` | `WATCHOS_DEPLOYMENT_TARGET` |

For Mac Catalyst, use `--target aarch64-apple-ios-macabi`. `IPHONEOS_DEPLOYMENT_TARGET` sets the minimum version (default 14.0). The `arm64_32` and `arm64e` ABIs are not supported. `tests/apple-arm64/check.sh` checks object headers, atomics and C linkage against each SDK.

## Android

```sh
rustup target add --toolchain nightly-2026-11-13 aarch64-linux-android
export ANDROID_NDK_BIN=<ndk>/toolchains/llvm/prebuilt/<host-tag>/bin
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_BIN/aarch64-linux-android29-clang"
forge build --release --target aarch64-linux-android
```

Use API level 29 or later, both for the linker and for the app's `minSdkVersion`, because Forge emits native ELF thread-local storage. Package a `cdylib` as an `arm64-v8a` library. `tests/android-arm64/check.sh` verifies the output against the NDK.

## `forge cross`

```sh
forge cross linux-musl                     # forge build --target <host-arch>-unknown-linux-musl
forge cross wasm32 check
forge cross windows-x64 build --release
```

Runs any Cargo command with `--target`, using the short names above. Without a target, it behaves like `forge dist`.

## `forge dist`

```sh
forge dist --targets all-desktop,wasi --checksums
```

```text
forge dist: demo 1.2.3 (profile release) -> /work/demo/dist
  target                      artifact                                          size  sha256        time  status
  aarch64-apple-darwin        demo-1.2.3-aarch64-apple-darwin.tar.gz        146.7 kB  17c001ef67b3  0.4s  ok
  x86_64-unknown-linux-musl   demo-1.2.3-x86_64-unknown-linux-musl.tar.gz   214.5 kB  8418c8e46794  0.4s  ok
  wasm32-wasip1               demo-1.2.3-wasm32-wasip1.wasm                  52.0 kB  3deba5d65209  0.3s  ok
  checksums: /work/demo/dist/SHA256SUMS
```

- **Artifacts:** `<name>-<version>-<triple>.tar.gz`, `.zip` for Windows, and a bare `<bin>-<version>-<triple>.wasm` for WebAssembly. Binaries are stripped copies, and the target directory keeps the originals.
- **`SHA256SUMS`** is always written and works with `sha256sum -c` and `shasum -a 256 -c`. It keeps lines from earlier runs whose files still exist, so you can build targets one machine at a time. `--checksums` also writes `<artifact>.sha256` files.
- **Reproducible:** `forge` writes the archives itself, with no `tar` or `zip` needed. Entries are in a fixed order with no owner and one timestamp (`SOURCE_DATE_EPOCH`, otherwise 2006-07-24). The same binaries always produce the same checksums.
- **Safe output:** artifacts are written under a temporary name and renamed into place. A symlink in the output directory is replaced, never written through. Concurrent runs that share an output directory take turns (`.SHA256SUMS.lock`).
- `--dry-run` prints the plan, including missing `rustup` targets, and builds nothing.

All options: [CLI reference → `forge dist`](cli.md#forge-dist).
