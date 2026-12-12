# Forge architecture

Forge is a compiler backend for Rust only. It plugs into `rustc` as a codegen
backend (`-Zcodegen-backend`), replacing LLVM. It is not a general LLVM clone:
the IR, passes and code generator only cover what Rust MIR needs, which keeps
every layer small and fast.

```
 rustc (parse, typeck, borrowck, MIR opts, monomorphization)
   │  MIR per mono item, CGU partitioning
   ▼
 rustc_codegen_forge        MIR → Forge IR         (rustc main thread, per CGU)
   │  forge_ir::Module (Send)
   ▼
 forge::compile_module      per CGU, on rustc_codegen_ssa worker threads
   ├─ forge-opt             inlining + scalar/memory/loop passes (OptLevel)
   ├─ forge-codegen         target-independent machine layer: TargetIsa trait,
   │                        i128 legalization, register allocator, parallel moves
   ├─ forge-aarch64         isel, AAPCS64/Darwin ABI, frame layout, encoder
   ├─ forge-x86_64          isel, System V and Win64 ABIs, frames, encoder
   ├─ forge-wasm            wasm32 isel, ABI, encoding
   └─ forge-object          object writers (Mach-O, ELF, COFF; Wasm through forge-wasm)
   ▼
 .o files → rustc's normal linker invocation
```

## Crates

| crate | role |
|---|---|
| `forge-ir` | SSA IR with block parameters. Flat `Vec` storage and `u32` handles; `InstData` is 32 bytes. Builder with on-the-fly SSA construction (Braun et al.), text format + parser, verifier, CFG/dominator/loop analyses. |
| `forge-opt` | Optimizer. `optimize_module(&mut Module, OptLevel)`. |
| `forge-interp` | Reference interpreter for differential testing of passes. |
| `forge-codegen` | ISA-independent backend layer: `TargetIsa`, target triple lookup, legalization, register allocation. |
| `forge-aarch64` | AArch64 backend (Apple / AAPCS64 / Windows ABIs). |
| `forge-x86_64` | x86-64 backend for Darwin, Linux and Windows GNU. |
| `forge-wasm` | wasm32 backend: relocatable WebAssembly objects for `wasm32-unknown-unknown`, `wasm32-wasip1`, `wasm32-wasip1-threads` and `wasm32-wasip2`. |
| `forge-object` | Object file emission behind a format-agnostic interface: native Mach-O, ELF and COFF writers, and Wasm through `forge-wasm`. |
| `forge` | Facade: verify → optimize → parallel codegen → object bytes. |
| `forge-tool` | `forge` CLI: the Cargo front-end and shared store ([docs/cli.md](docs/cli.md)), plus compile/disasm/bench of IR text files (like `llc`). |
| `rustc_codegen_forge` | The rustc plugin. |

## Design choices that make it fast

* **Rust-only IR.** No generic metadata, no debug intrinsics, no vector
  types we don't use; unwinding is one terminator (`invoke`) after an
  ordinary call. Every instruction is a fixed-size enum;
  operands that vary in count live in one shared pool.
* **Rely on rustc's MIR optimizer.** rustc already inlines, does GVN and SROA
  at the MIR level. Forge's passes target what MIR can't do: lower-level
  CSE/GVN on address arithmetic, cross-function inlining after
  monomorphization, mem2reg after inlining, LICM, bounds-check elimination.
* **SSA from the start.** The frontend keeps non-address-taken scalar and
  scalar-pair locals in SSA variables, so most code never touches memory.
* **Crate-wide optimization.** Optimized builds take rustc's local-ThinLTO
  hooks: CGUs come back unoptimized, `run_thin_lto` links them
  (`forge_ir::merge_modules`: imports resolve to definitions, copies of the
  same `#[inline]` instance are deduplicated, other private symbols are
  renamed) and one module is optimized and compiled. Inlining then crosses
  CGU boundaries, and duplicated `#[inline]` bodies are optimized once (syn
  build: Forge backend time 0.52 s → 0.22 s). Incremental builds keep CGUs
  separate.
* **Parallelism.** Each CGU is lowered on rustc's thread and compiled on a
  worker; functions inside a module are independent (`ModuleDecls` is shared
  read-only) so the backend can also fan out per function.
* **Cheap vectorizers.** `loop_vectorize` finds loops by pattern (header +
  one body block) instead of building analyses, and `slp` only looks at
  store/loop-carried seeds; together they cost <1% of optimizer time.
* **Direct encoding.** Instruction selection emits machine instructions that are
  encoded straight to bytes; no assembler, no textual round-trips.

## Modularity for more targets

Adding a target = a new `forge-<isa>` crate implementing `TargetIsa` (isel,
ABI, encoding) and, if the object format is new, a writer in `forge-object`
(Mach-O, ELF and COFF) or in `forge-wasm` for wasm32. The IR, optimizer,
register allocator and the rustc frontend are target-independent; the frontend
only asks rustc's `FnAbi` how values are passed and maps it onto IR signatures.

## Current limitations

* Unwinding (`panic=unwind`) works on AArch64 Darwin/Linux, x86-64
  Darwin/Linux and x86_64-pc-windows-gnu.
  The MinGW runtime reads the handler RVA and LSDA from COFF `.xdata`.
* SIMD: `v128` on every target, plus `v256` (`ymm`, in a function with AVX)
  and `v512` (`zmm`, in a function with AVX512F) on x86-64. Each vector
  instruction names its lane shape (`f64x2`, `i8x16`, ...), so scalar passes
  never see vector operands by accident. 8-byte SIMD types run in the low
  half of a `v128`. Otherwise, lane-wise operations on 32-byte and larger
  SIMD types run as one `v128` operation per 16-byte chunk, and the rest is
  emulated lane by lane.
* x86-64 run-time feature detection reports AVX512F, VL, BW, DQ and IFMA
  by default (#1148): together, and only where the OS saves the `zmm` and
  opmask state (`cpuid` OSXSAVE, then `XCR0 & 0xE6 == 0xE6`). It also
  reports F16C with AVX, and CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB,
  GFNI, VAES and AVX-VNNI (#1158), whose every intrinsic Forge lowers. The
  other AVX-512 extensions stay masked. `FORGE_X86_EXPOSE=avx,avx2,fma,ext`
  masks the AVX-512 group again for one build, and
  `FORGE_X86_EXPOSE=avx,avx2,fma,avx512` the extensions
  ([x86-64 CPU features](docs/x86-64-cpu-features.md)).
* Scalar f128 arithmetic and casts are available on Windows x64 GNU.
  Debug information is target-dependent (see README). LTO is Forge's own whole-program mode (`forge`'s default for the executables of a release profile, `FORGE_LTO=1` elsewhere; the libraries hand over their bodies after inlining and the early pipeline): see `crates/rustc_codegen_forge/src/lto.rs`. Under `forge`, a library whose object no link will load stops after writing that module (a stub object; the crates that link it without the whole-program step compile the module: "libraries without native code" in the same file).
