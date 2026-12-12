//! # forge-x86_64
//!
//! The x86-64 backend of Forge (System V on macOS/Linux, Win64 on Windows GNU/MSVC).
//!
//! The usual pipeline per function, shared with the AArch64 backend, is (i128
//! legalization) -> instruction selection ([`lower`]) -> register
//! allocation (`forge_codegen::regalloc`) -> frame layout and encoding
//! ([`emit`]). On MSVC, a function with unwind edges is first outlined into
//! a parent and funclets. Each piece is legalized and compiled separately,
//! then assembled into one function for C++ EH (`funclets`).
//!
//! * [`inst`]: machine instructions in three-address form; the emitter turns
//!   them into two-address x86 code (the allocator is asked to put the
//!   result in the first input's register; r11 and the per-function SSE scratch
//!   register are reserved for the cases where it could not). Fixed registers
//!   (rax/rdx for `div`/`mul`,
//!   `cl` for shifts, rax for `cmpxchg`) are physical operands surrounded by
//!   moves.
//! * [`abi`]: System V and Win64 argument classification.
//! * `funclets`: MSVC C++ EH assembly, including call-site states, catch
//!   handlers, and cleanup actions for `__CxxFrameHandler3`.
//! * [`lower`]: instruction selection (`lea` address arithmetic, immediate
//!   and memory operands, compare/test + `jcc`/`setcc`/`cmov` fusion, SSE
//!   scalar floats, SSE vectors with a lane-wise fallback).
//! * [`emit`]: frame layout (rbp frames, described by a compact unwind
//!   encoding that the ELF writer turns into `.eh_frame`), allocator edits,
//!   encoding ([`encode`]), RIP-relative literal pool, call sites of
//!   invoking calls for the LSDA (`panic=unwind` on Mach-O, ELF and Windows GNU COFF).
//!
//! Darwin and Linux differ in two places: on ELF the address of an exported
//! symbol is loaded from the GOT (it can be preempted in a shared object),
//! and a thread-local is reached with the ELF model [`TlsOptions`] picks
//! (local exec, initial exec, or the general-dynamic `lea rdi, sym@TLSGD` /
//! `call __tls_get_addr`) instead of a Mach-O TLV descriptor.
//!
//! Baseline: x86-64-v2 (SSSE3, SSE4.1/4.2, POPCNT) for the code the backend
//! itself selects. Tests: `tests/encoding.rs` (bytes against the system
//! assembler) and `crates/forge/tests` run with
//! `FORGE_TEST_TRIPLE=x86_64-apple-darwin` (Rosetta 2) or, for Linux,
//! `FORGE_LINUX_ARCH=amd64 scripts/linux/test-e2e.sh` (a container).

/// Shared registry of `__forge_x86_*` backend pseudo-op intrinsics and the
/// `__forge_x86_asm_` inline-assembly prefix.
///
/// Calls to functions with this prefix are single instructions the backend
/// emits in place of the call. CPUID/XGETBV take their arguments in the
/// call ABI registers, use eax/ecx for the instruction, and return in the
/// Forge result registers (System V-style: rax/rdx); SSE min/max use
/// ordinary vector operands:
///
/// Calls to imported functions matching [`X86_INTRINSICS`] are lowered in place
/// by [`lower`] to single x86-64 instructions instead of emitting a normal call.
/// Defining the canonical table in `forge_ir::x86_intrinsic` keeps `forge-opt`
/// (purity, `no_write`, inline cost) and `forge-x86_64` (instruction selection)
/// in lockstep.
pub use forge_ir::x86_intrinsic::{
    X86_ASM_PREFIX, X86_INTRINSICS, X86_INTRINSIC_PREFIX, X86ImmKind, X86IntrinsicKind,
    X86IntrinsicSpec, X86Req, is_pure_x86_intrinsic, lookup_x86_intrinsic,
};

/// The offset of the `SymbolAddr` of the function itself that a catch
/// funclet returns: the address of its landing, which the funclet
/// assembly ([`funclets`]) fills in.
pub(crate) const LANDING_MARK: i32 = i32::MIN;

pub mod abi;
pub mod asm;
pub mod emit;
pub mod encode;
pub mod evex;
mod funclets;
pub mod inst;
pub mod lower;
mod rebase;
pub mod regs;
mod upper;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, TlsOptions, Triple};
use forge_ir::{Function, ModuleDecls};

/// The x86-64 ISA.
pub struct X64Isa {
    triple: Triple,
    sysv_env: RegEnv,
    win64_env: RegEnv,
    sysv_avx_env: RegEnv,
    win64_avx_env: RegEnv,
    sysv_avx512_env: RegEnv,
    win64_avx512_env: RegEnv,
    /// The six environments above, in that order, with `xmm16..xmm31`
    /// ([`regs::with_upper`]).
    upper_envs: [RegEnv; 6],
    darwin: bool,
    tls: TlsOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

/// The target features of one function, as the backend reads them from its
/// declaration.
///
/// The list on a declaration is not trusted to be closed under implication:
/// each flag is also set by every listed feature that implies it in rustc
/// (`avx512f` implies `avx2`, `fma` and `f16c`; every other AVX-512 feature
/// implies `avx512f`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct X86Features {
    /// AVX, or a feature that implies it.
    pub avx: bool,
    /// AVX2, or a feature that implies it.
    pub avx2: bool,
    /// FMA3.
    pub fma: bool,
    /// F16C.
    pub f16c: bool,
    /// VPCLMULQDQ: the `VEX`/`EVEX`-encoded wide carry-less multiply.
    pub vpclmulqdq: bool,
    /// AVX-512 Foundation: `zmm` registers, `EVEX` encodings, opmasks.
    pub avx512f: bool,
    /// AVX-512 at 128 and 256 bits.
    pub avx512vl: bool,
    /// AVX-512 byte and word lanes.
    pub avx512bw: bool,
    /// AVX-512 doubleword and quadword extras.
    pub avx512dq: bool,
    /// AVX-512 52-bit integer fused multiply-add.
    pub avx512ifma: bool,
    /// AVX-512 byte permutes (`vpermb`, `vpermi2b`) and `vpmultishiftqb`.
    pub avx512vbmi: bool,
}

impl X86Features {
    /// The features a list of target feature names enables.
    pub fn from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut f = X86Features::default();
        for name in names {
            match name {
                "avx" => f.avx = true,
                "avx2" => f.avx2 = true,
                "fma" => f.fma = true,
                "f16c" => f.f16c = true,
                "vpclmulqdq" => f.vpclmulqdq = true,
                // VAES implies AVX2.
                "vaes" => f.avx2 = true,
                "avx512f" => f.avx512f = true,
                "avx512vl" => f.avx512vl = true,
                "avx512bw" => f.avx512bw = true,
                "avx512dq" => f.avx512dq = true,
                "avx512ifma" => f.avx512ifma = true,
                // AVX512VBMI implies AVX512BW.
                "avx512vbmi" => {
                    f.avx512vbmi = true;
                    f.avx512bw = true;
                }
                _ => {}
            }
        }
        f.avx512f |= f.avx512vl | f.avx512bw | f.avx512dq | f.avx512ifma | f.avx512vbmi;
        f.avx2 |= f.avx512f;
        f.fma |= f.avx512f;
        f.f16c |= f.avx512f;
        f.avx |= f.avx2 | f.fma | f.f16c | f.vpclmulqdq;
        f
    }

    /// The features `func`'s declaration enables (none if it is not declared).
    pub fn of(decls: &ModuleDecls, func: &Function) -> Self {
        decls
            .func_by_name(&func.name)
            .map(|id| Self::from_names(decls.func(id).target_features().iter().map(String::as_str)))
            .unwrap_or_default()
    }
}

/// The widest vector registers a function keeps values in.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct VecRegs {
    /// 256-bit values in `ymm` registers.
    pub ymm: bool,
    /// 512-bit values in `zmm` registers.
    pub zmm: bool,
}

impl VecRegs {
    /// What `func` needs, or why the features do not allow it: a `v256`
    /// needs AVX, a `v512` AVX512F. A function without either is never given
    /// a `zmm` register or an `EVEX` instruction.
    fn of(func: &Function, features: X86Features) -> Result<Self, CodegenError> {
        let (v256, v512) = func.vector_widths();
        if v256 && !features.avx {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) require the `avx` target feature on x86-64",
                func.name
            )));
        }
        if v512 && !features.avx512f {
            return Err(CodegenError::Unsupported(format!(
                "{}: 512-bit vectors (v512) require the `avx512f` target feature on x86-64",
                func.name
            )));
        }
        Ok(VecRegs { ymm: v256, zmm: v512 })
    }
}

impl X64Isa {
    pub fn new(triple: Triple) -> Self {
        let darwin = triple.is_darwin();
        let sysv_env = regs::reg_env();
        let win64_env = regs::win64_reg_env();
        let sysv_avx_env = regs::avx_reg_env();
        let win64_avx_env = regs::win64_avx_reg_env();
        let sysv_avx512_env = regs::avx512_reg_env();
        let win64_avx512_env = regs::win64_avx512_reg_env();
        let upper_envs = [&sysv_env, &win64_env, &sysv_avx_env, &win64_avx_env, &sysv_avx512_env, &win64_avx512_env]
            .map(regs::with_upper);
        X64Isa {
            triple,
            sysv_env,
            win64_env,
            sysv_avx_env,
            win64_avx_env,
            sysv_avx512_env,
            win64_avx512_env,
            upper_envs,
            darwin,
            tls: TlsOptions::default(),
        }
    }

    /// The register environment of a function: its convention, the
    /// width of its vector spill slots (16, 32 or 64 bytes), and whether
    /// it allocates `xmm16..xmm31` ([`upper::enabled`]).
    fn select_env(&self, win64: bool, regs: VecRegs, upper: bool) -> &RegEnv {
        let (i, env) = match (win64, regs.ymm, regs.zmm) {
            (false, false, false) => (0, &self.sysv_env),
            (true, false, false) => (1, &self.win64_env),
            (false, true, false) => (2, &self.sysv_avx_env),
            (true, true, false) => (3, &self.win64_avx_env),
            (false, _, true) => (4, &self.sysv_avx512_env),
            (true, _, true) => (5, &self.win64_avx512_env),
        };
        if upper { &self.upper_envs[i] } else { env }
    }

    /// What thread-local accesses may assume about the output (ELF only).
    pub fn with_tls(mut self, tls: TlsOptions) -> Self {
        self.tls = tls;
        self
    }

    fn elf(&self) -> bool {
        self.triple.format == forge_codegen::BinaryFormat::Elf
    }
}

impl TargetIsa for X64Isa {
    fn name(&self) -> &'static str {
        "x86_64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        // SIMD features are encoded in the input IR. The triple selects the ABI.
        Some(if self.elf() { self.tls.cache_bits() } else { 0 })
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        let features = X86Features::of(decls, func);
        let vregs = VecRegs::of(func, features)?;
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `forge::compile_module`).
        let split = forge_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            forge_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        // MSVC C++ EH: the parent and its funclets. They are outlined before
        // `i128` is legalized (its calls no longer match `decls`), and each
        // piece is legalized on its own: the pieces keep the slots of `func`.
        if self.triple.is_msvc() && func.has_invoke() {
            let o = forge_codegen::wineh::outline(func, decls)
                .map_err(|e| CodegenError::Unsupported(format!("{}: MSVC C++ EH: {e}", func.name)))?;
            if let Some(o) = o {
                return self.compile_funclets(decls, func, &o, ctx);
            }
        }
        let legal = forge_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.triple.is_msvc() {
            forge_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            forge_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = forge_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let rebased = rebase::rebase(func);
        let func = rebased.as_ref().unwrap_or(func);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.win64 = self.triple.format == forge_codegen::BinaryFormat::Coff;
            s.lower.msvc = self.triple.is_msvc();
            s.lower.set_features(features, vregs.ymm, vregs.zmm);
            s.lower.canary_slot = canary_slot;
            s.lower.tls = if self.elf() { Some(self.tls) } else { None };
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            let env = self.select_env(abi::uses_win64(&func.sig, s.lower.win64), vregs, upper::enabled(&features));
            emit::finish(&mut s.lower, &mut s.emit, env, func, decls, self.darwin)
        })();
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", func.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", func.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", func.name)),
        })
    }
}

impl X64Isa {
    /// Compiles the outlined form of `func` ([`funclets`]).
    fn compile_funclets(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        o: &forge_codegen::wineh::Outlined,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        let named = |m: String| CodegenError::Unsupported(format!("{}: MSVC C++ EH: {m}", func.name));
        let id = decls.func_by_name(&func.name).ok_or_else(|| named("the function is not declared".into()))?;
        let typeinfo = match o.tries.iter().any(|t| t.rust) {
            true => Some(decls.data_by_name(forge_codegen::wineh::CATCH_TYPEINFO).ok_or_else(|| {
                named(format!("catching a Rust panic needs the `{}` data object", forge_codegen::wineh::CATCH_TYPEINFO))
            })?),
            false => None,
        };
        let parent = &o.funclets[0].func;
        let legal = forge_codegen::legalize::legalize_i128(parent, decls, &mut ctx.legalize)?;
        let parent = legal.as_ref().unwrap_or(parent);
        let protected = forge_codegen::stack_protect::protect(parent, forge_codegen::stack_protect::FailHandler::SecurityCheckCookie);
        let canary = protected.as_ref().map(|(_, slot)| slot.0);
        let parent = protected.as_ref().map_or(parent, |(f, _)| f);
        let features = X86Features::of(decls, func);
        let vregs = VecRegs::of(func, features)?;
        let mut pieces = Vec::with_capacity(o.funclets.len());
        pieces.push(self.compile_piece(decls, parent, canary, emit::EhFrame::Parent, None, (features, vregs), ctx)?);
        let parent_slot_off = pieces[0].1.slot_off.clone();
        for fl in &o.funclets[1..] {
            let landing = matches!(fl.kind, forge_codegen::wineh::FuncletKind::Catch { .. }).then_some(id);
            let eh = emit::EhFrame::Funclet { parent_slot_off: parent_slot_off[..o.funclets[0].func.slots.len()].to_vec() };
            let legal = forge_codegen::legalize::legalize_i128(&fl.func, decls, &mut ctx.legalize)?;
            let fl_func = legal.as_ref().unwrap_or(&fl.func);
            let fl_vregs = VecRegs::of(fl_func, features)?;
            pieces.push(self.compile_piece(decls, fl_func, None, eh, landing, (features, fl_vregs), ctx)?);
        }
        funclets::assemble(o, pieces, id, typeinfo).map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            e => e,
        })
    }

    /// Lowers and emits one piece of a function with funclets.
    #[allow(clippy::too_many_arguments)]
    fn compile_piece(
        &self,
        decls: &ModuleDecls,
        f: &Function,
        canary_slot: Option<u32>,
        eh: emit::EhFrame,
        landing_of: Option<forge_ir::FuncId>,
        (features, vregs): (X86Features, VecRegs),
        ctx: &mut CodegenContext,
    ) -> Result<(CompiledFunction, emit::EhOut), CodegenError> {
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let funclet = matches!(eh, emit::EhFrame::Funclet { .. });
        let r = (|| {
            s.lower.win64 = true;
            s.lower.msvc = true;
            s.lower.set_features(features, vregs.ymm, vregs.zmm);
            s.lower.canary_slot = canary_slot;
            s.lower.tls = None;
            s.lower.funclet = funclet;
            s.lower.landing_of = landing_of;
            s.emit.eh = Some(eh);
            let mut l = lower::Lower { f, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            // A funclet shares its parent's frame: both keep to `xmm0..xmm15`.
            let env = self.select_env(abi::uses_win64(&f.sig, true), vregs, false);
            let cf = emit::finish(&mut s.lower, &mut s.emit, env, f, decls, self.darwin)?;
            Ok((cf, std::mem::take(&mut s.emit.eh_out)))
        })();
        s.lower.funclet = false;
        s.lower.landing_of = None;
        s.emit.eh = None;
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", f.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", f.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", f.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", f.name)),
        })
    }
}

/// Creates the x86-64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple))
}

/// [`isa`] with the thread-local options of the output.
pub fn isa_with_tls(triple: Triple, tls: TlsOptions) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple).with_tls(tls))
}

/// `FORGE_NO_V512=1` (as the frontend reads it: set, non-empty, not `0`):
/// no `EVEX` instruction the IR did not ask for, such as the three-way XOR
/// of [`lower`]'s `fuse_xor3`, so that such a build has none at all.
pub(crate) fn no_v512() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_V512").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// `FORGE_NO_TAIL_CALLS=1` keeps calls in tail position as `call` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}

#[cfg(test)]
mod wide_vector_tests {
    use super::*;

    #[test]
    fn v256_functions_return_unsupported() {
        let srcs = [
            "func @v256_param(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n",
            "func @v256_concat(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v256_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
            "func @v256_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
        ];
        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let isa = X64Isa::new(Triple::parse(triple_str).unwrap());
            let mut ctx = CodegenContext::default();
            for src in srcs {
                let m = forge_ir::parse::parse_module(src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                let err = isa.compile_function(&m.decls, f, &mut ctx).unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "{triple_str}: expected Unsupported, got {err:?}");
            }
        }
    }

    /// A function with 512-bit vectors compiles when it enables `avx512f`
    /// (byte and word lanes too, through the 256-bit halves without
    /// AVX512BW), and is a clean error naming the feature when it does not.
    #[test]
    fn v512_functions_need_avx512f() {
        let templates = [
            "func @v512_param(v512) -> v512 export{feat} {\nblock0(v0: v512):\n  return v0\n}\n",
            "func @v512_concat(v256) -> v256 export{feat} {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v512_wide_op(i32) -> i32 export{feat} {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
            "func @v512_mask(i8) -> i64 export{feat} {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
            "func @v512_mem(i64) export{feat} {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n",
        ];
        let without = ["", " target_features \"avx2\"", " target_features \"avx2,fma,f16c\""];
        let with = [" target_features \"avx512f\"", " target_features \"avx512f,avx512vl,avx512bw,avx512dq\""];
        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let isa = X64Isa::new(Triple::parse(triple_str).unwrap());
            let mut ctx = CodegenContext::default();
            for template in templates {
                for feat in without.iter().chain(&with) {
                    let src = template.replace("{feat}", feat);
                    let m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
                    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
                    let (_, f) = m.defined_funcs().next().unwrap();
                    let res = isa.compile_function(&m.decls, f, &mut ctx);
                    if with.contains(feat) {
                        res.unwrap_or_else(|e| panic!("{triple_str}{feat}: {e:?}\n{src}"));
                    } else {
                        match res {
                            // Without `avx` the `v256` of `v512_concat` is refused first.
                            Err(CodegenError::Unsupported(why)) => assert!(
                                why.contains("v512") && why.contains("avx512f") || feat.is_empty() && why.contains("v256"),
                                "{triple_str}{feat}: {why}"
                            ),
                            other => panic!("{triple_str}{feat}: expected Unsupported, got {other:?}\n{src}"),
                        }
                    }
                }
            }
        }
    }

    fn features(names: &[&str]) -> X86Features {
        X86Features::from_names(names.iter().copied())
    }

    /// A declaration that lists only `avx512f` has what rustc implies from
    /// it: the backend does not depend on the frontend expanding the list.
    #[test]
    fn avx512f_alone_implies_avx_avx2_fma_and_f16c() {
        let f = features(&["avx512f"]);
        assert!(f.avx && f.avx2 && f.fma && f.f16c && f.avx512f);
        assert!(!f.avx512vl && !f.avx512bw && !f.avx512dq && !f.avx512ifma && !f.vpclmulqdq);

        // Every other AVX-512 feature implies the foundation, and no other.
        for name in ["avx512vl", "avx512bw", "avx512dq", "avx512ifma"] {
            let f = features(&[name]);
            assert!(f.avx512f && f.avx && f.avx2 && f.fma && f.f16c, "{name}");
            let own = [f.avx512vl, f.avx512bw, f.avx512dq, f.avx512ifma];
            assert_eq!(own.iter().filter(|&&b| b).count(), 1, "{name}");
            assert!(!f.vpclmulqdq, "{name}");
        }
        let f = features(&["avx512ifma", "avx512vl", "vpclmulqdq"]);
        assert!(f.avx512f && f.avx512ifma && f.avx512vl && f.vpclmulqdq && !f.avx512bw && !f.avx512dq);
        // AVX512VBMI implies AVX512BW as well as the foundation.
        let f = features(&["avx512vbmi"]);
        assert!(f.avx512vbmi && f.avx512bw && f.avx512f && f.avx2 && !f.avx512vl && !f.avx512dq && !f.avx512ifma);
        assert!(!features(&["avx512bw", "avx512vl"]).avx512vbmi);
    }

    /// The flags that select code before AVX-512 (`avx`, `avx2`, `fma`,
    /// `vpclmulqdq`) read the feature names they read before the struct
    /// existed, so no function without an AVX-512 feature compiles
    /// differently.
    #[test]
    fn features_without_avx512_are_what_they_were() {
        // (name, avx, avx2, fma, f16c, vpclmulqdq)
        let table = [
            ("avx", true, false, false, false, false),
            ("avx2", true, true, false, false, false),
            ("fma", true, false, true, false, false),
            ("f16c", true, false, false, true, false),
            ("vaes", true, true, false, false, false),
            ("vpclmulqdq", true, false, false, false, true),
            ("sse4.2", false, false, false, false, false),
            ("pclmulqdq", false, false, false, false, false),
            ("bmi2", false, false, false, false, false),
        ];
        for (name, avx, avx2, fma, f16c, vpclmulqdq) in table {
            let want = X86Features { avx, avx2, fma, f16c, vpclmulqdq, ..X86Features::default() };
            assert_eq!(features(&[name]), want, "{name}");
        }
        assert_eq!(features(&[]), X86Features::default());
        assert_eq!(
            features(&["sse2", "avx", "fma", "vpclmulqdq"]),
            X86Features { avx: true, fma: true, vpclmulqdq: true, ..X86Features::default() }
        );
        // The AVX-512 names already enabled `avx` and `avx2`.
        for name in ["avx512f", "avx512bw", "avx512vl", "avx512dq"] {
            let f = features(&[name]);
            assert!(f.avx && f.avx2 && !f.vpclmulqdq, "{name}");
        }

        // A function reads the list of its own declaration, and one that
        // is not declared has no feature.
        let m = forge_ir::parse::parse_module(
            "func @a() export target_features \"avx2,fma\" {\nblock0:\n  return\n}\nfunc @b() export {\nblock0:\n  return\n}\n",
        )
        .unwrap();
        let of = |name: &str| X86Features::of(&m.decls, m.defined_funcs().find(|(_, f)| f.name == name).unwrap().1);
        assert_eq!(of("a"), X86Features { avx: true, avx2: true, fma: true, ..X86Features::default() });
        assert_eq!(of("b"), X86Features::default());
        let stray = Function::new("stray", forge_ir::Signature::new(&[], &[]));
        assert_eq!(X86Features::of(&m.decls, &stray), X86Features::default());
    }
}
