//! # forge-aarch64
//!
//! The AArch64 backend of Forge (Apple arm64 / DarwinPCS first; AAPCS64
//! ELF targets share almost everything).
//!
//! Pipeline per function: (i128 legalization) -> instruction selection
//! ([`lower`]) -> register allocation (`forge_codegen::regalloc`) -> frame
//! layout and encoding ([`emit`]). See `README.md` for the invariants.

/// Name prefix of the imported functions that stand for single aarch64
/// instructions without an IR operation (CRC32 and crypto extensions):
/// `__forge_a64_crc32x(i32, i64) -> i32`, `__forge_a64_sha256h(v128, v128,
/// v128) -> v128`, ... The backend emits the instruction in place of a call.
pub const A64_INTRINSIC_PREFIX: &str = "__forge_a64_";

/// `FORGE_NO_NARROW_PEEPHOLE=1` turns off the narrow-operation cleanups:
/// the bit-width tracking that drops redundant `uxtb` / `uxth`
/// (`lower::Lower::known_width`), the merging of adjacent zero stores and
/// the `and` + `cbz` / `cbnz` to `tbz` / `tbnz` fold.
pub(crate) fn narrow_peephole() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_NO_NARROW_PEEPHOLE").is_ok_and(|v| v != "0"))
}

pub mod abi;
pub mod emit;
pub mod encode;
pub mod inst;
pub mod lower;
pub mod regs;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, Triple};
use forge_ir::{Function, ModuleDecls};

/// The AArch64 ISA.
pub struct Aarch64Isa {
    triple: Triple,
    env: RegEnv,
    platform: abi::Platform,
    /// Targets guaranteed to run on 16 KiB-page Apple Silicon hardware
    /// (macOS, Catalyst, simulators, visionOS), excluding Armv8.0 iOS/tvOS
    /// device targets that may have 4 KiB pages.
    apple_silicon: bool,
    /// LSE atomics (ARMv8.1): enabled by default on Apple Silicon targets;
    /// other targets default to ARMv8.0. `FORGE_AARCH64_LSE=0/1` overrides.
    lse: bool,
    crc: bool,
    /// Dot product instructions (Armv8.2 DotProd, in every Apple Silicon
    /// core): on by default on Apple Silicon (Macs, simulators, visionOS).
    /// `FORGE_AARCH64_DOTPROD=0/1` overrides.
    dotprod: bool,
    fp16: bool,
    fp16_override: Option<bool>,
    /// x18 is free for the program: Linux, but not Android (shadow call
    /// stack); Darwin and Windows reserve it.
    x18: bool,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

impl Aarch64Isa {
    pub fn new(triple: Triple) -> Self {
        use forge_codegen::ApplePlatform::*;
        let platform = match triple.os {
            forge_codegen::OperatingSystem::Darwin => abi::Platform::Darwin,
            forge_codegen::OperatingSystem::Windows => abi::Platform::Windows,
            _ => abi::Platform::Linux,
        };
        let apple_silicon = matches!(triple.apple_platform, Some(MacOS | MacCatalyst | IOSSimulator | TvOSSimulator | WatchOSSimulator | VisionOS | VisionOSSimulator));
        let lse = match std::env::var("FORGE_AARCH64_LSE") {
            Ok(v) => v != "0",
            // iOS, tvOS and watchOS device targets have an Armv8.0 baseline.
            // Apple Silicon Macs (including simulators) and Vision Pro have LSE.
            Err(_) => apple_silicon,
        };
        let dotprod = match std::env::var("FORGE_AARCH64_DOTPROD") {
            Ok(v) => v != "0",
            Err(_) => apple_silicon,
        };
        let x18 = triple.os == forge_codegen::OperatingSystem::Linux && !triple.text.contains("android");
        let fp16_override = std::env::var("FORGE_AARCH64_FP16").ok().map(|v| v != "0");
        Aarch64Isa { triple, env: regs::reg_env(x18), platform, apple_silicon, lse, crc: apple_silicon, dotprod, fp16: fp16_override.unwrap_or(apple_silicon), fp16_override, x18 }
    }
}

impl TargetIsa for Aarch64Isa {
    fn name(&self) -> &'static str {
        "aarch64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        Some(u64::from(self.lse) | u64::from(self.crc) << 1 | u64::from(self.x18) << 2 | u64::from(self.fp16) << 3 | u64::from(self.dotprod) << 4)
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        if func.uses_v256() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 256-bit vectors (v256) are not supported on aarch64",
                func.name
            )));
        }
        if func.uses_v512() {
            return Err(CodegenError::Unsupported(format!(
                "{}: 512-bit vectors (v512) are not supported on aarch64",
                func.name
            )));
        }
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `forge::compile_module`).
        let split = forge_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            forge_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        let legal = forge_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.platform == abi::Platform::Windows {
            forge_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            forge_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = forge_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.ms_frame = self.platform == abi::Platform::Windows;
            s.lower.darwin = self.apple_silicon;
            s.lower.canary_slot = canary_slot;
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, platform: self.platform, lse: self.lse, crc: self.crc, dotprod: self.dotprod, fp16: self.fp16_override.unwrap_or_else(|| func.aarch64_fp16.unwrap_or(self.fp16)), x18: self.x18, cur_block: 0 };
            l.run()?;
            emit::finish(&mut s.lower, &mut s.emit, &self.env, func, decls)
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

/// Creates the AArch64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(Aarch64Isa::new(triple))
}

/// `FORGE_NO_TAIL_CALLS=1` keeps calls in tail position as `bl` + `ret`.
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
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let err = isa.compile_function(&m.decls, f, &mut ctx).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(_)), "expected Unsupported, got {err:?}");
        }
    }

    #[test]
    fn v512_functions_return_unsupported() {
        let srcs = [
            "func @v512_param(v512) -> v512 export {\nblock0(v0: v512):\n  return v0\n}\n",
            "func @v512_concat(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
            "func @v512_wide_op(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
            "func @v512_mask(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n",
            "func @v512_mem(i64) export {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n",
        ];
        let isa = Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::default();
        for src in srcs {
            let m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            match isa.compile_function(&m.decls, f, &mut ctx) {
                Err(CodegenError::Unsupported(why)) => assert!(why.contains("v512"), "{why}"),
                other => panic!("expected Unsupported, got {other:?}\n{src}"),
            }
        }
    }
}
