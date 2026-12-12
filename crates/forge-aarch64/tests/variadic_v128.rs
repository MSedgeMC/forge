//! Variadic `v128` arguments: AAPCS64 passes them like named ones (a vector
//! register, then 16-byte aligned stack slots) and DarwinPCS places them in
//! 16-byte aligned stack slots (LLVM assigns `v2i64` to `CCAssignToStack<16,
//! 16>` there). Windows ARM64 keeps rejecting them: its variadic home area
//! saves only x0-x7, so `va_arg` could not read a vector register.

use forge_aarch64::abi::{classify, ArgLoc, Platform};
use forge_aarch64::encode::{enc_alu_imm12, enc_ldst_uimm, ldst_base_store};
use forge_aarch64::inst::{AluOp, Size, StoreOp};
use forge_aarch64::regs::{v, x};
use forge_codegen::{CodegenError, CompiledFunction, Triple};
use forge_ir::{AbiParam, Signature, Type};

fn sig(params: &[AbiParam]) -> Signature {
    Signature { params: params.to_vec(), returns: vec![], call_conv: Default::default(), variadic_from: Some(1) }
}

fn compile(ir: &str, triple: &str) -> Result<CompiledFunction, String> {
    let module = forge_ir::parse::parse_module(ir).map_err(|e| format!("parse: {e}"))?;
    forge_ir::verify::verify_module(&module).map_err(|e| format!("verify: {e}"))?;
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).map_err(|e| format!("{e:?}"))
}

fn words(cf: &CompiledFunction) -> Vec<u32> {
    cf.code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect()
}

/// Some instruction in `ws` stores `op` at `[sp, #off]` (the register is free).
fn has_store_sp(ws: &[u32], op: StoreOp, off: u32) -> bool {
    let size = 1u32 << op.log2();
    let want = enc_ldst_uimm(ldst_base_store(op), 0, 31, off / size) & !0x1f;
    ws.iter().any(|&w| w & !0x1f == want)
}

#[test]
fn darwin_places_variadic_v128_in_a_16_byte_aligned_slot() {
    let abi = classify(&sig(&[AbiParam::new(Type::I64)]), &[Type::I64, Type::V128], Platform::Darwin).unwrap();
    assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(x(0)), ArgLoc::Stack(0), ArgLoc::Stack(16)]);
    assert_eq!(abi.stack_size, 32);
}

#[test]
fn aapcs64_passes_variadic_v128_in_a_vector_register() {
    let abi = classify(&sig(&[AbiParam::new(Type::I64)]), &[Type::I64, Type::V128], Platform::Linux).unwrap();
    assert_eq!(abi.args.as_slice(), &[ArgLoc::Reg(x(0)), ArgLoc::Reg(x(1)), ArgLoc::Reg(v(0))]);
    // Once v0-v7 are used, a variadic v128 takes a 16-byte aligned slot.
    let params: Vec<AbiParam> = (0..8).map(|_| AbiParam::new(Type::F64)).collect();
    let mut full = sig(&params);
    full.variadic_from = Some(8);
    let abi = classify(&full, &[Type::V128], Platform::Linux).unwrap();
    assert_eq!(abi.args.last(), Some(&ArgLoc::Stack(0)));
    assert_eq!(abi.stack_size, 16);
}

#[test]
fn windows_keeps_rejecting_variadic_v128() {
    let e = classify(&sig(&[AbiParam::new(Type::I64)]), &[Type::V128], Platform::Windows).unwrap_err();
    assert!(matches!(e, CodegenError::Unsupported(_)), "{e:?}");
    assert!(e.to_string().contains("v128"), "{e}");
}

#[test]
fn a_darwin_variadic_call_stores_a_v128_in_its_stack_slot() {
    let ir = r#"
decl @v(i64, ...) -> i64 import
func @caller(i64, v128) -> i64 export {
block0(a: i64, b: v128):
  r = call @v(a, a, b)
  return r
}
"#;
    let ws = words(&compile(ir, "aarch64-apple-darwin").unwrap());
    assert!(has_store_sp(&ws, StoreOp::X64, 0), "the i64 is not stored at [sp]: {ws:08x?}");
    assert!(has_store_sp(&ws, StoreOp::Q128, 16), "the v128 is not stored at [sp, #16]: {ws:08x?}");
}

#[test]
fn an_aapcs64_variadic_call_keeps_a_v128_in_registers() {
    let ir = r#"
decl @v(i64, ...) -> i64 import
func @caller(i64, v128) -> i64 export {
block0(a: i64, b: v128):
  r = call @v(a, a, b)
  return r
}
"#;
    let ws = words(&compile(ir, "aarch64-unknown-linux-gnu").unwrap());
    // Both anonymous arguments fit in registers (x1 and v0): nothing is stored.
    let q_store = ldst_base_store(StoreOp::Q128) & 0xFFC0_0000;
    assert!(!ws.iter().any(|&w| w & 0xFFC0_0000 == q_store), "the v128 went to the stack: {ws:08x?}");
}

#[test]
fn darwin_va_start_follows_a_stack_passed_v128() {
    // The eight doubles fill v0-v7, so the named v128 takes a 16-byte
    // aligned stack slot at [fp+16, fp+32) and the first variadic slot is
    // right after it (`add x?, x29, #32`).
    let ir = r#"
func @v(f64, f64, f64, f64, f64, f64, f64, f64, v128, ...) -> i64 export {
block0(a: f64, b: f64, c: f64, d: f64, e: f64, g: f64, h: f64, i: f64, j: v128):
  p = variadic_start
  return p
}
"#;
    let ws = words(&compile(ir, "aarch64-apple-darwin").unwrap());
    let want = enc_alu_imm12(AluOp::Add, Size::X, 0, 29, 32, false) & !0x1f;
    assert!(ws.iter().any(|&w| w & !0x1f == want), "no add x?, x29, #32: {ws:08x?}");
}
