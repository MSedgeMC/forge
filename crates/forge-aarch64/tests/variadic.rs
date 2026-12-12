//! Variadic ABI lowering: calls that pass only part of the parameters a
//! signature lists after `...`, and the `va_start` cursor of a variadic
//! definition.

use forge_aarch64::encode::enc_alu_imm12;
use forge_aarch64::inst::{AluOp, Size};
use forge_codegen::{CodegenError, CompiledFunction, Triple};

const TARGETS: &[&str] = &["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"];

fn compile_module(module: &forge_ir::Module, triple: &str) -> Result<CompiledFunction, CodegenError> {
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default())
}

fn compile(ir: &str, triple: &str) -> Result<CompiledFunction, String> {
    let module = forge_ir::parse::parse_module(ir).map_err(|e| format!("parse: {e}"))?;
    forge_ir::verify::verify_module(&module).map_err(|e| format!("verify: {e}"))?;
    compile_module(&module, triple).map_err(|e| format!("{e:?}"))
}

fn words(cf: &CompiledFunction) -> Vec<u32> {
    cf.code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect()
}

/// Some instruction in `ws` is `add x?, x29, #imm`.
fn has_add_fp(ws: &[u32], imm: u16) -> bool {
    let want = enc_alu_imm12(AluOp::Add, Size::X, 0, 29, imm, false) & !0x1f;
    ws.iter().any(|&w| w & !0x1f == want)
}

/// Some instruction in `ws` is `mov x3, x0` (`orr x3, xzr, x0`).
fn has_mov_x3_x0(ws: &[u32]) -> bool {
    let want = forge_aarch64::encode::enc_alu_rrr(AluOp::Orr, Size::X, 3, 31, 0);
    ws.contains(&want)
}

/// Some instruction in `ws` stores a 64-bit register at `[sp]`.
fn has_store_sp0(ws: &[u32]) -> bool {
    // `str x?, [sp]`: unsigned-offset form with a zero offset and base sp.
    ws.iter().any(|&w| w & 0xffff_ffe0 == 0xf900_03e0)
}

/// A variadic call need not pass the parameters the signature prototypes
/// after `...`; the omitted ones must neither panic nor reserve slots.
#[test]
fn variadic_call_may_omit_prototype_arguments() {
    let ir = r#"
decl @snprintf(i64, i64, i64, ... i64, f64, i32, i64) -> i32 import
func @caller(i64) -> i32 export {
block0(a: i64):
  z = iconst.i64 0
  r = call @snprintf(z, z, z, a)
  return r
}
"#;
    for triple in TARGETS {
        let cf = compile(ir, triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
        let ws = words(&cf);
        match *triple {
            // Darwin: the optional argument is the first outgoing stack slot.
            "aarch64-apple-darwin" => {
                assert!(has_store_sp0(&ws), "{triple}: the optional i64 is not stored at [sp]: {ws:08x?}")
            }
            // AAPCS64 and Windows: it is the fourth integer argument, x3.
            _ => assert!(has_mov_x3_x0(&ws), "{triple}: the optional i64 is not moved to x3: {ws:08x?}"),
        }
    }
}

/// The same for a signature that prototypes an `i128` optional argument:
/// one passed i64 must not be matched against the two halves of an i128.
#[test]
fn variadic_call_may_omit_i128_prototype_arguments() {
    let ir = r#"
decl @s(i64, ... i128) -> i32 import
func @caller(i64) -> i32 export {
block0(a: i64):
  r = call @s(a)
  return r
}
"#;
    for triple in TARGETS {
        compile(ir, triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
    }
}

/// `va_start` points just past the named arguments: the first caller stack
/// slot on Darwin, the first unused integer home slot on Windows.
#[test]
fn variadic_definition_va_start_follows_named_arguments() {
    let one = r#"
func @v(i64, ...) -> i64 export {
block0(a: i64):
  p = variadic_start
  x = load.i64 p
  r = iadd a, x
  return r
}
"#;
    let nine = r#"
func @v(i64, i64, i64, i64, i64, i64, i64, i64, i64, ...) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64, e: i64, g: i64, h: i64, i: i64, j: i64):
  p = variadic_start
  x = load.i64 p
  r = iadd a, x
  return r
}
"#;
    for (ir, darwin, windows) in [(one, 16, 24), (nine, 24, 88)] {
        let cf = compile(ir, "aarch64-apple-darwin").unwrap();
        assert!(has_add_fp(&words(&cf), darwin), "darwin: expected fp+{darwin}: {:08x?}", words(&cf));
        let cf = compile(ir, "aarch64-pc-windows-msvc").unwrap();
        assert!(has_add_fp(&words(&cf), windows), "windows: expected fp+{windows}: {:08x?}", words(&cf));
        // AAPCS64 variadic definitions still need the register save area.
        let e = compile(ir, "aarch64-unknown-linux-gnu").unwrap_err();
        assert!(e.contains("variadic"), "linux: {e}");
    }
}

/// A definition whose signature prototypes optional parameters after `...`
/// lowers its (named) entry parameters with the normal ABI rules.
#[test]
fn variadic_definition_with_prototype_parameters_compiles() {
    let ir = r#"
func @v(i64, ... i64, f64) -> i64 export {
block0(a: i64, b: i64, c: f64):
  r = iadd a, b
  return r
}
"#;
    for triple in TARGETS {
        compile(ir, triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
    }
}

/// A signature the entry block does not match is an error, not a panic
/// (`i128` takes two entry parameters once legalized, one here).
#[test]
fn mismatched_signature_and_entry_params_do_not_panic() {
    let ir = "func @v(i128) -> i64 export {\nblock0(a: i64):\n  return a\n}\n";
    let module = forge_ir::parse::parse_module(ir).unwrap();
    assert!(forge_ir::verify::verify_module(&module).is_err());
    for triple in TARGETS {
        match compile_module(&module, triple) {
            Err(CodegenError::Invalid(msg)) => assert!(msg.contains("entry block params"), "{triple}: {msg}"),
            other => panic!("{triple}: expected a parameter-mismatch error, got {other:?}"),
        }
    }
}
