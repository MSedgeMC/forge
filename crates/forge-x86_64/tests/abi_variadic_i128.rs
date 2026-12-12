//! Variadic `i128` arguments (the legalizer is shared with AArch64).
//!
//! A fixed (or declared) parameter keeps its `i128` type in the signature and
//! is classified like any other `i128`. An anonymous one is flattened into
//! two `i64` values before the ABI sees it, so it is rejected.

use forge_codegen::{CodegenContext, CodegenError, Triple};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str) -> Result<(), CodegenError> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == "caller").unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).map(|_| ())
}

fn is_variadic_i128(err: &CodegenError) -> bool {
    matches!(err, CodegenError::Unsupported(m) if m.contains("variadic i128"))
}

#[test]
fn a_fixed_i128_argument_of_a_variadic_call_is_passed() {
    let ir = "decl @v(i128, ...) -> i64 import
func @caller(i64, i128) -> i64 export {
block0(a: i64, x: i128):
  r = call @v(x, a)
  return r
}
";
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
        compile(triple, ir).unwrap_or_else(|e| panic!("{triple}: {e:?}"));
    }
}

#[test]
fn an_anonymous_i128_argument_of_a_variadic_call_is_rejected() {
    let ir = "decl @v(i64, ...) -> i64 import
func @caller(i64, i128) -> i64 export {
block0(a: i64, x: i128):
  r = call @v(a, x)
  return r
}
";
    let err = compile("x86_64-unknown-linux-gnu", ir).unwrap_err();
    assert!(is_variadic_i128(&err), "{err:?}");
}

#[test]
fn an_anonymous_i128_argument_of_an_indirect_variadic_call_is_rejected() {
    let ir = "func @caller(i64, i128) -> i64 export {
  sig0 = (i64, ...) -> i64
block0(a: i64, x: i128):
  p = symbol_addr @caller
  r = call_indirect sig0, p(a, x)
  return r
}
";
    let err = compile("x86_64-unknown-linux-gnu", ir).unwrap_err();
    assert!(is_variadic_i128(&err), "{err:?}");
}
