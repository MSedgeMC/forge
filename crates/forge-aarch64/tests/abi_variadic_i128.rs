//! Variadic `i128` arguments of AArch64 calls.
//!
//! A fixed (or declared) parameter keeps its `i128` type in the signature, so
//! it is classified like any other `i128`: an even register pair on AAPCS64,
//! any two registers on Darwin, a 16-byte aligned stack slot. An anonymous
//! one is flattened into two `i64` values by i128 legalization before the
//! ABI sees it and cannot be given that alignment, so it is rejected.

use forge_codegen::{CodegenContext, CodegenError, Triple};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str) -> Result<(), CodegenError> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == "caller").unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).map(|_| ())
}

fn is_variadic_i128(err: &CodegenError) -> bool {
    matches!(err, CodegenError::Unsupported(m) if m.contains("variadic i128"))
}

#[test]
fn a_fixed_i128_argument_of_a_variadic_call_is_passed() {
    // The `i128` is a named parameter: the signature says so and the pair is
    // placed like any other `i128` argument. The anonymous `i64` after it is
    // an ordinary variadic argument.
    let ir = "decl @v(i128, ...) -> i64 import
func @caller(i64, i128) -> i64 export {
block0(a: i64, x: i128):
  r = call @v(x, a)
  return r
}
";
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin", "aarch64-pc-windows-msvc"] {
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
    let err = compile("aarch64-unknown-linux-gnu", ir).unwrap_err();
    assert!(is_variadic_i128(&err), "{err:?}");
}

#[test]
fn an_anonymous_i128_argument_of_an_indirect_variadic_call_is_rejected() {
    // Through a function pointer the extra arguments are only known by
    // their flattened types, exactly as in a direct call.
    let ir = "func @caller(i64, i128) -> i64 export {
  sig0 = (i64, ...) -> i64
block0(a: i64, x: i128):
  p = symbol_addr @caller
  r = call_indirect sig0, p(a, x)
  return r
}
";
    let err = compile("aarch64-unknown-linux-gnu", ir).unwrap_err();
    assert!(is_variadic_i128(&err), "{err:?}");
}
