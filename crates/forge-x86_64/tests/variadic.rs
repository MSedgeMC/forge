//! C-variadic lowering on x86-64: calls that pass only part of the
//! parameters a signature lists after `...`, and the register save area of
//! a System V variadic definition. `crates/forge/tests/e2e_abi.rs` runs a
//! definition against C.

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, Triple};
use forge_ir::parse::parse_module;

const SYSV: &[&str] = &["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"];
const WINDOWS: &str = "x86_64-pc-windows-msvc";

fn targets() -> impl Iterator<Item = &'static str> {
    SYSV.iter().copied().chain([WINDOWS])
}

fn compile_module(module: &forge_ir::Module, triple: &str) -> Result<CompiledFunction, CodegenError> {
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut CodegenContext::default())
}

fn compile(ir: &str, triple: &str) -> CompiledFunction {
    let module = parse_module(ir).unwrap_or_else(|e| panic!("parse: {e}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("verify: {e}"));
    compile_module(&module, triple).unwrap_or_else(|e| panic!("{triple}: {e:?}"))
}

/// Stores of a whole `xmm` register to memory: `movups`/`movaps m128, xmm`
/// (`0F 11 /r`, `0F 29 /r`) with a memory operand.
fn xmm_saves(code: &[u8]) -> usize {
    code.windows(3).filter(|w| w[0] == 0x0f && matches!(w[1], 0x11 | 0x29) && w[2] >> 6 != 3).count()
}

fn caller(decl: &str, args: &str) -> String {
    format!(
        "decl @callee{decl} -> i32 import
func @caller(i64, i64) -> i32 export {{
block0(a: i64, b: i64):
  z = iconst.i64 0
  r = call @callee({args})
  return r
}}
"
    )
}

/// A variadic call need not pass the parameters its signature prototypes
/// after `...`: this indexed past the argument list. The omitted ones take
/// no register or stack slot, so the code is that of a signature that
/// lists exactly what the call passes.
#[test]
fn variadic_call_may_omit_prototype_arguments() {
    let short = caller("(i64, i64, i64, ... i64, f64, i32, i64)", "z, z, z, a");
    let exact = caller("(i64, i64, i64, ... i64)", "z, z, z, a");
    for triple in targets() {
        assert_eq!(compile(&short, triple).code, compile(&exact, triple).code, "{triple}");
    }
}

/// The same with no optional argument at all, and with seven integers so
/// that the last one is a stack argument.
#[test]
fn variadic_call_may_pass_no_or_many_optional_arguments() {
    let none = caller("(i64, ... i64, f64)", "a");
    let exact = caller("(i64, ...)", "a");
    let many = caller("(i64, ... i64, i64, i64, i64, i64, i64, f64, i64)", "a, b, a, b, a, b, a");
    let many_exact = caller("(i64, ... i64, i64, i64, i64, i64, i64)", "a, b, a, b, a, b, a");
    for triple in targets() {
        assert_eq!(compile(&none, triple).code, compile(&exact, triple).code, "{triple}");
        assert_eq!(compile(&many, triple).code, compile(&many_exact, triple).code, "{triple}");
    }
}

/// One passed `i64` is not matched against the two halves of a prototyped
/// `i128`: it is an anonymous argument of its own type.
#[test]
fn variadic_call_may_omit_i128_prototype_arguments() {
    let short = caller("(i64, ... i128, i64)", "a, b");
    let exact = caller("(i64, ... i64)", "a, b");
    for triple in targets() {
        assert_eq!(compile(&short, triple).code, compile(&exact, triple).code, "{triple}");
    }
}

/// A call that misses a fixed parameter (which the verifier rejects) is an
/// error, not an out-of-bounds index.
#[test]
fn call_without_a_fixed_argument_is_an_error() {
    for ir in [caller("(i64, i64, ... i64)", "a"), caller("(i64, i64)", "a"), caller("(i128)", "a")] {
        let module = parse_module(&ir).unwrap();
        assert!(forge_ir::verify::verify_module(&module).is_err());
        for triple in targets() {
            match compile_module(&module, triple) {
                Err(CodegenError::Invalid(msg)) => assert!(msg.contains("call arguments"), "{triple}: {msg}"),
                other => panic!("{triple}: expected a call argument error, got {other:?}"),
            }
        }
    }
}

/// A signature the entry block does not match is an error as well (an
/// `i128` parameter takes two entry parameters once legalized, one here).
#[test]
fn mismatched_signature_and_entry_params_are_an_error() {
    for ir in ["func @v(i128) -> i64 export {\nblock0(a: i64):\n  return a\n}\n", "func @v(i64, i64) -> i64 export {\nblock0(a: i64):\n  return a\n}\n"] {
        let module = parse_module(ir).unwrap();
        assert!(forge_ir::verify::verify_module(&module).is_err());
        for triple in targets() {
            match compile_module(&module, triple) {
                Err(CodegenError::Invalid(msg)) => assert!(msg.contains("entry block params"), "{triple}: {msg}"),
                other => panic!("{triple}: expected a parameter mismatch error, got {other:?}"),
            }
        }
    }
}

fn definition(params: &str, names: &str) -> String {
    format!(
        "func @v({params}...) -> i64 export {{
block0({names}):
  p = variadic_start
  x = load.i64 p
  return x
}}
"
    )
}

/// A System V variadic definition that reads its arguments saves the vector
/// registers its named parameters leave free (of `xmm0`-`xmm7`) to the
/// register save area; one that never starts a list saves nothing.
#[test]
fn sysv_definition_saves_the_free_vector_registers() {
    let ints = definition("i64, ", "a: i64");
    let floats = definition("f64, f64, f64, ", "a: f64, b: f64, c: f64");
    let nine = definition(
        "f64, f64, f64, f64, f64, f64, f64, f64, f64, ",
        "a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, g: f64, h: f64, i: f64",
    );
    let unread = "func @v(i64, ...) -> i64 export {\nblock0(a: i64):\n  return a\n}\n";
    for triple in SYSV {
        assert_eq!(xmm_saves(&compile(&ints, triple).code), 8, "{triple}");
        assert_eq!(xmm_saves(&compile(&floats, triple).code), 5, "{triple}");
        assert_eq!(xmm_saves(&compile(&nine, triple).code), 0, "{triple}");
        assert_eq!(xmm_saves(&compile(unread, triple).code), 0, "{triple}");
    }
    // Win64 homes its register arguments in the caller's frame instead.
    assert_eq!(xmm_saves(&compile(&ints, WINDOWS).code), 0);
}

/// Each calling convention keeps its own list in a definition of the
/// other platform: `sysv64` on Windows saves registers, `win64cc` off
/// Windows does not.
#[test]
fn explicit_conventions_start_their_own_list() {
    let body = "export {\nblock0(a: i64):\n  p = variadic_start\n  x = load.i64 p\n  return x\n}\n";
    let sysv = format!("func @v(i64, ...) -> i64 sysv64 {body}");
    let win = format!("func @v(i64, ...) -> i64 win64cc {body}");
    assert_eq!(xmm_saves(&compile(&sysv, WINDOWS).code), 8);
    for triple in SYSV {
        assert_eq!(xmm_saves(&compile(&win, triple).code), 0, "{triple}");
    }
}
