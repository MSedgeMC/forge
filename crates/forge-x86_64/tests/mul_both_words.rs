//! Both words of a product from one instruction. A 64-bit by 64-bit
//! multiply to 128 bits (`u128::from(a) * u128::from(b)`) is legalized to an
//! `imul` for the low word and a `umulhi`/`smulhi` for the high one: the
//! one-operand `mul`/`imul` computes both, in RAX and RDX.

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

const RET: u8 = 0xc3;

fn compile(ir: &str) -> Vec<u8> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}")).code
}

/// `code` up to its `ret`, without the padding after it.
#[track_caller]
fn body(code: &[u8], len: usize) -> &[u8] {
    assert!(code.len() > len && code[len] == RET, "expected {len} bytes and `ret`, got {code:02x?}");
    &code[..len]
}

/// A function of `a` and `b` (in `rdi` and `rsi`) returning `results`.
fn func(params: &str, results: &str, body: &str) -> Vec<u8> {
    let names: Vec<String> = params.split(", ").zip(["a", "b", "c", "d"]).map(|(ty, name)| format!("{name}: {ty}")).collect();
    compile(&format!("func @f({params}) -> {results} export {{\nblock0({}):\n{body}\n}}\n", names.join(", ")))
}

// The low word is returned in `rax` and the high word in `rdx`, where the
// multiply leaves them.
const MOV_RAX_RDI: [u8; 3] = [0x48, 0x89, 0xf8];
const MUL_RSI: [u8; 3] = [0x48, 0xf7, 0xe6]; // mul rsi
const IMUL_RSI: [u8; 3] = [0x48, 0xf7, 0xee]; // imul rsi (rdx:rax = rax * rsi)
const MUL_ESI: [u8; 2] = [0xf7, 0xe6]; // mul esi

fn seq(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// The two-operand `imul r64, r/m64` (`REX.W 0F AF`) or `imul r32, r/m32`.
fn two_operand_imuls(code: &[u8]) -> usize {
    code.windows(2).filter(|w| w == &[0x0f, 0xaf]).count()
}

/// The one-operand `mul`/`imul r/m64` (`REX.W F7 /4` and `/5`, register form).
fn one_operand_muls(code: &[u8]) -> usize {
    code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xf7 && matches!(w[2] & 0xf8, 0xe0 | 0xe8)).count()
}

#[test]
fn unsigned_widening_product_is_one_mul() {
    let code = func("i64, i64", "i128", "  x = uext.i128 a\n  y = uext.i128 b\n  r = imul x, y\n  return r");
    assert_eq!(body(&code, 6), seq(&[&MOV_RAX_RDI, &MUL_RSI]));
}

#[test]
fn signed_widening_product_is_one_imul() {
    let code = func("i64, i64", "i128", "  x = sext.i128 a\n  y = sext.i128 b\n  r = imul x, y\n  return r");
    assert_eq!(body(&code, 6), seq(&[&MOV_RAX_RDI, &IMUL_RSI]));
}

#[test]
fn low_and_high_words_pair_in_either_order_and_with_commuted_operands() {
    for words in [
        "  l = imul a, b\n  h = umulhi a, b",
        "  h = umulhi a, b\n  l = imul a, b",
        "  l = imul a, b\n  h = umulhi b, a",
        "  h = umulhi b, a\n  l = imul a, b",
    ] {
        let code = func("i64, i64", "i64, i64", &format!("{words}\n  return l, h"));
        assert_eq!(two_operand_imuls(&code), 0, "{words}: {code:02x?}");
        assert_eq!(one_operand_muls(&code), 1, "{words}: {code:02x?}");
    }
    let code = func("i64, i64", "i64, i64", "  l = imul a, b\n  h = umulhi a, b\n  return l, h");
    assert_eq!(body(&code, 6), seq(&[&MOV_RAX_RDI, &MUL_RSI]));
    let code = func("i64, i64", "i64, i64", "  l = imul a, b\n  h = smulhi a, b\n  return l, h");
    assert_eq!(body(&code, 6), seq(&[&MOV_RAX_RDI, &IMUL_RSI]));
}

#[test]
fn a_32_bit_pair_is_one_mul_too() {
    let code = func("i32, i32", "i32, i32", "  l = imul a, b\n  h = umulhi a, b\n  return l, h");
    assert_eq!(two_operand_imuls(&code), 0, "{code:02x?}");
    assert!(code.windows(2).any(|w| w == MUL_ESI), "{code:02x?}");
}

#[test]
fn the_folded_multiply_of_a_hash_is_one_mul() {
    // `(a as u128 * b as u128)` folded to 64 bits: low ^ high.
    let code = func(
        "i64, i64",
        "i64",
        "  x = uext.i128 a\n  y = uext.i128 b\n  p = imul x, y\n  l = trunc.i64 p\n  n = iconst.i128 64\n  s = ushr p, n\n  \
         h = trunc.i64 s\n  r = bxor l, h\n  return r",
    );
    // mov rax, rdi; mul rsi; xor rax, rdx
    assert_eq!(body(&code, 9), seq(&[&MOV_RAX_RDI, &MUL_RSI, &[0x48, 0x31, 0xd0]]));
}

#[test]
fn a_word_read_before_the_other_multiply_keeps_its_own_instruction() {
    // `h` is read before `l` is computed: computing both at `l` would be
    // too late for `t`.
    let code = func("i64, i64", "i64", "  h = umulhi a, b\n  t = iadd h, a\n  l = imul a, b\n  r = bxor t, l\n  return r");
    assert_eq!(two_operand_imuls(&code), 1, "{code:02x?}");
    assert_eq!(one_operand_muls(&code), 1, "{code:02x?}");
}

#[test]
fn different_operands_do_not_pair() {
    let code = func("i64, i64, i64", "i64", "  l = imul a, b\n  h = umulhi a, c\n  r = bxor l, h\n  return r");
    assert_eq!(two_operand_imuls(&code), 1, "{code:02x?}");
    assert_eq!(one_operand_muls(&code), 1, "{code:02x?}");
}

#[test]
fn a_high_word_alone_and_a_low_word_alone_are_unchanged() {
    let code = func("i64, i64", "i64", "  r = imul a, b\n  return r");
    assert_eq!((two_operand_imuls(&code), one_operand_muls(&code)), (1, 0), "{code:02x?}");
    let code = func("i64, i64", "i64", "  r = umulhi a, b\n  return r");
    assert_eq!((two_operand_imuls(&code), one_operand_muls(&code)), (0, 1), "{code:02x?}");
}

#[test]
fn values_in_rax_and_rdx_survive_the_multiply() {
    // `c` arrives in `rdx` and is read after two products: each `mul`
    // writes `rax` and `rdx`.
    let code = func(
        "i64, i64, i64, i64",
        "i64",
        "  l1 = imul a, b\n  h1 = umulhi a, b\n  l2 = imul c, d\n  h2 = smulhi c, d\n  x = bxor l1, h1\n  y = isub l2, h2\n  \
         z = iadd x, y\n  w = bxor z, c\n  r = iadd w, a\n  return r",
    );
    assert_eq!(two_operand_imuls(&code), 0, "{code:02x?}");
    assert_eq!(one_operand_muls(&code), 2, "{code:02x?}");
    // `c` is moved out of `rdx` before the first multiply.
    let first = code.windows(3).position(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xf7 && matches!(w[2] & 0xf8, 0xe0 | 0xe8)).unwrap();
    let saved = code[..first].windows(2).any(|w| matches!(w, [0x89, modrm] if modrm >> 6 == 3 && (modrm >> 3) & 7 == 2));
    assert!(saved, "{code:02x?}");
}
