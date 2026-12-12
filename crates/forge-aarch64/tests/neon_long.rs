//! Long NEON arithmetic selected from generic vector IR: `umull`/`smull` and
//! `umlal`/`smlal` for a multiply of extended half-width lanes (what the
//! `vmull`/`vmlal` intrinsics become), and `uaddlp`/`uadalp`/`udot` with
//! their signed forms for the pairwise widening adds the loop vectorizer
//! sums narrow elements with.

mod common;

use common::guards::{RET, emit};
use forge_aarch64::abi::Platform;
use forge_aarch64::encode::*;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_aarch64::regs::vr;
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn lower(src: &str, dotprod: bool) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod, fp16: true, x18: false, cur_block: 0 }.run().unwrap();
    std::mem::take(&mut c.insts)
}

/// The machine code of the one function of `src`.
fn compile(src: &str) -> Vec<u32> {
    let m = parse_module(src).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let code = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code;
    code.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn accums(v: &[MInst]) -> Vec<(VecAccOp, u8, bool)> {
    v.iter().filter_map(|i| if let MInst::VecAccum { op, size, hi, .. } = *i { Some((op, size, hi)) } else { None }).collect()
}

fn mulls(v: &[MInst]) -> Vec<(bool, u8, bool)> {
    v.iter().filter_map(|i| if let MInst::VecMull { signed, size, hi, .. } = *i { Some((signed, size, hi)) } else { None }).collect()
}

fn pairs(v: &[MInst]) -> Vec<(VecOp2, u8)> {
    v.iter().filter_map(|i| if let MInst::VecRR { op: op @ (VecOp2::Uaddlp | VecOp2::Saddlp), size, .. } = *i { Some((op, size)) } else { None }).collect()
}

/// A full-width multiply or add of `size` lanes: what the generic lowering leaves.
fn generic(v: &[MInst], size: u8) -> usize {
    v.iter().filter(|i| matches!(**i, MInst::VecRRR { op: VecOp3::Mul | VecOp3::Add, size: s, .. } if s == size)).count()
}

/// One stripe of XXH3: `vmlal_u32` and `vmlal_high_u32` of the even and odd
/// words of two vectors, onto the swapped halves of the input.
const STRIPE: &str = "func @stripe(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = load.v128 notrap v1
  v4 = load.v128 notrap v1+16
  v5 = load.v128 notrap v2
  v6 = load.v128 notrap v2+16
  v7 = shuffle v3, v3, [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
  v8 = shuffle v4, v4, [8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]
  v9 = vbxor.i64x2 v3, v5
  v10 = vbxor.i64x2 v4, v6
  v11 = shuffle v9, v10, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  v12 = shuffle v9, v10, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]
  v13 = extractlane.f64x2 v11, 0
  v14 = extractlane.f64x2 v12, 0
  v15 = splat.f64x2 v13
  v16 = vconst 0x0, 0x0
  v17 = shuffle v15, v16, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  v18 = splat.f64x2 v14
  v19 = shuffle v18, v16, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  v20 = vimul.i64x2 v17, v19
  v21 = viadd.i64x2 v7, v20
  v22 = extractlane.f64x2 v11, 1
  v23 = extractlane.f64x2 v12, 1
  v24 = splat.f64x2 v22
  v25 = shuffle v24, v16, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  v26 = splat.f64x2 v23
  v27 = shuffle v26, v16, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  v28 = vimul.i64x2 v25, v27
  v29 = viadd.i64x2 v8, v28
  v30 = load.v128 notrap v0
  v31 = viadd.i64x2 v30, v21
  store notrap v31, v0
  v32 = load.v128 notrap v0+16
  v33 = viadd.i64x2 v32, v29
  store notrap v33, v0+16
  return
}";

#[test]
fn a_stripe_of_xxh3_multiplies_with_umlal_and_umlal2() {
    let v = lower(STRIPE, true);
    assert_eq!(accums(&v), [(VecAccOp::Umlal, 2, false), (VecAccOp::Umlal, 2, true)], "{v:?}");
    // No lane leaves the vector registers, and nothing is multiplied in 64-bit lanes.
    assert!(!v.iter().any(|i| matches!(i, MInst::VecInsGpr { .. })) && generic(&v, 3) == 2, "{v:?}");
    let code = compile(STRIPE);
    let is = |w: u32, enc: u32| w & 0xffe0_fc00 == enc & 0xffe0_fc00;
    assert_eq!(code.iter().filter(|&&w| is(w, enc_vec_mlal(false, 2, false, 0, 0, 0))).count(), 1, "{code:x?}");
    assert_eq!(code.iter().filter(|&&w| is(w, enc_vec_mlal(false, 2, true, 0, 0, 0))).count(), 1, "{code:x?}");
}

#[test]
fn multiplies_of_extended_halves_are_long_multiplies() {
    // `vmlal_s32`: the low words of two vectors, sign-extended by a shift.
    let signed = "func @f(f64, f64, v128) -> v128 export {
block0(v0: f64, v1: f64, v2: v128):
  v3 = splat.f64x2 v0
  v4 = shuffle v3, v3, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]
  v5 = vconst 0x20, 0x20
  v6 = vsshr.i64x2 v4, v5
  v7 = splat.f64x2 v1
  v8 = shuffle v7, v7, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]
  v9 = vsshr.i64x2 v8, v5
  v10 = vimul.i64x2 v6, v9
  v11 = viadd.i64x2 v2, v10
  return v11
}";
    let v = lower(signed, true);
    assert_eq!((accums(&v), generic(&v, 3)), (vec![(VecAccOp::Smlal, 2, false)], 0), "{v:?}");
    // Without the add: `smull`.
    let v = lower(&signed.replace("  v11 = viadd.i64x2 v2, v10\n  return v11", "  return v10"), true);
    assert_eq!((mulls(&v), accums(&v)), (vec![(true, 2, false)], vec![]), "{v:?}");
    // A sign-extended and a zero-extended operand are no long multiply.
    let mixed = signed.replace("v9 = vsshr.i64x2 v8, v5", "v9 = vushr.i64x2 v8, v5");
    let v = lower(&mixed, true);
    assert_eq!((mulls(&v), accums(&v)), (vec![], vec![]), "{v:?}");

    // `vmull_high_u16`: the high halves, 16-bit lanes zero-extended by a shuffle with zero.
    let high = "func @f(v128, v128) -> v128 export {
block0(v0: v128, v1: v128):
  v2 = extractlane.f64x2 v0, 1
  v3 = extractlane.f64x2 v1, 1
  v4 = splat.f64x2 v2
  v5 = vconst 0x0, 0x0
  v6 = shuffle v4, v5, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  v7 = splat.f64x2 v3
  v8 = shuffle v7, v5, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  v9 = vimul.i32x4 v6, v8
  return v9
}";
    let v = lower(high, true);
    assert_eq!(mulls(&v), [(false, 1, true)], "{v:?}");
    // A low and a high half: still one `umull`, of the halves brought together.
    let v = lower(&high.replace("v3 = extractlane.f64x2 v1, 1", "v3 = extractlane.f64x2 v1, 0"), true);
    assert_eq!(mulls(&v), [(false, 1, false)], "{v:?}");
    // Lanes with their high halves kept are multiplied in full.
    let full = high.replace("v6 = shuffle v4, v5, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]", "v6 = shuffle v4, v5, [0, 1, 2, 3, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]");
    assert_ne!(full, high);
    let v = lower(&full, true);
    assert_eq!((mulls(&v), generic(&v, 2)), (vec![], 1), "{v:?}");

    // The scramble of XXH3: the low words of 64-bit lanes by a constant that fits them.
    let by_const = "func @f(v128, v128) -> v128 export {
block0(v0: v128, v1: v128):
  v2 = shuffle v0, v0, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]
  v3 = vconst 0x0, 0x0
  v4 = shuffle v2, v3, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  v5 = vconst 0x9e3779b1, 0x9e3779b1
  v6 = vimul.i64x2 v4, v5
  v7 = viadd.i64x2 v1, v6
  return v7
}";
    let v = lower(by_const, true);
    assert_eq!((accums(&v), generic(&v, 3)), (vec![(VecAccOp::Umlal, 2, false)], 0), "{v:?}");
    // A constant of more than 32 bits is not a zero-extended word.
    let v = lower(&by_const.replace("0x9e3779b1, 0x9e3779b1", "0x19e3779b1, 0x9e3779b1"), true);
    assert_eq!(accums(&v), [], "{v:?}");
}

/// `acc + pairs(t)` with `pairs` the widening add of the lanes of `t` two by
/// two, `levels` times from lanes of `from` bits, as the loop vectorizer
/// spells it: masks and logical shifts, or shifts left and arithmetic shifts.
fn pairwise(from: u32, levels: u32, signed: bool, accumulate: bool) -> String {
    let mut body = String::new();
    let (mut w, mut t) = (from, "t".to_string());
    for l in 0..levels {
        let shape = format!("i{}x{}", 2 * w, 128 / (2 * w));
        let splat = |x: u64| (0..64 / (2 * w)).fold(0u64, |a, k| a | x << (k * 2 * w));
        body += &format!("  by{l} = vconst {0:#x}, {0:#x}\n", splat(w as u64));
        if signed {
            body += &format!("  up{l} = vishl.{shape} {t}, by{l}\n  even{l} = vsshr.{shape} up{l}, by{l}\n  odd{l} = vsshr.{shape} {t}, by{l}\n");
        } else {
            body += &format!("  low{l} = vconst {0:#x}, {0:#x}\n  even{l} = vband.{shape} {t}, low{l}\n  odd{l} = vushr.{shape} {t}, by{l}\n", splat((1 << w) - 1));
        }
        body += &format!("  sum{l} = viadd.{shape} even{l}, odd{l}\n");
        (w, t) = (2 * w, format!("sum{l}"));
    }
    if accumulate {
        body += &format!("  r = viadd.i{w}x{} acc, {t}\n  return r\n", 128 / w);
    } else {
        body += &format!("  return {t}\n");
    }
    format!("func @f(v128, v128) -> v128 export {{\nblock0(acc: v128, t: v128):\n{body}}}\n")
}

#[test]
fn pairwise_widening_adds_are_addlp_and_adalp() {
    for signed in [false, true] {
        let (addlp, adalp, dot) = if signed { (VecOp2::Saddlp, VecAccOp::Sadalp, VecAccOp::Sdot) } else { (VecOp2::Uaddlp, VecAccOp::Uadalp, VecAccOp::Udot) };
        for (from, size) in [(8, 0u8), (16, 1), (32, 2)] {
            // One level: `addlp`, or `adalp` onto the accumulator.
            let v = lower(&pairwise(from, 1, signed, false), true);
            assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, size)], vec![]), "{from} {signed} {v:?}");
            let v = lower(&pairwise(from, 1, signed, true), true);
            assert_eq!((pairs(&v), accums(&v)), (vec![], vec![(adalp, size, false)]), "{from} {signed} {v:?}");
            assert_eq!(generic(&v, size + 1), 0, "{v:?}");
        }
        // Two levels: `addlp` then `adalp`; from bytes to words, one `dot` by ones where the CPU has it.
        for (from, size) in [(8, 0u8), (16, 1)] {
            let two = pairwise(from, 2, signed, true);
            let v = lower(&two, false);
            assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, size)], vec![(adalp, size + 1, false)]), "{from} {signed} {v:?}");
            let v = lower(&two, true);
            if from == 8 {
                assert_eq!((pairs(&v), accums(&v)), (vec![], vec![(dot, 0, false)]), "{signed} {v:?}");
            } else {
                assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, size)], vec![(adalp, size + 1, false)]), "{signed} {v:?}");
            }
        }
        // Three levels, bytes to 64-bit lanes.
        let v = lower(&pairwise(8, 3, signed, true), false);
        assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, 0), (addlp, 1)], vec![(adalp, 2, false)]), "{signed} {v:?}");
    }
}

#[test]
fn only_the_two_halves_of_one_vector_are_a_pairwise_add() {
    let none = |src: &str| {
        let v = lower(src, true);
        assert_eq!((pairs(&v), accums(&v)), (vec![], vec![]), "{src}\n{v:?}");
    };
    let unsigned = pairwise(8, 1, false, true);
    // The odd lanes of another vector.
    none(&unsigned.replace("odd0 = vushr.i16x8 t, by0", "odd0 = vushr.i16x8 acc, by0"));
    // A mask that is not the low half, a shift that is not by the half.
    none(&unsigned.replace("low0 = vconst 0xff00ff00ff00ff, 0xff00ff00ff00ff", "low0 = vconst 0x7f00ff00ff00ff, 0xff00ff00ff00ff"));
    none(&unsigned.replace("by0 = vconst 0x8000800080008, 0x8000800080008", "by0 = vconst 0x8000800080007, 0x8000800080008"));
    // The even lanes sign-extended, the odd ones zero-extended.
    let signed = pairwise(16, 1, true, true);
    none(&signed.replace("odd0 = vsshr.i32x4 t, by0", "odd0 = vushr.i32x4 t, by0"));
    // A sum of pairs read twice is kept: `addlp`, and an add for each use.
    let twice = unsigned.replace("  r = viadd.i16x8 acc, sum0\n", "  q = viadd.i16x8 acc, sum0\n  r = vbxor.i16x8 q, sum0\n");
    assert_ne!(twice, unsigned);
    let v = lower(&twice, true);
    assert_eq!((pairs(&v), accums(&v)), (vec![(VecOp2::Uaddlp, 0)], vec![]), "{v:?}");
}

#[test]
fn accumulating_ops_keep_their_operands_when_registers_are_shared() {
    use VecAccOp::*;
    let words = |i: MInst| {
        let code = emit(&[&[i, RET]]);
        code[..code.len() - 1].to_vec()
    };
    let acc = |op, size, hi, rd: u8, acc: u8, rn: u8, rm: u8| MInst::VecAccum { op, size, hi, rd: vr(rd), acc: vr(acc), rn: vr(rn), rm: vr(rm) };
    // The result in the accumulator's register: the one instruction.
    assert_eq!(words(acc(Umlal, 2, true, 1, 1, 2, 3)), [enc_vec_mlal(false, 2, true, 1, 2, 3)]);
    assert_eq!(words(acc(Sadalp, 1, false, 1, 1, 2, 2)), [enc_vec_adalp(true, 1, 1, 2)]);
    assert_eq!(words(acc(Udot, 0, false, 1, 1, 2, 3)), [enc_vec_dot(false, 1, 2, 3)]);
    // In a register of its own: the accumulator is copied first.
    assert_eq!(words(acc(Smlal, 0, false, 4, 1, 2, 3)), [enc_vmov16b(4, 1), enc_vec_mlal(true, 0, false, 4, 2, 3)]);
    assert_eq!(words(acc(Uadalp, 2, false, 4, 1, 2, 2)), [enc_vmov16b(4, 1), enc_vec_adalp(false, 2, 4, 2)]);
    // In an operand's register: the long result apart, then the accumulator added.
    assert_eq!(words(acc(Umlal, 1, false, 2, 1, 2, 3)), [enc_vec_mull(false, 1, false, 2, 2, 3), enc_vec_rrr(VecOp3::Add, 2, 2, 2, 1)]);
    assert_eq!(words(acc(Smlal, 2, true, 3, 1, 2, 3)), [enc_vec_mull(true, 2, true, 3, 2, 3), enc_vec_rrr(VecOp3::Add, 3, 3, 3, 1)]);
    assert_eq!(words(acc(Uadalp, 0, false, 2, 1, 2, 2)), [enc_vec_rr(VecOp2::Uaddlp, 0, 2, 2), enc_vec_rrr(VecOp3::Add, 1, 2, 2, 1)]);
    assert_eq!(
        words(acc(Sdot, 0, false, 2, 1, 2, 3)),
        [enc_vec_rr(VecOp2::Saddlp, 0, 2, 2), enc_vec_rr(VecOp2::Saddlp, 1, 2, 2), enc_vec_rrr(VecOp3::Add, 2, 2, 2, 1)]
    );
    // The register of the ones of a `dot` is free to take the result.
    assert_eq!(
        words(acc(Udot, 0, false, 3, 1, 2, 3)),
        [enc_vec_rr(VecOp2::Uaddlp, 0, 3, 2), enc_vec_rr(VecOp2::Uaddlp, 1, 3, 3), enc_vec_rrr(VecOp3::Add, 2, 3, 3, 1)]
    );
}
