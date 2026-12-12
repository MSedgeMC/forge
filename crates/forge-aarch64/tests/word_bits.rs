//! The upper half of 32-bit registers: an `i32` addition or subtraction of
//! 32 bits of a word (`(w >> 32) as u32`, the high lane of a pair of `u32`
//! packed in a `u64`) is the `x` form `add x, x, x, lsr #32`, whose upper
//! half is not zero; the 32-bit shifts and rotates are `w` forms, whose
//! upper half is (but for the `mov` of a rotation by a multiple of 32).

mod common;

use common::narrow::{compile, count};

/// `add x, x, x, lsr #k` / `sub x, x, x, lsr #k`: the amount, if `w` is one.
fn x_lsr(w: u32, sub: bool) -> Option<u32> {
    let base = if sub { 0xcb40_0000 } else { 0x8b40_0000 };
    (w & 0xffe0_0000 == base).then_some((w >> 10) & 63)
}

/// `lsr x, x, #k` (`ubfm x, x, #k, #63`).
fn is_lsr_x(w: u32) -> bool {
    w & 0xffc0_fc00 == 0xd340_fc00
}

/// `mov w, w` (`orr w, wzr, w`): a zero-extension.
fn is_mov_w(w: u32) -> bool {
    w & 0xffe0_ffe0 == 0x2a00_03e0
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], f: impl Fn(u64, u64, u64) -> u64) {
    let jit = common::guards::Jit::new(w);
    let edge = [
        0u64,
        1,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x1234_5678_9abc_def0,
        0xdead_beef_ffff_ffff,
        0xffff_ffff_0000_0001,
        0x8000_0000_8000_0000,
        u64::MAX,
    ];
    for a in edge {
        for b in edge {
            for n in [0u64, 1, 31, 32, 33, 63] {
                assert_eq!(jit.call([a, b, n, 0]), f(a, b, n), "{a:#x} {b:#x} {n}: {w:08x?}");
            }
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: impl Fn(u64, u64, u64) -> u64) {}

/// `uext.i64 (x <op> trunc.i32 (w >> k))` or with the operands swapped,
/// with `x` the low half of the first argument.
fn word_op(op: &str, k: u32, swap: bool) -> String {
    let (p, q) = if swap { ("h", "x") } else { ("x", "h") };
    format!(
        "func @f(i64, i64, i64) -> i64 export {{
block0(a: i64, w: i64, n: i64):
  x = trunc.i32 a
  k = iconst.i64 {k}
  s = ushr w, k
  h = trunc.i32 s
  r = {op} {p}, {q}
  e = uext.i64 r
  return e
}}
"
    )
}

#[test]
fn adding_bits_of_a_word_shifts_them_in_the_x_form() {
    for k in [1, 8, 31, 32, 40, 63] {
        for swap in [false, true] {
            let ir = word_op("iadd", k, swap);
            let w = compile(&ir);
            assert_eq!(w.iter().filter_map(|&w| x_lsr(w, false)).collect::<Vec<_>>(), [k], "{ir}\n{w:08x?}");
            assert_eq!(count(&w, is_lsr_x), 0, "{ir}");
            // Not a `w` result: zero-extended for the `uext`.
            assert_eq!(count(&w, is_mov_w), 1, "{ir}");
            run(&w, |a, b, _| (a as u32).wrapping_add((b >> k) as u32) as u64);
        }
    }
}

#[test]
fn subtracting_bits_of_a_word_shifts_them_in_the_x_form() {
    for k in [1, 32, 47] {
        let ir = word_op("isub", k, false);
        let w = compile(&ir);
        assert_eq!(w.iter().filter_map(|&w| x_lsr(w, true)).collect::<Vec<_>>(), [k], "{ir}\n{w:08x?}");
        assert_eq!(count(&w, is_mov_w), 1, "{ir}");
        run(&w, |a, b, _| (a as u32).wrapping_sub((b >> k) as u32) as u64);
        // Subtracted from: no such form.
        let ir = word_op("isub", k, true);
        let w = compile(&ir);
        assert!(w.iter().all(|&w| x_lsr(w, true).is_none() && x_lsr(w, false).is_none()), "{ir}\n{w:08x?}");
        run(&w, |a, b, _| ((b >> k) as u32).wrapping_sub(a as u32) as u64);
    }
}

#[test]
fn bits_of_a_word_read_twice_stay_shifted_once() {
    let ir = "func @f(i64, i64, i64) -> i64 export {
block0(a: i64, w: i64, n: i64):
  x = trunc.i32 a
  k = iconst.i64 32
  s = ushr w, k
  h = trunc.i32 s
  r = iadd x, h
  t = bxor r, h
  e = uext.i64 t
  return e
}
";
    let w = compile(ir);
    assert!(w.iter().all(|&w| x_lsr(w, false).is_none()), "{w:08x?}");
    run(&w, |a, b, _| ((a as u32).wrapping_add((b >> 32) as u32) ^ (b >> 32) as u32) as u64);
}

/// `uext.i64 (op.i32 x, amount)` with `x` the low half of the first
/// argument and `amount` a constant or the low half of the third one.
fn shift(op: &str, amount: Option<u32>) -> String {
    let amount = match amount {
        Some(k) => format!("  m = iconst.i32 {k}\n"),
        None => "  m = trunc.i32 n\n".to_string(),
    };
    format!(
        "func @f(i64, i64, i64) -> i64 export {{
block0(a: i64, w: i64, n: i64):
  x = trunc.i32 a
{amount}  r = {op} x, m
  e = uext.i64 r
  return e
}}
"
    )
}

#[test]
fn w_shifts_and_rotates_are_zero_extended() {
    type F = fn(u32, u32) -> u32;
    let ops: [(&str, F); 4] = [
        ("ishl", |x, n| x << (n & 31)),
        ("sshr", |x, n| ((x as i32) >> (n & 31)) as u32),
        ("rotl", |x, n| x.rotate_left(n)),
        ("rotr", |x, n| x.rotate_right(n)),
    ];
    for (op, f) in ops {
        for amount in [Some(1), Some(13), Some(31), None] {
            let ir = shift(op, amount);
            let w = compile(&ir);
            assert_eq!(count(&w, is_mov_w), 0, "{ir}\n{w:08x?}");
            run(&w, |a, _, n| f(a as u32, amount.unwrap_or(n as u32)) as u64);
        }
    }
    // A rotation by 32 is the value itself, a `mov` that keeps the upper
    // half of the register.
    for op in ["rotl", "rotr"] {
        let ir = shift(op, Some(32));
        let w = compile(&ir);
        run(&w, |a, _, _| a as u32 as u64);
    }
}
