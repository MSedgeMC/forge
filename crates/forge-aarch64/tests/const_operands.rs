//! Constants behind an extension as instruction operands: unoptimized code
//! widens every constant shift and rotate amount (`uext.i64 (iconst.i32
//! 13)`).

mod common;

use common::narrow::{compile, count};

/// `lslv` / `lsrv` / `asrv` / `rorv` (shift by a register).
fn is_var_shift(w: u32) -> bool {
    w & 0x7fe0_f000 == 0x1ac0_2000
}

/// `neg` (`sub` of a shifted register from the zero register).
fn is_neg(w: u32) -> bool {
    w & 0x7f20_03e0 == 0x4b00_03e0
}

/// `ror #k` (`extr` of a register with itself), 64-bit (`sf` = `N` = 1).
fn is_ror_imm(w: u32) -> bool {
    w & 0xffe0_0000 == 0x93c0_0000 && (w >> 16) & 31 == (w >> 5) & 31
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], cases: impl IntoIterator<Item = ([u64; 4], u64)>) {
    let jit = common::guards::Jit::new(w);
    for (args, want) in cases {
        assert_eq!(jit.call(args), want, "{args:x?}: {w:08x?}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: impl IntoIterator<Item = ([u64; 4], u64)>) {}

const X64: [u64; 6] = [0, 1, 0x8000_0000_0000_0000, 0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, u64::MAX];

#[test]
fn widened_constant_amounts_shift_and_rotate_by_an_immediate() {
    type Model = fn(u64, u32) -> u64;
    let ops: [(&str, Model); 5] = [
        ("rotl", |x, k| x.rotate_left(k)),
        ("rotr", |x, k| x.rotate_right(k)),
        ("ishl", |x, k| x << k),
        ("ushr", |x, k| x >> k),
        ("sshr", |x, k| ((x as i64) >> k) as u64),
    ];
    for (op, model) in ops {
        for k in [1u32, 13, 32, 63, 64, 77] {
            for ext in ["uext", "sext"] {
                let src = format!(
                    "func @f(i64) -> i64 export {{
block0(x: i64):
  c = iconst.i32 {k}
  n = {ext}.i64 c
  r = {op} x, n
  return r
}}"
                );
                let w = compile(&src);
                assert_eq!(count(&w, is_var_shift), 0, "{src}\n{w:08x?}");
                assert_eq!(count(&w, is_neg), 0, "{src}\n{w:08x?}");
                if op.starts_with("rot") && k % 64 != 0 {
                    assert_eq!(count(&w, is_ror_imm), 1, "{src}\n{w:08x?}");
                }
                run(&w, X64.map(|x| ([x, 0, 0, 0], model(x, k % 64))));
            }
        }
    }
    // A 32-bit rotate of a byte constant (its register's upper bits are
    // undefined; the caller reads the low 32).
    for k in [3u32, 31, 35] {
        let src = format!(
            "func @f(i32) -> i32 export {{
block0(x: i32):
  c = iconst.i8 {k}
  n = uext.i32 c
  r = rotl x, n
  return r
}}"
        );
        let w = compile(&src);
        assert_eq!(count(&w, is_var_shift), 0, "{src}\n{w:08x?}");
        let jit_cases = X64.map(|x| ([x, 0, 0, 0], u64::from((x as u32).rotate_left(k % 32))));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = common::guards::Jit::new(&w);
            for (args, want) in jit_cases {
                assert_eq!(jit.call(args) & 0xffff_ffff, want, "{args:x?}: {w:08x?}");
            }
        }
        let _ = jit_cases;
    }
}

#[test]
fn extended_constants_keep_their_extension() {
    // `sext` of -5 is -5 (a `sub #5`); `uext` of -1 is 2^32 - 1, not -1.
    type Case = (&'static str, &'static str, fn(u64) -> u64);
    let cases: [Case; 5] = [
        ("iadd", "c = iconst.i32 -5\n  n = sext.i64 c", |x| x.wrapping_sub(5)),
        ("iadd", "c = iconst.i32 -1\n  n = uext.i64 c", |x| x.wrapping_add(0xffff_ffff)),
        ("band", "c = iconst.i8 -16\n  n = sext.i64 c", |x| x & !15),
        ("band", "c = iconst.i8 -16\n  n = uext.i64 c", |x| x & 0xf0),
        ("isub", "c = iconst.i16 -32768\n  n = sext.i64 c", |x| x.wrapping_add(32768)),
    ];
    for (op, def, model) in cases {
        let src = format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n  {def}\n  r = {op} x, n\n  return r\n}}");
        let w = compile(&src);
        assert!(w.len() <= 3, "{src}\n{w:08x?}");
        run(&w, X64.map(|x| ([x, 0, 0, 0], model(x))));
    }
}

#[test]
fn narrow_band_with_sext_constant_clears_upper_bits() {
    for k in [-91i8, -86, -61] {
        let mask = (k as i16) as u16 as u64;
        let direct = format!(
            "func @f(i64) -> i64 export {{
block0(p: i64):
  x = trunc.i16 p
  c = iconst.i8 {k}
  n = sext.i16 c
  r = band x, n
  out = uext.i64 r
  return out
}}"
        );
        let w = compile(&direct);
        run(&w, X64.map(|p| ([p, 0, 0, 0], (p & 0xffff) & mask)));

        let via_param = format!(
            "func @f(i64) -> i64 export {{
block0(p: i64):
  x = trunc.i16 p
  c = iconst.i8 {k}
  n = sext.i16 c
  r = band x, n
  jump block1(r)
block1(y: i16):
  out = uext.i64 y
  return out
}}"
        );
        let w = compile(&via_param);
        run(&w, X64.map(|p| ([p, 0, 0, 0], (p & 0xffff) & mask)));
    }
}
