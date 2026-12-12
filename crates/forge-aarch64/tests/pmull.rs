//! `pmull64` (`vmull_p64`, the carry-less product of two 64-bit lanes):
//! lanes multiplied where they are (`pmull` on the low lanes, `pmull2` on
//! the high ones) rather than moved through general registers, and each
//! product directly followed by the `eor` that takes it. What is emitted,
//! and what the code computes (run on Apple Arm64 against a model).
//!
//! Nothing here emits a multiplication the function did not ask for: the
//! instructions come from calls to `__forge_a64_pmull64`, which exist only
//! in functions compiled with the `aes` target feature.

mod common;

use common::narrow::{compile, count};

const DECL: &str = "decl @__forge_a64_pmull64(i64, i64) -> v128 import nounwind\n";

/// `pmull vd.1q, vn.1d, vm.1d`.
fn is_pmull(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x0ee0_e000
}

/// `pmull2 vd.1q, vn.2d, vm.2d`.
fn is_pmull2(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x4ee0_e000
}

/// `eor vd.16b, vn.16b, vm.16b`.
fn is_eor(w: u32) -> bool {
    w & 0xffe0_fc00 == 0x6e20_1c00
}

/// A 64-bit lane or scalar moved between the register files: `fmov x, d`,
/// `fmov d, x`, `mov x, v.d[i]` (`umov`), `mov v.d[i], x` (`ins`).
fn crosses(w: u32) -> bool {
    w & 0xffff_fc00 == 0x9e66_0000 || w & 0xffff_fc00 == 0x9e67_0000 || w & 0xffef_fc00 == 0x4e08_3c00 || w & 0xffef_fc00 == 0x4e08_1c00
}

fn rd(w: u32) -> u32 {
    w & 31
}

fn rn(w: u32) -> u32 {
    w >> 5 & 31
}

fn rm(w: u32) -> u32 {
    w >> 16 & 31
}

fn clmul(a: u64, b: u64) -> u128 {
    (0..64).filter(|i| b >> i & 1 == 1).fold(0, |r, i| r ^ (a as u128) << i)
}

fn lanes(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

fn inputs() -> Vec<[u128; 3]> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x as u128) << 64 | x.rotate_left(29).wrapping_mul(0xD6E8_FEB8_6659_FD93) as u128
    };
    let mut v = vec![[0, 0, 0], [u128::MAX, u128::MAX, u128::MAX], [1, 1 << 64, 0], [1 << 127 | 1 << 63, u64::MAX as u128, 7]];
    v.extend((0..64).map(|_| [next(), next(), next()]));
    v
}

/// Runs `w` as `f(&a, &k, &b, &mut out)` and returns `out` (Apple Arm64
/// only).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], [a, k, b]: [u128; 3]) -> Option<[u128; 2]> {
    let jit = common::guards::Jit::new(w);
    let (a, k, b) = (a.to_le_bytes(), k.to_le_bytes(), b.to_le_bytes());
    let mut out = [0u8; 32];
    jit.call([a.as_ptr() as u64, k.as_ptr() as u64, b.as_ptr() as u64, out.as_mut_ptr() as u64]);
    Some([u128::from_le_bytes(out[..16].try_into().unwrap()), u128::from_le_bytes(out[16..].try_into().unwrap())])
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: [u128; 3]) -> Option<[u128; 2]> {
    None
}

/// How an operand of the product is given: a lane of the vector at the
/// pointer, or the 64-bit word there.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Src {
    Lane(u8),
    Word,
}

impl Src {
    fn ir(self, name: &str, ptr: &str) -> String {
        match self {
            Src::Lane(l) => format!("  {name}v = load.v128 {ptr}\n  {name} = extractlane.i64x2 {name}v, {l}\n"),
            Src::Word => format!("  {name} = load.i64 {ptr}\n"),
        }
    }

    fn of(self, v: u128) -> u64 {
        match self {
            Src::Lane(l) => lanes(v)[l as usize],
            Src::Word => v as u64,
        }
    }
}

fn product(x: Src, y: Src) -> Vec<u32> {
    compile(&format!(
        "{DECL}func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n{}{}  p = call @__forge_a64_pmull64(x, y)\n  store p, po\n  z = iconst.i64 0\n  return z\n}}\n",
        x.ir("x", "pa"),
        y.ir("y", "pk")
    ))
}

#[test]
fn lanes_are_multiplied_where_they_are() {
    let srcs = [Src::Lane(0), Src::Lane(1), Src::Word];
    for x in srcs {
        for y in srcs {
            let w = product(x, y);
            let (low, high) = (count(&w, is_pmull), count(&w, is_pmull2));
            assert_eq!(low + high, 1, "{x:?} {y:?}: {w:08x?}");
            // Two high lanes are `pmull2`, and so is a high lane with a
            // word (copied to both lanes); the rest is `pmull`.
            let want_high = matches!((x, y), (Src::Lane(1), Src::Lane(1)) | (Src::Lane(1), Src::Word) | (Src::Word, Src::Lane(1)));
            assert_eq!(high == 1, want_high, "{x:?} {y:?}: {w:08x?}");
            // A lane never goes through a general register.
            if x != Src::Word && y != Src::Word {
                assert_eq!(count(&w, crosses), 0, "{x:?} {y:?}: {w:08x?}");
            }
            for [a, k, b] in inputs() {
                if let Some([got, _]) = run(&w, [a, k, b]) {
                    assert_eq!(got, clmul(x.of(a), y.of(k)), "{x:?} {y:?} {a:x} {k:x}: {w:08x?}");
                }
            }
        }
    }
}

#[test]
fn a_lane_with_other_uses_is_still_multiplied_in_place() {
    // The high lanes are stored too: the vectors are multiplied, and the
    // lanes extracted for the stores alone.
    let w = compile(&format!(
        "{DECL}func @f(i64, i64, i64, i64) -> i64 export {{
block0(pa: i64, pk: i64, pb: i64, po: i64):
  a = load.v128 pa
  k = load.v128 pk
  a1 = extractlane.i64x2 a, 1
  k1 = extractlane.i64x2 k, 1
  p = call @__forge_a64_pmull64(a1, k1)
  store p, po
  store a1, po+16
  store k1, po+24
  z = iconst.i64 0
  return z
}}
"
    ));
    assert_eq!((count(&w, is_pmull), count(&w, is_pmull2)), (0, 1), "{w:08x?}");
    for [a, k, b] in inputs() {
        if let Some(got) = run(&w, [a, k, b]) {
            assert_eq!(got, [clmul(lanes(a)[1], lanes(k)[1]), (lanes(a)[1] as u128) | (lanes(k)[1] as u128) << 64], "{a:x} {k:x}: {w:08x?}");
        }
    }
}

#[test]
fn a_lane_extracted_in_another_block_is_multiplied() {
    // The lanes are taken before a branch, the vectors loaded there; one
    // arm multiplies them and the other stores them.
    let w = compile(&format!(
        "{DECL}func @f(i64, i64, i64, i64) -> i64 export {{
block0(pa: i64, pk: i64, pb: i64, po: i64):
  a = load.v128 pa
  k = load.v128 pk
  a1 = extractlane.i64x2 a, 1
  k0 = extractlane.i64x2 k, 0
  c = load.i64 pb
  z = iconst.i64 0
  store z, pa
  store z, pk
  brif c, block1, block2
block1:
  p = call @__forge_a64_pmull64(a1, k0)
  store p, po
  return z
block2:
  store a1, po
  store k0, po+8
  return z
}}
"
    ));
    for [a, k, b] in inputs() {
        // The function clears the low words of its inputs after it read them.
        let run = |b: u128| run(&w, [a, k, b]).map(|out| out[0]);
        if let Some(got) = run(b | 1) {
            assert_eq!(got, clmul(lanes(a)[1], lanes(k)[0]), "{a:x} {k:x}: {w:08x?}");
        }
        if let Some(got) = run(0) {
            assert_eq!(got, (lanes(a)[1] as u128) | (lanes(k)[0] as u128) << 64, "{a:x} {k:x}: {w:08x?}");
        }
    }
}

/// One fold of a CRC: `b ^ (a.lo * k.lo) ^ (a.hi * k.hi)`, with the `eor`s
/// written in `order`.
fn fold(order: &str) -> Vec<u32> {
    compile(&format!(
        "{DECL}func @f(i64, i64, i64, i64) -> i64 export {{
block0(pa: i64, pk: i64, pb: i64, po: i64):
  a = load.v128 pa
  k = load.v128 pk
  b = load.v128 pb
  a0 = extractlane.i64x2 a, 0
  k0 = extractlane.i64x2 k, 0
  a1 = extractlane.i64x2 a, 1
  k1 = extractlane.i64x2 k, 1
  lo = call @__forge_a64_pmull64(a0, k0)
  hi = call @__forge_a64_pmull64(a1, k1)
{order}  store r, po
  z = iconst.i64 0
  return z
}}
"
    ))
}

#[test]
fn each_product_is_followed_by_the_eor_that_overwrites_it() {
    for order in [
        "  x = vbxor.i64x2 lo, hi\n  r = vbxor.i64x2 x, b\n",
        "  x = vbxor.i64x2 lo, hi\n  r = vbxor.i8x16 b, x\n",
        "  x = vbxor.i64x2 b, lo\n  r = vbxor.i64x2 x, hi\n",
        "  x = vbxor.i64x2 hi, b\n  r = vbxor.i64x2 lo, x\n",
    ] {
        let w = fold(order);
        assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor), count(&w, crosses)), (1, 1, 2, 0), "{order}{w:08x?}");
        for (i, &m) in w.iter().enumerate() {
            if is_pmull(m) || is_pmull2(m) {
                let e = w[i + 1];
                assert!(is_eor(e) && rd(e) == rd(m) && (rn(e) == rd(m) || rm(e) == rd(m)), "{order}{w:08x?}");
            }
        }
        for [a, k, b] in inputs() {
            if let Some([got, _]) = run(&w, [a, k, b]) {
                assert_eq!(got, b ^ clmul(lanes(a)[0], lanes(k)[0]) ^ clmul(lanes(a)[1], lanes(k)[1]), "{order}{a:x} {k:x} {b:x}: {w:08x?}");
            }
        }
    }
}

#[test]
fn products_alone_and_products_with_other_uses_are_summed_too() {
    // Two products and nothing else: the second takes the first. A product
    // that is stored as well is an operand like any other.
    for (body, eors, pairs) in [
        ("  r = vbxor.i64x2 lo, hi\n", 1, 1),
        ("  x = vbxor.i64x2 lo, b\n  r = vbxor.i64x2 x, hi\n  store lo, po+16\n", 2, 1),
        ("  x = vbxor.i64x2 lo, hi\n  r = vbxor.i64x2 x, b\n  store x, po+16\n", 2, 1),
    ] {
        let w = fold(body);
        assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor)), (1, 1, eors), "{body}{w:08x?}");
        let fused = w.windows(2).filter(|p| (is_pmull(p[0]) || is_pmull2(p[0])) && is_eor(p[1]) && rd(p[1]) == rd(p[0])).count();
        assert_eq!(fused, pairs, "{body}{w:08x?}");
        for [a, k, b] in inputs() {
            if let Some([got, also]) = run(&w, [a, k, b]) {
                let (lo, hi) = (clmul(lanes(a)[0], lanes(k)[0]), clmul(lanes(a)[1], lanes(k)[1]));
                let (want, stored) = match eors {
                    1 => (lo ^ hi, 0),
                    _ if body.contains("store lo") => (lo ^ hi ^ b, lo),
                    _ => (lo ^ hi ^ b, lo ^ hi),
                };
                assert_eq!((got, also), (want, stored), "{body}{a:x} {k:x} {b:x}: {w:08x?}");
            }
        }
    }
}

#[test]
fn no_multiplication_without_the_intrinsic() {
    // The same lanes and `eor`s in a function that has no `pmull64` call (a
    // function compiled without the `aes` feature cannot have one): plain
    // `eor`s, and no instruction of the extension.
    let w = compile(
        "func @f(i64, i64, i64, i64) -> i64 export {
block0(pa: i64, pk: i64, pb: i64, po: i64):
  a = load.v128 pa
  k = load.v128 pk
  b = load.v128 pb
  a1 = extractlane.i64x2 a, 1
  k1 = extractlane.i64x2 k, 1
  m = imul a1, k1
  s = splat.i64x2 m
  x = vbxor.i64x2 a, k
  y = vbxor.i64x2 x, b
  r = vbxor.i64x2 y, s
  store r, po
  z = iconst.i64 0
  return z
}
",
    );
    assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor)), (0, 0, 3), "{w:08x?}");
    // Nor any other instruction of the AES, SHA or CRC32 extensions.
    let crypto = |w: u32| w & 0xff3e_0c00 == 0x4e28_0800 || w & 0xff20_8c00 == 0x5e00_0000 || w & 0xff3e_0c00 == 0x5e28_0800 || w & 0xff00_0000 == 0xce00_0000 || w & 0x7fe0_e000 == 0x1ac0_4000;
    assert_eq!(count(&w, crypto), 0, "{w:08x?}");
    for [a, k, b] in inputs() {
        if let Some([got, _]) = run(&w, [a, k, b]) {
            let m = lanes(a)[1].wrapping_mul(lanes(k)[1]) as u128;
            assert_eq!(got, a ^ k ^ b ^ (m | m << 64), "{a:x} {k:x} {b:x}: {w:08x?}");
        }
    }
}
