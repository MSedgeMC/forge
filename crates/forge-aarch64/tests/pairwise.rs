//! Pairwise NEON arithmetic (`addp`, `umaxp`/`uminp`/`smaxp`/`sminp`,
//! `faddp`) selected for a lane-wise operation of the even and the odd
//! lanes of two vectors: what the `vpaddq`/`vpmaxq` intrinsics become
//! (`memchr`'s `vpmaxq_u8(v, v)` reduction of a 64-byte block).

mod common;

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn lower(src: &str) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    std::mem::take(&mut c.insts)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn compile(src: &str) -> Vec<u32> {
    let m = parse_module(src).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(cf.relocs.is_empty());
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// The pairwise operations (with their lane size) of `v`.
fn pairwise(v: &[MInst]) -> Vec<(VecOp3, u8)> {
    v.iter()
        .filter_map(|i| match *i {
            MInst::VecRRR { op: op @ (VecOp3::Addp | VecOp3::Umaxp | VecOp3::Uminp | VecOp3::Smaxp | VecOp3::Sminp | VecOp3::Faddp), size, .. } => {
                Some((op, size))
            }
            _ => None,
        })
        .collect()
}

/// The shuffle indices of the even (`odd` = 0) or odd (1) lanes of `x:y`
/// for lanes of `lb` bytes.
fn lanes(lb: usize, odd: usize) -> String {
    let idx: Vec<String> = (0..16).map(|k| ((2 * (k / lb) + odd) * lb + k % lb).to_string()).collect();
    idx.join(", ")
}

/// Them with a single source (`x:x`, as the shuffle canonicalization leaves
/// them): byte `16 + n` read as byte `n` of the first operand.
fn lanes_single(lb: usize, odd: usize) -> String {
    let idx: Vec<String> = (0..16).map(|k| (((2 * (k / lb) + odd) * lb + k % lb) % 16).to_string()).collect();
    idx.join(", ")
}

/// `out = op(shuffle(x, y, first), shuffle(x, y, second))` with `x` and `y`
/// loaded from the first two arguments.
fn func(op: &str, shape: &str, first: &str, second: &str, y_is_x: bool, extra: &str) -> String {
    let y = if y_is_x { "x" } else { "y" };
    format!(
        "func @f(i64, i64, i64) export {{
block0(p: i64, q: i64, o: i64):
  x = load.v128 notrap p
  y = load.v128 notrap q
  a = shuffle x, {y}, [{first}]
  b = shuffle x, {y}, [{second}]
  r = v{op}.{shape} a, b
  store r, o
{extra}  return
}}
"
    )
}

#[derive(Clone, Copy)]
enum Ty {
    U(usize),
    S(usize),
    F32,
    F64,
}

impl Ty {
    fn bytes(self) -> usize {
        match self {
            Ty::U(b) | Ty::S(b) => b,
            Ty::F32 => 4,
            Ty::F64 => 8,
        }
    }
}

/// Lane `i` of `v` (`lb` bytes) as the bits of a `u64`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn lane(v: &[u8], lb: usize, i: usize) -> u64 {
    let mut b = [0u8; 8];
    b[..lb].copy_from_slice(&v[i * lb..(i + 1) * lb]);
    u64::from_le_bytes(b)
}

/// What a pairwise `op` of `x` and `y` computes: lane `i` is `op` of lanes
/// `2i` and `2i + 1` of `x:y`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn reference(op: &str, ty: Ty, x: &[u8; 16], y: &[u8; 16]) -> [u8; 16] {
    let lb = ty.bytes();
    let xy = [x.as_slice(), y.as_slice()].concat();
    let mut out = [0u8; 16];
    let bits = 8 * lb as u32;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let sext = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
    for i in 0..16 / lb {
        let (a, b) = (lane(&xy, lb, 2 * i), lane(&xy, lb, 2 * i + 1));
        let r = match (op, ty) {
            ("iadd", _) => a.wrapping_add(b) & mask,
            ("umax", _) => a.max(b),
            ("umin", _) => a.min(b),
            ("smax", _) => sext(a).max(sext(b)) as u64 & mask,
            ("smin", _) => sext(a).min(sext(b)) as u64 & mask,
            ("fadd", Ty::F32) => (f32::from_bits(a as u32) + f32::from_bits(b as u32)).to_bits() as u64,
            ("fadd", Ty::F64) => (f64::from_bits(a) + f64::from_bits(b)).to_bits(),
            _ => unreachable!(),
        };
        out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
    }
    out
}

/// Inputs: a fixed pattern of bytes around the signed and unsigned edges,
/// or of floats (no NaN: a pairwise and a lane-wise add pick the same one).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn inputs(ty: Ty, seed: u64) -> [u8; 16] {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut v = [0u8; 16];
    match ty {
        Ty::F32 => {
            for c in v.chunks_mut(4) {
                let f = (next() % 2001) as f32 * 0.375 - 300.0;
                c.copy_from_slice(&f.to_le_bytes());
            }
        }
        Ty::F64 => {
            for c in v.chunks_mut(8) {
                let f = (next() % 20001) as f64 * 0.0625 - 600.0;
                c.copy_from_slice(&f.to_le_bytes());
            }
        }
        _ => {
            let edge = [0x00u8, 0x01, 0x7f, 0x80, 0x81, 0xfe, 0xff];
            for b in &mut v {
                let r = next();
                *b = if r & 3 == 0 { edge[(r >> 8) as usize % edge.len()] } else { (r >> 16) as u8 };
            }
        }
    }
    v
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(src: &str, op: &str, ty: Ty, y_is_x: bool) {
    let w = compile(src);
    let jit = common::guards::Jit::new(&w);
    for seed in 0..64 {
        let x = inputs(ty, seed);
        let y = if y_is_x { x } else { inputs(ty, seed + 1000) };
        let mut out = [0u8; 32];
        jit.call([x.as_ptr() as u64, y.as_ptr() as u64, out.as_mut_ptr() as u64, 0]);
        assert_eq!(out[..16], reference(op, ty, &x, &y), "{x:02x?} {y:02x?}\n{src}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &str, _: &str, _: Ty, _: bool) {}

const CASES: &[(&str, &str, Ty, Option<VecOp3>)] = &[
    ("iadd", "i8x16", Ty::U(1), Some(VecOp3::Addp)),
    ("iadd", "i16x8", Ty::U(2), Some(VecOp3::Addp)),
    ("iadd", "i32x4", Ty::U(4), Some(VecOp3::Addp)),
    ("iadd", "i64x2", Ty::U(8), Some(VecOp3::Addp)),
    ("umax", "i8x16", Ty::U(1), Some(VecOp3::Umaxp)),
    ("umax", "i32x4", Ty::U(4), Some(VecOp3::Umaxp)),
    ("umin", "i16x8", Ty::U(2), Some(VecOp3::Uminp)),
    ("smax", "i16x8", Ty::S(2), Some(VecOp3::Smaxp)),
    ("smin", "i8x16", Ty::S(1), Some(VecOp3::Sminp)),
    ("smin", "i32x4", Ty::S(4), Some(VecOp3::Sminp)),
    ("fadd", "f32x4", Ty::F32, Some(VecOp3::Faddp)),
    ("fadd", "f64x2", Ty::F64, Some(VecOp3::Faddp)),
    // No 64-bit lanes for the pairwise minimum and maximum.
    ("umax", "i64x2", Ty::U(8), None),
    ("smin", "i64x2", Ty::S(8), None),
];

#[test]
fn even_and_odd_lanes_of_two_vectors_are_one_pairwise_instruction() {
    for &(op, shape, ty, want) in CASES {
        let lb = ty.bytes();
        let src = func(op, shape, &lanes(lb, 0), &lanes(lb, 1), false, "");
        let size = lb.trailing_zeros() as u8;
        assert_eq!(pairwise(&lower(&src)), want.map(|o| (o, size)).into_iter().collect::<Vec<_>>(), "{src}");
        run(&src, op, ty, false);
    }
}

#[test]
fn odd_lanes_first_commute_for_integers_only() {
    for &(op, shape, ty, want) in CASES {
        let lb = ty.bytes();
        let src = func(op, shape, &lanes(lb, 1), &lanes(lb, 0), false, "");
        let size = lb.trailing_zeros() as u8;
        // `faddp` adds the even lane to the odd one: `odd + even` stays a
        // lane-wise add (the same sum but for the NaN it propagates).
        let want = want.filter(|&o| o != VecOp3::Faddp);
        assert_eq!(pairwise(&lower(&src)), want.map(|o| (o, size)).into_iter().collect::<Vec<_>>(), "{src}");
        run(&src, op, ty, false);
    }
}

#[test]
fn one_vector_with_itself_as_the_canonical_shuffle_leaves_it() {
    // `vpmaxq_u8(v, v)`: `umaxp v.16b, v.16b, v.16b`.
    for &(op, shape, ty, want) in CASES {
        let lb = ty.bytes();
        for single in [false, true] {
            let (e, o) = if single { (lanes_single(lb, 0), lanes_single(lb, 1)) } else { (lanes(lb, 0), lanes(lb, 1)) };
            let src = func(op, shape, &e, &o, true, "");
            let size = lb.trailing_zeros() as u8;
            assert_eq!(pairwise(&lower(&src)), want.map(|o| (o, size)).into_iter().collect::<Vec<_>>(), "{src}");
            run(&src, op, ty, true);
        }
    }
}

#[test]
fn other_lane_choices_or_shared_shuffles_stay_lane_wise() {
    let lb = 1;
    let (even, odd) = (lanes(lb, 0), lanes(lb, 1));
    // The low and the high half of each pair of lanes, the even lanes
    // twice, and the odd lanes of `y:x`.
    let swapped: Vec<String> = (0..16).map(|k| ((2 * k + 1 + 16) % 32).to_string()).collect();
    let halves = "0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23";
    let highs = "8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31";
    for (first, second) in [(halves, highs), (even.as_str(), even.as_str()), (even.as_str(), &swapped.join(", "))] {
        let src = func("iadd", "i8x16", first, second, false, "");
        assert_eq!(pairwise(&lower(&src)), vec![], "{src}");
    }
    // A shuffle also stored: kept, and the add reads it.
    let src = func("umax", "i8x16", &even, &odd, false, "  store a, o+16\n");
    assert_eq!(pairwise(&lower(&src)), vec![], "{src}");
    run(&src, "umax", Ty::U(1), false);
}
