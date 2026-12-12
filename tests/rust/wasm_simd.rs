// Loops the vectorizers see on wasm32 (tests/run_wasm.sh, with and without
// `-Ctarget-feature=+simd128`): ops SIMD128 has (sums, i32 min/max, compares)
// and ops it lacks (lane shifts, i8 multiply, i64 min/max and unsigned
// compares, min/max reductions, copysign, round, 64-bit conversions), which
// must stay scalar instead of failing to compile. Also prints what
// `cfg(target_feature = "simd128")` says, which LLVM and Forge must agree on.
use std::hint::black_box as bb;

#[inline(never)]
fn shr_u32(a: &mut [u32], b: &[u32]) {
    for i in 0..a.len().min(b.len()) {
        a[i] = b[i] >> 3;
    }
}

#[inline(never)]
fn shifts(a: &mut [i32], b: &[i32], s: u32) {
    for i in 0..a.len().min(b.len()) {
        a[i] = (b[i] << (s & 7)) ^ (b[i] >> 2);
    }
}

#[inline(never)]
fn mul_u8(a: &mut [u8], b: &[u8], c: &[u8]) {
    for i in 0..a.len().min(b.len()).min(c.len()) {
        a[i] = b[i].wrapping_mul(c[i]);
    }
}

#[inline(never)]
fn max_i32(v: &[i32]) -> i32 {
    v.iter().copied().fold(i32::MIN, i32::max)
}

#[inline(never)]
fn min_u16(v: &[u16]) -> u16 {
    v.iter().copied().fold(u16::MAX, u16::min)
}

#[inline(never)]
fn minmax_f32(v: &[f32]) -> (f32, f32) {
    v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}

#[inline(never)]
fn u64_ops(out: &mut [u64], a: &[u64], b: &[u64]) -> (u64, u64, usize) {
    let n = out.len().min(a.len()).min(b.len());
    for i in 0..n {
        out[i] = if a[i] < b[i] { a[i].max(b[i] >> 1) } else { a[i].min(b[i]) };
    }
    let lo = a[..n].iter().copied().fold(u64::MAX, u64::min);
    let hi = b[..n].iter().copied().fold(0, u64::max);
    let gt = (0..n).filter(|&i| a[i] > b[i]).count();
    (lo, hi, gt)
}

#[inline(never)]
fn i64_minmax(out: &mut [i64], a: &[i64], b: &[i64]) {
    for i in 0..out.len().min(a.len()).min(b.len()) {
        out[i] = a[i].max(b[i]).min(1 << 40);
    }
}

#[inline(never)]
fn floats(out: &mut [f64], a: &[f64], b: &[f64]) {
    for i in 0..out.len().min(a.len()).min(b.len()) {
        out[i] = a[i].copysign(b[i]) + a[i].round();
    }
}

#[inline(never)]
fn unordered(a: &[f64], b: &[f64]) -> usize {
    (0..a.len().min(b.len())).filter(|&i| !(a[i] < b[i]) && !(a[i] >= b[i])).count()
}

#[inline(never)]
fn convert(out: &mut [f64], a: &[i64], back: &mut [i64]) {
    for i in 0..out.len().min(a.len()).min(back.len()) {
        out[i] = a[i] as f64;
        back[i] = (out[i] * 0.5) as i64;
    }
}

#[inline(never)]
fn add_u32(a: &mut [u32], b: &[u32], c: &[u32]) {
    for i in 0..a.len().min(b.len()).min(c.len()) {
        a[i] = b[i].wrapping_add(c[i]) ^ 0x55;
    }
}

#[inline(never)]
fn sum_i32(v: &[i32]) -> i32 {
    v.iter().fold(0i32, |s, &x| s.wrapping_add(x))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn core_arch_simd128() {
    use core::arch::wasm32::*;
    let hex = |v: v128| {
        let lo = u64x2_extract_lane::<0>(v);
        let hi = u64x2_extract_lane::<1>(v);
        format!("{hi:016x}{lo:016x}")
    };

    let zero = bb(i8x16_splat(0));
    let a8 = bb(i8x16(-128, 127, -1, 0, -2, 1, -127, 64, 0, -64, 127, -128, 3, -3, 126, -1));
    let b8 = bb(u8x16(255, 255, 0, 1, 254, 255, 128, 128, 0, 0, 17, 18, 200, 100, 1, 255));
    let idx = bb(u8x16(15, 0, 16, 17, 3, 2, 127, 128, 255, 7, 6, 5, 4, 1, 14, 20));
    let mask = bb(u8x16(0xAA, 0x55, 0x0F, 0xF0, 0x00, 0xFF, 0x33, 0xCC, 0x81, 0x7E, 0x18, 0xE7, 0x5A, 0xA5, 0x01, 0x80));
    let a16 = bb(i16x8(i16::MIN, i16::MIN, i16::MAX, i16::MAX, -1, 1, 16384, -16384));
    let b16 = bb(i16x8(i16::MIN, i16::MAX, i16::MAX, -1, 2, -2, 16384, 8192));
    let u16a = bb(u16x8(u16::MAX, u16::MAX, 0, 1, 32767, 32768, 1000, 65534));
    let u16b = bb(u16x8(u16::MAX, 0, 0, 0, 32768, 32768, 1001, 65535));
    let a32 = bb(i32x4(i32::MIN, i32::MAX, -1, 0));
    let a64 = bb(i64x2(i64::MIN, i64::MAX));
    let nz8 = bb(i8x16_splat(1));
    let one_bit = bb(u64x2(0, 1 << 63));
    let one_zero16 = bb(i16x8(1, 2, 3, 0, 5, 6, 7, 8));
    let one_zero32 = bb(i32x4(1, 2, 0, 4));
    let one_zero64 = bb(i64x2(1, 0));

    println!(
        "arch bitmask {:x} {:x} {:x} {:x}",
        i8x16_bitmask(a8),
        i16x8_bitmask(a16),
        i32x4_bitmask(a32),
        i64x2_bitmask(a64),
    );
    println!("arch bitselect {}", hex(v128_bitselect(a8, b8, mask)));
    println!("arch swizzle {}", hex(i8x16_swizzle(a8, idx)));
    println!("arch q15mulr {}", hex(i16x8_q15mulr_sat(a16, b16)));
    println!(
        "arch truth {} {} | {} {} {} | {} {} | {} {} | {} {}",
        v128_any_true(zero),
        v128_any_true(one_bit),
        i8x16_all_true(nz8),
        i8x16_all_true(a8),
        i8x16_all_true(zero),
        i16x8_all_true(a16),
        i16x8_all_true(one_zero16),
        i32x4_all_true(bb(i32x4(1, -1, i32::MIN, i32::MAX))),
        i32x4_all_true(one_zero32),
        i64x2_all_true(a64),
        i64x2_all_true(one_zero64),
    );
    println!("arch dot {}", hex(i32x4_dot_i16x8(a16, b16)));
    println!("arch avgr {} {}", hex(u8x16_avgr(a8, b8)), hex(u16x8_avgr(u16a, u16b)));
    println!(
        "arch extadd {} {} {} {}",
        hex(i16x8_extadd_pairwise_i8x16(a8)),
        hex(i16x8_extadd_pairwise_u8x16(b8)),
        hex(i32x4_extadd_pairwise_i16x8(a16)),
        hex(i32x4_extadd_pairwise_u16x8(u16a)),
    );
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn core_arch_simd128() {}

fn main() {
    println!("simd128: {}", cfg!(target_feature = "simd128"));
    core_arch_simd128();
    let n = bb(1003usize);
    let u: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let mut a = vec![0u32; n];
    shr_u32(&mut a, &u);
    println!("shr {}", a.iter().fold(0u32, |s, &x| s.wrapping_add(x)));
    let mut d = vec![0u32; n];
    add_u32(&mut d, &u, &a);
    println!("add {}", d.iter().fold(0u32, |s, &x| s.wrapping_add(x)));

    let s: Vec<i32> = u.iter().map(|&x| x as i32).collect();
    let mut t = vec![0i32; n];
    shifts(&mut t, &s, bb(5));
    println!("shifts {} sum {}", sum_i32(&t), sum_i32(&s));
    println!("max_i32 {} {}", max_i32(&s), max_i32(&[]));

    let bytes: Vec<u8> = u.iter().map(|&x| (x >> 7) as u8).collect();
    let mut prod = vec![0u8; n];
    mul_u8(&mut prod, &bytes, &bytes[1..]);
    println!("mul_u8 {}", prod.iter().map(|&x| x as u32).sum::<u32>());
    let halves: Vec<u16> = u.iter().map(|&x| (x >> 9) as u16 | 1).collect();
    println!("min_u16 {}", min_u16(&halves));

    let f: Vec<f32> = s.iter().map(|&x| x as f32 * 1e-6).collect();
    let (lo, hi) = minmax_f32(&f);
    println!("minmax_f32 {lo} {hi}");

    let w: Vec<u64> = u.iter().map(|&x| (x as u64) << 31 | (x as u64 >> 3)).collect();
    let v: Vec<u64> = w.iter().rev().map(|&x| x ^ 0x8000_0000_0000_0001).collect();
    let mut o = vec![0u64; n];
    let (l, h, gt) = u64_ops(&mut o, &w, &v);
    println!("u64 {l} {h} {gt} {}", o.iter().fold(0u64, |s, &x| s.wrapping_add(x)));

    let si: Vec<i64> = w.iter().map(|&x| x as i64).collect();
    let ti: Vec<i64> = v.iter().map(|&x| x as i64).collect();
    let mut oi = vec![0i64; n];
    i64_minmax(&mut oi, &si, &ti);
    println!("i64_minmax {}", oi.iter().fold(0i64, |s, &x| s.wrapping_add(x)));

    let fa: Vec<f64> = s.iter().map(|&x| x as f64 / 7.0).collect();
    let mut fb: Vec<f64> = fa.iter().rev().map(|&x| -x).collect();
    fb[3] = f64::NAN;
    let mut fo = vec![0f64; n];
    floats(&mut fo, &fa, &fb);
    println!("floats {:.3} unordered {}", fo.iter().sum::<f64>(), unordered(&fa, &fb));

    let mut back = vec![0i64; n];
    convert(&mut fo, &si, &mut back);
    println!("convert {:.1} {}", fo.iter().sum::<f64>(), back.iter().fold(0i64, |s, &x| s.wrapping_add(x)));
}
