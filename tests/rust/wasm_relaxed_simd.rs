// The 20 relaxed SIMD instructions (`0xFD 0x100..=0x113`) through
// `core::arch::wasm32` (tests/run_wasm_relaxed_simd.sh: wasm32-wasip1 in
// Node, Forge against LLVM, with `-Ctarget-feature=+relaxed-simd` and with
// the `#[target_feature]` of the functions below alone).
//
// `exact` feeds each instruction operands for which the specification
// leaves engines no choice, and checks the results. `relaxed` feeds them
// the operands where engines may differ (out-of-range indices and
// conversions, products a fused multiply-add rounds differently, NaN and
// signed zeros, partial masks, 8-bit second dot operands): one engine makes
// one choice, so Forge's module must print what LLVM's prints.
use std::arch::wasm32::*;
use std::hint::black_box as bb;

// One function per instruction, never inlined: the module holds each
// instruction where its operands are the function's parameters, in order.
macro_rules! instructions {
    ($($name:ident = $f:ident($($a:ident),+);)+) => {$(
        #[inline(never)]
        #[target_feature(enable = "relaxed-simd")]
        fn $name($($a: v128),+) -> v128 {
            $f($($a),+)
        }
    )+};
}

instructions! {
    swizzle = i8x16_relaxed_swizzle(a, s);
    trunc_f32x4_s = i32x4_relaxed_trunc_f32x4(a);
    trunc_f32x4_u = u32x4_relaxed_trunc_f32x4(a);
    trunc_f64x2_s_zero = i32x4_relaxed_trunc_f64x2_zero(a);
    trunc_f64x2_u_zero = u32x4_relaxed_trunc_f64x2_zero(a);
    madd_f32x4 = f32x4_relaxed_madd(a, b, c);
    nmadd_f32x4 = f32x4_relaxed_nmadd(a, b, c);
    madd_f64x2 = f64x2_relaxed_madd(a, b, c);
    nmadd_f64x2 = f64x2_relaxed_nmadd(a, b, c);
    laneselect_i8x16 = i8x16_relaxed_laneselect(a, b, m);
    laneselect_i16x8 = i16x8_relaxed_laneselect(a, b, m);
    laneselect_i32x4 = i32x4_relaxed_laneselect(a, b, m);
    laneselect_i64x2 = i64x2_relaxed_laneselect(a, b, m);
    min_f32x4 = f32x4_relaxed_min(a, b);
    max_f32x4 = f32x4_relaxed_max(a, b);
    min_f64x2 = f64x2_relaxed_min(a, b);
    max_f64x2 = f64x2_relaxed_max(a, b);
    q15mulr = i16x8_relaxed_q15mulr(a, b);
    dot = i16x8_relaxed_dot_i8x16_i7x16(a, b);
    dot_add = i32x4_relaxed_dot_i8x16_i7x16_add(a, b, c);
}

/// The lanes of a vector.
fn lanes<T: Copy, const N: usize>(v: v128) -> [T; N] {
    assert_eq!(std::mem::size_of::<[T; N]>(), 16);
    unsafe { std::mem::transmute_copy(&v) }
}

/// Prints the lanes of a result the specification defines, and checks them.
macro_rules! exact {
    ($label:literal, [$t:ty; $n:literal], $got:expr, $want:expr) => {{
        let got = lanes::<$t, $n>($got);
        println!(concat!($label, " {:?}"), got);
        assert_eq!(got, $want, $label);
    }};
}

/// Prints the bytes of a result the engine chooses.
macro_rules! relaxed {
    ($label:literal, $got:expr) => {
        println!(concat!($label, " {:02x?}"), lanes::<u8, 16>($got))
    };
}

#[inline(never)]
fn exact() {
    // Indices below 16.
    let a8 = bb(i8x16(16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31));
    let s8 = bb(i8x16(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 15));
    exact!("swizzle", [i8; 16], swizzle(a8, s8), [19, 17, 20, 17, 21, 25, 18, 22, 21, 19, 21, 24, 25, 23, 25, 31]);

    // Conversions of values the result type holds.
    exact!("trunc_f32x4_s", [i32; 4], trunc_f32x4_s(bb(f32x4(-1.5, 2.75, -100000.5, 16777216.0))), [-1, 2, -100000, 16777216]);
    exact!("trunc_f32x4_u", [u32; 4], trunc_f32x4_u(bb(f32x4(0.5, 1.99, 3000000000.0, 255.5))), [0, 1, 3000000000, 255]);
    exact!("trunc_f64x2_s_zero", [i32; 4], trunc_f64x2_s_zero(bb(f64x2(-123456.789, 2147483647.0))), [-123456, 2147483647, 0, 0]);
    exact!("trunc_f64x2_u_zero", [u32; 4], trunc_f64x2_u_zero(bb(f64x2(4000000000.75, 7.9))), [4000000000, 7, 0, 0]);

    // `a * b + c` and `-(a * b) + c`: exact, so the same fused or not.
    let (a, b, c) = (bb(f32x4(1.5, -2.0, 0.25, 3.0)), bb(f32x4(4.0, 8.0, -16.0, 0.5)), bb(f32x4(0.125, 1.0, 2.0, -1.0)));
    exact!("madd_f32x4", [f32; 4], madd_f32x4(a, b, c), [6.125, -15.0, -2.0, 0.5]);
    exact!("nmadd_f32x4", [f32; 4], nmadd_f32x4(a, b, c), [-5.875, 17.0, 6.0, -2.5]);
    let (a, b, c) = (bb(f64x2(1.5, -3.0)), bb(f64x2(2.25, 7.0)), bb(f64x2(10.0, 0.5)));
    exact!("madd_f64x2", [f64; 2], madd_f64x2(a, b, c), [13.375, -20.5]);
    exact!("nmadd_f64x2", [f64; 2], nmadd_f64x2(a, b, c), [6.625, 21.5]);

    // `(a, b, mask)` with whole lanes of the mask set or clear: `a` where set.
    let b8 = bb(i8x16(-16, -17, -18, -19, -20, -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31));
    let m8 = bb(i8x16(-1, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, -1, -1, 0, -1, 0));
    exact!("laneselect_i8x16", [i8; 16], laneselect_i8x16(a8, b8, m8), [16, -17, -18, 19, 20, 21, -22, -23, -24, 25, -26, 27, 28, -29, 30, -31]);
    exact!(
        "laneselect_i16x8",
        [i16; 8],
        laneselect_i16x8(bb(i16x8(1, 2, 3, 4, 5, 6, 7, 8)), bb(i16x8(-1, -2, -3, -4, -5, -6, -7, -8)), bb(i16x8(-1, 0, 0, -1, 0, -1, -1, 0))),
        [1, -2, -3, 4, -5, 6, 7, -8]
    );
    exact!(
        "laneselect_i32x4",
        [i32; 4],
        laneselect_i32x4(bb(i32x4(10, 20, 30, 40)), bb(i32x4(-10, -20, -30, -40)), bb(i32x4(0, -1, -1, 0))),
        [-10, 20, 30, -40]
    );
    exact!("laneselect_i64x2", [i64; 2], laneselect_i64x2(bb(i64x2(1, 2)), bb(i64x2(-1, -2)), bb(i64x2(0, -1))), [-1, 2]);

    // No NaN, no zeros of both signs.
    let (a, b) = (bb(f32x4(1.0, -2.0, 3.5, -0.5)), bb(f32x4(2.0, -3.0, 3.25, 0.5)));
    exact!("min_f32x4", [f32; 4], min_f32x4(a, b), [1.0, -3.0, 3.25, -0.5]);
    exact!("max_f32x4", [f32; 4], max_f32x4(a, b), [2.0, -2.0, 3.5, 0.5]);
    let (a, b) = (bb(f64x2(1.5, -7.0)), bb(f64x2(-1.5, 9.0)));
    exact!("min_f64x2", [f64; 2], min_f64x2(a, b), [-1.5, -7.0]);
    exact!("max_f64x2", [f64; 2], max_f64x2(a, b), [1.5, 9.0]);

    // `(a * b + 0x4000) >> 15`, without `-32768 * -32768`.
    let (a, b) = (bb(i16x8(16384, -16384, 32767, 1000, -32768, 12345, -1, 0)), bb(i16x8(16384, 8192, 32767, -2000, 32767, -23456, 1, 77)));
    exact!("q15mulr", [i16; 8], q15mulr(a, b), [8192, -4096, 32766, -61, -32767, -8837, 0, 0]);

    // Dot products of adjacent lanes; the second operand holds 7-bit lanes.
    let x = bb(i8x16(-128, 127, -1, 5, 100, -100, 64, 3, 0, -7, 127, 127, -128, -128, 9, -9));
    let y = bb(i8x16(127, 127, 1, 0, 99, 98, 2, 126, 55, 11, 127, 126, 127, 1, 7, 8));
    exact!("dot", [i16; 8], dot(x, y), [-127, -1, 100, 506, -77, 32131, -16384, -9]);
    // Each pair of them, added to the third operand (wrapping).
    let acc = bb(i32x4(1000000, -1, i32::MAX, i32::MIN));
    exact!("dot_add", [i32; 4], dot_add(x, y, acc), [999872, 605, i32::MIN + 32053, i32::MAX - 16392]);
}

#[inline(never)]
fn relaxed() {
    let a8 = bb(u8x16(0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F));
    // Indices 16..=127 (zero, or the index modulo 16) and above (zero).
    relaxed!("swizzle", swizzle(a8, bb(u8x16(0, 15, 16, 31, 32, 127, 128, 143, 200, 255, 17, 64, 100, 129, 250, 7))));

    // NaN and values the result type cannot hold.
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    relaxed!("trunc_f32x4_s", trunc_f32x4_s(bb(f32x4(nan, inf, -inf, 3e9))));
    relaxed!("trunc_f32x4_s", trunc_f32x4_s(bb(f32x4(-3e9, 2147483648.0, -2147483904.0, 1e20))));
    relaxed!("trunc_f32x4_u", trunc_f32x4_u(bb(f32x4(nan, -1.0, 4294967296.0, inf))));
    relaxed!("trunc_f32x4_u", trunc_f32x4_u(bb(f32x4(-0.5, -inf, 1e20, 4294967040.0))));
    for v in [f64x2(f64::NAN, 1e10), f64x2(-1e10, f64::INFINITY), f64x2(2147483648.0, -2147483649.0), f64x2(f64::NEG_INFINITY, 1e300)] {
        relaxed!("trunc_f64x2_s_zero", trunc_f64x2_s_zero(bb(v)));
    }
    for v in [f64x2(f64::NAN, -1.0), f64x2(4294967296.0, f64::NEG_INFINITY), f64x2(1e300, -0.9), f64x2(f64::INFINITY, 4294967295.5)] {
        relaxed!("trunc_f64x2_u_zero", trunc_f64x2_u_zero(bb(v)));
    }

    // Products whose rounding a fused multiply-add skips, then NaN,
    // infinities and overflow.
    let e = 1.0 + f32::EPSILON * 2048.0;
    let (a, b, c) = (bb(f32x4(e, -e, e, 3.0)), bb(f32x4(e, e, -e, 1.0 / 3.0)), bb(f32x4(-(1.0 + f32::EPSILON * 4096.0), 1.0, 1.0, -1.0)));
    relaxed!("madd_f32x4", madd_f32x4(a, b, c));
    relaxed!("nmadd_f32x4", nmadd_f32x4(a, b, c));
    let (a, b, c) = (bb(f32x4(inf, 0.0, nan, 1e38)), bb(f32x4(0.0, inf, 1.0, 1e38)), bb(f32x4(1.0, nan, 1.0, -inf)));
    relaxed!("madd_f32x4", madd_f32x4(a, b, c));
    relaxed!("nmadd_f32x4", nmadd_f32x4(a, b, c));
    let e = 1.0 + f64::EPSILON * 33554432.0;
    let (a, b, c) = (bb(f64x2(e, 3.0)), bb(f64x2(e, 1.0 / 3.0)), bb(f64x2(-(1.0 + f64::EPSILON * 67108864.0), -1.0)));
    relaxed!("madd_f64x2", madd_f64x2(a, b, c));
    relaxed!("nmadd_f64x2", nmadd_f64x2(a, b, c));
    let (a, b, c) = (bb(f64x2(f64::INFINITY, 1e308)), bb(f64x2(0.0, 1e308)), bb(f64x2(1.0, f64::NEG_INFINITY)));
    relaxed!("madd_f64x2", madd_f64x2(a, b, c));
    relaxed!("nmadd_f64x2", nmadd_f64x2(a, b, c));

    // Masks with lanes neither set nor clear (selected bit by bit, or by
    // the top bit of each lane).
    let b8 = bb(u8x16(0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF));
    let m = bb(u8x16(0x80, 0x7F, 0x01, 0xF0, 0x0F, 0xFF, 0x00, 0xAA, 0x55, 0xC0, 0x3F, 0x81, 0x7E, 0x08, 0x10, 0xFE));
    relaxed!("laneselect_i8x16", laneselect_i8x16(a8, b8, m));
    relaxed!("laneselect_i16x8", laneselect_i16x8(a8, b8, m));
    relaxed!("laneselect_i32x4", laneselect_i32x4(a8, b8, m));
    relaxed!("laneselect_i64x2", laneselect_i64x2(a8, b8, m));

    // NaN in either operand and zeros of both signs, in both orders.
    let (a, b) = (bb(f32x4(nan, 1.0, 0.0, -0.0)), bb(f32x4(1.0, nan, -0.0, 0.0)));
    relaxed!("min_f32x4", min_f32x4(a, b));
    relaxed!("min_f32x4", min_f32x4(b, a));
    relaxed!("max_f32x4", max_f32x4(a, b));
    relaxed!("max_f32x4", max_f32x4(b, a));
    for (a, b) in [(f64x2(f64::NAN, 1.0), f64x2(1.0, f64::NAN)), (f64x2(0.0, -0.0), f64x2(-0.0, 0.0)), (f64x2(f64::NAN, -0.0), f64x2(f64::NAN, 0.0))] {
        let (a, b) = (bb(a), bb(b));
        relaxed!("min_f64x2", min_f64x2(a, b));
        relaxed!("min_f64x2", min_f64x2(b, a));
        relaxed!("max_f64x2", max_f64x2(a, b));
        relaxed!("max_f64x2", max_f64x2(b, a));
    }

    // `-32768 * -32768`: 0x8000 or 0x7FFF.
    relaxed!("q15mulr", q15mulr(bb(i16x8(-32768, -32768, 32767, -32768, 1, -1, 0, -32768)), bb(i16x8(-32768, 32767, -32768, -32768, -32768, -32768, -32768, 1))));

    // Second operands with the top bit set (signed or unsigned lanes), and
    // sums 16 bits do not hold (saturated or wrapped); in both orders, as
    // the two operands are not read alike.
    let x = bb(i8x16(127, 127, -128, -128, 1, 2, -1, -1, 100, 100, 127, -128, 3, -3, 64, 64));
    let y = bb(u8x16(255, 255, 128, 128, 200, 129, 255, 1, 250, 250, 128, 128, 255, 255, 192, 192));
    relaxed!("dot", dot(x, y));
    relaxed!("dot", dot(y, x));
    let acc = bb(i32x4(1, -1, i32::MAX, i32::MIN));
    relaxed!("dot_add", dot_add(x, y, acc));
    relaxed!("dot_add", dot_add(y, x, acc));
}

fn main() {
    // What the build enables: LLVM and Forge must agree.
    println!("relaxed-simd: {}, simd128: {}", cfg!(target_feature = "relaxed-simd"), cfg!(target_feature = "simd128"));
    exact();
    relaxed();
}
