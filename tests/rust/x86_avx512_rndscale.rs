// `vrndscale`: `_mm{,256,512}_{,mask_,maskz_}roundscale_{ps,pd}` (and the
// 512-bit `_round` forms with `_MM_FROUND_NO_EXC`) and
// `_mm_{,mask_,maskz_}roundscale_{ss,sd}` (and `_round`), against a scalar
// model of the instruction: `x` rounded to a multiple of `2^-M`
// (`M = imm[7:4]`) in the direction of `imm[1:0]`, or of `MXCSR` (to
// nearest) when `imm[2]` is set, a NaN quieted with its payload kept.
//
// The immediates cover every low nibble and scales from 0 to 15. The
// inputs cover signed zeros, the multiples of `2^-M` with the ties between
// them and their neighbours, the limit `2^(p - M)` past which every float
// is such a multiple (with the ties just below it), subnormals, the
// largest floats, infinities, quiet and signalling NaNs with payloads, and
// random values. Masks and merge sources are random, mask bits past the
// lane count included. Every lane that differs from the model panics;
// `run_x86_avx512_rndscale.sh` also compares the hash of every result
// between LLVM (the instructions), Forge and Forge with `FORGE_NO_V512=1`.
// `--emulated` runs without asking the CPU, `--detect` prints what the
// program detects.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::array::from_fn;
    use std::fmt::LowerHex;
    use std::mem::transmute;

    pub struct Rng(pub u64);

    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl")
    }

    /// The rounding of `imm`: `imm[1:0]`, or to nearest (`MXCSR`) when
    /// `imm[2]` is set.
    fn direction(imm: u8) -> u8 {
        if imm & 4 != 0 { 0 } else { imm & 3 }
    }

    /// The scalar model on `f32` bits.
    pub fn model32(x: u32, imm: u8) -> u32 {
        let f = f32::from_bits(x);
        if f.is_nan() {
            return x | 0x0040_0000;
        }
        let s = f32::from_bits((127 + u32::from(imm >> 4)) << 23);
        let y = f * s;
        // An infinity, or a multiple of `2^-M` already.
        if !(y.abs() < 8_388_608.0) {
            return x;
        }
        let r = match direction(imm) {
            0 => y.round_ties_even(),
            1 => y.floor(),
            2 => y.ceil(),
            _ => y.trunc(),
        };
        (r / s).to_bits()
    }

    /// The scalar model on `f64` bits.
    pub fn model64(x: u64, imm: u8) -> u64 {
        let f = f64::from_bits(x);
        if f.is_nan() {
            return x | 0x0008_0000_0000_0000;
        }
        let s = f64::from_bits((1023 + u64::from(imm >> 4)) << 52);
        let y = f * s;
        if !(y.abs() < 4_503_599_627_370_496.0) {
            return x;
        }
        let r = match direction(imm) {
            0 => y.round_ties_even(),
            1 => y.floor(),
            2 => y.ceil(),
            _ => y.trunc(),
        };
        (r / s).to_bits()
    }

    /// The bits of `xs`, each with the two floats next to it.
    fn around32(v: &mut Vec<u32>, xs: &[f32]) {
        for x in xs {
            let b = x.to_bits();
            v.extend([b, b.wrapping_add(1), b.wrapping_sub(1)]);
        }
    }

    fn around64(v: &mut Vec<u64>, xs: &[f64]) {
        for x in xs {
            let b = x.to_bits();
            v.extend([b, b.wrapping_add(1), b.wrapping_sub(1)]);
        }
    }

    /// The `f32` inputs for the scale `2^-m`, a whole number of `zmm`s.
    fn inputs32(m: i32, rng: &mut Rng) -> Vec<u32> {
        let mut v = vec![
            0x0000_0000, 0x8000_0000, // signed zeros
            0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, // subnormals
            0x0080_0000, 0x8080_0000, // the smallest normals
            0x7f7f_ffff, 0xff7f_ffff, // the largest floats
            0x7f80_0000, 0xff80_0000, // infinities
            0x7fc0_0000, 0xffc0_0000, 0x7fc1_2345, 0xffd5_4321, // quiet NaNs
            0x7f80_0001, 0xff81_2345, 0x7fa0_0000, // signalling NaNs
            0x4b00_0000, 0xcb00_0000, 0x4aff_ffff, 0xcaff_ffff, // 2^23 and below
            0x3eaa_aaab, 0x4049_0fdb, 0xc049_0fdb, 0x6c4e_cb8f, // 1/3, +-pi, 1e27
        ];
        let unit = 2f32.powi(-m);
        let steps: Vec<f32> = (-12..=12).map(|h| h as f32 * 0.5 * unit).collect();
        around32(&mut v, &steps);
        let lim = 2f32.powi(23 - m);
        around32(&mut v, &[lim, -lim, lim - 0.5 * unit, 0.5 * unit - lim, lim - 1.5 * unit, lim / 2.0 + 0.5 * unit]);
        for _ in 0..48 {
            let r = rng.next();
            // In (-128, 128) with 16 fraction bits, and any bits.
            v.push((((r >> 40) as i32 - (1 << 23)) as f32 / 65536.0).to_bits());
            v.push(r as u32);
        }
        while v.len() % 16 != 0 {
            v.push(rng.next() as u32);
        }
        v
    }

    /// The `f64` inputs for the scale `2^-m`, a whole number of `zmm`s.
    fn inputs64(m: i32, rng: &mut Rng) -> Vec<u64> {
        let mut v = vec![
            0, 1 << 63, // signed zeros
            1, (1 << 63) | 1, 0x000f_ffff_ffff_ffff, 0x800f_ffff_ffff_ffff, // subnormals
            0x0010_0000_0000_0000, 0x8010_0000_0000_0000, // the smallest normals
            0x7fef_ffff_ffff_ffff, 0xffef_ffff_ffff_ffff, // the largest floats
            0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, // infinities
            0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0000, 0x7ff8_1234_5678_9abc, // quiet NaNs
            0x7ff0_0000_0000_0001, 0xfff4_0000_0000_1234, // signalling NaNs
            0x4330_0000_0000_0000, 0xc330_0000_0000_0000, 0x432f_ffff_ffff_ffff, // 2^52 and below
            0x3fd5_5555_5555_5555, 0x4009_21fb_5444_2d18, 0xc009_21fb_5444_2d18, // 1/3, +-pi
        ];
        let unit = 2f64.powi(-m);
        let steps: Vec<f64> = (-12..=12).map(|h| h as f64 * 0.5 * unit).collect();
        around64(&mut v, &steps);
        let lim = 2f64.powi(52 - m);
        around64(&mut v, &[lim, -lim, lim - 0.5 * unit, 0.5 * unit - lim, lim - 1.5 * unit, lim / 2.0 + 0.5 * unit]);
        for _ in 0..48 {
            let r = rng.next();
            v.push((((r >> 24) as i64 - (1 << 39)) as f64 / 4_294_967_296.0).to_bits());
            v.push(r);
        }
        while v.len() % 8 != 0 {
            v.push(rng.next());
        }
        v
    }

    pub struct Check {
        pub hash: u64,
        pub lanes: u64,
    }

    impl Check {
        /// Hashes `got` and panics on the first lane that is not `want`'s.
        fn check<T: Copy + Eq + Into<u64> + LowerHex>(&mut self, what: &str, imm: u8, input: &[T], got: &[T], want: &[T]) {
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                self.hash = (self.hash ^ g.into()).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
                self.lanes += 1;
                assert!(g == w, "{what}::<{imm:#04x}> lane {i}: input {:#x}, got {g:#x}, want {w:#x}", input[i]);
            }
        }
    }

    fn bit(k: u16, i: usize) -> bool {
        k >> i & 1 != 0
    }

    fn masked<T: Copy + Default, const N: usize>(want: &[T; N], src: &[T; N], k: u16, zero: bool) -> [T; N] {
        from_fn(|i| if bit(k, i) { want[i] } else if zero { T::default() } else { src[i] })
    }

    fn cut<T: Copy, const N: usize>(x: &[T]) -> [T; N] {
        x[..N].try_into().unwrap()
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn ps<const IMM: i32>(c: &mut Check, xs: &[u32], rng: &mut Rng) {
        let imm = IMM as u8;
        for a in xs.chunks_exact(16) {
            let a: [u32; 16] = cut(a);
            let src: [u32; 16] = from_fn(|_| rng.next() as u32);
            let k = rng.next() as u16;
            let want: [u32; 16] = from_fn(|i| model32(a[i], imm));
            let (merge, zero) = (masked(&want, &src, k, false), masked(&want, &src, k, true));
            unsafe {
                let (va, vs) = (transmute::<_, __m512>(a), transmute::<_, __m512>(src));
                let r = |v: __m512| transmute::<_, [u32; 16]>(v);
                c.check("_mm512_roundscale_ps", imm, &a, &r(_mm512_roundscale_ps::<IMM>(va)), &want);
                c.check("_mm512_mask_roundscale_ps", imm, &a, &r(_mm512_mask_roundscale_ps::<IMM>(vs, k, va)), &merge);
                c.check("_mm512_maskz_roundscale_ps", imm, &a, &r(_mm512_maskz_roundscale_ps::<IMM>(k, va)), &zero);
                let sae = _mm512_mask_roundscale_round_ps::<IMM, _MM_FROUND_NO_EXC>(vs, k, va);
                c.check("_mm512_mask_roundscale_round_ps", imm, &a, &r(sae), &merge);

                // The low 8 lanes at 256 bits, the next 4 at 128 bits (the
                // mask bits past them set at random).
                let (k8, a8, s8) = (k as u8, cut::<u32, 8>(&a), cut::<u32, 8>(&src));
                let (va, vs) = (transmute::<_, __m256>(a8), transmute::<_, __m256>(s8));
                let r = |v: __m256| transmute::<_, [u32; 8]>(v);
                let w8 = cut::<u32, 8>(&want);
                c.check("_mm256_roundscale_ps", imm, &a8, &r(_mm256_roundscale_ps::<IMM>(va)), &w8);
                let got = r(_mm256_mask_roundscale_ps::<IMM>(vs, k8, va));
                c.check("_mm256_mask_roundscale_ps", imm, &a8, &got, &masked(&w8, &s8, k.into(), false));
                let got = r(_mm256_maskz_roundscale_ps::<IMM>(k8, va));
                c.check("_mm256_maskz_roundscale_ps", imm, &a8, &got, &masked(&w8, &s8, k.into(), true));

                let (k4, a4, s4, w4) = ((k >> 8) as u8, cut::<u32, 4>(&a[8..]), cut::<u32, 4>(&src[8..]), cut::<u32, 4>(&want[8..]));
                let (va, vs) = (transmute::<_, __m128>(a4), transmute::<_, __m128>(s4));
                let r = |v: __m128| transmute::<_, [u32; 4]>(v);
                c.check("_mm_roundscale_ps", imm, &a4, &r(_mm_roundscale_ps::<IMM>(va)), &w4);
                let got = r(_mm_mask_roundscale_ps::<IMM>(vs, k4, va));
                c.check("_mm_mask_roundscale_ps", imm, &a4, &got, &masked(&w4, &s4, k4.into(), false));
                let got = r(_mm_maskz_roundscale_ps::<IMM>(k4, va));
                c.check("_mm_maskz_roundscale_ps", imm, &a4, &got, &masked(&w4, &s4, k4.into(), true));
            }

            // `ss`: lane 0 of `b` rounded (or `src`'s), lanes 1 to 3 `a`'s.
            for i in 0..16 {
                let b: [u32; 4] = from_fn(|j| a[(i + j) % 16]);
                let (x, s): ([u32; 4], [u32; 4]) = (from_fn(|_| rng.next() as u32), from_fn(|_| rng.next() as u32));
                let k = rng.next() as u8;
                let w = model32(b[0], imm);
                let want = [w, x[1], x[2], x[3]];
                let merge = [if k & 1 != 0 { w } else { s[0] }, x[1], x[2], x[3]];
                let zero = [if k & 1 != 0 { w } else { 0 }, x[1], x[2], x[3]];
                unsafe {
                    let (vb, vx, vs) = (transmute::<_, __m128>(b), transmute::<_, __m128>(x), transmute::<_, __m128>(s));
                    let r = |v: __m128| transmute::<_, [u32; 4]>(v);
                    c.check("_mm_roundscale_ss", imm, &b, &r(_mm_roundscale_ss::<IMM>(vx, vb)), &want);
                    c.check("_mm_mask_roundscale_ss", imm, &b, &r(_mm_mask_roundscale_ss::<IMM>(vs, k, vx, vb)), &merge);
                    c.check("_mm_maskz_roundscale_ss", imm, &b, &r(_mm_maskz_roundscale_ss::<IMM>(k, vx, vb)), &zero);
                    let sae = _mm_roundscale_round_ss::<IMM, _MM_FROUND_NO_EXC>(vx, vb);
                    c.check("_mm_roundscale_round_ss", imm, &b, &r(sae), &want);
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512vl")]
    fn pd<const IMM: i32>(c: &mut Check, xs: &[u64], rng: &mut Rng) {
        let imm = IMM as u8;
        for a in xs.chunks_exact(8) {
            let a: [u64; 8] = cut(a);
            let src: [u64; 8] = from_fn(|_| rng.next());
            let k = rng.next() as u16;
            let k8 = k as u8;
            let want: [u64; 8] = from_fn(|i| model64(a[i], imm));
            let (merge, zero) = (masked(&want, &src, k8.into(), false), masked(&want, &src, k8.into(), true));
            unsafe {
                let (va, vs) = (transmute::<_, __m512d>(a), transmute::<_, __m512d>(src));
                let r = |v: __m512d| transmute::<_, [u64; 8]>(v);
                c.check("_mm512_roundscale_pd", imm, &a, &r(_mm512_roundscale_pd::<IMM>(va)), &want);
                c.check("_mm512_mask_roundscale_pd", imm, &a, &r(_mm512_mask_roundscale_pd::<IMM>(vs, k8, va)), &merge);
                c.check("_mm512_maskz_roundscale_pd", imm, &a, &r(_mm512_maskz_roundscale_pd::<IMM>(k8, va)), &zero);
                let sae = _mm512_maskz_roundscale_round_pd::<IMM, _MM_FROUND_NO_EXC>(k8, va);
                c.check("_mm512_maskz_roundscale_round_pd", imm, &a, &r(sae), &zero);

                // The low 4 lanes at 256 bits, the next 2 at 128 bits.
                let (k4, a4, s4, w4) = ((k >> 8) as u8, cut::<u64, 4>(&a), cut::<u64, 4>(&src), cut::<u64, 4>(&want));
                let (va, vs) = (transmute::<_, __m256d>(a4), transmute::<_, __m256d>(s4));
                let r = |v: __m256d| transmute::<_, [u64; 4]>(v);
                c.check("_mm256_roundscale_pd", imm, &a4, &r(_mm256_roundscale_pd::<IMM>(va)), &w4);
                let got = r(_mm256_mask_roundscale_pd::<IMM>(vs, k4, va));
                c.check("_mm256_mask_roundscale_pd", imm, &a4, &got, &masked(&w4, &s4, k4.into(), false));
                let got = r(_mm256_maskz_roundscale_pd::<IMM>(k4, va));
                c.check("_mm256_maskz_roundscale_pd", imm, &a4, &got, &masked(&w4, &s4, k4.into(), true));

                let (k2, a2, s2, w2) = ((k >> 12) as u8, cut::<u64, 2>(&a[4..]), cut::<u64, 2>(&src[4..]), cut::<u64, 2>(&want[4..]));
                let (va, vs) = (transmute::<_, __m128d>(a2), transmute::<_, __m128d>(s2));
                let r = |v: __m128d| transmute::<_, [u64; 2]>(v);
                c.check("_mm_roundscale_pd", imm, &a2, &r(_mm_roundscale_pd::<IMM>(va)), &w2);
                let got = r(_mm_mask_roundscale_pd::<IMM>(vs, k2, va));
                c.check("_mm_mask_roundscale_pd", imm, &a2, &got, &masked(&w2, &s2, k2.into(), false));
                let got = r(_mm_maskz_roundscale_pd::<IMM>(k2, va));
                c.check("_mm_maskz_roundscale_pd", imm, &a2, &got, &masked(&w2, &s2, k2.into(), true));
            }

            // `sd`: lane 0 of `b` rounded (or `src`'s), lane 1 `a`'s.
            for i in 0..8 {
                let b = [a[i], a[(i + 1) % 8]];
                let (x, s) = ([rng.next(), rng.next()], [rng.next(), rng.next()]);
                let k = rng.next() as u8;
                let w = model64(b[0], imm);
                let want = [w, x[1]];
                let merge = [if k & 1 != 0 { w } else { s[0] }, x[1]];
                let zero = [if k & 1 != 0 { w } else { 0 }, x[1]];
                unsafe {
                    let (vb, vx, vs) = (transmute::<_, __m128d>(b), transmute::<_, __m128d>(x), transmute::<_, __m128d>(s));
                    let r = |v: __m128d| transmute::<_, [u64; 2]>(v);
                    c.check("_mm_roundscale_sd", imm, &b, &r(_mm_roundscale_sd::<IMM>(vx, vb)), &want);
                    c.check("_mm_mask_roundscale_sd", imm, &b, &r(_mm_mask_roundscale_sd::<IMM>(vs, k, vx, vb)), &merge);
                    c.check("_mm_maskz_roundscale_sd", imm, &b, &r(_mm_maskz_roundscale_sd::<IMM>(k, vx, vb)), &zero);
                    let sae = _mm_mask_roundscale_round_sd::<IMM, _MM_FROUND_NO_EXC>(vs, k, vx, vb);
                    c.check("_mm_mask_roundscale_round_sd", imm, &b, &r(sae), &merge);
                }
            }
        }
    }

    macro_rules! immediates {
        ($c:expr, $rng:expr; $($imm:literal),* $(,)?) => {
            $(
                let m = $imm >> 4;
                let xs = inputs32(m, $rng);
                ps::<$imm>($c, &xs, $rng);
                let xs = inputs64(m, $rng);
                pd::<$imm>($c, &xs, $rng);
            )*
        };
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    fn all(c: &mut Check, rng: &mut Rng) {
        immediates!(c, rng;
            // Every low nibble: the four directions, MXCSR, and the
            // precision-exception bit.
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
            // Scales from 2^-1 to 2^-15.
            0x10, 0x11, 0x12, 0x13, 0x14, 0x28, 0x29, 0x2a, 0x2b, 0x30, 0x33,
            0x40, 0x41, 0x42, 0x43, 0x4c, 0x79, 0x7a, 0x80, 0x8b,
            0xf0, 0xf1, 0xf2, 0xf3, 0xfc, 0xff,
        );
    }

    pub fn run() -> (u64, u64) {
        let mut c = Check { hash: 0xcbf2_9ce4_8422_2325, lanes: 0 };
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        unsafe { all(&mut c, &mut rng) };
        (c.hash, c.lanes)
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        let args: Vec<String> = std::env::args().collect();
        if args.iter().any(|a| a == "--detect") {
            println!("avx512 detected: {}", x86::detected());
        } else if args.iter().any(|a| a == "--emulated") || x86::detected() {
            let (hash, lanes) = x86::run();
            println!("avx512 rndscale: {lanes} lanes match the model, hash {hash:016x}");
        } else {
            println!("avx512 rndscale skipped");
        }
    }
}
