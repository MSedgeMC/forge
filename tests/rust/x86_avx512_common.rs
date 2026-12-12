// The common AVX512F, VL and DQ intrinsics that Forge lowers natively or
// with an exact model, every one of their `llvm.x86.*` names:
//
// * `_mm512_{max,min}_{ps,pd}` (and the `_round` and masked forms):
//   `a > b ? a : b`, so the second operand where either is a NaN or both
//   are zeros;
// * `_mm512_permutevar_{ps,pd}`;
// * `_mm{,256,512}_rcp14_{ps,pd}` and `_rsqrt14_`: the CPU's own estimates;
// * the float/integer and `f32`/`f64` conversions of AVX512F and AVX512DQ
//   (`_mm512_cvtps_epi32`, `_mm256_cvttpd_epu32`, `_mm_cvtps_epi64`,
//   `_mm512_cvt_roundepu64_ps`, ...) in their plain, masked, zero-masked and
//   `_round` forms, with every rounding;
// * every gather and scatter of AVX512F and AVX512VL, under masks, with
//   overlapping scatter indices, byte scales (unaligned elements), and
//   masked-off lanes that point at `PROT_NONE` guard pages, far away or at
//   NULL: they must not fault.
//
// Inputs cover signed zeros, infinities, quiet and signalling NaNs with
// payloads, ties, the integer range boundaries of every conversion,
// subnormals, overflow to and from `f32`, and random bits. Each group
// prints a digest of every result; run_x86_avx512_common.sh compares LLVM
// (the instructions), Forge and Forge with FORGE_NO_V512=1 at O0-O3 on a
// CPU with AVX512F, VL, BW and DQ.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::{size_of, transmute};

    pub struct Digest(pub u64);

    impl Digest {
        fn add<T: Copy>(&mut self, v: T) {
            let v = black_box(v);
            let bytes = unsafe { std::slice::from_raw_parts((&raw const v).cast::<u8>(), size_of::<T>()) };
            for &b in bytes {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
    }

    const F32S: [u32; 48] = [
        0x0000_0000, // 0.0
        0x8000_0000, // -0.0
        0x3f00_0000, // 0.5: a tie
        0xbf00_0000, // -0.5
        0x3fc0_0000, // 1.5
        0xbfc0_0000, // -1.5
        0x4020_0000, // 2.5
        0xc020_0000, // -2.5
        0x3eff_ffff, // just below 0.5
        0xbf40_0000, // -0.75: below zero, rounds to -1 or -0
        0x3f80_0000, // 1.0
        0xbf80_0000, // -1.0
        0x4effffff, // 2^31 - 128: the largest float below 2^31
        0x4f00_0000, // 2^31
        0xcf00_0000, // -2^31
        0xcf00_0001, // just below -2^31
        0x4f7f_ffff, // the largest float below 2^32
        0x4f80_0000, // 2^32
        0x5eff_ffff, // the largest float below 2^63
        0x5f00_0000, // 2^63
        0xdf00_0000, // -2^63
        0xdf00_0001, // just below -2^63
        0x5f7f_ffff, // the largest float below 2^64
        0x5f80_0000, // 2^64
        0x7f80_0000, // inf
        0xff80_0000, // -inf
        0x7fc0_0000, // quiet NaN
        0x7fc1_2345, // quiet NaN, payload
        0xffc0_0001, // negative quiet NaN, payload
        0x7f80_0001, // signalling NaN
        0xffa0_0001, // negative signalling NaN, payload
        0x7f7f_ffff, // f32::MAX
        0xff7f_ffff, // f32::MIN
        0x0000_0001, // the smallest subnormal
        0x8000_0001, // its negative
        0x0080_0000, // the smallest normal
        0x007f_ffff, // the largest subnormal
        0x4b80_0001, // 2^24 + 2
        0x4b7f_ffff, // 2^24 - 1
        0x3eaa_aaab, // 1/3
        0xc0a0_0000, // -5.0
        0x4140_0000, // 12.0
        0x4049_0fdb, // pi
        0x5000_0000, // 2^33
        0xc770_0000, // -61440
        0x3400_0000, // 2^-23
        0x3c00_0000, // 2^-7
        0x0040_0000, // a subnormal
    ];

    const F64S: [u64; 52] = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x3fe0_0000_0000_0000, // 0.5
        0xbfe0_0000_0000_0000, // -0.5
        0x3ff8_0000_0000_0000, // 1.5
        0xbff8_0000_0000_0000, // -1.5
        0x4004_0000_0000_0000, // 2.5
        0xbfe8_0000_0000_0000, // -0.75
        0x41df_ffff_ffe0_0000, // 2^31 - 1, exactly
        0x41df_ffff_fff0_0000, // 2^31 - 0.5: a tie that rounds out of range
        0x41df_ffff_ffc0_0000, // 2^31 - 2
        0x41e0_0000_0000_0000, // 2^31
        0xc1e0_0000_0000_0000, // -2^31
        0xc1e0_0000_0010_0000, // -2^31 - 0.5: a tie that rounds in range
        0xc1e0_0000_0020_0000, // -2^31 - 1
        0x41ef_ffff_ffe0_0000, // 2^32 - 1
        0x41ef_ffff_fff0_0000, // 2^32 - 0.5
        0x41f0_0000_0000_0000, // 2^32
        0x4340_0000_0000_0001, // 2^53 + 2
        0x43df_ffff_ffff_ffff, // the largest double below 2^63
        0x43e0_0000_0000_0000, // 2^63
        0xc3e0_0000_0000_0000, // -2^63
        0xc3e0_0000_0000_0001, // just below -2^63
        0x43ef_ffff_ffff_ffff, // the largest double below 2^64
        0x43f0_0000_0000_0000, // 2^64
        0x7ff0_0000_0000_0000, // inf
        0xfff0_0000_0000_0000, // -inf
        0x7ff8_0000_0000_0000, // quiet NaN
        0x7ff8_0000_1234_5678, // quiet NaN, payload
        0xfff8_dead_beef_0001, // negative quiet NaN, payload
        0x7ff0_0000_0000_0001, // signalling NaN, low payload: lost in f32
        0xfff4_0000_2000_0000, // negative signalling NaN, high payload
        0x47ef_ffff_e000_0000, // f32::MAX
        0x47ef_ffff_f000_0000, // f32::MAX + half an ulp: a tie
        0x47ef_ffff_efff_ffff, // just below it
        0x47ef_ffff_f000_0001, // just above it
        0x4810_0000_0000_0000, // 2^130: out of the f32 range
        0xc810_0000_0000_0000, // -2^130
        0x7fef_ffff_ffff_ffff, // f64::MAX
        0x36a0_0000_0000_0000, // 2^-149: the smallest f32 subnormal
        0x3690_0000_0000_0000, // 2^-150: a tie to zero
        0x3690_0000_0000_0001, // just above it
        0x3680_0000_0000_0000, // 2^-151
        0xb690_0000_0000_0001, // negative, just above the tie
        0x0000_0000_0000_0001, // the smallest f64 subnormal
        0x8000_0000_0000_0001,
        0x3810_0000_0000_0000, // 2^-126: the smallest normal f32
        0x380f_ffff_ffff_ffff, // just below it
        0x3fd5_5555_5555_5555, // 1/3
        0x3ff0_0000_1000_0000, // 1 + 2^-24: a tie in f32
        0x3ff0_0000_3000_0000, // 1 + 3 * 2^-24: a tie, the other parity
        0x400921fb54442d18, // pi
    ];

    const INTS: [u64; 36] = [
        0,
        1,
        u64::MAX, // -1
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff_8000_0000, // i32::MIN
        0xffff_ffff,
        0x0100_0001, // 2^24 + 1: inexact in f32
        0xffff_ffff_feff_ffff, // -(2^24 + 1)
        0x0100_0003,
        0x7fff_ffc0,
        0x7fff_ff80, // a tie in f32
        0x8000_0040,
        0xffff_ff80,
        0x7fff_ffff_ffff_ffff, // i64::MAX
        0x8000_0000_0000_0000, // i64::MIN
        0x8000_0000_0000_0001,
        0x0020_0000_0000_0001, // 2^53 + 1: inexact in f64
        0xffdf_ffff_ffff_ffff, // -(2^53 + 1)
        0x0020_0000_0000_0003,
        0x7fff_ffff_ffff_fc00, // a tie in f64 below 2^63
        0x7fff_ffff_ffff_fe00,
        0xffff_ffff_ffff_fc00, // a tie in f64 below 2^64 (unsigned)
        0xffff_ffff_ffff_fbff,
        0xffff_ff80_0000_0000, // a tie in f32 below 2^64 (unsigned)
        0xffff_ff7f_ffff_ffff,
        0x7fff_ffbf_ffff_ffff,
        0x4000_0000_0000_0001,
        0x0000_0001_0000_0001,
        0xfedc_ba98_7654_3210,
        0x0123_4567_89ab_cdef,
        0x8000_0080_0000_0000,
        0xc000_0000_0000_0001,
        0x0000_0000_00ff_ffff,
        0x0000_0000_0100_0000,
        0xffff_ffff_ffff_fffe,
    ];

    /// Lane `j` of a run: the special values first, then random ones.
    fn f32_lane(rng: &mut Rng, j: usize) -> f32 {
        if j < F32S.len() {
            return f32::from_bits(F32S[j]);
        }
        let r = rng.next();
        f32::from_bits(match r % 5 {
            0 => r as u32 ^ (r >> 32) as u32,
            4 => F32S[(r >> 8) as usize % F32S.len()],
            // A value of moderate size with a fraction, of either sign.
            1 | 2 => {
                let m = ((r >> 8) % (1 << 24)) as f32;
                let e = ((r >> 40) % 48) as i32 - 16;
                let v = m * 2f32.powi(e - 23);
                (if r & (1 << 63) != 0 { -v } else { v }).to_bits()
            }
            // Near a range boundary of a conversion.
            3 => {
                let b = [0x4effffff_u32, 0x4f00_0000, 0xcf00_0000, 0x4f80_0000, 0x5f00_0000, 0xdf00_0000, 0x5f80_0000][((r >> 8) % 7) as usize];
                b.wrapping_add((r >> 32) as u32 % 5).wrapping_sub(2)
            }
            _ => unreachable!(),
        })
    }

    fn f64_lane(rng: &mut Rng, j: usize) -> f64 {
        if j < F64S.len() {
            return f64::from_bits(F64S[j]);
        }
        let r = rng.next();
        f64::from_bits(match r % 5 {
            0 => r,
            4 => F64S[(r >> 8) as usize % F64S.len()],
            1 | 2 => {
                let m = ((r >> 8) % (1 << 53)) as f64;
                let e = ((r >> 61) as i32) * 12 - 20;
                let v = m * 2f64.powi(e - 52);
                (if rng.next() & 1 != 0 { -v } else { v }).to_bits()
            }
            3 => {
                let b = [
                    0x41df_ffff_ffe0_0000_u64,
                    0x41e0_0000_0000_0000,
                    0xc1e0_0000_0000_0000,
                    0x41f0_0000_0000_0000,
                    0x43e0_0000_0000_0000,
                    0xc3e0_0000_0000_0000,
                    0x43f0_0000_0000_0000,
                    0x47ef_ffff_f000_0000,
                    0x3690_0000_0000_0000,
                ][((r >> 8) % 9) as usize];
                b.wrapping_add((r >> 32) % 5).wrapping_sub(2)
            }
            _ => unreachable!(),
        })
    }

    fn int_lane(rng: &mut Rng, j: usize) -> u64 {
        if j < INTS.len() {
            return INTS[j];
        }
        let r = rng.next();
        match r % 5 {
            0 => rng.next(),
            4 => INTS[(r >> 8) as usize % INTS.len()],
            1 => rng.next() >> (r >> 58),
            2 => (rng.next() >> (r >> 58)).wrapping_neg(),
            // Near a power of two, where a float rounds.
            _ => (1u64 << ((r >> 8) % 64)).wrapping_add((r >> 16) % 9).wrapping_sub(4),
        }
    }

    fn masks(rng: &mut Rng, round: usize) -> u16 {
        match round % 6 {
            0 => 0xffff,
            1 => 0,
            2 => 0x5555,
            3 => 0xa5c3,
            _ => rng.next() as u16,
        }
    }

    struct Inputs {
        a: [f32; 16],
        b: [f32; 16],
        c: [f64; 8],
        d: [f64; 8],
        i: [u64; 8],
        k: u16,
        src: [u64; 8],
    }

    const ROUNDS: usize = 96;

    fn inputs(rng: &mut Rng, round: usize) -> Inputs {
        let a: [f32; 16] = std::array::from_fn(|l| f32_lane(rng, round * 16 + l));
        let c: [f64; 8] = std::array::from_fn(|l| f64_lane(rng, round * 8 + l));
        // A second operand per lane: `a` itself, its negation (`+0.0`
        // against `-0.0`, a NaN against its negation), a neighbour, a
        // special value or a random one.
        let b = std::array::from_fn(|l| match rng.next() % 5 {
            0 => a[l],
            1 => -a[l],
            2 => a[l ^ 1],
            3 => f32::from_bits(F32S[rng.next() as usize % F32S.len()]),
            _ => f32_lane(rng, usize::MAX),
        });
        let d = std::array::from_fn(|l| match rng.next() % 5 {
            0 => c[l],
            1 => -c[l],
            2 => c[l ^ 1],
            3 => f64::from_bits(F64S[rng.next() as usize % F64S.len()]),
            _ => f64_lane(rng, usize::MAX),
        });
        let i = std::array::from_fn(|l| int_lane(rng, round * 8 + l));
        let k = masks(rng, round);
        let src = std::array::from_fn(|_| rng.next());
        Inputs { a, b, c, d, i, k, src }
    }

    // ------------------------------------------------- max, min, permutevar

    #[target_feature(enable = "avx512f")]
    unsafe fn max_min(h: &mut Digest, x: &Inputs) {
        unsafe {
            let (a, b): (__m512, __m512) = (transmute(x.a), transmute(x.b));
            let (c, d): (__m512d, __m512d) = (transmute(x.c), transmute(x.d));
            let s: __m512 = transmute(x.src);
            let sd: __m512d = transmute(x.src);
            let (k, k8) = (x.k, x.k as u8);
            h.add(_mm512_max_ps(a, b));
            h.add(_mm512_min_ps(a, b));
            h.add(_mm512_max_ps(b, a));
            h.add(_mm512_min_ps(b, a));
            h.add(_mm512_max_round_ps::<_MM_FROUND_NO_EXC>(a, b));
            h.add(_mm512_min_round_ps::<_MM_FROUND_CUR_DIRECTION>(a, b));
            h.add(_mm512_mask_max_ps(s, k, a, b));
            h.add(_mm512_maskz_min_ps(k, a, b));
            h.add(_mm512_max_pd(c, d));
            h.add(_mm512_min_pd(c, d));
            h.add(_mm512_max_pd(d, c));
            h.add(_mm512_min_pd(d, c));
            h.add(_mm512_max_round_pd::<_MM_FROUND_CUR_DIRECTION>(c, d));
            h.add(_mm512_min_round_pd::<_MM_FROUND_NO_EXC>(c, d));
            h.add(_mm512_mask_min_pd(sd, k8, c, d));
            h.add(_mm512_maskz_max_pd(k8, c, d));
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn permutevar(h: &mut Digest, x: &Inputs, rng: &mut Rng) {
        unsafe {
            let a: __m512 = transmute(x.a);
            let c: __m512d = transmute(x.c);
            // Every bit of the control, not only the ones that select.
            let idx: __m512i = transmute::<[u64; 8], _>(std::array::from_fn(|_| rng.next()));
            h.add(_mm512_permutevar_ps(a, idx));
            h.add(_mm512_mask_permutevar_ps(a, x.k, a, idx));
            h.add(_mm512_maskz_permutevar_ps(x.k, a, idx));
            h.add(_mm512_permutevar_pd(c, idx));
            h.add(_mm512_mask_permutevar_pd(c, x.k as u8, c, idx));
            h.add(_mm512_maskz_permutevar_pd(x.k as u8, c, idx));
        }
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn estimates(h: &mut Digest, x: &Inputs) {
        unsafe {
            let a: __m512 = transmute(x.a);
            let c: __m512d = transmute(x.c);
            let (s, sd): (__m512, __m512d) = (transmute(x.src), transmute(x.src));
            let (k, k8) = (x.k, x.k as u8);
            let (a8, a4): (__m256, __m128) = (_mm512_castps512_ps256(a), _mm512_castps512_ps128(a));
            let (c4, c2): (__m256d, __m128d) = (_mm512_castpd512_pd256(c), _mm512_castpd512_pd128(c));
            let (s8, s4): (__m256, __m128) = (_mm512_castps512_ps256(s), _mm512_castps512_ps128(s));
            let (sd4, sd2): (__m256d, __m128d) = (_mm512_castpd512_pd256(sd), _mm512_castpd512_pd128(sd));
            h.add(_mm512_rcp14_ps(a));
            h.add(_mm512_mask_rcp14_ps(s, k, a));
            h.add(_mm512_maskz_rcp14_ps(k, a));
            h.add(_mm256_rcp14_ps(a8));
            h.add(_mm256_mask_rcp14_ps(s8, k8, a8));
            h.add(_mm_rcp14_ps(a4));
            h.add(_mm_maskz_rcp14_ps(k8, a4));
            h.add(_mm512_rcp14_pd(c));
            h.add(_mm512_mask_rcp14_pd(sd, k8, c));
            h.add(_mm256_rcp14_pd(c4));
            h.add(_mm256_maskz_rcp14_pd(k8, c4));
            h.add(_mm_rcp14_pd(c2));
            h.add(_mm_mask_rcp14_pd(sd2, k8, c2));
            h.add(_mm512_rsqrt14_ps(a));
            h.add(_mm512_maskz_rsqrt14_ps(k, a));
            h.add(_mm256_rsqrt14_ps(a8));
            h.add(_mm256_mask_rsqrt14_ps(s8, k8, a8));
            h.add(_mm_rsqrt14_ps(a4));
            h.add(_mm_mask_rsqrt14_ps(s4, k8, a4));
            h.add(_mm512_rsqrt14_pd(c));
            h.add(_mm512_mask_rsqrt14_pd(sd, k8, c));
            h.add(_mm256_rsqrt14_pd(c4));
            h.add(_mm256_mask_rsqrt14_pd(sd4, k8, c4));
            h.add(_mm_rsqrt14_pd(c2));
            h.add(_mm_maskz_rsqrt14_pd(k8, c2));
        }
    }

    // ------------------------------------------------------------ conversions

    /// `f32` lanes to `i32`/`u32` (AVX512F) and to `i64`/`u64` (AVX512DQ).
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    unsafe fn cvt_from_f32(h: &mut Digest, x: &Inputs) {
        unsafe {
            let a: __m512 = transmute(x.a);
            let s: __m512i = transmute(x.src);
            let (k, k8) = (x.k, x.k as u8);
            let (a8, a4) = (_mm512_castps512_ps256(a), _mm512_castps512_ps128(a));
            let (s8, s4) = (_mm512_castsi512_si256(s), _mm512_castsi512_si128(s));
            // to i32
            h.add(_mm512_cvtps_epi32(a));
            h.add(_mm512_mask_cvtps_epi32(s, k, a));
            h.add(_mm512_maskz_cvtps_epi32(k, a));
            h.add(_mm512_cvt_roundps_epi32::<8>(a));
            h.add(_mm512_cvt_roundps_epi32::<9>(a));
            h.add(_mm512_cvt_roundps_epi32::<10>(a));
            h.add(_mm512_cvt_roundps_epi32::<11>(a));
            h.add(_mm512_mask_cvt_roundps_epi32::<9>(s, k, a));
            h.add(_mm512_maskz_cvt_roundps_epi32::<4>(k, a));
            h.add(_mm512_cvttps_epi32(a));
            h.add(_mm512_mask_cvttps_epi32(s, k, a));
            h.add(_mm512_maskz_cvttps_epi32(k, a));
            h.add(_mm512_cvtt_roundps_epi32::<8>(a));
            // to u32
            h.add(_mm512_cvtps_epu32(a));
            h.add(_mm512_mask_cvtps_epu32(s, k, a));
            h.add(_mm512_cvt_roundps_epu32::<9>(a));
            h.add(_mm512_cvt_roundps_epu32::<10>(a));
            h.add(_mm512_cvt_roundps_epu32::<11>(a));
            h.add(_mm512_maskz_cvt_roundps_epu32::<8>(k, a));
            h.add(_mm256_cvtps_epu32(a8));
            h.add(_mm256_mask_cvtps_epu32(s8, k8, a8));
            h.add(_mm_cvtps_epu32(a4));
            h.add(_mm_maskz_cvtps_epu32(k8, a4));
            h.add(_mm512_cvttps_epu32(a));
            h.add(_mm512_maskz_cvttps_epu32(k, a));
            h.add(_mm512_cvtt_roundps_epu32::<8>(a));
            h.add(_mm256_cvttps_epu32(a8));
            h.add(_mm256_maskz_cvttps_epu32(k8, a8));
            h.add(_mm_cvttps_epu32(a4));
            h.add(_mm_mask_cvttps_epu32(s4, k8, a4));
            // to i64 and u64
            h.add(_mm512_cvtps_epi64(a8));
            h.add(_mm512_mask_cvtps_epi64(s, k8, a8));
            h.add(_mm512_cvt_roundps_epi64::<9>(a8));
            h.add(_mm512_cvt_roundps_epi64::<10>(a8));
            h.add(_mm512_maskz_cvt_roundps_epi64::<11>(k8, a8));
            h.add(_mm256_cvtps_epi64(a4));
            h.add(_mm256_mask_cvtps_epi64(s8, k8, a4));
            h.add(_mm_cvtps_epi64(a4));
            h.add(_mm_maskz_cvtps_epi64(k8, a4));
            h.add(_mm512_cvtps_epu64(a8));
            h.add(_mm512_cvt_roundps_epu64::<9>(a8));
            h.add(_mm512_cvt_roundps_epu64::<10>(a8));
            h.add(_mm512_cvt_roundps_epu64::<11>(a8));
            h.add(_mm512_mask_cvt_roundps_epu64::<8>(s, k8, a8));
            h.add(_mm256_cvtps_epu64(a4));
            h.add(_mm_cvtps_epu64(a4));
            h.add(_mm_mask_cvtps_epu64(s4, k8, a4));
            h.add(_mm512_cvttps_epi64(a8));
            h.add(_mm512_maskz_cvttps_epi64(k8, a8));
            h.add(_mm512_cvtt_roundps_epi64::<8>(a8));
            h.add(_mm256_cvttps_epi64(a4));
            h.add(_mm_cvttps_epi64(a4));
            h.add(_mm_mask_cvttps_epi64(s4, k8, a4));
            h.add(_mm512_cvttps_epu64(a8));
            h.add(_mm512_mask_cvttps_epu64(s, k8, a8));
            h.add(_mm256_cvttps_epu64(a4));
            h.add(_mm256_maskz_cvttps_epu64(k8, a4));
            h.add(_mm_cvttps_epu64(a4));
        }
    }

    /// `f64` lanes to `i32`/`u32` (AVX512F) and to `i64`/`u64` (AVX512DQ).
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    unsafe fn cvt_from_f64(h: &mut Digest, x: &Inputs) {
        unsafe {
            let c: __m512d = transmute(x.c);
            let s: __m512i = transmute(x.src);
            let k8 = x.k as u8;
            let (c4, c2) = (_mm512_castpd512_pd256(c), _mm512_castpd512_pd128(c));
            let (s8, s4) = (_mm512_castsi512_si256(s), _mm512_castsi512_si128(s));
            // to i32
            h.add(_mm512_cvtpd_epi32(c));
            h.add(_mm512_mask_cvtpd_epi32(s8, k8, c));
            h.add(_mm512_maskz_cvtpd_epi32(k8, c));
            h.add(_mm512_cvt_roundpd_epi32::<8>(c));
            h.add(_mm512_cvt_roundpd_epi32::<9>(c));
            h.add(_mm512_cvt_roundpd_epi32::<10>(c));
            h.add(_mm512_cvt_roundpd_epi32::<11>(c));
            h.add(_mm512_mask_cvt_roundpd_epi32::<10>(s8, k8, c));
            h.add(_mm_mask_cvtpd_epi32(s4, k8, c2));
            h.add(_mm_maskz_cvtpd_epi32(k8, c2));
            h.add(_mm512_cvttpd_epi32(c));
            h.add(_mm512_mask_cvttpd_epi32(s8, k8, c));
            h.add(_mm512_maskz_cvttpd_epi32(k8, c));
            h.add(_mm512_cvtt_roundpd_epi32::<8>(c));
            h.add(_mm_mask_cvttpd_epi32(s4, k8, c2));
            h.add(_mm_maskz_cvttpd_epi32(k8, c2));
            // to u32
            h.add(_mm512_cvtpd_epu32(c));
            h.add(_mm512_mask_cvtpd_epu32(s8, k8, c));
            h.add(_mm512_cvt_roundpd_epu32::<9>(c));
            h.add(_mm512_cvt_roundpd_epu32::<10>(c));
            h.add(_mm512_cvt_roundpd_epu32::<11>(c));
            h.add(_mm512_maskz_cvt_roundpd_epu32::<4>(k8, c));
            h.add(_mm256_cvtpd_epu32(c4));
            h.add(_mm256_maskz_cvtpd_epu32(k8, c4));
            h.add(_mm_cvtpd_epu32(c2));
            h.add(_mm_mask_cvtpd_epu32(s4, k8, c2));
            h.add(_mm512_cvttpd_epu32(c));
            h.add(_mm512_maskz_cvttpd_epu32(k8, c));
            h.add(_mm512_cvtt_roundpd_epu32::<8>(c));
            h.add(_mm256_cvttpd_epu32(c4));
            h.add(_mm256_mask_cvttpd_epu32(s4, k8, c4));
            h.add(_mm_cvttpd_epu32(c2));
            h.add(_mm_maskz_cvttpd_epu32(k8, c2));
            // to i64 and u64
            h.add(_mm512_cvtpd_epi64(c));
            h.add(_mm512_mask_cvtpd_epi64(s, k8, c));
            h.add(_mm512_cvt_roundpd_epi64::<9>(c));
            h.add(_mm512_cvt_roundpd_epi64::<10>(c));
            h.add(_mm512_cvt_roundpd_epi64::<11>(c));
            h.add(_mm512_maskz_cvt_roundpd_epi64::<8>(k8, c));
            h.add(_mm256_cvtpd_epi64(c4));
            h.add(_mm256_maskz_cvtpd_epi64(k8, c4));
            h.add(_mm_cvtpd_epi64(c2));
            h.add(_mm_mask_cvtpd_epi64(s4, k8, c2));
            h.add(_mm512_cvtpd_epu64(c));
            h.add(_mm512_maskz_cvtpd_epu64(k8, c));
            h.add(_mm512_cvt_roundpd_epu64::<9>(c));
            h.add(_mm512_cvt_roundpd_epu64::<10>(c));
            h.add(_mm512_cvt_roundpd_epu64::<11>(c));
            h.add(_mm256_cvtpd_epu64(c4));
            h.add(_mm256_mask_cvtpd_epu64(s8, k8, c4));
            h.add(_mm_cvtpd_epu64(c2));
            h.add(_mm512_cvttpd_epi64(c));
            h.add(_mm512_mask_cvttpd_epi64(s, k8, c));
            h.add(_mm512_cvtt_roundpd_epi64::<8>(c));
            h.add(_mm256_cvttpd_epi64(c4));
            h.add(_mm_cvttpd_epi64(c2));
            h.add(_mm_maskz_cvttpd_epi64(k8, c2));
            h.add(_mm512_cvttpd_epu64(c));
            h.add(_mm512_maskz_cvttpd_epu64(k8, c));
            h.add(_mm256_cvttpd_epu64(c4));
            h.add(_mm256_mask_cvttpd_epu64(s8, k8, c4));
            h.add(_mm_cvttpd_epu64(c2));
        }
    }

    /// `f32` <-> `f64`.
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn cvt_float(h: &mut Digest, x: &Inputs) {
        unsafe {
            let a: __m512 = transmute(x.a);
            let c: __m512d = transmute(x.c);
            let (s, sd): (__m512, __m512d) = (transmute(x.src), transmute(x.src));
            let k8 = x.k as u8;
            let a8 = _mm512_castps512_ps256(a);
            let (s8, s4) = (_mm512_castps512_ps256(s), _mm512_castps512_ps128(s));
            h.add(_mm512_cvtps_pd(a8));
            h.add(_mm512_mask_cvtps_pd(sd, k8, a8));
            h.add(_mm512_maskz_cvtps_pd(k8, a8));
            h.add(_mm512_cvt_roundps_pd::<8>(a8));
            h.add(_mm512_cvtpslo_pd(a));
            h.add(_mm512_mask_cvtpslo_pd(sd, k8, a));
            h.add(_mm512_cvtpd_ps(c));
            h.add(_mm512_mask_cvtpd_ps(s8, k8, c));
            h.add(_mm512_maskz_cvtpd_ps(k8, c));
            h.add(_mm512_cvt_roundpd_ps::<8>(c));
            h.add(_mm512_cvt_roundpd_ps::<9>(c));
            h.add(_mm512_cvt_roundpd_ps::<10>(c));
            h.add(_mm512_cvt_roundpd_ps::<11>(c));
            h.add(_mm512_mask_cvt_roundpd_ps::<11>(s8, k8, c));
            h.add(_mm512_maskz_cvt_roundpd_ps::<4>(k8, c));
            h.add(_mm512_cvtpd_pslo(c));
            h.add(_mm512_mask_cvtpd_pslo(s, k8, c));
            h.add(_mm_mask_cvtpd_ps(s4, k8, _mm512_castpd512_pd128(c)));
            h.add(_mm_maskz_cvtpd_ps(k8, _mm512_castpd512_pd128(c)));
        }
    }

    /// Integer lanes to `f32`/`f64` (`sitofp.round`, `uitofp.round`,
    /// `cvt{,u}qq2ps.128`).
    #[target_feature(enable = "avx512f,avx512vl,avx512dq")]
    unsafe fn cvt_from_int(h: &mut Digest, x: &Inputs) {
        unsafe {
            let i: __m512i = transmute(x.i);
            let s: __m512 = transmute(x.src);
            let k8 = x.k as u8;
            let (i4, i2) = (_mm512_castsi512_si256(i), _mm512_castsi512_si128(i));
            // 32-bit lanes: the `_round` forms only.
            h.add(_mm512_cvt_roundepi32_ps::<8>(i));
            h.add(_mm512_cvt_roundepi32_ps::<9>(i));
            h.add(_mm512_cvt_roundepi32_ps::<10>(i));
            h.add(_mm512_cvt_roundepi32_ps::<11>(i));
            h.add(_mm512_mask_cvt_roundepi32_ps::<4>(s, x.k, i));
            h.add(_mm512_cvt_roundepu32_ps::<8>(i));
            h.add(_mm512_cvt_roundepu32_ps::<9>(i));
            h.add(_mm512_cvt_roundepu32_ps::<10>(i));
            h.add(_mm512_cvt_roundepu32_ps::<11>(i));
            h.add(_mm512_maskz_cvt_roundepu32_ps::<4>(x.k, i));
            // 64-bit lanes
            h.add(_mm512_cvtepi64_pd(i));
            h.add(_mm512_cvt_roundepi64_pd::<9>(i));
            h.add(_mm512_cvt_roundepi64_pd::<10>(i));
            h.add(_mm512_cvt_roundepi64_pd::<11>(i));
            h.add(_mm256_cvtepi64_pd(i4));
            h.add(_mm_cvtepi64_pd(i2));
            h.add(_mm512_cvtepu64_pd(i));
            h.add(_mm512_cvt_roundepu64_pd::<9>(i));
            h.add(_mm512_cvt_roundepu64_pd::<10>(i));
            h.add(_mm512_cvt_roundepu64_pd::<11>(i));
            h.add(_mm256_cvtepu64_pd(i4));
            h.add(_mm_cvtepu64_pd(i2));
            h.add(_mm512_cvtepi64_ps(i));
            h.add(_mm512_cvt_roundepi64_ps::<8>(i));
            h.add(_mm512_cvt_roundepi64_ps::<9>(i));
            h.add(_mm512_cvt_roundepi64_ps::<10>(i));
            h.add(_mm512_cvt_roundepi64_ps::<11>(i));
            h.add(_mm256_cvtepi64_ps(i4));
            h.add(_mm_cvtepi64_ps(i2));
            h.add(_mm_mask_cvtepi64_ps(_mm512_castps512_ps128(s), k8, i2));
            h.add(_mm_maskz_cvtepi64_ps(k8, i2));
            h.add(_mm512_cvtepu64_ps(i));
            h.add(_mm512_cvt_roundepu64_ps::<8>(i));
            h.add(_mm512_cvt_roundepu64_ps::<9>(i));
            h.add(_mm512_cvt_roundepu64_ps::<10>(i));
            h.add(_mm512_cvt_roundepu64_ps::<11>(i));
            h.add(_mm256_cvtepu64_ps(i4));
            h.add(_mm_cvtepu64_ps(i2));
            h.add(_mm_mask_cvtepu64_ps(_mm512_castps512_ps128(s), k8, i2));
        }
    }

    // ------------------------------------------------------- gathers, scatters

    #[cfg(unix)]
    mod guard {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        pub const PAGE: usize = 4096;
        #[cfg(target_os = "macos")]
        const MAP_ANON: i32 = 0x1000;
        #[cfg(not(target_os = "macos"))]
        const MAP_ANON: i32 = 0x20;

        /// Three pages, the outer two `PROT_NONE`.
        pub struct Guarded(*mut u8);
        impl Guarded {
            pub fn new() -> Self {
                unsafe {
                    let p = mmap(std::ptr::null_mut(), 3 * PAGE, 3, 2 | MAP_ANON, -1, 0);
                    assert!(p as isize != -1, "mmap");
                    assert_eq!(mprotect(p, PAGE, 0), 0, "mprotect");
                    assert_eq!(mprotect(p.cast::<u8>().add(2 * PAGE).cast(), PAGE, 0), 0, "mprotect");
                    Guarded(p.cast())
                }
            }
            /// The middle of the readable page.
            pub fn mid(&self) -> *mut u8 {
                unsafe { self.0.add(PAGE + PAGE / 2) }
            }
            pub fn page(&self) -> &mut [u8] {
                unsafe { std::slice::from_raw_parts_mut(self.0.add(PAGE), PAGE) }
            }
        }
        impl Drop for Guarded {
            fn drop(&mut self) {
                unsafe { munmap(self.0.cast(), 3 * PAGE) };
            }
        }
    }

    /// Element offsets from the middle of the page for a run: in bounds
    /// where the mask is set (some repeated, so that scatters overlap),
    /// and where it is clear, on a guard page or far outside the mapping.
    fn offsets(rng: &mut Rng, k: u16, n: usize, elem: i64, scale: i64) -> [i64; 16] {
        let half = (guard::PAGE / 2) as i64;
        std::array::from_fn(|l| {
            let r = rng.next();
            if l < n && k & (1 << l) != 0 {
                // A byte offset in the page, with room for one element.
                let byte = if r % 3 == 0 { ((l as i64 * 13) % 6) * elem } else { (r >> 8) as i64 % (2 * half - elem - 16) - half + 8 };
                byte.div_euclid(scale)
            } else {
                match r % 4 {
                    0 => (half + 8 + (r >> 20) as i64 % 1024) / scale,
                    1 => -(half + 8 + (r >> 20) as i64 % 1024) / scale,
                    2 => i32::MIN as i64,
                    _ => i32::MAX as i64,
                }
            }
        })
    }

    fn i32s(o: &[i64; 16]) -> __m512i {
        unsafe { transmute::<[i32; 16], _>(std::array::from_fn(|l| o[l] as i32)) }
    }

    fn i64s(o: &[i64; 16]) -> __m512i {
        unsafe { transmute::<[i64; 8], _>(std::array::from_fn(|l| o[l])) }
    }

    /// Every gather: the 512-bit ones of AVX512F and the `mmask` ones of
    /// AVX512VL, with element scales and byte scales.
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn gathers(h: &mut Digest, g: &guard::Guarded, x: &Inputs, rng: &mut Rng) {
        unsafe {
            let base = g.mid();
            let (k, k8) = (x.k, x.k as u8);
            let s: __m512i = transmute(x.src);
            let (sf, sd): (__m512, __m512d) = (transmute(x.src), transmute(x.src));
            // The unmasked forms read every lane: only the masked ones get
            // lanes that point outside the page.
            macro_rules! run {
                ($n:expr, $elem:expr, $scale:literal, $idx:ident, $call:expr) => {{
                    let masked = stringify!($call).contains("mask");
                    let o = offsets(rng, if masked { k } else { 0xffff }, $n, $elem, $scale);
                    let $idx = if stringify!($idx).starts_with('q') { i64s(&o) } else { i32s(&o) };
                    h.add($call);
                }};
            }
            let p = base as *const u8;
            run!(16, 4, 4, d, _mm512_i32gather_ps::<4>(d, p as *const f32));
            run!(16, 4, 1, d, _mm512_mask_i32gather_ps::<1>(sf, k, d, p as *const f32));
            run!(8, 8, 8, d, _mm512_i32gather_pd::<8>(_mm512_castsi512_si256(d), p as *const f64));
            run!(8, 8, 2, d, _mm512_mask_i32gather_pd::<2>(sd, k8, _mm512_castsi512_si256(d), p as *const f64));
            run!(8, 4, 4, q, _mm512_i64gather_ps::<4>(q, p as *const f32));
            run!(8, 4, 1, q, _mm512_mask_i64gather_ps::<1>(_mm512_castps512_ps256(sf), k8, q, p as *const f32));
            run!(8, 8, 8, q, _mm512_i64gather_pd::<8>(q, p as *const f64));
            run!(8, 8, 8, q, _mm512_mask_i64gather_pd::<8>(sd, k8, q, p as *const f64));
            run!(16, 4, 4, d, _mm512_i32gather_epi32::<4>(d, p as *const i32));
            run!(16, 4, 2, d, _mm512_mask_i32gather_epi32::<2>(s, k, d, p as *const i32));
            run!(8, 8, 8, d, _mm512_i32gather_epi64::<8>(_mm512_castsi512_si256(d), p as *const i64));
            run!(8, 8, 1, d, _mm512_mask_i32gather_epi64::<1>(s, k8, _mm512_castsi512_si256(d), p as *const i64));
            run!(8, 4, 4, q, _mm512_i64gather_epi32::<4>(q, p as *const i32));
            run!(8, 4, 4, q, _mm512_mask_i64gather_epi32::<4>(_mm512_castsi512_si256(s), k8, q, p as *const i32));
            run!(8, 8, 8, q, _mm512_i64gather_epi64::<8>(q, p as *const i64));
            run!(8, 8, 2, q, _mm512_mask_i64gather_epi64::<2>(s, k8, q, p as *const i64));
            // AVX512VL: (src, k, vindex, base)
            let (s4, s8) = (_mm512_castsi512_si128(s), _mm512_castsi512_si256(s));
            let (f4, f8) = (_mm512_castps512_ps128(sf), _mm512_castps512_ps256(sf));
            let (d2, d4) = (_mm512_castpd512_pd128(sd), _mm512_castpd512_pd256(sd));
            run!(4, 4, 4, d, _mm_mmask_i32gather_ps::<4>(f4, k8, _mm512_castsi512_si128(d), p as *const f32));
            run!(8, 4, 1, d, _mm256_mmask_i32gather_ps::<1>(f8, k8, _mm512_castsi512_si256(d), p as *const f32));
            run!(2, 8, 8, d, _mm_mmask_i32gather_pd::<8>(d2, k8, _mm512_castsi512_si128(d), p as *const f64));
            run!(4, 8, 8, d, _mm256_mmask_i32gather_pd::<8>(d4, k8, _mm512_castsi512_si128(d), p as *const f64));
            run!(4, 4, 2, d, _mm_mmask_i32gather_epi32::<2>(s4, k8, _mm512_castsi512_si128(d), p as *const i32));
            run!(8, 4, 4, d, _mm256_mmask_i32gather_epi32::<4>(s8, k8, _mm512_castsi512_si256(d), p as *const i32));
            run!(2, 8, 1, d, _mm_mmask_i32gather_epi64::<1>(s4, k8, _mm512_castsi512_si128(d), p as *const i64));
            run!(4, 8, 8, d, _mm256_mmask_i32gather_epi64::<8>(s8, k8, _mm512_castsi512_si128(d), p as *const i64));
            run!(2, 4, 4, q, _mm_mmask_i64gather_ps::<4>(f4, k8, _mm512_castsi512_si128(q), p as *const f32));
            run!(4, 4, 4, q, _mm256_mmask_i64gather_ps::<4>(f4, k8, _mm512_castsi512_si256(q), p as *const f32));
            run!(2, 8, 8, q, _mm_mmask_i64gather_pd::<8>(d2, k8, _mm512_castsi512_si128(q), p as *const f64));
            run!(4, 8, 2, q, _mm256_mmask_i64gather_pd::<2>(d4, k8, _mm512_castsi512_si256(q), p as *const f64));
            run!(2, 4, 1, q, _mm_mmask_i64gather_epi32::<1>(s4, k8, _mm512_castsi512_si128(q), p as *const i32));
            run!(4, 4, 4, q, _mm256_mmask_i64gather_epi32::<4>(s4, k8, _mm512_castsi512_si256(q), p as *const i32));
            run!(2, 8, 8, q, _mm_mmask_i64gather_epi64::<8>(s4, k8, _mm512_castsi512_si128(q), p as *const i64));
            run!(4, 8, 8, q, _mm256_mmask_i64gather_epi64::<8>(s8, k8, _mm512_castsi512_si256(q), p as *const i64));
            // 64-bit indices from a NULL base: absolute addresses where the
            // mask is set, NULL where it is clear.
            let abs: [i64; 8] = std::array::from_fn(|l| {
                if k8 & (1 << l) != 0 { base.add(8 * (rng.next() % 64) as usize) as i64 } else { 0 }
            });
            let q: __m512i = transmute(abs);
            h.add(_mm512_mask_i64gather_pd::<1>(sd, k8, q, std::ptr::null()));
            h.add(_mm512_mask_i64gather_epi32::<1>(s8, k8, q, std::ptr::null()));
            h.add(_mm256_mmask_i64gather_epi64::<1>(s8, k8, _mm512_castsi512_si256(q), std::ptr::null()));
        }
    }

    /// Every scatter, into the page: each run hashes the whole page.
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn scatters(h: &mut Digest, g: &guard::Guarded, x: &Inputs, rng: &mut Rng) {
        unsafe {
            let base = g.mid();
            let (k, k8) = (x.k, x.k as u8);
            let s: __m512i = transmute(x.src);
            let (sf, sd): (__m512, __m512d) = (transmute(x.src), transmute(x.src));
            // The unmasked forms write every lane: only the masked ones get
            // lanes that point outside the page.
            macro_rules! run {
                ($n:expr, $elem:expr, $scale:literal, $idx:ident, $call:expr) => {{
                    let masked = stringify!($call).contains("mask");
                    let o = offsets(rng, if masked { k } else { 0xffff }, $n, $elem, $scale);
                    let $idx = if stringify!($idx).starts_with('q') { i64s(&o) } else { i32s(&o) };
                    $call;
                    h.add(g.page().iter().fold(0u64, |a, &b| (a ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)));
                }};
            }
            let p = base;
            run!(16, 4, 4, d, _mm512_i32scatter_ps::<4>(p as *mut f32, d, sf));
            run!(16, 4, 1, d, _mm512_mask_i32scatter_ps::<1>(p as *mut f32, k, d, sf));
            run!(8, 8, 8, d, _mm512_i32scatter_pd::<8>(p as *mut f64, _mm512_castsi512_si256(d), sd));
            run!(8, 8, 2, d, _mm512_mask_i32scatter_pd::<2>(p as *mut f64, k8, _mm512_castsi512_si256(d), sd));
            run!(8, 4, 4, q, _mm512_i64scatter_ps::<4>(p as *mut f32, q, _mm512_castps512_ps256(sf)));
            run!(8, 4, 1, q, _mm512_mask_i64scatter_ps::<1>(p as *mut f32, k8, q, _mm512_castps512_ps256(sf)));
            run!(8, 8, 8, q, _mm512_i64scatter_pd::<8>(p as *mut f64, q, sd));
            run!(8, 8, 8, q, _mm512_mask_i64scatter_pd::<8>(p as *mut f64, k8, q, sd));
            run!(16, 4, 4, d, _mm512_i32scatter_epi32::<4>(p as *mut i32, d, s));
            run!(16, 4, 2, d, _mm512_mask_i32scatter_epi32::<2>(p as *mut i32, k, d, s));
            run!(8, 8, 8, d, _mm512_i32scatter_epi64::<8>(p as *mut i64, _mm512_castsi512_si256(d), s));
            run!(8, 8, 1, d, _mm512_mask_i32scatter_epi64::<1>(p as *mut i64, k8, _mm512_castsi512_si256(d), s));
            run!(8, 4, 4, q, _mm512_i64scatter_epi32::<4>(p as *mut i32, q, _mm512_castsi512_si256(s)));
            run!(8, 4, 4, q, _mm512_mask_i64scatter_epi32::<4>(p as *mut i32, k8, q, _mm512_castsi512_si256(s)));
            run!(8, 8, 8, q, _mm512_i64scatter_epi64::<8>(p as *mut i64, q, s));
            run!(8, 8, 2, q, _mm512_mask_i64scatter_epi64::<2>(p as *mut i64, k8, q, s));
            // AVX512VL: (base, [k,] vindex, a)
            let (s4, s8) = (_mm512_castsi512_si128(s), _mm512_castsi512_si256(s));
            let (f4, f8) = (_mm512_castps512_ps128(sf), _mm512_castps512_ps256(sf));
            let (d2, d4) = (_mm512_castpd512_pd128(sd), _mm512_castpd512_pd256(sd));
            run!(4, 4, 4, d, _mm_i32scatter_ps::<4>(p as *mut f32, _mm512_castsi512_si128(d), f4));
            run!(4, 4, 1, d, _mm_mask_i32scatter_ps::<1>(p as *mut f32, k8, _mm512_castsi512_si128(d), f4));
            run!(8, 4, 4, d, _mm256_i32scatter_ps::<4>(p as *mut f32, _mm512_castsi512_si256(d), f8));
            run!(8, 4, 2, d, _mm256_mask_i32scatter_ps::<2>(p as *mut f32, k8, _mm512_castsi512_si256(d), f8));
            run!(2, 8, 8, d, _mm_i32scatter_pd::<8>(p as *mut f64, _mm512_castsi512_si128(d), d2));
            run!(2, 8, 8, d, _mm_mask_i32scatter_pd::<8>(p as *mut f64, k8, _mm512_castsi512_si128(d), d2));
            run!(4, 8, 8, d, _mm256_i32scatter_pd::<8>(p as *mut f64, _mm512_castsi512_si128(d), d4));
            run!(4, 8, 1, d, _mm256_mask_i32scatter_pd::<1>(p as *mut f64, k8, _mm512_castsi512_si128(d), d4));
            run!(4, 4, 4, d, _mm_i32scatter_epi32::<4>(p as *mut i32, _mm512_castsi512_si128(d), s4));
            run!(4, 4, 4, d, _mm_mask_i32scatter_epi32::<4>(p as *mut i32, k8, _mm512_castsi512_si128(d), s4));
            run!(8, 4, 4, d, _mm256_i32scatter_epi32::<4>(p as *mut i32, _mm512_castsi512_si256(d), s8));
            run!(8, 4, 1, d, _mm256_mask_i32scatter_epi32::<1>(p as *mut i32, k8, _mm512_castsi512_si256(d), s8));
            run!(2, 8, 8, d, _mm_i32scatter_epi64::<8>(p as *mut i64, _mm512_castsi512_si128(d), s4));
            run!(2, 8, 2, d, _mm_mask_i32scatter_epi64::<2>(p as *mut i64, k8, _mm512_castsi512_si128(d), s4));
            run!(4, 8, 8, d, _mm256_i32scatter_epi64::<8>(p as *mut i64, _mm512_castsi512_si128(d), s8));
            run!(4, 8, 8, d, _mm256_mask_i32scatter_epi64::<8>(p as *mut i64, k8, _mm512_castsi512_si128(d), s8));
            run!(2, 4, 4, q, _mm_i64scatter_ps::<4>(p as *mut f32, _mm512_castsi512_si128(q), f4));
            run!(2, 4, 4, q, _mm_mask_i64scatter_ps::<4>(p as *mut f32, k8, _mm512_castsi512_si128(q), f4));
            run!(4, 4, 4, q, _mm256_i64scatter_ps::<4>(p as *mut f32, _mm512_castsi512_si256(q), f4));
            run!(4, 4, 1, q, _mm256_mask_i64scatter_ps::<1>(p as *mut f32, k8, _mm512_castsi512_si256(q), f4));
            run!(2, 8, 8, q, _mm_i64scatter_pd::<8>(p as *mut f64, _mm512_castsi512_si128(q), d2));
            run!(2, 8, 2, q, _mm_mask_i64scatter_pd::<2>(p as *mut f64, k8, _mm512_castsi512_si128(q), d2));
            run!(4, 8, 8, q, _mm256_i64scatter_pd::<8>(p as *mut f64, _mm512_castsi512_si256(q), d4));
            run!(4, 8, 8, q, _mm256_mask_i64scatter_pd::<8>(p as *mut f64, k8, _mm512_castsi512_si256(q), d4));
            run!(2, 4, 4, q, _mm_i64scatter_epi32::<4>(p as *mut i32, _mm512_castsi512_si128(q), s4));
            run!(2, 4, 1, q, _mm_mask_i64scatter_epi32::<1>(p as *mut i32, k8, _mm512_castsi512_si128(q), s4));
            run!(4, 4, 4, q, _mm256_i64scatter_epi32::<4>(p as *mut i32, _mm512_castsi512_si256(q), s4));
            run!(4, 4, 4, q, _mm256_mask_i64scatter_epi32::<4>(p as *mut i32, k8, _mm512_castsi512_si256(q), s4));
            run!(2, 8, 8, q, _mm_i64scatter_epi64::<8>(p as *mut i64, _mm512_castsi512_si128(q), s4));
            run!(2, 8, 8, q, _mm_mask_i64scatter_epi64::<8>(p as *mut i64, k8, _mm512_castsi512_si128(q), s4));
            run!(4, 8, 8, q, _mm256_i64scatter_epi64::<8>(p as *mut i64, _mm512_castsi512_si256(q), s8));
            run!(4, 8, 2, q, _mm256_mask_i64scatter_epi64::<2>(p as *mut i64, k8, _mm512_castsi512_si256(q), s8));
            // 64-bit indices from a NULL base, NULL where the mask is clear.
            let abs: [i64; 8] = std::array::from_fn(|l| {
                if k8 & (1 << l) != 0 { base.add(8 * (rng.next() % 64) as usize) as i64 } else { 0 }
            });
            let q: __m512i = transmute(abs);
            _mm512_mask_i64scatter_pd::<1>(std::ptr::null_mut(), k8, q, sd);
            _mm256_mask_i64scatter_epi64::<1>(std::ptr::null_mut(), k8, _mm512_castsi512_si256(q), s8);
            h.add(g.page().iter().fold(0u64, |a, &b| (a ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)));
        }
    }

    pub fn run() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let g = guard::Guarded::new();
        for (i, b) in g.page().iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(29) ^ (i >> 8) as u8;
        }
        let mut groups: [(&str, Digest); 9] = [
            ("max_min", Digest(0xcbf2_9ce4_8422_2325)),
            ("permutevar", Digest(0xcbf2_9ce4_8422_2325)),
            ("estimates", Digest(0xcbf2_9ce4_8422_2325)),
            ("cvt_from_f32", Digest(0xcbf2_9ce4_8422_2325)),
            ("cvt_from_f64", Digest(0xcbf2_9ce4_8422_2325)),
            ("cvt_float", Digest(0xcbf2_9ce4_8422_2325)),
            ("cvt_from_int", Digest(0xcbf2_9ce4_8422_2325)),
            ("gathers", Digest(0xcbf2_9ce4_8422_2325)),
            ("scatters", Digest(0xcbf2_9ce4_8422_2325)),
        ];
        for round in 0..ROUNDS {
            let x = inputs(&mut rng, round);
            // Every lane set, then the round's own mask.
            let full = Inputs { k: 0xffff, ..inputs(&mut rng, round) };
            unsafe {
                max_min(&mut groups[0].1, &x);
                permutevar(&mut groups[1].1, &x, &mut rng);
                estimates(&mut groups[2].1, &x);
                cvt_from_f32(&mut groups[3].1, &x);
                cvt_from_f64(&mut groups[4].1, &x);
                cvt_float(&mut groups[5].1, &x);
                cvt_from_int(&mut groups[6].1, &x);
                gathers(&mut groups[7].1, &g, &full, &mut rng);
                gathers(&mut groups[7].1, &g, &x, &mut rng);
                scatters(&mut groups[8].1, &g, &full, &mut rng);
                scatters(&mut groups[8].1, &g, &x, &mut rng);
            }
        }
        let mut all = Digest(0);
        for (name, d) in &groups {
            println!("{name} {:016x}", d.0);
            all.add(d.0);
        }
        println!("avx512 common digest={:016x}", all.0);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        if x86::detected() {
            x86::run();
        } else {
            println!("avx512 common skipped");
        }
    }
}
