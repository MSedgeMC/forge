// End-to-end runtime-detection and execution test for x86-64 SIMD Phase 1B +
// Phase 2E unmasking: verifies `is_x86_feature_detected!`, CPUID, and native
// `xgetbv` for SSE3, PCLMULQDQ, SSSE3, SSE4.1, SSE4.2, BMI1, BMI2, AVX, AVX2,
// and FMA (while keeping the AVX-512 extensions beyond the default group,
// SHA-512, SM3 and SM4 masked under Forge), and exercises real intrinsics across all Phase 1
// features plus SHA-NI combined with SSSE3/SSE4.1.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    struct Hasher(u64);
    impl Hasher {
        fn new() -> Self {
            Self(0x517c_c1b7_2722_0a95)
        }
        fn u64(&mut self, v: u64) {
            self.0 = self.0.rotate_left(7) ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        fn bytes(&mut self, bs: &[u8]) {
            for &b in bs {
                self.0 = self.0.rotate_left(5) ^ u64::from(b);
            }
        }
        fn m128i(&mut self, v: __m128i) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m128(&mut self, v: __m128) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m128d(&mut self, v: __m128d) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "sse3")]
    unsafe fn test_sse3(h: &mut Hasher) {
        let buf: [u8; 32] = black_box(std::array::from_fn(|i| ((i * 29 + 3) & 0xff) as u8));
        for off in 0..16 {
            h.m128i(_mm_lddqu_si128(buf.as_ptr().add(off).cast()));
        }
        let fa: __m128 = black_box(transmute([1.5f32, -2.25, 3.0, 4.75]));
        let fb: __m128 = black_box(transmute([-0.5f32, 6.25, -7.5, 8.0]));
        h.m128(_mm_hadd_ps(fa, fb));
        h.m128(_mm_hsub_ps(fa, fb));
        h.m128(_mm_addsub_ps(fa, fb));
        h.m128(_mm_moveldup_ps(fa));
        h.m128(_mm_movehdup_ps(fb));

        let da: __m128d = black_box(transmute([1.25f64, -3.5]));
        let db: __m128d = black_box(transmute([4.75f64, 2.0]));
        h.m128d(_mm_hadd_pd(da, db));
        h.m128d(_mm_hsub_pd(da, db));
        h.m128d(_mm_addsub_pd(da, db));
        h.m128d(_mm_movedup_pd(da));
    }

    #[inline(never)]
    #[target_feature(enable = "pclmulqdq")]
    unsafe fn test_pclmulqdq(h: &mut Hasher) {
        let a: __m128i = black_box(transmute([0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210]));
        let b: __m128i = black_box(transmute([0x1544_42bd_4000_0000u64, 0x01c6_e415_9600_0000]));
        h.m128i(_mm_clmulepi64_si128::<0x00>(a, b));
        h.m128i(_mm_clmulepi64_si128::<0x01>(a, b));
        h.m128i(_mm_clmulepi64_si128::<0x10>(a, b));
        h.m128i(_mm_clmulepi64_si128::<0x11>(a, b));
        h.m128i(_mm_clmulepi64_si128::<0x00>(a, a));
    }

    #[inline(never)]
    #[target_feature(enable = "ssse3")]
    unsafe fn test_ssse3(h: &mut Hasher) {
        let a: __m128i = black_box(transmute([
            0x80u8, 0x7f, 0x00, 0x01, 0xff, 0xfe, 0x02, 0x81, 0x40, 0xc0, 0x10, 0xf0, 0x55, 0xaa, 0x33, 0xcc,
        ]));
        let b: __m128i = black_box(transmute([
            15u8, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0x80,
        ]));
        h.m128i(_mm_shuffle_epi8(a, b));
        h.m128i(_mm_alignr_epi8::<4>(a, b));
        h.m128i(_mm_alignr_epi8::<13>(a, b));
        h.m128i(_mm_abs_epi8(a));
        h.m128i(_mm_abs_epi16(a));
        h.m128i(_mm_abs_epi32(a));
        h.m128i(_mm_hadd_epi16(a, b));
        h.m128i(_mm_hadds_epi16(a, b));
        h.m128i(_mm_hadd_epi32(a, b));
        h.m128i(_mm_hsub_epi16(a, b));
        h.m128i(_mm_hsubs_epi16(a, b));
        h.m128i(_mm_hsub_epi32(a, b));
        h.m128i(_mm_sign_epi8(a, b));
        h.m128i(_mm_sign_epi16(a, b));
        h.m128i(_mm_sign_epi32(a, b));
        h.m128i(_mm_maddubs_epi16(a, b));
        h.m128i(_mm_mulhrs_epi16(a, b));
    }

    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    unsafe fn test_sse41(h: &mut Hasher) {
        let a: __m128i = black_box(transmute([
            0x80u8, 0x7f, 0x00, 0x01, 0xff, 0xfe, 0x02, 0x81, 0x40, 0xc0, 0x10, 0xf0, 0x55, 0xaa, 0x33, 0xcc,
        ]));
        let b: __m128i = black_box(transmute([
            0x01u8, 0x80, 0xfe, 0x7f, 0x00, 0x02, 0xff, 0x40, 0xc0, 0x81, 0xf0, 0x10, 0xaa, 0x55, 0xcc, 0x33,
        ]));
        let m: __m128i = black_box(transmute([
            0x80u8, 0x00, 0xff, 0x7f, 0x80, 0x00, 0x01, 0x80, 0x00, 0xff, 0x80, 0x00, 0x7f, 0x80, 0x00, 0xff,
        ]));
        h.m128i(_mm_blendv_epi8(a, b, m));
        h.m128i(_mm_blend_epi16::<0xaa>(a, b));
        h.u64(_mm_testz_si128(a, b) as u64);
        h.u64(_mm_testc_si128(a, b) as u64);
        h.u64(_mm_testnzc_si128(a, b) as u64);
        h.m128i(_mm_min_epi8(a, b));
        h.m128i(_mm_max_epi8(a, b));
        h.m128i(_mm_min_epu16(a, b));
        h.m128i(_mm_max_epu16(a, b));
        h.m128i(_mm_min_epi32(a, b));
        h.m128i(_mm_max_epi32(a, b));
        h.m128i(_mm_min_epu32(a, b));
        h.m128i(_mm_max_epu32(a, b));
        h.m128i(_mm_mullo_epi32(a, b));
        h.m128i(_mm_mul_epi32(a, b));
        h.m128i(_mm_cmpeq_epi64(a, b));
        h.m128i(_mm_packus_epi32(a, b));
        h.m128i(_mm_cvtepi8_epi16(a));
        h.m128i(_mm_cvtepu8_epi16(a));
        h.m128i(_mm_cvtepi8_epi32(a));
        h.m128i(_mm_cvtepu8_epi32(a));
        h.m128i(_mm_cvtepi8_epi64(a));
        h.m128i(_mm_cvtepu8_epi64(a));
        h.m128i(_mm_cvtepi16_epi32(a));
        h.m128i(_mm_cvtepu16_epi32(a));
        h.m128i(_mm_cvtepi16_epi64(a));
        h.m128i(_mm_cvtepu16_epi64(a));
        h.m128i(_mm_cvtepi32_epi64(a));
        h.m128i(_mm_cvtepu32_epi64(a));
        h.m128i(_mm_minpos_epu16(a));
        h.u64(_mm_extract_epi8::<5>(a) as u64);
        h.u64(_mm_extract_epi32::<2>(a) as u64);
        h.u64(_mm_extract_epi64::<1>(a) as u64);
        h.m128i(_mm_insert_epi8::<3>(a, 0x42));
        h.m128i(_mm_insert_epi32::<1>(a, 0x1234_5678));
        h.m128i(_mm_insert_epi64::<1>(a, 0x0102_0304_0506_0708));

        let fa: __m128 = black_box(transmute([-2.5f32, 1.5, 0.25, -3.75]));
        let fb: __m128 = black_box(transmute([1.5f32, -2.0, 3.0, 4.0]));
        let fm: __m128 = black_box(transmute([-1.0f32, 1.0, -0.0, 0.0]));
        h.m128(_mm_blendv_ps(fa, fb, fm));
        h.m128(_mm_round_ps::<0x08>(fa));
        h.m128(_mm_dp_ps::<0xf1>(fa, fb));

        let da: __m128d = black_box(transmute([-2.5f64, 3.75]));
        let db: __m128d = black_box(transmute([1.25f64, -4.5]));
        let dm: __m128d = black_box(transmute([-0.0f64, 1.0]));
        h.m128d(_mm_blendv_pd(da, db, dm));
        h.m128d(_mm_round_pd::<0x09>(da));
        h.m128d(_mm_dp_pd::<0x33>(da, db));
    }

    #[inline(never)]
    #[target_feature(enable = "sse4.2")]
    unsafe fn test_sse42(h: &mut Hasher) {
        let data = black_box(b"123456789");
        let mut crc = !0u32;
        for &b in data {
            crc = _mm_crc32_u8(crc, b);
        }
        assert_eq!(!crc, 0xE306_9283, "SSE4.2 CRC32C(123456789)");
        h.u64(u64::from(crc));

        let c16 = _mm_crc32_u16(!0u32, 0x3231);
        let c32 = _mm_crc32_u32(c16, 0x3635_3433);
        let c64 = _mm_crc32_u64(u64::from(c32), 0x3938_3736_3534_3332);
        h.u64(c64);

        let a: __m128i = black_box(transmute([i64::MIN, 42i64]));
        let b: __m128i = black_box(transmute([i64::MAX, -1i64]));
        h.m128i(_mm_cmpgt_epi64(a, b));
        h.m128i(_mm_cmpgt_epi64(b, a));

        let needle: __m128i = black_box(transmute(*b"aeiou\0\0\0\0\0\0\0\0\0\0\0"));
        let hay: __m128i = black_box(transmute(*b"rhythm_xyz_hello"));
        h.u64(_mm_cmpistri::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.m128i(_mm_cmpistrm::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_UNIT_MASK }>(needle, hay));
        h.u64(_mm_cmpestri::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);
        h.m128i(_mm_cmpestrm::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_UNIT_MASK }>(needle, 5, hay, 16));
        h.u64(_mm_cmpistrc::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.u64(_mm_cmpistrz::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.u64(_mm_cmpistrs::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.u64(_mm_cmpistro::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.u64(_mm_cmpistra::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, hay) as u64);
        h.u64(_mm_cmpestrc::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);
        h.u64(_mm_cmpestrz::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);
        h.u64(_mm_cmpestrs::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);
        h.u64(_mm_cmpestro::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);
        h.u64(_mm_cmpestra::<{ _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY }>(needle, 5, hay, 16) as u64);

        // Exercise PALIGNR across all shift counts 1..=15 (two-vector and self-rotation),
        // PSUBUSB/PSUBUSW saturating subtraction boundaries, and an unrolled 4-chunk
        // SSE4.2 table-lookup loop with constant `_mm_setr_epi8` tables.
        let p0: __m128i = black_box(transmute([0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]));
        let p1: __m128i = black_box(transmute([16u8, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]));
        h.m128i(_mm_alignr_epi8::<1>(p1, p0));
        h.m128i(_mm_alignr_epi8::<2>(p1, p0));
        h.m128i(_mm_alignr_epi8::<7>(p1, p0));
        h.m128i(_mm_alignr_epi8::<13>(p1, p0));
        h.m128i(_mm_alignr_epi8::<14>(p1, p0));
        h.m128i(_mm_alignr_epi8::<15>(p1, p0));
        h.m128i(_mm_alignr_epi8::<15>(p0, p1));
        h.m128i(_mm_alignr_epi8::<5>(p0, p0));
        h.m128i(_mm_alignr_epi8::<15>(p1, p1));

        let su0: __m128i = black_box(transmute([0u8, 1, 127, 128, 223, 224, 239, 240, 254, 255, 10, 20, 30, 40, 50, 60]));
        let su1: __m128i = black_box(transmute([1u8, 1, 128, 127, 223, 223, 239, 239, 255, 254, 20, 10, 30, 39, 51, 0]));
        h.m128i(_mm_subs_epu8(su0, su1));
        h.m128i(_mm_subs_epu8(su1, su0));
        let sw0: __m128i = black_box(transmute([0u16, 1, 32767, 32768, 65534, 65535, 100, 200]));
        let sw1: __m128i = black_box(transmute([1u16, 1, 32768, 32767, 65535, 65534, 200, 100]));
        h.m128i(_mm_subs_epu16(sw0, sw1));
        h.m128i(_mm_subs_epu16(sw1, sw0));

        #[repr(C)]
        struct Chunk64([__m128i; 4]);
        #[target_feature(enable = "sse4.2")]
        #[inline]
        unsafe fn tbl16(
            v0: u8, v1: u8, v2: u8, v3: u8, v4: u8, v5: u8, v6: u8, v7: u8,
            v8: u8, v9: u8, v10: u8, v11: u8, v12: u8, v13: u8, v14: u8, v15: u8,
        ) -> __m128i {
            _mm_setr_epi8(
                v0 as i8, v1 as i8, v2 as i8, v3 as i8, v4 as i8, v5 as i8, v6 as i8, v7 as i8,
                v8 as i8, v9 as i8, v10 as i8, v11 as i8, v12 as i8, v13 as i8, v14 as i8, v15 as i8,
            )
        }
        #[target_feature(enable = "sse4.2")]
        #[inline]
        unsafe fn step_chunk(prev: &mut __m128i, acc: &mut __m128i, cur: __m128i) {
            let p1 = _mm_alignr_epi8::<15>(cur, *prev);
            let p2 = _mm_alignr_epi8::<14>(cur, *prev);
            let p3 = _mm_alignr_epi8::<13>(cur, *prev);
            let mask = _mm_set1_epi8(0x0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(p1), mask);
            let lo = _mm_and_si128(p1, mask);
            let cur_hi = _mm_and_si128(_mm_srli_epi16::<4>(cur), mask);
            let t0 = _mm_shuffle_epi8(tbl16(2, 2, 2, 2, 2, 2, 2, 2, 128, 128, 128, 128, 33, 1, 21, 73), hi);
            let t1 = _mm_shuffle_epi8(tbl16(231, 163, 131, 131, 139, 203, 203, 203, 203, 203, 203, 203, 203, 219, 203, 203), lo);
            let t2 = _mm_shuffle_epi8(tbl16(1, 1, 1, 1, 1, 1, 1, 1, 230, 174, 186, 186, 1, 1, 1, 1), cur_hi);
            let sc = _mm_and_si128(_mm_and_si128(t0, t1), t2);
            let s2 = _mm_subs_epu8(p2, _mm_set1_epi8(0xdfu8 as i8));
            let s3 = _mm_subs_epu8(p3, _mm_set1_epi8(0xefu8 as i8));
            let gt = _mm_cmpgt_epi8(_mm_or_si128(s2, s3), _mm_setzero_si128());
            let err = _mm_xor_si128(sc, _mm_and_si128(gt, _mm_set1_epi8(0x80u8 as i8)));
            *acc = _mm_or_si128(*acc, err);
            *prev = cur;
        }
        let sample = black_box(b"H\xc3\xa9llo w\xc3\xb6rld! \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xf0\x9f\x9a\x80\xf0\x9f\x8e\x89 \xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82! Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9... 1234567890abcdef");
        let mut prev = _mm_setzero_si128();
        let mut acc = _mm_setzero_si128();
        for rep in 0..4usize {
            let off = (rep * 16) % (sample.len() - 64);
            let ptr = sample.as_ptr().add(off);
            let blk = Chunk64([
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(16).cast()),
                _mm_loadu_si128(ptr.add(32).cast()),
                _mm_loadu_si128(ptr.add(48).cast()),
            ]);
            for v in blk.0 {
                step_chunk(&mut prev, &mut acc, v);
            }
        }
        h.m128i(acc);
        h.m128i(prev);
    }

    #[inline(never)]
    #[target_feature(enable = "bmi1")]
    unsafe fn test_bmi1(h: &mut Hasher) {
        let a = black_box(0x0123_4567_89ab_cdefu64);
        let b = black_box(0xfedc_ba98_7654_3210u64);
        h.u64(u64::from(_andn_u32(a as u32, b as u32)));
        h.u64(_andn_u64(a, b));
        h.u64(u64::from(_blsi_u32(a as u32)));
        h.u64(_blsi_u64(a));
        h.u64(u64::from(_blsmsk_u32(a as u32)));
        h.u64(_blsmsk_u64(a));
        h.u64(u64::from(_blsr_u32(a as u32)));
        h.u64(_blsr_u64(a));
        h.u64(u64::from(_tzcnt_u32(0)));
        h.u64(u64::from(_tzcnt_u32(b as u32)));
        h.u64(_tzcnt_u64(0));
        h.u64(_tzcnt_u64(b));
        h.u64(u64::from(_bextr_u32(a as u32, 4, 12)));
        h.u64(_bextr_u64(a, 12, 20));
        h.u64(u64::from(_bextr2_u32(a as u32, 0x0c04)));
        h.u64(_bextr2_u64(a, 0x140c));
    }

    #[inline(never)]
    #[target_feature(enable = "bmi2")]
    unsafe fn test_bmi2(h: &mut Hasher) {
        let a = black_box(0x0123_4567_89ab_cdefu64);
        let b = black_box(0x5555_aaaa_3333_ccccu64);
        h.u64(u64::from(_bzhi_u32(a as u32, 19)));
        h.u64(_bzhi_u64(a, 43));
        h.u64(u64::from(_pdep_u32(a as u32, b as u32)));
        h.u64(_pdep_u64(a, b));
        h.u64(u64::from(_pext_u32(a as u32, b as u32)));
        h.u64(_pext_u64(a, b));
        let mut hi32 = 0u32;
        let lo32 = _mulx_u32(a as u32, b as u32, &mut hi32);
        h.u64((u64::from(hi32) << 32) | u64::from(lo32));
        let mut hi64 = 0u64;
        let lo64 = _mulx_u64(a, b, &mut hi64);
        h.u64(lo64);
        h.u64(hi64);
    }

    const K256: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    // Real-world SHA-NI + SSSE3 + SSE4.1 SHA-256 & SHA-1 compression (using pshufb + palignr).
    #[inline(never)]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    unsafe fn test_sha_ssse3_sse41(h: &mut Hasher) {
        let mut block = [0u8; 64];
        block[..3].copy_from_slice(b"abc");
        block[3] = 0x80;
        block[63] = 24;
        let block = black_box(block);

        let bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);

        // SHA-256("abc")
        let mut state = [
            0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut s0 = _mm_set_epi32(state[0] as i32, state[1] as i32, state[4] as i32, state[5] as i32);
        let mut s1 = _mm_set_epi32(state[2] as i32, state[3] as i32, state[6] as i32, state[7] as i32);
        let (save0, save1) = (s0, s1);
        let mut w = [_mm_setzero_si128(); 16];
        for i in 0..16 {
            w[i] = if i < 4 {
                _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), bswap)
            } else {
                let shift = _mm_alignr_epi8::<4>(w[i - 1], w[i - 2]);
                let t = _mm_add_epi32(_mm_sha256msg1_epu32(w[i - 4], w[i - 3]), shift);
                _mm_sha256msg2_epu32(t, w[i - 1])
            };
            let m = _mm_add_epi32(w[i], _mm_loadu_si128(K256.as_ptr().add(4 * i).cast()));
            s1 = _mm_sha256rnds2_epu32(s1, s0, m);
            let m = _mm_shuffle_epi32::<0x0E>(m);
            s0 = _mm_sha256rnds2_epu32(s0, s1, m);
        }
        s0 = _mm_add_epi32(s0, save0);
        s1 = _mm_add_epi32(s1, save1);
        state[0] = _mm_extract_epi32::<3>(s0) as u32;
        state[1] = _mm_extract_epi32::<2>(s0) as u32;
        state[2] = _mm_extract_epi32::<3>(s1) as u32;
        state[3] = _mm_extract_epi32::<2>(s1) as u32;
        state[4] = _mm_extract_epi32::<1>(s0) as u32;
        state[5] = _mm_extract_epi32::<0>(s0) as u32;
        state[6] = _mm_extract_epi32::<1>(s1) as u32;
        state[7] = _mm_extract_epi32::<0>(s1) as u32;
        assert_eq!(
            state,
            [
                0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
                0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad,
            ],
            "SHA-256(abc) via SHA-NI + SSSE3 + SSE4.1"
        );
        for &w32 in &state {
            h.u64(u64::from(w32));
        }

        // SHA-1("abc")
        let rev_bswap = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let mut h1 = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
        let mut abcd = _mm_set_epi32(h1[0] as i32, h1[1] as i32, h1[2] as i32, h1[3] as i32);
        let e_save = _mm_set_epi32(h1[4] as i32, 0, 0, 0);
        let abcd_save = abcd;
        let mut prev = abcd;
        let mut w1 = [_mm_setzero_si128(); 20];
        for i in 0..20 {
            w1[i] = if i < 4 {
                _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), rev_bswap)
            } else {
                let t = _mm_xor_si128(_mm_sha1msg1_epu32(w1[i - 4], w1[i - 3]), w1[i - 2]);
                _mm_sha1msg2_epu32(t, w1[i - 1])
            };
            let e = if i == 0 {
                _mm_add_epi32(e_save, w1[0])
            } else {
                _mm_sha1nexte_epu32(prev, w1[i])
            };
            prev = abcd;
            abcd = match i / 5 {
                0 => _mm_sha1rnds4_epu32::<0>(abcd, e),
                1 => _mm_sha1rnds4_epu32::<1>(abcd, e),
                2 => _mm_sha1rnds4_epu32::<2>(abcd, e),
                _ => _mm_sha1rnds4_epu32::<3>(abcd, e),
            };
        }
        let e = _mm_sha1nexte_epu32(prev, e_save);
        abcd = _mm_add_epi32(abcd, abcd_save);
        h1[0] = _mm_extract_epi32::<3>(abcd) as u32;
        h1[1] = _mm_extract_epi32::<2>(abcd) as u32;
        h1[2] = _mm_extract_epi32::<1>(abcd) as u32;
        h1[3] = _mm_extract_epi32::<0>(abcd) as u32;
        h1[4] = _mm_extract_epi32::<3>(e) as u32;
        assert_eq!(
            h1,
            [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d],
            "SHA-1(abc) via SHA-NI + SSSE3 + SSE4.1"
        );
        for &w32 in &h1 {
            h.u64(u64::from(w32));
        }
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let assert_forge_mask = args.iter().any(|a| a == "--assert-forge-mask");
        let require_p1 = args.iter().any(|a| a == "--require-p1");

        let has_sse3 = is_x86_feature_detected!("sse3");
        let has_pclmulqdq = is_x86_feature_detected!("pclmulqdq");
        let has_ssse3 = is_x86_feature_detected!("ssse3");
        let has_sse41 = is_x86_feature_detected!("sse4.1");
        let has_sse42 = is_x86_feature_detected!("sse4.2");
        let has_bmi1 = is_x86_feature_detected!("bmi1");
        let has_bmi2 = is_x86_feature_detected!("bmi2");
        let has_sha = is_x86_feature_detected!("sha");
        let has_avx = is_x86_feature_detected!("avx");
        let has_avx2 = is_x86_feature_detected!("avx2");
        let has_fma = is_x86_feature_detected!("fma");

        if require_p1 {
            assert!(has_sse3, "expected sse3");
            assert!(has_pclmulqdq, "expected pclmulqdq");
            assert!(has_ssse3, "expected ssse3");
            assert!(has_sse41, "expected sse4.1");
            assert!(has_sse42, "expected sse4.2");
            assert!(has_bmi1, "expected bmi1");
            assert!(has_bmi2, "expected bmi2");
        }

        if assert_forge_mask {
            let l1 = __cpuid(1);
            let l7_0 = __cpuid_count(7, 0);
            let osxsave = (l1.ecx & (1 << 27)) != 0;
            let xcr0 = if osxsave {
                let (lo, _hi): (u32, u32);
                unsafe {
                    core::arch::asm!(
                        "xgetbv",
                        in("ecx") 0u32,
                        lateout("eax") lo,
                        lateout("edx") _hi,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                lo
            } else {
                0
            };
            let xcr0_avx = (xcr0 & 0b110) == 0b110;
            let expect_avx = osxsave && xcr0_avx && (l1.ecx & (1 << 28)) != 0;
            let expect_avx2 = expect_avx && (l7_0.ebx & (1 << 5)) != 0;
            let expect_fma = expect_avx && (l1.ecx & (1 << 12)) != 0;
            assert_eq!(has_avx, expect_avx, "avx std_detect vs cpuid+xgetbv");
            assert_eq!(has_avx2, expect_avx2, "avx2 std_detect vs cpuid+xgetbv");
            assert_eq!(has_fma, expect_fma, "fma std_detect vs cpuid+xgetbv");
            assert_eq!(
                is_x86_feature_detected!("xsave"),
                (l1.ecx & (1 << 26)) != 0,
                "xsave std_detect vs cpuid"
            );
            if has_avx {
                assert_eq!(has_bmi1, (l7_0.ebx & (1 << 3)) != 0, "bmi1 should stay enabled with avx");
                assert_eq!(has_bmi2, (l7_0.ebx & (1 << 8)) != 0, "bmi2 should stay enabled with avx");
            }
            // AVX-512 F is exposed by default, only where the OS saves the
            // opmask and ZMM state (OSXSAVE, XCR0 & 0xE6 == 0xE6); F16C,
            // GFNI and VAES whatever it saves, as `std_detect` reports them.
            let has_avx512f = is_x86_feature_detected!("avx512f");
            let cpuid_avx512f = (l7_0.ebx & (1 << 16)) != 0 && (l1.ecx & (1 << 29)) != 0;
            assert!(!cpuid_avx512f || (osxsave && (xcr0 & 0xE6) == 0xE6), "AVX-512 without the OS state");
            assert_eq!(has_avx512f, cpuid_avx512f && expect_fma, "avx512f std_detect vs cpuid");
            assert_eq!(is_x86_feature_detected!("f16c"), (l1.ecx & (1 << 29)) != 0, "f16c std_detect vs cpuid");
            assert!(!is_x86_feature_detected!("avx512cd"), "avx512cd must remain masked");
            assert!(!is_x86_feature_detected!("avx512vbmi"), "avx512vbmi must remain masked");
            assert_eq!(is_x86_feature_detected!("vaes"), (l7_0.ecx & (1 << 9)) != 0, "vaes std_detect vs cpuid");
            // GFNI, VAES and VPCLMULQDQ are the bits of leaf 7 `ecx` Forge
            // exposes.
            assert_eq!(
                is_x86_feature_detected!("vpclmulqdq"),
                (l7_0.ecx & (1 << 10)) != 0,
                "vpclmulqdq std_detect vs cpuid"
            );
            assert_eq!(l7_0.ecx & !0x700, 0, "leaf 7 ecx exposes more than GFNI, VAES and VPCLMULQDQ");
            assert_eq!(is_x86_feature_detected!("gfni"), (l7_0.ecx & (1 << 8)) != 0, "gfni std_detect vs cpuid");
            assert!(!is_x86_feature_detected!("sha512"), "sha512 must remain masked");
            assert!(!is_x86_feature_detected!("sm3"), "sm3 must remain masked");
            assert!(!is_x86_feature_detected!("sm4"), "sm4 must remain masked");
        }

        let mut h = Hasher::new();
        if has_sse3 {
            unsafe { test_sse3(&mut h) };
        }
        if has_pclmulqdq {
            unsafe { test_pclmulqdq(&mut h) };
        }
        if has_ssse3 {
            unsafe { test_ssse3(&mut h) };
        }
        if has_sse41 {
            unsafe { test_sse41(&mut h) };
        }
        if has_sse42 {
            unsafe { test_sse42(&mut h) };
        }
        if has_bmi1 {
            unsafe { test_bmi1(&mut h) };
        }
        if has_bmi2 {
            unsafe { test_bmi2(&mut h) };
        }
        if has_sha && has_ssse3 && has_sse41 {
            unsafe { test_sha_ssse3_sse41(&mut h) };
        }

        println!(
            "x86_simd_p1 sse3={has_sse3} pclmulqdq={has_pclmulqdq} ssse3={has_ssse3} sse4.1={has_sse41} sse4.2={has_sse42} bmi1={has_bmi1} bmi2={has_bmi2} sha={has_sha} avx={has_avx} avx2={has_avx2} fma={has_fma} hash={:016x}",
            h.0
        );
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
