// End-to-end test for x86-64 SIMD Phase 2C (integer AVX2 hot set + V256 ABI +
// strict AVX2 feature gating + FORGE_NO_V256 parity).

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
        fn i32(&mut self, v: i32) {
            self.u64(v as u32 as u64);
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
        fn m256i(&mut self, v: __m256i) {
            let b: [u8; 32] = unsafe { transmute(v) };
            self.bytes(&b);
        }
    }

    fn make_a() -> __m256i {
        let bytes: [u8; 32] = [
            0x80, 0x7f, 0x00, 0x01, 0xff, 0xfe, 0x02, 0x81, 0x40, 0xc0, 0x10, 0xf0, 0x55, 0xaa,
            0x33, 0xcc, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf1, 0x0f, 0xe0, 0x7e, 0x82,
            0x03, 0xfd, 0x69, 0x96,
        ];
        unsafe { transmute(bytes) }
    }

    fn make_b() -> __m256i {
        let bytes: [u8; 32] = [
            0x15, 0x80, 0x7f, 0x02, 0xfe, 0x01, 0x83, 0x00, 0x0f, 0x10, 0x81, 0x7e, 0xaa, 0x55,
            0xcc, 0x33, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x80, 0x08, 0x09, 0x0a,
            0x0b, 0x0c, 0x0d, 0x0e,
        ];
        unsafe { transmute(bytes) }
    }

    fn make_c() -> __m256i {
        let bytes: [u8; 32] = [
            0x80, 0x00, 0xff, 0x01, 0x7f, 0x81, 0x00, 0xfe, 0x05, 0x85, 0x11, 0x91, 0x22, 0xa2,
            0x33, 0xb3, 0x44, 0xc4, 0x55, 0xd5, 0x66, 0xe6, 0x77, 0xf7, 0x00, 0x80, 0x01, 0x81,
            0x02, 0x82, 0x03, 0x83,
        ];
        unsafe { transmute(bytes) }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_bitwise_loads_broadcasts(h: &mut Hasher) {
        let buf: [u8; 64] = black_box(std::array::from_fn(|i| ((i * 37 + 11) & 0xff) as u8));
        let mut out = [0u8; 64];
        for off in [0usize, 1, 7, 15, 17, 31] {
            let v1 = _mm256_loadu_si256(buf.as_ptr().add(off).cast());
            let v2 = _mm256_lddqu_si256(buf.as_ptr().add(off + 1).cast());
            _mm256_storeu_si256(out.as_mut_ptr().add(off).cast(), _mm256_xor_si256(v1, v2));
            h.m256i(v1);
            h.m256i(v2);
        }
        h.bytes(&out);

        let a = black_box(make_a());
        let b = black_box(make_b());
        h.m256i(_mm256_and_si256(a, b));
        h.m256i(_mm256_andnot_si256(a, b));
        h.m256i(_mm256_or_si256(a, b));
        h.m256i(_mm256_xor_si256(a, b));

        h.m256i(_mm256_set1_epi8(black_box(-42i8)));
        h.m256i(_mm256_set1_epi16(black_box(0x1234u16 as i16)));
        h.m256i(_mm256_set1_epi32(black_box(0x1234_5678u32 as i32)));
        h.m256i(_mm256_set1_epi64x(black_box(0x0123_4567_89ab_cdefu64 as i64)));

        let s128 = _mm_loadu_si128(buf.as_ptr().add(3).cast());
        h.m256i(_mm256_broadcastb_epi8(s128));
        h.m256i(_mm256_broadcastw_epi16(s128));
        h.m256i(_mm256_broadcastd_epi32(s128));
        h.m256i(_mm256_broadcastq_epi64(s128));
        h.m256i(_mm256_broadcastsi128_si256(s128));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_arith(h: &mut Hasher) {
        let a = black_box(make_a());
        let b = black_box(make_b());

        h.m256i(_mm256_add_epi8(a, b));
        h.m256i(_mm256_add_epi16(a, b));
        h.m256i(_mm256_add_epi32(a, b));
        h.m256i(_mm256_add_epi64(a, b));
        h.m256i(_mm256_sub_epi8(a, b));
        h.m256i(_mm256_sub_epi16(a, b));
        h.m256i(_mm256_sub_epi32(a, b));
        h.m256i(_mm256_sub_epi64(a, b));

        h.m256i(_mm256_adds_epi8(a, b));
        h.m256i(_mm256_adds_epi16(a, b));
        h.m256i(_mm256_adds_epu8(a, b));
        h.m256i(_mm256_adds_epu16(a, b));
        h.m256i(_mm256_subs_epi8(a, b));
        h.m256i(_mm256_subs_epi16(a, b));
        h.m256i(_mm256_subs_epu8(a, b));
        h.m256i(_mm256_subs_epu16(a, b));

        h.m256i(_mm256_min_epi8(a, b));
        h.m256i(_mm256_min_epi16(a, b));
        h.m256i(_mm256_min_epi32(a, b));
        h.m256i(_mm256_min_epu8(a, b));
        h.m256i(_mm256_min_epu16(a, b));
        h.m256i(_mm256_min_epu32(a, b));
        h.m256i(_mm256_max_epi8(a, b));
        h.m256i(_mm256_max_epi16(a, b));
        h.m256i(_mm256_max_epi32(a, b));
        h.m256i(_mm256_max_epu8(a, b));
        h.m256i(_mm256_max_epu16(a, b));
        h.m256i(_mm256_max_epu32(a, b));

        h.m256i(_mm256_avg_epu8(a, b));
        h.m256i(_mm256_avg_epu16(a, b));
        h.m256i(_mm256_abs_epi8(a));
        h.m256i(_mm256_abs_epi16(a));
        h.m256i(_mm256_abs_epi32(a));
        h.m256i(_mm256_sign_epi8(a, b));
        h.m256i(_mm256_sign_epi16(a, b));
        h.m256i(_mm256_sign_epi32(a, b));

        h.m256i(_mm256_mullo_epi16(a, b));
        h.m256i(_mm256_mullo_epi32(a, b));
        h.m256i(_mm256_mulhi_epi16(a, b));
        h.m256i(_mm256_mulhi_epu16(a, b));
        h.m256i(_mm256_mul_epu32(a, b));
        h.m256i(_mm256_mul_epi32(a, b));
        h.m256i(_mm256_mulhrs_epi16(a, b));
        h.m256i(_mm256_madd_epi16(a, b));
        h.m256i(_mm256_maddubs_epi16(a, b));
        h.m256i(_mm256_sad_epu8(a, b));
        h.m256i(_mm256_mpsadbw_epu8::<0x05>(a, b));

        h.m256i(_mm256_hadd_epi16(a, b));
        h.m256i(_mm256_hadd_epi32(a, b));
        h.m256i(_mm256_hadds_epi16(a, b));
        h.m256i(_mm256_hsub_epi16(a, b));
        h.m256i(_mm256_hsub_epi32(a, b));
        h.m256i(_mm256_hsubs_epi16(a, b));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_shifts(h: &mut Hasher) {
        let a = black_box(make_a());

        h.m256i(_mm256_slli_epi16::<5>(a));
        h.m256i(_mm256_slli_epi32::<13>(a));
        h.m256i(_mm256_slli_epi64::<29>(a));
        h.m256i(_mm256_srli_epi16::<3>(a));
        h.m256i(_mm256_srli_epi32::<11>(a));
        h.m256i(_mm256_srli_epi64::<37>(a));
        h.m256i(_mm256_srai_epi16::<7>(a));
        h.m256i(_mm256_srai_epi32::<19>(a));
        // Over-width shifts
        h.m256i(_mm256_slli_epi32::<33>(a));
        h.m256i(_mm256_srli_epi64::<70>(a));
        h.m256i(_mm256_srai_epi32::<40>(a));

        for cnt in [0i64, 1, 7, 15, 16, 31, 32, 63, 64] {
            let c = _mm_set_epi64x(black_box(0x5555), black_box(cnt));
            h.m256i(_mm256_sll_epi16(a, c));
            h.m256i(_mm256_sll_epi32(a, c));
            h.m256i(_mm256_sll_epi64(a, c));
            h.m256i(_mm256_srl_epi16(a, c));
            h.m256i(_mm256_srl_epi32(a, c));
            h.m256i(_mm256_srl_epi64(a, c));
            h.m256i(_mm256_sra_epi16(a, c));
            h.m256i(_mm256_sra_epi32(a, c));
        }

        h.m256i(_mm256_slli_si256::<3>(a));
        h.m256i(_mm256_srli_si256::<5>(a));
        h.m256i(_mm256_slli_si256::<16>(a));
        h.m256i(_mm256_srli_si256::<16>(a));

        let cnt32: __m256i = black_box(transmute([0u32, 1, 7, 15, 31, 32, 5, 19]));
        let cnt64: __m256i = black_box(transmute([0u64, 13, 63, 65]));
        h.m256i(_mm256_sllv_epi32(a, cnt32));
        h.m256i(_mm256_sllv_epi64(a, cnt64));
        h.m256i(_mm256_srlv_epi32(a, cnt32));
        h.m256i(_mm256_srlv_epi64(a, cnt64));
        h.m256i(_mm256_srav_epi32(a, cnt32));

        let a128 = _mm256_castsi256_si128(a);
        let c32_128 = _mm256_castsi256_si128(cnt32);
        let c64_128 = _mm256_castsi256_si128(cnt64);
        h.m128i(_mm_sllv_epi32(a128, c32_128));
        h.m128i(_mm_sllv_epi64(a128, c64_128));
        h.m128i(_mm_srlv_epi32(a128, c32_128));
        h.m128i(_mm_srlv_epi64(a128, c64_128));
        h.m128i(_mm_srav_epi32(a128, c32_128));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_cmp_mask_ptest(h: &mut Hasher) {
        let a = black_box(make_a());
        let b = black_box(make_b());
        let z = _mm256_setzero_si256();

        h.m256i(_mm256_cmpeq_epi8(a, b));
        h.m256i(_mm256_cmpeq_epi16(a, b));
        h.m256i(_mm256_cmpeq_epi32(a, b));
        h.m256i(_mm256_cmpeq_epi64(a, b));
        h.m256i(_mm256_cmpgt_epi8(a, b));
        h.m256i(_mm256_cmpgt_epi16(a, b));
        h.m256i(_mm256_cmpgt_epi32(a, b));
        h.m256i(_mm256_cmpgt_epi64(a, b));

        h.i32(_mm256_movemask_epi8(a));
        h.i32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)));
        h.i32(_mm256_movemask_epi8(_mm256_cmpgt_epi8(a, b)));

        for (x, y) in [(z, z), (a, z), (a, a), (a, b), (b, a)] {
            h.i32(_mm256_testz_si256(x, y));
            h.i32(_mm256_testc_si256(x, y));
            h.i32(_mm256_testnzc_si256(x, y));
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_shuffles_permutes_packs(h: &mut Hasher) {
        let a = black_box(make_a());
        let b = black_box(make_b());
        let c = black_box(make_c());

        h.m256i(_mm256_shuffle_epi8(a, b));
        h.m256i(_mm256_shuffle_epi32::<0x1b>(a));
        h.m256i(_mm256_shufflehi_epi16::<0xb1>(a));
        h.m256i(_mm256_shufflelo_epi16::<0xb1>(a));
        h.m256i(_mm256_shufflelo_epi16::<0x4e>(a));

        h.m256i(_mm256_unpacklo_epi8(a, b));
        h.m256i(_mm256_unpackhi_epi8(a, b));
        h.m256i(_mm256_unpacklo_epi16(a, b));
        h.m256i(_mm256_unpackhi_epi16(a, b));
        h.m256i(_mm256_unpacklo_epi32(a, b));
        h.m256i(_mm256_unpackhi_epi32(a, b));
        h.m256i(_mm256_unpacklo_epi64(a, b));
        h.m256i(_mm256_unpackhi_epi64(a, b));

        h.m256i(_mm256_packs_epi16(a, b));
        h.m256i(_mm256_packs_epi32(a, b));
        h.m256i(_mm256_packus_epi16(a, b));
        h.m256i(_mm256_packus_epi32(a, b));

        h.m256i(_mm256_alignr_epi8::<4>(a, b));
        h.m256i(_mm256_alignr_epi8::<13>(a, b));

        h.m256i(_mm256_blendv_epi8(a, b, c));
        h.m256i(_mm256_blend_epi16::<0xaa>(a, b));
        h.m256i(_mm256_blend_epi32::<0x5a>(a, b));

        h.m256i(_mm256_permute4x64_epi64::<0x93>(a));
        h.m256i(_mm256_permute4x64_epi64::<0x4e>(a));
        let idx: __m256i = black_box(transmute([7i32, 0, 5, 2, 6, 1, 4, 3]));
        h.m256i(_mm256_permutevar8x32_epi32(a, idx));

        h.m256i(_mm256_permute2x128_si256::<0x21>(a, b));
        h.m256i(_mm256_permute2x128_si256::<0x30>(a, b));
        h.m256i(_mm256_permute2x128_si256::<0x81>(a, b));

        let x128 = _mm256_extracti128_si256::<1>(a);
        h.m128i(x128);
        h.m128i(_mm256_extracti128_si256::<0>(b));
        h.m256i(_mm256_inserti128_si256::<0>(a, x128));
        h.m256i(_mm256_inserti128_si256::<1>(b, x128));
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_extend_extract_insert(h: &mut Hasher) {
        let a = black_box(make_a());
        let lo = _mm256_castsi256_si128(a);
        h.m128i(lo);
        h.m256i(_mm256_zextsi128_si256(lo));
        // Only hash the defined low 128 bits of castsi128_si256
        h.m128i(_mm256_castsi256_si128(_mm256_castsi128_si256(lo)));

        h.m256i(_mm256_cvtepi8_epi16(lo));
        h.m256i(_mm256_cvtepi8_epi32(lo));
        h.m256i(_mm256_cvtepi8_epi64(lo));
        h.m256i(_mm256_cvtepi16_epi32(lo));
        h.m256i(_mm256_cvtepi16_epi64(lo));
        h.m256i(_mm256_cvtepi32_epi64(lo));

        h.m256i(_mm256_cvtepu8_epi16(lo));
        h.m256i(_mm256_cvtepu8_epi32(lo));
        h.m256i(_mm256_cvtepu8_epi64(lo));
        h.m256i(_mm256_cvtepu16_epi32(lo));
        h.m256i(_mm256_cvtepu16_epi64(lo));
        h.m256i(_mm256_cvtepu32_epi64(lo));

        h.i32(_mm256_extract_epi8::<19>(a));
        h.i32(_mm256_extract_epi16::<11>(a));
        h.i32(_mm256_extract_epi32::<5>(a));
        h.u64(_mm256_extract_epi64::<3>(a) as u64);

        let a1 = _mm256_insert_epi8::<23>(a, black_box(0x7a));
        let a2 = _mm256_insert_epi16::<13>(a1, black_box(0x4321));
        let a3 = _mm256_insert_epi32::<6>(a2, black_box(0x1357_2468));
        let a4 = _mm256_insert_epi64::<2>(a3, black_box(0x1122_3344_5566_7788));
        h.m256i(a4);
    }

    // Real-world kernel patterns: memchr / simdutf8 / blake3 / xxhash-style mixes
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_kernels(h: &mut Hasher) {
        // memchr-style dual-needle scan + movemask
        let hay = black_box(make_a());
        let n1 = _mm256_set1_epi8(black_box(0x55u8 as i8));
        let n2 = _mm256_set1_epi8(black_box(0xaa_u8 as i8));
        let m = _mm256_or_si256(_mm256_cmpeq_epi8(hay, n1), _mm256_cmpeq_epi8(hay, n2));
        h.i32(_mm256_movemask_epi8(m));

        // simdutf8-style nibble lookup + alignr + saturating sub + ptest
        let prev = black_box(make_b());
        let prev1 = _mm256_alignr_epi8::<15>(hay, _mm256_permute2x128_si256::<0x21>(prev, hay));
        let lo_nib = _mm256_and_si256(hay, _mm256_set1_epi8(0x0f));
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16::<4>(hay), _mm256_set1_epi8(0x0f));
        let lut = black_box(make_c());
        let cls = _mm256_and_si256(_mm256_shuffle_epi8(lut, lo_nib), _mm256_shuffle_epi8(lut, hi_nib));
        let err = _mm256_subs_epu8(cls, prev1);
        h.m256i(err);
        h.i32(_mm256_testz_si256(err, err));

        // blake3/chacha-style quarter-round step (add + xor + byte-rotate + bit-rotate)
        let mut v0 = black_box(make_a());
        let mut v1 = black_box(make_b());
        let mut v2 = black_box(make_c());
        let rot16: __m256i = transmute([
            2u8, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10,
            11, 8, 9, 14, 15, 12, 13,
        ]);
        for _ in 0..4 {
            v0 = _mm256_add_epi32(v0, v1);
            v2 = _mm256_xor_si256(v2, v0);
            v2 = _mm256_shuffle_epi8(v2, rot16);
            v1 = _mm256_add_epi32(v1, v2);
            let t = _mm256_xor_si256(v1, v0);
            v1 = _mm256_or_si256(_mm256_slli_epi32::<7>(t), _mm256_srli_epi32::<25>(t));
        }
        h.m256i(v0);
        h.m256i(v1);
        h.m256i(v2);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    extern "C" fn abi_c_mix(a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_xor_si256(a, b), _mm256_shuffle_epi32::<0x4e>(a))
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    extern "sysv64" fn abi_sysv_mix(a: __m256i, b: __m256i) -> __m256i {
        _mm256_sub_epi64(_mm256_or_si256(a, b), a)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    extern "win64" fn abi_win64_mix(a: __m256i, b: __m256i) -> __m256i {
        _mm256_mullo_epi32(a, b)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_abi(h: &mut Hasher) {
        let a = black_box(make_a());
        let b = black_box(make_b());
        h.m256i(abi_c_mix(a, b));
        h.m256i(abi_sysv_mix(a, b));
        h.m256i(abi_win64_mix(a, b));
    }

    // Strict AVX2 gating check: this function ONLY enables AVX1 (not AVX2), so
    // it must NEVER emit AVX2-only YMM integer instructions.
    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx1_only_no_avx2(h: &mut Hasher) {
        let buf: [u8; 64] = black_box(std::array::from_fn(|i| (i * 19 + 5) as u8));
        let a = _mm256_loadu_si256(buf.as_ptr().cast());
        let b = _mm256_lddqu_si256(buf.as_ptr().add(7).cast());
        let mut out = [0u8; 32];
        _mm256_storeu_si256(out.as_mut_ptr().cast(), a);
        h.bytes(&out);
        h.i32(_mm256_testz_si256(a, b));
        h.i32(_mm256_testc_si256(a, b));
        h.i32(_mm256_testnzc_si256(a, b));
    }

    pub fn run() {
        let mut assert_masked = false;
        let mut assert_forge_mask = false;
        let mut require_avx2 = false;
        for arg in std::env::args().skip(1) {
            match arg.as_str() {
                "--assert-masked" => assert_masked = true,
                "--assert-forge-mask" => assert_forge_mask = true,
                "--require-avx2" => require_avx2 = true,
                other => panic!("unknown flag: {other}"),
            }
        }

        let has_avx = is_x86_feature_detected!("avx");
        let has_avx2 = is_x86_feature_detected!("avx2");
        let has_fma = is_x86_feature_detected!("fma");
        if assert_masked {
            assert!(!has_avx, "avx must be masked under FORGE_X86_EXPOSE=none");
            assert!(!has_avx2, "avx2 must be masked under FORGE_X86_EXPOSE=none");
            assert!(!has_fma, "fma must be masked under FORGE_X86_EXPOSE=none");
            assert!(!is_x86_feature_detected!("avx512f"), "avx512f must be masked under FORGE_X86_EXPOSE=none");
            assert!(!is_x86_feature_detected!("f16c"), "f16c must be masked under FORGE_X86_EXPOSE=none");
        }
        if assert_forge_mask {
            let l1 = __cpuid(1);
            let l7 = __cpuid_count(7, 0);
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
            let expect_avx2 = expect_avx && (l7.ebx & (1 << 5)) != 0;
            let expect_fma = expect_avx && (l1.ecx & (1 << 12)) != 0;
            assert_eq!(has_avx, expect_avx, "avx std_detect vs cpuid+xgetbv");
            assert_eq!(has_avx2, expect_avx2, "avx2 std_detect vs cpuid+xgetbv");
            assert_eq!(has_fma, expect_fma, "fma std_detect vs cpuid+xgetbv");
            // AVX-512 F is exposed by default, only where the OS saves the
            // opmask and ZMM state (OSXSAVE, XCR0 & 0xE6 == 0xE6); F16C with
            // AVX, from its CPUID bit alone, as `std_detect` reads it.
            let has_avx512f = is_x86_feature_detected!("avx512f");
            let cpuid_avx512f = (l7.ebx & (1 << 16)) != 0 && (l1.ecx & (1 << 29)) != 0;
            assert!(!cpuid_avx512f || (osxsave && (xcr0 & 0xE6) == 0xE6), "AVX-512 without the OS state");
            assert_eq!(has_avx512f, cpuid_avx512f && expect_fma, "avx512f std_detect vs cpuid");
            assert_eq!(is_x86_feature_detected!("f16c"), (l1.ecx & (1 << 29)) != 0, "f16c std_detect vs cpuid");
            assert!(!is_x86_feature_detected!("avx512cd"), "avx512cd must remain masked");
        }
        if require_avx2 {
            assert!(has_avx, "expected avx");
            assert!(has_avx2, "expected avx2");
            assert!(has_fma, "expected fma");
        }

        let mut h = Hasher::new();
        if has_avx {
            unsafe { test_avx1_only_no_avx2(&mut h) };
        }
        if has_avx2 {
            unsafe {
                test_avx2_bitwise_loads_broadcasts(&mut h);
                test_avx2_arith(&mut h);
                test_avx2_shifts(&mut h);
                test_avx2_cmp_mask_ptest(&mut h);
                test_avx2_shuffles_permutes_packs(&mut h);
                test_avx2_extend_extract_insert(&mut h);
                test_avx2_kernels(&mut h);
                test_avx2_abi(&mut h);
            }
        }

        println!("x86_avx_p2 avx={has_avx} avx2={has_avx2} fma={has_fma} hash={:016x}", h.0);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
