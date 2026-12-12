// Direct execution test for x86-64 `codegen_cpuid` masking and native
// AES-NI, SHA-NI (SHA-256 & SHA-1), and SSE4.2 CRC32C lowering.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    type Block = [u8; 16];

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn aes_next_key<const RCON: i32>(k: __m128i) -> __m128i {
        let a = _mm_shuffle_epi32::<0xff>(_mm_aeskeygenassist_si128::<RCON>(k));
        let k = _mm_xor_si128(k, _mm_slli_si128::<4>(k));
        let k = _mm_xor_si128(k, _mm_slli_si128::<8>(k));
        _mm_xor_si128(k, a)
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn aes128_expand(key: Block) -> [Block; 11] {
        let mut rk = [transmute::<Block, __m128i>(key); 11];
        rk[1] = aes_next_key::<0x01>(rk[0]);
        rk[2] = aes_next_key::<0x02>(rk[1]);
        rk[3] = aes_next_key::<0x04>(rk[2]);
        rk[4] = aes_next_key::<0x08>(rk[3]);
        rk[5] = aes_next_key::<0x10>(rk[4]);
        rk[6] = aes_next_key::<0x20>(rk[5]);
        rk[7] = aes_next_key::<0x40>(rk[6]);
        rk[8] = aes_next_key::<0x80>(rk[7]);
        rk[9] = aes_next_key::<0x1b>(rk[8]);
        rk[10] = aes_next_key::<0x36>(rk[9]);
        rk.map(|v| transmute(v))
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn aes128_encrypt(rk: &[Block; 11], plain: Block) -> Block {
        let mut s = _mm_xor_si128(transmute(plain), transmute(rk[0]));
        for k in &rk[1..10] {
            s = _mm_aesenc_si128(s, transmute(*k));
        }
        transmute(_mm_aesenclast_si128(s, transmute(rk[10])))
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn aes128_decrypt(rk: &[Block; 11], cipher: Block) -> Block {
        let mut s = _mm_xor_si128(transmute(cipher), transmute(rk[10]));
        for k in rk[1..10].iter().rev() {
            s = _mm_aesdec_si128(s, _mm_aesimc_si128(transmute(*k)));
        }
        transmute(_mm_aesdeclast_si128(s, transmute(rk[0])))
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

    // Pure SSE2 + SHA-NI SHA-256 compression (no SSSE3/SSE4.1 required).
    #[inline(never)]
    #[target_feature(enable = "sha")]
    unsafe fn sha256_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let mut s0 = _mm_set_epi32(state[0] as i32, state[1] as i32, state[4] as i32, state[5] as i32);
        let mut s1 = _mm_set_epi32(state[2] as i32, state[3] as i32, state[6] as i32, state[7] as i32);
        let (save0, save1) = (s0, s1);
        let mut w = [_mm_setzero_si128(); 16];
        for i in 0..16 {
            w[i] = if i < 4 {
                _mm_set_epi32(
                    words[4 * i + 3] as i32,
                    words[4 * i + 2] as i32,
                    words[4 * i + 1] as i32,
                    words[4 * i] as i32,
                )
            } else {
                let shift = _mm_or_si128(_mm_srli_si128::<4>(w[i - 2]), _mm_slli_si128::<12>(w[i - 1]));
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
        let out0: [u32; 4] = transmute(s0);
        let out1: [u32; 4] = transmute(s1);
        state[0] = out0[3];
        state[1] = out0[2];
        state[2] = out1[3];
        state[3] = out1[2];
        state[4] = out0[1];
        state[5] = out0[0];
        state[6] = out1[1];
        state[7] = out1[0];
    }

    // Pure SSE2 + SHA-NI SHA-1 compression (no SSSE3/SSE4.1 required).
    #[inline(never)]
    #[target_feature(enable = "sha")]
    unsafe fn sha1_block(state: &mut [u32; 5], block: &[u8; 64]) {
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let mut abcd = _mm_set_epi32(state[0] as i32, state[1] as i32, state[2] as i32, state[3] as i32);
        let e_save = _mm_set_epi32(state[4] as i32, 0, 0, 0);
        let abcd_save = abcd;
        let mut prev = abcd;
        let mut w = [_mm_setzero_si128(); 20];
        for i in 0..20 {
            w[i] = if i < 4 {
                _mm_set_epi32(
                    words[4 * i] as i32,
                    words[4 * i + 1] as i32,
                    words[4 * i + 2] as i32,
                    words[4 * i + 3] as i32,
                )
            } else {
                let t = _mm_xor_si128(_mm_sha1msg1_epu32(w[i - 4], w[i - 3]), w[i - 2]);
                _mm_sha1msg2_epu32(t, w[i - 1])
            };
            let e = if i == 0 { _mm_add_epi32(e_save, w[0]) } else { _mm_sha1nexte_epu32(prev, w[i]) };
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
        let out: [u32; 4] = transmute(abcd);
        let e_out: [u32; 4] = transmute(e);
        state[0] = out[3];
        state[1] = out[2];
        state[2] = out[1];
        state[3] = out[0];
        state[4] = e_out[3];
    }

    #[inline(never)]
    #[target_feature(enable = "sse4.2")]
    unsafe fn verify_crc32c() {
        let data = black_box(b"123456789");
        let expected = 0xE306_9283u32;

        // 8-bit path
        let mut c8 = !0u32;
        for &b in data {
            c8 = _mm_crc32_u8(c8, b);
        }
        assert_eq!(!c8, expected, "crc32c u8");

        // 16-bit + 8-bit path
        let mut c16 = !0u32;
        for chunk in data.chunks_exact(2) {
            c16 = _mm_crc32_u16(c16, u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        c16 = _mm_crc32_u8(c16, data[8]);
        assert_eq!(!c16, expected, "crc32c u16");

        // 32-bit + 8-bit path
        let mut c32 = !0u32;
        for chunk in data.chunks_exact(4) {
            c32 = _mm_crc32_u32(c32, u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        c32 = _mm_crc32_u8(c32, data[8]);
        assert_eq!(!c32, expected, "crc32c u32");

        // 64-bit + 8-bit path, plus upper-32-bit clearing check
        let v64 = u64::from_le_bytes(data[..8].try_into().unwrap());
        let c64 = _mm_crc32_u64(u64::from(!0u32), v64);
        assert_eq!(c64 >> 32, 0, "crc32c u64 upper bits cleared");
        let c64_hi = _mm_crc32_u64(0xFFFF_FFFF_0000_0000 | u64::from(!0u32), v64);
        assert_eq!(c64_hi, c64, "crc32c u64 ignores upper accumulator bits");
        let c64_final = _mm_crc32_u8(c64 as u32, data[8]);
        assert_eq!(!c64_final, expected, "crc32c u64");
    }

    /// `is_x86_feature_detected!` of the extensions Forge exposes by default.
    fn detected(name: &str) -> bool {
        match name {
            "cmpxchg16b" => is_x86_feature_detected!("cmpxchg16b"),
            "movbe" => is_x86_feature_detected!("movbe"),
            "rdrand" => is_x86_feature_detected!("rdrand"),
            "rdseed" => is_x86_feature_detected!("rdseed"),
            "adx" => is_x86_feature_detected!("adx"),
            "ermsb" => is_x86_feature_detected!("ermsb"),
            "f16c" => is_x86_feature_detected!("f16c"),
            "gfni" => is_x86_feature_detected!("gfni"),
            "vaes" => is_x86_feature_detected!("vaes"),
            "avxvnni" => is_x86_feature_detected!("avxvnni"),
            _ => unreachable!("{name}"),
        }
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let assert_forge_mask = args.iter().any(|a| a == "--assert-forge-mask");
        // Built with `FORGE_X86_EXPOSE` without `avx512` (e.g. avx,avx2,fma,ext).
        let avx512_hidden = args.iter().any(|a| a == "--avx512-hidden");
        // Built with `FORGE_X86_EXPOSE` without `ext` (e.g. avx,avx2,fma,avx512).
        let ext_hidden = args.iter().any(|a| a == "--ext-hidden");
        let require_aes = args.iter().any(|a| a == "--require-aes");
        let require_sha = args.iter().any(|a| a == "--require-sha");
        let run_crc32c = args.iter().any(|a| a == "--run-crc32c");

        let l1 = __cpuid(1);
        let l7_0 = __cpuid_count(7, 0);
        let l7_1 = __cpuid_count(7, 1);
        let ext1 = __cpuid(0x8000_0001);

        let has_sse3 = is_x86_feature_detected!("sse3");
        let has_pclmulqdq = is_x86_feature_detected!("pclmulqdq");
        let has_ssse3 = is_x86_feature_detected!("ssse3");
        let has_sse41 = is_x86_feature_detected!("sse4.1");
        let has_sse42 = is_x86_feature_detected!("sse4.2");
        let has_aes = is_x86_feature_detected!("aes");
        let has_bmi1 = is_x86_feature_detected!("bmi1");
        let has_bmi2 = is_x86_feature_detected!("bmi2");
        let has_sha = is_x86_feature_detected!("sha");
        let has_popcnt = is_x86_feature_detected!("popcnt");
        let has_lzcnt = is_x86_feature_detected!("lzcnt");

        assert_eq!(has_sse3, (l1.ecx & (1 << 0)) != 0, "sse3 std_detect vs cpuid");
        assert_eq!(has_pclmulqdq, (l1.ecx & (1 << 1)) != 0, "pclmulqdq std_detect vs cpuid");
        assert_eq!(has_ssse3, (l1.ecx & (1 << 9)) != 0, "ssse3 std_detect vs cpuid");
        assert_eq!(has_sse41, (l1.ecx & (1 << 19)) != 0, "sse4.1 std_detect vs cpuid");
        assert_eq!(has_sse42, (l1.ecx & (1 << 20)) != 0, "sse4.2 std_detect vs cpuid");
        assert_eq!(has_aes, (l1.ecx & (1 << 25)) != 0, "aes std_detect vs cpuid");
        // On Intel CPUs without AVX (SKL052), std_detect clears BMI1/BMI2 even
        // when the raw CPUID bits are set, so assert the one-way implication.
        assert!(!has_bmi1 || (l7_0.ebx & (1 << 3)) != 0, "bmi1 std_detect implies cpuid");
        assert!(!has_bmi2 || (l7_0.ebx & (1 << 8)) != 0, "bmi2 std_detect implies cpuid");
        assert_eq!(has_sha, (l7_0.ebx & (1 << 29)) != 0, "sha std_detect vs cpuid");
        assert_eq!(has_popcnt, (l1.ecx & (1 << 23)) != 0, "popcnt std_detect vs cpuid");
        assert_eq!(has_lzcnt, (ext1.ecx & (1 << 5)) != 0, "lzcnt std_detect vs cpuid");
        // CMPXCHG16B, MOVBE, RDRAND and F16C (leaf 1), ERMSB, RDSEED and ADX
        // (leaf 7 `ebx`), GFNI and VAES (leaf 7 `ecx`): `std_detect` reads
        // their CPUID bit alone, so raw CPUID and `is_x86_feature_detected!`
        // agree, with LLVM as with Forge (whatever it exposes).
        for (name, bit) in [
            ("cmpxchg16b", l1.ecx & (1 << 13)),
            ("movbe", l1.ecx & (1 << 22)),
            ("rdrand", l1.ecx & (1 << 30)),
            ("f16c", l1.ecx & (1 << 29)),
            ("ermsb", l7_0.ebx & (1 << 9)),
            ("rdseed", l7_0.ebx & (1 << 18)),
            ("adx", l7_0.ebx & (1 << 19)),
            ("gfni", l7_0.ecx & (1 << 8)),
            ("vaes", l7_0.ecx & (1 << 9)),
        ] {
            assert_eq!(detected(name), bit != 0, "{name} std_detect vs cpuid");
        }
        // AVX-VNNI also needs the OS to save the AVX state.
        assert!(!detected("avxvnni") || (l7_1.eax & (1 << 4)) != 0, "avxvnni std_detect implies cpuid");

        if assert_forge_mask {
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
            // AVX-512 F, DQ, IFMA, BW, VL (leaf 7): kept together by default,
            // only where the OS saves the opmask and ZMM state (OSXSAVE and
            // XCR0 & 0xE6 == 0xE6).
            let avx512_l7_ebx = (1 << 16) | (1 << 17) | (1 << 21) | (1 << 30) | (1 << 31);
            let os_avx512 = !avx512_hidden && osxsave && (xcr0 & 0xE6) == 0xE6;
            // The extensions: CMPXCHG16B (13), MOVBE (22) and RDRAND (30) of
            // leaf 1; ERMSB (9), RDSEED (18) and ADX (19) of leaf 7 `ebx`,
            // GFNI (8) and VAES (9) of its `ecx`; AVX-VNNI (4) of leaf 7
            // subleaf 1 `eax`. Kept by default whatever the OS saves.
            let ext = !ext_hidden;
            let l1_keep = (1 << 0)
                | (1 << 1)
                | (1 << 9)
                | (1 << 12)
                | (1 << 19)
                | (1 << 20)
                | (1 << 23)
                | (1 << 25)
                | (1 << 26)
                | (1 << 27)
                | (1 << 28)
                | (1 << 29)
                | if ext { (1 << 13) | (1 << 22) | (1 << 30) } else { 0 };
            let l7_ebx_keep = (1 << 3)
                | (1 << 5)
                | (1 << 8)
                | (1 << 29)
                | if ext { (1 << 9) | (1 << 18) | (1 << 19) } else { 0 }
                | if os_avx512 { avx512_l7_ebx } else { 0 };
            let l7_ecx_keep = (1 << 10) | if ext { (1 << 8) | (1 << 9) } else { 0 };
            assert_eq!(l1.ecx & !l1_keep, 0, "unexpected leaf 1 ecx bits: {:#x}", l1.ecx);
            // The last subleaf: 1 at most, 0 without the extensions.
            assert!(l7_0.eax <= u32::from(ext), "leaf 7 subleaf 0 eax: {:#x}", l7_0.eax);
            assert_eq!(l7_0.ebx & !l7_ebx_keep, 0, "unexpected leaf 7 subleaf 0 ebx bits: {:#x}", l7_0.ebx);
            assert_eq!(l7_0.ecx & !l7_ecx_keep, 0, "unexpected leaf 7 subleaf 0 ecx bits: {:#x}", l7_0.ecx);
            assert_eq!(l7_0.edx, 0, "leaf 7 subleaf 0 edx must be masked");
            let l7_1_keep = if ext { 1 << 4 } else { 0 };
            assert_eq!((l7_1.eax & !l7_1_keep, l7_1.ebx, l7_1.ecx, l7_1.edx), (0, 0, 0, 0), "leaf 7 subleaf 1: {l7_1:?}");
            assert_eq!(__cpuid_count(7, 2), __cpuid_count(7, 3), "leaf 7 subleaves 2 and up are zero");
            assert_eq!(__cpuid_count(7, 2).ebx | __cpuid_count(7, 2).edx, 0, "leaf 7 subleaf 2 must be masked");
            assert_eq!(ext1.ecx & !(1 << 5), 0, "unexpected ext1 ecx bits: {:#x}", ext1.ecx);
            if ext_hidden {
                for name in ["cmpxchg16b", "movbe", "rdrand", "rdseed", "adx", "ermsb", "gfni", "vaes", "avxvnni"] {
                    assert!(!detected(name), "{name} must be masked without `ext`");
                }
            }

            let expect_avx = osxsave && xcr0_avx && (l1.ecx & (1 << 28)) != 0;
            let expect_avx2 = expect_avx && (l7_0.ebx & (1 << 5)) != 0;
            let expect_fma = expect_avx && (l1.ecx & (1 << 12)) != 0;
            assert_eq!(is_x86_feature_detected!("avx"), expect_avx, "avx std_detect vs cpuid+xgetbv");
            assert_eq!(is_x86_feature_detected!("avx2"), expect_avx2, "avx2 std_detect vs cpuid+xgetbv");
            assert_eq!(is_x86_feature_detected!("fma"), expect_fma, "fma std_detect vs cpuid+xgetbv");
            let os_avx = osxsave && xcr0_avx && (l1.ecx & (1 << 26)) != 0;
            assert_eq!(detected("avxvnni"), os_avx && (l7_1.eax & (1 << 4)) != 0, "avxvnni std_detect vs cpuid+xgetbv");
            assert_eq!(
                is_x86_feature_detected!("xsave"),
                (l1.ecx & (1 << 26)) != 0,
                "xsave std_detect vs cpuid"
            );
            if expect_avx {
                assert_eq!(has_bmi1, (l7_0.ebx & (1 << 3)) != 0, "bmi1 std_detect vs cpuid with avx");
                assert_eq!(has_bmi2, (l7_0.ebx & (1 << 8)) != 0, "bmi2 std_detect vs cpuid with avx");
            }
            // std_detect reports AVX-512 F, DQ, IFMA, BW and VL with the same
            // OS state and with F16C and FMA, so it agrees with masked CPUID.
            let avx512f = (l7_0.ebx & (1 << 16)) != 0 && (l1.ecx & (1 << 29)) != 0 && expect_fma;
            assert_eq!(is_x86_feature_detected!("avx512f"), avx512f, "avx512f std_detect vs cpuid");
            assert_eq!(is_x86_feature_detected!("avx512dq"), avx512f && (l7_0.ebx & (1 << 17)) != 0, "avx512dq");
            assert_eq!(is_x86_feature_detected!("avx512ifma"), avx512f && (l7_0.ebx & (1 << 21)) != 0, "avx512ifma");
            assert_eq!(is_x86_feature_detected!("avx512bw"), avx512f && (l7_0.ebx & (1 << 30)) != 0, "avx512bw");
            assert_eq!(is_x86_feature_detected!("avx512vl"), avx512f && (l7_0.ebx & (1 << 31)) != 0, "avx512vl");
            assert!(!is_x86_feature_detected!("avx512cd"));
            assert!(!is_x86_feature_detected!("avx512vbmi"));
            assert!(!is_x86_feature_detected!("avx512vbmi2"));
            assert!(!is_x86_feature_detected!("avx512vnni"));
            assert!(!is_x86_feature_detected!("avx512bitalg"));
            assert!(!is_x86_feature_detected!("avx512vpopcntdq"));
            assert!(!is_x86_feature_detected!("avx512bf16"));
            assert!(!is_x86_feature_detected!("avx512fp16"));
            assert_eq!(
                is_x86_feature_detected!("vpclmulqdq"),
                (l7_0.ecx & (1 << 10)) != 0,
                "vpclmulqdq std_detect vs cpuid"
            );
            assert!(!is_x86_feature_detected!("sha512"));
            assert!(!is_x86_feature_detected!("sm3"));
            assert!(!is_x86_feature_detected!("sm4"));
            assert!(!is_x86_feature_detected!("sse4a"));
            assert!(!is_x86_feature_detected!("rtm"));
            assert!(!is_x86_feature_detected!("avxifma"));
            assert!(!is_x86_feature_detected!("avxvnniint8"));
            assert!(!is_x86_feature_detected!("avxvnniint16"));
            assert!(!is_x86_feature_detected!("avxneconvert"));
        }

        // Keep SHA-NI functions live in codegen even on hosts without SHA-NI.
        black_box(sha256_block as *const ());
        black_box(sha1_block as *const ());

        if require_aes {
            assert!(has_aes, "expected host CPU to report AES-NI");
        }
        let mut aes_ok = false;
        if has_aes {
            // FIPS-197 Appendix C.1
            let key1: Block = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f];
            let plain1: Block = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
            let cipher1: Block = [0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a];
            let rk1 = unsafe { aes128_expand(black_box(key1)) };
            assert_eq!(unsafe { aes128_encrypt(&rk1, black_box(plain1)) }, cipher1, "FIPS-197 C.1 encrypt");
            assert_eq!(unsafe { aes128_decrypt(&rk1, black_box(cipher1)) }, plain1, "FIPS-197 C.1 decrypt");

            // FIPS-197 Appendix B
            let key2: Block = [0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c];
            let plain2: Block = [0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34];
            let cipher2: Block = [0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32];
            let rk2 = unsafe { aes128_expand(black_box(key2)) };
            assert_eq!(unsafe { aes128_encrypt(&rk2, black_box(plain2)) }, cipher2, "FIPS-197 B encrypt");
            assert_eq!(unsafe { aes128_decrypt(&rk2, black_box(cipher2)) }, plain2, "FIPS-197 B decrypt");
            aes_ok = true;
        }

        if require_sha {
            assert!(has_sha, "expected host CPU to report SHA-NI");
        }
        let mut sha_ok = false;
        if has_sha {
            let mut block = [0u8; 64];
            block[..3].copy_from_slice(b"abc");
            block[3] = 0x80;
            block[63] = 24;
            let block = black_box(block);

            let mut h256 = [
                0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ];
            unsafe { sha256_block(&mut h256, &block) };
            assert_eq!(
                h256,
                [
                    0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
                    0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad,
                ],
                "FIPS-180-4 SHA-256(abc)"
            );

            let mut h1 = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
            unsafe { sha1_block(&mut h1, &block) };
            assert_eq!(
                h1,
                [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d],
                "FIPS-180-4 SHA-1(abc)"
            );
            sha_ok = true;
        }

        let mut crc32c_ok = false;
        if run_crc32c {
            unsafe { verify_crc32c() };
            crc32c_ok = true;
        }

        let ext: Vec<String> = ["cmpxchg16b", "movbe", "rdrand", "rdseed", "adx", "ermsb", "f16c", "gfni", "vaes", "avxvnni"]
            .iter()
            .map(|name| format!("{name}={}", detected(name)))
            .collect();
        println!("aes={has_aes} sha={has_sha} aes_ok={aes_ok} sha_ok={sha_ok} crc32c_ok={crc32c_ok} {}", ext.join(" "));
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
