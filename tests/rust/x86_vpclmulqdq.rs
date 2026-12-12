// Carry-less multiplies (`_mm_clmulepi64_si128`, `_mm256_clmulepi64_epi128`,
// `_mm512_clmulepi64_epi128`) against a scalar model, and the run-time
// detection of VPCLMULQDQ.
//
// Forge lowers the 256-bit form to one `VEX.256` `vpclmulqdq` in a function
// that enables `vpclmulqdq`, so it runs when the CPU has VPCLMULQDQ, and the
// 512-bit form to one `EVEX.512` `vpclmulqdq` in a function that enables
// `vpclmulqdq` and `avx512f`. With `FORGE_NO_V256=1` and `FORGE_NO_V512=1`
// Forge multiplies each 128-bit lane with PCLMULQDQ: `--run-256` and
// `--run-512` run those forms whatever the CPU has, except that Forge's
// default build keeps 512-bit vectors in `zmm` registers and uses `EVEX`
// (AVX-512F, AVX512VL, VPCLMULQDQ) in the AVX-512 functions.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box};

    /// The 128-bit carry-less product of two 64-bit polynomials.
    fn clmul(a: u64, b: u64) -> [u64; 2] {
        let mut r = 0u128;
        for i in 0..64 {
            if (b >> i) & 1 != 0 {
                r ^= u128::from(a) << i;
            }
        }
        [r as u64, (r >> 64) as u64]
    }

    /// What the instruction returns for one 128-bit lane: bit 0 of `imm`
    /// selects the qword of `a`, bit 4 the qword of `b`.
    fn model(a: &[u64], b: &[u64], imm: u8) -> Vec<u64> {
        a.chunks_exact(2)
            .zip(b.chunks_exact(2))
            .flat_map(|(a, b)| clmul(a[usize::from(imm & 1)], b[usize::from((imm >> 4) & 1)]))
            .collect()
    }

    fn data(seed: u64, n: usize) -> Vec<u64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            })
            .collect()
    }

    /// The immediates under test: the four selectors, then the same selectors
    /// with every ignored bit set.
    const IMMS: [u8; 8] = [0x00, 0x01, 0x10, 0x11, 0xee, 0xef, 0xfe, 0xff];

    #[target_feature(enable = "pclmulqdq")]
    unsafe fn mul128(a: &[u64], b: &[u64]) -> [[u64; 2]; 8] {
        let x = _mm_loadu_si128(a.as_ptr().cast());
        let y = _mm_loadu_si128(b.as_ptr().cast());
        let r = [
            _mm_clmulepi64_si128::<0x00>(x, y),
            _mm_clmulepi64_si128::<0x01>(x, y),
            _mm_clmulepi64_si128::<0x10>(x, y),
            _mm_clmulepi64_si128::<0x11>(x, y),
            _mm_clmulepi64_si128::<0xee>(x, y),
            _mm_clmulepi64_si128::<0xef>(x, y),
            _mm_clmulepi64_si128::<0xfe>(x, y),
            _mm_clmulepi64_si128::<0xff>(x, y),
        ];
        let mut out = [[0u64; 2]; 8];
        for (o, v) in out.iter_mut().zip(r) {
            _mm_storeu_si128(o.as_mut_ptr().cast(), v);
        }
        out
    }

    /// VPCLMULQDQ alone: the feature implies AVX, not AVX2.
    #[target_feature(enable = "vpclmulqdq")]
    unsafe fn mul256(a: &[u64], b: &[u64]) -> [[u64; 4]; 8] {
        let x = _mm256_loadu_si256(a.as_ptr().cast());
        let y = _mm256_loadu_si256(b.as_ptr().cast());
        let r = [
            _mm256_clmulepi64_epi128::<0x00>(x, y),
            _mm256_clmulepi64_epi128::<0x01>(x, y),
            _mm256_clmulepi64_epi128::<0x10>(x, y),
            _mm256_clmulepi64_epi128::<0x11>(x, y),
            _mm256_clmulepi64_epi128::<0xee>(x, y),
            _mm256_clmulepi64_epi128::<0xef>(x, y),
            _mm256_clmulepi64_epi128::<0xfe>(x, y),
            _mm256_clmulepi64_epi128::<0xff>(x, y),
        ];
        let mut out = [[0u64; 4]; 8];
        for (o, v) in out.iter_mut().zip(r) {
            _mm256_storeu_si256(o.as_mut_ptr().cast(), v);
        }
        out
    }

    /// A CRC-style fold of `data` by 256 bits: four accumulators, two
    /// multiplies and two XORs each, as a checksum kernel has them. With
    /// AVX512VL (`fold256vl`) Forge fuses the two XORs into one `vpternlogq`.
    macro_rules! fold256 {
        ($name:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            unsafe fn $name(data: &[u64], keys: &[u64]) -> [u64; 16] {
                let k = _mm256_loadu_si256(keys.as_ptr().cast());
                let mut chunks = data.chunks_exact(16);
                let first = chunks.next().unwrap();
                let mut v: [__m256i; 4] = std::array::from_fn(|i| _mm256_loadu_si256(first[4 * i..].as_ptr().cast()));
                for c in chunks {
                    for (i, v) in v.iter_mut().enumerate() {
                        let lo = _mm256_clmulepi64_epi128::<0x00>(*v, k);
                        let hi = _mm256_clmulepi64_epi128::<0x11>(*v, k);
                        let next = _mm256_loadu_si256(c[4 * i..].as_ptr().cast());
                        *v = _mm256_xor_si256(_mm256_xor_si256(next, lo), hi);
                    }
                }
                let mut out = [0u64; 16];
                for (i, v) in v.into_iter().enumerate() {
                    _mm256_storeu_si256(out[4 * i..].as_mut_ptr().cast(), v);
                }
                out
            }
        };
    }

    fold256!(fold256, "avx2,vpclmulqdq");
    fold256!(fold256vl, "avx2,vpclmulqdq,avx512f,avx512vl");

    #[target_feature(enable = "avx512f,vpclmulqdq")]
    #[inline]
    unsafe fn reduce512(a: __m512i, b: __m512i, k: __m512i) -> __m512i {
        let t1 = _mm512_clmulepi64_epi128::<0x00>(a, k);
        let t2 = _mm512_clmulepi64_epi128::<0x11>(a, k);
        _mm512_xor_si512(_mm512_xor_si512(b, t1), t2)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn get512(a: &mut &[u64]) -> __m512i {
        let r = _mm512_loadu_si512(a[..8].as_ptr().cast());
        *a = &a[8..];
        r
    }

    /// The fold by 512 bits of crc32fast's AVX-512 kernel, in its shape: one
    /// `EVEX.512` `vpclmulqdq` per multiply.
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    unsafe fn fold512(mut data: &[u64], keys: &[u64]) -> [u64; 32] {
        let k = _mm512_loadu_si512(keys.as_ptr().cast());
        let mut v0 = get512(&mut data);
        let mut v1 = get512(&mut data);
        let mut v2 = get512(&mut data);
        let mut v3 = get512(&mut data);
        while data.len() >= 32 {
            v0 = reduce512(v0, get512(&mut data), k);
            v1 = reduce512(v1, get512(&mut data), k);
            v2 = reduce512(v2, get512(&mut data), k);
            v3 = reduce512(v3, get512(&mut data), k);
        }
        let mut out = [0u64; 32];
        for (i, v) in [v0, v1, v2, v3].into_iter().enumerate() {
            _mm512_storeu_si512(out[8 * i..].as_mut_ptr().cast(), v);
        }
        out
    }

    /// The fold of four `w`-qword accumulators.
    fn fold_model(data: &[u64], keys: &[u64], w: usize) -> Vec<u64> {
        let mut chunks = data.chunks_exact(4 * w);
        let mut v = chunks.next().unwrap().to_vec();
        for c in chunks {
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            for i in 0..4 {
                lo.extend(model(&v[w * i..w * (i + 1)], keys, 0x00));
                hi.extend(model(&v[w * i..w * (i + 1)], keys, 0x11));
            }
            v = (0..4 * w).map(|i| c[i] ^ lo[i] ^ hi[i]).collect();
        }
        v
    }

    #[target_feature(enable = "vpclmulqdq,avx512f")]
    unsafe fn mul512(a: &[u64], b: &[u64]) -> [[u64; 8]; 4] {
        let x = _mm512_loadu_si512(a.as_ptr().cast());
        let y = _mm512_loadu_si512(b.as_ptr().cast());
        let r = [
            _mm512_clmulepi64_epi128::<0x00>(x, y),
            _mm512_clmulepi64_epi128::<0x01>(x, y),
            _mm512_clmulepi64_epi128::<0x10>(x, y),
            _mm512_clmulepi64_epi128::<0x11>(x, y),
        ];
        let mut out = [[0u64; 8]; 4];
        for (o, v) in out.iter_mut().zip(r) {
            _mm512_storeu_si512(o.as_mut_ptr().cast(), v);
        }
        out
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let flag = |name: &str| args.iter().any(|a| a == name);
        let has_pclmulqdq = is_x86_feature_detected!("pclmulqdq");
        let has_avx = is_x86_feature_detected!("avx");
        let has_avx2 = is_x86_feature_detected!("avx2");
        let has_vpclmulqdq = is_x86_feature_detected!("vpclmulqdq");
        let has_avx512f = is_x86_feature_detected!("avx512f");
        let has_avx512vl = is_x86_feature_detected!("avx512vl");

        #[allow(unused_unsafe)]
        let leaf7 = unsafe { __cpuid_count(7, 0) };
        let leaf7_ecx = leaf7.ecx;
        if flag("--assert-forge-mask") {
            // `std_detect` and CPUID agree, and GFNI (8), VAES (9) and
            // VPCLMULQDQ (10) are the bits of leaf 7 `ecx` that Forge exposes.
            assert_eq!(has_vpclmulqdq, leaf7_ecx & (1 << 10) != 0, "vpclmulqdq std_detect vs cpuid");
            let exposed = (1 << 8) | (1 << 9) | (1 << 10);
            assert_eq!(leaf7_ecx & !exposed, 0, "leaf 7 ecx exposes more than GFNI, VAES and VPCLMULQDQ: {leaf7_ecx:#x}");
            // AVX-512 F and VL are exposed by default where the OS saves their
            // state, and `std_detect` agrees with CPUID.
            assert!(!has_avx512f || leaf7.ebx & (1 << 16) != 0, "avx512f std_detect vs cpuid");
            assert_eq!(has_avx512vl, has_avx512f && leaf7.ebx & (1 << 31) != 0, "avx512vl std_detect vs cpuid");
            assert_eq!(is_x86_feature_detected!("vaes"), leaf7_ecx & (1 << 9) != 0, "vaes std_detect vs cpuid");
            assert_eq!(is_x86_feature_detected!("gfni"), leaf7_ecx & (1 << 8) != 0, "gfni std_detect vs cpuid");
        }
        if flag("--avx512-hidden") {
            assert!(!has_avx512f && !has_avx512vl, "FORGE_X86_EXPOSE without avx512 must mask AVX-512");
            assert_eq!(leaf7.ebx & ((1 << 16) | (1 << 31)), 0, "leaf 7 ebx keeps AVX-512: {:#x}", leaf7.ebx);
        }
        if flag("--assert-masked") {
            assert!(!has_avx, "avx must be masked");
            assert!(!has_vpclmulqdq, "vpclmulqdq must be masked with avx");
            assert_eq!(leaf7_ecx, 0, "leaf 7 ecx must be masked: {leaf7_ecx:#x}");
        }
        if flag("--require-vpclmulqdq") {
            assert!(has_avx2 && has_vpclmulqdq, "expected avx2 and vpclmulqdq");
        }
        let run256 = flag("--run-256");
        let run512 = flag("--run-512");
        assert!(!(run256 || run512) || has_avx, "--run-256 and --run-512 need AVX");

        let (mut n128, mut n256, mut nfold, mut n512, mut nfold512) = (0, 0, 0, 0, 0);
        for seed in 1..=64u64 {
            let a = black_box(data(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 8));
            let b = black_box(data(seed.wrapping_mul(0xc2b2_ae3d_27d4_eb4f) | 1, 8));
            if has_pclmulqdq {
                let r = unsafe { mul128(&a[..2], &b[..2]) };
                for (r, imm) in r.iter().zip(IMMS) {
                    assert_eq!(r[..], model(&a[..2], &b[..2], imm)[..], "128 seed {seed} imm {imm:#04x}");
                    n128 += 1;
                }
            }
            if has_avx && (has_vpclmulqdq || run256) {
                let r = unsafe { mul256(&a[..4], &b[..4]) };
                for (r, imm) in r.iter().zip(IMMS) {
                    assert_eq!(r[..], model(&a[..4], &b[..4], imm)[..], "256 seed {seed} imm {imm:#04x}");
                    n256 += 1;
                }
            }
            if has_avx2 && (has_vpclmulqdq || run256) {
                let buf = black_box(data(seed ^ 0x5151_5151, 16 * (1 + seed as usize % 9)));
                let keys = black_box([0x1_5444_2bd4u64, 0x1_c6e4_1596, 0x1_7519_97d0, 0x0_ccaa_009e]);
                let r = unsafe { fold256(&buf, &keys) };
                assert_eq!(r[..], fold_model(&buf, &keys, 4)[..], "fold256 seed {seed}");
                nfold += 1;
            }
            if has_avx2 && ((has_avx512vl && has_vpclmulqdq) || run512) {
                let buf = black_box(data(seed ^ 0x7373_7373, 16 * (1 + seed as usize % 9)));
                let keys = black_box([0x1_5444_2bd4u64, 0x1_c6e4_1596, 0x1_7519_97d0, 0x0_ccaa_009e]);
                let r = unsafe { fold256vl(&buf, &keys) };
                assert_eq!(r[..], fold_model(&buf, &keys, 4)[..], "fold256vl seed {seed}");
                nfold += 1;
            }
            if has_avx && ((has_avx512f && has_vpclmulqdq) || run512) {
                let r = unsafe { mul512(&a, &b) };
                for (r, imm) in r.iter().zip(IMMS) {
                    assert_eq!(r[..], model(&a, &b, imm)[..], "512 seed {seed} imm {imm:#04x}");
                    n512 += 1;
                }
                let buf = black_box(data(seed ^ 0x2929_2929, 32 * (1 + seed as usize % 9)));
                let keys = black_box([
                    0x1_5444_2bd4u64,
                    0x1_c6e4_1596,
                    0x1_7519_97d0,
                    0x0_ccaa_009e,
                    0x1_63cd_6124,
                    0x0_ccaa_009e,
                    0x1_f701_1641,
                    0x1_db71_0641,
                ]);
                let r = unsafe { fold512(&buf, &keys) };
                assert_eq!(r[..], fold_model(&buf, &keys, 8)[..], "fold512 seed {seed}");
                nfold512 += 1;
            }
        }
        // Known answers: x * x spreads the bits of x, and the CRC-32 fold
        // constant times x^63 is that constant shifted.
        assert_eq!(clmul(0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff), [0x5555_5555_5555_5555, 0x5555_5555_5555_5555]);
        assert_eq!(clmul(0x1_5444_2bd4, 1 << 63), [0, 0x0_aa22_15ea]);
        println!(
            "x86_vpclmulqdq vpclmulqdq={has_vpclmulqdq} mul128={n128} mul256={n256} fold256={nfold} mul512={n512} fold512={nfold512}"
        );
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
