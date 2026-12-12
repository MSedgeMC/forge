// The AVX-512 intrinsics Forge lowers with an exact model instead of one
// instruction (tier 2) that no other test covers: the masked F16C
// conversions (`_mm512_cvtph_ps`, `_mm512_mask_cvtps_ph`, `_mm_maskz_cvtps_ph`,
// ...) and VAES (`_mm256_aesenc_epi128`, `_mm512_aesdeclast_epi128`, ...).
//
// Each result is checked lane by lane against the 256-bit F16C `vcvtps2ph`,
// an exact half-to-float conversion and AES-NI, and all of them are hashed
// into one digest that run_x86_avx512_tier2.sh compares between LLVM (which
// emits the `EVEX` and VAES instructions) and Forge. Inputs cover every rounding mode, signed
// zeros, infinities, signalling and quiet NaNs with payloads, overflow,
// subnormal halves and random bits, under random masks.
//
// Forge masks AVX-512 (by default) and VAES in CPUID, so `--emulated` runs
// the groups whatever the CPU reports; the script passes it only on a CPU
// with AVX512F, AVX512VL, F16C and VAES (or to a FORGE_NO_V512=1 build).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    type F16 = [f32; 16];
    type H16 = [u16; 16];

    struct Digest(u64);

    impl Digest {
        fn add<T: Copy, const N: usize>(&mut self, v: [T; N]) {
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), N * size_of::<T>()) };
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

    const SPECIAL: [u32; 24] = [
        0x0000_0000, // 0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // 1.0
        0x3eaa_aaab, // 1/3: inexact in every mode
        0xbeaa_aaab, // -1/3
        0x477f_e000, // 65504: the largest half
        0x477f_f000, // 65520: overflows to infinity when rounding up
        0x477f_efff, // just below 65520
        0xc77f_f000, // -65520
        0x7f7f_ffff, // f32::MAX
        0x7f80_0000, // inf
        0xff80_0000, // -inf
        0x7fc0_0000, // quiet NaN
        0x7fc1_2345, // quiet NaN, payload
        0xffa0_0001, // signalling NaN, sign and payload
        0x7f80_0001, // signalling NaN, low payload only
        0x3380_0000, // 2^-24: the smallest subnormal half
        0x3300_0000, // 2^-25: a tie, rounds to zero or 2^-24
        0x3300_0001, // just above 2^-25
        0x387f_c000, // a subnormal half
        0x3880_0000, // 2^-14: the smallest normal half
        0x0000_0001, // the smallest subnormal float
        0x3f80_1000, // a tie between two halves
        0x3f80_3000, // a tie, the other parity
    ];

    const HALVES: [u16; 16] = [
        0x0000, 0x8000, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7d01, 0xfd55, 0x7c01, 0x0001, 0x03ff, 0x8200, 0x0400,
        0x3555, 0xc000,
    ];

    // ------------------------------------------------------------- F16C

    /// `_mm512_cvtps_ph` in its plain, masked and zero-masked forms with
    /// rounding `$r` (bit 3 suppresses exceptions), and the masked and
    /// zero-masked 256- and 128-bit forms (rounding `$r & 7`) on its low
    /// lanes: `[plain, mask, maskz, 256-bit mask ++ maskz, 128-bit mask ++ maskz]`.
    macro_rules! cvtps_ph {
        ($name:ident, $r:literal, $vl:literal) => {
            #[target_feature(enable = "avx512f,avx512vl")]
            unsafe fn $name(a: F16, src: H16, k: u16) -> [H16; 5] {
                let v: __m512 = transmute(a);
                let s: __m256i = transmute(src);
                let s8: __m128i = transmute::<[u16; 8], _>(src[..8].try_into().unwrap());
                let lo: __m256 = transmute::<[f32; 8], _>(a[..8].try_into().unwrap());
                let q: __m128 = transmute::<[f32; 4], _>(a[8..12].try_into().unwrap());
                let k8 = k as u8;
                let pair = |x: __m128i, y: __m128i| -> H16 {
                    let (x, y): ([u16; 8], [u16; 8]) = (transmute(x), transmute(y));
                    std::array::from_fn(|i| if i < 8 { x[i] } else { y[i - 8] })
                };
                [
                    transmute(_mm512_cvtps_ph::<$r>(v)),
                    transmute(_mm512_mask_cvtps_ph::<$r>(s, k, v)),
                    transmute(_mm512_maskz_cvtps_ph::<$r>(k, v)),
                    pair(_mm256_mask_cvtps_ph::<$vl>(s8, k8, lo), _mm256_maskz_cvtps_ph::<$vl>(k8, lo)),
                    pair(_mm_mask_cvtps_ph::<$vl>(s8, k8, q), _mm_maskz_cvtps_ph::<$vl>(k8, q)),
                ]
            }
        };
    }

    cvtps_ph!(cvtps_ph_0, 0x00, 0x00);
    cvtps_ph!(cvtps_ph_1, 0x01, 0x01);
    cvtps_ph!(cvtps_ph_2, 0x02, 0x02);
    cvtps_ph!(cvtps_ph_3, 0x03, 0x03);
    cvtps_ph!(cvtps_ph_4, 0x04, 0x04);
    cvtps_ph!(cvtps_ph_8, 0x08, 0x00);
    cvtps_ph!(cvtps_ph_11, 0x0b, 0x03);

    /// The halves of `a` rounded with `r`, by 256-bit F16C.
    #[target_feature(enable = "f16c")]
    unsafe fn cvtps_ph_model(a: F16, r: i32) -> H16 {
        let mut out = [0u16; 16];
        for (o, a) in out.chunks_mut(8).zip(a.chunks(8)) {
            let v: __m256 = transmute::<[f32; 8], _>(a.try_into().unwrap());
            let h: [u16; 8] = transmute(match r & 7 {
                0 => _mm256_cvtps_ph::<0>(v),
                1 => _mm256_cvtps_ph::<1>(v),
                2 => _mm256_cvtps_ph::<2>(v),
                3 => _mm256_cvtps_ph::<3>(v),
                _ => _mm256_cvtps_ph::<4>(v),
            });
            o.copy_from_slice(&h);
        }
        out
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn cvtph_ps(a: H16, src: F16, k: u16) -> [[u32; 16]; 4] {
        let h: __m256i = transmute(a);
        let s: __m512 = transmute(src);
        [
            transmute(_mm512_cvtph_ps(h)),
            transmute(_mm512_mask_cvtph_ps(s, k, h)),
            transmute(_mm512_maskz_cvtph_ps(k, h)),
            transmute(_mm512_mask_cvt_roundph_ps::<_MM_FROUND_NO_EXC>(s, k, h)),
        ]
    }

    /// The float of half `h`, exactly, NaNs quieted as `vcvtph2ps` does.
    fn half_to_f32_bits(h: u16) -> u32 {
        let sign = u32::from(h >> 15) << 31;
        let exp = u32::from((h >> 10) & 0x1f);
        let man = u32::from(h & 0x3ff);
        match exp {
            0 if man == 0 => sign,
            0 => {
                // A subnormal half is a normal float.
                let (mut e, mut m) = (113, man);
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3ff) << 13)
            }
            0x1f if man == 0 => sign | 0x7f80_0000,
            0x1f => sign | 0x7fc0_0000 | (man << 13),
            _ => sign | ((exp + 112) << 23) | (man << 13),
        }
    }

    fn cvtph_ps_model(a: H16) -> [u32; 16] {
        a.map(half_to_f32_bits)
    }

    fn pick<T: Copy + Default, const N: usize>(k: u16, want: [T; N], src: Option<[T; N]>) -> [T; N] {
        std::array::from_fn(|i| if k >> i & 1 == 1 { want[i] } else { src.map_or_else(T::default, |s| s[i]) })
    }

    fn f16c(rng: &mut Rng, digest: &mut Digest) -> usize {
        let mut checked = 0;
        for n in 0..96 {
            let a: F16 = black_box(std::array::from_fn(|i| {
                let bits = if n % 3 == 2 { rng.next() as u32 } else { SPECIAL[(i + n) % SPECIAL.len()] };
                f32::from_bits(bits)
            }));
            let src: H16 = black_box(std::array::from_fn(|_| rng.next() as u16));
            let k = black_box(match n % 4 {
                0 => u16::MAX,
                1 => 0,
                _ => rng.next() as u16,
            });
            for (r, f) in [
                (0, cvtps_ph_0 as unsafe fn(F16, H16, u16) -> [H16; 5]),
                (1, cvtps_ph_1),
                (2, cvtps_ph_2),
                (3, cvtps_ph_3),
                (4, cvtps_ph_4),
                (8, cvtps_ph_8),
                (11, cvtps_ph_11),
            ] {
                let got = unsafe { f(a, src, k) };
                let want = unsafe { cvtps_ph_model(a, r) };
                assert_eq!(got[0], want, "cvtps_ph r={r} {a:?}");
                assert_eq!(got[1], pick(k, want, Some(src)), "mask_cvtps_ph r={r} k={k:#x}");
                assert_eq!(got[2], pick(k, want, None), "maskz_cvtps_ph r={r} k={k:#x}");
                // The 256-bit forms convert lanes 0..8; the 128-bit forms
                // lanes 8..12 and zero their upper four halves.
                let k8 = k & 0xff;
                let lo: [u16; 8] = want[..8].try_into().unwrap();
                let s8: [u16; 8] = src[..8].try_into().unwrap();
                let q: [u16; 8] = std::array::from_fn(|i| if i < 4 { want[8 + i] } else { 0 });
                let s4: [u16; 8] = std::array::from_fn(|i| if i < 4 { src[i] } else { 0 });
                let pair = |x: [u16; 8], y: [u16; 8]| -> H16 { std::array::from_fn(|i| if i < 8 { x[i] } else { y[i - 8] }) };
                assert_eq!(got[3], pair(pick(k8, lo, Some(s8)), pick(k8, lo, None)), "256-bit cvtps_ph r={r} k={k:#x}");
                assert_eq!(got[4], pair(pick(k8 & 0xf, q, Some(s4)), pick(k8 & 0xf, q, None)), "128-bit cvtps_ph r={r} k={k:#x}");
                for g in got {
                    digest.add(g);
                }
                checked += 1;
            }

            let h: H16 = black_box(std::array::from_fn(|i| {
                if n % 3 == 2 { rng.next() as u16 } else { HALVES[(i + n) % HALVES.len()] }
            }));
            let fsrc: F16 = black_box(std::array::from_fn(|_| f32::from_bits(rng.next() as u32)));
            let got = unsafe { cvtph_ps(h, fsrc, k) };
            let want = cvtph_ps_model(h);
            let s = fsrc.map(f32::to_bits);
            assert_eq!(got[0], want, "cvtph_ps {h:x?}");
            assert_eq!(got[1], pick(k, want, Some(s)), "mask_cvtph_ps k={k:#x}");
            assert_eq!(got[2], pick(k, want, None), "maskz_cvtph_ps k={k:#x}");
            assert_eq!(got[3], got[1], "mask_cvt_roundph_ps k={k:#x}");
            for g in got {
                digest.add(g);
            }
            checked += 1;
        }
        checked
    }

    // ------------------------------------------------------------- VAES

    type B64 = [u8; 64];

    #[target_feature(enable = "vaes,avx512f")]
    unsafe fn vaes512(a: B64, k: B64) -> [B64; 4] {
        let (a, k): (__m512i, __m512i) = (transmute(a), transmute(k));
        [
            transmute(_mm512_aesenc_epi128(a, k)),
            transmute(_mm512_aesenclast_epi128(a, k)),
            transmute(_mm512_aesdec_epi128(a, k)),
            transmute(_mm512_aesdeclast_epi128(a, k)),
        ]
    }

    #[target_feature(enable = "vaes,avx")]
    unsafe fn vaes256(a: [u8; 32], k: [u8; 32]) -> [[u8; 32]; 4] {
        let (a, k): (__m256i, __m256i) = (transmute(a), transmute(k));
        [
            transmute(_mm256_aesenc_epi128(a, k)),
            transmute(_mm256_aesenclast_epi128(a, k)),
            transmute(_mm256_aesdec_epi128(a, k)),
            transmute(_mm256_aesdeclast_epi128(a, k)),
        ]
    }

    /// The four AES-NI rounds of each 128-bit lane.
    #[target_feature(enable = "aes")]
    unsafe fn aes_model(a: &[u8], k: &[u8]) -> [Vec<u8>; 4] {
        let mut out: [Vec<u8>; 4] = Default::default();
        for (a, k) in a.chunks(16).zip(k.chunks(16)) {
            let (a, k): (__m128i, __m128i) =
                (transmute::<[u8; 16], _>(a.try_into().unwrap()), transmute::<[u8; 16], _>(k.try_into().unwrap()));
            let r: [[u8; 16]; 4] = [
                transmute(_mm_aesenc_si128(a, k)),
                transmute(_mm_aesenclast_si128(a, k)),
                transmute(_mm_aesdec_si128(a, k)),
                transmute(_mm_aesdeclast_si128(a, k)),
            ];
            for (o, r) in out.iter_mut().zip(r) {
                o.extend(r);
            }
        }
        out
    }

    fn vaes(rng: &mut Rng, digest: &mut Digest) -> usize {
        let mut checked = 0;
        for _ in 0..64 {
            let a: B64 = black_box(std::array::from_fn(|_| rng.next() as u8));
            let k: B64 = black_box(std::array::from_fn(|_| rng.next() as u8));
            let want = unsafe { aes_model(&a, &k) };
            let got = unsafe { vaes512(a, k) };
            for (op, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g[..], w[..], "512-bit op {op}");
            }
            let got256 = unsafe { vaes256(a[..32].try_into().unwrap(), k[..32].try_into().unwrap()) };
            for (op, (g, w)) in got256.iter().zip(&want).enumerate() {
                assert_eq!(g[..], w[..32], "256-bit op {op}");
            }
            for g in got {
                digest.add(g);
            }
            for g in got256 {
                digest.add(g);
            }
            checked += 2;
        }
        checked
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let has_f16c = emulated
            || (is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("f16c"));
        let has_vaes = emulated
            || (is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("vaes")
                && is_x86_feature_detected!("aes"));
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut digest = Digest(0xcbf2_9ce4_8422_2325);
        let nf = if has_f16c { f16c(&mut rng, &mut digest) } else { 0 };
        let mut rng = Rng(0xc2b2_ae3d_27d4_eb4f);
        let nv = if has_vaes { vaes(&mut rng, &mut digest) } else { 0 };
        println!("tier2 f16c={nf} vaes={nv} digest={:016x}", digest.0);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
