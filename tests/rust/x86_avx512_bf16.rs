// AVX512-BF16 (`_mm*_cvtne2ps_pbh`, `_mm*_cvtneps_pbh` with and without a
// mask, `_mm*_dpbf16_ps`) against a scalar model of the SDM pseudo-code.
// Forge emulates the instructions, so `--emulated` runs them whatever the
// CPU has (its default build still needs AVX-512F for the `zmm` registers of
// the 512-bit forms, its `FORGE_NO_V512=1` build nothing); otherwise they
// only run when the CPU has AVX512-BF16.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    fn f32_to_bf16(x: u32) -> u16 {
        let mag = x & 0x7fff_ffff;
        if mag < 0x0080_0000 {
            (x >> 16) as u16 & 0x8000
        } else if mag == 0x7f80_0000 {
            (x >> 16) as u16
        } else if mag > 0x7f80_0000 {
            (x >> 16) as u16 | 0x40
        } else {
            (x.wrapping_add(0x7fff + ((x >> 16) & 1)) >> 16) as u16
        }
    }

    fn daz(x: u32) -> f32 {
        f32::from_bits(if x & 0x7f80_0000 == 0 {
            x & 0x8000_0000
        } else {
            x
        })
    }

    // One `vdpbf16ps` lane: two fused multiply-adds, odd pair first, with
    // denormal inputs read as zero and denormal results flushed to zero.
    fn dp(acc: u32, a: [u16; 2], b: [u16; 2]) -> u32 {
        let mut acc = acc;
        for j in [1, 0] {
            let (x, y) = (daz((a[j] as u32) << 16), daz((b[j] as u32) << 16));
            let r = x.mul_add(y, daz(acc));
            // x86 detects tininess after rounding: the result is flushed if,
            // rounded to 24 bits with an unbounded exponent, it is below
            // 2^-126. The f64 fma is accurate enough to decide that.
            let wide = (x as f64).mul_add(y as f64, daz(acc) as f64);
            let tiny = wide.abs() < f64::from(f32::MIN_POSITIVE) - 2f64.powi(-151);
            acc = if tiny {
                r.to_bits() & 0x8000_0000
            } else {
                r.to_bits()
            };
        }
        acc
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn float(&mut self, i: usize) -> u32 {
            #[rustfmt::skip]
            const SPECIAL: [u32; 14] = [
                0, 0x8000_0000, 0x0000_0001, 0x807f_ffff, 0x0080_0000, 0x7f80_0000, 0xff80_0000,
                0x7f80_0001, 0x7fc0_0000, 0x7f7f_ffff, 0x3f80_8000, 0x3f81_8000, 0x3f80_8001, 0x3f80_7fff,
            ];
            let s = self.next();
            if s % 3 == 0 {
                SPECIAL[i % SPECIAL.len()]
            } else {
                s as u32
            }
        }
        // Finite values: mostly near 1 (2^-16..2^16), some near 2^-63 so that
        // products land around the f32 normal range limit, and some zeros,
        // denormals and the smallest normals.
        fn bf16(&mut self, i: usize) -> u16 {
            const SPECIAL: [u16; 6] = [0, 0x8000, 0x0001, 0x807f, 0x0080, 0x8080];
            let s = self.next();
            let exp = match s % 5 {
                0 => return SPECIAL[i % SPECIAL.len()],
                1 => 0x38 + (s >> 16) % 0x10,
                _ => 0x6f + (s >> 16) % 0x20,
            };
            (s as u16 & 0x807f) | (exp << 7) as u16
        }
    }

    #[target_feature(enable = "avx512bf16,avx512vl,avx512f")]
    unsafe fn convert(f: &[u32; 32], src: &[u16; 16], k: u16) -> [[u16; 32]; 7] {
        let p = f.as_ptr().cast::<f32>();
        let (a4, b4) = (_mm_loadu_ps(p), _mm_loadu_ps(p.add(16)));
        let (a8, b8) = (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(16)));
        let (a16, b16) = (_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16)));
        let s8: __m128bh = transmute(_mm_loadu_si128(src.as_ptr().cast()));
        let mut r = [[0u16; 32]; 7];
        let mut put = |n: usize, words: &[u16]| r[n][..words.len()].copy_from_slice(words);
        put(0, &transmute::<_, [u16; 8]>(_mm_cvtne2ps_pbh(a4, b4)));
        put(1, &transmute::<_, [u16; 16]>(_mm256_cvtne2ps_pbh(a8, b8)));
        put(2, &transmute::<_, [u16; 32]>(_mm512_cvtne2ps_pbh(a16, b16)));
        put(
            3,
            &transmute::<_, [u16; 8]>(_mm_mask_cvtneps_pbh(s8, k as u8, a4)),
        );
        put(
            4,
            &transmute::<_, [u16; 8]>(_mm_maskz_cvtneps_pbh(k as u8, a4)),
        );
        put(5, &transmute::<_, [u16; 8]>(_mm256_cvtneps_pbh(a8)));
        put(6, &transmute::<_, [u16; 16]>(_mm512_cvtneps_pbh(a16)));
        r
    }

    #[target_feature(enable = "avx512bf16,avx512vl,avx512f")]
    unsafe fn dot(acc: &[u32; 16], a: &[u16; 32], b: &[u16; 32]) -> [[u32; 16]; 3] {
        let pc = acc.as_ptr().cast::<f32>();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut r = [[0u32; 16]; 3];
        let r4: [u32; 4] = transmute(_mm_dpbf16_ps(
            _mm_loadu_ps(pc),
            transmute(_mm_loadu_si128(pa.cast())),
            transmute(_mm_loadu_si128(pb.cast())),
        ));
        let r8: [u32; 8] = transmute(_mm256_dpbf16_ps(
            _mm256_loadu_ps(pc),
            transmute(_mm256_loadu_si256(pa.cast())),
            transmute(_mm256_loadu_si256(pb.cast())),
        ));
        let r16: [u32; 16] = transmute(_mm512_dpbf16_ps(
            _mm512_loadu_ps(pc),
            transmute(_mm512_loadu_si512(pa.cast())),
            transmute(_mm512_loadu_si512(pb.cast())),
        ));
        r[0][..4].copy_from_slice(&r4);
        r[1][..8].copy_from_slice(&r8);
        r[2] = r16;
        r
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        if !emulated
            && !(is_x86_feature_detected!("avx512bf16") && is_x86_feature_detected!("avx512vl"))
        {
            println!("avx512bf16: skipped");
            return;
        }
        let mut checked = 0;
        for seed in 1..60u64 {
            let mut rng = Rng(seed);
            let f: [u32; 32] = black_box(std::array::from_fn(|i| rng.float(i)));
            let src: [u16; 16] = black_box(std::array::from_fn(|_| rng.next() as u16));
            let k = black_box(rng.next() as u16);
            let got = unsafe { convert(&f, &src, k) };
            // cvtne2ps2bf16 puts the second operand (f[16..]) in the low half.
            for (n, lanes) in [4, 8, 16].into_iter().enumerate() {
                for i in 0..2 * lanes {
                    let x = if i < lanes { f[16 + i] } else { f[i - lanes] };
                    assert_eq!(
                        got[n][i],
                        f32_to_bf16(x),
                        "cvtne2ps {lanes} seed {seed} word {i} src {x:#010x}"
                    );
                    checked += 1;
                }
            }
            for i in 0..8 {
                let conv = if i < 4 { f32_to_bf16(f[i]) } else { 0 };
                let on = i < 4 && k >> i & 1 == 1;
                assert_eq!(
                    got[3][i],
                    if on {
                        conv
                    } else if i < 4 {
                        src[i]
                    } else {
                        0
                    },
                    "mask_cvtneps seed {seed} word {i}"
                );
                assert_eq!(
                    got[4][i],
                    if on { conv } else { 0 },
                    "maskz_cvtneps seed {seed} word {i}"
                );
                assert_eq!(
                    got[5][i],
                    f32_to_bf16(f[i]),
                    "256 cvtneps seed {seed} word {i}"
                );
                checked += 3;
            }
            for i in 0..16 {
                assert_eq!(
                    got[6][i],
                    f32_to_bf16(f[i]),
                    "512 cvtneps seed {seed} word {i}"
                );
                checked += 1;
            }

            let acc: [u32; 16] = black_box(std::array::from_fn(|i| {
                ((rng.bf16(i) as u32) << 16) | (rng.next() as u32 & 0xffff)
            }));
            let a: [u16; 32] = black_box(std::array::from_fn(|i| rng.bf16(i)));
            let b: [u16; 32] = black_box(std::array::from_fn(|i| rng.bf16(i + 3)));
            let got = unsafe { dot(&acc, &a, &b) };
            for (n, lanes) in [4, 8, 16].into_iter().enumerate() {
                for i in 0..lanes {
                    let want = dp(acc[i], [a[2 * i], a[2 * i + 1]], [b[2 * i], b[2 * i + 1]]);
                    assert_eq!(
                        got[n][i],
                        want,
                        "dpbf16ps {lanes} seed {seed} lane {i}: acc {:#010x} a {:#06x} {:#06x} b {:#06x} {:#06x}",
                        acc[i],
                        a[2 * i],
                        a[2 * i + 1],
                        b[2 * i],
                        b[2 * i + 1]
                    );
                    checked += 1;
                }
            }
        }
        println!("avx512bf16: {checked} lanes ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
