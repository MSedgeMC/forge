// AVX-512 narrowing and widening arithmetic against scalar models: the
// truncating, signed- and unsigned-saturating `vpmov*` down-conversions
// (512-bit, masked, and 256/128-bit AVX-512VL), packs, multiply-add, sums
// of absolute differences, averages and high multiplies on `zmm`.
// `run_x86_avx512_p3.sh` compares LLVM, Forge and Forge with
// `FORGE_NO_V512=1`; `--emulated` runs without asking the CPU, `--detect`
// prints what the program detects.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    type B64 = [u8; 64];

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Values around every saturation bound of every element width.
        fn bytes(&mut self) -> B64 {
            let mut b: B64 = std::array::from_fn(|_| self.next() as u8);
            let shrink = self.next() % 4;
            for (i, x) in b.iter_mut().enumerate() {
                if (i as u64 + shrink) % 4 != 0 {
                    // Small magnitudes in the upper bytes of wider elements.
                    *x = if *x & 1 == 0 { 0 } else { 0xff };
                }
            }
            b
        }
    }

    pub fn hash(h: &mut u64, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            *h = (*h ^ u64::from_le_bytes(w)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
        }
    }

    fn ld(b: &B64) -> __m512i {
        unsafe { transmute(*b) }
    }
    fn st(v: __m512i) -> B64 {
        unsafe { transmute(v) }
    }
    /// A 128- or 256-bit result, zero-extended to 64 bytes.
    fn x(v: __m128i) -> B64 {
        let mut r = [0u8; 64];
        r[..16].copy_from_slice(&unsafe { transmute::<__m128i, [u8; 16]>(v) });
        r
    }
    fn y(v: __m256i) -> B64 {
        let mut r = [0u8; 64];
        r[..32].copy_from_slice(&unsafe { transmute::<__m256i, [u8; 32]>(v) });
        r
    }

    pub const OUTS: usize = 27;

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn p3_narrow(a: &B64, b: &B64, k: u64) -> [B64; OUTS] {
        let (va, vb) = (ld(a), ld(b));
        let src = _mm512_castsi512_si128(vb);
        let lo = _mm512_castsi512_si256(va);
        let lo128 = _mm512_castsi512_si128(va);
        [
            x(_mm512_cvtepi64_epi8(va)),
            x(_mm512_cvtsepi64_epi16(va)),
            y(_mm512_cvtusepi64_epi32(va)),
            x(_mm512_cvtepi32_epi8(va)),
            x(_mm512_cvtsepi32_epi8(va)),
            y(_mm512_cvtusepi32_epi16(va)),
            y(_mm512_cvtepi16_epi8(va)),
            y(_mm512_cvtsepi16_epi8(va)),
            y(_mm512_cvtusepi16_epi8(va)),
            x(_mm512_mask_cvtepi64_epi8(src, k as u8, va)),
            x(_mm512_maskz_cvtsepi32_epi8(k as u16, va)),
            x(_mm512_mask_cvtusepi64_epi16(src, k as u8, va)),
            x(_mm256_cvtepi64_epi8(lo)),
            x(_mm_cvtsepi32_epi8(lo128)),
            x(_mm256_cvtusepi16_epi8(lo)),
            x(_mm256_mask_cvtsepi64_epi32(src, k as u8, lo)),
            st(_mm512_packs_epi32(va, vb)),
            st(_mm512_packus_epi16(va, vb)),
            st(_mm512_packus_epi32(va, vb)),
            st(_mm512_packs_epi16(va, vb)),
            st(_mm512_maddubs_epi16(va, vb)),
            st(_mm512_madd_epi16(va, vb)),
            st(_mm512_sad_epu8(va, vb)),
            st(_mm512_avg_epu8(va, vb)),
            st(_mm512_mulhi_epi16(va, vb)),
            st(_mm512_mulhi_epu16(va, vb)),
            st(_mm512_mulhrs_epi16(va, vb)),
        ]
    }

    fn sat(v: i128, lo: i128, hi: i128) -> i128 {
        v.clamp(lo, hi)
    }

    /// `n` lanes of `from` bytes narrowed to `to` bytes by `f`, merged with
    /// `src` where `k` is clear (all lanes without a mask), the rest zero.
    fn narrow(a: &B64, from: usize, to: usize, n: usize, f: impl Fn(i128) -> i128, k: Option<(u64, Option<&B64>)>) -> B64 {
        let mut r = [0u8; 64];
        for i in 0..n {
            let mut e = [0u8; 16];
            e[..from].copy_from_slice(&a[i * from..(i + 1) * from]);
            let mut v = i128::from_le_bytes(e);
            v = v << (128 - 8 * from) >> (128 - 8 * from);
            let out = f(v).to_le_bytes();
            let lane = &mut r[i * to..(i + 1) * to];
            match k {
                Some((k, merge)) if k >> i & 1 == 0 => {
                    if let Some(m) = merge {
                        lane.copy_from_slice(&m[i * to..(i + 1) * to]);
                    }
                }
                _ => lane.copy_from_slice(&out[..to]),
            }
        }
        r
    }

    fn model(a: &B64, b: &B64, k: u64) -> [B64; OUTS] {
        let trunc = |v: i128| v;
        let s = |bits: u32| move |v: i128| sat(v, -(1 << (bits - 1)), (1 << (bits - 1)) - 1);
        // Unsigned saturation reads the source as unsigned.
        let us = |from: usize, bits: u32| move |v: i128| sat(v & ((1i128 << (8 * from)) - 1), 0, (1 << bits) - 1);
        let w = |x: &B64| -> [i16; 32] { unsafe { transmute(*x) } };
        let (wa, wb) = (w(a), w(b));
        let pack = |from: usize, to: usize, f: &dyn Fn(i128) -> i128| -> B64 {
            // Per 128-bit block: a's elements, then b's.
            let per = 16 / from;
            let mut r = [0u8; 64];
            for blk in 0..4 {
                for (half, x) in [a, b].into_iter().enumerate() {
                    for j in 0..per {
                        let i = blk * per + j;
                        let mut e = [0u8; 16];
                        e[..from].copy_from_slice(&x[i * from..(i + 1) * from]);
                        let v = i128::from_le_bytes(e) << (128 - 8 * from) >> (128 - 8 * from);
                        let at = blk * 16 + (half * per + j) * to;
                        r[at..at + to].copy_from_slice(&f(v).to_le_bytes()[..to]);
                    }
                }
            }
            r
        };
        let words = |f: &dyn Fn(usize) -> i16| -> B64 { unsafe { transmute::<[i16; 32], B64>(std::array::from_fn(|i| f(i))) } };
        let maddubs = words(&|i| {
            let p = |j: usize| i32::from(a[j]) * i32::from(b[j] as i8);
            (p(2 * i) + p(2 * i + 1)).clamp(-32768, 32767) as i16
        });
        let madd: B64 = unsafe {
            transmute::<[i32; 16], B64>(std::array::from_fn(|i| {
                (i32::from(wa[2 * i]) * i32::from(wb[2 * i])).wrapping_add(i32::from(wa[2 * i + 1]) * i32::from(wb[2 * i + 1]))
            }))
        };
        let sad: B64 = unsafe {
            transmute::<[u64; 8], B64>(std::array::from_fn(|i| (0..8).map(|j| u64::from(a[8 * i + j].abs_diff(b[8 * i + j]))).sum()))
        };
        [
            narrow(a, 8, 1, 8, trunc, None),
            narrow(a, 8, 2, 8, s(16), None),
            narrow(a, 8, 4, 8, us(8, 32), None),
            narrow(a, 4, 1, 16, trunc, None),
            narrow(a, 4, 1, 16, s(8), None),
            narrow(a, 4, 2, 16, us(4, 16), None),
            narrow(a, 2, 1, 32, trunc, None),
            narrow(a, 2, 1, 32, s(8), None),
            narrow(a, 2, 1, 32, us(2, 8), None),
            narrow(a, 8, 1, 8, trunc, Some((k, Some(b)))),
            narrow(a, 4, 1, 16, s(8), Some((k, None))),
            narrow(a, 8, 2, 8, us(8, 16), Some((k, Some(b)))),
            narrow(a, 8, 1, 4, trunc, None),
            narrow(a, 4, 1, 4, s(8), None),
            narrow(a, 2, 1, 16, us(2, 8), None),
            narrow(a, 8, 4, 4, s(32), Some((k, Some(b)))),
            pack(4, 2, &s(16)),
            pack(2, 1, &|v| sat(v, 0, 255)),
            pack(4, 2, &|v| sat(v, 0, 65535)),
            pack(2, 1, &s(8)),
            maddubs,
            madd,
            sad,
            std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8),
            words(&|i| ((i32::from(wa[i]) * i32::from(wb[i])) >> 16) as i16),
            words(&|i| ((u32::from(wa[i] as u16) * u32::from(wb[i] as u16)) >> 16) as i16),
            words(&|i| ((((i32::from(wa[i]) * i32::from(wb[i])) >> 14) + 1) >> 1) as i16),
        ]
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
    }

    pub fn run() -> u64 {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut h = 0xcbf2_9ce4_8422_2325;
        for round in 0..256 {
            let (a, b) = (rng.bytes(), rng.bytes());
            let k = match round % 4 {
                0 => !0,
                1 => 0,
                _ => rng.next(),
            };
            let got = unsafe { p3_narrow(black_box(&a), black_box(&b), k) };
            let want = model(&a, &b, k);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g, w, "narrow {i}, round {round}");
                hash(&mut h, g);
            }
        }
        h
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        let args: Vec<String> = std::env::args().collect();
        if args.iter().any(|a| a == "--detect") {
            println!("avx512 detected: {}", x86::detected());
        } else if args.iter().any(|a| a == "--emulated") || x86::detected() {
            println!("avx512 narrow hash {:016x}", x86::run());
        } else {
            println!("avx512 narrow skipped");
        }
    }
}
