// IFMA (`_mm*_madd52lo_epu64`, `_mm*_madd52hi_epu64`, their masked forms and
// the AVX-IFMA `_mm*_madd52{lo,hi}_avx_epu64`): the known answer from the
// intrinsics' own tests, and a u128 scalar model on random inputs, including
// operands with bits above 52 set. Forge emulates the instructions, so
// `--emulated` runs them whatever the CPU has (its default build still needs
// AVX-512F for the `zmm` registers of the 512-bit forms, its `FORGE_NO_V512=1`
// build nothing); otherwise each group only runs when the CPU has its
// features.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    const M52: u64 = (1 << 52) - 1;

    fn model(high: bool, z: u64, x: u64, y: u64) -> u64 {
        let p = (x & M52) as u128 * (y & M52) as u128;
        let part = if high {
            (p >> 52) as u64
        } else {
            p as u64 & M52
        };
        z.wrapping_add(part)
    }

    fn models<const N: usize>(high: bool, z: [u64; N], x: [u64; N], y: [u64; N]) -> [u64; N] {
        std::array::from_fn(|i| model(high, z[i], x[i], y[i]))
    }

    type Q8 = [u64; 8];
    type Q4 = [u64; 4];
    type Q2 = [u64; 2];

    #[target_feature(enable = "avx512ifma")]
    unsafe fn ifma512(high: bool, k: u8, z: Q8, x: Q8, y: Q8) -> [Q8; 3] {
        let (z, x, y): (__m512i, __m512i, __m512i) = (transmute(z), transmute(x), transmute(y));
        if high {
            [
                transmute(_mm512_madd52hi_epu64(z, x, y)),
                transmute(_mm512_mask_madd52hi_epu64(z, k, x, y)),
                transmute(_mm512_maskz_madd52hi_epu64(k, z, x, y)),
            ]
        } else {
            [
                transmute(_mm512_madd52lo_epu64(z, x, y)),
                transmute(_mm512_mask_madd52lo_epu64(z, k, x, y)),
                transmute(_mm512_maskz_madd52lo_epu64(k, z, x, y)),
            ]
        }
    }

    #[target_feature(enable = "avx512ifma,avx512vl")]
    unsafe fn ifma_vl(high: bool, z: Q4, x: Q4, y: Q4) -> (Q4, Q2) {
        let (z4, x4, y4): (__m256i, __m256i, __m256i) = (transmute(z), transmute(x), transmute(y));
        let (z2, x2, y2): (__m128i, __m128i, __m128i) = (
            transmute([z[0], z[1]]),
            transmute([x[0], x[1]]),
            transmute([y[0], y[1]]),
        );
        if high {
            (
                transmute(_mm256_madd52hi_epu64(z4, x4, y4)),
                transmute(_mm_madd52hi_epu64(z2, x2, y2)),
            )
        } else {
            (
                transmute(_mm256_madd52lo_epu64(z4, x4, y4)),
                transmute(_mm_madd52lo_epu64(z2, x2, y2)),
            )
        }
    }

    #[target_feature(enable = "avxifma")]
    unsafe fn ifma_avx(high: bool, z: Q4, x: Q4, y: Q4) -> (Q4, Q2) {
        let (z4, x4, y4): (__m256i, __m256i, __m256i) = (transmute(z), transmute(x), transmute(y));
        let (z2, x2, y2): (__m128i, __m128i, __m128i) = (
            transmute([z[0], z[1]]),
            transmute([x[0], x[1]]),
            transmute([y[0], y[1]]),
        );
        if high {
            (
                transmute(_mm256_madd52hi_avx_epu64(z4, x4, y4)),
                transmute(_mm_madd52hi_avx_epu64(z2, x2, y2)),
            )
        } else {
            (
                transmute(_mm256_madd52lo_avx_epu64(z4, x4, y4)),
                transmute(_mm_madd52lo_avx_epu64(z2, x2, y2)),
            )
        }
    }

    pub fn run() {
        // The known answer from the intrinsics' tests checks the model.
        assert_eq!(
            model(true, 10 << 40, (11 << 40) + 4, (12 << 40) + 3),
            11030549757952
        );
        let emulated = std::env::args().any(|a| a == "--emulated");
        let has512 = emulated || is_x86_feature_detected!("avx512ifma");
        let has_vl = emulated
            || (is_x86_feature_detected!("avx512ifma") && is_x86_feature_detected!("avx512vl"));
        let has_avx = emulated || is_x86_feature_detected!("avxifma");
        if !(has512 || has_vl || has_avx) {
            println!("ifma: skipped");
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for n in 0..500 {
            // Mostly full 64-bit operands, sometimes all-ones low 52 bits.
            let mut lane = |i: usize| if (n + i) % 7 == 0 { u64::MAX } else { next() };
            let z: Q8 = black_box(std::array::from_fn(&mut lane));
            let x: Q8 = black_box(std::array::from_fn(&mut lane));
            let y: Q8 = black_box(std::array::from_fn(&mut lane));
            let k = black_box(next() as u8);
            for high in [false, true] {
                let want = models(high, z, x, y);
                if has512 {
                    let [plain, mask, maskz] = unsafe { ifma512(high, k, z, x, y) };
                    let pick = |i: usize, other: u64| if k >> i & 1 == 1 { want[i] } else { other };
                    assert_eq!(plain, want, "512 high={high} {z:x?} {x:x?} {y:x?}");
                    assert_eq!(
                        mask,
                        std::array::from_fn(|i| pick(i, z[i])),
                        "512 mask high={high} k={k:#x}"
                    );
                    assert_eq!(
                        maskz,
                        std::array::from_fn(|i| pick(i, 0)),
                        "512 maskz high={high} k={k:#x}"
                    );
                    checked += 3;
                }
                let (z4, x4, y4): (Q4, Q4, Q4) = (
                    z[..4].try_into().unwrap(),
                    x[..4].try_into().unwrap(),
                    y[..4].try_into().unwrap(),
                );
                let (w4, w2): (Q4, Q2) =
                    (want[..4].try_into().unwrap(), want[..2].try_into().unwrap());
                if has_vl {
                    assert_eq!(
                        unsafe { ifma_vl(high, z4, x4, y4) },
                        (w4, w2),
                        "vl high={high}"
                    );
                    checked += 2;
                }
                if has_avx {
                    assert_eq!(
                        unsafe { ifma_avx(high, z4, x4, y4) },
                        (w4, w2),
                        "avx high={high}"
                    );
                    checked += 2;
                }
            }
        }
        println!("ifma: {checked} cases ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
