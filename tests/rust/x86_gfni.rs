// GFNI (`_mm*_gf2p8mul_epi8`, `_mm*_gf2p8affine_epi64_epi8`,
// `_mm*_gf2p8affineinv_epi64_epi8`) against a scalar model of the SDM
// pseudo-code. Forge emulates the instructions, so `--emulated` runs them
// whatever the CPU has (its default build still needs AVX-512F for the `zmm`
// registers of the 512-bit forms, its `FORGE_NO_V512=1` build nothing);
// otherwise they only run when the CPU has GFNI.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box};

    fn mul(mut a: u8, mut b: u8) -> u8 {
        let mut r = 0;
        while b != 0 {
            if b & 1 != 0 {
                r ^= a;
            }
            a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
            b >>= 1;
        }
        r
    }

    fn inv(a: u8) -> u8 {
        (1..=255u8).find(|&b| mul(a, b) == 1).unwrap_or(0)
    }

    fn affine(x: u8, m: u64, imm: u8) -> u8 {
        let mut r = 0;
        for i in 0..8 {
            let row = (m >> (8 * (7 - i))) as u8;
            r |= ((((row & x).count_ones() & 1) as u8) ^ ((imm >> i) & 1)) << i;
        }
        r
    }

    fn data(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            })
            .collect()
    }

    fn matrix(v: &[u8], lane: usize) -> u64 {
        u64::from_le_bytes(v[8 * lane..8 * lane + 8].try_into().unwrap())
    }

    #[target_feature(enable = "gfni,sse2")]
    unsafe fn run128(x: &[u8], y: &[u8]) -> [[u8; 16]; 4] {
        let (a, b) = (_mm_loadu_si128(x.as_ptr().cast()), _mm_loadu_si128(y.as_ptr().cast()));
        let r = [
            _mm_gf2p8mul_epi8(a, b),
            _mm_gf2p8affine_epi64_epi8::<0x63>(a, b),
            _mm_gf2p8affineinv_epi64_epi8::<0x63>(a, b),
            _mm_gf2p8affine_epi64_epi8::<0>(a, b),
        ];
        r.map(|v| std::mem::transmute(v))
    }

    #[target_feature(enable = "gfni,avx")]
    unsafe fn run256(x: &[u8], y: &[u8]) -> [[u8; 32]; 3] {
        let (a, b) = (_mm256_loadu_si256(x.as_ptr().cast()), _mm256_loadu_si256(y.as_ptr().cast()));
        let r = [
            _mm256_gf2p8mul_epi8(a, b),
            _mm256_gf2p8affine_epi64_epi8::<0x1f>(a, b),
            _mm256_gf2p8affineinv_epi64_epi8::<0xa5>(a, b),
        ];
        r.map(|v| std::mem::transmute(v))
    }

    #[target_feature(enable = "gfni,avx512f")]
    unsafe fn run512(x: &[u8], y: &[u8]) -> [[u8; 64]; 3] {
        let (a, b) = (_mm512_loadu_si512(x.as_ptr().cast()), _mm512_loadu_si512(y.as_ptr().cast()));
        let r = [
            _mm512_gf2p8mul_epi8(a, b),
            _mm512_gf2p8affine_epi64_epi8::<0x3c>(a, b),
            _mm512_gf2p8affineinv_epi64_epi8::<0x5a>(a, b),
        ];
        r.map(|v| std::mem::transmute(v))
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        if !emulated && !is_x86_feature_detected!("gfni") {
            println!("gfni: skipped");
            return;
        }
        let mut checked = 0;
        for seed in 1..40u64 {
            let (x, y) = (data(seed, 64), data(seed * 77 + 5, 64));
            let (x, y) = (black_box(x), black_box(y));
            let [m, a, ai, a0] = unsafe { run128(&x, &y) };
            for i in 0..16 {
                let row = matrix(&y, i / 8);
                assert_eq!(m[i], mul(x[i], y[i]), "gf2p8mul seed {seed} byte {i}");
                assert_eq!(a[i], affine(x[i], row, 0x63), "gf2p8affine seed {seed} byte {i}");
                assert_eq!(ai[i], affine(inv(x[i]), row, 0x63), "gf2p8affineinv seed {seed} byte {i}");
                assert_eq!(a0[i], affine(x[i], row, 0), "gf2p8affine imm 0 seed {seed} byte {i}");
                checked += 4;
            }
            if emulated || is_x86_feature_detected!("avx") {
                let [m, a, ai] = unsafe { run256(&x, &y) };
                for i in 0..32 {
                    let row = matrix(&y, i / 8);
                    assert_eq!(m[i], mul(x[i], y[i]), "256 gf2p8mul seed {seed} byte {i}");
                    assert_eq!(a[i], affine(x[i], row, 0x1f), "256 gf2p8affine seed {seed} byte {i}");
                    assert_eq!(ai[i], affine(inv(x[i]), row, 0xa5), "256 gf2p8affineinv seed {seed} byte {i}");
                    checked += 3;
                }
            }
            if emulated || is_x86_feature_detected!("avx512f") {
                let [m, a, ai] = unsafe { run512(&x, &y) };
                for i in 0..64 {
                    let row = matrix(&y, i / 8);
                    assert_eq!(m[i], mul(x[i], y[i]), "512 gf2p8mul seed {seed} byte {i}");
                    assert_eq!(a[i], affine(x[i], row, 0x3c), "512 gf2p8affine seed {seed} byte {i}");
                    assert_eq!(ai[i], affine(inv(x[i]), row, 0x5a), "512 gf2p8affineinv seed {seed} byte {i}");
                    checked += 3;
                }
            }
        }
        // The AES S-box is the affine-inverse transform with this matrix.
        let sbox_matrix = 0xf1e3_c78f_1f3e_7cf8u64;
        let x = black_box([0u8, 1, 2, 0x53, 0xff, 0x10, 0x80, 0x7f, 0xca, 0x01, 0x9a, 0x45, 0x63, 0xc5, 0x3c, 0xee]);
        let y = black_box([sbox_matrix.to_le_bytes(), sbox_matrix.to_le_bytes()].concat());
        let [_, _, s, _] = unsafe { run128(&x, &y) };
        assert_eq!(&s[..5], &[0x63, 0x7c, 0x77, 0xed, 0x16], "AES S-box");
        println!("gfni: {checked} bytes ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
