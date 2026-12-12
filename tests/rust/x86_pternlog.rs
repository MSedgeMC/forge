// AVX-512 ternary logic (`_mm*_ternarylogic_epi{32,64}` and their masked
// forms) against a bitwise scalar model, for a spread of immediates on
// random inputs. Forge emulates the instruction, so `--emulated` runs it
// whatever the CPU has (its default build still needs AVX-512F for the `zmm`
// registers of the 512-bit forms, its `FORGE_NO_V512=1` build nothing);
// otherwise each group only runs when the CPU has its features.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    type Q8 = [u64; 8];
    type D16 = [u32; 16];

    fn model(imm: u8, a: u64, b: u64, c: u64) -> u64 {
        (0..64).fold(0, |r, i| {
            let index = (a >> i & 1) << 2 | (b >> i & 1) << 1 | (c >> i & 1);
            r | (u64::from(imm) >> index & 1) << i
        })
    }

    fn dwords(q: Q8) -> D16 {
        unsafe { transmute(q) }
    }

    macro_rules! check_imms {
        ($a:ident, $b:ident, $c:ident, $k:ident, $checked:ident, $has512:ident, $has_vl:ident, [$($imm:literal),*]) => {$(
            let want: Q8 = std::array::from_fn(|i| model($imm, $a[i], $b[i], $c[i]));
            if $has512 {
                let [d, q, dm, dz, qm, qz] = unsafe { tern512::<$imm>($k, $a, $b, $c) };
                assert_eq!(q, want, "epi64 imm={:#x}", $imm);
                assert_eq!(dwords(d), dwords(want), "epi32 imm={:#x}", $imm);
                let (w, a32) = (dwords(want), dwords($a));
                let pick_d = |i: usize, other: u32| if $k >> i & 1 == 1 { w[i] } else { other };
                let pick_q = |i: usize, other: u64| if $k >> i & 1 == 1 { want[i] } else { other };
                assert_eq!(dwords(dm), std::array::from_fn(|i| pick_d(i, a32[i])), "epi32 mask imm={:#x}", $imm);
                assert_eq!(dwords(dz), std::array::from_fn(|i| pick_d(i, 0)), "epi32 maskz imm={:#x}", $imm);
                assert_eq!(qm, std::array::from_fn(|i| pick_q(i, $a[i])), "epi64 mask imm={:#x}", $imm);
                assert_eq!(qz, std::array::from_fn(|i| pick_q(i, 0)), "epi64 maskz imm={:#x}", $imm);
                $checked += 6;
            }
            if $has_vl {
                let (d4, q4, d2, q2) = unsafe { tern_vl::<$imm>($a, $b, $c) };
                let w4: [u64; 4] = want[..4].try_into().unwrap();
                let w2: [u64; 2] = want[..2].try_into().unwrap();
                assert_eq!((d4, q4, d2, q2), (w4, w4, w2, w2), "vl imm={:#x}", $imm);
                $checked += 4;
            }
        )*};
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn tern512<const IMM: i32>(k: u16, a: Q8, b: Q8, c: Q8) -> [Q8; 6] {
        let (a, b, c): (__m512i, __m512i, __m512i) = (transmute(a), transmute(b), transmute(c));
        [
            transmute(_mm512_ternarylogic_epi32::<IMM>(a, b, c)),
            transmute(_mm512_ternarylogic_epi64::<IMM>(a, b, c)),
            transmute(_mm512_mask_ternarylogic_epi32::<IMM>(a, k, b, c)),
            transmute(_mm512_maskz_ternarylogic_epi32::<IMM>(k, a, b, c)),
            transmute(_mm512_mask_ternarylogic_epi64::<IMM>(a, k as u8, b, c)),
            transmute(_mm512_maskz_ternarylogic_epi64::<IMM>(k as u8, a, b, c)),
        ]
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn tern_vl<const IMM: i32>(a: Q8, b: Q8, c: Q8) -> ([u64; 4], [u64; 4], [u64; 2], [u64; 2]) {
        let half = |v: Q8| -> __m256i { transmute([v[0], v[1], v[2], v[3]]) };
        let quarter = |v: Q8| -> __m128i { transmute([v[0], v[1]]) };
        (
            transmute(_mm256_ternarylogic_epi32::<IMM>(half(a), half(b), half(c))),
            transmute(_mm256_ternarylogic_epi64::<IMM>(half(a), half(b), half(c))),
            transmute(_mm_ternarylogic_epi32::<IMM>(quarter(a), quarter(b), quarter(c))),
            transmute(_mm_ternarylogic_epi64::<IMM>(quarter(a), quarter(b), quarter(c))),
        )
    }

    pub fn run() {
        // Immediate 0xca is the bitwise select `a ? b : c`.
        assert_eq!(model(0xca, 0xf0, 0xcc, 0xaa), 0xca);
        let emulated = std::env::args().any(|a| a == "--emulated");
        let has512 = emulated || is_x86_feature_detected!("avx512f");
        let has_vl = emulated || (is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl"));
        if !(has512 || has_vl) {
            println!("pternlog: skipped");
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
        for _ in 0..100 {
            let a: Q8 = black_box(std::array::from_fn(|_| next()));
            let b: Q8 = black_box(std::array::from_fn(|_| next()));
            let c: Q8 = black_box(std::array::from_fn(|_| next()));
            let k = black_box(next() as u16);
            check_imms!(a, b, c, k, checked, has512, has_vl,
                [0x00, 0x01, 0x0f, 0x1b, 0x3c, 0x55, 0x5a, 0x6e, 0x80, 0x96, 0xaa, 0xca, 0xd8, 0xe8, 0xf0, 0xfe, 0xff]);
        }
        println!("pternlog: {checked} cases ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
