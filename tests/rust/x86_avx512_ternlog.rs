// AVX-512 bitwise and shift families against scalar models: ternary logic
// with constant immediates (512-bit, merge and zero masked, 256/128-bit
// AVX-512VL), rotates by immediates and by vectors, variable shifts of
// every element width, and shifts by a count register including counts
// past the element width. `run_x86_avx512_p3.sh` compares LLVM, Forge and
// Forge with `FORGE_NO_V512=1`; `--emulated` runs without asking the CPU,
// `--detect` prints what the program detects.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    type Q8 = [u64; 8];

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn qwords(&mut self) -> Q8 {
            std::array::from_fn(|_| self.next())
        }
    }

    pub fn hash(h: &mut u64, q: &[u64]) {
        for &w in q {
            *h = (*h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
        }
    }

    fn ld(q: &Q8) -> __m512i {
        unsafe { transmute(*q) }
    }
    fn st(v: __m512i) -> Q8 {
        unsafe { transmute(v) }
    }

    fn tern(imm: u8, a: u64, b: u64, c: u64) -> u64 {
        (0..64).fold(0, |r, i| {
            let index = (a >> i & 1) << 2 | (b >> i & 1) << 1 | (c >> i & 1);
            r | (u64::from(imm) >> index & 1) << i
        })
    }

    macro_rules! ternlogs {
        ($($imm:literal),*) => {
            pub const IMMS: &[u8] = &[$($imm),*];

            /// Per immediate: epi32, epi64, masked epi32, zero-masked epi64,
            /// and 256-bit epi32 | 128-bit epi64 in one vector.
            #[no_mangle]
            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512vl")]
            pub fn p3_ternlog(a: &Q8, b: &Q8, c: &Q8, k: u16, out: &mut Vec<Q8>) {
                let (va, vb, vc) = (ld(a), ld(b), ld(c));
                let lo = |v: __m512i| _mm512_castsi512_si256(v);
                let lo128 = |v: __m512i| _mm512_castsi512_si128(v);
                $(
                    out.push(st(_mm512_ternarylogic_epi32::<$imm>(va, vb, vc)));
                    out.push(st(_mm512_ternarylogic_epi64::<$imm>(va, vb, vc)));
                    out.push(st(_mm512_mask_ternarylogic_epi32::<$imm>(va, k, vb, vc)));
                    out.push(st(_mm512_maskz_ternarylogic_epi64::<$imm>(k as u8, va, vb, vc)));
                    out.push(st(_mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_ternarylogic_epi32::<$imm>(lo(va), lo(vb), lo(vc))),
                        _mm256_zextsi128_si256(_mm_maskz_ternarylogic_epi64::<$imm>(k as u8, lo128(va), lo128(vb), lo128(vc))),
                    )));
                )*
            }
        };
    }
    ternlogs!(0x00, 0x01, 0x0f, 0x1e, 0x3c, 0x55, 0x5a, 0x66, 0x78, 0x96, 0xca, 0xd8, 0xe2, 0xe8, 0xfe, 0xff);

    fn tern_model(a: &Q8, b: &Q8, c: &Q8, k: u16) -> Vec<Q8> {
        let d = |q: Q8| -> [u32; 16] { unsafe { transmute(q) } };
        let q = |d: [u32; 16]| -> Q8 { unsafe { transmute(d) } };
        let mut out = Vec::new();
        for &imm in IMMS {
            let full: Q8 = std::array::from_fn(|i| tern(imm, a[i], b[i], c[i]));
            let (fd, ad) = (d(full), d(*a));
            out.push(full);
            out.push(full);
            out.push(q(std::array::from_fn(|i| if k >> i & 1 == 1 { fd[i] } else { ad[i] })));
            out.push(std::array::from_fn(|i| if k >> i & 1 == 1 { full[i] } else { 0 }));
            out.push(std::array::from_fn(|i| match i {
                0..4 => full[i],
                4..6 if k >> (i - 4) & 1 == 1 => full[i - 4],
                _ => 0,
            }));
        }
        out
    }

    pub const SHIFTS: usize = 16;

    /// Rotates and shifts; `n` holds per-lane counts (any value), `count`
    /// the count of the `sll`/`sra`/`srl` forms (its low 64 bits).
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn p3_shift(a: &Q8, n: &Q8, count: u64) -> [Q8; SHIFTS] {
        let (va, vn) = (ld(a), ld(n));
        let cnt = _mm_set_epi64x(-1, count as i64);
        let lo = |v: __m512i| _mm512_castsi512_si256(v);
        let lo128 = |v: __m512i| _mm512_castsi512_si128(v);
        let pair = |y: __m256i, x: __m128i| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y), _mm256_zextsi128_si256(x));
        [
            st(_mm512_rol_epi32::<7>(va)),
            st(_mm512_ror_epi64::<13>(va)),
            st(_mm512_rolv_epi32(va, vn)),
            st(_mm512_rorv_epi64(va, vn)),
            st(pair(_mm256_rolv_epi32(lo(va), lo(vn)), _mm_ror_epi32::<3>(lo128(va)))),
            st(_mm512_sllv_epi16(va, vn)),
            st(_mm512_srav_epi64(va, vn)),
            st(_mm512_srlv_epi32(va, vn)),
            st(_mm512_srav_epi16(va, vn)),
            st(_mm512_sll_epi32(va, cnt)),
            st(_mm512_sra_epi64(va, cnt)),
            st(_mm512_srl_epi16(va, cnt)),
            st(_mm512_sra_epi16(va, cnt)),
            st(_mm512_srai_epi64::<70>(va)),
            st(pair(_mm256_sra_epi64(lo(va), cnt), _mm_srav_epi64(lo128(va), lo128(vn)))),
            st(pair(_mm256_sllv_epi16(lo(va), lo(vn)), _mm_srlv_epi16(lo128(va), lo128(vn)))),
        ]
    }

    /// Lanes of `bits` bits of `a` and `n` mapped by `f`.
    fn lanes(a: &Q8, n: &Q8, bits: u32, f: impl Fn(u64, u64) -> u64) -> Q8 {
        let per = 64 / bits;
        let m = if bits == 64 { !0 } else { (1u64 << bits) - 1 };
        std::array::from_fn(|i| {
            (0..per).fold(0, |r, j| {
                let s = j * bits;
                r | (f(a[i] >> s & m, n[i] >> s & m) & m) << s
            })
        })
    }

    fn shift_model(a: &Q8, n: &Q8, count: u64) -> [Q8; SHIFTS] {
        let sext = |v: u64, bits: u32| ((v << (64 - bits)) as i64 >> (64 - bits)) as u64;
        let shl = move |bits: u32| move |v: u64, s: u64| if s >= u64::from(bits) { 0 } else { v << s };
        let shr = move |bits: u32| move |v: u64, s: u64| if s >= u64::from(bits) { 0 } else { v >> s };
        let sar = move |bits: u32| move |v: u64, s: u64| (sext(v, bits) as i64 >> s.min(u64::from(bits) - 1)) as u64;
        let rol = |bits: u32| move |v: u64, s: u64| {
            let s = (s % u64::from(bits)) as u32;
            if s == 0 { v } else { v << s | v >> (bits - s) }
        };
        let ror = |bits: u32| move |v: u64, s: u64| rol(bits)(v, (u64::from(bits) - s % u64::from(bits)) % u64::from(bits));
        let by = |bits: u32, f: &dyn Fn(u64, u64) -> u64, s: u64| lanes(a, n, bits, |v, _| f(v, s));
        let half = |y: Q8, x: Q8| -> Q8 { [y[0], y[1], y[2], y[3], x[0], x[1], 0, 0] };
        [
            by(32, &rol(32), 7),
            by(64, &ror(64), 13),
            lanes(a, n, 32, rol(32)),
            lanes(a, n, 64, ror(64)),
            half(lanes(a, n, 32, rol(32)), by(32, &ror(32), 3)),
            lanes(a, n, 16, shl(16)),
            lanes(a, n, 64, sar(64)),
            lanes(a, n, 32, shr(32)),
            lanes(a, n, 16, sar(16)),
            by(32, &shl(32), count),
            by(64, &sar(64), count),
            by(16, &shr(16), count),
            by(16, &sar(16), count),
            by(64, &sar(64), 70),
            half(by(64, &sar(64), count), lanes(a, n, 64, sar(64))),
            half(lanes(a, n, 16, shl(16)), lanes(a, n, 16, shr(16))),
        ]
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
    }

    pub fn run() -> u64 {
        let mut rng = Rng(0x5851_f42d_4c95_7f2d);
        let mut h = 0xcbf2_9ce4_8422_2325;
        let mut out = Vec::new();
        for round in 0..96u64 {
            let (a, b, c) = (rng.qwords(), rng.qwords(), rng.qwords());
            let k = rng.next() as u16;
            out.clear();
            unsafe { p3_ternlog(black_box(&a), black_box(&b), black_box(&c), k, &mut out) };
            assert_eq!(out, tern_model(&a, &b, &c, k), "ternlog, round {round}");
            out.iter().for_each(|q| hash(&mut h, q));

            // Small counts, counts at and past each width, and huge ones.
            let mut n = rng.qwords();
            match round % 3 {
                0 => n = n.map(|v| v & 0x001f_001f_001f_001f),
                1 => n = n.map(|v| v & 0x007f_007f_007f_007f),
                _ => {}
            }
            let count = [0, 1, 5, 15, 16, 31, 32, 33, 63, 64, 100, u64::MAX][round as usize % 12];
            let got = unsafe { p3_shift(black_box(&a), black_box(&n), count) };
            for (i, (g, w)) in got.iter().zip(&shift_model(&a, &n, count)).enumerate() {
                assert_eq!(g, w, "shift {i}, round {round}, count {count}");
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
            println!("avx512 ternlog hash {:016x}", x86::run());
        } else {
            println!("avx512 ternlog skipped");
        }
    }
}
