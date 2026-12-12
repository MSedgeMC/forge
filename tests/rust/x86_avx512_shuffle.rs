// AVX-512 shuffles and permutes against scalar models: whole-block and
// in-block 512-bit shuffles, constant and variable two-source permutes,
// byte shuffles, alignr, zero-extension and the 256- and 128-bit AVX-512VL
// permutes. `run_x86_avx512_p3.sh` compares LLVM, Forge and Forge with
// `FORGE_NO_V512=1`; `--emulated` runs without asking the CPU (Forge's
// `FORGE_NO_V512=1` build needs no AVX-512), `--detect` prints what the
// program detects.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    type D16 = [u32; 16];

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn dwords(&mut self) -> D16 {
            std::array::from_fn(|_| self.next() as u32)
        }
    }

    pub fn hash(h: &mut u64, words: &[u32]) {
        for &w in words {
            *h = (*h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
        }
    }

    pub const OUTS: usize = 13;

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn p3_shuffle(a: &D16, b: &D16, idx: &D16, out: &mut [D16; OUTS]) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        let vb = _mm512_loadu_si512(b.as_ptr().cast());
        let vi = _mm512_loadu_si512(idx.as_ptr().cast());
        let r: [__m512i; 11] = [
            _mm512_shuffle_i64x2::<0b01_00_11_10>(va, vb),
            _mm512_shuffle_epi32::<0b00_01_10_11>(va),
            _mm512_permutexvar_epi32(vi, va),
            _mm512_permutex2var_epi32(va, vi, vb),
            _mm512_permutex2var_epi64(va, _mm512_set_epi64(0, 15, 1, 14, 2, 13, 8, 7), vb),
            _mm512_shuffle_epi8(va, vi),
            _mm512_unpacklo_epi32(va, vb),
            _mm512_alignr_epi32::<5>(va, vb),
            _mm512_permutex_epi64::<0b10_11_00_01>(va),
            _mm512_inserti64x4::<1>(_mm512_zextsi128_si512(_mm512_castsi512_si128(vb)), _mm512_extracti64x4_epi64::<0>(va)),
            _mm512_alignr_epi8::<3>(va, vb),
        ];
        for (o, v) in out.iter_mut().zip(r) {
            _mm512_storeu_si512(o.as_mut_ptr().cast(), v);
        }
        // AVX-512VL: 256-bit two-source dword permute and 128-bit word permute.
        let lo = |v: __m512i| _mm512_castsi512_si256(v);
        let p256 = _mm256_permutex2var_epi32(lo(va), lo(vi), lo(vb));
        let p128 = _mm_permutexvar_epi16(_mm512_castsi512_si128(vi), _mm512_castsi512_si128(va));
        _mm512_storeu_si512(out[11].as_mut_ptr().cast(), _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p256), _mm256_zextsi128_si256(p128)));
        _mm512_storeu_si512(out[12].as_mut_ptr().cast(), _mm512_broadcast_i32x4(_mm512_castsi512_si128(vb)));
    }

    fn bytes(d: &D16) -> [u8; 64] {
        unsafe { transmute(*d) }
    }
    fn dwords(b: [u8; 64]) -> D16 {
        unsafe { transmute(b) }
    }
    fn words(d: &D16) -> [u16; 32] {
        unsafe { transmute(*d) }
    }

    fn model(a: &D16, b: &D16, idx: &D16) -> [D16; OUTS] {
        let qa: [u64; 8] = unsafe { transmute(*a) };
        let qb: [u64; 8] = unsafe { transmute(*b) };
        let q = |v: [u64; 8]| -> D16 { unsafe { transmute(v) } };
        let ab = |i: usize| if i < 16 { a[i] } else { b[i - 16] };
        let (ba, bb, bi) = (bytes(a), bytes(b), bytes(idx));
        let blocks = |imm: usize| -> D16 {
            std::array::from_fn(|i| {
                let blk = imm >> (2 * (i / 4)) & 3;
                (if i < 8 { a } else { b })[blk * 4 + i % 4]
            })
        };
        let pick2q = [7u64, 8, 13, 2, 14, 1, 15, 0];
        let (wa, wi) = (words(a), words(idx));
        let mut p256 = [0u32; 8];
        for i in 0..8 {
            let s = idx[i] as usize & 15;
            p256[i] = if s < 8 { a[s] } else { b[s - 8] };
        }
        let p128: [u16; 8] = std::array::from_fn(|i| wa[wi[i] as usize & 7]);
        let p128: [u32; 4] = unsafe { transmute(p128) };
        [
            blocks(0b01_00_11_10),
            std::array::from_fn(|i| a[i / 4 * 4 + 3 - i % 4]),
            std::array::from_fn(|i| a[idx[i] as usize & 15]),
            std::array::from_fn(|i| ab(idx[i] as usize & 31)),
            q(std::array::from_fn(|i| {
                let s = pick2q[i] as usize;
                if s < 8 { qa[s] } else { qb[s - 8] }
            })),
            dwords(std::array::from_fn(|i| {
                let s = bi[i];
                if s & 0x80 != 0 { 0 } else { ba[i / 16 * 16 + (s & 15) as usize] }
            })),
            std::array::from_fn(|i| {
                let base = i / 4 * 4 + i % 4 / 2;
                if i % 2 == 0 { a[base] } else { b[base] }
            }),
            std::array::from_fn(|i| if i + 5 < 16 { b[i + 5] } else { a[i + 5 - 16] }),
            q(std::array::from_fn(|i| qa[i / 4 * 4 + [1, 0, 3, 2][i % 4]])),
            std::array::from_fn(|i| if i < 4 { b[i] } else if i < 8 { 0 } else { a[i - 8] }),
            dwords(std::array::from_fn(|i| {
                let (blk, j) = (i / 16 * 16, i % 16 + 3);
                if j < 16 { bb[blk + j] } else { ba[blk + j - 16] }
            })),
            std::array::from_fn(|i| if i < 8 { p256[i] } else if i < 12 { p128[i - 8] } else { 0 }),
            std::array::from_fn(|i| b[i % 4]),
        ]
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
    }

    pub fn run() -> u64 {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let mut h = 0xcbf2_9ce4_8422_2325;
        for round in 0..64 {
            let (a, b) = (rng.dwords(), rng.dwords());
            let mut idx = rng.dwords();
            if round % 4 == 0 {
                // Byte indices without the zeroing bit, and in-range lanes.
                idx = idx.map(|v| v & 0x7f7f_7f7f);
            }
            let mut out = [[0u32; 16]; OUTS];
            unsafe { p3_shuffle(black_box(&a), black_box(&b), black_box(&idx), &mut out) };
            let want = model(&a, &b, &idx);
            for (k, (got, want)) in out.iter().zip(&want).enumerate() {
                assert_eq!(got, want, "shuffle {k}, round {round}");
                hash(&mut h, got);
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
            println!("avx512 shuffle hash {:016x}", x86::run());
        } else {
            println!("avx512 shuffle skipped");
        }
    }
}
