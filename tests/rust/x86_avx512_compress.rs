// AVX-512 compress and expand against scalar models, for every element
// type, merge and zero masking, the 256- and 128-bit AVX-512VL forms, and a
// compare-and-compress filter over an array. `run_x86_avx512_p3.sh`
// compares LLVM, Forge and Forge with `FORGE_NO_V512=1`; `--emulated` runs
// without asking the CPU, `--detect` prints what the program detects.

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
        fn bytes(&mut self) -> B64 {
            std::array::from_fn(|_| self.next() as u8)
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

    pub const OUTS: usize = 10;

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512vl")]
    pub fn p3_compress(a: &B64, src: &B64, k: u16) -> [B64; OUTS] {
        let (va, vs) = (ld(a), ld(src));
        let k8 = k as u8;
        let lo = |v: __m512i| _mm512_castsi512_si256(v);
        let lo128 = |v: __m512i| _mm512_castsi512_si128(v);
        [
            st(_mm512_maskz_compress_epi32(k, va)),
            st(_mm512_mask_compress_epi32(vs, k, va)),
            st(_mm512_maskz_compress_epi64(k8, va)),
            st(_mm512_castps_si512(_mm512_mask_compress_ps(_mm512_castsi512_ps(vs), k, _mm512_castsi512_ps(va)))),
            st(_mm512_castpd_si512(_mm512_maskz_compress_pd(k8, _mm512_castsi512_pd(va)))),
            st(_mm512_mask_expand_epi32(vs, k, va)),
            st(_mm512_maskz_expand_epi64(k8, va)),
            st(_mm512_castps_si512(_mm512_maskz_expand_ps(k, _mm512_castsi512_ps(va)))),
            st(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_maskz_compress_epi32(k8, lo(va))),
                _mm256_zextsi128_si256(_mm_mask_expand_epi64(lo128(vs), k8 >> 4, lo128(va))),
            )),
            st(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_mask_expand_epi32(lo(vs), k8, lo(va))),
                _mm256_zextsi128_si256(_mm_maskz_compress_epi32(k8 >> 4, lo128(va))),
            )),
        ]
    }

    /// Lanes of `bytes` bytes, `n` of them, of `a` packed (`expand`: spread)
    /// to the selected positions, the others from `src` or zero.
    fn model_lanes(a: &[u8], src: Option<&[u8]>, k: u64, bytes: usize, n: usize, expand: bool) -> Vec<u8> {
        let lane = |x: &[u8], i: usize| x[i * bytes..(i + 1) * bytes].to_vec();
        let zero = vec![0u8; bytes];
        let mut out: Vec<Vec<u8>> = (0..n).map(|i| src.map_or(zero.clone(), |s| lane(s, i))).collect();
        if expand {
            let mut next = 0;
            for (i, o) in out.iter_mut().enumerate() {
                if k >> i & 1 == 1 {
                    *o = lane(a, next);
                    next += 1;
                }
            }
        } else {
            let picked: Vec<usize> = (0..n).filter(|i| k >> i & 1 == 1).collect();
            for (j, &i) in picked.iter().enumerate() {
                out[j] = lane(a, i);
            }
        }
        out.concat()
    }

    fn model(a: &B64, src: &B64, k: u16) -> [B64; OUTS] {
        let k = u64::from(k);
        let k8 = k & 0xff;
        let full = |v: Vec<u8>| -> B64 {
            let mut r = [0u8; 64];
            r[..v.len()].copy_from_slice(&v);
            r
        };
        let halves = |lo: Vec<u8>, hi: Vec<u8>| -> B64 {
            let mut r = [0u8; 64];
            r[..32].copy_from_slice(&lo);
            r[32..32 + hi.len()].copy_from_slice(&hi);
            r
        };
        [
            full(model_lanes(a, None, k, 4, 16, false)),
            full(model_lanes(a, Some(src), k, 4, 16, false)),
            full(model_lanes(a, None, k8, 8, 8, false)),
            full(model_lanes(a, Some(src), k, 4, 16, false)),
            full(model_lanes(a, None, k8, 8, 8, false)),
            full(model_lanes(a, Some(src), k, 4, 16, true)),
            full(model_lanes(a, None, k8, 8, 8, true)),
            full(model_lanes(a, None, k, 4, 16, true)),
            halves(model_lanes(a, None, k8, 4, 8, false), model_lanes(a, Some(src), k8 >> 4, 8, 2, true)),
            halves(model_lanes(a, Some(src), k8, 4, 8, true), model_lanes(a, None, k8 >> 4, 4, 4, false)),
        ]
    }

    /// The elements of `xs` above `t`, in order: compare into a mask,
    /// compress, and advance by its population count.
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub fn p3_filter(xs: &[i32], t: i32, out: &mut Vec<i32>) {
        out.clear();
        let mut chunks = xs.chunks_exact(16);
        let vt = _mm512_set1_epi32(t);
        for c in &mut chunks {
            let v = unsafe { _mm512_loadu_si512(c.as_ptr().cast()) };
            let k = _mm512_cmpgt_epi32_mask(v, vt);
            let packed: [i32; 16] = unsafe { transmute(_mm512_maskz_compress_epi32(k, v)) };
            out.extend_from_slice(&packed[..k.count_ones() as usize]);
        }
        out.extend(chunks.remainder().iter().filter(|&&x| x > t));
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl")
    }

    pub fn run() -> u64 {
        let mut rng = Rng(0x0bad_cafe_dead_beef);
        let mut h = 0xcbf2_9ce4_8422_2325;
        for round in 0..256u32 {
            let (a, src) = (rng.bytes(), rng.bytes());
            let k = match round % 8 {
                0 => 0,
                1 => 0xffff,
                2 => 1 << (round / 8 % 16),
                3 => 0x8001,
                _ => rng.next() as u16,
            };
            let got = unsafe { p3_compress(black_box(&a), black_box(&src), k) };
            for (i, (g, w)) in got.iter().zip(&model(&a, &src, k)).enumerate() {
                assert_eq!(g, w, "compress {i}, k {k:#06x}");
                hash(&mut h, g);
            }
        }
        let xs: Vec<i32> = (0..1000).map(|_| rng.next() as i32 >> 8).collect();
        let mut out = Vec::new();
        for t in [i32::MIN, -1 << 20, 0, 1 << 20, i32::MAX] {
            unsafe { p3_filter(black_box(&xs), t, &mut out) };
            let want: Vec<i32> = xs.iter().copied().filter(|&x| x > t).collect();
            assert_eq!(out, want, "filter above {t}");
            hash(&mut h, &(out.len() as u64).to_le_bytes());
            for x in &out {
                hash(&mut h, &x.to_le_bytes());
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
            println!("avx512 compress hash {:016x}", x86::run());
        } else {
            println!("avx512 compress skipped");
        }
    }
}
