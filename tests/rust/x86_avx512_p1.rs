// End-to-end test for the AVX-512 `zmm` data path: 64-byte vectors in
// `zmm` registers for moves, memory, constants, lane-wise integer and float
// arithmetic, compares, reductions, more live vectors than registers, and
// `__m512` across a C ABI boundary (SysV `zmm0..zmm7` plus the stack).
//
// Every function enables AVX-512 itself, so the program never asks the
// CPU. `run_x86_avx512_p1.sh` runs it only on a host
// with AVX-512 and compares LLVM, Forge and Forge with `FORGE_NO_V512=1`.
// The `avx512p1_*` symbols are what the script disassembles.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    pub struct Hasher(pub u64);
    impl Hasher {
        fn u64(&mut self, v: u64) {
            self.0 = self.0.rotate_left(7) ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        fn bytes(&mut self, bs: &[u8]) {
            for &b in bs {
                self.0 = self.0.rotate_left(5) ^ u64::from(b);
            }
        }
        fn zmm(&mut self, v: __m512i) {
            let b: [u8; 64] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn ps(&mut self, v: __m512) {
            let b: [u8; 64] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn pd(&mut self, v: __m512d) {
            let b: [u8; 64] = unsafe { transmute(v) };
            self.bytes(&b);
        }
    }

    pub fn ints(seed: u32) -> [i32; 16] {
        let mut x = seed;
        core::array::from_fn(|i| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            // Some lanes at the edges of the ranges.
            match i {
                3 => i32::MIN,
                7 => i32::MAX,
                11 => -1,
                12 => 0,
                _ => x as i32,
            }
        })
    }

    pub fn floats(seed: u32) -> [f32; 16] {
        ints(seed).map(|v| (v as f32) * 1.0e-6 + 0.5)
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_int32(a: &[i32; 16], b: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        let vb = _mm512_loadu_si512(b.as_ptr().cast());
        h.zmm(_mm512_add_epi32(va, vb));
        h.zmm(_mm512_sub_epi32(va, vb));
        h.zmm(_mm512_mullo_epi32(va, vb));
        h.zmm(_mm512_and_si512(va, vb));
        h.zmm(_mm512_or_si512(va, vb));
        h.zmm(_mm512_xor_si512(va, vb));
        h.zmm(_mm512_andnot_si512(va, vb));
        h.zmm(_mm512_min_epi32(va, vb));
        h.zmm(_mm512_max_epu32(va, vb));
        h.zmm(_mm512_abs_epi32(va));
        h.zmm(_mm512_slli_epi32::<3>(va));
        h.zmm(_mm512_srai_epi32::<5>(va));
        h.zmm(_mm512_srli_epi32::<31>(vb));
        h.u64(u64::from(_mm512_cmplt_epi32_mask(va, vb)));
        h.u64(u64::from(_mm512_cmpeq_epi32_mask(va, va)));
        h.u64(_mm512_reduce_add_epi32(va) as u64);
        h.u64(_mm512_reduce_max_epi32(vb) as u64);
        h.u64(_mm512_reduce_and_epi32(va) as u64);
        h.u64(_mm512_reduce_or_epi32(vb) as u64);
        let mut out = [0i32; 16];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_add_epi32(va, _mm512_set1_epi32(black_box(7))));
        h.bytes(&transmute::<[i32; 16], [u8; 64]>(out));
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_int64(a: &[i32; 16], b: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        let vb = _mm512_loadu_si512(b.as_ptr().cast());
        h.zmm(_mm512_add_epi64(va, vb));
        h.zmm(_mm512_sub_epi64(va, vb));
        // AVX512F alone: the product from `vpmuludq`s.
        h.zmm(_mm512_mullox_epi64(va, vb));
        h.zmm(_mm512_min_epi64(va, vb));
        h.zmm(_mm512_max_epu64(va, vb));
        h.zmm(_mm512_srli_epi64::<17>(va));
        h.zmm(_mm512_srai_epi64::<40>(vb));
        h.u64(_mm512_reduce_add_epi64(va) as u64);
        h.u64(u64::from(_mm512_cmpgt_epi64_mask(va, vb)));
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    pub unsafe fn avx512p1_bw_dq(a: &[i32; 16], b: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        let vb = _mm512_loadu_si512(b.as_ptr().cast());
        h.zmm(_mm512_add_epi8(va, vb));
        h.zmm(_mm512_sub_epi16(va, vb));
        h.zmm(_mm512_mullo_epi16(va, vb));
        h.zmm(_mm512_min_epu8(va, vb));
        h.zmm(_mm512_max_epi16(va, vb));
        h.zmm(_mm512_mullo_epi64(va, vb));
        h.u64(_mm512_cmpeq_epi8_mask(va, vb));
        h.u64(u64::from(_mm512_cmplt_epi16_mask(va, vb)));
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_float(a: &[f32; 16], b: &[f32; 16], ints: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_ps(a.as_ptr());
        let vb = _mm512_loadu_ps(b.as_ptr());
        h.ps(_mm512_add_ps(va, vb));
        h.ps(_mm512_sub_ps(va, vb));
        h.ps(_mm512_mul_ps(va, vb));
        h.ps(_mm512_div_ps(va, vb));
        h.ps(_mm512_sqrt_ps(_mm512_mul_ps(va, va)));
        let vi = _mm512_loadu_si512(ints.as_ptr().cast());
        h.ps(_mm512_cvtepi32_ps(vi));
        h.ps(_mm512_cvtepu32_ps(vi));
        let da = _mm512_castps_pd(va);
        let db = _mm512_set1_pd(black_box(1.25));
        h.pd(_mm512_add_pd(da, db));
        h.pd(_mm512_mul_pd(db, db));
        h.pd(_mm512_div_pd(db, _mm512_set1_pd(3.0)));
        h.pd(_mm512_sqrt_pd(_mm512_mul_pd(db, db)));
    }

    /// Constants: zero, all ones, a repeated 16-byte pattern, and 64
    /// distinct bytes.
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_consts(a: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        h.zmm(_mm512_add_epi32(va, _mm512_setzero_si512()));
        h.zmm(_mm512_xor_si512(va, _mm512_set1_epi32(-1)));
        h.zmm(_mm512_add_epi32(va, _mm512_set4_epi32(1, 2, 3, 4)));
        h.zmm(_mm512_add_epi32(va, _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)));
    }

    /// Twenty vectors live at once: more than the fifteen allocatable `zmm`.
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_pressure(a: &[i32; 16], h: &mut Hasher) {
        let base = _mm512_loadu_si512(a.as_ptr().cast());
        let mut acc: [__m512i; 20] = core::array::from_fn(|i| _mm512_add_epi32(base, _mm512_set1_epi32(i as i32)));
        for round in 0..black_box(5) {
            for i in 0..20 {
                let j = (i + 7) % 20;
                acc[i] = _mm512_xor_si512(_mm512_mullo_epi32(acc[i], acc[j]), _mm512_set1_epi32(round));
            }
        }
        for v in acc {
            h.zmm(v);
        }
    }

    /// `__m512` across a C call: ten arguments, eight in `zmm0..zmm7` and
    /// two on the stack, the result in `zmm0`.
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe extern "C" fn avx512p1_abi_callee(
        a0: __m512i,
        a1: __m512i,
        a2: __m512i,
        a3: __m512i,
        a4: __m512i,
        a5: __m512i,
        a6: __m512i,
        a7: __m512i,
        a8: __m512i,
        a9: __m512i,
    ) -> __m512i {
        let x = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
        let y = _mm512_xor_si512(_mm512_add_epi32(a4, a5), _mm512_sub_epi32(a6, a7));
        _mm512_add_epi32(_mm512_mullo_epi32(x, y), _mm512_sub_epi32(a8, _mm512_slli_epi32::<1>(a9)))
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512p1_abi_caller(a: &[i32; 16], b: &[i32; 16], h: &mut Hasher) {
        let va = _mm512_loadu_si512(a.as_ptr().cast());
        let vb = _mm512_loadu_si512(b.as_ptr().cast());
        let f: unsafe extern "C" fn(__m512i, __m512i, __m512i, __m512i, __m512i, __m512i, __m512i, __m512i, __m512i, __m512i) -> __m512i =
            black_box(avx512p1_abi_callee);
        let v: [__m512i; 10] = core::array::from_fn(|i| _mm512_add_epi32(if i % 2 == 0 { va } else { vb }, _mm512_set1_epi32(i as i32)));
        h.zmm(f(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]));
    }

    pub fn run() -> u64 {
        let mut h = Hasher(0x517c_c1b7_2722_0a95);
        for seed in 1..6u32 {
            let (a, b) = (ints(seed), ints(seed * 31 + 7));
            let (fa, fb) = (floats(seed), floats(seed * 17 + 3));
            unsafe {
                avx512p1_int32(&a, &b, &mut h);
                avx512p1_int64(&a, &b, &mut h);
                avx512p1_bw_dq(&a, &b, &mut h);
                avx512p1_float(&fa, &fb, &a, &mut h);
                avx512p1_consts(&a, &mut h);
                avx512p1_pressure(&a, &mut h);
                avx512p1_abi_caller(&a, &b, &mut h);
            }
        }
        h.0
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    println!("avx512 p1 hash {:016x}", x86::run());
}
