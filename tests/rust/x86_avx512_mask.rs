// AVX-512 opmasks against scalar models: integer and float compares into
// `k` masks, mask blends, merge and zero masking, mask <-> vector moves, and
// masked loads and stores. The masked memory operations also run against
// `PROT_NONE` guard pages on either side of a mapping: a masked-off lane on
// a guard page must not fault, and a masked-off byte must not be written.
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
        fn bytes(&mut self) -> B64 {
            let mut b: B64 = std::array::from_fn(|_| self.next() as u8);
            // Equal lanes and edge values, so every predicate sees both outcomes.
            for i in (0..64).step_by(9) {
                b[i] = [0, 0x7f, 0x80, 0xff][i % 4];
            }
            b
        }
    }

    pub fn hash(h: &mut u64, v: u64) {
        *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
    }
    fn hash_bytes(h: &mut u64, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            hash(h, u64::from_le_bytes(w));
        }
    }

    fn ld(b: &B64) -> __m512i {
        unsafe { transmute(*b) }
    }
    fn st(v: __m512i) -> B64 {
        unsafe { transmute(v) }
    }

    #[derive(Debug, PartialEq)]
    pub struct Masks {
        k: [u64; 16],
        v: [B64; 9],
    }

    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    pub fn p3_mask(a: &B64, b: &B64, k: u64) -> Masks {
        let (va, vb) = (ld(a), ld(b));
        let (fa, fb) = (_mm512_castsi512_ps(va), _mm512_castsi512_ps(vb));
        let (da, db) = (_mm512_castsi512_pd(va), _mm512_castsi512_pd(vb));
        let k16 = k as u16;
        let k8 = k as u8;
        let k32 = k as u32;
        Masks {
            k: [
                _mm512_cmpeq_epi8_mask(va, vb),
                _mm512_cmp_epu8_mask::<_MM_CMPINT_LT>(va, vb),
                u64::from(_mm512_cmp_epi16_mask::<_MM_CMPINT_LE>(va, vb)),
                u64::from(_mm512_cmpneq_epi32_mask(va, vb)),
                u64::from(_mm512_cmp_epu64_mask::<_MM_CMPINT_NLE>(va, vb)),
                u64::from(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(fa, fb)),
                u64::from(_mm512_cmp_ps_mask::<_CMP_UNORD_Q>(fa, fb)),
                u64::from(_mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(fa, fb)),
                u64::from(_mm512_cmp_pd_mask::<_CMP_GE_OS>(da, db)),
                u64::from(_mm256_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_castps512_ps256(fa), _mm512_castps512_ps256(fb))),
                u64::from(_mm_cmp_pd_mask::<_CMP_NGT_US>(_mm512_castpd512_pd128(da), _mm512_castpd512_pd128(db))),
                _mm512_movepi8_mask(va),
                u64::from(_mm512_test_epi32_mask(va, vb)),
                u64::from(_mm512_mask_cmpgt_epi32_mask(k16, va, vb)),
                u64::from(_mm512_cmplt_epi64_mask(va, vb)),
                u64::from(_mm256_cmpeq_epi16_mask(_mm512_castsi512_si256(va), _mm512_castsi512_si256(vb))),
            ],
            v: [
                st(_mm512_mask_blend_epi8(k, va, vb)),
                st(_mm512_mask_blend_epi16(k32, va, vb)),
                st(_mm512_mask_blend_epi32(k16, va, vb)),
                st(_mm512_castpd_si512(_mm512_mask_blend_pd(k8, da, db))),
                st(_mm512_mask_add_epi32(vb, k16, va, vb)),
                st(_mm512_maskz_sub_epi16(k32, va, vb)),
                st(_mm512_mask_mov_epi8(va, k, vb)),
                st(_mm512_movm_epi8(k)),
                st(_mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_mask_blend_epi32(k8, _mm512_castsi512_si256(va), _mm512_castsi512_si256(vb))),
                    _mm256_maskz_add_epi64(k8 >> 4, _mm512_castsi512_si256(va), _mm512_castsi512_si256(vb)),
                )),
            ],
        }
    }

    fn bits<const N: usize>(f: impl Fn(usize) -> bool) -> u64 {
        (0..N).fold(0, |m, i| m | (f(i) as u64) << i)
    }

    fn model(a: &B64, b: &B64, k: u64) -> Masks {
        let w = |x: &B64| -> [i16; 32] { unsafe { transmute(*x) } };
        let d = |x: &B64| -> [i32; 16] { unsafe { transmute(*x) } };
        let q = |x: &B64| -> [i64; 8] { unsafe { transmute(*x) } };
        let f = |x: &B64| -> [f32; 16] { unsafe { transmute(*x) } };
        let fd = |x: &B64| -> [f64; 8] { unsafe { transmute(*x) } };
        let (wa, wb, da, db, qa, qb) = (w(a), w(b), d(a), d(b), q(a), q(b));
        let (fa, fb, pa, pb) = (f(a), f(b), fd(a), fd(b));
        let pick = |bytes: usize, i: usize| k >> (i / bytes) & 1 == 1;
        let blend = |bytes: usize| -> B64 { std::array::from_fn(|i| if pick(bytes, i) { b[i] } else { a[i] }) };
        let mut add32 = *b;
        let mut sub16 = [0u8; 64];
        for i in 0..16 {
            if k >> i & 1 == 1 {
                add32[4 * i..4 * i + 4].copy_from_slice(&da[i].wrapping_add(db[i]).to_le_bytes());
            }
        }
        for i in 0..32 {
            if k >> i & 1 == 1 {
                sub16[2 * i..2 * i + 2].copy_from_slice(&wa[i].wrapping_sub(wb[i]).to_le_bytes());
            }
        }
        let mut vl = [0u8; 64];
        for i in 0..8 {
            vl[4 * i..4 * i + 4].copy_from_slice(&(if k >> i & 1 == 1 { db[i] } else { da[i] }).to_le_bytes());
        }
        for i in 0..4 {
            if k >> (i + 4) & 1 == 1 {
                vl[32 + 8 * i..40 + 8 * i].copy_from_slice(&qa[i].wrapping_add(qb[i]).to_le_bytes());
            }
        }
        Masks {
            k: [
                bits::<64>(|i| a[i] == b[i]),
                bits::<64>(|i| a[i] < b[i]),
                bits::<32>(|i| wa[i] <= wb[i]),
                bits::<16>(|i| da[i] != db[i]),
                bits::<8>(|i| qa[i] as u64 > qb[i] as u64),
                bits::<16>(|i| fa[i] < fb[i]),
                bits::<16>(|i| fa[i].is_nan() || fb[i].is_nan()),
                bits::<16>(|i| fa[i] != fb[i]),
                bits::<8>(|i| pa[i] >= pb[i]),
                bits::<8>(|i| fa[i] == fb[i]),
                bits::<2>(|i| !(pa[i] > pb[i])),
                bits::<64>(|i| a[i] & 0x80 != 0),
                bits::<16>(|i| da[i] & db[i] != 0),
                bits::<16>(|i| k >> i & 1 == 1 && da[i] > db[i]),
                bits::<8>(|i| qa[i] < qb[i]),
                bits::<16>(|i| wa[i] == wb[i]),
            ],
            v: [
                blend(1),
                blend(2),
                blend(4),
                blend(8),
                add32,
                sub16,
                blend(1),
                std::array::from_fn(|i| if pick(1, i) { 0xff } else { 0 }),
                vl,
            ],
        }
    }

    /// Masked loads and stores of every element width and vector width.
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn p3_masked_memory(src: *const u8, dst: *mut u8, k: u64, fill: &B64) -> [B64; 7] {
        let f = ld(fill);
        let r = [
            st(_mm512_mask_loadu_epi8(f, k, src.cast())),
            st(_mm512_maskz_loadu_epi16(k as u32, src.cast())),
            st(_mm512_mask_loadu_epi32(f, k as u16, src.cast())),
            st(_mm512_maskz_loadu_epi64(k as u8, src.cast())),
            st(_mm512_castps_si512(_mm512_mask_loadu_ps(_mm512_castsi512_ps(f), k as u16, src.cast()))),
            st(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_mask_loadu_epi32(_mm512_castsi512_si256(f), k as u8, src.cast())),
                _mm256_zextsi128_si256(_mm_maskz_loadu_epi8(k as u16, src.cast())),
            )),
            st(_mm512_maskz_loadu_epi8(k.rotate_right(32), src.cast())),
        ];
        _mm512_mask_storeu_epi8(dst.cast(), k, f);
        _mm512_mask_storeu_epi16(dst.add(64).cast(), k as u32, f);
        _mm512_mask_storeu_epi32(dst.add(128).cast(), k as u16, f);
        _mm512_mask_storeu_epi64(dst.add(192).cast(), k as u8, f);
        _mm256_mask_storeu_epi16(dst.add(256).cast(), k as u16, _mm512_castsi512_si256(f));
        _mm_mask_storeu_epi32(dst.add(288).cast(), k as u8, _mm512_castsi512_si128(f));
        r
    }

    /// The model of `p3_masked_memory` reading `src` and writing `dst`
    /// only where the mask says.
    fn memory_model(src: &[u8], dst: &mut [u8], k: u64, fill: &B64) -> [B64; 7] {
        let lanes = |bytes: usize, mask: u64, n: usize, merge: Option<&B64>| -> B64 {
            std::array::from_fn(|i| {
                if i >= n * bytes {
                    0
                } else if mask >> (i / bytes) & 1 == 1 {
                    src[i]
                } else {
                    merge.map_or(0, |m| m[i])
                }
            })
        };
        let mut vl = lanes(4, k & 0xff, 8, Some(fill));
        vl[32..48].copy_from_slice(&lanes(1, k & 0xffff, 16, None)[..16]);
        for x in &mut vl[48..] {
            *x = 0;
        }
        let r = [
            lanes(1, k, 64, Some(fill)),
            lanes(2, k & 0xffff_ffff, 32, None),
            lanes(4, k & 0xffff, 16, Some(fill)),
            lanes(8, k & 0xff, 8, None),
            lanes(4, k & 0xffff, 16, Some(fill)),
            vl,
            lanes(1, k.rotate_right(32), 64, None),
        ];
        for (base, bytes, n) in [(0, 1, 64), (64, 2, 32), (128, 4, 16), (192, 8, 8), (256, 2, 16), (288, 4, 4)] {
            for i in 0..n * bytes {
                if k >> (i / bytes) & 1 == 1 {
                    dst[base + i] = fill[i];
                }
            }
        }
        r
    }

    pub fn detected() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
    }

    fn masks(rng: &mut Rng) -> [u64; 8] {
        [0, !0, 1, 1 << 63, 0x5555_5555_5555_5555, 0x0000_ffff_0000_ff0f, rng.next(), rng.next() & rng.next()]
    }

    #[cfg(unix)]
    mod guard {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        const PAGE: usize = 4096;
        #[cfg(target_os = "macos")]
        const MAP_ANON: i32 = 0x1000;
        #[cfg(not(target_os = "macos"))]
        const MAP_ANON: i32 = 0x20;

        /// Three pages, the outer two `PROT_NONE`: the middle page's bounds
        /// are the edges a masked access must not cross.
        pub struct Guarded(*mut u8);
        impl Guarded {
            pub fn new() -> Self {
                unsafe {
                    let p = mmap(std::ptr::null_mut(), 3 * PAGE, 3, 2 | MAP_ANON, -1, 0);
                    assert!(p as isize != -1, "mmap");
                    assert_eq!(mprotect(p, PAGE, 0), 0, "mprotect");
                    assert_eq!(mprotect(p.cast::<u8>().add(2 * PAGE).cast(), PAGE, 0), 0, "mprotect");
                    Guarded(p.cast())
                }
            }
            pub fn start(&self) -> *mut u8 {
                unsafe { self.0.add(PAGE) }
            }
            pub fn end(&self) -> *mut u8 {
                unsafe { self.0.add(2 * PAGE) }
            }
            pub fn page(&self) -> &mut [u8] {
                unsafe { std::slice::from_raw_parts_mut(self.start(), PAGE) }
            }
        }
        impl Drop for Guarded {
            fn drop(&mut self) {
                unsafe { munmap(self.0.cast(), 3 * PAGE) };
            }
        }
    }

    /// Masked accesses whose masked-off lanes lie on a `PROT_NONE` page.
    #[cfg(unix)]
    fn guard_pages(h: &mut u64, fill: &B64) -> usize {
        let g = guard::Guarded::new();
        for (i, b) in g.page().iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let page: Vec<u8> = g.page().to_vec();
        let mut checked = 0;
        // Byte tails ending at the upper guard page, byte heads starting
        // after the lower one, and empty masks entirely on a guard page.
        for n in [0usize, 1, 15, 16, 37, 63] {
            let load = |k: u64, at: *const u8| unsafe { p3_guard_load(at, k, fill) };
            let tail = if n == 0 { 0 } else { u64::MAX >> (64 - n) };
            let at = unsafe { g.end().sub(n) };
            let got = load(tail, at);
            let want: B64 = std::array::from_fn(|i| if i < n { page[4096 - n + i] } else { fill[i] });
            assert_eq!(got, want, "tail load of {n} bytes");
            hash_bytes(h, &got);
            let head = u64::MAX << n;
            let at = unsafe { g.start().sub(n) };
            let got = load(head, at);
            let want: B64 = std::array::from_fn(|i| if i >= n { page[i - n] } else { fill[i] });
            assert_eq!(got, want, "head load past {n} guard bytes");
            hash_bytes(h, &got);
            checked += 2;
        }
        assert_eq!(unsafe { p3_guard_load(g.end(), 0, fill) }, *fill, "empty mask on the guard page");
        assert_eq!(unsafe { p3_guard_load(g.start().sub(64), 0, fill) }, *fill, "empty mask below the page");
        // Stores: only the selected bytes change, none past the edges.
        for n in [1usize, 16, 37, 63] {
            let tail = u64::MAX >> (64 - n);
            let page = g.page();
            page.fill(0x5a);
            unsafe { p3_guard_store(g.end().sub(n), tail, fill) };
            let page = g.page();
            assert!(page[..4096 - n].iter().all(|&b| b == 0x5a), "tail store of {n} bytes wrote too early");
            assert_eq!(&page[4096 - n..], &fill[..n], "tail store of {n} bytes");
            page.fill(0x5a);
            unsafe { p3_guard_store(g.start().sub(n), u64::MAX << n, fill) };
            let page = g.page();
            assert_eq!(&page[..64 - n], &fill[n..], "head store past {n} guard bytes");
            assert!(page[64 - n..].iter().all(|&b| b == 0x5a), "head store past {n} guard bytes wrote too late");
            hash_bytes(h, &page[..64]);
            checked += 2;
        }
        // Wider elements straddling the upper edge: 16-, 32- and 64-bit lanes.
        let wide = unsafe { p3_guard_wide(g.end().sub(24), fill) };
        for (i, w) in wide.iter().enumerate() {
            assert_eq!(&w[..24], &g.page()[4096 - 24..], "wide load {i}");
            hash_bytes(h, &w[..24]);
        }
        assert_eq!(&wide[1][24..], &fill[24..], "merged dwords");
        checked + 1
    }

    #[cfg(unix)]
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn p3_guard_load(at: *const u8, k: u64, fill: &B64) -> B64 {
        st(_mm512_mask_loadu_epi8(ld(fill), k, at.cast()))
    }

    #[cfg(unix)]
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn p3_guard_store(at: *mut u8, k: u64, fill: &B64) {
        _mm512_mask_storeu_epi8(at.cast(), k, ld(fill));
    }

    /// The 24 bytes below the edge as 12 words, 6 dwords, 3 qwords and,
    /// 256-bit, 6 dwords.
    #[cfg(unix)]
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn p3_guard_wide(at: *const u8, fill: &B64) -> [B64; 4] {
        [
            st(_mm512_maskz_loadu_epi16(0xfff, at.cast())),
            st(_mm512_mask_loadu_epi32(ld(fill), 0x3f, at.cast())),
            st(_mm512_maskz_loadu_epi64(0x7, at.cast())),
            st(_mm512_castsi256_si512(_mm256_maskz_loadu_epi32(0x3f, at.cast()))),
        ]
    }

    pub fn run() -> u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut h = 0xcbf2_9ce4_8422_2325;
        for round in 0..48 {
            let (a, b) = (rng.bytes(), if round % 3 == 0 { rng.bytes() } else { rng.bytes().map(|x| x & 0xf3) });
            for k in masks(&mut rng) {
                let got = unsafe { p3_mask(black_box(&a), black_box(&b), k) };
                assert_eq!(got, model(&a, &b, k), "round {round}, k {k:#x}");
                got.k.iter().for_each(|&m| hash(&mut h, m));
                got.v.iter().for_each(|v| hash_bytes(&mut h, v));

                let src: Vec<u8> = (0..64).map(|_| rng.next() as u8).collect();
                let fill = rng.bytes();
                let mut dst = vec![0xa5u8; 320];
                let mut want_dst = dst.clone();
                let got = unsafe { p3_masked_memory(src.as_ptr(), dst.as_mut_ptr(), k, &fill) };
                assert_eq!(got, memory_model(&src, &mut want_dst, k, &fill), "masked loads, k {k:#x}");
                assert_eq!(dst, want_dst, "masked stores, k {k:#x}");
                got.iter().for_each(|v| hash_bytes(&mut h, v));
                hash_bytes(&mut h, &dst);
            }
        }
        #[cfg(unix)]
        {
            let fill = rng.bytes();
            let n = guard_pages(&mut h, &fill);
            hash(&mut h, n as u64);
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
            println!("avx512 mask hash {:016x}", x86::run());
        } else {
            println!("avx512 mask skipped");
        }
    }
}
