#![feature(core_intrinsics, repr_simd, f16)]
#![allow(internal_features)]
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct H([f16; 4]);
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct F([f32; 4]);
    #[inline(never)]
    fn portable(a: [u16; 4]) -> [f32; 4] {
        unsafe {
            let x: H = transmute(a);
            let y: F = core::intrinsics::simd::simd_cast(x);
            transmute(y)
        }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn native(a: [u16; 8]) -> [f32; 8] {
        unsafe { transmute(_mm256_cvtph_ps(transmute(a))) }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn truncate<const MODE: i32>(a: [f32; 4]) -> [u16; 8] {
        unsafe { transmute(_mm_cvtps_ph::<MODE>(transmute(a))) }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn truncate8<const MODE: i32>(a: [f32; 8]) -> [u16; 8] {
        unsafe { transmute(_mm256_cvtps_ph::<MODE>(transmute(a))) }
    }
    fn reference(h: u16) -> u32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let e = (h >> 10) & 31;
        let m = h & 1023;
        if e == 0 {
            return sign | ((m as f32) * (1.0 / 16777216.0)).to_bits();
        }
        if e == 31 {
            return sign | 0x7f800000 | ((m as u32) << 13) | if m != 0 { 0x400000 } else { 0 };
        }
        sign | (((e as u32) + 112) << 23) | ((m as u32) << 13)
    }
    // `simd_cast` without F16C may keep a signaling NaN (LLVM calls
    // compiler-rt's `__extendhfsf2`, which does) or quiet it (Forge).
    fn normalized(x: f32) -> u32 { if x.is_nan() { x.to_bits() | 0x400000 } else { x.to_bits() } }
    pub fn run() {
        if std::env::args().any(|s| s == "features") {
            println!("{}", std::is_x86_feature_detected!("f16c"));
            return;
        }
        let hardware = std::env::args().any(|s| s == "native");
        let mut hash = 0u64;
        for base in (0..65536u32).step_by(8) {
            let h: [u16; 8] = std::array::from_fn(|i| (base + i as u32) as u16);
            for half in h.chunks_exact(4) {
                let got = portable(black_box(half.try_into().unwrap()));
                for i in 0..4 {
                    assert_eq!(normalized(got[i]), reference(half[i]), "{:04x}", half[i]);
                    hash = hash.rotate_left(7) ^ normalized(got[i]) as u64;
                }
            }
            if hardware {
                let got = unsafe { native(black_box(h)) };
                for i in 0..8 {
                    // `vcvtph2ps` quiets a signaling NaN: exact bits.
                    assert_eq!(got[i].to_bits(), reference(h[i]), "{:04x}", h[i]);
                }
            }
        }
        if hardware {
            let mut state = 13u32;
            for _ in 0..2000 {
                let a: [f32; 8] = std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    f32::from_bits(state)
                });
                let a = black_box(a);
                let low = a[..4].try_into().unwrap();
                let all = unsafe {
                    [
                        truncate::<0>(low),
                        truncate::<1>(low),
                        truncate::<2>(low),
                        truncate::<3>(low),
                        truncate::<4>(low),
                        truncate8::<0>(a),
                        truncate8::<1>(a),
                        truncate8::<2>(a),
                        truncate8::<3>(a),
                        truncate8::<4>(a),
                    ]
                };
                for (i, out) in all.iter().enumerate() {
                    if i < 5 {
                        assert_eq!(&out[4..], &[0; 4]);
                    }
                    for h in out {
                        hash = hash.rotate_left(7) ^ *h as u64;
                    }
                }
            }
        }
        println!("{hash:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
