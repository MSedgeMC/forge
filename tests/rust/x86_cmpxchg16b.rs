// `core::arch::x86_64::cmpxchg16b` behind run-time detection: Forge exposes
// CMPXCHG16B, so the call must compile, link without libatomic, and run, at
// every optimization level. (LLVM itself leaves it to libatomic at -O0.)

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "cmpxchg16b")]
unsafe fn cas(dst: &mut u128, old: u128, new: u128) -> u128 {
    use std::sync::atomic::Ordering::SeqCst;
    unsafe { std::arch::x86_64::cmpxchg16b(dst, old, new, SeqCst, SeqCst) }
}

#[cfg(target_arch = "x86_64")]
fn main() {
    assert!(is_x86_feature_detected!("cmpxchg16b"), "every x86-64 CPU Forge targets has CMPXCHG16B");
    let first = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let mut v: u128 = first;
    let hit = unsafe { cas(&mut v, first, u128::MAX - 1) };
    assert_eq!((hit, v), (first, u128::MAX - 1), "success stores the new value");
    let miss = unsafe { cas(&mut v, 7, 9) };
    assert_eq!((miss, v), (u128::MAX - 1, u128::MAX - 1), "failure returns the current value");
    println!("cmpxchg16b ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {}
