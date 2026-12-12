//! `asm!` with instructions of aarch64 target features the assembler's
//! default lacks, in functions that enable them (#1198). Forge assembles
//! these blocks with the system assembler; each kernel runs where the CPU
//! has its feature, and prints the same as with LLVM.

use core::arch::aarch64::*;
use core::arch::asm;
use std::arch::is_aarch64_feature_detected as has;

fn bytes(start: u8, step: u8) -> uint8x16_t {
    let v: [u8; 16] = core::array::from_fn(|i| start.wrapping_add(step.wrapping_mul(i as u8)));
    unsafe { vld1q_u8(v.as_ptr()) }
}

fn words(v: uint32x4_t) -> [u32; 4] {
    let mut out = [0u32; 4];
    unsafe { vst1q_u32(out.as_mut_ptr(), v) };
    out
}

/// rten-gemm's int8 matrix multiply kernel, reduced.
#[target_feature(enable = "i8mm")]
unsafe fn ummla(acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let mut r = acc;
    unsafe {
        asm!("ummla {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    r
}

/// A closure takes the features of its function.
#[target_feature(enable = "i8mm")]
unsafe fn smmla_closure(acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let f = |mut r: uint32x4_t| {
        unsafe {
            asm!("smmla {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        }
        r
    };
    f(acc)
}

#[target_feature(enable = "dotprod")]
unsafe fn udot(acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let mut r = acc;
    unsafe {
        asm!("udot {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    r
}

#[target_feature(enable = "sha3")]
unsafe fn eor3(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
    let r;
    unsafe {
        asm!("eor3 {r:v}.16b, {a:v}.16b, {b:v}.16b, {c:v}.16b", r = out(vreg) r, a = in(vreg) a, b = in(vreg) b, c = in(vreg) c, options(pure, nomem, nostack));
    }
    r
}

#[target_feature(enable = "rdm")]
unsafe fn sqrdmlah(acc: uint32x4_t, a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    let mut r = acc;
    unsafe {
        asm!("sqrdmlah {r:v}.4s, {a:v}.4s, {b:v}.4s", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    r
}

/// Half-precision bits in, single-precision bits out.
#[target_feature(enable = "fhm")]
unsafe fn fmlal(acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let mut r = acc;
    unsafe {
        asm!("fmlal {r:v}.4s, {a:v}.4h, {b:v}.4h", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    r
}

/// bfloat16 bits in, single-precision bits out.
#[target_feature(enable = "bf16")]
unsafe fn bfdot(acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    let mut r = acc;
    unsafe {
        asm!("bfdot {r:v}.4s, {a:v}.8h, {b:v}.8h", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    r
}

#[target_feature(enable = "aes")]
unsafe fn aes_round(state: uint8x16_t, key: uint8x16_t) -> uint8x16_t {
    let mut s = state;
    unsafe {
        asm!("aese {s:v}.16b, {k:v}.16b", "aesmc {s:v}.16b, {s:v}.16b", s = inout(vreg) s, k = in(vreg) key, options(pure, nomem, nostack));
    }
    s
}

#[target_feature(enable = "lse")]
unsafe fn ldadd(p: *mut u64, v: u64) -> u64 {
    let old;
    unsafe {
        asm!("ldadd {v}, {old}, [{p}]", v = in(reg) v, old = out(reg) old, p = in(reg) p, options(nostack));
    }
    old
}

#[target_feature(enable = "rcpc")]
unsafe fn ldapr(p: *const u64) -> u64 {
    let v;
    unsafe {
        asm!("ldapr {v}, [{p}]", v = out(reg) v, p = in(reg) p, options(nostack, readonly));
    }
    v
}

#[target_feature(enable = "sm4")]
unsafe fn sm4e(state: uint32x4_t, key: uint32x4_t) -> uint32x4_t {
    let mut s = state;
    unsafe {
        asm!("sm4e {s:v}.4s, {k:v}.4s", s = inout(vreg) s, k = in(vreg) key, options(pure, nomem, nostack));
    }
    s
}

/// The vector length differs between CPUs, not between backends.
#[target_feature(enable = "sve")]
unsafe fn sve_bytes() -> u64 {
    let n;
    unsafe {
        asm!("cntb {n}", n = out(reg) n, options(pure, nomem, nostack));
    }
    n
}

fn main() {
    let (a, b) = (bytes(1, 1), bytes(3, 2));
    let acc = unsafe { vdupq_n_u32(7) };
    let u32s = |v: uint8x16_t| unsafe { vreinterpretq_u32_u8(v) };
    let u8s = |v: uint32x4_t| unsafe { vreinterpretq_u8_u32(v) };
    if has!("i8mm") {
        println!("ummla {:?}", words(unsafe { ummla(acc, a, b) }));
        println!("smmla closure {:?}", words(unsafe { smmla_closure(acc, a, b) }));
    } else {
        println!("i8mm: not on this CPU");
    }
    if has!("dotprod") {
        println!("udot {:?}", words(unsafe { udot(acc, a, b) }));
    }
    if has!("sha3") {
        println!("eor3 {:?}", words(u32s(unsafe { eor3(a, b, bytes(0x5a, 7)) })));
    }
    if has!("rdm") {
        println!("sqrdmlah {:?}", words(unsafe { sqrdmlah(u32s(bytes(9, 4)), u32s(bytes(0x40, 3)), u32s(bytes(0x70, 5))) }));
    }
    if has!("fhm") {
        let (h1, h2) = (u8s(unsafe { vdupq_n_u32(0x3c00_4000) }), u8s(unsafe { vdupq_n_u32(0x4200_3800) }));
        println!("fmlal {:?}", words(unsafe { fmlal(vdupq_n_u32(0x3f80_0000), h1, h2) }));
    }
    if has!("bf16") {
        let (b1, b2) = (u8s(unsafe { vdupq_n_u32(0x3f80_4000) }), u8s(unsafe { vdupq_n_u32(0x4040_3f00) }));
        println!("bfdot {:?}", words(unsafe { bfdot(vdupq_n_u32(0x3f80_0000), b1, b2) }));
    }
    if has!("aes") {
        println!("aes {:?}", words(u32s(unsafe { aes_round(a, b) })));
    }
    if has!("lse") {
        let mut x = 40u64;
        let old = unsafe { ldadd(&mut x, 2) };
        println!("ldadd {old} {x}");
    }
    if has!("rcpc") {
        let x = 0x1198u64;
        println!("ldapr {:#x}", unsafe { ldapr(&x) });
    }
    if has!("sm4") {
        println!("sm4e {:?}", words(unsafe { sm4e(u32s(a), u32s(b)) }));
    }
    if has!("sve") {
        println!("sve: {} bytes", unsafe { sve_bytes() });
    }
}
