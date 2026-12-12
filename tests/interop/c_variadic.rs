// C-variadic definitions and calls, checked against LLVM and against C
// (tests/run_c_variadic.sh): arguments read from the register save area
// and from the stack, behind named arguments of every class, through
// copies, and through a `VaList` handed across the language boundary.
#![feature(cfg_version)]
#![cfg_attr(target_arch = "x86_64", feature(c_variadic_int128))]
#![cfg_attr(all(target_arch = "x86_64", not(target_vendor = "apple"), version("1.100")), feature(f128))]
#![allow(improper_ctypes_definitions)]

use std::ffi::{CStr, VaList, c_char, c_int};
use std::hint::black_box;

unsafe extern "C" {
    fn c_sum_ints(n: c_int, ...) -> i64;
    fn c_pairs(n: c_int, ...) -> f64;
    fn c_forward(n: c_int, ...) -> i64;
    fn c_vsum(n: c_int, ap: VaList) -> i64;
    fn c_vformat(buf: *mut c_char, len: usize, fmt: *const c_char, ap: VaList) -> c_int;
    fn c_calls_rust() -> i64;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_sum_ints(n: c_int, mut ap: ...) -> i64 {
    (0..n).map(|_| unsafe { ap.next_arg::<i64>() }).sum()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_sum_doubles(n: c_int, mut ap: ...) -> f64 {
    (0..n).map(|_| unsafe { ap.next_arg::<f64>() }).sum()
}

/// `n` (i64, f64) pairs: both halves of the register save area at once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_pairs(n: c_int, mut ap: ...) -> f64 {
    (0..n).map(|_| unsafe { ap.next_arg::<i64>() as f64 + ap.next_arg::<f64>() }).sum()
}

/// The named arguments take every integer register and one stack slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_after_six(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, n: c_int, mut ap: ...) -> i64 {
    a + b + c + d + e + f + (0..n).map(|_| unsafe { ap.next_arg::<i64>() }).sum::<i64>()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_vsum(n: c_int, mut ap: VaList) -> i64 {
    (0..n).map(|_| unsafe { ap.next_arg::<i64>() }).sum()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rust_format(buf: *mut c_char, len: usize, fmt: *const c_char, ap: ...) -> c_int {
    unsafe { c_vformat(buf, len, fmt, ap) }
}

/// The named arguments take every vector register and two stack slots.
#[inline(never)]
unsafe extern "C" fn after_floats(
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
    g: f64,
    h: f64,
    i: f64,
    j: f64,
    mut ap: ...
) -> f64 {
    a + b + c + d + e + f + g + h + i + j + unsafe { ap.next_arg::<f64>() + ap.next_arg::<i32>() as f64 + ap.next_arg::<f64>() }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Big([u64; 5]);

/// A hidden return pointer, a by-value stack argument and a pair that
/// takes two registers come before the anonymous arguments.
#[inline(never)]
unsafe extern "C" fn after_aggregates(big: Big, pair: (u64, u64), mut ap: ...) -> Big {
    let mut out = big;
    out.0[0] += pair.0 + pair.1;
    for slot in &mut out.0[1..] {
        *slot += unsafe { ap.next_arg::<u64>() };
    }
    out
}

/// Clones advance on their own, and a list survives a call that reads it.
#[inline(never)]
unsafe extern "C" fn copies(n: c_int, mut ap: ...) -> i64 {
    let mut first = ap.clone();
    let whole = unsafe { c_vsum(n, ap.clone()) };
    let head = unsafe { first.next_arg::<i64>() };
    let by_ref = by_reference(&mut ap) + by_reference(&mut ap);
    let rest = unsafe { rust_vsum(n - 2, ap) };
    whole * 1_000_000 + head * 10_000 + by_ref * 100 + rest
}

#[inline(never)]
fn by_reference(ap: &mut VaList) -> i64 {
    unsafe { ap.next_arg::<i64>() }
}

#[inline(never)]
unsafe extern "C" fn pointers(mut ap: ...) -> u32 {
    let a = unsafe { *ap.next_arg::<*const u32>() };
    let b = unsafe { ap.next_arg::<*mut u32>() };
    unsafe { *b += a };
    let c = unsafe { ap.next_arg::<usize>() } as u32;
    unsafe { *b + c + ap.next_arg::<u32>() }
}

/// A 16-byte integer needs two registers at once: with one left it goes to
/// the stack, 16-byte aligned, and the register stays for the next integer.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe extern "C" fn wide(skip: c_int, mut ap: ...) -> (i128, i64, u128, i64) {
    for _ in 0..skip {
        let _ = unsafe { ap.next_arg::<i64>() };
    }
    unsafe { (ap.next_arg(), ap.next_arg(), ap.next_arg(), ap.next_arg()) }
}

/// `f128` is read from a `va_list` since Rust 1.100: older toolchains
/// still check every other case.
#[cfg(all(target_arch = "x86_64", not(target_vendor = "apple"), version("1.100")))]
#[inline(never)]
unsafe extern "C" fn quad(n: c_int, mut ap: ...) -> (f128, f64, f128) {
    for _ in 0..n {
        let _ = unsafe { ap.next_arg::<f128>() };
    }
    unsafe { (ap.next_arg(), ap.next_arg(), ap.next_arg()) }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" {
    fn c_ms_sum(n: c_int, ...) -> i64;
}
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    fn c_sysv_sum(n: c_int, ...) -> i64;
}

fn main() {
    unsafe {
        println!("{}", rust_sum_ints(0));
        println!("{}", rust_sum_ints(1, 1i64));
        println!("{}", rust_sum_ints(5, 1i64, 2i64, 3i64, 4i64, 5i64));
        println!("{}", rust_sum_ints(6, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64));
        println!("{}", rust_sum_ints(12, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64, 10i64, 11i64, i64::MIN));
        println!("{}", rust_sum_doubles(8, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5));
        println!("{}", rust_sum_doubles(9, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5));
        println!("{}", rust_sum_doubles(13, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 0.25, 0.5, 0.75, -1e300));
        println!("{}", rust_pairs(9, 1i64, 0.5, 2i64, 0.25, 3i64, 0.125, 4i64, 1.5, 5i64, 2.5, 6i64, 3.5, 7i64, 4.5, 8i64, 5.5, 9i64, 6.5));
        println!("{}", rust_after_six(1, 2, 3, 4, 5, 6, 0));
        println!("{}", rust_after_six(1, 2, 3, 4, 5, 6, 4, 10i64, 20i64, 30i64, 40i64));
        println!("{}", after_floats(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.5, 7i32, 0.25));
        println!("{:?}", after_aggregates(Big([1, 2, 3, 4, 5]), (10, 20), 100u64, 200u64, 300u64, 400u64));
        println!("{}", copies(4, 7i64, 8i64, 9i64, 10i64));

        // Through a function pointer the callee is not known to be variadic.
        let f: unsafe extern "C" fn(c_int, ...) -> i64 = black_box(rust_sum_ints);
        println!("{}", f(7, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 70i64));

        let (a, mut b) = (5u32, 6u32);
        println!("{}", pointers(&raw const a, &raw mut b, 7usize, 8u32));

        let mut buf = [0 as c_char; 64];
        let n = rust_format(buf.as_mut_ptr(), buf.len(), c"%d|%s|%.3f|%lld|%c".as_ptr(), -3i32, c"str".as_ptr(), 2.5f64, 1i64 << 40, 'x' as c_int);
        println!("{n} {}", CStr::from_ptr(buf.as_ptr()).to_str().unwrap());

        println!("{}", c_sum_ints(8, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64));
        println!("{}", c_pairs(9, 1i64, 0.5, 2i64, 0.5, 3i64, 0.5, 4i64, 0.5, 5i64, 0.5, 6i64, 0.5, 7i64, 0.5, 8i64, 0.5, 9i64, 0.5));
        println!("{}", c_forward(9, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 9i64));
        println!("{}", c_calls_rust());

        #[cfg(target_arch = "x86_64")]
        {
            let (x, y) = (-(1i128 << 100) - 5, (1u128 << 127) | 9);
            for skip in 0..8 {
                let r = match skip {
                    0 => wide(0, x, -1i64, y, -2i64),
                    1 => wide(1, 1i64, x, -1i64, y, -2i64),
                    2 => wide(2, 1i64, 2i64, x, -1i64, y, -2i64),
                    3 => wide(3, 1i64, 2i64, 3i64, x, -1i64, y, -2i64),
                    4 => wide(4, 1i64, 2i64, 3i64, 4i64, x, -1i64, y, -2i64),
                    5 => wide(5, 1i64, 2i64, 3i64, 4i64, 5i64, x, -1i64, y, -2i64),
                    6 => wide(6, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, x, -1i64, y, -2i64),
                    _ => wide(7, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, x, -1i64, y, -2i64),
                };
                assert_eq!(r, (x, -1, y, -2), "skip {skip}");
                println!("wide {skip} {r:?}");
            }
            println!("{}", c_ms_sum(6, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7.5f64));
            println!("{}", c_ms_sum(1, 1i64, 7.5f64));
            println!("{}", c_sysv_sum(8, 1i64, 2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64, 7.5f64));
        }
        #[cfg(all(target_arch = "x86_64", not(target_vendor = "apple"), version("1.100")))]
        {
            let (x, y) = (-1.5f128, f128::MAX);
            assert_eq!(quad(0, x, 2.5f64, y), (x, 2.5, y));
            assert_eq!(quad(7, 1.0f128, 2.0f128, 3.0f128, 4.0f128, 5.0f128, 6.0f128, 7.0f128, x, 2.5f64, y), (x, 2.5, y));
            assert_eq!(quad(9, 1.0f128, 2.0f128, 3.0f128, 4.0f128, 5.0f128, 6.0f128, 7.0f128, 8.0f128, 9.0f128, x, 2.5f64, y), (x, 2.5, y));
            println!("quad ok");
        }
    }
}
