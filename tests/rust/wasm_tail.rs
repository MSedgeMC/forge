// Guaranteed tail calls (`become`) on wasm32 with `-Ctarget-feature=+tail-call`,
// called from JavaScript (tests/wasm/tail_calls.mjs): the LLVM and the Forge
// build of this `cdylib` get the same arguments and must return the same
// values. Every recursion here is ten million calls deep or more, far past
// what the stack holds: a `become` lowered as a call and a return overflows
// it, and one that leaves its frame behind runs out of shadow stack.
#![feature(explicit_tail_calls)]
#![allow(incomplete_features)]
use std::hint::black_box as bb;

// Mutual recursion.
fn even(n: u32) -> bool {
    if n == 0 { true } else { become odd(n - 1) }
}
fn odd(n: u32) -> bool {
    if n == 0 { false } else { become even(n - 1) }
}
#[no_mangle]
pub extern "C" fn is_even(n: u32) -> u32 {
    even(n) as u32
}

// A threaded interpreter: every handler ends with `become` through a table
// of function pointers.
type Op = fn(u32, u64) -> u64;
static OPS: [Op; 4] = [op_add, op_mul, op_xor, op_rot];
fn next(pc: u32, acc: u64) -> Op {
    OPS[((acc >> 7) as u32 ^ pc) as usize % OPS.len()]
}
fn op_add(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return acc;
    }
    let acc = acc.wrapping_add(pc as u64);
    become next(pc, acc)(pc - 1, acc)
}
fn op_mul(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return !acc;
    }
    let acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    become next(pc, acc)(pc - 1, acc)
}
fn op_xor(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return acc ^ 0x55;
    }
    let acc = acc ^ (acc >> 13) ^ u64::from(pc) << 17;
    become next(pc, acc)(pc - 1, acc)
}
fn op_rot(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return acc.rotate_left(9);
    }
    let acc = acc.rotate_left(pc % 63);
    become next(pc, acc)(pc - 1, acc)
}
#[no_mangle]
pub extern "C" fn interp(steps: u32, seed: u64) -> u64 {
    next(steps, seed)(steps, seed)
}

// Results of two WebAssembly values (a `u128`, a pair of `u32`) and one
// returned through a pointer (a pair of `u64`).
fn sum128(n: u64, acc: u128) -> u128 {
    if n == 0 { acc } else { become sum128(n - 1, acc + (u128::from(n) << 61)) }
}
#[no_mangle]
pub extern "C" fn wide_lo(n: u64) -> u64 {
    sum128(n, 7) as u64
}
#[no_mangle]
pub extern "C" fn wide_hi(n: u64) -> u64 {
    (sum128(n, 7) >> 64) as u64
}
fn fib_pair(n: u64, a: u64, b: u64) -> (u64, u64) {
    if n == 0 { (a, b) } else { become fib_pair(n - 1, b, a.wrapping_add(b)) }
}
#[no_mangle]
pub extern "C" fn pair(n: u64) -> u64 {
    let (a, b) = fib_pair(n, 0, 1);
    a ^ b.rotate_left(32)
}
fn fib_small(n: u32, a: u32, b: u32) -> (u32, u32) {
    if n == 0 { (a, b) } else { become fib_small(n - 1, b, a.wrapping_add(b)) }
}
#[no_mangle]
pub extern "C" fn small_pair(n: u32) -> u32 {
    let (a, b) = fib_small(n, 0, 1);
    a ^ b.rotate_left(16)
}

// An exported caller and a private callee: the export returns its `u128`
// through the pointer JavaScript passes, the private function need not.
extern "C" fn wide_c(n: u64, lo: u64, hi: u64) -> u128 {
    if n == 0 {
        return u128::from(hi) << 64 | u128::from(lo);
    }
    become wide_c(n - 1, lo.wrapping_add(n) ^ hi, hi.rotate_left(1) ^ n)
}
#[no_mangle]
pub extern "C" fn exported_wide(n: u64, lo: u64, hi: u64) -> u128 {
    become wide_c(n, lo, hi)
}
static mut OUT: [u64; 2] = [0; 2];
#[no_mangle]
pub extern "C" fn out() -> *mut u64 {
    &raw mut OUT as *mut u64
}

// A 64-byte buffer in the caller's frame, freed before each `become`.
#[inline(never)]
fn fill(buf: &mut [u8; 64], seed: u32) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (seed as u8).wrapping_add(i as u8);
    }
}
fn buffered(n: u32, acc: u32) -> u32 {
    if n == 0 {
        return acc;
    }
    let mut buf = [0u8; 64];
    fill(bb(&mut buf), n);
    let sum = buf.iter().fold(0u32, |a, &b| a.wrapping_add(u32::from(b)));
    become buffered(n - 1, acc.wrapping_mul(31).wrapping_add(sum))
}
#[no_mangle]
pub extern "C" fn buffer(n: u32) -> u32 {
    buffered(n, 1)
}

// A 48-byte argument passed by value (by reference in the ABI): changed,
// then swapped with another one, on every call.
#[derive(Clone, Copy)]
struct Big {
    a: [u64; 6],
}
fn big(n: u32, mut b: Big) -> u64 {
    if n == 0 {
        return b.a.iter().fold(0u64, |x, &y| x.rotate_left(7) ^ y);
    }
    let k = (n % 6) as usize;
    b.a[k] = b.a[k].wrapping_mul(3).wrapping_add(u64::from(n));
    become big(n - 1, b)
}
#[no_mangle]
pub extern "C" fn by_value(n: u32, seed: u64) -> u64 {
    big(n, Big { a: [seed, 1, 2, 3, 4, !seed] })
}
fn swap(n: u32, mut x: Big, y: Big) -> u64 {
    if n == 0 {
        return x.a.iter().chain(&y.a).fold(0u64, |a, &b| a.wrapping_mul(1_000_003).wrapping_add(b));
    }
    x.a[(n % 6) as usize] ^= u64::from(n);
    become swap(n - 1, y, x)
}
#[no_mangle]
pub extern "C" fn swapped(n: u32, seed: u64) -> u64 {
    swap(n, Big { a: [seed; 6] }, Big { a: [1, 2, 3, 4, 5, seed] })
}

// A method of a trait object: the callee comes out of the vtable.
trait Step {
    fn step(&self, n: u32, acc: u64) -> u64;
}
struct Add(u64);
struct Shift(u32);
impl Step for Add {
    fn step(&self, n: u32, acc: u64) -> u64 {
        acc.wrapping_add(self.0).wrapping_mul(u64::from(n) | 1)
    }
}
impl Step for Shift {
    fn step(&self, n: u32, acc: u64) -> u64 {
        acc.rotate_left(self.0) ^ u64::from(n)
    }
}
#[inline(never)]
fn dispatch(to: &dyn Step, n: u32, acc: u64) -> u64 {
    become to.step(n, acc)
}
#[no_mangle]
pub extern "C" fn dynamic(n: u32, seed: u64) -> u64 {
    let (add, shift) = (Add(0x1234_5678), Shift(11));
    (0..n).fold(seed, |acc, i| dispatch(bb(if i % 3 == 0 { &add as &dyn Step } else { &shift }), i, acc))
}

// Arms that end the same way but for their callee, which tail merging must
// leave apart: the marker of a `become` belongs to its own call.
//
// One arm leaves with `become`, the other calls a function pointer of the
// same signature and returns what it returns.
type Mix = fn(u32, u32) -> u32;
static MIX: [Mix; 2] = [mix_xor, mix_rot];
fn mix_xor(n: u32, acc: u32) -> u32 {
    acc ^ n ^ 0x5bd1_e995
}
fn mix_rot(n: u32, acc: u32) -> u32 {
    acc.rotate_left(n.wrapping_add(7))
}
fn mix_step(n: u32, acc: u32) -> u32 {
    become mixed_arms(n - 1, acc.wrapping_mul(31).wrapping_add(n))
}
#[inline(never)]
fn mixed_arms(n: u32, acc: u32) -> u32 {
    let last = bb(MIX[(acc & 1) as usize]);
    if n != 0 { become mix_step(n, acc) } else { last(n, acc) }
}
#[no_mangle]
pub extern "C" fn mixed(n: u32, seed: u32) -> u32 {
    mixed_arms(n, seed)
}

// Every arm leaves with `become`, for private functions that return two
// values on the operand stack: each `return_call` names its callee, which
// has no table slot with that convention.
fn pick_even(n: u32, a: u32, b: u32) -> (u32, u32) {
    if n == 0 { (a, b) } else { become pick(n - 1, b, a.wrapping_add(b)) }
}
fn pick_odd(n: u32, a: u32, b: u32) -> (u32, u32) {
    become pick(n - 1, a ^ b, b.rotate_left(3))
}
fn pick(n: u32, a: u32, b: u32) -> (u32, u32) {
    if n & 1 == 0 { become pick_even(n, a, b) } else { become pick_odd(n, a, b) }
}
#[no_mangle]
pub extern "C" fn picked(n: u32) -> u32 {
    let (a, b) = pick(n, 1, 2);
    a ^ b.rotate_left(16)
}

// Two functions alike but for the function they `become`, which function
// merging must leave apart for the same reason.
#[inline(never)]
fn alike_add(x: u32, y: u32) -> (u32, u32) {
    (x.wrapping_add(y), y)
}
#[inline(never)]
fn alike_xor(x: u32, y: u32) -> (u32, u32) {
    (x ^ y, x)
}
#[inline(never)]
fn alike_a(x: u32, y: u32) -> (u32, u32) {
    let mut x = x.wrapping_mul(31).rotate_left(5) ^ 0x1234;
    let mut y = y.wrapping_add(x).rotate_right(3);
    for i in 0..(x & 7) {
        x = x.wrapping_mul(0x9E37_79B9).wrapping_add(i ^ y);
        y = y.rotate_left(i) ^ x;
    }
    become alike_add(x, y)
}
#[inline(never)]
fn alike_b(x: u32, y: u32) -> (u32, u32) {
    let mut x = x.wrapping_mul(31).rotate_left(5) ^ 0x1234;
    let mut y = y.wrapping_add(x).rotate_right(3);
    for i in 0..(x & 7) {
        x = x.wrapping_mul(0x9E37_79B9).wrapping_add(i ^ y);
        y = y.rotate_left(i) ^ x;
    }
    become alike_xor(x, y)
}
#[no_mangle]
pub extern "C" fn alike(x: u32, y: u32) -> u32 {
    let (a, b) = alike_a(x, y);
    let (c, d) = alike_b(y, x);
    a ^ b.rotate_left(8) ^ c.rotate_left(16) ^ d.rotate_left(24)
}

// A `match` whose three arms `become` three functions: the harness counts
// three `return_call` and no `return_call_indirect` in this export.
extern "C" fn arm_add(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return acc;
    }
    become three_arms(pc - 1, acc.wrapping_add(u64::from(pc)))
}
extern "C" fn arm_mul(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return !acc;
    }
    become three_arms(pc - 1, acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
}
extern "C" fn arm_rot(pc: u32, acc: u64) -> u64 {
    if pc == 0 {
        return acc.rotate_left(9);
    }
    become three_arms(pc - 1, acc.rotate_left(pc % 63) ^ u64::from(pc))
}
#[no_mangle]
pub extern "C" fn three_arms(pc: u32, acc: u64) -> u64 {
    match (acc as u32 ^ pc) % 3 {
        0 => become arm_add(pc, acc),
        1 => become arm_mul(pc, acc),
        _ => become arm_rot(pc, acc),
    }
}

// A function with a `become` called where it is not in tail position.
#[no_mangle]
pub extern "C" fn not_in_tail_position(n: u32) -> u32 {
    u32::from(even(n)) + 2 * u32::from(odd(n)) + buffered(n & 0xFFFF, 3)
}

// `cfg(target_feature = "tail-call")` is what the command line says.
#[no_mangle]
pub extern "C" fn has_tail_call() -> u32 {
    cfg!(target_feature = "tail-call") as u32
}
