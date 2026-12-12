// Guaranteed tail calls (`become`) on wasm32 in functions that enable
// `tail-call` themselves, in a crate built without
// `-Ctarget-feature=+tail-call`: the module has no tail call but theirs, so
// a call the optimizer puts between two of them keeps its frame. Called from
// JavaScript (tests/wasm/tail_calls.mjs), ten million calls deep, in the
// LLVM and the Forge build.
#![feature(explicit_tail_calls)]
#![allow(incomplete_features)]

// Two functions alike but for one constant, each the callee of a `become`
// (which takes its address) and each leaving with one. Function merging
// (-Os, -Oz) must leave them their bodies: an entry point that calls a
// shared body and returns what it returns adds a frame to every round.
#[inline(never)]
#[target_feature(enable = "tail-call")]
fn twin_a(n: u32, acc: u32) -> u32 {
    let mut x = acc.wrapping_mul(31).rotate_left(5) ^ n;
    let mut y = n.wrapping_add(x).rotate_right(3);
    for i in 0..(x & 3) {
        x = x.wrapping_mul(0x9E37_79B9).wrapping_add(i ^ y);
        y = y.rotate_left(i) ^ x;
    }
    become twins(n - 1, (x ^ y).wrapping_add(0x1234_5678))
}
#[inline(never)]
#[target_feature(enable = "tail-call")]
fn twin_b(n: u32, acc: u32) -> u32 {
    let mut x = acc.wrapping_mul(31).rotate_left(5) ^ n;
    let mut y = n.wrapping_add(x).rotate_right(3);
    for i in 0..(x & 3) {
        x = x.wrapping_mul(0x9E37_79B9).wrapping_add(i ^ y);
        y = y.rotate_left(i) ^ x;
    }
    become twins(n - 1, (x ^ y).wrapping_add(0x0BAD_CAFE))
}
#[inline(never)]
#[target_feature(enable = "tail-call")]
fn twins(n: u32, acc: u32) -> u32 {
    if n == 0 {
        return acc;
    }
    if acc & 1 == 0 { become twin_a(n, acc) } else { become twin_b(n, acc) }
}
#[no_mangle]
pub extern "C" fn per_function(n: u32, seed: u32) -> u32 {
    twins(n, seed)
}
