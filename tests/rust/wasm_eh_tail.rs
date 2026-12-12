// The exports of tests/rust/wasm_eh.rs that leave through a tail call
// (`--cfg tail_calls`, with `-Ctarget-feature=+tail-call`): `become` next
// to catches and cleanups. A file of its own, as `become` only parses with
// the feature the cfg enables.
use super::*;

/// `depth` tail calls, then a panic when `acc` is odd.
#[inline(never)]
fn count(depth: u32, acc: u32) -> u32 {
    if depth == 0 {
        return odd_panics(acc);
    }
    become count(depth - 1, acc.wrapping_add(depth & 3))
}

#[inline(never)]
fn finish(r: u32) -> u32 {
    r.wrapping_mul(3).wrapping_add(1)
}

/// A panic at the end of a chain of tail calls, caught above it.
#[no_mangle]
pub extern "C" fn tail_chain(n: u32, depth: u32) -> u32 {
    result(catch(|| count(depth, n)))
}

/// A function that catches, then leaves through a tail call.
#[inline(never)]
fn catches_then_becomes(n: u32) -> u32 {
    let mut frame = [0u32; 64];
    frame[(n % 64) as usize] = n;
    let r = result(catch(|| with_drops(n)));
    let r = r.wrapping_add(black_box(&frame).iter().sum::<u32>());
    become finish(r ^ n)
}

/// A function whose cleanup runs before its tail call, or during the
/// unwinding of the call before it.
#[inline(never)]
fn cleans_then_becomes(n: u32) -> u32 {
    let guard = Noted(8);
    let v = odd_panics(n);
    drop(guard);
    become finish(v.wrapping_add(n))
}

#[no_mangle]
pub extern "C" fn tail_after_catch(n: u32) -> u32 {
    catches_then_becomes(n).wrapping_add(result(catch(|| cleans_then_becomes(n))))
}

/// Tail calls in a loop of catches: neither stack may grow.
#[no_mangle]
pub extern "C" fn tail_looped(n: u32) -> u32 {
    let mut acc = 0u32;
    for i in 0..n {
        acc = acc.wrapping_mul(17).wrapping_add(result(catch(|| count(1000, i))));
        acc = acc.wrapping_add(catches_then_becomes(i));
    }
    acc
}
