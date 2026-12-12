// WebAssembly exception handling without std: a `no_std` cdylib for
// wasm32-unknown-unknown built with `-Cpanic=unwind`, whose panics are the
// `throw` of the `__cpp_exception` tag and whose `catch_unwind` is the
// compiler's intrinsic, as in std's `unwind` and `panic_unwind`. Every
// export takes and returns `u32`: tests/wasm/eh_calls.mjs calls them in two
// builds and compares what they return, the cleanups they ran (`log`) and
// where they leave `__stack_pointer`.
//
// `--cfg import_tag` leaves the tag to the linker (an object then imports
// it, as any crate but the one that defines it), `--cfg tail_calls` adds the
// exports that `become` (with `-Ctarget-feature=+tail-call`), and the
// `atomics` feature those that use a thread-local and an atomic.
//
// `host_throw` is the embedder's: the exceptions it throws are not Rust's
// to catch. They run the cleanups they unwind through and leave the module
// as they entered it.
#![no_std]
#![feature(core_intrinsics, link_llvm_intrinsics, asm_experimental_arch, lang_items, panic_can_unwind)]
#![cfg_attr(tail_calls, feature(explicit_tail_calls))]
#![cfg_attr(target_feature = "atomics", feature(thread_local))]
#![allow(internal_features, incomplete_features, static_mut_refs)]

use core::hint::black_box;
use core::panic::PanicInfo;

// The tag every `throw` and `catch` names, defined as std's `unwind` does.
#[cfg(not(import_tag))]
core::arch::global_asm!(".globl __cpp_exception", ".tagtype __cpp_exception i32", "__cpp_exception:");

extern "C-unwind" {
    /// The `throw` instruction: tag 0 is `__cpp_exception`.
    #[link_name = "llvm.wasm.throw"]
    fn wasm_throw(tag: i32, exception: *mut u8) -> !;
}

#[link(wasm_import_module = "env")]
extern "C-unwind" {
    /// Returns `kind`, or throws an exception of the embedder's: a
    /// JavaScript `Error` (1), a `WebAssembly.Exception` of a tag of its
    /// own (2) or a value that is neither (3).
    fn host_throw(kind: u32) -> u32;
}

/// What a panic throws the address of.
#[repr(C)]
struct Exception {
    payload: u32,
    serial: u32,
}

/// Exceptions in flight: a cleanup may catch one of its own while another
/// unwinds through it.
static mut EXCEPTIONS: [Exception; 8] = [const { Exception { payload: 0, serial: 0 } }; 8];
static mut THROWN: u32 = 0;
/// The payload of the next panic.
static mut PAYLOAD: u32 = 0;

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    // A panic that must not unwind (out of an `extern "C"` function) aborts.
    if !info.can_unwind() {
        core::arch::wasm32::unreachable()
    }
    unsafe {
        THROWN += 1;
        let exception = &raw mut EXCEPTIONS[(THROWN % 8) as usize];
        (*exception).payload = PAYLOAD;
        (*exception).serial = THROWN;
        wasm_throw(0, exception.cast())
    }
}

#[lang = "eh_personality"]
fn eh_personality() {}

/// Panics with `payload`.
#[inline(never)]
fn throw(payload: u32) -> ! {
    unsafe { PAYLOAD = payload };
    panic!()
}

/// `f()`, or the payload of the panic that left it.
fn catch<R, F: FnOnce() -> R>(f: F) -> Result<R, u32> {
    struct Slot<F, R> {
        f: Option<F>,
        result: Option<R>,
        caught: u32,
    }
    unsafe fn call<F: FnOnce() -> R, R>(data: *mut u8) {
        let slot = data.cast::<Slot<F, R>>();
        unsafe { (*slot).result = Some(((*slot).f.take().unwrap())()) };
    }
    unsafe fn caught<F, R>(data: *mut u8, exception: *mut u8) {
        let slot = data.cast::<Slot<F, R>>();
        unsafe { (*slot).caught = (*exception.cast::<Exception>()).payload };
    }
    let mut slot = Slot { f: Some(f), result: None, caught: 0 };
    if unsafe { core::intrinsics::catch_unwind(call::<F, R>, (&raw mut slot).cast(), caught::<F, R>) } {
        Err(slot.caught)
    } else {
        Ok(slot.result.unwrap())
    }
}

/// The cleanups that ran, a decimal digit each.
static mut LOG: u32 = 0;

fn note(digit: u32) {
    unsafe { LOG = LOG.wrapping_mul(10).wrapping_add(digit) };
}

struct Noted(u32);

impl Drop for Noted {
    fn drop(&mut self) {
        note(self.0);
    }
}

/// `n + 1`, or a panic with payload `n` when `n` is odd.
#[inline(never)]
fn odd_panics(n: u32) -> u32 {
    if n % 2 == 1 {
        throw(n)
    }
    n + 1
}

#[inline(never)]
fn with_drops(n: u32) -> u32 {
    let _outer = Noted(1);
    let inner = {
        let _inner = Noted(2);
        odd_panics(n)
    };
    inner * 2
}

fn result(r: Result<u32, u32>) -> u32 {
    match r {
        Ok(v) => v,
        Err(payload) => 1000 + payload,
    }
}

/// The cleanups since the last call, and none after it.
#[no_mangle]
pub extern "C" fn log() -> u32 {
    unsafe { core::mem::take(&mut LOG) }
}

/// How many panics were thrown so far.
#[no_mangle]
pub extern "C" fn thrown() -> u32 {
    unsafe { THROWN }
}

/// Cleanups on the way out of two scopes, and the catch that stops them.
#[no_mangle]
pub extern "C" fn drops(n: u32) -> u32 {
    result(catch(|| with_drops(n)))
}

/// A caught panic thrown again with another payload, through a cleanup,
/// to an outer catch.
#[no_mangle]
pub extern "C" fn nested(n: u32) -> u32 {
    let outer = catch(|| {
        let _guard = Noted(3);
        match catch(|| with_drops(n)) {
            Ok(v) => v,
            Err(payload) => {
                note(4);
                throw(payload + 100)
            }
        }
    });
    note(5);
    result(outer)
}

#[inline(never)]
fn small_frame(n: u32, depth: u32) -> u32 {
    let mut buffer = [0u8; 48];
    buffer[(depth % 48) as usize] = depth as u8;
    let _guard = Noted(6);
    let below = if depth == 0 { odd_panics(n) } else { large_frame(n, depth - 1) };
    below.wrapping_add(black_box(&buffer).iter().map(|&b| b as u32).sum::<u32>())
}

#[inline(never)]
fn large_frame(n: u32, depth: u32) -> u32 {
    let mut buffer = [0u32; 1024];
    buffer[(depth % 1024) as usize] = depth;
    let below = if depth == 0 { odd_panics(n) } else { small_frame(n, depth - 1) };
    below.wrapping_add(black_box(&buffer).iter().sum::<u32>())
}

/// A panic `depth` frames of the shadow stack down, some with cleanups:
/// the catch must put `__stack_pointer` back where its frame is.
#[no_mangle]
pub extern "C" fn deep(n: u32, depth: u32) -> u32 {
    let mut local = [0u32; 8];
    local[(n % 8) as usize] = depth;
    let r = result(catch(|| small_frame(n, depth)));
    // The frame of this function is intact after the unwinding.
    r.wrapping_add(black_box(&local).iter().sum::<u32>())
}

/// Values that live across catches, in a loop: every other call panics.
#[no_mangle]
pub extern "C" fn looped(n: u32) -> u32 {
    let mut acc = 7u32;
    let mut caught = 0u32;
    for i in 0..n {
        let before = acc;
        match catch(|| odd_panics(i.wrapping_mul(before | 1))) {
            Ok(v) => acc = acc.wrapping_mul(31).wrapping_add(v),
            Err(payload) => {
                caught += 1;
                acc = before.rotate_left(5) ^ payload;
            }
        }
    }
    acc.wrapping_add(caught << 24)
}

struct CatchesInDrop(u32);

impl Drop for CatchesInDrop {
    fn drop(&mut self) {
        // A second exception, thrown and caught while the first unwinds.
        let inner = result(catch(|| with_drops(self.0)));
        note(inner % 10);
    }
}

/// A cleanup that catches a panic of its own during the unwinding.
#[no_mangle]
pub extern "C" fn drop_catches(n: u32) -> u32 {
    result(catch(|| {
        let _guard = CatchesInDrop(n | 1);
        let _other = Noted(7);
        odd_panics(n)
    }))
}

/// Cleanups behind a flag: what is dropped depends on the path taken.
#[no_mangle]
pub extern "C" fn conditional(n: u32) -> u32 {
    result(catch(|| {
        let first = Noted(8);
        let second;
        if n & 2 != 0 {
            second = Noted(9);
            drop(first);
            let v = odd_panics(n);
            drop(second);
            v
        } else {
            let v = odd_panics(n);
            core::mem::forget(first);
            v + 1
        }
    }))
}

/// Two calls that unwind to one cleanup, then one more to another.
#[no_mangle]
pub extern "C" fn shared_cleanup(n: u32) -> u32 {
    result(catch(|| {
        let _a = Noted(1);
        let x = odd_panics(n & !1);
        let y = odd_panics(n >> 1);
        let _b = Noted(2);
        x.wrapping_add(y).wrapping_add(odd_panics(n >> 2))
    }))
}

/// The payload reaches the catch through an indirect call.
#[no_mangle]
pub extern "C" fn indirect(n: u32) -> u32 {
    let table: [fn(u32) -> u32; 3] = [odd_panics, with_drops, |n| throw(n ^ 0x5555)];
    result(catch(|| black_box(table)[(n % 3) as usize](n)))
}

#[inline(never)]
extern "C" fn must_not_unwind(n: u32) -> u32 {
    let _guard = Noted(3);
    odd_panics(n)
}

/// A panic out of an `extern "C"` function terminates: a trap, whatever
/// surrounds the call.
#[no_mangle]
pub extern "C" fn aborts(n: u32) -> u32 {
    result(catch(|| must_not_unwind(n)))
}

/// A panic nothing catches leaves the module as an exception.
#[no_mangle]
pub extern "C-unwind" fn escapes(n: u32) -> u32 {
    let _guard = Noted(4);
    with_drops(n)
}

/// A cleanup in a body that is inlined wherever it is called.
#[inline(always)]
fn host_throw_inlined(kind: u32) -> u32 {
    let _guard = Noted(4);
    unsafe { host_throw(kind) }
}

/// The same cleanup in a frame of its own.
#[inline(never)]
fn host_throw_outlined(kind: u32) -> u32 {
    let _guard = Noted(5);
    unsafe { host_throw(kind) }
}

/// An exception of the embedder's through a cleanup inside a catch: the
/// catch is not for it, the cleanups on its way are.
#[no_mangle]
pub extern "C-unwind" fn foreign(kind: u32) -> u32 {
    result(catch(|| {
        let _guard = Noted(2);
        1 + unsafe { host_throw(kind) }
    }))
}

/// Through two catches and the cleanups of four bodies, one of them in a
/// frame of its own: `n` holds the kind of two calls. What passes the
/// inner catch still runs the cleanup around it.
#[no_mangle]
pub extern "C-unwind" fn foreign_nested(n: u32) -> u32 {
    result(catch(|| {
        let _a = Noted(6);
        let inner = catch(|| {
            let _b = Noted(7);
            host_throw_inlined(n & 3) + host_throw_outlined(n >> 2)
        });
        note(8);
        result(inner)
    }))
}

/// A panic and an exception of the embedder's that unwind to one cleanup:
/// the catch stops the first only.
#[no_mangle]
pub extern "C-unwind" fn foreign_or_panic(n: u32) -> u32 {
    result(catch(|| {
        let _guard = Noted(9);
        let v = odd_panics(n >> 2);
        v + unsafe { host_throw(n & 3) }
    }))
}

/// A catch in a frame of its own.
#[inline(never)]
fn catches_outlined(n: u32) -> u32 {
    result(catch(|| {
        let v = odd_panics(n >> 2);
        v + unsafe { host_throw(n & 3) }
    }))
}

/// What passes a catch still unwinds the frame that called it.
#[no_mangle]
pub extern "C-unwind" fn foreign_past_catch(n: u32) -> u32 {
    let _guard = Noted(8);
    catches_outlined(n) + 1
}

/// A cleanup that throws and catches a panic of its own while an exception
/// of the embedder's unwinds through it.
#[no_mangle]
pub extern "C-unwind" fn foreign_drop_catches(kind: u32) -> u32 {
    result(catch(|| {
        let _guard = CatchesInDrop(kind | 1);
        let _other = Noted(7);
        unsafe { host_throw(kind) }
    }))
}

struct ThrowsInDrop(u32);

impl Drop for ThrowsInDrop {
    fn drop(&mut self) {
        // The catch does not stop what the embedder throws.
        note(result(catch(|| unsafe { host_throw(self.0) })) % 10);
    }
}

/// An exception of the embedder's that passes a catch in a cleanup: it
/// leaves the cleanup of a scope that returns, and aborts the one that
/// runs for a panic, which nothing may unwind out of.
#[no_mangle]
pub extern "C-unwind" fn foreign_in_cleanup(n: u32) -> u32 {
    result(catch(|| {
        let _guard = ThrowsInDrop(n >> 2);
        odd_panics(n & 3)
    }))
}

#[cfg(tail_calls)]
#[path = "wasm_eh_tail.rs"]
mod tail;

#[cfg(target_feature = "atomics")]
mod shared {
    use super::*;
    use core::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);
    #[thread_local]
    static mut LOCAL: u32 = 5;

    struct Counts(u32);

    impl Drop for Counts {
        fn drop(&mut self) {
            COUNTER.fetch_add(self.0, Ordering::SeqCst);
            unsafe { LOCAL = LOCAL.wrapping_mul(3).wrapping_add(self.0) };
        }
    }

    /// Cleanups that update an atomic and a thread-local while unwinding.
    #[no_mangle]
    pub extern "C" fn atomic_drops(n: u32) -> u32 {
        let r = result(catch(|| {
            let _a = Counts(n);
            let _b = Counts(1);
            with_drops(n)
        }));
        r.wrapping_add(COUNTER.load(Ordering::SeqCst) << 8).wrapping_add(unsafe { LOCAL } << 16)
    }
}
