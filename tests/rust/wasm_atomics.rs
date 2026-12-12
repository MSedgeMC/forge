// Atomics and thread-locals without `std`, for wasm32-unknown-unknown with
// `-Ctarget-feature=+atomics,+bulk-memory` and a shared memory
// (tests/run_wasm_threads.sh). The LLVM and the Forge build of this
// `cdylib` must hold the same threads instructions, thread-local segments
// and relocations (tests/wasm/threads_info.mjs), and their exports, called
// from several Workers on one memory, must compute the same values
// (tests/wasm/diff_threads.mjs).
#![no_std]
#![feature(thread_local, stdarch_wasm_atomic_wait)]
#![allow(clippy::missing_safety_doc)]

use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32, memory_atomic_wait64};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use core::sync::atomic::{fence, AtomicI16, AtomicI32, AtomicI64, AtomicI8, AtomicU16, AtomicU32, AtomicU64, AtomicU8};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

// One export per operation and width, named `<operation>_<type>`.
macro_rules! unsigned {
    ($($int:ident $atomic:ident)*) => {$(
        mod $int {
            use super::*;
            #[export_name = concat!("load_", stringify!($int))]
            pub unsafe extern "C" fn load(p: *const $atomic) -> $int { (*p).load(SeqCst) }
            #[export_name = concat!("store_", stringify!($int))]
            pub unsafe extern "C" fn store(p: *const $atomic, v: $int) { (*p).store(v, SeqCst) }
            #[export_name = concat!("swap_", stringify!($int))]
            pub unsafe extern "C" fn swap(p: *const $atomic, v: $int) -> $int { (*p).swap(v, AcqRel) }
            #[export_name = concat!("add_", stringify!($int))]
            pub unsafe extern "C" fn add(p: *const $atomic, v: $int) -> $int { (*p).fetch_add(v, SeqCst) }
            #[export_name = concat!("sub_", stringify!($int))]
            pub unsafe extern "C" fn sub(p: *const $atomic, v: $int) -> $int { (*p).fetch_sub(v, Relaxed) }
            #[export_name = concat!("and_", stringify!($int))]
            pub unsafe extern "C" fn and(p: *const $atomic, v: $int) -> $int { (*p).fetch_and(v, Release) }
            #[export_name = concat!("nand_", stringify!($int))]
            pub unsafe extern "C" fn nand(p: *const $atomic, v: $int) -> $int { (*p).fetch_nand(v, SeqCst) }
            #[export_name = concat!("or_", stringify!($int))]
            pub unsafe extern "C" fn or(p: *const $atomic, v: $int) -> $int { (*p).fetch_or(v, Acquire) }
            #[export_name = concat!("xor_", stringify!($int))]
            pub unsafe extern "C" fn xor(p: *const $atomic, v: $int) -> $int { (*p).fetch_xor(v, SeqCst) }
            #[export_name = concat!("max_", stringify!($int))]
            pub unsafe extern "C" fn max(p: *const $atomic, v: $int) -> $int { (*p).fetch_max(v, SeqCst) }
            #[export_name = concat!("min_", stringify!($int))]
            pub unsafe extern "C" fn min(p: *const $atomic, v: $int) -> $int { (*p).fetch_min(v, SeqCst) }
            /// What the cell held, whether or not the exchange happened.
            #[export_name = concat!("cas_", stringify!($int))]
            pub unsafe extern "C" fn cas(p: *const $atomic, old: $int, new: $int) -> $int {
                match (*p).compare_exchange(old, new, SeqCst, SeqCst) {
                    Ok(v) | Err(v) => v,
                }
            }
            #[export_name = concat!("cas_ok_", stringify!($int))]
            pub unsafe extern "C" fn cas_ok(p: *const $atomic, old: $int, new: $int) -> bool {
                (*p).compare_exchange(old, new, AcqRel, Relaxed).is_ok()
            }
            /// `n` increments by `by`, each a compare-exchange loop.
            #[export_name = concat!("hammer_", stringify!($int))]
            pub unsafe extern "C" fn hammer(p: *const $atomic, by: $int, n: u32) {
                for _ in 0..n {
                    let mut seen = (*p).load(Relaxed);
                    while let Err(now) = (*p).compare_exchange_weak(seen, seen.wrapping_add(by), SeqCst, Relaxed) {
                        seen = now;
                    }
                }
            }
            /// `n` increments by `by`, each one instruction.
            #[export_name = concat!("count_", stringify!($int))]
            pub unsafe extern "C" fn count(p: *const $atomic, by: $int, n: u32) {
                for _ in 0..n {
                    (*p).fetch_add(by, SeqCst);
                }
            }
        }
    )*};
}
unsigned!(u8 AtomicU8 u16 AtomicU16 u32 AtomicU32 u64 AtomicU64);

macro_rules! signed {
    ($($int:ident $atomic:ident)*) => {$(
        mod $int {
            use super::*;
            #[export_name = concat!("max_", stringify!($int))]
            pub unsafe extern "C" fn max(p: *const $atomic, v: $int) -> $int { (*p).fetch_max(v, SeqCst) }
            #[export_name = concat!("min_", stringify!($int))]
            pub unsafe extern "C" fn min(p: *const $atomic, v: $int) -> $int { (*p).fetch_min(v, SeqCst) }
            /// Raises the cell to `from`, `from + 1`, ... one value at a time.
            #[export_name = concat!("raise_", stringify!($int))]
            pub unsafe extern "C" fn raise(p: *const $atomic, from: $int, n: u32) {
                let mut v = from;
                for _ in 0..n {
                    (*p).fetch_max(v, SeqCst);
                    v = v.wrapping_add(1);
                }
            }
        }
    )*};
}
signed!(i8 AtomicI8 i16 AtomicI16 i32 AtomicI32 i64 AtomicI64);

#[no_mangle]
pub extern "C" fn full_fence() {
    fence(SeqCst)
}

#[no_mangle]
pub unsafe extern "C" fn wait32(p: *mut i32, expected: i32, timeout_ns: i64) -> i32 {
    memory_atomic_wait32(p, expected, timeout_ns)
}

#[no_mangle]
pub unsafe extern "C" fn wait64(p: *mut i64, expected: i64, timeout_ns: i64) -> i32 {
    memory_atomic_wait64(p, expected, timeout_ns)
}

#[no_mangle]
pub unsafe extern "C" fn notify(p: *mut i32, waiters: u32) -> u32 {
    memory_atomic_notify(p, waiters)
}

// Thread-locals: an initialized one (`.tdata`), a zeroed one (`.tbss`).
// The thread-local block is these two: `__tls_size` 16, `__tls_align` 8.
#[thread_local]
static mut COUNTER: u32 = 42;
#[thread_local]
static mut SCRATCH: u64 = 0;
// Not thread-local: one for every thread.
static SHARED: AtomicU32 = AtomicU32::new(7);

#[no_mangle]
pub extern "C" fn counter_addr() -> *mut u32 {
    &raw mut COUNTER
}

#[no_mangle]
pub extern "C" fn scratch_addr() -> *mut u64 {
    &raw mut SCRATCH
}

#[no_mangle]
pub extern "C" fn shared_addr() -> *const AtomicU32 {
    &SHARED
}

/// Adds `n` times to this thread's counter and to everyone's.
#[no_mangle]
pub unsafe extern "C" fn bump(n: u32) -> u32 {
    let counter = counter_addr();
    for _ in 0..n {
        *counter += 1;
        SHARED.fetch_add(1, SeqCst);
    }
    *counter
}

#[no_mangle]
pub unsafe extern "C" fn scratch_swap(v: u64) -> u64 {
    core::ptr::replace(scratch_addr(), v)
}
