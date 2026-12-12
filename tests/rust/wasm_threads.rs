// Threads on wasm32-wasip1-threads (tests/run_wasm_threads.sh): the LLVM
// and the Forge build run in Node on a shared memory, one Worker per thread
// (tests/wasm/wasi_threads.mjs), and must print the same lines. Every
// number printed is exact whatever the interleaving: a lost update, a
// wake-up that never comes or a thread-local shared by two threads changes
// the output or hangs the run.
#![feature(stdarch_wasm_atomic_wait)]

use std::cell::{Cell, RefCell, UnsafeCell};
use std::hint::black_box as bb;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{fence, AtomicBool, AtomicI16, AtomicI32, AtomicI64, AtomicI8, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize};
use std::sync::{mpsc, Arc, Barrier, Condvar, Mutex, RwLock};
use std::thread;

thread_local! {
    static TL: Cell<u32> = const { Cell::new(1) };
    static WIDE: Cell<u64> = const { Cell::new(0x0123_4567_89AB_CDEF) };
    static LOG: RefCell<Vec<u32>> = RefCell::new(vec![7]);
    static GUARD: Dropped = Dropped(Cell::new(0));
}

static DROPS: AtomicU32 = AtomicU32::new(0);
static DROP_SUM: AtomicU64 = AtomicU64::new(0);

struct Dropped(Cell<u64>);
impl Drop for Dropped {
    fn drop(&mut self) {
        DROPS.fetch_add(1, SeqCst);
        DROP_SUM.fetch_add(self.0.get(), SeqCst);
    }
}

/// A mutex made of one compare-exchange: the counter it guards is not
/// atomic, so two threads inside at once lose updates.
struct Spin<T> {
    held: AtomicBool,
    value: UnsafeCell<T>,
}
unsafe impl<T: Send> Sync for Spin<T> {}
impl<T> Spin<T> {
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        while self.held.compare_exchange_weak(false, true, Acquire, Relaxed).is_err() {
            std::hint::spin_loop();
        }
        let r = f(unsafe { &mut *self.value.get() });
        self.held.store(false, Release);
        r
    }
}

fn spawn_all<T: Send + 'static>(threads: u32, f: impl Fn(u32) -> T + Send + Sync + 'static) -> Vec<T> {
    let f = Arc::new(f);
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let f = f.clone();
            thread::spawn(move || f(t))
        })
        .collect();
    handles.into_iter().map(|h| h.join().unwrap()).collect()
}

/// A mutex, an atomic and a thread-local on four threads.
fn basics() {
    let n = Arc::new(AtomicU32::new(0));
    let m = Arc::new(Mutex::new(0u32));
    let (n2, m2) = (n.clone(), m.clone());
    let locals = spawn_all(4, move |_| {
        for i in 0..10_000 {
            n2.fetch_add(1, SeqCst);
            *m2.lock().unwrap() += 1;
            if i % 1_111 == 0 {
                TL.set(TL.get() + 1);
            }
        }
        TL.get()
    });
    println!("n={} m={} tl={} main_tl={}", n.load(SeqCst), *m.lock().unwrap(), locals.iter().sum::<u32>() / 4, TL.get());
}

/// Every read-modify-write of every width under contention.
fn stress(threads: u32, iters: u32) {
    struct Cells {
        add8: AtomicU8,
        add16: AtomicU16,
        add32: AtomicU32,
        add64: AtomicU64,
        sub32: AtomicI32,
        sub64: AtomicI64,
        cas32: AtomicU32,
        cas64: AtomicU64,
        cas8: AtomicU8,
        cas16: AtomicU16,
        max64: AtomicI64,
        min16: AtomicI16,
        umax8: AtomicU8,
        umin32: AtomicU32,
        nand8: AtomicU8,
        nand32: AtomicU32,
        xor16: AtomicU16,
        xor64: AtomicU64,
        or32: AtomicU32,
        and64: AtomicU64,
        swap32: AtomicU32,
        swapped: AtomicU64,
        size: AtomicUsize,
        updates: AtomicI8,
        spin: Spin<u64>,
    }
    let c = Arc::new(Cells {
        add8: AtomicU8::new(0),
        add16: AtomicU16::new(0),
        add32: AtomicU32::new(0),
        add64: AtomicU64::new(0),
        sub32: AtomicI32::new(0),
        sub64: AtomicI64::new(0),
        cas32: AtomicU32::new(0),
        cas64: AtomicU64::new(0),
        cas8: AtomicU8::new(0),
        cas16: AtomicU16::new(0),
        max64: AtomicI64::new(i64::MIN),
        min16: AtomicI16::new(i16::MAX),
        umax8: AtomicU8::new(0),
        umin32: AtomicU32::new(u32::MAX),
        nand8: AtomicU8::new(0x5A),
        nand32: AtomicU32::new(0x0F0F_1234),
        xor16: AtomicU16::new(0),
        xor64: AtomicU64::new(0),
        or32: AtomicU32::new(0),
        and64: AtomicU64::new(u64::MAX),
        swap32: AtomicU32::new(0),
        swapped: AtomicU64::new(0),
        size: AtomicUsize::new(0),
        updates: AtomicI8::new(0),
        spin: Spin { held: AtomicBool::new(false), value: UnsafeCell::new(0) },
    });
    let start = Arc::new(Barrier::new(threads as usize));
    let (c2, start2) = (c.clone(), start.clone());
    spawn_all(threads, move |t| {
        let c = &*c2;
        start2.wait();
        let mut out = 0u64;
        for i in 0..iters {
            c.add8.fetch_add(bb(3), Relaxed);
            c.add16.fetch_add(bb(5), SeqCst);
            c.add32.fetch_add(bb(1), SeqCst);
            c.add64.fetch_add(bb(0x1_0000_0001), AcqRel);
            c.sub32.fetch_sub(bb(1), SeqCst);
            c.sub64.fetch_sub(bb(1 << 33), Release);
            // Compare-exchange loops, weak and strong, on each width.
            let mut seen = c.cas32.load(Relaxed);
            while let Err(now) = c.cas32.compare_exchange_weak(seen, seen.wrapping_add(1), SeqCst, Relaxed) {
                seen = now;
            }
            let mut seen = c.cas64.load(Acquire);
            while let Err(now) = c.cas64.compare_exchange(seen, seen + 0x1_0000_0000, AcqRel, Acquire) {
                seen = now;
            }
            let mut seen = c.cas8.load(SeqCst);
            while let Err(now) = c.cas8.compare_exchange_weak(seen, seen.wrapping_add(7), SeqCst, SeqCst) {
                seen = now;
            }
            c.cas16.fetch_update(SeqCst, SeqCst, |v| Some(v.wrapping_add(9))).unwrap();
            // No instruction for these: a compare-exchange loop.
            c.max64.fetch_max(bb(i64::from(i) * 1_000 + i64::from(t) - 500), SeqCst);
            c.min16.fetch_min(bb(-((i % 30_000) as i16) - t as i16), SeqCst);
            c.umax8.fetch_max(bb((i % 251) as u8), SeqCst);
            c.umin32.fetch_min(bb(u32::MAX - i - t), SeqCst);
            c.nand8.fetch_nand(bb(0xFF), SeqCst);
            c.nand32.fetch_nand(bb(u32::MAX), SeqCst);
            c.xor16.fetch_xor(bb(1 << (t % 16)), SeqCst);
            c.xor64.fetch_xor(bb(0x8000_0000_0000_0001 << (t % 8)), SeqCst);
            c.or32.fetch_or(bb(1 << (t % 32)), SeqCst);
            c.and64.fetch_and(bb(!(1 << (32 + t % 32))), SeqCst);
            // Whatever is swapped out went in once: nothing is lost.
            out += u64::from(c.swap32.swap(bb(i + 1), SeqCst));
            c.size.fetch_add(bb(usize::MAX), SeqCst);
            c.updates.fetch_add(bb(-1), SeqCst);
            c.spin.with(|v| *v += u64::from(i & 3));
            if i % 4096 == 0 {
                fence(SeqCst);
            }
        }
        c.swapped.fetch_add(out, SeqCst);
    });
    let total = u64::from(threads) * u64::from(iters);
    println!("add  {} {} {} {:#x}", c.add8.load(SeqCst), c.add16.load(SeqCst), c.add32.load(SeqCst), c.add64.load(SeqCst));
    println!("sub  {} {:#x}", c.sub32.load(SeqCst), c.sub64.load(SeqCst));
    println!("cas  {} {} {:#x} {}", c.cas8.load(SeqCst), c.cas16.load(SeqCst), c.cas64.load(SeqCst), c.cas32.load(SeqCst));
    println!("max  {} {} {} {:#x}", c.max64.load(SeqCst), c.min16.load(SeqCst), c.umax8.load(SeqCst), c.umin32.load(SeqCst));
    println!("bits {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}", c.nand8.load(SeqCst), c.nand32.load(SeqCst), c.xor16.load(SeqCst), c.xor64.load(SeqCst), c.or32.load(SeqCst), c.and64.load(SeqCst));
    let per_thread = (1..=u64::from(iters)).sum::<u64>();
    println!("swap {}", c.swapped.load(SeqCst) + u64::from(c.swap32.load(SeqCst)) == per_thread * u64::from(threads));
    println!("size {} {}", c.size.load(SeqCst).wrapping_add(total as usize), c.updates.load(SeqCst) as u8 == (total as u8).wrapping_neg());
    let quarter = u64::from(iters / 4) * 6 + (0..iters % 4).map(u64::from).sum::<u64>();
    println!("spin {}", c.spin.with(|v| *v) == quarter * u64::from(threads));
    assert_eq!(c.add32.load(SeqCst), total as u32);
    assert_eq!(c.cas32.load(SeqCst), total as u32);
}

/// Two threads take turns: each waits for the other on a condition variable.
fn ping_pong(rounds: u32) {
    let state = Arc::new((Mutex::new((0u32, Vec::new())), Condvar::new()));
    let state2 = state.clone();
    spawn_all(2, move |me| {
        let (lock, turn) = &*state2;
        let mut g = lock.lock().unwrap();
        loop {
            g = turn.wait_while(g, |s| s.0 < 2 * rounds && s.0 % 2 != me).unwrap();
            if g.0 >= 2 * rounds {
                break;
            }
            g.0 += 1;
            g.1.push(me as u8);
            turn.notify_all();
        }
        turn.notify_all();
    });
    let g = state.0.lock().unwrap();
    let alternates = g.1.iter().enumerate().all(|(i, &who)| who == (i % 2) as u8);
    println!("ping-pong {} turns, alternating {}", g.1.len(), alternates);
}

/// `memory.atomic.wait32`, `wait64` and `notify` themselves.
fn futex() {
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32, memory_atomic_wait64};
    static WORD: AtomicI32 = AtomicI32::new(0);
    static LONG: AtomicI64 = AtomicI64::new(0);
    static ASLEEP: AtomicU32 = AtomicU32::new(0);
    unsafe {
        // Nobody to wake, a value that is not the expected one, a timeout.
        let nobody = memory_atomic_notify(WORD.as_ptr(), bb(1));
        let differs = memory_atomic_wait32(WORD.as_ptr(), bb(1), -1);
        let differs64 = memory_atomic_wait64(LONG.as_ptr(), bb(1), -1);
        let timeout = memory_atomic_wait32(WORD.as_ptr(), bb(0), 2_000_000);
        let timeout64 = memory_atomic_wait64(LONG.as_ptr(), bb(0), 2_000_000);
        println!("futex alone {nobody} {differs} {differs64} {timeout} {timeout64}");
    }
    // Three sleepers on each word, woken (0) and never timed out (2).
    let sleepers: Vec<_> = (0..6)
        .map(|i| {
            thread::spawn(move || unsafe {
                ASLEEP.fetch_add(1, SeqCst);
                let r = if i % 2 == 0 { memory_atomic_wait32(WORD.as_ptr(), 0, -1) } else { memory_atomic_wait64(LONG.as_ptr(), 0, -1) };
                // A wake-up that raced the sleep reads as "not equal".
                if r == 1 { 0 } else { r }
            })
        })
        .collect();
    while ASLEEP.load(SeqCst) < 6 {
        thread::yield_now();
    }
    WORD.store(1, SeqCst);
    LONG.store(1, SeqCst);
    let mut woken = 0;
    while !sleepers.iter().all(|s| s.is_finished()) {
        unsafe {
            woken += memory_atomic_notify(WORD.as_ptr(), 3);
            woken += memory_atomic_notify(LONG.as_ptr().cast(), u32::MAX);
        }
        thread::yield_now();
    }
    let results: Vec<i32> = sleepers.into_iter().map(|s| s.join().unwrap()).collect();
    println!("futex woken {results:?} at most six {}", woken <= 6);
}

/// Channels, a read-write lock, parking and scoped threads.
fn std_sync() {
    let (tx, rx) = mpsc::channel::<u64>();
    let producers: Vec<_> = (0..4u64)
        .map(|t| {
            let tx = tx.clone();
            thread::spawn(move || {
                for i in 0..2_500 {
                    tx.send(t * 1_000_000 + i).unwrap();
                }
            })
        })
        .collect();
    drop(tx);
    let (mut count, mut sum) = (0u32, 0u64);
    for v in rx {
        count += 1;
        sum += v;
    }
    producers.into_iter().for_each(|p| p.join().unwrap());
    println!("channel {count} {sum}");

    let table = Arc::new(RwLock::new(vec![0u32; 8]));
    let table2 = table.clone();
    let reads = spawn_all(6, move |t| {
        let mut seen = 0u32;
        for i in 0..2_000u32 {
            if t < 2 {
                table2.write().unwrap()[(i % 8) as usize] += 1;
            } else {
                // A reader never sees a half-made update.
                let g = table2.read().unwrap();
                seen |= u32::from(g.iter().max().unwrap() - g.iter().min().unwrap() > 2);
            }
        }
        seen
    });
    println!("rwlock {} torn {}", table.read().unwrap().iter().sum::<u32>(), reads.iter().sum::<u32>());

    let parked = Arc::new(AtomicU32::new(0));
    let parked2 = parked.clone();
    let sleeper = thread::spawn(move || {
        while parked2.load(SeqCst) == 0 {
            thread::park();
        }
        parked2.fetch_add(41, SeqCst)
    });
    parked.store(1, SeqCst);
    sleeper.thread().unpark();
    println!("park {} {}", sleeper.join().unwrap(), parked.load(SeqCst));

    let mut parts = [0u64; 8];
    let data: Vec<u64> = (1..=80_000).collect();
    thread::scope(|s| {
        for (part, chunk) in parts.iter_mut().zip(data.chunks(10_000)) {
            s.spawn(move || *part = chunk.iter().map(|v| v * v % 1_000_003).sum());
        }
    });
    println!("scoped {:?}", parts.iter().sum::<u64>());

    let head = Arc::new(AtomicPtr::<(u32, usize)>::new(std::ptr::null_mut()));
    let head2 = head.clone();
    spawn_all(4, move |t| {
        for i in 0..500 {
            // A lock-free stack: push with a compare-exchange on a pointer.
            let node = Box::into_raw(Box::new((t * 1_000 + i, 0usize)));
            let mut top = head2.load(Acquire);
            loop {
                unsafe { (*node).1 = top as usize };
                match head2.compare_exchange_weak(top, node, AcqRel, Acquire) {
                    Ok(_) => break,
                    Err(now) => top = now,
                }
            }
        }
    });
    let (mut nodes, mut sum, mut at) = (0u32, 0u64, head.load(SeqCst));
    while !at.is_null() {
        let node = unsafe { Box::from_raw(at) };
        nodes += 1;
        sum += u64::from(node.0);
        at = node.1 as *mut (u32, usize);
    }
    println!("stack {nodes} {sum}");
}

/// Each thread has its own copy of every thread-local, at its own address,
/// starting from the initial value, and its destructors run when it ends.
fn thread_locals() {
    let seen = spawn_all(8, |t| {
        let fresh = TL.get() == 1 && WIDE.get() == 0x0123_4567_89AB_CDEF && LOG.with_borrow(|l| l == &[7]);
        for i in 0..1_000u64 {
            TL.set(TL.get() + t);
            WIDE.set(WIDE.get().rotate_left(1) ^ i);
        }
        LOG.with_borrow_mut(|l| l.extend([t, t * 2]));
        GUARD.with(|g| g.0.set(u64::from(t) + 100));
        thread::yield_now();
        let at = TL.with(|c| c as *const Cell<u32> as usize);
        (fresh, TL.get(), WIDE.get(), LOG.with_borrow(|l| l.iter().sum::<u32>()), at)
    });
    let fresh = seen.iter().all(|s| s.0);
    let values: Vec<u32> = seen.iter().map(|s| s.1).collect();
    let wide = seen.iter().fold(0u64, |a, s| a.wrapping_mul(31).wrapping_add(s.2));
    let logs: Vec<u32> = seen.iter().map(|s| s.3).collect();
    let mut addresses: Vec<usize> = seen.iter().map(|s| s.4).collect();
    addresses.push(TL.with(|c| c as *const Cell<u32> as usize));
    addresses.sort_unstable();
    addresses.dedup();
    println!("tls fresh {fresh} values {values:?} wide {wide:#x} logs {logs:?}");
    println!("tls {} addresses, main {} {:#x} {:?}", addresses.len(), TL.get(), WIDE.get(), LOG.with_borrow(|l| l.clone()));
    println!("tls drops {} {}", DROPS.load(SeqCst), DROP_SUM.load(SeqCst));
}

fn main() {
    let iters: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    println!("atomics {} threads {}", cfg!(target_feature = "atomics"), thread::available_parallelism().is_ok());
    basics();
    stress(8, iters);
    ping_pong(500);
    futex();
    std_sync();
    thread_locals();
    println!("done");
}
