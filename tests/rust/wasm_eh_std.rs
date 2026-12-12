// Panics that unwind in a std program for wasm32-wasip1, built with
// `-Cpanic=unwind` and a standard library that unwinds too
// (`-Zbuild-std=std,panic_unwind`): `catch_unwind` and `resume_unwind`,
// payloads, cleanups in order, panics inside cleanups' own catches, the
// panic hook and count, and a shadow stack that many unwindings leave as
// they found it. Prints what happened; tests/run_wasm_eh.sh compares the
// output of a Forge build with an LLVM build's.
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::panic::{self, catch_unwind, panic_any, resume_unwind, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

thread_local! {
    static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn event(what: impl Into<String>) {
    EVENTS.with(|e| e.borrow_mut().push(what.into()));
}

fn events() -> String {
    EVENTS.with(|e| e.borrow_mut().drain(..).collect::<Vec<_>>().join(","))
}

struct Noted(&'static str);

impl Drop for Noted {
    fn drop(&mut self) {
        event(self.0);
    }
}

/// What a caught payload holds.
fn describe(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("str {s:?}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("string {s:?}")
    } else if let Some(n) = payload.downcast_ref::<u64>() {
        format!("u64 {n}")
    } else if let Some(v) = payload.downcast_ref::<Vec<u32>>() {
        format!("vec {v:?}")
    } else {
        "other".to_string()
    }
}

#[inline(never)]
fn odd_panics(n: u32) -> u32 {
    if n % 2 == 1 {
        panic!("odd {n}");
    }
    n + 1
}

#[inline(never)]
fn with_drops(n: u32) -> u32 {
    let _outer = Noted("outer");
    let inner = {
        let _inner = Noted("inner");
        odd_panics(n)
    };
    inner * 2
}

#[inline(never)]
fn frame(n: u32, depth: u32) -> u32 {
    let mut buffer = [0u8; 2048];
    buffer[(depth as usize * 7) % 2048] = depth as u8;
    let _guard = (depth % 16 == 0).then(|| Noted("frame"));
    let below = if depth == 0 { with_drops(n) } else { frame(n, depth - 1) };
    below.wrapping_add(black_box(&buffer).iter().map(|&b| b as u32).sum::<u32>())
}

struct CatchesInDrop(u32);

impl Drop for CatchesInDrop {
    fn drop(&mut self) {
        let inner = catch_unwind(|| with_drops(self.0)).map_err(describe);
        event(format!("drop caught {inner:?} panicking={}", std::thread::panicking()));
    }
}

/// An owner of heap data whose cleanup must run exactly once.
struct Counted(Arc<AtomicUsize>, Vec<String>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.len(), Ordering::SeqCst);
    }
}

fn main() {
    let hooked = Arc::new(AtomicUsize::new(0));
    let in_hook = hooked.clone();
    panic::set_hook(Box::new(move |info| {
        in_hook.fetch_add(1, Ordering::SeqCst);
        let at = info.location().map(|l| l.line()).unwrap_or(0);
        event(format!("hook line>0={}", at > 0));
    }));

    // Cleanups run innermost first, and a catch stops the unwinding.
    for n in 0..4 {
        let r = catch_unwind(|| with_drops(n)).map_err(describe);
        println!("drops({n}) = {r:?} [{}]", events());
    }

    // Payloads of several types, through `panic_any` and formatted panics.
    let payloads: [Box<dyn Fn() -> u32>; 5] = [
        Box::new(|| panic!("static")),
        Box::new(|| panic!("formatted {}", black_box(42))),
        Box::new(|| panic_any(7u64)),
        Box::new(|| panic_any(vec![1u32, 2, 3])),
        Box::new(|| panic_any(Rc::new(1).to_string().len() as u8)),
    ];
    for (i, f) in payloads.iter().enumerate() {
        let r = catch_unwind(AssertUnwindSafe(|| f())).map_err(describe);
        println!("payload {i} = {r:?} [{}]", events());
    }

    // A caught panic resumed through a cleanup to an outer catch: the
    // hook runs once, the payload is the same box.
    let before = hooked.load(Ordering::SeqCst);
    let r = catch_unwind(|| {
        let _guard = Noted("resumed through");
        match catch_unwind(|| frame(3, 5)) {
            Ok(v) => v,
            Err(payload) => {
                event("resuming");
                resume_unwind(payload)
            }
        }
    })
    .map_err(describe);
    println!("resume = {r:?} hooks {} [{}]", hooked.load(Ordering::SeqCst) - before, events());

    // Nested catches three deep, each rethrowing a payload of its own.
    let r = catch_unwind(|| {
        let _a = Noted("a");
        let inner = catch_unwind(|| {
            let _b = Noted("b");
            let innermost = catch_unwind(|| {
                let _c = Noted("c");
                odd_panics(9)
            });
            match innermost {
                Ok(v) => v,
                Err(payload) => panic_any(format!("b after {}", describe(payload))),
            }
        });
        match inner {
            Ok(v) => v,
            Err(payload) => panic_any(format!("a after {}", describe(payload))),
        }
    })
    .map_err(describe);
    println!("nested = {r:?} [{}]", events());

    // A cleanup that catches a panic of its own while another unwinds.
    let r = catch_unwind(|| {
        let _guard = CatchesInDrop(5);
        let _other = Noted("other");
        odd_panics(7)
    })
    .map_err(describe);
    println!("drop catches = {r:?} [{}]", events());
    println!("panicking after = {}", std::thread::panicking());

    // Deep unwinding through frames of the shadow stack, many times: a
    // catch that did not restore `__stack_pointer` would run out of it.
    let mut sum = 0u32;
    let mut caught = 0u32;
    for i in 0..3000u32 {
        match catch_unwind(|| frame(i, 40 + i % 60)) {
            Ok(v) => sum = sum.wrapping_mul(31).wrapping_add(v),
            Err(_) => caught += 1,
        }
    }
    let noted = events().split(',').filter(|e| *e == "frame").count();
    println!("deep: sum {sum} caught {caught} frame guards {noted}");

    // Heap owners dropped exactly once on either path, and values that
    // live across the catch.
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut kept = BTreeMap::new();
    for i in 0..200u32 {
        let owner = Counted(dropped.clone(), (0..i % 5).map(|k| format!("{i}-{k}")).collect());
        let label = format!("item {i}");
        let r = catch_unwind(AssertUnwindSafe(|| {
            let moved = owner;
            let v: Vec<u32> = (0..i).map(odd_panics_at(i)).collect();
            moved.1.len() as u32 + v.iter().sum::<u32>()
        }));
        if let Ok(v) = r {
            kept.insert(label, v);
        }
    }
    events();
    println!("owners: dropped {} kept {} last {:?}", dropped.load(Ordering::SeqCst), kept.len(), kept.iter().next_back());

    // A lock poisoned by a panic, and a `Cell` restored by a guard.
    let lock = Mutex::new(0u32);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut held = lock.lock().unwrap();
        *held += 1;
        odd_panics(1)
    }));
    let depth = Cell::new(0u32);
    struct Restore<'a>(&'a Cell<u32>);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        depth.set(depth.get() + 1);
        let _restore = Restore(&depth);
        odd_panics(3)
    }));
    events();
    println!("poisoned {} value {} depth {}", lock.is_poisoned(), lock.lock().unwrap_or_else(|e| e.into_inner()), depth.get());

    // `unwrap`, slice indexing, integer overflow checks and `RefCell`: the
    // panics of the standard library itself.
    let library: [(&str, Box<dyn Fn() -> u32>); 5] = [
        ("unwrap", Box::new(|| black_box(None::<u32>).unwrap())),
        ("expect", Box::new(|| black_box(Err::<u32, &str>("bad")).expect("expected"))),
        ("index", Box::new(|| black_box(vec![1u32, 2])[black_box(5)])),
        ("divide", Box::new(|| 10 / black_box(0u32))),
        ("borrow", Box::new(|| {
            let cell = RefCell::new(1u32);
            let _held = cell.borrow_mut();
            let shared = *cell.borrow();
            shared
        })),
    ];
    for (what, f) in &library {
        let r = catch_unwind(AssertUnwindSafe(|| f())).is_err();
        events();
        println!("library {what}: panicked {r}");
    }

    println!("hooks {}", hooked.load(Ordering::SeqCst));
    let _ = panic::take_hook();
}

/// `odd_panics` of every third element once `i` is a multiple of 7.
fn odd_panics_at(i: u32) -> impl Fn(u32) -> u32 {
    move |k| if i % 7 == 0 && k % 3 == 2 { odd_panics(k | 1) } else { k }
}
