// Inline assembly that leaves through a `label` operand (asm goto), and the
// operands that name a symbol: `sym` with a function, a `#[track_caller]`
// function, a static, a thread-local, a name the assembler must quote, and
// `const` with an address. Output must match LLVM.
//
// x86-64 emits the blocks in place when it can and through an assembled
// wrapper otherwise (a symbol that is not an operand, every register taken,
// thread-locals);
// aarch64 always takes the wrapper for them
// (crates/rustc_codegen_forge/src/asm.rs, `exit_stubs`).
#![feature(asm_const_ptr, asm_goto_with_outputs, thread_local)]
#![allow(non_upper_case_globals, unused_assignments, unused_unsafe)]

use std::hint::black_box;

static WORDS: [u64; 4] = [11, 22, 33, 44];

#[unsafe(export_name = "forge-asm goto: quoted")]
static QUOTED: u64 = 0x51_0751;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[thread_local]
static mut PER_THREAD: u64 = 77;

extern "C" fn plain() -> u64 {
    111
}

// A pointer to it calls a shim that supplies the caller's location.
#[track_caller]
fn tracked() -> u64 {
    222 + u64::from(std::panic::Location::caller().line() == 0)
}

#[unsafe(no_mangle)]
static forge_asm_goto_two: i64 = 2;

#[unsafe(export_name = "forge-asm goto: quoted fn")]
extern "C" fn quoted() -> u64 {
    333
}

std::arch::global_asm!("/* {} {} {} */", const &raw const WORDS, sym plain, sym QUOTED);

#[cfg(target_arch = "x86_64")]
mod arch {
    use std::arch::asm;

    #[inline(never)]
    pub fn jump() -> bool {
        let mut taken = false;
        unsafe { asm!("jmp {}", label { taken = true }) };
        taken
    }

    #[inline(never)]
    pub fn no_instruction() -> bool {
        let mut taken = false;
        unsafe { asm!("/* {} */", label { taken = true }) };
        taken
    }

    /// Two labels and the fall-through: -1, 0 or 1.
    #[inline(never)]
    pub fn sign(x: i64) -> i64 {
        unsafe {
            asm!(
                "test {x}, {x}",
                "jz {zero}",
                "js {negative}",
                x = in(reg) x,
                zero = label { return 0 },
                negative = label { return -1 },
                options(nomem, nostack),
            );
        }
        1
    }

    #[inline(never)]
    pub fn sign_att(x: i64) -> i64 {
        unsafe {
            asm!(
                "testq {x}, {x}",
                "jz {zero}",
                "js {negative}",
                x = in(reg) x,
                zero = label { return 0 },
                negative = label { return -1 },
                options(att_syntax, nomem, nostack),
            );
        }
        1
    }

    /// The output is written on both ways out.
    #[inline(never)]
    pub fn next(x: u64) -> (u64, bool) {
        let y: u64;
        let mut big = false;
        unsafe {
            asm!(
                "lea {y}, [{x} + 1]",
                "cmp {x}, 10",
                "jae {big}",
                x = in(reg) x,
                y = out(reg) y,
                big = label { big = true },
                options(nomem, nostack),
            );
        }
        (y, big)
    }

    /// A label that leaves a loop.
    #[inline(never)]
    pub fn count_down(mut n: u64) -> u64 {
        let mut turns = 0;
        loop {
            turns += 1;
            unsafe { asm!("sub {n}, 1", "jz {done}", n = inout(reg) n, done = label { break }, options(nomem, nostack)) };
        }
        turns
    }

    #[inline(never)]
    pub fn never_falls_through(x: u64) -> u64 {
        let r;
        unsafe {
            asm!(
                "test {x}, 1",
                "jnz {odd}",
                "jmp {even}",
                x = in(reg) x,
                odd = label { r = 1 },
                even = label { r = 2 },
                options(noreturn, nomem, nostack),
            );
        }
        r
    }

    #[cfg(target_vendor = "apple")]
    macro_rules! two {
        () => {
            "_forge_asm_goto_two"
        };
    }
    #[cfg(not(target_vendor = "apple"))]
    macro_rules! two {
        () => {
            "forge_asm_goto_two"
        };
    }

    /// The template names a symbol itself, so the block is assembled out of
    /// line.
    #[inline(never)]
    pub fn sign_out_of_line(x: i64) -> i64 {
        let doubled: i64;
        unsafe {
            asm!(
                concat!("mov {d}, qword ptr [rip + ", two!(), "]"),
                "imul {d}, {x}",
                "test {x}, {x}",
                "jz {zero}",
                "js {negative}",
                x = in(reg) x,
                d = out(reg) doubled,
                zero = label { return 0 },
                negative = label { return -doubled },
                options(readonly, nostack),
            );
        }
        doubled
    }

    /// Every general register holds an operand: nothing is left to say which
    /// label was taken, except memory.
    #[inline(never)]
    pub fn every_register(x: u64) -> u64 {
        let (a, b): (u64, u64);
        unsafe {
            asm!(
                "mov rax, rdi",
                "add rax, {k}",
                "mov rcx, rax",
                "cmp rdi, 5",
                "ja {high}",
                k = in(reg) 1000u64,
                in("rdi") x,
                out("rax") a,
                out("rcx") b,
                out("rdx") _, out("rsi") _, out("r8") _, out("r9") _, out("r10") _, out("r11") _,
                out("r12") _, out("r13") _, out("r14") _, out("r15") _,
                high = label { return a + b + 1 },
                options(nomem, nostack),
            );
        }
        a + b
    }

    macro_rules! call {
        ($f:path) => {{
            let r: u64;
            unsafe { asm!("call {}", sym $f, out("rax") r, clobber_abi("C")) };
            r
        }};
    }

    #[inline(never)]
    pub fn calls() -> [u64; 3] {
        [call!(super::plain), call!(super::tracked), call!(super::quoted)]
    }

    #[inline(never)]
    pub fn addresses() -> [bool; 4] {
        let (by_sym, by_const, third, quoted): (*const u64, *const u64, *const u64, *const u64);
        unsafe {
            asm!("lea {}, [rip + {}]", out(reg) by_sym, sym super::WORDS, options(nomem, nostack));
            asm!("lea {}, [rip + {}]", out(reg) by_const, const &raw const super::WORDS, options(nomem, nostack));
            asm!("lea {}, [rip + {}]", out(reg) third, const (&raw const super::WORDS).cast::<u64>().add(2), options(nomem, nostack));
            asm!("lea {}, [rip + {}]", out(reg) quoted, sym super::QUOTED, options(nomem, nostack));
        }
        let words = (&raw const super::WORDS).cast::<u64>();
        [by_sym == words, by_const == words, unsafe { *third } == 33, quoted == &raw const super::QUOTED]
    }

    #[cfg(target_os = "linux")]
    #[inline(never)]
    pub fn thread_local() -> bool {
        let p: *const u64;
        unsafe {
            asm!(
                "mov {p}, qword ptr fs:[0]",
                "lea {p}, [{p} + {s}@tpoff]",
                p = out(reg) p,
                s = sym super::PER_THREAD,
                options(nostack),
            );
            p == &raw const super::PER_THREAD && *p == 77
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use std::arch::asm;

    #[inline(never)]
    pub fn jump() -> bool {
        let mut taken = false;
        unsafe { asm!("b {}", label { taken = true }) };
        taken
    }

    #[inline(never)]
    pub fn no_instruction() -> bool {
        let mut taken = false;
        unsafe { asm!("/* {} */", label { taken = true }) };
        taken
    }

    #[inline(never)]
    pub fn sign(x: i64) -> i64 {
        unsafe {
            asm!(
                "cbz {x}, {zero}",
                "tbnz {x}, #63, {negative}",
                x = in(reg) x,
                zero = label { return 0 },
                negative = label { return -1 },
                options(nomem, nostack),
            );
        }
        1
    }

    pub fn sign_att(x: i64) -> i64 {
        sign(x)
    }

    #[inline(never)]
    pub fn next(x: u64) -> (u64, bool) {
        let y: u64;
        let mut big = false;
        unsafe {
            asm!(
                "add {y}, {x}, #1",
                "cmp {x}, #10",
                "b.hs {big}",
                x = in(reg) x,
                y = out(reg) y,
                big = label { big = true },
                options(nomem, nostack),
            );
        }
        (y, big)
    }

    #[inline(never)]
    pub fn count_down(mut n: u64) -> u64 {
        let mut turns = 0;
        loop {
            turns += 1;
            unsafe { asm!("subs {n}, {n}, #1", "b.eq {done}", n = inout(reg) n, done = label { break }, options(nomem, nostack)) };
        }
        turns
    }

    #[inline(never)]
    pub fn never_falls_through(x: u64) -> u64 {
        let r;
        unsafe {
            asm!(
                "tbnz {x}, #0, {odd}",
                "b {even}",
                x = in(reg) x,
                odd = label { r = 1 },
                even = label { r = 2 },
                options(noreturn, nomem, nostack),
            );
        }
        r
    }

    #[inline(never)]
    pub fn sign_out_of_line(x: i64) -> i64 {
        let doubled: i64;
        unsafe {
            asm!(
                "add {d}, {x}, {x}",
                "cbz {x}, {zero}",
                "tbnz {x}, #63, {negative}",
                x = in(reg) x,
                d = out(reg) doubled,
                zero = label { return 0 },
                negative = label { return -doubled },
                options(nomem, nostack),
            );
        }
        doubled
    }

    /// x0 is an input and an output: the wrapper also returns in it which
    /// label the code took.
    #[inline(never)]
    pub fn every_register(x: u64) -> u64 {
        let (a, b): (u64, u64);
        unsafe {
            asm!(
                "add x0, x0, {k}",
                "mov x1, x0",
                "cmp x0, #1005",
                "b.hi {high}",
                k = in(reg) 1000u64,
                inout("x0") x => a,
                out("x1") b,
                out("x2") _, out("x3") _, out("x20") _, out("x21") _,
                high = label { return a + b + 1 },
                options(nomem, nostack),
            );
        }
        a + b
    }

    macro_rules! call {
        ($f:path) => {{
            let r: u64;
            unsafe { asm!("bl {}", sym $f, out("x0") r, clobber_abi("C")) };
            r
        }};
    }

    #[inline(never)]
    pub fn calls() -> [u64; 3] {
        [call!(super::plain), call!(super::tracked), call!(super::quoted)]
    }

    macro_rules! address {
        ($($operand:tt)+) => {{
            let p: *const u64;
            #[cfg(target_vendor = "apple")]
            unsafe { asm!("adrp {p}, {s}@PAGE", "add {p}, {p}, {s}@PAGEOFF", p = out(reg) p, s = $($operand)+, options(nomem, nostack)) };
            #[cfg(not(target_vendor = "apple"))]
            unsafe { asm!("adrp {p}, {s}", "add {p}, {p}, :lo12:{s}", p = out(reg) p, s = $($operand)+, options(nomem, nostack)) };
            p
        }};
    }

    #[inline(never)]
    pub fn addresses() -> [bool; 4] {
        let by_sym = address!(sym super::WORDS);
        let by_const = address!(const &raw const super::WORDS);
        let third = address!(const (&raw const super::WORDS).cast::<u64>().add(2));
        let quoted = address!(sym super::QUOTED);
        let words = (&raw const super::WORDS).cast::<u64>();
        [by_sym == words, by_const == words, unsafe { *third } == 33, quoted == &raw const super::QUOTED]
    }

    #[cfg(target_os = "linux")]
    #[inline(never)]
    pub fn thread_local() -> bool {
        let p: *const u64;
        unsafe {
            asm!(
                "mrs {p}, tpidr_el0",
                "add {p}, {p}, :tprel_hi12:{s}",
                "add {p}, {p}, :tprel_lo12_nc:{s}",
                p = out(reg) p,
                s = sym super::PER_THREAD,
                options(nostack),
            );
            p == &raw const super::PER_THREAD && *p == 77
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run() {
    println!("jump {} {}", arch::jump(), arch::no_instruction());
    for x in [-5i64, 0, 9, i64::MIN, i64::MAX] {
        let x = black_box(x);
        println!("sign {x} {} {} {}", arch::sign(x), arch::sign_att(x), arch::sign_out_of_line(x));
    }
    for x in [0u64, 9, 10, 11, u64::MAX - 1] {
        let x = black_box(x);
        println!("next {x} {:?} never_falls_through {}", arch::next(x), arch::never_falls_through(x));
    }
    for n in [1u64, 2, 100] {
        println!("count_down {n} {}", arch::count_down(black_box(n)));
    }
    for x in [0u64, 5, 6, 1 << 40] {
        println!("every_register {x} {}", arch::every_register(black_box(x)));
    }
    println!("calls {:?}", arch::calls());
    println!("addresses {:?} quoted {:#x}", arch::addresses(), black_box(QUOTED));
    #[cfg(target_os = "linux")]
    {
        println!("thread_local {}", arch::thread_local());
        println!("thread_local in a thread {}", std::thread::spawn(arch::thread_local).join().unwrap());
    }
}

fn main() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    run();
    black_box((plain(), tracked(), quoted(), &WORDS, forge_asm_goto_two));
}
