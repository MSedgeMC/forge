//! Differential fuzzing against the reference interpreter: random modules
//! from `forge_interp::progen` (floats, i128, memory, globals, calls,
//! indirect calls, recursion, imports) are compiled natively and every test
//! case runs in a forked child; the import log and results must match the
//! interpreter's.

mod common;

use forge::ir::*;
use forge_interp::{Val, progen};

/// Text for an i64-typed operand holding `v`'s bits (lo, hi) ...
fn val_ir(name: &str, v: &Val, out: &mut String) {
    let lo = v.bits as u64;
    let hi = (v.bits >> 64) as u64;
    match v.ty {
        Type::F32 => out.push_str(&format!("  {name} = fconst.f32 {:#x}\n", lo as u32)),
        Type::F64 => out.push_str(&format!("  {name} = fconst.f64 {lo:#x}\n")),
        Type::I128 => out.push_str(&format!(
            "  {name}l = iconst.i64 {}\n  {name}h = iconst.i64 {}\n  {name}a = uext.i128 {name}l\n  {name}b = uext.i128 {name}h\n  {name}s = iconst.i128 64\n  {name}c = ishl {name}b, {name}s\n  {name} = bor {name}a, {name}c\n",
            lo as i64, hi as i64
        )),
        t => out.push_str(&format!("  {name} = iconst.{t} {}\n", lo as i64)),
    }
}

/// Code reporting value `v` (of type `ty`) through `@rep(kind, lo, hi)`.
fn report_ir(v: &str, ty: Type, k: usize, out: &mut String) {
    let (kind, lo, hi) = match ty {
        Type::I64 => (0, v.to_string(), format!("z{k}")),
        Type::I8 | Type::I16 | Type::I32 => {
            out.push_str(&format!("  e{k} = uext.i64 {v}\n"));
            (0, format!("e{k}"), format!("z{k}"))
        }
        Type::I128 => {
            out.push_str(&format!("  l{k} = trunc.i64 {v}\n  s{k} = iconst.i128 64\n  t{k} = ushr {v}, s{k}\n  h{k} = trunc.i64 t{k}\n"));
            (1, format!("l{k}"), format!("h{k}"))
        }
        Type::F32 => {
            out.push_str(&format!("  b{k} = bitcast.i32 {v}\n  e{k} = uext.i64 b{k}\n"));
            (2, format!("e{k}"), format!("z{k}"))
        }
        Type::F64 => {
            out.push_str(&format!("  e{k} = bitcast.i64 {v}\n"));
            (3, format!("e{k}"), format!("z{k}"))
        }
        Type::F16 | Type::V128 | Type::V256 | Type::V512 => {
            unreachable!("progen does not generate f16 or vector values")
        }
    };
    out.push_str(&format!("  z{k} = iconst.i64 0\n  kk{k} = iconst.i64 {kind}\n  call @rep(kk{k}, {lo}, {hi})\n"));
}

fn expected(o: &forge_interp::Outcome) -> Option<String> {
    let mut s = String::new();
    for e in &o.log {
        match e.name.as_str() {
            "sink_mem" => {
                s += &format!("L sink_mem {:x}", e.args[0].bits as u64);
                for b in &e.mem {
                    s += &format!(" {b:02x}");
                }
                s += "\n";
            }
            "clobber" => s += &format!("L clobber {:x}\n", e.args[0].bits as u64),
            name => {
                s += &format!("L {name}");
                for a in &e.args {
                    s += &format!(" {:x}", a.bits as u64);
                }
                s += "\n";
            }
        }
    }
    match &o.result {
        Ok(vals) => {
            for v in vals {
                let kind = match v.ty {
                    Type::I128 => 1,
                    Type::F32 => 2,
                    Type::F64 => 3,
                    _ => 0,
                };
                s += &format!("R {kind} {:x} {:x}\n", v.bits as u64, (v.bits >> 64) as u64);
            }
        }
        Err(t) if t.is_ub() => return None,
        Err(forge_interp::Trap::User(_)) | Err(forge_interp::Trap::Abort) => s += "T\n",
        Err(_) => return None,
    }
    Some(s)
}

const DRIVER_HEAD: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static uint64_t counter;
static uint64_t next_val(void) { counter++; uint64_t x = counter * 0x9E3779B97F4A7C15ull; return (x << 17) | (x >> 47); }
void sink(int64_t v) { printf("L sink %llx\n", (unsigned long long)v); }
void sink_mem(uint8_t *p, int64_t n) { printf("L sink_mem %llx", (unsigned long long)n); for (int64_t i = 0; i < n; i++) printf(" %02x", p[i]); printf("\n"); }
void clobber(uint8_t *p, int64_t n) { counter++; for (int64_t i = 0; i < n; i++) p[i] = (uint8_t)(counter * 31 + (uint64_t)i * 7); printf("L clobber %llx\n", (unsigned long long)n); }
void panic_bounds(int64_t a, int64_t b) { printf("L panic_bounds %llx %llx\n", (unsigned long long)a, (unsigned long long)b); }
int64_t ext_val(int64_t a) { printf("L ext_val %llx\n", (unsigned long long)a); return (int64_t)next_val(); }
void rep(int64_t kind, int64_t lo, int64_t hi) { printf("R %lld %llx %llx\n", (long long)kind, (unsigned long long)lo, (unsigned long long)hi); }
"#;

fn run_seed(seed: u64, opt: forge::OptLevel) -> usize {
    run_seed_with(seed, opt, false)
}

fn run_seed_with(seed: u64, opt: forge::OptLevel, scopes: bool) -> usize {
    let mut cfg = progen::GenConfig { scopes, ..Default::default() };
    if std::env::var_os("FORGE_PROGEN_BIG").is_some() || seed % 10 == 9 {
        cfg.funcs = 5;
        cfg.stmts = 90;
        cfg.max_nest = 4;
    }
    let tp = progen::generate(seed, &cfg);
    let mut ir = forge::ir::print::module_to_string(&tp.module);
    ir += "decl @rep(i64, i64, i64) import\n";
    let mut cases = Vec::new();
    for (ci, (fid, args)) in tp.cases.iter().enumerate() {
        forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
        let o = forge_interp::run_outcome(&tp.module, *fid, args, 2_000_000);
        let Some(exp) = expected(&o) else { continue };
        let decl = tp.module.decls.func(*fid);
        let mut w = format!("func @case{ci}() export {{\nblock0:\n");
        let mut names = Vec::new();
        for (k, a) in args.iter().enumerate() {
            let n = format!("a{k}");
            val_ir(&n, a, &mut w);
            names.push(n);
        }
        let rets: Vec<String> = (0..decl.sig.returns.len()).map(|k| format!("r{k}")).collect();
        if rets.is_empty() {
            w += &format!("  call @{}({})\n", decl.name, names.join(", "));
        } else {
            w += &format!("  {} = call @{}({})\n", rets.join(", "), decl.name, names.join(", "));
        }
        for (k, r) in decl.sig.returns.iter().enumerate() {
            report_ir(&rets[k], r.ty, k, &mut w);
        }
        w += "  return\n}\n";
        ir += &w;
        cases.push((ci, exp));
    }
    if cases.is_empty() {
        return 0;
    }
    if std::env::var_os("FORGE_PROGEN_TRACE").is_some() {
        eprintln!("progen seed {seed} {opt:?}");
    }
    if let Some(dir) = std::env::var_os("FORGE_PROGEN_DUMP") {
        std::fs::write(std::path::Path::new(&dir).join(format!("progen{seed}.fir")), &ir).unwrap();
    }
    let mut c = String::from(DRIVER_HEAD);
    for (ci, _) in &cases {
        c += &format!("void case{ci}(void);\n");
    }
    // Each case must start with fresh globals, including on platforms
    // without fork. Link once and dispatch a case by command-line index.
    if common::test_triple().contains("-windows-") || std::env::var_os("FORGE_PROGEN_NO_FORK").is_some() {
        c += r#"
#ifdef _WIN32
#include <windows.h>
static LONG WINAPI trap(EXCEPTION_POINTERS *e) {
    DWORD code = e->ExceptionRecord->ExceptionCode;
    if (code != EXCEPTION_BREAKPOINT && code != EXCEPTION_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    puts("T");
    ExitProcess(0);
}
#else
#include <signal.h>
#include <unistd.h>
static void trap(int signo) { write(1, "T\n", 2); _exit(0); }
#endif
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    setvbuf(stdout, NULL, _IONBF, 0);
#ifdef _WIN32
    if (!AddVectoredExceptionHandler(1, trap)) return 3;
#else
    signal(SIGILL, trap); signal(SIGTRAP, trap);
#endif
    switch (atoi(argv[1])) {
"#;
        for (ci, _) in &cases {
            c += &format!("case {ci}: case{ci}(); return 0;\n");
        }
        c += "default: return 2;\n} }\n";
        let driver = common::build_driver(&format!("progen{seed}"), &ir, &c, opt, "c");
        for (ci, expected) in &cases {
            let got = driver.run(&[&ci.to_string()]);
            assert!(same_output(expected, &got), "seed {seed} opt {opt:?} case {ci}: expected {expected:?}, got {got:?}");
        }
        return cases.len();
    }
    c += "#include <unistd.h>\n#include <sys/wait.h>\n#include <signal.h>\n";
    c += "int main(void) {\n  setvbuf(stdout, NULL, _IONBF, 0);\n";
    for (ci, _) in &cases {
        c += &format!(
            "  printf(\"C {ci}\\n\");\n  {{ pid_t p = fork(); if (p == 0) {{ counter = 0; case{ci}(); fflush(stdout); _exit(0); }} int st; waitpid(p, &st, 0); if (WIFSIGNALED(st)) printf(WTERMSIG(st) == SIGTRAP || WTERMSIG(st) == SIGILL ? \"T\\n\" : \"CRASH %d\\n\", WTERMSIG(st)); }}\n"
        );
    }
    c += "  return 0;\n}\n";
    let out = common::run_opt(&format!("progen{seed}"), &ir, &c, opt);
    // Split native output per case.
    let mut got: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
    let mut cur = None;
    for line in out.lines() {
        if let Some(n) = line.strip_prefix("C ") {
            cur = Some(n.parse::<usize>().unwrap());
            got.insert(cur.unwrap(), String::new());
        } else if let Some(k) = cur {
            let e = got.get_mut(&k).unwrap();
            e.push_str(line);
            e.push('\n');
        }
    }
    for (ci, exp) in &cases {
        let g = got.get(ci).cloned().unwrap_or_default();
        if !same_output(exp, &g) {
            let (fid, args) = &tp.cases[*ci];
            panic!(
                "seed {seed} opt {opt:?} case {ci} (@{} args {:?}):\nexpected:\n{exp}got:\n{g}\nmodule:\n{}",
                tp.module.decls.func(*fid).name,
                args,
                forge::ir::print::module_to_string(&tp.module)
            );
        }
    }
    cases.len()
}

/// Line-by-line comparison; float results compare NaN-insensitively.
fn same_output(exp: &str, got: &str) -> bool {
    let (e, g): (Vec<&str>, Vec<&str>) = (exp.lines().collect(), got.lines().collect());
    if e.len() != g.len() {
        return false;
    }
    e.iter().zip(&g).all(|(a, b)| {
        if a == b {
            return true;
        }
        let pa: Vec<&str> = a.split(' ').collect();
        let pb: Vec<&str> = b.split(' ').collect();
        if pa.len() == 4 && pb.len() == 4 && pa[0] == "R" && pa[1] == pb[1] {
            let (x, y) = (u64::from_str_radix(pa[2], 16).unwrap_or(0), u64::from_str_radix(pb[2], 16).unwrap_or(1));
            return match pa[1] {
                "2" => f32::from_bits(x as u32).is_nan() && f32::from_bits(y as u32).is_nan(),
                "3" => f64::from_bits(x).is_nan() && f64::from_bits(y).is_nan(),
                _ => false,
            };
        }
        false
    })
}

/// First seed (`FORGE_PROGEN_START`, default 0; O2 adds 1000).
fn start() -> u64 {
    std::env::var("FORGE_PROGEN_START").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

#[test]
fn progen_differential_o0() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_PROGEN_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let mut total = 0;
    for seed in start()..start() + n {
        total += run_seed(seed, forge::OptLevel::O0);
    }
    eprintln!("{total} cases matched");
}

#[test]
fn progen_differential_o2() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_PROGEN_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut total = 0;
    for seed in 1000 + start()..1000 + start() + n {
        total += run_seed(seed, forge::OptLevel::O2);
    }
    eprintln!("{total} cases matched");
}

/// The other two levels: O1 on the first half of the seeds, O3 on the
/// second (`FORGE_PROGEN_SEEDS`, default 10, from 2000 + `FORGE_PROGEN_START`).
/// Slots live in scopes (lifetime markers), and the code generators give
/// slots of disjoint scopes the same place in the frame.
#[test]
fn progen_differential_scoped() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_PROGEN_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut total = 0;
    for seed in 3000 + start()..3000 + start() + n {
        for level in [forge::OptLevel::O1, forge::OptLevel::O3] {
            total += run_seed_with(seed, level, true);
        }
    }
    eprintln!("{total} cases matched");
}

#[test]
fn progen_differential_o1_o3() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_PROGEN_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut total = 0;
    for seed in 2000 + start()..2000 + start() + n {
        let level = if seed - 2000 - start() < n / 2 { forge::OptLevel::O1 } else { forge::OptLevel::O3 };
        total += run_seed(seed, level);
    }
    eprintln!("{total} cases matched");
}

/// The NaN an invalid operation makes is the target's: sign clear on
/// AArch64, set on x86 (progen seed 95109 on x86_64: `copysign(inf, inf /
/// inf)` is `-inf` there, and the reference said `+inf`). Neither the
/// constant folder (host arithmetic) nor the reference interpreter may
/// decide it for another target.
#[test]
fn nan_of_an_invalid_operation_is_the_targets() {
    require_cc!();
    let ir = r#"
func @inv(f64, f64) -> i64 export {
block0(v0: f64, v1: f64):
  v2 = fdiv v0, v1
  v3 = fcopysign v0, v2
  v4 = bitcast.i64 v3
  v5 = fsub v0, v0
  v6 = fmul v5, v1
  v7 = bitcast.i64 v6
  v8 = iconst.i64 63
  v9 = ushr v7, v8
  v10 = iadd v4, v9
  return v10
}
func @invf(f32) -> i32 export {
block0(v0: f32):
  v1 = sqrt.f32 v0
  v2 = fconst.f32 0x3f800000
  v3 = fcopysign v2, v1
  v4 = bitcast.i32 v3
  return v4
}
func @folded() -> i64 export {
block0:
  v0 = fconst.f64 0x7ff0000000000000
  v1 = fdiv v0, v0
  v2 = fcopysign v0, v1
  v3 = bitcast.i64 v2
  v4 = fconst.f64 0xbff0000000000000
  v5 = sqrt.f64 v4
  v6 = fconst.f64 0x0
  v7 = fmul v0, v6
  v8 = fadd v5, v7
  v9 = bitcast.i64 v8
  v10 = iconst.i64 63
  v11 = ushr v9, v10
  v12 = iadd v3, v11
  return v12
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <math.h>
uint64_t inv(double, double);
uint32_t invf(float);
uint64_t folded(void);
int main(void) {
  volatile double inf = INFINITY;
  volatile float m1 = -1.0f;
  printf("%llx %x %llx\n", (unsigned long long)inv(inf, inf), invf(m1), (unsigned long long)folded());
  return 0;
}
"#;
    let x86 = common::test_triple().starts_with("x86_64");
    let want = if x86 { "fff0000000000001 bf800000 fff0000000000001\n" } else { "7ff0000000000000 3f800000 7ff0000000000000\n" };
    assert_eq!(common::run("nansign0", ir, c), want);
    assert_eq!(common::run_opt("nansign2", ir, c, forge::OptLevel::O2), want);
    // The reference agrees.
    forge_interp::eval::set_x86_nans(x86);
    let inf = f64::INFINITY.to_bits() as u128;
    let nan = forge_interp::eval::binary(forge::ir::BinaryOp::Fdiv, forge::ir::Type::F64, inf, inf).ok().unwrap();
    assert_eq!(nan >> 63 == 1, x86);
}

/// `fmin`/`fmax` of two NaNs is the first one, on both targets and in the
/// scalar form as in the vector one (progen seed 7732180 on x86_64 at O0:
/// `vreduce_fmin.f32x4` of four NaNs folds the lanes with the scalar
/// operation, which returned the second NaN, of the other sign, and
/// `fcopysign` read it).
#[test]
fn fmin_of_two_nans_is_the_first() {
    require_cc!();
    let ir = r#"
func @min2(f64, f64) -> i64 export {
block0(v0: f64, v1: f64):
  v2 = fmin v0, v1
  v3 = bitcast.i64 v2
  return v3
}
func @max2(f32, f32) -> i32 export {
block0(v0: f32, v1: f32):
  v2 = fmax v0, v1
  v3 = bitcast.i32 v2
  return v3
}
func @redmin(i64) -> i32 export {
block0(v0: i64):
  v1 = load.v128 notrap aligned v0
  v2 = vreduce_fmin.f32x4 v1
  v3 = bitcast.i32 v2
  return v3
}
func @redmax(i64) -> i64 export {
block0(v0: i64):
  v1 = load.v128 notrap aligned v0
  v2 = vreduce_fmax.f64x2 v1
  v3 = bitcast.i64 v2
  return v3
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
uint64_t min2(double, double), redmax(void *);
uint32_t max2(float, float), redmin(void *);
static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static float f(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
int main(void) {
  volatile uint64_t p = 0x7ff8000000000001ull, q = 0xfff8000000000002ull;
  volatile uint32_t pf = 0x7fc00001u, qf = 0xffc00002u;
  volatile double one = 1.0;
  _Alignas(16) uint64_t vq[2] = {q, p};
  _Alignas(16) uint32_t wr[4] = {qf, pf, qf, pf};
  printf("%llx %llx %x %x\n", (unsigned long long)min2(d(p), d(q)), (unsigned long long)min2(d(q), d(p)), max2(f(pf), f(qf)), max2(f(qf), f(pf)));
  printf("%llx %llx %x %x\n", (unsigned long long)min2(d(p), one), (unsigned long long)min2(one, d(q)), max2(f(pf), 1.0f), max2(1.0f, f(qf)));
  printf("%x %llx\n", redmin(wr), (unsigned long long)redmax(vq));
  return 0;
}
"#;
    // A NaN and a number: the number.
    let want = "7ff8000000000001 fff8000000000002 7fc00001 ffc00002\n\
                3ff0000000000000 3ff0000000000000 3f800000 3f800000\n\
                ffc00002 fff8000000000002\n";
    assert_eq!(common::run("nanmin0", ir, c), want);
    assert_eq!(common::run_opt("nanmin2", ir, c, forge::OptLevel::O2), want);
    // The reference agrees.
    use forge::ir::{BinaryOp, Type};
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let (p, q) = (0x7ff8_0000_0000_0001u128, 0xfff8_0000_0000_0002u128);
    for op in [BinaryOp::Fmin, BinaryOp::Fmax] {
        assert_eq!(forge_interp::eval::binary(op, Type::F64, q, p).ok().unwrap(), q, "{op:?}");
        assert_eq!(forge_interp::eval::binary(op, Type::F64, p, q).ok().unwrap(), p, "{op:?}");
    }
}

/// ... and quieted when it is a signaling one, as `fminnm` and the
/// reference have it: the x86 forms copied the first operand as it was.
/// A signaling NaN next to a number is ignored like a quiet one.
#[test]
fn fmin_of_two_nans_is_quiet() {
    require_cc!();
    let ir = r#"
func @min2(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = bitcast.f64 v0
  v3 = bitcast.f64 v1
  v4 = fmin v2, v3
  v5 = bitcast.i64 v4
  return v5
}
func @max2f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = bitcast.f32 v0
  v3 = bitcast.f32 v1
  v4 = fmax v2, v3
  v5 = bitcast.i32 v4
  return v5
}
func @vmin(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfmin.f64x2 v2, v3
  v5 = extractlane.i64x2 v4, 1
  return v5
}
func @vmaxf(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfmax.f32x4 v2, v3
  v5 = extractlane.i32x4 v4, 2
  return v5
}
func @red(i64) -> i64 export {
block0(v0: i64):
  v1 = load.v128 notrap aligned v0
  v2 = vreduce_fmin.f64x2 v1
  v3 = bitcast.i64 v2
  return v3
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
uint64_t min2(uint64_t, uint64_t), vmin(void *, void *), red(void *);
uint32_t max2f(uint32_t, uint32_t), vmaxf(void *, void *);
int main(void) {
  volatile uint64_t s = 0x7ff0000000000001ull, q = 0xfff8000000000002ull, one = 0x3ff0000000000000ull, mz = 0x8000000000000000ull;
  volatile uint32_t sf = 0x7f800001u, qf = 0xffc00002u, onef = 0x3f800000u;
  _Alignas(16) uint64_t vs[2] = {s, s}, vq[2] = {q, q}, v1[2] = {one, one}, vz[2] = {mz, mz}, v0[2] = {0, 0};
  _Alignas(16) uint32_t ws[4] = {sf, sf, sf, sf}, wq[4] = {qf, qf, qf, qf}, w1[4] = {onef, onef, onef, onef};
  printf("%llx %llx %llx %llx\n", (unsigned long long)min2(s, q), (unsigned long long)min2(q, s), (unsigned long long)min2(s, one), (unsigned long long)min2(one, s));
  printf("%x %x %x %x\n", max2f(sf, qf), max2f(qf, sf), max2f(sf, onef), max2f(onef, sf));
  printf("%llx %llx %llx %llx\n", (unsigned long long)vmin(vs, vq), (unsigned long long)vmin(vq, vs), (unsigned long long)vmin(vs, v1), (unsigned long long)vmin(v1, vs));
  printf("%x %x %x %x\n", vmaxf(ws, wq), vmaxf(wq, ws), vmaxf(ws, w1), vmaxf(w1, ws));
  printf("%llx %llx %llx %llx\n", (unsigned long long)vmin(vz, v0), (unsigned long long)vmin(v0, vz), (unsigned long long)min2(mz, s), (unsigned long long)min2(s, mz));
  vq[0] = s;
  v1[1] = s;
  printf("%llx %llx %llx\n", (unsigned long long)red(vs), (unsigned long long)red(vq), (unsigned long long)red(v1));
  return 0;
}
"#;
    let want = "7ff8000000000001 fff8000000000002 3ff0000000000000 3ff0000000000000\n\
                7fc00001 ffc00002 3f800000 3f800000\n\
                7ff8000000000001 fff8000000000002 3ff0000000000000 3ff0000000000000\n\
                7fc00001 ffc00002 3f800000 3f800000\n\
                8000000000000000 8000000000000000 8000000000000000 8000000000000000\n\
                7ff8000000000001 7ff8000000000001 3ff0000000000000\n";
    assert_eq!(common::run("nanquiet0", ir, c), want);
    assert_eq!(common::run_opt("nanquiet2", ir, c, forge::OptLevel::O2), want);
    // The reference agrees.
    use forge::ir::{BinaryOp, Type};
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let (s, q, one) = (0x7ff0_0000_0000_0001u128, 0xfff8_0000_0000_0002u128, 0x3ff0_0000_0000_0000u128);
    for op in [BinaryOp::Fmin, BinaryOp::Fmax] {
        let e = |x, y| forge_interp::eval::binary(op, Type::F64, x, y).ok().unwrap();
        assert_eq!([e(s, q), e(q, s), e(s, one), e(one, s)], [s | 1 << 51, q, one, one], "{op:?}");
    }
}

/// A float add or multiply of two NaNs is the first one, on both targets
/// (x86: the destination of the two-address instruction; AArch64: the
/// first of two quiet NaNs), and its sign and payload are observable. The
/// x86 backend may therefore not commute the operands to spare a move when
/// the result takes the register of the second one (progen seeds 7741045,
/// `fadd`, and 7770135 and 201105, `vfadd`, on x86_64 at O0).
#[test]
fn float_add_of_two_nans_is_the_first() {
    require_cc!();
    let mut ir = String::new();
    for (name, ty, op, ity, nan) in [
        ("add_r", "f64", "fadd", "i64", "0x7ff8000000000001"),
        ("mul_r", "f64", "fmul", "i64", "0x7ff8000000000001"),
        ("addf_r", "f32", "fadd", "i32", "0x7fc00001"),
        ("mulf_r", "f32", "fmul", "i32", "0x7fc00001"),
    ] {
        // `q op (p / q)` = `q op p`, with `q` live after it and `p` not.
        ir += &format!(
            "func @{name}({ty}, i64) -> {ity} export {{
block0(v0: {ty}, v9: i64):
  v1 = fconst.{ty} {nan}
  v2 = fdiv v1, v0
  v3 = {op} v0, v2
  store notrap aligned v0, v9
  v4 = bitcast.{ity} v3
  return v4
}}
"
        );
    }
    // `q op p` again: `q` (v3) is live after it and `p` is not.
    ir += r#"
func @vadd_r(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfadd.f64x2 v3, v2
  v5 = vfmul.f64x2 v3, v4
  store notrap aligned v3, v0
  v7 = extractlane.i64x2 v5, 1
  return v7
}
func @vaddf_r(i64, i64) -> i32 export {
block0(v0: i64, v1: i64):
  v2 = load.v128 notrap aligned v0
  v3 = load.v128 notrap aligned v1
  v4 = vfmul.f32x4 v3, v2
  v5 = vfadd.f32x4 v3, v4
  store notrap aligned v3, v0
  v6 = extractlane.i32x4 v5, 2
  return v6
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
uint64_t add_r(double, void *), mul_r(double, void *), vadd_r(void *, void *);
uint32_t addf_r(float, void *), mulf_r(float, void *), vaddf_r(void *, void *);
static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static float f(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
int main(void) {
  volatile uint64_t p = 0x7ff8000000000001ull, q = 0xfff8000000000002ull;
  volatile uint32_t pf = 0x7fc00001u, qf = 0xffc00002u;
  _Alignas(16) uint64_t vp[2] = {p, p}, vq[2] = {q, q};
  _Alignas(16) uint32_t wp[4] = {pf, pf, pf, pf}, wq[4] = {qf, qf, qf, qf};
  uint64_t o[1];
  printf("%llx %llx %x %x\n", (unsigned long long)add_r(d(q), o), (unsigned long long)mul_r(d(q), o), addf_r(f(qf), o), mulf_r(f(qf), o));
  printf("%llx %x\n", (unsigned long long)vadd_r(vp, vq), vaddf_r(wp, wq));
  return 0;
}
"#;
    let want = "fff8000000000002 fff8000000000002 ffc00002 ffc00002\nfff8000000000002 ffc00002\n";
    assert_eq!(common::run("nanadd0", &ir, c), want);
    assert_eq!(common::run_opt("nanadd2", &ir, c, forge::OptLevel::O2), want);
    // The reference agrees.
    use forge::ir::{BinaryOp, Type};
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    let (p, q) = (0x7ff8_0000_0000_0001u128, 0xfff8_0000_0000_0002u128);
    for op in [BinaryOp::Fadd, BinaryOp::Fmul] {
        assert_eq!(forge_interp::eval::binary(op, Type::F64, q, p).ok().unwrap(), q, "{op:?}");
        assert_eq!(forge_interp::eval::binary(op, Type::F64, p, q).ok().unwrap(), p, "{op:?}");
    }
}

/// Every float operation, scalar, vector and reduction, on every pairing
/// of quiet and signaling NaNs of either sign, numbers, zeros and
/// infinities gives the bits the reference gives, at O0 and O2: which NaN
/// an operation returns, with which sign and quiet bit, is observable, and
/// the three x86 bugs above each showed here.
#[test]
fn nan_operands_match_the_reference() {
    require_cc!();
    let mut ir = String::new();
    let mut names: Vec<String> = Vec::new();
    for op in ["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"] {
        ir += &format!("func @s64_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = bitcast.f64 v0\n  v3 = bitcast.f64 v1\n  v4 = {op} v2, v3\n  v5 = bitcast.i64 v4\n  return v5\n}}\n");
        names.push(format!("s64_{op}"));
        // The first operand stays live and the second does not: the
        // result may take the register of the second.
        ir += &format!("func @l64_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = bitcast.f64 v0\n  v3 = bitcast.f64 v1\n  v6 = fneg.f64 v3\n  v7 = fneg.f64 v6\n  v4 = {op} v2, v7\n  v8 = bitcast.i64 v2\n  v5 = bitcast.i64 v4\n  v9 = bxor v5, v8\n  v10 = bxor v9, v0\n  return v10\n}}\n");
        names.push(format!("l64_{op}"));
        ir += &format!("func @s32_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v6 = trunc.i32 v0\n  v7 = trunc.i32 v1\n  v2 = bitcast.f32 v6\n  v3 = bitcast.f32 v7\n  v4 = {op} v2, v3\n  v5 = bitcast.i32 v4\n  v8 = uext.i64 v5\n  return v8\n}}\n");
        names.push(format!("s32_{op}"));
        ir += &format!("func @v64_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = splat.i64x2 v0\n  v3 = splat.i64x2 v1\n  v4 = v{op}.f64x2 v2, v3\n  v5 = extractlane.i64x2 v4, 1\n  return v5\n}}\n");
        names.push(format!("v64_{op}"));
        ir += &format!("func @w64_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = splat.i64x2 v0\n  v3 = splat.i64x2 v1\n  v4 = v{op}.f64x2 v2, v3\n  v6 = v{op}.f64x2 v2, v4\n  v7 = v{op}.f64x2 v4, v6\n  v5 = extractlane.i64x2 v7, 0\n  return v5\n}}\n");
        names.push(format!("w64_{op}"));
        ir += &format!("func @v32_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v6 = trunc.i32 v0\n  v7 = trunc.i32 v1\n  v2 = splat.i32x4 v6\n  v3 = splat.i32x4 v7\n  v4 = v{op}.f32x4 v2, v3\n  v5 = extractlane.i32x4 v4, 2\n  v8 = uext.i64 v5\n  return v8\n}}\n");
        names.push(format!("v32_{op}"));
    }
    for op in ["fadd", "fmin", "fmax"] {
        ir += &format!("func @r64_{op}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = splat.i64x2 v0\n  v3 = insertlane.i64x2 v2, v1, 1\n  v4 = vreduce_{op}.f64x2 v3\n  v5 = bitcast.i64 v4\n  return v5\n}}\n");
        names.push(format!("r64_{op}"));
    }
    // zip1 + zip2 of one pair: `haddpd` on x86.
    ir += "func @hadd(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = splat.i64x2 v0\n  v3 = insertlane.i64x2 v2, v1, 1\n  v6 = bnot.i64 v1\n  v7 = splat.i64x2 v6\n  v8 = shuffle v3, v7, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]\n  v9 = shuffle v3, v7, [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]\n  v4 = vfadd.f64x2 v8, v9\n  v5 = extractlane.i64x2 v4, 0\n  return v5\n}\n";
    names.push("hadd".into());
    for (n, body) in [
        ("sqrt64", "  v2 = bitcast.f64 v0\n  v3 = sqrt.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n"),
        ("dem", "  v2 = bitcast.f64 v0\n  v3 = fdemote.f32 v2\n  v4 = bitcast.i32 v3\n  v5 = uext.i64 v4\n  return v5\n"),
        ("pro", "  v6 = trunc.i32 v0\n  v2 = bitcast.f32 v6\n  v3 = fpromote.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n"),
        ("flo", "  v2 = bitcast.f64 v0\n  v3 = floor.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n"),
        ("near", "  v2 = bitcast.f64 v0\n  v3 = nearest.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n"),
        ("rnd", "  v2 = bitcast.f64 v0\n  v3 = round.f64 v2\n  v4 = bitcast.i64 v3\n  return v4\n"),
        ("vsqrt", "  v2 = splat.i64x2 v0\n  v3 = vsqrt.f64x2 v2\n  v4 = extractlane.i64x2 v3, 1\n  return v4\n"),
    ] {
        ir += &format!("func @{n}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n{body}}}\n");
        names.push(n.into());
    }
    let tab: [u64; 11] = [
        0x7ff8000000000001, 0xfff8000000000002, 0x7ff0000000000001, 0xfff0000000000003, 0x3ff0000000000000, 0x8000000000000000, 0,
        0x7ff0000000000000, 0xfff0000000000000, 0x7fc00001_ffc00002, 0x7f800001_ff800003,
    ];
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for n in &names {
        c += &format!("uint64_t {n}(uint64_t, uint64_t);\n");
    }
    c += &format!("static volatile uint64_t tab[] = {{{}}};\n", tab.iter().map(|x| format!("{x}ull")).collect::<Vec<_>>().join(", "));
    c += "int main(void) {\n";
    for n in &names {
        c += &format!("  for (int i = 0; i < 11; i++) for (int j = 0; j < 11; j++) printf(\"{n} %d %d %llx\\n\", i, j, (unsigned long long){n}(tab[i], tab[j]));\n");
    }
    c += "  return 0;\n}\n";
    let m = forge::ir::parse::parse_module(&ir).unwrap();
    forge_interp::eval::set_x86_nans(common::test_triple().starts_with("x86_64"));
    for (lvl, opt) in [("O0", forge::OptLevel::O0), ("O2", forge::OptLevel::O2)] {
        let out = common::run_opt(&format!("nanops{lvl}"), &ir, &c, opt);
        assert_eq!(out.lines().count(), names.len() * tab.len() * tab.len());
        let mut bad = Vec::new();
        for line in out.lines() {
            let p: Vec<&str> = line.split(' ').collect();
            let (i, j): (usize, usize) = (p[1].parse().unwrap(), p[2].parse().unwrap());
            let got = u64::from_str_radix(p[3], 16).unwrap();
            let fid = m.decls.func_by_name(p[0]).unwrap();
            let args = [forge_interp::Val::u64(tab[i]), forge_interp::Val::u64(tab[j])];
            let want = forge_interp::run_outcome(&m, fid, &args, 100_000).result.unwrap()[0].as_u64();
            if got != want {
                bad.push(format!("{lvl} {}({:x}, {:x}): native {got:x}, reference {want:x}", p[0], tab[i], tab[j]));
            }
        }
        assert!(bad.is_empty(), "{} results differ from the reference:\n{}", bad.len(), bad[..bad.len().min(40)].join("\n"));
    }
}
