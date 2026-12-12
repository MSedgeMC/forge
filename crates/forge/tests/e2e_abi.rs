//! Calling-convention tests against clang-compiled C (Apple arm64 ABI).

mod common;

/// IR body computing sum(ext(arg_k) * (k+1)) over a mixed signature.
/// Signature: (i64, i32, i8 sext, i16 zext, f64, f32, i64, i8 zext, i64, i64,
///             f64, i32, i16 sext, f32, i8 sext, i64, f64, f64, f64, f64, f64,
///             f64, f64, f32, i32)
const SIG: &str = "(i64, i32, i8 sext, i16 zext, f64, f32, i64, i8 zext, i64, i64, f64, i32, i16 sext, f32, i8 sext, i64, f64, f64, f64, f64, f64, f64, f64, f32, i32) -> i64";
const TYS: &[(&str, &str)] = &[
    ("i64", "s"),
    ("i32", "s"),
    ("i8", "s"),
    ("i16", "u"),
    ("f64", "f"),
    ("f32", "f"),
    ("i64", "s"),
    ("i8", "u"),
    ("i64", "s"),
    ("i64", "s"),
    ("f64", "f"),
    ("i32", "s"),
    ("i16", "s"),
    ("f32", "f"),
    ("i8", "s"),
    ("i64", "s"),
    ("f64", "f"),
    ("f64", "f"),
    ("f64", "f"),
    ("f64", "f"),
    ("f64", "f"),
    ("f64", "f"),
    ("f64", "f"),
    ("f32", "f"),
    ("i32", "s"),
];
const CTYS: &[&str] = &[
    "int64_t", "int32_t", "int8_t", "uint16_t", "double", "float", "int64_t", "uint8_t", "int64_t", "int64_t", "double",
    "int32_t", "int16_t", "float", "int8_t", "int64_t", "double", "double", "double", "double", "double", "double",
    "double", "float", "int32_t",
];

fn weighted_sum_body(params: &[String]) -> String {
    let mut s = String::from("  acc0 = iconst.i64 0\n");
    for (k, ((ty, kind), p)) in TYS.iter().zip(params).enumerate() {
        let x = match (*ty, *kind) {
            ("i64", _) => p.clone(),
            (_, "s") => {
                s += &format!("  e{k} = sext.i64 {p}\n");
                format!("e{k}")
            }
            (_, "u") => {
                s += &format!("  e{k} = uext.i64 {p}\n");
                format!("e{k}")
            }
            _ => {
                s += &format!("  e{k} = ftos_sat.i64 {p}\n");
                format!("e{k}")
            }
        };
        s += &format!("  w{k} = iconst.i64 {}\n  m{k} = imul {x}, w{k}\n  acc{} = iadd acc{k}, m{k}\n", k + 1, k + 1);
    }
    s
}

fn c_weighted(name: &str) -> String {
    let mut s = format!("int64_t {name}(");
    for (k, t) in CTYS.iter().enumerate() {
        if k > 0 {
            s += ", ";
        }
        s += &format!("{t} a{k}");
    }
    s += ") {\n  int64_t acc = 0;\n";
    for k in 0..CTYS.len() {
        // (float -> int64 truncation matches the IR's ftos_sat for these values)
        s += &format!("  acc += (int64_t)a{k} * {};\n", k + 1);
    }
    s += "  return acc;\n}\n";
    s
}

const C_ARGS: &str = "-5, -100000, -7, 60000, 2.75, -3.5f, 1234567890123, 250, -1, 42, 1e6, 77, -30000, 9.25f, 100, -99, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, -8.25f, -123456";

#[test]
fn many_mixed_args_both_directions() {
    require_cc!();
    let params: Vec<String> = (0..TYS.len()).map(|k| format!("p{k}")).collect();
    let mut ir = format!("decl @c_weighted{SIG} import\n");
    // IR callee.
    ir += &format!("func @ir_weighted{SIG} export {{\nblock0(");
    ir += &params.iter().zip(TYS).map(|(p, (t, _))| format!("{p}: {t}")).collect::<Vec<_>>().join(", ");
    ir += "):\n";
    ir += &weighted_sum_body(&params);
    ir += &format!("  return acc{}\n}}\n", TYS.len());
    // IR caller: forwards its arguments to C, then adds 1.
    ir += &format!("func @ir_forward{SIG} export {{\nblock0(");
    ir += &params.iter().zip(TYS).map(|(p, (t, _))| format!("{p}: {t}")).collect::<Vec<_>>().join(", ");
    ir += "):\n";
    ir += &format!("  r = call @c_weighted({})\n  one = iconst.i64 1\n  r2 = iadd r, one\n  return r2\n}}\n", params.join(", "));
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    c += &c_weighted("c_weighted");
    let proto: String = CTYS.join(", ");
    c += &format!("int64_t ir_weighted({proto});\nint64_t ir_forward({proto});\n");
    c += &format!(
        "int main(void) {{\n  int64_t a = c_weighted({C_ARGS});\n  int64_t b = ir_weighted({C_ARGS});\n  int64_t d = ir_forward({C_ARGS});\n  printf(\"%lld %lld %lld\\n\", a, b, d - 1);\n  return 0;\n}}\n"
    );
    let out = common::run("many_args", &ir, &c);
    let v: Vec<i64> = out.split_whitespace().map(|x| x.parse().unwrap()).collect();
    assert_eq!(v[0], v[1], "IR callee disagrees with C: {out}");
    assert_eq!(v[0], v[2], "IR caller disagrees with C: {out}");
}

#[test]
fn narrow_returns_sret_multi_indirect_recursion() {
    require_cc!();
    let ir = r#"
decl @c_pair() -> i64, i64 import
decl @c_fpair() -> f64, f64 import
decl @c_add3(i64, i64, i64) -> i64 import
func @ret_s8(i64) -> i8 sext export {
block0(v0: i64):
  v1 = trunc.i8 v0
  return v1
}
func @ret_u16(i64) -> i16 zext export {
block0(v0: i64):
  v1 = trunc.i16 v0
  return v1
}
func @sret(i64 sret, i64) export {
block0(v0: i64, v1: i64):
  store v1, v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store v3, v0+8
  v4 = iadd v3, v2
  store v4, v0+16
  return
}
func @pair(i64) -> i64, i64 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = imul v0, v1
  return v0, v2
}
func @mixed(i64, f64) -> i64, f64 export {
block0(v0: i64, v1: f64):
  v2 = fadd v1, v1
  return v0, v2
}
func @use_mixed() -> i64 export {
block0:
  v0 = iconst.i64 -3
  v1 = fconst.f64 0x3ff4000000000000
  v2, v3 = call @mixed(v0, v1)
  v4 = fconst.f64 0x4059000000000000
  v5 = fmul v3, v4
  v6 = ftos_sat.i64 v5
  v7 = iadd v2, v6
  return v7
}
func @use_pairs() -> i64 export {
block0:
  v0, v1 = call @c_pair()
  v2, v3 = call @c_fpair()
  v4 = isub v0, v1
  v5 = fsub v2, v3
  v6 = ftos_sat.i64 v5
  v7 = iadd v4, v6
  return v7
}
func @indirect(i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(v0: i64, v1: i64):
  v2 = symbol_addr @c_add3
  v3 = iconst.i64 100
  v4 = call_indirect sig0, v2(v0, v1, v3)
  return v4
}
func @call_ptr(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = call_indirect sig0, v0(v1)
  return v2
}
func @fib(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = icmp slt v0, v1
  brif v2, block1, block2
block1:
  return v0
block2:
  v3 = iconst.i64 1
  v4 = isub v0, v3
  v5 = call @fib(v4)
  v6 = isub v0, v1
  v7 = call @fib(v6)
  v8 = iadd v5, v7
  return v8
}
func @fptr_self() -> i64 export {
block0:
  v0 = symbol_addr @fib
  v1 = iconst.i64 20
  v2 = call @call_ptr(v0, v1)
  return v2
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef struct { int64_t a, b, c; } S3;
typedef struct { int64_t a, b; } P2;
typedef struct { double a, b; } F2;
typedef struct { int64_t a; double b; } M2;
int8_t ret_s8(int64_t);
uint16_t ret_u16(int64_t);
S3 sret(int64_t);
P2 pair(int64_t);
int64_t use_mixed(void);
int64_t use_pairs(void);
int64_t indirect(int64_t, int64_t);
int64_t fib(int64_t);
int64_t fptr_self(void);
P2 c_pair(void) { P2 p = { 1000, 1 }; return p; }
F2 c_fpair(void) { F2 p = { 10.5, 0.25 }; return p; }
int64_t c_add3(int64_t a, int64_t b, int64_t c) { return a * 10000 + b * 100 + c; }
int main(void) {
  int x = ret_s8(300), y = ret_s8(200);
  unsigned z = ret_u16(0x12345678);
  S3 s = sret(7);
  P2 p = pair(14);
  printf("%d %d %u %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", x, y, z, s.a, s.b, s.c, p.a, p.b, use_mixed(),
         use_pairs(), indirect(5, 6), fib(25), fptr_self());
  return 0;
}
"#;
    let out = common::run("abi2", &common::win64::c_fixture(ir), c);
    assert_eq!(out, "44 -56 22136 7 8 9 14 42 247 1009 50700 75025 6765\n");
}

#[test]
fn variadic_and_imports() {
    require_cc!();
    let ir = r#"
decl @snprintf(i64, i64, i64, ... i64, f64, i32, i64) -> i32 import
decl @strlen(i64) -> i64 import
decl @puts(i64) -> i32 import
data @fmt local rodata align 1 = "%lld|%.3f|%d|%s\00"
data @hello local rodata align 1 = "hello from forge\00"
data @environ import data align 8 zero 8
func @fmt_it(i64, i64) -> i64 export {
  ss0 = slot 128 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 128
  v4 = symbol_addr @fmt
  v5 = fconst.f64 0x400921f9f01b866e
  v6 = iconst.i32 -17
  v7 = symbol_addr @hello
  v8 = call @snprintf(v2, v3, v4, v0, v5, v6, v7)
  v9 = call @puts(v2)
  v10 = call @strlen(v2)
  return v10
}
func @env_nonnull() -> i64 export {
block0:
  v0 = symbol_addr @environ
  v1 = load.i64 v0
  v2 = iconst.i64 0
  v3 = icmp ne v1, v2
  v4 = uext.i64 v3
  return v4
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#ifdef _WIN32
#include <stdlib.h>
#ifdef _MSC_VER
#pragma comment(lib, "legacy_stdio_definitions.lib")
#endif
char **test_environment;
#endif
int64_t fmt_it(int64_t, int64_t);
int64_t env_nonnull(void);
int main(void) {
#ifdef _WIN32
  test_environment = _environ;
#endif
  int64_t n = fmt_it(-42, 0);
  fflush(stdout);
  printf("%lld %lld\n", n, env_nonnull());
  return 0;
}
"#;
    // The UCRT exposes the environment through an accessor. Use a C
    // global initialized from that runtime to exercise the same cross-object
    // data reference as the POSIX environ symbol.
    let windows_ir;
    let ir = if common::test_triple().contains("-windows-") {
        windows_ir = ir.replace("@environ", "@test_environment");
        &windows_ir
    } else {
        ir
    };
    let out = common::run("vararg", ir, c);
    assert_eq!(out, "-42|3.142|-17|hello from forge\n30 1\n");
}

#[test]
fn stack_args_narrow_packing() {
    require_cc!();
    // 12 i8/i16/i32 args: the last 4 go on the stack, packed (Darwin).
    let ir = r#"
decl @c_narrow(i64, i64, i64, i64, i64, i64, i64, i64, i8 sext, i16 sext, i8 zext, i32) -> i64 import
func @ir_narrow(i64, i64, i64, i64, i64, i64, i64, i64, i8 sext, i16 sext, i8 zext, i32) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64, v7: i64, v8: i8, v9: i16, v10: i8, v11: i32):
  v12 = sext.i64 v8
  v13 = sext.i64 v9
  v14 = uext.i64 v10
  v15 = sext.i64 v11
  v16 = iconst.i64 1000
  v17 = imul v12, v16
  v18 = iadd v17, v13
  v19 = imul v18, v16
  v20 = iadd v19, v14
  v21 = imul v20, v16
  v22 = iadd v21, v15
  v23 = iadd v22, v7
  return v23
}
func @ir_call_narrow() -> i64 export {
block0:
  v0 = iconst.i64 0
  v1 = iconst.i8 -3
  v2 = iconst.i16 -300
  v3 = iconst.i8 200
  v4 = iconst.i32 -77
  v5 = iconst.i64 9
  v6 = call @c_narrow(v0, v0, v0, v0, v0, v0, v0, v5, v1, v2, v3, v4)
  return v6
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t c_narrow(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5, int64_t a6, int64_t a7,
                 int8_t b, int16_t c, uint8_t d, int32_t e) {
  return (((int64_t)b * 1000 + c) * 1000 + d) * 1000 + e + a7;
}
int64_t ir_narrow(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int8_t, int16_t, uint8_t, int32_t);
int64_t ir_call_narrow(void);
int main(void) {
  printf("%lld %lld %lld\n", c_narrow(0,0,0,0,0,0,0,9,-3,-300,200,-77), ir_narrow(0,0,0,0,0,0,0,9,-3,-300,200,-77), ir_call_narrow());
  return 0;
}
"#;
    let out = common::run("narrow_stack", ir, c);
    let v: Vec<&str> = out.split_whitespace().collect();
    assert_eq!(v[0], v[1], "{out}");
    assert_eq!(v[0], v[2], "{out}");
}

/// Calls in tail position become `b` after the epilogue: 10M nested
/// self-calls only fit in the stack that way. Also covers frames with
/// callee-saved registers, 8 register arguments, narrow returns, and the
/// cases that must stay normal calls (stack-slot address taken, stack
/// arguments, results that are not passed through).
#[test]
fn tail_calls() {
    require_cc!();
    let ir = r#"
decl @c_sum8(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
decl @c_sum9(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
decl @c_read(i64) -> i64 import
decl @c_low(i64) -> i8 zext import
func @count(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  v4 = iconst.i64 1
  v5 = isub v0, v4
  v6 = iadd v1, v0
  v7 = call @count(v5, v6)
  return v7
}
func @keep(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @c_read(v0)
  v3 = call @c_read(v1)
  v4 = iadd v2, v0
  v5 = iadd v3, v1
  v6 = imul v4, v5
  v7 = call @c_sum8(v0, v1, v2, v3, v4, v5, v6, v0)
  return v7
}
func @nine(i64) -> i64 export {
block0(v0: i64):
  v1 = call @c_sum9(v0, v0, v0, v0, v0, v0, v0, v0, v0)
  return v1
}
func @slot(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  v2 = call @c_read(v1)
  return v2
}
func @low(i64) -> i8 zext export {
block0(v0: i64):
  v1 = call @c_low(v0)
  return v1
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t count(int64_t, int64_t);
int64_t keep(int64_t, int64_t);
int64_t nine(int64_t);
int64_t slot(int64_t);
uint8_t low(int64_t);
int64_t c_sum8(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g, int64_t h) {
  return a + 10 * b + 100 * c + 1000 * d + 10000 * e + 100000 * f + 1000000 * g + 10000000 * h;
}
int64_t c_sum9(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g, int64_t h, int64_t i) {
  return a + b + c + d + e + f + g + h + 2 * i;
}
int64_t c_read(int64_t x) { return x > 1000 ? *(int64_t *)x + 1 : x + 1; }
uint8_t c_low(int64_t x) { return (uint8_t)x; }
int main(void) {
  printf("%lld %lld %lld %lld %u\n", count(10000000, 0), keep(1, 2), nine(3), slot(41), low(0x1ff));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        let out = common::run_opt("tail", ir, c, opt);
        assert_eq!(out, "50000005000000 25533221 30 42 255\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.is_empty() {
        return; // no disassembler, or not the host target
    }
    let body = |name: &str| {
        // Mach-O symbols carry a `_` prefix, ELF symbols do not.
        let at = dis.find(&format!("<_{name}>:")).or_else(|| dis.find(&format!("<{name}>:")));
        let s = &dis[at.unwrap_or_else(|| panic!("{name} in\n{dis}"))..];
        s[..s[1..].find("\n\n").map_or(s.len(), |e| e + 1)].to_string()
    };
    // Straight-line bodies: a `b` can only be the tail call.
    for f in ["keep", "low"] {
        assert!(body(f).contains("\tb\t"), "{f} should tail-call:\n{}", body(f));
    }
    assert!(!body("count").contains("\tbl\t"), "count should tail-call:\n{}", body("count"));
    for f in ["nine", "slot"] {
        assert!(!body(f).contains("\tb\t"), "{f} must keep a normal call:\n{}", body(f));
    }
}

/// Indirect sibling tail calls (`call_indirect` right before `return`),
/// including a direct-threaded bytecode interpreter chain using 4 register
/// arguments (so Win64 exercises sibling tail calls alongside SysV x86-64 and
/// AArch64) running 300k+ hops on a small thread stack (guaranteed stack
/// overflow if indirect TCO regresses), `nonnull` return pass-through, callee
/// pointer aliasing with argument registers, callee-saved register preservation
/// across a large frame epilogue, non-escaping vs escaping `stack_addr`, and
/// self-passing `fp(fp, ...)`.
#[test]
fn indirect_tail_calls() {
    require_cc!();
    let ir = r#"
decl @c_bump(i64) -> i64 import
decl @c_read_ptr(i64) -> i64 import
decl @c_sret_add(i64 sret, i64, i64) import

func @local_nocap(i64, i64) -> i64 local {
block0(p: i64, k: i64):
  v = load.i64 p
  s = iadd v, k
  return s
}

; Direct-threaded interpreter handlers using 4 register args across all ABIs:
;   (ip, state, acc, steps_left) -> i8 zext (nonnull)
; Bytecode word layout at `ip`: [handler_fn_ptr: i64, imm: i64] (16 bytes/op).
; State layout at `st`: [acc_out: i64, use_slot: i64].
func @op_add(i64, i64, i64, i64) -> i8 zext export {
  sig0 = (i64, i64, i64, i64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64):
  imm = load.i64 ip+8
  acc2 = iadd acc, imm
  k16 = iconst.i64 16
  ip2 = iadd ip, k16
  next = load.i64 ip2
  r = call_indirect sig0, next(ip2, st, acc2, left)
  nn = nonnull.i8 r
  return nn
}

func @op_xor(i64, i64, i64, i64) -> i8 zext export {
  sig0 = (i64, i64, i64, i64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64):
  imm = load.i64 ip+8
  acc2 = bxor acc, imm
  k16 = iconst.i64 16
  ip2 = iadd ip, k16
  next = load.i64 ip2
  r = call_indirect sig0, next(ip2, st, acc2, left)
  nn = nonnull.i8 r
  return nn
}

; Exercises non-escaping StackAddr (both on an unreachable error path and
; passed to an `sret` + local `nocapture` call) AND a non-leaf frame where
; the indirect callee pointer is live across earlier calls (callee-saved).
func @op_branch_checked(i64, i64, i64, i64) -> i8 zext export {
  ss0 = slot 4096 align 16
  ss1 = slot 24 align 8
  sig0 = (i64, i64, i64, i64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64):
  z = iconst.i64 0
  bad = icmp slt left, z
  brif bad, block_err, block_ok
block_err:
  ep = stack_addr ss0
  store left, ep
  _e = call @c_read_ptr(ep)
  code_err = iconst.i8 2
  return code_err
block_ok:
  done = icmp eq left, z
  brif done, block_next, block_loop
block_next:
  k16 = iconst.i64 16
  ip_out = iadd ip, k16
  next_out = load.i64 ip_out
  r_out = call_indirect sig0, next_out(ip_out, st, acc, left)
  nn_out = nonnull.i8 r_out
  return nn_out
block_loop:
  disp = load.i64 ip+8
  ip_back = iadd ip, disp
  next_back = load.i64 ip_back
  k1 = iconst.i64 1
  left2 = isub left, k1
  ; Use non-escaping sret + local nocapture call only when `st->use_slot != 0`,
  ; keeping `next_back` live across calls in a callee-saved register.
  use_slot_flag = load.i64 st+8
  use_slot = icmp ne use_slot_flag, z
  brif use_slot, block_slot, block_go(acc)
block_slot:
  sp1 = stack_addr ss1
  call @c_sret_add(sp1, acc, z)
  acc_s = call @local_nocap(sp1, z)
  jump block_go(acc_s)
block_go(acc_final: i64):
  r_back = call_indirect sig0, next_back(ip_back, st, acc_final, left2)
  nn_back = nonnull.i8 r_back
  return nn_back
}

func @op_halt(i64, i64, i64, i64) -> i8 zext export {
block0(ip: i64, st: i64, acc: i64, left: i64):
  store acc, st
  ok = iconst.i8 1
  return ok
}

; Self-referential indirect tail call: callee pointer is ALSO arg 0.
func @self_pass(i64, i64, i64) -> i64 export {
  sig0 = (i64, i64, i64) -> i64
block0(fp: i64, n: i64, acc: i64):
  z = iconst.i64 0
  done = icmp eq n, z
  brif done, block1, block2
block1:
  return acc
block2:
  k1 = iconst.i64 1
  n2 = isub n, k1
  acc2 = iadd acc, n
  r = call_indirect sig0, fp(fp, n2, acc2)
  return r
}

; Non-leaf indirect tail call preserving callee-saved target across a large frame.
func @saved_callee_large_frame(i64, i64, i64) -> i64 export {
  ss0 = slot 8192 align 16
  sig0 = (i64, i64, i64) -> i64
block0(fp: i64, a: i64, b: i64):
  z = iconst.i64 0
  bad = icmp slt a, z
  brif bad, block_err, block_go
block_err:
  p = stack_addr ss0
  store b, p
  v = call @c_read_ptr(p)
  return v
block_go:
  a2 = call @c_bump(a)
  b2 = call @c_bump(b)
  r = call_indirect sig0, fp(fp, a2, b2)
  return r
}

; Escaping StackAddr passed to indirect callee MUST NOT tail-call.
func @escaping_ind(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  sig0 = (i64) -> i64
block0(fp: i64, x: i64):
  p = stack_addr ss0
  store x, p
  r = call_indirect sig0, fp(p)
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifndef _WIN32
#include <pthread.h>
#endif

typedef uint8_t (*handler_t)(int64_t, int64_t, int64_t, int64_t);
uint8_t op_add(int64_t, int64_t, int64_t, int64_t);
uint8_t op_xor(int64_t, int64_t, int64_t, int64_t);
uint8_t op_branch_checked(int64_t, int64_t, int64_t, int64_t);
uint8_t op_halt(int64_t, int64_t, int64_t, int64_t);
int64_t self_pass(int64_t, int64_t, int64_t);
int64_t saved_callee_large_frame(int64_t, int64_t, int64_t);
int64_t escaping_ind(int64_t, int64_t);

struct big_ret {
  int64_t a, b, c;
};
int64_t c_bump(int64_t x) { return x + 3; }
int64_t c_read_ptr(int64_t p) { return *(int64_t *)p + 7; }
struct big_ret c_sret_add(int64_t a, int64_t b) {
  struct big_ret r = { a + b, a, b };
  return r;
}
static int64_t target_sum(int64_t fp, int64_t a, int64_t b) { (void)fp; return a * 10 + b; }

struct state_t {
  int64_t acc;
  int64_t use_slot;
};

struct thread_res {
  uint8_t status_fast;
  uint8_t status_slot;
  int64_t acc_fast;
  int64_t acc_slot;
  int64_t self_res;
};

static void *run_on_small_stack(void *arg) {
  struct thread_res *out = (struct thread_res *)arg;
  /* 4-op loop: op_add(+5), op_xor(^3), op_branch_checked(-32 bytes), op_halt.
     100,000 loop iterations = 300,001 indirect tail-call hops (> 4.8 MB if frames leak). */
  int64_t code[8] = {
    (int64_t)(uintptr_t)op_add,            5,
    (int64_t)(uintptr_t)op_xor,            3,
    (int64_t)(uintptr_t)op_branch_checked, -32,
    (int64_t)(uintptr_t)op_halt,           0,
  };
  struct state_t st1 = {0, 0};
  out->status_fast = op_add((int64_t)(uintptr_t)code, (int64_t)(uintptr_t)&st1, 0, 100000);
  out->acc_fast = st1.acc;

  struct state_t st2 = {0, 1};
  out->status_slot = op_add((int64_t)(uintptr_t)code, (int64_t)(uintptr_t)&st2, 0, 100000);
  out->acc_slot = st2.acc;

  out->self_res = self_pass((int64_t)(uintptr_t)self_pass, 300000, 0);
  return 0;
}

int main(void) {
  struct thread_res res = {0};
#ifndef _WIN32
  pthread_attr_t attr;
  pthread_t t;
  pthread_attr_init(&attr);
  if (pthread_attr_setstacksize(&attr, 256 * 1024) != 0) abort();
  if (pthread_create(&t, &attr, run_on_small_stack, &res) != 0) abort();
  pthread_join(t, 0);
  pthread_attr_destroy(&attr);
#else
  run_on_small_stack(&res);
#endif
  int64_t saved = saved_callee_large_frame((int64_t)(uintptr_t)target_sum, 4, 5);
  int64_t esc = escaping_ind((int64_t)(uintptr_t)c_read_ptr, 35);
  printf("%u %u %lld %lld %lld %lld %lld\n",
         res.status_fast, res.status_slot,
         (long long)res.acc_fast, (long long)res.acc_slot,
         (long long)res.self_res,
         (long long)saved, (long long)esc);
  return 0;
}
"#;
    // Expected acc after 100,001 iterations of (acc + 5) ^ 3:
    let mut expected_acc = 0i64;
    for _ in 0..=100_000 {
        expected_acc = (expected_acc + 5) ^ 3;
    }
    let expected_self: i64 = 300_000i64 * 300_001i64 / 2;
    let expected = format!("1 1 {expected_acc} {expected_acc} {expected_self} 78 42\n");
    // O2 runs `fnattr::mark_nocapture` so `op_branch_checked` (calling `local_nocap`
    // with a local `stack_addr`) also tail-calls; verify both O2 and O3.
    for opt in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let out = common::run_opt("indirect_tail", ir, c, opt);
        assert_eq!(out, expected, "{opt:?}");
    }
    // At O0, functions without `local_nocap` (`op_add`, `op_xor`, `self_pass`,
    // `saved_callee_large_frame`) still tail-call; check disassembly on host.
    let dis = common::disasm_ir(ir);
    if dis.is_empty() {
        return;
    }
    let body = |name: &str| {
        let at = dis.find(&format!("<_{name}>:")).or_else(|| dis.find(&format!("<{name}>:")));
        let s = &dis[at.unwrap_or_else(|| panic!("{name} in\n{dis}"))..];
        s[..s[1..].find("\n\n").map_or(s.len(), |e| e + 1)].to_string()
    };
    let has_tail_ind = |s: &str| {
        if common::aarch64() {
            s.contains("\tbr\t")
        } else {
            s.contains("jmpq\t*") || s.contains("jmp\t*")
        }
    };
    let has_call_ind = |s: &str| {
        if common::aarch64() {
            s.contains("\tblr\t")
        } else {
            s.contains("callq\t*") || s.contains("call\t*")
        }
    };
    for f in ["op_add", "op_xor", "self_pass", "saved_callee_large_frame"] {
        let b = body(f);
        assert!(has_tail_ind(&b) && !has_call_ind(&b), "{f} should indirect tail-call:\n{b}");
    }
    let esc_body = body("escaping_ind");
    assert!(has_call_ind(&esc_body) && !has_tail_ind(&esc_body), "escaping_ind must keep indirect call:\n{esc_body}");
}

/// `wasmi`-shaped 7-argument `(i64, i64, i64, i64, i64, i64, f64) -> i8 zext`
/// indirect sibling tail-call chain saturating all 6 GPR + 1 FP argument
/// registers on SysV x86-64 and AArch64. Gated off on Win64, which only passes
/// 4 arguments in registers and spills the remaining 3 to the stack.
#[test]
fn indirect_tail_calls_wide_regs() {
    if cfg!(target_os = "windows") || common::test_triple().contains("windows") {
        return;
    }
    require_cc!();
    let ir = r#"
decl @c_read_ptr(i64) -> i64 import
decl @c_sret_add(i64 sret, i64, i64) import

func @local_nocap(i64, i64) -> i64 local {
block0(p: i64, k: i64):
  v = load.i64 p
  s = iadd v, k
  return s
}

func @op_add(i64, i64, i64, i64, i64, i64, f64) -> i8 zext export {
  sig0 = (i64, i64, i64, i64, i64, i64, f64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64, a0: i64, a1: i64, f0: f64):
  imm = load.i64 ip+8
  acc2 = iadd acc, imm
  k16 = iconst.i64 16
  ip2 = iadd ip, k16
  next = load.i64 ip2
  r = call_indirect sig0, next(ip2, st, acc2, left, a0, a1, f0)
  nn = nonnull.i8 r
  return nn
}

func @op_xor(i64, i64, i64, i64, i64, i64, f64) -> i8 zext export {
  sig0 = (i64, i64, i64, i64, i64, i64, f64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64, a0: i64, a1: i64, f0: f64):
  imm = load.i64 ip+8
  acc2 = bxor acc, imm
  k16 = iconst.i64 16
  ip2 = iadd ip, k16
  next = load.i64 ip2
  r = call_indirect sig0, next(ip2, st, acc2, left, a0, a1, f0)
  nn = nonnull.i8 r
  return nn
}

func @op_branch_checked(i64, i64, i64, i64, i64, i64, f64) -> i8 zext export {
  ss0 = slot 4096 align 16
  ss1 = slot 24 align 8
  sig0 = (i64, i64, i64, i64, i64, i64, f64) -> i8 zext
block0(ip: i64, st: i64, acc: i64, left: i64, a0: i64, a1: i64, f0: f64):
  z = iconst.i64 0
  bad = icmp slt left, z
  brif bad, block_err, block_ok
block_err:
  ep = stack_addr ss0
  store left, ep
  _e = call @c_read_ptr(ep)
  code_err = iconst.i8 2
  return code_err
block_ok:
  done = icmp eq left, z
  brif done, block_next, block_loop
block_next:
  k16 = iconst.i64 16
  ip_out = iadd ip, k16
  next_out = load.i64 ip_out
  r_out = call_indirect sig0, next_out(ip_out, st, acc, left, a0, a1, f0)
  nn_out = nonnull.i8 r_out
  return nn_out
block_loop:
  disp = load.i64 ip+8
  ip_back = iadd ip, disp
  next_back = load.i64 ip_back
  k1 = iconst.i64 1
  left2 = isub left, k1
  use_slot = icmp ne a0, z
  brif use_slot, block_slot, block_go(acc)
block_slot:
  sp1 = stack_addr ss1
  call @c_sret_add(sp1, acc, z)
  acc_s = call @local_nocap(sp1, z)
  jump block_go(acc_s)
block_go(acc_final: i64):
  r_back = call_indirect sig0, next_back(ip_back, st, acc_final, left2, a0, a1, f0)
  nn_back = nonnull.i8 r_back
  return nn_back
}

func @op_halt(i64, i64, i64, i64, i64, i64, f64) -> i8 zext export {
block0(ip: i64, st: i64, acc: i64, left: i64, a0: i64, a1: i64, f0: f64):
  store acc, st
  store f0, st+8
  store a1, st+16
  ok = iconst.i8 1
  return ok
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>

uint8_t op_add(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double);
uint8_t op_xor(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double);
uint8_t op_branch_checked(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double);
uint8_t op_halt(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double);

struct big_ret {
  int64_t a, b, c;
};
int64_t c_read_ptr(int64_t p) { return *(int64_t *)p + 7; }
struct big_ret c_sret_add(int64_t a, int64_t b) {
  struct big_ret r = { a + b, a, b };
  return r;
}

struct state_t {
  int64_t acc;
  double f0;
  int64_t a1;
};

struct thread_res {
  uint8_t status_fast;
  uint8_t status_slot;
  int64_t acc_fast;
  int64_t acc_slot;
  int64_t a1_fast;
  double f_fast;
};

static void *run_on_small_stack(void *arg) {
  struct thread_res *out = (struct thread_res *)arg;
  int64_t code[8] = {
    (int64_t)(uintptr_t)op_add,            5,
    (int64_t)(uintptr_t)op_xor,            3,
    (int64_t)(uintptr_t)op_branch_checked, -32,
    (int64_t)(uintptr_t)op_halt,           0,
  };
  struct state_t st1 = {0, 0.0, 0};
  out->status_fast = op_add((int64_t)(uintptr_t)code, (int64_t)(uintptr_t)&st1, 0, 100000, 0, 11, 3.5);
  out->acc_fast = st1.acc;
  out->a1_fast = st1.a1;
  out->f_fast = st1.f0;

  struct state_t st2 = {0, 0.0, 0};
  out->status_slot = op_add((int64_t)(uintptr_t)code, (int64_t)(uintptr_t)&st2, 0, 100000, 1, 11, 3.5);
  out->acc_slot = st2.acc;
  return 0;
}

int main(void) {
  struct thread_res res = {0};
  pthread_attr_t attr;
  pthread_t t;
  pthread_attr_init(&attr);
  if (pthread_attr_setstacksize(&attr, 256 * 1024) != 0) abort();
  if (pthread_create(&t, &attr, run_on_small_stack, &res) != 0) abort();
  pthread_join(t, 0);
  pthread_attr_destroy(&attr);
  printf("%u %u %lld %lld %lld %.1f\n",
         res.status_fast, res.status_slot,
         (long long)res.acc_fast, (long long)res.acc_slot,
         (long long)res.a1_fast, res.f_fast);
  return 0;
}
"#;
    let mut expected_acc = 0i64;
    for _ in 0..=100_000 {
        expected_acc = (expected_acc + 5) ^ 3;
    }
    let expected = format!("1 1 {expected_acc} {expected_acc} 11 3.5\n");
    for opt in [forge::OptLevel::O2, forge::OptLevel::O3] {
        let out = common::run_opt("indirect_tail_wide", ir, c, opt);
        assert_eq!(out, expected, "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.is_empty() {
        return;
    }
    let body = |name: &str| {
        let at = dis.find(&format!("<_{name}>:")).or_else(|| dis.find(&format!("<{name}>:")));
        let s = &dis[at.unwrap_or_else(|| panic!("{name} in\n{dis}"))..];
        s[..s[1..].find("\n\n").map_or(s.len(), |e| e + 1)].to_string()
    };
    let has_tail_ind = |s: &str| {
        if common::aarch64() {
            s.contains("\tbr\t")
        } else {
            s.contains("jmpq\t*") || s.contains("jmp\t*")
        }
    };
    let has_call_ind = |s: &str| {
        if common::aarch64() {
            s.contains("\tblr\t")
        } else {
            s.contains("callq\t*") || s.contains("call\t*")
        }
    };
    for f in ["op_add", "op_xor"] {
        let b = body(f);
        assert!(has_tail_ind(&b) && !has_call_ind(&b), "{f} should indirect tail-call:\n{b}");
    }
}

/// Values whose register already holds them zero-extended are not
/// extended again: a 32-bit sum or difference (a `w` instruction clears
/// the upper half), and a narrow call result or parameter marked `zext`
/// (extended to 32 bits by the callee or the caller).
#[test]
fn known_zero_extensions() {
    require_cc!();
    let ir = r#"
decl @c_flag(i64) -> i8 zext import
func @zx_sub(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  d = isub a, b
  e = uext.i64 d
  k = iconst.i64 1
  r = iadd e, k
  return r
}
func @zx_call(i64) -> i64 export {
block0(x: i64):
  f = call @c_flag(x)
  brif f, block1, block2
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
}
func @zx_param(i8 zext, i64) -> i64 export {
block0(f: i8, x: i64):
  z = iconst.i8 0
  c = icmp eq f, z
  brif c, block1, block2
block1:
  return x
block2:
  k = iconst.i64 7
  r = iadd x, k
  return r
}
func @zx_not_or(i8 zext, i8 zext, i64) -> i64 export {
block0(a: i8, b: i8, x: i64):
  o = iconst.i8 1
  na = bxor a, o
  e = bor na, b
  brif e, block1, block2
block1:
  return x
block2:
  k = iconst.i64 7
  r = iadd x, k
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t zx_sub(int32_t, int32_t); int64_t zx_call(int64_t); int64_t zx_param(uint8_t, int64_t);
int64_t zx_not_or(uint8_t, uint8_t, int64_t);
uint8_t c_flag(int64_t x) { return x > 5; }
int main(void) {
  printf("%lld %lld %lld %lld %lld %lld", zx_sub(1, 2), zx_sub(7, 2), zx_call(9), zx_call(1), zx_param(0, 100), zx_param(1, 100));
  printf(" %lld %lld %lld %lld\n", zx_not_or(0, 0, 100), zx_not_or(1, 0, 100), zx_not_or(1, 1, 100), zx_not_or(0, 1, 100));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("zext", ir, c, opt), "4294967296 6 10 20 100 107 100 107 100 100\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    for bad in ["tst\t", "uxtb", "uxtw", "mov\tw", "and\tw"] {
        assert!(!dis.contains(bad), "`{bad}`: an extension of a value already extended:\n{dis}");
    }
}

/// A signed compare of a byte or halfword just loaded loads it
/// sign-extended (`ldrsb`/`ldrsh`), unless memory is written in between.
#[test]
fn signed_compare_of_a_loaded_byte() {
    require_cc!();
    let ir = r#"
func @cont_byte(i64) -> i64 export {
block0(p: i64):
  b = load.i8 p
  k = iconst.i8 192
  c = icmp slt b, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}
func @neg_half(i64) -> i64 export {
block0(p: i64):
  h = load.i16 p+2
  k = iconst.i16 65236
  c = icmp sge h, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}
func @stored_between(i64) -> i64 export {
block0(p: i64):
  b = load.i8 p
  z = iconst.i8 0
  k = iconst.i8 192
  c = icmp slt b, k
  store z, p
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t cont_byte(int8_t *); int64_t neg_half(int16_t *); int64_t stored_between(int8_t *);
int main(void) {
  int8_t b[] = { -100, 5, -64, -65, 127 };
  for (int i = 0; i < 5; i++) printf("%lld ", cont_byte(&b[i]));
  int16_t h[] = { 0, -300, 0, -301, 0, 7 };
  for (int i = 0; i < 6; i += 2) printf("%lld ", neg_half(&h[i]));
  int8_t s[] = { -100, 5 };
  /* The calls first: C leaves the order of the arguments' evaluation open
     (gcc for x86-64 reads s[] before it calls). */
  long long r0 = stored_between(&s[0]), r1 = stored_between(&s[1]);
  printf("%lld %lld %d %d\n", r0, r1, s[0], s[1]);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("ldrsb", ir, c, opt), "1 2 2 1 2 1 2 1 1 2 0 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(dis.contains("ldrsb\t") && dis.contains("ldrsh\t"), "sign-extending loads:\n{dis}");
        assert_eq!(dis.matches("sxtb").count(), 1, "only the load before the store is extended apart:\n{dis}");
    }
}

/// The bits of a float just loaded (`f64::to_bits` of a field, as in
/// `total_cmp`), or the float of an integer just loaded, are read into the
/// register they are wanted in (no `fmov`), unless memory is written in
/// between.
#[test]
fn bits_of_a_loaded_float() {
    require_cc!();
    let ir = r#"
func @bits(i64) -> i64 export {
block0(p: i64):
  x = load.f64 p+8
  b = bitcast.i64 x
  return b
}
func @bits32(i64) -> i32 export {
block0(p: i64):
  x = load.f32 p
  b = bitcast.i32 x
  return b
}
func @from_bits(i64) -> f64 export {
block0(p: i64):
  x = load.i64 p
  b = bitcast.f64 x
  return b
}
func @stored_between(i64) -> i64 export {
block0(p: i64):
  x = load.f64 p
  z = iconst.i64 0
  store z, p
  b = bitcast.i64 x
  return b
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t bits(double *); int32_t bits32(float *); double from_bits(int64_t *); int64_t stored_between(double *);
int main(void) {
  double d[] = { 1.0, -2.5 };
  float f = 0.5f;
  int64_t i = 0x4008000000000000LL;
  double s = 4.0;
  long long r = stored_between(&s);
  printf("%llx %x %g %llx %g\n", (long long)bits(d), bits32(&f), from_bits(&i), r, s);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("fbits", ir, c, opt), "c004000000000000 3f000000 3 4010000000000000 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("fmov").count(), 1, "only the load before the store is moved between registers:\n{dis}");
    }
}

/// Narrow values that need no extension before a compare: the difference
/// of a range check that does not wrap, a shift right by a constant, and
/// the selector of a compare tree (tested with `w` compares) that the
/// calling convention extends.
#[test]
fn narrow_compares_without_extension() {
    require_cc!();
    let two = "block1:\n  v1 = iconst.i64 1\n  return v1\nblock2:\n  v2 = iconst.i64 0\n  return v2\n}\n";
    let ir = format!(
        r#"
decl @c_kind(i64) -> i8 zext import
func @is_digit(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k48 = iconst.i8 48
  d = isub b, k48
  k10 = iconst.i8 10
  c = icmp ult d, k10
  brif c, block1, block2
{two}
func @not_upper(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  km = iconst.i8 191
  d = iadd b, km
  k25 = iconst.i8 25
  c = icmp ugt d, k25
  brif c, block1, block2
{two}
func @hi_nibble(i64) -> i64 export {{
block0(p: i64):
  b = load.i8 p
  k4 = iconst.i8 4
  h = ushr b, k4
  k3 = iconst.i8 3
  c = icmp eq h, k3
  brif c, block1, block2
{two}
func @sw_call(i64) -> i64 export {{
block0(x: i64):
  k = call @c_kind(x)
  switch k, block3 [0: block1, 7: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}}
func @sw_word(i32) -> i64 export {{
block0(x: i32):
  switch x, block3 [0: block1, 4294967295: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}}
"#
    );
    // A range that wraps around 2^8 keeps its extension.
    let wrap = format!(
        "func @wrap_range(i64) -> i64 export {{\nblock0(p: i64):\n  b = load.i8 p\n  k250 = iconst.i8 250\n  d = isub b, k250\n  k10 = iconst.i8 10\n  c = icmp ult d, k10\n  brif c, block1, block2\n{two}"
    );
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t is_digit(uint8_t *); int64_t not_upper(uint8_t *); int64_t hi_nibble(uint8_t *); int64_t wrap_range(uint8_t *);
int64_t sw_call(int64_t); int64_t sw_word(int64_t);
/* Returned extended to 32 bits, as the declaration's `zext` says: for a
   uint8_t, AAPCS64 (unlike Apple's ABI) leaves that to the caller. */
unsigned c_kind(int64_t x) { return (uint8_t)x; }
int main(void) {
  uint8_t b[] = { '5', '/', ':', 0, 255, '0', '9', 'A', 'Z', '@', '[', 0x30, 0x3f, 0x40, 3, 250, 5, 249 };
  for (int i = 0; i < 7; i++) printf("%lld", is_digit(&b[i]));
  printf(" ");
  for (int i = 3; i < 11; i++) printf("%lld", not_upper(&b[i]));
  printf(" ");
  for (int i = 11; i < 14; i++) printf("%lld", hi_nibble(&b[i]));
  printf(" ");
  for (int i = 14; i < 18; i++) printf("%lld", wrap_range(&b[i]));
  printf(" %lld %lld %lld %lld", sw_call(0), sw_call(7), sw_call(8), sw_call(256));
  printf(" %lld %lld %lld %lld\n", sw_word(0), sw_word(-1), sw_word(5), sw_word(0x7fffffff00000000ll));
  return 0;
}
"#;
    let all = format!("{ir}{wrap}");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("narrowcmp", &all, c, opt), "1000011 11110011 110 1100 10 20 30 10 10 20 30 10\n", "{opt:?}");
    }
    let dis = common::disasm_ir(&ir);
    for bad in ["uxtb", "and\tw", "tst\t", "cmp\tx", "cbz\tx"] {
        assert!(!dis.contains(bad), "`{bad}`: an extension that is not needed:\n{dis}");
    }
    assert!(!dis.lines().any(|l| l.contains("mov\tw") && !l.contains('#')), "a 32-bit selector is not extended:\n{dis}");
    let dis = common::disasm_ir(&wrap.to_string());
    if !dis.is_empty() {
        assert!(dis.contains("uxtb") || dis.contains("and\tw"), "a wrapping range is tested on 8 bits:\n{dis}");
    }
}

/// A three-way comparison kept as a value, `(a > b) - (a < b)`, is one
/// compare, a `cset` and a `csinv`.
#[test]
fn three_way_comparison_value() {
    require_cc!();
    let ir = r#"
func @cmp3(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  g = icmp sgt a, b
  l = icmp slt a, b
  d = isub g, l
  r = sext.i64 d
  return r
}
func @ucmp3(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  l = icmp ult b, a
  g = icmp ult a, b
  le = uext.i32 l
  ge = uext.i32 g
  d = isub le, ge
  r = sext.i64 d
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t cmp3(int64_t, int64_t); int64_t ucmp3(uint32_t, uint32_t);
int main(void) {
  printf("%lld %lld %lld %lld ", cmp3(1, 2), cmp3(2, 2), cmp3(3, 2), cmp3(-5, 2));
  printf("%lld %lld %lld %lld\n", ucmp3(1, 2), ucmp3(2, 2), ucmp3(0xffffffffu, 2), ucmp3(0, 0xffffffffu));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("cmp3", ir, c, opt), "-1 0 1 -1 -1 0 1 -1\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("csinv").count(), 2, "cset + csinv:\n{dis}");
        assert!(!dis.contains("sub\tw"), "no difference of two csets:\n{dis}");
    }
}

/// `x > isize::MAX` (unsigned) tests the sign bit: `tbnz`, or a compare
/// with zero for the value.
#[test]
fn above_signed_max_is_the_sign_bit() {
    require_cc!();
    let ir = r#"
func @neg_br(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 9223372036854775807
  c = icmp ugt x, k
  brif c, block1, block2
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 0
  return v2
}
func @nonneg_val(i32) -> i64 export {
block0(x: i32):
  k = iconst.i32 2147483647
  c = icmp uge k, x
  r = uext.i64 c
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t neg_br(int64_t); int64_t nonneg_val(int32_t);
int main(void) {
  printf("%lld %lld %lld %lld ", neg_br(-1), neg_br(5), neg_br(INT64_MIN), neg_br(INT64_MAX));
  printf("%lld %lld %lld %lld\n", nonneg_val(-1), nonneg_val(5), nonneg_val(INT32_MAX), nonneg_val(INT32_MIN));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("signbit", ir, c, opt), "1 0 1 0 0 1 1 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(dis.contains("#63") || dis.contains("#0x3f"), "a test of bit 63:\n{dis}");
        assert!(!dis.contains("0x7fff"), "no constant to compare with:\n{dis}");
    }
}

/// The optimizer splits a function whose fast way out calls nothing: the
/// function ends in a tail call of its `.slow` copy where it leaves that
/// way. With a struct-return pointer too (x86-64: the copy hands `rax` the
/// pointer the function was given).
#[test]
fn the_fast_way_out_tail_calls_the_rest() {
    require_cc!();
    if common::test_triple().contains("windows") {
        return;
    }
    let ir = r#"
decl @c_slow(i64) -> i64 import
func @lookup(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iadd v0, v1
  return v4
block2:
  v5 = call @c_slow(v1)
  v6 = iadd v5, v0
  v7 = call @c_slow(v6)
  return v7
}
func @fill(i64 sret, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  store v1, v0
  brif v2, block2, block1
block1:
  store v2, v0+8
  store v1, v0+16
  return
block2:
  v3 = call @c_slow(v2)
  store v3, v0+8
  v4 = call @c_slow(v3)
  store v4, v0+16
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef struct { int64_t a, b, c; } S3;
int64_t lookup(int64_t, int64_t);
int64_t c_slow(int64_t x) { return x * 3 + 1; }
#if defined(__x86_64__)
/* What a struct return is there: the pointer goes in, and comes back. */
S3 *fill(S3 *, int64_t, int64_t);
#define FILL(s, a, b) do { if (fill(&s, a, b) != &s) printf("lost the struct-return pointer\n"); } while (0)
#else
S3 fill(int64_t, int64_t);
#define FILL(s, a, b) s = fill(a, b)
#endif
int main(void) {
  S3 s, t;
  FILL(s, 5, 0);
  FILL(t, 5, 7);
  printf("%lld %lld | %lld %lld %lld | %lld %lld %lld\n", (long long)lookup(100, 3), (long long)lookup(100, 30),
         (long long)s.a, (long long)s.b, (long long)s.c, (long long)t.a, (long long)t.b, (long long)t.c);
  return 0;
}
"#;
    for (tag, opt) in [("fastpath0", forge::OptLevel::O0), ("fastpath2", forge::OptLevel::O2), ("fastpath3", forge::OptLevel::O3)] {
        assert_eq!(common::run_opt(tag, ir, c, opt), "103 574 | 5 0 5 | 5 22 67\n", "{tag}");
    }
    let obj = common::tmpdir().join(format!("fastpath-{}.o", std::process::id()));
    std::fs::write(&obj, common::compile_ir(ir, forge::OptLevel::O2)).unwrap();
    let dis = common::disasm(&obj);
    if !dis.is_empty() {
        assert!(dis.contains("lookup.slow>:") && dis.contains("fill.slow>:"), "{dis}");
        // The kept halves are leaves without a frame: they jump to the copies.
        for name in ["lookup>:", "fill>:"] {
            let body = dis.split(name).nth(1).unwrap().split("\n\n").next().unwrap();
            assert!(!body.contains("bl\t") && !body.contains("[sp") && body.contains("\tb\t"), "{name}\n{dis}");
        }
    }
}

/// A select of two constants one apart is one constant and a conditional
/// increment (`char::len_utf16`: 1 or 2), of a constant and its complement
/// or negation a conditional inversion or negation; a select of a value
/// and 1 or -1 takes the zero register.
#[test]
fn selects_of_neighbouring_constants() {
    require_cc!();
    let ir = r#"
func @inc(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 1
  y = iconst.i64 2
  r = select c, x, y
  return r
}
func @dec(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  c = icmp ult a, b
  x = iconst.i32 41
  y = iconst.i32 40
  r = select c, x, y
  return r
}
func @byte(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp eq a, b
  x = iconst.i8 254
  y = iconst.i8 255
  r = select c, x, y
  z = uext.i64 r
  return z
}
func @inv(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp slt a, b
  x = iconst.i64 12345
  y = iconst.i64 -12346
  r = select c, x, y
  return r
}
func @neg(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  c = icmp sgt a, b
  x = iconst.i32 7
  y = iconst.i32 -7
  r = select c, x, y
  return r
}
func @one(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 1
  r = select c, a, x
  s = select c, x, b
  t = iadd r, s
  return t
}
func @ones(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp ult a, b
  x = iconst.i64 -1
  r = select c, x, b
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t inc(int64_t, int64_t), byte(int64_t, int64_t), inv(int64_t, int64_t), one(int64_t, int64_t), ones(int64_t, int64_t);
int32_t dec(int32_t, int32_t), neg(int32_t, int32_t);
int main(void) {
  printf("%lld %lld | %d %d | %lld %lld | %lld %lld | %d %d | %lld %lld | %lld %lld\n",
         (long long)inc(1, 2), (long long)inc(2, 1), dec(1, 2), dec(2, 1), (long long)byte(3, 3), (long long)byte(3, 4),
         (long long)inv(1, 2), (long long)inv(2, 1), neg(2, 1), neg(1, 2), (long long)one(5, 9), (long long)one(9, 5),
         (long long)ones(1, 2), (long long)ones(77, 2));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("selk", ir, c, opt), "1 2 | 41 40 | 254 255 | 12345 -12346 | 7 -7 | 6 6 | -1 2\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        // inc, dec, byte and the two of `one`: cinc/csinc; inv and ones: cinv/csinv; neg: cneg.
        let n = |a: &str, b: &str| dis.matches(a).count() + dis.matches(b).count();
        assert_eq!((n("csinc", "cinc"), n("csinv", "cinv"), n("csneg", "cneg")), (5, 2, 1), "{dis}");
        assert!(!dis.contains("csel"), "{dis}");
    }
}

/// A test of the bit a variable picks, `x & (1 << n)`, is a shift and a
/// branch on bit 0 (`lsr; tbnz`): no mask is made. Shift counts wrap at
/// the width, as the IR's do.
#[test]
fn a_variable_bit_test_shifts_the_value() {
    require_cc!();
    let ir = r#"
func @bit(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  one = iconst.i64 1
  m = ishl one, n
  t = band x, m
  brif t, block1, block2
block1:
  a = iconst.i64 10
  return a
block2:
  b = iconst.i64 20
  return b
}
func @bit32(i32, i32) -> i32 export {
block0(x: i32, n: i32):
  one = iconst.i32 1
  m = ishl one, n
  t = band m, x
  z = iconst.i32 0
  c = icmp eq t, z
  brif c, block1, block2
block1:
  a = iconst.i32 7
  return a
block2:
  b = iconst.i32 9
  return b
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t bit(uint64_t, uint64_t);
int32_t bit32(uint32_t, uint32_t);
int main(void) {
  printf("%lld %lld %lld %lld %lld %lld\n", (long long)bit(5, 0), (long long)bit(5, 1), (long long)bit(5, 2),
         (long long)bit(1ull << 63, 63), (long long)bit(5, 64), (long long)bit(5, 65));
  printf("%d %d %d %d\n", bit32(0x80000000u, 31), bit32(1, 32), bit32(2, 0), bit32(2, 33));
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("varbit", ir, c, opt), "10 20 10 10 10 20\n9 9 7 9\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("lsr\t").count(), 2, "{dis}");
        assert!(!dis.contains("lsl\t") && !dis.contains("and\t"), "{dis}");
        assert_eq!(dis.matches("tbz\t").count() + dis.matches("tbnz\t").count(), 2, "{dis}");
    }
}

#[test]
fn win64_preserves_nonvolatile_registers_across_sysv_calls() {
    if common::test_triple() != "x86_64-pc-windows-gnu" { return; }
    require_cc!();
    let ir = r#"
decl @clobber() sysv64 import
func @bridge() export {
block0:
  call @clobber()
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <emmintrin.h>
extern void bridge(void);
__attribute__((sysv_abi, noinline)) void clobber(void) {
    __asm__ volatile("xor %%esi, %%esi; xor %%edi, %%edi; pxor %%xmm6, %%xmm6; pxor %%xmm15, %%xmm15"
                     ::: "rsi", "rdi", "xmm6", "xmm15");
}
int main(void) {
    register uint64_t a __asm__("rsi") = 41, b __asm__("rdi") = 42;
    register __m128i x __asm__("xmm6") = _mm_set1_epi32(43), y __asm__("xmm15") = _mm_set1_epi32(44);
    __asm__ volatile("" : "+r"(a), "+r"(b), "+x"(x), "+x"(y));
    bridge();
    __asm__ volatile("" : "+r"(a), "+r"(b), "+x"(x), "+x"(y));
    printf("%d\n", a == 41 && b == 42 && _mm_cvtsi128_si32(x) == 43 && _mm_cvtsi128_si32(y) == 44);
}
"#;
    assert_eq!(common::run("mixed_sysv_clobbers", ir, c).trim(), "1");
}

#[test]
fn off_windows_win64_preserves_nonvolatile_registers_across_sysv_calls() {
    require_cc!();
    let triple = forge::Triple::parse(&common::test_triple()).unwrap();
    if triple.arch != forge_codegen::Arch::X86_64 || triple.format == forge_codegen::BinaryFormat::Coff {
        return;
    }
    let ir = r#"
decl @sysv_clobber(i64, i64) -> i64 import
func @win_bridge(i64, f64, i64, f64, i64) -> i64 win64cc export {
block0(a: i64, b: f64, c: i64, d: f64, e: i64):
  k1 = iconst.i64 3
  k2 = iconst.i64 5
  k3 = iconst.i64 7
  k4 = iconst.i64 11
  k5 = iconst.i64 13
  k6 = iconst.i64 17
  k7 = iconst.i64 19
  x1 = imul a, k1
  x2 = imul c, k2
  x3 = imul e, k3
  x4 = iadd a, k4
  x5 = iadd c, k5
  x6 = iadd e, k6
  x7 = iadd x1, k7
  r = call @sysv_clobber(a, e)
  fb = ftos_sat.i64 b
  fd = ftos_sat.i64 d
  s0 = iadd r, fb
  s1 = iadd s0, fd
  s2 = iadd s1, x1
  s3 = iadd s2, x2
  s4 = iadd s3, x3
  s5 = iadd s4, x4
  s6 = iadd s5, x5
  s7 = iadd s6, x6
  s8 = iadd s7, x7
  return s8
}
func @win_float_pressure(f64, f64, f64, f64) -> f64 win64cc export {
block0(a: f64, b: f64, c: f64, d: f64):
  e = fadd a, b
  f = fadd c, d
  g = fmul a, c
  h = fmul b, d
  m1 = fmin e, f
  m2 = fmin g, h
  s1 = fadd e, f
  s2 = fadd g, h
  s3 = fadd s1, s2
  s4 = fadd s3, m1
  s5 = fadd s4, m2
  return s5
}
func @win_overaligned(i64) -> i64 win64cc export {
  ss0 = slot 32 align 32
block0(a: i64):
  p = stack_addr ss0
  store a, p
  r = call @sysv_clobber(a, a)
  v = load.i64 p
  m = iconst.i64 31
  al = band p, m
  s = iadd r, v
  t = iadd s, al
  return t
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <emmintrin.h>

typedef int64_t (__attribute__((ms_abi)) *bridge_fn)(int64_t, double, int64_t, double, int64_t);
typedef double (__attribute__((ms_abi)) *float_fn)(double, double, double, double);
typedef int64_t (__attribute__((ms_abi)) *align_fn)(int64_t);

extern int64_t __attribute__((ms_abi)) win_bridge(int64_t, double, int64_t, double, int64_t);
extern double __attribute__((ms_abi)) win_float_pressure(double, double, double, double);
extern int64_t __attribute__((ms_abi)) win_overaligned(int64_t);

__attribute__((noinline)) int64_t sysv_clobber(int64_t a, int64_t e) {
    __asm__ volatile(
        "xor %%esi, %%esi\n\t"
        "xor %%edi, %%edi\n\t"
        "pxor %%xmm6, %%xmm6\n\t"
        "pxor %%xmm7, %%xmm7\n\t"
        "pxor %%xmm8, %%xmm8\n\t"
        "pxor %%xmm9, %%xmm9\n\t"
        "pxor %%xmm10, %%xmm10\n\t"
        "pxor %%xmm11, %%xmm11\n\t"
        "pxor %%xmm12, %%xmm12\n\t"
        "pxor %%xmm13, %%xmm13\n\t"
        "pxor %%xmm14, %%xmm14\n\t"
        "pxor %%xmm15, %%xmm15\n\t"
        ::: "rsi", "rdi", "xmm6", "xmm7", "xmm8", "xmm9",
            "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15"
    );
    return a * 100 + e;
}

__attribute__((ms_abi, noinline))
static int check_win64_caller(bridge_fn bf, float_fn ff, align_fn af) {
    register uint64_t s_rsi __asm__("rsi") = 0x1111222233334444ULL;
    register uint64_t s_rdi __asm__("rdi") = 0x5555666677778888ULL;
    register __m128i x6 __asm__("xmm6") = _mm_set_epi64x(0x0606060606060606LL, 0x6060606060606060LL);
    register __m128i x7 __asm__("xmm7") = _mm_set_epi64x(0x0707070707070707LL, 0x7070707070707070LL);
    register __m128i x15 __asm__("xmm15") = _mm_set_epi64x(0x1515151515151515LL, 0x5151515151515151LL);
    __asm__ volatile("" : "+r"(s_rsi), "+r"(s_rdi), "+x"(x6), "+x"(x7), "+x"(x15));

    int64_t r1 = bf(2, 10.0, 3, 20.0, 4);
    double r2 = ff(1.0, 2.0, 3.0, 4.0);
    int64_t r3 = af(9);

    __asm__ volatile("" : "+r"(s_rsi), "+r"(s_rdi), "+x"(x6), "+x"(x7), "+x"(x15));

    int ok = 1;
    ok &= (s_rsi == 0x1111222233334444ULL);
    ok &= (s_rdi == 0x5555666677778888ULL);
    ok &= (_mm_cvtsi128_si64(x6) == 0x6060606060606060LL);
    ok &= (_mm_cvtsi128_si64(_mm_srli_si128(x6, 8)) == 0x0606060606060606LL);
    ok &= (_mm_cvtsi128_si64(x7) == 0x7070707070707070LL);
    ok &= (_mm_cvtsi128_si64(x15) == 0x5151515151515151LL);
    ok &= (_mm_cvtsi128_si64(_mm_srli_si128(x15, 8)) == 0x1515151515151515LL);
    // win_bridge(2, 10, 3, 20, 4):
    // r=204, fb=10, fd=20, x1=6, x2=15, x3=28, x4=13, x5=16, x6=21, x7=25 -> sum = 358
    ok &= (r1 == 358);
    // win_float_pressure(1, 2, 3, 4):
    // e=3, f=7, g=3, h=8, m1=3, m2=3, sum = 3+7+3+8+3+3 = 27.0
    ok &= (r2 == 27.0);
    // win_overaligned(9): r=909, v=9, al=0 -> 918
    ok &= (r3 == 918);
    return ok;
}

int main(void) {
    printf("%d\n", check_win64_caller(win_bridge, win_float_pressure, win_overaligned));
    return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("off_win64_abi", ir, c, opt).trim(), "1", "{opt:?}");
    }
}

/// A three-way comparison against a constant that `emit_icmp` would turn
/// into another test (`x >u 0xffff` as `tst x, #~0xffff`; `x >u i64::MAX`
/// as the sign of `x`) still reads `<` off the flags of a plain `cmp`:
/// it panicked on the `ne` of the `tst`, and returned 0 for every `x`
/// below `i64::MAX` with the sign test.
#[test]
fn three_way_comparison_against_mask_constant() {
    require_cc!();
    let fun = |name: &str, ty: &str, k: u64| {
        format!(
            "func @{name}({ty}) -> i64 export {{\nblock0(a: {ty}):\n  k = iconst.{ty} {k}\n  g = icmp ugt a, k\n  l = icmp ult a, k\n  \
             ge = uext.{ty} g\n  le = uext.{ty} l\n  d = isub ge, le\n{}}}\n",
            if ty == "i64" { "  return d\n" } else { "  r = sext.i64 d\n  return r\n" }
        )
    };
    let ir = fun("c16", "i64", 0xffff) + &fun("cmax", "i64", i64::MAX as u64) + &fun("w31", "i32", 0x7fff_ffff) + &fun("w16", "i32", 0x1_0000);
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
int64_t c16(uint64_t); int64_t cmax(uint64_t); int64_t w31(uint32_t); int64_t w16(uint32_t);
int main(void) {
  uint64_t xs[] = {0, 1, 0xfffe, 0xffff, 0x10000, 0x7ffffffe, 0x7fffffff, 0x80000000, 0x7ffffffffffffffe, 0x7fffffffffffffff, 0x8000000000000000, ~0ull};
  for (int i = 0; i < 12; i++)
    printf("%" PRId64 "%" PRId64 "%" PRId64 "%" PRId64 " ", c16(xs[i]), cmax(xs[i]), w31((uint32_t)xs[i]), w16((uint32_t)xs[i]));
  printf("\n");
  return 0;
}
"#;
    let want = "-1-1-1-1 -1-1-1-1 -1-1-1-1 0-1-1-1 1-1-10 1-1-11 1-101 1-111 1-111 1011 11-1-1 1111 \n";
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("cmp3k", &ir, c, opt), want, "{opt:?}");
    }
}

/// A narrow three-way comparison with the constant on the left,
/// `(208 >u d) - (208 <u d)` for `d = byte - 48`: swapped to `d <u 208`,
/// it must still compare the zero-extended byte (`byte = 0` is `d = 208`,
/// equal, 0), not the 32-bit difference of a range check (-48, above).
#[test]
fn narrow_three_way_comparison_constant_left() {
    require_cc!();
    let ir = r#"
func @digit(i64) -> i64 export {
block0(p: i64):
  b = load.i8 p
  z = iconst.i8 48
  d = isub b, z
  k = iconst.i8 208
  g = icmp ugt k, d
  l = icmp ult k, d
  ge = uext.i64 g
  le = uext.i64 l
  r = isub ge, le
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
int64_t digit(const uint8_t *);
int main(void) {
  uint8_t xs[] = {0, 47, 48, 57, 255};
  for (int i = 0; i < 5; i++) printf("%" PRId64 " ", digit(&xs[i]));
  printf("\n");
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("cmp3n", ir, c, opt), "0 -1 1 1 1 \n", "{opt:?}");
    }
}

/// Verbatim `\x01` symbol names (as emitted by `bindgen` for C++ mangled
/// methods and statics, e.g. `rust-skia`) must resolve against C++ objects on
/// both Mach-O (`\x01__ZN...`) and ELF (`\x01_ZN...`).
#[test]
fn verbatim_x01_cpp_mangled_symbols_link_and_run() {
    require_cc!();
    let triple = forge::Triple::parse(&common::test_triple()).unwrap();
    if triple.format == forge_codegen::BinaryFormat::Coff {
        return;
    }
    let prefix = if triple.format == forge_codegen::BinaryFormat::MachO { "_" } else { "" };
    let sym_fn = format!("\x01{prefix}_ZN10ForgePaint8setColorEj");
    let sym_data = format!("\x01{prefix}_ZN10ForgePaint10kInitColorE");
    let ir = format!(
        r#"
decl @{sym_fn}(i64, i32) import
data @{sym_data} import rodata align 4 = ""
func @call_cpp_paint(i64) -> i32 export {{
block0(p: i64):
  gp = symbol_addr @{sym_data}
  c0 = load.i32 gp
  one = iconst.i32 1
  c1 = iadd c0, one
  call @{sym_fn}(p, c1)
  return c1
}}
"#
    );
    let cxx = r#"
#include <cstdio>
#include <cstdint>

struct ForgePaint {
    uint32_t color;
    static const uint32_t kInitColor;
    void setColor(uint32_t c);
};

const uint32_t ForgePaint::kInitColor = 0x12345670u;
void ForgePaint::setColor(uint32_t c) { this->color = c; }

extern "C" uint32_t call_cpp_paint(ForgePaint *p);

int main() {
    ForgePaint p{0};
    uint32_t ret = call_cpp_paint(&p);
    std::printf("%x %x\n", ret, p.color);
    return 0;
}
"#;
    assert_eq!(common::run_cpp("verbatim_cpp_x01", &ir, cxx), "12345671 12345671\n");
}

/// `va_start` of a Win64 variadic function points at the first variadic
/// argument's home slot. Each argument position is one 8-byte slot and an
/// `i128` fixed argument takes two (RCX and RDX), so the cursor must start at
/// R8, not at RDX. C cannot express the two-register `i128` of the Rust ABI on
/// Win64 (clang passes `__int128` indirectly and returns a 16-byte `__int128`
/// through a hidden sret pointer in RCX), so on Windows the interpreter is the
/// oracle: the same module is checked against the interpreter only. Elsewhere
/// the SysV ABI happens to pass `__int128` in registers and return the pair in
/// RAX:RDX, so the C driver can also be compared against it.
#[test]
fn win64_va_start_counts_i128_argument_slots() {
    require_cc!();
    if common::aarch64() {
        return; // the Win64 ABI is x86-64 only
    }
    if common::test_triple().contains("windows") {
        // The C driver cannot call `t0` correctly on Windows: under the MS
        // ABI (GNU and MSVC alike) a 16-byte `__int128` return uses a hidden
        // sret pointer in RCX and `__int128` is passed by address, while
        // Forge's Win64 ABI takes the i128 in RCX:RDX and returns two i64 in
        // RAX:RDX, so the driver would read an unwritten buffer. The
        // interpreter result above is the oracle there.
        return;
    }
    let ir = r#"
func @va_first(i128, ...) -> i64 win64cc local {
block0(x: i128):
  p = variadic_start
  a = load.i64 p
  return a
}
func @t0(i128) -> i64, i64 export {
  sig0 = (i128, ... i64) -> i64 win64cc
block0(x: i128):
  y = iconst.i64 0x55aa
  fp = symbol_addr @va_first
  r = call_indirect sig0, fp(x, y)
  return r, y
}
"#;
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let id = m.decls.func_by_name("t0").unwrap();
    let x = 0x1234_5678_90ab_cdef_1122_3344_5566_7788u128;
    let vals = forge_interp::run_outcome(&m, id, &[forge_interp::Val::new(forge::ir::Type::I128, x)], 100_000)
        .result
        .unwrap();
    let expected = format!("{} {}\n", vals[0].bits as i64, vals[1].bits as i64);
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef struct { int64_t a, b; } R2;
R2 t0(__int128 x);
int main(void) {
  R2 r = t0((__int128)(((unsigned __int128)0x1234567890abcdefULL << 64) | 0x1122334455667788ULL));
  printf("%lld %lld\n", (long long)r.a, (long long)r.b);
  return 0;
}
"#;
    assert_eq!(expected, common::run("win64_va_i128", ir, c));
}

/// A System V x86-64 variadic definition: `variadic_start` is the address
/// of a `va_list` whose offsets skip the registers of the named parameters,
/// with every free argument register in the register save area and the
/// stack arguments behind the named ones (AMD64 ABI 3.5.7). C passes
/// integers and doubles through the registers and past them.
#[test]
fn sysv_variadic_definition_reads_registers_and_stack() {
    require_cc!();
    let triple = common::test_triple();
    if !triple.starts_with("x86_64") || triple.contains("-windows-") {
        eprintln!("skipping: not a System V x86-64 target");
        return;
    }
    // `va_arg` for one class: the offset field at `field` steps by `step`
    // through the save area up to `limit`, then the stack takes over.
    let next = |name: &str, ty: &str, field: u32, step: u32, limit: u32| {
        format!(
            "func @{name}(i64) -> {ty} local {{
block0(l: i64):
  off = load.i32 l+{field}
  lim = iconst.i32 {limit}
  fits = icmp ule off, lim
  brif fits, block1, block2
block1:
  area = load.i64 l+16
  wide = uext.i64 off
  reg = iadd area, wide
  step = iconst.i32 {step}
  after = iadd off, step
  store after, l+{field}
  jump block3(reg)
block2:
  mem = load.i64 l+8
  eight = iconst.i64 8
  rest = iadd mem, eight
  store rest, l+8
  jump block3(mem)
block3(p: i64):
  x = load.{ty} p
  return x
}}
"
        )
    };
    // acc = acc * 3 + next, over `count` integers.
    let ints = |name: &str, params: &str, names: &str, start: &str, count: usize| {
        let entry = if names.is_empty() { "block0".to_string() } else { format!("block0({names})") };
        let mut body = format!("func @{name}({params}...) -> i64 export {{\n{entry}:\n  l = variadic_start\n  three = iconst.i64 3\n");
        let mut acc = start.to_string();
        for k in 0..count {
            body += &format!("  x{k} = call @next_int(l)\n  m{k} = imul {acc}, three\n  a{k} = iadd m{k}, x{k}\n");
            acc = format!("a{k}");
        }
        body + &format!("  return {acc}\n}}\n")
    };
    // acc = acc * 0.5 + next over ten doubles, with one integer added
    // after the fourth: the two halves of the save area advance on
    // their own.
    let mut doubles = "func @ir_doubles(f64, ...) -> f64 export {\nblock0(first: f64):\n  l = variadic_start\n  half = fconst.f64 0x3fe0000000000000\n".to_string();
    let mut acc = "first".to_string();
    for k in 0..10 {
        if k == 4 {
            doubles += &format!("  i = call @next_int(l)\n  fi = stof.f64 i\n  ai = fadd {acc}, fi\n");
            acc = "ai".into();
        }
        doubles += &format!("  x{k} = call @next_f64(l)\n  m{k} = fmul {acc}, half\n  a{k} = fadd m{k}, x{k}\n");
        acc = format!("a{k}");
    }
    doubles += &format!("  return {acc}\n}}\n");
    let ir = [
        next("next_int", "i64", 0, 8, 40),
        next("next_f64", "f64", 4, 16, 160),
        ints("ir_ints", "i64, ", "first: i64", "first", 8),
        ints("ir_seven", "i64, i64, i64, i64, i64, i64, i64, ", "a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64", "g", 3),
        ints("ir_none", "", "", "three", 7),
        doubles,
    ]
    .concat();
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t ir_ints(int64_t, ...);
int64_t ir_seven(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, ...);
int64_t ir_none(int, ...);
double ir_doubles(double, ...);
int main(void) {
  printf("%lld\n", (long long)ir_ints(1, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL, 8LL, 9LL));
  printf("%lld\n", (long long)ir_seven(1, 2, 3, 4, 5, 6, 7, 8LL, 9LL, 10LL));
  printf("%lld\n", (long long)ir_none(11, 12LL, 13LL, 14LL, 15LL, 16LL, 17LL));
  printf("%.6f\n", ir_doubles(1.0, 2.0, 3.0, 4.0, 5.0, 100LL, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0));
  return 0;
}
"#;
    let fold = |start: i64, xs: &[i64]| xs.iter().fold(start, |acc, x| acc * 3 + x);
    let mut d = 1.0f64;
    for x in [2.0, 3.0, 4.0, 5.0] {
        d = d * 0.5 + x;
    }
    d += 100.0;
    for x in [6.0, 7.0, 8.0, 9.0, 10.0, 11.0] {
        d = d * 0.5 + x;
    }
    let want = format!(
        "{}\n{}\n{}\n{d:.6}\n",
        fold(1, &[2, 3, 4, 5, 6, 7, 8, 9]),
        fold(7, &[8, 9, 10]),
        // `ir_none` has no named parameter: C's `int` is its first anonymous one.
        fold(3, &[11, 12, 13, 14, 15, 16, 17]),
    );
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("sysv_va_def", &ir, c, opt), want, "{opt:?}");
    }
}
