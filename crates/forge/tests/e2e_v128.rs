//! 128-bit vector values (`v128`) end to end, checked against clang's
//! `uint8x16_t` / `__int128`: ABI (registers, stack slots, returns, indirect
//! and multi-value calls), values live across calls (Apple arm64 preserves
//! only the low 64 bits of v8-v15), 16-byte spills under register pressure,
//! block parameters with parallel-move cycles, unaligned loads/stores and
//! `bitcast` to/from `i128`.

mod common;

/// Shared C driver prelude: vector construction and checks. `main` ends with
/// `DONE()`, which exits non-zero on failure (the harness then prints the
/// disassembly).
const PRELUDE: &str = r#"
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8x16_t V;
typedef unsigned __int128 U128;
static int fails;
static V mk(int s) {
  uint8_t b[16];
  for (int k = 0; k < 16; k++) b[k] = (uint8_t)(s * 37 + k * 11 + 1);
  return vld1q_u8(b);
}
static void dumpv(const void *p) {
  const uint8_t *b = p;
  for (int k = 0; k < 16; k++) printf("%02x", b[k]);
}
static void chk(const char *what, int i, V got, V want) {
  if (memcmp(&got, &want, 16)) {
    fails++;
    printf("FAIL %s[%d]: got ", what, i);
    dumpv(&got);
    printf(" want ");
    dumpv(&want);
    printf("\n");
  }
}
static void chk_mem(const char *what, const void *got, const void *want, size_t n) {
  if (memcmp(got, want, n)) {
    fails++;
    printf("FAIL %s: memory differs\n", what);
    for (size_t k = 0; k < n; k++)
      if (((const uint8_t *)got)[k] != ((const uint8_t *)want)[k]) {
        printf("  first difference at byte %zu: %02x vs %02x\n", k, ((const uint8_t *)got)[k], ((const uint8_t *)want)[k]);
        break;
      }
  }
}
static void chk_i(const char *what, int i, int64_t got, int64_t want) {
  if (got != want) {
    fails++;
    printf("FAIL %s[%d]: got %lld want %lld\n", what, i, (long long)got, (long long)want);
  }
}
/* Clobbers every vector register completely. Declaring v8-v15 clobbered
   makes clang save/restore only their low 64 bits (d8-d15), exactly what the
   ABI promises: their high halves come back as 0xa5 garbage. */
#define CLOBBER_ALL_V() asm volatile( \
  "movi v0.16b, #0xa5\n movi v1.16b, #0xa5\n movi v2.16b, #0xa5\n movi v3.16b, #0xa5\n" \
  "movi v4.16b, #0xa5\n movi v5.16b, #0xa5\n movi v6.16b, #0xa5\n movi v7.16b, #0xa5\n" \
  "movi v8.16b, #0xa5\n movi v9.16b, #0xa5\n movi v10.16b, #0xa5\n movi v11.16b, #0xa5\n" \
  "movi v12.16b, #0xa5\n movi v13.16b, #0xa5\n movi v14.16b, #0xa5\n movi v15.16b, #0xa5\n" \
  "movi v16.16b, #0xa5\n movi v17.16b, #0xa5\n movi v18.16b, #0xa5\n movi v19.16b, #0xa5\n" \
  "movi v20.16b, #0xa5\n movi v21.16b, #0xa5\n movi v22.16b, #0xa5\n movi v23.16b, #0xa5\n" \
  "movi v24.16b, #0xa5\n movi v25.16b, #0xa5\n movi v26.16b, #0xa5\n movi v27.16b, #0xa5\n" \
  "movi v28.16b, #0xa5\n movi v29.16b, #0xa5\n movi v30.16b, #0xa5\n movi v31.16b, #0xa5\n" \
  ::: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
      "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31", "memory")
__attribute__((noinline)) V c_bump(V a, int64_t i) {
  CLOBBER_ALL_V();
  return vaddq_u8(a, vdupq_n_u8((uint8_t)i));
}
__attribute__((noinline)) void c_clobber(void) { CLOBBER_ALL_V(); }
#define DONE() do { printf("done %d\n", fails); return fails != 0; } while (0)
"#;

/// Runs at O0 and O2 (the optimizer must keep v128 code valid too).
fn check(name: &str, ir: &str, c: &str) {
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("{name}_{tag}"), ir, &format!("{PRELUDE}{c}"), opt);
        assert!(out.trim_end().ends_with("done 0"), "{name} ({tag}):\n{out}");
    }
}

#[test]
fn v128_identity_return_indirect_multi() {
    require_cc!();
    let ir = r#"
func @id(v128) -> v128 export {
block0(a: v128):
  return a
}
func @second(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  return b
}
func @swap_store(v128, v128, i64) export {
block0(a: v128, b: v128, p: i64):
  store b, p
  store a, p+16
  return
}
func @call_ind(i64, v128, v128) -> v128 export {
  sig0 = (v128, v128) -> v128
block0(fp: i64, a: v128, b: v128):
  r = call_indirect sig0, fp(b, a)
  return r
}
func @multi(v128, f64, v128) -> v128, f64, v128 local {
block0(a: v128, d: f64, b: v128):
  return b, d, a
}
func @use_multi(v128, f64, v128, i64) -> v128 export {
block0(a: v128, d: f64, b: v128, out: i64):
  x, e, y = call @multi(a, d, b)
  store x, out
  store e, out+16
  store y, out+32
  return x
}
"#;
    let c = r#"
V id(V); V second(V, V); void swap_store(V, V, void *); V call_ind(void *, V, V);
V use_multi(V, double, V, void *);
static V c_sub(V a, V b) { return vsubq_u8(a, b); }
int main(void) {
  V a = mk(1), b = mk(2);
  chk("id", 0, id(a), a);
  chk("id", 1, id(b), b);
  chk("second", 0, second(a, b), b);
  uint8_t buf[48];
  swap_store(a, b, buf);
  chk_mem("swap_store.b", buf, &b, 16);
  chk_mem("swap_store.a", buf + 16, &a, 16);
  chk("call_ind", 0, call_ind((void *)c_sub, a, b), vsubq_u8(b, a));
  V r = use_multi(a, 2.5, b, buf);
  double d;
  memcpy(&d, buf + 16, 8);
  chk("use_multi.ret", 0, r, b);
  chk_mem("use_multi.x", buf, &b, 16);
  chk_mem("use_multi.y", buf + 32, &a, 16);
  if (d != 2.5) { fails++; printf("FAIL use_multi.d %f\n", d); }
  DONE();
}
"#;
    check("v128_identity", ir, c);
}

/// Signature with 12 vectors (8 vector registers are shared with the f64
/// args, so 6 vectors, one f64 and the f32 go on the stack), interleaved
/// with f64/i64/f32 args.
const MANY: &[(&str, &str)] = &[
    ("out", "i64"),
    ("v0", "v128"),
    ("d0", "f64"),
    ("v1", "v128"),
    ("v2", "v128"),
    ("x0", "i64"),
    ("v3", "v128"),
    ("v4", "v128"),
    ("d1", "f64"),
    ("v5", "v128"),
    ("v6", "v128"),
    ("v7", "v128"),
    ("v8", "v128"),
    ("d2", "f64"),
    ("v9", "v128"),
    ("x1", "i64"),
    ("v10", "v128"),
    ("s0", "f32"),
    ("v11", "v128"),
];

/// Byte offset in the dump buffer where each argument is stored.
fn dump_off(name: &str) -> u32 {
    if let Some(k) = name.strip_prefix('v') {
        return 16 * k.parse::<u32>().unwrap();
    }
    match name {
        "d0" => 192,
        "d1" => 200,
        "d2" => 208,
        "x0" => 216,
        "x1" => 224,
        "s0" => 232,
        _ => unreachable!(),
    }
}

#[test]
fn v128_many_args_stack_and_reordering() {
    require_cc!();
    let sig = format!("({})", MANY.iter().map(|(_, t)| *t).collect::<Vec<_>>().join(", "));
    let params = MANY.iter().map(|(n, t)| format!("{n}: {t}")).collect::<Vec<_>>().join(", ");
    let mut ir = format!("decl @c_dump{sig} -> v128 import\n");
    // IR callee: dumps every argument, returns v11 (a stack argument).
    ir += &format!("func @ir_dump{sig} -> v128 export {{\nblock0({params}):\n");
    for (n, _) in &MANY[1..] {
        ir += &format!("  store {n}, out+{}\n", dump_off(n));
    }
    ir += "  return v11\n}\n";
    // IR caller: forwards to C with the vectors reversed, the doubles
    // rotated and the integers swapped.
    let perm = |n: &str| -> String {
        if let Some(k) = n.strip_prefix('v') {
            return format!("v{}", 11 - k.parse::<u32>().unwrap());
        }
        match n {
            "d0" => "d1".into(),
            "d1" => "d2".into(),
            "d2" => "d0".into(),
            "x0" => "x1".into(),
            "x1" => "x0".into(),
            n => n.into(),
        }
    };
    let args = MANY.iter().map(|(n, _)| perm(n)).collect::<Vec<_>>().join(", ");
    ir += &format!("func @ir_rev{sig} -> v128 export {{\nblock0({params}):\n  r = call @c_dump({args})\n  return r\n}}\n");

    let cty = |t: &str| match t {
        "i64" => "int64_t",
        "f64" => "double",
        "f32" => "float",
        "v128" => "V",
        _ => unreachable!(),
    };
    let cparams = MANY
        .iter()
        .map(|(n, t)| if *n == "out" { "uint8_t *out".to_string() } else { format!("{} {n}", cty(t)) })
        .collect::<Vec<_>>()
        .join(", ");
    let ctys = MANY.iter().map(|(n, t)| if *n == "out" { "uint8_t *" } else { cty(t) }).collect::<Vec<_>>().join(", ");
    let mut c = format!("V ir_dump({ctys});\nV ir_rev({ctys});\nV c_dump({cparams}) {{\n");
    for (n, t) in &MANY[1..] {
        c += &format!("  memcpy(out + {}, &{n}, sizeof({}));\n", dump_off(n), cty(t));
    }
    c += "  return veorq_u8(v11, v0);\n}\n";
    let call_args = |f: &str, out: &str| {
        let a = MANY
            .iter()
            .map(|(n, _)| match *n {
                "out" => out.to_string(),
                n if n.starts_with('v') => format!("v[{}]", &n[1..]),
                "d0" => "1.5".into(),
                "d1" => "-2.25".into(),
                "d2" => "1e300".into(),
                "x0" => "-77".into(),
                "x1" => "0x123456789abcdefLL".into(),
                "s0" => "3.5f".into(),
                _ => unreachable!(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("{f}({a})")
    };
    c += &format!(
        r#"
int main(void) {{
  V v[12];
  for (int k = 0; k < 12; k++) v[k] = mk(k + 3);
  uint8_t want[240], got[240];
  memset(want, 0, sizeof want);
  memset(got, 0, sizeof got);
  V r1 = {c_ref};
  V r2 = {ir_dump};
  chk_mem("ir_dump", got, want, 236);
  chk("ir_dump.ret", 0, r2, v[11]);
  (void)r1;
  /* ir_rev: c_dump sees the permuted arguments. */
  uint8_t want2[240], got2[240];
  memset(want2, 0, sizeof want2);
  memset(got2, 0, sizeof got2);
  for (int k = 0; k < 12; k++) memcpy(want2 + 16 * k, &v[11 - k], 16);
  double d[3] = {{-2.25, 1e300, 1.5}};
  int64_t x[2] = {{0x123456789abcdefLL, -77}};
  float s = 3.5f;
  memcpy(want2 + 192, d, 24);
  memcpy(want2 + 216, x, 16);
  memcpy(want2 + 232, &s, 4);
  V r3 = {ir_rev};
  chk_mem("ir_rev", got2, want2, 236);
  chk("ir_rev.ret", 0, r3, veorq_u8(v[0], v[11]));
  DONE();
}}
"#,
        c_ref = call_args("c_dump", "want"),
        ir_dump = call_args("ir_dump", "got"),
        ir_rev = call_args("ir_rev", "got2"),
    );
    check("v128_many_args", &ir, &c);
}

#[test]
fn v128_live_across_calls() {
    require_cc!();
    // Four vectors and two doubles stay live across two calls per iteration;
    // the callee destroys the high halves of v8-v15 (and everything else).
    let ir = r#"
decl @c_bump(v128, i64) -> v128 import
decl @c_clobber() import
func @across(v128, v128, v128, v128, f64, f64, i64, i64) -> v128 export {
block0(a: v128, b: v128, c: v128, d: v128, f: f64, g: f64, n: i64, out: i64):
  z = iconst.i64 0
  jump block1(z, a, f)
block1(i: i64, acc: v128, h: f64):
  cc = icmp ult i, n
  brif cc, block2, block3
block2:
  r = call @c_bump(acc, i)
  r2 = call @c_bump(b, i)
  call @c_clobber()
  sh = iconst.i64 6
  o = ishl i, sh
  p = iadd out, o
  store r, p
  store r2, p+16
  store c, p+32
  store d, p+48
  h2 = fadd h, g
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, r, h2)
block3:
  store h, out-16
  store b, out-32
  return acc
}
func @keep_one(v128, i64) -> v128 export {
block0(a: v128, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cc = icmp ult i, n
  brif cc, block2, block3
block2:
  call @c_clobber()
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return a
}
"#;
    let c = r#"
V across(V, V, V, V, double, double, int64_t, void *);
V keep_one(V, int64_t);
int main(void) {
  V a = mk(1), b = mk(2), c = mk(3), d = mk(4);
  enum { N = 9 };
  static uint8_t buf[32 + 64 * N];
  uint8_t *out = buf + 32;
  V r = across(a, b, c, d, 0.5, 1.25, N, out);
  V acc = a;
  for (int i = 0; i < N; i++) {
    acc = vaddq_u8(acc, vdupq_n_u8((uint8_t)i));
    V r2 = vaddq_u8(b, vdupq_n_u8((uint8_t)i));
    V got;
    memcpy(&got, out + 64 * i, 16); chk("acc", i, got, acc);
    memcpy(&got, out + 64 * i + 16, 16); chk("bump(b)", i, got, r2);
    memcpy(&got, out + 64 * i + 32, 16); chk("c", i, got, c);
    memcpy(&got, out + 64 * i + 48, 16); chk("d", i, got, d);
  }
  chk("ret", 0, r, acc);
  double h;
  memcpy(&h, out - 16, 8);
  if (h != 0.5 + N * 1.25) { fails++; printf("FAIL h = %f\n", h); }
  V gb;
  memcpy(&gb, out - 32, 16);
  chk("b", 0, gb, b);
  chk("keep_one", 0, keep_one(mk(9), 3), mk(9));
  chk("keep_one", 1, keep_one(mk(10), 0), mk(10));
  DONE();
}
"#;
    check("v128_across_calls", ir, c);
}

#[test]
fn v128_register_pressure_spills() {
    require_cc!();
    // 40 vectors plus 8 doubles live at once (> 32 vector registers), with
    // and without a call in the middle; stored back in reverse order.
    const NV: usize = 40;
    const NF: usize = 8;
    let mut ir = String::from("decl @c_clobber() import\n");
    for (name, call) in [("pressure", false), ("pressure_call", true)] {
        ir += &format!("func @{name}(i64, i64) export {{\nblock0(src: i64, dst: i64):\n");
        for k in 0..NV {
            ir += &format!("  v{k} = load.v128 src+{}\n", 16 * k);
        }
        for k in 0..NF {
            ir += &format!("  f{k} = load.f64 src+{}\n", 16 * NV + 8 * k);
        }
        if call {
            ir += "  call @c_clobber()\n";
        }
        for k in 0..NV {
            ir += &format!("  store v{k}, dst+{}\n", 16 * (NV - 1 - k));
        }
        for k in 0..NF {
            ir += &format!("  store f{k}, dst+{}\n", 16 * NV + 8 * (NF - 1 - k));
        }
        ir += "  return\n}\n";
    }
    // Pressure inside a loop: 34 loop-carried vectors + an f64 (some block
    // parameters live in spill slots: stack-to-stack 128-bit moves).
    const NL: usize = 34;
    ir += "func @rot_loop(i64, i64, i64) export {\nblock0(src: i64, dst: i64, n: i64):\n";
    for k in 0..NL {
        ir += &format!("  a{k} = load.v128 src+{}\n", 16 * k);
    }
    ir += "  fz = fconst.f64 0x0\n  z = iconst.i64 0\n";
    let list = |p: &str, rot: usize| (0..NL).map(|k| format!("{p}{}", (k + rot) % NL)).collect::<Vec<_>>().join(", ");
    ir += &format!("  jump block1(z, fz, {})\n", list("a", 0));
    let params = (0..NL).map(|k| format!("b{k}: v128")).collect::<Vec<_>>().join(", ");
    ir += &format!("block1(i: i64, h: f64, {params}):\n  cc = icmp ult i, n\n  brif cc, block2, block3\n");
    ir += &format!(
        "block2:\n  one = iconst.i64 1\n  i2 = iadd i, one\n  fo = fconst.f64 0x3ff0000000000000\n  h2 = fadd h, fo\n  jump block1(i2, h2, {})\n",
        list("b", 1)
    );
    ir += "block3:\n";
    for k in 0..NL {
        ir += &format!("  store b{k}, dst+{}\n", 16 * k);
    }
    ir += &format!("  store h, dst+{}\n  return\n}}\n", 16 * NL);
    let c = format!(
        r#"
void pressure(void *, void *);
void pressure_call(void *, void *);
void rot_loop(void *, void *, int64_t);
int main(void) {{
  enum {{ NV = {NV}, NF = {NF}, NL = {NL} }};
  static uint8_t src[16 * NV + 8 * NF], dst[16 * NV + 8 * NF], want[16 * NV + 8 * NF];
  for (int k = 0; k < (int)sizeof src; k++) src[k] = (uint8_t)(k * 7 + 3);
  for (int k = 0; k < NV; k++) memcpy(want + 16 * (NV - 1 - k), src + 16 * k, 16);
  for (int k = 0; k < NF; k++) memcpy(want + 16 * NV + 8 * (NF - 1 - k), src + 16 * NV + 8 * k, 8);
  memset(dst, 0, sizeof dst);
  pressure(src, dst);
  chk_mem("pressure", dst, want, sizeof dst);
  memset(dst, 0, sizeof dst);
  pressure_call(src, dst);
  chk_mem("pressure_call", dst, want, sizeof dst);
  for (int n = 0; n < 40; n += 7) {{
    static uint8_t out[16 * NL + 8], w[16 * NL + 8];
    for (int k = 0; k < NL; k++) memcpy(w + 16 * k, src + 16 * ((k + n) % NL), 16);
    double h = n;
    memcpy(w + 16 * NL, &h, 8);
    memset(out, 0, sizeof out);
    rot_loop(src, out, n);
    chk_mem("rot_loop", out, w, sizeof out);
  }}
  DONE();
}}
"#
    );
    check("v128_pressure", &ir, &c);
}

#[test]
fn v128_block_params_cycles() {
    require_cc!();
    // Loop with a diamond: odd iterations swap (x, y), even ones rotate
    // (x, y, z); the join block passes everything on, plus a swap of the two
    // doubles. Every edge carries a parallel move with a 128-bit cycle.
    let ir = r#"
func @perm(v128, v128, v128, f64, f64, i64, i64) -> v128 export {
block0(a: v128, b: v128, c: v128, d: f64, e: f64, n: i64, out: i64):
  z = iconst.i64 0
  jump block1(z, a, b, c, d, e)
block1(i: i64, x: v128, y: v128, w: v128, p: f64, q: f64):
  cc = icmp ult i, n
  brif cc, block2, block9
block2:
  one = iconst.i64 1
  t = band i, one
  brif t, block3(y, x, w), block4(w, x, y)
block3(x3: v128, y3: v128, w3: v128):
  jump block5(x3, y3, w3)
block4(x4: v128, y4: v128, w4: v128):
  jump block5(x4, y4, w4)
block5(x5: v128, y5: v128, w5: v128):
  one5 = iconst.i64 1
  i5 = iadd i, one5
  jump block1(i5, x5, y5, w5, q, p)
block9:
  store y, out
  store w, out+16
  store p, out+32
  store q, out+40
  return x
}
"#;
    let c = r#"
V perm(V, V, V, double, double, int64_t, void *);
int main(void) {
  for (int n = 0; n < 12; n++) {
    V x = mk(1), y = mk(2), w = mk(3), t;
    double p = 1.5, q = -7.0, s;
    for (int i = 0; i < n; i++) {
      if (i & 1) { t = x; x = y; y = t; }
      else { t = x; x = w; w = y; y = t; }
      s = p; p = q; q = s;
    }
    uint8_t out[48];
    V r = perm(mk(1), mk(2), mk(3), 1.5, -7.0, n, out);
    V gy, gw;
    double gp, gq;
    memcpy(&gy, out, 16); memcpy(&gw, out + 16, 16); memcpy(&gp, out + 32, 8); memcpy(&gq, out + 40, 8);
    chk("x", n, r, x);
    chk("y", n, gy, y);
    chk("w", n, gw, w);
    if (gp != p || gq != q) { fails++; printf("FAIL p/q at n=%d: %f %f\n", n, gp, gq); }
  }
  DONE();
}
"#;
    check("v128_cycles", ir, c);
}

#[test]
fn v128_unaligned_loads_stores() {
    require_cc!();
    let ir = r#"
func @copy_offsets(i64, i64) export {
block0(src: i64, dst: i64):
  a = load.v128 src+1
  store a, dst+3
  b = load.v128 src+17
  store b, dst+40
  c = load.v128 src+255
  store c, dst+300
  d = load.v128 src+4000
  store d, dst+4097
  e = load.v128 src+70001
  store e, dst+65520
  f = load.v128 src-5
  store f, dst+70000
  g = load.v128 src-256
  store g, dst-256
  return
}
func @scaled_index(i64, i64, i64) -> v128 export {
block0(base: i64, i: i64, dst: i64):
  four = iconst.i64 4
  o = ishl i, four
  p = iadd base, o
  v = load.v128 p
  four2 = iconst.i64 4
  o2 = ishl i, four2
  q = iadd dst, o2
  store v, q
  return v
}
func @reg_index(i64, i64) -> v128 export {
block0(base: i64, off: i64):
  p = iadd base, off
  v = load.v128 p
  return v
}
func @sext_index(i64, i32) -> v128 export {
block0(base: i64, k: i32):
  e = sext.i64 k
  p = iadd base, e
  v = load.v128 p
  return v
}
func @via_stack(v128, v128, i64) -> v128 export {
  ss0 = slot 80 align 16
block0(a: v128, b: v128, k: i64):
  s = stack_addr ss0
  store b, s
  store b, s+16
  store b, s+32
  store b, s+48
  store b, s+64
  store a, s+3
  store b, s+33
  p = iadd s, k
  v = load.v128 p
  w = load.v128 s+3
  store v, s+48
  store w, s+64
  r = load.v128 s+48
  return r
}
"#;
    let c = r#"
void copy_offsets(void *, void *);
V scaled_index(void *, int64_t, void *);
V reg_index(void *, int64_t);
V sext_index(void *, int32_t);
V via_stack(V, V, int64_t);
static V ld(const uint8_t *p) { V v; memcpy(&v, p, 16); return v; }
int main(void) {
  enum { N = 80000 };
  uint8_t *sbuf = malloc(N), *dbuf = malloc(N), *want = malloc(N);
  for (int k = 0; k < N; k++) sbuf[k] = (uint8_t)(k * 13 + (k >> 8));
  uint8_t *src = sbuf + 512, *dst = dbuf + 512;
  memset(dbuf, 0, N);
  memset(want, 0, N);
  uint8_t *w = want + 512;
  static const int so[] = {1, 17, 255, 4000, 70001, -5, -256};
  static const int dof[] = {3, 40, 300, 4097, 65520, 70000, -256};
  for (int k = 0; k < 7; k++) memcpy(w + dof[k], src + so[k], 16);
  copy_offsets(src, dst);
  chk_mem("copy_offsets", dbuf, want, N);
  memset(dbuf, 0, N);
  for (int i = 0; i < 5; i++) {
    V v = scaled_index(src, i, dst);
    chk("scaled_index", i, v, ld(src + 16 * i));
    chk("scaled_index.store", i, ld(dst + 16 * i), ld(src + 16 * i));
    chk("reg_index", i, reg_index(src, 3 * i + 1), ld(src + 3 * i + 1));
    chk("sext_index", i, sext_index(src, -7 * i - 1), ld(src - 7 * i - 1));
  }
  /* via_stack: slot bytes 3..18 = a, 33..48 = b; load at k. */
  V a = mk(5), b = mk(6);
  uint8_t slot[80];
  for (int k = 0; k < 80; k += 16) memcpy(slot + k, &b, 16);
  memcpy(slot + 3, &a, 16);
  memcpy(slot + 33, &b, 16);
  for (int k = 3; k <= 33; k += 5) chk("via_stack", k, via_stack(a, b, k), ld(slot + k));
  DONE();
}
"#;
    check("v128_unaligned", ir, c);
}

#[test]
fn v128_bitcast_i128() {
    require_cc!();
    let ir = r#"
func @to_i128(v128) -> i128 export {
block0(a: v128):
  r = bitcast.i128 a
  return r
}
func @from_i128(i128) -> v128 export {
block0(a: i128):
  r = bitcast.v128 a
  return r
}
func @add_i128(v128, i128) -> v128 export {
block0(a: v128, k: i128):
  x = bitcast.i128 a
  y = iadd x, k
  r = bitcast.v128 y
  return r
}
func @consts(i64) -> v128 export {
block0(sel: i64):
  k1 = iconst.i128 -2
  k2 = iconst.i128 5
  z = iconst.i64 0
  c = icmp ne sel, z
  k = select c, k1, k2
  r = bitcast.v128 k
  return r
}
func @const_small() -> v128 export {
block0:
  k = iconst.i128 1234567
  r = bitcast.v128 k
  return r
}
func @lo_only(v128) -> i64 export {
block0(a: v128):
  x = bitcast.i128 a
  t = trunc.i64 x
  return t
}
func @hi_only(v128) -> i64 export {
block0(a: v128):
  x = bitcast.i128 a
  s = iconst.i128 64
  h = ushr x, s
  t = trunc.i64 h
  return t
}
func @mem_roundtrip(i64) -> i128 export {
block0(p: i64):
  v = load.v128 p+1
  x = bitcast.i128 v
  one = iconst.i128 1
  y = ishl x, one
  w = bitcast.v128 y
  store w, p+21
  return y
}
decl @c_bump(v128, i64) -> v128 import
func @loop_mix(v128, i64) -> v128 export {
block0(a: v128, n: i64):
  z = iconst.i64 0
  jump block1(z, a)
block1(i: i64, v: v128):
  cc = icmp ult i, n
  brif cc, block2, block3
block2:
  x = bitcast.i128 v
  k1 = iconst.i128 1
  s64 = iconst.i128 64
  kh = ishl k1, s64
  k3 = iconst.i128 3
  k = bor kh, k3
  y = iadd x, k
  w = bitcast.v128 y
  r = call @c_bump(w, i)
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, r)
block3:
  return v
}
"#;
    let c = r#"
U128 to_i128(V); V from_i128(U128); V add_i128(V, U128); V consts(int64_t); V const_small(void);
int64_t lo_only(V); int64_t hi_only(V); U128 mem_roundtrip(void *); V loop_mix(V, int64_t);
static U128 u(V v) { U128 x; memcpy(&x, &v, 16); return x; }
static V v_of(U128 x) { V v; memcpy(&v, &x, 16); return v; }
static void chk_u(const char *what, int i, U128 got, U128 want) {
  if (got != want) {
    fails++;
    printf("FAIL %s[%d]: got %016llx%016llx want %016llx%016llx\n", what, i, (unsigned long long)(got >> 64),
           (unsigned long long)got, (unsigned long long)(want >> 64), (unsigned long long)want);
  }
}
int main(void) {
  for (int i = 0; i < 6; i++) {
    V a = mk(i * 5 + 1);
    U128 x = u(a);
    chk_u("to_i128", i, to_i128(a), x);
    chk("from_i128", i, from_i128(x * 3 + 1), v_of(x * 3 + 1));
    U128 k = ((U128)0xfedcba9876543210ULL << 64) | (0xffffffffffffffffULL - i);
    chk("add_i128", i, add_i128(a, k), v_of(x + k));
    chk_i("lo_only", i, lo_only(a), (int64_t)(uint64_t)x);
    chk_i("hi_only", i, hi_only(a), (int64_t)(uint64_t)(x >> 64));
  }
  chk("consts", 0, consts(1), v_of((U128)-2));
  chk("consts", 1, consts(0), v_of((U128)5));
  chk("const_small", 0, const_small(), v_of((U128)1234567));
  uint8_t buf[48];
  for (int k = 0; k < 48; k++) buf[k] = (uint8_t)(k * 29 + 5);
  U128 in;
  memcpy(&in, buf + 1, 16);
  U128 r = mem_roundtrip(buf);
  chk_u("mem_roundtrip", 0, r, in << 1);
  U128 st;
  memcpy(&st, buf + 21, 16);
  chk_u("mem_roundtrip.store", 0, st, in << 1);
  V v = mk(7);
  for (int i = 0; i < 5; i++) {
    U128 x = u(v) + (((U128)1 << 64) | 3);
    v = vaddq_u8(v_of(x), vdupq_n_u8((uint8_t)i));
  }
  chk("loop_mix", 0, loop_mix(mk(7), 5), v);
  DONE();
}
"#;
    check("v128_bitcast", &common::win64::c_fixture(ir), c);
}

#[test]
fn v128_rejected_uses_are_clean_errors() {
    // Windows ARM64 homes only x0-x7 for variadic functions, so va_arg has
    // no vector home area: a clear error, no panic. Darwin and AAPCS64 pass
    // a variadic vector like a named one.
    let ir = r#"
decl @vf(i64, ... v128) import
func @f(v128) export {
block0(a: v128):
  z = iconst.i64 0
  call @vf(z, a)
  return
}
"#;
    if !common::aarch64() {
        return; // Only the AArch64 backend has a vector ABI to reject.
    }
    let m = forge::ir::parse::parse_module(ir).unwrap();
    let opts = forge::CompileOptions { threads: 1, ..common::options() };
    let r = forge::compile_module(m, &opts);
    if common::test_triple().contains("-windows-") {
        let e = r.unwrap_err().to_string();
        assert!(e.contains("v128"), "{e}");
    } else {
        r.unwrap();
    }
}
