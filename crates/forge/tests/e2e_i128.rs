//! i128 legalization, checked against clang's `__int128`.

mod common;

#[test]
fn i128_ops_against_clang() {
    require_cc!();
    // (name, IR op, C expression over a, b of type __int128 / unsigned __int128)
    let bins: &[(&str, &str, &str)] = &[
        ("add", "iadd", "(U)a + (U)b"),
        ("sub", "isub", "(U)a - (U)b"),
        ("mul", "imul", "(U)a * (U)b"),
        ("and", "band", "a & b"),
        ("or", "bor", "a | b"),
        ("xor", "bxor", "a ^ b"),
        ("shl", "ishl", "(U)a << (b & 127)"),
        ("ushr", "ushr", "(U)a >> (b & 127)"),
        ("sshr", "sshr", "a >> (b & 127)"),
        ("rotl", "rotl", "((b & 127) ? (((U)a << (b & 127)) | ((U)a >> (128 - (b & 127)))) : (U)a)"),
        ("rotr", "rotr", "((b & 127) ? (((U)a >> (b & 127)) | ((U)a << (128 - (b & 127)))) : (U)a)"),
        ("smin", "smin", "(a < b ? a : b)"),
        ("umax", "umax", "((U)a > (U)b ? a : b)"),
        ("udiv", "udiv", "(U)a / (U)(b ? b : 1)"),
        ("urem", "urem", "(U)a % (U)(b ? b : 1)"),
        ("sdiv", "sdiv", "a / ((b && !(b == -1)) ? b : 7)"),
        ("srem", "srem", "a % ((b && !(b == -1)) ? b : 7)"),
    ];
    let ccs = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
    let cops = ["==", "!=", "<", "<=", ">", ">=", "<", "<=", ">", ">="];
    let mut ir = String::new();
    for (name, op, _) in bins {
        // Divisor fixups mirror the C expressions.
        let fix = match *name {
            "udiv" | "urem" => "  z = iconst.i128 0\n  one = iconst.i128 1\n  c = icmp eq b0, z\n  b = select c, one, b0\n",
            "sdiv" | "srem" => "  z = iconst.i128 0\n  m1 = iconst.i128 -1\n  s = iconst.i128 7\n  c1 = icmp eq b0, z\n  c2 = icmp eq b0, m1\n  c = bor c1, c2\n  b = select c, s, b0\n",
            _ => "  b = bor b0, b0\n",
        };
        ir += &format!("func @{name}(i128, i128) -> i128 export {{\nblock0(a: i128, b0: i128):\n{fix}  r = {op} a, b\n  return r\n}}\n");
    }
    for cc in ccs {
        ir += &format!("func @cmp_{cc}(i128, i128) -> i32 export {{\nblock0(a: i128, b: i128):\n  c = icmp {cc} a, b\n  r = uext.i32 c\n  return r\n}}\n");
        ir += &format!(
            "func @br_{cc}(i128, i128) -> i32 export {{\nblock0(a: i128, b: i128):\n  c = icmp {cc} a, b\n  brif c, block1, block2\nblock1:\n  one = iconst.i32 1\n  return one\nblock2:\n  z = iconst.i32 0\n  return z\n}}\n"
        );
    }
    ir += r#"
func @unops(i128, i64) -> i128 export {
block0(a: i128, sel: i64):
  c = clz.i128 a
  t = ctz.i128 a
  p = popcnt.i128 a
  s = bswap.i128 a
  v = bitrev.i128 a
  n = ineg.i128 a
  x = bnot.i128 a
  switch sel, block9 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7]
block1:
  return c
block2:
  return t
block3:
  return p
block4:
  return s
block5:
  return v
block6:
  return n
block7:
  return x
block9:
  return a
}
func @exts_a(i64) -> i128 export {
block0(a: i64):
  x = sext.i128 a
  return x
}
func @exts_b(i32, i8) -> i128 export {
block0(b: i32, c: i8):
  y = uext.i128 b
  z = sext.i128 c
  w = iadd y, z
  return w
}
func @truncs(i128) -> i64, i32 export {
block0(a: i128):
  x = trunc.i64 a
  y = trunc.i8 a
  z = sext.i32 y
  return x, z
}
func @memrt(i64, i128) -> i128 export {
block0(p: i64, a: i128):
  store a, p+16
  b = load.i128 p+16
  one = iconst.i128 1
  c = iadd b, one
  store c, p
  return c
}
func @stackargs(i64, i128, i64, i128, i128, i128, i128) -> i128 export {
block0(a: i64, b: i128, c: i64, d: i128, e: i128, f: i128, g: i128):
  x = sext.i128 a
  y = sext.i128 c
  s1 = iadd x, b
  s2 = iadd s1, y
  s3 = iadd s2, d
  s4 = bxor s3, e
  s5 = iadd s4, f
  s6 = isub s5, g
  return s6
}
func @caller(i128) -> i128 export {
block0(a: i128):
  one = iconst.i64 1
  two = iconst.i128 2
  r = call @stackargs(one, a, one, a, two, a, two)
  l = iconst.i128 1000
  q = call @udiv(r, l)
  return q
}
func @loop_sum(i64) -> i128 export {
block0(n: i64):
  z = iconst.i128 0
  zi = iconst.i64 0
  jump block1(zi, z)
block1(i: i64, acc: i128):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  big = iconst.i128 -1
  sh = iconst.i128 65
  b = ushr big, sh
  ii = uext.i128 i
  m = imul ii, b
  acc2 = iadd acc, m
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
    let vals = [
        "0", "1", "(I)-1", "2", "(I)-2", "63", "64", "65", "127", "128", "200", "((I)1 << 64)", "(((I)1 << 64) - 1)",
        "((I)0x0123456789abcdefLL << 64 | (U)0xfedcba9876543210ULL)", "((I)-1 << 100)", "(I)(((U)1 << 127) - 1)",
        "(I)((U)1 << 127)", "((I)12345 << 70)", "(I)0x8000000000000000ULL", "(I)-7",
    ];
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\ntypedef __int128 I; typedef unsigned __int128 U;\n");
    c += "static int fails;\nstatic void chk(const char *w, int i, int j, U got, U want) { if (got != want) { fails++; if (fails < 50) printf(\"FAIL %s %d %d got %016llx%016llx want %016llx%016llx\\n\", w, i, j, (unsigned long long)(got >> 64), (unsigned long long)got, (unsigned long long)(want >> 64), (unsigned long long)want); } }\n";
    for (name, _, _) in bins {
        c += &format!("I {name}(I, I);\n");
    }
    for cc in ccs {
        c += &format!("int cmp_{cc}(I, I); int br_{cc}(I, I);\n");
    }
    c += r#"
typedef struct { I a, b; } P;
I unops(I, int64_t);
I exts_a(int64_t); I exts_b(int32_t, int8_t);
typedef struct { int64_t a; int32_t b; } T2;
T2 truncs(I);
I memrt(I *, I);
I stackargs(int64_t, I, int64_t, I, I, I, I);
I caller(I);
I loop_sum(int64_t);
I udiv(I, I);
int main(void) {
"#;
    c += &format!("  I v[] = {{ {} }};\n  int n = sizeof v / sizeof v[0];\n", vals.join(", "));
    c += "  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {\n    I a = v[i], b = v[j];\n";
    for (name, _, expr) in bins {
        c += &format!("    chk(\"{name}\", i, j, (U){name}(a, b), (U)(I)({expr}));\n");
    }
    for (cc, op) in ccs.iter().zip(cops) {
        let (ca, cb) = if cc.starts_with('u') { ("(U)a", "(U)b") } else { ("a", "b") };
        c += &format!("    chk(\"cmp_{cc}\", i, j, cmp_{cc}(a, b), {ca} {op} {cb});\n    chk(\"br_{cc}\", i, j, br_{cc}(a, b), {ca} {op} {cb});\n");
    }
    c += "  }\n";
    c += r#"
  for (int i = 0; i < n; i++) {
    U a = (U)v[i];
    int clz = 0; while (clz < 128 && !((a << clz) >> 127)) clz++;
    int ctz = 0; while (ctz < 128 && !((a >> ctz) & 1)) ctz++;
    int pop = 0; for (int k = 0; k < 128; k++) pop += (a >> k) & 1;
    U bs = 0, br = 0; for (int k = 0; k < 16; k++) bs |= ((a >> (8 * k)) & 0xff) << (8 * (15 - k));
    for (int k = 0; k < 128; k++) br |= ((a >> k) & 1) << (127 - k);
    chk("clz", i, 0, unops(a, 0), clz); chk("ctz", i, 0, unops(a, 1), ctz); chk("popcnt", i, 0, unops(a, 2), pop);
    chk("bswap", i, 0, unops(a, 3), bs); chk("bitrev", i, 0, unops(a, 4), br); chk("neg", i, 0, unops(a, 5), -a);
    chk("not", i, 0, unops(a, 6), ~a); chk("passthrough", i, 0, unops(a, 9), a);
    T2 t = truncs(a); chk("trunc64", i, 0, (uint64_t)t.a, (uint64_t)a); chk("trunc8", i, 0, (U)(I)t.b, (U)(I)(int8_t)a);
    double d = (double)(I)a; float f = (float)a;
    typedef struct { double d; I i; } C1; typedef struct { float f; I i; } C2;
    (void)d; (void)f;
  }
  chk("sext64", 0, 0, exts_a(-5), (U)(I)-5); chk("uext32+sext8", 0, 0, exts_b(-1, -3), (U)0xffffffffu - 3);
  I buf[3]; memset(buf, 0, sizeof buf); I r = memrt(buf, v[13]);
  chk("memrt", 0, 0, r, (U)v[13] + 1); chk("mem0", 0, 0, buf[0], (U)v[13] + 1); chk("mem1", 0, 0, buf[1], (U)v[13]);
  I x = v[13];
  chk("stackargs", 0, 0, stackargs(-1, x, 3, x, (I)5 << 80, x, 9), (U)((((I)-1 + x + 3 + x) ^ ((I)5 << 80)) + x - 9));
  chk("caller", 0, 0, caller(x), (U)(((((I)1 + x + 1 + x) ^ 2) + x - 2)) / 1000);
  chk("loop", 0, 0, loop_sum(10), (U)45 * (((U)1 << 63) - 1));
  printf("%d\n", fails);
  return 0;
}
"#;
    // conversions and overflow checked separately below
    let out = common::run("i128", &common::win64::c_fixture(&ir), &c);
    assert_eq!(out, "0\n");
}

#[test]
fn i128_conversions_and_overflow() {
    require_cc!();
    let ir = r#"
func @s2d(i128) -> f64 export {
block0(a: i128):
  f = stof.f64 a
  return f
}
func @u2f(i128) -> f32 export {
block0(a: i128):
  f = utof.f32 a
  return f
}
func @d2s(f64) -> i128 export {
block0(d: f64):
  i = ftos_sat.i128 d
  return i
}
func @f2u(f32) -> i128 export {
block0(d: f32):
  i = ftou_sat.i128 d
  return i
}
func @ovf(i128, i128, i32) -> i32 export {
block0(a: i128, b: i128, k: i32):
  switch k, block4 [0: block1, 1: block2, 2: block3]
block1:
  r1, f1 = uadd_overflow a, b
  x1 = uext.i32 f1
  return x1
block2:
  r2, f2 = sadd_overflow a, b
  x2 = uext.i32 f2
  return x2
block3:
  r3, f3 = usub_overflow a, b
  x3 = uext.i32 f3
  return x3
block4:
  r4, f4 = ssub_overflow a, b
  x4 = uext.i32 f4
  return x4
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <math.h>
typedef __int128 I; typedef unsigned __int128 U;
double s2d(I); float u2f(U); I d2s(double); U f2u(float); int ovf(I, I, int);
int main(void) {
  int fails = 0;
  I v[] = { 0, 1, -1, (I)1 << 64, ((I)1 << 100) + 12345, -((I)3 << 90), (I)(((U)1 << 127) - 1), (I)((U)1 << 127) };
  for (int i = 0; i < 8; i++) {
    if (s2d(v[i]) != (double)v[i]) { printf("FAIL s2d %d\n", i); fails++; }
    if (u2f((U)v[i]) != (float)(U)v[i]) { printf("FAIL u2f %d\n", i); fails++; }
    for (int j = 0; j < 8; j++) {
      I a = v[i], b = v[j], r;
      int w0 = __builtin_add_overflow((U)a, (U)b, (U *)&r), w1 = __builtin_add_overflow(a, b, &r);
      int w2 = __builtin_sub_overflow((U)a, (U)b, (U *)&r), w3 = __builtin_sub_overflow(a, b, &r);
      if (ovf(a, b, 0) != w0 || ovf(a, b, 1) != w1 || ovf(a, b, 2) != w2 || ovf(a, b, 3) != w3) { printf("FAIL ovf %d %d\n", i, j); fails++; }
    }
  }
  double ds[] = { 0.0, -0.0, 1.5, -1.5, 1e20, -1e20, 1e38, -1e38, 1e40, -1e40, NAN, INFINITY, -INFINITY };
  for (int i = 0; i < 13; i++) {
    double d = ds[i];
    I want = isnan(d) ? 0 : d >= 0x1p127 ? (I)(((U)1 << 127) - 1) : d < -0x1p127 ? (I)((U)1 << 127) : (I)d;
    if (d2s(d) != want) { printf("FAIL d2s %d\n", i); fails++; }
    float f = (float)d;
    U wu = isnan(f) || f <= 0 ? 0 : f >= 0x1p128f ? ~(U)0 : (U)f;
    if (f2u(f) != wu) { printf("FAIL f2u %d\n", i); fails++; }
  }
  printf("%d\n", fails);
  return 0;
}
"#;
    assert_eq!(common::run("i128conv", &common::win64::c_fixture(ir), c), "0\n");
}

#[test]
fn widening_products_against_clang() {
    require_cc!();
    let ir = r#"
func @wmul_u(i64, i64) -> i128 export {
block0(a: i64, b: i64):
  x = uext.i128 a
  y = uext.i128 b
  r = imul x, y
  return r
}
func @wmul_s(i64, i64) -> i128 export {
block0(a: i64, b: i64):
  x = sext.i128 a
  y = sext.i128 b
  r = imul y, x
  return r
}
func @wmul_s32(i32, i32) -> i128 export {
block0(a: i32, b: i32):
  x = sext.i128 a
  y = sext.i128 b
  r = imul x, y
  return r
}
func @wmul_sk(i64) -> i128 export {
block0(a: i64):
  x = sext.i128 a
  k = iconst.i128 -1000003
  r = imul x, k
  return r
}
func @wmul_mixed(i64, i64) -> i128 export {
block0(a: i64, b: i64):
  x = sext.i128 a
  y = uext.i128 b
  r = imul x, y
  return r
}
func @fold_u(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  lo = imul a, b
  hi = umulhi b, a
  r = bxor lo, hi
  return r
}
func @fold_s(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  hi = smulhi a, b
  lo = imul b, a
  r = isub lo, hi
  return r
}
func @fold_u32(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  hi = umulhi a, b
  lo = imul a, b
  r = bxor lo, hi
  return r
}
func @two(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  l1 = imul a, b
  h1 = umulhi a, b
  l2 = imul c, d
  h2 = smulhi c, d
  x = bxor l1, h2
  y = isub h1, l2
  z = iadd x, y
  w = iadd z, c
  r = bxor w, d
  return r
}
func @hi_then_lo(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  hi = umulhi a, b
  t = iadd hi, a
  lo = imul a, t
  hi2 = umulhi a, b
  r = bxor lo, hi2
  return r
}
func @chain(i64, i64, i64) -> i64 export {
block0(s: i64, k: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, s)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  t = bxor acc, i
  lo = imul t, k
  hi = umulhi t, k
  acc2 = bxor lo, hi
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
typedef __int128 I; typedef unsigned __int128 U;
U wmul_u(uint64_t, uint64_t); I wmul_s(int64_t, int64_t); I wmul_s32(int32_t, int32_t); I wmul_sk(int64_t);
I wmul_mixed(int64_t, uint64_t);
uint64_t fold_u(uint64_t, uint64_t); uint64_t fold_s(int64_t, int64_t); uint32_t fold_u32(uint32_t, uint32_t);
uint64_t two(uint64_t, uint64_t, int64_t, int64_t); uint64_t hi_then_lo(uint64_t, uint64_t);
uint64_t chain(uint64_t, uint64_t, uint64_t);
static int fails;
static void chk(const char *w, int i, int j, U got, U want) { if (got != want) { fails++; if (fails < 50) printf("FAIL %s %d %d got %016llx%016llx want %016llx%016llx\n", w, i, j, (unsigned long long)(got >> 64), (unsigned long long)got, (unsigned long long)(want >> 64), (unsigned long long)want); } }
int main(void) {
  uint64_t v[] = { 0, 1, 2, 3, (uint64_t)-1, (uint64_t)-2, (uint64_t)-3, 0x7fffffffffffffffULL, 0x8000000000000000ULL, 0x8000000000000001ULL,
                   0xffffffffULL, 0x100000000ULL, 0x80000000ULL, 0xffffffff80000000ULL, 0x0123456789abcdefULL, 0xfedcba9876543210ULL, 0x9e3779b97f4a7c15ULL };
  int n = sizeof v / sizeof v[0];
  for (int i = 0; i < n; i++) {
    uint64_t a = v[i];
    chk("wmul_sk", i, 0, (U)wmul_sk((int64_t)a), (U)((I)(int64_t)a * -1000003));
    for (int j = 0; j < n; j++) {
      uint64_t b = v[j];
      U up = (U)a * b; I sp = (I)(int64_t)a * (int64_t)b;
      chk("wmul_u", i, j, wmul_u(a, b), up);
      chk("wmul_s", i, j, (U)wmul_s((int64_t)a, (int64_t)b), (U)sp);
      chk("wmul_s32", i, j, (U)wmul_s32((int32_t)a, (int32_t)b), (U)((I)(int32_t)a * (int32_t)b));
      chk("wmul_mixed", i, j, (U)wmul_mixed((int64_t)a, b), (U)((I)(int64_t)a * (I)(U)b));
      chk("fold_u", i, j, fold_u(a, b), (uint64_t)up ^ (uint64_t)(up >> 64));
      chk("fold_s", i, j, fold_s((int64_t)a, (int64_t)b), (uint64_t)sp - (uint64_t)((U)sp >> 64));
      uint64_t p32 = (uint64_t)(uint32_t)a * (uint32_t)b;
      chk("fold_u32", i, j, fold_u32((uint32_t)a, (uint32_t)b), (uint32_t)p32 ^ (uint32_t)(p32 >> 32));
      uint64_t t = (uint64_t)(up >> 64) + a;
      chk("hi_then_lo", i, j, hi_then_lo(a, b), (a * t) ^ (uint64_t)(up >> 64));
      for (int k = 0; k < n; k += 3) {
        uint64_t c = v[k], d = v[(k + j) % n];
        I cd = (I)(int64_t)c * (int64_t)d;
        uint64_t x = (uint64_t)up ^ (uint64_t)((U)cd >> 64), y = (uint64_t)(up >> 64) - (uint64_t)cd;
        chk("two", i, j, two(a, b, (int64_t)c, (int64_t)d), (x + y + c) ^ d);
      }
      uint64_t acc = a;
      for (uint64_t k = 0; k < 5; k++) { U m = (U)(acc ^ k) * b; acc = (uint64_t)m ^ (uint64_t)(m >> 64); }
      chk("chain", i, j, chain(a, b, 5), acc);
    }
  }
  printf("%d\n", fails);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("i128wmul", &common::win64::c_fixture(ir), c, opt), "0\n", "{opt:?}");
    }
}
