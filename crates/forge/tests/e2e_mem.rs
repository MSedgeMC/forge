//! Memory, data objects, linkage, switches, atomics, TLS, register pressure.

mod common;

#[test]
fn loads_stores_address_modes() {
    require_cc!();
    let ir = r#"
func @ld(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i8 v0+3
  v3 = sext.i64 v2
  v4 = load.i16 v0-2
  v5 = uext.i64 v4
  v6 = iconst.i64 3
  v7 = ishl v1, v6
  v8 = iadd v0, v7
  v9 = load.i64 v8
  v10 = load.i32 v0+4092
  v11 = sext.i64 v10
  v12 = load.i64 v0+40000
  v13 = load.i64 v0+5
  v14 = trunc.i32 v1
  v15 = sext.i64 v14
  v16 = iadd v0, v15
  v17 = load.i8 v16
  v18 = uext.i64 v17
  v19 = iadd v3, v5
  v20 = iadd v19, v9
  v21 = iadd v20, v11
  v22 = iadd v21, v12
  v23 = bxor v22, v13
  v24 = iadd v23, v18
  return v24
}
func @st(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = trunc.i8 v1
  store v2, v0+1
  v3 = trunc.i16 v1
  store v3, v0+3
  v4 = trunc.i32 v1
  store v4, v0+5
  store v1, v0+9
  v5 = iconst.i64 0
  store v5, v0+17
  v6 = bitcast.f64 v1
  store v6, v0+25
  v7 = fconst.f32 0x40490fdb
  store v7, v0+33
  v8 = iconst.i64 2
  v9 = iconst.i64 3
  v10 = ishl v8, v9
  v11 = iadd v0, v10
  v12 = iconst.i64 40000
  v13 = iadd v0, v12
  store v1, v13
  v14 = load.f32 v0+33
  v15 = fpromote.f64 v14
  store v15, v0+48
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t ld(uint8_t *, int64_t);
void st(uint8_t *, int64_t);
static uint8_t buf[50000];
int main(void) {
  for (int i = 0; i < 50000; i++) buf[i] = (uint8_t)(i * 7 + 3);
  uint8_t *p = buf + 1000;
  int64_t a, b, c, d, e, f; int16_t h; int32_t w;
  memcpy(&h, p - 2, 2); memcpy(&a, p + 5 * 8, 8); memcpy(&w, p + 4092, 4); memcpy(&b, p + 40000, 8); memcpy(&c, p + 5, 8);
  int64_t want = (int64_t)(int8_t)p[3] + (uint16_t)h + a + w + b;
  want ^= c;
  want += p[-3];
  printf("%d\n", ld(p, 5) == ld(p, 5) && ld(p, -3) == (( (int64_t)(int8_t)p[3] + (uint16_t)h + ({ int64_t t; memcpy(&t, p - 24, 8); t; }) + w + b) ^ c) + p[-3]);
  memset(buf, 0, sizeof buf);
  st(buf, 0x1122334455667788);
  uint64_t x; memcpy(&x, buf + 9, 8);
  double dd; memcpy(&dd, buf + 48, 8);
  printf("%02x %02x%02x %02x%02x%02x%02x %llx %d %.5f %llx\n", buf[1], buf[4], buf[3], buf[8], buf[7], buf[6], buf[5],
         (unsigned long long)x, buf[17] | buf[24], dd, (unsigned long long)*(uint64_t *)(buf + 40000));
  (void)want; (void)d; (void)e; (void)f;
  return 0;
}
"#;
    let out = common::run("ldst", ir, c);
    assert_eq!(out, "1\n88 7788 55667788 1122334455667788 0 3.14159 1122334455667788\n");
}

/// Lowerings shared by the sort kernels: `x + (a <u b)` as a carry add,
/// an address used by a load and a store, two selects on one compare, and
/// an 8-byte word rebuilt from two adjacent 4-byte loads.
#[test]
fn carries_shared_flags_and_addresses() {
    require_cc!();
    let ir = r#"
func @carry(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp ult v1, v2
  v4 = uext.i64 v3
  v5 = iadd v0, v4
  v6 = icmp uge v1, v2
  v7 = uext.i64 v6
  v8 = iadd v7, v5
  v9 = icmp ugt v1, v2
  v10 = uext.i64 v9
  v11 = iadd v8, v10
  v12 = icmp ule v1, v2
  v13 = uext.i64 v12
  v14 = iadd v11, v13
  v15 = iconst.i64 7
  v16 = icmp ult v15, v1
  v17 = uext.i64 v16
  v18 = iadd v14, v17
  v19 = icmp ult v1, v15
  v20 = uext.i64 v19
  v21 = iadd v18, v20
  v22 = trunc.i32 v1
  v23 = trunc.i32 v2
  v24 = trunc.i32 v21
  v25 = icmp ult v22, v23
  v26 = uext.i32 v25
  v27 = iadd v24, v26
  v28 = uext.i64 v27
  return v28
}
func @count(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block3
block2:
  v7 = iconst.i64 3
  v8 = ishl v4, v7
  v9 = iadd v0, v8
  v10 = load.i64 v9
  v11 = icmp uge v2, v10
  v12 = ishl v5, v7
  v13 = iadd v0, v12
  v14 = load.i64 v13
  store v14, v9
  store v10, v13
  v15 = uext.i64 v11
  v16 = iadd v5, v15
  v17 = iconst.i64 1
  v18 = iadd v4, v17
  jump block1(v18, v16)
block3:
  return v5
}
func @swapidx(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 3
  v4 = ishl v1, v3
  v5 = iadd v0, v4
  v6 = load.i64 v5
  store v2, v5
  v7 = iadd v0, v1
  v8 = load.i8 v7
  v9 = uext.i64 v8
  v10 = trunc.i8 v2
  store v10, v7
  v11 = load.i8 v7
  v12 = uext.i64 v11
  v13 = iadd v6, v9
  v14 = iadd v13, v12
  return v14
}
func @minmax(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = icmp ult v1, v2
  v4 = select v3, v1, v2
  v5 = select v3, v2, v1
  store v4, v0
  store v5, v0+8
  return
}
func @halves(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i32 v0
  v3 = load.i32 v0+4
  v4 = uext.i64 v2
  v5 = uext.i64 v3
  v6 = iconst.i64 32
  v7 = ishl v5, v6
  v8 = bor v4, v7
  store v8, v1
  v9 = iconst.i64 -1
  store v9, v0
  v10 = bor v7, v4
  v11 = load.i64 v0
  v12 = bxor v10, v11
  return v12
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
uint64_t carry(uint64_t, uint64_t, uint64_t);
uint64_t count(uint64_t *, uint64_t, uint64_t);
uint64_t swapidx(uint8_t *, uint64_t, uint64_t);
void minmax(uint64_t *, uint64_t, uint64_t);
uint64_t halves(uint64_t *, uint64_t *);
static uint64_t want_carry(uint64_t x, uint64_t a, uint64_t b) {
  uint64_t r = x + (a < b) + (a >= b) + (a > b) + (a <= b) + (7 < a) + (a < 7);
  return (uint32_t)((uint32_t)r + ((uint32_t)a < (uint32_t)b));
}
int main(void) {
  uint64_t v[] = {0, 1, 6, 7, 8, 0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull, 0x100000000ull, 0xfffffffful};
  int ok = 1;
  for (int i = 0; i < 10; i++)
    for (int j = 0; j < 10; j++)
      ok &= carry(v[(i + j) % 10] * 3, v[i], v[j]) == want_carry(v[(i + j) % 10] * 3, v[i], v[j]);
  /* partition: elements <= pivot move to the front, their count returned */
  uint64_t a[9] = {5, 9, 1, 7, 3, 8, 2, 6, 4};
  uint64_t n = count(a, 9, 4);
  int front = 1;
  for (uint64_t i = 0; i < 9; i++) front &= (i < n) == (a[i] <= 4);
  uint64_t sum = 0;
  for (int i = 0; i < 9; i++) sum += a[i];
  uint8_t buf[64];
  for (int i = 0; i < 64; i++) buf[i] = (uint8_t)(i + 1);
  uint64_t old; memcpy(&old, buf + 24, 8);
  uint64_t got = swapidx(buf, 3, 0x1122334455667788ull);
  /* the 8-byte store at buf+24 precedes the byte accesses at buf+3 */
  uint64_t now; memcpy(&now, buf + 24, 8);
  uint64_t mm[2];
  minmax(mm, 9, 4);
  uint64_t m2[2];
  minmax(m2, 4, 9);
  uint64_t src = 0x0123456789abcdefull, dst = 0;
  uint64_t h = halves(&src, &dst);
  printf("%d %llu %d %llu %d %llx %x %llu %llu %llu %llu %llx %llx %llx\n", ok, (unsigned long long)n, front, (unsigned long long)sum,
         got == old + 4 + 0x88, (unsigned long long)now, buf[3], (unsigned long long)mm[0], (unsigned long long)mm[1],
         (unsigned long long)m2[0], (unsigned long long)m2[1], (unsigned long long)dst, (unsigned long long)src, (unsigned long long)h);
  return 0;
}
"#;
    let want = "1 4 1 45 1 1122334455667788 88 4 9 4 9 123456789abcdef ffffffffffffffff fedcba9876543210\n";
    assert_eq!(common::run("carryaddr", ir, c), want);
    assert_eq!(common::run_opt("carryaddr2", ir, c, forge::OptLevel::O2), want);
}

#[test]
fn memops_inline_and_libcall() {
    require_cc!();
    let mut ir = String::new();
    let sizes = [1u32, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 127, 128, 129, 192, 193, 255, 256, 383, 384, 385, 1000];
    for &n in &sizes {
        ir += &format!(
            "func @cpy{n}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 {n}\n  memcpy v0, v1, v2\n  return\n}}\n\
             func @set{n}(i64, i8) export {{\nblock0(v0: i64, v1: i8):\n  v2 = iconst.i64 {n}\n  memset v0, v1, v2\n  return\n}}\n\
             func @setc{n}(i64) export {{\nblock0(v0: i64):\n  v1 = iconst.i8 -85\n  v2 = iconst.i64 {n}\n  memset v0, v1, v2\n  return\n}}\n\
             func @mov{n}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 {n}\n  memmove v0, v1, v2\n  return\n}}\n"
        );
    }
    ir += "func @cpyv(i64, i64, i64) export {\nblock0(v0: i64, v1: i64, v2: i64):\n  memcpy v0, v1, v2\n  return\n}\n";
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n");
    for &n in &sizes {
        c += &format!("void cpy{n}(void*, const void*); void set{n}(void*, uint8_t); void setc{n}(void*); void mov{n}(void*, const void*);\n");
    }
    c += "void cpyv(void*, const void*, uint64_t);\n";
    c += r#"
static uint8_t src[2048], a[2048], b[2048];
static int fails;
static void check(const char *what, int n) { if (memcmp(a, b, sizeof a)) { printf("FAIL %s %d\n", what, n); fails++; } }
static void reset(void) { for (int i = 0; i < 2048; i++) { src[i] = (uint8_t)(i * 13 + 1); a[i] = b[i] = (uint8_t)(i * 5); } }
int main(void) {
"#;
    for &n in &sizes {
        c += &format!(
            "  reset(); cpy{n}(a + 3, src + 1); memcpy(b + 3, src + 1, {n}); check(\"cpy\", {n});\n\
               reset(); set{n}(a + 1, 0x5c); memset(b + 1, 0x5c, {n}); check(\"set\", {n});\n\
               reset(); setc{n}(a + 2); memset(b + 2, 0xab, {n}); check(\"setc\", {n});\n\
               reset(); mov{n}(a + 7, a + 3); memmove(b + 7, b + 3, {n}); check(\"movfwd\", {n});\n\
               reset(); mov{n}(a + 3, a + 7); memmove(b + 3, b + 7, {n}); check(\"movback\", {n});\n"
        );
    }
    c += "  reset(); cpyv(a, src, 777); memcpy(b, src, 777); check(\"cpyv\", 777);\n  printf(\"%d\\n\", fails);\n  return 0;\n}\n";
    assert_eq!(common::run("memops", &ir, &c), "0\n");
}

#[test]
fn data_relocs_and_linkage() {
    require_cc!();
    let ir = r#"
decl @c_helper(i64) -> i64 import
data @table hidden rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @c_helper reloc 8 @counter reloc 16 @msg+6
data @msg local rodata align 1 = "hello world\00"
data @counter export data align 8 = "\05\00\00\00\00\00\00\00"
data @zeros export bss align 16 zero 4096
data @weak_val weak data align 4 = "\2a\00\00\00"
data @c_data import data align 8 zero 8
func @get_counter_addr() -> i64 export {
block0:
  v0 = symbol_addr @counter
  return v0
}
func @bump() -> i64 export {
block0:
  v0 = symbol_addr @counter
  v1 = load.i64 v0
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  store v3, v0
  return v3
}
func @via_table(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64):
  v1 = symbol_addr @table
  v2 = load.i64 v1
  v3 = call_indirect sig0, v2(v0)
  v4 = load.i64 v1+8
  v5 = load.i64 v4
  v6 = iadd v3, v5
  v7 = load.i64 v1+16
  v8 = load.i8 v7
  v9 = uext.i64 v8
  v10 = iadd v6, v9
  return v10
}
func @zeros_sum() -> i64 export {
block0:
  v0 = symbol_addr @zeros+4088
  v1 = load.i64 v0
  v2 = symbol_addr @zeros
  v3 = iconst.i64 9
  store v3, v2+4000
  v4 = load.i64 v2+4000
  v5 = iadd v1, v4
  return v5
}
func @local_fn(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = imul v0, v1
  return v2
}
func @hidden_fn(i64) -> i64 hidden {
block0(v0: i64):
  v1 = call @local_fn(v0)
  return v1
}
func @weak_fn() -> i64 weak {
block0:
  v0 = symbol_addr @weak_val
  v1 = load.i32 v0
  v2 = uext.i64 v1
  v3 = symbol_addr @c_data
  v4 = load.i64 v3
  v5 = iadd v2, v4
  return v5
}
func @far_offset() -> i64 export {
block0:
  v0 = symbol_addr @zeros+1048576
  v1 = symbol_addr @zeros
  v2 = isub v0, v1
  return v2
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t c_helper(int64_t x) { return x + 1000; }
int64_t c_data = 77;
extern int64_t counter;
int64_t *get_counter_addr(void);
int64_t bump(void);
int64_t via_table(int64_t);
int64_t zeros_sum(void);
int64_t hidden_fn(int64_t);
int64_t weak_fn(void);
int64_t far_offset(void);
int main(void) {
  int64_t b1 = bump(), b2 = bump();
  printf("%d %lld %lld %lld %lld %lld %lld %lld %lld\n", get_counter_addr() == &counter, b1, b2, counter,
         via_table(5), zeros_sum(), hidden_fn(21), weak_fn(), far_offset());
  return 0;
}
"#;
    // via_table: c_helper(5)=1005 + counter(7) + 'w'(119) = 1131
    assert_eq!(common::run("data", ir, c), "1 6 7 7 1131 9 42 119 1048576\n");
}

#[test]
fn switches_dense_sparse() {
    require_cc!();
    let mut ir = String::from("func @dense(i32) -> i64 export {\nblock0(v0: i32):\n  switch v0, block99 [");
    let cases: Vec<String> = (0..20).filter(|k| k % 7 != 3).map(|k| format!("{}: block{}", k + 10, k + 1)).collect();
    ir += &cases.join(", ");
    ir += "]\n";
    for k in 0..20 {
        if k % 7 != 3 {
            ir += &format!("block{}:\n  r{k} = iconst.i64 {}\n  return r{k}\n", k + 1, k * 11 + 1);
        }
    }
    ir += "block99:\n  d = iconst.i64 -1\n  return d\n}\n";
    ir += r#"
func @sparse(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 1
  switch v0, block9(v1) [0: block1, 7: block2, 100: block3, 4096: block4, 100000: block5, 18446744073709551615: block6, 9223372036854775808: block7, 33: block8(v0)]
block1:
  v10 = iconst.i64 10
  return v10
block2:
  v11 = iconst.i64 11
  return v11
block3:
  v12 = iconst.i64 12
  return v12
block4:
  v13 = iconst.i64 13
  return v13
block5:
  v14 = iconst.i64 14
  return v14
block6:
  v15 = iconst.i64 15
  return v15
block7:
  v16 = iconst.i64 16
  return v16
block8(v17: i64):
  v18 = iconst.i64 1000
  v19 = iadd v17, v18
  jump block9(v19)
block9(v20: i64):
  return v20
}
func @narrow_sw(i8) -> i64 export {
block0(v0: i8):
  switch v0, block3 [255: block1, 1: block2, 2: block2, 3: block1, 4: block2]
block1:
  v1 = iconst.i64 1
  return v1
block2:
  v2 = iconst.i64 2
  return v2
block3:
  v3 = iconst.i64 3
  return v3
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t dense(int32_t); int64_t sparse(int64_t); int64_t narrow_sw(int64_t);
int main(void) {
  for (int i = 5; i < 35; i++) printf("%lld ", dense(i));
  printf("%lld\n", dense(-2147483647 - 1));
  int64_t xs[] = { 0, 7, 100, 4096, 100000, -1, (int64_t)0x8000000000000000ull, 33, 34, 5 };
  for (int i = 0; i < 10; i++) printf("%lld ", sparse(xs[i]));
  printf("\n");
  int64_t ns[] = { 0x7700, 0x01, 0x102, 0x3, 0xff04, 0xff, 0x5 };
  for (int i = 0; i < 7; i++) printf("%lld ", narrow_sw(ns[i]));
  printf("\n");
  return 0;
}
"#;
    let out = common::run("switch", &ir, c);
    let mut want = String::new();
    for i in 5..35 {
        let k = i - 10;
        if (0..20).contains(&k) && k % 7 != 3 {
            want += &format!("{} ", k * 11 + 1);
        } else {
            want += "-1 ";
        }
    }
    want += "-1\n10 11 12 13 14 15 16 1033 1 1 \n3 2 2 1 2 1 3 \n";
    assert_eq!(out, want);
}

/// Jump tables hold byte entries when every target is within 1 KB after
/// the table, signed halfwords within 128 KB, and words beyond. Ten cases:
/// with fewer, a switch whose cases do work of their own is a tree of
/// compares on AArch64 (`MIN_JUMP_TABLE_RANGES`).
#[test]
fn jump_table_entry_widths() {
    require_cc!();
    // Case 0 runs `n` calls, which sit between the table and later targets.
    let func = |name: &str, n: usize| {
        let cases: Vec<String> = (0..10).map(|k| format!("{k}: block{}", k + 1)).collect();
        let mut ir = format!(
            "func @{name}(i64, i64) -> i64 export {{\nblock0(sel: i64, x: i64):\n  switch sel, block11 [{}]\nblock1:\n  a0 = call @c_bump(x)\n",
            cases.join(", ")
        );
        for k in 1..n {
            ir += &format!("  a{k} = call @c_bump(a{})\n", k - 1);
        }
        ir += &format!("  return a{}\n", n - 1);
        for k in 2..=10 {
            ir += &format!("block{k}:\n  k{k} = iconst.i64 {}\n  r{k} = iadd x, k{k}\n  return r{k}\n", k * 100);
        }
        ir += "block11:\n  d = iconst.i64 -1\n  return d\n}\n";
        ir
    };
    let sizes = [("jt_byte", 3, "ldrb\tw17, [x16"), ("jt_half", 400, "ldrsh\tx17, [x16"), ("jt_word", 40000, "ldrsw\tx17, [x16")];
    let mut ir = String::from("decl @c_bump(i64) -> i64 import\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nint64_t c_bump(int64_t x) { return x + 1; }\n");
    let mut body = String::new();
    let mut want = String::new();
    for (name, n, _) in sizes {
        ir += &func(name, n);
        c += &format!("int64_t {name}(int64_t, int64_t);\n");
        body += &format!("  for (int64_t s = -1; s < 12; s++) printf(\"%lld \", {name}(s, 7));\n  printf(\"\\n\");\n");
        want += &format!("-1 {} 207 307 407 507 607 707 807 907 1007 -1 -1 \n", 7 + n);
    }
    c += &format!("int main(void) {{\n{body}  return 0;\n}}\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("jtwidth", &ir, &c, opt), want, "{opt:?}");
    }
    for (name, n, load) in sizes {
        let dis = common::disasm_ir(&format!("decl @c_bump(i64) -> i64 import\n{}", func(name, n)));
        if !dis.is_empty() {
            assert!(dis.contains(load), "{name}: expected `{load}` in the table jump");
        }
    }
}

/// The zero case of a compare tree is a `cbz`, not a compare and a branch.
#[test]
fn switch_tree_zero_case_is_cbz() {
    if !common::aarch64() || !common::native() {
        return;
    }
    let ir = r#"
func @tree(i64) -> i64 export {
block0(v0: i64):
  switch v0, block3 [0: block1, 100: block2]
block1:
  v1 = iconst.i64 10
  return v1
block2:
  v2 = iconst.i64 20
  return v2
block3:
  v3 = iconst.i64 30
  return v3
}
"#;
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(dis.contains("cbz\tx0") && !dis.contains("#0x0"), "case 0 should be a cbz:\n{dis}");
    }
}

/// In a frame larger than the reach of `ldp`/`stp` from sp, the slots
/// accessed in pairs lie in the windows above sp and below x29, and the
/// address of a slot far from sp comes from x29.
#[test]
fn large_frame_pairs_and_addresses() {
    require_cc!();
    let ir = r#"
decl @c_fill(i64) -> i64 import
func @bigframe(i64, i64) -> i64 export {
  ss0 = slot 1024 align 8
  ss1 = slot 528 align 8
  ss2 = slot 8192 align 8
  ss3 = slot 16 align 8
  ss4 = slot 64 align 8
  ss5 = slot 528 align 8
block0(a: i64, b: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  p3 = stack_addr ss3
  p4 = stack_addr ss4
  p5 = stack_addr ss5
  store a, p1
  store b, p1+8
  store b, p3
  store a, p3+8
  store a, p5+64
  store b, p5+72
  r0 = call @c_fill(p0)
  r2 = call @c_fill(p2)
  r4 = call @c_fill(p4)
  x = load.i64 p1
  y = load.i64 p1+8
  z = load.i64 p3
  w = load.i64 p3+8
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  y2 = imul y, k2
  z4 = imul z, k4
  w8 = imul w, k8
  s0 = iadd x, y2
  s1 = iadd s0, z4
  s2 = iadd s1, w8
  s3 = iadd s2, r0
  s4 = iadd s3, r2
  s5 = iadd s4, r4
  u = load.i64 p5+64
  t = load.i64 p5+72
  k16 = iconst.i64 16
  k32 = iconst.i64 32
  u16 = imul u, k16
  t32 = imul t, k32
  s6 = iadd s5, u16
  s7 = iadd s6, t32
  return s7
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t bigframe(int64_t, int64_t);
int64_t c_fill(int64_t p) { memset((void *)p, 0x55, 64); return ((unsigned char *)p)[63] == 0x55; }
int main(void) { printf("%lld\n", bigframe(3, 5)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("bigframe", ir, c, opt), "268\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        // (`str xzr, [sp]` probes the pages of the frame.)
        let singles = dis.lines().filter(|l| (l.contains("str\tx") || l.contains("ldr\tx")) && l.contains("[sp") && !l.contains("xzr")).count();
        assert_eq!(singles, 0, "slot accesses should all be pairs:\n{dis}");
        assert!(dis.contains(", [x29, #-"), "a pair below x29:\n{dis}");
        assert!(dis.contains(", x29, #"), "a slot address from x29:\n{dis}");
    }
}

/// Pairs that neither sp nor x29 reaches share a base in x16: one `add`,
/// then `ldp`/`stp` off it, until a call or a branch.
#[test]
fn far_pairs_share_a_scratch_base() {
    require_cc!();
    let ir = r#"
decl @c_fill(i64) -> i64 import
func @farpairs(i64, i64) -> i64 export {
  ss0 = slot 4096 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  store a, p+2048
  store b, p+2056
  store b, p+2064
  store a, p+2072
  store a, p+2080
  store a, p+2088
  r = call @c_fill(p)
  x0 = load.i64 p+2048
  x1 = load.i64 p+2056
  x2 = load.i64 p+2064
  x3 = load.i64 p+2072
  x4 = load.i64 p+2080
  x5 = load.i64 p+2088
  k2 = iconst.i64 2
  k4 = iconst.i64 4
  k8 = iconst.i64 8
  k16 = iconst.i64 16
  k32 = iconst.i64 32
  y1 = imul x1, k2
  y2 = imul x2, k4
  y3 = imul x3, k8
  y4 = imul x4, k16
  y5 = imul x5, k32
  s1 = iadd x0, y1
  s2 = iadd s1, y2
  s3 = iadd s2, y3
  s4 = iadd s3, y4
  s5 = iadd s4, y5
  s6 = iadd s5, r
  return s6
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
int64_t farpairs(int64_t, int64_t);
int64_t c_fill(int64_t p) { memset((void *)p, 0x55, 64); return ((unsigned char *)p)[63] == 0x55; }
int main(void) { printf("%lld\n", farpairs(3, 5)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("farpairs", ir, c, opt), "202\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.contains("x29") {
        let singles = dis.lines().filter(|l| (l.contains("str\tx") || l.contains("ldr\tx")) && l.contains("[sp") && !l.contains("xzr")).count();
        assert_eq!(singles, 0, "slot accesses should all be pairs:\n{dis}");
        assert_eq!(dis.matches("add\tx16, sp, #").count(), 2, "one base for the stores, one for the loads:\n{dis}");
        assert_eq!(dis.matches(", [x16").count(), 6, "three stp and three ldp off x16:\n{dis}");
    }
}

/// A copy from one slot to another, word by word: the loads pair up past
/// the stores between them (another slot), then the stores do.
#[test]
fn slot_to_slot_copies_are_pairs() {
    require_cc!();
    let ir = r#"
decl @c_fill(i64) -> i64 import
decl @c_sum(i64) -> i64 import
func @slotcopy(i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(a: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  r = call @c_fill(p)
  x0 = load.i64 p
  store x0, q
  x1 = load.i64 p+8
  store x1, q+8
  x2 = load.i64 p+16
  store x2, q+16
  x3 = load.i64 p+24
  store x3, q+24
  r2 = call @c_sum(q)
  s = iadd r, r2
  return s
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t slotcopy(int64_t);
int64_t c_fill(int64_t p) { for (int i = 0; i < 4; i++) ((int64_t *)p)[i] = i + 1; return 0; }
int64_t c_sum(int64_t p) { int64_t *q = (int64_t *)p; return q[0] + 10 * q[1] + 100 * q[2] + 1000 * q[3]; }
int main(void) { printf("%lld\n", slotcopy(0)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("slotcopy", ir, c, opt), "4321\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if dis.contains("x29") {
        let singles = dis.lines().filter(|l| (l.contains("str\tx") || l.contains("ldr\tx")) && (l.contains("[sp") || l.contains("[x29"))).count();
        assert_eq!(singles, 0, "the copy should be two ldp and two stp:\n{dis}");
    }
}

/// Two blocks that jump to the same block and end with the same machine
/// instruction keep one copy of it: the block that falls through.
#[test]
fn jump_tails_share_the_fallthrough_copy() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @xjump(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(a: i64, n: i64):
  p = stack_addr ss0
  brif a, block1, block2
block1:
  r1 = call @c_side(a)
  store r1, p
  jump block3
block2:
  r2 = call @c_side(n)
  store r2, p
  jump block3
block3:
  v = load.i64 p
  k = iconst.i64 1
  r = iadd v, k
  return r
}
func @xloop(i64, i64) -> i64 export {
block0(n: i64, m: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block5
block2:
  o = iconst.i64 1
  b = band i, o
  brif b, block3, block4
block3:
  t3 = iadd acc, m
  i3 = iadd i, o
  jump block1(i3, t3)
block4:
  t4 = isub acc, i
  i4 = iadd i, o
  jump block1(i4, t4)
block5:
  return acc
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t xjump(int64_t, int64_t); int64_t xloop(int64_t, int64_t);
int64_t c_side(int64_t x) { return x * 3 + 1; }
int main(void) { printf("%lld %lld %lld %lld\n", xjump(5, 7), xjump(0, 7), xloop(10, 100), xloop(0, 5)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("xjump", ir, c, opt), "17 23 480 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        let end = dis.find("xloop>:").unwrap();
        assert_eq!(dis[..end].matches("str\tx0, [sp").count(), 1, "one store for both arms:\n{dis}");
    }
}

/// Constants passed to block parameters are materialized in the
/// parameters' registers (no temporary + copy), whatever the number of
/// parameters one constant feeds.
#[test]
fn constants_passed_to_block_params() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @cfw(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  brif a, block1, block2
block1:
  z = iconst.i64 0
  o = iconst.i64 7
  jump block5(z, o, b)
block2:
  brif b, block3, block4
block3:
  k = iconst.i64 70000
  jump block5(k, k, a)
block4:
  w = call @c_side(a)
  m = iconst.i64 -1
  h = iconst.i64 0x123456789abcdef0
  jump block5(m, h, w)
block5(x: i64, y: i64, q: i64):
  t = iadd x, x
  u = iadd t, y
  r = bxor u, q
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t cfw(int64_t, int64_t);
int64_t c_side(int64_t x) { return x * 3 + 1; }
int main(void) { printf("%lld %lld %lld\n", cfw(1, 9), cfw(0, 5), cfw(0, 0)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("cfw", ir, c, opt), "14 210000 1311768467463790319\n", "{opt:?}");
    }
}

/// Two blocks that end with the same instructions and jump to the same
/// block, neither falling into it: one copy of the tail, the other block
/// jumps into it.
#[test]
fn sibling_jump_tails_are_shared() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @sib(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, p: i64):
  brif a, block1, block2
block1:
  x1 = call @c_side(a)
  store b, p
  store b, p+24
  store b, p+48
  store b, p+72
  jump block4(x1)
block2:
  brif b, block3, block5
block3:
  x3 = call @c_side(b)
  store b, p
  store b, p+24
  store b, p+48
  store b, p+72
  jump block4(x3)
block5:
  k = iconst.i64 5
  jump block4(k)
block4(r: i64):
  v = load.i64 p+48
  s = iadd r, v
  return s
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t sib(int64_t, int64_t, int64_t *);
int64_t c_side(int64_t x) { return x * 3 + 1; }
int main(void) {
  int64_t buf[10] = {0};
  int64_t r1 = sib(2, 7, buf), r2 = sib(0, 3, buf), r3 = sib(0, 0, buf);
  printf("%lld %lld %lld %lld %lld\n", r1, r2, r3, buf[0], buf[9]);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("sib", ir, c, opt), "14 13 8 3 3\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("#0x48]").count(), 1, "one copy of the store tail:\n{dis}");
    }
}

/// A call is part of a shared tail when the other copy calls the same
/// function (same relocation, same landing pad); in a cold block one
/// shared instruction is enough.
#[test]
fn sibling_jump_tails_share_calls() {
    require_cc!();
    let ir = r#"
decl @c_side(i64) -> i64 import
func @calltail(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  brif a, block1, block2
block1:
  x = iadd a, b
  r1 = call @c_side(x)
  jump block4(r1)
block2:
  brif b, block3, block5
block3: cold
  y = isub b, a
  r3 = call @c_side(y)
  jump block4(r3)
block5:
  k = iconst.i64 5
  jump block4(k)
block4(r: i64):
  s = iadd r, a
  return s
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t calltail(int64_t, int64_t);
int64_t c_side(int64_t x) { return x * 3 + 1; }
int main(void) { printf("%lld %lld %lld\n", calltail(2, 3), calltail(0, 4), calltail(0, 0)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("calltail", ir, c, opt), "18 13 5\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("\tbl\t").count(), 1, "one call for both blocks:\n{dis}");
    }
}

/// `fetch_sub` and `fetch_and` of a constant add the negated constant
/// and clear the inverted one: no `neg` / `mvn` at run time.
#[test]
fn atomic_sub_and_of_constants() {
    require_cc!();
    let ir = r#"
func @dec(i64) -> i64 export {
block0(p: i64):
  k = iconst.i64 1
  o = atomic_rmw.i64 sub seqcst p, k
  return o
}
func @mask8(i64) -> i64 export {
block0(p: i64):
  k = iconst.i8 15
  o = atomic_rmw.i8 and seqcst p, k
  r = uext.i64 o
  return r
}
func @dec32(i64) -> i64 export {
block0(p: i64):
  k = iconst.i32 3
  o = atomic_rmw.i32 sub seqcst p, k
  r = uext.i64 o
  return r
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t dec(int64_t *); int64_t mask8(uint8_t *); int64_t dec32(uint32_t *);
int main(void) {
  int64_t x = 10; uint8_t b = 0xab; uint32_t w = 2;
  int64_t a = dec(&x), m = mask8(&b), d = dec32(&w);
  printf("%lld %lld %lld %u %lld %u\n", a, x, m, b, d, w);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("atomk", ir, c, opt), "10 9 171 11 2 4294967295\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    assert!(!dis.contains("neg\t") && !dis.contains("mvn\t"), "constants are negated at compile time:\n{dis}");
}

/// A conditional branch over a `b` to the instruction right after it
/// (the block that stood between them, a second trap block, is not
/// emitted) is the opposite branch to where the `b` goes.
#[test]
fn branch_over_a_jump_is_the_opposite_branch() {
    require_cc!();
    let ir = r#"
func @inv(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64):
  brif b, block1, block5
block5:
  trap 1
block1:
  brif c, block6, block7
block6:
  brif a, block3, block4
block2:
  trap 1
block3:
  v1 = iconst.i64 10
  return v1
block4:
  v2 = iconst.i64 20
  return v2
block7:
  brif a, block2, block4
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t inv(int64_t, int64_t, int64_t);
int main(void) { printf("%lld %lld %lld\n", inv(1, 1, 1), inv(0, 1, 1), inv(0, 1, 0)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("brinv", ir, c, opt), "10 20 20\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("brk").count(), 1, "one trap:\n{dis}");
        assert!(dis.matches("\tb\t").count() <= 1, "no branch over a jump:\n{dis}");
    }
}

#[test]
fn atomics() {
    require_cc!();
    let mut ir = String::new();
    let ops = ["xchg", "add", "sub", "and", "nand", "or", "xor", "smin", "smax", "umin", "umax"];
    for ty in ["i8", "i16", "i32", "i64"] {
        for op in ops {
            ir += &format!(
                "func @rmw_{op}_{ty}(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = trunc.{ty} v1\n  v3 = atomic_rmw.{ty} {op} seqcst v0, v2\n  v4 = uext.i64 v3\n  return v4\n}}\n"
            )
            .replace("trunc.i64 v1", "band v1, v1")
            .replace("v4 = uext.i64 v3\n  return v4", if ty == "i64" { "return v3" } else { "v4 = uext.i64 v3\n  return v4" });
        }
        ir += &format!(
            "func @cas_{ty}(i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = trunc.{ty} v1\n  v4 = trunc.{ty} v2\n  v5 = atomic_cas.{ty} acqrel v0, v3, v4\n  v6 = uext.i64 v5\n  return v6\n}}\n\
             func @ld_{ty}(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = atomic_load.{ty} acquire v0\n  v2 = uext.i64 v1\n  return v2\n}}\n\
             func @ldr_{ty}(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = atomic_load.{ty} relaxed v0\n  v2 = uext.i64 v1\n  return v2\n}}\n\
             func @st_{ty}(i64, i64) export {{\nblock0(v0: i64, v1: i64):\n  v2 = trunc.{ty} v1\n  atomic_store seqcst v2, v0\n  fence seqcst\n  fence acquire\n  return\n}}\n"
        )
        .replace("trunc.i64 v1", "band v1, v1")
        .replace("trunc.i64 v2", "band v2, v2")
        .replace("uext.i64 v5\n  return v6", if ty == "i64" { "band v5, v5\n  return v6" } else { "uext.i64 v5\n  return v6" })
        .replace("v2 = uext.i64 v1\n  return v2", if ty == "i64" { "v2 = band v1, v1\n  return v2" } else { "v2 = uext.i64 v1\n  return v2" });
    }
    ir += r#"
func @counter_thread(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = iconst.i64 1
  v5 = atomic_rmw.i64 add relaxed v0, v4
  v6 = iadd v3, v4
  v7 = icmp ult v6, v1
  brif v7, block1(v6), block2
block2:
  return
}
"#;
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <pthread.h>\n");
    for ty in ["i8", "i16", "i32", "i64"] {
        for op in ops {
            c += &format!("uint64_t rmw_{op}_{ty}(void *, uint64_t);\n");
        }
        c += &format!("uint64_t cas_{ty}(void *, uint64_t, uint64_t); uint64_t ld_{ty}(void *); uint64_t ldr_{ty}(void *); void st_{ty}(void *, uint64_t);\n");
    }
    c += "void counter_thread(int64_t *, int64_t);\n";
    c += "static int64_t ctr; static void *worker(void *p) { counter_thread(&ctr, 100000); return 0; }\n";
    c += "int main(void) {\n  uint64_t m; uint64_t old;\n";
    let vals: [(u64, u64); 3] = [(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210), (5, 3), (0x80, 0x7f)];
    for (ty, bits, cty) in [("i8", 8, "uint8_t"), ("i16", 16, "uint16_t"), ("i32", 32, "uint32_t"), ("i64", 64, "uint64_t")] {
        let mask: u64 = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
        for op in ops {
            for &(a, b) in &vals {
                // expected new value
                let (am, bm) = (a & mask, b & mask);
                let sx = |v: u64| -> i64 { if bits == 64 { v as i64 } else { ((v << (64 - bits)) as i64) >> (64 - bits) } };
                let new = match op {
                    "xchg" => bm,
                    "add" => am.wrapping_add(bm),
                    "sub" => am.wrapping_sub(bm),
                    "and" => am & bm,
                    "nand" => !(am & bm),
                    "or" => am | bm,
                    "xor" => am ^ bm,
                    "smin" => if sx(am) < sx(bm) { am } else { bm },
                    "smax" => if sx(am) > sx(bm) { am } else { bm },
                    "umin" => am.min(bm),
                    _ => am.max(bm),
                } & mask;
                c += &format!(
                    "  {{ {cty} x = ({cty}){am:#x}ull; old = rmw_{op}_{ty}(&x, {b:#x}ull | 0xdead000000000000ull * ({bits} < 64)); if (old != {am:#x}ull || x != ({cty}){new:#x}ull) printf(\"FAIL {op} {ty} old=%llx new=%llx\\n\", (unsigned long long)old, (unsigned long long)x); }}\n"
                );
            }
        }
        c += &format!(
            "  {{ {cty} x = 7; old = cas_{ty}(&x, 7 | ({bits} < 64 ? 0xbeef000000000000ull : 0), 9); if (old != 7 || x != 9) printf(\"FAIL cas1 {ty}\\n\");\n    old = cas_{ty}(&x, 7, 11); if (old != 9 || x != 9) printf(\"FAIL cas2 {ty}\\n\");\n    st_{ty}(&x, {mask:#x}ull); if (ld_{ty}(&x) != {mask:#x}ull || ldr_{ty}(&x) != {mask:#x}ull) printf(\"FAIL ldst {ty}\\n\"); }}\n"
        );
    }
    c += "  pthread_t t[4]; for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, 0);\n  for (int i = 0; i < 4; i++) pthread_join(t[i], 0);\n  printf(\"%lld\\n\", ctr);\n  return 0;\n}\n";
    assert_eq!(common::run("atomics", &ir, &c), "400000\n");
}

#[test]
fn thread_locals() {
    require_cc!();
    let ir = r#"
data @tls_counter export tls align 8 = "\07\00\00\00\00\00\00\00"
data @tls_zero hidden tls align 8 zero 16
data @c_tls import tls align 8 zero 8
func @tls_counter_addr() -> ptr export {
block0:
  p = tls_addr @tls_counter
  return p
}
func @tls_bump(i64) -> i64 export {
block0(v0: i64):
  v1 = tls_addr @tls_counter
  v2 = load.i64 v1
  v3 = iadd v2, v0
  store v3, v1
  v4 = tls_addr @tls_zero
  v5 = load.i64 v4+8
  v6 = iconst.i64 1
  v7 = iadd v5, v6
  store v7, v4+8
  v8 = iadd v3, v7
  v9 = tls_addr @c_tls
  v10 = load.i64 v9
  v11 = iadd v8, v10
  return v11
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#ifdef _WIN64
// MinGW GCC uses emulated TLS for _Thread_local. Rust uses the PE TLS directory.
__attribute__((section(".tls$C"), aligned(8))) int64_t c_tls = 1000;
extern int64_t *tls_counter_addr(void);
#define tls_counter (*tls_counter_addr())
#else
_Thread_local int64_t c_tls = 1000;
extern _Thread_local int64_t tls_counter;
#endif
int64_t tls_bump(int64_t);
static void *th(void *p) { int64_t a = tls_bump(1); int64_t b = tls_bump(2); return (void *)(intptr_t)(a * 100000 + b); }
int main(void) {
  int64_t a = tls_bump(10), b = tls_bump(10);
  pthread_t t; void *r; pthread_create(&t, 0, th, 0); pthread_join(t, &r);
  printf("%lld %lld %lld %lld\n", a, b, (int64_t)(intptr_t)r, tls_counter);
  return 0;
}
"#;
    // main: counter 7+10=17, zero 1 -> 17+1+1000 = 1018; then 27+2+1000 = 1029
    // thread: 8+1+1000=1009, 10+2+1000=1012
    assert_eq!(common::run("tls", ir, c), "1018 1029 100901012 27\n");
    // ELF executable models: local exec for the definitions, initial exec for the C variable.
    if common::test_triple().starts_with("x86_64") && common::test_triple().contains("linux") {
        for opt_level in [forge::OptLevel::O0, forge::OptLevel::O2] {
            let opts = forge::CompileOptions { opt_level, verify: true, threads: 1, tls: forge::TlsOptions::executable(), ..common::options() };
            assert_eq!(common::run_object("tls-exec", common::compile_ir_with(ir, &opts), c), "1018 1029 100901012 27\n");
        }
    }
}

#[test]
fn register_pressure_and_calls() {
    require_cc!();
    // 40 live int values + 20 live float values across calls and a loop.
    let n = 40;
    let nf = 20;
    let mut ir = String::from("decl @c_mix(i64, f64) -> i64 import\nfunc @pressure(i64, f64) -> i64 export {\nblock0(a: i64, fa: f64):\n");
    for k in 0..n {
        ir += &format!("  k{k} = iconst.i64 {}\n  x{k} = imul a, k{k}\n", k * 7 + 3);
    }
    for k in 0..nf {
        ir += &format!("  fk{k} = fconst.f64 {:#x}\n  f{k} = fmul fa, fk{k}\n", (k as f64 + 1.5).to_bits());
    }
    ir += "  z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, acc: i64):\n";
    ir += "  r = call @c_mix(i, fa)\n  acc2 = iadd acc, r\n";
    // use everything after the call
    let mut prev = "acc2".to_string();
    for k in 0..n {
        ir += &format!("  s{k} = bxor {prev}, x{k}\n  t{k} = rotl s{k}, k{k}\n");
        prev = format!("t{k}");
    }
    let mut fprev = "fa".to_string();
    for k in 0..nf {
        ir += &format!("  g{k} = fadd {fprev}, f{k}\n");
        fprev = format!("g{k}");
    }
    ir += &format!("  gi = ftos_sat.i64 {fprev}\n  acc3 = iadd {prev}, gi\n  one = iconst.i64 1\n  i2 = iadd i, one\n  lim = iconst.i64 10\n  c = icmp ult i2, lim\n  brif c, block1(i2, acc3), block2\nblock2:\n");
    // use all values again after the loop
    let mut prev = "acc3".to_string();
    for k in 0..n {
        ir += &format!("  u{k} = iadd {prev}, x{k}\n");
        prev = format!("u{k}");
    }
    let mut fprev = "fa".to_string();
    for k in 0..nf {
        ir += &format!("  h{k} = fsub {fprev}, f{k}\n");
        fprev = format!("h{k}");
    }
    ir += &format!("  hi = ftos_sat.i64 {fprev}\n  res = iadd {prev}, hi\n  return res\n}}\n");
    // C reference implementation
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\nint64_t pressure(int64_t, double);\nint64_t c_mix(int64_t i, double f) { return i * 1000003 + (int64_t)(f * 3); }\n");
    c += "static uint64_t rotl(uint64_t x, uint64_t k) { k &= 63; return k ? (x << k) | (x >> (64 - k)) : x; }\n";
    c += &format!("int64_t ref(int64_t a, double fa) {{\n  int64_t x[{n}]; double f[{nf}];\n");
    c += &format!("  for (int k = 0; k < {n}; k++) x[k] = a * (k * 7 + 3);\n  for (int k = 0; k < {nf}; k++) f[k] = fa * (k + 1.5);\n");
    c += &format!(
        "  int64_t acc = 0;\n  for (int64_t i = 0; i < 10; i++) {{\n    uint64_t p = acc + c_mix(i, fa);\n    for (int k = 0; k < {n}; k++) p = rotl(p ^ x[k], k * 7 + 3);\n    double g = fa; for (int k = 0; k < {nf}; k++) g = g + f[k];\n    acc = (int64_t)p + (int64_t)g;\n  }}\n  uint64_t u = acc; for (int k = 0; k < {n}; k++) u += x[k];\n  double h = fa; for (int k = 0; k < {nf}; k++) h = h - f[k];\n  return (int64_t)u + (int64_t)h;\n}}\n"
    );
    c += "int main(void) { printf(\"%d %d\\n\", pressure(12345, 2.25) == ref(12345, 2.25), pressure(-7, -0.5) == ref(-7, -0.5)); return 0; }\n";
    assert_eq!(common::run("pressure", &ir, &c), "1 1\n");
}

#[test]
fn big_frames_and_overaligned_slots() {
    require_cc!();
    let ir = r#"
decl @c_check(i64, i64) -> i64 import
func @bigframe(i64) -> i64 export {
  ss0 = slot 100000 align 8
  ss1 = slot 64 align 64
  ss2 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0+99992
  store v0, v1
  v2 = stack_addr ss1
  store v0, v2+8
  v3 = stack_addr ss2
  store v0, v3
  v4 = iconst.i64 64
  v5 = call @c_check(v2, v4)
  v6 = load.i64 ss0_addr_dummy
  return v5
}
"#;
    // (the dummy line is replaced below; IR parser has no slot-relative load)
    let ir = ir.replace("  v6 = load.i64 ss0_addr_dummy\n", "  v6 = load.i64 v1\n  v7 = load.i64 v3\n  v8 = iadd v6, v7\n  v9 = iadd v5, v8\n").replace("return v5", "return v9");
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t bigframe(int64_t);
int64_t c_check(int64_t p, int64_t align) { return (p % align == 0) ? 1000 : -1000; }
int main(void) { printf("%lld\n", bigframe(21)); return 0; }
"#;
    assert_eq!(common::run("bigframe", &ir, c), "1042\n");
}

#[test]
fn frames_around_one_page() {
    require_cc!();
    // Locals of exactly 4096 bytes used to encode as `sub sp, sp, #0`: the
    // frame was not allocated and the callee's stack overwrote it.
    let mut ir = String::from("decl @c_scribble(i64) -> i64 import\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\nint64_t c_scribble(int64_t *p) { volatile char buf[16384]; memset((char *)buf, 0x5a, sizeof buf); return *p + buf[100]; }\n");
    let sizes: Vec<u32> = (4032..=4120).step_by(8).collect();
    for &n in &sizes {
        ir += &format!(
            "func @page{n}(i64) -> i64 export {{\n  ss0 = slot {n} align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  store v0, v1\n  store v0, v1+8\n  store v0, v1+16\n  v2 = stack_addr ss0+{}\n  store v0, v2\n  v3 = call @c_scribble(v1)\n  v4 = load.i64 v1\n  v5 = load.i64 v2\n  v6 = iadd v4, v5\n  v7 = iadd v6, v3\n  return v7\n}}\n",
            n - 8
        );
        c += &format!("int64_t page{n}(int64_t);\n");
    }
    c += "int main(void) { int ok = 1;\n";
    for &n in &sizes {
        c += &format!("  ok &= page{n}(1) == 1 + 1 + 1 + 0x5a;\n");
    }
    c += "  printf(\"%d\\n\", ok); return 0; }\n";
    assert_eq!(common::run("pages", &ir, &c), "1\n");
}

#[test]
fn trap_and_unreachable() {
    require_cc!();
    let ir = r#"
func @maybe_trap(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1: cold
  trap 0
block2:
  return v0
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
int64_t maybe_trap(int64_t);
static void on_trap(int s) { (void)s; printf("trapped\n"); fflush(stdout); _exit(0); }
int main(void) {
#ifdef SIGTRAP
  signal(SIGTRAP, on_trap);
#endif
  signal(SIGILL, on_trap); printf("%lld\n", maybe_trap(5)); fflush(stdout); maybe_trap(0); printf("not reached\n"); return 1; }
"#;
    assert_eq!(common::run("trap", ir, c), "5\ntrapped\n");
}

#[test]
fn long_branches() {
    require_cc!();
    // tbz over ~48 KiB and b.cond over ~1.2 MiB of straight-line code.
    let mut ir = String::new();
    for (name, n, cond) in [("mid", 12_000, "tb"), ("huge", 300_000, "cmp")] {
        ir += &format!("func @{name}(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n");
        if cond == "tb" {
            ir += "  m = iconst.i64 4\n  t = band a, m\n  z = iconst.i64 0\n  c = icmp ne t, z\n";
        } else {
            ir += "  c = icmp slt a, b\n";
        }
        ir += "  brif c, block2, block1\nblock1:\n  x0 = iadd a, b\n";
        for k in 1..n {
            ir += &format!("  x{k} = iadd x{}, a\n", k - 1);
        }
        ir += "  jump block2\nblock2:\n  r = iadd a, b\n  return r\n}\n";
        // make block1's work observable: return it through a store-free path
        ir =
            ir.replace("  jump block2\nblock2:\n  r = iadd a, b\n  return r\n}\n", &format!("  return x{}\nblock2:\n  r = iadd a, b\n  return r\n}}\n", n - 1));
    }
    // A bit test and a compare over ~48 KiB in one function: only the bit
    // test needs the long form.
    ir += "func @mix(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  c = icmp slt a, b\n  brif c, block3, block1\n";
    ir += "block1:\n  m = iconst.i64 4\n  t = band a, m\n  z = iconst.i64 0\n  d = icmp ne t, z\n  brif d, block3, block2\nblock2:\n  x0 = iadd a, b\n";
    for k in 1..12_000 {
        ir += &format!("  x{k} = iadd x{}, a\n", k - 1);
    }
    ir += "  return x11999\nblock3:\n  r = isub a, b\n  return r\n}\n";
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t mid(int64_t, int64_t); int64_t huge(int64_t, int64_t); int64_t mix(int64_t, int64_t);
int main(void) {
  printf("%lld %lld %lld %lld\n", mid(4, 1), mid(3, 1), huge(1, 2), huge(2, 1));
  printf("%lld %lld %lld\n", mix(1, 2), mix(4, 1), mix(3, 1));
  return 0;
}
"#;
    // mid(4,1): bit set -> a+b = 5; mid(3,1): 3+1 + 3*11999 = 36001
    // huge(1,2): 1<2 -> 3; huge(2,1): 3 + 2*299999 = 600001
    // mix(1,2): 1<2 -> -1; mix(4,1): bit set -> 3; mix(3,1): 4 + 3*11999 = 36001
    assert_eq!(common::run("longbr", &ir, c), "5 36001 3 600001\n-1 3 36001\n");
}

/// A return after the first one is a `b` to the shared epilogue. When the
/// block before it falls into that `b` with the instructions that also
/// precede the epilogue, they are merged with that copy and the `b` goes
/// there; a path that jumps to the return block must not run them.
#[test]
fn a_jump_to_a_return_block_skips_the_tail_merged_before_it() {
    require_cc!();
    let ir = r#"
decl @c_note(i64) -> i64 import

func @pick(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64):
  r = call @c_note(a)
  brif a, block1, block2
block1:
  m = iconst.i64 -1
  store m, p
  return
block2:
  brif b, block3, block4
block3:
  n = iconst.i64 9
  store n, p+8
  jump block5
block4:
  r2 = call @c_note(b)
  m2 = iconst.i64 -1
  store m2, p
  jump block5
block5:
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t c_note(int64_t x) { return x + 1; }
void pick(int64_t *, int64_t, int64_t);
int main(void) {
  int64_t v[6] = {0, 0, 0, 0, 0, 0};
  pick(&v[0], 1, 0); pick(&v[2], 0, 1); pick(&v[4], 0, 0);
  printf("%lld %lld %lld %lld %lld %lld\n", v[0], v[1], v[2], v[3], v[4], v[5]);
  return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O1] {
        assert_eq!(common::run_opt("tailret", ir, c, opt), "-1 0 0 9 -1 0\n", "{opt:?}");
    }
}

/// `add x0, x0, #32` falling into `ldr w, [x0]` (the increment is the tail
/// the loop's latch shares with the entry) is one pre-index load; an access
/// some branch leads to keeps its increment apart.
#[test]
fn increment_falling_into_an_access_is_pre_index() {
    require_cc!();
    let ir = r#"
func @skip(i64, i64) -> i64 export {
block0(p: i64, end: i64):
  v0 = iconst.i64 32
  v1 = iadd p, v0
  jump block1(v1)
block1(q: i64):
  v2 = load.i32 q
  v3 = iconst.i32 5
  v4 = icmp eq v2, v3
  brif v4, block2, block3
block2:
  v5 = icmp eq q, end
  brif v5, block3, block4
block4:
  v6 = iconst.i64 32
  v7 = iadd q, v6
  jump block1(v7)
block3:
  return q
}

func @fill(i64, i64, i64) -> i64 export {
block0(p: i64, n: i64, x: i64):
  jump block1(p, n)
block1(q: i64, i: i64):
  v0 = iconst.i64 16
  v1 = iadd q, v0
  store.i64 x, v1
  v2 = iconst.i64 1
  v3 = isub i, v2
  brif v3, block1(v1, v3), block2
block2:
  return v1
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
struct e { uint32_t tag; uint32_t pad[7]; };
struct e *skip(struct e *, struct e *);
uint64_t *fill(uint64_t *, uint64_t, uint64_t);
int main(void) {
    struct e es[8] = {{1}, {5}, {5}, {5}, {7}, {5}, {5}, {5}};
    uint64_t w[9] = {0};
    uint64_t *r = fill(w, 4, 9);
    printf("%ld %ld %ld ", (long)(skip(es, es + 7) - es), (long)(skip(es + 4, es + 7) - es), (long)(skip(es + 4, es + 6) - es));
    printf("%ld %llu %llu %llu %llu %llu\n", (long)(r - w), w[0], w[1], w[2], w[8], w[7]);
    return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("preidx", ir, c, opt), "4 7 6 8 0 0 9 9 0\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(dis.contains("[x0, #0x20]!"), "the load is pre-index:\n{dis}");
        assert!(dis.contains("#0x10]!"), "the store is pre-index:\n{dis}");
    }
}

/// Code nothing falls into stands after a jump to it, and the jump is
/// gone: here the join `block3` follows `block2` (whose `b` to it went),
/// not the return of `block4` after which it is laid out.
#[test]
fn a_run_follows_a_jump_to_it() {
    require_cc!();
    let ir = r#"
decl @ext(i64) -> i64 import

func @chain(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, p: i64):
  brif a, block1, block2
block2:
  v2 = call @ext(p)
  jump block3(v2)
block1:
  brif b, block4, block3(a)
block4:
  v1 = iconst.i64 7
  return v1
block3(x: i64):
  v3 = load.i64 p
  v4 = iadd v3, x
  v5 = call @ext(v4)
  v6 = iadd v5, x
  return v6
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t chain(int64_t, int64_t, int64_t *);
int64_t ext(int64_t x) { return x > 1000 ? 5 : x * 2; }
int main(void) {
    int64_t m = 100;
    printf("%lld %lld %lld\n", chain(1, 1, &m), chain(3, 0, &m), chain(0, 0, &m));
    return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("chain", ir, c, opt), "7 209 215\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("\tb\t").count(), 0, "no jump to the join:\n{dis}");
    }
}

/// 64 bytes or more of zeroes (a `memset`, or eight and more adjacent
/// zero words) are stored 32 at a time, from one zeroed vector register.
#[test]
fn zeroes_are_stored_as_vector_pairs() {
    require_cc!();
    let ir = r#"
func @zero100(i64) export {
block0(p: i64):
  v1 = iconst.i8 0
  v2 = iconst.i64 100
  memset p, v1, v2
  return
}

func @zero9(i64) export {
block0(p: i64):
  v1 = iconst.i64 0
  store.i64 v1, p+16
  store.i64 v1, p+24
  store.i64 v1, p+32
  store.i64 v1, p+40
  store.i64 v1, p+48
  store.i64 v1, p+56
  store.i64 v1, p+64
  store.i64 v1, p+72
  store.i64 v1, p+80
  return
}
"#;
    let c = r#"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
void zero100(unsigned char *);
void zero9(unsigned char *);
static void show(const unsigned char *b, int n) {
    int first = -1, last = -1, holes = 0;
    for (int i = 0; i < n; i++) {
        if (b[i] == 0) { if (first < 0) first = i; last = i; }
    }
    for (int i = first; i <= last; i++) holes += b[i] != 0;
    printf("%d %d %d ", first, last, holes);
}
int main(void) {
    unsigned char a[128], b[128];
    memset(a, 0xaa, sizeof a);
    memset(b, 0xbb, sizeof b);
    zero100(a + 8);
    zero9(b);
    show(a, 128);
    show(b, 128);
    printf("\n");
    return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("zeroes", ir, c, opt), "8 107 0 16 87 0 \n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("movi").count(), 2, "a zeroed register per function:\n{dis}");
        // 100 bytes: three pairs and an overlapping 8 bytes; nine words:
        // two pairs and one word.
        assert_eq!(dis.matches("stp\tq").count(), 5, "32 bytes per store:\n{dis}");
        assert_eq!(dis.matches("xzr").count(), 2, "the last 4 bytes and the ninth word:\n{dis}");
    }
}

/// `a == b || c < d` and `a != b && c >= d` as branches to one block (or
/// the first one over the second): the second compare is a `ccmp`, and one
/// conditional branch is left; a third test chains another `ccmp`.
#[test]
fn compare_chains_are_conditional_compares() {
    require_cc!();
    let ir = r#"
func @either(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  v1 = icmp eq a, b
  brif v1, block2, block1
block1:
  v2 = icmp ult c, d
  brif v2, block2, block3
block3:
  v3 = iconst.i64 0
  return v3
block2:
  v4 = iconst.i64 1
  return v4
}

func @both(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  v1 = icmp eq a, b
  brif v1, block2, block1
block1:
  v2 = icmp ult c, d
  brif v2, block2, block3
block2:
  v4 = iconst.i64 10
  return v4
block3:
  v3 = iconst.i64 20
  return v3
}

func @any3(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  v1 = icmp slt a, b
  brif v1, block2, block1
block1:
  v2 = iconst.i64 7
  v3 = icmp eq c, v2
  brif v3, block2, block4
block4:
  v5 = iconst.i64 -3
  v6 = icmp eq d, v5
  brif v6, block2, block3
block3:
  v7 = iconst.i64 0
  return v7
block2:
  v8 = iconst.i64 1
  return v8
}
"#;
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t either(int64_t, int64_t, uint64_t, uint64_t);
int64_t both(int64_t, int64_t, uint64_t, uint64_t);
int64_t any3(int64_t, int64_t, int64_t, int64_t);
int main(void) {
    printf("%lld%lld%lld%lld ", either(1, 1, 5, 2), either(1, 2, 2, 5), either(1, 2, 5, 2), either(3, 3, 1, 9));
    printf("%lld %lld %lld %lld ", both(1, 1, 5, 2), both(1, 2, 2, 5), both(1, 2, 5, 2), both(1, 2, 5, 5));
    printf("%lld%lld%lld%lld%lld\n", any3(1, 2, 0, 0), any3(2, 1, 7, 0), any3(2, 1, 0, -3), any3(2, 2, 8, 3), any3(-5, -6, 6, -2));
    return 0;
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("ccmpchain", ir, c, opt), "1101 10 10 20 20 11100\n", "{opt:?}");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert_eq!(dis.matches("ccm").count(), 4, "conditional compares:\n{dis}");
        assert_eq!(dis.matches("\tb.").count(), 3, "one conditional branch per function:\n{dis}");
    }
}

/// Pair formation must not move volatile accesses past each other, even
/// when their addresses are disjoint and two could use one LDP/STP.
#[test]
fn volatile_accesses_keep_their_order_during_load_store_pairing() {
    require_cc!();
    let ir = r#"
func @volatile_reads(i64) -> i64 export {
block0(p: i64):
  a = load.i64 volatile p
  b = load.i64 volatile p+128
  c = load.i64 volatile p+8
  ab = iadd a, b
  sum = iadd ab, c
  return sum
}
func @volatile_writes(i64, i64) export {
block0(p: i64, x: i64):
  store volatile x, p
  store volatile x, p+128
  store volatile x, p+8
  return
}
"#;
    let c = r#"
#include <stdint.h>
#include <stdio.h>
int64_t volatile_reads(int64_t *);
void volatile_writes(int64_t *, int64_t);
int main(void) {
    int64_t values[17] = {0};
    volatile_writes(values, 7);
    printf("%lld\n", volatile_reads(values));
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("volatile_pairs", ir, c, opt), "21\n");
    }
    let dis = common::disasm_ir(ir);
    if !dis.is_empty() {
        assert!(!dis.contains("ldp\t") && !dis.contains("stp\t"), "volatile accesses stay separate and in order:\n{dis}");
        assert!(!dis.contains("dmb\t"), "volatile accesses do not require a hardware fence:\n{dis}");
        assert_eq!(dis.matches("ldr\t").count(), 3, "{dis}");
        assert_eq!(dis.matches("str\t").count(), 3, "{dis}");
    }
}

#[test]
fn paired_float_loads_respect_aliases_at_the_signed_offset_boundary() {
    require_cc!();
    let ir = r#"
func @read_after_store(i64, f64) -> f64 export {
block0(v0: i64, v1: f64):
  v2 = iconst.i64 9223372036854775792
  v3 = iadd v0, v2
  v4 = load.f64 v3
  v5 = iconst.i64 9223372036854775799
  v6 = iadd v0, v5
  store v1, v6+1
  v7 = iconst.i64 9223372036854775800
  v8 = iadd v0, v7
  v9 = load.f64 v8
  v10 = fadd v4, v9
  return v10
}
"#;
    let c = r#"
#include <stdint.h>
#include <stdio.h>
extern double read_after_store(uint64_t, double);
int main(void) {
    double pair[] = { 1.0, 2.0 };
    uint64_t base = (uintptr_t)pair - UINT64_C(9223372036854775792);
    printf("%.0f\n", read_after_store(base, 42.0));
}
"#;
    assert_eq!(common::run("pair_alias_wrap", ir, c).trim(), "43");
}

#[test]
fn byte_store_invalidates_a_wide_load_across_signed_offset_boundary() {
    require_cc!();
    let ir = r#"
func @overlap(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 9223372036854775804
  v2 = iadd v0, v1
  v3 = iconst.i64 0
  store v3, v2
  v4 = iconst.i64 -9223372036854775808
  v5 = iadd v0, v4
  v6 = iconst.i8 42
  store v6, v5
  v7 = load.i64 v2
  return v7
}
"#;
    let c = r#"
#include <stdint.h>
#include <stdio.h>
extern uint64_t overlap(uint64_t);
int main(void) {
    uint64_t n = 0;
    uint64_t base = (uintptr_t)&n - UINT64_C(9223372036854775804);
    printf("%d\n", overlap(base) == (UINT64_C(42) << 32));
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("partial_alias_wrap", ir, c, opt).trim(), "1", "{opt:?}");
    }
}

/// Values spilled across a call and permuted around a loop, in a frame far
/// over 32 KB: the parallel moves go stack to stack (and constants into
/// spill slots) at offsets beyond the `ldr`/`str` immediate, through x17.
#[test]
fn spill_moves_in_a_frame_over_32k() {
    require_cc!();
    // Over 4096 spill slots: the slots at the top are past 32 KB from sp.
    let n = 4200;
    let vals = |p: &str| (0..n).map(|k| format!("{p}{k}")).collect::<Vec<_>>();
    let mut ir = String::from("decl @c_fill(i64) -> i64 import\nfunc @perm(i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(cnt: i64):\n  zi = iconst.i64 0\n");
    for k in 0..n {
        ir += &format!("  c{k} = iconst.i64 {}\n", k + 1);
    }
    ir += &format!("  jump block1(zi, {})\n", vals("c").join(", "));
    ir += &format!("block1(i: i64, {}):\n", vals("a").iter().map(|a| format!("{a}: i64")).collect::<Vec<_>>().join(", "));
    ir += "  p = stack_addr ss0+8\n  store i, p\n  r = call @c_fill(p)\n  t = iadd a0, r\n  one = iconst.i64 1\n  i1 = iadd i, one\n  more = icmp slt i1, cnt\n";
    let mut next = vals("a")[1..].to_vec();
    next.push("t".into());
    ir += &format!("  brif more, block2, block3\nblock2:\n  jump block1(i1, {})\nblock3:\n", next.join(", "));
    ir += "  s0 = iadd a0, i1\n";
    for k in 1..n {
        ir += &format!("  m{k} = imul a{k}, c{}\n  s{k} = iadd s{}, m{k}\n", k % 7, k - 1);
    }
    ir += &format!("  return s{}\n}}\n", n - 1);
    let c = r#"
#include <stdio.h>
#include <stdint.h>
int64_t perm(int64_t);
int64_t c_fill(int64_t *p) { return *p * 3 + 1; }
static int64_t ref(int64_t cnt) {
  int64_t a[4200], c[4200];
  for (int k = 0; k < 4200; k++) c[k] = a[k] = k + 1;
  int64_t i = 0;
  for (;;) {
    int64_t t = a[0] + i * 3 + 1;
    i++;
    if (!(i < cnt)) break;
    for (int k = 0; k < 4199; k++) a[k] = a[k + 1];
    a[4199] = t;
  }
  int64_t s = a[0] + i;
  for (int k = 1; k < 4200; k++) s += a[k] * c[k % 7];
  return s;
}
int main(void) { printf("%d %d\n", perm(100) == ref(100), perm(3) == ref(3)); return 0; }
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("perm", &ir, c, opt), "1 1\n", "{opt:?}");
    }
}

#[test]
fn compare_exchange_result_can_share_the_expected_argument() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for (ty, bits, cty) in [("i8", 8, "uint8_t"), ("i16", 16, "uint16_t"), ("i32", 32, "uint32_t"), ("i64", 64, "uint64_t")] {
        ir += &format!("func @swap_{ty}(i64, i64, i64) -> i64 export {{\nblock0(expected: i64, desired: i64, address: i64):\n  e = trunc.{ty} expected\n  d = trunc.{ty} desired\n  old = atomic_cas.{ty} acqrel address, e, d\n  result = uext.i64 old\n  return result\n}}\n")
            .replace("trunc.i64 expected", "band expected, expected")
            .replace("trunc.i64 desired", "band desired, desired")
            .replace("uext.i64 old", if bits == 64 { "band old, old" } else { "uext.i64 old" });
        c += &format!("uint64_t swap_{ty}(uint64_t, uint64_t, void *);\n");
        checks += &format!("{{ {cty} x = 128; uint64_t old = swap_{ty}(128 | ({bits} < 64 ? 0xbeef000000000000ull : 0), 7, &x); if (old != 128 || x != 7) puts(\"bad success {ty}\"); old = swap_{ty}(128, 9, &x); if (old != 7 || x != 7) puts(\"bad failure {ty}\"); }}\n");
    }
    c += &format!("int main(void) {{ {checks} puts(\"ok\"); }}\n");
    assert_eq!(common::run("cas_result_expected", &ir, &c), "ok\n");
}

#[test]
fn shifted_extensions_preserve_only_the_surviving_low_bits() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for bits in [8, 16, 32] {
        for signed in [false, true] {
            for shift in [63 - bits, 64 - bits, 63] {
                let ext = if signed { "sext" } else { "uext" };
                let name = format!("shift_{bits}_{ext}_{shift}");
                ir.push_str(&format!("func @{name}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  low = trunc.i{bits} x\n  wide = {ext}.i64 low\n  amount = iconst.i64 {shift}\n  moved = ishl wide, amount\n  result = bor moved, y\n  return result\n}}\n"));
                c.push_str(&format!("uint64_t {name}(uint64_t, uint64_t);\n"));
                let ty = format!("{}int{bits}_t", if signed { "" } else { "u" });
                checks.push_str(&format!("if ({name}(x,y) != (((uint64_t)({ty})x << {shift}) | y)) return 1;\n"));
            }
        }
    }
    c.push_str("int main(void) { uint64_t values[] = {0, 1, 127, 128, 0xffff0000ffff0080, 0xffffffff, 0x80000000, UINT64_MAX}; for(int i=0;i<8;i++) for(int j=0;j<8;j++) { uint64_t x=values[i], y=values[j];\n");
    c.push_str(&checks);
    c.push_str("} puts(\"ok\"); return 0; }\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("shifted_extensions", &ir, &c, opt), "ok\n", "{opt:?}");
    }
}

#[test]
fn word_selections_clear_dirty_upper_bits() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for (name, operation, expected) in [
        ("choose", "select flag, a, b", "flag ? (uint32_t)x : (uint32_t)y"),
        ("min_s", "smin a, b", "(int32_t)x < (int32_t)y ? (uint32_t)x : (uint32_t)y"),
        ("max_s", "smax a, b", "(int32_t)x > (int32_t)y ? (uint32_t)x : (uint32_t)y"),
        ("min_u", "umin a, b", "(uint32_t)x < (uint32_t)y ? (uint32_t)x : (uint32_t)y"),
        ("max_u", "umax a, b", "(uint32_t)x > (uint32_t)y ? (uint32_t)x : (uint32_t)y"),
    ] {
        ir.push_str(&format!("func @{name}(i64, i64, i8) -> i64 export {{\nblock0(x: i64, y: i64, flag: i8):\n  a = trunc.i32 x\n  b = trunc.i32 y\n  chosen = {operation}\n  wide = uext.i64 chosen\n  return wide\n}}\n"));
        c.push_str(&format!("uint64_t {name}(uint64_t, uint64_t, uint8_t);\n"));
        checks.push_str(&format!("if ({name}(x,y,flag) != (uint64_t)({expected})) return 1;\n"));
    }
    c.push_str("int main(void) { uint64_t values[] = {0, 1, 0xffff0000ffff0080, 0xffffffff, 0x80000000, UINT64_MAX}; for(int i=0;i<6;i++) for(int j=0;j<6;j++) for(int flag=0;flag<2;flag++) { uint64_t x=values[i], y=values[j];\n");
    c.push_str(&checks);
    c.push_str("} puts(\"ok\"); return 0; }\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("word_selections", &ir, &c, opt), "ok\n", "{opt:?}");
    }
}

#[test]
fn loop_extension_facts_reject_dirty_incoming_bits() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for bits in [8, 16, 32] {
        for loaded in [false, true] {
            let name = format!("loop_{bits}_{loaded}");
            let seed = if loaded { format!("seed = load.i{bits} p") } else { format!("seed = trunc.i{bits} x") };
            ir.push_str(&format!("func @{name}(i64, i64, i64) -> i64 export {{\nblock0(p: i64, x: i64, count: i64):\n  {seed}\n  jump block1(seed, count)\nblock1(v: i{bits}, n: i64):\n  brif n, block2, block3\nblock2:\n  one = iconst.i64 1\n  left = isub n, one\n  jump block1(v, left)\nblock3:\n  result = uext.i64 v\n  return result\n}}\n"));
            c.push_str(&format!("uint64_t {name}(void*, uint64_t, uint64_t);\n"));
            checks.push_str(&format!("if ({name}(&x,x,n) != (uint{bits}_t)x) return 1;\n"));
        }
    }
    c.push_str("int main(void) { uint64_t values[] = {0, 1, 127, 128, 0xffff0000ffff0080, 0xffffffff, 0x80000000, UINT64_MAX}; for(int i=0;i<8;i++) for(int n=0;n<5;n++) { uint64_t x=values[i];\n");
    c.push_str(&checks);
    c.push_str("} puts(\"ok\"); return 0; }\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("loop_extension_facts", &ir, &c, opt), "ok\n", "{opt:?}");
    }
}

#[test]
fn delayed_index_increment_preserves_comparison_loop_exits() {
    require_cc!();
    let ir = r#"
func @equal_words(i64, i64, i64) -> i8 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  shift = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  next = iadd i, one
  offset = ishl i, shift
  ap = iadd a, offset
  bp = iadd b, offset
  av = load.i64 ap
  bv = load.i64 bp
  same = icmp eq av, bv
  brif same, block1(next), block4
block3:
  yes = iconst.i8 1
  return yes
block4:
  no = iconst.i8 0
  return no
}
"#;
    let c = r#"
#include <stdint.h>
#include <stdio.h>
uint8_t equal_words(const uint64_t *, const uint64_t *, uint64_t);
int main(void) {
    uint64_t a[64], b[64];
    for (int i = 0; i < 64; i++) a[i] = b[i] = (uint64_t)i * 0x123456789abcdefull;
    for (int n = 0; n <= 64; n++) {
        if (!equal_words(a, b, n)) return 1;
        for (int i = 0; i < n; i++) {
            b[i] ^= 1;
            if (equal_words(a, b, n)) return 2;
            b[i] ^= 1;
        }
    }
    puts("ok");
}
"#;
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("index_increment", ir, c, opt), "ok\n");
    }
}

#[test]
fn large_positive_and_negative_field_displacements() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nstatic unsigned char data[0x400000];\n");
    let mut checks = String::new();
    for (i, off) in [0x123458i64, -0x123458, 0x123003, 0x123ffe].into_iter().enumerate() {
        ir += &format!("func @field{i}(i64, i64) -> i64 export {{\nblock0(p: i64, v: i64):\n  old = load.i64 p{off:+}\n  store v, p{off:+}\n  return old\n}}\n");
        c += &format!("uint64_t field{i}(void *, uint64_t);\n");
        checks += &format!("{{ uint64_t x = 0x123456789abcdef0ull, y; unsigned char *p = data + 0x200000; memcpy(p + ({off}), &x, 8); if (field{i}(p, ~x) != x) puts(\"bad read\"); memcpy(&y, p + ({off}), 8); if (y != ~x) puts(\"bad write\"); }}\n");
    }
    c += &format!("int main(void) {{ {checks} puts(\"ok\"); }}\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        assert_eq!(common::run_opt("large_fields", &ir, &c, opt), "ok\n");
    }
}

#[test]
fn exhaustive_jump_table_dispatches_every_valid_tag() {
    require_cc!();
    let ir = "unreachable_traps\nfunc @dispatch(i64, i64) -> i64 export {\nblock0(tag: i64, p: i64):\n  switch tag, block5 [7: block1, 8: block2, 10: block3, 11: block4]\nblock1:\n  a = load.i64 p\n  return a\nblock2:\n  b = load.i64 p+8\n  return b\nblock3:\n  c = load.i64 p+16\n  return c\nblock4:\n  d = load.i64 p+24\n  return d\nblock5:\n  trap 1\n}\n";
    let c = "#include <stdint.h>\n#include <stdio.h>\nuint64_t dispatch(uint64_t, const uint64_t *);\nint main(void) { uint64_t v[] = {17,3,91,42}; uint64_t tags[] = {7,8,10,11}; for (int i=0;i<4;i++) if(dispatch(tags[i],v)!=v[i]) return 1; puts(\"ok\"); }\n";
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("exhaustive_dispatch", ir, c, opt), "ok\n");
    }
}

#[test]
fn merged_jump_tables_preserve_defaults_and_distinct_arguments() {
    require_cc!();
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for (name, tags, values) in [
        ("uniform", [0,1,2,3], [42,42,42,42]),
        ("hole", [0,1,3,4], [42,42,42,42]),
        ("distinct", [0,1,2,3], [42,43,44,45]),
    ] {
        ir.push_str(&format!("func @{name}(i64) -> i64 export {{\nblock0(tag: i64):\n  switch tag, block5 [{}: block1, {}: block2, {}: block3, {}: block4]\n", tags[0],tags[1],tags[2],tags[3]));
        for (i,v) in values.iter().enumerate() { ir.push_str(&format!("block{}:\n  v{i} = iconst.i64 {v}\n  jump block6(v{i})\n",i+1)); }
        ir.push_str("block5:\n  miss = iconst.i64 7\n  return miss\nblock6(result: i64):\n  return result\n}\n");
        c.push_str(&format!("uint64_t {name}(uint64_t);\n"));
        let mut expected = String::from("7");
        for (t,v) in tags.into_iter().zip(values).rev() { expected = format!("(x=={t} ? {v} : {expected})"); }
        checks.push_str(&format!("if ({name}(x) != {expected}) return 1;\n"));
    }
    c.push_str("int main(void) { for(uint64_t x=0;x<8;x++) {\n");
    c.push_str(&checks);
    c.push_str("} if(uniform(UINT64_MAX)!=7 || hole(UINT64_MAX)!=7 || distinct(UINT64_MAX)!=7) return 2; puts(\"ok\"); return 0; }\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("merged_jump_tables", &ir, &c, opt), "ok\n", "{opt:?}");
    }
}

#[test]
fn boolean_compare_flags_preserve_signed_unsigned_and_narrow_results() {
    require_cc!();
    let conditions = [("eq", "==", false), ("ne", "!=", false), ("slt", "<", true), ("sle", "<=", true), ("sgt", ">", true), ("sge", ">=", true), ("ult", "<", false), ("ule", "<=", false), ("ugt", ">", false), ("uge", ">=", false)];
    let mut ir = String::new();
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    let mut checks = String::new();
    for bits in [8, 32, 64] {
        for (n, &(cc, cmp, signed)) in conditions.iter().enumerate() {
            let (cc2, cmp2, signed2) = conditions[(n + 3) % conditions.len()];
            for form in 0..6 {
                let name = format!("compare_{bits}_{n}_{form}");
                let op = match form {
                    0 => "band x, y", 1 => "bor x, y", 2 => "select x, y, zero",
                    3 => "select x, zero, y", 4 => "select x, y, one", _ => "select x, one, y",
                };
                ir.push_str(&format!("func @{name}(i{bits}, i{bits}, i{bits}, i{bits}) -> i8 export {{\nblock0(a: i{bits}, b: i{bits}, c: i{bits}, d: i{bits}):\n  x = icmp {cc} a, b\n  y = icmp {cc2} c, d\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  z = {op}\n  return z\n}}\n"));
                let ty = format!("uint{bits}_t");
                c.push_str(&format!("uint8_t {name}({ty}, {ty}, {ty}, {ty});\n"));
                let t1 = format!("{}int{bits}_t", if signed { "" } else { "u" });
                let t2 = format!("{}int{bits}_t", if signed2 { "" } else { "u" });
                let expected = match form { 0 => "x && y", 1 => "x || y", 2 => "x ? y : 0", 3 => "x ? 0 : y", 4 => "x ? y : 1", _ => "x ? 1 : y" };
                checks.push_str(&format!("{{ int x = ({t1})a {cmp} ({t1})b; int y = ({t2})c {cmp2} ({t2})d; if ({name}(a,b,c,d) != ({expected})) return 1; }}\n"));
            }
        }
    }
    c.push_str("int main(void) { uint64_t values[] = {0, 1, 127, 128, 255, 256, 0x7fffffff, 0x80000000, 0xffffffff, 0x7fffffffffffffff, 0x8000000000000000, UINT64_MAX};\nfor(int i=0;i<12;i++) for(int j=0;j<12;j++) for(int k=0;k<12;k++) { uint64_t a=values[i], b=values[j], c=values[k], d=values[(i+j+k)%12];\n");
    c.push_str(&checks);
    c.push_str("} puts(\"ok\"); return 0; }\n");
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        assert_eq!(common::run_opt("boolean_compares", &ir, &c, opt), "ok\n", "{opt:?}");
    }
}
