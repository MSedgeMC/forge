mod common;

use std::process::Command;

const KERNEL: &str = r#"
func @kernel(PTR, PTR) -> i64 export {
block0(p: PTR, end: PTR):
  zero = iconst.i64 0
  jump block1(p, zero, zero)
block1(cur: PTR, sum: i64, squares: i64):
  ptr = nonnull.PTR cur
  more = icmp ne ptr, end
  brif more, block2, block3
block2:
  x = load.i32 ptr
  wide = uext.i64 x
  sq = imul wide, wide
  s1 = iadd sum, wide
  s2 = iadd squares, sq
  four = iconst.PTR 4
  next = iadd ptr, four
  jump block1(next, s1, s2)
block3:
  r = bxor sum, squares
  return r
}
"#;

#[test]
fn x86_64_runs_the_packed_widening_reduction() {
    require_cc!();
    if !common::test_triple().starts_with("x86_64") {
        return;
    }
    let ir = KERNEL.replace("PTR", "i64");
    let obj = common::compile_ir(&ir, forge::OptLevel::O3);
    assert!(obj.windows(3).any(|op| op == [0x66, 0x0f, 0xf4]), "missing pmuludq");
    common::run_opt("packed_widening", &ir, r#"
#include <stdint.h>
#include <string.h>

uint64_t kernel(const void *start, const void *end);

int main(void) {
    const uint32_t sample[] = {42, 0xffffffff, 0x80000000, 0x7fffffff, 67, 0x80000000, 99, 0xfffffffe, 2};
    _Alignas(16) unsigned char data[1 + sizeof sample];
    memcpy(data + 1, sample, sizeof sample);
    uint64_t sum = 0, squares = 0;
    for (unsigned n = 0; n <= sizeof sample / sizeof sample[0]; ++n) {
        if (kernel(data + 1, data + 1 + 4 * n) != (sum ^ squares))
            return n + 1;
        if (n < sizeof sample / sizeof sample[0]) {
            uint64_t x = sample[n];
            sum += x;
            squares += x * x;
        }
    }
    return 0;
}
"#, forge::OptLevel::O3);
}

/// 64-bit lane multiplies of 32-bit operands, as `_mm_mul_epu32`,
/// `_mm_mul_epi32` and their AVX2 versions reach the backend, next to the
/// multiplies that need all 64 bits of their operands.
const LANE_MULTIPLIES: &str = r#"
decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import
func @mul_epu32(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  m = vconst 0xffffffff, 0xffffffff
  x = vband.i64x2 a, m
  y = vband.i64x2 b, m
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_epu32_const(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  m = vconst 0xffffffff, 0xffffffff
  x = vband.i64x2 a, m
  k = vconst 0x9e3779b1, 0xffffffff
  r = vimul.i64x2 x, k
  store r, pr
  return
}
func @mul_narrow_mask(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  m = vconst 0xffffffff, 0xffffffff
  n = vconst 0xffff, 0xffff
  x = vband.i64x2 a, n
  y = vband.i64x2 b, m
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_high_halves(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  m = vconst 0xffffffff, 0xffffffff
  n = vconst 32, 32
  x = vushr.i64x2 a, n
  y = vband.i64x2 b, m
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_xxh3_round(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  k = vbxor.i64x2 a, b
  hi = shuffle k, k, [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3]
  m = vconst 0xffffffff, 0xffffffff
  x = vband.i64x2 k, m
  y = vband.i64x2 hi, m
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_epi32(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  n = vconst 32, 32
  a1 = shuffle a, a, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]
  a2 = shuffle a1, a1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]
  x = vsshr.i64x2 a2, n
  b1 = shuffle b, b, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]
  b2 = shuffle b1, b1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]
  y = vsshr.i64x2 b2, n
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_signed_high_halves(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  n = vconst 32, 32
  x = vsshr.i64x2 a, n
  y = vsshr.i64x2 b, n
  r = vimul.i64x2 x, y
  store r, pr
  return
}
func @mul_i64(i64, i64, i64) export {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v128 pa
  b = load.v128 pb
  r = vimul.i64x2 a, b
  store r, pr
  return
}
func @mul_epu32_256(i64, i64, i64) export target_features "avx2" {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v256 pa
  b = load.v256 pb
  h = vconst 0xffffffff, 0xffffffff
  m = vconcat h, h
  x = vband.i64x4 a, m
  y = vband.i64x4 b, m
  r = vimul.i64x4 x, y
  store r, pr
  return
}
func @mul_epi32_256(i64, i64, i64) export target_features "avx2" {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v256 pa
  b = load.v256 pb
  al = vhalf.lo a
  ah = vhalf.hi a
  a1 = shuffle al, ah, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  x = call @__forge_x86_vpmovsxdq_256(a1)
  bl = vhalf.lo b
  bh = vhalf.hi b
  b1 = shuffle bl, bh, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  y = call @__forge_x86_vpmovsxdq_256(b1)
  r = vimul.i64x4 x, y
  store r, pr
  return
}
func @mul_i64_256(i64, i64, i64) export target_features "avx2" {
block0(pa: i64, pb: i64, pr: i64):
  a = load.v256 pa
  b = load.v256 pb
  r = vimul.i64x4 a, b
  store r, pr
  return
}
"#;

const LANE_MULTIPLIES_DRIVER: &str = r#"
#include <cpuid.h>
#include <stdint.h>
#include <stdio.h>

typedef void kernel(const uint64_t *, const uint64_t *, uint64_t *);
typedef uint64_t scalar(uint64_t, uint64_t, unsigned);
kernel mul_epu32, mul_epu32_const, mul_narrow_mask, mul_high_halves, mul_xxh3_round, mul_epi32,
    mul_signed_high_halves, mul_i64, mul_epu32_256, mul_epi32_256, mul_i64_256;

static uint64_t lo(uint64_t x) { return (uint32_t)x; }
static int64_t slo(uint64_t x) { return (int32_t)x; }
static uint64_t ref_epu32(uint64_t a, uint64_t b, unsigned lane) { return lo(a) * lo(b); }
static uint64_t ref_const(uint64_t a, uint64_t b, unsigned lane) { return lo(a) * (lane ? 0xffffffffu : 0x9e3779b1u); }
static uint64_t ref_narrow(uint64_t a, uint64_t b, unsigned lane) { return (a & 0xffff) * lo(b); }
static uint64_t ref_high(uint64_t a, uint64_t b, unsigned lane) { return (a >> 32) * lo(b); }
static uint64_t ref_round(uint64_t a, uint64_t b, unsigned lane) { return lo(a ^ b) * ((a ^ b) >> 32); }
static uint64_t ref_epi32(uint64_t a, uint64_t b, unsigned lane) { return (uint64_t)(slo(a) * slo(b)); }
static uint64_t ref_shigh(uint64_t a, uint64_t b, unsigned lane) { return (uint64_t)(slo(a >> 32) * slo(b >> 32)); }
static uint64_t ref_i64(uint64_t a, uint64_t b, unsigned lane) { return a * b; }

static const uint64_t EDGE[] = {
    0, 1, 2, 0xffff, 0x10000, 0x7fffffff, 0x80000000, 0xffffffff, 0x100000000, 0x100000001,
    0x7fffffff00000000, 0x7fffffffffffffff, 0x8000000000000000, 0x8000000080000000, 0xffffffff00000000,
    0xffffffff00000001, 0xffffffff7fffffff, 0xffffffff80000000, 0xfffffffffffffffe, 0xffffffffffffffff,
    0x0123456789abcdef, 0xdeadbeefcafebabe, 0x9e3779b185ebca87,
};
enum { N = sizeof EDGE / sizeof EDGE[0] };

static int check(const char *name, kernel *k, scalar *ref, unsigned lanes) {
    for (unsigned i = 0; i < N; ++i)
        for (unsigned j = 0; j < N; ++j) {
            uint64_t a[4], b[4], r[4];
            for (unsigned l = 0; l < lanes; ++l) {
                a[l] = EDGE[(i + 7 * l) % N];
                b[l] = EDGE[(j + 11 * l) % N];
            }
            k(a, b, r);
            for (unsigned l = 0; l < lanes; ++l) {
                uint64_t want = ref(a[l], b[l], l);
                if (r[l] != want) {
                    printf("%s lane %u: %#llx * %#llx = %#llx, expected %#llx\n", name, l, (unsigned long long)a[l],
                        (unsigned long long)b[l], (unsigned long long)r[l], (unsigned long long)want);
                    return 1;
                }
            }
        }
    return 0;
}

static int have_avx2(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & (1u << 27 | 1u << 28)) != (1u << 27 | 1u << 28))
        return 0;
    unsigned xcr0, hi;
    __asm__("xgetbv" : "=a"(xcr0), "=d"(hi) : "c"(0));
    return (xcr0 & 6) == 6 && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 5));
}

int main(void) {
    int bad = check("mul_epu32", mul_epu32, ref_epu32, 2) | check("mul_epu32_const", mul_epu32_const, ref_const, 2)
        | check("mul_narrow_mask", mul_narrow_mask, ref_narrow, 2) | check("mul_high_halves", mul_high_halves, ref_high, 2)
        | check("mul_xxh3_round", mul_xxh3_round, ref_round, 2) | check("mul_epi32", mul_epi32, ref_epi32, 2)
        | check("mul_signed_high_halves", mul_signed_high_halves, ref_shigh, 2) | check("mul_i64", mul_i64, ref_i64, 2);
    if (have_avx2()) {
        bad |= check("mul_epu32_256", mul_epu32_256, ref_epu32, 4) | check("mul_epi32_256", mul_epi32_256, ref_epi32, 4)
            | check("mul_i64_256", mul_i64_256, ref_i64, 4);
        puts("avx2");
    }
    return bad;
}
"#;

#[test]
fn x86_64_lane_multiplies_of_32_bit_operands_match_scalar_products() {
    require_cc!();
    if !common::test_triple().starts_with("x86_64") {
        return;
    }
    for opt in [forge::OptLevel::O0, forge::OptLevel::O3] {
        let obj = common::compile_ir(LANE_MULTIPLIES, opt);
        assert!(obj.windows(3).any(|w| w == [0x66, 0x0f, 0xf4]), "{opt:?}: missing pmuludq");
        assert!(obj.windows(4).any(|w| w == [0x66, 0x0f, 0x38, 0x28]), "{opt:?}: missing pmuldq");
        // VEX.256.66.0F F4 and VEX.256.66.0F38 28, whatever the registers.
        assert!(obj.windows(3).any(|w| w[0] == 0xc5 && w[1] & 7 == 5 && w[2] == 0xf4), "{opt:?}: missing vpmuludq");
        assert!(obj.windows(4).any(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[2] & 7 == 5 && w[3] == 0x28), "{opt:?}: missing vpmuldq");
        let out = common::run_opt("lane_multiplies", LANE_MULTIPLIES, LANE_MULTIPLIES_DRIVER, opt);
        assert!(out.is_empty() || out == "avx2\n", "{opt:?}: {out}");
    }
}

#[test]
fn wasm_simd_runs_both_halves_of_the_widening_reduction() {
    let opts = forge::CompileOptions {
        triple: "wasm32-unknown-unknown".into(),
        opt_level: forge::OptLevel::O3,
        verify: true,
        threads: 1,
        ..Default::default()
    };
    let ir = format!("ptr32\nwasm_simd\n{}", KERNEL.replace("PTR", "i32"));
    let obj = common::compile_ir_with(&ir, &opts);
    for (op, name) in [
        (&[0xfd, 0x00][..], "v128.load"),
        (&[0xfd, 0xca, 0x01][..], "i64x2.extend_high_i32x4_u"),
        (&[0xfd, 0xdf, 0x01][..], "i64x2.extmul_high_i32x4_u"),
    ] {
        assert!(obj.windows(op.len()).any(|x| x == op), "missing {name}");
    }
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    assert!(sysroot.status.success());
    let sysroot = String::from_utf8(sysroot.stdout).unwrap();
    let lld = std::path::Path::new(sysroot.trim()).join("lib/rustlib").join(forge::Triple::host().text)
        .join("bin").join(format!("rust-lld{}", std::env::consts::EXE_SUFFIX));
    if !lld.is_file() || !Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipping Wasm execution: rust-lld or Node is unavailable");
        return;
    }
    let dir = common::tmpdir().join(format!("widening-wasm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let object = dir.join("kernel.o");
    let wasm = dir.join("kernel.wasm");
    std::fs::write(&object, obj).unwrap();
    let link = Command::new(lld).args(["-flavor", "wasm", "--no-entry", "--export=kernel", "--export-memory"])
        .arg(&object).arg("-o").arg(&wasm).output().unwrap();
    assert!(link.status.success(), "{}", String::from_utf8_lossy(&link.stderr));
    let js = r#"
        const assert = require('node:assert/strict');
        const mod = new WebAssembly.Module(require('node:fs').readFileSync(process.argv[1]));
        const { kernel, memory } = new WebAssembly.Instance(mod).exports;
        const data = new DataView(memory.buffer);
        const sample = [42, 0xffffffff, 0x80000000, 0x7fffffff, 67, 0x80000000, 99, 0xfffffffe, 2];
        for (const end of [data.byteLength, data.byteLength - 1]) {
            for (let n = 0; n <= sample.length; ++n) {
                const start = end - 4 * n;
                let sum = 0n, squares = 0n;
                for (let i = 0; i < n; ++i) {
                    data.setUint32(start + 4 * i, sample[i], true);
                    const x = BigInt(sample[i]);
                    sum += x;
                    squares += x * x;
                }
                assert.equal(kernel(start, end), BigInt.asIntN(64, sum ^ squares), `n=${n}, end=${end}`);
            }
        }
    "#;
    let run = Command::new("node").args(["-e", js]).arg(&wasm).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    std::fs::remove_dir_all(dir).unwrap();
}
