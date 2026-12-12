//! Devirtualized calls, compiled and run: a vtable known through a join, a
//! helper's parameter or a function's result is called directly, and the
//! program computes what it does at O0. The tables that must not be read
//! at compile time are the test: the driver rewrites a writable vtable
//! before it calls, and picks among tables and slots at run time.

mod common;

const IR: &str = r#"
decl @c_neg(i64) -> i64 import
func @double(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iadd v0, v0
  return v1
}
func @triple(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = iadd v0, v0
  v2 = iadd v1, v0
  return v2
}
func @square(i64) -> i64 local noinline {
block0(v0: i64):
  v1 = imul v0, v0
  return v1
}
data @vt_a local rodata align 8 = "\00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 24 @double reloc 32 @triple
data @vt_a2 local rodata align 8 = "\00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 24 @double reloc 32 @square
data @vt_rw export data align 8 = "\00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 24 @double reloc 32 @triple
data @one local data align 8 = "\07\00\00\00\00\00\00\00"

func @same_join(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4+24
  v6 = call_indirect sig0, v5(v1)
  return v6
}
func @agree_join(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a2
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4+24
  v6 = call_indirect sig0, v5(v1)
  return v6
}
func @differ_join(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a2
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4+32
  v6 = call_indirect sig0, v5(v1)
  return v6
}
func @rw_join(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_rw
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_rw
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned v4+24
  v6 = call_indirect sig0, v5(v1)
  return v6
}
func @dynamic(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  brif v1, block1, block2
block1:
  v2 = symbol_addr @vt_a
  jump block3(v2)
block2:
  v3 = symbol_addr @vt_a
  jump block3(v3)
block3(v4: i64):
  v7 = iconst.i64 3
  v8 = ishl v0, v7
  v9 = iadd v4, v8
  v5 = load.i64 notrap aligned readonly v9+24
  v6 = call_indirect sig0, v5(v1)
  return v6
}
func @helper(i64, i64, i64) -> i64 local noinline {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3
block2:
  v7 = load.i64 notrap aligned readonly v1+24
  v8 = call_indirect sig0, v7(v0)
  v9 = iadd v5, v8
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11, v9)
block3:
  return v5
}
func @helper_rw(i64, i64, i64) -> i64 local noinline {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v2
  brif v6, block2, block3
block2:
  v7 = load.i64 notrap aligned v1+24
  v8 = call_indirect sig0, v7(v0)
  v9 = iadd v5, v8
  v10 = iconst.i64 1
  v11 = iadd v4, v10
  jump block1(v11, v9)
block3:
  return v5
}
func @via_helper(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @vt_a
  v3 = call @helper(v0, v2, v1)
  return v3
}
func @via_helper_rw(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = symbol_addr @vt_rw
  v3 = call @helper_rw(v0, v2, v1)
  return v3
}
func @apply(i64, i64) -> i64 local noinline {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = call_indirect sig0, v0(v1)
  v3 = call_indirect sig0, v0(v2)
  return v3
}
func @via_apply(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @triple
  v2 = call @apply(v1, v0)
  return v2
}
func @make(i64) -> i64, i64 local noinline {
block0(v0: i64):
  v1 = symbol_addr @one
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt_a
  return v1, v2
block2:
  v3 = symbol_addr @vt_a
  return v1, v3
}
func @returned(i64, i64) -> i64 export {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2, v3 = call @make(v0)
  v4 = load.i64 notrap aligned readonly v3+32
  v5 = load.i64 v2
  v6 = iadd v5, v1
  v7 = call_indirect sig0, v4(v6)
  return v7
}
"#;

const C: &str = r#"
#include <stdio.h>
#include <stdint.h>
typedef int64_t (*method)(int64_t);
extern method vt_rw[5];
int64_t same_join(int64_t, int64_t);
int64_t agree_join(int64_t, int64_t);
int64_t differ_join(int64_t, int64_t);
int64_t rw_join(int64_t, int64_t);
int64_t dynamic(int64_t, int64_t);
int64_t via_helper(int64_t, int64_t);
int64_t via_helper_rw(int64_t, int64_t);
int64_t via_apply(int64_t);
int64_t returned(int64_t, int64_t);
int64_t c_neg(int64_t x) { return -x; }
int main() {
  printf("%lld %lld\n", same_join(0, 5), same_join(1, 6));
  printf("%lld %lld\n", agree_join(0, 5), agree_join(1, 6));
  printf("%lld %lld\n", differ_join(0, 5), differ_join(1, 5));
  printf("%lld %lld\n", rw_join(0, 5), via_helper_rw(5, 3));
  vt_rw[3] = c_neg;
  printf("%lld %lld\n", rw_join(1, 5), via_helper_rw(5, 3));
  printf("%lld %lld\n", dynamic(0, 5), dynamic(1, 5));
  printf("%lld %lld\n", via_helper(5, 4), via_helper(5, 0));
  printf("%lld %lld %lld\n", via_apply(2), returned(0, 1), returned(1, 2));
  return 0;
}
"#;

const WANT: &str = "10 12\n10 12\n25 15\n10 30\n-5 -15\n10 15\n40 0\n18 24 27\n";

#[test]
fn devirtualized_calls_compute_what_indirect_ones_do() {
    require_cc!();
    for (tag, opt) in [
        ("devirt0", forge::OptLevel::O0),
        ("devirt1", forge::OptLevel::O1),
        ("devirt2", forge::OptLevel::O2),
        ("devirt3", forge::OptLevel::O3),
    ] {
        assert_eq!(common::run_opt(tag, IR, C, opt), WANT, "{tag}");
    }
}

/// The instructions of `name` in a disassembly, when it has a body of its
/// own: a function identical to another is folded into it.
fn body<'a>(dis: &'a str, name: &str) -> Option<&'a str> {
    let start = dis.find(&format!("<_{name}>:")).or_else(|| dis.find(&format!("<{name}>:")))?;
    let rest = &dis[start..];
    let head = rest.find('\n')?;
    let end = rest[head..].find(">:\n").map_or(rest.len(), |e| head + e);
    Some(&rest[..end])
}

/// At O1 as at O2, the calls whose target is known are direct (AArch64
/// `bl`, x86-64 `call`), or gone into their caller; the others stay
/// indirect (`blr`, `call *`), one in each function that has one.
#[test]
fn known_targets_are_direct_calls() {
    let arm = common::aarch64();
    if !common::native() || !(arm || common::test_triple().starts_with("x86_64")) {
        return;
    }
    let indirect = |b: &str| {
        if arm {
            b.matches("\tblr\t").count() + b.matches("\tbr\t").count()
        } else {
            b.lines().filter(|l| (l.contains("\tcall") || l.contains("\tjmp")) && l.contains('*')).count()
        }
    };
    for opt in [forge::OptLevel::O1, forge::OptLevel::O2] {
        let obj = common::tmpdir().join(format!("devirt-dis-{opt:?}-{}.o", std::process::id()));
        std::fs::write(&obj, common::compile_ir(IR, opt)).unwrap();
        let dis = common::disasm_any(&obj);
        let _ = std::fs::remove_file(&obj);
        if dis.is_empty() {
            eprintln!("skipping: no disassembler");
            return;
        }
        let mut seen = 0;
        for direct in ["same_join", "agree_join", "via_helper", "via_apply", "returned", "helper", "helper.slow", "apply"] {
            let Some(b) = body(&dis, direct) else { continue };
            seen += 1;
            assert_eq!(indirect(b), 0, "{opt:?} {direct}:\n{b}");
        }
        assert!(seen >= 4, "{opt:?}:\n{dis}");
        // `helper_rw` is not split by `fastpath`: its loop comes back to the
        // test the fast way would keep.
        for kept in ["differ_join", "rw_join", "dynamic", "helper_rw"] {
            let b = body(&dis, kept).unwrap_or_else(|| panic!("{opt:?}: no {kept} in:\n{dis}"));
            assert_eq!(indirect(b), 1, "{opt:?} {kept}:\n{b}");
        }
        assert_eq!(indirect(&dis), 4, "{opt:?}:\n{dis}");
    }
}

/// A C++ exception thrown by a callee that was called through a vtable:
/// the direct call that replaces it keeps its landing pad, in the function
/// with the join and in the helper.
#[test]
fn devirtualized_invoke_runs_its_cleanup() {
    require_cc!();
    let ir = r#"
unwind
decl @thrower(i64) -> i64 import
decl @note(i64) import nounwind
decl @_Unwind_Resume(ptr) import cold
data @vt local rodata align 8 = "\00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 24 @thrower
func @joined(i64, i64) -> i64 export noinline {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v20 = iconst.i64 100
  v21 = iadd v1, v20
  brif v0, block1, block2
block1:
  v2 = symbol_addr @vt
  jump block3(v2)
block2:
  v3 = symbol_addr @vt
  jump block3(v3)
block3(v4: i64):
  v5 = load.i64 notrap aligned readonly v4+24
  v6 = call_indirect sig0, v5(v1)
  invoke block4, unwind block5
block4:
  v7 = iadd v6, v21
  return v7
block5: cold
  v8 = landingpad
  call @note(v21)
  call @_Unwind_Resume(v8)
  trap 1
}
func @helper(i64, i64) -> i64 local noinline {
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v20 = iconst.i64 200
  v21 = iadd v1, v20
  v5 = load.i64 notrap aligned readonly v0+24
  v6 = call_indirect sig0, v5(v1)
  invoke block4, unwind block5
block4:
  v7 = iadd v6, v21
  return v7
block5: cold
  v8 = landingpad
  call @note(v21)
  call @_Unwind_Resume(v8)
  trap 1
}
func @via_helper(i64) -> i64 export noinline {
block0(v0: i64):
  v1 = symbol_addr @vt
  v2 = call @helper(v1, v0)
  return v2
}
"#;
    let cpp = r#"
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include "forge-test-personality.h"
extern "C" int64_t joined(int64_t, int64_t);
extern "C" int64_t via_helper(int64_t);
extern "C" void note(int64_t v) {
  static int calls = 0;
  assert(++calls <= 4);
  std::printf("note %lld\n", (long long)v);
}
extern "C" int64_t thrower(int64_t a) {
  if (a == 13) throw std::runtime_error("boom");
  return a * 2;
}
int main() {
  std::printf("%lld %lld\n", (long long)joined(0, 5), (long long)joined(1, 6));
  for (int which = 0; which < 2; which++) {
    try {
      joined(which, 13);
    } catch (const std::exception &e) {
      std::printf("caught %s\n", e.what());
    }
  }
  std::printf("%lld\n", (long long)via_helper(5));
  try {
    via_helper(13);
  } catch (const std::exception &e) {
    std::printf("caught %s\n", e.what());
  }
  return 0;
}
"#;
    let want = "115 118\nnote 113\ncaught boom\nnote 113\ncaught boom\n215\nnote 213\ncaught boom\n";
    for (tag, opt) in [
        ("devirtunwind0", forge::OptLevel::O0),
        ("devirtunwind2", forge::OptLevel::O2),
        ("devirtunwind3", forge::OptLevel::O3),
    ] {
        assert_eq!(common::run_lang(tag, ir, cpp, opt, "cpp"), want, "{tag}");
    }
}
