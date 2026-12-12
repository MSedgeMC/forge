//! Unwind edges (`invoke` / `landingpad`) through the passes. The
//! interpreter unwinds for real: `__forge_test_throw(x)` and
//! `_Unwind_Resume(x)` unwind with exception pointer `x`, an `invoke`
//! catches it on its unwind edge, and an uncaught unwind is the outcome of
//! the run. `@sink` calls are logged, so the cleanups that run, and their
//! order, are compared before and after optimization.

use forge_interp::{Val, check_refines, run_outcome};
use forge_ir::parse::parse_module;
use forge_ir::print::function_to_string;
use forge_ir::verify::verify_module;
use forge_ir::InstData;

use crate::*;

fn parse(src: &str) -> Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
    assert!(m.decls.unwind, "the test module must say `unwind`");
    m
}

fn text(m: &Module, name: &str) -> String {
    let id = m.decls.func_by_name(name).unwrap();
    m.body(id).map_or(String::from("<removed>"), |f| function_to_string(f, Some(&m.decls)))
}

/// [`text`] with the half `fastpath` moved out of the function, if any.
fn whole(m: &Module, name: &str) -> String {
    let slow = format!("{name}.slow");
    let mut t = text(m, name);
    if m.decls.func_by_name(&slow).is_some() {
        t += &text(m, &slow);
    }
    t
}

fn check(orig: &Module, m: &Module, runs: &[(&str, Vec<Val>)]) {
    verify_module(m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    for (name, args) in runs {
        let id = orig.decls.func_by_name(name).unwrap();
        let a = run_outcome(orig, id, args, 1_000_000);
        let b = run_outcome(m, id, args, 1_000_000);
        check_refines(&a, &b).unwrap_or_else(|e| panic!("{name}({args:?}): {e}\n{m}"));
    }
}

/// Optimizes at every level and compares with the original on `runs`.
fn opt_all(src: &str, runs: &[(&str, Vec<Val>)]) -> Module {
    let orig = parse(src);
    let mut last = orig.clone();
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        check(&orig, &m, runs);
        last = m;
    }
    last
}

const PRELUDE: &str = r#"
unwind
decl @__forge_test_throw(i64) import cold
decl @_Unwind_Resume(i64) import cold
decl @sink(i64) import nounwind
decl @opaque(i64) -> i64 import
"#;

#[test]
fn final_nounwind_proofs_stop_at_interposable_definitions() {
    let mut m = parse(r#"
unwind
func @leaf() local {
block0:
  return
}
func @private_caller() local {
block0:
  call @leaf()
  return
}
func @replaceable() weak {
block0:
  return
}
func @calls_replaceable() local {
block0:
  call @replaceable()
  return
}
"#);
    fnattr::mark_local_nounwind(&mut m);
    let proven = |name| m.decls.func(m.decls.func_by_name(name).unwrap()).nounwind;
    assert!(proven("leaf") && proven("private_caller"));
    assert!(!proven("replaceable") && !proven("calls_replaceable"));
}

fn vals(xs: &[u64]) -> Vec<Val> {
    xs.iter().map(|&x| Val::u64(x)).collect()
}

/// Throws when its argument is odd; has a cleanup of its own that logs and
/// resumes.
const THROWER: &str = r#"
func @thrower(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = band v0, v1
  brif v2, block1, block2
block1: cold
  call @__forge_test_throw(v0)
  trap 1
block2:
  v3 = iconst.i64 10
  v4 = iadd v0, v3
  return v4
}

func @guarded(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 100
  v2 = iadd v0, v1
  v3 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  call @sink(v2)
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  v6 = iconst.i64 7
  call @sink(v6)
  call @sink(v2)
  call @_Unwind_Resume(v5)
  trap 1
}
"#;

#[test]
fn inlined_calls_unwind_to_the_callers_pad() {
    // `guarded` and `thrower` are inlined into `outer`, whose pad catches:
    // the throw must run guarded's cleanup, then outer's, in that order.
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @outer(i64) -> i64 export {{
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = imul v0, v1
  v3 = call @guarded(v0)
  invoke block1, catch block2
block1:
  v4 = iadd v3, v2
  return v4
block2: cold
  v5 = landingpad
  call @sink(v2)
  call @sink(v5)
  v6 = iconst.i64 -1
  return v6
}}
"#
    );
    let runs: Vec<(&str, Vec<Val>)> = (0..6).map(|x| ("outer", vals(&[x]))).collect();
    let m = opt_all(&src, &runs);
    let t = text(&m, "outer");
    // Everything was inlined: the throw itself is the invoking call now.
    assert!(t.contains("call @__forge_test_throw"), "{t}");
    assert!(t.contains("invoke"), "{t}");
    assert!(!t.contains("call @guarded") && !t.contains("call @thrower"), "{t}");
    // The inlined resume re-enters the unwinder at outer's pad.
    assert!(t.contains("catch"), "{t}");
}

#[test]
fn a_cleanup_inlined_under_a_catch_stops_the_search() {
    // hashbrown's `test_catch_panic_clone_from` tests, in release: a panic
    // under `catch_unwind` aborted with "failed to initiate panic". The
    // unwinder first searches for a frame that catches, and a call site
    // whose pad is a cleanup does not count: once `guarded` is inlined
    // into `outer`, its cleanup's call site is in the frame that catches.
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @outer(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @guarded(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  call @sink(v2)
  v3 = iconst.i64 -1
  return v3
}}
"#
    );
    let runs: Vec<(&str, Vec<Val>)> = (0..6).map(|x| ("outer", vals(&[x]))).collect();
    let m = opt_all(&src, &runs);
    let t = text(&m, "outer");
    assert!(!t.contains("call @guarded") && !t.contains("call @thrower"), "{t}");
    // guarded's cleanup still runs (checked above), and its call site
    // catches. Its resume reaches the local handler directly.
    assert!(!t.contains("call @_Unwind_Resume"), "{t}");
    assert!(t.contains(", catch ") && !t.contains(", unwind "), "{t}");
}

#[test]
fn invoke_of_a_function_that_cannot_unwind_is_a_jump() {
    // `quiet` calls nothing that unwinds: its invoke folds and the pad dies,
    // also when it is not inlined.
    let src = format!(
        r#"{PRELUDE}
func @quiet(i64) -> i64 local noinline {{
block0(v0: i64):
  call @sink(v0)
  v1 = iconst.i64 5
  v2 = iadd v0, v1
  return v2
}}

func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @quiet(v0)
  invoke block1, unwind block2
block1:
  return v1
block2: cold
  v2 = landingpad
  call @sink(v2)
  call @_Unwind_Resume(v2)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[1])), ("f", vals(&[2]))]);
    let t = text(&m, "f");
    assert!(!t.contains("invoke") && !t.contains("landingpad") && !t.contains("_Unwind_Resume"), "{t}");
}

#[test]
fn glue_that_invokes_itself_cannot_unwind() {
    // Drop glue of a recursive type: it calls itself for the boxed field
    // with a pad that frees the box, and `pair_a`/`pair_b` do so through
    // each other. Nothing in them unwinds, so none of those pads is ever
    // entered: their `_Unwind_Resume` does not make the glue unwind, its
    // callers lose their pads, and so does the glue.
    let src = format!(
        r#"{PRELUDE}
func @glue(i64) local noinline {{
block0(v0: i64):
  brif v0, block1, block4
block1:
  v1 = iconst.i64 1
  v2 = isub v0, v1
  call @glue(v2)
  invoke block2, unwind block3
block2:
  call @sink(v0)
  return
block3: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  trap 1
block4:
  return
}}

func @pair_a(i64) local noinline {{
block0(v0: i64):
  brif v0, block1, block4
block1:
  v1 = iconst.i64 1
  v2 = isub v0, v1
  call @pair_b(v2)
  invoke block2, unwind block3
block2:
  call @sink(v0)
  return
block3: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  trap 1
block4:
  return
}}

func @pair_b(i64) local noinline {{
block0(v0: i64):
  brif v0, block1, block4
block1:
  v1 = iconst.i64 1
  v2 = isub v0, v1
  call @pair_a(v2)
  invoke block2, unwind block3
block2:
  return
block3: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  trap 1
block4:
  return
}}

func @f(i64) -> i64 export {{
block0(v0: i64):
  call @glue(v0)
  invoke block1, unwind block3
block1:
  call @pair_a(v0)
  invoke block2, unwind block3
block2:
  return v0
block3: cold
  v2 = landingpad
  call @sink(v2)
  call @_Unwind_Resume(v2)
  trap 1
}}
"#
    );
    let orig = parse(&src);
    for level in [OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        check(&orig, &m, &[("f", vals(&[0])), ("f", vals(&[3]))]);
        for name in ["f", "glue", "pair_a", "pair_b"] {
            let t = text(&m, name);
            assert!(!t.contains("invoke") && !t.contains("landingpad") && !t.contains("_Unwind_Resume"), "{name} at {level:?}:\n{t}");
        }
    }
}

#[test]
fn glue_that_invokes_itself_and_something_that_unwinds_keeps_its_pads() {
    // The same glue with a call that may unwind next to the recursion:
    // the pad of the recursive call is entered when an inner call unwinds.
    let src = format!(
        r#"{PRELUDE}
func @glue(i64) local noinline {{
block0(v0: i64):
  brif v0, block1, block4
block1:
  v1 = iconst.i64 1
  v2 = isub v0, v1
  v5 = call @opaque(v0)
  call @glue(v2)
  invoke block2, unwind block3
block2:
  call @sink(v0)
  return
block3: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  trap 1
block4:
  return
}}

func @f(i64) -> i64 export {{
block0(v0: i64):
  call @glue(v0)
  invoke block1, unwind block3
block1:
  return v0
block3: cold
  v2 = landingpad
  call @sink(v2)
  call @_Unwind_Resume(v2)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[0])), ("f", vals(&[3]))]);
    for name in ["f", "glue"] {
        let t = whole(&m, name);
        assert!(t.contains("invoke") && t.contains("landingpad"), "{name}:\n{t}");
    }
}

/// A three-word local, written once, dropped by a call in the cleanup
/// code of `n` calls that may unwind, read on the normal path.
fn local_dropped_in_pads(n: usize) -> String {
    let mut src = format!(
        "{PRELUDE}decl @drop3(i64) import nounwind\nfunc @f(i64, i64, i64) -> i64 export {{\n  ss0 = slot 24 align 8\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = stack_addr ss0\n  store v0, v3\n  store v1, v3+8\n  store v2, v3+16\n  jump block1\n"
    );
    for k in 1..=n {
        src += &format!("block{k}:\n  v{} = call @opaque(v0)\n  invoke block{}, unwind block{}\n", 10 + k, k + 1, 100 + k);
    }
    src += &format!("block{}:\n  v5 = load.i64 v3+8\n  return v5\n", n + 1);
    for k in 1..=n {
        src += &format!("block{}: cold\n  v{} = landingpad\n  jump block99(v{})\n", 100 + k, 200 + k, 200 + k);
    }
    src += "block99(v6: i64): cold\n  call @drop3(v3)\n  call @_Unwind_Resume(v6)\n  trap 1\n}\n";
    src
}

#[test]
fn a_local_dropped_past_many_unwinding_calls_stays_in_memory() {
    let run = |n: usize| {
        let src = local_dropped_in_pads(n);
        let orig = parse(&src);
        let mut m = orig.clone();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        run_pass("sroa", m.bodies[id.index()].as_mut().unwrap(), &cx);
        check(&orig, &m, &[("f", vals(&[1, 2, 3]))]);
        let _ = opt_all(&src, &[("f", vals(&[1, 2, 3]))]);
        text(&m, "f")
    };
    // Eight calls (four accesses: 32): a store per field on each unwind
    // edge, and the normal path reads no memory.
    let t = run(8);
    assert_eq!(t.matches("store ").count(), 24, "{t}");
    assert!(!t.contains("load"), "{t}");
    // Nine: the three stores it had, and its load.
    let t = run(9);
    assert_eq!(t.matches("store ").count(), 3, "{t}");
    assert_eq!(t.matches("load.i64").count(), 1, "{t}");
}

#[test]
fn an_import_keeps_its_invoke() {
    // Nothing is known about `@opaque`: it may unwind.
    let src = format!(
        r#"{PRELUDE}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, unwind block2
block1:
  return v1
block2: cold
  v2 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v2)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[1]))]);
    let t = text(&m, "f");
    assert!(t.contains("invoke") && t.contains("landingpad"), "{t}");
}

#[test]
fn stores_before_a_call_that_unwinds_stay() {
    // The first store to the caller's memory is overwritten after the call,
    // but the call may unwind: the caller's pad then reads it. Same for the
    // stack slot the function's own pad reads.
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @writer(i64, i64) -> i64 local noinline {{
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = iconst.i64 11
  store v2, v0
  v3 = stack_addr ss0
  v4 = iconst.i64 21
  store v4, v3
  v5 = call @thrower(v1)
  invoke block1, unwind block2
block1:
  v6 = iconst.i64 12
  store v6, v0
  v7 = iconst.i64 22
  store v7, v3
  v8 = load.i64 v3
  v9 = iadd v8, v5
  return v9
block2: cold
  v10 = landingpad
  v11 = load.i64 v3
  call @sink(v11)
  call @_Unwind_Resume(v10)
  trap 1
}}

func @plain(i64, i64) -> i64 local noinline {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 31
  store v2, v0
  v3 = call @thrower(v1)
  v4 = iconst.i64 32
  store v4, v0
  return v3
}}

func @f(i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 1
  store v2, v1
  v3 = call @writer(v1, v0)
  invoke block1, unwind block3
block1:
  v4 = call @plain(v1, v0)
  invoke block2, unwind block3
block2:
  v5 = load.i64 v1
  v6 = iadd v5, v3
  v7 = iadd v6, v4
  return v7
block3: cold
  v8 = landingpad
  v9 = load.i64 v1
  call @sink(v9)
  v10 = iconst.i64 -1
  return v10
}}
"#
    );
    let runs: Vec<(&str, Vec<Val>)> = (0..4).map(|x| ("f", vals(&[x]))).collect();
    let m = opt_all(&src, &runs);
    // `plain`: both stores survive (the call between them may unwind).
    let t = text(&m, "plain");
    assert_eq!(t.matches("store").count(), 2, "{t}");
}

#[test]
fn loops_with_unwind_edges() {
    // An invoke in a loop, values live across it and into the pad; the
    // loop passes (licm, unroll, rotate, peel) see the unwind edge as an
    // exit.
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block4
block2:
  v6 = imul v1, v1
  v7 = iadd v3, v3
  v8 = iadd v7, v1
  v9 = call @thrower(v8)
  invoke block3, unwind block5
block3:
  v10 = iadd v4, v9
  v11 = iadd v10, v6
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v11)
block4:
  return v4
block5: cold
  v14 = landingpad
  call @sink(v3)
  call @sink(v4)
  call @sink(v6)
  v15 = iadd v14, v4
  return v15
}}
"#
    );
    let mut runs: Vec<(&str, Vec<Val>)> = Vec::new();
    for n in [0, 1, 3, 9] {
        for k in [0, 1, 2] {
            runs.push(("f", vals(&[n, k])));
        }
    }
    opt_all(&src, &runs);
}

#[test]
fn split_unwind_edges_gives_each_invoke_its_pad() {
    // Two invokes share a pad that takes a block argument: after the
    // split each has a pad of its own, without arguments, and the shared
    // block gets the exception pointer as a parameter.
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @thrower(v0)
  invoke block1, unwind block3(v0)
block1:
  v2 = iconst.i64 1
  v3 = iadd v0, v2
  v4 = call @thrower(v3)
  v5 = iadd v4, v1
  invoke block2, unwind block3(v1)
block2:
  return v5
block3(v6: i64): cold
  v7 = landingpad
  call @sink(v6)
  v8 = iadd v7, v6
  return v8
}}
"#
    );
    // (The second invoke has an instruction after its call: only the
    // normal edge runs it. The strict verifier form is restored by the
    // split, so parse without verifying.)
    let orig = parse_module(&src).unwrap();
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let f = m.bodies[id.index()].as_mut().unwrap();
    assert!(forge_ir::unwind::needs_unwind_split(f));
    assert!(forge_ir::unwind::split_unwind_edges(f));
    assert!(!forge_ir::unwind::needs_unwind_split(f));
    let runs: Vec<(&str, Vec<Val>)> = (0..4).map(|x| ("f", vals(&[x]))).collect();
    check(&orig, &m, &runs);
    let t = text(&m, "f");
    assert_eq!(t.matches("landingpad").count(), 2, "{t}");
    assert!(!t.contains("unwind block3"), "{t}");
    // And the optimizer keeps it right.
    let mut o = m.clone();
    optimize_module(&mut o, OptLevel::O3);
    check(&orig, &o, &runs);
}

#[test]
fn text_round_trip() {
    let src = format!(
        r#"{PRELUDE}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  return v2
}}
"#
    );
    let m = parse(&src);
    let printed = format!("{m}");
    let again = parse(&printed);
    assert_eq!(printed, format!("{again}"));
    assert!(printed.contains("invoke block1, catch block2") && printed.contains("landingpad") && printed.starts_with("unwind"), "{printed}");
    assert!(printed.contains("decl @sink(i64) import nounwind"), "{printed}");
}

const ALLOC: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
decl @memcmp(i64, i64, i64) -> i32 import nounwind
"#;

#[test]
fn drop_glue_in_a_pad_is_inlined_and_the_allocation_goes() {
    // `peek_keyword`: a heap copy is compared and freed; on a side path a
    // call may unwind, and the pad frees the copy through drop glue. The
    // glue is inlined into the pad (it is small), so the copy does not
    // escape and `heapfwd` removes it, on the unwinding path as well; the
    // pad then only resumes, and goes too.
    let src = format!(
        r#"{PRELUDE}{ALLOC}
func @drop_buf(i64) local {{
block0(v0: i64):
  v1 = load.i64 v0
  v2 = load.i64 v0+8
  v3 = iconst.i64 1
  brif v2, block1, block2
block1:
  call @__rust_dealloc(v1, v2, v3)
  return
block2:
  return
}}

func @f(i64, i64, i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  v4 = iconst.i64 1
  v5 = stack_addr ss0
  v6 = call @__rust_alloc(v1, v4)
  brif v6, block1, block5
block1:
  memcpy v6, v0, v1
  store v6, v5
  store v1, v5+8
  brif v3, block3, block2
block2:
  v8 = load.i64 v5
  v9 = call @memcmp(v8, v2, v1)
  v10 = uext.i64 v9
  call @drop_buf(v5)
  return v10
block3: cold
  v7 = call @opaque(v3)
  invoke block6, unwind block4
block6: cold
  trap 1
block4: cold
  v12 = landingpad
  call @drop_buf(v5)
  call @_Unwind_Resume(v12)
  trap 1
block5: cold
  trap 1
}}
"#
    );
    let orig = parse(&src);
    let mut m = orig.clone();
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let t = text(&m, "f");
    assert!(!t.contains("__rust_alloc") && !t.contains("__rust_dealloc") && !t.contains("drop_buf"), "{t}");
    // The pad has nothing left to do: the call unwinds out of the function.
    assert!(!t.contains("invoke") && !t.contains("_Unwind_Resume"), "{t}");
}

#[test]
fn big_callees_stay_out_of_cleanup_code() {
    // The same shape with a destructor too large for a pad: the call stays
    // there (cold code is not worth the growth).
    let mut body = String::new();
    for k in 0..60 {
        body.push_str(&format!("  v{} = iconst.i64 {}\n  call @sink(v{})\n", k + 2, k, k + 2));
    }
    let src = format!(
        r#"{PRELUDE}
func @drop_big(i64) local {{
block0(v0: i64):
  v1 = load.i64 v0
{body}  return
}}

func @f(i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i64, v1: i64):
  v5 = stack_addr ss0
  store v0, v5
  v7 = call @opaque(v1)
  invoke block2, unwind block4
block2:
  call @drop_big(v5)
  return v7
block4: cold
  v12 = landingpad
  call @drop_big(v5)
  call @_Unwind_Resume(v12)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[1, 2]))]);
    let t = text(&m, "f");
    assert!(t.contains("call @drop_big"), "{t}");
}

#[test]
fn an_allocation_passed_on_by_an_invoke_is_removed() {
    // The pointer reaches its deallocation as an argument of the normal
    // edge of an `invoke` (and the pad frees it too): never read, so
    // `heap2stack` removes the allocation, its write and both frees.
    let src = format!(
        r#"{PRELUDE}{ALLOC}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = iconst.i64 16
  v4 = call @__rust_alloc(v3, v2)
  brif v4, block1, block6
block1:
  store v0, v4
  brif v1, block2, block3(v4)
block2:
  v5 = call @opaque(v1)
  invoke block3(v4), unwind block5
block3(v6: i64):
  call @__rust_dealloc(v6, v3, v2)
  return v0
block5: cold
  v7 = landingpad
  call @__rust_dealloc(v4, v3, v2)
  call @_Unwind_Resume(v7)
  trap 1
block6: cold
  trap 1
}}
"#
    );
    let orig = parse(&src);
    let mut m = orig.clone();
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let t = whole(&m, "f");
    assert!(!t.contains("__rust_alloc") && !t.contains("__rust_dealloc"), "{t}");
    assert!(t.contains("call @opaque"), "{t}");
}

#[test]
fn tests_in_cleanup_code_do_not_split_paths() {
    // The tag is tested once on the path that runs and once more in the
    // pad: `tagsplit` does not clone the region for the constant edge (as
    // without unwinding, where the second test does not exist).
    let src = format!(
        r#"{PRELUDE}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  brif v0, block1, block2(v2)
block1:
  v3 = call @opaque(v0)
  invoke block2(v3), unwind block6
block6: cold
  v20 = landingpad
  call @_Unwind_Resume(v20)
  trap 1
block2(v4: i64):
  v5 = call @opaque(v1)
  invoke block3, unwind block4
block3:
  brif v4, block7, block8
block7:
  call @sink(v4)
  return v5
block8:
  return v5
block4: cold
  v6 = landingpad
  brif v4, block5, block9
block5: cold
  call @sink(v4)
  call @_Unwind_Resume(v6)
  trap 1
block9: cold
  call @_Unwind_Resume(v6)
  trap 1
}}
"#
    );
    let orig = parse(&src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies[id.index()].as_mut().unwrap();
    assert!(!run_pass("tagsplit", f, &cx), "{}", function_to_string(f, Some(&m.decls)));
    // With a second test on the normal path the region is split.
    let src2 = src.replace("block7:\n  call @sink(v4)\n  return v5", "block7:\n  call @sink(v4)\n  brif v4, block8, block8");
    let mut m = parse(&src2);
    let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
    let f = m.bodies[id.index()].as_mut().unwrap();
    assert!(run_pass("tagsplit", f, &cx), "{}", function_to_string(f, Some(&m.decls)));
    check(&parse(&src2), &m, &[("f", vals(&[0, 1])), ("f", vals(&[3, 1]))]);
}

#[test]
fn a_pointer_passed_on_by_an_invoke_is_still_captured() {
    // `keep` stores its parameter after it went through the normal edge of
    // an `invoke` (into a block parameter): the parameter is captured, so
    // the allocation its caller hands over stays on the heap.
    let src = format!(
        r#"{PRELUDE}{ALLOC}
data @cell local data align 8 zero 8

func @keep(i64, i64, i64) local noinline {{
block0(v0: i64, v1: i64, v6: i64):
  brif v1, block3, block1(v6)
block3:
  v2 = call @opaque(v1)
  invoke block1(v0), unwind block2
block1(v3: i64):
  v4 = symbol_addr @cell
  store v3, v4
  return
block2: cold
  v5 = landingpad
  call @_Unwind_Resume(v5)
  trap 1
}}

func @f(i64) -> i64 export {{
block0(v0: i64):
  v2 = iconst.i64 8
  v4 = call @__rust_alloc(v2, v2)
  brif v4, block1, block6
block1:
  store v0, v4
  v3 = symbol_addr @cell
  call @keep(v4, v0, v3)
  v5 = load.i64 v4
  call @__rust_dealloc(v4, v2, v2)
  return v5
block6: cold
  trap 1
}}
"#
    );
    let orig = parse(&src);
    let mut m = orig.clone();
    optimize_module(&mut m, OptLevel::O2);
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let t = text(&m, "f");
    assert!(t.contains("__rust_alloc"), "{t}");
}

/// `FORGE_UNWIND_CALL_COST`: what it counts in a callee. The calls that may
/// unwind, in the blocks that are not cold; nothing without unwinding.
#[test]
fn unwind_call_cost_counts_the_warm_calls_that_may_unwind() {
    let src = format!(
        r#"{PRELUDE}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  call @sink(v1)
  v2 = call @opaque(v1)
  brif v2, block1, block2
block1: cold
  v3 = call @opaque(v2)
  call @__forge_test_throw(v3)
  trap 1
block2:
  return v2
}}
"#
    );
    let m = parse(&src);
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    let base = crate::inline::inline_cost(f);
    assert_eq!(crate::inline::callee_cost(f, &m.decls, 0, &[]), base);
    assert_eq!(crate::inline::callee_cost(f, &m.decls, 10, &[]), base + 20, "the two @opaque calls of block0: not @sink, not the cold block");
    let mut abort = m.decls.clone();
    abort.unwind = false;
    assert_eq!(crate::inline::callee_cost(f, &abort, 10, &[]), base);
}

#[test]
fn a_pad_that_only_resumes_is_no_pad() {
    // `f`: the pad resumes at once, `g`: through a shared block that takes
    // the exception as a parameter. Both calls become plain calls (the
    // unwinder goes through the frame); `h` catches, and keeps its pad.
    let src = format!(
        r#"{PRELUDE}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, unwind block2
block1:
  return v1
block2: cold
  v2 = landingpad
  call @_Unwind_Resume(v2)
  trap 1
}}

func @g(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, unwind block2
block1:
  v3 = call @opaque(v1)
  invoke block4, unwind block5
block4:
  return v3
block2: cold
  v2 = landingpad
  jump block3(v2)
block5: cold
  v5 = landingpad
  jump block3(v5)
block3(v4: i64): cold
  call @_Unwind_Resume(v4)
  trap 1
}}

func @h(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v2 = landingpad
  call @_Unwind_Resume(v2)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[1])), ("g", vals(&[2])), ("h", vals(&[3]))]);
    for name in ["f", "g"] {
        let t = text(&m, name);
        assert!(!t.contains("invoke") && !t.contains("landingpad") && !t.contains("_Unwind_Resume"), "{t}");
    }
    let t = text(&m, "h");
    assert!(t.contains("invoke") && t.contains("landingpad"), "{t}");
}

#[test]
fn a_cleanup_that_resumes_into_a_pad_of_its_function_jumps_there() {
    // What inlining leaves of nested cleanups: block2 resumes into the pad
    // block4, which resumes into the pad block6 (and is a pad that is
    // split while it is itself rewritten). The cleanups run in the same
    // order with the same exception, and one `_Unwind_Resume` is left.
    let src = format!(
        r#"{PRELUDE}
func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = call @opaque(v0)
  invoke block1, unwind block2
block1:
  v9 = call @opaque(v1)
  invoke block8, unwind block4
block8:
  return v9
block2: cold
  v2 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v2)
  invoke block3, unwind block4
block3: cold
  trap 1
block4: cold
  v4 = landingpad
  call @_Unwind_Resume(v4)
  invoke block5, unwind block6
block5: cold
  trap 1
block6: cold
  v6 = landingpad
  call @sink(v6)
  call @_Unwind_Resume(v6)
  trap 1
}}

func @thrower(i64) -> i64 local noinline {{
block0(v0: i64):
  brif v0, block1, block2
block1:
  call @__forge_test_throw(v0)
  trap 1
block2:
  return v0
}}

func @g(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v9 = call @thrower(v1)
  invoke block8, unwind block4
block8:
  return v9
block2: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  invoke block3, unwind block4
block3: cold
  trap 1
block4: cold
  v4 = landingpad
  call @_Unwind_Resume(v4)
  invoke block5, unwind block6
block5: cold
  trap 1
block6: cold
  v6 = landingpad
  call @sink(v6)
  call @_Unwind_Resume(v6)
  trap 1
}}
"#
    );
    // `h`: the outer pad is `landingpad`, `jump`, and its exception is
    // used further down, not passed along.
    let src = format!(
        r#"{src}
func @h(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, unwind block2
block1:
  v9 = call @thrower(v1)
  invoke block8, unwind block6
block8:
  return v9
block2: cold
  v3 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v3)
  invoke block3, unwind block6
block3: cold
  trap 1
block6: cold
  v6 = landingpad
  jump block7
block7: cold
  call @sink(v1)
  brif v1, block9, block10
block9: cold
  call @sink(v6)
  jump block10
block10: cold
  call @_Unwind_Resume(v6)
  trap 1
}}
"#
    );
    let m = opt_all(&src, &[("f", vals(&[1])), ("g", vals(&[0, 0])), ("g", vals(&[7, 0])), ("g", vals(&[0, 9])), ("h", vals(&[7, 0])), ("h", vals(&[0, 9])), ("h", vals(&[7, 9]))]);
    for name in ["f", "g", "h"] {
        let t = text(&m, name);
        assert_eq!(t.matches("_Unwind_Resume").count(), 1, "{t}");
    }
}

#[test]
fn a_constant_lifted_to_an_invoking_entry_is_there_on_the_unwind_path() {
    // block5 (cleanup code) switches on a param that is a constant on both
    // edges; its `1` is used past the join, so threading lifts it to the
    // entry block. The entry ends in an invoking call whose pad leads to
    // block5: the constant has to be placed before that call, not between
    // the call and its `invoke` (where it would only exist on the normal
    // edge; rustls' `ServerNamePayload::read`).
    let src = format!(
        r#"{PRELUDE}{THROWER}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = call @thrower(v0)
  invoke block1, catch block2
block1:
  v3 = call @thrower(v1)
  invoke block3, catch block4
block3:
  v20 = iadd v2, v3
  return v20
block2: cold
  v4 = landingpad
  v5 = iconst.i8 0
  jump block5(v5)
block4: cold
  v6 = landingpad
  v7 = iconst.i8 1
  jump block5(v7)
block5(v9: i8): cold
  v10 = iconst.i64 1
  switch v9, block8 [0: block6, 1: block7]
block6: cold
  v11 = iadd v1, v10
  call @sink(v11)
  jump block8
block7: cold
  v12 = isub v1, v10
  call @sink(v12)
  jump block8
block8: cold
  call @sink(v10)
  return v10
}}
"#
    );
    let orig = parse(&src);
    let mut m = orig.clone();
    let id = m.decls.func_by_name("f").unwrap();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    assert!(run_pass("jump_thread", m.bodies[id.index()].as_mut().unwrap(), &cx));
    check(&orig, &m, &[("f", vals(&[1, 40])), ("f", vals(&[0, 41])), ("f", vals(&[0, 40]))]);
    assert!(!text(&m, "f").contains("switch"), "{}", text(&m, "f"));
}

#[test]
fn sroa_storebacks_preserve_shared_landingpad_exception() {
    // The slot escapes only in cleanup. SROA stores its promoted field
    // back on the two unwind edges. Splitting the shared pad afterwards
    // must retain the exception from either call, not pass null to resume.
    let src = format!(r#"{PRELUDE}{THROWER}
decl @sink_mem(i64, i64) import nounwind
func @f(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  v2 = stack_addr ss0
  v3 = iconst.i64 8
  store v0, v2
  v4 = call @thrower(v0)
  invoke block1, unwind block3
block1:
  store v1, v2
  v5 = call @thrower(v1)
  invoke block2, unwind block3
block2:
  call @sink_mem(v2, v3)
  v6 = call @thrower(v1)
  invoke block4, unwind block3
block4:
  v8 = load.i64 v2
  return v8
block3: cold
  v7 = landingpad
  call @sink_mem(v2, v3)
  call @_Unwind_Resume(v7)
  trap 1
}}
"#);
    let private = src.replace("invoke block1, unwind block3", "invoke block1, unwind block5");
    let end = private.rfind('}').unwrap();
    let private = format!("{}block5: cold\n  v9 = landingpad\n  call @sink_mem(v2, v3)\n  call @_Unwind_Resume(v9)\n  trap 1\n}}\n", &private[..end]);
    for src in [&src, &private] {
        let orig = parse(src);
        let mut m = orig.clone();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run_pass("sroa", f, &cx));
        // Capture the incoming exception at the actual landing pad,
        // before any store-back code can overwrite its ABI register.
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if matches!(f.inst(i), InstData::LandingPad) {
                    assert_eq!(f.block_insts(b)[0], i);
                    assert!(f.layout.iter().any(|&p| matches!(f.terminator(p).map(|t| f.inst(t)),
                        Some(InstData::Invoke { unwind, .. }) if unwind.block == b)));
                }
            }
        }
        forge_ir::unwind::split_unwind_edges(f);
        let runs = [("f", vals(&[13, 2])), ("f", vals(&[2, 17])), ("f", vals(&[2, 4]))];
        check(&orig, &m, &runs);
        opt_all(src, &runs);
    }
}

#[test]
fn write_once_initializer_stays_in_memory_across_an_invoke() {
    let src = r#"
unwind
decl @work() import
decl @consume(ptr) import nounwind
decl @_Unwind_Resume(ptr) import cold
func @f(i64, i64) export {
  ss0 = slot 16 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0
  store x, p
  store y, p+8
  call @work()
  invoke block1, unwind block2
block1:
  call @consume(p)
  return
block2: cold
  e = landingpad
  call @consume(p)
  call @_Unwind_Resume(e)
  trap 1
}
"#;
    let mut m = forge_ir::parse::parse_module(src).unwrap();
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    crate::sroa::sroa(f);
    let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), forge_ir::InstData::Store { .. })).count();
    assert_eq!(stores, 2);
    forge_ir::verify::verify_module(&m).unwrap();

    // One static store inside a loop can execute repeatedly. Keep the
    // fields promoted there and write them on the exit edges instead.
    let looping = src.replace("  store x, p", "  jump block3(x)\nblock3(n: i64):\n  store n, p")
        .replace("  call @work()", "  one = iconst.i64 1\n  more = isub n, one\n  brif more, block3(more), block4\nblock4:\n  call @work()");
    let mut m = forge_ir::parse::parse_module(&looping).unwrap();
    let f = m.bodies.iter_mut().flatten().next().unwrap();
    let header = f.layout[1];
    crate::sroa::sroa(f);
    assert!(!f.block_insts(header).iter().any(|&i| matches!(f.inst(i), forge_ir::InstData::Store { .. })));
    forge_ir::verify::verify_module(&m).unwrap();
}

/// Two arms of `f` that end with the same invoking call to the same normal
/// destination, one constant apart. The second arm unwinds to `second_pad`
/// (`extra_pad` defines it when it is not `block4`).
fn invoke_arms(second_pad: &str, extra_pad: &str) -> String {
    format!(
        r#"{PRELUDE}
func @step(i64, i64) -> i64 local {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = band v0, v2
  brif v3, block1, block2
block1: cold
  call @__forge_test_throw(v0)
  trap 1
block2:
  v4 = iadd v0, v1
  return v4
}}

func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 3
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i64 5
  v5 = imul v0, v4
  call @sink(v5)
  v6 = call @step(v0, v5)
  invoke block3(v6), unwind block4
block2:
  v7 = iconst.i64 9
  v8 = imul v0, v7
  call @sink(v8)
  v9 = call @step(v0, v8)
  invoke block3(v9), unwind {second_pad}
block3(v10: i64):
  v11 = iadd v10, v1
  return v11
block4: cold
  v12 = landingpad
  call @sink(v1)
  call @_Unwind_Resume(v12)
  trap 1
{extra_pad}}}
"#
    )
}

fn invoke_arm_runs() -> Vec<(&'static str, Vec<Val>)> {
    // Both arms, returning and unwinding (`step` throws on an odd `v0`).
    [(0, 1), (2, 7), (1, 1), (3, 7), (4, 2), (5, 3)].iter().map(|&(a, b)| ("f", vals(&[a, b]))).collect()
}

#[test]
fn arms_that_end_in_the_same_invoke_share_their_tail() {
    let src = invoke_arms("block4", "");
    let orig = parse(&src);
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    let id = m.decls.func_by_name("f").unwrap();
    assert!(run_pass("merge_tails", m.bodies[id.index()].as_mut().unwrap(), &cx));
    let runs = invoke_arm_runs();
    check(&orig, &m, &runs);
    let t = text(&m, "f");
    // One copy of the call, its invoke and what leads to them; the
    // constant that differs is passed to it.
    assert_eq!(t.matches("call @step").count(), 1, "{t}");
    assert_eq!(t.matches("invoke ").count(), 1, "{t}");
    assert_eq!(t.matches("imul").count(), 1, "{t}");
    assert!(t.contains("iconst.i64 5") && t.contains("iconst.i64 9"), "{t}");
    // The invoking call is still right before its invoke.
    let f = m.body(id).unwrap();
    for &b in &f.layout {
        if f.terminator(b).is_some_and(|i| matches!(f.inst(i), InstData::Invoke { .. })) {
            let insts = f.block_insts(b);
            assert!(f.inst(insts[insts.len() - 2]).is_call(), "{t}");
        }
    }
    opt_all(&src, &runs);
}

#[test]
fn arms_that_unwind_to_different_pads_keep_their_invokes() {
    let pad = "block5: cold\n  v13 = landingpad\n  v14 = iconst.i64 77\n  call @sink(v14)\n  call @_Unwind_Resume(v13)\n  trap 1\n";
    let src = invoke_arms("block5", pad);
    let orig = parse(&src);
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    let id = m.decls.func_by_name("f").unwrap();
    run_pass("merge_tails", m.bodies[id.index()].as_mut().unwrap(), &cx);
    check(&orig, &m, &invoke_arm_runs());
    let t = text(&m, "f");
    assert_eq!(t.matches("call @step").count(), 2, "{t}");
    assert_eq!(t.matches("invoke ").count(), 2, "{t}");
    assert!(t.contains("unwind block4") && t.contains("unwind block5"), "{t}");
}

/// Three arms of `f` that throw, in split form as `handle_alloc_error`
/// calls are in serde's `deserialize`: each with a `trap` of its own on its
/// normal edge and a landing pad of its own that only jumps to the one
/// cleanup, with its exception, a value that differs between the arms and
/// one that does not. `third_pad` is the third arm's pad (`block10`).
fn trampoline_arms(third_pad: &str) -> String {
    format!(
        r#"{PRELUDE}
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 5
  v3 = imul v0, v2
  v4 = iconst.i64 7
  v5 = iadd v0, v4
  v6 = iconst.i64 11
  v7 = isub v0, v6
  switch v1, block1 [0: block2, 1: block3, 2: block4]
block1:
  return v3
block2: cold
  call @__forge_test_throw(v0)
  invoke block5, unwind block6
block3: cold
  call @__forge_test_throw(v0)
  invoke block7, unwind block8
block4: cold
  call @__forge_test_throw(v0)
  invoke block9, unwind block10
block5: cold
  trap 1
block6: cold
  v8 = landingpad
  jump block11(v8, v3, v4)
block7: cold
  trap 1
block8: cold
  v9 = landingpad
  jump block11(v9, v5, v4)
block9: cold
  trap 1
{third_pad}block11(v11: i64, v12: i64, v13: i64): cold
  call @sink(v12)
  call @sink(v13)
  call @_Unwind_Resume(v11)
  trap 1
}}
"#
    )
}

fn trampoline_arm_runs() -> Vec<(&'static str, Vec<Val>)> {
    // Every arm (they throw), and the return.
    [(4, 0), (4, 1), (4, 2), (4, 3), (20, 0), (20, 1), (20, 2), (20, 9)].iter().map(|&(a, b)| ("f", vals(&[a, b]))).collect()
}

/// `merge_tails` on `f` alone: the module before and after.
fn merge_tails_of_f(src: &str) -> (Module, Module) {
    let orig = parse(src);
    let mut m = orig.clone();
    let decls = m.decls.clone();
    let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
    let id = m.decls.func_by_name("f").unwrap();
    assert!(run_pass("merge_tails", m.bodies[id.index()].as_mut().unwrap(), &cx));
    (orig, m)
}

#[test]
fn arms_whose_pads_only_jump_to_one_cleanup_share_their_invoke() {
    let src = trampoline_arms("block10: cold\n  v10 = landingpad\n  jump block11(v10, v7, v4)\n");
    let (orig, m) = merge_tails_of_f(&src);
    let runs = trampoline_arm_runs();
    check(&orig, &m, &runs);
    let t = text(&m, "f");
    // One call, its invoke and a landing pad of its own, which passes the
    // value that differs from the tail's parameter.
    assert_eq!(t.matches("call @__forge_test_throw").count(), 1, "{t}");
    assert_eq!(t.matches("invoke ").count(), 1, "{t}");
    assert_eq!(t.matches("landingpad").count(), 1, "{t}");
    // The arms' traps went with their invokes (the cleanup keeps its own).
    assert_eq!(t.matches("trap 1").count(), 2, "{t}");
    // Still split: the pad has the invoke as its only predecessor, and
    // takes no arguments.
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(!forge_ir::unwind::needs_unwind_split(f), "{t}");
    opt_all(&src, &runs);
}

#[test]
fn pads_that_pass_the_exception_elsewhere_keep_their_invokes() {
    // The third pad passes its exception as the cleanup's second argument:
    // the first two arms share their tail, the third keeps its own.
    let src = trampoline_arms("block10: cold\n  v10 = landingpad\n  jump block11(v7, v10, v4)\n");
    let (orig, m) = merge_tails_of_f(&src);
    let runs = trampoline_arm_runs();
    check(&orig, &m, &runs);
    let t = text(&m, "f");
    assert_eq!(t.matches("call @__forge_test_throw").count(), 2, "{t}");
    assert_eq!(t.matches("invoke ").count(), 2, "{t}");
    assert_eq!(t.matches("landingpad").count(), 2, "{t}");
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert!(!forge_ir::unwind::needs_unwind_split(f), "{t}");
    opt_all(&src, &runs);
}

#[test]
fn tail_recursion_keeps_a_cleanup_per_level() {
    // `down(n)` logs `n` in its cleanup when the recursion below it throws:
    // the self-call is the invoking call, and looping would run one cleanup
    // instead of one per level. A plain self-call next to it still loops.
    let src = format!(
        r#"{PRELUDE}
func @down(i64) -> i64 export {{
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp eq v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i64 9
  call @__forge_test_throw(v3)
  trap 1
block2:
  v4 = iconst.i64 1
  v5 = isub v0, v4
  v6 = call @down(v5)
  invoke block3, unwind block4
block3:
  v7 = iadd v6, v0
  return v7
block4: cold
  v8 = landingpad
  call @sink(v0)
  call @_Unwind_Resume(v8)
  trap 1
}}
func @count(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = icmp eq v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  v4 = iconst.i64 1
  v5 = isub v0, v4
  v6 = iadd v1, v4
  v7 = call @count(v5, v6)
  return v7
}}
"#
    );
    let runs: Vec<(&str, Vec<Val>)> = (0..5).flat_map(|x| [("down", vals(&[x])), ("count", vals(&[x, 3]))]).collect();
    let m = opt_all(&src, &runs);
    assert!(text(&m, "down").contains("call @down"), "{}", text(&m, "down"));
    assert!(!text(&m, "count").contains("call @count"), "{}", text(&m, "count"));
}
