//! Differential tests: run generated programs through the interpreter before
//! and after optimization and compare everything observable.

use forge_interp::progen::{self, GenConfig};
use forge_interp::{Outcome, check_refines, run_outcome};
use forge_ir::verify::{verify_function, verify_module};
use forge_ir::*;

use crate::*;

const STEPS: u64 = 2_000_000;

pub(crate) fn outcomes(m: &Module, cases: &[(FuncId, Vec<forge_interp::Val>)]) -> Vec<Outcome> {
    cases.iter().map(|(f, a)| run_outcome(m, *f, a, STEPS)).collect()
}

pub(crate) fn compare(
    what: &str,
    seed: u64,
    orig: &Module,
    new: &Module,
    cases: &[(FuncId, Vec<forge_interp::Val>)],
    base: &[Outcome],
) {
    if let Err(e) = verify_module(new) {
        panic!("seed {seed} {what}: verifier: {e}\n--- before:\n{orig}\n--- after:\n{new}");
    }
    for ((f, args), o) in cases.iter().zip(base) {
        if new.body(*f).is_none() {
            continue;
        }
        let n = run_outcome(new, *f, args, STEPS * 4);
        if let Err(e) = check_refines(o, &n) {
            panic!(
                "seed {seed} {what}: miscompile calling {} with {args:?}: {e}\n--- before:\n{orig}\n--- after:\n{new}",
                orig.decls.func(*f).name
            );
        }
    }
}

/// Applies `passes` to every function of a clone of `m`, verifying after each.
pub(crate) fn apply_passes(seed: u64, m: &Module, passes: &[&str], level: OptLevel) -> Module {
    let mut out = m.clone();
    let decls = out.decls.clone();
    let cx = PassCtx { decls: &decls, level, attrs: None };
    for body in out.bodies.iter_mut().flatten() {
        for p in passes {
            run_pass(p, body, &cx);
            if let Some((b, i, v)) = crate::util::find_aliased_operand(body) {
                let (data, to) = (body.inst(i), body.resolve(v));
                panic!("seed {seed}: pass {p} (in {passes:?}) left aliased operand {v} (now {to}) in {i} ({b}): {data:?}\n{body}");
            }
            if let Err(e) = verify_function(body, Some(&decls)) {
                panic!("seed {seed}: pass {p} (in {passes:?}) produced invalid IR: {e}\n{}", print::function_to_string(body, Some(&decls)));
            }
        }
    }
    out
}

fn gen_cfg(seed: u64) -> GenConfig {
    let mut c = GenConfig::default();
    match seed % 4 {
        0 => {}
        1 => {
            c.funcs = 5;
            c.stmts = 16;
        }
        2 => {
            c.floats = false;
            c.wide = false;
            c.stmts = 40;
        }
        _ => {
            c.funcs = 2;
            c.max_nest = 4;
            c.stmts = 30;
        }
    }
    c
}

fn fuzz_passes(seeds: std::ops::Range<u64>, sequences: &[&[&str]]) {
    for seed in seeds {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        for seq in sequences {
            let new = apply_passes(seed, &p.module, seq, OptLevel::O2);
            compare(&format!("{seq:?}"), seed, &p.module, &new, &p.cases, &base);
        }
    }
}

fn fuzz_levels(seeds: std::ops::Range<u64>) {
    for seed in seeds {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = p.module.clone();
            optimize_module(&mut m, level);
            compare(&format!("{level:?}"), seed, &p.module, &m, &p.cases, &base);
        }
    }
}

#[test]
fn fuzz_each_pass() {
    let seqs: Vec<Vec<&str>> = PASSES.iter().map(|p| vec![p.name]).collect();
    let seqs: Vec<&[&str]> = seqs.iter().map(|v| v.as_slice()).collect();
    fuzz_passes(0..150, &seqs);
}

#[test]
fn fuzz_pass_pairs() {
    let seqs: &[&[&str]] = &[
        &["sroa", "instcombine", "dce"],
        &["sroa", "cse", "dse", "dce"],
        &["instcombine", "cse", "licm", "dce", "cfg_simplify"],
        &["cfg_simplify", "ifconv", "cfg_simplify"],
        &["sroa", "instcombine", "cse", "unroll", "cfg_simplify", "instcombine", "dce"],
    ];
    fuzz_passes(1000..1100, seqs);
}

#[test]
fn fuzz_pipeline_levels() {
    fuzz_levels(2000..2150);
}

/// Programs whose slots live in scopes (lifetime markers): each pass alone
/// and the pipelines.
#[test]
fn fuzz_scoped_slots() {
    let seqs: Vec<Vec<&str>> = PASSES.iter().map(|p| vec![p.name]).collect();
    let seqs: Vec<&[&str]> = seqs.iter().map(|v| v.as_slice()).collect();
    let mut scoped = 0;
    for seed in 3000..3080 {
        let cfg = GenConfig { scopes: true, ..gen_cfg(seed) };
        let p = progen::generate(seed, &cfg);
        scoped += (p.module.bodies.iter().flatten())
            .filter(|f| crate::util::scoped_slots(f).contains(&true))
            .count();
        let base = outcomes(&p.module, &p.cases);
        for seq in &seqs {
            let new = apply_passes(seed, &p.module, seq, OptLevel::O2);
            compare(&format!("{seq:?}"), seed, &p.module, &new, &p.cases, &base);
        }
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut m = p.module.clone();
            optimize_module(&mut m, level);
            compare(&format!("{level:?}"), seed, &p.module, &m, &p.cases, &base);
        }
    }
    assert!(scoped > 40, "only {scoped} functions with scopes");
}

#[test]
#[ignore]
fn fuzz_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let seqs: Vec<Vec<&str>> = PASSES.iter().map(|p| vec![p.name]).collect();
    let seqs: Vec<&[&str]> = seqs.iter().map(|v| v.as_slice()).collect();
    fuzz_passes(start..start + n, &seqs);
    fuzz_levels(start..start + n);
}

/// Random pass sequences: each pass on what other passes leave, in orders
/// the pipelines do not use (`FORGE_FUZZ_SEEDS` programs from
/// `FORGE_FUZZ_START`, four sequences of 3 to 7 passes each; or the one
/// sequence `FORGE_FUZZ_SEQ=cse,licm,cse`, to run a failure again).
#[test]
#[ignore]
fn fuzz_sequences_long() {
    let n: u64 = std::env::var("FORGE_FUZZ_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5000);
    let start: u64 = std::env::var("FORGE_FUZZ_START").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    for seed in start..start + n {
        let p = progen::generate(seed, &gen_cfg(seed));
        let base = outcomes(&p.module, &p.cases);
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let fixed = std::env::var("FORGE_FUZZ_SEQ").ok();
        for _ in 0..if fixed.is_some() { 1 } else { 4 } {
            let len = 3 + next() % 5;
            let seq: Vec<&str> = match &fixed {
                Some(list) => list.split(',').collect(),
                None => (0..len).map(|_| PASSES[(next() % PASSES.len() as u64) as usize].name).collect(),
            };
            let new = apply_passes(seed, &p.module, &seq, OptLevel::O2);
            compare(&format!("{seq:?}"), seed, &p.module, &new, &p.cases, &base);
        }
    }
}

/// The constant folder leaves the NaNs that depend on the target to run
/// time: an invalid operation's (sign clear on AArch64, set on x86) and the
/// choice between two different NaN operands.
#[test]
fn fold_leaves_target_nans() {
    use crate::fold;
    use forge_ir::{BinaryOp, Type, UnaryOp};
    let b64 = |x: f64| x.to_bits() as u128;
    let b32 = |x: f32| x.to_bits() as u128;
    let (inf, nan1, nan2) = (b64(f64::INFINITY), 0x7ff8_0000_0000_0001u128, 0xfff8_0000_0000_0002u128);
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F64, inf, inf), None);
    assert_eq!(fold::binary(BinaryOp::Fsub, Type::F64, inf, inf), None);
    assert_eq!(fold::binary(BinaryOp::Fmul, Type::F32, b32(f32::INFINITY), b32(0.0)), None);
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, inf, b64(f64::NEG_INFINITY)), None);
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F32, b32(0.0), b32(0.0)), None);
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, nan1, nan2), None);
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, b64(-1.0)), None);
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F32, Type::F32, b32(-4.0)), None);
    // Everything else still folds: ordinary results, infinities, and a NaN
    // that an operand brought.
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, b64(1.0), b64(2.0)), Some(b64(3.0)));
    assert_eq!(fold::binary(BinaryOp::Fdiv, Type::F64, b64(1.0), b64(0.0)), Some(inf));
    assert_eq!(fold::binary(BinaryOp::Fmul, Type::F64, nan1, b64(2.0)), Some(nan1));
    assert_eq!(fold::binary(BinaryOp::Fsub, Type::F64, b64(2.0), nan2), Some(nan2));
    assert_eq!(fold::binary(BinaryOp::Fadd, Type::F64, nan1, nan1), Some(nan1));
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, b64(4.0)), Some(b64(2.0)));
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F64, Type::F64, nan2), Some(nan2));
    assert_eq!(fold::binary(BinaryOp::Fcopysign, Type::F64, inf, nan2), Some(b64(f64::NEG_INFINITY)));
}

/// A rounding operation returns a NaN operand quieted, on either target
/// (`roundss`/`roundsd`, `frintm/p/z/n/a`), and the host library may keep
/// the signaling encoding: the folder must not fold a NaN no target makes.
/// The interpreter (after #887) and the folder must agree bit for bit.
#[test]
fn fold_quiets_a_rounding_nan_operand() {
    use crate::fold;
    use forge_ir::{Type, UnaryOp};
    let cases = [
        (Type::F32, 0x7f80_0001u128, 0x7fc0_0001u128), // signaling, positive
        (Type::F32, 0xffa2_800c, 0xffe2_800c),         // signaling, negative
        (Type::F32, 0x7fc0_0003, 0x7fc0_0003),         // quiet: unchanged
        (Type::F64, 0x7ff0_0000_0000_0001, 0x7ff8_0000_0000_0001),
        (Type::F64, 0xfff0_0000_0000_0002, 0xfff8_0000_0000_0002),
        (Type::F64, 0x7ff8_0000_0000_0003, 0x7ff8_0000_0000_0003),
    ];
    for op in [
        UnaryOp::Sqrt,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::FTrunc,
        UnaryOp::Nearest,
        UnaryOp::Round,
    ] {
        for (ty, input, want) in cases {
            let folded = fold::unary(op, ty, ty, input);
            assert_eq!(folded, Some(want), "{op:?} {ty} {input:#x}");
            assert_eq!(folded, Some(forge_interp::eval::unary(op, ty, ty, input)), "interp {op:?} {ty} {input:#x}");
        }
    }
    // An invalid operation still leaves its target-specific default NaN to
    // run time, and the bit operations keep the encoding as it is.
    assert_eq!(fold::unary(UnaryOp::Sqrt, Type::F32, Type::F32, (-4.0f32).to_bits() as u128), None);
    assert_eq!(fold::unary(UnaryOp::Fneg, Type::F32, Type::F32, 0x7f80_0001), Some(0xff80_0001));
    assert_eq!(fold::unary(UnaryOp::Fabs, Type::F32, Type::F32, 0xff80_0001), Some(0x7f80_0001));
}

#[test]
fn size_levels_leave_out_the_code_duplicating_passes() {
    for level in [OptLevel::O2, OptLevel::O3] {
        for names in [crate::pipeline_early(level), crate::pipeline_late(level)] {
            assert_eq!(crate::pipeline_sized(names, 0), names);
            let small = crate::pipeline_sized(names, 2);
            assert!(small.iter().all(|n| !crate::SIZE_SKIPPED.contains(n)), "{small:?}");
            assert_eq!(small.len() + names.iter().filter(|n| crate::SIZE_SKIPPED.contains(n)).count(), names.len());
        }
    }
    // Each one is in a pipeline (a renamed pass would silently stay).
    for skipped in crate::SIZE_SKIPPED {
        assert!(crate::pipeline(OptLevel::O2).contains(skipped), "{skipped}");
    }
}

#[test]
fn o1_pipeline_runs_licm_dse_memcpyopt_and_skips_expensive_passes() {
    use forge_ir::parse::parse_module;

    let o1_all = crate::pipeline(OptLevel::O1);
    for required in ["ro_args", "memcpyopt", "dse", "licm", "ifconv", "loop_idiom", "loop_loads", "rotate", "promote", "slice_cmp", "small_copy", "fsched"] {
        assert!(o1_all.contains(&required), "expected `{required}` in O1 pipeline: {o1_all:?}");
    }
    for excluded in ["unroll", "runroll", "loop_vectorize", "slp", "peel", "tagsplit", "branch_dup", "heap2stack", "heapfwd"] {
        assert!(!o1_all.contains(&excluded), "expensive pass `{excluded}` must stay out of O1: {o1_all:?}");
    }

    // 1. LICM at O1 hoists a loop-invariant multiplication out of the loop body.
    let licm_src = r#"
func @hoist_mul(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(acc: i64, i: i64):
  inv = imul a, b
  acc2 = iadd acc, inv
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}
"#;
    let orig = parse_module(licm_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("hoist_mul").unwrap()).unwrap();
    let entry = f.entry_block().unwrap();
    let mul_in_entry = f.block_insts(entry).iter().any(|&i| {
        matches!(f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. })
    });
    assert!(mul_in_entry, "expected O1 LICM to hoist imul into entry:\n{}", print::function_to_string(f, Some(&opt.decls)));
    let args = [forge_interp::Val::u64(7), forge_interp::Val::u64(9), forge_interp::Val::u64(5)];
    let before = run_outcome(&orig, orig.decls.func_by_name("hoist_mul").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("hoist_mul").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();

    // 2. DSE at O1 eliminates a dead overwritten store to an out pointer.
    let dse_src = r#"
func @dead_store(i64, i64, i64) export {
block0(p: i64, x: i64, y: i64):
  store x, p
  store y, p
  return
}
"#;
    let orig = parse_module(dse_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("dead_store").unwrap()).unwrap();
    let stores = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Store { .. })).count();
    assert_eq!(stores, 1, "expected O1 DSE to remove overwritten store:\n{}", print::function_to_string(f, Some(&opt.decls)));

    // 3. Memcpyopt at O1 eliminates a redundant intermediate stack-slot copy.
    let memcpy_src = r#"
func @redundant_copy(i64, i64) export {
  ss0 = slot 32 align 8
block0(src: i64, dst: i64):
  p = stack_addr ss0
  len = iconst.i64 32
  memcpy p, src, len
  memcpy dst, p, len
  return
}
"#;
    let orig = parse_module(memcpy_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("redundant_copy").unwrap()).unwrap();
    let memops = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::MemOp { .. })).count();
    let uses_slot = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. }));
    assert!(!uses_slot && memops <= 1, "expected O1 memcpyopt to forward copy past stack slot:\n{}", print::function_to_string(f, Some(&opt.decls)));
}

/// A `while` loop whose body starts by loading a location it stores last
/// (`*b += i & 7; acc += *b * *b` through a `Box`) is rotated at O1 too
/// (`loop_loads`), and `promote` then keeps the location in a register for
/// the whole loop: no turn waits on the store of the turn before.
#[test]
fn o1_keeps_a_location_a_while_loop_carries_in_a_register() {
    use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
    use forge_ir::parse::parse_module;

    let src = r#"
func @bump(i64, i64) -> i64 local noinline {
block0(p: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  seven = iconst.i64 7
  k = band i, seven
  x = load.i64 notrap p
  y = iadd x, k
  store notrap y, p
  sq = imul y, y
  acc2 = iadd acc, sq
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64, n: i64):
  p = stack_addr ss0
  store x, p
  r = call @bump(p, n)
  y = load.i64 p
  s = iadd r, y
  return s
}
"#;
    let orig = parse_module(src).unwrap();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let f = opt.body(opt.decls.func_by_name("bump").unwrap()).unwrap();
    let text = print::function_to_string(f, Some(&opt.decls));
    let cfg = Cfg::compute(f);
    let dt = DomTree::compute(f, &cfg);
    let li = LoopInfo::compute(f, &cfg, &dt);
    assert!(!li.loops.is_empty(), "{text}");
    for l in &li.loops {
        for &b in &l.blocks {
            let mem = f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }));
            assert!(!mem, "expected O1 to keep *p in a register in the loop:\n{text}");
        }
    }
    let id = orig.decls.func_by_name("f").unwrap();
    for (x, n) in [(3u64, 0u64), (3, 1), (5, 9), (u64::MAX, 4)] {
        let args = [forge_interp::Val::u64(x), forge_interp::Val::u64(n)];
        check_refines(&run_outcome(&orig, id, &args, STEPS), &run_outcome(&opt, id, &args, STEPS)).unwrap_or_else(|e| panic!("f({x}, {n}): {e}\n{text}"));
    }
}

#[test]
fn o1_inlines_devirtualized_closure_calls_in_loops_and_single_site_helpers() {
    use forge_ir::parse::parse_module;

    // A helper inlined into a caller exposes a closure's function pointer
    // inside a loop; early opt devirtualizes the call_indirect and
    // `inline_late_calls` inlines the closure body at O1 (cost ~26 > TINY_MAX
    // and > O1_THRESHOLD, <= O1_HINT_THRESHOLD in loop).
    let mut step_body = String::new();
    let mut cur = "acc".to_string();
    for k in 1..=12 {
        step_body.push_str(&format!("  t{k} = imul {cur}, x\n  u{k} = bxor t{k}, x\n"));
        cur = format!("u{k}");
    }
    let closure_src = format!(
        r#"
func @closure_step(i64, i64) -> i64 local {{
block0(acc: i64, x: i64):
{step_body}  return {cur}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(init: i64, n: i64, cb: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @driver(i64, i64) -> i64 export {{
block0(init: i64, n: i64):
  cb = symbol_addr @closure_step
  r = call @fold_loop(init, n, cb)
  return r
}}
"#
    );
    let orig = parse_module(&closure_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let driver = opt.body(opt.decls.func_by_name("driver").unwrap()).unwrap();
    let has_any_call = driver.layout_insts().any(|(_, i)| {
        matches!(driver.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
    });
    assert!(
        !has_any_call,
        "expected O1 to inline fold_loop, devirtualize, and late-inline @closure_step:\n{}",
        print::function_to_string(driver, Some(&opt.decls))
    );
    let args = [forge_interp::Val::u64(3), forge_interp::Val::u64(6)];
    let before = run_outcome(&orig, orig.decls.func_by_name("driver").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("driver").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();

    // A single-site local helper of medium size (~120 cost, well above the old
    // O1 cap of 40 and below the new cap of 250) is inlined at O1.
    let mut body = String::new();
    let mut prev = "x".to_string();
    for k in 1..=60 {
        body.push_str(&format!("  v{k} = imul {prev}, y\n  w{k} = iadd v{k}, {prev}\n"));
        prev = format!("w{k}");
    }
    let single_site_src = format!(
        r#"
func @single_helper(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return {prev}
}}
func @entry(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @single_helper(x, y)
  return r
}}
"#
    );
    let orig = parse_module(&single_site_src).unwrap();
    let mut opt = orig.clone();
    optimize_module(&mut opt, OptLevel::O1);
    verify_module(&opt).unwrap();
    let entry = opt.body(opt.decls.func_by_name("entry").unwrap()).unwrap();
    let still_calls = entry.layout_insts().any(|(_, i)| matches!(entry.inst(i), InstData::Call { .. }));
    assert!(!still_calls, "expected O1 to inline single-site helper (~120 cost <= 250):\n{}", print::function_to_string(entry, Some(&opt.decls)));
    let args = [forge_interp::Val::u64(5), forge_interp::Val::u64(3)];
    let before = run_outcome(&orig, orig.decls.func_by_name("entry").unwrap(), &args, STEPS);
    let after = run_outcome(&opt, opt.decls.func_by_name("entry").unwrap(), &args, STEPS);
    check_refines(&before, &after).unwrap();
}

#[test]
fn o1_late_inlining_respects_caller_size_cap_and_hint_threshold() {
    use forge_ir::parse::parse_module;

    // 1. An `inlinehint` closure of ~90 cost (> 68 = O1_HINT_THRESHOLD * 1.25)
    //    must NOT be late-inlined at O1 (avoiding double-multiplying by `hint`).
    let mut big_body = String::new();
    let mut prev = "x".to_string();
    for k in 1..=45 {
        big_body.push_str(&format!("  a{k} = imul {prev}, y\n  b{k} = iadd a{k}, {prev}\n"));
        prev = format!("b{k}");
    }
    let big_src = format!(
        r#"
func @big_closure(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{big_body}  return {prev}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(cb: i64, init: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  fp = symbol_addr @big_closure
  r1 = call @fold_loop(fp, x, n)
  r2 = call @fold_loop(fp, r1, n)
  return r2
}}
"#
    );
    let mut m = parse_module(&big_src).unwrap();
    optimize_module(&mut m, OptLevel::O1);
    verify_module(&m).unwrap();
    let driver = m.body(m.decls.func_by_name("driver").unwrap()).unwrap();
    let calls_big = driver.layout_insts().any(|(_, i)| {
        matches!(driver.inst(i), InstData::Call { callee, .. } if m.decls.func(*callee).name == "big_closure")
    });
    assert!(calls_big, "expected O1 late inliner to keep ~90-cost inlinehint closure out of line");

    // 2. A caller with many devirtualized sites sharing an eligible ~45-cost
    //    `inlinehint` closure must stay bounded by `O1_MAX_CALLER_SIZE` (8_000).
    let mut med_body = String::new();
    let mut mprev = "x".to_string();
    for k in 1..=22 {
        med_body.push_str(&format!("  a{k} = imul {mprev}, y\n  b{k} = iadd a{k}, {mprev}\n"));
        mprev = format!("b{k}");
    }
    let mut calls = String::new();
    let mut acc = "x".to_string();
    for k in 1..=350 {
        calls.push_str(&format!("  r{k} = call @fold_loop(fp, {acc}, n)\n"));
        acc = format!("r{k}");
    }
    let cap_src = format!(
        r#"
func @med_closure(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{med_body}  return {mprev}
}}
func @fold_loop(i64, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(cb: i64, init: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(init, n)
block1(acc: i64, i: i64):
  acc2 = call_indirect sig0, cb(acc, i)
  i2 = isub i, one
  cond = icmp sgt i2, zero
  brif cond, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}}
func @wide_driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  fp = symbol_addr @med_closure
{calls}  return {acc}
}}
"#
    );
    let mut m = parse_module(&cap_src).unwrap();
    optimize_module(&mut m, OptLevel::O1);
    verify_module(&m).unwrap();
    let wide = m.body(m.decls.func_by_name("wide_driver").unwrap()).unwrap();
    let inst_count = wide.layout_insts().count();
    assert!(
        inst_count <= 9_500,
        "expected O1 late inlining to cap wide_driver near O1_MAX_CALLER_SIZE (8_000), got {inst_count} insts"
    );
}

#[test]
fn v256_interp_and_opt_differential() {
    use forge_interp::Val;
    use forge_ir::parse::parse_module;

    let src = r#"
data @ro_v256 local rodata align 32 = "\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10\11\12\13\14\15\16\17\18\19\1a\1b\1c\1d\1e\1f\20"

func @helper_v256(v256, v256) -> v256 local inlinehint {
block0(a: v256, b: v256):
  lo_a = vhalf.lo a
  hi_a = vhalf.hi a
  swapped = vconcat hi_a, lo_a
  s = viadd.i32x8 swapped, b
  return s
}

func @sroa_whole_v256(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(v0: v256, n: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store v0, p0
  len = iconst.i64 32
  memcpy p1, p0, len
  loaded = load.v256 p1
  c = iconst.i64 0
  k = icmp sgt n, c
  brif k, block1(loaded), block2(v0)
block1(x: v256):
  r1 = call @helper_v256(x, v0)
  jump block3(r1)
block2(y: v256):
  r2 = vbxor.i64x4 y, v0
  jump block3(r2)
block3(res: v256):
  return res
}

func @mixed_slot_and_dse_guard(v256, i64) -> i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(v0: v256, tag: i64):
  ; Mixed V256 + i64 overlap: SROA must keep ss0 in memory without panicking.
  p0 = stack_addr ss0
  store v0, p0
  store tag, p0+8
  v1 = load.v256 p0
  hi_lane = extractlane.i64x4 v1, 1

  ; DSE merge_half_stores guard: storing lanes 0 & 1 of a V256 must NOT widen to 32B store!
  p1 = stack_addr ss1
  sentinel = iconst.i64 0x1122334455667788
  store sentinel, p1+16
  store sentinel, p1+24
  l0 = extractlane.i64x4 v1, 0
  l1 = extractlane.i64x4 v1, 1
  store l0, p1
  store l1, p1+8
  check1 = load.i64 p1+16
  check2 = load.i64 p1+24
  r = bxor check1, check2
  r2 = iadd r, hi_lane
  r3 = iadd r2, check1
  return r3
}

func @slotfwd_unwritten_and_rodata(v256) -> v256 export {
  ss0 = slot 32 align 32
block0(v0: v256):
  ; Unwritten V256 slot -> slotfwd replaces with zero via splat.i64x4(iconst.i64 0).
  p0 = stack_addr ss0
  z = load.v256 p0
  ; Load V256 from read-only local data -> devirt::read_slot must not panic on 32B.
  dp = symbol_addr @ro_v256
  ro = load.v256 dp
  t = viadd.i8x32 z, ro
  res = vbxor.i64x4 t, v0
  return res
}

func @wide_ops_and_loop(v256, i64) -> v256, i32, i64 export {
block0(v0: v256, n: i64):
  i0 = iconst.i64 0
  one = iconst.i64 1
  jump block1(v0, i0)
block1(acc: v256, i: i64):
  cond = icmp slt i, n
  brif cond, block2, block3
block2:
  ; Exercise all 6 wide shapes, vbitmask (32-bit!), vreduce, vselect, float ops, conversions.
  b8 = iconst.i8 -127
  s8 = splat.i8x32 b8
  x8 = viadd.i8x32 acc, s8
  m32 = vbitmask.i8x32 x8
  b16 = iconst.i16 3
  s16 = splat.i16x16 b16
  x16 = visub.i16x16 x8, s16
  x32 = insertlane.i32x8 x16, m32, 7
  f32v = vstof.f32x8 x32
  c32 = fconst.f32 0x3fc00000
  sf32 = splat.f32x8 c32
  f32p = vfadd.f32x8 f32v, sf32
  f32m = vfcmp.f32x8 gt f32p, sf32
  i32c = vftos_sat.i32x8 f32p
  sel = vselect f32m, i32c, x32
  c64 = fconst.f64 0x3ff4000000000000
  sf64 = splat.f64x4 c64
  f64r = vreduce_fadd.f64x4 sf64
  f64b = bitcast.i64 f64r
  next_acc = insertlane.i64x4 sel, f64b, 3
  next_acc2 = call @helper_v256(next_acc, acc)
  i1 = iadd i, one
  jump block1(next_acc2, i1)
block3:
  mask = vbitmask.i8x32 acc
  sum = vreduce_iadd.i64x4 acc
  return acc, mask, sum
}
"#;

    let orig = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("verify failed: {e}"));

    let v_a = Val::v256(0x8001_8203_8405_8607_8809_8a0b_8c0d_8e0f, 0x9011_9213_9415_9617_9819_9a1b_9c1d_9e1f);
    let v_b = Val::v256(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, 0x0f1e_2d3c_4b5a_6978_8796_a5b4_c3d2_e1f0);

    let f_sroa = orig.decls.func_by_name("sroa_whole_v256").unwrap();
    let f_mixed = orig.decls.func_by_name("mixed_slot_and_dse_guard").unwrap();
    let f_slotfwd = orig.decls.func_by_name("slotfwd_unwritten_and_rodata").unwrap();
    let f_loop = orig.decls.func_by_name("wide_ops_and_loop").unwrap();

    let cases = vec![
        (f_sroa, vec![v_a, Val::i64(1)]),
        (f_sroa, vec![v_a, Val::i64(0)]),
        (f_mixed, vec![v_a, Val::i64(0xdead_beef_cafe_babeu64 as i64)]),
        (f_slotfwd, vec![v_b]),
        (f_loop, vec![v_a, Val::i64(3)]),
        (f_loop, vec![v_b, Val::i64(0)]),
    ];

    let base = outcomes(&orig, &cases);
    for (idx, o) in base.iter().enumerate() {
        assert!(o.result.is_ok(), "case {idx} trapped at O0: {:?}", o.result);
    }

    // Verify the sentinel in mixed_slot_and_dse_guard was preserved (exact check).
    let expected_mixed = 0x1122334455667788u64.wrapping_add(0xdead_beef_cafe_babeu64);
    assert_eq!(base[2].result, Ok(vec![Val::i64(expected_mixed as i64)]));

    // Run every pass individually with verification after EVERY pass!
    let full_passes = pipeline(OptLevel::O3);
    let step_opt = apply_passes(0, &orig, &full_passes, OptLevel::O3);
    compare("v256 per-pass O3", 0, &orig, &step_opt, &cases, &base);

    // Run full optimize_module across O0, O1, O2, O3 and check exact interpreter parity.
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        compare(&format!("v256 {level:?}"), 0, &orig, &m, &cases, &base);
        if level >= OptLevel::O2 {
            // Confirm whole-V256 stack slots were promoted to SSA by SROA!
            let sroa_fn = m.body(f_sroa).unwrap();
            let has_mem_v256 = sroa_fn.layout_insts().any(|(_, i)| {
                matches!(*sroa_fn.inst(i), InstData::Load { ty: Type::V256, .. } | InstData::Store { .. })
            });
            assert!(!has_mem_v256, "expected SROA to promote whole-V256 slots at {level:?}:\n{sroa_fn}");
        }
    }
}

/// The optimizer leaves 512-bit vectors alone where it has no rule for
/// them: every pass, alone and in the pipelines, keeps what the
/// interpreter computes.
#[test]
fn v512_interp_and_opt_differential() {
    use forge_interp::Val;
    use forge_ir::parse::parse_module;

    let src = r#"
data @ro_v512 local rodata align 64 = "\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10\11\12\13\14\15\16\17\18\19\1a\1b\1c\1d\1e\1f\20\21\22\23\24\25\26\27\28\29\2a\2b\2c\2d\2e\2f\30\31\32\33\34\35\36\37\38\39\3a\3b\3c\3d\3e\3f\40"

func @helper_v512(v512, v512) -> v512 local inlinehint {
block0(a: v512, b: v512):
  lo_a = vhalf.lo a
  hi_a = vhalf.hi a
  swapped = vconcat hi_a, lo_a
  s = viadd.i32x16 swapped, b
  return s
}

func @whole_slot_v512(v512, i64) -> v512 export {
  ss0 = slot 64 align 64
  ss1 = slot 64 align 64
block0(v0: v512, n: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store v0, p0
  len = iconst.i64 64
  memcpy p1, p0, len
  loaded = load.v512 p1
  c = iconst.i64 0
  k = icmp sgt n, c
  brif k, block1(loaded), block2(v0)
block1(x: v512):
  r1 = call @helper_v512(x, v0)
  jump block3(r1)
block2(y: v512):
  r2 = vbxor.i64x8 y, v0
  jump block3(r2)
block3(res: v512):
  return res
}

func @mixed_slot_and_dse_guard(v512, i64) -> i64 export {
  ss0 = slot 64 align 64
  ss1 = slot 64 align 64
block0(v0: v512, tag: i64):
  ; A v512 and an i64 overlap in ss0: the slot stays in memory.
  p0 = stack_addr ss0
  store v0, p0
  store tag, p0+8
  v1 = load.v512 p0
  hi_lane = extractlane.i64x8 v1, 1

  ; Stores of lanes 0 and 1 of a v512 are two 8-byte stores, not one wide one.
  p1 = stack_addr ss1
  sentinel = iconst.i64 0x1122334455667788
  store sentinel, p1+16
  store sentinel, p1+24
  l0 = extractlane.i64x8 v1, 0
  l1 = extractlane.i64x8 v1, 1
  store l0, p1
  store l1, p1+8
  check1 = load.i64 p1+16
  check2 = load.i64 p1+24
  r = bxor check1, check2
  r2 = iadd r, hi_lane
  r3 = iadd r2, check1
  return r3
}

func @unwritten_slot_and_rodata(v512) -> v512 export {
  ss0 = slot 64 align 64
block0(v0: v512):
  p0 = stack_addr ss0
  store v0, p0
  back = load.v512 p0
  dp = symbol_addr @ro_v512
  ro = load.v512 dp
  t = viadd.i8x64 back, ro
  res = vbxor.i64x8 t, v0
  return res
}

func @halves_fold(v256, v256) -> v256, v256, v512 export {
block0(a: v256, b: v256):
  ; Splitting what was just joined, and joining what was just split.
  j = vconcat a, b
  lo = vhalf.lo j
  hi = vhalf.hi j
  again = vconcat lo, hi
  qa = vhalf.lo a
  qb = vhalf.hi a
  ja = vconcat qa, qb
  jj = vconcat ja, hi
  x = vbxor.i64x8 again, jj
  n = vbnot.i64x8 x
  nn = vbnot.i64x8 n
  return lo, hi, nn
}

func @wide_ops_and_loop(v512, i64) -> v512, i64, i64 export {
block0(v0: v512, n: i64):
  i0 = iconst.i64 0
  one = iconst.i64 1
  jump block1(v0, i0)
block1(acc: v512, i: i64):
  cond = icmp slt i, n
  brif cond, block2, block3
block2:
  ; All six 512-bit shapes, both mask widths, a reduction, a select,
  ; float arithmetic and conversions.
  b8 = iconst.i8 -127
  s8 = splat.i8x64 b8
  x8 = viadd.i8x64 acc, s8
  m64 = vbitmask.i8x64 x8
  b16 = iconst.i16 3
  s16 = splat.i16x32 b16
  x16 = visub.i16x32 x8, s16
  m32 = vbitmask.i16x32 x16
  x32 = insertlane.i32x16 x16, m32, 15
  x64 = insertlane.i64x8 x32, m64, 2
  f32v = vstof.f32x16 x64
  c32 = fconst.f32 0x3fc00000
  sf32 = splat.f32x16 c32
  f32p = vfadd.f32x16 f32v, sf32
  f32m = vfcmp.f32x16 gt f32p, sf32
  i32c = vftos_sat.i32x16 f32p
  sel = vselect f32m, i32c, x64
  c64 = fconst.f64 0x3ff4000000000000
  sf64 = splat.f64x8 c64
  f64r = vreduce_fadd.f64x8 sf64
  f64b = bitcast.i64 f64r
  next_acc = insertlane.i64x8 sel, f64b, 7
  zero = iconst.i32 0
  z = splat.i32x16 zero
  same = viadd.i32x16 next_acc, z
  next_acc2 = call @helper_v512(same, acc)
  i1 = iadd i, one
  jump block1(next_acc2, i1)
block3:
  mask = vbitmask.i8x64 acc
  sum = vreduce_iadd.i64x8 acc
  return acc, mask, sum
}
"#;

    let orig = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    verify_module(&orig).unwrap_or_else(|e| panic!("verify failed: {e}"));

    let v_a = Val::v512([
        0x8001_8203_8405_8607_8809_8a0b_8c0d_8e0f,
        0x9011_9213_9415_9617_9819_9a1b_9c1d_9e1f,
        0xa021_a223_a425_a627_a829_aa2b_ac2d_ae2f,
        0xb031_b233_b435_b637_b839_ba3b_bc3d_be3f,
    ]);
    let v_b = Val::v512([
        0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        0x0f1e_2d3c_4b5a_6978_8796_a5b4_c3d2_e1f0,
        0xffff_ffff_0000_0000_7fff_ffff_8000_0000,
        0x0000_0000_0000_0001_ffff_ffff_ffff_fffe,
    ]);
    let h_a = Val::v256(v_a.as_v512()[0], v_a.as_v512()[3]);
    let h_b = Val::v256(v_b.as_v512()[1], v_b.as_v512()[2]);

    let f_whole = orig.decls.func_by_name("whole_slot_v512").unwrap();
    let f_mixed = orig.decls.func_by_name("mixed_slot_and_dse_guard").unwrap();
    let f_ro = orig.decls.func_by_name("unwritten_slot_and_rodata").unwrap();
    let f_halves = orig.decls.func_by_name("halves_fold").unwrap();
    let f_loop = orig.decls.func_by_name("wide_ops_and_loop").unwrap();

    let cases = vec![
        (f_whole, vec![v_a, Val::i64(1)]),
        (f_whole, vec![v_b, Val::i64(0)]),
        (f_mixed, vec![v_a, Val::i64(0xdead_beef_cafe_babeu64 as i64)]),
        (f_ro, vec![v_b]),
        (f_halves, vec![h_a, h_b]),
        (f_loop, vec![v_a, Val::i64(3)]),
        (f_loop, vec![v_b, Val::i64(0)]),
    ];

    let base = outcomes(&orig, &cases);
    for (idx, o) in base.iter().enumerate() {
        assert!(o.result.is_ok(), "case {idx} trapped at O0: {:?}", o.result);
    }
    // The values themselves, where they are easy to state.
    let expected_mixed = 0x1122334455667788u64.wrapping_add(0xdead_beef_cafe_babeu64);
    assert_eq!(base[2].result, Ok(vec![Val::i64(expected_mixed as i64)]));
    assert_eq!(base[4].result, Ok(vec![h_a, h_b, Val::zero(Type::V512)]));
    assert_eq!(base[6].result.as_ref().unwrap()[0], v_b);

    // Each pass on its own, verified after every one.
    let full_passes = pipeline(OptLevel::O3);
    let step_opt = apply_passes(0, &orig, &full_passes, OptLevel::O3);
    compare("v512 per-pass O3", 0, &orig, &step_opt, &cases, &base);

    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut m = orig.clone();
        optimize_module(&mut m, level);
        verify_module(&m).unwrap_or_else(|e| panic!("{level:?}: {e}"));
        compare(&format!("v512 {level:?}"), 0, &orig, &m, &cases, &base);
    }
}
