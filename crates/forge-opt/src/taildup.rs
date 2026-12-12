//! Tail calls duplicated into the blocks that jump to them.
//!
//! A join whose only work is to finish the function with a call (a few
//! instructions that compute the callee or its arguments, the call, and a
//! `return` of what it returned) costs every path that jumps to it a taken
//! branch: the arms of a threaded interpreter's handler that pick the next
//! instruction meet to load its handler and call it.
//!
//! ```text
//! block1: v11 = iadd v0, v10;  jump block3(v11)
//! block2: v13 = iadd v0, v12;  jump block3(v13)
//! block3(v14: i64):
//!   v15 = load.i64 v14;  v19 = call_indirect sig0, v15(v14, ..);  return v19
//!   =>
//! block1: v11 = iadd v0, v10;  v20 = load.i64 v11;  v21 = call_indirect sig0, v20(v11, ..);  return v21
//! block2: v13 = iadd v0, v12;  v22 = load.i64 v13;  v23 = call_indirect sig0, v22(v13, ..);  return v23
//! ```
//!
//! Each arm then ends in a call the backend lowers to a jump to the
//! callee (`jmp qword ptr [rdi]`), one taken branch instead of two, and an
//! indirect one predicts its targets from its own arm.
//!
//! The copies define their own values, which nothing else can use: a
//! block that returns has no successors, so it dominates only itself.
//! Each path still runs one copy of every instruction, so the join may
//! load (or trap) like any other block. It only takes small joins
//! ([`MAX_BODY`]) with few predecessors ([`MAX_PREDS`]).
//!
//! Runs after `merge_tails`, which shares such copies again.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::remove_unreachable_blocks;

/// Instructions of the join copied besides constants, the call, its
/// `nonnull`s and the `return`.
const MAX_BODY: usize = 4;
/// Predecessors a join is copied into.
const MAX_PREDS: usize = 8;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let entry = f.entry_block();
    // Incoming edges per block, and the predecessors that only jump.
    let mut preds = vec![0u32; f.blocks.len()];
    let mut jumps: SmallVec<[(Block, Block); 8]> = SmallVec::new();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| preds[bc.block.index()] += 1);
        if let InstData::Jump { dest } = *f.inst(t) {
            jumps.push((b, dest.block));
        }
    }
    let mut take: FxHashMap<Block, bool> = FxHashMap::default();
    let mut changed = false;
    for (p, d) in jumps {
        if Some(d) == entry || preds[d.index()] < 2 {
            continue;
        }
        let ok = *take.entry(d).or_insert_with(|| {
            let n = jumps_to(f, d);
            n <= MAX_PREDS && is_tail_call(f, d)
        });
        if ok {
            copy_into(f, p, d);
            changed = true;
        }
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Predecessors of `d` that jump to it.
fn jumps_to(f: &Function, d: Block) -> usize {
    f.layout
        .iter()
        .filter(|&&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Jump { dest } if dest.block == d)))
        .count()
}

/// `b` computes at most [`MAX_BODY`] pure values or loads, then makes one
/// call and returns what it returned (through `nonnull`).
fn is_tail_call(f: &Function, b: Block) -> bool {
    let insts = f.block_insts(b);
    let Some((&ret, rest)) = insts.split_last() else { return false };
    let InstData::Return { args } = *f.inst(ret) else { return false };
    let mut k = rest.len();
    while k > 0 && matches!(*f.inst(rest[k - 1]), InstData::Unary { op: UnaryOp::NonNull, .. }) {
        k -= 1;
    }
    let Some(&call) = rest[..k].last() else { return false };
    if !f.inst(call).is_call() {
        return false;
    }
    let from_call = |v: Value| {
        let mut v = f.resolve(v);
        loop {
            match f.value_def(v) {
                ValueDef::Result(i, _) if i == call => return true,
                ValueDef::Result(i, 0) if rest[k..].contains(&i) => {
                    let InstData::Unary { arg, .. } = *f.inst(i) else { return false };
                    v = f.resolve(arg);
                }
                _ => return false,
            }
        }
    };
    if !f.list(args).iter().all(|&a| from_call(a)) {
        return false;
    }
    let mut body = 0;
    for &i in &rest[..k - 1] {
        match f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } => {}
            d if d.is_pure() || matches!(d, InstData::Load { .. }) => body += 1,
            _ => return false,
        }
    }
    body <= MAX_BODY
}

/// Replaces the `jump d(..)` that ends `p` by a copy of `d`.
fn copy_into(f: &mut Function, p: Block, d: Block) {
    let t = f.terminator(p).unwrap();
    let InstData::Jump { dest } = *f.inst(t) else { unreachable!() };
    let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
    for (k, &a) in f.list(dest.args).iter().enumerate() {
        let param = f.block_params(d)[k];
        vmap.insert(param, a);
    }
    f.blocks[p.index()].insts.pop();
    for k in 0..f.block_insts(d).len() {
        let i = f.block_insts(d)[k];
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        let ni = f.make_inst(*f.inst(i), &tys);
        let pairs: SmallVec<[(Value, Value); 2]> = f.inst_results(i).zip(f.inst_results(ni)).collect();
        vmap.extend(pairs);
        f.copy_loc(i, ni);
        f.append_inst(p, ni);
        crate::unroll::remap_inst(f, ni, &vmap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn run_on(src: &str, name: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name(name).unwrap();
        let cx_decls = m.decls.clone();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let changed = run(f, &PassCtx { decls: &cx_decls, level: crate::OptLevel::O3, attrs: None });
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn calls(m: &Module, name: &str) -> usize {
        let f = m.bodies[m.decls.func_by_name(name).unwrap().index()].as_ref().unwrap();
        f.layout.iter().flat_map(|&b| f.block_insts(b)).filter(|&&i| f.inst(i).is_call()).count()
    }

    /// `op_branch_nz` of a threaded interpreter: two arms pick the next
    /// instruction, the join loads its handler and calls it.
    const DISPATCH: &str = r#"
func @next(i64, i64) -> i8 local noinline {
block0(v0: i64, v1: i64):
  v2 = trunc.i8 v1
  return v2
}
func @branch_nz(i64, i64) -> i8 export {
  sig0 = (i64, i64) -> i8
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = icmp ugt v1, v2
  brif v3, block1, block2
block1:
  v4 = load.i64 notrap v0+8
  v5 = iadd v0, v4
  jump block3(v5)
block2:
  v6 = iconst.i64 16
  v7 = iadd v0, v6
  jump block3(v7)
block3(v8: i64):
  v9 = load.i64 notrap v8
  v10 = nonnull.i64 v9
  v11 = iadd v1, v2
  v12 = call_indirect sig0, v10(v8, v11)
  v13 = nonnull.i8 v12
  return v13
}
"#;

    #[test]
    fn each_arm_gets_its_own_tail_call() {
        let (_, m, changed) = run_on(DISPATCH, "branch_nz");
        assert!(changed);
        assert_eq!(calls(&m, "branch_nz"), 2);
        let f = m.bodies[m.decls.func_by_name("branch_nz").unwrap().index()].as_ref().unwrap();
        assert_eq!(f.layout.len(), 3, "the join is gone");
        for &b in &f.layout[1..] {
            let insts = f.block_insts(b);
            assert!(matches!(f.inst(*insts.last().unwrap()), InstData::Return { .. }));
            assert!(f.inst(insts[insts.len() - 3]).is_call());
        }
    }

    #[test]
    fn copies_compute_what_the_join_did() {
        // Through a table of one handler that returns its second argument.
        let src = r#"
func @handler(i64, i64) -> i64 local noinline {
block0(v0: i64, v1: i64):
  return v1
}
data @table local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @handler
func @f(i64, i64) -> i64 export {
  sig0 = (i64, i64) -> i64
block0(v0: i64, v1: i64):
  v2 = iconst.i64 7
  brif v0, block1, block2
block1:
  v3 = imul v1, v2
  jump block3(v3)
block2:
  v4 = iadd v1, v2
  jump block3(v4)
block3(v5: i64):
  v6 = symbol_addr @table
  v7 = load.i64 notrap v6
  v8 = isub v5, v0
  v9 = call_indirect sig0, v7(v0, v8)
  return v9
}
"#;
        let (orig, m, changed) = run_on(src, "f");
        assert!(changed);
        assert_eq!(calls(&m, "f"), 2);
        for (a, b) in [(0, 5), (1, 5), (3, -2)] {
            let args = [Val::i64(a), Val::i64(b)];
            let x = Interpreter::new(&orig).call("f", &args).unwrap();
            let y = Interpreter::new(&m).call("f", &args).unwrap();
            assert_eq!(x, y, "{a} {b}");
        }
    }

    #[test]
    fn a_join_that_does_more_than_call_stays_shared() {
        // A store before the call, a value computed after it, a call that
        // is not the last thing the join does, and a body over the limit.
        let cases = [
            ("  store v8, v0\n", "  v13 = nonnull.i8 v12\n  return v13"),
            ("", "  v13 = iconst.i8 1\n  v14 = band v12, v13\n  return v14"),
            ("", "  v13 = call_indirect sig0, v10(v8, v11)\n  return v12"),
            ("  v20 = iadd v8, v11\n  v21 = iadd v20, v11\n  v22 = iadd v21, v11\n  v23 = iadd v22, v11\n", "  v13 = nonnull.i8 v12\n  return v13"),
        ];
        for (before, after) in cases {
            let src = DISPATCH
                .replace("  v12 = call_indirect", &format!("{before}  v12 = call_indirect"))
                .replace("  v13 = nonnull.i8 v12\n  return v13", after);
            let (_, m, changed) = run_on(&src, "branch_nz");
            assert!(!changed, "{before}{after}");
            assert_eq!(calls(&m, "branch_nz"), src.matches("call_indirect sig0").count());
        }
    }

    #[test]
    fn a_join_reached_by_a_branch_keeps_that_edge() {
        // block0 branches to the join directly; block1 jumps to it.
        let src = DISPATCH.replace("brif v3, block1, block2", "brif v3, block1, block3(v0)");
        let (_, m, changed) = run_on(&src, "branch_nz");
        assert!(changed);
        let f = m.bodies[m.decls.func_by_name("branch_nz").unwrap().index()].as_ref().unwrap();
        assert_eq!(calls(&m, "branch_nz"), 2, "the join and block1's copy");
        assert_eq!(f.layout.len(), 3, "block2 is unreachable");
    }
}
