//! Reassociation of integer chains (`reassoc`).
//!
//! `((e + rol(a, 5)) + f) + w` is three additions whichever way it is
//! written, but the order decides how long after its last operand the sum
//! is ready. Written as in the source, with the operand that arrives last
//! (`rol(a, 5)`, computed from the previous round's sum) added first, every
//! addition of the chain waits for it: three additions per round on the
//! path that goes round after round. As `((e + f) + w) + rol(a, 5)` the
//! other operands are summed while it is computed and it joins with one
//! addition. The 80 rounds of a SHA-1 block are one such chain each
//! (M4: 77 ms -> 49 ms for 1000 buffers of 64 KiB, against 48 ms for LLVM).
//!
//! Per block, for each tree of one associative and commutative integer
//! operation (`iadd`, `band`, `bor`, `bxor`) whose inner nodes have no
//! other use:
//! * the *depth* of a value is the latency of the longest chain of
//!   instructions of the block that leads to it (0 for what the block
//!   starts with: parameters, constants, values of other blocks);
//! * the tree's leaves are put in order of depth and each is combined with
//!   the result of those before it, so that the last to arrive joins last;
//! * the tree is rewritten only when the root is less deep that way than
//!   it is. Chains whose order is already right keep their shape, and with
//!   it whatever the passes before and the instruction selection after
//!   recognize in it; so do balanced trees, which a chain does not
//!   improve on.
//!
//! A tree whose root the block passes back to one of its leaves, a loop's
//! parameter (`s' = ((s + a) + b) + c`), is a sum carried from trip to
//! trip: that leaf is there when the block starts but only after the
//! previous trip's root, whatever depth it has here. It is added last
//! (`((a + b) + c) + s`), so the trips wait for one addition each instead
//! of one per leaf; the other leaves keep the order above. `runroll`'s
//! per-trip sums (`s + ((a0 + a1) + (a2 + a3))`) already add it last and
//! keep their shape.
//!
//! An operation with a constant is no node of a tree: the constant stays
//! the outermost operand, where the passes before put it and where an
//! address or an immediate form takes it (`base + index * 8 + 16`).
//!
//! The new nodes take the place of the root: every leaf is computed before
//! it, and the old inner nodes, which only it used, are removed. Integer
//! arithmetic wraps, so the result is the same bit for bit.
//!
//! Across trips of a loop, a value its back edge passes as `(x + k1) + k2`,
//! where `x` is the header's parameter and the `k` are loop invariants,
//! waits for every addition on the path that goes from trip to trip. As
//! `x + (k1 + k2)`, with the steps summed before the loop, it waits for
//! one ([`loop_steps`]).

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// Trees with more leaves are left alone.
const MAX_LEAVES: usize = 64;

fn chain_op(f: &Function, i: Inst) -> Option<(BinaryOp, [Value; 2])> {
    match *f.inst(i) {
        InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args }
            if f.value_type(f.first_result(i)).is_int() && args.iter().all(|&a| f.iconst_value(a).is_none()) =>
        {
            Some((op, args))
        }
        _ => None,
    }
}

/// Cycles from the operands of `i` to its result, about: what matters is
/// which operand of a chain arrives last, not by how much.
fn latency(f: &Function, i: Inst) -> u32 {
    match f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => 0,
        InstData::Binary { op, .. } | InstData::VBinary { op, .. } => match op {
            BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi | BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul => 3,
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem | BinaryOp::Fdiv => 12,
            _ => 1,
        },
        InstData::Load { .. } => 4,
        InstData::Call { .. } | InstData::CallIndirect { .. } => 12,
        _ => 1,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let stepped = loop_steps(f, two_operand_lanes(cx, f));
    stepped | trees(f)
}

/// Whether lane operations take SSE's two-operand forms, which overwrite
/// their first operand: an x86-64 function without AVX.
fn two_operand_lanes(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && !cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| matches!(t.as_str(), "avx" | "avx2" | "fma") || t.starts_with("avx512"))
        })
}

/// The most invariant steps [`loop_steps`] follows back from a back edge.
const MAX_STEPS: usize = 8;

/// An addition of a loop-carried value and an invariant: an integer `iadd`
/// or a `viadd` of integer lanes.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Add {
    Int,
    Lanes(VecShape),
}

fn add_of(f: &Function, i: Inst) -> Option<(Add, [Value; 2])> {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Iadd, args } if f.value_type(f.first_result(i)).is_int() => Some((Add::Int, args)),
        InstData::VBinary { op: BinaryOp::Iadd, shape, args } if !shape.is_float() => Some((Add::Lanes(shape), args)),
        _ => None,
    }
}

/// A back-edge value `z` that is the header parameter `x` plus invariant
/// steps.
struct Steps {
    /// The instruction computing `z`, rewritten to `x + sum`.
    z: Inst,
    x: Value,
    add: Add,
    /// The steps, from `z` back to `x`, each with whether it is a constant
    /// inside the loop (copied before it).
    steps: SmallVec<[(Value, bool); MAX_STEPS]>,
    /// The additions from `z` back to `x` (the first is `z`'s).
    chain: SmallVec<[Inst; MAX_STEPS]>,
    preheader: Block,
}

/// Rewrites a loop-carried `z = ((x + k1) + k2) + ...` to `x + (k1 + k2 + ...)`,
/// summing the invariant steps in the loop's preheader, where `x` is the
/// header parameter the back edge passes `z` to. ahash's 128-bit lane pair
/// steps by the key twice per 32-byte block: two dependent vector additions
/// a trip, the longest path of its loop (M4: 1.054x LLVM, which adds the
/// doubled key once). The additions in between stay for their other uses,
/// or go when they have none. With `two_operand_lanes`, an addition of
/// lanes that stays costs a copy of `x` next to the new one, more than the
/// shorter path saves (ahash on Zen 4: +0.7%): lanes are then summed only
/// when the additions in between go.
fn loop_steps(f: &mut Function, two_operand_lanes: bool) -> bool {
    if !crate::util::may_have_loops(f) {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let (cfg, li) = (&ana.cfg, ana.li());
    let iblock = crate::util::inst_blocks(f);
    let uses = f.use_counts();
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut plans: Vec<Steps> = Vec::new();
    for l in &li.loops {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        let [ph] = outside[..] else { continue };
        if !matches!(f.terminator(ph).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        let params = f.block_params(h);
        // Defined before the loop (`Some(false)`), or a constant inside it
        // (`Some(true)`).
        let invariant = |v: Value| match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => (!in_loop.contains(b.index())).then_some(false),
            ValueDef::Result(i, _) => {
                let b = iblock[i.index()];
                if b.is_valid() && !in_loop.contains(b.index()) {
                    Some(false)
                } else {
                    matches!(f.inst(i), InstData::Iconst { .. } | InstData::Vconst { .. }).then_some(true)
                }
            }
            ValueDef::Alias(_) => None,
        };
        for &latch in cfg.preds(h) {
            if !in_loop.contains(latch.index()) {
                continue;
            }
            let Some(t) = f.terminator(latch) else { continue };
            for e in 0..crate::util::num_edges(f, t) {
                let dest = crate::util::edge(f, t, e);
                if dest.block != h {
                    continue;
                }
                for (&x, &z) in params.iter().zip(f.list(dest.args)) {
                    let (mut cur, mut add) = (f.resolve(z), None);
                    let mut steps = SmallVec::new();
                    let mut chain = SmallVec::new();
                    while cur != x && chain.len() < MAX_STEPS {
                        let Some(i) = f.value_inst(cur).filter(|i| iblock[i.index()].is_valid() && in_loop.contains(iblock[i.index()].index())) else {
                            break;
                        };
                        let Some((a, [l, r])) = add_of(f, i).filter(|&(a, _)| add.is_none_or(|b| a == b)) else { break };
                        let next = match (invariant(l), invariant(r)) {
                            (None, Some(copy)) => {
                                steps.push((f.resolve(r), copy));
                                l
                            }
                            (Some(copy), None) => {
                                steps.push((f.resolve(l), copy));
                                r
                            }
                            _ => break,
                        };
                        add = Some(a);
                        chain.push(i);
                        cur = f.resolve(next);
                    }
                    let stays = |&i: &Inst| uses[f.first_result(i).index()] > 1;
                    if two_operand_lanes && matches!(add, Some(Add::Lanes(_))) && chain[1..].iter().any(stays) {
                        continue;
                    }
                    if cur == x && chain.len() >= 2 && !plans.iter().any(|p| p.z == chain[0]) {
                        plans.push(Steps { z: chain[0], x, add: add.unwrap(), steps, chain, preheader: ph });
                    }
                }
            }
        }
    }
    drop(ana);
    if plans.is_empty() {
        return false;
    }
    for p in &plans {
        let ty = f.value_type(f.first_result(p.z));
        let make = |f: &mut Function, args: [Value; 2]| -> Inst {
            let d = match p.add {
                Add::Int => InstData::Binary { op: BinaryOp::Iadd, args },
                Add::Lanes(shape) => InstData::VBinary { op: BinaryOp::Iadd, shape, args },
            };
            crate::util::make1(f, d, ty).0
        };
        let mut new: SmallVec<[Inst; MAX_STEPS]> = SmallVec::new();
        let mut sum: Option<Value> = None;
        // From `x` up, as the loop adds them.
        for &(k, copy) in p.steps.iter().rev() {
            let k = match f.value_inst(k) {
                Some(i) if copy => {
                    let (c, v) = crate::util::make1(f, *f.inst(i), f.value_type(k));
                    new.push(c);
                    v
                }
                _ => k,
            };
            sum = Some(match sum {
                None => k,
                Some(s) => {
                    let i = make(f, [s, k]);
                    new.push(i);
                    f.first_result(i)
                }
            });
        }
        let pos = f.blocks[p.preheader.index()].insts.len() - 1;
        f.blocks[p.preheader.index()].insts.splice(pos..pos, new);
        f.insts[p.z.index()] = match p.add {
            Add::Int => InstData::Binary { op: BinaryOp::Iadd, args: [p.x, sum.unwrap()] },
            Add::Lanes(shape) => InstData::VBinary { op: BinaryOp::Iadd, shape, args: [p.x, sum.unwrap()] },
        };
    }
    // The additions in between that nothing uses any more.
    let mut uses = f.use_counts();
    let mut dead: Vec<Inst> = Vec::new();
    for p in &plans {
        for &i in &p.chain[1..] {
            let r = f.first_result(i);
            if uses[r.index()] == 0 && !dead.contains(&i) {
                dead.push(i);
                f.for_each_arg(i, |a| uses[f.resolve(a).index()] -= 1);
            }
        }
    }
    if !dead.is_empty() {
        for &b in &f.layout {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
        }
    }
    true
}

fn trees(f: &mut Function) -> bool {
    // Three leaves take two nodes of one operation in one block.
    let mut any = false;
    'scan: for &b in &f.layout {
        let mut seen = [false; 4];
        for &i in f.block_insts(b) {
            if let Some((op, _)) = chain_op(f, i) {
                let k = match op {
                    BinaryOp::Iadd => 0,
                    BinaryOp::Band => 1,
                    BinaryOp::Bor => 2,
                    _ => 3,
                };
                if seen[k] {
                    any = true;
                    break 'scan;
                }
                seen[k] = true;
            }
        }
    }
    if !any {
        return false;
    }
    f.resolve_all_aliases();
    let mut uses = f.use_counts();
    // Depth of the values of the block being looked at (0 elsewhere).
    let mut depth = vec![0u32; f.values.len()];
    // Instructions of that block (by the index of the block, plus one).
    let mut home = vec![0u32; f.insts.len()];
    // Nodes whose only use is a node of the same operation in their block.
    let mut inner = vec![false; f.insts.len()];
    let mut dead = vec![false; f.insts.len()];
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let tag = bi as u32 + 1;
        let insts: Vec<Inst> = f.block_insts(b).to_vec();
        let mut trees = false;
        for &i in &insts {
            home[i.index()] = tag;
            let Some((op, args)) = chain_op(f, i) else { continue };
            for a in args {
                if uses[a.index()] == 1
                    && let Some(d) = f.value_inst(a)
                    && home[d.index()] == tag
                    && chain_op(f, d).is_some_and(|(o, _)| o == op)
                    && f.value_type(a) == f.value_type(f.first_result(i))
                {
                    inner[d.index()] = true;
                    trees = true;
                }
            }
        }
        if !trees {
            continue;
        }
        // Values the block passes to a block parameter: a tree that becomes
        // the parameter it adds to is a sum carried from trip to trip.
        let mut carried: SmallVec<[(Value, Value); 8]> = SmallVec::new();
        if let Some(t) = f.terminator(b) {
            for e in 0..crate::util::num_edges(f, t) {
                let dest = crate::util::edge(f, t, e);
                for (&a, &p) in f.list(dest.args).iter().zip(f.block_params(dest.block)) {
                    carried.push((f.resolve(a), p));
                }
            }
        }
        let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
        let mut removed = false;
        for &i in &insts {
            let own = latency(f, i);
            let mut d = 0;
            f.for_each_arg(i, |a| d = d.max(depth[a.index()]));
            for r in f.inst_results(i) {
                depth[r.index()] = d + own;
            }
            let Some((op, args)) = chain_op(f, i).filter(|_| !inner[i.index()]) else {
                out.push(i);
                continue;
            };
            // The leaves of the tree below `i`, and its inner nodes.
            let mut leaves: SmallVec<[(u32, Value); 8]> = SmallVec::new();
            let mut nodes: SmallVec<[Inst; 8]> = SmallVec::new();
            let mut stack: SmallVec<[Value; 8]> = SmallVec::from_slice(&[args[1], args[0]]);
            while let Some(v) = stack.pop() {
                match f.value_inst(v).filter(|d| inner[d.index()] && home[d.index()] == tag && uses[v.index()] == 1 && chain_op(f, *d).is_some_and(|(o, _)| o == op)) {
                    Some(n) => {
                        let (_, a) = chain_op(f, n).unwrap();
                        nodes.push(n);
                        stack.push(a[1]);
                        stack.push(a[0]);
                    }
                    None => leaves.push((depth[v.index()], v)),
                }
            }
            if leaves.len() < 3 || leaves.len() > MAX_LEAVES {
                out.push(i);
                continue;
            }
            // In order of depth (and of the source, for equal depths), each
            // leaf added to the sum of those before it.
            leaves.sort_by_key(|l| l.0);
            let sum = |d: u32, l: u32| d.max(l) + 1;
            let best = leaves[1..].iter().fold(leaves[0].0, |d, l| sum(d, l.0));
            let root = f.first_result(i);
            // A sum carried around a loop (`s' = s + ...`, `s` the parameter
            // `s'` goes back to) is there at the start of the block but only
            // after the previous trip's root: added last, the trips wait for
            // one addition each. Left alone when it already is.
            let back = carried.iter().filter(|c| c.0 == root).map(|c| c.1).find(|&p| leaves.iter().filter(|l| l.1 == p).count() == 1);
            if let Some(p) = back {
                if args.contains(&p) {
                    out.push(i);
                    continue;
                }
                let k = leaves.iter().position(|l| l.1 == p).unwrap();
                let last = leaves.remove(k);
                leaves.push(last);
            } else if best >= depth[root.index()] {
                out.push(i);
                continue;
            }
            let ty = f.value_type(root);
            let (mut d, mut acc) = leaves[0];
            for &(dl, l) in &leaves[1..leaves.len() - 1] {
                let n = f.make_inst(InstData::Binary { op, args: [acc, l] }, &[ty]);
                f.copy_loc(i, n);
                d = sum(d, dl);
                acc = f.first_result(n);
                depth.push(d);
                uses.push(1);
                home.push(tag);
                inner.push(false);
                dead.push(false);
                out.push(n);
            }
            let rest = [(d, acc), leaves[leaves.len() - 1]];
            *f.inst_mut(i) = InstData::Binary { op, args: [rest[0].1, rest[1].1] };
            depth[root.index()] = rest[0].0.max(rest[1].0) + 1;
            out.push(i);
            for n in nodes {
                dead[n.index()] = true;
                removed = true;
            }
            changed = true;
        }
        if removed {
            out.retain(|i| !dead[i.index()]);
        }
        for &i in &insts {
            for r in f.inst_results(i) {
                depth[r.index()] = 0;
            }
        }
        for &i in &out {
            for r in f.inst_results(i) {
                depth[r.index()] = 0;
            }
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn opt(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let mut changed = false;
        for k in 0..m.bodies.len() {
            let Some(mut f) = m.bodies[k].take() else { continue };
            changed |= run(&mut f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
            m.bodies[k] = Some(f);
        }
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn same(orig: &Module, m: &Module, name: &str, args: &[u64]) {
        let id = orig.decls.func_by_name(name).unwrap();
        let vals: Vec<Val> = args.iter().map(|&a| Val::u64(a)).collect();
        let before = run_outcome(orig, id, &vals, 10_000);
        assert!(before.result.is_ok(), "{before:?}");
        check_refines(&before, &run_outcome(m, id, &vals, 10_000)).unwrap_or_else(|e| panic!("{name}{args:?}: {e}\n{m}"));
    }

    /// The operations of `name`'s only block, in order, as `result = op a, b`.
    fn body(m: &Module, name: &str) -> String {
        let text = m.to_string();
        let at = text.find(&format!("func @{name}(")).unwrap();
        let end = text[at..].find("\n}").unwrap();
        text[at..at + end].to_string()
    }

    const ROUND: &str = r#"
func @round(i64, i64, i64, i64) -> i64 export {
block0(e: i64, a: i64, f: i64, w: i64):
  five = iconst.i64 5
  r = rotl a, five
  t0 = iadd e, r
  t1 = iadd t0, f
  t2 = iadd t1, w
  r2 = rotl t2, five
  u0 = iadd a, r2
  u1 = iadd u0, f
  u2 = iadd u1, w
  return u2
}
"#;

    #[test]
    fn the_operand_that_arrives_last_is_added_last() {
        let (orig, m, changed) = opt(ROUND);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("round").unwrap()).unwrap();
        let b = f.entry_block().unwrap();
        // Each sum ends with the addition of its rotation.
        let mut ends = 0;
        for &i in f.block_insts(b) {
            if let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(i) {
                let rot = |v: Value| matches!(f.value_inst_data(v), Some(InstData::Binary { op: BinaryOp::Rotl, .. }));
                assert!(!(rot(args[0]) && rot(args[1])));
                if rot(args[0]) || rot(args[1]) {
                    ends += 1;
                    let other = if rot(args[0]) { args[1] } else { args[0] };
                    assert!(matches!(f.value_inst_data(other), Some(InstData::Binary { op: BinaryOp::Iadd, .. })), "{m}");
                }
            }
        }
        assert_eq!(ends, 2, "{m}");
        assert_eq!(f.block_insts(b).len(), orig.body(orig.decls.func_by_name("round").unwrap()).unwrap().block_insts(b).len(), "as many instructions:\n{m}");
        for args in [[1, 2, 3, 4], [u64::MAX, 1 << 63, 0x1234_5678_9abc_def0, 7], [0, 0, 0, 0]] {
            same(&orig, &m, "round", &args);
        }
    }

    #[test]
    fn a_sum_carried_around_a_loop_is_added_last() {
        // `s` comes back as `t2`: in source order it waits for three
        // additions a trip (and depth alone would put it first, as the value
        // there earliest); added last, for one. `u` already is.
        let src = r#"
func @carry(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero, zero)
block1(i: i64, s: i64, u: i64):
  a = imul i, x
  b = bxor i, x
  t0 = iadd s, a
  t1 = iadd t0, b
  t2 = iadd t1, i
  p = iadd a, b
  q = iadd i, x
  r = iadd p, q
  v = iadd u, r
  next = iadd i, one
  more = icmp ne next, n
  brif more, block1(next, t2, v), block2(t2, v)
block2(rs: i64, ru: i64):
  out = bxor rs, ru
  return out
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("carry").unwrap()).unwrap();
        let h = f.layout[1];
        let back = f.inst(f.terminator(h).unwrap());
        let InstData::Brif { then_dest, .. } = *back else { panic!("{m}") };
        let args = f.list(then_dest.args).to_vec();
        for (k, kept) in [(1, false), (2, true)] {
            let param = f.block_params(h)[k];
            let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(args[k]) else { panic!("{m}") };
            assert!(*x == param || *y == param, "param {k} added last:\n{m}");
            if kept {
                let ov = orig.body(orig.decls.func_by_name("carry").unwrap()).unwrap();
                assert_eq!(f.block_insts(h).len(), ov.block_insts(ov.layout[1]).len(), "{m}");
            }
        }
        for args in [[1, 5], [3, 7], [17, u64::MAX], [9, 0x1234_5678_9abc_def0]] {
            same(&orig, &m, "carry", &args);
        }
    }

    #[test]
    fn chains_that_cannot_be_shorter_keep_their_shape() {
        // Operands that arrive together; an address with its index and
        // offset; two operands only.
        let src = r#"
func @flat(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  t0 = iadd a, b
  t1 = iadd t0, c
  t2 = iadd t1, d
  return t2
}
func @addr(i64, i64) -> i64 export {
block0(p: i64, i: i64):
  three = iconst.i64 3
  s = ishl i, three
  a = iadd p, s
  k = iconst.i64 16
  q = iadd a, k
  v = load.i64 q
  return v
}
func @pair(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  m = imul a, b
  t = iadd m, a
  return t
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(!changed, "{m}");
        assert_eq!(orig.to_string(), m.to_string());
    }

    #[test]
    fn a_node_with_another_use_is_a_leaf() {
        // `t0` is returned through `s` too: it stays, and the tree above it
        // has two leaves.
        let src = r#"
func @shared(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, p: i64):
  m = imul a, b
  n = imul m, b
  t0 = iadd n, a
  t1 = iadd t0, c
  store t0, p
  return t1
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(!changed, "{m}");
        assert_eq!(orig.to_string(), m.to_string());
    }

    #[test]
    fn every_chain_operation_and_width_computes_the_same_value() {
        for op in ["iadd", "band", "bor", "bxor"] {
            for ty in ["i8", "i16", "i32", "i64"] {
                let src = format!(
                    r#"
func @f(i64, i64, i64, i64) -> i64 export {{
block0(a0: i64, b0: i64, c0: i64, d0: i64):
  a = trunc.{ty} a0
  b = trunc.{ty} b0
  c = trunc.{ty} c0
  d = trunc.{ty} d0
  m = imul a, b
  n = imul m, c
  t0 = {op} n, a
  t1 = {op} t0, b
  t2 = {op} d, t1
  t3 = {op} t2, c
  x = isub t3, m
  u0 = {op} x, a
  u1 = {op} u0, t3
  u2 = {op} u1, d
  r = uext.i64 u2
  return r
}}
"#
                );
                let src = if ty == "i64" { src.replace("trunc.i64 ", "iadd zero, ").replace("  a = ", "  zero = iconst.i64 0\n  a = ").replace("  r = uext.i64 u2\n  return r", "  return u2") } else { src };
                let (orig, m, changed) = opt(&src);
                assert!(changed, "{op} {ty}:\n{m}");
                let text = body(&m, "f");
                assert_eq!(text.matches(&format!(" = {op} ")).count(), body(&orig, "f").matches(&format!(" = {op} ")).count(), "{text}");
                let mut x = 0x9E37_79B9_7F4A_7C15u64;
                for _ in 0..64 {
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    let args = [next(), next(), next(), next()];
                    same(&orig, &m, "f", &args);
                }
            }
        }
    }

    #[test]
    fn a_tree_is_not_taken_across_blocks() {
        // `t0` is computed before the loop: adding it there once is not the
        // same work as adding it in every iteration.
        let src = r#"
func @loop(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  t0 = iadd a, b
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, s: i64):
  m = imul s, a
  k = imul m, b
  t1 = iadd k, t0
  t2 = iadd t1, i
  one = iconst.i64 1
  j = iadd i, one
  more = icmp ult j, n
  brif more, block1(j, t2), block2
block2:
  return t2
}
"#;
        let (orig, m, _) = opt(src);
        let f = m.body(m.decls.func_by_name("loop").unwrap()).unwrap();
        let entry = f.entry_block().unwrap();
        assert!(f.block_insts(entry).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })), "{m}");
        for args in [[1, 2, 5], [7, 9, 0], [u64::MAX, 3, 4]] {
            same(&orig, &m, "loop", &args);
        }
    }
}
