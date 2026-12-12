//! Loop vectorizer (`loop_vectorize`).
//!
//! Handles innermost counted loops of the shape left by rustc lowering plus
//! the scalar pipeline (top-tested, the body a chain of blocks):
//!
//! ```text
//! H(p, r, ..):  c = icmp ult p, n ; brif c, B1, E(..)
//! B1:           ... ; brif p <u len, B2, Panic(..)
//! B2:           ... ; jump H(p + 1, r + x, ..)
//! ```
//!
//! * Side exits (bounds checks, invariant tests) join the guard: if the vector iterations could take one, the original loop runs.
//! * `p` is an induction (`p + step`, step a power of two) compared with a
//!   loop-invariant bound (`ult`, `slt` or `ne`). Other header params must be
//!   inductions too, integer reductions (`iadd isub smin smax umin umax` of
//!   the param and a value, the param used nowhere else), boolean
//!   all-zero/any-nonzero reductions (a lane value tested for zero, combined
//!   with `and`/`or` or a select) or unchanged.
//!   Float reductions are never vectorized (no reassociation without
//!   fast-math).
//! * Only what the stores and reductions need is vectorized: unit-stride
//!   loads and stores (address = loop-invariant base + induction * element
//!   size), grouped contiguous tuples of `G` elements when every store
//!   advances by `G * element size` (each tuple becomes one v128 memory op),
//!   lane-wise arithmetic expressible with the vector instructions,
//!   compares feeding selects. Address arithmetic stays scalar (computed for
//!   lane 0, lanes are lane 0 + k * stride). Loop-invariant scalars are
//!   splatted before the vector loop. All vector values have lanes of one
//!   width `W`; `VF = 128 / W`, interleaved by 2 (`UF`) when the body is small.
//!   On x86-64 and wasm32 with SIMD128, load-only loops can widen pairs of
//!   unsigned 32-bit samples for 64-bit reductions, including widening products.
//! * A sum may be wider than what it adds (`r + uext(x)`, `r + sext(x)`,
//!   `x` of `W` bits): each vector of `x` is added to an accumulator of
//!   the sum's lanes by pairwise widening additions (lanes `2k` and `2k + 1`
//!   extended and added, the lane width doubling until it is the sum's).
//!   Which lane of the accumulator an element lands in does not matter to
//!   the sum of them all. Not on wasm32.
//! * A loop that only reduces (no store) is as fast as the dependency chain
//!   through its accumulators allows: at O3 on AArch64 and x86-64 it is
//!   interleaved by 4 when the vector registers allow, and a second vector
//!   loop of one vector per iteration takes what is left before the scalar
//!   loop does.
//!
//! A bottom-tested single-block loop is handled too (`slice::Iter::fold`, so
//! `sum`, `max`, `min`, `for_each` over a slice):
//!
//! ```text
//! B(p, r, ..):  ... ; p' = p + 1 ; c = icmp ne p', n ; brif c, B(p', r + x, ..), E(r + x, ..)
//! ```
//!
//! Its test is on the induction's next value, and its values reach the
//! outside only as arguments of the exit edge, each loop invariant or the
//! next value of a param. It runs at least once, so the block after the
//! vector loop makes the last vector iteration's test itself and leaves
//! without the scalar loop when that was the last one.
//!
//! The loop itself becomes the scalar epilogue. Every entry edge goes to a
//! new guard block that computes the trip count `T` and `K = T & -(VF*UF)`,
//! and checks overlap for ranges whose disjointness is unknown. Accesses
//! with the same address touch the same lane in the same iteration.
//! If `K == 0` or a check fails the original loop runs alone;
//! otherwise the vector loop runs `K` iterations, then a middle block
//! reduces the accumulators and enters the scalar loop with the advanced
//! inductions, which runs the remaining `T - K` iterations (and the exit
//! test).

use forge_ir::analysis::Cfg;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, loc};
use crate::unroll::strip_nonnull;
use crate::util::*;

/// Largest loop body (header + body instructions) considered.
const MAX_BODY: usize = 96;
/// Most runtime overlap checks per loop.
const MAX_CHECKS: usize = 16;
/// Interleave by 2 when at most this many vector instructions per part.
const MAX_VEC_FOR_UF2: usize = 24;
/// Most parts a vector iteration is interleaved by.
const MAX_UF: usize = 4;
/// Vector registers a loop interleaved by [`MAX_UF`] may keep live at once:
/// what x86-64 has without AVX-512 (AArch64 has 32).
const WIDE_UF_REGS: usize = 16;
/// Most blocks in a loop chain (header, body blocks and latch).
const MAX_CHAIN: usize = 16;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let mut changed = false;
    // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) first. The
    // O2 pipeline leaves them alone, and so does its vectorizer.
    let is_select = |i: Inst| matches!(f.inst(i), InstData::Select { .. });
    if cx.level == crate::OptLevel::O3
        && f.layout_insts().any(|(_, i)| is_select(i))
        && chain_loops(f, &Cfg::compute(f)).iter().any(|chain| chain.iter().any(|&x| f.block_insts(x).iter().any(|&i| is_select(i))))
    {
        changed |= crate::run_pass("instcombine", f, cx);
        changed |= crate::run_pass("dce", f, cx);
    }
    let o3 = cx.level == crate::OptLevel::O3;
    let target = Target {
        widen_loads: (cx.decls.x86_64 || cx.decls.wasm_simd()) && o3,
        wide_uf: !f.ptr_32 && o3,
        quick_uf2: cx.decls.x86_64,
    };
    let (vectorized, counted) = vectorize_loops(f, target);
    // A vector loop with a known trip count (`for i in 0..64` over a block)
    // runs a few trips and never its scalar rest: fold its guard and unroll
    // it whole, so the copies into and out of the block's temporaries become
    // straight-line code that SROA and `memcpyopt` take apart.
    if counted && o3 {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("unroll", f, cx);
    }
    changed | vectorized
}

/// What the target makes worthwhile.
#[derive(Copy, Clone)]
struct Target {
    /// Pairs of unsigned 32-bit loads widen to 64-bit lanes (see the module docs).
    widen_loads: bool,
    /// Loops that only reduce are interleaved by [`MAX_UF`].
    wide_uf: bool,
    /// ... except those whose reductions all take one cycle a step
    /// ([`quick_reduction`]), which keep two parts a trip.
    quick_uf2: bool,
}

/// x86-64 adds (or ands, ors, xors) vectors in a cycle: two accumulators
/// keep up with the loads, and on Zen 4 a loop reading 64 bytes a trip
/// streams from L2 13% slower than one reading 32 (`av_for_sum_u32` over
/// 256 KiB), whatever the accumulators. A minimum or maximum without
/// SSE4.1, a product or a float sum waits several cycles for each
/// accumulator and keeps four.
fn quick_reduction(pk: &ParamKind) -> bool {
    match *pk {
        ParamKind::Red { op, .. } => matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor),
        ParamKind::ZeroRed { .. } | ParamKind::Ind { .. } | ParamKind::Same => true,
    }
}

/// `h` runs what is left of a vector loop: an entry edge comes from the block
/// after a SIMD loop, which hands over the value its induction reached as the
/// header's param `iv`. (The fallback of a failed overlap check is the same
/// loop.) After a bottom-tested loop that block ends in the exit test.
pub(crate) fn is_vector_tail(f: &Function, cfg: &Cfg, h: Block, iv: usize) -> bool {
    cfg.preds(h).iter().any(|&mid| {
        let &[v] = cfg.preds(mid) else { return false };
        if v == mid || !cfg.preds(v).contains(&v) {
            return false;
        }
        let dest = match f.terminator(mid).map(|t| *f.inst(t)) {
            Some(InstData::Jump { dest }) => dest,
            Some(InstData::Brif { then_dest, else_dest, .. }) if (then_dest.block == h) != (else_dest.block == h) => {
                if then_dest.block == h { then_dest } else { else_dest }
            }
            _ => return false,
        };
        let from_v = |x: Value| match f.value_def(x) {
            ValueDef::Param(b, _) => b == v,
            ValueDef::Result(i, _) => f.block_insts(v).contains(&i),
            ValueDef::Alias(_) => false,
        };
        f.list(dest.args).get(iv).is_some_and(|&x| from_v(f.resolve(x)))
            && f.block_insts(v).iter().any(|&i| match *f.inst(i) {
                InstData::Load { ty, .. } => ty == Type::V128,
                InstData::Store { value, .. } => f.value_type(value) == Type::V128,
                InstData::VBinary { .. } => true,
                _ => false,
            })
    })
}

pub fn loop_vectorize(f: &mut Function) -> bool {
    vectorize_loops(f, Target { widen_loads: false, wide_uf: false, quick_uf2: false }).0
}

/// Vectorizes what it can; returns whether it did, and whether one of the
/// loops it vectorized has a constant trip count ([`constant_trips`]).
fn vectorize_loops(f: &mut Function, target: Target) -> (bool, bool) {
    let mut cfg = Cfg::compute(f);
    let mut cands = chain_loops(f, &cfg);
    cands.extend(self_loops(f));
    if cands.is_empty() {
        return (false, false);
    }
    let mut changed = false;
    let mut counted = false;
    for chain in cands {
        // A cold loop is not worth a guard and a second copy.
        if chain.iter().any(|b| f.blocks[b.index()].cold) {
            continue;
        }
        let target = Target { widen_loads: target.widen_loads && chain.len() == 2, ..target };
        if let Some(plan) = analyze(f, &cfg, &chain, target) {
            counted |= constant_trips(f, &plan);
            transform(f, &plan);
            changed = true;
            cfg = Cfg::compute(f);
        }
    }
    (changed, counted)
}

/// Whether the plan's loop is entered once, with its induction starting at
/// a constant and compared with a constant bound: its guard then folds to a
/// constant number of vector trips.
fn constant_trips(f: &Function, plan: &Plan) -> bool {
    let [(t, e)] = plan.entries[..] else { return false };
    let start = f.list(edge(f, t, e as usize).args).get(plan.iv).copied();
    start.is_some_and(|v| iconst_of(f, f.resolve(v)).is_some()) && iconst_of(f, f.resolve(plan.bound)).is_some()
}

/// Loops made of a header `H` ending in a `brif` with one edge to `B` and
/// the other leaving the loop, and a body `B` whose only predecessor is `H`
/// and which jumps back to `H`. Found by pattern in one pass (no dominator
/// tree): with `B` reachable only from `H`, `H` dominates `B`, so {H, B} is
/// a natural loop with header `H`, and it contains no other loop.
pub(crate) fn two_block_loops(f: &Function) -> Vec<(Block, Block)> {
    let mut npreds = vec![0u32; f.blocks.len()];
    let mut cands = Vec::new();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
            if let InstData::Jump { dest } = *f.inst(t)
                && dest.block != b
            {
                cands.push((dest.block, b));
            }
        }
    }
    cands.retain(|&(h, b)| {
        npreds[b.index()] == 1
            && match f.terminator(h).map(|t| *f.inst(t)) {
                Some(InstData::Brif { then_dest, else_dest, .. }) => {
                    (then_dest.block == b) != (else_dest.block == b) && then_dest.block != h && else_dest.block != h
                }
                _ => false,
            }
    });
    cands
}

/// The edges of terminator `t` that go to `to`.
fn edges_to(f: &Function, t: Inst, to: Block) -> usize {
    (0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == to).count()
}

/// Innermost loops `[H, B1, .., Bk]`: `Bk` jumps to `H`, each `Bi` has one predecessor, the rest branch once to the next block.
pub(crate) fn chain_loops(f: &Function, cfg: &Cfg) -> Vec<Vec<Block>> {
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut out = Vec::new();
    'latches: for &latch in &f.layout {
        let Some(t) = f.terminator(latch) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        if h == latch {
            continue;
        }
        let mut chain = vec![latch];
        loop {
            let cur = *chain.last().unwrap();
            if chain.len() >= MAX_CHAIN || npreds[cur.index()] != 1 {
                continue 'latches;
            }
            let &[p] = cfg.preds(cur) else { continue 'latches };
            if p == h {
                break;
            }
            if chain.contains(&p) {
                continue 'latches;
            }
            chain.push(p);
        }
        chain.push(h);
        chain.reverse();
        let ok = chain[..chain.len() - 1].iter().enumerate().all(|(k, &b)| {
            let Some(t) = f.terminator(b) else { return false };
            let shape = match f.inst(t) {
                InstData::Brif { .. } => true,
                InstData::Switch { .. } | InstData::Jump { .. } => k > 0,
                _ => false,
            };
            let mut leaves = true;
            f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
            shape && leaves && edges_to(f, t, chain[k + 1]) == 1
        });
        if ok {
            out.push(chain);
        }
    }
    out
}

/// Bottom-tested loops of one block `B`, which ends in a `brif` with one
/// edge back to `B`: each a chain of that block alone.
fn self_loops(f: &Function) -> impl Iterator<Item = Vec<Block>> + '_ {
    f.layout.iter().filter_map(move |&b| {
        let t = f.terminator(b)?;
        (matches!(f.inst(t), InstData::Brif { .. }) && edges_to(f, t, b) == 1).then(|| vec![b])
    })
}

/// What must hold on the hot path at a side exit, for every vector iteration.
#[derive(Clone, PartialEq, Eq, Debug)]
enum SideGuard {
    /// The loop-invariant `v` is nonzero (`want`) or zero.
    Truth { v: Value, want: bool },
    /// The loop-invariant selector `v` is one of `cases`, or none of them when `default`.
    Cases { v: Value, cases: SmallVec<[u64; 4]>, default: bool },
    /// `x cc l` (`l` loop invariant, or 0 when `None`), with `x` growing by `stride` (a power of two) per iteration.
    Range { x: Value, stride: i64, l: Option<Value>, cc: IntCC },
}

/// `v` is computed only by pure instructions of `cond` (the loop blocks after the header), so the guard may compute it early.
fn speculatable(f: &Function, cond: &FxHashMap<Inst, ()>, v: Value, seen: &mut FxHashMap<Value, ()>) -> bool {
    let v = f.resolve(v);
    if seen.insert(v, ()).is_some() {
        return true;
    }
    let ValueDef::Result(i, _) = f.value_def(v) else { return true };
    if !cond.contains_key(&i) {
        return true;
    }
    if !f.inst(i).is_pure() {
        return false;
    }
    let mut ok = true;
    f.for_each_arg(i, |a| ok &= speculatable(f, cond, a, seen));
    ok
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ZeroRedKind {
    /// `p' = band(p, icmp eq val, 0)`: `fin = band(p0, all_zero)`
    AllZeroAnd,
    /// `p' = select(icmp eq val, 0, p, 0)` (or `select(icmp ne val, 0, 0, p)`): `fin = select(all_zero, p0, 0)`
    AllZeroSelect,
    /// `p' = bor(p, icmp ne val, 0)`: `fin = bor(p0, any_nz)`
    AnyNonZeroOr,
    /// `p' = select(icmp ne val, 0, 1, p)` (or `select(icmp eq val, 0, p, 1)`): `fin = select(any_nz, 1, p0)`
    AnyNonZeroSelect,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ParamKind {
    /// `p' = p + step`.
    Ind { step: i64 },
    /// `r' = op(r, x)` (`isub`: r on the left); `upd` is `r'`.
    Red { op: BinaryOp, upd: Value, x: Value },
    /// Boolean all-zero / any-nonzero reduction over a vector lane value `val`.
    ZeroRed { kind: ZeroRedKind, upd: Value, val: Value },
    /// Not changed by the loop.
    Same,
}

/// Matches unsigned saturating subtraction `lhs.saturating_sub(rhs)` in its
/// lowered IR forms:
/// * `(val, of) = overflow.usub lhs, rhs; select of, 0, val`
/// * `select (lhs >=u rhs / lhs >u rhs), (lhs - rhs), 0`
/// * `select (lhs <u rhs / lhs <=u rhs), 0, (lhs - rhs)`
/// * `select (lhs != 0), (lhs - 1), 0|lhs` (and inverted `lhs == 0`)
fn match_usub_sat(f: &Function, cond: Value, a: Value, b: Value) -> Option<(Value, Value)> {
    let cond = f.resolve(cond);
    let (a, b) = (f.resolve(a), f.resolve(b));
    let ty = f.value_type(a);
    if !ty.is_int() || VecShape::from_lane(ty).is_none() || f.value_type(b) != ty {
        return None;
    }
    // Form 1: `(val, of) = overflow.usub lhs, rhs; select of, 0, val`
    if let ValueDef::Result(ov, 1) = f.value_def(cond)
        && let InstData::Overflow { op: OverflowOp::Usub, args: [lhs, rhs] } = *f.inst(ov)
        && iconst_of(f, a).is_some_and(|(_, k)| k == 0)
        && b == f.resolve(f.result(ov, 0))
    {
        return Some((f.resolve(lhs), f.resolve(rhs)));
    }
    // Form 2: `icmp` selecting between `lhs - rhs` and `0` (or `lhs` when `rhs == 1`).
    let InstData::Icmp { cc, args: [cx, cy] } = *f.value_inst_data(cond)? else { return None };
    let (cx, cy) = (f.resolve(cx), f.resolve(cy));
    if f.value_type(cx) != ty {
        return None;
    }
    for (sub_arm, zero_arm, eff_cc) in [(a, b, cc), (b, a, cc.inverse())] {
        let Some(&InstData::Binary { op: BinaryOp::Isub, args: [lhs, rhs] }) = f.value_inst_data(sub_arm) else {
            continue;
        };
        let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
        let zero_is_const0 = iconst_of(f, zero_arm).is_some_and(|(_, k)| k == 0);
        if zero_is_const0
            && ((cx == lhs && cy == rhs && matches!(eff_cc, IntCC::Uge | IntCC::Ugt))
                || (cx == rhs && cy == lhs && matches!(eff_cc, IntCC::Ule | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
        if (zero_is_const0 || zero_arm == lhs)
            && iconst_of(f, rhs).is_some_and(|(_, k)| k == 1)
            && ((cx == lhs && iconst_of(f, cy).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ugt))
                || (cy == lhs && iconst_of(f, cx).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
    }
    None
}

/// Matches a boolean all-zero / any-nonzero reduction update on header param `p`:
/// * `band(p, icmp eq val, 0)` -> `AllZeroAnd`
/// * `select(icmp eq val, 0, p, 0)` / `select(icmp ne val, 0, 0, p)` / `select(val, 0, p)` -> `AllZeroSelect`
/// * `bor(p, icmp ne val, 0)` -> `AnyNonZeroOr`
/// * `select(icmp ne val, 0, 1, p)` / `select(icmp eq val, 0, p, 1)` / `select(val, 1, p)` -> `AnyNonZeroSelect`
fn match_zero_red(f: &Function, p: Value, upd: Value) -> Option<(ZeroRedKind, Value)> {
    let is_zero_cmp = |v: Value| -> Option<(Value, bool)> {
        let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(v))? else { return None };
        if !matches!(cc, IntCC::Eq | IntCC::Ne) {
            return None;
        }
        let (x, y) = (f.resolve(x), f.resolve(y));
        let val = if iconst_of(f, y).is_some_and(|(_, k)| k == 0) {
            x
        } else if iconst_of(f, x).is_some_and(|(_, k)| k == 0) {
            y
        } else {
            return None;
        };
        let vt = f.value_type(val);
        (vt.is_int() && VecShape::from_lane(vt).is_some()).then_some((val, cc == IntCC::Eq))
    };
    let pt = f.value_type(p);
    match *f.value_inst_data(upd)? {
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            is_eq.then_some((ZeroRedKind::AllZeroAnd, val))
        }
        InstData::Binary { op: BinaryOp::Bor, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            (!is_eq).then_some((ZeroRedKind::AnyNonZeroOr, val))
        }
        InstData::Select { cond, args: [t_arm, f_arm] } => {
            let (cond, t_arm, f_arm) = (f.resolve(cond), f.resolve(t_arm), f.resolve(f_arm));
            if let Some((val, is_eq)) = is_zero_cmp(cond) {
                let (on_zero, on_nz) = if is_eq { (t_arm, f_arm) } else { (f_arm, t_arm) };
                if on_zero == p {
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, val));
                    }
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, val));
                    }
                }
            } else if f_arm == p {
                let vt = f.value_type(cond);
                if vt.is_int() && VecShape::from_lane(vt).is_some() {
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, cond));
                    }
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, cond));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    /// Scalar computed for lane 0; lane `k` = lane 0 + k * stride. `hoist`:
    /// depends only on loop-invariant values (computable before the loop).
    Uni { stride: i64, hoist: bool },
    /// Lane-wise vector value.
    Vec,
    /// Two contiguous i32 loads packed into the low half of a vector.
    PackedDwords,
    /// Lane mask (result of a compare), only used as a select condition.
    Mask,
}

type TupleVals = SmallVec<[Value; 4]>;

#[derive(Clone, Debug)]
enum GroupExpr {
    /// Loop-invariant scalar tuple `[v_0, ..., v_{G-1}]`, packed once in `vph`.
    Inv(TupleVals),
    /// Contiguous `G`-element load starting at `inst0`, with `MemFlags`
    /// intersected across all lanes of the group.
    Load { inst0: Inst, flags: MemFlags },
    /// Lane-wise binary op on two grouped expressions.
    Binary { op: BinaryOp, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise unary op (or bitcast/nonnull passthrough).
    Unary { op: UnaryOp, shape: VecShape, arg: usize },
    /// Lane-wise integer compare feeding a select.
    Icmp { cc: IntCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise float compare feeding a select.
    Fcmp { cc: FloatCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise select on a grouped compare mask.
    Select { cond: usize, a: usize, b: usize },
}

struct GroupStore {
    inst0: Inst,
    flags: MemFlags,
    val: usize,
}

struct GroupPlan {
    exprs: Vec<GroupExpr>,
    stores: Vec<GroupStore>,
}

struct Plan {
    h: Block,
    /// Outside edges entering the header.
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    /// Index of the exit induction param, the bound, and the stay condition
    /// `p cc n` (`Ult`, `Slt` or `Ne`).
    iv: usize,
    bound: Value,
    cc: IntCC,
    kinds: FxHashMap<Value, Kind>,
    /// Loop instructions (header then body, terminators excluded).
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    /// Pairs of accesses `(store, other)` needing a runtime disjointness check.
    checks: Vec<(Inst, Inst)>,
    w: u32,
    /// Elements per scalar iteration (1 = unit stride; power of two > 1 = grouped contiguous stride `group * w/8`).
    group: u32,
    uf: u32,
    /// Reversed loads (see `Analyzer::rev`).
    rev: Vec<Inst>,
    /// Side exits the vector iterations must not take.
    guards: Vec<SideGuard>,
    /// Present iff `group > 1`.
    grouped: Option<GroupPlan>,
    /// The exit of a bottom-tested loop and its edge's arguments.
    exit: Option<(Block, SmallVec<[ExitArg; 4]>)>,
    /// By header param: the sum is wider than what it adds (see [`Widen`]).
    widen: Vec<Option<Widen>>,
}

/// A sum of extended values, `r' = r + ext(src)` (or `r - ext(src)`): the
/// vector loop adds each vector of `src` to an accumulator of `r`'s lanes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
struct Widen {
    src: Value,
    signed: bool,
}

/// The value a sum extends, if the reduction `r op x` is a sum that is wider
/// than what it adds.
fn widening(f: &Function, op: BinaryOp, x: Value, sum: Type) -> Option<Widen> {
    if !matches!(op, BinaryOp::Iadd | BinaryOp::Isub) {
        return None;
    }
    let &InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = f.value_inst_data(f.resolve(x))? else { return None };
    let src = f.resolve(arg);
    let from = f.value_type(src);
    // A compare is a lane mask, counted by the same-width path.
    let narrower = matches!(from, Type::I8 | Type::I16 | Type::I32) && matches!(sum, Type::I16 | Type::I32 | Type::I64) && from.bits() < sum.bits();
    let mask = matches!(f.value_inst_data(src), Some(InstData::Icmp { .. } | InstData::Fcmp { .. }));
    (narrower && !mask).then_some(Widen { src, signed: ext == UnaryOp::Sext })
}

/// An argument of the exit edge of a bottom-tested loop.
#[derive(Copy, Clone, Debug)]
enum ExitArg {
    /// A value from outside the loop.
    Inv(Value),
    /// What the header param of this index is in the next iteration.
    Next(usize),
}

impl Plan {
    /// Scalar iterations per single `v128` vector.
    fn vf(&self) -> u32 {
        (128 / self.w) / self.group
    }
}

struct Analyzer<'a> {
    f: &'a Function,
    h: Block,
    in_loop: FxHashMap<Inst, ()>,
    params: &'a [ParamKind],
    kinds: FxHashMap<Value, Kind>,
    w: Option<u32>,
    nvec: usize,
    widen_loads: bool,
    /// Loads walking down (stride `-W/8`): vector-loaded below lane 0's
    /// address and lane-reversed.
    rev: Vec<Inst>,
    /// Scalars used as vector operands: each is a splat (or a constant) in a register.
    splats: SmallVec<[Value; 4]>,
}

impl Analyzer<'_> {
    fn set_width(&mut self, ty: Type) -> Option<()> {
        if !(ty.is_int() || ty.is_float()) || ty.bits() > 64 {
            return None;
        }
        match self.w {
            None => self.w = Some(ty.bits()),
            Some(w) if w == ty.bits() => {}
            _ => return None,
        }
        Some(())
    }

    fn shape(ty: Type) -> Option<VecShape> {
        VecShape::from_lane(ty)
    }

    /// Classifies `v` (memoized). `None` = cannot vectorize.
    fn cls(&mut self, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let v = f.resolve(v);
        if let Some(&k) = self.kinds.get(&v) {
            return Some(k);
        }
        if depth > 64 {
            return None;
        }
        let k = match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == self.h => match self.params[i as usize] {
                ParamKind::Ind { step } => Kind::Uni { stride: step, hoist: false },
                ParamKind::Same => Kind::Uni { stride: 0, hoist: true },
                ParamKind::Red { .. } | ParamKind::ZeroRed { .. } => return None,
            },
            ValueDef::Param(..) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, _) if !self.in_loop.contains_key(&i) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, r) => {
                if r != 0 {
                    return None;
                }
                self.cls_inst(i, v, depth)?
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        if matches!(k, Kind::Vec | Kind::PackedDwords) {
            self.nvec += 1;
        }
        self.kinds.insert(v, k);
        Some(k)
    }

    /// The vector form of operand `v` can be produced (vector value, or a
    /// scalar of lane width `W` to splat).
    fn vec_operand(&mut self, v: Value, depth: u32) -> Option<()> {
        match self.cls(v, depth + 1)? {
            Kind::Vec => Some(()),
            Kind::Mask | Kind::PackedDwords => None,
            Kind::Uni { stride, .. } => {
                let ty = self.f.value_type(v);
                self.set_width(ty)?;
                if stride != 0 && !ty.is_int() {
                    return None;
                }
                let v = self.f.resolve(v);
                if !self.splats.contains(&v) {
                    self.splats.push(v);
                }
                Some(())
            }
        }
    }

    fn cls_inst(&mut self, i: Inst, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let ty = f.value_type(v);
        let uni = |s: Option<i64>, h: bool| s.map(|stride| Kind::Uni { stride, hoist: h });
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } => Some(Kind::Uni { stride: 0, hoist: true }),
            InstData::Binary { op, args: [a, b] } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (Kind::Uni { stride: sa, hoist: ha }, Kind::Uni { stride: sb, hoist: hb }) = (ka, kb) {
                    let both0 = sa == 0 && sb == 0;
                    let s = if both0 {
                        Some(0)
                    } else if !ty.is_int() {
                        None
                    } else {
                        let c = |x: Value| iconst_of(f, x).map(|(_, k)| sext(f.value_type(x), k) as i64);
                        match op {
                            BinaryOp::Iadd => sa.checked_add(sb),
                            BinaryOp::Isub => sa.checked_sub(sb),
                            BinaryOp::Imul => match (c(a), c(b)) {
                                (_, Some(k)) => sa.checked_mul(k),
                                (Some(k), _) => sb.checked_mul(k),
                                _ => None,
                            },
                            BinaryOp::Ishl if sb == 0 => match c(b) {
                                Some(k) if (0..32).contains(&(k % ty.bits() as i64)) => {
                                    sa.checked_mul(1i64 << (k % ty.bits() as i64))
                                }
                                _ => None,
                            },
                            _ => None,
                        }
                    };
                    if let Some(k) = uni(s, ha && hb) {
                        return Some(k);
                    }
                }
                // Lane-wise vector op.
                let shape = Self::shape(ty)?;
                if !(self.widen_loads && op == BinaryOp::Imul && ty == Type::I64 && unsigned_dword(f, a) && unsigned_dword(f, b)) {
                    vbinary_ok(op, shape)?;
                }
                self.set_width(ty)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Vec)
            }
            InstData::Unary { op, ty: rt, arg } => {
                let ka = self.cls(arg, depth + 1)?;
                if op == UnaryOp::Uext && rt == Type::I64 && self.widen_loads && self.w == Some(64)
                    && matches!(ka, Kind::PackedDwords | Kind::Mask)
                {
                    return Some(Kind::Vec);
                }
                if let Kind::Uni { stride, hoist } = ka {
                    let s = match op {
                        _ if stride == 0 => Some(0),
                        UnaryOp::Ineg | UnaryOp::Bnot => stride.checked_neg(),
                        UnaryOp::NonNull => Some(stride),
                        _ => None,
                    };
                    if let Some(k) = uni(s, hoist) {
                        return Some(k);
                    }
                }
                let from = f.value_type(arg);
                match op {
                    UnaryOp::NonNull => {}
                    UnaryOp::Bitcast if from.bits() == rt.bits() && rt.bits() <= 64 => {}
                    _ => {
                        vunary_shape(op, from, rt)?;
                    }
                }
                self.set_width(rt)?;
                self.vec_operand(arg, depth)?;
                Some(Kind::Vec)
            }
            InstData::Icmp { args: [a, b], .. } | InstData::Fcmp { args: [a, b], .. } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (Kind::Uni { stride: 0, hoist: ha }, Kind::Uni { stride: 0, hoist: hb }) = (ka, kb) {
                    return Some(Kind::Uni { stride: 0, hoist: ha && hb });
                }
                let ot = f.value_type(a);
                Self::shape(ot)?;
                self.set_width(ot)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Mask)
            }
            InstData::Select { cond, args: [a, b] } => {
                if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                    let kl = self.cls(lhs, depth + 1)?;
                    let kr = self.cls(rhs, depth + 1)?;
                    if let (Kind::Uni { stride: 0, hoist: hl }, Kind::Uni { stride: 0, hoist: hr }) = (kl, kr) {
                        return Some(Kind::Uni { stride: 0, hoist: hl && hr });
                    }
                    Self::shape(ty)?;
                    self.set_width(ty)?;
                    self.vec_operand(lhs, depth)?;
                    self.vec_operand(rhs, depth)?;
                    return Some(Kind::Vec);
                }
                let kc = self.cls(cond, depth + 1)?;
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                match (kc, ka, kb) {
                    (Kind::Uni { stride: 0, hoist: h0 }, Kind::Uni { stride: 0, hoist: h1 }, Kind::Uni { stride: 0, hoist: h2 }) => {
                        Some(Kind::Uni { stride: 0, hoist: h0 && h1 && h2 })
                    }
                    (Kind::Mask, ..) => {
                        Self::shape(ty)?;
                        self.set_width(ty)?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    _ => None,
                }
            }
            InstData::Load { ty: lt, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                Self::shape(lt)?;
                let addr = self.cls(addr, depth + 1)?;
                if self.widen_loads && self.w == Some(64) && lt == Type::I32 {
                    return (matches!(addr, Kind::Uni { stride: 4, .. }) && offset.checked_add(8).is_some()).then_some(Kind::PackedDwords);
                }
                match addr {
                    Kind::Uni { stride, .. } if stride == lt.bytes() as i64 => {}
                    Kind::Uni { stride, .. } if stride == -(lt.bytes() as i64) && lt.bits() >= 32 => self.rev.push(i),
                    _ => return None,
                }
                self.set_width(lt)?;
                Some(Kind::Vec)
            }
            _ => None,
        }
    }
}

fn unsigned_dword(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, value)| value <= u128::from(u32::MAX))
        || matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.value_type(*arg) == Type::I32)
}

fn vector_intcc(f: &Function, cc: IntCC, args: [Value; 2]) -> IntCC {
    // Both dwords have a clear sign bit after widening to i64.
    if f.ptr_32 && f.value_type(args[0]) == Type::I64 && args.iter().all(|&v| unsigned_dword(f, v)) {
        match cc {
            IntCC::Ult => IntCC::Slt,
            IntCC::Ule => IntCC::Sle,
            IntCC::Ugt => IntCC::Sgt,
            IntCC::Uge => IntCC::Sge,
            _ => cc,
        }
    } else {
        cc
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            // No 64-bit lane multiply on NEON.
            Imul => shape != VecShape::I64x2,
            Iadd | Isub | Band | Bor | Bxor | Ishl | Ushr | Sshr | Smin | Smax | Umin | Umax => true,
            _ => false,
        }
    };
    ok.then_some(())
}

/// Whether `forge-wasm` lowers this SIMD op to SIMD128. The vectorizers
/// emit only these on wasm32 (`ptr_32`): the backend rejects the rest
/// (lane shifts, `i8x16` multiply, `i64x2` min/max and unsigned compares,
/// `copysign`, `round`, 64-bit int/float conversions, unordered compares,
/// and horizontal reductions other than sums). Non-SIMD-op data is `true`.
pub fn wasm_simd_ok(d: &InstData) -> bool {
    use VecShape::*;
    match *d {
        InstData::VBinary { op, shape, .. } => {
            use BinaryOp::*;
            match op {
                Band | Bor | Bxor => true,
                Swizzle => shape == I8x16,
                Iadd | Isub => !shape.is_float(),
                Imul => matches!(shape, I16x8 | I32x4 | I64x2),
                Smin | Smax | Umin | Umax => matches!(shape, I8x16 | I16x8 | I32x4),
                Sqrdmulh => shape == I16x8,
                Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax => shape.is_float(),
                _ => false,
            }
        }
        InstData::VUnary { op, shape, .. } => {
            use UnaryOp::*;
            match op {
                Bnot => true,
                Ineg => !shape.is_float(),
                Popcnt => shape == I8x16,
                Fabs | Fneg | Sqrt | Ceil | Floor | FTrunc | Nearest => shape.is_float(),
                SToF | UToF => shape == F32x4,
                FToSSat | FToUSat => shape == I32x4,
                _ => false,
            }
        }
        InstData::VIcmp { cc, shape, .. } => {
            !shape.is_float() && (shape != I64x2 || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
        }
        InstData::VFcmp { cc, shape, .. } => {
            shape.is_float() && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
        }
        InstData::VReduce { op, shape, .. } => match op {
            BinaryOp::Iadd => !shape.is_float(),
            BinaryOp::Fadd => shape.is_float(),
            _ => false,
        },
        _ => true,
    }
}

/// The vector op `emit_vec_inst` makes of the scalar body instruction `d`
/// (operands left invalid): for [`wasm_simd_ok`].
fn vector_form(f: &Function, d: &InstData, ty: Type) -> Option<InstData> {
    let z = Value::INVALID;
    let shape_of = |t: Type| VecShape::from_lane(t);
    Some(match *d {
        InstData::Binary { op, .. } => InstData::VBinary { op, shape: shape_of(ty)?, args: [z, z] },
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => return None,
        InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: shape_of(rt)?, arg: z },
        InstData::Icmp { cc, args } => InstData::VIcmp { cc: vector_intcc(f, cc, args), shape: shape_of(f.value_type(args[0]))?, args: [z, z] },
        InstData::Fcmp { cc, args: [a, _] } => InstData::VFcmp { cc, shape: shape_of(f.value_type(a))?, args: [z, z] },
        InstData::Select { cond, args: [a, b] } if match_usub_sat(f, cond, a, b).is_some() => {
            InstData::VBinary { op: BinaryOp::Umax, shape: shape_of(ty)?, args: [z, z] }
        }
        _ => return None,
    })
}

/// On wasm32, every vector op the plan would emit lowers to SIMD128.
fn wasm_plan_ok(f: &Function, plan: &Plan) -> bool {
    if let Some(gp) = &plan.grouped {
        let z = Value::INVALID;
        return gp.exprs.iter().all(|e| match *e {
            GroupExpr::Inv(_) | GroupExpr::Load { .. } | GroupExpr::Select { .. } => true,
            GroupExpr::Binary { op, shape, .. } => wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] }),
            GroupExpr::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => true,
            GroupExpr::Unary { op, shape, .. } => wasm_simd_ok(&InstData::VUnary { op, shape, arg: z }),
            GroupExpr::Icmp { cc, shape, .. } => wasm_simd_ok(&InstData::VIcmp { cc, shape, args: [z, z] }),
            GroupExpr::Fcmp { cc, shape, .. } => wasm_simd_ok(&InstData::VFcmp { cc, shape, args: [z, z] }),
        });
    }
    let body_ok = plan.kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        if let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(i)
            && matches!(plan.kinds.get(&f.resolve(arg)), Some(Kind::Mask | Kind::PackedDwords))
        {
            return true;
        }
        vector_form(f, f.inst(i), f.value_type(v)).is_none_or(|d| wasm_simd_ok(&d))
    });
    body_ok
        && plan.params.iter().all(|pk| match *pk {
            ParamKind::Red { op, upd, .. } => {
                let Some(shape) = VecShape::from_lane(f.value_type(upd)) else { return false };
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let z = Value::INVALID;
                wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VBinary { op: comb, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VReduce { op: comb, shape, arg: z })
            }
            ParamKind::ZeroRed { .. } => false,
            _ => true,
        })
}

/// Result shape of a lane-wise unary op from `from` to `to` lanes.
pub(crate) fn vunary_shape(op: UnaryOp, from: Type, to: Type) -> Option<VecShape> {
    use UnaryOp::*;
    let shape = VecShape::from_lane(to)?;
    let ok = match op {
        Ineg | Bnot => from == to && to.is_int(),
        Popcnt => from == to && to == Type::I8,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from == to && to.is_float(),
        SToF | UToF => from.is_int() && to.is_float() && from.bits() == to.bits(),
        FToSSat | FToUSat => from.is_float() && to.is_int() && from.bits() == to.bits(),
        _ => false,
    };
    ok.then_some(shape)
}

/// Where an address comes from, for the elision of an overlap check.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Root {
    /// Not reached yet (optimistic).
    Top,
    /// Nothing it is computed from is a `noalias` param.
    Plain,
    /// This `noalias` param on every path, plus plain offsets.
    Param(u32),
    Mixed,
}

impl Root {
    pub(crate) fn proven(self) -> bool {
        matches!(self, Root::Plain | Root::Param(_))
    }

    fn join(self, o: Root) -> Root {
        match (self, o) {
            (Root::Top, r) | (r, Root::Top) => r,
            (a, b) if a == b => a,
            _ => Root::Mixed,
        }
    }
}

/// The [`Root`] of every value, at the fixpoint over all edges.
///
/// `AliasInfo` bounds its rounds and does not carry what its last one finds
/// to dependent values: a pointer handed along by loop params may keep the
/// root of its first source. Wherever this analysis says `Plain` or
/// `Param(i)`, the root in `AliasInfo` is none, `i` or mixed, never another
/// param, so its answer can be trusted. `None`: no fixpoint within the
/// budget.
pub(crate) fn noalias_roots(f: &Function, cfg: &Cfg) -> Option<Vec<Root>> {
    const MAX_ROUNDS: usize = 64;
    let entry = f.entry_block()?;
    let rpo = forge_ir::analysis::reverse_postorder(f, cfg);
    let mut root = vec![Root::Top; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate() {
        root[p.index()] = if f.noalias_args.contains(&(k as u32)) { Root::Param(k as u32) } else { Root::Plain };
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for &b in &rpo {
            for &i in f.block_insts(b) {
                if f.num_results(i) == 0 {
                    continue;
                }
                let get = |v: Value| root[f.resolve(v).index()];
                let r = match *f.inst(i) {
                    // What memory holds is covered by the capture of params.
                    InstData::Load { .. } | InstData::AtomicLoad { .. } | InstData::Icmp { .. } | InstData::Fcmp { .. } => Root::Plain,
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => get(arg),
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (Root::Plain, r) | (r, Root::Plain) => r,
                        _ => Root::Mixed,
                    },
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (r, Root::Plain) => r,
                        // Two addresses in one param's object are a plain
                        // distance apart.
                        (Root::Param(a), Root::Param(b)) if a == b => Root::Plain,
                        // Any other pointer difference: added to one
                        // pointer it may give one into the other object.
                        _ => Root::Mixed,
                    },
                    InstData::Select { args: [x, y], .. } => get(x).join(get(y)),
                    _ => {
                        let mut r = Root::Plain;
                        f.for_each_arg(i, |v| {
                            r = match (r, get(v)) {
                                (Root::Mixed, _) | (_, Root::Mixed | Root::Param(_)) => Root::Mixed,
                                (Root::Top, _) | (_, Root::Top) => Root::Top,
                                _ => Root::Plain,
                            }
                        });
                        r
                    }
                };
                for v in f.inst_results(i) {
                    changed |= root[v.index()] != r;
                    root[v.index()] = r;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let args = f.list(bc.args);
                for (k, &p) in f.block_params(bc.block).iter().enumerate() {
                    let a = args.get(k).map_or(Root::Mixed, |&a| root[f.resolve(a).index()]);
                    let r = root[p.index()].join(a);
                    changed |= root[p.index()] != r;
                    root[p.index()] = r;
                }
            }
        }
        if !changed {
            return Some(root);
        }
    }
    None
}

/// A [`SideGuard::Range`] if the guard can bound `x` over the vector iterations.
fn range(f: &Function, x: Value, stride: i64, l: Option<Value>, cc: IntCC) -> Option<SideGuard> {
    let bits = f.value_type(x).bits();
    let ok = stride > 0 && (stride as u64).is_power_of_two() && (stride as u64) < 1u64 << (bits - 1).min(62);
    (ok && cc != IntCC::Eq).then(|| SideGuard::Range { x: f.resolve(x), stride, l: l.map(|l| f.resolve(l)), cc })
}

/// The guard keeping the side exit `t` (whose hot edge goes to `next`) off the vector iterations, if one can be computed before the loop.
fn side_guard(f: &Function, an: &mut Analyzer, t: Inst, next: Block) -> Option<SideGuard> {
    let invariant = |k: Kind| matches!(k, Kind::Uni { stride: 0, .. });
    match *f.inst(t) {
        InstData::Switch { arg, table } => {
            if !invariant(an.cls(arg, 0)?) {
                return None;
            }
            let sw = &f.switches[table.index()];
            let all: SmallVec<[u64; 4]> = sw.cases.iter().map(|&(k, _)| k).collect();
            if sw.default.block == next {
                return Some(SideGuard::Cases { v: f.resolve(arg), cases: all, default: true });
            }
            let at = sw.cases.iter().position(|(_, bc)| bc.block == next)?;
            // Of equal case values the first wins.
            if all[..at].contains(&all[at]) {
                return None;
            }
            Some(SideGuard::Cases { v: f.resolve(arg), cases: SmallVec::from_slice(&[all[at]]), default: false })
        }
        InstData::Brif { cond, then_dest, .. } => {
            let want = then_dest.block == next;
            let cond = f.resolve(cond);
            if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) {
                let cc = if want { cc } else { cc.inverse() };
                let (ka, kb) = (an.cls(a, 0)?, an.cls(b, 0)?);
                return match (ka, kb) {
                    _ if invariant(ka) && invariant(kb) => Some(SideGuard::Truth { v: cond, want }),
                    (Kind::Uni { stride, .. }, _) if invariant(kb) => range(f, a, stride, Some(b), cc),
                    (_, Kind::Uni { stride, .. }) if invariant(ka) => range(f, b, stride, Some(a), cc.swap()),
                    _ => None,
                };
            }
            // A branch on the value itself: on a strided one (a pointer iterator's `Option`), `x != 0`.
            match an.cls(cond, 0)? {
                k if invariant(k) => Some(SideGuard::Truth { v: cond, want }),
                Kind::Uni { stride, .. } => range(f, cond, stride, None, if want { IntCC::Ne } else { IntCC::Eq }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Symbolic atom for [`const_addr_diff`].
#[derive(Copy, Clone, PartialEq, Eq)]
enum AddrAtom {
    Slot(StackSlot),
    Sym(Symbol),
    Tls(DataId),
    Val(Value),
}

/// Constant byte difference `(addr_a + off_a) - (addr_s + off_s)` modulo
/// pointer width (signed), if both addresses reduce to the same linear
/// combination of base/index terms.
///
/// When `header_entry` is provided, remaining loop-header parameters are
/// substituted with their entry values, so the returned difference holds at
/// iteration 0. Callers may treat that as invariant across all iterations only
/// when both accesses advance by the exact same per-iteration byte stride
/// (guaranteed in `analyze`, where every classified access has unit element
/// stride `±w/8` and `rev.contains(&s) == rev.contains(&a)`).
pub(crate) fn const_addr_diff(
    f: &Function,
    addr_s: Value,
    off_s: i32,
    addr_a: Value,
    off_a: i32,
    header_entry: Option<(Block, &[Value])>,
) -> Option<i64> {
    let pt = f.ptr_ty();
    let ptr_32 = f.ptr_32;
    let norm = |x: i64| if ptr_32 { i64::from(x as i32) } else { x };

    let mut terms: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
    let mut diff = norm(i64::from(off_a).wrapping_sub(i64::from(off_s)));

    let add_atom = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, atom: AddrAtom, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        if let Some(pos) = terms.iter().position(|&(a, _)| a == atom) {
            let next = norm(terms[pos].1.wrapping_add(coeff));
            if next == 0 {
                terms.swap_remove(pos);
            } else {
                terms[pos].1 = next;
            }
        } else {
            terms.push((atom, coeff));
        }
    };

    // Peel `nonnull`, constant `iadd`/`isub`, and stack/symbol/tls roots so
    // shared subexpressions cancel before deeper linear expansion.
    let add_peeled = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, diff: &mut i64, v: Value, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        let mut cur = f.resolve(v);
        let mut off = 0i64;
        for _ in 0..32 {
            if f.value_type(cur) != pt {
                break;
            }
            match f.value_inst_data(cur) {
                Some(&InstData::Iconst { .. }) => {
                    if let Some(k) = iconst_sext(f, cur) {
                        off = off.wrapping_add(k);
                        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                        return;
                    }
                    break;
                }
                Some(&InstData::StackAddr { slot, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Slot(slot), coeff);
                    return;
                }
                Some(&InstData::SymbolAddr { sym, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Sym(sym), coeff);
                    return;
                }
                Some(&InstData::TlsAddr { data }) => {
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Tls(data), coeff);
                    return;
                }
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => cur = f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_add(k);
                        cur = x;
                    } else if let Some(k) = iconst_sext(f, x) {
                        off = off.wrapping_add(k);
                        cur = y;
                    } else {
                        break;
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_sub(k);
                        cur = x;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
        add_atom(terms, AddrAtom::Val(cur), coeff);
    };

    add_peeled(&mut terms, &mut diff, addr_a, 1);
    add_peeled(&mut terms, &mut diff, addr_s, -1);

    // Expand linear arithmetic level-by-level so identical subtrees cancel
    // immediately without being expanded.
    const MAX_ROUNDS: usize = 8;
    const MAX_TERMS: usize = 16;
    let mut expanded_header = false;
    for _ in 0..MAX_ROUNDS {
        if terms.is_empty() {
            return Some(diff);
        }
        if terms.len() > MAX_TERMS {
            return None;
        }
        let mut next: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
        let mut progress = false;
        for &(atom, coeff) in &terms {
            let AddrAtom::Val(v) = atom else {
                add_atom(&mut next, atom, coeff);
                continue;
            };
            if f.value_type(v) == pt {
                match f.value_inst_data(v) {
                    Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff);
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some(k) = iconst_sext(f, y) {
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                        if let Some(k) = iconst_sext(f, x) {
                            add_peeled(&mut next, &mut diff, y, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some((_, k)) = iconst_of(f, y) {
                            let amt = (k as u32) & (pt.bits() - 1);
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(1i64.wrapping_shl(amt)));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Unary { op: UnaryOp::Ineg, arg, .. }) => {
                        add_peeled(&mut next, &mut diff, arg, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    _ => {}
                }
            }
            add_atom(&mut next, atom, coeff);
        }
        if !progress {
            if !expanded_header
                && let Some((h, entry_args)) = header_entry
            {
                // Fall back to iteration-0 values of header params (handles
                // separate pointer inductions derived from the same base).
                expanded_header = true;
                let mut subst: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
                for &(atom, coeff) in &next {
                    if let AddrAtom::Val(v) = atom
                        && let ValueDef::Param(pb, idx) = f.value_def(v)
                        && pb == h
                        && let Some(&init) = entry_args.get(idx as usize)
                    {
                        add_peeled(&mut subst, &mut diff, init, coeff);
                        progress = true;
                    } else {
                        add_atom(&mut subst, atom, coeff);
                    }
                }
                next = subst;
            }
            if !progress {
                break;
            }
        }
        terms = next;
    }

    terms.is_empty().then_some(diff)
}

fn analyze(f: &Function, cfg: &Cfg, chain: &[Block], target: Target) -> Option<Plan> {
    let Target { widen_loads, wide_uf, quick_uf2 } = target;
    let (&h, &b) = (chain.first()?, chain.last()?);
    if chain.len() > MAX_CHAIN {
        return None;
    }
    // One block: bottom-tested, its `brif` is the latch and the exit.
    let bottom = chain.len() == 1;
    for (k, &x) in chain.iter().enumerate().skip(1) {
        if x == h || !f.blocks[x.index()].params.is_empty() || cfg.preds(x) != [chain[k - 1]] {
            return None;
        }
    }
    let nb: usize = chain.iter().map(|&x| f.block_insts(x).len()).sum();
    if nb > MAX_BODY {
        return None;
    }
    // Exit: H's brif, one edge to the next block (to H itself when bottom-tested).
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let next = if bottom { h } else { chain[1] };
    let stay_then = match (then_dest.block == next, else_dest.block == next) {
        (true, false) => true,
        (false, true) => false,
        _ => return None,
    };
    let (stay, leave) = if stay_then { (then_dest, else_dest) } else { (else_dest, then_dest) };
    let exit = leave.block;
    if chain.contains(&exit) {
        return None;
    }
    // Latch: the last block jumps to H.
    let latch = if bottom {
        stay
    } else {
        let InstData::Jump { dest } = *f.inst(f.terminator(b)?) else { return None };
        if dest.block != h || !stay.args.is_empty() {
            return None;
        }
        dest
    };
    // Side exits: one edge to the next block, the others leave the chain.
    let mut sides: SmallVec<[(Inst, Block); 8]> = SmallVec::new();
    for k in 1..chain.len() - 1 {
        let t = f.terminator(chain[k])?;
        let branch = matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. } | InstData::Jump { .. });
        if !branch || edges_to(f, t, chain[k + 1]) != 1 {
            return None;
        }
        let mut leaves = true;
        f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
        if !leaves {
            return None;
        }
        if !matches!(f.inst(t), InstData::Jump { .. }) {
            sides.push((t, chain[k + 1]));
        }
    }
    // Entry edges.
    let mut entries: Vec<(Inst, u32)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entries.push((t, e as u32));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    let mut in_loop: FxHashMap<Inst, ()> = FxHashMap::default();
    // Instructions after the header: they run only once its test passes.
    let mut after_h: FxHashMap<Inst, ()> = FxHashMap::default();
    let mut body: Vec<Inst> = Vec::with_capacity(nb);
    for &blk in chain {
        let insts = f.block_insts(blk);
        for &i in &insts[..insts.len() - 1] {
            in_loop.insert(i, ());
            if blk != h || bottom {
                after_h.insert(i, ());
            }
            body.push(i);
        }
    }
    let defined_in_loop = |v: Value| match f.value_def(v) {
        ValueDef::Param(pb, _) => chain.contains(&pb),
        ValueDef::Result(i, _) => in_loop.contains_key(&i),
        ValueDef::Alias(_) => unreachable!(),
    };

    // Use counts inside the loop (exit edge args excluded).
    let mut uses: FxHashMap<Value, u32> = FxHashMap::default();
    for &i in &body {
        f.for_each_arg(i, |v| *uses.entry(f.resolve(v)).or_default() += 1);
    }
    for &v in f.list(latch.args) {
        *uses.entry(f.resolve(v)).or_default() += 1;
    }
    for t in std::iter::once(ht).chain(sides.iter().map(|&(t, _)| t)) {
        // Branch conditions count; exit args don't.
        if let InstData::Brif { cond: c, .. } | InstData::Switch { arg: c, .. } = *f.inst(t) {
            *uses.entry(f.resolve(c)).or_default() += 1;
        }
    }

    // Header params.
    let hparams = f.block_params(h);
    // `nonnull p` is `p`: rustc's slice iterators test and step it.
    let widen_loads = widen_loads && !body.iter().any(|&i| f.inst(i).writes_memory());
    let thru = |v: Value| {
        if widen_loads {
            return strip_nonnull(f, v);
        }
        match f.value_inst_data(f.resolve(v)) {
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => f.resolve(arg),
            _ => f.resolve(v),
        }
    };
    let largs: SmallVec<[Value; 8]> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut params: Vec<ParamKind> = Vec::with_capacity(hparams.len());
    for (k, &p) in hparams.iter().enumerate() {
        let a = largs[k];
        let ty = f.value_type(p);
        if a == p {
            params.push(ParamKind::Same);
            continue;
        }
        if !ty.is_int() || ty.bits() > 64 {
            // Float accumulators would need reassociation; v128/i128 params are left alone.
            return None;
        }
        if let Some((kind, val)) = match_zero_red(f, p, a) {
            let upd = a;
            if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                return None;
            }
            params.push(ParamKind::ZeroRed { kind, upd, val });
            continue;
        }
        let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if op == BinaryOp::Iadd {
            let other = if thru(x) == p {
                Some(y)
            } else if thru(y) == p {
                Some(x)
            } else {
                None
            };
            if let Some(o) = other
                && let Some((_, s)) = iconst_of(f, o)
            {
                params.push(ParamKind::Ind { step: sext(ty, s) as i64 });
                continue;
            }
        }
        let other = match op {
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if x == p => y,
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if y == p => x,
            BinaryOp::Isub if x == p && y != p => y,
            _ => return None,
        };
        // `r` feeds only its update, the update only the latch.
        let upd = a;
        if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
            return None;
        }
        params.push(ParamKind::Red { op, upd, x: other });
    }

    // Exit condition: `p cc n` with p an induction param (its next value when bottom-tested).
    let cond = f.resolve(cond);
    let &InstData::Icmp { cc, args: [ca, cb] } = f.value_inst_data(cond)? else { return None };
    let (ca, cb) = (f.resolve(ca), f.resolve(cb));
    let tested: &[Value] = if bottom { &largs } else { hparams };
    let pidx = |v: Value| tested.iter().position(|&p| p == v);
    let (iv, bound, mut cc) = match (pidx(thru(ca)), pidx(thru(cb))) {
        (Some(i), _) if matches!(params[i], ParamKind::Ind { .. }) => (i, cb, cc),
        (_, Some(i)) if matches!(params[i], ParamKind::Ind { .. }) => (i, ca, cc.swap()),
        _ => return None,
    };
    if !stay_then {
        cc = cc.inverse();
    }
    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    if !matches!(cc, IntCC::Ult | IntCC::Slt | IntCC::Ne) || step <= 0 || !(step as u64).is_power_of_two() || step > 64 {
        return None;
    }
    // The exit edge of a bottom-tested loop gets the values of the last iteration.
    let exit = if bottom {
        let arg = |&v: &Value| {
            let v = f.resolve(v);
            if defined_in_loop(v) { largs.iter().position(|&a| a == v).map(ExitArg::Next) } else { Some(ExitArg::Inv(v)) }
        };
        Some((exit, f.list(leave.args).iter().map(arg).collect::<Option<SmallVec<[ExitArg; 4]>>>()?))
    } else {
        None
    };

    let mut an = Analyzer { f, h, in_loop, params: &params, kinds: FxHashMap::default(), w: None, nvec: 0, widen_loads, rev: Vec::new(), splats: SmallVec::new() };
    // The bound must be loop invariant.
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true } => {}
        _ => return None,
    }
    // Roots: stores, then reductions. If stores advance by a contiguous
    // power-of-two multiple `G * B` of the element size (e.g. `[f32; 2]` stereo
    // or `[f32; 4]` SIMD-struct loops), fall back to grouped vectorization.
    let mut accesses: Vec<(Inst, bool)> = Vec::new();
    let mut nstores = 0;
    let mut non_unit_store = false;
    for &i in &body {
        match *f.inst(i) {
            InstData::Store { flags, value, addr, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                let ty = f.value_type(value);
                Analyzer::shape(ty)?;
                match an.cls(addr, 0)? {
                    Kind::Uni { stride, .. } if stride == ty.bytes() as i64 => {}
                    Kind::Uni { stride, .. }
                        if stride > ty.bytes() as i64
                            && stride % (ty.bytes() as i64) == 0
                            && ((stride / ty.bytes() as i64) as u64).is_power_of_two()
                            && (stride / ty.bytes() as i64) <= (128 / ty.bits()) as i64 =>
                    {
                        non_unit_store = true;
                    }
                    _ => return None,
                }
                if !non_unit_store {
                    an.set_width(ty)?;
                    an.vec_operand(value, 0)?;
                }
                accesses.push((i, true));
                nstores += 1;
            }
            InstData::Load { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push((i, false));
            }
            ref d if d.reads_memory() || d.writes_memory() => return None,
            _ => {}
        }
    }
    if non_unit_store {
        if bottom {
            return None;
        }
        let in_loop = an.in_loop;
        return analyze_grouped(f, cfg, h, entries, params, iv, bound, cc, body, in_loop, after_h, sides);
    }
    let mut nred = 0;
    let mut widen: Vec<Option<Widen>> = vec![None; params.len()];
    // Vector registers a widening sum needs on the way to its lanes: two
    // values, and a mask for each doubling of the lane width.
    let mut nwiden = 0;
    for (k, pk) in params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let sum = f.value_type(upd);
                // 32-bit loads feeding 64-bit lanes are `PackedDwords` where those are made.
                let packs = an.widen_loads;
                let packed = |wd: &Widen| packs && sum == Type::I64 && f.value_type(wd.src) == Type::I32 && !wd.signed;
                if let Some(wd) = widening(f, op, x, sum).filter(|wd| !f.ptr_32 && !packed(wd)) {
                    an.set_width(f.value_type(wd.src))?;
                    an.vec_operand(wd.src, 0)?;
                    widen[k] = Some(wd);
                    nwiden = nwiden.max(2 + (sum.bits() / f.value_type(wd.src).bits()).trailing_zeros() as usize);
                } else {
                    an.set_width(sum)?;
                    an.vec_operand(x, 0)?;
                }
                nred += 1;
            }
            ParamKind::ZeroRed { val, .. } => {
                an.set_width(f.value_type(val))?;
                an.vec_operand(val, 0)?;
                nred += 1;
            }
            _ => {}
        }
    }
    if nstores == 0 && nred == 0 {
        return None;
    }
    let w = an.w?;
    if w < 8 {
        return None;
    }
    let mut guards: Vec<SideGuard> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push(side_guard(f, &mut an, t, next)?);
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|g| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }
    // Loads that are not part of the vector computation still execute in
    // the scalar loop only; they need no check but must not be dropped:
    // they are removable, so ignoring them is fine. Keep only classified
    // loads among the accesses.
    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let rev = an.rev;
    accesses.retain(|&(i, st)| st || kinds.contains_key(&f.first_result(i)));
    // Keep the smaller body when Wasm has several widened accumulators.
    let many_wasm_accumulators = f.ptr_32 && nred >= 3 && kinds.values().any(|&kind| kind == Kind::PackedDwords);
    // More accumulators shorten what an iteration waits for when nothing
    // else bounds it, as long as every part's values stay in registers:
    // the accumulators and the body's vectors of each part, the temporaries
    // of a widening sum, and one register per splat or constant.
    let live = MAX_UF * (nred + an.nvec) + nwiden + an.splats.len();
    let quick = quick_uf2 && params.iter().all(quick_reduction);
    let wide = wide_uf
        && !quick
        && nstores == 0
        && nred > 0
        && rev.is_empty()
        && live <= WIDE_UF_REGS
        && !kinds.values().any(|&kind| kind == Kind::PackedDwords);
    let uf = if wide {
        MAX_UF as u32
    } else if an.nvec <= MAX_VEC_FOR_UF2 && !many_wasm_accumulators {
        2
    } else {
        1
    };
    // A v128 part after the first is at `offset + 16` (the parts of a
    // reversed load go down from `offset - (16 - W/8)`): an i32 offset that
    // close to its bounds would wrap to an unrelated address.
    let last = 16 * (uf as i32 - 1);
    for &(i, _) in &accesses {
        let offset = match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => offset,
            _ => unreachable!(),
        };
        let fits = if rev.contains(&i) {
            offset.checked_sub(last + (16 - (w / 8) as i32))
        } else {
            offset.checked_add(last)
        };
        fits?;
    }
    let min_len = 16u64 * uf as u64;
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    // Runtime checks: each store against every other access.
    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let accesses: SmallVec<[_; 8]> = accesses.into_iter().map(|(i, store)| {
        let (addr, offset) = match *f.inst(i) {
            InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => (f.resolve(addr), offset),
            _ => unreachable!(),
        };
        (i, store, (addr, offset), loc(f, addr, offset as i64, u64::MAX))
    }).collect();
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, &(s, st, sa, sl)) in accesses.iter().enumerate() {
        if !st {
            continue;
        }
        for (ai, &(a, ast, aa, al)) in accesses.iter().enumerate() {
            if ai == si || (ast && ai < si) || sa == aa {
                continue;
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                // The ranges cover all iterations. Only object-level
                // disjointness suffices, even if single lanes are apart.
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(&sl, &al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            if rev.contains(&s) == rev.contains(&a)
                && let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|a| (h, a)))
            {
                // Soundness invariant: every classified access in `accesses`
                // has unit element stride (`+w/8` if not in `rev`, `-w/8` if
                // in `rev`). Because `rev.contains(&s) == rev.contains(&a)`,
                // an iteration-0 byte difference `diff` stays constant across
                // every iteration of the loop.
                if diff == 0 {
                    // Same address in every iteration: no cross-lane overlap.
                    continue;
                }
                if diff.unsigned_abs() < min_len {
                    // `[s0, s0 + len)` and `[s0 + diff, s0 + diff + len)` with
                    // `len >= 16 * uf` always overlap: a runtime check would
                    // fail on every entry and leave a dead vector loop.
                    return None;
                }
            }
            checks.push((s, a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    // The guard computes the checked ranges' addresses.
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }
    // The block after the vector loop is a second way out of a bottom-tested
    // loop: nothing outside may use the loop's values but through the exit edge.
    if bottom {
        let mut blocks = BitSet::new(f.blocks.len());
        blocks.insert(h.index());
        if crate::unroll::loop_values_used_outside(f, &[h], &blocks) {
            return None;
        }
    }
    let plan = Plan { h, entries, params, iv, bound, cc, kinds, body, in_loop, checks, w, group: 1, uf, rev, guards, grouped: None, exit, widen };
    // wasm32: only what the SIMD128 lowering supports.
    if f.ptr_32 && !wasm_plan_ok(f, &plan) {
        return None;
    }
    Some(plan)
}

/// Analyzes a loop whose stores write contiguous `G`-element tuples with
/// per-iteration stride `G * B` (e.g. `[f32; 2]` stereo accumulation
/// `a[0] += c[0] * l; a[1] += c[1] * r;`). Contiguous `G`-tuples of loads and
/// stores collapse to single `v128` memory ops, and distinct loop-invariant
/// scalars `(l, r)` pack once in the preheader into `[l, r, l, r]`.
#[allow(clippy::too_many_arguments)]
fn analyze_grouped(
    f: &Function,
    cfg: &Cfg,
    h: Block,
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    iv: usize,
    bound: Value,
    cc: IntCC,
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    after_h: FxHashMap<Inst, ()>,
    sides: SmallVec<[(Inst, Block); 8]>,
) -> Option<Plan> {
    if params.iter().any(|p| matches!(p, ParamKind::Red { .. } | ParamKind::ZeroRed { .. })) {
        return None;
    }
    let store_count = body
        .iter()
        .filter(|&&i| matches!(*f.inst(i), InstData::Store { .. }))
        .count();
    if store_count < 2 {
        return None;
    }
    let mut an = Analyzer { f, h, in_loop, params: &params, kinds: FxHashMap::default(), w: None, nvec: 0, widen_loads: false, rev: Vec::new(), splats: SmallVec::new() };
    // Re-classify bound (guaranteed invariant by caller).
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true } => {}
        _ => return None,
    }
    type RawStore = (Inst, Type, Value, i32, Value);
    let mut pos_of: FxHashMap<Inst, usize> = FxHashMap::default();
    let mut raw_stores: SmallVec<[RawStore; 8]> = SmallVec::new();
    let mut group_g: Option<u32> = None;
    let mut elem_w: Option<u32> = None;
    for (pos, &i) in body.iter().enumerate() {
        pos_of.insert(i, pos);
        if let InstData::Store { value, addr, offset, .. } = *f.inst(i) {
            let ty = f.value_type(value);
            Analyzer::shape(ty)?;
            let b = ty.bytes() as i64;
            let Kind::Uni { stride, .. } = an.cls(addr, 0)? else { return None };
            if stride <= b || stride % b != 0 {
                return None;
            }
            let g = (stride / b) as u32;
            if !g.is_power_of_two() || g < 2 || g > 128 / ty.bits() {
                return None;
            }
            match elem_w {
                None => elem_w = Some(ty.bits()),
                Some(w) if w == ty.bits() => {}
                _ => return None,
            }
            match group_g {
                None => group_g = Some(g),
                Some(prev) if prev == g => {}
                _ => return None,
            }
            raw_stores.push((i, ty, f.resolve(addr), offset, f.resolve(value)));
        }
    }
    let w = elem_w?;
    let g = group_g?;
    let b = (w / 8) as i64;
    let stride = (g as i64) * b;
    let g_usize = g as usize;
    if raw_stores.is_empty() || !raw_stores.len().is_multiple_of(g_usize) {
        return None;
    }

    // Partition stores into contiguous groups of `g` elements at offsets `0, B, ..., (g-1)*B`.
    let mut used = vec![false; raw_stores.len()];
    let mut store_groups: Vec<(SmallVec<[Inst; 4]>, Type, TupleVals)> = Vec::new();
    for s0 in 0..raw_stores.len() {
        if used[s0] {
            continue;
        }
        let (_, ty0, a0, o0, _) = raw_stores[s0];
        let mut members: SmallVec<[(i64, usize); 4]> = SmallVec::new();
        members.push((0, s0));
        for s1 in s0 + 1..raw_stores.len() {
            if used[s1] || raw_stores[s1].1 != ty0 {
                continue;
            }
            if let Some(d) = const_addr_diff(f, a0, o0, raw_stores[s1].2, raw_stores[s1].3, None)
                && d % b == 0
                && d.abs() < stride
            {
                members.push((d, s1));
            }
        }
        if members.len() != g_usize {
            return None;
        }
        members.sort_by_key(|&(d, _)| d);
        let base_d = members[0].0;
        for (lane, &(d, _)) in members.iter().enumerate() {
            if d - base_d != (lane as i64) * b {
                return None;
            }
        }
        let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
        let mut vals: TupleVals = SmallVec::new();
        for &(_, idx) in &members {
            used[idx] = true;
            insts.push(raw_stores[idx].0);
            vals.push(raw_stores[idx].4);
        }
        store_groups.push((insts, ty0, vals));
    }

    // Lockstep isomorphic expression matching across each store group.
    struct Matcher<'a, 'b> {
        f: &'a Function,
        an: &'b mut Analyzer<'a>,
        w: u32,
        g: usize,
        b: i64,
        stride: i64,
        exprs: Vec<GroupExpr>,
        memo: FxHashMap<TupleVals, usize>,
        /// Compare tuples matched as `select` masks are kept separate from
        /// `memo` so a lane mask (`0xFF`) is never reused as a stored value
        /// (or a loaded `0x01` value reused as a `VSelect` mask).
        cond_memo: FxHashMap<TupleVals, usize>,
        load_groups: Vec<SmallVec<[Inst; 4]>>,
    }

    impl<'a, 'b> Matcher<'a, 'b> {
        fn match_val(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.memo.get(&vals) {
                return Some(id);
            }
            let ty = self.f.value_type(vals[0]);
            if ty.bits() != self.w || !vals.iter().all(|&v| self.f.value_type(v) == ty) {
                return None;
            }
            let shape = Analyzer::shape(ty)?;
            // Case 1: every lane is a loop-invariant scalar (hoisted & packed in vph).
            let mut all_inv = true;
            for &v in &vals {
                match self.an.cls(v, 0) {
                    Some(Kind::Uni { stride: 0, hoist: true }) => {}
                    _ => {
                        all_inv = false;
                        break;
                    }
                }
            }
            if all_inv {
                let id = self.exprs.len();
                self.exprs.push(GroupExpr::Inv(vals.clone()));
                self.memo.insert(vals, id);
                return Some(id);
            }
            // Case 2: all lanes are single-result instructions defined in the loop.
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Load { ty: lt, flags, addr: a0, offset: o0 } => {
                    if lt != ty || flags.contains(MemFlags::VOLATILE) {
                        return None;
                    }
                    let Kind::Uni { stride: s0, .. } = self.an.cls(a0, 0)? else { return None };
                    if s0 != self.stride {
                        return None;
                    }
                    let a0 = self.f.resolve(a0);
                    let mut common_flags = flags;
                    for (lane, &li) in insts.iter().enumerate().skip(1) {
                        let InstData::Load { ty: lt1, flags: f1, addr: a1, offset: o1 } = *self.f.inst(li) else {
                            return None;
                        };
                        if lt1 != ty || f1.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let Kind::Uni { stride: s1, .. } = self.an.cls(a1, 0)? else { return None };
                        if s1 != self.stride {
                            return None;
                        }
                        if const_addr_diff(self.f, a0, o0, self.f.resolve(a1), o1, None) != Some((lane as i64) * self.b) {
                            return None;
                        }
                        common_flags = common_flags.common(f1);
                    }
                    if !self.load_groups.iter().any(|lg| lg[0] == insts[0]) {
                        self.load_groups.push(insts.clone());
                    }
                    GroupExpr::Load { inst0: insts[0], flags: common_flags }
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &bi in &insts {
                        let InstData::Binary { op: op1, args: [x, y] } = *self.f.inst(bi) else { return None };
                        if op1 != op {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Binary { op, shape, lhs, rhs }
                }
                InstData::Unary { op, ty: rt, arg: a0 } => {
                    let from = self.f.value_type(a0);
                    if from.bits() != self.w {
                        return None;
                    }
                    match op {
                        UnaryOp::NonNull => {}
                        UnaryOp::Bitcast if from.bits() == rt.bits() => {}
                        _ => {
                            vunary_shape(op, from, rt)?;
                        }
                    }
                    let mut args = TupleVals::new();
                    for &ui in &insts {
                        let InstData::Unary { op: op1, ty: rt1, arg: a1 } = *self.f.inst(ui) else { return None };
                        if op1 != op || rt1 != rt || self.f.value_type(a1) != from {
                            return None;
                        }
                        args.push(a1);
                    }
                    let arg = self.match_val(&args, depth + 1)?;
                    GroupExpr::Unary { op, shape, arg }
                }
                InstData::Select { .. } => {
                    let mut c_v = TupleVals::new();
                    let mut a_v = TupleVals::new();
                    let mut b_v = TupleVals::new();
                    for &si in &insts {
                        let InstData::Select { cond, args: [x, y] } = *self.f.inst(si) else { return None };
                        c_v.push(cond);
                        a_v.push(x);
                        b_v.push(y);
                    }
                    let cond = self.match_cond(&c_v, depth + 1)?;
                    let a = self.match_val(&a_v, depth + 1)?;
                    let b = self.match_val(&b_v, depth + 1)?;
                    GroupExpr::Select { cond, a, b }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.memo.insert(vals, id);
            Some(id)
        }

        fn match_cond(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.cond_memo.get(&vals) {
                return Some(id);
            }
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Icmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Icmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Icmp { cc, shape, lhs, rhs }
                }
                InstData::Fcmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Fcmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Fcmp { cc, shape, lhs, rhs }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.cond_memo.insert(vals, id);
            Some(id)
        }
    }

    let mut matcher = Matcher {
        f,
        an: &mut an,
        w,
        g: g_usize,
        b,
        stride,
        exprs: Vec::new(),
        memo: FxHashMap::default(),
        cond_memo: FxHashMap::default(),
        load_groups: Vec::new(),
    };
    let mut gstores: Vec<GroupStore> = Vec::with_capacity(store_groups.len());
    for (sinsts, _, vals) in &store_groups {
        let val = matcher.match_val(vals, 0)?;
        let &InstData::Store { flags, .. } = f.inst(sinsts[0]) else { unreachable!() };
        let flags = sinsts[1..].iter().fold(flags, |common, &i| {
            let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
            common.common(flags)
        });
        gstores.push(GroupStore { inst0: sinsts[0], flags, val });
    }
    let exprs = matcher.exprs;
    let load_groups = matcher.load_groups;

    // Side guards (same as unit-stride).
    let mut guards: Vec<SideGuard> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push(side_guard(f, &mut an, t, next)?);
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|g| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }

    let uf = if exprs.len() <= MAX_VEC_FOR_UF2 { 2 } else { 1 };
    // The second v128 part of a grouped access is at `offset + 16`.
    let last = 16 * (uf as i32 - 1);
    let group_insts = store_groups.iter().map(|(s, _, _)| s[0]).chain(load_groups.iter().map(|l| l[0]));
    for i in group_insts {
        let offset = match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => offset,
            _ => unreachable!(),
        };
        offset.checked_add(last)?;
    }
    let min_len = 16u64 * uf as u64;
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };

    // Runtime & static overlap checks across grouped accesses.
    type GroupAccess = (Inst, bool, SmallVec<[Inst; 4]>, (Value, i32), crate::alias::Loc);
    let mut group_accesses: SmallVec<[GroupAccess; 8]> = SmallVec::new();
    for (sinsts, _, _) in &store_groups {
        let InstData::Store { addr, offset, .. } = *f.inst(sinsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((sinsts[0], true, sinsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }
    for linsts in &load_groups {
        let InstData::Load { addr, offset, .. } = *f.inst(linsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((linsts[0], false, linsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }

    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, (s, st, sinsts, sa, sl)) in group_accesses.iter().enumerate() {
        if !*st {
            continue;
        }
        for (ai, (a, ast, ainsts, aa, al)) in group_accesses.iter().enumerate() {
            if ai == si || (*ast && ai < si) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|e| (h, e))) {
                if diff == 0 {
                    // Two store groups writing the same address, or a load reading
                    // a lane AFTER the store wrote it: reject.
                    if *ast {
                        return None;
                    }
                    for lane in 0..g_usize {
                        if pos_of[&ainsts[lane]] >= pos_of[&sinsts[lane]] {
                            return None;
                        }
                    }
                    continue;
                }
                if diff.unsigned_abs() < min_len {
                    return None;
                }
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(sl, al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            checks.push((*s, *a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }

    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let widen = vec![None; params.len()];
    let plan = Plan {
        h,
        entries,
        params,
        iv,
        bound,
        cc,
        kinds,
        body,
        in_loop,
        checks,
        w,
        group: g,
        uf,
        rev: Vec::new(),
        guards,
        grouped: Some(GroupPlan { exprs, stores: gstores }),
        exit: None,
        widen,
    };
    if f.ptr_32 && !wasm_plan_ok(f, &plan) {
        return None;
    }
    Some(plan)
}

// ---------------------------------------------------------------- transform

struct Emitter<'p> {
    plan: &'p Plan,
    /// Parts of this vector loop (the plan's, or 1 in the loop after a wide one).
    uf: u32,
    /// Header params' values in the guard block.
    gparams: Vec<Value>,
    /// Vector loop params for inductions (by header param index).
    vparams: Vec<Value>,
    g_insts: Vec<Inst>,
    vph_insts: Vec<Inst>,
    vb_insts: Vec<Inst>,
    /// Scalar clones: in the guard block, in the vector loop.
    uni_g: FxHashMap<Value, Value>,
    uni_v: FxHashMap<Value, Value>,
    /// Hoisted scalars and splats (vector preheader).
    uni_h: FxHashMap<Value, Value>,
    splat_h: FxHashMap<Value, Value>,
    /// Per-part vector values.
    vecs: FxHashMap<Value, [Value; MAX_UF]>,
    /// Constants of the vector preheader, by their bits.
    vconsts: FxHashMap<u128, Value>,
    /// Lane-step constants `[0, s, 2s, ..] + part offset`, by (stride bits, ty, part).
    steps: FxHashMap<(i64, Type, u32), Value>,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Ctx {
    Guard,
    Hoist,
    Body,
}

fn push(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    out.push(i);
    v
}

fn konst(f: &mut Function, out: &mut Vec<Inst>, ty: Type, bits: u128) -> Value {
    let (i, v) = make_const(f, ty, bits).expect("scalar constant");
    out.push(i);
    v
}

impl Emitter<'_> {
    fn out(&mut self, cx: Ctx) -> &mut Vec<Inst> {
        match cx {
            Ctx::Guard => &mut self.g_insts,
            Ctx::Hoist => &mut self.vph_insts,
            Ctx::Body => &mut self.vb_insts,
        }
    }

    /// Scalar value of `v` (lane 0 in the vector loop) in context `cx`.
    fn uni(&mut self, f: &mut Function, v: Value, cx: Ctx) -> Value {
        let v = f.resolve(v);
        let kind = self.plan.kinds.get(&v).copied();
        let h = self.plan.h;
        match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == h => {
                let i = i as usize;
                return match (cx, self.plan.params[i]) {
                    (Ctx::Guard, _) | (_, ParamKind::Same) => self.gparams[i],
                    (Ctx::Body, ParamKind::Ind { .. }) => self.vparams[i],
                    _ => unreachable!("induction param needed outside the vector loop"),
                };
            }
            ValueDef::Result(i, _) if self.plan.in_loop.contains_key(&i) => {
                // In-loop instruction: clone below.
            }
            _ => return v,
        }
        // Hoistable values go to the vector preheader when needed in the body.
        let hoist = matches!(kind, Some(Kind::Uni { hoist: true, .. }));
        let cx = if cx == Ctx::Body && hoist { Ctx::Hoist } else { cx };
        let memo = match cx {
            Ctx::Guard => &self.uni_g,
            Ctx::Hoist => &self.uni_h,
            Ctx::Body => &self.uni_v,
        };
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        let ValueDef::Result(i, r) = f.value_def(v) else { unreachable!() };
        let d = *f.inst(i);
        let args = f.inst_args(i);
        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&a| self.uni(f, a, cx)).collect();
        // All results: the flag of an overflow check is its second result.
        let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
        let tys: SmallVec<[Type; 2]> = olds.iter().map(|&o| f.value_type(o)).collect();
        let ni = f.make_inst(d, &tys);
        let mut k = 0;
        f.map_args(ni, |_| {
            k += 1;
            mapped[k - 1]
        });
        self.out(cx).push(ni);
        for (n, &o) in olds.iter().enumerate() {
            let nv = f.result(ni, n);
            match cx {
                Ctx::Guard => self.uni_g.insert(o, nv),
                Ctx::Hoist => self.uni_h.insert(o, nv),
                Ctx::Body => self.uni_v.insert(o, nv),
            };
        }
        f.result(ni, r as usize)
    }

    /// Vector value of `v` for part `u` (in the vector loop).
    fn vec(&mut self, f: &mut Function, v: Value, u: u32) -> Value {
        let v = f.resolve(v);
        if let Some(p) = self.vecs.get(&v) {
            return p[u as usize];
        }
        let ty = f.value_type(v);
        let shape = VecShape::from_lane(ty).expect("lane type");
        let (stride, hoist) = match self.plan.kinds.get(&v) {
            Some(&Kind::Uni { stride, hoist }) => (stride, hoist),
            None => (0, true),
            Some(k) => unreachable!("vector value {v} not emitted ({k:?})"),
        };
        if stride == 0 && hoist {
            if let Some(&s) = self.splat_h.get(&v) {
                return s;
            }
            let s = if let Some((_, bits)) = const_of(f, v) {
                let (i, s) = make_vconst(f, crate::fold::vsplat(shape, bits));
                self.vph_insts.push(i);
                s
            } else {
                let x = self.uni(f, v, Ctx::Hoist);
                push(f, &mut self.vph_insts, InstData::Splat { shape, arg: x }, Type::V128)
            };
            self.splat_h.insert(v, s);
            return s;
        }
        // Lane k of part u = lane0 + (u * VF + k) * stride.
        let x = self.uni(f, v, Ctx::Body);
        let s = push(f, &mut self.vb_insts, InstData::Splat { shape, arg: x }, Type::V128);
        if stride == 0 {
            return s;
        }
        let vf = self.plan.vf();
        let key = (stride, ty, u);
        let st = match self.steps.get(&key) {
            Some(&c) => c,
            None => {
                let mut bits = 0u128;
                for k in 0..vf {
                    let lane = (stride as i128).wrapping_mul((u * vf + k) as i128) as u128;
                    bits = crate::fold::set_lane(shape, bits, k, lane);
                }
                let (i, c) = make_vconst(f, bits);
                self.vph_insts.push(i);
                self.steps.insert(key, c);
                c
            }
        };
        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [s, st] }, Type::V128)
    }

    /// A constant of the vector preheader.
    fn vconst(&mut self, f: &mut Function, bits: u128) -> Value {
        if let Some(&c) = self.vconsts.get(&bits) {
            return c;
        }
        let (i, c) = make_vconst(f, bits);
        self.vph_insts.push(i);
        self.vconsts.insert(bits, c);
        c
    }

    /// The lanes of `v` (of type `from`) added in pairs, lanes `2k` and
    /// `2k + 1` extended to one lane of twice the width, until the lanes
    /// are `to`'s. No sum wraps: two `w`-bit values fit `2w` bits.
    fn widen_pairs(&mut self, f: &mut Function, mut v: Value, from: Type, to: Type, signed: bool) -> Value {
        let mut w = from.bits();
        while w < to.bits() {
            let shape = VecShape::from_lane(Type::int(2 * w).expect("lane type")).expect("lane type");
            let by = self.vconst(f, crate::fold::vsplat(shape, w as u128));
            let low = (!signed).then(|| self.vconst(f, crate::fold::vsplat(shape, (1u128 << w) - 1)));
            let out = &mut self.vb_insts;
            let mut op = |f: &mut Function, op, a, b| push(f, out, InstData::VBinary { op, shape, args: [a, b] }, Type::V128);
            let (even, odd) = match low {
                Some(low) => (op(f, BinaryOp::Band, v, low), op(f, BinaryOp::Ushr, v, by)),
                None => {
                    let up = op(f, BinaryOp::Ishl, v, by);
                    (op(f, BinaryOp::Sshr, up, by), op(f, BinaryOp::Sshr, v, by))
                }
            };
            v = op(f, BinaryOp::Iadd, even, odd);
            w *= 2;
        }
        v
    }

    /// Emits the vector form of a body instruction classified `Vec`/`Mask`.
    fn emit_vec_inst(&mut self, f: &mut Function, i: Inst) {
        let r = f.first_result(i);
        let ty = f.value_type(r);
        let uf = self.uf;
        let mut parts = [Value::INVALID; MAX_UF];
        let d = *f.inst(i);
        for u in 0..uf {
            let nv = match d {
                InstData::Load { ty: lt, flags, addr, offset } => {
                    let a = self.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    if self.plan.kinds[&r] == Kind::PackedDwords {
                        if f.ptr_32 && uf == 2 {
                            if u == 0 {
                                push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128)
                            } else {
                                parts[0]
                            }
                        } else {
                            let offset = offset + 8 * u as i32;
                            let chunk = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I64, flags, addr: a, offset }, Type::I64);
                            push(f, &mut self.vb_insts, InstData::Splat { shape: VecShape::I64x2, arg: chunk }, Type::V128)
                        }
                    } else if self.plan.rev.contains(&i) {
                        // Lanes u*VF .. u*VF+VF-1 sit below lane 0, highest first.
                        let wb = lt.bytes() as i32;
                        let offset = offset - 16 * u as i32 - (16 - wb);
                        let v = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128);
                        let mut idx = [0u8; 16];
                        let n = 16 / wb as usize;
                        for (k, b) in idx.iter_mut().enumerate() {
                            let (lane, byte) = (k / wb as usize, k % wb as usize);
                            *b = ((n - 1 - lane) * wb as usize + byte) as u8;
                        }
                        push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128)
                    } else {
                        let offset = offset + 16 * u as i32;
                        push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128)
                    }
                }
                InstData::Binary { op, args: [a, b] } => {
                    let shape = VecShape::from_lane(ty).unwrap();
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let va = self.vec(f, arg, u);
                    match op {
                        UnaryOp::NonNull | UnaryOp::Bitcast => va,
                        UnaryOp::Uext if self.plan.kinds[&f.resolve(arg)] == Kind::PackedDwords => {
                            let (i, z) = make_vconst(f, 0);
                            self.vph_insts.push(i);
                            let idx = if f.ptr_32 && u == 1 { VecShape::WIDEN_HIGH_U32 } else { VecShape::WIDEN_LOW_U32 };
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [va, z], idx }, Type::V128)
                        }
                        UnaryOp::Uext => {
                            let (i, ones) = make_vconst(f, crate::fold::vsplat(VecShape::I64x2, 1));
                            self.vph_insts.push(i);
                            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape: VecShape::I64x2, args: [va, ones] }, Type::V128)
                        }
                        _ => {
                            let shape = VecShape::from_lane(rt).unwrap();
                            push(f, &mut self.vb_insts, InstData::VUnary { op, shape, arg: va }, Type::V128)
                        }
                    }
                }
                InstData::Icmp { cc, args: [a, b] } => {
                    let shape = VecShape::from_lane(f.value_type(a)).unwrap();
                    let cc = vector_intcc(f, cc, [a, b]);
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VIcmp { cc, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Fcmp { cc, args: [a, b] } => {
                    let shape = VecShape::from_lane(f.value_type(a)).unwrap();
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VFcmp { cc, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Select { cond, args: [a, b] } => {
                    if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                        let shape = VecShape::from_lane(ty).unwrap();
                        let (vl, vr) = (self.vec(f, lhs, u), self.vec(f, rhs, u));
                        let mx = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umax, shape, args: [vl, vr] }, Type::V128);
                        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape, args: [mx, vr] }, Type::V128)
                    } else {
                        let m = self.vecs[&f.resolve(cond)][u as usize];
                        let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                        push(f, &mut self.vb_insts, InstData::VSelect { args: [m, va, vb] }, Type::V128)
                    }
                }
                _ => unreachable!("not vectorizable: {d:?}"),
            };
            parts[u as usize] = nv;
        }
        self.vecs.insert(r, parts);
    }
}

/// An `i8` that is nonzero only if the side guard `g` holds for the `kv` (> 0) vector iterations; garbage when `kv == 0`.
fn side_guard_value(f: &mut Function, em: &mut Emitter, g: &SideGuard, kv: Value, ivt: Type) -> Value {
    let icmp = |f: &mut Function, em: &mut Emitter, cc: IntCC, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Icmp { cc, args: [a, b] }, Type::I8)
    };
    let band = |f: &mut Function, em: &mut Emitter, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [a, b] }, Type::I8)
    };
    match *g {
        SideGuard::Truth { v, want } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let z = konst(f, &mut em.g_insts, t, 0);
            icmp(f, em, if want { IntCC::Ne } else { IntCC::Eq }, c, z)
        }
        SideGuard::Cases { v, ref cases, default } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let mut acc: Option<Value> = None;
            for &k in cases {
                // The selector, zero-extended, never equals a wider case value.
                if t.bits() < 64 && k >> t.bits() != 0 {
                    continue;
                }
                let kc = konst(f, &mut em.g_insts, t, k as u128);
                let e = icmp(f, em, if default { IntCC::Ne } else { IntCC::Eq }, c, kc);
                let op = if default { BinaryOp::Band } else { BinaryOp::Bor };
                acc = Some(match acc {
                    None => e,
                    Some(a) => push(f, &mut em.g_insts, InstData::Binary { op, args: [a, e] }, Type::I8),
                });
            }
            acc.unwrap_or_else(|| konst(f, &mut em.g_insts, Type::I8, default as u128))
        }
        SideGuard::Range { x, stride, l, cc } => {
            // x takes x0 + k * stride for k < K: x0 must pass, and (K - 1) * stride must fit in the room x0 has.
            let x0 = em.uni(f, x, Ctx::Guard);
            let t = f.value_type(x0);
            let l0 = match l {
                Some(l) => em.uni(f, l, Ctx::Guard),
                None => konst(f, &mut em.g_insts, t, 0),
            };
            let lg = stride.trailing_zeros();
            let one = konst(f, &mut em.g_insts, ivt, 1);
            let km1 = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [kv, one] }, ivt);
            let lim = mask(t, u128::MAX) >> lg;
            let mut fits = None;
            if lim < mask(ivt, u128::MAX) {
                let lc = konst(f, &mut em.g_insts, ivt, lim);
                fits = Some(icmp(f, em, IntCC::Ule, km1, lc));
            }
            let kt = if t == ivt {
                km1
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: km1 }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: km1 }, t)
            };
            let span = if lg == 0 {
                kt
            } else {
                let sh = konst(f, &mut em.g_insts, t, lg as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [kt, sh] }, t)
            };
            // Below `l` all the way up (`first` holds at x0, the span fits under l), or above it without wrapping.
            let part = |f: &mut Function, em: &mut Emitter, first: IntCC| {
                let (room, within) = match first {
                    IntCC::Ult | IntCC::Slt | IntCC::Ule | IntCC::Sle => {
                        let within = if matches!(first, IntCC::Ule | IntCC::Sle) { IntCC::Ule } else { IntCC::Ult };
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [l0, x0] }, t), within)
                    }
                    _ => {
                        let top = if first.is_signed() { mask(t, u128::MAX) >> 1 } else { mask(t, u128::MAX) };
                        let top = konst(f, &mut em.g_insts, t, top);
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, x0] }, t), IntCC::Ule)
                    }
                };
                let c1 = icmp(f, em, first, x0, l0);
                let c2 = icmp(f, em, within, span, room);
                band(f, em, c1, c2)
            };
            let ok = if cc == IntCC::Ne {
                let below = part(f, em, IntCC::Ult);
                let above = part(f, em, IntCC::Ugt);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Bor, args: [below, above] }, Type::I8)
            } else {
                part(f, em, cc)
            };
            match fits {
                Some(fits) => band(f, em, ok, fits),
                None => ok,
            }
        }
    }
}

fn transform(f: &mut Function, plan: &Plan) {
    if plan.uf as usize == MAX_UF {
        // A wide iteration takes `MAX_UF` vectors: the loop after it takes
        // one at a time, so that fewer than `MAX_UF` do not run as scalars.
        let tail = vector_loop(f, plan, 1, None);
        vector_loop(f, plan, plan.uf, Some(tail));
    } else {
        vector_loop(f, plan, plan.uf, None);
    }
}

/// Puts a vector loop of `uf` parts, with its guard, on the entry edges of
/// the plan's loop. What it leaves goes to `rest`: the guard of the vector
/// loop made before this one, which takes the header's params, or the
/// scalar loop when `None`. Returns the guard block.
fn vector_loop(f: &mut Function, plan: &Plan, uf: u32, rest: Option<Block>) -> Block {
    let h = plan.h;
    let hparams: Vec<Value> = f.block_params(h).to_vec();
    let ptys: Vec<Type> = hparams.iter().map(|&p| f.value_type(p)).collect();
    let vf = plan.vf();
    let vw = vf * uf;
    let lane_ty_of = |f: &Function, v: Value| f.value_type(v);
    // Followed by a wider loop: that one's guard and middle block enter this guard.
    let entered_twice = rest.is_none() && uf != plan.uf;
    let rest = rest.unwrap_or(h);

    // Guard block on the entry edges. With one entry edge it uses the
    // edge's arguments directly (constant starts fold); otherwise it gets
    // the header's params.
    let g = f.create_block();
    let gparams: Vec<Value> = if let ([(t, e)], false) = (&plan.entries[..], entered_twice) {
        let (t, e) = (*t, *e);
        let args: Vec<Value> = f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let bc = edge_mut(f, t, e as usize);
        bc.block = g;
        bc.args = ValueList::EMPTY;
        args
    } else {
        let gp: Vec<Value> = ptys.iter().map(|&t| f.append_block_param(g, t)).collect();
        for &(t, e) in &plan.entries {
            edge_mut(f, t, e as usize).block = g;
        }
        gp
    };
    let vph = f.create_block();
    let vb = f.create_block();
    let mid = f.create_block();
    // Vector loop params: inductions (scalar), reductions (UF vectors each).
    let mut vparams = vec![Value::INVALID; hparams.len()];
    let mut vacc: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => vparams[k] = f.append_block_param(vb, ptys[k]),
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } => {
                for u in 0..uf {
                    vacc[k][u as usize] = f.append_block_param(vb, Type::V128);
                }
            }
            ParamKind::Same => {}
        }
    }
    let mut em = Emitter {
        plan,
        uf,
        gparams,
        vparams,
        g_insts: Vec::new(),
        vph_insts: Vec::new(),
        vb_insts: Vec::new(),
        uni_g: FxHashMap::default(),
        uni_v: FxHashMap::default(),
        uni_h: FxHashMap::default(),
        splat_h: FxHashMap::default(),
        vecs: FxHashMap::default(),
        vconsts: FxHashMap::default(),
        steps: FxHashMap::default(),
    };

    // ---- guard: trip count, vector iterations, overlap checks.
    let ivt = ptys[plan.iv];
    let ParamKind::Ind { step } = plan.params[plan.iv] else { unreachable!() };
    let p0 = em.gparams[plan.iv];
    let n = em.uni(f, plan.bound, Ctx::Guard);
    let gi = &mut em.g_insts;
    let d = match plan.cc {
        IntCC::Ult | IntCC::Slt => {
            let op = if plan.cc == IntCC::Ult { BinaryOp::Umax } else { BinaryOp::Smax };
            let m = push(f, gi, InstData::Binary { op, args: [n, p0] }, ivt);
            push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, p0] }, ivt)
        }
        _ => push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, ivt),
    };
    let lg = step.trailing_zeros() as u128;
    let trips = if step == 1 {
        d
    } else {
        let sh = konst(f, gi, ivt, lg);
        let q = push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt);
        if plan.cc == IntCC::Ne {
            q
        } else {
            let mk = konst(f, gi, ivt, step as u128 - 1);
            let rem = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [d, mk] }, ivt);
            let z = konst(f, gi, ivt, 0);
            let nz = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [rem, z] }, Type::I8);
            let nz = if ivt == Type::I8 { nz } else { push(f, gi, InstData::Unary { op: UnaryOp::Uext, ty: ivt, arg: nz }, ivt) };
            push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, nz] }, ivt)
        }
    };
    let negvw = konst(f, gi, ivt, mask(ivt, (vw as u128).wrapping_neg()));
    let kv = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [trips, negvw] }, ivt);
    let z = konst(f, gi, ivt, 0);
    let mut guard = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [kv, z] }, Type::I8);
    // End value of every induction after K iterations: p0 + K*step.
    let mut ind_end = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let kk = if t == ivt {
                kv
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: kv }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: kv }, t)
            };
            let sc = konst(f, &mut em.g_insts, t, mask(t, step as i128 as u128));
            let adv = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Imul, args: [kk, sc] }, t);
            ind_end[k] = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], adv] }, t);
        }
    }
    for g in &plan.guards {
        let ok = side_guard_value(f, &mut em, g, kv, ivt);
        guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
    }
    if !plan.checks.is_empty() {
        // Byte length of every accessed range: K * group * W/8 (as a
        // pointer-sized integer: i64, or i32 on wasm32).
        let pt = f.ptr_ty();
        let bytes_per_iter = (plan.w / 8) * plan.group;
        let k64 = if ivt == pt {
            if f.ptr_32 && bytes_per_iter > 1 {
                // `K << esz` must not wrap the 32-bit pointer type either.
                let lim = konst(f, &mut em.g_insts, ivt, (u32::MAX >> bytes_per_iter.trailing_zeros()) as u128);
                let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
                guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            }
            kv
        } else if ivt.bits() < pt.bits() {
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: pt, arg: kv }, pt)
        } else {
            // A 64-bit count on a 32-bit target: the byte length must fit
            // the pointer type, or the overlap tests below would wrap.
            let lim = konst(f, &mut em.g_insts, ivt, (u32::MAX >> bytes_per_iter.trailing_zeros()) as u128);
            let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
            guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: pt, arg: kv }, pt)
        };
        let esz = konst(f, &mut em.g_insts, pt, bytes_per_iter.trailing_zeros() as u128);
        let len = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [k64, esz] }, pt);
        let mut starts: FxHashMap<Inst, (Value, Value)> = FxHashMap::default();
        let mut range = |f: &mut Function, em: &mut Emitter, i: Inst| -> (Value, Value) {
            if let Some(&r) = starts.get(&i) {
                return r;
            }
            let (addr, offset) = match *f.inst(i) {
                InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => (addr, offset),
                _ => unreachable!(),
            };
            let a = em.uni(f, addr, Ctx::Guard);
            let lo = if offset != 0 {
                let o = konst(f, &mut em.g_insts, pt, offset as i64 as u64 as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [a, o] }, pt)
            } else {
                a
            };
            let (lo, hi) = if plan.rev.contains(&i) {
                // Lane 0 is the top element: [lo + W - len, lo + W).
                let wb = konst(f, &mut em.g_insts, pt, (plan.w / 8) as u128);
                let top = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, wb] }, pt);
                let bot = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, len] }, pt);
                (bot, top)
            } else {
                (lo, push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, len] }, pt))
            };
            starts.insert(i, (lo, hi));
            (lo, hi)
        };
        for &(s, a) in &plan.checks {
            let (s0, s1) = range(f, &mut em, s);
            let (a0, a1) = range(f, &mut em, a);
            let gi = &mut em.g_insts;
            let c1 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [s1, a0] }, Type::I8);
            let c2 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [a1, s0] }, Type::I8);
            let ok = push(f, gi, InstData::Binary { op: BinaryOp::Bor, args: [c1, c2] }, Type::I8);
            guard = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
        }
    }

    // ---- vector loop body, in program order.
    if let Some(gp) = &plan.grouped {
        let mut gvecs: Vec<[Value; MAX_UF]> = Vec::with_capacity(gp.exprs.len());
        let g = plan.group as usize;
        let wb = (plan.w / 8) as usize;
        let lanes = (128 / plan.w) as usize;
        for expr in &gp.exprs {
            let parts = match expr {
                GroupExpr::Inv(vals) => {
                    let ty = f.value_type(vals[0]);
                    let shape = VecShape::from_lane(ty).unwrap();
                    let v = if vals.iter().all(|&x| x == vals[0]) {
                        if let Some((_, bits)) = const_of(f, vals[0]) {
                            let (i, c) = make_vconst(f, crate::fold::vsplat(shape, bits));
                            em.vph_insts.push(i);
                            c
                        } else {
                            let x = em.uni(f, vals[0], Ctx::Hoist);
                            push(f, &mut em.vph_insts, InstData::Splat { shape, arg: x }, Type::V128)
                        }
                    } else if vals.iter().all(|&x| const_of(f, x).is_some()) {
                        let mut bits = 0u128;
                        for l in 0..lanes {
                            let (_, c) = const_of(f, vals[l % g]).unwrap();
                            bits = crate::fold::set_lane(shape, bits, l as u32, c);
                        }
                        let (i, c) = make_vconst(f, bits);
                        em.vph_insts.push(i);
                        c
                    } else {
                        let x0 = em.uni(f, vals[0], Ctx::Hoist);
                        let mut v = push(f, &mut em.vph_insts, InstData::Splat { shape, arg: x0 }, Type::V128);
                        for (lane, &val) in vals.iter().enumerate().skip(1) {
                            let xg = em.uni(f, val, Ctx::Hoist);
                            v = push(
                                f,
                                &mut em.vph_insts,
                                InstData::InsertLane { shape, lane: lane as u8, args: [v, xg] },
                                Type::V128,
                            );
                        }
                        if g < lanes {
                            let mut idx = [0u8; 16];
                            for (byte_i, slot) in idx.iter_mut().enumerate() {
                                let lane = byte_i / wb;
                                let byte = byte_i % wb;
                                *slot = ((lane % g) * wb + byte) as u8;
                            }
                            v = push(f, &mut em.vph_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128);
                        }
                        v
                    };
                    [v; MAX_UF]
                }
                GroupExpr::Load { inst0, flags } => {
                    let InstData::Load { addr, offset, .. } = *f.inst(*inst0) else { unreachable!() };
                    let a = em.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::Load { ty: Type::V128, flags, addr: a, offset: offset + 16 * u as i32 },
                            Type::V128,
                        );
                    }
                    p
                }
                GroupExpr::Binary { op, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VBinary { op: *op, shape: *shape, args: [va, vb] },
                            Type::V128,
                        );
                    }
                    p
                }
                GroupExpr::Unary { op, shape, arg } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let va = gvecs[*arg][u as usize];
                        p[u as usize] = match op {
                            UnaryOp::NonNull | UnaryOp::Bitcast => va,
                            _ => push(f, &mut em.vb_insts, InstData::VUnary { op: *op, shape: *shape, arg: va }, Type::V128),
                        };
                    }
                    p
                }
                GroupExpr::Icmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VIcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            Type::V128,
                        );
                    }
                    p
                }
                GroupExpr::Fcmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VFcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            Type::V128,
                        );
                    }
                    p
                }
                GroupExpr::Select { cond, a, b } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (m, va, vb) = (gvecs[*cond][u as usize], gvecs[*a][u as usize], gvecs[*b][u as usize]);
                        p[u as usize] = push(f, &mut em.vb_insts, InstData::VSelect { args: [m, va, vb] }, Type::V128);
                    }
                    p
                }
            };
            gvecs.push(parts);
        }
        for gs in &gp.stores {
            let InstData::Store { addr, offset, .. } = *f.inst(gs.inst0) else { unreachable!() };
            let a = em.uni(f, addr, Ctx::Body);
            let flags = gs.flags.widened();
            for u in 0..uf {
                let v = gvecs[gs.val][u as usize];
                let si = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: offset + 16 * u as i32 }, &[]);
                em.vb_insts.push(si);
            }
        }
    } else {
        for &i in &plan.body {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let a = em.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    for u in 0..uf {
                        let v = em.vec(f, value, u);
                        let si = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: offset + 16 * u as i32 }, &[]);
                        em.vb_insts.push(si);
                    }
                }
                _ => {
                    if f.num_results(i) == 1 {
                        let r = f.first_result(i);
                        if matches!(plan.kinds.get(&r), Some(Kind::Vec | Kind::Mask | Kind::PackedDwords)) {
                            em.emit_vec_inst(f, i);
                        }
                    }
                }
            }
        }
    }
    // Reductions.
    let mut vacc_next: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    let mut acc_init: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let t = lane_ty_of(f, upd);
                let shape = VecShape::from_lane(t).unwrap();
                let (update_op, input) = match (op, f.value_inst_data(f.resolve(x))) {
                    (BinaryOp::Iadd | BinaryOp::Isub, Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }))
                        if plan.kinds.get(&f.resolve(arg)) == Some(&Kind::Mask) =>
                    {
                        // A true vector comparison lane is -1, not 1.
                        (if op == BinaryOp::Iadd { BinaryOp::Isub } else { BinaryOp::Iadd }, arg)
                    }
                    _ => (op, x),
                };
                for u in 0..uf {
                    let vx = match plan.widen[k] {
                        Some(wd) => {
                            let narrow = em.vec(f, wd.src, u);
                            em.widen_pairs(f, narrow, f.value_type(wd.src), t, wd.signed)
                        }
                        None => em.vec(f, input, u),
                    };
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: update_op, shape, args: [vacc[k][u as usize], vx] }, Type::V128);
                }
                // Initial accumulators: zero for sums (r0 added at the end),
                // splat(r0) for min/max.
                let init = match op {
                    BinaryOp::Iadd | BinaryOp::Isub => {
                        let (i, z) = make_vconst(f, 0);
                        em.vph_insts.push(i);
                        z
                    }
                    _ => push(f, &mut em.vph_insts, InstData::Splat { shape, arg: em.gparams[k] }, Type::V128),
                };
                acc_init[k] = [init; MAX_UF];
            }
            ParamKind::ZeroRed { val, .. } => {
                let vt = f.value_type(val);
                let shape = VecShape::from_lane(vt).unwrap();
                for u in 0..uf {
                    let vv = em.vec(f, val, u);
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [vacc[k][u as usize], vv] }, Type::V128);
                }
                let (i, z) = make_vconst(f, 0);
                em.vph_insts.push(i);
                acc_init[k] = [z; MAX_UF];
            }
            _ => {}
        }
    }
    // Vector loop latch.
    let mut next_iv = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let inc = konst(f, &mut em.vb_insts, t, mask(t, (step as i128 * vw as i128) as u128));
            next_iv[k] = push(f, &mut em.vb_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.vparams[k], inc] }, t);
        }
    }
    let cont = push(f, &mut em.vb_insts, InstData::Icmp { cc: IntCC::Ne, args: [next_iv[plan.iv], ind_end[plan.iv]] }, Type::I8);
    let mut loop_args: Vec<Value> = Vec::new();
    let mut init_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => {
                loop_args.push(next_iv[k]);
                init_args.push(em.gparams[k]);
            }
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } => {
                for u in 0..uf as usize {
                    loop_args.push(vacc_next[k][u]);
                    init_args.push(acc_init[k][u]);
                }
            }
            ParamKind::Same => {}
        }
    }
    let then_dest = f.block_call(vb, &loop_args);
    let else_dest = f.block_call(mid, &[]);
    let bi = f.make_inst(InstData::Brif { cond: cont, then_dest, else_dest }, &[]);
    em.vb_insts.push(bi);

    // ---- middle block: reduce, re-enter the scalar loop.
    let mut mid_insts: Vec<Inst> = Vec::new();
    // The parts' accumulators as one: `(a0 op a1) op (a2 op a3)`.
    let join = |f: &mut Function, out: &mut Vec<Inst>, op: BinaryOp, shape: VecShape, parts: &[Value; MAX_UF]| {
        let mut vs: SmallVec<[Value; MAX_UF]> = parts[..uf as usize].iter().copied().collect();
        while vs.len() > 1 {
            vs = vs.chunks(2).map(|c| match *c {
                [a, b] => push(f, out, InstData::VBinary { op, shape, args: [a, b] }, Type::V128),
                _ => c[0],
            }).collect();
        }
        vs[0]
    };
    let mut final_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } => final_args.push(next_iv[k]),
            ParamKind::Same => final_args.push(em.gparams[k]),
            ParamKind::Red { op, upd, .. } => {
                let t = lane_ty_of(f, upd);
                let shape = VecShape::from_lane(t).unwrap();
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let v = join(f, &mut mid_insts, comb, shape, &vacc_next[k]);
                let r = push(f, &mut mid_insts, InstData::VReduce { op: comb, shape, arg: v }, t);
                let fin = match op {
                    BinaryOp::Iadd | BinaryOp::Isub => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], r] }, t)
                    }
                    _ => r,
                };
                final_args.push(fin);
            }
            ParamKind::ZeroRed { kind, val, .. } => {
                let vt = f.value_type(val);
                let shape = VecShape::from_lane(vt).unwrap();
                let pt = ptys[k];
                let v = join(f, &mut mid_insts, BinaryOp::Bor, shape, &vacc_next[k]);
                let rmax = push(f, &mut mid_insts, InstData::VReduce { op: BinaryOp::Umax, shape, arg: v }, vt);
                let z = konst(f, &mut mid_insts, vt, 0);
                let fin = match kind {
                    ZeroRedKind::AllZeroAnd => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Band, args: [em.gparams[k], az] }, pt)
                    }
                    ZeroRedKind::AllZeroSelect => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        let pz = konst(f, &mut mid_insts, pt, 0);
                        push(f, &mut mid_insts, InstData::Select { cond: az, args: [em.gparams[k], pz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroOr => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Bor, args: [em.gparams[k], nz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroSelect => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        let p1 = konst(f, &mut mid_insts, pt, 1);
                        push(f, &mut mid_insts, InstData::Select { cond: nz, args: [p1, em.gparams[k]] }, pt)
                    }
                };
                final_args.push(fin);
            }
        }
    }
    let dest = f.block_call(rest, &final_args);
    let j = match &plan.exit {
        None => f.make_inst(InstData::Jump { dest }, &[]),
        // The test of the last vector iteration, on the value its induction reached.
        Some((exit, args)) => {
            let stay = push(f, &mut mid_insts, InstData::Icmp { cc: plan.cc, args: [next_iv[plan.iv], n] }, Type::I8);
            let args: SmallVec<[Value; 4]> = args.iter().map(|a| match *a {
                ExitArg::Inv(v) => v,
                ExitArg::Next(k) => final_args[k],
            }).collect();
            let leave = f.block_call(*exit, &args);
            f.make_inst(InstData::Brif { cond: stay, then_dest: dest, else_dest: leave }, &[])
        }
    };
    mid_insts.push(j);
    // Vector preheader.
    let dest = f.block_call(vb, &init_args);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    em.vph_insts.push(j);
    // Guard terminator.
    let then_dest = f.block_call(vph, &[]);
    let else_dest = f.block_call(rest, &em.gparams.clone());
    let t = f.make_inst(InstData::Brif { cond: guard, then_dest, else_dest }, &[]);
    em.g_insts.push(t);

    f.blocks[g.index()].insts = std::mem::take(&mut em.g_insts);
    f.blocks[vph.index()].insts = std::mem::take(&mut em.vph_insts);
    f.blocks[vb.index()].insts = std::mem::take(&mut em.vb_insts);
    f.blocks[mid.index()].insts = mid_insts;
    let pos = f.layout.iter().position(|&x| x == rest).unwrap();
    f.layout.splice(pos..pos, [g, vph, vb, mid]);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const LOOP: &str = r#"
data @bytes local data align 16 zero 192
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned from
  seven = iconst.i32 7
  y = iadd x, seven
  store aligned y, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64) export {
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  call @kernel(dst, src, n)
  return
}
"#;

    fn optimize(source: &str) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        let changed = crate::run_pass("loop_vectorize", optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    fn check(source: &str, overlap_checks: usize, displacements: &[i64]) {
        let (original, optimized, changed) = optimize(source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let checks = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. }));
        assert_eq!(checks.count(), overlap_checks, "{f}");
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, flags, .. }
            if !flags.contains(MemFlags::ALIGNED) && !flags.contains(MemFlags::BOOL))));
        let driver = original.decls.func_by_name("drive").unwrap();
        for &displacement in displacements {
            for n in [0, 1, 7, 8, 9, 16] {
                let args = [Val::i64(displacement), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn distinct_noalias_arguments_need_no_range_checks() {
        let restricted = LOOP.replace("block0(dst:", "  noalias_args 0 1\nblock0(dst:");
        check(&restricted, 0, &[64]);
        let boolean_load = restricted.replace("load.i32 aligned", "load.i32 bool aligned");
        check(&boolean_load, 0, &[64]);
    }

    #[test]
    fn overlapping_loop_ranges_still_need_a_guard() {
        check(LOOP, 2, &[0, 4, 64]);
        let same_root = LOOP.replace("block0(dst:", "  noalias_args 0\nblock0(dst:")
            .replace("from = iadd src, offset", "from = iadd dst, offset")
            .replace("store aligned y, to", "store aligned y, to+32");
        check(&same_root, 2, &[0, 64]);
        // At +4 (< 16 * uf = 32), the ranges overlap whenever K != 0: keep scalar.
        let always_overlapping = same_root.replace("store aligned y, to+32", "store aligned y, to+4");
        assert!(!optimize(&always_overlapping).2);
    }

    #[test]
    fn volatile_reads_block_vectorization_even_when_unused() {
        let source = LOOP.replace("  x = load", "  observed = load.i32 volatile from\n  x = load");
        assert!(!optimize(&source).2);
    }

    #[test]
    fn simd_widens_packed_unsigned_loads_in_reductions() {
        let source = r#"
data @samples local rodata align 1 = "\00\00\00\00\ff\ff\ff\ff\00\00\00\80\ff\ff\ff\7f\42\00\00\00\00\00\00\80\01\00\00\00\ff\ff\ff\ff\02\00\00\00"
func @kernel(PTR, PTR) -> i64 export {
block0(p: PTR, end: PTR):
  zero = iconst.i64 0
  jump block1(p, zero, zero, zero)
block1(cur: PTR, sum: i64, squares: i64, count: i64):
  ptr = nonnull.PTR cur
  more = icmp ne ptr, end
  brif more, block2, block3
block2:
  x = load.i32 cur
  wide = uext.i64 x
  sq = imul wide, wide
  cut = iconst.i64 2147483648
  large = icmp uge wide, cut
  bit = uext.i64 large
  s1 = iadd sum, wide
  s2 = iadd squares, sq
  s3 = iadd count, bit
  four = iconst.PTR 4
  next = iadd ptr, four
  jump block1(next, s1, s2, s3)
block3:
  t = bxor sum, squares
  r = bxor t, count
  return r
}
func @drive(PTR) -> i64 export {
block0(n: PTR):
  base = symbol_addr @samples
  shift = iconst.PTR 2
  len = ishl n, shift
  end = iadd base, len
  r = call @kernel(base, end)
  return r
}
"#;
        for (target, prefix, pty, vectorized) in [
            ("x86_64-unknown-linux-gnu", "", "i64", true),
            ("wasm32-unknown-unknown", "ptr32\n", "i32", false),
            ("wasm32-unknown-unknown", "ptr32\nwasm_simd\n", "i32", true),
        ] {
            let original = parse_module(&format!("{prefix}{}", source.replace("PTR", pty))).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            crate::optimize_module_hooked_for_target(&mut optimized, crate::OptLevel::O3, None, target, crate::InlinePolicy::Default);
            verify_module(&optimized).unwrap();
            let kernel = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
            assert_eq!(kernel.layout_insts().any(|(_, i)| matches!(*kernel.inst(i), InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, .. })), vectorized, "{kernel}");
            // The interpreter's data addresses are above the wasm32 range.
            if pty == "i32" {
                continue;
            }
            let drive = original.decls.func_by_name("drive").unwrap();
            for n in 0..=9 {
                let args = [Val::i64(n)];
                let before = run_outcome(&original, drive, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, drive, &args, 1000)).unwrap();
            }
        }
    }

    /// `kernel(dst, src, n)` with both pointers `noalias`: an outer loop hands
    /// `p` (at first `dst`) along, the inner one stores `src[i] + 7` through
    /// `p[i + 1]`.
    fn carried(params: &str, entry: &str, latch: &str, setup: &str) -> String {
        format!(r#"
data @bytes local data align 16 zero 512
data @cell local data align 8 zero 8
func @kernel(i64, i64, i64) local {{
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
{setup}  jump block1(zero, {entry})
block1(round: i64, {params}):
  outer = iconst.i64 16
  again = icmp ult round, outer
  brif again, block2(zero), block5
block2(i: i64):
  go = icmp ult i, n
  brif go, block3, block4
block3:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd p0, offset
  x = load.i32 from
  seven = iconst.i32 7
  y = iadd x, seven
  store y, to+4
  next = iadd i, one
  jump block2(next)
block4:
  following = iadd round, one
  {latch}
block5:
  return
}}
func @drive(i64, i64) export {{
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  call @kernel(dst, src, n)
  return
}}
"#)
    }

    fn check_carried(source: &str, checks: usize) {
        let (original, optimized, changed) = optimize(source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let found = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })).count();
        assert_eq!(found, checks, "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0, 7, 8, 17, 32] {
            let args = [Val::i64(256), Val::i64(n)];
            let before = run_outcome(&original, driver, &args, 100_000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap();
        }
    }

    #[test]
    fn a_long_chain_of_loop_params_reaching_the_source_keeps_the_guard() {
        // `p0` is `dst` for eleven rounds, then `src`: the facts need one
        // round of propagation per link.
        let params: Vec<_> = (0..12).map(|k| format!("p{k}: i64")).collect();
        let shifted: Vec<_> = (1..12).chain([11]).map(|k| format!("p{k}")).collect();
        let latch = format!("jump block1(following, {})", shifted.join(", "));
        let entry = format!("{}src", "dst, ".repeat(11));
        check_carried(&carried(&params.join(", "), &entry, &latch, ""), 2);
        // The same chain without the second source needs none.
        check_carried(&carried(&params.join(", "), &format!("{}dst", "dst, ".repeat(11)), &latch, ""), 0);
    }

    #[test]
    fn a_reloaded_pointer_merged_with_a_param_keeps_the_guard() {
        // The entry edge carries `src` through memory: no root of its own.
        let setup = "  slot = symbol_addr @cell\n  store src, slot\n  reloaded = load.i64 slot\n";
        check_carried(&carried("p0: i64", "reloaded", "jump block1(following, dst)", setup), 2);
        let direct = "jump block1(following, src)";
        check_carried(&carried("p0: i64", "dst", direct, ""), 2);
    }

    #[test]
    fn a_pointer_difference_keeps_the_guard() {
        // `dst + (src - dst)` is `src`.
        let latch = "gap = isub src, dst\n  across = iadd dst, gap\n  jump block1(following, across)";
        check_carried(&carried("p0: i64", "dst", latch, ""), 2);
    }

    /// A wasm32 loop `dst[i] = src[i] OP k` (`u32` lanes) and a reduction
    /// `acc = RED(acc, src[i])`, through `loop_vectorize`.
    fn wasm32_kernel(op: &str, red: &str) -> String {
        format!(
            r#"
ptr32
wasm_simd
func @kernel(i32, i32, i32) -> i32 export {{
block0(src: i32, dst: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  two = iconst.i32 2
  offset = ishl i, two
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned notrap from
  k = iconst.i32 3
  y = {op} x, k
  store aligned notrap y, to
  acc2 = {red} acc, x
  one = iconst.i32 1
  next = iadd i, one
  jump block1(next, acc2)
block3:
  return acc
}}
"#
        )
    }

    fn wasm32_vectorized(op: &str, red: &str) -> bool {
        let mut m = parse_module(&wasm32_kernel(op, red)).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        let f = m.bodies[k.index()].as_mut().unwrap();
        let changed = crate::run_pass("loop_vectorize", f, &cx);
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        for (_, i) in f.layout_insts() {
            assert!(wasm_simd_ok(f.inst(i)), "{:?} does not lower on wasm32:\n{f}", f.inst(i));
        }
        changed
    }

    #[test]
    fn wasm32_vectorizes_only_what_simd128_lowers() {
        assert!(wasm32_vectorized("iadd", "iadd"));
        assert!(wasm32_vectorized("bxor", "isub"));
        // No SIMD128 lane shifts in the backend; no min/max reductions.
        assert!(!wasm32_vectorized("ushr", "iadd"));
        assert!(!wasm32_vectorized("ishl", "iadd"));
        assert!(!wasm32_vectorized("sshr", "iadd"));
        assert!(!wasm32_vectorized("iadd", "smax"));
        assert!(!wasm32_vectorized("iadd", "umin"));
    }

    #[test]
    fn wasm32_vectorizes_only_with_simd128() {
        let v128_ops = |source: &str| {
            let mut m = parse_module(source).unwrap();
            crate::optimize_module(&mut m, crate::OptLevel::O3);
            verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
            f.layout_insts().filter(|&(_, i)| f.num_results(i) == 1 && f.value_type(f.first_result(i)) == Type::V128).count()
        };
        let with = wasm32_kernel("iadd", "iadd");
        assert!(v128_ops(&with) > 0);
        assert_eq!(v128_ops(&with.replace("wasm_simd\n", "")), 0);
    }

    /// The exported functions of `source` after the whole O3 pipeline.
    fn o3(source: &str) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        let mut optimized = original.clone();
        crate::optimize_module(&mut optimized, crate::OptLevel::O3);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    const ZIP: &str = r#"
data @bytes local data align 16 zero 2048
func @zip(i64, i64, i64) -> i64 export {
block0(src: i64, dst: i64, n: i64):
  three = iconst.i64 3
  len = ishl n, three
  end = iadd src, len
  zero = iconst.i64 0
  jump block1(src, dst, zero)
block1(p: i64, q: i64, i: i64):
  done = icmp eq p, end
  brif done, block3, block2
block2:
  x = load.i64 notrap p
  y = imul i, three
  z = iadd x, y
  store notrap z, q
  step = iconst.i64 8
  p2 = iadd p, step
  q2 = iadd q, step
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(p2, q2, i2)
block3:
  return i
}
func @drive(i64, i64) -> i64 export {
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  r = call @zip(src, dst, n)
  return r
}
"#;

    #[test]
    fn o3_vectorizes_a_pointer_zip_and_leaves_its_tail_alone() {
        let (original, optimized) = o3(ZIP);
        let f = optimized.body(optimized.decls.func_by_name("zip").unwrap()).unwrap();
        let loads = |ty: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: t, .. } if t == ty)).count();
        assert!(loads(Type::V128) >= 1, "{f}");
        // One scalar load: the rest is not unrolled.
        assert_eq!(loads(Type::I64), 1, "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for displacement in [0, 8, 24, 1024] {
            for n in (0..20).chain([63, 64, 65]) {
                let args = [Val::i64(displacement), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 10_000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 10_000)).unwrap();
            }
        }
    }

    #[test]
    fn o3_still_unrolls_what_the_vectorizer_declines() {
        // Float reductions keep their order.
        let source = r#"
func @sum(i64, i64) -> f64 export {
block0(p0: i64, end: i64):
  zero = fconst.f64 0x0
  jump block1(p0, zero)
block1(p: i64, acc: f64):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  x = load.f64 p
  sum = fadd acc, x
  step = iconst.i64 8
  next = iadd p, step
  jump block1(next, sum)
block3:
  return acc
}"#;
        let (_, optimized) = o3(source);
        let f = optimized.bodies[0].as_ref().unwrap();
        let loads = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::F64, .. })).count();
        assert_eq!(loads, 5, "{f}");
    }

    #[test]
    fn cold_loops_are_not_vectorized() {
        assert!(!optimize(&LOOP.replace("block2:", "block2: cold")).2);
    }

    /// Element type, its shift, and the IR bytes of a value, for the bounds-checked kernels.
    #[derive(Copy, Clone)]
    enum Elem {
        F64,
        F32,
        I32,
    }

    impl Elem {
        fn ty(self) -> &'static str {
            match self {
                Elem::F64 => "f64",
                Elem::F32 => "f32",
                Elem::I32 => "i32",
            }
        }
        fn shift(self) -> u32 {
            match self {
                Elem::F64 => 3,
                Elem::F32 | Elem::I32 => 2,
            }
        }
        fn bytes(self, x: f64) -> Vec<u8> {
            match self {
                Elem::F64 => x.to_le_bytes().to_vec(),
                Elem::F32 => (x as f32).to_le_bytes().to_vec(),
                Elem::I32 => (x as i32).to_le_bytes().to_vec(),
            }
        }
        /// `r` from `x = first[i]`, `y = second[i]` and `al = buffer[i]` (`d` = 0.375 for floats).
        fn compute(self, alpha: bool) -> String {
            let d = match self {
                Elem::F64 => "  d = fconst.f64 0x3fd8000000000000\n",
                Elem::F32 => "  d = fconst.f32 0x3ec00000\n",
                Elem::I32 => return "  r = iadd x, y\n".into(),
            };
            let scale = if alpha {
                format!("  al = load.{} notrap pd\n  m = fmul al, diff\n", self.ty())
            } else {
                format!("{d}  m = fmul d, diff\n")
            };
            format!("  diff = fsub y, x\n{scale}  r = fadd x, m\n")
        }
    }

    /// rustc's bounds-checked `buf[i] = f(first[i], second[i])` (`side`: one more block on the path), run by `drive` on `@mem`.
    fn guarded(e: Elem, alpha: bool, noalias: bool, side: &str, mem: &[Vec<f64>; 3]) -> String {
        let (ty, sh, compute) = (e.ty(), e.shift(), e.compute(alpha));
        let restrict = if noalias { "  noalias_args 0 2 4\n" } else { "" };
        let (side_jump, side_block) = if side.is_empty() {
            ("block2".to_string(), String::new())
        } else {
            ("block8".to_string(), format!("block8:\n{side}"))
        };
        let data = mem_data(e, mem);
        format!(
            r#"
decl @panic_bounds(i64, i64) import
decl @panic_none() import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i64) local {{
{restrict}block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64, sel: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ugt nbuf, i
  brif go, block4, block5
block2:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  pa = iadd a, off
  x = load.{ty} notrap pa
  okb = icmp ugt nb, i
  brif okb, block3, block6
block3:
  pb = iadd b, off
  y = load.{ty} notrap pb
  pd = iadd buf, off
{compute}  store notrap r, pd
  jump block1(next)
block4:
  one = iconst.i64 1
  next = iadd i, one
  oka = icmp ugt na, i
  brif oka, {side_jump}, block7
block5:
  return
block6: cold
  call @panic_bounds(i, nb)
  trap 1
block7: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_none()
  trap 2
{side_block}}}
func @drive(i64, i64, i64, i64, i64) export {{
block0(nbuf: i64, na: i64, nb: i64, sel: i64, disp: i64):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  b = iadd buf, disp
  call @kernel(buf, nbuf, a, na, b, nb, sel)
  return
}}
"#
        )
    }

    /// `@mem`'s bytes: each of `mem` in 256 bytes of `e`.
    fn mem_data(e: Elem, mem: &[Vec<f64>; 3]) -> String {
        let mut bytes = Vec::new();
        for part in mem {
            let mut b: Vec<u8> = part.iter().flat_map(|&x| e.bytes(x)).collect();
            b.resize(256, 0);
            bytes.extend(b);
        }
        bytes.iter().map(|b| format!("\\{b:02x}")).collect()
    }

    fn default_mem() -> [Vec<f64>; 3] {
        [
            (0..32).map(|j| 0.5 * (j % 3) as f64).collect(),
            (0..32).map(|j| j as f64 * 0.25 + 1.0).collect(),
            (0..32).map(|j| 3.0 - 1.5 * j as f64).collect(),
        ]
    }

    /// The module before and after `loop_vectorize` runs on `kernel`, and whether it changed.
    fn vectorize_kernel(source: &str) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        let changed = crate::run_pass("loop_vectorize", optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    fn vector_ops(m: &Module) -> Vec<InstData> {
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        f.layout_insts().map(|(_, i)| *f.inst(i)).filter(|d| matches!(d, InstData::VBinary { .. } | InstData::VSelect { .. })).collect()
    }

    fn steps(m: &Module, args: &[Val]) -> u64 {
        let mut it = forge_interp::Interpreter::new(m);
        it.step_limit = 100_000;
        let _ = it.call(m.decls.func_by_name("drive").unwrap(), args);
        it.steps
    }

    /// Every `(nbuf, na, nb, sel)` from short to long, the checked slices shorter, equal and longer; some take the vector loop.
    fn grid(source: &str, sels: &[i64], disps: &[i64]) {
        let (original, optimized, _) = vectorize_kernel(source);
        let driver = original.decls.func_by_name("drive").unwrap();
        let (mut panics, mut faster) = (0, 0);
        for &disp in disps {
            for nbuf in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32] {
                for na in [0, 1, nbuf - 1, nbuf, nbuf + 3, nbuf / 2, 8, 32] {
                    for nb in [nbuf, 0, nbuf - 1, nbuf - 5, 2, 17, 32] {
                        let (na, nb) = (na.clamp(0, 32), nb.clamp(0, 32));
                        for &sel in sels {
                            let args = [Val::i64(nbuf), Val::i64(na), Val::i64(nb), Val::i64(sel), Val::i64(disp)];
                            let before = run_outcome(&original, driver, &args, 100_000);
                            assert!(!matches!(before.result, Err(ref t) if t.is_ub()), "{args:?}: {:?}", before.result);
                            panics += before.result.is_err() as usize;
                            let after = run_outcome(&optimized, driver, &args, 100_000);
                            check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                            faster += (steps(&optimized, &args) * 2 < steps(&original, &args)) as usize;
                        }
                    }
                }
            }
        }
        assert!(panics > 0 && faster > 0, "{panics} panics, {faster} faster");
    }

    #[test]
    fn bounds_checked_f64_lerp_is_versioned_and_vectorized() {
        let source = guarded(Elem::F64, false, true, "", &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let ops = vector_ops(&optimized);
        for op in [BinaryOp::Fsub, BinaryOp::Fmul, BinaryOp::Fadd] {
            assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: VecShape::F64x2, .. } if o == op)), "{op:?}");
        }
        grid(&source, &[0], &[512]);
        grid(&guarded(Elem::F64, true, true, "", &default_mem()), &[0], &[512]);
    }

    #[test]
    fn bounds_checked_f32_and_i32_loops_are_vectorized() {
        for (e, shape) in [(Elem::F32, VecShape::F32x4), (Elem::I32, VecShape::I32x4)] {
            let source = guarded(e, false, true, "", &default_mem());
            let (_, optimized, changed) = vectorize_kernel(&source);
            assert!(changed);
            assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { shape: s, .. } if s == shape)));
            grid(&source, &[0], &[512]);
        }
    }

    /// 0xtlt/forge#191: `buffer = [0.0, 0.5, 1.0]`, `first = [2.0; 3]`, `second = [4.0; 2]` panics at 2 leaving `[2.0, 3.0, 1.0]`.
    #[test]
    fn a_failing_bounds_check_runs_the_scalar_loop_up_to_the_panic() {
        let mem = [vec![0.0, 0.5, 1.0], vec![2.0; 3], vec![4.0; 2]];
        let source = guarded(Elem::F64, true, true, "", &mem);
        let (original, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let driver = optimized.decls.func_by_name("drive").unwrap();
        let args = [Val::i64(3), Val::i64(3), Val::i64(2), Val::i64(0), Val::i64(512)];
        let after = run_outcome(&optimized, driver, &args, 10_000);
        assert_eq!(after.result, Err(forge_interp::Trap::User(1)));
        assert_eq!(after.log.len(), 1, "{:?}", after.log);
        let mem = &after.data.iter().find(|(n, _)| n == "mem").unwrap().1;
        let buf: Vec<f64> = (0..3).map(|k| f64::from_le_bytes(mem[k * 8..k * 8 + 8].try_into().unwrap())).collect();
        assert_eq!(buf, [2.0, 3.0, 1.0]);
        check_refines(&run_outcome(&original, driver, &args, 10_000), &after).unwrap();
        // The same panic inside the vector range, and in the scalar epilogue after it.
        let long = [(0..32).map(|j| (j % 3) as f64 * 0.5).collect(), vec![2.0; 32], vec![4.0; 32]];
        let (original, optimized, _) = vectorize_kernel(&guarded(Elem::F64, true, true, "", &long));
        for (n, short) in [(33, 20), (32, 31), (17, 16), (9, 8)] {
            let args = [Val::i64(n.min(32)), Val::i64(32), Val::i64(short), Val::i64(0), Val::i64(512)];
            let before = run_outcome(&original, driver, &args, 10_000);
            assert!(before.result.is_err() || n <= short);
            check_refines(&before, &run_outcome(&optimized, driver, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn loop_invariant_tests_on_the_path_are_versioned() {
        // `let Some(k) = sel else { panic!() }` lowered to a switch, then a brif on an invariant compare.
        let switch = "  switch sel, block9 [1: block2, 0: block9]\n";
        let source = guarded(Elem::F64, false, true, switch, &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        assert!(!vector_ops(&optimized).is_empty());
        grid(&source, &[0, 1, 2], &[512]);
        let default = "  switch sel, block2 [3: block9, 7: block9]\n";
        grid(&guarded(Elem::F64, false, true, default, &default_mem()), &[0, 3, 7], &[512]);
        let brif = "  small = iconst.i64 5\n  lt = icmp ult sel, small\n  brif lt, block9, block2\n";
        let source = guarded(Elem::F64, false, true, brif, &default_mem());
        assert!(vectorize_kernel(&source).2);
        grid(&source, &[0, 5, 6], &[512]);
        // `i + 1 < nbuf + 1` is a range check on a shifted induction.
        let shifted = "  k1 = iadd i, one\n  n1 = iadd nbuf, one\n  in = icmp ult k1, n1\n  brif in, block2, block9\n";
        let source = guarded(Elem::F64, false, true, shifted, &default_mem());
        assert!(vectorize_kernel(&source).2);
        grid(&source, &[0], &[512]);
    }

    /// `for (i, al) in buf.iter_mut().enumerate() { *al = first[i] + *al * (second[i] - first[i]) }` once jump threading
    /// has run: the pointer induction exits, `Option`'s pointer is tested in a later block, the index is bounds-checked.
    #[test]
    fn an_enumerated_pointer_iterator_is_versioned() {
        let data = mem_data(Elem::F32, &default_mem());
        let source = format!(
            r#"
decl @panic_bounds(i64, i64) import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64) local {{
  noalias_args 0 2 4
block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64):
  p0 = nonnull.i64 buf
  two = iconst.i64 2
  len = ishl nbuf, two
  end = iadd p0, len
  zero = iconst.i64 0
  jump block1(p0, zero)
block1(p: i64, i: i64):
  q = nonnull.i64 p
  done = icmp eq end, q
  brif done, block5, block2
block2:
  four = iconst.i64 4
  p2 = iadd four, q
  one = iconst.i64 1
  i2 = iadd one, i
  jump block3
block3:
  brif q, block4, block5
block4:
  oka = icmp ugt na, i
  brif oka, block6, block8
block5:
  return
block6:
  off = ishl i, two
  pa = iadd a, off
  x = load.f32 notrap pa
  al = load.f32 notrap q
  okb = icmp ugt nb, i
  brif okb, block7, block9
block7:
  pb = iadd b, off
  y = load.f32 notrap pb
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  store notrap r, q
  jump block1(p2, i2)
block8: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_bounds(i, nb)
  trap 1
}}
func @drive(i64, i64, i64, i64, i64) export {{
block0(nbuf: i64, na: i64, nb: i64, sel: i64, disp: i64):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  b = iadd buf, disp
  call @kernel(buf, nbuf, a, na, b, nb)
  return
}}
"#
        );
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })));
        grid(&source, &[0], &[512]);

        // Inlining can expose the Option merge after the early threading
        // pipeline has already run. The late pipeline must thread it before
        // asking the vectorizer to recognize the loop.
        let merged = source
            .replace("brif done, block5, block2", "brif done, block10, block2")
            .replace(
                "  jump block3\nblock3:\n  brif q, block4, block5\n",
                "  some = iconst.i8 1\n  jump block3(some, p2, i2)\nblock10:\n  none = iconst.i8 0\n  jump block3(none, p, i)\nblock3(option: i8, next_p: i64, next_i: i64):\n  switch option, block11 [0: block5, 1: block4]\nblock11:\n  trap 0\n",
            )
            .replace("jump block1(p2, i2)", "jump block1(next_p, next_i)");
        assert_ne!(merged, source);
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut optimized = parse_module(&merged).unwrap();
            verify_module(&optimized).unwrap();
            let cx = PassCtx { decls: &optimized.decls, level, attrs: None };
            let kernel = optimized.decls.func_by_name("kernel").unwrap();
            crate::run_passes(crate::pipeline_late(level), optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
            verify_module(&optimized).unwrap();
            assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })), "{level:?}:\n{}", optimized.body(kernel).unwrap());
        }
    }

    #[test]
    fn signed_and_lower_bound_checks_are_versioned() {
        let signed = "  s = icmp slt i, sel\n  brif s, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, signed, &default_mem()), &[0, 5, 40, -1, i64::MIN], &[512]);
        let lower = "  hundred = iconst.i64 100\n  kk = iadd i, hundred\n  lo = icmp uge kk, sel\n  brif lo, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, lower, &default_mem()), &[0, 100, 105, 200], &[512]);
        // `i + sel` wraps past zero after a few iterations when `sel` is near the top.
        let wraps = "  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp ugt kk, five\n  brif hi, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, wraps, &default_mem()), &[6, -4, -9, -30], &[512]);
        let signed_wraps = "  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp sgt kk, five\n  brif hi, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, signed_wraps, &default_mem()), &[6, i64::MAX - 3, i64::MAX - 9, i64::MAX - 30], &[512]);
    }

    #[test]
    fn overlapping_slices_fall_back_to_the_scalar_loop() {
        // No `noalias`: `second` at 256 + 8 overlaps `first`; at 0 or 8 it overlaps the stores.
        let source = guarded(Elem::F64, false, false, "", &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
        grid(&source, &[0], &[0, 8, 16, 248, 264, 512]);
    }

    #[test]
    fn side_exits_the_guard_cannot_decide_keep_the_loop_scalar() {
        // A data-dependent exit.
        let data = "  neg = fconst.f64 0x0\n  bad = fcmp lt x, neg\n  brif bad, block9, block3\n";
        let source = guarded(Elem::F64, false, true, "", &default_mem())
            .replace("  brif okb, block3, block6\n", &format!("  brif okb, block10, block6\nblock10:\n{data}"));
        assert!(!vectorize_kernel(&source).2);
        // A bound computed by a division after the header test: the guard may not divide early.
        let div = "  q = udiv nbuf, sel\n  in = icmp ult i, q\n  brif in, block2, block9\n";
        assert!(!vectorize_kernel(&guarded(Elem::F64, false, true, div, &default_mem())).2);
        // An induction that must keep equal to a bound holds for one iteration only.
        let eq = "  same = icmp eq i, sel\n  brif same, block2, block9\n";
        assert!(!vectorize_kernel(&guarded(Elem::F64, false, true, eq, &default_mem())).2);
    }

    #[test]
    fn static_self_overlap_forward_shift_stays_scalar() {
        // `for i in 0..r { a[i] = a[i + 1]; }` in the exact bounds-checked `base + (i + 1) * 8` form
        // produced for `bench/programs/fannkuch.rs:23`.
        let shifted_idx = r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64) local {
block0(base: i64, r: i64, len: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  p = nonnull.i64 base
  jump block1(zero)
block1(i: i64):
  go = icmp ugt r, i
  brif go, block2, block4
block2:
  ip1 = iadd one, i
  ok = icmp ugt len, ip1
  brif ok, block3, block5
block3:
  off1 = ishl ip1, three
  pa = iadd p, off1
  x = load.i64 notrap pa
  off0 = ishl i, three
  ps = iadd p, off0
  store notrap x, ps
  jump block1(ip1)
block4:
  return
block5: cold
  call @panic_bounds(ip1, len)
  trap 1
}
"#;
        let (_, opt, changed) = vectorize_kernel(shifted_idx);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());

        // Same loop with immediate offset `load.i64 notrap ps+8`.
        let imm_offset = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off = ishl i, three
  ps = iadd base, off
  x = load.i64 notrap ps+8
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(imm_offset);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());

        // Same loop with `iadd(ps, 8)`.
        let add_offset = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off = ishl i, three
  ps = iadd base, off
  pa = iadd ps, eight
  x = load.i64 notrap pa
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(add_offset);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    }

    #[test]
    fn static_self_overlap_backward_shift_stays_scalar() {
        // `for i in 0..r { a[i + 1] = a[i]; }`: negative offset difference (`-8`).
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off0 = ishl i, three
  pa = iadd base, off0
  x = load.i64 notrap pa
  ip1 = iadd i, one
  off1 = ishl ip1, three
  ps = iadd base, off1
  store notrap x, ps
  jump block1(ip1)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    }

    #[test]
    fn distinct_slices_shifted_copy_still_vectorizes() {
        // `for i in 0..r { a[i] = b[i + 1]; }`: different bases still vectorize.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(a: i64, b: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  ip1 = iadd i, one
  off1 = ishl ip1, three
  pb = iadd b, off1
  x = load.i64 notrap pb
  off0 = ishl i, three
  pa = iadd a, off0
  store notrap x, pa
  jump block1(ip1)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })), "{f}");
    }

    #[test]
    fn same_element_update_still_vectorizes_without_overlap_check() {
        // `for i in 0..r { a[i] = a[i] + 1; }` with two distinct address SSA values computing
        // the exact same address (`diff == 0`): vectorizes without emitting an overlap check.
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  base_p = iadd base, eight
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off0 = ishl i, three
  pa = iadd base, off0
  x = load.i64 notrap pa
  y = iadd x, one
  im1 = isub i, one
  off1 = ishl im1, three
  ps = iadd base_p, off1
  store notrap y, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        assert!(vector_ops(&opt).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I64x2, .. })));
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
    }

    #[test]
    fn shift_at_or_above_min_vector_width_keeps_runtime_check() {
        // `for i in 0..r { a[i] = a[i + 4]; }` on i64 (`diff == 32 == 16 * uf`):
        // does not overlap when `K == 4`, so it still vectorizes with a runtime check.
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  ip4 = iadd i, four
  off4 = ishl ip4, three
  pa = iadd base, off4
  x = load.i64 notrap pa
  off0 = ishl i, three
  ps = iadd base, off0
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
    }

    #[test]
    fn header_entry_pointer_ivs_diff0_overlap_and_gap_refine_scalar() {
        let drive = r#"
func @drive(i64, i64) export {
block0(disp: i64, n: i64):
  m = symbol_addr @mem
  b = iadd m, disp
  call @kernel(b, n)
  return
}
"#;
        let make = |q_init: &str, q_step: i64, load_addr: &str, preamble: &str| {
            format!(
                r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64) local {{
block0(base: i64, n: i64):
  zero = iconst.i64 0
  {preamble}
  jump block1(zero, base, {q_init})
block1(i: i64, p: i64, q: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  {load_addr}
  x = load.i64 pa
  one = iconst.i64 1
  y = iadd x, one
  store y, p
  next = iadd i, one
  eight = iconst.i64 8
  qs = iconst.i64 {q_step}
  pn = iadd p, eight
  qn = iadd q, qs
  jump block1(next, pn, qn)
block3:
  return
}}
{drive}"#
            )
        };
        let check = |src: &str, disps: &[i64], ns: &[i64]| -> (bool, usize) {
            let (orig, opt, changed) = vectorize_kernel(src);
            let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            let ule = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })).count();
            let driver = orig.decls.func_by_name("drive").unwrap();
            for &d in disps {
                for &n in ns {
                    let args = [Val::i64(d), Val::i64(n)];
                    let before = run_outcome(&orig, driver, &args, 100_000);
                    assert!(before.result.is_ok(), "{args:?}: {:?}", before.result);
                    let after = run_outcome(&opt, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}\n{f}"));
                }
            }
            (changed, ule)
        };

        // Two pointer IVs with identical entry address (`pa = q - 8*i` with q step 16 -> stride +8):
        // exercises header-entry substitution, skips overlap check, and refines scalar execution.
        let (changed, ule) = check(&make("base", 16, "pa = isub q, off", ""), &[0, 8, 64], &[0, 1, 3, 4, 5, 8, 9, 16, 33]);
        assert!(changed && ule == 0, "expected vectorized without overlap guard, got changed={changed} ule={ule}");

        // Entry difference +8 or -8: statically overlapping (< 16*uf) -> kept scalar.
        let (changed, _) = check(
            &make("b8", 16, "pa = isub q, off", "eightc = iconst.i64 8\n  b8 = iadd base, eightc"),
            &[0, 64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(!changed, "entry diff +8 must stay scalar");
        let (changed, _) = check(
            &make("bm8", 16, "pa = isub q, off", "eightc = iconst.i64 8\n  bm8 = isub base, eightc"),
            &[64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(!changed, "entry diff -8 must stay scalar");

        // Entry difference +32 (>= 16*uf): keeps runtime overlap check and refines scalar.
        let (changed, ule) = check(
            &make("b32", 16, "pa = isub q, off", "c32 = iconst.i64 32\n  b32 = iadd base, c32"),
            &[0, 64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(changed && ule >= 2, "entry diff +32 must keep runtime overlap guard");

        // Reversed load (`q` steps -8) with same start as forward store: must keep runtime check.
        let (changed, ule) = check(&make("base", -8, "pa = iadd q, zero", ""), &[256], &[0, 1, 4, 8, 16, 31]);
        assert!(!changed || ule >= 2, "reversed load vs forward store must never skip overlap guard");
    }

    #[test]
    fn vectorizes_saturating_sub_and_bool_all_zero_reduction_u8_and_u16() {
        // 1. u8 evaporate kernel: `*s = s.saturating_sub(1); all_zero &= (*s == 0)`
        //    using `overflow.usub` + `select` and `band(all_zero, icmp eq v, 0)`.
        let u8_src = r#"
data @buf local data align 16 zero 128
func @kernel(i64, i64, i8) -> i8 local {
block0(ptr: i64, n: i64, init_az: i8):
  z = iconst.i64 0
  jump block1(z, init_az)
block1(i: i64, az: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd ptr, i
  s = load.i8 p
  one8 = iconst.i8 1
  z8 = iconst.i8 0
  val, of = usub_overflow s, one8
  v = select of, z8, val
  store v, p
  isz = icmp eq v, z8
  naz = band az, isz
  one64 = iconst.i64 1
  ni = iadd i, one64
  jump block1(ni, naz)
block3:
  return az
}
func @drive(i64, i8, i64, i8, i8) -> i8, i64 export {
block0(n: i64, fill: i8, pos: i64, special: i8, init_az: i8):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd base, i
  at = icmp eq i, pos
  val = select at, special, fill
  store val, p
  ni = iadd i, one
  jump block1(ni)
block3:
  az = call @kernel(base, n, init_az)
  jump block4(z, z)
block4(j: i64, sum: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  p2 = iadd base, j
  b = load.i8 p2
  be = uext.i64 b
  ns = iadd sum, be
  nj = iadd j, one
  jump block4(nj, ns)
block6:
  return az, sum
}
"#;
        let (orig, opt, changed) = vectorize_kernel(u8_src);
        assert!(changed, "u8 saturating_sub + all_zero loop should vectorize");
        let f_opt = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let text = forge_ir::print::function_to_string(f_opt, Some(&opt.decls));
        assert!(text.contains("vumax.i8x16") && text.contains("visub.i8x16"), "expected umax+isub:\n{text}");
        assert!(text.contains("vbor.i8x16") && text.contains("vreduce_umax.i8x16"), "expected bor+umax reduce:\n{text}");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            for (fill, pos, special, init_az) in [
                (0u8, 0i64, 0u8, 1i8),
                (1, 0, 1, 1),
                (1, n.saturating_sub(1), 2, 1),
                (1, n / 2, 255, 1),
                (255, 0, 0, 1),
                (1, 0, 1, 0),
            ] {
                let args = [Val::i64(n), Val::i8(fill as i8), Val::i64(pos), Val::i8(special as i8), Val::i8(init_az)];
                let before = run_outcome(&orig, drv, &args, 100_000);
                let after = run_outcome(&opt, drv, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("u8 n={n} fill={fill} pos={pos} sp={special}: {e}\n{text}"));
            }
        }

        // 2. u16 slice `select(s >= c, s - c, 0)` + `select(v == 0, az, 0)` (mixed i16 lane + i8 bool).
        let u16_src = r#"
data @buf local data align 16 zero 256
func @kernel(i64, i64, i16) -> i8 local {
block0(ptr: i64, n: i64, sub: i16):
  z = iconst.i64 0
  one8 = iconst.i8 1
  jump block1(z, one8)
block1(i: i64, az: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 1
  off = ishl i, sh
  p = iadd ptr, off
  s = load.i16 p
  z16 = iconst.i16 0
  ge = icmp uge s, sub
  diff = isub s, sub
  v = select ge, diff, z16
  store v, p
  isz = icmp eq v, z16
  z8 = iconst.i8 0
  naz = select isz, az, z8
  ni = iadd i, sh
  jump block1(ni, naz)
block3:
  return az
}
func @drive(i64, i16, i16) -> i8, i64 export {
block0(n: i64, fill: i16, sub: i16):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, one
  p = iadd base, off
  store fill, p
  ni = iadd i, one
  jump block1(ni)
block3:
  az = call @kernel(base, n, sub)
  jump block4(z, z)
block4(j: i64, sum: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  off2 = ishl j, one
  p2 = iadd base, off2
  w = load.i16 p2
  we = uext.i64 w
  ns = iadd sum, we
  nj = iadd j, one
  jump block4(nj, ns)
block6:
  return az, sum
}
"#;
        let (orig16, opt16, changed16) = vectorize_kernel(u16_src);
        assert!(changed16, "u16 saturating_sub + all_zero loop should vectorize");
        let f16 = opt16.body(opt16.decls.func_by_name("kernel").unwrap()).unwrap();
        let text16 = forge_ir::print::function_to_string(f16, Some(&opt16.decls));
        assert!(text16.contains("vumax.i16x8") && text16.contains("visub.i16x8"), "{text16}");
        assert!(text16.contains("vbor.i16x8") && text16.contains("vreduce_umax.i16x8"), "{text16}");
        let drv16 = orig16.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 7, 8, 9, 15, 16, 17, 33] {
            for (fill, sub) in [(0u16, 1u16), (1, 1), (5, 5), (6, 5), (65535, 1), (65535, 65535)] {
                let args = [Val::i64(n), Val::new(Type::I16, fill as u128), Val::new(Type::I16, sub as u128)];
                let before = run_outcome(&orig16, drv16, &args, 100_000);
                let after = run_outcome(&opt16, drv16, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("u16 n={n} fill={fill} sub={sub}: {e}\n{text16}"));
            }
        }

        // Negative: `az` is also stored into the buffer (used outside its reduction update) -> must stay scalar!
        let neg_src = u8_src.replace("  store v, p\n", "  store az, p\n");
        let (_, _, neg_changed) = vectorize_kernel(&neg_src);
        assert!(!neg_changed, "reduction param used inside body must not vectorize");
    }

    #[test]
    fn grouped_stereo_f32x2_loop_vectorizes_and_refines() {
        let src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, f32, f32) local {
block0(dst: i64, src: i64, n: i64, gain_l: f32, gain_r: f32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  d0 = load.f32 pd
  s0 = load.f32 ps
  m0 = fmul s0, gain_l
  r0 = fadd d0, m0
  store r0, pd
  d1 = load.f32 pd+4
  s1 = load.f32 ps+4
  m1 = fmul s1, gain_r
  r1 = fadd d1, m1
  store r1, pd+4
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> f32 export {
block0(d_off: i64, s_off: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, d_off
  src = iadd base, s_off
  zero = iconst.i64 0
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  two = iconst.i64 2
  off = ishl k, two
  p = iadd base, off
  fk = stof.f32 k
  store fk, p
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  gl = fconst.f32 0x3e800000
  gr = fconst.f32 0x3f400000
  call @kernel(dst, src, n, gl, gr)
  z = fconst.f32 0x0
  jump block4(zero, z)
block4(j: i64, acc: f32):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  two2 = iconst.i64 2
  off2 = ishl j, two2
  p2 = iadd base, off2
  v = load.f32 p2
  acc2 = fadd acc, v
  one2 = iconst.i64 1
  jn = iadd j, one2
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(changed, "expected stereo f32x2 loop to vectorize:\n{f}");
        assert!(
            f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
            "expected v128 load:\n{f}"
        );
        let driver = orig.decls.func_by_name("drive").unwrap();
        // Test disjoint, in-place, and partially overlapping buffers across odd/even lengths.
        for &(doff, soff) in &[(0i64, 256i64), (0, 0), (0, 8), (8, 0)] {
            for &n in &[0i64, 1, 2, 3, 4, 5, 8, 9, 16, 17] {
                let args = [Val::i64(doff), Val::i64(soff), Val::i64(n)];
                let before = run_outcome(&orig, driver, &args, 100_000);
                assert!(before.result.is_ok(), "{args:?}: {:?}", before.result);
                let after = run_outcome(&opt, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}\n{f}"));
            }
        }
    }

    /// Regression test for B1(a): a compare tuple matched as a `select` mask
    /// produces lane masks (`0xFF`/`0x00`), which must never be reused from
    /// `memo` as the `0x01`/`0x00` byte value stored to memory.
    #[test]
    fn grouped_select_cond_not_reused_as_stored_value() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i64, i8) local {
block0(dst: i64, cmp_out: i64, src: i64, n: i64, k: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  one = iconst.i64 1
  off = ishl i, one
  pa = iadd src, off
  pd = iadd dst, off
  pc = iadd cmp_out, off
  a0 = load.i8 pa
  c0 = icmp ult a0, k
  r0 = select c0, a0, k
  store r0, pd
  store c0, pc
  a1 = load.i8 pa+1
  c1 = icmp ult a1, k
  r1 = select c1, a1, k
  store r1, pd+1
  store c1, pc+1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64, i64 export {
block0(n: i64):
  base = symbol_addr @mem
  c128 = iconst.i64 128
  c256 = iconst.i64 256
  dst = iadd base, c128
  cmp_out = iadd base, c256
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  p = iadd base, j
  jb = trunc.i8 j
  store jb, p
  jn = iadd j, one
  jump block1(jn)
block3:
  k = iconst.i8 20
  call @kernel(dst, cmp_out, base, n, k)
  total = ishl n, one
  jump block4(zero, zero, zero)
block4(m: i64, sum_d: i64, sum_c: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  pd = iadd dst, m
  pc = iadd cmp_out, m
  vd = load.i8 pd
  vc = load.i8 pc
  vde = uext.i64 vd
  vce = uext.i64 vc
  sd2 = iadd sum_d, vde
  sc2 = iadd sum_c, vce
  mn = iadd m, one
  jump block4(mn, sd2, sc2)
block6:
  return sum_d, sum_c
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 8, 16, 17, 32] {
            let args = [Val::i64(n)];
            let before = run_outcome(&orig, driver, &args, 100_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, driver, &args, 100_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{f}"));
        }
        assert!(!changed, "compare used as both select mask and stored i8 value must not reuse mask:\n{f}");
    }

    /// Regression test for B1(b): a loaded `0x01`/`0x00` byte tuple cached in
    /// `memo` must never be reused by `match_cond` as a `VSelect` lane mask.
    #[test]
    fn grouped_loaded_bool_not_reused_as_select_mask() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i64, i64, i8) local {
block0(cond_in: i64, echo_out: i64, src: i64, dst: i64, n: i64, k: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  one = iconst.i64 1
  off = ishl i, one
  pc = iadd cond_in, off
  pe = iadd echo_out, off
  pa = iadd src, off
  pd = iadd dst, off
  c0 = load.i8 pc
  store c0, pe
  a0 = load.i8 pa
  r0 = select c0, a0, k
  store r0, pd
  c1 = load.i8 pc+1
  store c1, pe+1
  a1 = load.i8 pa+1
  r1 = select c1, a1, k
  store r1, pd+1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64, i64 export {
block0(n: i64):
  base = symbol_addr @mem
  c64 = iconst.i64 64
  c128 = iconst.i64 128
  c192 = iconst.i64 192
  echo_out = iadd base, c64
  src = iadd base, c128
  dst = iadd base, c192
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  pc = iadd base, j
  pa = iadd src, j
  b1 = band j, one
  cb = trunc.i8 b1
  store cb, pc
  aa = iconst.i8 -86
  store aa, pa
  jn = iadd j, one
  jump block1(jn)
block3:
  k = iconst.i8 85
  call @kernel(base, echo_out, src, dst, n, k)
  total = ishl n, one
  jump block4(zero, zero, zero)
block4(m: i64, sum_e: i64, sum_d: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  pe = iadd echo_out, m
  pd = iadd dst, m
  ve = load.i8 pe
  vd = load.i8 pd
  vee = uext.i64 ve
  vde = uext.i64 vd
  se2 = iadd sum_e, vee
  sd2 = iadd sum_d, vde
  mn = iadd m, one
  jump block4(mn, se2, sd2)
block6:
  return sum_e, sum_d
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 8, 16, 17, 32] {
            let args = [Val::i64(n)];
            let before = run_outcome(&orig, driver, &args, 100_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, driver, &args, 100_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{f}"));
        }
        assert!(!changed, "loaded i8 bool must not be reused as VSelect mask:\n{f}");
    }

    /// Regression test for B2: a grouped stride-`G*B` loop that also carries a
    /// `ZeroRed` header parameter must be rejected cleanly by `analyze_grouped`
    /// instead of panicking during vector emission.
    #[test]
    fn grouped_loop_with_zero_red_param_does_not_panic() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i32, i32) -> i8 local {
block0(dst: i64, src: i64, n: i64, k0: i32, k1: i32):
  zero = iconst.i64 0
  z8 = iconst.i8 0
  jump block1(zero, z8)
block1(i: i64, any: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  r0 = iadd s0, k0
  r1 = iadd s1, k1
  store r0, pd
  store r1, pd+4
  z32 = iconst.i32 0
  nz = icmp ne s0, z32
  any1 = bor any, nz
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, any1)
block3:
  return any
}
func @drive(i64, i32) -> i8, i64 export {
block0(n: i64, fill: i32):
  base = symbol_addr @mem
  c256 = iconst.i64 256
  dst = iadd base, c256
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  off = ishl j, two
  p = iadd base, off
  store fill, p
  jn = iadd j, one
  jump block1(jn)
block3:
  k0 = iconst.i32 3
  k1 = iconst.i32 7
  any = call @kernel(dst, base, n, k0, k1)
  total = ishl n, one
  jump block4(zero, zero)
block4(m: i64, sum: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  off2 = ishl m, two
  p2 = iadd dst, off2
  v = load.i32 p2
  ve = sext.i64 v
  sum2 = iadd sum, ve
  mn = iadd m, one
  jump block4(mn, sum2)
block6:
  return any, sum
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(!changed, "grouped loop with ZeroRed header param must stay scalar:\n{f}");
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 4, 8, 9, 16] {
            for &fill in &[0i32, 5] {
                let args = [Val::i64(n), Val::i32(fill)];
                let before = run_outcome(&orig, driver, &args, 100_000);
                assert!(before.result.is_ok(), "n={n} fill={fill}: {:?}", before.result);
                let after = run_outcome(&opt, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} fill={fill}: {e}\n{f}"));
            }
        }
    }

    /// Differential coverage of grouped vectorization across multiple element
    /// types and group sizes (`i8`×4, `i16`×2, `i32`×2 with select, `f64`×2),
    /// plus verification that `MemFlags` are intersected across all lanes.
    #[test]
    fn grouped_vectorize_element_types_and_group_sizes_refine() {
        // 1. i8 x 4 (RGBA stride-4) with per-channel invariant offsets and add.
        let i8x4_src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i8, i8, i8, i8) local {
block0(dst: i64, src: i64, n: i64, c0: i8, c1: i8, c2: i8, c3: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i8 ps
  s1 = load.i8 ps+1
  s2 = load.i8 ps+2
  s3 = load.i8 ps+3
  r0 = iadd s0, c0
  r1 = iadd s1, c1
  r2 = iadd s2, c2
  r3 = iadd s3, c3
  store r0, pd
  store r1, pd+1
  store r2, pd+2
  store r3, pd+3
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 256
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  p = iadd base, k
  kb = trunc.i8 k
  store kb, p
  kn = iadd k, one
  jump block1(kn)
block3:
  c0 = iconst.i8 1
  c1 = iconst.i8 3
  c2 = iconst.i8 7
  c3 = iconst.i8 15
  call @kernel(dst, src, n, c0, c1, c2, c3)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  p2 = iadd base, j
  v = load.i8 p2
  ve = uext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 2. i16 x 2 (stride-4) with mixed lane MemFlags (`notrap` on lane 0 only).
        let i16x2_src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i16, i16) local {
block0(dst: i64, src: i64, n: i64, k0: i16, k1: i16):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i16 notrap ps
  s1 = load.i16 ps+2
  r0 = imul s0, k0
  r1 = imul s1, k1
  store notrap r0, pd
  store r1, pd+2
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, one
  p = iadd base, off
  kw = trunc.i16 k
  store kw, p
  kn = iadd k, one
  jump block1(kn)
block3:
  k0 = iconst.i16 3
  k1 = iconst.i16 5
  call @kernel(dst, src, n, k0, k1)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, one
  p2 = iadd base, off2
  v = load.i16 p2
  ve = uext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 3. i32 x 2 (stride-8) with grouped icmp + select.
        let i32x2_src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, i32, i32) local {
block0(dst: i64, src: i64, n: i64, lo: i32, hi: i32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  c0 = icmp slt s0, lo
  c1 = icmp slt s1, hi
  r0 = select c0, lo, s0
  r1 = select c1, hi, s1
  store r0, pd
  store r1, pd+4
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, two
  p = iadd base, off
  kw = trunc.i32 k
  store kw, p
  kn = iadd k, one
  jump block1(kn)
block3:
  lo = iconst.i32 10
  hi = iconst.i32 25
  call @kernel(dst, src, n, lo, hi)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, two
  p2 = iadd base, off2
  v = load.i32 p2
  ve = sext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 4. f64 x 2 (stride-16, G == lanes) complex/2D scale-add.
        let f64x2_src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, f64, f64) local {
block0(dst: i64, src: i64, n: i64, a: f64, b: f64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  four = iconst.i64 4
  off = ishl i, four
  pd = iadd dst, off
  ps = iadd src, off
  d0 = load.f64 pd
  s0 = load.f64 ps
  m0 = fmul s0, a
  r0 = fadd d0, m0
  store r0, pd
  d1 = load.f64 pd+8
  s1 = load.f64 ps+8
  m1 = fmul s1, b
  r1 = fadd d1, m1
  store r1, pd+8
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> f64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  lim = iconst.i64 64
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, three
  p = iadd base, off
  fk = stof.f64 k
  store fk, p
  kn = iadd k, one
  jump block1(kn)
block3:
  a = fconst.f64 0x3fd0000000000000
  b = fconst.f64 0x3fe8000000000000
  call @kernel(dst, src, n, a, b)
  z = fconst.f64 0x0
  jump block4(zero, z)
block4(j: i64, acc: f64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, three
  p2 = iadd base, off2
  v = load.f64 p2
  acc2 = fadd acc, v
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        for (name, src, offsets, lens) in [
            ("i8x4", i8x4_src, &[(0i64, 128i64), (0, 0), (0, 4), (4, 0)][..], &[0i64, 1, 3, 4, 8, 9, 16, 17][..]),
            ("i16x2", i16x2_src, &[(0, 128), (0, 0), (0, 4), (4, 0)], &[0, 1, 3, 4, 8, 9, 16, 17]),
            ("i32x2", i32x2_src, &[(0, 256), (0, 0), (0, 8), (8, 0)], &[0, 1, 2, 4, 5, 8, 9, 16]),
            ("f64x2", f64x2_src, &[(0, 256), (0, 0), (0, 16), (16, 0)], &[0, 1, 2, 3, 4, 5, 8, 9]),
        ] {
            let (orig, opt, changed) = vectorize_kernel(src);
            let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            assert!(changed, "{name}: expected grouped loop to vectorize:\n{f}");
            assert!(
                f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
                "{name}: expected v128 load:\n{f}"
            );
            if name == "i16x2" {
                for (_, i) in f.layout_insts() {
                    match *f.inst(i) {
                        InstData::Load { ty: Type::V128, flags, .. } => {
                            assert!(!flags.contains(MemFlags::NOTRAP), "v128 load must intersect lane flags:\n{f}");
                        }
                        InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 => {
                            assert!(!flags.contains(MemFlags::NOTRAP), "v128 store must intersect lane flags:\n{f}");
                        }
                        _ => {}
                    }
                }
            }
            let driver = orig.decls.func_by_name("drive").unwrap();
            for &(doff, soff) in offsets {
                for &n in lens {
                    let args = [Val::i64(doff), Val::i64(soff), Val::i64(n)];
                    let before = run_outcome(&orig, driver, &args, 100_000);
                    assert!(before.result.is_ok(), "{name} {args:?}: {:?}", before.result);
                    let after = run_outcome(&opt, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{name} {args:?}: {e}\n{f}"));
                }
            }
        }
    }

    #[test]
    fn a_forward_access_offset_near_i32_max_stays_scalar() {
        // The second v128 part is at `offset + 16`: an i32 offset that close
        // to its maximum cannot name it without wrapping.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 notrap from
  store notrap x, to+2147483647
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        // The same loop with a plain offset still vectorizes.
        assert!(vectorize_kernel(&source.replace("to+2147483647", "to")).2);
    }

    #[test]
    fn a_reversed_load_offset_near_i32_min_stays_scalar() {
        // A reversed load's first part is already at `offset - (16 - 4)`.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = isub src, offset
  to = iadd dst, offset
  x = load.i32 notrap from-2147483643
  store notrap x, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        assert!(vectorize_kernel(&source.replace("from-2147483643", "from")).2);
    }

    #[test]
    fn a_grouped_store_offset_near_i32_max_stays_scalar() {
        // Grouped stores emit their second v128 at `offset + 16` too.
        let source = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, i32, i32) local {
block0(dst: i64, src: i64, n: i64, a: i32, b: i32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  r0 = iadd s0, a
  r1 = iadd s1, b
  four = iconst.i64 4
  pd2 = iadd pd, four
  store r0, pd+2147483647
  store r1, pd2+2147483647
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        assert!(vectorize_kernel(&source.replace("+2147483647", "")).2);
    }

    /// Element values for the bottom-tested kernels: pseudo-random, with the extremes of every lane width among them.
    fn fold_values(n: usize) -> Vec<u64> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                match i % 13 {
                    3 => u64::MAX,
                    5 => 0x8000_0000_8000_8080,
                    8 => 0,
                    11 => 0x7fff_ffff_7fff_7f7f,
                    _ => x,
                }
            })
            .collect()
    }

    fn fold_data(ty: Type, values: &[u64]) -> String {
        values.iter().flat_map(|v| v.to_le_bytes().into_iter().take(ty.bytes() as usize)).map(|b| format!("\\{b:02x}")).collect()
    }

    /// `acc op x` on lanes of `ty`.
    fn fold_step(ty: Type, op: &str, acc: u64, x: u64) -> u64 {
        let (m, s) = (mask(ty, u128::MAX) as u64, |v: u64| sext(ty, v as u128) as i64);
        let (acc, x) = (acc & m, x & m);
        match op {
            "iadd" => acc.wrapping_add(x) & m,
            "umax" => acc.max(x),
            "umin" => acc.min(x),
            "smax" => if s(acc) >= s(x) { acc } else { x },
            "smin" => if s(acc) <= s(x) { acc } else { x },
            _ => unreachable!(),
        }
    }

    const FOLD_LENS: [i64; 20] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 70];

    /// rustc's `slice.iter().fold(init, op)`: an emptiness test, then a loop of one block tested at its end.
    fn fold_kernel(ty: Type, op: &str, init: u64) -> String {
        let (sh, data) = (ty.bytes().trailing_zeros(), fold_data(ty, &fold_values(80)));
        format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  init = iconst.{ty} {init}
  empty = icmp eq p, end
  brif empty, block3(init), block1
block1:
  zero = iconst.i64 0
  jump block2(zero, init)
block2(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd p, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {ty}):
  return r
}}
func @drive(i64, i64) -> {ty} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#
        )
    }

    /// Runs `drive(skip, n)` before and after: the same results, those of `expect`, in fewer steps once a vector iteration fits.
    fn check_fold(source: &str, ty: Type, vector_trips: i64, expect: impl Fn(&[u64], i64) -> Vec<u64>) {
        let (original, optimized, changed) = vectorize_kernel(source);
        assert!(changed, "{source}");
        let driver = original.decls.func_by_name("drive").unwrap();
        let values = fold_values(80);
        for skip in [0, 1, 3] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip * ty.bytes() as i64), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 100_000);
                let want: Vec<u64> = expect(&values[skip as usize..], n);
                let got: Vec<u64> = before.result.as_ref().unwrap_or_else(|e| panic!("{args:?}: {e:?}")).iter().map(|v| v.as_u64()).collect();
                assert_eq!(got, want, "{args:?}");
                check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= vector_trips, "{args:?}");
            }
        }
    }

    #[test]
    fn bottom_tested_folds_vectorize_and_refine() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let shape = VecShape::from_lane(ty).unwrap();
            // Two vectors per iteration.
            let trips = 2 * 128 / ty.bits() as i64;
            for (op, bop, init) in [
                ("iadd", BinaryOp::Iadd, 0u64),
                ("iadd", BinaryOp::Iadd, 0x1234_5678_9abc_def1),
                ("umax", BinaryOp::Umax, 0),
                ("umin", BinaryOp::Umin, u64::MAX),
                ("smax", BinaryOp::Smax, 1 << (ty.bits() - 1)),
                ("smin", BinaryOp::Smin, (1 << (ty.bits() - 1)) - 1),
            ] {
                let init = init & mask(ty, u128::MAX) as u64;
                let source = fold_kernel(ty, op, init);
                let (_, optimized, changed) = vectorize_kernel(&source);
                assert!(changed, "{source}");
                let ops = vector_ops(&optimized);
                assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == bop && s == shape)), "{ops:?}");
                check_fold(&source, ty, trips, |v, n| vec![v[..n as usize].iter().fold(init, |acc, &x| fold_step(ty, op, acc, x))]);
            }
        }
    }

    #[test]
    fn bottom_tested_fold_variants_vectorize_and_refine() {
        let (ty, sum) = (Type::I32, |v: &[u64], n: i64| vec![v[..n as usize].iter().fold(7, |acc, &x| fold_step(Type::I32, "iadd", acc, x))]);
        let base = fold_kernel(ty, "iadd", 7);
        // The loop on the false edge.
        let swapped = base.replace("done = icmp eq n, i2", "done = icmp ne n, i2").replace("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block3(next)");
        assert_ne!(swapped, base);
        check_fold(&swapped, ty, 8, sum);
        // An unsigned and a signed bound.
        for cc in ["ult", "slt"] {
            let bounded = swapped.replace("done = icmp ne n, i2", &format!("done = icmp {cc} i2, n"));
            assert_ne!(bounded, swapped);
            check_fold(&bounded, ty, 8, sum);
            // Entered whatever the length is, the body runs once.
            let unguarded = bounded.replace("brif empty, block3(init), block1", "jump block1");
            assert_ne!(unguarded, bounded);
            check_fold(&unguarded, ty, 8, |v, n| sum(v, n.max(1)));
        }
        // A pointer for induction, tested against the end.
        let pointer = base
            .replace("  jump block2(zero, init)", "  jump block2(p, init)")
            .replace("  off = ishl i, sh\n  at = iadd p, off\n", "")
            .replace("block2(i: i64, acc: i32):", "block2(at: i64, acc: i32):")
            .replace("  one = iconst.i64 1\n  i2 = iadd i, one\n  done = icmp eq n, i2", "  four = iconst.i64 4\n  i2 = iadd at, four\n  done = icmp eq i2, end");
        assert!(pointer.contains("done = icmp eq i2, end") && !pointer.contains("off"), "{pointer}");
        check_fold(&pointer, ty, 8, sum);
    }

    /// rustc's `slice.iter().copied().max()` and `min()`: the first element apart, then the fold of the rest.
    #[test]
    fn bottom_tested_option_reductions_vectorize_and_refine() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            for op in ["umax", "umin", "smax", "smin"] {
                let (sh, size, data) = (ty.bytes().trailing_zeros(), ty.bytes(), fold_data(ty, &fold_values(80)));
                let source = format!(
                    r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> i8, {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  none = iconst.i8 0
  nothing = iconst.{ty} 0
  empty = icmp eq p, end
  brif empty, block4(none, nothing), block1
block1:
  first = load.{ty} notrap p
  some = iconst.i8 1
  size = iconst.i64 {size}
  second = iadd p, size
  q = nonnull.i64 second
  single = icmp eq end, q
  brif single, block4(some, first), block2
block2:
  zero = iconst.i64 0
  bytes = isub end, q
  rest = ushr bytes, sh
  jump block3(zero, first)
block3(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd q, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq rest, i2
  brif done, block4(some, next), block3(i2, next)
block4(tag: i8, r: {ty}):
  return tag, r
}}
func @drive(i64, i64) -> i8, {ty} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  tag, r = call @kernel(p, n)
  return tag, r
}}
"#
                );
                // The loop starts at the second element.
                check_fold(&source, ty, 2 * 128 / ty.bits() as i64 + 1, |v, n| match n {
                    0 => vec![0, 0],
                    _ => vec![1, v[1..n as usize].iter().fold(v[0] & mask(ty, u128::MAX) as u64, |acc, &x| fold_step(ty, op, acc, x))],
                });
            }
        }
    }

    #[test]
    fn bottom_tested_exit_arguments_get_the_last_values() {
        // The sum, the induction's last value, an unchanged param and an outside value all leave by the exit edge.
        let source = fold_kernel(Type::I64, "iadd", 5)
            .replace("jump block2(zero, init)", "jump block2(zero, init, end)")
            .replace("block2(i: i64, acc: i64):", "block2(i: i64, acc: i64, keep: i64):")
            .replace("brif done, block3(next), block2(i2, next)", "brif done, block3(next, i2, keep, len), block2(i2, next, keep)")
            .replace("brif empty, block3(init), block1", "brif empty, block3(init, n, p, len), block1")
            .replace("block3(r: i64):\n  return r", "block3(r: i64, count: i64, e: i64, l: i64):\n  d = isub e, p\n  t = bxor r, count\n  u = bxor t, d\n  w = iadd u, l\n  return w");
        assert!(source.contains("return w") && source.contains("keep: i64") && source.contains("block3(next, i2, keep, len)"), "{source}");
        check_fold(&source, Type::I64, 4, |v, n| {
            let sum = v[..n as usize].iter().fold(5u64, |acc, &x| acc.wrapping_add(x));
            let n = n as u64;
            vec![(sum ^ n ^ (8 * n)).wrapping_add(8 * n)]
        });
    }

    #[test]
    fn bottom_tested_loops_the_exit_cannot_follow_stay_scalar() {
        let base = fold_kernel(Type::I32, "iadd", 0);
        assert!(vectorize_kernel(&base).2);
        for (from, to) in [
            // The sum before the last element.
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(acc), block2(i2, next)"),
            // The last element.
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(x), block2(i2, next)"),
            // A loop value the exit block takes without an argument.
            ("brif done, block3(next), block2(i2, next)", "brif done, block4, block2(i2, next)\nblock4:\n  jump block3(next)"),
            // The test on the induction itself: one more iteration.
            ("done = icmp eq n, i2", "done = icmp eq n, i"),
            // A bound that changes.
            ("done = icmp eq n, i2", "done = icmp eq at, i2"),
            // A step that is no power of two.
            ("one = iconst.i64 1", "one = iconst.i64 3"),
            // The loop on both edges.
            ("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block2(i2, next)"),
            ("block2(i: i64, acc: i32):", "block2(i: i64, acc: i32): cold"),
        ] {
            let source = base.replace(from, to);
            assert_ne!(source, base);
            assert!(!vectorize_kernel(&source).2, "{source}");
        }
        // Float sums keep their order.
        let float = base.replace("i32", "f32").replace("iconst.f32 0", "fconst.f32 0x0").replace("iadd acc, x", "fadd acc, x");
        assert!(float.contains("fadd acc, x") && !vectorize_kernel(&float).2, "{float}");
    }

    /// rustc's `slice.iter_mut().for_each(|x| *x += k)`.
    #[test]
    fn bottom_tested_store_loops_vectorize_and_refine() {
        let source = format!(
            r#"
data @mem local data align 16 = "{}"
func @kernel(i64, i64, i32) export {{
block0(p: i64, n: i64, k: i32):
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block2, block1(zero)
block1(i: i64):
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
  y = iadd x, k
  store notrap y, at
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block2, block1(i2)
block2:
  return
}}
func @drive(i64, i64) export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  k = iconst.i32 0x01020304
  call @kernel(p, n, k)
  return
}}
"#,
            fold_data(Type::I32, &fold_values(80))
        );
        let (original, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 12] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 100_000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= 8, "{args:?}");
            }
        }
    }

    #[test]
    fn o3_leaves_the_tail_of_a_bottom_tested_fold_alone() {
        for (ty, op) in [(Type::I32, "iadd"), (Type::I32, "umax"), (Type::I64, "smin")] {
            let (original, optimized) = o3(&fold_kernel(ty, op, 3));
            let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
            let loads = |t: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: lt, .. } if lt == t)).count();
            // Four vectors per iteration, one in the second vector loop, and one scalar load: the rest is not unrolled.
            assert_eq!((loads(Type::V128), loads(ty)), (5, 1), "{f}");
            let driver = original.decls.func_by_name("drive").unwrap();
            for skip in [0, 8] {
                for n in FOLD_LENS {
                    let args = [Val::i64(skip), Val::i64(n)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                }
            }
        }
    }

    /// `acc op ext(x)` over `from` elements, `acc` of the wider `to`: rustc's
    /// `iter().map(|&x| x as T).sum()` (a loop tested at its end) or, with
    /// `counted`, a `for` over the indices (tested at its head).
    fn widen_kernel(from: Type, to: Type, ext: &str, op: &str, init: u64, counted: bool) -> String {
        let (sh, data) = (from.bytes().trailing_zeros(), fold_data(from, &fold_values(140)));
        let body = format!("  off = ishl i, sh\n  at = iadd p, off\n  x = load.{from} notrap at\n  w = {ext}.{to} x\n  next = {op} acc, w\n  one = iconst.i64 1\n  i2 = iadd i, one");
        let kernel = if counted {
            format!(
                r#"
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  zero = iconst.i64 0
  init = iconst.{to} {init}
  jump block1(zero, init)
block1(i: i64, acc: {to}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
{body}
  jump block1(i2, next)
block3:
  return acc
}}"#
            )
        } else {
            format!(
                r#"
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  zero = iconst.i64 0
  init = iconst.{to} {init}
  empty = icmp eq n, zero
  brif empty, block3(init), block2(zero, init)
block2(i: i64, acc: {to}):
{body}
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {to}):
  return r
}}"#
            )
        };
        format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> {to} export {{{kernel}
func @drive(i64, i64) -> {to} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#
        )
    }

    /// What [`widen_kernel`] returns for the first `n` of `values`.
    fn widen_sum(from: Type, to: Type, ext: &str, op: &str, init: u64, values: &[u64], n: usize) -> u64 {
        let m = mask(to, u128::MAX) as u64;
        values[..n].iter().fold(init, |acc, &x| {
            let x = if ext == "sext" { sext(from, x as u128) as u64 } else { x & mask(from, u128::MAX) as u64 };
            (if op == "isub" { acc.wrapping_sub(x) } else { acc.wrapping_add(x) }) & m
        })
    }

    /// Every pair of a lane type and a wider sum, signed and unsigned.
    fn widen_pairs() -> impl Iterator<Item = (Type, Type, &'static str)> {
        let tys = [Type::I8, Type::I16, Type::I32, Type::I64];
        tys.into_iter().flat_map(move |from| tys.into_iter().filter(move |to| to.bits() > from.bits()).flat_map(move |to| ["uext", "sext"].map(|ext| (from, to, ext))))
    }

    /// `drive(skip, n)` for every length up to 130 gives `widen_sum` before and after.
    fn check_widen(original: &Module, optimized: &Module, (from, to, ext): (Type, Type, &str), op: &str, init: u64) {
        let driver = original.decls.func_by_name("drive").unwrap();
        let values = fold_values(140);
        for skip in [0usize, 1, 5] {
            for n in 0..=130usize {
                let args = [Val::i64((skip * from.bytes() as usize) as i64), Val::i64(n as i64)];
                let before = run_outcome(original, driver, &args, 100_000);
                let got = before.result.as_ref().unwrap_or_else(|e| panic!("{args:?}: {e:?}"))[0].as_u64();
                assert_eq!(got, widen_sum(from, to, ext, op, init, &values[skip..], n), "{from} {ext} {to} {op} {args:?}");
                check_refines(&before, &run_outcome(optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{from} {ext} {to} {op} {args:?}: {e}"));
            }
        }
    }

    #[test]
    fn widening_sums_vectorize_and_refine() {
        for pair @ (from, to, ext) in widen_pairs() {
            // A start the sum wraps from, too.
            for (op, init) in [("iadd", 0u64), ("iadd", u64::MAX - 300), ("isub", 77)] {
                let init = init & mask(to, u128::MAX) as u64;
                for counted in [false, true] {
                    let source = widen_kernel(from, to, ext, op, init, counted);
                    let (original, optimized, changed) = vectorize_kernel(&source);
                    assert!(changed, "{source}");
                    // Lanes of the element type are loaded, pairs of them added in lanes twice as wide up to the sum's.
                    let ops = vector_ops(&optimized);
                    let mut lanes = from;
                    while lanes != to {
                        lanes = Type::int(2 * lanes.bits()).unwrap();
                        let (shape, shift) = (VecShape::from_lane(lanes).unwrap(), if ext == "sext" { BinaryOp::Sshr } else { BinaryOp::Ushr });
                        assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op, shape: s, .. } if op == shift && s == shape)), "{source}\n{ops:?}");
                    }
                    let acc = if op == "isub" { BinaryOp::Isub } else { BinaryOp::Iadd };
                    assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op, shape, .. } if op == acc && shape == VecShape::from_lane(to).unwrap())), "{ops:?}");
                    check_widen(&original, &optimized, pair, op, init);
                    // Two vectors of the element type a trip.
                    let trips = 2 * 128 / from.bits() as i64;
                    for n in [trips - 1, trips, 130] {
                        let args = [Val::i64(0), Val::i64(n)];
                        assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= trips, "{from} {ext} {to} {args:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_sum_of_compares_or_of_wider_values_is_not_a_widening_sum() {
        // `count += (x as u32) as u64` of `i8` elements is widened from `i8`, not from the `i32` in between.
        let twice = widen_kernel(Type::I8, Type::I64, "uext", "iadd", 3, true).replace("  w = uext.i64 x\n", "  m = sext.i32 x\n  w = uext.i64 m\n");
        assert!(twice.contains("m = sext.i32 x"));
        let (original, optimized, _) = vectorize_kernel(&twice);
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=130 {
            let args = [Val::i64(1), Val::i64(n)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
        // A count of matches keeps the lane width of the compare.
        let count = widen_kernel(Type::I32, Type::I64, "uext", "iadd", 0, true).replace("  w = uext.i64 x\n", "  k = iconst.i32 100\n  c = icmp slt x, k\n  w = uext.i64 c\n");
        assert!(count.contains("c = icmp slt x, k"));
        let (original, optimized, _) = vectorize_kernel(&count);
        assert!(!vector_ops(&optimized).iter().any(|d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, .. })));
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=40 {
            let args = [Val::i64(4), Val::i64(n)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }

    /// `(vector loads, element loads)` of `kernel`.
    fn kernel_loads(m: &Module, elem: Type) -> (usize, usize) {
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        let loads = |t: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty, .. } if ty == t)).count();
        (loads(Type::V128), loads(elem))
    }

    #[test]
    fn o3_sums_in_four_accumulators_then_one_vector_at_a_time() {
        for pair @ (from, to, ext) in widen_pairs() {
            for counted in [false, true] {
                let init = 0xffff_ffff_ffff_ff00 & mask(to, u128::MAX) as u64;
                let (original, optimized) = o3(&widen_kernel(from, to, ext, "iadd", init, counted));
                // Four vectors a trip, then one a trip, then one element.
                assert_eq!(kernel_loads(&optimized, from), (5, 1), "{from} {ext} {to}");
                check_widen(&original, &optimized, pair, "iadd", init);
            }
        }
        // Lengths around every loop's trip: 16 elements a trip, 4 a trip, 1.
        let (original, optimized) = o3(&fold_kernel(Type::I32, "iadd", 9));
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=70 {
            let args = [Val::i64(4), Val::i64(n)];
            let before = run_outcome(&original, driver, &args, 100_000);
            check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            // The second loop already pays with one vector.
            assert!(n < 4 || steps(&optimized, &args) < steps(&original, &args), "{args:?}");
        }
    }

    #[test]
    fn four_accumulators_only_while_they_fit_the_registers() {
        // `k` sums of the one load: `4 * (k + 1)` vectors live in a trip of four.
        let sums = |k: usize| {
            let params: String = (0..k).map(|j| format!(", a{j}: i32")).collect();
            let adds: String = (0..k).map(|j| format!("  s{j} = iadd a{j}, x\n")).collect();
            let (zeros, next): (String, String) = ((0..k).map(|_| ", zero").collect(), (0..k).map(|j| format!(", s{j}")).collect());
            let fold: String = (1..k).map(|j| format!("  r{j} = bxor r{}, a{j}\n", j - 1)).collect();
            format!(
                r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> i32 export {{
block0(p: i64, n: i64):
  zero = iconst.i32 0
  start = iconst.i64 0
  jump block1(start{zeros})
block1(i: i64{params}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
{adds}  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2{next})
block3:
  r0 = bxor a0, zero
{fold}  return r{last}
}}
func @drive(i64, i64) -> i32 export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#,
                data = fold_data(Type::I32, &fold_values(80)),
                last = k - 1
            )
        };
        for (k, vectors) in [(1, 5), (3, 5), (4, 2)] {
            let (original, optimized) = o3(&sums(k));
            assert_eq!(kernel_loads(&optimized, Type::I32), (vectors, 1), "{k} sums");
            let driver = original.decls.func_by_name("drive").unwrap();
            for n in FOLD_LENS {
                let args = [Val::i64(8), Val::i64(n)];
                check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            }
        }
        // A loop that stores keeps two vectors a trip, and O2 never takes four.
        let (_, stores) = o3(&LOOP.replace("local {", "export {"));
        let f = stores.body(stores.decls.func_by_name("kernel").unwrap()).unwrap();
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })).count(), 2, "{f}");
        let (_, o2, changed) = vectorize_kernel(&fold_kernel(Type::I32, "iadd", 0));
        assert!(changed);
        assert_eq!(kernel_loads(&o2, Type::I32), (2, 1));
    }

    /// `source` after the whole O3 pipeline for x86-64.
    fn o3_x86(source: &str) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        let mut optimized = original.clone();
        crate::optimize_module_hooked_for_target(&mut optimized, crate::OptLevel::O3, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    fn check_drive(original: &Module, optimized: &Module) {
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 8] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip), Val::i64(n)];
                check_refines(&run_outcome(original, driver, &args, 100_000), &run_outcome(optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            }
        }
    }

    #[test]
    fn x86_sums_in_two_vectors_a_trip_but_min_and_max_in_four() {
        // A sum: one cycle a step, two vectors a trip are what x86's
        // loads from L2 keep up with. A `umax` without SSE4.1 is a chain of
        // several: four, then one vector a trip.
        for (op, vectors) in [("iadd", 2), ("umax", 5)] {
            let (original, optimized) = o3_x86(&fold_kernel(Type::I32, op, 0));
            assert_eq!(kernel_loads(&optimized, Type::I32), (vectors, 1), "{op}");
            check_drive(&original, &optimized);
            // Elsewhere, four.
            let (_, other) = o3(&fold_kernel(Type::I32, op, 0));
            assert_eq!(kernel_loads(&other, Type::I32), (5, 1), "{op}");
        }
    }

    #[test]
    fn a_vector_loop_with_a_known_trip_count_unrolls_whole() {
        // `for i in 0..32 { dst[i] = src[i] ^ 7 }`: four trips of eight,
        // nothing left for the scalar loop, whose guard folds; the four trips
        // unroll into straight code.
        let source = format!(
            r#"
data @mem local rodata align 16 = "{data}"
data @out local data align 16 zero 128
func @kernel(i64, i64) export {{
  noalias_args 0 1
block0(dst: i64, src: i64):
  n = iconst.i64 32
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  from = iadd src, off
  to = iadd dst, off
  x = load.i32 notrap from
  seven = iconst.i32 7
  y = bxor x, seven
  store notrap y, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(skip: i64):
  base = symbol_addr @mem
  src = iadd base, skip
  dst = symbol_addr @out
  call @kernel(dst, src)
  a = load.i64 dst
  b = load.i64 dst+64
  c = load.i64 dst+120
  ab = bxor a, b
  r = bxor ab, c
  return r
}}
"#,
            data = fold_data(Type::I32, &fold_values(80))
        );
        let (original, optimized) = o3(&source);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let ana = crate::util::analyses_loops(f);
        assert!(ana.li().loops.is_empty(), "{f}");
        drop(ana);
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })), "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 8] {
            let args = [Val::i64(skip)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }

    #[test]
    fn wasm32_does_not_widen_sums() {
        let source = wasm32_kernel("iadd", "iadd").replace("-> i32 export", "-> i64 export").replace("acc: i32", "acc: i64").replace("  acc2 = iadd acc, x\n", "  w = uext.i64 x\n  acc2 = iadd acc, w\n").replace("  jump block1(zero, zero)", "  z = iconst.i64 0\n  jump block1(zero, z)");
        assert!(source.contains("w = uext.i64 x") && source.contains("jump block1(zero, z)"));
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        crate::run_pass("loop_vectorize", m.bodies[k.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(k).unwrap();
        for (_, i) in f.layout_insts() {
            assert!(wasm_simd_ok(f.inst(i)), "{:?} does not lower on wasm32:\n{f}", f.inst(i));
        }
    }
}
