//! Superword-level parallelism (`slp`): packs isomorphic scalar operations
//! of one block into 128-bit vector operations.
//!
//! Seeds (each a bundle of `L = 128 / W` scalars of `W`-bit lanes, W = 32
//! or 64):
//! * consecutive stores of one block (same base, offsets `off + k*W/8`);
//! * loop-carried values: consecutive header params of a two-block loop
//!   (`H: brif c, B, E`, `B: ...; jump H(..)`) become one `v128` param when
//!   their back-edge values pack (e.g. the `(x, y)` / `(vx, vy)` pairs of
//!   an n-body step whose bodies live in registers);
//! * horizontal operations `op(a, b)` of 64-bit lanes whose operands pack
//!   into `[a, b]`: `vreduce` in lane order (bit-exact for `fadd` too).
//!
//! From each seed the operand bundles are grown bottom-up: same opcode in
//! every lane (operands are never swapped: float NaN propagation depends on
//! order), consecutive loads, a param bundle, one scalar (splat), constants,
//! or a gather of scalars (insertlane). `bitcast` between same-width ints
//! and floats is free on vectors. Each scalar belongs to at most one
//! bundle. Scalars still needed outside the packed code get an
//! `extractlane`. A block's (or loop's) packing is done all-or-nothing when
//! the instruction count drops (cost model below); dead scalars are left to
//! DCE (including the scalar loop-carried cycles).
//!
//! Scheduling: a vector operation is placed as early as its operands allow
//! (a vector store after the last scalar store of its bundle, a vector load
//! at the first scalar load). Each load lane checks crossed writes, and each
//! store lane checks crossed accesses, against only the scalar byte range of
//! that lane; disjoint accesses to other lanes need not forbid packing. A
//! scalar use of a packed value placed before the vector value exists still
//! forbids packing.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose};
use crate::util::*;
use crate::vectorize::wasm_simd_ok;

/// Node budget per block graph.
const MAX_NODES: usize = 1024;
/// Bundle recursion depth.
const MAX_DEPTH: u32 = 32;
/// Horizontal-operation seeds tried per block.
const MAX_HSEEDS: usize = 128;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let packed = slp(f);
    packed | (avx2(cx, f) && wide_pairs(f))
}

/// Whether `f` may use 256-bit integer operations: an x86-64 function
/// whose target features include AVX2 (or imply it).
fn avx2(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| {
                matches!(t.as_str(), "avx2" | "vaes" | "avx512f" | "avx512vl" | "avx512bw" | "avx512dq" | "avx512ifma")
            })
        })
}

/// A node of two 128-bit trees paired into one 256-bit tree.
#[derive(Copy, Clone)]
enum Wide {
    /// Loads of `lo`'s address and 16 bytes after it.
    Load { lo: Inst, hi: Inst },
    /// The same lane-wise operation on both sides, on the pairs `args`.
    Op { lo: Inst, hi: Inst, args: [usize; 2] },
    /// Any other two values side by side.
    Concat { lo: Value, hi: Value },
}

/// Paired nodes below a pair of stores.
const WIDE_DEPTH: u32 = 4;

/// Lane-wise operations whose 256-bit form AVX2 has.
fn wide_op(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor)
}

/// With AVX2, two 16-byte stores side by side, `store op(x0, load p), q`
/// and `store op(x1, load p+16), q+16`, are one 32-byte store of one
/// 256-bit operation, `store op(vconcat(x0, x1), load.v256 p), q`. A
/// cipher's 256-bit rounds produce two keystream blocks per register,
/// which the data is xored with 16 bytes at a time: chacha20's AVX2 path
/// takes 16 loads, xors and stores and 8 `vextracti128` for 256 bytes,
/// where LLVM pairs the halves (8 `vinserti128` or `vperm2i128`) and takes
/// 8 of each.
///
/// The trees under the two stores pair node by node: the same lane-wise
/// operation of one shape, loads of one base 16 bytes apart, and any other
/// two values joined by a `vconcat`. Each node but the stores has its one
/// use in its tree, in the stores' block. The later load is read with the
/// earlier one, the operations run where the later of each pair ran, and
/// the earlier store is written with the later one: nothing in between may
/// write what the loads read, nor touch what the stores write. Pairs that
/// save fewer than two instructions are left alone.
fn wide_pairs(f: &mut Function) -> bool {
    let uses = f.use_counts();
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b).to_vec();
        let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // 16-byte stores by base and offset.
        let mut stores: Vec<(Base, i64, usize)> = Vec::new();
        for (k, &i) in insts.iter().enumerate() {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i)
                && !flags.contains(MemFlags::VOLATILE)
                && f.value_type(value) == Type::V128
            {
                let (base, off) = decompose(f, addr, i64::from(offset));
                if base != Base::Unknown {
                    stores.push((base, off, k));
                }
            }
        }
        if stores.len() < 2 {
            continue;
        }
        // By base (in order of first store), then offset.
        let mut group: FxHashMap<Base, usize> = FxHashMap::default();
        for &(base, _, _) in &stores {
            let n = group.len();
            group.entry(base).or_insert(n);
        }
        stores.sort_by_key(|&(base, off, k)| (group[&base], off, k));
        // What each pair replaces: instructions dropped, and those put
        // before the instruction at a position.
        let mut drop: FxHashSet<Inst> = FxHashSet::default();
        let mut before: FxHashMap<usize, Vec<Inst>> = FxHashMap::default();
        let mut taken = vec![false; insts.len()];
        for w in 0..stores.len() - 1 {
            let ((base, off, k0), (base1, off1, k1)) = (stores[w], stores[w + 1]);
            if base != base1 || off1 != off + 16 || taken[k0] || taken[k1] {
                continue;
            }
            let (first, last) = (k0.min(k1), k0.max(k1));
            // Nothing between the stores touches memory, but stores beside them.
            let clear = insts[first + 1..last].iter().all(|&i| match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let (b2, o2) = decompose(f, addr, i64::from(offset));
                    !flags.contains(MemFlags::VOLATILE)
                        && b2 == base
                        && (o2 + i64::from(f.value_type(value).bytes()) <= off || o2 >= off + 32)
                }
                ref d => !d.reads_memory() && !d.writes_memory() && !d.is_sync_barrier(),
            });
            if !clear {
                continue;
            }
            let (InstData::Store { flags: fl, value: vl, addr, offset }, InstData::Store { flags: fh, value: vh, .. }) =
                (*f.inst(insts[k0]), *f.inst(insts[k1]))
            else {
                unreachable!()
            };
            let mut nodes: Vec<Wide> = Vec::new();
            let in_block = |i: Inst| pos.get(&i).copied();
            let Some(root) = pair_wide(f, &uses, &insts, &in_block, vl, vh, 0, &mut nodes) else { continue };
            let merged = nodes.iter().filter(|n| !matches!(n, Wide::Concat { .. })).count() + 1;
            let joins = nodes.iter().filter(|n| matches!(n, Wide::Concat { .. })).count();
            if merged < joins + 2 {
                continue;
            }
            if nodes.iter().any(|n| match *n {
                Wide::Load { lo, hi } | Wide::Op { lo, hi, .. } => taken[pos[&lo]] || taken[pos[&hi]],
                Wide::Concat { .. } => false,
            }) {
                continue;
            }
            // Build the 256-bit tree: loads where the earlier load was, the
            // operations where the later of the paired ones was (next to the
            // loads they read, which may then fold into them), and the store
            // where the later store was.
            let ops_at = nodes
                .iter()
                .filter_map(|n| match *n {
                    Wide::Op { lo, hi, .. } => Some(pos[&lo].max(pos[&hi]) + 1),
                    _ => None,
                })
                .max()
                .unwrap_or(last);
            let mut vals: Vec<Value> = Vec::with_capacity(nodes.len());
            let mut tail: Vec<Inst> = Vec::new();
            for n in &nodes {
                let v = match *n {
                    Wide::Load { lo, hi } => {
                        let (InstData::Load { flags: f0, addr, offset, .. }, InstData::Load { flags: f1, .. }) =
                            (*f.inst(lo), *f.inst(hi))
                        else {
                            unreachable!()
                        };
                        let flags = f0.common(f1).widened();
                        let (i, v) = make1(f, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256);
                        before.entry(pos[&lo].min(pos[&hi])).or_default().push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Op { lo, hi, args: [a0, a1] } => {
                        let InstData::VBinary { op, shape, .. } = *f.inst(lo) else { unreachable!() };
                        let shape = shape.wider().unwrap();
                        let (i, v) = make1(f, InstData::VBinary { op, shape, args: [vals[a0], vals[a1]] }, Type::V256);
                        tail.push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Concat { lo, hi } => {
                        let (i, v) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V256);
                        tail.push(i);
                        v
                    }
                };
                vals.push(v);
            }
            let st = f.make_inst(
                InstData::Store { flags: fl.common(fh).widened(), value: vals[root], addr, offset },
                &[],
            );
            before.entry(ops_at).or_default().extend(tail);
            before.entry(last).or_default().push(st);
            for k in [k0, k1] {
                drop.insert(insts[k]);
                taken[k] = true;
            }
            changed = true;
        }
        if drop.is_empty() {
            continue;
        }
        let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
        for (k, &i) in insts.iter().enumerate() {
            if let Some(new) = before.remove(&k) {
                out.extend(new);
            }
            if !drop.contains(&i) {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// Pairs the 128-bit values `a` (low) and `b` (high) into `nodes` (children
/// first); returns the index of their node.
#[allow(clippy::too_many_arguments)]
fn pair_wide(
    f: &Function,
    uses: &[u32],
    insts: &[Inst],
    in_block: &dyn Fn(Inst) -> Option<usize>,
    a: Value,
    b: Value,
    depth: u32,
    nodes: &mut Vec<Wide>,
) -> Option<usize> {
    let (a, b) = (f.resolve(a), f.resolve(b));
    let push = |n: Wide, nodes: &mut Vec<Wide>| {
        nodes.push(n);
        Some(nodes.len() - 1)
    };
    let concat = Wide::Concat { lo: a, hi: b };
    if depth == WIDE_DEPTH || a == b || uses[a.index()] != 1 || uses[b.index()] != 1 {
        return push(concat, nodes);
    }
    let (Some(ia), Some(ib)) = (f.value_inst(a), f.value_inst(b)) else { return push(concat, nodes) };
    let (Some(ka), Some(kb)) = (in_block(ia), in_block(ib)) else { return push(concat, nodes) };
    match (*f.inst(ia), *f.inst(ib)) {
        (InstData::VBinary { op, shape, args: [a0, a1] }, InstData::VBinary { op: op1, shape: shape1, args: [b0, b1] })
            if op == op1 && shape == shape1 && shape.bits() == 128 && wide_op(op) =>
        {
            let l = pair_wide(f, uses, insts, in_block, a0, b0, depth + 1, nodes)?;
            let r = pair_wide(f, uses, insts, in_block, a1, b1, depth + 1, nodes)?;
            push(Wide::Op { lo: ia, hi: ib, args: [l, r] }, nodes)
        }
        (
            InstData::Load { ty: Type::V128, flags: fa, addr: pa, offset: oa },
            InstData::Load { ty: Type::V128, flags: fb, addr: pb, offset: ob },
        ) if !fa.contains(MemFlags::VOLATILE) && !fb.contains(MemFlags::VOLATILE) => {
            let (ba, xa) = decompose(f, pa, i64::from(oa));
            let (bb, xb) = decompose(f, pb, i64::from(ob));
            // Read both where the earlier load is: nothing in between writes.
            let (first, last) = (ka.min(kb), ka.max(kb));
            let still = insts[first + 1..last].iter().all(|&i| !f.inst(i).writes_memory() && !f.inst(i).is_sync_barrier());
            if ba == bb && ba != Base::Unknown && xb == xa + 16 && still {
                push(Wide::Load { lo: ia, hi: ib }, nodes)
            } else {
                push(concat, nodes)
            }
        }
        _ => push(concat, nodes),
    }
}

pub fn run_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    slp_pairs(f)
}

pub fn slp(f: &mut Function) -> bool {
    if f.layout.is_empty() {
        return false;
    }
    let mut changed = false;
    if may_have_loops(f) {
        changed |= slp_loops(f);
    }
    changed |= slp_stores(f);
    changed
}

type Lanes = SmallVec<[Value; 4]>;

#[derive(Clone, Debug)]
enum NK {
    /// Lane-wise op with the opcode of lane 0.
    Op(InstData),
    /// Consecutive loads: lane 0's address and offset.
    Load { flags: MemFlags, addr: Value, offset: i32 },
    /// A vector loop param (bundle index).
    Param(usize),
    Splat(Value),
    Const(u128),
    Gather,
    /// `[a0 + a1, b0 + b1]` of two f64x2 vectors: the lanes are the
    /// `vreduce_fadd` of `a` and of `b` (one pairwise add).
    PairAdd(Value, Value),
}

#[derive(Clone, Debug)]
struct Node {
    nk: NK,
    lanes: Lanes,
    /// Scalar lane type.
    ty: Type,
    ops: SmallVec<[u32; 3]>,
    /// Insertion point in the block: before original instruction `at`.
    at: u32,
    /// Computed before the loop (preheader).
    hoist: bool,
}

/// Loop context of a graph built in a loop body.
struct LoopCx {
    h: Block,
    exit: Block,
    /// Single outside predecessor ending in a jump (hoisting target).
    preheader: Option<Block>,
    /// Bundles of header params: param indices.
    bundles: Vec<SmallVec<[usize; 4]>>,
    /// Header param -> (bundle, lane).
    param_lane: FxHashMap<Value, (usize, u8)>,
    in_loop: FxHashSet<Inst>,
}

enum Root {
    /// Scalar stores (lane order) of a value bundle.
    Store { stores: SmallVec<[Inst; 4]>, node: u32, at: u32 },
    /// `r = op(a, b)` replaced by `vreduce op [a, b]`.
    Horizontal { inst: Inst, op: BinaryOp, node: u32 },
    /// Back-edge value of a param bundle.
    Latch { bundle: usize, node: u32 },
}

struct Graph<'a> {
    f: &'a Function,
    blk: Block,
    pos: FxHashMap<Inst, u32>,
    lp: Option<&'a LoopCx>,
    nodes: Vec<Node>,
    memo: FxHashMap<Lanes, u32>,
    /// Scalar instructions replaced by a node lane (ops and bitcasts).
    owner: FxHashMap<Inst, u32>,
    /// Scalar values available as a node lane.
    lane_of: FxHashMap<Value, (u32, u8)>,
    /// Undo log: memo keys, owned insts, lane_of values.
    log: Vec<(Option<Lanes>, Option<Inst>, Option<Value>)>,
    roots: Vec<Root>,
    /// Instructions replaced by horizontal roots (never packed as lanes).
    hroots: FxHashSet<Inst>,
    /// Scalars kept scalar (gathered when a bundle needs them).
    no_pack: FxHashSet<Value>,
}

/// What emission needs from an analyzed graph (no borrow of the function).
struct Parts {
    pos: FxHashMap<Inst, u32>,
    nodes: Vec<Node>,
    lane_of: FxHashMap<Value, (u32, u8)>,
    owner: FxHashMap<Inst, u32>,
    memo: FxHashMap<Lanes, u32>,
    roots: Vec<Root>,
    hroots: FxHashSet<Inst>,
}

impl<'a> Graph<'a> {
    fn new(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>) -> Self {
        let pos = f.block_insts(blk).iter().enumerate().map(|(k, &i)| (i, k as u32)).collect();
        Graph {
            f,
            blk,
            pos,
            lp,
            nodes: Vec::new(),
            memo: FxHashMap::default(),
            owner: FxHashMap::default(),
            lane_of: FxHashMap::default(),
            log: Vec::new(),
            roots: Vec::new(),
            hroots: FxHashSet::default(),
            no_pack: FxHashSet::default(),
        }
    }

    fn into_parts(self) -> Parts {
        Parts {
            pos: self.pos,
            nodes: self.nodes,
            lane_of: self.lane_of,
            owner: self.owner,
            memo: self.memo,
            roots: self.roots,
            hroots: self.hroots,
        }
    }

    fn from_parts(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, p: Parts) -> Self {
        Graph {
            f,
            blk,
            pos: p.pos,
            lp,
            nodes: p.nodes,
            memo: p.memo,
            owner: p.owner,
            lane_of: p.lane_of,
            log: Vec::new(),
            roots: p.roots,
            hroots: p.hroots,
            no_pack: FxHashSet::default(),
        }
    }

    fn checkpoint(&self) -> (usize, usize) {
        (self.nodes.len(), self.log.len())
    }

    fn rollback(&mut self, cp: (usize, usize)) {
        while self.log.len() > cp.1 {
            let (k, i, v) = self.log.pop().unwrap();
            if let Some(k) = k {
                self.memo.remove(&k);
            }
            if let Some(i) = i {
                self.owner.remove(&i);
            }
            if let Some(v) = v {
                self.lane_of.remove(&v);
            }
        }
        self.nodes.truncate(cp.0);
    }

    fn add(&mut self, key: Lanes, n: Node) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.memo.insert(key.clone(), id);
        self.log.push((Some(key), None, None));
        id
    }

    fn own(&mut self, i: Inst, v: Value, id: u32, lane: u8) {
        self.owner.insert(i, id);
        self.lane_of.insert(v, (id, lane));
        self.log.push((None, Some(i), Some(v)));
    }

    /// Defining instruction of `v` if it is in the graph's block.
    fn local(&self, v: Value) -> Option<Inst> {
        let i = self.f.value_inst(v)?;
        self.pos.contains_key(&i).then_some(i)
    }

    fn outside_loop(&self, v: Value) -> bool {
        let Some(lp) = self.lp else { return false };
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => b != lp.h && b != self.blk,
            ValueDef::Result(i, _) => !lp.in_loop.contains(&i),
            ValueDef::Alias(_) => unreachable!(),
        }
    }

    fn leaf(&mut self, key: Lanes, nk: NK, ty: Type) -> u32 {
        let lanes = key.clone();
        self.add(key, Node { nk, lanes, ty, ops: SmallVec::new(), at: 0, hoist: false })
    }

    /// Builds (or finds) the node producing `lanes`; `None` if impossible.
    fn build(&mut self, lanes: Lanes, depth: u32) -> Option<u32> {
        let f = self.f;
        if let Some(&id) = self.memo.get(&lanes) {
            return Some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        // Param bundle (in order; lanes may mix ints and floats of one width).
        if let Some(lp) = self.lp
            && let Some(&(b, 0)) = lp.param_lane.get(&lanes[0]) {
                let ok = lanes.iter().enumerate().all(|(k, v)| lp.param_lane.get(v) == Some(&(b, k as u8)));
                if ok && lp.bundles[b].len() == lanes.len() {
                    return self.memo.get(&lanes).copied();
                }
            }
        let ty = f.value_type(lanes[0]);
        if !(ty.is_int() || ty.is_float()) || ty.bits() * lanes.len() as u32 != 128 || lanes.iter().any(|&v| f.value_type(v) != ty) {
            return None;
        }
        let shape = VecShape::from_lane(ty)?;
        // One scalar: splat (or a constant).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, bits)) = const_of(f, v) {
                return Some(self.leaf(lanes, NK::Const(crate::fold::vsplat(shape, bits)), ty));
            }
            return Some(self.leaf(lanes, NK::Splat(v), ty));
        }
        if lanes.iter().all(|&v| const_of(f, v).is_some()) {
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| crate::fold::set_lane(shape, acc, k as u32, const_of(f, v).unwrap().1));
            return Some(self.leaf(lanes, NK::Const(bits), ty));
        }
        if let Some(id) = self.build_op(&lanes, ty, shape, depth) {
            return Some(id);
        }
        // Gather of available scalars.
        if lanes.iter().any(|v| self.lane_of.contains_key(v)) {
            return None;
        }
        Some(self.leaf(lanes, NK::Gather, ty))
    }

    fn build_op(&mut self, lanes: &Lanes, ty: Type, shape: VecShape, depth: u32) -> Option<u32> {
        let f = self.f;
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts.iter().any(|i| self.owner.contains_key(i) || self.hroots.contains(i) || f.num_results(*i) != 1) {
            return None;
        }
        if !self.no_pack.is_empty() && lanes.iter().any(|v| self.no_pack.contains(v)) {
            return None;
        }
        // Distinct instructions.
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Unary { op: op @ (UnaryOp::Bitcast | UnaryOp::NonNull), arg, .. } => {
                    let from = f.value_type(arg);
                    if from.bits() != ty.bits() {
                        return None;
                    }
                    let mut args = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => args.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    // Same bits: the operand bundle's node.
                    let inner = self.build(args, depth + 1)?;
                    if matches!(self.nodes[inner as usize].nk, NK::Gather | NK::Splat(_)) {
                        return None;
                    }
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, inner, k as u8);
                    }
                    self.memo.insert(lanes.clone(), inner);
                    self.log.push((Some(lanes.clone()), None, None));
                    Some(inner)
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VBinary { op, shape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na, nb]))
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let from = f.value_type(arg);
                    let vshape = crate::vectorize::vunary_shape(op, from, rt)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VUnary { op, shape: vshape, arg: Value::INVALID }) {
                        return None;
                    }
                    let mut a = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => a.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na]))
                }
                // Two horizontal sums: one pairwise add of their vectors.
                InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg } if insts.len() == 2 => {
                    let &InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: arg1 } = f.inst(insts[1]) else {
                        return None;
                    };
                    let (va, vb) = (f.resolve(arg), f.resolve(arg1));
                    let id = self.leaf(lanes.clone(), NK::PairAdd(va, vb), ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Load { ty: lt, flags, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) || lt != ty {
                        return None;
                    }
                    let (b0, o0) = decompose(f, addr, offset as i64);
                    if b0 == Base::Unknown || self.lane_of.contains_key(&f.resolve(addr)) {
                        return None;
                    }
                    let mut common = flags;
                    for (k, &i) in insts.iter().enumerate() {
                        let &InstData::Load { ty: t, flags: fl, addr: a, offset: o } = f.inst(i) else { return None };
                        if t != lt || fl.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let (bk, ok) = decompose(f, a, o as i64);
                        if bk != b0 || ok != o0 + k as i64 * lt.bytes() as i64 {
                            return None;
                        }
                        common = common.common(fl);
                    }
                    let flags = common.widened();
                    let id = self.leaf(lanes.clone(), NK::Load { flags, addr: f.resolve(addr), offset }, ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    fn op_node(&mut self, lanes: &Lanes, insts: &[Inst], d0: InstData, ty: Type, ops: &[u32]) -> u32 {
        let id = self.add(
            lanes.clone(),
            Node { nk: NK::Op(d0), lanes: lanes.clone(), ty, ops: ops.iter().copied().collect(), at: 0, hoist: false },
        );
        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
            self.own(i, v, id, k as u8);
        }
        id
    }

    /// Tries a seed transactionally: `None` (and no trace) unless the root
    /// bundle packs into a real vector computation.
    fn try_root(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        match self.build(lanes, 0) {
            Some(id) if matches!(self.nodes[id as usize].nk, NK::Op(_) | NK::Load { .. } | NK::Param(_)) => Some(id),
            Some(id) if self.lp.is_some() && id as usize >= cp.0 => Some(id),
            Some(id) if (id as usize) < cp.0 => Some(id),
            _ => {
                self.rollback(cp);
                None
            }
        }
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            Imul => shape != VecShape::I64x2,
            Iadd | Isub | Band | Bor | Bxor | Smin | Smax | Umin | Umax => true,
            _ => false,
        }
    };
    ok.then_some(())
}

// ------------------------------------------------------------ scheduling

/// A memory effect of the block, for reordering checks.
struct MemOp {
    pos: u32,
    inst: Inst,
    loc: Option<Loc>,
    writes: bool,
    reads: bool,
    /// A synchronizing access (a fence, or an atomic other than a relaxed
    /// load) or a non-call opaque memory op (such as a relaxed atomic load or
    /// `memcpy`): plain accesses must not move across it.
    barrier: bool,
}

fn mem_ops(f: &Function, blk: Block) -> Vec<MemOp> {
    let mut v = Vec::new();
    for (k, &i) in f.block_insts(blk).iter().enumerate() {
        let d = f.inst(i);
        let (loc, reads, writes) = match *d {
            InstData::Load { ty, addr, offset, .. } => (Some(crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64)), true, false),
            InstData::Store { value, addr, offset, .. } => {
                (Some(crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)), false, true)
            }
            _ if d.reads_memory() || d.writes_memory() => (None, d.reads_memory(), d.writes_memory()),
            _ => continue,
        };
        let barrier = d.is_sync_barrier() || (loc.is_none() && !d.is_call());
        v.push(MemOp { pos: k as u32, inst: i, loc, writes, reads, barrier });
    }
    v
}

/// No memory operation strictly between `lo` and `hi` (other than `own`)
/// conflicts with moving an access of `loc` (`write`: a store) across it.
fn no_conflict(mops: &[MemOp], alias: &AliasInfo, lo: u32, hi: u32, loc: &Loc, write: bool, own: &[Inst]) -> bool {
    mops.iter().filter(|m| m.pos > lo && m.pos < hi && !own.contains(&m.inst)).all(|m| {
        // Synchronizing accesses and non-call opaque memory ops cannot be
        // checked with `call_may_touch`: a relaxed atomic or `memcpy` can
        // touch a private stack slot, and a sync barrier orders everything.
        if m.barrier {
            return false;
        }
        if !(m.writes || (write && m.reads)) {
            return true;
        }
        match &m.loc {
            Some(l) => !alias.may_alias(l, loc),
            None => !alias.call_may_touch(loc),
        }
    })
}

/// Placement and cost check; returns false if the graph cannot be emitted.
fn schedule(g: &mut Graph, alias: &AliasInfo, ext: &[(Value, ExtractAt, SmallVec<[Inst; 2]>)]) -> bool {
    let f = g.f;
    let mops = mem_ops(f, g.blk);
    let lp = g.lp;
    for id in 0..g.nodes.len() {
        let n = g.nodes[id].clone();
        let (at, hoist) = match &n.nk {
            NK::Param(_) => (0, false),
            NK::Const(_) => (0, lp.is_some_and(|l| l.preheader.is_some())),
            NK::Splat(_) | NK::Gather => {
                let mut at = 0;
                let mut all_out = true;
                for &v in &n.lanes {
                    if let Some(i) = g.local(v) {
                        at = at.max(g.pos[&i] + 1);
                    }
                    all_out &= g.outside_loop(v);
                }
                let hoist = all_out && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::PairAdd(a, b) => {
                let at = [*a, *b].iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i] + 1).max().unwrap_or(0);
                (at, false)
            }
            NK::Op(_) => (n.ops.iter().map(|&o| g.nodes[o as usize].at).max().unwrap_or(0), false),
            NK::Load { addr, offset, .. } => {
                let ps: SmallVec<[u32; 4]> = n.lanes.iter().map(|&v| g.pos[&f.value_inst(v).unwrap()]).collect();
                let lo = *ps.iter().min().unwrap();
                if let Some(ai) = g.local(*addr)
                    && g.pos[&ai] >= lo
                {
                    return false;
                }
                let esz = n.ty.bytes() as i64;
                let own: SmallVec<[Inst; 4]> = n.lanes.iter().map(|&v| f.value_inst(v).unwrap()).collect();
                // Each lane moves up from `ps[k]` to `lo`; check only the
                // writes it actually crosses against its own scalar lane range
                // (so interleaved read-modify-writes `a[0]+=s[0]; a[1]+=s[1]`
                // pass cleanly).
                for (k, &pk) in ps.iter().enumerate() {
                    if pk > lo {
                        let lk = crate::alias::loc(f, *addr, *offset as i64 + k as i64 * esz, esz as u64);
                        if !no_conflict(&mops, alias, lo, pk, &lk, false, &own) {
                            return false;
                        }
                    }
                }
                (lo, false)
            }
        };
        g.nodes[id].at = at;
        g.nodes[id].hoist = hoist;
    }
    // Store roots: after the last scalar store, no conflicting access between.
    for r in &mut g.roots {
        if let Root::Store { stores, node, at } = r {
            let ps: SmallVec<[u32; 4]> = stores.iter().map(|i| g.pos[i]).collect();
            let hi = *ps.iter().max().unwrap();
            let &InstData::Store { value, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
            let esz = f.value_type(value).bytes() as i64;
            // Each scalar store moves down from `ps[k]` to `hi + 1`; check
            // only accesses strictly in `(ps[k], hi]` against that lane.
            for (k, &pk) in ps.iter().enumerate() {
                if pk < hi {
                    let lk = crate::alias::loc(f, addr, offset as i64 + k as i64 * esz, esz as u64);
                    if !no_conflict(&mops, alias, pk, hi, &lk, true, stores) {
                        return false;
                    }
                }
            }
            if g.nodes[*node as usize].at > hi {
                return false;
            }
            *at = hi + 1;
        }
    }
    // Late placement (keeps vector live ranges short, like the scalar code):
    // an operation goes where the last scalar of its bundle was, but not
    // after a consumer, a root, or a scalar use served by an extract.
    let n = g.nodes.len();
    let mut limit = vec![u32::MAX; n];
    let term = g.pos.len() as u32 - 1;
    for r in &g.roots {
        let (node, lim) = match *r {
            Root::Store { node, at, .. } => (node, at - 1),
            Root::Horizontal { inst, node, .. } => (node, g.pos[&inst]),
            Root::Latch { node, .. } => (node, term),
        };
        limit[node as usize] = limit[node as usize].min(lim);
    }
    for (v, place, users) in ext {
        if *place != ExtractAt::Node {
            continue;
        }
        let id = g.lane_of[v].0 as usize;
        for u in users {
            if let Some(&p) = g.pos.get(u) {
                limit[id] = limit[id].min(p);
            }
        }
    }
    for id in (0..n).rev() {
        let nd = &g.nodes[id];
        let movable = match nd.nk {
            NK::Op(_) | NK::PairAdd(..) => true,
            NK::Splat(_) | NK::Gather => !nd.hoist,
            _ => false,
        };
        if movable {
            let desired = match nd.nk {
                NK::Op(_) => nd.lanes.iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i]).max().unwrap_or(0),
                _ => u32::MAX,
            };
            let late = desired.min(limit[id]).min(term);
            if late > nd.at {
                g.nodes[id].at = late;
            }
        }
        let at = g.nodes[id].at;
        for k in 0..g.nodes[id].ops.len() {
            let o = g.nodes[id].ops[k] as usize;
            limit[o] = limit[o].min(at);
        }
    }
    true
}

/// Users of the given values (all values if `None`).
fn users_of(f: &Function, of: Option<&FxHashMap<Value, (u32, u8)>>) -> FxHashMap<Value, SmallVec<[Inst; 2]>> {
    let mut m: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| {
            if of.is_none_or(|o| o.contains_key(&v)) {
                let e = m.entry(v).or_default();
                if e.last() != Some(&i) {
                    e.push(i);
                }
            }
        });
    }
    m
}

/// Where scalar uses of a packed value need an extract.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum ExtractAt {
    /// In the graph's block, right after the node.
    Node,
    Header,
    Exit,
}

struct Plan {
    /// (value, block of placement, users to rewrite)
    extracts: Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>,
}

type Ext = Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>;

/// Finds the scalar uses of packed values that survive and where their
/// extract goes.
fn external_uses(g: &Graph, users: &FxHashMap<Value, SmallVec<[Inst; 2]>>, inst_block: &dyn Fn(Inst) -> Block) -> Option<Ext> {
    let f = g.f;
    let mut covered: FxHashSet<Inst> = g.owner.keys().copied().collect();
    let mut latch_term = None;
    for r in &g.roots {
        match r {
            Root::Store { stores, .. } => covered.extend(stores.iter().copied()),
            Root::Horizontal { inst, .. } => {
                covered.insert(*inst);
            }
            Root::Latch { .. } => latch_term = f.terminator(g.blk),
        }
    }
    let mut extracts = Vec::new();
    let mut vals: Vec<(&Value, &(u32, u8))> = g.lane_of.iter().collect();
    vals.sort_by_key(|(v, _)| v.index());
    for (&v, &(id, _)) in vals {
        let n = &g.nodes[id as usize];
        let mut ext: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut place: Option<ExtractAt> = None;
        for &u in users.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
            if covered.contains(&u) {
                continue;
            }
            if Some(u) == latch_term {
                // Covered if `v` only appears at packed latch positions.
                let lp = g.lp.unwrap();
                let InstData::Jump { dest } = *f.inst(u) else { return None };
                let packed: FxHashSet<usize> = lp.bundles.iter().flatten().copied().collect();
                if f.list(dest.args).iter().enumerate().all(|(k, &a)| f.resolve(a) != v || packed.contains(&k)) {
                    continue;
                }
            }
            let ub = inst_block(u);
            let at = if ub == g.blk {
                ExtractAt::Node
            } else if let Some(lp) = g.lp {
                if !matches!(n.nk, NK::Param(_)) {
                    return None;
                }
                if ub == lp.h { ExtractAt::Header } else { ExtractAt::Exit }
            } else {
                ExtractAt::Node
            };
            // One placement per value: the header dominates the body and the exit.
            place = Some(match (place, at) {
                (None, a) => a,
                (Some(a), b) if a == b => a,
                _ => ExtractAt::Header,
            });
            if place == Some(ExtractAt::Header) && !matches!(n.nk, NK::Param(_)) {
                return None;
            }
            ext.push(u);
        }
        if let Some(p) = place {
            extracts.push((v, p, ext));
        }
    }
    Some(extracts)
}

/// Checks that every extract precedes its users and evaluates the cost
/// model.
fn plan_extracts(g: &Graph, extracts: Ext) -> Option<Plan> {
    let mut cost_extract = 0usize;
    for (v, p, users) in &extracts {
        let n = &g.nodes[g.lane_of[v].0 as usize];
        if *p == ExtractAt::Node {
            for u in users {
                if g.pos.get(u).is_some_and(|&q| q < n.at) {
                    return None;
                }
            }
        }
        if *p != ExtractAt::Exit {
            cost_extract += 1;
        }
    }
    // Cost model: instructions in the block (or loop) before and after.
    let saved = g.owner.len()
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, .. } => stores.len(),
                Root::Horizontal { .. } => 1,
                Root::Latch { .. } => 0,
            })
            .sum::<usize>();
    let mut added = cost_extract;
    for n in &g.nodes {
        if n.hoist {
            continue;
        }
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::Splat(_) | NK::PairAdd(..) => 1,
            NK::Param(_) => 0,
            NK::Const(_) => usize::from(g.lp.is_some()),
            NK::Gather => n.lanes.len(),
        };
    }
    added += g.roots.iter().filter(|r| !matches!(r, Root::Latch { .. })).count();
    (saved > added).then_some(Plan { extracts })
}

/// Optimistic cost check before the expensive analyses (use lists, alias
/// info): extracts cost nothing and hoistable leaves are free here.
fn rough_profit(g: &Graph) -> bool {
    let saved = g.owner.len()
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, .. } => stores.len(),
                Root::Horizontal { .. } => 1,
                Root::Latch { .. } => 0,
            })
            .sum::<usize>();
    let mut added = g.roots.iter().filter(|r| !matches!(r, Root::Latch { .. })).count();
    for n in &g.nodes {
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::PairAdd(..) => 1,
            NK::Splat(_) | NK::Gather if n.lanes.iter().all(|&v| g.outside_loop(v)) => 0,
            NK::Splat(_) => 1,
            NK::Gather => n.lanes.len(),
            NK::Param(_) | NK::Const(_) => 0,
        };
    }
    saved > added
}

// ---------------------------------------------------------------- emission

/// Emits the vector code of a scheduled graph.
fn emit(f: &mut Function, blk: Block, lp: Option<&LoopCx>, g: Parts, plan: &Plan, vparams: &[Value]) {
    // (at, seq, inst) insertions into the block; hoisted ones.
    let mut ins: Vec<(u32, u32, Inst)> = Vec::new();
    let mut hoisted: Vec<Inst> = Vec::new();
    let mut seq = 0u32;
    let mut put = |ins: &mut Vec<(u32, u32, Inst)>, hoisted: &mut Vec<Inst>, at: u32, hoist: bool, i: Inst| {
        if hoist {
            hoisted.push(i);
        } else {
            ins.push((at, seq, i));
            seq += 1;
        }
    };
    let nodes = g.nodes;
    let mut vecs: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let shape = VecShape::from_lane(n.ty).unwrap();
        let v = match &n.nk {
            NK::Param(b) => vparams[*b],
            NK::Const(bits) => {
                let (i, v) = make_vconst(f, *bits);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Splat(x) => {
                let (i, v) = make1(f, InstData::Splat { shape, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Gather => {
                let (i, mut v) = make1(f, InstData::Splat { shape, arg: n.lanes[0] }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                for (k, &x) in n.lanes.iter().enumerate().skip(1) {
                    if x == n.lanes[0] {
                        continue;
                    }
                    let (i, nv) = make1(f, InstData::InsertLane { shape, lane: k as u8, args: [v, x] }, Type::V128);
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                    v = nv;
                }
                v
            }
            NK::Load { flags, addr, offset } => {
                let (i, v) = make1(f, InstData::Load { ty: Type::V128, flags: *flags, addr: *addr, offset: *offset }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
            NK::PairAdd(a, b) => {
                // zip1 = [a0, b0], zip2 = [a1, b1]; the backends fold the
                // three into one pairwise add where they have one.
                let lo: [u8; 16] = std::array::from_fn(|k| if k < 8 { k as u8 } else { 8 + k as u8 });
                let hi: [u8; 16] = std::array::from_fn(|k| if k < 8 { 8 + k as u8 } else { 16 + k as u8 });
                let (i0, z1) = make1(f, InstData::Shuffle { args: [*a, *b], idx: lo }, Type::V128);
                let (i1, z2) = make1(f, InstData::Shuffle { args: [*a, *b], idx: hi }, Type::V128);
                let (i2, v) = make1(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: [z1, z2] }, Type::V128);
                for i in [i0, i1, i2] {
                    put(&mut ins, &mut hoisted, n.at, false, i);
                }
                v
            }
            NK::Op(d) => {
                let a = |k: usize| vecs[n.ops[k] as usize];
                let d = match *d {
                    InstData::Binary { op, .. } => InstData::VBinary { op, shape, args: [a(0), a(1)] },
                    InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: VecShape::from_lane(rt).unwrap(), arg: a(0) },
                    _ => unreachable!(),
                };
                let (i, v) = make1(f, d, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
        };
        vecs.push(v);
    }
    // Roots.
    let mut dead: FxHashSet<Inst> = FxHashSet::default();
    let mut latch_vals: Vec<(usize, Value)> = Vec::new();
    for r in &g.roots {
        match *r {
            Root::Store { ref stores, node, at } => {
                let &InstData::Store { flags, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
                let flags = stores[1..].iter().fold(flags, |common, &i| {
                    let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
                    common.common(flags)
                }).widened();
                let si = f.make_inst(InstData::Store { flags, value: vecs[node as usize], addr, offset }, &[]);
                put(&mut ins, &mut hoisted, at, false, si);
                dead.extend(stores.iter().copied());
            }
            Root::Horizontal { inst, op, node } => {
                let n = &nodes[node as usize];
                let shape = VecShape::from_lane(n.ty).unwrap();
                let (ri, rv) = make1(f, InstData::VReduce { op, shape, arg: vecs[node as usize] }, n.ty);
                let at = g.pos[&inst];
                put(&mut ins, &mut hoisted, at, false, ri);
                let r = f.first_result(inst);
                f.replace_uses(r, rv);
            }
            Root::Latch { bundle, node } => latch_vals.push((bundle, vecs[node as usize])),
        }
    }
    // Extracts.
    let mut head_ins: Vec<Inst> = Vec::new();
    let mut exit_ins: Vec<Inst> = Vec::new();
    for (v, place, users) in &plan.extracts {
        let (id, lane) = g.lane_of[v];
        let ty = f.value_type(*v);
        let shape = VecShape::from_lane(ty).unwrap();
        let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane, arg: vecs[id as usize] }, ty);
        match place {
            ExtractAt::Node => put(&mut ins, &mut hoisted, nodes[id as usize].at, false, ei),
            ExtractAt::Header => head_ins.push(ei),
            ExtractAt::Exit => exit_ins.push(ei),
        }
        for &u in users {
            let v = *v;
            f.map_args(u, |x| if x == v { ev } else { x });
        }
    }
    // Rebuild the block.
    ins.sort_by_key(|&(at, s, _)| (at, s));
    let old = std::mem::take(&mut f.blocks[blk.index()].insts);
    let mut out = Vec::with_capacity(old.len() + ins.len());
    let mut k = 0;
    for (p, &i) in old.iter().enumerate() {
        while k < ins.len() && ins[k].0 as usize <= p {
            out.push(ins[k].2);
            k += 1;
        }
        if !dead.contains(&i) {
            out.push(i);
        }
    }
    // Insertions at the very end must precede the terminator; there are none
    // past the last instruction (`at` <= terminator position).
    while k < ins.len() {
        let t = out.pop().unwrap();
        out.push(ins[k].2);
        out.push(t);
        k += 1;
    }
    f.blocks[blk.index()].insts = out;
    let any_h = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. }));
    if let Some(lp) = lp {
        if !head_ins.is_empty() {
            let b = &mut f.blocks[lp.h.index()].insts;
            b.splice(0..0, head_ins);
        }
        if !exit_ins.is_empty() {
            let b = &mut f.blocks[lp.exit.index()].insts;
            b.splice(0..0, exit_ins);
        }
        if !hoisted.is_empty() {
            let ph = lp.preheader.unwrap();
            let b = &mut f.blocks[ph.index()].insts;
            let t = b.pop().unwrap();
            b.extend(hoisted);
            b.push(t);
        }
        // Back edge: append the packed values.
        let t = f.terminator(blk).unwrap();
        latch_vals.sort_by_key(|x| x.0);
        let vals: SmallVec<[Value; 8]> = latch_vals.iter().map(|x| x.1).collect();
        let idx = (0..num_edges(f, t)).find(|&e| edge(f, t, e).block == lp.h).unwrap();
        append_edge_args(f, t, idx, &vals);
    } else {
        debug_assert!(hoisted.is_empty());
    }
    if any_h {
        // `replace_uses` left aliases behind.
        resolve_aliases(f);
    }
}

// ------------------------------------------------------------- store seeds

/// Packs runs of consecutive stores, block by block.
#[inline]
fn is_slp_store_val(f: &Function, value: Value) -> bool {
    match f.value_inst_data(value) {
        Some(InstData::Binary { .. }) => true,
        Some(InstData::Unary { op, .. }) => !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull),
        _ => false,
    }
}

fn slp_stores(f: &mut Function) -> bool {
    let mut cand_blocks: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        let mut n = 0usize;
        for &i in f.block_insts(b) {
            if let InstData::Store { flags, value, .. } = *f.inst(i)
                && !flags.contains(MemFlags::VOLATILE)
                && matches!(f.value_type(value).bits(), 32 | 64)
                && is_slp_store_val(f, value)
            {
                n += 1;
                if n >= 2 {
                    cand_blocks.push(b);
                    break;
                }
            }
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }
    let mut alias: Option<AliasInfo> = None;
    let mut changed = false;
    let mut users: Option<FxHashMap<Value, SmallVec<[Inst; 2]>>> = None;
    let mut iblocks: Option<Vec<Block>> = None;
    for b in cand_blocks {
        // Group stores by (base, lane type), groups in order of appearance.
        let mut gidx: FxHashMap<(Base, Type), usize> = FxHashMap::default();
        let mut groups = Vec::new();
        for &i in f.block_insts(b) {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i) {
                let ty = f.value_type(value);
                if flags.contains(MemFlags::VOLATILE)
                    || !(ty.is_int() || ty.is_float())
                    || !matches!(ty.bits(), 32 | 64)
                    || !is_slp_store_val(f, value)
                {
                    continue;
                }
                let (base, off) = decompose(f, addr, offset as i64);
                if base == Base::Unknown {
                    continue;
                }
                let key = (base, VecShape::from_lane(ty).unwrap().as_int().lane_ty());
                let k = *gidx.entry(key).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    groups.len() - 1
                });
                groups[k].1.push((off, i));
            }
        }
        let mut seeds: Vec<SmallVec<[Inst; 4]>> = Vec::new();
        for (key, mut v) in groups {
            if v.len() < 2 {
                continue;
            }
            let esz = key.1.bytes() as i64;
            let l = (16 / esz) as usize;
            v.sort_by_key(|&(o, _)| o);
            v.dedup_by_key(|x| x.0);
            let mut k = 0;
            while k + l <= v.len() {
                if (0..l).all(|j| v[k + j].0 == v[k].0 + j as i64 * esz) {
                    seeds.push(v[k..k + l].iter().map(|x| x.1).collect());
                    k += l;
                } else {
                    k += 1;
                }
            }
        }
        // Only stores of computed values seed: lanes must all come from the
        // same arithmetic operation. Copies (load/store pairs, moves through
        // bitcasts) are left to the backend's paired loads/stores, and seeds
        // of distinct or equal scalars never pack: skip them before building
        // anything.
        seeds.retain(|s| {
            let op = |i: Inst| match *f.inst(i) {
                InstData::Store { value, .. } => match f.value_inst_data(value) {
                    Some(InstData::Binary { op, .. }) => Some((0u8, *op as u8)),
                    Some(InstData::Unary { op, .. }) if !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull) => {
                        Some((1, *op as u8))
                    }
                    _ => None,
                },
                _ => None,
            };
            let o0 = op(s[0]);
            o0.is_some() && s[1..].iter().all(|&i| op(i) == o0)
        });
        if !seeds.is_empty() {
            let handed = handed_to_calls(f, b);
            if !handed.is_empty() {
                let pos: FxHashMap<Inst, usize> = f.block_insts(b).iter().enumerate().map(|(k, &i)| (i, k)).collect();
                seeds.retain(|s| !passed_to_call(f, &handed, &pos, s));
            }
        }
        if seeds.is_empty() {
            continue;
        }
        let fr: &Function = f;
        let mut g = Graph::new(fr, b, None);
        for s in &seeds {
            let lanes: Lanes = s.iter().map(|&i| match *fr.inst(i) {
                InstData::Store { value, .. } => fr.resolve(value),
                _ => unreachable!(),
            }).collect();
            // Every lane must store the same type.
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                continue;
            }
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) => {
                    g.roots.push(Root::Store { stores: s.clone(), node, at: 0 });
                }
                _ => g.rollback(cp),
            }
        }
        if g.roots.is_empty() || !rough_profit(&g) {
            continue;
        }
        // Use lists and instruction blocks are computed once per function:
        // emission elsewhere only adds users (affecting the cost estimate,
        // never correctness: packed scalars are left in place for DCE).
        let us = users.get_or_insert_with(|| users_of(fr, None));
        let ib_map = iblocks.get_or_insert_with(|| inst_blocks(fr));
        let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
        let Some(ext) = external_uses(&g, us, &ib) else { continue };
        let alias = alias.get_or_insert_with(|| AliasInfo::compute(fr));
        if !schedule(&mut g, alias, &ext) {
            continue;
        }
        let Some(plan) = plan_extracts(&g, ext) else { continue };
        let parts = g.into_parts();
        emit(f, b, None, parts, &plan, &[]);
        changed = true;
    }
    changed
}

/// Whether the object the stores `seed` write to is handed to a call after
/// them in their block. Callees read a struct they are given field by
/// field, and x86-64 cores forward a scalar store to a scalar load of the
/// same address almost for free (Zen 4: a dependency chain through an
/// 8-byte store and load takes 0.2 ns a trip), while a word loaded from a
/// 16-byte store waits for the vector to be forwarded (0.9 ns a trip more
/// than the same chain in registers, from either half). A `SipHash` state
/// built for `Hasher::write` (`v0 = k0 ^ c0`, `v2 = k0 ^ c2`, ...: one
/// splat and one `xor` per pair of words) paid that wait on the four words
/// the callee starts with, for every hashed key.
fn passed_to_call(f: &Function, handed: &FxHashMap<Base, usize>, pos: &FxHashMap<Inst, usize>, seed: &[Inst]) -> bool {
    let InstData::Store { addr, offset, .. } = *f.inst(seed[0]) else { unreachable!() };
    let base = decompose(f, addr, i64::from(offset)).0;
    let Some(&call) = handed.get(&base) else { return false };
    seed.iter().all(|&i| pos[&i] < call)
}

/// For each object handed to a call in `b`, the position of the last such call.
fn handed_to_calls(f: &Function, b: Block) -> FxHashMap<Base, usize> {
    let mut out = FxHashMap::default();
    for (k, &i) in f.block_insts(b).iter().enumerate() {
        if f.inst(i).is_call() {
            for a in f.inst_args(i) {
                if f.value_type(a).is_int() {
                    out.insert(decompose(f, a, 0).0, k);
                }
            }
        }
    }
    out
}

// -------------------------------------------------- division / root seeds

/// Seeds of [`slp_pairs`]: f64 divisions (`sqrt` when `roots`).
fn pair_seed(f: &Function, i: Inst, roots: bool) -> bool {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Fdiv, args: [x, _] } => !roots && f.value_type(x) == Type::F64,
        InstData::Unary { op: UnaryOp::Sqrt, arg, .. } => roots && f.value_type(arg) == Type::F64,
        _ => false,
    }
}

/// Packs pairs of independent f64 divisions (or square roots) of one block
/// with the isomorphic code that feeds them: a divider serves both lanes
/// of a `fdiv.2d` / `fsqrt.2d` in the time of one scalar operation (10%
/// more throughput on Apple cores, where an unrolled n-body step is bound
/// by the divider). The results are extracted for their scalar users.
///
/// The computation of the second lane is first moved up to the first
/// lane's (it is pure and does not depend on it), so that the vector code
/// precedes every user of the first result.
pub fn slp_pairs(f: &mut Function) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        // One scan per block: most have neither.
        let (mut divs, mut roots) = (0u32, 0u32);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fdiv, .. } => divs += 1,
                InstData::Unary { op: UnaryOp::Sqrt, .. } => roots += 1,
                _ => {}
            }
        }
        if (divs < 2 && roots < 2) || f.block_insts(b).len() > 4096 {
            continue;
        }
        if divs >= 2 {
            changed |= pack_block(f, b, false);
        }
        if roots >= 2 {
            changed |= pack_block(f, b, true);
        }
    }
    changed
}

/// [`slp_pairs_block`] that keeps the block as it was when nothing packs:
/// pairing hoists the second lane's computation before the cost model
/// decides, and a pass that reports no change must leave the function as it
/// was (`run_pass_indices` skips it later assuming exactly that).
fn pack_block(f: &mut Function, b: Block, roots: bool) -> bool {
    let before: Vec<Inst> = f.block_insts(b).to_vec();
    if slp_pairs_block(f, b, roots) {
        return true;
    }
    f.blocks[b.index()].insts = before;
    false
}

/// Moves the part of `c`'s computation that follows `a` in the block to
/// right after `a`. False (nothing moved) if `c` depends on `a` or on an
/// instruction that cannot be moved: only pure instructions move, and
/// loads that no effect (store, call, trap) separates from `a`.
fn hoist_slice(f: &mut Function, b: Block, a: Inst, c: Inst) -> bool {
    let insts = f.block_insts(b);
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let pa = pos[&a];
    let plain_load = |i: Inst| matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE));
    let barrier = (pa + 1..insts.len()).find(|&p| !f.inst(insts[p]).is_pure() && !plain_load(insts[p])).unwrap_or(insts.len());
    let mut seen: FxHashSet<Inst> = FxHashSet::default();
    let mut work = vec![c];
    let mut moved: Vec<usize> = Vec::new();
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        if i == a || seen.len() > 256 {
            return false;
        }
        let p = pos[&i];
        if p > pa {
            if !(f.inst(i).is_pure() || (plain_load(i) && p < barrier)) || f.inst(i).is_terminator() {
                return false;
            }
            moved.push(p);
        }
        f.for_each_arg(i, |v| {
            if let Some(d) = f.value_inst(f.resolve(v))
                && pos.contains_key(&d)
            {
                work.push(d);
            }
        });
    }
    moved.sort_unstable();
    if moved.iter().enumerate().all(|(k, &p)| p == pa + 1 + k) {
        return true;
    }
    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    out.extend_from_slice(&insts[..=pa]);
    out.extend(moved.iter().map(|&p| insts[p]));
    let is_moved: FxHashSet<usize> = moved.iter().copied().collect();
    out.extend(insts.iter().enumerate().skip(pa + 1).filter(|(p, _)| !is_moved.contains(p)).map(|(_, &i)| i));
    f.blocks[b.index()].insts = out;
    true
}

fn slp_pairs_block(f: &mut Function, b: Block, roots: bool) -> bool {
    // Pair the seeds in block order: neighbours of the same shape.
    let seeds: Vec<Inst> = f.block_insts(b).iter().copied().filter(|&i| pair_seed(f, i, roots)).collect();
    let similar = |f: &Function, a: Inst, c: Inst| {
        let (mut x, mut y): (SmallVec<[Value; 2]>, SmallVec<[Value; 2]>) = (SmallVec::new(), SmallVec::new());
        f.for_each_arg(a, |v| x.push(f.resolve(v)));
        f.for_each_arg(c, |v| y.push(f.resolve(v)));
        x.len() == y.len()
            && x.iter().zip(&y).all(|(&p, &q)| {
                p == q || (const_of(f, p).is_some() && const_of(f, q).is_some()) || (f.value_inst(p).is_some() && top_op(f, p) == top_op(f, q))
            })
    };
    let mut pairs: Vec<(Inst, Inst)> = Vec::new();
    let mut k = 0;
    while k + 1 < seeds.len() && pairs.len() < 64 {
        let (a, c) = (seeds[k], seeds[k + 1]);
        if similar(f, a, c) && hoist_slice(f, b, a, c) {
            pairs.push((a, c));
            k += 2;
        } else {
            k += 1;
        }
    }
    let dbg = std::env::var_os("FORGE_SLP_DEBUG").is_some();
    if dbg {
        eprintln!("slp_pairs {} {b}: {} seeds, {} pairs", f.name, seeds.len(), pairs.len());
    }
    if pairs.is_empty() {
        return false;
    }
    let fr: &Function = f;
    // Operations whose scalars are needed elsewhere stay scalar (their
    // bundle is gathered): rebuild until none is left.
    let mut no_pack: FxHashSet<Value> = FxHashSet::default();
    let mut round = 0;
    let (mut g, users) = loop {
        let mut g = Graph::new(fr, b, None);
        g.no_pack = no_pack.clone();
        let mut tops: FxHashSet<u32> = FxHashSet::default();
        for &(a, c) in &pairs {
            if g.owner.contains_key(&a) || g.owner.contains_key(&c) {
                continue;
            }
            let lanes: Lanes = SmallVec::from_slice(&[fr.first_result(a), fr.first_result(c)]);
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_)) => {
                    tops.insert(node);
                }
                _ => g.rollback(cp),
            }
        }
        if tops.is_empty() || !rough_profit(&g) {
            if dbg {
                eprintln!("  {} tops, {} nodes: no profit", tops.len(), g.nodes.len());
            }
            return false;
        }
        let users = users_of(fr, Some(&g.lane_of));
        let mut grew = false;
        for (v, &(id, _)) in &g.lane_of {
            if tops.contains(&id) || !matches!(g.nodes[id as usize].nk, NK::Op(_)) {
                continue;
            }
            if users.get(v).is_some_and(|us| us.iter().any(|u| !g.owner.contains_key(u))) {
                for &l in &g.nodes[id as usize].lanes {
                    grew |= no_pack.insert(l);
                }
            }
        }
        round += 1;
        if !grew {
            break (g, users);
        }
        if round > 4 {
            return false;
        }
    };
    let ib_map = inst_blocks(fr);
    let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
    let Some(ext) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        if dbg {
            eprintln!("  not schedulable");
        }
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext) else {
        if dbg {
            eprintln!("  {} nodes: extracts cost too much", g.nodes.len());
        }
        return false;
    };
    if dbg {
        eprintln!("  packed, {} nodes", g.nodes.len());
    }
    let parts = g.into_parts();
    emit(f, b, None, parts, &plan, &[]);
    true
}

// -------------------------------------------------------------- loop seeds

fn slp_loops(f: &mut Function) -> bool {
    let loops = crate::vectorize::two_block_loops(f);
    if loops.is_empty() {
        return false;
    }
    let has_fp_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty, .. } if matches!(ty, Type::F32 | Type::F64))
    });
    let mut changed = has_fp_bitcast && retype_float_params(f, &loops);
    let has_vector_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.value_type(arg) == Type::I128)
    });
    changed |= has_vector_bitcast && retype_vector_params(f, &loops);
    for (h, b) in loops {
        if f.block_params(h).len() >= 2 && slp_loop(f, h, b) {
            changed = true;
        }
    }
    changed
}

/// Loop-carried values kept as integer bits but only used as floats (SROA
/// types memcpy'd fields as integers): a header param of int type whose
/// every use is a `bitcast` to one float type, and whose incoming values
/// are `bitcast`s from that float type, integer constants or the param
/// itself, becomes a float param. Saves two register-file moves per
/// iteration and lets such values pack with float neighbours.
fn retype_float_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    // Candidate params -> float type they are bitcast to (None: no use yet).
    let mut cand: FxHashMap<Value, Option<Type>> = FxHashMap::default();
    for &(h, _) in loops {
        for &p in f.block_params(h) {
            if matches!(f.value_type(p), Type::I32 | Type::I64) {
                cand.insert(p, None);
            }
        }
    }
    if cand.is_empty() {
        return false;
    }
    let float_of = |t: Type| if t == Type::I32 { Type::F32 } else { Type::F64 };
    let mut bad: FxHashSet<Value> = FxHashSet::default();
    let mut casts: Vec<(Value, Value)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = f.inst(i);
        if let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *d
            && let Some(e) = cand.get_mut(&arg)
            && ty == float_of(f.value_type(arg))
        {
            *e = Some(ty);
            casts.push((arg, f.first_result(i)));
            continue;
        }
        if d.is_terminator() {
            // Branch args are checked per edge below; other operands
            // (conditions, switch selectors, returned values) disqualify.
            let mut other: SmallVec<[Value; 4]> = SmallVec::new();
            match *d {
                InstData::Brif { cond, .. } => other.push(cond),
                InstData::Switch { arg, .. } => other.push(arg),
                InstData::Return { args } => other.extend(f.list(args).iter().copied()),
                _ => {}
            }
            for v in other {
                if cand.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        f.for_each_arg(i, |v| {
            if cand.contains_key(&v) {
                bad.insert(v);
            }
        });
    }
    // Incoming values, edge by edge.
    let mut edges: FxHashMap<Block, Vec<(Inst, usize)>> = FxHashMap::default();
    let headers: FxHashSet<Block> = loops.iter().map(|x| x.0).collect();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if headers.contains(&bc.block) {
                    edges.entry(bc.block).or_default().push((t, e));
                }
                for (pos, &a) in f.list(bc.args).iter().enumerate() {
                    // A candidate passed to anything but its own position.
                    if cand.contains_key(&a) && f.block_params(bc.block).get(pos) != Some(&a) {
                        bad.insert(a);
                    }
                }
            }
        }
    }
    let mut changed = false;
    let mut dead_casts: FxHashSet<Inst> = FxHashSet::default();
    for &(h, _) in loops {
        let params: Vec<Value> = f.block_params(h).to_vec();
        for (k, &p) in params.iter().enumerate() {
            let Some(&Some(fty)) = cand.get(&p) else { continue };
            if bad.contains(&p) {
                continue;
            }
            let Some(es) = edges.get(&h) else { continue };
            let ok = es.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                a == p
                    || iconst_of(f, a).is_some()
                    || matches!(f.value_inst_data(a), Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == fty)
            });
            if !ok {
                continue;
            }
            // A new float param in the same position (bundles of neighbouring
            // params still line up). `p` keeps its integer type: aliases that
            // earlier rewrites left in the body name it, and an alias has the
            // type of the value it names.
            let np = f.make_value(fty, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            let es = es.clone();
            for (t, e) in es {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                let na = if a == p {
                    np
                } else if let Some((_, bits)) = iconst_of(f, a) {
                    let pb = f.layout.iter().copied().find(|&b| f.terminator(b) == Some(t)).unwrap();
                    let (ci, cv) = make_const(f, fty, bits).unwrap();
                    let at = f.end_insert_pos(pb);
                    f.blocks[pb.index()].insts.insert(at, ci);
                    cv
                } else {
                    let &InstData::Unary { arg, .. } = f.value_inst_data(a).unwrap() else { unreachable!() };
                    f.resolve(arg)
                };
                let bc = edge(f, t, e);
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for &(src, r) in &casts {
                if src == p {
                    dead_casts.insert(f.value_inst(r).unwrap());
                    f.replace_uses(r, np);
                }
            }
            changed = true;
        }
    }
    if !dead_casts.is_empty() {
        // The casts read the old integer param: drop them (their results
        // are aliased to the float one).
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            f.blocks[b.index()].insts.retain(|i| !dead_casts.contains(i));
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// A loop-carried `i128` that the loop uses as a vector and that comes
/// around the loop as one (`u128` state updated with vector intrinsics)
/// becomes a `v128` param: the value stays in a vector register instead of
/// moving to two general registers and back on every iteration. Whatever
/// else reads it gets a `bitcast` back, in the block that reads it.
fn retype_vector_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    let vector_of = |f: &Function, v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == Type::V128 => Some(f.resolve(arg)),
        _ => None,
    };
    let mut changed = false;
    for &(h, b) in loops {
        for k in 0..f.block_params(h).len() {
            let p = f.block_params(h)[k];
            if f.value_type(p) != Type::I128 {
                continue;
            }
            let cast_of_p = |f: &Function, i: Inst| matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.resolve(arg) == p);
            if ![h, b].iter().any(|&x| f.block_insts(x).iter().any(|&i| cast_of_p(f, i))) {
                continue;
            }
            // Every edge into the header: (source block, terminator, edge).
            let mut edges: Vec<(Block, Inst, usize)> = Vec::new();
            for &src in &f.layout {
                if let Some(t) = f.terminator(src) {
                    for e in 0..num_edges(f, t) {
                        if edge(f, t, e).block == h {
                            edges.push((src, t, e));
                        }
                    }
                }
            }
            let incoming = |f: &Function, t: Inst, e: usize| f.resolve(f.list(edge(f, t, e).args)[k]);
            if !edges.iter().all(|&(src, t, e)| {
                let a = incoming(f, t, e);
                (src != b && src != h) || a == p || vector_of(f, a).is_some()
            }) {
                continue;
            }
            resolve_aliases(f);
            let np = f.make_value(Type::V128, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            for (src, t, e) in edges {
                let a = incoming(f, t, e);
                let na = if a == p {
                    np
                } else if let Some(x) = vector_of(f, a) {
                    x
                } else {
                    let (ci, cv) = match iconst_of(f, a) {
                        Some((_, bits)) => make_vconst(f, bits),
                        None => make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg: a }, Type::V128),
                    };
                    let at = f.end_insert_pos(src);
                    f.blocks[src.index()].insts.insert(at, ci);
                    cv
                };
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for bi in 0..f.layout.len() {
                let x = f.layout[bi];
                let mut insts = std::mem::take(&mut f.blocks[x.index()].insts);
                // The vector uses read the param itself.
                insts.retain(|&i| {
                    let cast = cast_of_p(f, i);
                    if cast {
                        f.replace_uses(f.first_result(i), np);
                    }
                    !cast
                });
                // The others read it as an integer again, from the first one on.
                let reads = |f: &Function, i: Inst| {
                    let mut found = false;
                    f.for_each_arg(i, |v| found |= v == p);
                    found
                };
                if let Some(first) = insts.iter().position(|&i| reads(f, i)) {
                    let (ci, cv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I128, arg: np }, Type::I128);
                    for &i in &insts[first..] {
                        f.map_args(i, |v| if v == p { cv } else { v });
                    }
                    insts.insert(first, ci);
                }
                f.blocks[x.index()].insts = insts;
            }
            changed = true;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Lane width and kind of a param for bundling.
fn lane_bits(ty: Type) -> Option<u32> {
    ((ty.is_int() || ty.is_float()) && matches!(ty.bits(), 32 | 64)).then(|| ty.bits())
}

/// Opcode of `v` with `bitcast`/`nonnull` looked through.
fn top_op(f: &Function, mut v: Value) -> Option<(std::mem::Discriminant<InstData>, Option<BinaryOp>, Option<UnaryOp>)> {
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. } => v = arg,
            ref d => {
                let (b, u) = match *d {
                    InstData::Binary { op, .. } => (Some(op), None),
                    InstData::Unary { op, .. } => (None, Some(op)),
                    _ => (None, None),
                };
                return Some((std::mem::discriminant(d), b, u));
            }
        }
    }
    None
}

fn slp_loop(f: &mut Function, h: Block, b: Block) -> bool {
    if !f.block_params(b).is_empty() {
        return false;
    }
    let Some(bt) = f.terminator(b) else { return false };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if latch.block != h {
        return false;
    }
    let Some(ht) = f.terminator(h) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => else_dest,
        (false, true) => then_dest,
        _ => return false,
    };
    if exit.block == h || !exit.args.is_empty() {
        return false;
    }
    // Candidate bundles: consecutive params of one lane width whose back-edge
    // values have the same top opcode.
    let params: Vec<Value> = f.block_params(h).to_vec();
    let largs: Vec<Value> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut cands: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let mut k = 0;
    while k < params.len() {
        let Some(w) = lane_bits(f.value_type(params[k])) else {
            k += 1;
            continue;
        };
        let l = (128 / w) as usize;
        if k + l > params.len() {
            break;
        }
        // `p + c` in every lane (counters, pointer inductions): their
        // scalar uses (compares, addresses) would all need extracts.
        let induction = |j: usize| match f.value_inst_data(largs[k + j]) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                let p = params[k + j];
                (f.resolve(x) == p && const_of(f, y).is_some()) || (f.resolve(y) == p && const_of(f, x).is_some())
            }
            _ => false,
        };
        let ok = (0..l).all(|j| {
            let p = params[k + j];
            lane_bits(f.value_type(p)) == Some(w) && largs[k + j] != p
        }) && !(0..l).all(induction) && {
            let t0 = top_op(f, largs[k]);
            t0.is_some() && (1..l).all(|j| top_op(f, largs[k + j]) == t0)
        };
        if ok {
            cands.push((k..k + l).collect());
            k += l;
        } else {
            k += 1;
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    if cfg.preds(exit.block) != [h] {
        return false;
    }
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|&p| p != b).collect();
    let preheader = (outside.len() == 1)
        .then(|| outside[0])
        .filter(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })));
    let mut in_loop: FxHashSet<Inst> = FxHashSet::default();
    for blk in [h, b] {
        in_loop.extend(f.block_insts(blk).iter().copied());
    }
    let fr: &Function = f;
    // Shrink the set of bundles until every back-edge value packs.
    let mut bundles = cands;
    let mut tried: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let (parts, lp) = loop {
        if bundles.is_empty() {
            return false;
        }
        let mut param_lane = FxHashMap::default();
        for (bi, bd) in bundles.iter().enumerate() {
            for (j, &pi) in bd.iter().enumerate() {
                param_lane.insert(params[pi], (bi, j as u8));
            }
        }
        let lp = LoopCx { h, exit: exit.block, preheader, bundles: bundles.clone(), param_lane, in_loop: in_loop.clone() };
        let mut g = Graph::new(fr, b, Some(&lp));
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| params[pi]).collect();
            let ty = fr.value_type(lanes[0]);
            // Lanes may mix ints and floats of one width: use lane 0's type.
            let id = g.leaf(lanes.clone(), NK::Param(bi), ty);
            for (j, &v) in lanes.iter().enumerate() {
                g.lane_of.insert(v, (id, j as u8));
            }
        }
        let mut failed = None;
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| largs[pi]).collect();
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                failed = Some(bi);
                break;
            }
            match g.try_root(lanes) {
                Some(node) => g.roots.push(Root::Latch { bundle: bi, node }),
                None => {
                    failed = Some(bi);
                    break;
                }
            }
        }
        match failed {
            Some(bi) => {
                let bd = bundles.remove(bi);
                tried.push(bd);
            }
            None => {
                // Params left out (a greedy scan can pair `[z, vx]` and
                // `[vy, vz]`, both failing, and never try `[vx, vy]`): try
                // new consecutive bundles among them.
                let mut fresh: Vec<SmallVec<[usize; 4]>> = Vec::new();
                let mut k = 0;
                while k < params.len() {
                    let free = |p: usize| !bundles.iter().any(|b| b.contains(&p)) && !fresh.iter().any(|b| b.contains(&p));
                    let Some(w) = lane_bits(fr.value_type(params[k])) else {
                        k += 1;
                        continue;
                    };
                    let l = (128 / w) as usize;
                    let cand: SmallVec<[usize; 4]> = (k..k + l).collect();
                    let ok = k + l <= params.len()
                        && cand.iter().all(|&p| free(p) && lane_bits(fr.value_type(params[p])) == Some(w) && largs[p] != params[p])
                        && !tried.contains(&cand)
                        && {
                            let t0 = top_op(fr, largs[k]);
                            t0.is_some() && cand.iter().all(|&p| top_op(fr, largs[p]) == t0)
                        };
                    if ok {
                        fresh.push(cand);
                        k += l;
                    } else {
                        k += 1;
                    }
                }
                if !fresh.is_empty() {
                    tried.extend(fresh.iter().cloned());
                    bundles.extend(fresh);
                    continue;
                }
                if std::env::var_os("FORGE_SLP_DEBUG").is_some() {
                    eprintln!("slp_loop {} bundles {:?} (of {} params)", fr.name, bundles, params.len());
                }
                let parts = g.into_parts();
                break (parts, lp);
            }
        }
    };
    let mut g = Graph::from_parts(fr, b, Some(&lp), parts);
    // Param bundles whose lanes have mixed types: the node type is lane 0's;
    // extracts use each value's own type (same width).
    // Horizontal seeds: op(a, b) with [a, b] packing.
    let mut tried = 0;
    let binsts: Vec<Inst> = fr.block_insts(b).to_vec();
    for &i in &binsts {
        if tried >= MAX_HSEEDS {
            break;
        }
        let InstData::Binary { op, args: [x, y] } = *fr.inst(i) else { continue };
        let ty = fr.value_type(x);
        let ok = match ty {
            Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
            Type::I64 => matches!(op, BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax),
            _ => false,
        };
        let ok = ok
            && (!fr.ptr_32
                || VecShape::from_lane(ty).is_some_and(|shape| {
                    wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })
                }));
        if !ok || g.owner.contains_key(&i) {
            continue;
        }
        let (x, y) = (fr.resolve(x), fr.resolve(y));
        if x == y || top_op(fr, x).is_none() || top_op(fr, x) != top_op(fr, y) {
            continue;
        }
        tried += 1;
        let cp = g.checkpoint();
        match g.try_root(SmallVec::from_slice(&[x, y])) {
            Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) && !g.owner.contains_key(&i) => {
                g.hroots.insert(i);
                g.roots.push(Root::Horizontal { inst: i, op, node })
            }
            _ => g.rollback(cp),
        }
    }
    if !rough_profit(&g) {
        return false;
    }
    let users = users_of(fr, Some(&g.lane_of));
    let ib = |i: Inst| {
        if in_loop.contains(&i) {
            if fr.block_insts(b).contains(&i) { b } else { h }
        } else {
            exit.block
        }
    };
    let Some(ext) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext) else { return false };
    // Exit extracts need the exit block to dominate the outside uses: the
    // exit's only predecessor is the header, and outside uses of header
    // params are dominated by the header, hence by the exit.
    let nb = lp.bundles.len();
    let parts = g.into_parts();
    // New vector params, fed on every entry edge with the packed init values.
    let vparams: Vec<Value> = (0..nb).map(|_| f.append_block_param(h, Type::V128)).collect();
    let mut entry_edges: Vec<(Block, Inst, usize)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p).unwrap();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entry_edges.push((p, t, e));
            }
        }
    }
    for (pb, t, e) in entry_edges {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut new_insts: Vec<Inst> = Vec::new();
        let mut vals: Vec<Value> = Vec::new();
        for bd in &lp.bundles {
            let ty = f.value_type(params[bd[0]]);
            let shape = VecShape::from_lane(ty).unwrap();
            let x0 = f.resolve(init[bd[0]]);
            let x0 = as_type(f, &mut new_insts, x0, ty);
            let (i0, mut v) = make1(f, InstData::Splat { shape, arg: x0 }, Type::V128);
            new_insts.push(i0);
            for (j, &pi) in bd.iter().enumerate().skip(1) {
                let x = f.resolve(init[pi]);
                let x = as_type(f, &mut new_insts, x, ty);
                let (ii, nv) = make1(f, InstData::InsertLane { shape, lane: j as u8, args: [v, x] }, Type::V128);
                new_insts.push(ii);
                v = nv;
            }
            vals.push(v);
        }
        let end = f.end_insert_pos(pb);
        let tail = &f.blocks[pb.index()].insts[end..];
        let after_call = f.invoking_call(pb).is_some()
            && lp.bundles.iter().flatten().any(|&pi| {
                matches!(f.values[f.resolve(init[pi]).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
            });
        let at = if after_call { f.blocks[pb.index()].insts.len() - 1 } else { end };
        f.blocks[pb.index()].insts.splice(at..at, new_insts);
        append_edge_args(f, t, e, &vals);
    }
    emit(f, b, Some(&lp), parts, &plan, &vparams);
    true
}

/// `v` reinterpreted as `ty` (same width).
fn as_type(f: &mut Function, out: &mut Vec<Inst>, v: Value, ty: Type) -> Value {
    if f.value_type(v) == ty {
        return v;
    }
    let (i, r) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
    out.push(i);
    r
}

#[cfg(test)]
mod tests {
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{InstData, Type, parse::parse_module, verify::verify_module};

    /// `dst[0..32] = key ^ src[0..32]` with the 256-bit key xored in two
    /// halves (a cipher's keystream): with AVX2 on x86-64, one 32-byte load,
    /// xor and store, the halves joined again.
    const HALVES: &str = r#"
decl @g() import nounwind
func @f(i64, i64, i64) export target_features "avx2" {
  noalias_args 0 1 2
block0(dst: i64, src: i64, key: i64):
  a = load.v256 notrap key
  alo = vhalf.lo a
  ahi = vhalf.hi a
  x0 = load.v128 notrap src
  x1 = load.v128 notrap src+16
  y0 = vbxor.i8x16 alo, x0
  y1 = vbxor.i8x16 ahi, x1
  store notrap y0, dst
  store notrap y1, dst+16
  return
}
func @main(i64) -> i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(n: i64):
  d = stack_addr ss0
  s = stack_addr ss1
  k = stack_addr ss2
  m = iconst.i64 0x9e3779b97f4a7c15
  s0 = imul n, m
  s1 = iadd s0, m
  s2 = imul s1, m
  s3 = bxor s2, n
  store s0, s
  store s1, s+8
  store s2, s+16
  store s3, s+24
  store s3, k
  store s1, k+8
  store s0, k+16
  store s2, k+24
  call @f(d, s, k)
  r0 = load.i64 d
  r1 = load.i64 d+8
  r2 = load.i64 d+16
  r3 = load.i64 d+24
  t0 = imul r0, m
  t1 = iadd t0, r1
  t2 = imul t1, m
  t3 = iadd t2, r2
  t4 = imul t3, m
  t5 = iadd t4, r3
  return t5
}
"#;

    /// A `SipHash` state built in a slot: `v0 = k0 ^ c0` and `v2 = k0 ^ c2`
    /// side by side (one splat and one xor as a vector), then `v1`, `v3`.
    const SIP_STATE: &str = r#"
decl @write(i64) import nounwind
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 8 align 8
block0(k0: i64, k1: i64):
  s = stack_addr ss0
  c0 = iconst.i64 0x736f6d6570736575
  c1 = iconst.i64 0x646f72616e646f6d
  c2 = iconst.i64 0x6c7967656e657261
  c3 = iconst.i64 0x7465646279746573
  v0 = bxor k0, c0
  v2 = bxor k0, c2
  v1 = bxor k1, c1
  v3 = bxor k1, c3
  store v0, s
  store v2, s+8
  store v1, s+16
  store v3, s+24
TAIL
}
"#;

    #[test]
    fn stores_handed_to_a_call_stay_scalar() {
        for (tail, packed) in [
            // Handed to a callee, which reads the words one by one.
            ("  call @write(s)\n  r = load.i64 s\n  return r", 0),
            // Another object handed to the callee.
            ("  t = stack_addr ss1\n  call @write(t)\n  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
            // Read back as vectors: the vector stores forward to them.
            ("  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
        ] {
            let orig = parse_module(&SIP_STATE.replace("TAIL", tail)).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let decls = m.decls.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let vstores = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
                .count();
            assert_eq!(vstores, packed, "{tail}\n{f}");
            if !tail.contains("call") {
                for (a, b) in [(0, 0), (1, -1), (0x0123_4567_89ab_cdef, 42)] {
                    check_refines(&run_outcome(&orig, id, &[Val::i64(a), Val::i64(b)], 100), &run_outcome(&m, id, &[Val::i64(a), Val::i64(b)], 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn halves_stored_side_by_side_pair_into_one_avx2_operation() {
        let run = |src: &str, x86: bool| {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            m.decls.x86_64 = x86;
            let decls = m.decls.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let main = orig.decls.func_by_name("main").unwrap();
            for n in [0, 1, 7, -3] {
                check_refines(&run_outcome(&orig, main, &[Val::i64(n)], 1000), &run_outcome(&m, main, &[Val::i64(n)], 1000)).unwrap();
            }
            let f = m.body(id).unwrap();
            let count = |ty: Type, store: bool| {
                f.layout_insts()
                    .filter(|&(_, i)| match *f.inst(i) {
                        InstData::Load { ty: t, .. } => !store && t == ty,
                        InstData::Store { value, .. } => store && f.value_type(value) == ty,
                        _ => false,
                    })
                    .count()
            };
            (count(Type::V256, false), count(Type::V256, true), count(Type::V128, true), format!("{f}"))
        };
        let (loads, stores, halves, t) = run(HALVES, true);
        assert_eq!((loads, stores, halves), (2, 1, 0), "{t}");
        assert!(t.contains("vbxor.i8x32") && t.contains("vconcat"), "{t}");
        // Not on another target, nor without AVX2, nor across a call that
        // may read what the first store wrote.
        let no_avx2 = HALVES.replace(" target_features \"avx2\"", "");
        let call = HALVES.replace("  store notrap y0, dst\n", "  store notrap y0, dst\n  call @g()\n");
        for (src, x86) in [(HALVES, false), (no_avx2.as_str(), true), (call.as_str(), true)] {
            let (loads, stores, halves, t) = run(src, x86);
            assert_eq!((loads, stores, halves), (1, 0, 2), "{t}");
        }
    }

    #[test]
    fn slp_vectorizes_interleaved_rmw_f32x4_on_disjoint_slots() {
        let src = r#"
func @f(f32, f32, f32, f32, f32, f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, s0: f32, s1: f32, s2: f32, s3: f32):
  p = stack_addr ss0
  q = stack_addr ss1
  store a0, p
  store a1, p+4
  store a2, p+8
  store a3, p+12
  store s0, q
  store s1, q+4
  store s2, q+8
  store s3, q+12
  jump block1
block1:
  x0 = load.f32 notrap p
  y0 = load.f32 notrap q
  z0 = fadd x0, y0
  store notrap z0, p
  x1 = load.f32 notrap p+4
  y1 = load.f32 notrap q+4
  z1 = fadd x1, y1
  store notrap z1, p+4
  x2 = load.f32 notrap p+8
  y2 = load.f32 notrap q+8
  z2 = fadd x2, y2
  store notrap z2, p+8
  x3 = load.f32 notrap p+12
  y3 = load.f32 notrap q+12
  z3 = fadd x3, y3
  store notrap z3, p+12
  r0 = load.f32 notrap p
  r1 = load.f32 notrap p+4
  r2 = load.f32 notrap p+8
  r3 = load.f32 notrap p+12
  t0 = fadd r0, r1
  t1 = fadd r2, r3
  res = fadd t0, t1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "interleaved RMW on disjoint stack slots should SLP-vectorize:\n{f}");
        assert!(
            f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
            "expected v128 load:\n{f}"
        );
        let args = [1.0f32, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5].map(|x| Val::new(Type::F32, x.to_bits() as u128));
        check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
    }

    #[test]
    fn slp_does_not_reorder_aliasing_interleaved_rmw() {
        let src = r#"
func @kernel(i64, i64) local {
block0(p: i64, q: i64):
  x0 = load.f32 p
  y0 = load.f32 q
  z0 = fadd x0, y0
  store z0, p
  x1 = load.f32 p+4
  y1 = load.f32 q+4
  z1 = fadd x1, y1
  store z1, p+4
  x2 = load.f32 p+8
  y2 = load.f32 q+8
  z2 = fadd x2, y2
  store z2, p+8
  x3 = load.f32 p+12
  y3 = load.f32 q+12
  z3 = fadd x3, y3
  store z3, p+12
  return
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        assert!(!changed, "unknown aliasing pointers in interleaved RMW must not SLP-reorder");
    }

    /// A loop-carried integer only read as a float becomes a float param
    /// while an alias of the integer param is still in the body (the
    /// parser leaves one for the exit's forward use, as other passes do
    /// with `replace_uses`): the alias must keep the type of what it names.
    #[test]
    fn float_param_retype_keeps_stale_aliases_well_typed() {
        for (int, float, init, step) in [("i32", "f32", "1", "-1082130432"), ("i64", "f64", "-1", "4607182418800017408")] {
            let src = format!(
                r#"
func @f(i64) -> {float} export {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.{int} {init}
  jump block1(zero, a)
block2:
  r = bitcast.{float} x
  return r
block1(i: i64, x: {int}):
  more = icmp ult i, n
  brif more, block3, block2
block3:
  b = iconst.{int} {step}
  i2 = iadd i, one
  jump block1(i2, b)
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let id = orig.decls.func_by_name("f").unwrap();
            assert!(orig.body(id).unwrap().has_aliases(), "{int}: the forward use must leave an alias");
            let mut m = orig.clone();
            let decls = m.decls.clone();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
            assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx), "{int}");
            verify_module(&m).unwrap_or_else(|e| panic!("{int}: {e}\n{m}"));
            let f = m.body(id).unwrap();
            let h = f.layout[2];
            assert_eq!(f.value_type(f.block_params(h)[1]).to_string(), float, "{int}: not retyped\n{f}");
            for n in 0..3 {
                let (before, after) = (run_outcome(&orig, id, &[Val::i64(n)], 100), run_outcome(&m, id, &[Val::i64(n)], 100));
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{int} n={n}: {e}\n{m}"));
            }
        }
    }
}
