//! Scalar replacement of aggregates + mem2reg.
//!
//! A stack slot is promoted when its address is only used by non-volatile
//! loads and stores (through constant offsets), or as a `memcpy`/`memmove`/
//! `memset` operand with a small constant length; if the address escapes
//! (passed to a call, stored, used as a block argument, ...), the blocks
//! reachable from the escaping uses keep memory semantics and everything else
//! is still promoted: on every edge entering that escaped region the promoted
//! fields are stored back to the slot (within a bounded budget). Memory
//! operations touching
//! such slots are first expanded into loads/stores, chunked along the field
//! boundaries of the slots involved. Accesses are then partitioned into
//! fields: identical `(offset, size)` accesses form a field of that type
//! (int/float punning via `bitcast`); overlapping accesses of different sizes
//! form an integer field (≤ 8 bytes) accessed with shifts/masks
//! (little-endian). An overlap too wide to represent stays in memory.
//! Each representable field becomes an SSA variable: block params are
//! placed at the iterated dominance frontier of its stores, pruned by
//! liveness, and uses are renamed in one dominator-tree walk. Reads of
//! never-written bytes produce zero.

use std::collections::VecDeque;

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    // Only a copy from a data symbol (whole, or a store of a piece loaded
    // from one) can initialize a slot to constant data. Other copies need
    // no whole-function constant-copy analysis.
    let c = f.layout_insts().any(|(_, i)| crate::slotfwd::is_const_copy_candidate(f, i)) && crate::slotfwd::const_copies(f, cx);
    let a = crate::slotfwd::run(f, cx);
    let changed = sroa(f) | a | c;
    // The markers of the slots promoted away: barriers to the passes until
    // `compact`, and nothing to scope.
    if changed {
        crate::util::drop_unreferenced_lifetimes(f);
    }
    changed
}

const MAX_MEMOP_EXPAND: u64 = 128;
/// Fixed-size `MemOp::Copy`/`Move`/`Set` touching a `Type::V256`-accessed slot
/// (such as 4-way AVX2 ChaCha20's 256-byte `8 x v256` state) expand up to this
/// many bytes (at most 8 `v256` loads + 8 `v256` stores).
const MAX_V256_MEMOP_EXPAND: u64 = 256;
/// A copy or move of `MAX_MEMOP_EXPAND < len <= MAX_V256_MEMOP_EXPAND`
/// bytes between two promotable slots without `Type::V256` accesses is
/// expanded when it runs in a loop and the fields of both slots cut it into
/// at most this many loads (and as many stores): a state of words passed by
/// value from one temporary to the next (the 4-block ChaCha state of
/// `rand_chacha`'s portable backend, 32 x `i64`, copied in and out of every
/// double round), not a byte buffer. Outside a loop such a copy is a move
/// of a large value (`syn`'s `Expr` from one temporary to the next): as
/// pieces it would only go through 32 registers on its way to memory (and
/// their spills), where the whole copy is a few 32-byte vector moves.
const MAX_WIDE_COPY_PIECES: usize = 32;
/// Copies and fills of up to this many bytes are expanded on wasm32 even
/// for slots that are only copied (see [`expand_memops`]): one `i64` load
/// and store.
const WASM_MEMOP_INLINE: u128 = 8;
/// Field stores on the edges entering escaped regions (accesses x edges,
/// over the slots promoted outside their escaped region) a function may
/// have, in all and per instruction, before the slots that need more than
/// `MAX_SLOT_STORE_BACKS` stay in memory.
const MAX_STORE_BACKS: usize = 4096;
const MAX_STORE_BACKS_PER_INST: usize = 16;

/// Block params are indexed by `u16`: each promoted variable may add one
/// param to a join block, so the promoted variables of a function plus the
/// params a block already has must stay within the `u16::MAX + 1` indices
/// `u16` can address. Past that, the remaining slots stay in memory.
fn fits_param_budget(existing_max: usize, promoted: usize, new: usize) -> bool {
    const MAX_PARAMS: usize = u16::MAX as usize + 1;
    existing_max
        .checked_add(promoted)
        .and_then(|n| n.checked_add(new))
        .is_some_and(|n| n <= MAX_PARAMS)
}

const MAX_SLOT_STORE_BACKS: usize = 32;
/// Field stores on the unwind edges entering a slot's escaped region (the
/// same bound, over the edges that lead to cleanup code) a slot may need
/// before it stays in memory, whatever the function's budget. A local
/// that the cleanup code drops through a call escapes there only: with
/// `n` calls that may unwind while it is live, promoting it stores every
/// field on `n` edges, in code that runs when a panic unwinds, and keeps
/// the fields alive up to each of those calls. carnet's perf bench had
/// 111 000 stores in its cleanup code, a fifth of it: with this limit
/// its `__text` is 5.2% smaller for as many instructions retired, and
/// syn's with `panic=unwind` 5.7% smaller for 0.6% more. Below the limit
/// are the `String`s and `Vec`s that nine or ten calls may unwind past
/// (three fields, 27 to 30 stores): promoted, their drop on the normal
/// path folds, and with a limit of 24 carnet's code is 2.8% larger than
/// with 32. Nothing changes without `panic=unwind`.
const MAX_PAD_STORE_BACKS: usize = 32;

/// Field stores on the edges into escaped regions a function has before
/// the edges that store the same share them (see [`insert_store_backs`]).
/// Many slots that are each below the limits above add up.
const MAX_PRIVATE_STORE_BACKS: usize = 32;

#[derive(Copy, Clone, Debug)]
struct Access {
    inst: Inst,
    block: Block,
    off: i64,
    ty: Type,
    store: bool,
}

#[derive(Default)]
struct SlotUses {
    /// Not promotable at all (volatile or out-of-bounds accesses).
    bad: bool,
    /// Blocks where the address escapes. Everything reachable from them
    /// (the "escaped region") keeps using memory; the rest is promoted and
    /// the values are stored back on edges entering the escaped region.
    escapes: SmallVec<[Block; 2]>,
    accesses: SmallVec<[Access; 4]>,
    memops: Vec<(Inst, Block)>,
}

impl SlotUses {
    fn escape(&mut self, b: Block) {
        if !self.escapes.contains(&b) {
            self.escapes.push(b);
        }
    }
}

struct Analysis {
    slots: Vec<SlotUses>,
    /// (slot, offset) each derived address value points to.
    derived: Vec<(StackSlot, i64)>,
    /// Non-bad slots that have a `Type::V256` access (or are transitively
    /// connected to one via a `<= MAX_V256_MEMOP_EXPAND` copy/move).
    v256_slots: BitSet,
    /// Whether an operand seen is an alias (every operand of the reachable
    /// instructions goes through [`Analysis::derived`]).
    alias_args: std::cell::Cell<bool>,
}

impl Analysis {
    #[inline(always)]
    fn derived(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        self.derived_of::<false>(f, v)
    }

    #[inline(always)]
    fn derived_of<const RESOLVED: bool>(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        let r = if RESOLVED {
            v
        } else {
            let r = f.resolve(v);
            if r != v {
                self.alias_args.set(true);
            }
            r
        };
        let d = self.derived[r.index()];
        d.0.is_valid().then_some(d)
    }
}

fn analyze(f: &Function, rpo: &[Block], derived: Vec<(StackSlot, i64)>) -> Analysis {
    if crate::util::pipe_operands_resolved(f) {
        analyze_inner::<true>(f, rpo, derived)
    } else {
        analyze_inner::<false>(f, rpo, derived)
    }
}

fn analyze_inner<const RESOLVED: bool>(f: &Function, rpo: &[Block], mut derived: Vec<(StackSlot, i64)>) -> Analysis {
    derived.clear();
    derived.resize(f.values.len(), (StackSlot::INVALID, 0));
    let mut a = Analysis {
        slots: (0..f.slots.len()).map(|_| SlotUses::default()).collect(),
        derived,
        v256_slots: BitSet::new(f.slots.len()),
        alias_args: std::cell::Cell::new(false),
    };
    let mut has_der = false;
    for &b in rpo {
        for &i in f.block_insts(b) {
            let bad = |a: &mut Analysis, v: Value| {
                if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                    a.slots[s.index()].escape(b);
                }
            };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    a.derived[f.first_result(i).index()] = (slot, offset as i64);
                    has_der = true;
                }
                _ if RESOLVED && !has_der => {}
                // `nonnull(addr)` is the same address.
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(d) = a.derived_of::<RESOLVED>(f, arg) {
                        a.derived[f.first_result(i).index()] = d;
                    }
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                    let r = f.first_result(i);
                    let (dx, dy) = (a.derived_of::<RESOLVED>(f, x), a.derived_of::<RESOLVED>(f, y));
                    match (dx, dy) {
                        (None, None) => {}
                        (Some((s, o)), None) if let Some((_, k)) = iconst_of(f, y) => {
                            let k = k as u64 as i64;
                            a.derived[r.index()] = (s, if op == BinaryOp::Iadd { o.wrapping_add(k) } else { o.wrapping_sub(k) });
                        }
                        (None, Some((s, o))) if op == BinaryOp::Iadd && let Some((_, k)) = iconst_of(f, x) => {
                            a.derived[r.index()] = (s, o.wrapping_add(k as u64 as i64));
                        }
                        _ => {
                            for (s, _) in [dx, dy].into_iter().flatten() {
                                a.slots[s.index()].escape(b);
                            }
                        }
                    }
                }
                InstData::Load { ty, flags, addr, offset } => {
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: false });
                        }
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    bad(&mut a, value);
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let ty = f.value_type(value);
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: true });
                        }
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    bad(&mut a, len);
                    let small = iconst_of(f, len).is_some_and(|(_, k)| k as u64 <= MAX_V256_MEMOP_EXPAND);
                    let mut sides: SmallVec<[Value; 2]> = SmallVec::new();
                    sides.push(dst);
                    if kind != MemOpKind::Set {
                        sides.push(src);
                    } else {
                        bad(&mut a, src);
                    }
                    for v in sides {
                        if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                            let su = &mut a.slots[s.index()];
                            if small {
                                if !su.memops.iter().any(|&(m, _)| m == i) {
                                    su.memops.push((i, b));
                                }
                            } else {
                                su.escape(b);
                            }
                        }
                    }
                }
                InstData::Unary { arg, .. } => bad(&mut a, arg),
                InstData::Binary { args: [x, y], .. }
                | InstData::Icmp { args: [x, y], .. }
                | InstData::Fcmp { args: [x, y], .. } => {
                    bad(&mut a, x);
                    bad(&mut a, y);
                }
                InstData::Select { cond, args: [x, y] } => {
                    bad(&mut a, cond);
                    bad(&mut a, x);
                    bad(&mut a, y);
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                        a.slots[s.index()].escape(b);
                    }
                }),
            }
        }
    }
    // Out-of-bounds accesses: leave such slots alone.
    // Also defer wide slots (`>= 32` bytes) in feature-blocked helpers until
    // they are inlined into a feature-unlocking caller (or finalized standalone).
    let defer_wide = crate::util::defer_wide_slots();
    let mut has_wide_memop = false;
    let mut has_any_v256 = false;
    for (si, su) in a.slots.iter_mut().enumerate() {
        let size = f.slots[si].size as i64;
        if (defer_wide && size >= 32)
            || su.accesses.iter().any(|x| x.off < 0 || x.off > size - x.ty.bytes() as i64)
        {
            su.bad = true;
            continue;
        }
        if su.accesses.iter().any(|x| x.ty == Type::V256) {
            a.v256_slots.insert(si);
            has_any_v256 = true;
        }
        if !has_wide_memop && !su.memops.is_empty() {
            has_wide_memop = su.memops.iter().any(|&(m, _)| {
                matches!(*f.inst(m), InstData::MemOp { args: [_, _, len], .. }
                    if iconst_of(f, len).is_some_and(|(_, k)| k as u64 > MAX_MEMOP_EXPAND))
            });
        }
    }
    if has_any_v256 {
        // Propagate `v256_slots` across fixed-size Copy/Move edges between
        // non-bad slots so intermediate 256-byte state buffers expand as V256.
        let mut copy_edges: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        for (si, su) in a.slots.iter().enumerate() {
            if su.bad {
                continue;
            }
            for &(m, _) in &su.memops {
                if let InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, _] } = *f.inst(m)
                    && let Some((ds, _)) = a.derived_of::<RESOLVED>(f, dst)
                    && let Some((ss, _)) = a.derived_of::<RESOLVED>(f, src)
                    && ds != ss
                    && ds.index() == si
                    && !a.slots[ss.index()].bad
                {
                    copy_edges.push((ds.index(), ss.index()));
                }
            }
        }
        if !copy_edges.is_empty() {
            loop {
                let mut added = false;
                for &(ds, ss) in &copy_edges {
                    let dv = a.v256_slots.contains(ds);
                    let sv = a.v256_slots.contains(ss);
                    if dv && !sv {
                        a.v256_slots.insert(ss);
                        added = true;
                    } else if sv && !dv {
                        a.v256_slots.insert(ds);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
    }
    if has_wide_memop {
        // Only keep `128 < len <= 256` memops when at least one side touches a
        // `v256_slots` member (and constant byte for `Set`). Everything else
        // escapes as before so non-AVX functions never gain `V256` ops.
        let derived_v256 = |a: &Analysis, v: Value| -> bool {
            a.derived_of::<RESOLVED>(f, v)
                .is_some_and(|(s, _)| !a.slots[s.index()].bad && a.v256_slots.contains(s.index()))
        };
        let mut drop_ops: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        let mut loops: Option<std::rc::Rc<crate::util::Analyses>> = None;
        for (si, su) in a.slots.iter().enumerate() {
            if su.bad || su.memops.is_empty() {
                continue;
            }
            for (mi, &(m, mb)) in su.memops.iter().enumerate() {
                let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(m) else { continue };
                let Some((_, k)) = iconst_of(f, len) else { continue };
                if (k as u64) <= MAX_MEMOP_EXPAND {
                    continue;
                }
                let ok = match kind {
                    MemOpKind::Set => iconst_of(f, f.resolve(src)).is_some() && derived_v256(&a, dst),
                    MemOpKind::Copy | MemOpKind::Move => {
                        derived_v256(&a, dst)
                            || derived_v256(&a, src)
                            || wide_copy_pieces(&a, [dst, src].map(|v| a.derived_of::<RESOLVED>(f, v)), k as u64)
                                .is_some_and(|n| n <= MAX_WIDE_COPY_PIECES)
                                && loops
                                    .get_or_insert_with(|| crate::util::analyses_loops(f))
                                    .li()
                                    .block_loop[mb.index()]
                                    .is_some()
                    }
                };
                if !ok {
                    drop_ops.push((si, mi));
                }
            }
        }
        for &(si, mi) in drop_ops.iter().rev() {
            let (_, b) = a.slots[si].memops.remove(mi);
            a.slots[si].escape(b);
        }
    }
    a
}

/// The loads a copy of `len` bytes between the two promotable slots at
/// `sides` expands into (see [`expand_memops`]): cut at every field
/// boundary either slot has inside the copy, each piece moved in 8-, 4-,
/// 2- and 1-byte chunks. `None` when a side is not a promotable slot.
fn wide_copy_pieces(a: &Analysis, sides: [Option<(StackSlot, i64)>; 2], len: u64) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let mut cuts: Vec<i64> = vec![0, len];
    for side in sides {
        let (s, o) = side?;
        let su = &a.slots[s.index()];
        if su.bad {
            return None;
        }
        for acc in &su.accesses {
            let rel = acc.off.wrapping_sub(o);
            for p in [rel, rel.wrapping_add(acc.ty.bytes() as i64)] {
                if p > 0 && p < len {
                    cuts.push(p);
                }
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    Some(cuts.windows(2).map(|w| (w[1] - w[0]) as usize).map(|n| n / 8 + (n % 8).count_ones() as usize).sum())
}

/// Caches forward closures for escape roots shared by multiple slots.
struct Reach {
    /// Index in `sets` of each block's set, or `u32::MAX`.
    of: Vec<u32>,
    sets: Vec<BitSet>,
    /// Words the kept sets may take in all.
    budget: usize,
    work: VecDeque<Block>,
}

impl Reach {
    fn new(nb: usize) -> Reach {
        Reach { of: vec![u32::MAX; nb], sets: Vec::new(), budget: 1 << 18, work: VecDeque::new() }
    }

    fn known(&self, b: Block) -> Option<usize> {
        let k = self.of[b.index()];
        (k != u32::MAX).then_some(k as usize)
    }

    /// Adds the closures of any cached roots and caches shared roots while
    /// the budget permits. Walks the remaining roots together.
    fn add(&mut self, cfg: &Cfg, roots: &[Block], escape_counts: &[u8], m: &mut BitSet) {
        let words = self.of.len().div_ceil(64);
        for &b in roots {
            if m.contains(b.index()) {
                continue;
            }
            if let Some(k) = self.known(b) {
                m.union_with(&self.sets[k]);
            } else if escape_counts[b.index()] >= 2 && words <= self.budget {
                self.budget -= words;
                let mut closure = BitSet::new(self.of.len());
                self.search(cfg, &[b], &mut closure);
                m.union_with(&closure);
                self.of[b.index()] = self.sets.len() as u32;
                self.sets.push(closure);
            }
        }
        self.search(cfg, roots, m);
    }

    /// Extends an already forward-closed set from all unmarked roots.
    /// Marking blocks when queued keeps converging paths from rewalking them.
    fn search(&mut self, cfg: &Cfg, roots: &[Block], m: &mut BitSet) {
        for &b in roots {
            if m.insert(b.index()) {
                self.work.push_back(b);
            }
        }
        while let Some(x) = self.work.pop_front() {
            for &s in cfg.succs(x) {
                if !m.contains(s.index()) {
                    if let Some(k) = self.known(s) {
                        m.union_with(&self.sets[k]);
                    } else {
                        m.insert(s.index());
                        self.work.push_back(s);
                    }
                }
            }
        }
    }
}

/// Blocks reachable from the slot's escape points (where memory semantics
/// must be kept). `None` if the slot never escapes.
fn escaped_region(f: &Function, cfg: &Cfg, su: &SlotUses, escape_counts: &[u8], reach: &mut Reach) -> Option<BitSet> {
    if su.escapes.is_empty() {
        return None;
    }
    let mut m = BitSet::new(f.blocks.len());
    reach.add(cfg, &su.escapes, escape_counts, &mut m);
    Some(m)
}

/// Restricts each slot to the accesses outside its escaped region.
fn restrict(f: &Function, cfg: &Cfg, entry: Block, an: &mut Analysis, reach: &mut Option<Reach>) -> Vec<Option<BitSet>> {
    if !an.slots.iter().any(|su| !su.bad && !su.escapes.is_empty() && (!su.accesses.is_empty() || !su.memops.is_empty())) {
        return vec![None; an.slots.len()];
    }
    let mut regions = vec![None; an.slots.len()];
    // Fast path: slots that escape in the entry block (everything is escaped)
    // or only have accesses in their single escape block need no BFS at all.
    let mut need_bfs = false;
    for su in an.slots.iter_mut() {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        if su.escapes.contains(&entry)
            || (su.escapes.len() == 1
                && su.accesses.iter().all(|a| a.block == su.escapes[0])
                && su.memops.iter().all(|&(_, b)| b == su.escapes[0]))
        {
            su.accesses.clear();
            su.memops.clear();
        } else {
            need_bfs = true;
        }
    }
    if !need_bfs {
        return regions;
    }
    let reach = reach.get_or_insert_with(|| Reach::new(f.blocks.len()));
    let mut escape_counts = vec![0u8; f.blocks.len()];
    for su in &an.slots {
        if su.bad || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        for &b in &su.escapes {
            let count = &mut escape_counts[b.index()];
            *count = count.saturating_add(1);
        }
    }
    for (su, reg) in an.slots.iter_mut().zip(regions.iter_mut()) {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        let r = escaped_region(f, cfg, su, &escape_counts, reach);
        if let Some(m) = &r {
            su.accesses.retain(|a| !m.contains(a.block.index()));
            su.memops.retain(|&(_, b)| !m.contains(b.index()));
        }
        *reg = r;
    }
    regions
}

pub fn sroa(f: &mut Function) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    // Store-back edges must not turn a shared landingpad's unwind
    // predecessors into ordinary jumps: a later pad split would lose
    // their exception pointer. Capture it on private pads first.
    let split = forge_ir::unwind::needs_unwind_split(f) && forge_ir::unwind::split_unwind_edges(f);
    if split {
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    // Start with RPO+CFG only; build the dominator tree lazily only when a
    // slot actually turns out to be promotable.
    let mut ana = crate::util::analyses_rpo(f);
    let pruned = ana.rpo().len() != f.layout.len();
    if pruned {
        let mut live = BitSet::new(f.blocks.len());
        for &b in ana.rpo() {
            live.insert(b.index());
        }
        f.layout.retain(|b| live.contains(b.index()));
        crate::util::pipe_fast_mark_cfg_dirty();
        ana = crate::util::analyses_rpo(f);
    }
    let removed = pruned || split;
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let entry = rpo.first().copied().unwrap_or(Block::INVALID);
    let mut kept_derived = DERIVED_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut an = analyze(f, rpo, kept_derived);
    // Local slots seen only through ordinary loads, stores and fixed-size
    // byte copies need at most the alignment of the widest native load.
    // Keep the declared alignment wherever the address itself is observable.
    let mut relaxed = false;
    for (slot, uses) in f.slots.iter_mut().zip(&an.slots) {
        let max_align = match uses.accesses.iter().map(|x| x.ty.bytes()).max() {
            Some(64) => 64,
            Some(32) => 32,
            _ => 16,
        };
        if slot.align > max_align && !uses.bad && uses.escapes.is_empty() {
            slot.align = max_align;
            relaxed = true;
        }
    }
    let mut reach: Option<Reach> = None;
    let mut regions = restrict(f, cfg, entry, &mut an, &mut reach);
    if an.slots.iter().all(|s| s.bad || (s.accesses.is_empty() && s.memops.is_empty())) {
        kept_derived = an.derived;
        if kept_derived.capacity() <= (1 << 16) {
            let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
        }
        return removed || relaxed;
    }
    let mut ir_changed = removed;
    if an.slots.iter().any(|s| !s.bad && !s.memops.is_empty()) && expand_memops(f, &an) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    for _ in 0..8 {
        let mut any = false;
        // The 64-byte rewrite first: a 256-bit half of a `V512` copy is not
        // a `V256` value of its own.
        for vt in [Type::V512, Type::V256] {
            if coalesce_wide_copies(f, &an, vt) {
                crate::dce::dce(f);
                any = true;
                an = analyze(f, rpo, an.derived);
                regions = restrict(f, cfg, entry, &mut an, &mut reach);
            }
        }
        if !any {
            break;
        }
        ir_changed = true;
    }
    if split_wide_copies(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_wide_const_stores(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_overlapping_words(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_i128_halves(f, &an) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    let dom_ana = crate::util::analyses_dom(f);
    ir_changed |= promote(f, &an, &dom_ana.cfg, dom_ana.dt(), &regions);
    kept_derived = an.derived;
    if kept_derived.capacity() <= (1 << 16) {
        let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
    }
    if ir_changed {
        crate::dce::dce(f);
    }
    ir_changed || relaxed
}

// ------------------------------------------------------------ memop expansion

/// Expands small constant-length memory operations touching promotable slots
/// into loads and stores.
///
/// On wasm32 (32-bit addresses) `memory.copy` and `memory.fill` are one
/// instruction each, where the expansion is a load and a store per word: a
/// copy longer than [`WASM_MEMOP_INLINE`] bytes is expanded only for a slot
/// whose fields are read or written one by one, which promotion then turns
/// into values. A slot only ever copied in and out keeps its bulk copies.
fn expand_memops(f: &mut Function, an: &Analysis) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for su in &an.slots {
        if !su.bad {
            for &(i, _) in &su.memops {
                todo.insert(i.index());
            }
        }
    }
    if f.ptr_32 {
        let fields = |i: Inst, v: Value| {
            an.derived(f, v).is_some_and(|(s, _)| {
                let su = &an.slots[s.index()];
                !su.bad && !su.accesses.is_empty() && su.memops.iter().any(|&(m, _)| m == i)
            })
        };
        for su in &an.slots {
            for &(i, _) in &su.memops {
                let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) else { continue };
                let long = iconst_of(f, len).is_none_or(|(_, k)| k > WASM_MEMOP_INLINE);
                if long && !fields(i, dst) && (kind == MemOpKind::Set || !fields(i, src)) {
                    todo.remove(i.index());
                }
            }
        }
    }
    if todo.is_empty() {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            if todo.contains(i.index())
                && let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) {
                    let len = iconst_of(f, len).unwrap().1 as u64;
                    let set_const = if kind == MemOpKind::Set {
                        iconst_of(f, f.resolve(src)).map(|(_, k)| k as u8)
                    } else {
                        None
                    };
                    // Breakpoints from the field layouts of the slots involved.
                    let mut cuts: Vec<i64> = vec![0, len as i64];
                    // Starts of the vector ranges a slot accesses as one vector.
                    let mut vecs: SmallVec<[(i64, Type); 2]> = SmallVec::new();
                    let mut allow_v256 = false;
                    let mut add_cuts = |v: Value| {
                        if let Some((s, o)) = an.derived(f, v) {
                            // A slot that stays in memory here (not
                            // promotable, or this copy is in its escaped
                            // region) has no fields to cut along: the copy
                            // of a buffer filled byte by byte would move
                            // as that many byte loads.
                            let su = &an.slots[s.index()];
                            if su.bad || !su.memops.iter().any(|&(m, _)| m == i) {
                                return;
                            }
                            if an.v256_slots.contains(s.index()) && (kind != MemOpKind::Set || set_const.is_some()) {
                                allow_v256 = true;
                            }
                            for acc in &su.accesses {
                                // Both offsets are exact modulo the address
                                // width (see `analyze`): their difference, the
                                // access's position in the copy, is too.
                                let rel = acc.off.wrapping_sub(o);
                                if acc.ty.is_vector() && (kind != MemOpKind::Set || set_const.is_some()) {
                                    vecs.push((rel, acc.ty));
                                }
                                for p in [rel, rel.wrapping_add(acc.ty.bytes() as i64)] {
                                    if p > 0 && p < len as i64 {
                                        cuts.push(p);
                                    }
                                }
                            }
                        }
                    };
                    add_cuts(dst);
                    if kind != MemOpKind::Set {
                        add_cuts(src);
                    }
                    cuts.sort_unstable();
                    cuts.dedup();
                    let mut chunks: Vec<(i64, Type)> = Vec::new();
                    for w in cuts.windows(2) {
                        let (mut p, end) = (w[0], w[1]);
                        // A vector moves as one value: the slot then has a
                        // single vector field, where narrower stores followed
                        // by a vector load would keep it in memory (and defeat
                        // store-to-load forwarding).
                        if let Some(&(_, vty)) = vecs.iter().find(|&&(off, ty)| off == p && end - p == i64::from(ty.bytes())) {
                            chunks.push((p, vty));
                            continue;
                        }
                        while p < end {
                            let rem = end - p;
                            if allow_v256 && rem >= 32 {
                                chunks.push((p, Type::V256));
                                p += 32;
                                continue;
                            }
                            let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= rem).unwrap();
                            chunks.push((p, Type::int(sz as u32 * 8).unwrap()));
                            p += sz;
                        }
                    }
                    let fl = MemFlags::trusted();
                    // A chunk starts at a cut, which follows a field
                    // boundary, and an operand's base is any pointer: it is
                    // `aligned` only where the base is a stack slot access
                    // that leaves the sum a multiple of the chunk's width.
                    let aligned = |der: Option<(StackSlot, i64)>, off: i64, ty: Type| {
                        der.is_some_and(|(s, o)| {
                            f.slots[s.index()].align >= ty.bytes()
                                && o.checked_add(off).is_some_and(|x| x % i64::from(ty.bytes()) == 0)
                        })
                    };
                    let dst_der = an.derived(f, dst);
                    let dst_aligned: Vec<bool> = chunks.iter().map(|&(off, ty)| aligned(dst_der, off, ty)).collect();
                    let src_aligned: Vec<bool> = if kind == MemOpKind::Set {
                        Vec::new()
                    } else {
                        let src_der = an.derived(f, src);
                        chunks.iter().map(|&(off, ty)| aligned(src_der, off, ty)).collect()
                    };
                    let flag = |aligned: bool| if aligned { fl } else { MemFlags::NOTRAP };
                    match kind {
                        MemOpKind::Set => {
                            let byte = f.resolve(src);
                            let cb = set_const;
                            for (k, &(off, ty)) in chunks.iter().enumerate() {
                                let splat = |n: u32| (0..n).fold(0u128, |acc, _| (acc << 8) | 1);
                                let v = match (ty, cb) {
                                    (Type::V128, Some(k)) => {
                                        let (ci, cv) = make_vconst(f, splat(16) * k as u128);
                                        out.push(ci);
                                        cv
                                    }
                                    (Type::V256, Some(k)) => {
                                        let (ci, cv) = make_vconst(f, splat(16) * k as u128);
                                        out.push(ci);
                                        let (vi, vv) = make1(f, InstData::VConcat { args: [cv, cv] }, Type::V256);
                                        out.push(vi);
                                        vv
                                    }
                                    (_, Some(k)) => {
                                        let (ci, cv) = make_const(f, ty, splat(ty.bytes()) * k as u128).unwrap();
                                        out.push(ci);
                                        cv
                                    }
                                    (_, None) => {
                                        if ty == Type::I8 {
                                            byte
                                        } else {
                                            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty, arg: byte }, ty);
                                            out.push(ei);
                                            let (ci, cv) = make_const(f, ty, splat(ty.bytes())).unwrap();
                                            out.push(ci);
                                            let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [ev, cv] }, ty);
                                            out.push(mi);
                                            mv
                                        }
                                    }
                                };
                                let si = f.make_inst(InstData::Store { flags: flag(dst_aligned[k]), value: v, addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                        MemOpKind::Copy | MemOpKind::Move => {
                            let mut vals = Vec::with_capacity(chunks.len());
                            for (k, &(off, ty)) in chunks.iter().enumerate() {
                                let (li, lv) = make1(f, InstData::Load { ty, flags: flag(src_aligned[k]), addr: src, offset: off as i32 }, ty);
                                out.push(li);
                                vals.push(lv);
                            }
                            for (k, &(off, _)) in chunks.iter().enumerate() {
                                let si = f.make_inst(InstData::Store { flags: flag(dst_aligned[k]), value: vals[k], addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                    }
                    changed = true;
                    continue;
                }
            out.push(i);
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// Coalesces contiguous copies of a whole `vt` vector (`V256`: 4x 64-bit,
/// 2x 128-bit, or 8x 32-bit load/store pairs; `V512`: the same chunks, twice
/// as many, or 2x 256-bit) where at least one side touches a stack slot range
/// that already has a `vt` access in this function.
///
/// Helpers without `#[target_feature(enable = "avx")]` (such as
/// `__m256i::as_i8x32`, `ptr::write_unaligned::<__m256d>`, or generic SIMD
/// wrappers) must lower 32-byte copies as scalar chunks when compiled on their
/// own. Once inlined into an AVX/AVX2/FMA caller, those scalar copies create
/// mixed `V256` + scalar accesses on the intermediate `sret`/`byref` slots and
/// block SROA. Re-widening them here only when a `V256` access already exists
/// in the function preserves soundness for non-AVX functions and lets SROA
/// promote every intermediate `__m256*` slot into SSA `ymm` registers.
///
/// `V512` is the same story one size up: `_mm512_loadu_si512` is
/// `ptr::read_unaligned::<__m512i>`, which, compiled without AVX512F, copies
/// its 64 bytes as 8x `i64`. A `V512` access exists only in a function that
/// may use `zmm` registers (an AVX512F body, or the `__m512` ABI of one), so
/// the rewrite never brings 512-bit operations into any other function.
fn coalesce_wide_copies(f: &mut Function, an: &Analysis, vt: Type) -> bool {
    debug_assert!(matches!(vt, Type::V256 | Type::V512));
    // The vector's width in bytes, and the mask of all its bytes.
    let w = i64::from(vt.bytes());
    let full: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    // A chunk is a scalar or narrower vector part of one copy.
    let narrow = |bytes: u32| matches!(bytes, 4 | 8 | 16) || (w == 64 && bytes == 32);
    let mut v256_ranges: SmallVec<[(StackSlot, i64); 8]> = SmallVec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad {
            continue;
        }
        let slot = StackSlot::new(si);
        for acc in &su.accesses {
            if acc.ty == vt && !v256_ranges.contains(&(slot, acc.off)) {
                v256_ranges.push((slot, acc.off));
            }
        }
    }
    if v256_ranges.is_empty() {
        return false;
    }

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum AddrBase {
        Slot(StackSlot),
        Val(Value),
    }

    let norm_addr = |f: &Function, addr: Value, offset: i32| -> (AddrBase, i64) {
        if let Some((slot, off)) = an.derived(f, addr) {
            return (AddrBase::Slot(slot), off.wrapping_add(i64::from(offset)));
        }
        let mut cur = f.resolve(addr);
        let mut off = i64::from(offset);
        for _ in 0..8 {
            match f.value_inst_data(cur) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => cur = f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_add(k as u64 as i64);
                        cur = f.resolve(x);
                    } else if let Some((_, k)) = iconst_of(f, x) {
                        off = off.wrapping_add(k as u64 as i64);
                        cur = f.resolve(y);
                    } else {
                        break;
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_sub(k as u64 as i64);
                        cur = f.resolve(x);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        (AddrBase::Val(cur), off)
    };

    let disjoint_ranges = |a_base: AddrBase, a_off: i64, a_len: i64, b_base: AddrBase, b_off: i64, b_len: i64| -> bool {
        match (a_base, b_base) {
            (AddrBase::Slot(s1), AddrBase::Slot(s2)) => {
                if s1 != s2 {
                    true
                } else {
                    match (a_off.checked_add(a_len), b_off.checked_add(b_len)) {
                        (Some(a_end), Some(b_end)) => a_end <= b_off || b_end <= a_off,
                        _ => false,
                    }
                }
            }
            (AddrBase::Slot(s), AddrBase::Val(_)) | (AddrBase::Val(_), AddrBase::Slot(s)) => {
                an.slots[s.index()].escapes.is_empty()
            }
            (AddrBase::Val(v1), AddrBase::Val(v2)) => {
                v1 == v2
                    && match (a_off.checked_add(a_len), b_off.checked_add(b_len)) {
                        (Some(a_end), Some(b_end)) => a_end <= b_off || b_end <= a_off,
                        _ => false,
                    }
            }
        }
    };

    let find_v256_base = |base: AddrBase, off: i64, stride: i64| -> Option<i64> {
        let AddrBase::Slot(s) = base else { return None };
        v256_ranges
            .iter()
            .find(|&&(vs, voff)| vs == s && off >= voff && off + stride <= voff + w)
            .map(|&(_, voff)| voff)
    };

    struct Chunk {
        load_pos: usize,
        store_pos: usize,
        ty: Type,
        src_base: AddrBase,
        src_off: i64,
        dst_base: AddrBase,
        dst_off: i64,
        load_flags: MemFlags,
        store_flags: MemFlags,
        src_addr: Value,
        src_inst_off: i32,
        dst_addr: Value,
        dst_inst_off: i32,
        can_copy_src: bool,
        v256_origin: Option<(Value, i64)>,
    }

    enum PlanSrc {
        Direct(Value),
        Copy { src_addr: Value, src_off: i32, load_flags: MemFlags },
    }

    struct Plan {
        store_first: usize,
        store_last: usize,
        store_positions: SmallVec<[usize; 8]>,
        src: PlanSrc,
        dst_addr: Value,
        dst_off: i32,
        store_flags: MemFlags,
    }

    const MAX_WINDOW: usize = 64;
    let entry = f.entry_block().unwrap_or(Block::INVALID);
    // Track whether a non-escaping stack slot is written only in `entry`
    // (immutable everywhere else in `f`), for O(1) freshness checks on
    // CSE-deduplicated / hoisted copies from a loop-invariant vector slot.
    let slot_only_written_in_entry = |s: StackSlot| -> bool {
        let su = &an.slots[s.index()];
        !su.bad
            && su.escapes.is_empty()
            && su.memops.is_empty()
            && su.accesses.iter().all(|a| !a.store || a.block == entry)
    };
    let mut load_pos_of: Vec<(Block, usize)> = vec![(Block::INVALID, 0); f.insts.len()];
    // For each narrow load (`4`/`8`/`16` bytes), if its address lies inside a
    // live non-volatile `store.v256` / `load.v256` at the load's position in
    // its block, record `(v256_value, byte_offset_within_v256)`. Because the
    // `V256` value dominates the load which dominates any store consuming the
    // loaded value, lanes split across different slots holding the same `V256`
    // (e.g. after CSE/slotfwd in `blake3::avx2::hash8`) still coalesce directly
    // into `store.v256 v256_value, dst`.
    let mut load_v256_origin: Vec<Option<(Value, i64)>> = vec![None; f.insts.len()];
    let mut live_v256: SmallVec<[(AddrBase, i64, Value); 16]> = SmallVec::new();
    for &b in &f.layout {
        live_v256.clear();
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match *d {
                InstData::Load { ty, flags, addr, offset } => {
                    if !flags.contains(MemFlags::VOLATILE) {
                        if narrow(ty.bytes()) {
                            load_pos_of[i.index()] = (b, pos);
                            let (lb, lo) = norm_addr(f, addr, offset);
                            let len = i64::from(ty.bytes());
                            if let Some(&(_, v_off, v_val)) = live_v256
                                .iter()
                                .rev()
                                .find(|&&(eb, eo, _)| eb == lb && lo >= eo && lo.checked_add(len).is_some_and(|end| end <= eo + w))
                            {
                                load_v256_origin[i.index()] = Some((v_val, lo - v_off));
                            }
                        } else if ty == vt {
                            let (lb, lo) = norm_addr(f, addr, offset);
                            let v_val = f.resolve(f.first_result(i));
                            if f.value_type(v_val) == vt && lo.checked_add(w).is_some() {
                                live_v256.retain(|&mut (eb, eo, _)| !(eb == lb && eo == lo));
                                if live_v256.len() >= 64 {
                                    live_v256.remove(0);
                                }
                                live_v256.push((lb, lo, v_val));
                            }
                        }
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let (sb, so) = norm_addr(f, addr, offset);
                    let slen = i64::from(f.value_type(value).bytes());
                    live_v256.retain(|&mut (eb, eo, _)| disjoint_ranges(sb, so, slen, eb, eo, w));
                    let v_val = f.resolve(value);
                    if !flags.contains(MemFlags::VOLATILE) && f.value_type(v_val) == vt && so.checked_add(w).is_some() {
                        if live_v256.len() >= 64 {
                            live_v256.remove(0);
                        }
                        live_v256.push((sb, so, v_val));
                    }
                }
                InstData::MemOp { args: [mdst, _, mlen], .. } => {
                    let (mb, mo) = norm_addr(f, mdst, 0);
                    if let Some((_, k)) = iconst_of(f, mlen)
                        && let Ok(mlen_i64) = i64::try_from(k)
                    {
                        live_v256.retain(|&mut (eb, eo, _)| disjoint_ranges(mb, mo, mlen_i64, eb, eo, w));
                    } else {
                        live_v256.retain(|&mut (eb, _, _)| match (mb, eb) {
                            (AddrBase::Slot(s1), AddrBase::Slot(s2)) => s1 != s2,
                            (AddrBase::Slot(s), AddrBase::Val(_)) | (AddrBase::Val(_), AddrBase::Slot(s)) => {
                                an.slots[s.index()].escapes.is_empty()
                            }
                            _ => false,
                        });
                    }
                }
                _ if d.writes_memory() || d.is_sync_barrier() => {
                    live_v256.retain(|&mut (eb, _, _)| matches!(eb, AddrBase::Slot(s) if an.slots[s.index()].escapes.is_empty()));
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    let mut chunks: Vec<Chunk> = Vec::new();

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() < 2 {
            continue;
        }
        chunks.clear();
        for (pos, &i) in insts.iter().enumerate() {
            let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(i) else {
                continue;
            };
            if sf.contains(MemFlags::VOLATILE) {
                continue;
            }
            let val = f.resolve(value);
            let Some(li) = f.value_inst(val) else { continue };
            let (lb, lp) = load_pos_of[li.index()];
            if !lb.is_valid() {
                continue;
            }
            let InstData::Load { ty, flags: lf, addr: la, offset: lo } = *f.inst(li) else {
                continue;
            };
            if f.value_type(val) != ty || !narrow(ty.bytes()) {
                continue;
            }
            let (src_base, src_off) = norm_addr(f, la, lo);
            // Allow source loads either earlier in `b`, from a non-escaping
            // slot written only in `entry` (immutable everywhere else, and not
            // overwritten after `li`'s live index in `entry`), or from any
            // dominating `readonly` load (e.g. `&self.v1` in `memchr`).
            let same_block = lb == b && lp < pos;
            let entry_immutable = lb != b
                && matches!(src_base, AddrBase::Slot(s) if slot_only_written_in_entry(s))
                && (lb != entry
                    || f.block_insts(entry).iter().position(|&x| x == li).is_some_and(|cur_lp| {
                        // `entry` may already have been rewritten above, so look up `li`'s live index.
                        !f.block_insts(entry)[cur_lp + 1..].iter().any(|&ei| match *f.inst(ei) {
                            InstData::Store { addr, offset, value, .. } => {
                                let (eb, eo) = norm_addr(f, addr, offset);
                                !disjoint_ranges(eb, eo, i64::from(f.value_type(value).bytes()), src_base, src_off, i64::from(ty.bytes()))
                            }
                            InstData::Call { .. } | InstData::CallIndirect { .. } => false,
                            _ => f.inst(ei).writes_memory(),
                        })
                    }));
            let readonly_dom = lb != b && lf.contains(MemFlags::READONLY);
            let can_copy_src = same_block || entry_immutable || readonly_dom;
            let v256_origin = load_v256_origin[li.index()];
            if !can_copy_src && v256_origin.is_none() {
                continue;
            }
            let (dst_base, dst_off) = norm_addr(f, sa, so);
            chunks.push(Chunk {
                load_pos: if same_block { lp } else { usize::MAX },
                store_pos: pos,
                ty,
                src_base,
                src_off,
                dst_base,
                dst_off,
                load_flags: lf,
                store_flags: sf,
                src_addr: la,
                src_inst_off: lo,
                dst_addr: sa,
                dst_inst_off: so,
                can_copy_src,
                v256_origin,
            });
        }
        if chunks.len() < 2 {
            continue;
        }
        let mut used_chunk = vec![false; chunks.len()];
        let mut plans: Vec<Plan> = Vec::new();
        for ci in 0..chunks.len() {
            if used_chunk[ci] {
                continue;
            }
            let c0 = &chunks[ci];
            // Direct `V256` provenance path: if contiguous chunks covering all
            // 32 bytes of `dst` all come from matching byte offsets of the same
            // SSA `V256` value (even across different source slots), emit a
            // single `store.v256 v_val, dst` directly.
            if let Some((v_val, lane_off0)) = c0.v256_origin
                && let Some(min_dst) = Some(c0.dst_off.wrapping_sub(lane_off0)).filter(|d| d.checked_add(w).is_some())
            {
                let byte_mask = |off: i64, len: u32| -> u64 { ((1u64 << len) - 1) << (off as u32) };
                let mut covered = byte_mask(lane_off0, c0.ty.bytes());
                let mut selected: SmallVec<[usize; 8]> = SmallVec::from_slice(&[ci]);
                let mut lane0_chunk = (lane_off0 == 0).then_some(ci);
                for cj in (ci + 1)..chunks.len() {
                    if covered == full {
                        break;
                    }
                    if used_chunk[cj] {
                        continue;
                    }
                    let c = &chunks[cj];
                    if c.store_pos.saturating_sub(c0.store_pos) > MAX_WINDOW {
                        break;
                    }
                    let Some((cv, clane)) = c.v256_origin else { continue };
                    if cv != v_val || c.dst_base != c0.dst_base || c.dst_off != min_dst.wrapping_add(clane) {
                        continue;
                    }
                    let m = byte_mask(clane, c.ty.bytes());
                    if covered & m != 0 {
                        continue;
                    }
                    covered |= m;
                    selected.push(cj);
                    if clane == 0 {
                        lane0_chunk = Some(cj);
                    }
                }
                if covered == full
                    && let Some(l0_idx) = lane0_chunk
                {
                    let mut store_first = usize::MAX;
                    let mut store_last = 0usize;
                    let mut store_positions: SmallVec<[usize; 8]> = SmallVec::new();
                    let mut store_flags = MemFlags::default();
                    for (k, &idx) in selected.iter().enumerate() {
                        let c = &chunks[idx];
                        store_first = store_first.min(c.store_pos);
                        store_last = store_last.max(c.store_pos);
                        store_positions.push(c.store_pos);
                        store_flags = if k == 0 { c.store_flags } else { store_flags.common(c.store_flags) };
                    }
                    if store_last - store_first <= MAX_WINDOW
                        && !plans.iter().any(|p| !(store_last < p.store_first || store_first > p.store_last))
                    {
                        let mut safe = true;
                        for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(store_first) {
                            if store_positions.contains(&pos) {
                                continue;
                            }
                            let d = f.inst(inst);
                            if d.is_pure() {
                                continue;
                            }
                            match *d {
                                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                                    let (lb, lo) = norm_addr(f, addr, offset);
                                    if disjoint_ranges(lb, lo, i64::from(ty.bytes()), c0.dst_base, min_dst, w) {
                                        continue;
                                    }
                                }
                                InstData::Store { flags, value, addr, offset }
                                    if !flags.contains(MemFlags::VOLATILE)
                                        && store_flags.contains(MemFlags::NOTRAP)
                                        && flags.contains(MemFlags::NOTRAP) =>
                                {
                                    let (sb, so) = norm_addr(f, addr, offset);
                                    if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), c0.dst_base, min_dst, w) {
                                        continue;
                                    }
                                }
                                _ => {}
                            }
                            safe = false;
                            break;
                        }
                        if safe {
                            for &idx in &selected {
                                used_chunk[idx] = true;
                            }
                            let base_chunk = &chunks[l0_idx];
                            plans.push(Plan {
                                store_first,
                                store_last,
                                store_positions,
                                src: PlanSrc::Direct(v_val),
                                dst_addr: base_chunk.dst_addr,
                                dst_off: base_chunk.dst_inst_off,
                                store_flags: store_flags.widened(),
                            });
                            continue;
                        }
                    }
                }
            }
            if !c0.can_copy_src {
                continue;
            }
            let stride = i64::from(c0.ty.bytes());
            let count = (w / stride) as usize;
            let delta = c0.dst_off.wrapping_sub(c0.src_off);
            let min_src = if let Some(s_base) = find_v256_base(c0.src_base, c0.src_off, stride) {
                s_base
            } else if let Some(d_base) = find_v256_base(c0.dst_base, c0.dst_off, stride) {
                d_base.wrapping_sub(delta)
            } else {
                continue;
            };
            let min_dst = min_src.wrapping_add(delta);
            if min_src.checked_add(w).is_none() || min_dst.checked_add(w).is_none() {
                continue;
            }
            if (c0.src_off - min_src) % stride != 0 {
                continue;
            }
            let mut lanes: [Option<usize>; 16] = [None; 16];
            let l0 = ((c0.src_off - min_src) / stride) as usize;
            if l0 >= count {
                continue;
            }
            lanes[l0] = Some(ci);
            let mut found = 1usize;
            for cj in (ci + 1)..chunks.len() {
                if found == count {
                    break;
                }
                if used_chunk[cj] {
                    continue;
                }
                let c = &chunks[cj];
                if !c.can_copy_src {
                    continue;
                }
                if c.store_pos.saturating_sub(c0.store_pos) > MAX_WINDOW {
                    break;
                }
                if c.ty != c0.ty
                    || c.src_base != c0.src_base
                    || c.dst_base != c0.dst_base
                    || c.dst_off.wrapping_sub(c.src_off) != delta
                    || c.src_off < min_src
                    || c.src_off >= min_src + w
                    || (c.src_off - min_src) % stride != 0
                {
                    continue;
                }
                let lane = ((c.src_off - min_src) / stride) as usize;
                if lanes[lane].is_none() {
                    lanes[lane] = Some(cj);
                    found += 1;
                }
            }
            if found != count {
                continue;
            }
            let mut store_first = usize::MAX;
            let mut store_last = 0usize;
            let mut min_load = usize::MAX;
            let mut max_load = 0usize;
            let mut any_same_block_load = false;
            let mut store_positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut load_positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut load_flags = MemFlags::default();
            let mut store_flags = MemFlags::default();
            for (k, slot) in lanes[..count].iter().enumerate() {
                let c = &chunks[slot.unwrap()];
                store_first = store_first.min(c.store_pos);
                store_last = store_last.max(c.store_pos);
                store_positions.push(c.store_pos);
                if c.load_pos != usize::MAX {
                    any_same_block_load = true;
                    min_load = min_load.min(c.load_pos);
                    max_load = max_load.max(c.load_pos);
                    load_positions.push(c.load_pos);
                }
                if k == 0 {
                    load_flags = c.load_flags;
                    store_flags = c.store_flags;
                } else {
                    load_flags = load_flags.common(c.load_flags);
                    store_flags = store_flags.common(c.store_flags);
                }
            }
            if store_last - store_first > MAX_WINDOW {
                continue;
            }
            if any_same_block_load
                && max_load > store_first
                && !disjoint_ranges(c0.src_base, min_src, w, c0.dst_base, min_dst, w)
            {
                continue;
            }
            // 1. Verify no intervening instruction between `store_first` and
            // `store_last` can observe or modify `dst`.
            let mut safe = true;
            for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(store_first) {
                if store_positions.contains(&pos) || load_positions.contains(&pos) {
                    continue;
                }
                let d = f.inst(inst);
                if d.is_pure() {
                    continue;
                }
                if let InstData::Load { ty, flags, addr, offset } = *d
                    && !flags.contains(MemFlags::VOLATILE)
                {
                    let (lb, lo) = norm_addr(f, addr, offset);
                    if disjoint_ranges(lb, lo, i64::from(ty.bytes()), c0.dst_base, min_dst, w) {
                        continue;
                    }
                }
                safe = false;
                break;
            }
            if !safe {
                continue;
            }
            // 2. Verify nothing between `min_load` and `store_last` writes to
            // `src` so loading `src` at `store_last` reads the exact same bytes.
            if any_same_block_load {
                let src_private = matches!(c0.src_base, AddrBase::Slot(s) if an.slots[s.index()].escapes.is_empty());
                let src_immutable_in_b = load_flags.contains(MemFlags::READONLY)
                    || matches!(c0.src_base, AddrBase::Slot(s) if b != entry && slot_only_written_in_entry(s));
                if !src_immutable_in_b {
                    for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(min_load + 1) {
                        if store_positions.contains(&pos) {
                            continue;
                        }
                        let d = f.inst(inst);
                        if !d.writes_memory() {
                            continue;
                        }
                        match *d {
                            InstData::Store { value, addr, offset, .. } => {
                                let (sb, so) = norm_addr(f, addr, offset);
                                if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), c0.src_base, min_src, w) {
                                    continue;
                                }
                            }
                            InstData::Call { .. } | InstData::CallIndirect { .. } if src_private => {
                                // A non-escaping stack slot cannot be written by any call.
                                continue;
                            }
                            InstData::MemOp { args: [mdst, _, _], .. } if src_private => {
                                let (mb, _) = norm_addr(f, mdst, 0);
                                if mb != c0.src_base {
                                    continue;
                                }
                            }
                            _ => {}
                        }
                        safe = false;
                        break;
                    }
                }
            }
            if !safe {
                continue;
            }
            // Reject overlapping store windows in the same block.
            if plans.iter().any(|p| !(store_last < p.store_first || store_first > p.store_last)) {
                continue;
            }
            for slot in &lanes[..count] {
                used_chunk[slot.unwrap()] = true;
            }
            let base_chunk = &chunks[lanes[0].unwrap()];
            plans.push(Plan {
                store_first,
                store_last,
                store_positions,
                src: PlanSrc::Copy {
                    src_addr: base_chunk.src_addr,
                    src_off: base_chunk.src_inst_off,
                    load_flags: load_flags.widened(),
                },
                dst_addr: base_chunk.dst_addr,
                dst_off: base_chunk.dst_inst_off,
                store_flags: store_flags.widened(),
            });
        }
        if plans.is_empty() {
            continue;
        }
        let mut remove = vec![false; insts.len()];
        let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
        for (pi, p) in plans.iter().enumerate() {
            for &pos in &p.store_positions {
                remove[pos] = true;
            }
            emit_at[p.store_last] = Some(pi);
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for (pos, i) in old.into_iter().enumerate() {
            if let Some(pi) = emit_at[pos] {
                let p = &plans[pi];
                let lv = match p.src {
                    PlanSrc::Direct(v) => v,
                    PlanSrc::Copy { src_addr, src_off, load_flags } => {
                        let (li, lv) = make1(
                            f,
                            InstData::Load { ty: vt, flags: load_flags, addr: src_addr, offset: src_off },
                            vt,
                        );
                        out.push(li);
                        lv
                    }
                };
                let si = f.make_inst(
                    InstData::Store { flags: p.store_flags, value: lv, addr: p.dst_addr, offset: p.dst_off },
                    &[],
                );
                out.push(si);
            } else if !remove[pos] {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
        changed = true;
    }

    // Also coalesce constant initializations of the whole vector (4x i64 or
    // 8x i32 constant stores for 32 bytes, e.g. from `_mm256_setr_epi8` /
    // constant shuffle masks; twice that for 64 bytes, e.g. `_mm512_set_epi64`)
    // into a `vt`-accessed stack slot so SROA promotes the constant to an SSA
    // vector and LICM can hoist it out of loops.
    struct ConstStore {
        pos: usize,
        ty: Type,
        slot: StackSlot,
        off: i64,
        bits: u64,
        flags: MemFlags,
        addr: Value,
        inst_off: i32,
    }
    struct ConstPlan {
        first: usize,
        last: usize,
        positions: SmallVec<[usize; 8]>,
        /// The constant's 16-byte parts, low first (`w / 16` of them).
        parts: [u128; 4],
        addr: Value,
        off: i32,
        flags: MemFlags,
    }
    let mut cstores: Vec<ConstStore> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() < 4 {
            continue;
        }
        cstores.clear();
        for (pos, &i) in insts.iter().enumerate() {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else {
                continue;
            };
            if flags.contains(MemFlags::VOLATILE) {
                continue;
            }
            let ty = f.value_type(value);
            if !matches!(ty, Type::I64 | Type::I32) {
                continue;
            }
            let Some((_, bits)) = iconst_of(f, value) else { continue };
            let (AddrBase::Slot(slot), off) = norm_addr(f, addr, offset) else {
                continue;
            };
            if find_v256_base(AddrBase::Slot(slot), off, i64::from(ty.bytes())).is_none() {
                continue;
            }
            cstores.push(ConstStore {
                pos,
                ty,
                slot,
                off,
                bits: bits as u64,
                flags,
                addr,
                inst_off: offset,
            });
        }
        if cstores.len() < 4 {
            continue;
        }
        let mut used_cs = vec![false; cstores.len()];
        let mut cplans: Vec<ConstPlan> = Vec::new();
        for ci in 0..cstores.len() {
            if used_cs[ci] {
                continue;
            }
            let c0 = &cstores[ci];
            let stride = i64::from(c0.ty.bytes());
            let count = (w / stride) as usize;
            let Some(voff) = find_v256_base(AddrBase::Slot(c0.slot), c0.off, stride) else {
                continue;
            };
            if (c0.off - voff) % stride != 0 {
                continue;
            }
            let mut lanes: [Option<usize>; 16] = [None; 16];
            let l0 = ((c0.off - voff) / stride) as usize;
            lanes[l0] = Some(ci);
            let mut found = 1usize;
            for cj in (ci + 1)..cstores.len() {
                if found == count {
                    break;
                }
                if used_cs[cj] {
                    continue;
                }
                let c = &cstores[cj];
                if c.pos.saturating_sub(c0.pos) > MAX_WINDOW {
                    break;
                }
                if c.ty != c0.ty
                    || c.slot != c0.slot
                    || c.off < voff
                    || c.off >= voff + w
                    || (c.off - voff) % stride != 0
                {
                    continue;
                }
                let lane = ((c.off - voff) / stride) as usize;
                if lanes[lane].is_none() {
                    lanes[lane] = Some(cj);
                    found += 1;
                }
            }
            if found != count {
                continue;
            }
            let mut first = usize::MAX;
            let mut last = 0usize;
            let mut positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut flags = MemFlags::default();
            let mut bytes = [0u8; 64];
            for (k, slot_idx) in lanes[..count].iter().enumerate() {
                let c = &cstores[slot_idx.unwrap()];
                first = first.min(c.pos);
                last = last.max(c.pos);
                positions.push(c.pos);
                flags = if k == 0 { c.flags } else { flags.common(c.flags) };
                let start = k * (stride as usize);
                let raw = c.bits.to_le_bytes();
                bytes[start..start + (stride as usize)].copy_from_slice(&raw[..stride as usize]);
            }
            if last - first > MAX_WINDOW {
                continue;
            }
            let mut safe = true;
            for (pos, &inst) in insts.iter().enumerate().take(last + 1).skip(first) {
                if positions.contains(&pos) {
                    continue;
                }
                let d = f.inst(inst);
                if d.is_pure() {
                    continue;
                }
                if let InstData::Load { ty, flags: lf, addr, offset } = *d
                    && !lf.contains(MemFlags::VOLATILE)
                {
                    let (lb, lo) = norm_addr(f, addr, offset);
                    if disjoint_ranges(lb, lo, i64::from(ty.bytes()), AddrBase::Slot(c0.slot), voff, w) {
                        continue;
                    }
                }
                safe = false;
                break;
            }
            if !safe || cplans.iter().any(|p| !(last < p.first || first > p.last)) {
                continue;
            }
            for slot_idx in &lanes[..count] {
                used_cs[slot_idx.unwrap()] = true;
            }
            let base = &cstores[lanes[0].unwrap()];
            let parts: [u128; 4] = std::array::from_fn(|k| u128::from_le_bytes(bytes[16 * k..16 * (k + 1)].try_into().unwrap()));
            cplans.push(ConstPlan {
                first,
                last,
                positions,
                parts,
                addr: base.addr,
                off: base.inst_off,
                flags: flags.widened(),
            });
        }
        if cplans.is_empty() {
            continue;
        }
        let mut remove = vec![false; insts.len()];
        let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
        for (pi, p) in cplans.iter().enumerate() {
            for &pos in &p.positions {
                remove[pos] = true;
            }
            emit_at[p.last] = Some(pi);
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for (pos, i) in old.into_iter().enumerate() {
            if let Some(pi) = emit_at[pos] {
                let p = &cplans[pi];
                // One `vconst` per distinct 16-byte part, then `vconcat`s up
                // to the whole width (equal halves share one value).
                let mut made: SmallVec<[(u128, Value); 4]> = SmallVec::new();
                let mut level: SmallVec<[Value; 4]> = SmallVec::new();
                for &bits in &p.parts[..(w / 16) as usize] {
                    let v = if let Some(&(_, v)) = made.iter().find(|&&(b, _)| b == bits) {
                        v
                    } else {
                        let (ci, cv) = make_vconst(f, bits);
                        out.push(ci);
                        made.push((bits, cv));
                        cv
                    };
                    level.push(v);
                }
                let mut ty = Type::V256;
                while level.len() > 1 {
                    let mut next: SmallVec<[Value; 4]> = SmallVec::new();
                    let mut pairs: SmallVec<[([Value; 2], Value); 2]> = SmallVec::new();
                    for pair in level.chunks(2) {
                        let args = [pair[0], pair[1]];
                        let v = if let Some(&(_, v)) = pairs.iter().find(|(a, _)| *a == args) {
                            v
                        } else {
                            let (ci, cv) = make1(f, InstData::VConcat { args }, ty);
                            out.push(ci);
                            pairs.push((args, cv));
                            cv
                        };
                        next.push(v);
                    }
                    level = next;
                    ty = Type::V512;
                }
                debug_assert_eq!(f.value_type(level[0]), vt);
                let si = f.make_inst(
                    InstData::Store { flags: p.flags, value: level[0], addr: p.addr, offset: p.off },
                    &[],
                );
                out.push(si);
            } else if !remove[pos] {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
        changed = true;
    }

    // A whole vector written in parts: one store of the parts joined. SROA
    // promotes a slot only where every access is the whole vector.
    // - `V512` in 16- or 32-byte vector parts (`_mm512_castsi128_si512`
    //   stores its `__m128i` and three zero quarters): `vconcat`s. (SROA
    //   promotes the 16-byte halves of a `V256` itself.)
    // - Every lane the same 4- or 8-byte scalar (`u64x4::splat(x)` built
    //   as `[x; 4]` in memory): a `splat`. Left as it was, the vector load
    //   waits for the scalar stores to reach the cache: a store-forwarding
    //   stall at each use.
    {
        struct Part {
            pos: usize,
            slot: StackSlot,
            off: i64,
            bytes: i64,
            value: Value,
            ty: Type,
            flags: MemFlags,
            addr: Value,
            inst_off: i32,
        }
        enum Join {
            /// Part indices by quarter of the vector (a 32-byte part fills two).
            Quarters([usize; 4]),
            Splat(Value, VecShape),
        }
        struct Joined {
            first: usize,
            last: usize,
            /// The part that starts the vector: its address is the store's.
            base: usize,
            parts: SmallVec<[usize; 16]>,
            join: Join,
            flags: MemFlags,
        }
        let lane_shape = |ty: Type| -> Option<VecShape> {
            Some(match (ty, w) {
                (Type::I32, 32) => VecShape::I32x8,
                (Type::I64, 32) => VecShape::I64x4,
                (Type::F32, 32) => VecShape::F32x8,
                (Type::F64, 32) => VecShape::F64x4,
                (Type::I32, 64) => VecShape::I32x16,
                (Type::I64, 64) => VecShape::I64x8,
                (Type::F32, 64) => VecShape::F32x16,
                (Type::F64, 64) => VecShape::F64x8,
                _ => return None,
            })
        };
        let mut parts: Vec<Part> = Vec::new();
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let insts = f.block_insts(b);
            parts.clear();
            for (pos, &i) in insts.iter().enumerate() {
                let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { continue };
                let ty = f.value_type(value);
                let vector = vt == Type::V512 && matches!(ty, Type::V128 | Type::V256);
                if flags.contains(MemFlags::VOLATILE) || !(vector || lane_shape(ty).is_some()) {
                    continue;
                }
                let (AddrBase::Slot(slot), off) = norm_addr(f, addr, offset) else { continue };
                let bytes = i64::from(ty.bytes());
                if find_v256_base(AddrBase::Slot(slot), off, bytes).is_none() {
                    continue;
                }
                parts.push(Part { pos, slot, off, bytes, value, ty, flags, addr, inst_off: offset });
            }
            if parts.len() < 2 {
                continue;
            }
            let mut used = vec![false; parts.len()];
            let mut plans: Vec<Joined> = Vec::new();
            for pi in 0..parts.len() {
                if used[pi] {
                    continue;
                }
                let p0 = &parts[pi];
                let Some(voff) = find_v256_base(AddrBase::Slot(p0.slot), p0.off, p0.bytes) else { continue };
                let mut covered = 0u64;
                let mut selected: SmallVec<[usize; 16]> = SmallVec::new();
                let mut ok = true;
                for (pj, p) in parts.iter().enumerate().skip(pi) {
                    if used[pj] || p.slot != p0.slot || p.off < voff || p.off >= voff + w {
                        continue;
                    }
                    if p.pos.saturating_sub(p0.pos) > MAX_WINDOW {
                        break;
                    }
                    let rel = p.off - voff;
                    // A part straddling a lane of its own size, or a byte
                    // written twice: not a plain tiling.
                    let mask = (u64::MAX >> (64 - p.bytes)) << rel;
                    if rel % p.bytes != 0 || rel + p.bytes > w || covered & mask != 0 {
                        ok = false;
                        break;
                    }
                    covered |= mask;
                    selected.push(pj);
                    if covered == full {
                        break;
                    }
                }
                if !ok || covered != full {
                    continue;
                }
                let first_part = &parts[selected[0]];
                let join = if selected.iter().all(|&k| parts[k].ty.is_vector()) {
                    let mut quarters = [usize::MAX; 4];
                    for &k in &selected {
                        let rel = parts[k].off - voff;
                        quarters[(rel / 16) as usize..((rel + parts[k].bytes) / 16) as usize].fill(k);
                    }
                    Join::Quarters(quarters)
                } else if let Some(shape) = lane_shape(first_part.ty)
                    && selected.iter().all(|&k| parts[k].ty == first_part.ty && f.resolve(parts[k].value) == f.resolve(first_part.value))
                {
                    Join::Splat(first_part.value, shape)
                } else {
                    continue;
                };
                let base = *selected.iter().find(|&&k| parts[k].off == voff).unwrap();
                let first = first_part.pos;
                let last = parts[*selected.last().unwrap()].pos;
                let positions: SmallVec<[usize; 16]> = selected.iter().map(|&k| parts[k].pos).collect();
                let mut flags = first_part.flags;
                for &k in &selected[1..] {
                    flags = flags.common(parts[k].flags);
                }
                // Nothing in between may see the range half-written, nor
                // write it: pure instructions, and loads and stores of other
                // bytes, can be passed (stores only when neither can trap).
                let mut safe = true;
                for (pos, &inst) in insts.iter().enumerate().take(last + 1).skip(first) {
                    if positions.contains(&pos) {
                        continue;
                    }
                    let d = f.inst(inst);
                    if d.is_pure() {
                        continue;
                    }
                    match *d {
                        InstData::Load { ty, flags: lf, addr, offset } if !lf.contains(MemFlags::VOLATILE) => {
                            let (lb, lo) = norm_addr(f, addr, offset);
                            if disjoint_ranges(lb, lo, i64::from(ty.bytes()), AddrBase::Slot(p0.slot), voff, w) {
                                continue;
                            }
                        }
                        InstData::Store { flags: sf, value, addr, offset }
                            if !sf.contains(MemFlags::VOLATILE) && sf.contains(MemFlags::NOTRAP) && flags.contains(MemFlags::NOTRAP) =>
                        {
                            let (sb, so) = norm_addr(f, addr, offset);
                            if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), AddrBase::Slot(p0.slot), voff, w) {
                                continue;
                            }
                        }
                        _ => {}
                    }
                    safe = false;
                    break;
                }
                if !safe || plans.iter().any(|p| !(last < p.first || first > p.last)) {
                    continue;
                }
                for &k in &selected {
                    used[k] = true;
                }
                plans.push(Joined { first, last, base, parts: selected, join, flags: flags.widened() });
            }
            if plans.is_empty() {
                continue;
            }
            let mut remove = vec![false; insts.len()];
            let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
            for (pi, p) in plans.iter().enumerate() {
                for &k in &p.parts {
                    remove[parts[k].pos] = true;
                }
                emit_at[p.last] = Some(pi);
            }
            let old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut out = Vec::with_capacity(old.len());
            for (pos, i) in old.into_iter().enumerate() {
                if let Some(pi) = emit_at[pos] {
                    let value = match plans[pi].join {
                        Join::Quarters(q) => {
                            let mut half = |out: &mut Vec<Inst>, lo: usize| -> Value {
                                let (a, b) = (&parts[q[lo]], &parts[q[lo + 1]]);
                                if a.bytes == 32 {
                                    return a.value;
                                }
                                let (ci, cv) = make1(f, InstData::VConcat { args: [a.value, b.value] }, Type::V256);
                                out.push(ci);
                                cv
                            };
                            let lo = half(&mut out, 0);
                            let hi = half(&mut out, 2);
                            let (ci, cv) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V512);
                            out.push(ci);
                            cv
                        }
                        Join::Splat(arg, shape) => {
                            let (ci, cv) = make1(f, InstData::Splat { shape, arg }, vt);
                            out.push(ci);
                            cv
                        }
                    };
                    let base = &parts[plans[pi].base];
                    let si = f.make_inst(InstData::Store { flags: plans[pi].flags, value, addr: base.addr, offset: base.inst_off }, &[]);
                    out.push(si);
                } else if !remove[pos] {
                    out.push(i);
                }
            }
            f.blocks[b.index()].insts = out;
            changed = true;
        }
    }
    changed
}

/// Splits wide constant stores (such as `store.v128 0` or `store.i64 0`
/// initializing a local array like `[0u16; 8]`) along the narrower field
/// boundaries of a private, non-escaped stack slot so `partition` promotes each
/// element to an independent SSA variable without shift/mask merging or
/// exceeding the 8-byte overlap limit.
fn split_wide_const_stores(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let const_bits_of = |f: &Function, v: Value, ty: Type| -> Option<u128> {
        let v = f.resolve(v);
        match *f.value_inst_data(v)? {
            InstData::Iconst { imm, .. } if ty.is_int() && ty.bytes() > 1 => Some(mask(ty, imm as i128 as u128)),
            InstData::Vconst { bits } if ty == Type::V128 => Some(u128::from(bits[0]) | (u128::from(bits[1]) << 64)),
            _ => None,
        }
    };
    type StoreSplit = (Inst, u128, Vec<(i64, Type)>);
    let mut plan: Vec<StoreSplit> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128 || su.accesses.len() < 2 {
            continue;
        }
        let slot_size = i64::from(f.slots[si].size);
        for a in &su.accesses {
            if !a.store || a.ty.bytes() <= 1 {
                continue;
            }
            let len = i64::from(a.ty.bytes());
            if a.off < 0 || a.off + len > slot_size {
                continue;
            }
            let InstData::Store { value, offset, .. } = *f.inst(a.inst) else { continue };
            if offset.checked_add(len as i32).is_none() {
                continue;
            }
            let Some(bits) = const_bits_of(f, value, a.ty) else { continue };
            let mut cuts: SmallVec<[i64; 16]> = SmallVec::from_slice(&[0, len]);
            let mut has_narrower = false;
            for b in &su.accesses {
                let b_len = i64::from(b.ty.bytes());
                if b.off + b_len <= a.off || b.off >= a.off + len {
                    continue;
                }
                if b_len < len {
                    has_narrower = true;
                }
                for p in [b.off - a.off, b.off + b_len - a.off] {
                    if p > 0 && p < len {
                        cuts.push(p);
                    }
                }
            }
            if !has_narrower {
                continue;
            }
            cuts.sort_unstable();
            cuts.dedup();
            if cuts.len() <= 2 {
                continue;
            }
            let mut chunks: Vec<(i64, Type)> = Vec::new();
            for w in cuts.windows(2) {
                let (mut p, end) = (w[0], w[1]);
                while p < end {
                    let rem = end - p;
                    let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= rem).unwrap();
                    chunks.push((p, Type::int(sz as u32 * 8).unwrap()));
                    p += sz;
                }
            }
            if chunks.len() > 1 {
                plan.push((a.inst, bits, chunks));
            }
        }
    }
    if plan.is_empty() {
        return false;
    }
    let mut todo = BitSet::new(f.insts.len());
    for &(i, _, _) in &plan {
        todo.insert(i.index());
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            if !todo.contains(i.index()) {
                out.push(i);
                continue;
            }
            let &(_, bits, ref chunks) = plan.iter().find(|&&(pi, _, _)| pi == i).unwrap();
            let InstData::Store { flags, addr, offset, .. } = *f.inst(i) else { unreachable!() };
            let flags = flags.widened();
            for &(rel, ty) in chunks {
                let part = mask(ty, bits >> (rel as u32 * 8));
                let (ci, cv) = make_const(f, ty, part).unwrap();
                out.push(ci);
                let si = f.make_inst(InstData::Store { flags, value: cv, addr, offset: offset + rel as i32 }, &[]);
                out.push(si);
            }
        }
        f.blocks[b.index()].insts = out;
    }
    true
}

/// Where a wide integer access `a` of a slot is cut by the narrower
/// accesses overlapping it (relative to `a`, with `0` and its size).
/// `None` unless one of those accesses is `oftener` than `a`.
fn narrower_cuts(su: &SlotUses, a: &Access, oftener: impl Fn(Inst) -> bool) -> Option<SmallVec<[i64; 8]>> {
    let len = i64::from(a.ty.bytes());
    let mut cuts: SmallVec<[i64; 8]> = SmallVec::from_slice(&[0, len]);
    let mut hot = false;
    for b in &su.accesses {
        let b_len = i64::from(b.ty.bytes());
        if b_len >= len || b.off + b_len <= a.off || b.off >= a.off + len {
            continue;
        }
        cuts.extend([(b.off - a.off).max(0), (b.off + b_len - a.off).min(len)]);
        hot |= oftener(b.inst);
    }
    hot.then_some(cuts)
}

/// A copy's pieces: (offset relative to the copy, type).
type Pieces = SmallVec<[(i64, Type); 8]>;

/// The pieces a copy is split into at `cuts`: naturally aligned integer
/// chunks. Bytes no narrower access covers (padding) are pieces of their
/// own: joined to a field, they would make it wider, merged into with a
/// mask at each of its stores.
fn copy_pieces(mut cuts: SmallVec<[i64; 8]>) -> Pieces {
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces = SmallVec::new();
    for w in cuts.windows(2) {
        let (mut p, end) = (w[0], w[1]);
        while p < end {
            let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= end - p && p % s == 0).unwrap();
            pieces.push((p, Type::int(sz as u32 * 8).unwrap()));
            p += sz;
        }
    }
    pieces
}

/// A wide integer copy between a slot and other memory, either way
/// (`t = load.i64 p; store t, ss+8` or `t = load.i64 ss+8; store t, p`, `t`
/// used by nothing else), where other accesses read or write narrower parts
/// of the range: `let mut l = *local_vars;` and `*local_vars = l;` move
/// `miniz_oxide`'s `LocalVars { bit_buf: u64, num_bits: u32, dist: u32,
/// counter: u32, num_extra: u8 }` a word at a time, which would make
/// `num_bits` and `dist` one 64-bit field reached with shifts and masks on
/// every access in the decoding loop. The copy is split at the narrower
/// accesses' edges instead (as [`expand_memops`] splits a `memcpy`): the
/// same bytes move, loaded where the load was and stored where the store
/// was, and each field keeps its own width.
///
/// That pays where a narrower access runs in a loop the copy is not in
/// (the fields of the decoding loop, copied in before it and out after).
/// A copy run as often as the fields stays whole, and so does one between
/// two slots: `ppv_lite86`'s `u32x4` lanes are copied a word at a time
/// from `rand_chacha`'s state, which once inlined is a slot of 32 words
/// whose copies [`expand_memops`] cuts at those words.
fn split_wide_copies(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let ana = analyses_loops(f);
    let li = ana.li();
    let mut iblock: Option<Vec<Block>> = None;
    // (load, store) of each copy to split, with the cuts of the slot sides
    // (relative to the copy).
    type Plan = (Inst, Inst, SmallVec<[i64; 8]>);
    let mut plans: Vec<Plan> = Vec::new();
    let mut uses: Option<Vec<u32>> = None;
    let mut store_of: Option<std::collections::HashMap<Value, Inst>> = None;
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128 || su.accesses.len() < 2 {
            continue;
        }
        for a in &su.accesses {
            if !matches!(a.ty, Type::I16 | Type::I32 | Type::I64) {
                continue;
            }
            if li.loops.is_empty() {
                return false;
            }
            let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
            let block_of = |i: Inst| iblock.get(i.index()).copied().filter(|b| b.is_valid());
            let Some(at) = block_of(a.inst) else { continue };
            let oftener = |i: Inst| {
                block_of(i).and_then(|b| li.block_loop[b.index()]).is_some_and(|k| !li.loops[k as usize].blocks.contains(&at))
            };
            let Some(cuts) = narrower_cuts(su, a, oftener) else { continue };
            let uses = uses.get_or_insert_with(|| use_counts(f));
            let pair = if a.store {
                let InstData::Store { flags, value, .. } = *f.inst(a.inst) else { continue };
                let v = f.resolve(value);
                match f.value_inst(v) {
                    Some(l) if !flags.contains(MemFlags::VOLATILE)
                        && uses[v.index()] == 1
                        && matches!(*f.inst(l), InstData::Load { ty, flags, .. } if ty == a.ty && !flags.contains(MemFlags::VOLATILE)) =>
                    {
                        (l, a.inst)
                    }
                    _ => continue,
                }
            } else {
                let InstData::Load { flags, .. } = *f.inst(a.inst) else { continue };
                let r = f.first_result(a.inst);
                if flags.contains(MemFlags::VOLATILE) || uses[r.index()] != 1 {
                    continue;
                }
                let store_of = store_of.get_or_insert_with(|| {
                    let mut m = std::collections::HashMap::new();
                    for (_, i) in f.layout_insts() {
                        if let InstData::Store { flags, value, .. } = *f.inst(i)
                            && !flags.contains(MemFlags::VOLATILE)
                        {
                            m.insert(f.resolve(value), i);
                        }
                    }
                    m
                });
                match store_of.get(&r) {
                    Some(&st) => (a.inst, st),
                    None => continue,
                }
            };
            match plans.iter_mut().find(|p| p.0 == pair.0) {
                Some(p) => p.2.extend(cuts),
                None => plans.push((pair.0, pair.1, cuts)),
            }
        }
    }
    // Pieces per plan; a copy that stays whole is dropped.
    let mut todo: Vec<(Inst, Inst, Pieces)> = Vec::new();
    for (l, st, cuts) in plans {
        let pieces = copy_pieces(cuts);
        let (InstData::Load { addr: la, offset: lo, .. }, InstData::Store { addr: sa, offset: so, .. }) = (*f.inst(l), *f.inst(st)) else { continue };
        // Between two slots, the other one keeps its own fields: its wide
        // copies are what `expand_memops` cuts a `memcpy` of it by.
        if an.derived(f, la).is_some() && an.derived(f, sa).is_some() {
            continue;
        }
        let last = pieces.last().map_or(0, |&(p, _)| p as i32);
        if pieces.len() > 1 && lo.checked_add(last).is_some() && so.checked_add(last).is_some() {
            todo.push((l, st, pieces));
        }
    }
    if todo.is_empty() {
        return false;
    }
    // The narrower loads go where the load was and the stores where the
    // store was; make every piece first (the store's block may come
    // before the load's in the layout).
    let mut at: std::collections::HashMap<Inst, Vec<Inst>> = std::collections::HashMap::new();
    for (l, st, pieces) in todo {
        let InstData::Load { flags: lf, addr: la, offset: lo, .. } = *f.inst(l) else { unreachable!() };
        let InstData::Store { flags: sf, addr: sa, offset: so, .. } = *f.inst(st) else { unreachable!() };
        // Each piece sits at a multiple of its width from the start of the
        // wider access: an aligned access stays aligned.
        let (lf, sf) = (lf.without(MemFlags::BOOL), sf.without(MemFlags::BOOL));
        let mut loads = Vec::with_capacity(pieces.len());
        let mut stores = Vec::with_capacity(pieces.len());
        for &(p, ty) in &pieces {
            let (li, lv) = make1(f, InstData::Load { ty, flags: lf, addr: la, offset: lo + p as i32 }, ty);
            loads.push(li);
            stores.push(f.make_inst(InstData::Store { flags: sf, value: lv, addr: sa, offset: so + p as i32 }, &[]));
        }
        at.insert(l, loads);
        at.insert(st, stores);
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| at.contains_key(i)) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            match at.get(&i) {
                Some(new) => out.extend_from_slice(new),
                None => out.push(i),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    true
}

/// An enum's views can contain 64-bit accesses at offsets 0, 4, 8, ... .
/// Their overlap connects the entire record, exceeding the integer field
/// limit. Split only accesses crossing an eight-byte boundary into words;
/// aligned accesses keep their original width. Restrict
/// this to local slots: no wider stores are introduced on escape edges.
fn split_overlapping_words(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128
            || su.accesses.iter().any(|a| a.off % 4 != 0 || !matches!(a.ty, Type::I32 | Type::I64))
            || su.accesses.iter().any(|a| matches!(*f.inst(a.inst), InstData::Load { offset, .. } | InstData::Store { offset, .. } if offset.checked_add(4).is_none()))
            || partition(&su.accesses, false).1.len() == su.accesses.len() { continue; }
        for a in &su.accesses {
            if a.ty == Type::I64 && a.off % 8 != 0 { todo.insert(a.inst.index()); }
        }
    }
    if todo.is_empty() { return false; }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) { continue; }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for i in old {
            if !todo.contains(i.index()) { out.push(i); continue; }
            match *f.inst(i) {
                InstData::Load { flags, addr, offset, .. } => {
                    let flags = flags.widened();
                    let lo = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset }, Type::I32);
                    let hi = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset: offset + 4 }, Type::I32);
                    let lo = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: lo }, Type::I64);
                    let hi = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: hi }, Type::I64);
                    let (ci, shift) = make_const(f, Type::I64, 32).unwrap();
                    out.push(ci);
                    let hi = push1(f, &mut out, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I64);
                    let value = push1(f, &mut out, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I64);
                    f.replace_uses(f.first_result(i), value);
                }
                InstData::Store { flags, value, addr, offset } => {
                    let value = f.resolve(value);
                    for n in [0, 4] {
                        let word = extract_bits(f, &mut out, value, n as u32 * 8, Type::I32);
                        let si = f.make_inst(InstData::Store { flags: flags.widened(), value: word, addr, offset: offset + n }, &[]);
                        out.push(si);
                    }
                }
                _ => unreachable!(),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    resolve_aliases(f);
    true
}

/// An `i128` access to 16 bytes that other accesses read or write one
/// 8-byte half at a time (a pair of words built or taken apart through
/// memory) becomes two `i64` accesses, so that the halves are two fields.
/// Every target moves an `i128` as two words: the split costs nothing where
/// the slot stays in memory.
fn split_i128_halves(f: &mut Function, an: &Analysis) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for su in &an.slots {
        if su.bad || !su.memops.is_empty() || !su.accesses.iter().any(|a| a.ty == Type::I128) {
            continue;
        }
        for a in su.accesses.iter().filter(|a| a.ty == Type::I128) {
            if matches!(*f.inst(a.inst), InstData::Load { offset, .. } | InstData::Store { offset, .. } if offset.checked_add(8).is_none()) {
                continue;
            }
            let (mut halves, mut other) = (false, false);
            for b in &su.accesses {
                let len = i64::from(b.ty.bytes());
                if b.off + len <= a.off || b.off >= a.off + 16 {
                    continue;
                }
                if len == 8 && (b.off == a.off || b.off == a.off + 8) {
                    halves = true;
                } else if !(b.ty == Type::I128 && b.off == a.off) {
                    other = true;
                }
            }
            if halves && !other {
                todo.insert(a.inst.index());
            }
        }
    }
    if todo.is_empty() {
        return false;
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for i in old {
            if !todo.contains(i.index()) {
                out.push(i);
                continue;
            }
            match *f.inst(i) {
                InstData::Load { flags, addr, offset, .. } => {
                    let flags = flags.widened();
                    let lo = push1(f, &mut out, InstData::Load { ty: Type::I64, flags, addr, offset }, Type::I64);
                    let hi = push1(f, &mut out, InstData::Load { ty: Type::I64, flags, addr, offset: offset + 8 }, Type::I64);
                    let lo = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg: lo }, Type::I128);
                    let hi = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg: hi }, Type::I128);
                    let (ci, shift) = make_const(f, Type::I128, 64).unwrap();
                    out.push(ci);
                    let hi = push1(f, &mut out, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I128);
                    let value = push1(f, &mut out, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I128);
                    f.replace_uses(f.first_result(i), value);
                }
                InstData::Store { flags, value, addr, offset } => {
                    let value = f.resolve(value);
                    for n in [0, 8] {
                        let word = extract_bits(f, &mut out, value, n as u32 * 8, Type::I64);
                        let si = f.make_inst(InstData::Store { flags: flags.widened(), value: word, addr, offset: offset + n }, &[]);
                        out.push(si);
                    }
                }
                _ => unreachable!(),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    resolve_aliases(f);
    true
}

// ---------------------------------------------------------------- promotion

#[derive(Copy, Clone, Debug)]
struct Field {
    off: i64,
    ty: Type,
}

#[derive(Copy, Clone, Debug)]
struct AccInfo {
    var: u32,
    /// Bit offset of the access inside the field.
    shift: u32,
    ty: Type,
    store: bool,
}

/// (Access index, field index, shift) for the accesses we can promote.
type AccessFields = Vec<(usize, usize, u32)>;

/// Every transitively overlapping group is independent of the next one.
/// An unsupported group can keep using memory alongside the promoted ones.
fn partition(accs: &[Access], store_back: bool) -> (Vec<Field>, AccessFields) {
    let mut idx: Vec<usize> = (0..accs.len()).collect();
    idx.sort_by_key(|&i| (accs[i].off, accs[i].ty.bytes()));
    let mut fields: Vec<Field> = Vec::new();
    let mut map = Vec::with_capacity(accs.len());
    let mut i = 0;
    while i < idx.len() {
        let start = accs[idx[i]].off;
        let mut end = start + accs[idx[i]].ty.bytes() as i64;
        let mut j = i + 1;
        while j < idx.len() && accs[idx[j]].off < end {
            end = end.max(accs[idx[j]].off + accs[idx[j]].ty.bytes() as i64);
            j += 1;
        }
        let group = &idx[i..j];
        i = j;
        let exact = group.iter().all(|&g| accs[g].off == start && accs[g].ty.bytes() as i64 == end - start);
        let ty = if exact {
            group.iter().map(|&g| accs[g].ty).find(|t| t.is_int()).unwrap_or(accs[group[0]].ty)
        } else if end - start == 32
            && group.iter().any(|&g| accs[g].ty == Type::V256 && accs[g].off == start)
            && group.iter().all(|&g| {
                (accs[g].ty == Type::V256 && accs[g].off == start)
                    || (accs[g].ty == Type::V128 && (accs[g].off == start || accs[g].off == start + 16))
            })
        {
            Type::V256
        } else if end - start == 16
            && group.iter().any(|&g| accs[g].ty == Type::V128)
            && group.iter().all(|&g| (accs[g].off == start && accs[g].ty.bytes() == 16) || lane_shape(accs[g].ty, accs[g].off - start).is_some())
        {
            // A vector that is also read or written one lane at a time
            // (`[u64; 8]` state filled word by word and then updated two
            // words at a time): the lanes are extracted and inserted.
            Type::V128
        } else {
            let span = (end - start) as u32;
            if span > 8 {
                continue;
            }
            Type::int(span.next_power_of_two() * 8).unwrap()
        };
        // A store-back must fit the physical field. A rounded-up integer
        // in SSA is fine, but spilling its padding could overwrite the next
        // group or extend beyond the end of the slot.
        if store_back && (ty.bytes() as i64 != end - start || i32::try_from(start).is_err()) {
            continue;
        }
        let fi = fields.len();
        fields.push(Field { off: start, ty });
        for &g in group {
            map.push((g, fi, ((accs[g].off - start) * 8) as u32));
        }
    }
    (fields, map)
}

/// The shape whose lanes a 4- or 8-byte scalar of type `ty` at byte `rel`
/// of a `v128` field is one of.
fn lane_shape(ty: Type, rel: i64) -> Option<VecShape> {
    let bytes = i64::from(ty.bytes());
    if !matches!(bytes, 4 | 8) || rel % bytes != 0 {
        return None;
    }
    VecShape::from_lane(ty)
}

/// Buffers [`promote`] keeps per thread from one function to the next.
#[derive(Default)]
struct Scratch {
    acc_of: Vec<u32>,
    live: Vec<u32>,
    defb: Vec<u32>,
    placed: Vec<u32>,
    df: Vec<SmallVec<[Block; 2]>>,
    phis: Vec<SmallVec<[(u32, Value); 2]>>,
    out: Vec<Inst>,
    def_blocks: Vec<SmallVec<[Block; 4]>>,
    ue_blocks: Vec<SmallVec<[Block; 4]>>,
    def_stamp: Vec<u32>,
    use_stamp: Vec<u32>,
    log: Vec<(u32, Value)>,
    work: Vec<Block>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    static DERIVED_SCRATCH: std::cell::RefCell<Vec<(StackSlot, i64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The thread's [`Scratch`], given back when dropped (unless a buffer grew
/// so large that keeping it would hold too much memory).
struct Kept(Scratch);

impl Kept {
    fn take() -> Kept {
        Kept(SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default())
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        const MAX: usize = 1 << 16;
        fn trim<T>(v: &mut Vec<T>) {
            if v.capacity() > MAX {
                // Drop oversized scratch buffer instead of retaining its capacity in TLS.
                #[allow(clippy::new_instead_of_clear)]
                {
                    *v = Vec::new();
                }
            } else {
                v.clear();
            }
        }
        let mut s = std::mem::take(&mut self.0);
        trim(&mut s.acc_of);
        trim(&mut s.live);
        trim(&mut s.defb);
        trim(&mut s.placed);
        trim(&mut s.df);
        trim(&mut s.phis);
        trim(&mut s.out);
        trim(&mut s.def_blocks);
        trim(&mut s.ue_blocks);
        trim(&mut s.def_stamp);
        trim(&mut s.use_stamp);
        trim(&mut s.log);
        trim(&mut s.work);
        let _ = SCRATCH.try_with(|c| *c.borrow_mut() = s);
    }
}

/// `v` cleared and filled with `n` copies of `x`.
fn reset<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> &mut Vec<T> {
    v.clear();
    v.resize(n, x);
    v
}

fn promote(f: &mut Function, an: &Analysis, cfg: &Cfg, dt: &DomTree, regions: &[Option<BitSet>]) -> bool {
    let mut kept = Kept::take();
    let Scratch { acc_of, live, defb, placed, df, phis, out, def_blocks, ue_blocks, def_stamp, use_stamp, log, work } = &mut kept.0;
    let mut var_ty: Vec<Type> = Vec::new();
    let acc_of = reset(acc_of, f.insts.len(), u32::MAX);
    let mut accs: Vec<AccInfo> = Vec::new();
    // Per var: the bits some store writes. The others are uninitialized
    // wherever they are read (padding copied along with a value), so a
    // store covering all the written bits defines the whole field: it
    // does not merge with (and keep alive) the previous contents.
    let mut written: Vec<u128> = Vec::new();
    // Slots promoted only outside their escaped region: (slot, first var, fields).
    let mut partial: Vec<(StackSlot, u32, Vec<Field>)> = Vec::new();
    // Every edge into a slot's escaped region stores every field back, and
    // keeps the fields alive up to it. Slots that the cleanup code of a
    // function with thousands of unwinding calls drops have thousands of
    // such edges each (`proc_macro::quote::quote` with unwinding: 32 per
    // instruction, 6 MB of code and 50 s in the register allocator; the
    // parsers of `syn` reach 6): past a budget for the function, the slots
    // with many store-backs stay in memory.
    let mut store_backs: Vec<usize> = vec![0; an.slots.len()];
    // Those on unwind edges (see `MAX_PAD_STORE_BACKS`).
    let mut pad_backs: Vec<usize> = vec![0; an.slots.len()];
    let mut pads: Option<Vec<bool>> = None;
    let mut loops = None;
    let mut total = 0usize;
    // Every edge of the function (source, target), listed once for all
    // the slots with a region.
    let mut all_edges: Vec<(u32, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        let Some(m) = &regions[si] else { continue };
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        if all_edges.is_empty() {
            for b in 0..f.blocks.len() {
                if let Some(t) = f.terminator(Block::new(b)) {
                    f.for_each_dest(t, |bc| all_edges.push((b as u32, bc.block.0)));
                }
            }
        }
        let pads = pads.get_or_insert_with(|| forge_ir::unwind::cleanup_blocks(f));
        let (mut edges, mut pad_edges) = (0, 0);
        for &(s, d) in &all_edges {
            if !m.contains(s as usize) && m.contains(d as usize) {
                edges += 1;
                pad_edges += (!pads.is_empty() && pads[d as usize]) as usize;
            }
        }
        // An upper bound on the fields: the accesses.
        let fields = su.accesses.len().min(f.slots[si].size as usize);
        store_backs[si] = edges * fields;
        total += store_backs[si];
        if !pads.is_empty() {
            pad_backs[si] = fields * pad_edges;
        }
    }
    let over_budget = total > MAX_STORE_BACKS.max(MAX_STORE_BACKS_PER_INST * f.insts.len());
    let max_params = (0..f.blocks.len()).map(|b| f.block_params(Block::new(b)).len()).max().unwrap_or(0);
    let mut acc_blocks = BitSet::new(f.blocks.len());
    let mut acc_list: Vec<(Block, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        let (fields, mut map) = partition(&su.accesses, regions[si].is_some());
        if fields.is_empty() {
            continue;
        }
        if regions[si].is_some() && ((over_budget && store_backs[si] > MAX_SLOT_STORE_BACKS) || pad_backs[si] > MAX_PAD_STORE_BACKS) {
            continue;
        }
        // A write-once aggregate consumed by address on the normal path
        // already needs its stores there. Promoting it would duplicate them
        // on unwind edges and keep the initializer values live across calls.
        if pad_backs[si] != 0
            && pad_backs[si] < store_backs[si]
            && fields.len() == su.accesses.len()
            && su.accesses.iter().all(|a| a.store)
        {
            let analysis = loops.get_or_insert_with(|| crate::util::analyses_loops(f));
            if su.accesses.iter().all(|a| analysis.li().block_loop[a.block.index()].is_none()) {
                continue;
            }
        }
        if !fits_param_budget(max_params, var_ty.len(), fields.len()) {
            continue;
        }
        let base = var_ty.len() as u32;
        var_ty.extend(fields.iter().map(|fl| fl.ty));
        if regions[si].is_some() {
            partial.push((StackSlot::new(si), base, fields.clone()));
        }
        if map.len() > 1 {
            // `partition` groups by `(off, bytes)`; restore `su.accesses`
            // (exact RPO + block instruction) order for def/use scanning.
            map.sort_unstable_by_key(|&(index, _, _)| index);
        }
        written.resize(var_ty.len(), 0);
        for (index, fi, shift) in map {
            let a = &su.accesses[index];
            let ai = accs.len() as u32;
            acc_of[a.inst.index()] = ai;
            acc_blocks.insert(a.block.index());
            acc_list.push((a.block, ai));
            accs.push(AccInfo { var: base + fi as u32, shift, ty: a.ty, store: a.store });
            if a.store {
                if fields[fi].ty == Type::V256 {
                    written[base as usize + fi] |= v256_half_mask(a.ty, shift);
                } else {
                    written[base as usize + fi] |= bits_mask(a.ty) << shift;
                }
            }
        }
    }
    if var_ty.is_empty() {
        return false;
    }
    let nvars = var_ty.len();
    let nb = f.blocks.len();

    // Per-var def blocks and upward-exposed use blocks.
    // Within each slot, `su.accesses` is already in `(rpo_block, inst)` order,
    // and distinct slots map to disjoint variable indices `v`, so iterating
    // `acc_list` visits every variable's accesses in exact RPO + block order
    // without scanning non-access instructions across the function.
    let def_blocks = reset(def_blocks, nvars, SmallVec::new());
    let ue_blocks = reset(ue_blocks, nvars, SmallVec::new());
    let def_stamp = reset(def_stamp, nvars, u32::MAX);
    let use_stamp = reset(use_stamp, nvars, u32::MAX);
    for &(b, ai) in &acc_list {
        let bs = b.0;
        let a = accs[ai as usize];
        let v = a.var as usize;
        let full = a.store
            && if var_ty[v] == Type::V256 {
                written[v] & !v256_half_mask(a.ty, a.shift) == 0
            } else {
                written[v] & !(bits_mask(a.ty) << a.shift) == 0
            };
        if !full && def_stamp[v] != bs && use_stamp[v] != bs {
            use_stamp[v] = bs;
            ue_blocks[v].push(b);
        }
        if a.store && def_stamp[v] != bs {
            def_stamp[v] = bs;
            def_blocks[v].push(b);
        }
    }

    // Store-backs on edges entering a slot's escaped region read the fields:
    // the source blocks are use points (live-out) for those variables.
    // `enters`: the blocks with an edge into some slot's escaped region.
    let mut enters = BitSet::new(if partial.is_empty() { 0 } else { nb });
    let mut srcs: Vec<Block> = Vec::new();
    let mut seen = vec![u32::MAX; if partial.is_empty() { 0 } else { nb }];
    let mut stamp = 0u32;
    for (slot, base, fields) in &partial {
        let m = regions[slot.index()].as_ref().unwrap();
        srcs.clear();
        for &b in &dt.rpo {
            if m.contains(b.index()) || !cfg.succs(b).iter().any(|s| m.contains(s.index())) {
                continue;
            }
            srcs.push(b);
            enters.insert(b.index());
        }
        if srcs.is_empty() {
            continue;
        }
        for k in 0..fields.len() {
            let v = *base as usize + k;
            for &b in def_blocks[v].iter().chain(&ue_blocks[v]) {
                seen[b.index()] = stamp;
            }
            for &b in &srcs {
                if seen[b.index()] != stamp {
                    seen[b.index()] = stamp;
                    ue_blocks[v].push(b);
                }
            }
            stamp += 1;
        }
    }

    // Param placement (pruned by liveness). Skip dominance frontier
    // construction when no promoted field can need a block param: either
    // never read before a local write, or defined in a single block that
    // strictly dominates all upward-exposed uses.
    let phis = reset(phis, nb, SmallVec::new());
    let mut has_phis = false;
    let needs_phi_check = |v: usize| -> bool {
        if ue_blocks[v].is_empty() || def_blocks[v].is_empty() {
            return false;
        }
        if def_blocks[v].len() == 1 {
            let d = def_blocks[v][0];
            if ue_blocks[v].iter().all(|&u| u != d && dt.dominates(d, u)) {
                return false;
            }
        }
        true
    };
    if (0..nvars).any(needs_phi_check) {
        // Dominance frontiers.
        let df = reset(df, nb, SmallVec::new());
        for &b in &dt.rpo {
            let preds = cfg.preds(b);
            if preds.len() < 2 {
                continue;
            }
            let idom = dt.idom[b.index()];
            for &p in preds {
                if !dt.is_reachable(p) {
                    continue;
                }
                let mut r = p;
                while r != idom && r.is_valid() {
                    if df[r.index()].last() != Some(&b) {
                        df[r.index()].push(b);
                    }
                    r = dt.idom[r.index()];
                }
            }
        }

        let live = reset(live, nb, u32::MAX);
        let defb = reset(defb, nb, u32::MAX);
        let placed = reset(placed, nb, u32::MAX);
        work.clear();
        for v in 0..nvars {
            let tag = v as u32;
            if !needs_phi_check(v) {
                continue;
            }
            for &b in &def_blocks[v] {
                defb[b.index()] = tag;
            }
            // Live-in blocks.
            work.clear();
            for &b in &ue_blocks[v] {
                if live[b.index()] != tag {
                    live[b.index()] = tag;
                    work.push(b);
                }
            }
            while let Some(b) = work.pop() {
                for &p in cfg.preds(b) {
                    if live[p.index()] != tag && defb[p.index()] != tag && dt.is_reachable(p) {
                        live[p.index()] = tag;
                        work.push(p);
                    }
                }
            }
            // Iterated dominance frontier of the def blocks.
            work.clear();
            work.extend_from_slice(&def_blocks[v]);
            while let Some(x) = work.pop() {
                for &y in &df[x.index()] {
                    if placed[y.index()] != tag {
                        placed[y.index()] = tag;
                        if live[y.index()] == tag {
                            let p = f.append_block_param(y, var_ty[v]);
                            phis[y.index()].push((tag, p));
                            has_phis = true;
                        }
                        if defb[y.index()] != tag {
                            work.push(y);
                        }
                    }
                }
            }
        }
    }

    // Zero values for reads of never-written bytes.
    let entry = dt.rpo[0];
    let mut zero_of: [Option<Value>; Type::COUNT] = [None; Type::COUNT];
    let mut entry_prefix: Vec<Inst> = Vec::new();
    let mut cur: Vec<Value> = Vec::with_capacity(nvars);
    for &ty in &var_ty {
        let slot = &mut zero_of[ty as usize];
        if slot.is_none() {
            let z = match ty {
                // A 64-byte slot is promoted only where every access to it
                // is the whole `v512` (`partition`'s exact groups).
                Type::V512 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    let (hi, hv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
                    entry_prefix.push(hi);
                    let (ci, cv) = make1(f, InstData::VConcat { args: [hv, hv] }, Type::V512);
                    entry_prefix.push(ci);
                    cv
                }
                Type::V256 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    let (ci, cv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
                    entry_prefix.push(ci);
                    cv
                }
                Type::V128 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    zv
                }
                _ => {
                    let (i, z) = make_const(f, ty, 0).unwrap();
                    entry_prefix.push(i);
                    z
                }
            };
            *slot = Some(z);
        }
        cur.push(slot.unwrap());
    }

    // Renaming walk over the dominator tree.
    log.clear();
    struct Frame {
        block: Block,
        child: usize,
        mark: usize,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(32));
    let mut pending = Some(entry);
    let mut shareable: Vec<StoreBack> = Vec::new();
    // Operands only need resolving once one is an alias: one from before
    // the pass, or a load replaced earlier in this walk.
    let mut alias_bloom = if an.alias_args.get() { u64::MAX } else { 0u64 };
    loop {
        if let Some(b) = pending.take() {
            let mark = log.len();
            let prev_bloom = alias_bloom;
            let is_leaf = dt.children[b.index()].is_empty();
            for &(v, p) in &phis[b.index()] {
                log.push((v, cur[v as usize]));
                cur[v as usize] = p;
            }
            // Fast path: when this block has no promoted accesses (and no entry
            // prefix to prepend), avoid taking/copying `insts` or querying `acc_of`.
            if !acc_blocks.contains(b.index()) && !(b == entry && !entry_prefix.is_empty()) {
                if alias_bloom != 0 {
                    let n_insts = f.blocks[b.index()].insts.len();
                    for k in 0..n_insts {
                        let i = f.blocks[b.index()].insts[k];
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                }
                if (has_phis || enters.contains(b.index()))
                    && let Some(i) = f.terminator(b)
                {
                    let n = num_edges(f, i);
                    for e in 0..n {
                        let s = edge(f, i, e).block;
                        if !phis[s.index()].is_empty() {
                            let vals: SmallVec<[Value; 4]> =
                                phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                            append_edge_args(f, i, e, &vals);
                        }
                        if enters.contains(b.index()) {
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in &partial[..] {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                }
                if is_leaf {
                    alias_bloom = prev_bloom;
                    while log.len() > mark {
                        let (v, old) = log.pop().unwrap();
                        cur[v as usize] = old;
                    }
                } else {
                    stack.push(Frame { block: b, child: 0, mark, prev_bloom });
                }
                continue;
            }
            // Lazily populate `out` only when an instruction is removed or inserted;
            // blocks with no promoted accesses avoid copying every instruction twice.
            let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut dirty_out = false;
            if b == entry && !entry_prefix.is_empty() {
                dirty_out = true;
                out.clear();
                out.reserve(old.len() + entry_prefix.len());
                out.append(&mut entry_prefix);
            }
            let last_idx = old.len().saturating_sub(1);
            for (idx, &i) in old.iter().enumerate() {
                let ai = acc_of[i.index()];
                if ai == u32::MAX {
                    // Loads replaced earlier in this walk dominate their uses.
                    if alias_bloom != 0 {
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                    if idx == last_idx
                        && (has_phis || enters.contains(b.index()))
                        && f.inst(i).is_terminator()
                    {
                        let n = num_edges(f, i);
                        for e in 0..n {
                            let s = edge(f, i, e).block;
                            if !phis[s.index()].is_empty() {
                                let vals: SmallVec<[Value; 4]> =
                                    phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                                append_edge_args(f, i, e, &vals);
                            }
                            // Entering a slot's escaped region: store the
                            // promoted fields back on a split edge.
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in if enters.contains(b.index()) { &partial[..] } else { &[] } {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        // Never written on this path: the
                                        // memory is as uninitialized as the
                                        // value, nothing to store.
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            // (An invoke's edges take no arguments and an
                            // unwind destination belongs to its invoke.)
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                // A unique pad may itself be the escaped
                                // region. Capture its exception before the
                                // stores, on the actual unwind destination.
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                    if dirty_out {
                        out.push(i);
                    }
                    continue;
                }
                if !dirty_out {
                    dirty_out = true;
                    out.clear();
                    out.reserve(old.len());
                    out.extend_from_slice(&old[..idx]);
                }
                let a = accs[ai as usize];
                let v = a.var as usize;
                let fty = var_ty[v];
                if a.store {
                    let InstData::Store { value, .. } = *f.inst(i) else { unreachable!() };
                    let value = f.resolve(value);
                    let nv = if a.shift == 0 && a.ty.bytes() == fty.bytes() {
                        convert(f, out, value, fty)
                    } else if fty == Type::V256 {
                        debug_assert_eq!(a.ty, Type::V128);
                        if a.shift == 0 {
                            let hi = push1(f, out, InstData::VHalf { hi: true, arg: cur[v] }, Type::V128);
                            push1(f, out, InstData::VConcat { args: [value, hi] }, Type::V256)
                        } else {
                            debug_assert_eq!(a.shift, 128);
                            let lo = push1(f, out, InstData::VHalf { hi: false, arg: cur[v] }, Type::V128);
                            push1(f, out, InstData::VConcat { args: [lo, value] }, Type::V256)
                        }
                    } else if fty == Type::V128 {
                        let shape = lane_shape(a.ty, i64::from(a.shift / 8)).unwrap();
                        // Like `insert_bits`: when no other lane is ever
                        // written, the previous contents are not read (the
                        // variable need not be live here).
                        let rest = written[v] & !(bits_mask(a.ty) << a.shift);
                        let old = if rest == 0 { zero_of[Type::V128 as usize].unwrap() } else { cur[v] };
                        let lane = (a.shift / a.ty.bits()) as u8;
                        push1(f, out, InstData::InsertLane { shape, lane, args: [old, value] }, Type::V128)
                    } else {
                        insert_bits(f, out, cur[v], value, a.shift, written[v])
                    };
                    log.push((a.var, cur[v]));
                    cur[v] = nv;
                } else {
                    let x = if fty == Type::V256 && a.ty == Type::V128 {
                        push1(f, out, InstData::VHalf { hi: a.shift == 128, arg: cur[v] }, Type::V128)
                    } else if fty == Type::V128 && a.ty.bytes() < 16 {
                        let shape = lane_shape(a.ty, i64::from(a.shift / 8)).unwrap();
                        let lane = (a.shift / a.ty.bits()) as u8;
                        push1(f, out, InstData::ExtractLane { shape, lane, arg: cur[v] }, a.ty)
                    } else {
                        extract_bits(f, out, cur[v], a.shift, a.ty)
                    };
                    let r = f.first_result(i);
                    f.replace_uses(r, x);
                    alias_bloom |= 1u64 << (r.0 & 63);
                }
            }
            if dirty_out {
                old.clear();
                old.extend_from_slice(out);
            }
            f.blocks[b.index()].insts = old;
            if is_leaf {
                alias_bloom = prev_bloom;
                while log.len() > mark {
                    let (v, old) = log.pop().unwrap();
                    cur[v as usize] = old;
                }
            } else {
                stack.push(Frame { block: b, child: 0, mark, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            pending = Some(dt.children[b.index()][top.child]);
            top.child += 1;
            continue;
        }
        let fr = stack.pop().unwrap();
        alias_bloom = fr.prev_bloom;
        while log.len() > fr.mark {
            let (v, old) = log.pop().unwrap();
            cur[v as usize] = old;
        }
    }
    insert_store_backs(f, shareable);
    // The store-backs run on every edge into a region, where a scoped
    // slot need not be live (on a path that ended it, or that never
    // started it): those slots are made unscoped.
    if !partial.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| partial.iter().any(|p| p.0 == s));
    }
    true
}

/// A slot, an offset in it and the value it holds.
type FieldBack = (StackSlot, i64, Value);
type FieldBacks = SmallVec<[FieldBack; 4]>;

/// Fields to store back on an edge that enters an escaped region.
struct StoreBack {
    term: Inst,
    edge: usize,
    dest: Block,
    fields: FieldBacks,
}

fn append_store_backs(f: &mut Function, b: Block, fields: &[FieldBack]) {
    let mut addr: Option<(StackSlot, Value)> = None;
    for &(slot, off, v) in fields {
        let a = match addr {
            Some((s0, a)) if s0 == slot => a,
            _ => {
                let ptr_ty = f.ptr_ty();
                let (ai, a) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                f.append_inst(b, ai);
                addr = Some((slot, a));
                a
            }
        };
        let width = f.value_type(v).bytes();
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if f.slots[slot.index()].align >= width && off % i64::from(width) == 0 {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let st = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: off as i32 }, &[]);
        f.append_inst(b, st);
    }
}

/// Block that stores `fields` and goes on to `dest` with the arguments it
/// is given.
fn store_back_block(f: &mut Function, dest: Block, fields: &[FieldBack]) -> Block {
    let sb = f.create_block();
    f.blocks[sb.index()].cold = f.blocks[dest.index()].cold;
    f.layout.push(sb);
    crate::util::pipe_fast_mark_cfg_dirty();
    let tys: SmallVec<[Type; 4]> = f.block_params(dest).iter().map(|&p| f.value_type(p)).collect();
    let args: SmallVec<[Value; 4]> = tys.iter().map(|&ty| f.append_block_param(sb, ty)).collect();
    append_store_backs(f, sb, fields);
    let bc = f.block_call(dest, &args);
    let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
    f.append_inst(sb, j);
    sb
}

/// The store-backs on the edges into one escaped region. The landing pads
/// of the calls a local is live across all lead to the one cleanup that
/// drops it, and a field that no call in between changed has the same value
/// on each of those edges: what they agree on is stored once, in a block
/// they share, and only the rest on the edges themselves (again one block
/// for the edges that store the same). A value that reaches every edge
/// into a block dominates it.
fn insert_store_backs(f: &mut Function, mut todo: Vec<StoreBack>) {
    if todo.iter().map(|x| x.fields.len()).sum::<usize>() <= MAX_PRIVATE_STORE_BACKS {
        for x in todo {
            let sb = f.create_block();
            f.blocks[sb.index()].cold = f.blocks[x.dest.index()].cold;
            f.layout.push(sb);
            crate::util::pipe_fast_mark_cfg_dirty();
            append_store_backs(f, sb, &x.fields);
            let dest = edge(f, x.term, x.edge);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(sb, j);
            *edge_mut(f, x.term, x.edge) = BlockCall { block: sb, args: ValueList::EMPTY };
        }
        return;
    }
    for x in &mut todo {
        for field in &mut x.fields {
            field.2 = f.resolve(field.2);
        }
    }
    // Edges of one destination together, in the order they were found.
    todo.sort_by_key(|x| x.dest.0);
    let mut rest = &todo[..];
    while let Some(first) = rest.first() {
        let n = rest.iter().take_while(|x| x.dest == first.dest).count();
        let (group, next) = rest.split_at(n);
        rest = next;
        let mut dest = first.dest;
        let mut common = FieldBacks::new();
        if n > 1 {
            common.extend(first.fields.iter().copied().filter(|x| group[1..].iter().all(|g| g.fields.contains(x))));
        }
        if !common.is_empty() {
            dest = store_back_block(f, dest, &common);
        }
        let mut made: SmallVec<[(FieldBacks, Block); 4]> = SmallVec::new();
        for g in group {
            let own: FieldBacks = g.fields.iter().copied().filter(|x| !common.contains(x)).collect();
            let to = if own.is_empty() {
                dest
            } else if let Some(m) = made.iter().find(|m| m.0 == own) {
                m.1
            } else {
                let b = store_back_block(f, dest, &own);
                made.push((own, b));
                b
            };
            edge_mut(f, g.term, g.edge).block = to;
        }
    }
}

fn push1(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    out.push(i);
    v
}

/// Converts between same-sized int and float types.
fn convert(f: &mut Function, out: &mut Vec<Inst>, v: Value, to: Type) -> Value {
    let from = f.value_type(v);
    if from == to {
        return v;
    }
    debug_assert_eq!(from.bits(), to.bits());
    push1(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty: to, arg: v }, to)
}

fn extract_bits(f: &mut Function, out: &mut Vec<Inst>, field: Value, shift: u32, ty: Type) -> Value {
    let fty = f.value_type(field);
    if shift == 0 && fty.bits() == ty.bits() {
        return convert(f, out, field, ty);
    }
    let mut x = field;
    if fty.is_float() {
        x = convert(f, out, x, fty.as_int());
    }
    let xt = f.value_type(x);
    if shift > 0 {
        let (ci, cv) = make_const(f, xt, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, cv] }, xt);
    }
    let ity = ty.as_int();
    if xt.bits() > ity.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Trunc, ty: ity, arg: x }, ity);
    }
    convert(f, out, x, ty)
}

#[inline]
fn bits_mask(ty: Type) -> u128 {
    if ty.bits() >= 128 { u128::MAX } else { (1u128 << ty.bits()) - 1 }
}

/// 2-bit half-lane mask for a `V256` field (bit 0 = low 128b, bit 1 = high 128b).
#[inline]
fn v256_half_mask(ty: Type, shift: u32) -> u128 {
    match (ty, shift) {
        (Type::V256, 0) => 0b11,
        (Type::V128, 0) => 0b01,
        (Type::V128, 128) => 0b10,
        _ => unreachable!(),
    }
}

/// `old` with `val` written at bit `shift`. `written`: the bits of the
/// field that some store writes (the rest never holds a defined value).
fn insert_bits(f: &mut Function, out: &mut Vec<Inst>, old: Value, val: Value, shift: u32, written: u128) -> Value {
    let fty = f.value_type(old);
    debug_assert!(fty.is_int());
    let vty = f.value_type(val);
    let mut x = convert(f, out, val, vty.as_int());
    if vty.bits() < fty.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Uext, ty: fty, arg: x }, fty);
    }
    if shift > 0 {
        let (ci, cv) = make_const(f, fty, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, cv] }, fty);
    }
    let vmask = bits_mask(vty);
    let keep = mask(fty, !(vmask << shift));
    if keep & written == 0 {
        return x;
    }
    let (ki, kv) = make_const(f, fty, keep).unwrap();
    out.push(ki);
    let cleared = push1(f, out, InstData::Binary { op: BinaryOp::Band, args: [old, kv] }, fty);
    push1(f, out, InstData::Binary { op: BinaryOp::Bor, args: [cleared, x] }, fty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};

    #[test]
    fn param_budget_keeps_slots_in_memory_near_u16_max() {
        assert!(fits_param_budget(0, 0, 4));
        assert!(fits_param_budget(u16::MAX as usize - 3, 0, 4)); // 65_536
        assert!(!fits_param_budget(u16::MAX as usize - 2, 0, 4)); // 65_537
        assert!(fits_param_budget(u16::MAX as usize, 0, 1));
        assert!(!fits_param_budget(u16::MAX as usize + 1, 0, 1));
        assert!(!fits_param_budget(10, u16::MAX as usize - 9, 1));
        assert!(!fits_param_budget(usize::MAX, 1, 1));
    }

    fn scalarize(src: &str) -> (Module, Module, FuncId) {
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        assert!(sroa(after.bodies[id.index()].as_mut().unwrap()));
        forge_ir::verify::verify_module(&after).unwrap();
        (before, after, id)
    }

    /// A 64-byte slot accessed only as whole `v512` values becomes an SSA
    /// `v512` (a block parameter where two stores meet); one also read in
    /// 16-byte parts keeps that group in memory.
    #[test]
    fn promotes_whole_v512_slots_only() {
        let (before, after, id) = scalarize(r#"
func @f(v512, v512, i8) -> v512, v128 export {
  ss0 = slot 64 align 64
  ss1 = slot 64 align 64
block0(a: v512, b: v512, which: i8):
  q = stack_addr ss0
  store a, q
  brif which, block1, block2
block1:
  store b, q
  jump block2
block2:
  r = load.v512 q
  s = stack_addr ss1
  store r, s
  part = load.v128 s+16
  t = load.v512 s
  return t, part
}
"#);
        let f = after.body(id).unwrap();
        let on_slots: Vec<(Type, i32)> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, offset, .. } => Some((ty, offset)),
                InstData::Store { value, offset, .. } => Some((f.value_type(value), offset)),
                _ => None,
            })
            .collect();
        // ss0 is gone; ss1, also read as a `v128`, stays in memory.
        assert_eq!(on_slots, [(Type::V512, 0), (Type::V128, 16), (Type::V512, 0)], "{f}");
        assert_eq!(f.block_params(f.layout[2]).iter().filter(|&&v| f.value_type(v) == Type::V512).count(), 1, "{f}");
        let a = Val::v512([0x0123_4567_89ab_cdef_0011_2233_4455_6677, 1, 2, 3]);
        let b = Val::v512([4, 5, 0xfeed_face_cafe_f00d_dead_beef_0bad_f00d, 7]);
        for which in [0i8, 1] {
            let args = [a, b, Val::i8(which)];
            assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
        }
    }

    #[test]
    fn promotes_disjoint_tag_around_overlapping_payload() {
        let (before, after, id) = scalarize(r#"
func @f(i128, i64, i8) -> i64, i8 export {
  ss0 = slot 24 align 16
block0(payload: i128, part: i64, which: i8):
  p = stack_addr ss0
  store payload, p
  store part, p+4
  store which, p+16
  brif which, block1, block2
block1:
  tag = iconst.i8 37
  store tag, p+16
  jump block2
block2:
  word = load.i64 p+8
  result = load.i8 p+16
  return word, result
}
"#);
        let f = after.body(id).unwrap();
        assert_eq!(f.block_params(f.layout[2]).len(), 1);
        let memory: Vec<_> = f.layout_insts().filter_map(|(_, i)| match f.inst(i) {
            InstData::Store { offset, .. } | InstData::Load { offset, .. } => Some(*offset),
            _ => None,
        }).collect();
        assert_eq!(memory, [0, 4, 8]);
        for which in [0, 1, -1] {
            let args = [Val::i128(-123456789012345678901), Val::i64(0x123456789abcdef0), Val::i8(which)];
            assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
        }
    }

    #[test]
    fn spill_at_escape_fits_the_field_and_the_slot() {
        let (before, after, id) = scalarize(r#"
func @observe(i64) -> i32, i16 local {
block0(p: i64):
  low = load.i32 p
  high = load.i16 p+4
  return low, high
}
func @f(i32, i16, i8) -> i32, i16 export {
  ss0 = slot 6 align 2
block0(x: i32, y: i16, z: i8):
  p = stack_addr ss0
  store x, p
  store y, p+3
  store z, p+5
  jump block1
block1:
  a, b = call @observe(p)
  return a, b
}
"#);
        let f = after.body(id).unwrap();
        let widths: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Store { value, .. } => Some(f.value_type(value).bytes()),
            _ => None,
        }).collect();
        assert_eq!(widths, [4, 2, 1]);
        let args = [Val::i32(0x12345678), Val::i16(0x4321), Val::i8(-13)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
    }

    /// `n` calls that may unwind into one cleanup that drops three locals
    /// of three words; `grow` stores a word of the first again before each.
    fn cleanup_heavy(n: usize, grow: bool) -> String {
        let mut src = String::from(
            r#"
decl @__forge_test_throw(i64) import
func @drop(i64) -> i64 local noinline {
block0(p: i64):
  a = load.i64 p
  b = load.i64 p+8
  c = load.i64 p+16
  d = isub a, b
  e = imul d, c
  return e
}
func @g(i64) local noinline {
block0(c: i64):
  brif c, block1, block2
block1:
  call @__forge_test_throw(c)
  trap 1
block2:
  return
}
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
  ss2 = slot 24 align 8
block0(x: i64, y: i64, at: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  u = stack_addr ss2
  store x, p
  store y, p+8
  store x, p+16
  store y, q
  store x, q+8
  store y, q+16
  store x, u
  store x, u+8
  store y, u+16
  jump block1
"#,
        );
        for k in 1..=n {
            let write = if grow { format!("  h{k} = iadd x, k{k}\n  store h{k}, p+16\n") } else { String::new() };
            src += &format!(
                "block{k}:\n  k{k} = iconst.i64 {k}\n{write}  c{k} = icmp eq at, k{k}\n  w{k} = uext.i64 c{k}\n  call @g(w{k})\n  invoke block{}, catch block{}\n",
                k + 1,
                100 + k
            );
        }
        src += &format!("block{}:\n  r = load.i64 p+16\n  s = load.i64 q+8\n  t = iadd r, s\n  v = load.i64 u+16\n  z = iadd t, v\n  return z\n", n + 1);
        for k in 1..=n {
            src += &format!("block{}: cold\n  e{k} = landingpad\n  jump block99(e{k})\n", 100 + k);
        }
        src + "block99(e: i64): cold\n  m = call @drop(p)\n  n = call @drop(q)\n  l = call @drop(u)\n  o = iadd m, n\n  o1 = iadd o, l\n  o2 = iadd o1, e\n  return o2\n}\n"
    }

    #[test]
    fn store_backs_that_agree_are_shared_by_the_edges_of_a_cleanup() {
        for (n, grow, stores) in [
            // Under the limit every edge has its own.
            (3, false, 27),
            // Three slots of three fields, once.
            (4, false, 9),
            // The field that changes between the calls stays on its edge.
            (4, true, 8 + 4),
        ] {
            let (before, after, id) = scalarize(&cleanup_heavy(n, grow));
            let f = after.body(id).unwrap();
            let count = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(count, stores, "{n} {grow}\n{f}");
            for at in 0..=n as i64 + 1 {
                let args = [Val::i64(11), Val::i64(5), Val::i64(at)];
                let (a, b) = (run_outcome(&before, id, &args, 1000), run_outcome(&after, id, &args, 1000));
                assert_eq!(a.result.unwrap(), b.result.unwrap(), "{n} {grow} {at}\n{f}");
            }
        }
    }

    #[test]
    fn store_backs_are_not_shared_with_an_edge_that_stores_something_else() {
        // The first call unwinds before the locals are written, and its
        // pad fills them with something else.
        let mut fill = String::new();
        for k in 0..3 {
            fill += &format!("  f{k} = stack_addr ss{k}\n  store ex, f{k}\n  store ex, f{k}+8\n  store ex, f{k}+16\n");
        }
        let first = format!(
            "  k = iconst.i64 99\n  c = icmp eq at, k\n  w = uext.i64 c\n  call @g(w)\n  invoke block50, catch block51\nblock51: cold\n  ex = landingpad\n{fill}  jump block99(ex)\nblock50:\n"
        );
        let early = cleanup_heavy(3, false)
            .replace("at: i64):\n", &format!("at: i64):\n{first}"))
            .replace("call @drop(p)", "call @drop(p9)")
            .replace("call @drop(q)", "call @drop(q9)")
            .replace("call @drop(u)", "call @drop(u9)")
            .replace("block99(e: i64): cold\n", "block99(e: i64): cold\n  p9 = stack_addr ss0\n  q9 = stack_addr ss1\n  u9 = stack_addr ss2\n");
        let (before, after, id) = scalarize(&early);
        let f = after.body(id).unwrap();
        let count = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
        assert_eq!(count, 9 + 9, "{f}");
        for at in [0, 1, 3, 4, 99] {
            let args = [Val::i64(11), Val::i64(5), Val::i64(at)];
            let (a, b) = (run_outcome(&before, id, &args, 1000), run_outcome(&after, id, &args, 1000));
            assert_eq!(a.result.unwrap(), b.result.unwrap(), "{at}\n{f}");
        }
    }

    #[test]
    fn expanded_memop_chunks_claim_alignment_only_where_it_holds() {
        // ss0 holds one byte at +1, so the 16-byte copy out of it is cut
        // there: its chunks start at +1, +2, +10 and +14 of an 8-aligned
        // slot. The copy from a plain pointer has no alignment at all.
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64, i64) export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  p = stack_addr ss0
  b = iconst.i8 7
  store b, p+1
  q = stack_addr ss1
  n = iconst.i64 16
  memcpy q, p, n
  memcpy q, v1, n
  return
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let rpo: Vec<Block> = crate::util::analyses_rpo(f).rpo().to_vec();
        let an = analyze(f, &rpo, Vec::new());
        assert!(expand_memops(f, &an));
        let mut seen = Vec::new();
        for (_, i) in f.layout_insts() {
            let (ty, flags, offset) = match *f.inst(i) {
                InstData::Load { ty, flags, offset, .. } => (ty, flags, offset),
                InstData::Store { flags, offset, value, .. } => (f.value_type(value), flags, offset),
                _ => continue,
            };
            let aligned = flags.contains(MemFlags::ALIGNED);
            assert!(!aligned || i64::from(offset) % i64::from(ty.bytes()) == 0, "{ty} at {offset} claims aligned:\n{f}");
            seen.push((ty, aligned, offset));
        }
        // The word at the start of the 8-aligned slot stays aligned...
        assert!(seen.contains(&(Type::I64, true, 0)), "{seen:?}\n{f}");
        // ... the chunks cut at +1 do not, and neither does the load of `v1`.
        assert!(seen.contains(&(Type::I64, false, 2)), "{seen:?}\n{f}");
        assert!(seen.contains(&(Type::I32, false, 10)), "{seen:?}\n{f}");
        assert!(seen.contains(&(Type::I64, false, 0)), "{seen:?}\n{f}");
    }

    #[test]
    fn expanded_v256_chunks_claim_alignment_only_where_it_holds() {
        // ss0 is accessed as two `v256`, so the 64-byte operations on it move
        // as `v256` chunks. A chunk is `aligned` only on a 32-aligned slot at
        // a multiple of 32: not on the 8-aligned ss1, not at +16 of the
        // 32-aligned ss2, and not through the plain pointer `p`.
        let mut module = forge_ir::parse::parse_module(r#"
func @f(v256, i64) export {
  ss0 = slot 64 align 32
  ss1 = slot 64 align 8
  ss2 = slot 96 align 32
block0(a: v256, p: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  n = iconst.i64 64
  z = iconst.i8 0
  x = load.v256 notrap readonly p0
  y = load.v256 notrap readonly p0+32
  memset p0, z, n
  memcpy p1, p0, n
  memcpy p0, p, n
  k = iconst.i64 16
  q = iadd p2, k
  memcpy q, p0, n
  return
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let rpo: Vec<Block> = crate::util::analyses_rpo(f).rpo().to_vec();
        let an = analyze(f, &rpo, Vec::new());
        assert!(expand_memops(f, &an));
        let mut p0 = None;
        let mut aligned_chunks = 0;
        let mut chunks = 0;
        for (_, i) in f.layout_insts() {
            let (ty, flags, addr, offset) = match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => (ty, flags, addr, offset),
                InstData::Store { flags, value, addr, offset } => (f.value_type(value), flags, addr, offset),
                _ => continue,
            };
            // The two loads the function starts with give ss0's address.
            if flags.contains(MemFlags::READONLY) {
                p0 = Some(addr);
                continue;
            }
            assert_eq!(ty, Type::V256, "{f}");
            assert!(flags.contains(MemFlags::NOTRAP), "{f}");
            let on_ss0 = Some(addr) == p0;
            assert_eq!(flags.contains(MemFlags::ALIGNED), on_ss0, "v256 at {addr}+{offset}:\n{f}");
            chunks += 1;
            aligned_chunks += usize::from(on_ss0);
        }
        // Two stores for the memset, two loads and two stores per copy; the
        // memset, the loads of two copies and the stores of one are on ss0.
        assert_eq!((chunks, aligned_chunks), (14, 8), "{f}");
    }

    #[test]
    fn removes_unreachable_predecessor_with_slots() {
        let mut module = forge_ir::parse::parse_module(
            r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  jump block2
block1:
  jump block2
block2:
  v2 = load.i64 v1
  return v2
}
"#,
        ).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let dead = f.layout[1];
        assert!(sroa(f));
        assert!(!f.layout.contains(&dead));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        assert!(!sroa(f));
    }

    #[test]
    fn promotes_v256_sret_byref_chain_with_scalar_copies_in_loop() {
        // Models a hot loop with 4 chained inlined `_mm256_*` calls where
        // intermediate 32-byte sret/byref slots receive 4x i64 copies (both
        // interleaved and batched, plus a multi-use CSE'd copy across a pure
        // backend intrinsic call), a 2x v128 half-store initialization, and a
        // 4x i64 constant shuffle-mask initialization.
        let src = r#"
func @touch_mem(v256) -> v256 local noinline {
block0(x: v256):
  return x
}
func @f(v256, v128, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
  ss4 = slot 32 align 32
  ss5 = slot 32 align 32
  ss6 = slot 32 align 32
block0(init: v256, half: v128, n: i64):
  p0 = stack_addr ss0
  store notrap init, p0
  p1 = stack_addr ss1
  store notrap half, p1
  store notrap half, p1+16
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  ; Multi-use 4x i64 loads from loop-invariant ss1 (written via 2x v128 in entry)
  k0 = load.i64 notrap aligned p1
  k1 = load.i64 notrap aligned p1+8
  k2 = load.i64 notrap aligned p1+16
  k3 = load.i64 notrap aligned p1+24
  p2 = stack_addr ss2
  store notrap aligned k0, p2
  store notrap aligned k1, p2+8
  store notrap aligned k2, p2+16
  store notrap aligned k3, p2+24
  ; Step 1: load acc from ss0, load key from ss2, add, store to ss3
  acc0 = load.v256 notrap p0
  key0 = load.v256 notrap p2
  s1 = viadd.i32x8 acc0, key0
  p3 = stack_addr ss3
  store notrap s1, p3
  ; Step 2: interleaved 4x i64 copy ss3 -> ss4 (like `__m256i::as_i8x32`)
  p4 = stack_addr ss4
  a0 = load.i64 notrap aligned p3
  store notrap aligned a0, p4
  a1 = load.i64 notrap aligned p3+8
  store notrap aligned a1, p4+8
  a2 = load.i64 notrap aligned p3+16
  store notrap aligned a2, p4+16
  a3 = load.i64 notrap aligned p3+24
  store notrap aligned a3, p4+24
  v4 = load.v256 notrap p4
  ; Step 3: 4x i64 constant store into ss5 (like `_mm256_setr_epi8` mask)
  p5 = stack_addr ss5
  c0 = iconst.i64 0x0102030405060708
  c1 = iconst.i64 0x090a0b0c0d0e0f10
  store notrap c0, p5
  store notrap c1, p5+8
  store notrap c0, p5+16
  store notrap c1, p5+24
  mask = load.v256 notrap p5
  s2_raw = vbxor.i64x4 v4, mask
  s2 = call @touch_mem(s2_raw)
  ; Step 4: reuse k0..k3 into ss6 across the intervening call, then update ss0
  p6 = stack_addr ss6
  store notrap aligned k0, p6
  store notrap aligned k1, p6+8
  store notrap aligned k2, p6+16
  store notrap aligned k3, p6+24
  key1 = load.v256 notrap p6
  s3 = viadd.i32x8 s2, key1
  store notrap s3, p0
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  out = load.v256 notrap p0
  return out
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        let mem_ops = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(mem_ops, 0, "all intermediate V256 sret/byref stack slots must be promoted:\n{f}");
        let init = Val::v256(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00, 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff);
        let half = Val::new(Type::V128, 0x0101_0202_0303_0404_0505_0606_0707_0808);
        for n in [0i64, 1, 4] {
            let args = [init, half, Val::i64(n)];
            let a = run_outcome(&before, id, &args, 10_000);
            let b = run_outcome(&after, id, &args, 10_000);
            assert_eq!(a.result.unwrap(), b.result.unwrap(), "n={n}\n{f}");
        }
    }

    #[test]
    fn non_avx_function_never_gains_v256_from_scalar_32_byte_copies() {
        let src = r#"
func @f(i64, i64) export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(src: i64, dst: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  a0 = load.i64 notrap src
  a1 = load.i64 notrap src+8
  a2 = load.i64 notrap src+16
  a3 = load.i64 notrap src+24
  store notrap a0, p0
  store notrap a1, p0+8
  store notrap a2, p0+16
  store notrap a3, p0+24
  b0 = load.i64 notrap p0
  store notrap b0, p1
  b1 = load.i64 notrap p0+8
  store notrap b1, p1+8
  b2 = load.i64 notrap p0+16
  store notrap b2, p1+16
  b3 = load.i64 notrap p0+24
  store notrap b3, p1+24
  c0 = load.i64 notrap p1
  c1 = load.i64 notrap p1+8
  c2 = load.i64 notrap p1+16
  c3 = load.i64 notrap p1+24
  store notrap c0, dst
  store notrap c1, dst+8
  store notrap c2, dst+16
  store notrap c3, dst+24
  return
}
"#;
        let (_, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        let has_v256 = f.values.iter().any(|v| v.ty == Type::V256)
            || f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V256, .. } | InstData::VConcat { .. } | InstData::VHalf { .. }));
        assert!(!has_v256, "non-AVX function must never gain V256 instructions:\n{f}");
    }

    #[test]
    fn v256_interleaved_overlapping_copy_preserves_semantics() {
        // Interleaved copy where dst overlaps src (+8 bytes on the same slot)
        // produces a repeating 8-byte pattern; coalescing it into a single
        // load.v256 + store.v256 would be unsound.
        let src = r#"
func @f(v256) -> v256 export {
  ss0 = slot 40 align 32
block0(v: v256):
  p = stack_addr ss0
  store notrap v, p
  a0 = load.i64 notrap p
  store notrap a0, p+8
  a1 = load.i64 notrap p+8
  store notrap a1, p+16
  a2 = load.i64 notrap p+16
  store notrap a2, p+24
  a3 = load.i64 notrap p+24
  store notrap a3, p+32
  out = load.v256 notrap p+8
  return out
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v], 1000);
        let b = run_outcome(&after, id, &[v], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn v256_coalesce_after_entry_shrink_respects_intervening_store() {
        // Rewriting a 32-byte copy in `entry` shrinks `entry`; subsequent blocks
        // must resolve each entry load's live position so intervening stores
        // after that load are not missed.
        let src = r#"
func @f(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(v: v256, x: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pc = stack_addr ss2
  pd = stack_addr ss3
  store notrap v, pa
  store notrap v, pc
  a0 = load.i64 notrap pa
  a1 = load.i64 notrap pa+8
  a2 = load.i64 notrap pa+16
  a3 = load.i64 notrap pa+24
  store notrap a0, pb
  store notrap a1, pb+8
  store notrap a2, pb+16
  store notrap a3, pb+24
  k0 = load.i64 notrap pc
  store notrap x, pc
  k1 = load.i64 notrap pc+8
  k2 = load.i64 notrap pc+16
  k3 = load.i64 notrap pc+24
  z0 = iconst.i64 0
  z1 = iconst.i64 1
  z2 = iconst.i64 2
  z3 = iconst.i64 3
  jump block1
block1:
  store notrap k0, pd
  store notrap k1, pd+8
  store notrap k2, pd+16
  store notrap k3, pd+24
  r = load.v256 notrap pd
  rb = load.v256 notrap pb
  o = vbxor.i64x4 r, rb
  return o
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v, Val::i64(0x7777_7777_7777_7777)], 1000);
        let b = run_outcome(&after, id, &[v, Val::i64(0x7777_7777_7777_7777)], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn v256_coalesce_after_entry_shrink_does_not_panic() {
        // When `entry` shrinks after an earlier coalesced copy and entry loads
        // sit right before the terminator, checking immutability must not index
        // past the end of `entry`.
        let src = r#"
func @f(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(v: v256, x: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pc = stack_addr ss2
  pd = stack_addr ss3
  store notrap v, pa
  store notrap v, pc
  a0 = load.i64 notrap pa
  a1 = load.i64 notrap pa+8
  a2 = load.i64 notrap pa+16
  a3 = load.i64 notrap pa+24
  store notrap a0, pb
  store notrap a1, pb+8
  store notrap a2, pb+16
  store notrap a3, pb+24
  k0 = load.i64 notrap pc
  k1 = load.i64 notrap pc+8
  k2 = load.i64 notrap pc+16
  k3 = load.i64 notrap pc+24
  jump block1
block1:
  store notrap k0, pd
  store notrap k1, pd+8
  store notrap k2, pd+16
  store notrap k3, pd+24
  r = load.v256 notrap pd
  rb = load.v256 notrap pb
  o = vbxor.i64x4 r, rb
  return o
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v, Val::i64(5)], 1000);
        let b = run_outcome(&after, id, &[v, Val::i64(5)], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn expands_and_promotes_256_byte_v256_state_copy() {
        // ChaCha20 4-way AVX2 pattern: 256-byte (`8 x v256`) state copied
        // between stack slots via `memcpy(..., 256)`. Must expand into `v256`
        // ops and promote completely to SSA `v256` with 0 `MemOp`s and 0 stack
        // loads/stores. A non-AVX 256-byte copy must never gain V256.
        let src = r#"
func @chacha_state_avx2(v256, v256) -> v256 export {
  ss0 = slot 256 align 32
  ss1 = slot 256 align 32
block0(a: v256, b: v256):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  c256 = iconst.i64 256
  z = iconst.i8 0
  memset p0, z, c256
  store notrap a, p0
  store notrap b, p0+32
  store notrap a, p0+64
  store notrap b, p0+96
  store notrap a, p0+128
  store notrap b, p0+160
  store notrap a, p0+192
  store notrap b, p0+224
  memcpy p1, p0, c256
  v0 = load.v256 notrap p1
  v1 = load.v256 notrap p1+32
  v2 = load.v256 notrap p1+64
  v3 = load.v256 notrap p1+96
  v4 = load.v256 notrap p1+128
  v5 = load.v256 notrap p1+160
  v6 = load.v256 notrap p1+192
  v7 = load.v256 notrap p1+224
  s0 = viadd.i32x8 v0, v1
  s1 = viadd.i32x8 v2, v3
  s2 = viadd.i32x8 v4, v5
  s3 = viadd.i32x8 v6, v7
  t0 = vbxor.i64x4 s0, s1
  t1 = vbxor.i64x4 s2, s3
  r = viadd.i32x8 t0, t1
  return r
}
func @non_avx_256_copy(i64) -> i64 export {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(x: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  c256 = iconst.i64 256
  store notrap x, p0
  memcpy p1, p0, c256
  r = load.i64 notrap p1
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();

        let avx_id = before.decls.func_by_name("chacha_state_avx2").unwrap();
        let plain_id = before.decls.func_by_name("non_avx_256_copy").unwrap();
        assert!(sroa(after.bodies[avx_id.index()].as_mut().unwrap()));
        let _ = sroa(after.bodies[plain_id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();

        let f_avx = after.bodies[avx_id.index()].as_ref().unwrap();
        let memops = f_avx
            .layout_insts()
            .filter(|&(_, i)| matches!(f_avx.inst(i), InstData::MemOp { .. }))
            .count();
        let loads_stores = f_avx
            .layout_insts()
            .filter(|&(_, i)| matches!(f_avx.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(memops, 0, "chacha_state_avx2 must expand 256-byte MemOps:\n{f_avx}");
        assert_eq!(loads_stores, 0, "chacha_state_avx2 must promote all 8 V256 fields to SSA:\n{f_avx}");

        let f_plain = after.bodies[plain_id.index()].as_ref().unwrap();
        let plain_memops = f_plain
            .layout_insts()
            .filter(|&(_, i)| matches!(f_plain.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. }))
            .count();
        // One word and 31 never written: 32 pieces, but a copy outside a
        // loop stays whole (`MAX_WIDE_COPY_PIECES`).
        assert_eq!(plain_memops, 1, "non-AVX 256-byte copy outside a loop must stay whole:\n{f_plain}");
        let plain_has_v256 = f_plain.values.iter().any(|v| v.ty == Type::V256)
            || f_plain.layout_insts().any(|(_, i)| matches!(f_plain.inst(i), InstData::Load { ty: Type::V256, .. } | InstData::VConcat { .. }));
        assert!(!plain_has_v256, "non-AVX function must never gain V256 ops:\n{f_plain}");

        let va = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let vb = Val::v256(0x0a0b_0c0d_0e0f_1011_1213_1415_1617_1819, 0x2a2b_2c2d_2e2f_3031_3233_3435_3637_3839);
        assert_eq!(
            run_outcome(&before, avx_id, &[va, vb], 10_000).result.unwrap(),
            run_outcome(&after, avx_id, &[va, vb], 10_000).result.unwrap(),
        );
        assert_eq!(
            run_outcome(&before, plain_id, &[Val::i64(0x1234_5678_9abc_def0)], 10_000).result.unwrap(),
            run_outcome(&after, plain_id, &[Val::i64(0x1234_5678_9abc_def0)], 10_000).result.unwrap(),
        );
    }

    #[test]
    fn coalesces_v256_split_across_two_slots_holding_same_v256() {
        // Exact `blake3::avx2::hash8` pattern: `v` is stored to temp slot `ss0`
        // and state slot `ss1+128`; CSE/slotfwd reads lane 0 from `ss1+128` and
        // lanes 1..3 from `ss0`, then writes all 4 lanes back to `ss0` before
        // `load.v256 ss0`. Must coalesce directly to `store.v256 v, ss0` and
        // promote away all `load.i64`/`store.i64` so `load.v256` forwards to `v`.
        let src = r#"
func @hash8_split(v256) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 192 align 32
block0(v: v256):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap v, p0
  w1 = load.i64 notrap p0+8
  w2 = load.i64 notrap p0+16
  w3 = load.i64 notrap p0+24
  store notrap v, p1+128
  w0 = load.i64 notrap p1+128
  store notrap w0, p0
  store notrap w1, p0+8
  store notrap w2, p0+16
  store notrap w3, p0+24
  r = load.v256 notrap p0
  s = load.v256 notrap p1+128
  out = vbxor.i64x4 r, s
  return out
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("hash8_split").unwrap();
        assert!(sroa(after.bodies[id.index()].as_mut().unwrap()));
        forge_ir::verify::verify_module(&after).unwrap();

        let f = after.bodies[id.index()].as_ref().unwrap();
        let mem_ops = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(mem_ops, 0, "all split load.i64/store.i64 and v256 slot traffic must promote:\n{f}");
        let v = Val::v256(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, 0x1111_2222_3333_4444_5555_6666_7777_8888);
        assert_eq!(
            run_outcome(&before, id, &[v], 1000).result.unwrap(),
            run_outcome(&after, id, &[v], 1000).result.unwrap(),
        );
    }

    #[test]
    fn v256_origin_invalidated_by_intervening_partial_store() {
        // An intervening `store.i64` overwriting `ss0+8` between `store.v256 v, ss0`
        // and `load.i64 ss0+8` must invalidate `ss0`'s `v256` provenance so
        // `coalesce_wide_copies` never drops the partial overwrite.
        let src = r#"
func @partial_overwrite(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(v: v256, x: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  store notrap v, p0
  store notrap v, p1
  w0 = load.i64 notrap p1
  store notrap x, p0+8
  w1 = load.i64 notrap p0+8
  w2 = load.i64 notrap p0+16
  w3 = load.i64 notrap p0+24
  store notrap w0, p2
  store notrap w1, p2+8
  store notrap w2, p2+16
  store notrap w3, p2+24
  r = load.v256 notrap p2
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("partial_overwrite").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();

        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let x = Val::i64(0xdead_beef_cafe_babe_u64 as i64);
        let expected = run_outcome(&before, id, &[v, x], 1000).result.unwrap();
        let actual = run_outcome(&after, id, &[v, x], 1000).result.unwrap();
        assert_eq!(expected, actual, "intervening partial store must not be overwritten by stale v256 origin");
        assert_ne!(actual, vec![v], "result must reflect x at lane 1, not original v");
    }

    /// `f(a, b)`: fields of `widths` bytes (`i64`/`i32`) of `ss0` set from
    /// `a`, the whole slot copied (`op` of `len` bytes) to `ss1` (twice, in
    /// a loop, with `in_loop`), then folded in order with `b`.
    fn wide_copy(widths: &[u32], op: &str, len: u32, in_loop: bool) -> String {
        let size: u32 = widths.iter().sum();
        let mut s = format!(
            "func @f(i64, i64) -> i64 export {{\n  ss0 = slot {size} align 8\n  ss1 = slot {size} align 8\nblock0(a: i64, b: i64):\n  p0 = stack_addr ss0\n  p1 = stack_addr ss1\n  s = iconst.i64 0\n"
        );
        let mut off = 0;
        for (i, &w) in widths.iter().enumerate() {
            let t = if w == 8 { "i64" } else { "i32" };
            s += &format!("  c{i} = iconst.i64 {}\n  x{i} = bxor a, c{i}\n", 0x9e37_79b9u64 * (i as u64 + 1));
            if w == 8 {
                s += &format!("  store x{i}, p0+{off}\n");
            } else {
                s += &format!("  t{i} = trunc.{t} x{i}\n  store t{i}, p0+{off}\n");
            }
            off += w;
        }
        s += &format!("  n = iconst.i64 {len}\n");
        if in_loop {
            s += &format!(
                "  jump block1(s)\nblock1(k: i64):\n  {op} p1, p0, n\n  one = iconst.i64 1\n  k1 = iadd k, one\n  two = iconst.i64 2\n  more = icmp ult k1, two\n  brif more, block1(k1), block2\nblock2:\n"
            );
        } else {
            s += &format!("  {op} p1, p0, n\n");
        }
        let mut acc = "s".to_string();
        off = 0;
        for (i, &w) in widths.iter().enumerate() {
            let t = if w == 8 { "i64" } else { "i32" };
            s += &format!("  y{i} = load.{t} p1+{off}\n");
            let y = if w == 8 {
                format!("y{i}")
            } else {
                s += &format!("  z{i} = uext.i64 y{i}\n");
                format!("z{i}")
            };
            s += &format!("  m{i} = imul {acc}, b\n  r{i} = iadd m{i}, {y}\n");
            acc = format!("r{i}");
            off += w;
        }
        s + &format!("  return {acc}\n}}\n")
    }

    fn has_memop(f: &Function) -> bool {
        f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. }))
    }

    fn same_outcome(before: &Module, after: &Module, id: FuncId) {
        for (a, b) in [(0, 1), (-1, 3), (0x0123_4567_89ab_cdef, -0x5555_5555_5555_5555), (i64::MIN, 0x10001)] {
            let args = [Val::i64(a), Val::i64(b)];
            assert_eq!(run_outcome(before, id, &args, 10_000).result, run_outcome(after, id, &args, 10_000).result);
        }
    }

    #[test]
    fn promotes_word_state_copied_whole_between_slots() {
        // 32 words (256 bytes), 25 words (200 bytes), and 30 words with a
        // pair of halves (32 pieces), copied in a loop: one load and one
        // store per field.
        let mut halves = vec![8; 30];
        halves.extend([4, 4]);
        for widths in [vec![8; 32], vec![8; 25], halves] {
            for op in ["memcpy", "memmove"] {
                let len = widths.iter().sum();
                let src = wide_copy(&widths, op, len, true);
                let (before, after, id) = scalarize(&src);
                let f = after.body(id).unwrap();
                assert!(!has_memop(f), "{op} of {len} bytes kept:\n{f}");
                assert!(
                    !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. })),
                    "slots kept in memory:\n{f}"
                );
                same_outcome(&before, &after, id);
            }
        }
    }

    #[test]
    fn keeps_wide_copies_of_many_small_fields() {
        // 33 pieces (31 words and two halves), 64 halves: a buffer of small
        // fields stays one copy.
        let mut halves = vec![8; 31];
        halves.extend([4, 4]);
        for widths in [halves, vec![4; 64]] {
            let len = widths.iter().sum();
            let src = wide_copy(&widths, "memcpy", len, true);
            let before = forge_ir::parse::parse_module(&src).unwrap();
            let mut after = before.clone();
            let id = before.decls.func_by_name("f").unwrap();
            sroa(after.bodies[id.index()].as_mut().unwrap());
            forge_ir::verify::verify_module(&after).unwrap();
            let f = after.body(id).unwrap();
            assert!(has_memop(f), "copy of {len} bytes expanded:\n{f}");
            same_outcome(&before, &after, id);
        }
    }

    fn count_insts(f: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
        f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
    }

    fn splat_src(ret: &str, slot: u32, lanes: &[(&str, u32)], tail: &str) -> String {
        let mut body = String::new();
        for (value, off) in lanes {
            body.push_str(&format!("  store notrap aligned {value}, p+{off}\n"));
        }
        format!(
            "func @f(i64, i64) -> {ret} export {{\n  ss0 = slot {slot} align {slot}\nblock0(a: i64, b: i64):\n  m = ineg.i64 a\n  p = stack_addr ss0\n{body}{tail}}}\n"
        )
    }

    /// One 8-byte value stored in every lane of a slot read back whole
    /// (`u64x4::splat(x)` built as `[x; 4]`): a `splat`, and the slot goes.
    #[test]
    fn equal_lane_stores_of_a_vector_slot_become_a_splat() {
        for (ret, bytes, shape) in [("v256", 32u32, VecShape::I64x4), ("v512", 64, VecShape::I64x8)] {
            let lanes: Vec<_> = (0..bytes / 8).map(|k| ("m", 8 * k)).collect();
            let load = format!("  v = load.{ret} notrap p\n  return v\n");
            let (before, after, id) = scalarize(&splat_src(ret, bytes, &lanes, &load));
            let f = after.body(id).unwrap();
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: s, .. } if *s == shape)), 1, "{f}");
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), 0, "{f}");
            same_outcome(&before, &after, id);
        }
    }

    /// 4-byte lanes, and floats: the lane shape follows the stored type.
    #[test]
    fn equal_float_and_word_lane_stores_become_a_splat_of_their_shape() {
        let src = r#"
func @f(f32, i32) -> v256, v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(x: f32, y: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  store notrap x, p
  store notrap y, q
  store notrap x, p+4
  store notrap y, q+4
  store notrap x, p+8
  store notrap y, q+8
  store notrap x, p+12
  store notrap y, q+12
  store notrap x, p+16
  store notrap y, q+16
  store notrap x, p+20
  store notrap y, q+20
  store notrap x, p+24
  store notrap y, q+24
  store notrap x, p+28
  store notrap y, q+28
  v = load.v256 notrap p
  w = load.v256 notrap q
  return v, w
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        for shape in [VecShape::F32x8, VecShape::I32x8] {
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: s, .. } if *s == shape)), 1, "{shape:?}:\n{f}");
        }
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        for args in [[Val::f32(-1.5), Val::i32(7)], [Val::f32(f32::NAN), Val::i32(-1)]] {
            assert_eq!(run_outcome(&before, id, &args, 1000).result, run_outcome(&after, id, &args, 1000).result);
        }
    }

    /// No `splat` where the lanes differ, where something in between reads
    /// the range half-written or calls out, or where a lane is written
    /// again before the vector is read (that store stays after the splat).
    #[test]
    fn splat_needs_one_value_in_every_lane_and_nothing_in_between() {
        let load = "  v = load.v256 notrap p\n  return v\n";
        let quad = |l: [&'static str; 4]| [(l[0], 0), (l[1], 8), (l[2], 16), (l[3], 24)];
        let cases = [
            (splat_src("v256", 32, &quad(["m", "m", "b", "m"]), load), 0),
            (
                splat_src("v256", 32, &quad(["m", "m", "m", "m"])[..2], "  h = load.i64 notrap p+8\n  store notrap aligned h, p+16\n  store notrap aligned m, p+24\n  v = load.v256 notrap p\n  return v\n"),
                0,
            ),
            (splat_src("v256", 32, &quad(["m", "m", "m", "m"]), "  store notrap aligned b, p+8\n  v = load.v256 notrap p\n  return v\n"), 1),
        ];
        for (src, splats) in cases {
            let before = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&before).unwrap();
            let mut after = before.clone();
            let id = before.decls.func_by_name("f").unwrap();
            let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
            forge_ir::verify::verify_module(&after).unwrap();
            let f = after.body(id).unwrap();
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { .. })), splats, "{f}");
            same_outcome(&before, &after, id);
        }
        let call = r#"
decl @g(i64) import
func @f(i64, i64) -> v256 export {
  ss0 = slot 32 align 32
block0(a: i64, b: i64):
  p = stack_addr ss0
  store notrap aligned a, p
  store notrap aligned a, p+8
  call @g(b)
  store notrap aligned a, p+16
  store notrap aligned a, p+24
  v = load.v256 notrap p
  return v
}
"#;
        let mut m = forge_ir::parse::parse_module(call).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let _ = sroa(m.bodies[id.index()].as_mut().unwrap());
        let f = m.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { .. })), 0, "{f}");
    }

    /// `_mm512_castsi128_si512` stores its `__m128i` and zero quarters: one
    /// `v512` store of the parts joined, and the slot goes.
    #[test]
    fn v512_written_in_vector_parts_is_one_store_of_their_concatenation() {
        let src = r#"
func @f(i64, i64) -> v512 export {
  ss0 = slot 64 align 64
block0(a: i64, b: i64):
  x = splat.i64x2 a
  y = splat.i64x4 b
  z = vconst 0x0, 0x0
  p = stack_addr ss0
  store notrap x, p
  store notrap z, p+16
  store notrap y, p+32
  v = load.v512 notrap p
  return v
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::VConcat { .. })), 2, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        same_outcome(&before, &after, id);
    }

    /// A 64-byte copy in 8-byte words between slots of a function with a
    /// `v512` access (`ptr::read_unaligned::<__m512i>` compiled without
    /// AVX512F) is one `v512` copy, and both slots are promoted.
    #[test]
    fn v512_copied_in_words_between_slots_is_promoted() {
        let mut src = String::from("func @f(i64, i64) -> v512 export {\n  ss0 = slot 64 align 64\n  ss1 = slot 64 align 64\nblock0(a: i64, b: i64):\n  x = splat.i64x8 a\n  y = insertlane.i64x8 x, b, 5\n  p = stack_addr ss0\n  q = stack_addr ss1\n  store notrap y, p\n");
        for k in 0..8 {
            src.push_str(&format!("  w{k} = load.i64 notrap p+{}\n  store notrap w{k}, q+{}\n", 8 * k, 8 * k));
        }
        src.push_str("  v = load.v512 notrap q\n  return v\n}\n");
        let (before, after, id) = scalarize(&src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), 0, "{f}");
        same_outcome(&before, &after, id);
    }

    #[test]
    fn keeps_straight_line_wide_copies_whole() {
        // The same states moved once, outside a loop (a large value going
        // from one temporary to the next): one copy, not 32 registers.
        let mut halves = vec![8; 30];
        halves.extend([4, 4]);
        for widths in [vec![8; 32], vec![8; 25], halves] {
            for op in ["memcpy", "memmove"] {
                let len = widths.iter().sum();
                let src = wide_copy(&widths, op, len, false);
                let before = forge_ir::parse::parse_module(&src).unwrap();
                let mut after = before.clone();
                let id = before.decls.func_by_name("f").unwrap();
                sroa(after.bodies[id.index()].as_mut().unwrap());
                forge_ir::verify::verify_module(&after).unwrap();
                let f = after.body(id).unwrap();
                assert!(has_memop(f), "{op} of {len} bytes expanded:\n{f}");
                same_outcome(&before, &after, id);
            }
        }
    }
}
