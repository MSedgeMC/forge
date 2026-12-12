//! Dead store elimination.
//!
//! * Stores (and memsets/memcpys) into non-escaping stack slots that are
//!   never read anywhere are removed.
//! * Within a block, a store is removed when a later store in the same
//!   block fully overwrites its location with no possible read in between
//!   (calls/atomics read all escaped memory and may not return, so they
//!   block elimination of non-local stores).
//! * Several later stores can together overwrite a store or a memset,
//!   such as a whole-record store followed by two field stores, or the
//!   zeroing of a buffer whose every lane a vector loop then writes.
//! * Stores into non-escaping slots that are not read before the block
//!   returns or traps are removed.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, loc};
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Fast single-pass scan over live blocks to see which sub-passes can apply:
    // avoids 3 separate full-function walks on the 95%+ of calls that are no-ops.
    let resolved = crate::util::pipe_operands_resolved(f);
    let has_slots = !f.slots.is_empty();
    let mut may_half = false;
    let mut may_storeback = false;
    let mut need_full = false;
    let mut written_slots = BitSet::new(f.slots.len());
    let mut exit_slots = BitSet::new(f.slots.len());
    let mut later: SmallVec<[Loc; 32]> = SmallVec::new();
    'scan: for &b in &f.layout {
        let insts = f.block_insts(b);
        let exits = has_slots
            && matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        later.clear();
        // The block's last write, which nothing after it can overwrite: its
        // location is only worked out once an earlier write needs it.
        let mut first_write: Option<Inst> = None;
        let mut seen_write = false;
        for &i in insts.iter().rev() {
            let l = match *f.inst(i) {
                InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let mut cached_l: Option<Loc> = None;
                    if !may_half || !may_storeback {
                        let mut v = if resolved { value } else { f.resolve(value) };
                        if !may_half
                            && matches!(
                                f.value_inst_data(v),
                                Some(InstData::ExtractLane { lane: 0 | 1, shape, .. }) if shape.bits() == 128 && shape.lane_bits() == 64
                            )
                        {
                            may_half = true;
                        }
                        if !may_storeback {
                            while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
                                v = if resolved { arg } else { f.resolve(arg) };
                            }
                            if let Some(&InstData::Load { ty, flags: lf, addr: la, offset: lo }) = f.value_inst_data(v)
                                && !lf.contains(MemFlags::VOLATILE)
                                && ty == f.value_type(value)
                            {
                                let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
                                cached_l = Some(l);
                                if l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64) {
                                    may_storeback = true;
                                }
                            }
                        }
                    }
                    if need_full {
                        if may_half && may_storeback {
                            break 'scan;
                        }
                        continue;
                    }
                    if !has_slots && !seen_write {
                        seen_write = true;
                        first_write = Some(i);
                        continue;
                    }
                    if let Some(prev) = first_write.take() {
                        let pl = match *f.inst(prev) {
                            InstData::Store { addr: pa, value: pv, offset: po, .. } => {
                                loc(f, pa, i64::from(po), f.value_type(pv).bytes() as u64)
                            }
                            InstData::MemOp { args: [pd, _, pl], .. } => loc(f, pd, 0, memop_size(f, pl)),
                            _ => unreachable!(),
                        };
                        if pl.size != u64::MAX && pl.base != Base::Unknown {
                            later.push(pl);
                        }
                    }
                    cached_l.unwrap_or_else(|| loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    if need_full {
                        continue;
                    }
                    if !has_slots && !seen_write {
                        seen_write = true;
                        first_write = Some(i);
                        continue;
                    }
                    if let Some(prev) = first_write.take() {
                        let pl = match *f.inst(prev) {
                            InstData::Store { addr: pa, value: pv, offset: po, .. } => {
                                loc(f, pa, i64::from(po), f.value_type(pv).bytes() as u64)
                            }
                            InstData::MemOp { args: [pd, _, pl], .. } => loc(f, pd, 0, memop_size(f, pl)),
                            _ => unreachable!(),
                        };
                        if pl.size != u64::MAX && pl.base != Base::Unknown {
                            later.push(pl);
                        }
                    }
                    loc(f, dst, 0, memop_size(f, len))
                }
                _ => continue,
            };
            if let Base::Slot(slot) = l.base {
                if exits {
                    exit_slots.insert(slot.index());
                }
                written_slots.insert(slot.index());
            }
            if fully_overwritten(&l, &later) {
                need_full = true;
                continue;
            }
            if l.size != u64::MAX && l.base != Base::Unknown {
                if later.len() == 48 {
                    need_full = true;
                } else {
                    later.push(l);
                }
            }
        }
    }
    let mut merged = if may_half { merge_half_stores(f) } else { false };
    if may_storeback {
        merged |= remove_store_backs(f, cx, !merged);
    }
    if merged {
        // Re-check whether full DSE is needed after half-store merging or store-back removal.
        written_slots.clear();
        exit_slots.clear();
        need_full = f.layout.iter().any(|&b| may_need_full_dse(f, b, &mut written_slots));
    }
    if !need_full {
        if written_slots.is_empty() && exit_slots.is_empty() {
            return merged;
        }
        // Only writes to globally unread, non-escaping slots (or private slots at exits) could be dead.
        if let Some(alias) = AliasInfo::try_shared(f, !merged) {
            let exit_hit = !exit_slots.is_empty()
                && exit_slots.iter().any(|s| alias.is_private(Base::Slot(StackSlot::new(s))))
                && may_have_dead_exit_write(f, cx, |s| alias.is_private(Base::Slot(s)), |v| alias.private_slot_of(f, v));
            if !exit_hit {
                if written_slots.iter().all(|s| alias.escaped.contains(s)) {
                    return merged;
                }
                let read = read_slots(f, &alias.slot_of);
                if written_slots.iter().all(|s| alias.escaped.contains(s) || read.contains(s)) {
                    return merged;
                }
            }
        } else {
            let (escaped, slot_of) = AliasInfo::slots(f);
            // Without the capture facts every slot may be private, and a read
            // is only seen through an address `slot_of` knows.
            let exit_hit = !exit_slots.is_empty()
                && may_have_dead_exit_write(f, cx, |_| true, |v| match slot_of.get(f.resolve(v).index()) {
                    Some(&s) if s.is_valid() => Ok(Some(s)),
                    _ => Ok(None),
                });
            if !exit_hit {
                if written_slots.iter().all(|s| escaped.contains(s)) {
                    return merged;
                }
                let read = read_slots(f, &slot_of);
                if written_slots.iter().all(|s| escaped.contains(s) || read.contains(s)) {
                    return merged;
                }
            }
        }
    }
    dse(f, cx, !merged) | merged
}

/// `x = load p+k; ...; store x, p+k`: the store writes what is already
/// there when nothing in between may write `p+k`. A struct update
/// (`*p = S { a, ..*p }`) loads every field it keeps and stores it back:
/// for a struct of a few thousand function pointers that is as many loads
/// and stores (and spills) around the two fields that change.
///
/// The load and the store are in one block; the value may pass through
/// `nonnull`. Other threads cannot tell: a concurrent write of the place
/// would race with the load.
fn remove_store_backs(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    // The load in `b` that a store's value comes from, when it read the
    // place the store writes.
    let origin = |f: &Function, value: Value, addr: Value, offset: i32| -> Option<(Inst, Loc)> {
        let mut v = f.resolve(value);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        let li = f.value_inst(v)?;
        let InstData::Load { ty, flags, addr: la, offset: lo } = *f.inst(li) else { return None };
        if flags.contains(MemFlags::VOLATILE) || ty != f.value_type(value) {
            return None;
        }
        let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
        (l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64)).then_some((li, l))
    };
    let candidate = |f: &Function, i: Inst| match *f.inst(i) {
        InstData::Store { flags, value, addr, offset } if !flags.contains(MemFlags::VOLATILE) => origin(f, value, addr, offset),
        _ => None,
    };
    if !f.layout_insts().any(|(_, i)| candidate(f, i).is_some()) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    drop(ana);
    let mut changed = false;
    // Loads whose place still holds what they read.
    let mut intact: rustc_hash::FxHashMap<Inst, Loc> = Default::default();
    let mut wanted: rustc_hash::FxHashSet<Inst> = Default::default();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        wanted.clear();
        wanted.extend(f.block_insts(b).iter().filter_map(|&i| candidate(f, i).map(|(load, _)| load)));
        if wanted.is_empty() {
            continue;
        }
        intact.clear();
        let mut dead: rustc_hash::FxHashSet<Inst> = Default::default();
        // What the alias checks of one block may cost (a block of many
        // loads between unrelated stores).
        let mut budget = 1usize << 20;
        for &i in f.block_insts(b) {
            let written = match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => {
                    if wanted.contains(&i) {
                        intact.insert(i, loc(f, addr, i64::from(offset), ty.bytes() as u64));
                    }
                    continue;
                }
                InstData::Store { value, addr, offset, .. } => {
                    if candidate(f, i).is_some_and(|(load, _)| intact.contains_key(&load)) {
                        dead.insert(i);
                        continue;
                    }
                    Some(loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                }
                InstData::MemOp { args: [dst, _, len], .. } => Some(loc(f, dst, 0, memop_size(f, len))),
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if cx.attrs.is_some() {
                        intact.retain(|_, l| !alias.call_may_write(f, cx, i, l));
                    } else {
                        intact.retain(|_, l| alias.is_local(l.base));
                    }
                    continue;
                }
                ref d if d.writes_memory() || d.is_sync_barrier() => None,
                _ => continue,
            };
            match written {
                Some(w) if budget >= intact.len() => {
                    budget -= intact.len();
                    intact.retain(|_, l| !alias.may_alias_at(b, i, l, &w));
                }
                _ => intact.clear(),
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

fn memop_size(f: &Function, len: Value) -> u64 {
    iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)
}

/// Whether the writes in `later`, none of them read since, together write
/// every byte of `l`. The writes are kept apart (not merged into one range)
/// so that a read invalidates only those it may see.
fn fully_overwritten(l: &Loc, later: &[Loc]) -> bool {
    if later.iter().any(|k| k.covers(l)) {
        return true;
    }
    if l.base == Base::Unknown || !(2..=MAX_PARTIAL).contains(&l.size) || later.len() < 2 {
        return false;
    }
    // The byte ranges of `l` that each write covers, from its start.
    let mut parts: SmallVec<[(u64, u64); 16]> = SmallVec::new();
    for k in later {
        if k.base != l.base || k.size == u64::MAX {
            continue;
        }
        let start = i128::from(k.off) - i128::from(l.off);
        let end = (start + i128::from(k.size)).min(i128::from(l.size));
        let start = start.max(0);
        if start < end {
            parts.push((start as u64, end as u64));
        }
    }
    if parts.len() < 2 {
        return false;
    }
    parts.sort_unstable();
    let mut reached = 0;
    for (start, end) in parts {
        if start > reached {
            return false;
        }
        reached = reached.max(end);
    }
    reached == l.size
}

/// The largest store or memset that several writes may overwrite together.
const MAX_PARTIAL: u64 = 1024;

/// A possible overwrite or a slot write at an exit needs the full scan.
/// Otherwise record the slots whose writes still need a global read check.
fn may_need_full_dse(f: &Function, block: Block, written_slots: &mut BitSet) -> bool {
    // Ignoring intervening reads and unwind edges only adds possible overwrites.
    let mut later: SmallVec<[Loc; 16]> = SmallVec::new();
    let insts = f.block_insts(block);
    let exits = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
    for &i in insts.iter().rev() {
        let l = match *f.inst(i) {
            InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64)
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                loc(f, dst, 0, memop_size(f, len))
            }
            _ => continue,
        };
        if let Base::Slot(slot) = l.base {
            if exits {
                return true;
            }
            written_slots.insert(slot.index());
        }
        if fully_overwritten(&l, &later) {
            return true;
        }
        if l.size != u64::MAX && l.base != Base::Unknown {
            // Bound this preliminary search. The full scan accounts for reads.
            if later.len() == later.inline_size() {
                return true;
            }
            later.push(l);
        }
    }
    false
}

/// `store lane0(v), p; store lane1(v), p+8` (64-bit lanes) is `store v, p`:
/// a 16-byte copy out of a vector's stack slot, once its loads were
/// forwarded. Nothing between the two stores may touch memory.
fn merge_half_stores(f: &mut Function) -> bool {
    if !f.insts.iter().any(|i| matches!(i, InstData::ExtractLane { lane: 0, shape, .. } if shape.bits() == 128 && shape.lane_bits() == 64)) {
        return false;
    }
    let half = |f: &Function, v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::ExtractLane { shape, lane, arg }) if shape.bits() == 128 && shape.lane_bits() == 64 => Some((f.resolve(arg), lane)),
        _ => None,
    };
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        // (position, vector, address, offset, flags) of a store of lane 0.
        let mut first: Option<(usize, Value, Value, i32, MemFlags)> = None;
        let mut dead: SmallVec<[usize; 2]> = SmallVec::new();
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            if let InstData::Store { flags, value, addr, offset } = d
                && !flags.contains(MemFlags::VOLATILE)
                && let Some((v, lane)) = half(f, value)
            {
                let addr = f.resolve(addr);
                if lane == 1
                    && let Some((k0, v0, a0, o0, fl0)) = first
                    && v0 == v
                    && a0 == addr
                    && o0.checked_add(8) == Some(offset)
                {
                    let flags = MemFlags(flags.0 & fl0.0).without(MemFlags::ALIGNED);
                    f.insts[i.index()] = InstData::Store { flags, value: v, addr, offset: o0 };
                    dead.push(k0);
                    first = None;
                    continue;
                }
                first = (lane == 0).then_some((k, v, addr, offset, flags));
                continue;
            }
            if d.reads_memory() || d.writes_memory() || d.is_call() || !d.is_pure() {
                first = None;
            }
        }
        if !dead.is_empty() {
            let mut k = 0;
            f.blocks[b.index()].insts.retain(|_| {
                k += 1;
                !dead.contains(&(k - 1))
            });
            changed = true;
        }
    }
    changed
}

/// `untouched`: the pass has not changed the function so far.
fn dse(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let ana = crate::util::analyses_rpo(f);
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    drop(ana);
    let nslots = f.slots.len();
    let local_slot = |l: &Loc| match l.base {
        Base::Slot(s) if !alias.escaped.contains(s.index()) => Some(s),
        _ => None,
    };
    // Slots only this function's accesses and the calls they are passed to
    // can reach (a call that gets the address counts as a read below).
    let private_slot = |l: &Loc| match l.base {
        Base::Slot(s) if alias.is_private(l.base) => Some(s),
        _ => None,
    };
    let read = read_slots(f, &alias.slot_of);
    let mut changed = false;
    let mut killed: SmallVec<[Loc; MAX_KILLED]> = SmallVec::new();
    let mut read_after = BitSet::new(nslots);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        killed.clear();
        read_after.clear();
        let insts = f.block_insts(b);
        let exit_dead = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        let mut dead: SmallVec<[Inst; 4]> = SmallVec::new();
        let invoking = f.invoking_call(b);
        for &i in insts.iter().rev() {
            if Some(i) == invoking {
                // The unwind edge leaves here: what was stored before the
                // call is what the landing pad sees.
                killed.clear();
            }
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    let never_read = local_slot(&l).is_some_and(|s| !read.contains(s.index()));
                    let dead_at_exit = exit_dead && private_slot(&l).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_at_exit || fully_overwritten(&l, &killed) {
                        dead.push(i);
                    } else if l.base != Base::Unknown && killed.len() < MAX_KILLED {
                        killed.push(l);
                    }
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    killed.retain(|k| !alias.may_alias_at(b, i, k, &l));
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    // Backward scan: the write (dst) happens after the read (src).
                    let size = memop_size(f, len);
                    let ld = loc(f, dst, 0, size);
                    let never_read = local_slot(&ld).is_some_and(|s| !read.contains(s.index()));
                    let dead_at_exit = exit_dead && private_slot(&ld).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_at_exit || fully_overwritten(&ld, &killed) {
                        dead.push(i);
                    } else if size != u64::MAX && ld.base != Base::Unknown && killed.len() < MAX_KILLED {
                        killed.push(ld);
                    }
                    if kind != MemOpKind::Set {
                        let ls = loc(f, src, 0, size);
                        killed.retain(|k| !alias.may_alias_at(b, i, k, &ls));
                        mark_read(f, &alias, &ls, &mut read_after, nslots);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                    // Even a non-escaping slot can be read atomically. A
                    // later overwrite cannot kill the value this load sees.
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, &alias, &l, &mut read_after, nslots);
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    // A store the call cannot read stays overwritten by the
                    // later one (if the call does not return, nothing reads
                    // it at all).
                    // A call that unwinds out of the function leaves the
                    // caller-visible memory to the callers' landing pads.
                    let unwinds = cx.call_may_unwind(f, i);
                    killed.retain(|k| !alias.call_may_read(f, cx, i, k) && (!unwinds || alias.is_local(k.base)));
                    f.for_each_arg(i, |a| {
                        mark_slot(alias.private_slot_of(f, a), &mut read_after, nslots);
                    });
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Fence { .. } | InstData::AtomicStore { .. } => {
                    killed.retain(|k| alias.is_local(k.base));
                }
                _ => {}
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

/// Whether `dse` may find a write to a private slot at the end of a block
/// that returns or traps that nothing after it in the block reads
/// (`dead_at_exit`). `private` and `slot_read` may answer for more slots
/// and see fewer reads than the alias facts `dse` uses: this only says no
/// when `dse` finds none.
fn may_have_dead_exit_write(
    f: &Function,
    cx: &PassCtx,
    private: impl Fn(StackSlot) -> bool,
    slot_read: impl Fn(Value) -> Result<Option<StackSlot>, ()>,
) -> bool {
    let nslots = f.slots.len();
    let mut read_after = BitSet::new(nslots);
    let mark = |l: &Loc, read_after: &mut BitSet| {
        let slot = match l.base {
            Base::Slot(s) => Ok(Some(s)),
            Base::Unknown => Err(()),
            Base::Val(v) => slot_read(v),
            _ => Ok(None),
        };
        mark_slot(slot, read_after, nslots);
    };
    let dead = |l: &Loc, read_after: &BitSet| matches!(l.base, Base::Slot(s) if private(s) && !read_after.contains(s.index()));
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if !matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. })) {
            continue;
        }
        read_after.clear();
        for &i in insts.iter().rev() {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    if dead(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), &read_after) {
                        return true;
                    }
                }
                InstData::Load { ty, addr, offset, .. } => mark(&loc(f, addr, offset as i64, ty.bytes() as u64), &mut read_after),
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    let size = memop_size(f, len);
                    if dead(&loc(f, dst, 0, size), &read_after) {
                        return true;
                    }
                    if kind != MemOpKind::Set {
                        mark(&loc(f, src, 0, size), &mut read_after);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } | InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    mark(&loc(f, addr, 0, ty.bytes() as u64), &mut read_after);
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    f.for_each_arg(i, |a| mark_slot(slot_read(a), &mut read_after, nslots));
                }
                _ => {}
            }
        }
    }
    false
}

/// The later writes `dse` remembers in a block: as many as the 16-byte
/// stores of a 512-byte memset.
const MAX_KILLED: usize = 32;

/// Slots read anywhere, including through deeply derived addresses.
fn read_slots(f: &Function, slots: &[StackSlot]) -> BitSet {
    let mut read = BitSet::new(f.slots.len());
    if f.slots.is_empty() {
        return read;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let a = match *f.inst(i) {
                InstData::Load { addr, .. }
                | InstData::AtomicLoad { addr, .. }
                | InstData::AtomicRmw { addr, .. }
                | InstData::AtomicCas { addr, .. } => addr,
                InstData::MemOp { kind, args: [_, src, _] } if kind != MemOpKind::Set => src,
                _ => continue,
            };
            let v = if resolved { a } else { f.resolve(a) };
            let s = slots.get(v.index()).copied().unwrap_or(StackSlot::INVALID);
            if s.is_valid() {
                read.insert(s.index());
            }
        }
    }
    read
}

fn mark_read(f: &Function, alias: &AliasInfo, l: &Loc, read_after: &mut BitSet, nslots: usize) {
    let slot = match l.base {
        Base::Slot(s) => Ok(Some(s)),
        Base::Unknown => Err(()),
        Base::Val(v) => alias.private_slot_of(f, v),
        _ => Ok(None),
    };
    mark_slot(slot, read_after, nslots);
}

fn mark_slot(slot: Result<Option<StackSlot>, ()>, read_after: &mut BitSet, nslots: usize) {
    match slot {
        Ok(Some(s)) => {
            read_after.insert(s.index());
        }
        Ok(None) => {}
        // Could read any slot.
        Err(()) => (0..nslots).for_each(|i| {
            read_after.insert(i);
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_store_is_dead_only_if_later_writes_cover_all_unread_bytes() {
        for (high_offset, intervening, wide_flags, escape, expected) in [
            (4, "", "", "", 2),
            (5, "", "", "", 3),
            (4, "v5 = load.i32 volatile v2+4", "", "", 3),
            (4, "", "volatile", "", 3),
            // Escaped, but nothing can read the slot between the stores.
            (4, "", "", "call @escape(v2)", 2),
            (4, "call @escape(v2)", "", "", 3),
        ] {
            let src = format!(r#"
decl @escape(i64) import
func @f(i32, i32) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i32, v1: i32):
  v2 = stack_addr ss0
  {escape}
  v3 = iconst.i64 0x123456789abcdef
  store {wide_flags} v3, v2
  store v0, v2
  {intervening}
  store v1, v2+{high_offset}
  jump block1
block1:
  v4 = load.i64 v2
  return v4
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let changed = run(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(stores, expected, "{src}");
            assert_eq!(changed, expected == 2, "{src}");
        }
    }

    /// `memset(out, 0, 64)` before four 16-byte stores to `out`: the zeroing
    /// of a cipher's output block that a vector loop then writes whole.
    #[test]
    fn memset_through_an_argument_dies_under_stores_that_cover_it() {
        for (offsets, between, dead) in [
            ([0, 16, 32, 48], "", true),
            ([48, 0, 32, 16], "", true),
            // A gap at 40..48.
            ([0, 16, 24, 48], "", false),
            // The loop reads what the memset wrote.
            ([0, 16, 32, 48], "v9 = load.i32 v0+20", false),
            ([0, 16, 32, 48], "v9 = load.i32 v1", false),
            ([0, 16, 32, 48], "call @escape(v1)", false),
        ] {
            let [a, b, c, d] = offsets;
            let src = format!(r#"
decl @escape(i64) import
func @f(i64, i64, v128) export {{
block0(v0: i64, v1: i64, v2: v128):
  v3 = iconst.i8 0
  v4 = iconst.i64 64
  memset v0, v3, v4
  {between}
  store v2, v0+{a}
  store v2, v0+{b}
  store v2, v0+{c}
  store v2, v0+{d}
  return
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            run(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let memsets = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::MemOp { .. })).count();
            assert_eq!(memsets == 0, dead, "{src}");
        }
    }
}
