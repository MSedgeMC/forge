//! Loads of stack-slot bytes that a single store writes.
//!
//! ```text
//! store 1, ss+56            (the only write of byte 56)
//! loop:
//!   n = load.i8 ss+56   =>  n = 1
//!   call memcmp(p, ss+48, len)
//! ```
//! `str::split(';')` keeps its `CharSearcher` on the stack because the
//! needle's address goes to `memcmp`; the needle length, written once when
//! the searcher is built, is reloaded on every match. When every use of a
//! slot's address only reads (loads, `memcmp`/`bcmp`, a memcpy source) or
//! writes at a constant offset, a load whose bytes come from exactly one
//! store of a constant, and that the store dominates, is that constant.
//! (With the length known, `memcmp` is expanded and the slot is promoted.)

use forge_ir::*;

use crate::PassCtx;
use crate::util::*;

struct Access {
    /// Result of the load or value written by the store.
    value: Value,
    block: Block,
    pos: u32,
    size: u16,
    offset: i64,
}

#[derive(Default)]
struct Slot {
    bad: bool,
    stores: smallvec::SmallVec<[Access; 2]>,
    loads: smallvec::SmallVec<[Access; 2]>,
}

fn is_mem_read_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    let d = decls.func(callee);
    d.linkage == Linkage::Import && matches!(d.name.as_str(), "memcmp" | "bcmp")
}

#[derive(Default)]
struct SlotFwdScratch {
    der_index: Vec<u32>,
    der_data: Vec<(u32, Option<i64>)>,
    slots: Vec<Slot>,
    cc_der: Vec<u32>,
}

thread_local! {
    static SLOTFWD_SCRATCH: std::cell::RefCell<SlotFwdScratch> = const {
        std::cell::RefCell::new(SlotFwdScratch {
            der_index: Vec::new(),
            der_data: Vec::new(),
            slots: Vec::new(),
            cc_der: Vec::new(),
        })
    };
}

fn recycle_scratch(sc: SlotFwdScratch) {
    if sc.der_index.capacity() > 1 << 16 || sc.der_data.capacity() > 1 << 16 || sc.cc_der.capacity() > 1 << 16 || sc.slots.capacity() > 512 {
        return;
    }
    // Include buffers left over from previous functions with more slots.
    let access_capacity: usize = sc.slots.iter().map(|slot| slot.stores.capacity() + slot.loads.capacity()).sum();
    if access_capacity <= 1 << 12 {
        let _ = SLOTFWD_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

fn slot_accesses(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) {
    if crate::util::pipe_operands_resolved(f) {
        slot_accesses_inner::<true>(f, decls, rpo, sc);
    } else {
        slot_accesses_inner::<false>(f, decls, rpo, sc);
    }
}

fn slot_accesses_inner<const RESOLVED: bool>(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) {
    #[inline(always)]
    fn res<const R: bool>(f: &Function, v: Value) -> Value {
        if R { v } else { f.resolve(v) }
    }
    sc.der_index.clear();
    sc.der_index.resize(f.values.len(), u32::MAX);
    sc.der_data.clear();
    let nslots = f.slots.len();
    for sl in sc.slots.iter_mut().take(nslots) {
        sl.bad = false;
        sl.stores.clear();
        sl.loads.clear();
    }
    if sc.slots.len() < nslots {
        sc.slots.resize_with(nslots, Slot::default);
    }
    let slots = &mut sc.slots[..nslots];
    // Derived addresses: value -> (slot, offset if constant).
    let mut der = Derived { index: std::mem::take(&mut sc.der_index), data: std::mem::take(&mut sc.der_data) };
    let mut has_der = false;
    for &b in rpo {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let access = |value, offset, size| Access { value, block: b, pos: k as u32, offset, size: size as u16 };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. }
                | InstData::Icmp { .. }
                | InstData::Fcmp { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    der.insert(f.first_result(i), (slot.0, Some(offset as i64)));
                    has_der = true;
                }
                _ if !has_der => {}
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (x, y) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                    let ((slot, base), other) = match (der.get(x), der.get(y)) {
                        (Some(base), None) => (base, y),
                        (None, Some(base)) => (base, x),
                        (Some((s, _)), Some((t, _))) => {
                            slots[s as usize].bad = true;
                            slots[t as usize].bad = true;
                            continue;
                        }
                        (None, None) => continue,
                    };
                    // An offset that does not fit is unknown, not wrapped: the
                    // signed range checks below would then see the wrong bytes.
                    // A constant pointer step is a signed offset of the pointer
                    // type: on 32-bit addresses `iconst.i32 -8` is -8, not 2^32 - 8.
                    let offset = base.and_then(|o| iconst_sext(f, other).and_then(|c| o.checked_add(c)));
                    der.insert(f.first_result(i), (slot, offset));
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(dv) = der.get(res::<RESOLVED>(f, arg)) {
                        der.insert(f.first_result(i), dv);
                    }
                }
                InstData::Unary { arg, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Binary { args: [x, y], .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, x)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, y)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    for v in [cond, x, y] {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Load { addr, ty, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    if let Some((s, Some(base))) = der.get(res::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            match base.checked_add(i64::from(offset)) {
                                Some(off) => sl.loads.push(access(f.first_result(i), off, ty.bytes())),
                                // The access offset does not fit: nothing is
                                // known of the bytes it touches.
                                None => sl.bad = true,
                            }
                        }
                    }
                }
                InstData::Store { value, addr, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    // Storing a slot address escapes it, including when it is stored into itself.
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, value)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, base)) = der.get(res::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            match base.and_then(|base| base.checked_add(i64::from(offset))) {
                                Some(off) => sl.stores.push(access(value, off, f.value_type(value).bytes())),
                                None => sl.bad = true,
                            }
                        }
                    }
                }
                InstData::Call { callee, .. } if is_mem_read_call(decls, callee) => {}
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, _, _] } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, dst)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::AtomicLoad { addr: arg, .. } | InstData::Splat { arg, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Overflow { args: [a, b2], .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, a)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, b2)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Return { args } => {
                    for &v in f.list(args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, cond)) {
                        slots[s as usize].bad = true;
                    }
                    for &v in f.list(then_dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                    for &v in f.list(else_dest.args) {
                        if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = der.get(res::<RESOLVED>(f, v)) {
                        slots[s as usize].bad = true;
                    }
                }),
            }
        }
    }
    sc.der_index = der.index;
    sc.der_data = der.data;
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    let mut sc = SLOTFWD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    {
        let ana = crate::util::analyses_rpo(f);
        slot_accesses(f, cx.decls, ana.rpo(), &mut sc);
    }
    let mut dom: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut changed = false;
    let mut alias_bloom = 0u64;
    let mut entry_zero_i64: Option<(Inst, Value)> = None;
    let defer_wide = crate::util::defer_wide_slots();
    for (si, sl) in sc.slots[..f.slots.len()].iter().enumerate() {
        if sl.bad || sl.loads.is_empty() || (defer_wide && f.slots[si].size >= 32) {
            continue;
        }
        for load in &sl.loads {
            // Offsets are i64 and sizes at most 64 bytes: the ranges are
            // compared exactly in i128 so that an offset near i64::MAX
            // neither overflows nor wraps.
            let lsize = i128::from(load.size);
            let lstart = i128::from(load.offset);
            let lend = lstart + lsize;
            let mut writers = sl.stores.iter().filter(|s| i128::from(s.offset) < lend && lstart < i128::from(s.offset) + i128::from(s.size));
            let ty = f.value_type(load.value);
            let replacement = match writers.next() {
                Some(store) => {
                    if load.size > 16 {
                        continue;
                    }
                    let sstart = i128::from(store.offset);
                    if sstart > lstart || lend > sstart + i128::from(store.size) || writers.next().is_some() {
                        continue;
                    }
                    let Some((_, bits)) = const_of(f, store.value) else { continue };
                    let dominates = if store.block == load.block {
                        store.pos < load.pos
                    } else {
                        dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt().dominates(store.block, load.block)
                    };
                    if !dominates {
                        continue;
                    }
                    // Covered by the range check above: 0 <= shift and
                    // shift + 8 * size <= 128.
                    let shift = (lstart - sstart) * 8;
                    let v = (bits >> shift) & (u128::MAX >> (128 - lsize * 8));
                    const_data(ty, v)
                }
                // Unwritten bytes, including padding, can be replaced with zero.
                None if ty == Type::V128 => Some(vconst_data(0)),
                None if ty == Type::V256 || ty == Type::V512 => {
                    let (_, z64) = *entry_zero_i64.get_or_insert_with(|| make1(f, InstData::Iconst { ty: Type::I64, imm: 0 }, Type::I64));
                    let shape = if ty == Type::V256 { VecShape::I64x4 } else { VecShape::I64x8 };
                    Some(InstData::Splat { shape, arg: z64 })
                }
                None => const_data(ty, 0),
            };
            let Some(data) = replacement else { continue };
            let (ci, cv) = make1(f, data, ty);
            f.blocks[load.block.index()].insts[load.pos as usize] = ci;
            f.replace_uses(load.value, cv);
            alias_bloom |= 1u64 << (load.value.0 & 63);
            changed = true;
        }
    }
    if let Some((zi, _)) = entry_zero_i64
        && let Some(entry) = f.entry_block()
    {
        f.blocks[entry.index()].insts.insert(0, zi);
    }
    if sc.slots.capacity() > 512 {
        sc.slots = Vec::new();
    }
    recycle_scratch(sc);
    if changed {
        resolve_aliases_bloom(f, alias_bloom);
    }
    changed
}

/// Derived addresses, `value -> (slot, offset if constant)`, as a dense
/// index for operand lookups with offsets stored only for derived values.
struct Derived {
    index: Vec<u32>,
    data: Vec<(u32, Option<i64>)>,
}

impl Derived {
    #[inline]
    fn get(&self, v: Value) -> Option<(u32, Option<i64>)> {
        let k = self.index[v.index()];
        (k != u32::MAX).then(|| self.data[k as usize])
    }

    fn insert(&mut self, v: Value, d: (u32, Option<i64>)) {
        self.index[v.index()] = self.data.len() as u32;
        self.data.push(d);
    }
}

/// Can `i` start a [`const_copies`] rewrite: a copy from a data symbol,
/// or a store of a value loaded from one?
pub(crate) fn is_const_copy_candidate(f: &Function, i: Inst) -> bool {
    let from_data = |a: Value| matches!(f.value_inst_data(f.resolve(a)), Some(InstData::SymbolAddr { sym: Symbol::Data(_), .. }));
    match *f.inst(i) {
        InstData::MemOp { kind: MemOpKind::Copy, args: [_, src, _] } => from_data(src),
        InstData::Store { value, .. } => {
            matches!(f.value_inst_data(f.resolve(value)), Some(&InstData::Load { addr, .. }) if from_data(addr))
        }
        _ => false,
    }
}

/// A store into slot `s` (`addr` is its address) that copies a piece of
/// defined read-only data in place:
///
/// ```text
/// t = load.i64 @g+d       (an integer load, not volatile)
/// store t, ss+o           (o = the stack address's offset + the store's)
/// ```
/// Returns the data and the offset `d - o` at which the slot's bytes sit in
/// it, when the whole slot fits in the data from there (every read of the
/// slot then stays inside the data).
fn ro_piece(f: &Function, cx: &PassCtx, s: u32, flags: MemFlags, value: Value, addr: Value, offset: i32) -> Option<(DataId, i32)> {
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let &InstData::StackAddr { offset: base, .. } = f.value_inst_data(addr)? else { return None };
    let &InstData::Load { ty, flags: lflags, addr: la, offset: lo } = f.value_inst_data(f.resolve(value))? else { return None };
    if !ty.is_int() || lflags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let &InstData::SymbolAddr { sym: Symbol::Data(g), offset: go } = f.value_inst_data(f.resolve(la))? else { return None };
    let dd = cx.decls.datas.get(g.index())?;
    if dd.kind != DataKind::ReadOnly || matches!(dd.linkage, Linkage::Import | Linkage::Weak) {
        return None;
    }
    let size = i64::from(f.slots[s as usize].size);
    let at_slot = i64::from(base) + i64::from(offset);
    let at_data = i64::from(go) + i64::from(lo);
    let at = at_data - at_slot;
    let fits = at_slot >= 0 && at_slot + i64::from(ty.bytes()) <= size && at >= 0 && at + size <= dd.bytes.len() as i64;
    (fits && at <= i64::from(i32::MAX)).then_some((g, at as i32))
}

/// What is known of a slot in [`const_copies`].
#[derive(Copy, Clone)]
enum Filled {
    /// Never written so far.
    No,
    /// Written only by copies of the read-only bytes at `data + offset`.
    By(DataId, i32),
    Bad,
}

/// A slot that only holds a copy of constant data is that data:
///
/// ```text
/// memcpy ss, @table, 256        (the only write of ss)
/// b = load.i8 ss+i         =>   b = load.i8 @table+i
/// ```
/// Indexing a `const` array (`const WORD: [bool; 256]`, then `WORD[b]`) is
/// compiled as a move of the constant into a temporary and a load from
/// it: 256 bytes copied for one of them, wherever `is_word_byte` is
/// inlined. When the only uses of the slot's address are loads, copies
/// *from* it, and copies of the whole slot from the same defined read-only
/// data, its `stack_addr`s become the address of the data and the copies
/// go (threading leaves one per path). (A
/// read that the copy does not dominate reads uninitialized bytes: any
/// value will do, and the data is as readable as the slot was.)
///
/// A small constant is copied piece by piece instead (`LENGTH_BASE[i]`
/// in `miniz_oxide`'s inflate loop, a 64-byte `const [u16; 32]`):
///
/// ```text
/// t0 = load.i64 @table          store t0, ss
/// t1 = load.i64 @table+8        store t1, ss+8      ...
/// ```
/// Each such store writes the bytes the data holds at the same distance
/// from one base, so the slot again only ever holds that data, whether or
/// not the pieces cover all of it (bytes no piece writes are uninitialized,
/// as above).
pub fn const_copies(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() || !f.layout_insts().any(|(_, i)| is_const_copy_candidate(f, i)) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let rpo = ana.rpo();
    let mut sc = SLOTFWD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.cc_der.clear();
    sc.cc_der.resize(f.values.len(), u32::MAX);
    let der = &mut sc.cc_der;
    let mut state = vec![Filled::No; f.slots.len()];
    let mut addrs: Vec<(Inst, u32)> = Vec::new();
    let mut loads: Vec<(Inst, u32)> = Vec::new();
    let mut copies: Vec<(Inst, Block, u32)> = Vec::new();
    for &b in rpo {
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            match d {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => continue,
                InstData::StackAddr { slot, .. } => {
                    der[f.first_result(i).index()] = slot.0;
                    addrs.push((i, slot.0));
                    continue;
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (s, t) = (der[f.resolve(x).index()], der[f.resolve(y).index()]);
                    match (s != u32::MAX, t != u32::MAX) {
                        (true, false) => der[f.first_result(i).index()] = s,
                        (false, true) => der[f.first_result(i).index()] = t,
                        (true, true) => {
                            state[s as usize] = Filled::Bad;
                            state[t as usize] = Filled::Bad;
                        }
                        _ => {}
                    }
                    continue;
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    let s = der[f.resolve(arg).index()];
                    if s != u32::MAX {
                        der[f.first_result(i).index()] = s;
                    }
                    continue;
                }
                _ => {}
            }
            f.for_each_arg(i, |arg| {
                let v = f.resolve(arg);
                let s = der[v.index()];
                if s == u32::MAX {
                    return;
                }
                let ok = match d {
                    InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                        loads.push((i, s));
                        true
                    }
                    InstData::MemOp { kind: MemOpKind::Copy, args } => {
                        let [dst, src, len] = args.map(|a| f.resolve(a));
                        if dst == v {
                            // A qualifying copy has three distinct operands: a stack
                            // address, a data symbol and an integer constant.
                            let whole = matches!(f.value_inst_data(v), Some(InstData::StackAddr { offset: 0, .. }))
                                && iconst_of(f, len).is_some_and(|(_, k)| k == f.slots[s as usize].size as u128);
                            let from = match f.value_inst_data(src) {
                                Some(&InstData::SymbolAddr { sym: Symbol::Data(g), offset }) if offset >= 0 => cx.decls.datas.get(g.index()).and_then(|dd| {
                                    let fits = offset as u64 + f.slots[s as usize].size as u64 <= dd.bytes.len() as u64;
                                    (dd.kind == DataKind::ReadOnly && !matches!(dd.linkage, Linkage::Import | Linkage::Weak) && fits).then_some((g, offset))
                                }),
                                _ => None,
                            };
                            match (whole, from, state[s as usize]) {
                                (true, Some(from), Filled::No) => {
                                    state[s as usize] = Filled::By(from.0, from.1);
                                    copies.push((i, b, s));
                                    true
                                }
                                (true, Some(from), Filled::By(g, offset)) if from == (g, offset) => {
                                    copies.push((i, b, s));
                                    true
                                }
                                _ => false,
                            }
                        } else {
                            src == v && len != v
                        }
                    }
                    InstData::Store { flags, value, addr, offset } if f.resolve(addr) == v && f.resolve(value) != v => {
                        match ro_piece(f, cx, s, flags, value, v, offset) {
                            Some(from) => match state[s as usize] {
                                Filled::No => {
                                    state[s as usize] = Filled::By(from.0, from.1);
                                    copies.push((i, b, s));
                                    true
                                }
                                Filled::By(g, at) if from == (g, at) => {
                                    copies.push((i, b, s));
                                    true
                                }
                                _ => false,
                            },
                            None => false,
                        }
                    }
                    _ => false,
                };
                if !ok {
                    state[s as usize] = Filled::Bad;
                }
            });
        }
    }
    recycle_scratch(sc);
    for &(i, s) in &addrs {
        if let (Filled::By(_, at), &InstData::StackAddr { offset, .. }) = (state[s as usize], f.inst(i))
            && at.checked_add(offset).is_none()
        {
            state[s as usize] = Filled::Bad;
        }
    }
    let mut changed = false;
    for (i, s) in addrs {
        let Filled::By(g, at) = state[s as usize] else { continue };
        let InstData::StackAddr { offset, .. } = *f.inst(i) else { continue };
        f.insts[i.index()] = InstData::SymbolAddr { sym: Symbol::Data(g), offset: at + offset };
        changed = true;
    }
    if !changed {
        return false;
    }
    for (i, s) in loads {
        let Filled::By(g, at) = state[s as usize] else { continue };
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()] {
            flags.0 &= !MemFlags::STACK.0;
            let align = f.slots[s as usize].align;
            if cx.decls.datas[g.index()].align < align || !u64::from(at as u32).is_multiple_of(u64::from(align)) {
                flags.0 &= !MemFlags::ALIGNED.0;
            }
        }
    }
    for (i, b, s) in copies {
        if matches!(state[s as usize], Filled::By(..)) {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_unique_dominating_store_can_supply_written_bytes() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f() -> i64 export {
  ss0 = slot 16 align 8
block0:
  v0 = stack_addr ss0
  v1 = iconst.i64 7
  store v1, v0
  jump block1
block1:
  v2 = load.i8 v0
  v3 = load.i8 v0+4
  v4 = load.i8 v0+8
  v5 = iconst.i8 9
  store v5, v0+4
  store v5, v0+8
  v6 = iadd v2, v3
  v7 = iadd v6, v4
  v8 = uext.i64 v7
  return v8
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        let remaining: Vec<_> = f.layout_insts().filter_map(|(_, i)| match f.inst(i) {
            InstData::Load { offset, .. } => Some(*offset),
            _ => None,
        }).collect();
        // Offset 4 has two writers. At offset 8 the store follows the load.
        assert_eq!(remaining, [4, 8]);
        assert!(!run(f, &cx));
    }

    #[test]
    fn storing_a_slot_address_into_itself_escapes_the_slot() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f() -> i64 export {
  ss0 = slot 16 align 8
block0:
  v0 = stack_addr ss0
  v1 = iconst.i64 42
  store v1, v0
  store v0, v0+8
  v2 = load.i64 v0
  return v2
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        assert!(!run(f, &cx));
    }

    #[test]
    fn const_copy_strips_aligned_when_source_offset_is_unaligned() {
        let check = |offset: i32, expect_aligned: bool| {
            let src = format!(r#"
data @ro local rodata align 8 = "0123456789abcdef"
func @f() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  dst = stack_addr ss0
  src = symbol_addr @ro+{offset}
  n = iconst.i64 8
  memcpy dst, src, n
  v = load.i64 notrap aligned stack dst
  return v
}}
"#);
            let mut module = forge_ir::parse::parse_module(&src).unwrap();
            let f = module.bodies[0].as_mut().unwrap();
            let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
            assert!(const_copies(f, &cx));
            forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
            let flags = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                InstData::Load { flags, .. } => Some(flags),
                _ => None,
            }).unwrap();
            assert!(!flags.contains(MemFlags::STACK));
            assert_eq!(flags.contains(MemFlags::ALIGNED), expect_aligned);
        };
        check(1, false);
        check(8, true);
    }

    /// `const T: [u16; 8]` indexed at run time: the frontend copies the
    /// constant into a temporary with integer loads and stores.
    const PIECEWISE: &str = r#"
data @ro local rodata align 8 = "0123456789abcdef"
func @f(i64) -> i16 export {
  ss0 = slot 16 align 2
block0(i: i64):
  g = symbol_addr @ro
  t0 = load.i64 notrap g
  s0 = stack_addr ss0
  store notrap stack t0, s0
  t1 = load.i64 notrap g+8
  s1 = stack_addr ss0
  store notrap stack t1, s1+8
  s2 = stack_addr ss0
  p = iadd s2, i
  v = load.i16 notrap aligned p
  return v
}
"#;

    fn const_copies_of(src: &str) -> (Module, bool) {
        let mut module = forge_ir::parse::parse_module(src).unwrap();
        let mut f = module.bodies[0].take().unwrap();
        let changed = {
            let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
            const_copies(&mut f, &cx)
        };
        forge_ir::verify::verify_function(&f, Some(&module.decls)).unwrap();
        module.bodies[0] = Some(f);
        (module, changed)
    }

    fn stores_and_stack_addrs(f: &Function) -> (usize, usize) {
        let n = |p: fn(&InstData) -> bool| f.layout_insts().filter(|&(_, i)| p(f.inst(i))).count();
        (n(|d| matches!(d, InstData::Store { .. })), n(|d| matches!(d, InstData::StackAddr { .. })))
    }

    #[test]
    fn piecewise_copy_of_read_only_data_reads_the_data() {
        let (module, changed) = const_copies_of(PIECEWISE);
        assert!(changed);
        let f = module.bodies[0].as_ref().unwrap();
        assert_eq!(stores_and_stack_addrs(f), (0, 0));
        // The indexed load now reads @ro itself, without the `stack` flag.
        let load = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::Load { ty: Type::I16, flags, .. } => Some(flags),
            _ => None,
        }).unwrap();
        assert!(!load.contains(MemFlags::STACK) && load.contains(MemFlags::ALIGNED));
        let orig = forge_ir::parse::parse_module(PIECEWISE).unwrap();
        let func = forge_ir::FuncId::new(0);
        for i in [0i64, 2, 7, 14] {
            let args = [forge_interp::Val::i64(i)];
            let want = forge_interp::run_outcome(&orig, func, &args, 1000);
            assert!(want.result.is_ok());
            forge_interp::check_refines(&want, &forge_interp::run_outcome(&module, func, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn piecewise_copy_needs_pieces_in_place_from_one_read_only_object() {
        // A piece taken from another offset of the data than where it lands.
        let shifted = PIECEWISE.replace("t1 = load.i64 notrap g+8", "t1 = load.i64 notrap g");
        assert!(!const_copies_of(&shifted).1);
        // Writable data can change between the copy and the read.
        let writable = PIECEWISE.replace("local rodata", "local data");
        assert!(!const_copies_of(&writable).1);
        // A later store of anything else into the slot.
        let other = PIECEWISE.replace("  s2 = stack_addr ss0\n", "  s2 = stack_addr ss0\n  store notrap stack i, s2\n");
        assert!(!const_copies_of(&other).1);
        // The slot does not fit in the data from the piece's base.
        let short = PIECEWISE.replace("\"0123456789abcdef\"", "\"0123456789abcde\"");
        assert!(!const_copies_of(&short).1);
        // A float piece.
        let float = PIECEWISE.replace("t1 = load.i64 notrap g+8", "t1 = load.f64 notrap g+8");
        assert!(!const_copies_of(&float).1);
    }

    #[test]
    fn overflowing_derived_offsets_stay_unknown_instead_of_panicking() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0+8
  max = iconst.i64 9223372036854775807
  q = iadd p, max
  return q
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
    }

    #[test]
    fn overflowing_load_offsets_mark_the_slot_unknown() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  max7 = iconst.i64 9223372036854775800
  q = iadd p, max7
  v = load.i64 notrap q+8
  return v
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
    }

    #[test]
    fn overflowing_store_offsets_mark_the_slot_unknown() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64) export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  max7 = iconst.i64 9223372036854775800
  q = iadd p, max7
  store x, q+8
  return
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
    }

    #[test]
    fn writer_ranges_near_i64_max_do_not_overflow() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  max = iconst.i64 9223372036854775807
  q = iadd p, max
  c = iconst.i64 7
  store c, q
  v = load.i64 notrap q
  return v
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. })));
    }

    #[test]
    fn negative_pointer_offsets_are_sign_extended_on_32_bit_addresses() {
        // `q = p - 8`, then `load q+16` reads `p+8`, where 42 was stored.
        let mut module = forge_ir::parse::parse_module(r#"
ptr32
func @f() -> i32 export {
  ss0 = slot 16 align 4
block0:
  p = stack_addr ss0
  c = iconst.i32 42
  store c, p+8
  k = iconst.i32 -8
  q = iadd p, k
  v = load.i32 notrap q+16
  return v
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. })));
        let ret = f.block_insts(f.entry_block().unwrap()).iter().rev().find(|&&i| matches!(f.inst(i), InstData::Return { .. })).copied().unwrap();
        let InstData::Return { args } = *f.inst(ret) else { unreachable!() };
        assert_eq!(f.iconst_value(f.list(args)[0]), Some(42));
    }
}
