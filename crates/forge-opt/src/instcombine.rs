//! Instruction combining: constant folding, algebraic identities,
//! canonicalization and strength reduction.
//!
//! Visits blocks in reverse post-order (definitions before uses, except
//! loop-carried block params) and rewrites each instruction until it is
//! stable. New instructions are inserted right before the one being
//! simplified. Float identities are limited to bit-exact ones (none beyond
//! constant folding): NaN payloads are preserved exactly.

use forge_ir::*;
use smallvec::SmallVec;

use crate::fold;
use crate::magic::{self, UMagic};
use crate::util::*;
use crate::PassCtx;

enum Act {
    Keep,
    /// Replace the (single) result with this value and delete.
    Replace(Value),
    /// Replace both results (overflow ops) and delete.
    Replace2(Value, Value),
    /// Delete an instruction without results.
    Delete,
    /// Replace the instruction data (results unchanged) and retry.
    Rewrite(InstData),
    /// Replace the data of an instruction this one alone reads, through a
    /// chain of single uses (results unchanged), and retry this one.
    RewriteOperand(Inst, InstData),
}

struct Cx<'a> {
    f: &'a mut Function,
    out: &'a mut Vec<Inst>,
    decls: &'a ModuleDecls,
    /// `memcmp` calls whose result is only compared with zero for (in)equality.
    memcmp_eq: &'a [Inst],
    /// `memcmp` calls whose result is only compared with zero (any order).
    memcmp_sign: &'a [Inst],
    uses: &'a mut [u32],
}

impl Cx<'_> {
    fn konst(&mut self, ty: Type, bits: u128) -> Option<Value> {
        let (i, v) = make_const(self.f, ty, bits)?;
        self.out.push(i);
        Some(v)
    }
    fn vkonst(&mut self, bits: u128) -> Value {
        let (i, v) = make_vconst(self.f, bits);
        self.out.push(i);
        v
    }
    fn vc(&self, v: Value) -> Option<u128> {
        vconst_of(self.f, v)
    }
    fn ins(&mut self, d: InstData, ty: Type) -> Value {
        let (i, v) = make1(self.f, d, ty);
        count_new_uses(self.f, self.uses, i);
        self.out.push(i);
        v
    }
    fn bin(&mut self, op: BinaryOp, a: Value, b: Value) -> Value {
        let ty = self.f.value_type(a);
        self.ins(InstData::Binary { op, args: [a, b] }, ty)
    }
    fn bin_imm(&mut self, op: BinaryOp, a: Value, imm: u128) -> Option<Value> {
        let ty = self.f.value_type(a);
        let c = self.konst(ty, mask(ty, imm))?;
        Some(self.bin(op, a, c))
    }
    fn ty(&self, v: Value) -> Type {
        self.f.value_type(v)
    }
    fn ic(&self, v: Value) -> Option<u128> {
        iconst_of(self.f, v).map(|(_, b)| b)
    }
    fn def(&self, v: Value) -> Option<InstData> {
        self.f.value_inst_data(v).copied()
    }
    fn single_use(&self, v: Value) -> bool {
        self.uses.get(self.f.resolve(v).index()) == Some(&1)
    }
}

// Track an upper bound on uses during the walk, which detaches the block
// being rewritten. Removed uses may be counted until the next pass.
fn count_new_uses(f: &Function, uses: &mut [u32], inst: Inst) {
    f.for_each_arg(inst, |v| {
        if let Some(n) = uses.get_mut(f.resolve(v).index()) {
            *n = n.saturating_add(1);
        }
    });
}

fn replace_uses(f: &mut Function, uses: &mut [u32], from: Value, to: Value) {
    let n = uses[from.index()];
    if let Some(to_uses) = uses.get_mut(f.resolve(to).index()) {
        *to_uses = to_uses.saturating_add(n);
    }
    f.replace_uses(from, to);
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // First, so that the folds below see the value behind a redundant mask.
    let stripped = crate::boolmask::strip(f);
    combine_inner(f, cx.decls, true) | stripped
}

#[derive(Default)]
struct CombineScratch {
    out: Vec<Inst>,
    uses: Vec<u32>,
    memcmp_eq: Vec<Inst>,
    memcmp_sign: Vec<Inst>,
    memcmp_calls: Vec<(Value, Inst, bool)>,
}

thread_local! {
    static COMBINE_SCRATCH: std::cell::RefCell<CombineScratch> = std::cell::RefCell::new(CombineScratch::default());
}

pub fn combine(f: &mut Function, decls: &ModuleDecls) -> bool {
    combine_inner(f, decls, false)
}

fn combine_inner(f: &mut Function, decls: &ModuleDecls, run_vecload: bool) -> bool {
    let mut sc = COMBINE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let memcmp_id = decls.func_by_name("memcmp");
    let threeway = crate::options().threeway_fold;
    let entry = f.entry_block();
    let mut changed = false;

    // Single fused scan: count uses AND detect whether `vecload::run`,
    // `vecload::join_words`, `fold_ord_params`, `simplify_remainder_tests`, or
    // `memcmp` eq-only analysis could apply. On >95% of calls none of the
    // pre-passes apply, eliminating 3 full-function walks.
    let mut resolved = crate::util::pipe_operands_resolved(f);
    let mut has_v128_cand = false;
    let mut has_bor64 = false;
    let mut has_rem = false;
    let mut has_non_entry_int_param = false;
    let mut has_float_bitcast = false;
    let has_call_indirect = std::cell::Cell::new(false);
    // A symbol's address is passed to a block parameter.
    let has_symbol_edge = std::cell::Cell::new(false);

    let scan_uses = |f: &Function,
                     sc: &mut CombineScratch,
                     resolved: bool,
                     check_pre: bool,
                     has_v128_cand: &mut bool,
                     has_bor64: &mut bool,
                     has_rem: &mut bool,
                     has_non_entry_int_param: &mut bool,
                     has_float_bitcast: &mut bool| {
        sc.uses.clear();
        sc.uses.resize(f.values.len(), 0);
        sc.memcmp_eq.clear();
        sc.memcmp_sign.clear();
        sc.memcmp_calls.clear();
        macro_rules! bump {
            ($v:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                sc.uses[v.index()] += 1;
            }};
        }
        macro_rules! bump_edge {
            ($v:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                sc.uses[v.index()] += 1;
                if check_pre && !has_symbol_edge.get() && matches!(f.value_inst_data(v), Some(InstData::SymbolAddr { .. })) {
                    has_symbol_edge.set(true);
                }
            }};
        }
        for &b in &f.layout {
            if check_pre && threeway && !*has_non_entry_int_param && Some(b) != entry {
                *has_non_entry_int_param = f.block_params(b).iter().any(|&p| f.value_type(p).is_int());
            }
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart => {}
                    InstData::Unary { op, ty, arg } => {
                        if check_pre && op == UnaryOp::Bitcast && matches!(ty, Type::F32 | Type::F64) {
                            *has_float_bitcast = true;
                        }
                        if check_pre && run_vecload && op == UnaryOp::Bitcast && ty == Type::V128 {
                            *has_v128_cand = true;
                        }
                        bump!(arg);
                    }
                    InstData::Splat { arg, .. } => bump!(arg),
                    InstData::Load { ty, addr, .. } => {
                        if check_pre && run_vecload && ty == Type::V128 {
                            *has_v128_cand = true;
                        }
                        bump!(addr);
                    }
                    InstData::AtomicLoad { addr, .. } => bump!(addr),
                    InstData::Binary { op, args: [a, b2] } => {
                        if matches!(op, BinaryOp::Urem | BinaryOp::Srem) {
                            *has_rem = true;
                        } else if check_pre && run_vecload && op == BinaryOp::Bor && !*has_bor64 && f.value_type(a) == Type::I64 {
                            *has_bor64 = true;
                        }
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        bump!(cond);
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::InsertLane { shape, args: [a, b2], .. } => {
                        if check_pre && run_vecload && matches!(shape, VecShape::I32x4 | VecShape::I64x2) {
                            *has_v128_cand = true;
                        }
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Call { callee, args } => {
                        for &v in f.list(args) {
                            bump!(v);
                        }
                        if memcmp_id == Some(callee) && f.num_results(i) == 1 {
                            sc.memcmp_calls.push((f.first_result(i), i, true));
                        }
                    }
                    InstData::CallIndirect { callee, args, .. } => {
                        has_call_indirect.set(true);
                        bump!(callee);
                        for &v in f.list(args) {
                            bump!(v);
                        }
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        bump!(cond);
                        for &v in f.list(then_dest.args) {
                            bump_edge!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Switch { arg, table } => {
                        bump!(arg);
                        let t = &f.switches[table.index()];
                        for dest in t.cases.iter().map(|(_, dest)| dest).chain([&t.default]) {
                            for &v in f.list(dest.args) {
                                bump_edge!(v);
                            }
                        }
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        for &v in f.list(normal.args) {
                            bump_edge!(v);
                        }
                        for &v in f.list(unwind.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Return { args } => {
                        for &v in f.list(args) {
                            bump!(v);
                        }
                    }
                    _ => {
                        f.for_each_arg(i, |v| bump!(v));
                    }
                }
            }
        }
    };

    scan_uses(
        f,
        &mut sc,
        resolved,
        true,
        &mut has_v128_cand,
        &mut has_bor64,
        &mut has_rem,
        &mut has_non_entry_int_param,
        &mut has_float_bitcast,
    );
    let mut pre_changed = false;
    if has_v128_cand && crate::vecload::run(f) {
        pre_changed = true;
    }
    if has_bor64 && crate::vecload::join_words(f) {
        pre_changed = true;
    }
    if has_float_bitcast && narrow_float_loads(f) {
        pre_changed = true;
    }
    if has_non_entry_int_param && fold_ord_params(f) {
        pre_changed = true;
    }
    // A vtable or a callee known through a join: only looked for where an
    // indirect call is left, or a join may be given one address.
    if (has_call_indirect.get() || has_symbol_edge.get()) && crate::options().devirt && crate::devirt::run(f, decls) {
        pre_changed = true;
    }
    if pre_changed {
        changed = true;
        resolved = false;
        has_rem = false;
    }

    let ana = if f.layout.len() > 1 { Some(crate::util::analyses_rpo(f)) } else { None };
    let single_block = if f.layout.len() == 1 { [f.layout[0]] } else { [Block::INVALID] };
    let order: &[Block] = match &ana {
        Some(a) => a.rpo(),
        None if f.layout.len() == 1 => &single_block,
        None => &[],
    };
    if order.len() != f.layout.len() {
        // Unreachable blocks are dropped so every remaining use is visited
        // after its definition (RPO) and gets resolved below.
        let mut keep = BitSet::new(f.blocks.len());
        for b in order {
            keep.insert(b.index());
        }
        f.layout.retain(|b| keep.contains(b.index()));
        crate::util::pipe_fast_mark_cfg_dirty();
        changed = true;
        pre_changed = true;
    }
    if pre_changed {
        let (mut d1, mut d2, mut d3, mut d4) = (false, false, false, false);
        scan_uses(f, &mut sc, resolved, false, &mut d1, &mut d2, &mut has_rem, &mut d3, &mut d4);
    }
    if has_rem && simplify_remainder_tests(f) {
        changed = true;
        let (mut d1, mut d2, mut d3, mut d4, mut d5) = (false, false, false, false, false);
        scan_uses(f, &mut sc, false, false, &mut d1, &mut d2, &mut d3, &mut d4, &mut d5);
    }
    if !sc.memcmp_calls.is_empty() {
        finish_memcmp_use_sets(f, &mut sc.memcmp_calls, &mut sc.memcmp_eq, &mut sc.memcmp_sign);
    }
    // Operands only need resolving once something has been replaced (passes
    // leave no aliased operands behind).
    let mut alias_bloom = 0u64;
    let CombineScratch { mut out, mut uses, memcmp_eq, memcmp_sign, memcmp_calls } = sc;
    for &b in order {
        let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut dirty_out = false;
        out.clear();
        for (idx, &inst) in old.iter().enumerate() {
            if alias_bloom != 0 {
                resolve_args_bloom(f, inst, alias_bloom);
            }
            // Fast skip for instruction kinds `simplify` never transforms.
            let skip = match *f.inst(inst) {
                InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart
                | InstData::Jump { .. }
                | InstData::Return { .. }
                | InstData::Invoke { .. } => true,
                InstData::Iconst { ty, imm } => {
                    matches!(ty, Type::I64 | Type::I128) || (imm >= 0 && (imm as u64) <= ty.mask())
                }
                InstData::Load { addr, .. } => {
                    let a = if resolved { addr } else { f.resolve(addr) };
                    !matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::SymbolAddr { .. }
                                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                                | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. }
                        )
                    )
                }
                InstData::Store { addr, .. } => {
                    let a = if resolved { addr } else { f.resolve(addr) };
                    !matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::Binary { op: BinaryOp::Iadd, .. }
                                | InstData::Unary { op: UnaryOp::NonNull, .. }
                        )
                    )
                }
                _ => false,
            };
            if skip {
                if dirty_out {
                    out.push(inst);
                }
                continue;
            }
            let mut iters = 0;
            loop {
                let prev_len = out.len();
                let act = {
                    let mut c = Cx { f, out: &mut out, decls, memcmp_eq: &memcmp_eq, memcmp_sign: &memcmp_sign, uses: &mut uses };
                    simplify(&mut c, inst)
                };
                if !dirty_out && (out.len() != prev_len || !matches!(act, Act::Keep)) {
                    dirty_out = true;
                    let added = out.len();
                    out.reserve(old.len().saturating_sub(idx) + idx);
                    out.resize(idx + added, Inst::INVALID);
                    out.copy_within(0..added, idx);
                    out[..idx].copy_from_slice(&old[..idx]);
                }
                match act {
                    Act::Keep => {
                        if dirty_out {
                            out.push(inst);
                        }
                        break;
                    }
                    Act::Replace(v) => {
                        let r = f.first_result(inst);
                        replace_uses(f, &mut uses, r, v);
                        alias_bloom |= 1u64 << (r.0 & 63);
                        changed = true;
                        break;
                    }
                    Act::Replace2(a, b2) => {
                        let (r0, r1) = (f.result(inst, 0), f.result(inst, 1));
                        replace_uses(f, &mut uses, r0, a);
                        replace_uses(f, &mut uses, r1, b2);
                        alias_bloom |= (1u64 << (r0.0 & 63)) | (1u64 << (r1.0 & 63));
                        changed = true;
                        break;
                    }
                    Act::Delete => {
                        changed = true;
                        break;
                    }
                    Act::Rewrite(d) => {
                        if d.is_terminator() {
                            crate::util::pipe_fast_mark_cfg_dirty();
                        }
                        f.insts[inst.index()] = d;
                        count_new_uses(f, &mut uses, inst);
                        changed = true;
                        iters += 1;
                        if iters >= 8 {
                            out.push(inst);
                            break;
                        }
                    }
                    Act::RewriteOperand(i, d) => {
                        f.insts[i.index()] = d;
                        count_new_uses(f, &mut uses, i);
                        changed = true;
                        iters += 1;
                        if iters >= 8 {
                            out.push(inst);
                            break;
                        }
                    }
                }
            }
        }
        if dirty_out {
            old.clear();
            f.blocks[b.index()].insts = std::mem::replace(&mut out, old);
        } else {
            f.blocks[b.index()].insts = old;
        }
    }
    if out.capacity() > 1 << 16 {
        // Drop oversized scratch capacity instead of retaining it in TLS.
        #[allow(clippy::new_instead_of_clear)]
        {
            out = Vec::new();
        }
    }
    if uses.capacity() <= 1 << 16
        && memcmp_eq.capacity() <= 1 << 16
        && memcmp_sign.capacity() <= 1 << 16
        && memcmp_calls.capacity() <= 1 << 16
    {
        let _ = COMBINE_SCRATCH.try_with(|s| *s.borrow_mut() = CombineScratch { out, uses, memcmp_eq, memcmp_sign, memcmp_calls });
    }
    changed
}

/// Replaces integer loads whose values are bitcast to floats (directly, or
/// as 32-bit halves extracted from a 64-bit load) with typed float loads at
/// the original load's exact program point. Eliminates int->FP domain
/// crossings (`movd`/`shr`), lets x86-64 fold loads into `ucomiss`/`addss`,
/// and exposes contiguous `load.f32` streams to SLP vectorization.
fn narrow_float_loads(f: &mut Function) -> bool {
    // Zero-allocation fast gate: skip building `users` unless at least one
    // float `bitcast` reads a non-volatile integer load (directly or via a
    // 32-bit half extract from `load.i64`).
    let has_cand = f.layout.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| {
            let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *f.inst(i) else { return false };
            if !matches!(ty, Type::F32 | Type::F64) {
                return false;
            }
            let a = f.resolve(arg);
            match f.value_inst_data(a) {
                Some(InstData::Load { ty: lt, flags, .. })
                    if !flags.contains(MemFlags::VOLATILE) && lt.bytes() == ty.bytes() => true,
                Some(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: t_arg }) if ty == Type::F32 => {
                    let ta = f.resolve(*t_arg);
                    match f.value_inst_data(ta) {
                        Some(InstData::Load { ty: Type::I64, flags, .. }) if !flags.contains(MemFlags::VOLATILE) => true,
                        Some(InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [la, sh] })
                            if iconst_of(f, *sh).map(|(_, k)| k) == Some(32) =>
                        {
                            matches!(
                                f.value_inst_data(f.resolve(*la)),
                                Some(InstData::Load { ty: Type::I64, flags, .. }) if !flags.contains(MemFlags::VOLATILE)
                            )
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        })
    });
    if !has_cand {
        return false;
    }
    let mut users: Vec<SmallVec<[Inst; 4]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| users[f.resolve(v).index()].push(i));
        }
    }
    let mut inserts: Vec<(Block, usize, SmallVec<[Inst; 2]>)> = Vec::new();
    let mut removed = BitSet::new(f.insts.len());

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.blocks[b.index()].insts.len();
        for pos in 0..n {
            let ld = f.blocks[b.index()].insts[pos];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(ld) else { continue };
            if flags.contains(MemFlags::VOLATILE) || !matches!(ty, Type::I32 | Type::I64) {
                continue;
            }
            let ld_val = f.first_result(ld);
            if users[ld_val.index()].is_empty() {
                continue;
            }
            let addr = f.resolve(addr);
            let nflags = flags.without(MemFlags::BOOL);

            // Case A: same-width `load.i32 -> bitcast.f32` or `load.i64 -> bitcast.f64`.
            let fty = if ty == Type::I32 { Type::F32 } else { Type::F64 };
            let mut bitcasts: SmallVec<[Inst; 4]> = SmallVec::new();
            let mut has_store = false;
            let mut other = false;
            for &u in &users[ld_val.index()] {
                match *f.inst(u) {
                    InstData::Unary { op: UnaryOp::Bitcast, ty: t, .. } if t == fty => bitcasts.push(u),
                    InstData::Store { value, addr: sa, .. } if f.resolve(value) == ld_val && f.resolve(sa) != ld_val => {
                        has_store = true;
                    }
                    _ => {
                        other = true;
                        break;
                    }
                }
            }
            if !other && !bitcasts.is_empty() {
                let (ni, nv) = make1(f, InstData::Load { ty: fty, flags: nflags, addr, offset }, fty);
                f.copy_loc(ld, ni);
                let mut batch = SmallVec::new();
                batch.push(ni);
                inserts.push((b, pos + 1, batch));
                for u in bitcasts {
                    f.replace_uses(f.first_result(u), nv);
                    removed.insert(u.index());
                }
                if !has_store {
                    removed.insert(ld.index());
                }
                continue;
            }

            // Case B: `load.i64` unpacked into 32-bit halves where at least one
            // half is bitcast to `f32` (little-endian: low half at `offset`,
            // high half at `offset + 4`).
            if ty != Type::I64 {
                continue;
            }
            let Some(hi_off) = offset.checked_add(4) else { continue };
            let mut lo_truncs: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_shifts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut has_store = false;
            let mut ok = true;
            for &u in &users[ld_val.index()] {
                match *f.inst(u) {
                    InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, .. } => lo_truncs.push(u),
                    InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [a, s] }
                        if f.resolve(a) == ld_val && iconst_of(f, s).map(|(_, k)| k) == Some(32) =>
                    {
                        hi_shifts.push(u);
                    }
                    InstData::Store { value, addr: sa, .. } if f.resolve(value) == ld_val && f.resolve(sa) != ld_val => {
                        has_store = true;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || (lo_truncs.is_empty() && hi_shifts.is_empty()) {
                continue;
            }

            let mut lo_bitcasts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut lo_has_int = false;
            for &t in &lo_truncs {
                for &u in &users[f.first_result(t).index()] {
                    if matches!(*f.inst(u), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F32, .. }) {
                        lo_bitcasts.push(u);
                    } else {
                        lo_has_int = true;
                    }
                }
            }

            let mut hi_truncs: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_bitcasts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_has_int = false;
            let mut hi_ok = true;
            for &s in &hi_shifts {
                for &tu in &users[f.first_result(s).index()] {
                    if matches!(*f.inst(tu), InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, .. }) {
                        hi_truncs.push(tu);
                    } else {
                        hi_ok = false;
                        break;
                    }
                }
                if !hi_ok {
                    break;
                }
            }
            if !hi_ok {
                continue;
            }
            for &t in &hi_truncs {
                for &u in &users[f.first_result(t).index()] {
                    if matches!(*f.inst(u), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F32, .. }) {
                        hi_bitcasts.push(u);
                    } else {
                        hi_has_int = true;
                    }
                }
            }

            if (lo_bitcasts.is_empty() && hi_bitcasts.is_empty())
                || (lo_has_int && !lo_bitcasts.is_empty())
                || (hi_has_int && !hi_bitcasts.is_empty())
            {
                continue;
            }

            let mut batch: SmallVec<[Inst; 2]> = SmallVec::new();
            if !lo_bitcasts.is_empty() {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::F32, flags: nflags, addr, offset }, Type::F32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for u in lo_bitcasts {
                    f.replace_uses(f.first_result(u), nv);
                    removed.insert(u.index());
                }
                for t in lo_truncs {
                    removed.insert(t.index());
                }
            } else if !has_store && lo_has_int {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::I32, flags: nflags, addr, offset }, Type::I32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for t in lo_truncs {
                    f.replace_uses(f.first_result(t), nv);
                    removed.insert(t.index());
                }
            } else if !has_store {
                for t in lo_truncs {
                    removed.insert(t.index());
                }
            }

            if !hi_bitcasts.is_empty() {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::F32, flags: nflags, addr, offset: hi_off }, Type::F32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for u in hi_bitcasts {
                    f.replace_uses(f.first_result(u), nv);
                    removed.insert(u.index());
                }
                for t in hi_truncs {
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            } else if !has_store && hi_has_int {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::I32, flags: nflags, addr, offset: hi_off }, Type::I32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for t in hi_truncs {
                    f.replace_uses(f.first_result(t), nv);
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            } else if !has_store {
                for t in hi_truncs {
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            }

            if !batch.is_empty() {
                inserts.push((b, pos + 1, batch));
            }
            if !has_store {
                removed.insert(ld.index());
            }
        }
    }

    if inserts.is_empty() {
        return false;
    }
    inserts.sort_unstable_by_key(|(b, idx, _)| (*b, std::cmp::Reverse(*idx)));
    for (b, idx, batch) in inserts {
        f.blocks[b.index()].insts.splice(idx..idx, batch);
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !removed.contains(i.index()));
    }
    resolve_aliases(f);
    true
}

/// Most tests of one param that [`fold_ord_params`] turns into params of
/// their own (each an i8 param, against the one it removes).
const ORD_PARAM_TESTS: usize = 2;

/// A block param that only receives three-way comparisons (`Ordering`s,
/// see [`ord3`]) or constants, and is only tested against constants
/// (`icmp cc p, k` on either side, or `brif p`): each test moves to the
/// incoming edges, where it is a compare of that edge's operands or a
/// constant, and the param goes away.
///
/// ```text
/// a:  o1 = (x > y) - (x < y)            a:  t1 = x < y
///     brif (x != y), j(o1), b               brif (x != y), j(t1), b
/// b:  o2 = (z > w) - (z < w)     =>     b:  t2 = z < w
///     jump j(o2)                            jump j(t2)
/// j(o): n = o != 2  ; Option niche      j(t): n = 1
///       lt = o < 0                            lt = t
/// ```
/// Lexicographic `cmp` chains (tuples, derived `PartialOrd::lt`, sort
/// comparators) merge their `Ordering`s in a param before testing it,
/// often more than once (`partial_cmp`'s `None` niche, then the sign):
/// otherwise each way in materializes the `Ordering` (`cset`, `csinv`) and
/// the join sign-extends and compares it. Tests that agree on every edge
/// share a param; one decided the same way on every edge is a constant.
/// `jump_thread`'s `sink_ord_compares` only takes a param with one use.
fn fold_ord_params(f: &mut Function) -> bool {
    let entry = f.entry_block();
    // Fast pre-check: an ord3 param requires at least one non-entry block
    // with an integer param AND at least one incoming edge arg that is an
    // ord3 expression. This avoids building `incoming_edges` on >99% of functions.
    if !f.layout.iter().any(|&b| Some(b) != entry && f.block_params(b).iter().any(|&p| f.value_type(p).is_int())) {
        return false;
    }
    let mut has_ord_edge = false;
    'scan: for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            if has_ord_edge || Some(bc.block) == entry || bc.args.is_empty() {
                return;
            }
            for &a in f.list(bc.args) {
                if ord3(f, a, 0).is_some() {
                    has_ord_edge = true;
                    return;
                }
            }
        });
        if has_ord_edge {
            break 'scan;
        }
    }
    if !has_ord_edge {
        return false;
    }
    let mut incoming: Option<IncomingEdges> = None;
    let mut changed = false;
    // One param per round: a rewrite changes the uses the next one sees.
    for _ in 0..64 {
        let Some(found) = find_ord_param(f, entry, &mut incoming) else { break };
        let edges = &incoming.as_ref().unwrap()[found.block.index()];
        apply_ord_param(f, found, edges);
        changed = true;
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// A param for [`fold_ord_params`]: its block and index, the distinct
/// tests (each one's outcome on every incoming edge, a constant or the
/// compare of that edge's operands), and its uses with the test each makes.
struct OrdParam {
    block: Block,
    index: u16,
    tests: Vec<Vec<Result<bool, InstData>>>,
    uses: Vec<(Block, Inst, usize)>,
}

fn find_ord_param(f: &Function, entry: Option<Block>, incoming: &mut Option<IncomingEdges>) -> Option<OrdParam> {
    let mut cands: Vec<(Block, u16, Value)> = Vec::new();
    for &b in &f.layout {
        if Some(b) == entry || !f.block_params(b).iter().any(|&p| f.value_type(p).is_int()) {
            continue;
        }
        let edges = &incoming.get_or_insert_with(|| incoming_edges(f))[b.index()];
        if edges.is_empty() || edges.iter().any(|&(t, _)| matches!(f.inst(t), InstData::Invoke { .. })) {
            continue;
        }
        // Two switches sharing one SwitchRef share its edge argument lists;
        // inserting predecessor-local compares would violate SSA dominance.
        let shared_switch = edges.iter().enumerate().any(|(i, &(t1, _))| {
            let InstData::Switch { table: s1, .. } = *f.inst(t1) else { return false };
            edges[i + 1..].iter().any(|&(t2, _)| t2 != t1 && matches!(*f.inst(t2), InstData::Switch { table: s2, .. } if s2 == s1))
        });
        if shared_switch {
            continue;
        }
        for (pi, &p) in f.block_params(b).iter().enumerate() {
            let ty = f.value_type(p);
            if !ty.is_int() {
                continue;
            }
            let mut ord = false;
            let ok = edges.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi]);
                if f.value_type(a) != ty {
                    return false;
                }
                if iconst_of(f, a).is_some() {
                    return true;
                }
                let is_ord = ord3(f, a, 0).is_some();
                ord |= is_ord;
                is_ord
            });
            if ok && ord {
                cands.push((b, pi as u16, p));
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    // Uses of the candidates: (block, inst), each inst once.
    let mut slot = vec![usize::MAX; f.values.len()];
    for (n, &(_, _, p)) in cands.iter().enumerate() {
        slot[p.index()] = n;
    }
    let mut uses: Vec<Vec<(Block, Inst)>> = vec![Vec::new(); cands.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let n = slot[f.resolve(v).index()];
                if n != usize::MAX && uses[n].last() != Some(&(b, i)) {
                    uses[n].push((b, i));
                }
            });
        }
    }
    let edges_of = |b: Block| &incoming.as_ref().unwrap()[b.index()];
    'cand: for (n, &(b, pi, p)) in cands.iter().enumerate() {
        let ty = f.value_type(p);
        let mut asked: Vec<(IntCC, u128)> = Vec::new();
        let mut which: Vec<usize> = Vec::new();
        for &(_, i) in &uses[n] {
            let test = match *f.inst(i) {
                InstData::Icmp { cc, args: [l, r] } => {
                    let (l, r) = (f.resolve(l), f.resolve(r));
                    match (l == p, r == p) {
                        (true, false) => (cc, iconst_of(f, r).map(|c| c.1)),
                        (false, true) => (cc.swap(), iconst_of(f, l).map(|c| c.1)),
                        _ => continue 'cand,
                    }
                }
                // `brif p` tests the whole value against zero.
                InstData::Brif { cond, then_dest, else_dest }
                    if f.resolve(cond) == p
                        && !f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&a| f.resolve(a) == p) =>
                {
                    (IntCC::Ne, Some(0))
                }
                _ => continue 'cand,
            };
            let (cc, Some(k)) = test else { continue 'cand };
            let at = asked.iter().position(|&t| t == (cc, k)).unwrap_or_else(|| {
                asked.push((cc, k));
                asked.len() - 1
            });
            which.push(at);
        }
        if asked.is_empty() {
            continue;
        }
        // Each test's outcome on every edge.
        let mut outcomes: Vec<Vec<Result<bool, InstData>>> = Vec::with_capacity(asked.len());
        for &(cc, k) in &asked {
            let test = |v: u128| fold::icmp(cc, ty, v, k);
            let mut out = Vec::new();
            for &(t, e) in edges_of(b) {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                let r = match iconst_of(f, a) {
                    Some((_, c)) => Ok(test(c)),
                    None => match ord_test(f, a, test) {
                        Some(r) => r,
                        None => continue 'cand,
                    },
                };
                out.push(r);
            }
            outcomes.push(out);
        }
        // Tests with the same outcomes everywhere share a param.
        let mut tests: Vec<Vec<Result<bool, InstData>>> = Vec::new();
        let mut merged = vec![0; asked.len()];
        for (t, out) in outcomes.into_iter().enumerate() {
            merged[t] = tests.iter().position(|o| *o == out).unwrap_or_else(|| {
                tests.push(out);
                tests.len() - 1
            });
        }
        let params = tests.iter().filter(|o| ord_outcome_const(o).is_none()).count();
        if params > ORD_PARAM_TESTS || f.block_params(b).len() + params > u16::MAX as usize {
            continue;
        }
        let uses = uses[n].iter().zip(&which).map(|(&(ub, i), &t)| (ub, i, merged[t])).collect();
        return Some(OrdParam { block: b, index: pi, tests, uses });
    }
    None
}

/// The value of a test that every edge decides the same way.
fn ord_outcome_const(o: &[Result<bool, InstData>]) -> Option<bool> {
    let Ok(first) = *o.first()? else { return None };
    o.iter().all(|r| *r == Ok(first)).then_some(first)
}

fn apply_ord_param(f: &mut Function, found: OrdParam, edges: &[(Inst, u32)]) {
    let OrdParam { block: b, index: pi, tests, uses } = found;
    // A new param for each test that is not a constant.
    let news: Vec<Result<Value, bool>> = tests
        .iter()
        .map(|o| match ord_outcome_const(o) {
            Some(c) => Err(c),
            None => Ok(f.append_block_param(b, Type::I8)),
        })
        .collect();
    for (ei, &(t, e)) in edges.iter().enumerate() {
        let pred = f.layout.iter().copied().find(|&pb| f.terminator(pb) == Some(t)).unwrap();
        let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (o, n) in tests.iter().zip(&news) {
            if n.is_err() {
                continue;
            }
            let (i, v) = match o[ei] {
                Ok(c) => make_const(f, Type::I8, c as u128).unwrap(),
                Err(d) => make1(f, d, Type::I8),
            };
            insts.push(i);
            vals.push(v);
        }
        let at = f.blocks[pred.index()].insts.len() - 1;
        f.blocks[pred.index()].insts.splice(at..at, insts);
        append_edge_args(f, t, e as usize, &vals);
    }
    for (ub, i, t) in uses {
        let pos = f.block_insts(ub).iter().position(|&x| x == i).unwrap();
        let v = match news[t] {
            Ok(np) => np,
            Err(c) => {
                let (ci, cv) = make_const(f, Type::I8, c as u128).unwrap();
                f.blocks[ub.index()].insts.insert(pos, ci);
                cv
            }
        };
        if let InstData::Brif { cond, .. } = f.inst_mut(i) {
            *cond = v;
        } else {
            let old = f.first_result(i);
            f.replace_uses(old, v);
            f.blocks[ub.index()].insts.retain(|&x| x != i);
        }
    }
    let mut keep = vec![true; f.block_params(b).len()];
    keep[pi as usize] = false;
    remove_block_params(f, b, &keep, edges);
}

/// Fold tests that depend on the remainder before strength reduction
/// expands it into a quotient, multiply and subtract.
/// Leave direct truth tests alone: folding them before if-conversion changed
/// loop schedules and regressed cycles despite reducing instruction counts.
fn simplify_remainder_tests(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[idx];
            let InstData::Icmp { cc, args: [a, rhs] } = *f.inst(i) else {
                idx += 1;
                continue;
            };
            if cc.is_signed() {
                idx += 1;
                continue;
            }
            let (cc, tested, bound) = if let Some((_, k)) = iconst_of(f, rhs) {
                (cc, a, k)
            } else if let Some((_, k)) = iconst_of(f, a) {
                (cc.swap(), rhs, k)
            } else {
                idx += 1;
                continue;
            };
            if bound != 0
                && let Some(t) = remainder_bound_test(f, cc, tested, bound)
            {
                f.insts[i.index()] = InstData::Iconst { ty: Type::I8, imm: i64::from(t) };
                changed = true;
                idx += 1;
                continue;
            }
            // Signed and unsigned power-of-two divisors divide the input
            // exactly when its low bits are zero.
            if bound == 0
                && matches!(cc, IntCC::Eq | IntCC::Ne)
                && let Some(&InstData::Binary { op: op @ (BinaryOp::Srem | BinaryOp::Urem), args: [x, d] }) = f.value_inst_data(tested)
                && let Some((ty, k)) = iconst_of(f, d)
                && ty.bits() <= 64
            {
                let divisor = if op == BinaryOp::Srem { sext(ty, k).unsigned_abs() } else { k };
                if divisor.is_power_of_two()
                    && let Some((ki, kv)) = make_const(f, ty, divisor - 1)
                {
                    let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, kv] }, ty);
                    f.blocks[b.index()].insts.splice(idx..idx, [ki, mi]);
                    match &mut f.insts[i.index()] {
                        InstData::Icmp { args, .. } => {
                            for v in args { if *v == tested { *v = mv; } }
                        }
                        _ => unreachable!(),
                    }
                    changed = true;
                    idx += 3;
                    continue;
                }
            }
            idx += 1;
        }
    }
    changed
}

/// An unsigned remainder by a nonzero constant is below the divisor.
/// This range survives zero extension (common for narrow Rust indices).
fn remainder_bound_test(f: &Function, cc: IntCC, mut rem: Value, k: u128) -> Option<bool> {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(rem) else { break };
        rem = arg;
    }
    let &InstData::Binary { op: BinaryOp::Urem, args: [_, d] } = f.value_inst_data(rem)? else { return None };
    let max = iconst_of(f, d)?.1.checked_sub(1)?;
    icmp_unsigned_limit(cc, max, k)
}

fn icmp_unsigned_limit(cc: IntCC, max: u128, k: u128) -> Option<bool> {
    match cc {
        IntCC::Ult | IntCC::Ne if max < k => Some(true),
        IntCC::Uge | IntCC::Eq if max < k => Some(false),
        IntCC::Ule if max <= k => Some(true),
        IntCC::Ugt if max <= k => Some(false),
        _ => None,
    }
}

fn is_bool(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Icmp { .. } | InstData::Fcmp { .. }))
        || (f.value_type(v) == Type::I8 && umax_of(f, v, 0) <= 1)
}

/// The bits of `v` that may be set.
fn possible_bits(f: &Function, v: Value, depth: u32) -> u128 {
    let ty = f.value_type(v);
    let full = mask(ty, u128::MAX);
    if !ty.is_int() {
        return u128::MAX;
    }
    if depth > 4 {
        return full;
    }
    let from_umax = |f: &Function| {
        let um = umax_of(f, v, depth);
        if um == 0 { 0 } else { (u128::MAX >> um.leading_zeros()) & full }
    };
    let Some(d) = f.value_inst_data(v) else { return full };
    match *d {
        InstData::Iconst { .. } => iconst_of(f, v).unwrap().1,
        InstData::Binary { op, args: [a, b] } => match op {
            BinaryOp::Band => possible_bits(f, a, depth + 1) & possible_bits(f, b, depth + 1),
            BinaryOp::Bor | BinaryOp::Bxor => possible_bits(f, a, depth + 1) | possible_bits(f, b, depth + 1),
            BinaryOp::Ishl => match iconst_of(f, b) {
                Some((_, s)) if s < ty.bits() as u128 => (possible_bits(f, a, depth + 1) << s) & full,
                _ => full,
            },
            BinaryOp::Ushr => match iconst_of(f, b) {
                Some((_, s)) if s < ty.bits() as u128 => possible_bits(f, a, depth + 1) >> s,
                _ => from_umax(f),
            },
            _ => from_umax(f),
        },
        // Extensions and truncations keep the bits of their operand (a
        // field masked when it was packed, read back through a narrower or
        // wider type).
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => possible_bits(f, arg, depth + 1) & full,
        // The bits above the operand are copies of its sign bit.
        InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
            let from = mask(f.value_type(arg), u128::MAX);
            let p = possible_bits(f, arg, depth + 1) & from;
            if p & (from ^ (from >> 1)) == 0 { p } else { p | (full & !from) }
        }
        InstData::Select { args: [a, b], .. } => (possible_bits(f, a, depth + 1) | possible_bits(f, b, depth + 1)) & full,
        _ => from_umax(f),
    }
}

/// What can stand for a value where only some of its bits are read.
enum Demanded {
    /// Nothing simpler than the value itself.
    Same,
    Val(Value),
    Const(u128),
}

/// A value or constant that agrees with `v` on the bits of `want`, found
/// by leaving out the `or`, `xor` and `and` operands that cannot change
/// those bits.
fn demanded(f: &Function, v: Value, want: u128, depth: u32) -> Demanded {
    let v = f.resolve(v);
    if let Some((_, k)) = iconst_of(f, v) {
        return Demanded::Const(k);
    }
    if !f.value_type(v).is_int() || depth > 6 {
        return Demanded::Same;
    }
    if possible_bits(f, v, 0) & want == 0 {
        return Demanded::Const(0);
    }
    let through = |x: Value| match demanded(f, x, want, depth + 1) {
        Demanded::Same => Demanded::Val(f.resolve(x)),
        d => d,
    };
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] })
            if possible_bits(f, x, 0) & possible_bits(f, y, 0) == 0 =>
        {
            if possible_bits(f, x, 0) & want == 0 {
                through(y)
            } else if possible_bits(f, y, 0) & want == 0 {
                through(x)
            } else {
                Demanded::Same
            }
        }
        Some(&InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] }) => {
            if possible_bits(f, x, 0) & want == 0 {
                through(y)
            } else if possible_bits(f, y, 0) & want == 0 {
                through(x)
            } else {
                Demanded::Same
            }
        }
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => {
            let keeps = |m: Value| iconst_of(f, m).is_some_and(|(_, k)| k & want == want);
            if keeps(y) {
                through(x)
            } else if keeps(x) {
                through(y)
            } else {
                Demanded::Same
            }
        }
        _ => Demanded::Same,
    }
}

/// A value that agrees with `v` on the bits of `want`, rebuilt without
/// the `xor`, `or` and `and` constants that cannot change those bits
/// anywhere in the tree of bit operations (`and`, `or`, `xor`, `not`)
/// that only feeds the bits read. `!(x ^ k) & m` is `!x & m` when `k`
/// has no bit of `m`: the SWAR test of a byte, `(c ^ b) - 0x01.. & !(c
/// ^ b) & 0x80..`, whose tested byte has its top bit clear. `None` when
/// nothing is left out. Only single-use nodes are rebuilt.
fn narrow_demanded(c: &mut Cx, v: Value, want: u128, depth: u32) -> Option<Value> {
    let v = c.f.resolve(v);
    if depth > 8 || !c.f.value_type(v).is_int() {
        return None;
    }
    let d = c.def(v)?;
    // An operand that leaves the wanted bits as they are: no new node.
    if let InstData::Binary { op: op @ (BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Band), args: [x, y] } = d
        && let Some(k) = c.ic(y)
    {
        let skip = match op {
            BinaryOp::Band => k & want == want,
            _ => k & want == 0,
        };
        if skip {
            let x = c.f.resolve(x);
            return Some(narrow_demanded(c, x, want, depth + 1).unwrap_or(x));
        }
    }
    if !c.single_use(v) {
        return None;
    }
    match d {
        InstData::Binary { op: op @ (BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Band), args: [x, y] } => {
            // For `band`, narrow `x` using `y`'s known-zero bits first, then
            // compute `y`'s demand from the *narrowed* `x` so both sides
            // never drop the same zeroing mask simultaneously.
            let wx = if op == BinaryOp::Band { want & possible_bits(c.f, y, 0) } else { want };
            let nx = narrow_demanded(c, x, wx, depth + 1);
            let x_after = nx.unwrap_or(x);
            let wy = if op == BinaryOp::Band { want & possible_bits(c.f, x_after, 0) } else { want };
            let ny = narrow_demanded(c, y, wy, depth + 1);
            if nx.is_none() && ny.is_none() {
                return None;
            }
            Some(c.bin(op, x_after, ny.unwrap_or(y)))
        }
        InstData::Unary { op: UnaryOp::Bnot, ty, arg } => {
            let n = narrow_demanded(c, arg, want, depth + 1)?;
            Some(c.ins(InstData::Unary { op: UnaryOp::Bnot, ty, arg: n }, ty))
        }
        _ => None,
    }
}

/// Do `a` and `b` hold the same value: the same value, or the same pure
/// operation on the same operands (`!x` written twice)?
fn same_value(f: &Function, a: Value, b: Value) -> bool {
    let (a, b) = (f.resolve(a), f.resolve(b));
    if a == b {
        return true;
    }
    match (f.value_inst_data(a), f.value_inst_data(b)) {
        (Some(&InstData::Unary { op, ty, arg }), Some(&InstData::Unary { op: op2, ty: ty2, arg: arg2 })) => {
            op == op2 && ty == ty2 && f.resolve(arg) == f.resolve(arg2) && op == UnaryOp::Bnot
        }
        _ => false,
    }
}

/// An upper bound on the unsigned value of `v`.
pub fn umax_of(f: &Function, v: Value, depth: u32) -> u128 {
    umax_upto(f, v, depth, 4)
}

/// `umax_of` looking `limit` instructions deep.
pub fn umax_upto(f: &Function, v: Value, depth: u32, limit: u32) -> u128 {
    let umax_of = |f: &Function, v: Value, depth: u32| umax_upto(f, v, depth, limit);
    let ty = f.value_type(v);
    let full = mask(ty, u128::MAX);
    if ty.is_float() || depth > limit {
        return full;
    }
    let Some(d) = f.value_inst_data(v) else { return full };
    let r = match *d {
        InstData::Iconst { ty, imm } => mask(ty, imm as i128 as u128),
        InstData::Icmp { .. } | InstData::Fcmp { .. } => 1,
        InstData::VBitmask { shape, .. } => (1 << shape.lanes()) - 1,
        InstData::Load { flags, .. } if flags.contains(MemFlags::BOOL) => 1,
        // A narrowed value is at most what it was, and at most what the
        // narrow type holds (the `min` below): `(w >> 40) as u32` fits 24 bits.
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => umax_of(f, arg, depth + 1),
        // Sign-extended from a value whose sign bit is clear: zero-extended.
        InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
            let m = umax_of(f, arg, depth + 1);
            if m <= fold::signed_max_bits(f.value_type(arg)) { m } else { full }
        }
        InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, ty, .. } => ty.bits() as u128,
        InstData::Binary { op, args: [a, b] } => match op {
            BinaryOp::Band | BinaryOp::Umin => {
                let ma = umax_of(f, a, depth + 1);
                if ma == 0 { 0 } else { ma.min(umax_of(f, b, depth + 1)) }
            }
            BinaryOp::Urem => match iconst_of(f, b) {
                Some((_, c)) if c != 0 => {
                    let bound = c - 1;
                    if bound == 0 { 0 } else { bound.min(umax_of(f, a, depth + 1)) }
                }
                _ => umax_of(f, a, depth + 1),
            },
            BinaryOp::Ushr => match iconst_of(f, b) {
                Some((_, c)) => umax_of(f, a, depth + 1) >> (c % ty.bits() as u128),
                None => umax_of(f, a, depth + 1),
            },
            BinaryOp::Ishl => match iconst_of(f, b) {
                Some((_, c)) if c < ty.bits() as u128 => {
                    let m = umax_of(f, a, depth + 1);
                    if m.leading_zeros() as u128 >= c + (128 - ty.bits() as u128) { m << c } else { full }
                }
                _ => full,
            },
            BinaryOp::Udiv => match iconst_of(f, b) {
                Some((_, c)) if c != 0 => umax_of(f, a, depth + 1) / c,
                _ => umax_of(f, a, depth + 1),
            },
            BinaryOp::Bor | BinaryOp::Bxor => {
                let ma = umax_of(f, a, depth + 1);
                if ma == full {
                    full
                } else {
                    let m = ma.max(umax_of(f, b, depth + 1));
                    if m == 0 { 0 } else { full >> (m.leading_zeros() - (128 - ty.bits())) }
                }
            }
            BinaryOp::Iadd => {
                let x = umax_of(f, a, depth + 1);
                if x >= full {
                    full
                } else {
                    let y = umax_of(f, b, depth + 1);
                    match x.checked_add(y) {
                        Some(s) if s <= full => s,
                        _ => full,
                    }
                }
            }
            BinaryOp::Smax => {
                let smax = fold::signed_max_bits(ty);
                let ma = umax_of(f, a, depth + 1);
                let mb = umax_of(f, b, depth + 1);
                if ma <= smax && mb <= smax {
                    ma.max(mb)
                } else if ma <= smax || mb <= smax {
                    smax
                } else {
                    full
                }
            }
            _ => full,
        },
        InstData::Select { args: [a, b], .. } => {
            let ma = umax_of(f, a, depth + 1);
            if ma >= full { full } else { ma.max(umax_of(f, b, depth + 1)) }
        }
        _ => full,
    };
    r.min(full)
}

fn simplify(c: &mut Cx, inst: Inst) -> Act {
    let d = *c.f.inst(inst);
    match d {
        InstData::Iconst { ty, imm } => {
            let canon = match const_data(ty, mask(ty, imm as i128 as u128)) {
                Some(InstData::Iconst { imm, .. }) => imm,
                _ => imm,
            };
            if canon != imm { Act::Rewrite(InstData::Iconst { ty, imm: canon }) } else { Act::Keep }
        }
        InstData::Unary { op, ty, arg } => simplify_unary(c, op, ty, arg),
        InstData::Binary { op, args } => simplify_binary(c, inst, op, args),
        InstData::Overflow { op, args } => simplify_overflow(c, op, args),
        InstData::Icmp { cc, args } => simplify_icmp(c, cc, args),
        InstData::Fcmp { cc, args: [a, b] } => {
            if let (Some((ty, x)), Some((_, y))) = (const_of(c.f, a), const_of(c.f, b))
                && let Some(v) = c.konst(Type::I8, fold::fcmp(cc, ty, x, y) as u128)
            {
                return Act::Replace(v);
            }
            Act::Keep
        }
        InstData::Select { cond, args: [a, b] } => simplify_select(c, cond, a, b),
        InstData::Load { ty, flags, addr, offset } => {
            if !flags.contains(MemFlags::VOLATILE)
                && let Some(v) = fold_const_load(c, ty, addr, offset)
            {
                return Act::Replace(v);
            }
            if let Some((base, off)) = fold_addr(c, addr, offset) {
                return Act::Rewrite(InstData::Load { ty, flags, addr: base, offset: off });
            }
            Act::Keep
        }
        InstData::Switch { arg, table } => simplify_switch(c, arg, table),
        InstData::Splat { .. }
        | InstData::ExtractLane { .. }
        | InstData::InsertLane { .. }
        | InstData::VUnary { .. }
        | InstData::VBinary { .. }
        | InstData::VIcmp { .. }
        | InstData::VFcmp { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. }
        | InstData::VReduce { .. }
        | InstData::VBitmask { .. }
        | InstData::VConcat { .. }
        | InstData::VHalf { .. } => simplify_vector(c, d),
        InstData::Store { flags, value, addr, offset } => {
            if let Some((base, off)) = fold_addr(c, addr, offset) {
                return Act::Rewrite(InstData::Store { flags, value, addr: base, offset: off });
            }
            Act::Keep
        }
        InstData::CallIndirect { sig, callee, args } => {
            if let Some(InstData::SymbolAddr { sym: Symbol::Func(fid), offset: 0 }) = c.def(callee)
                && fid.index() < c.decls.funcs.len()
                && c.decls.func(fid).sig == c.f.sigs[sig.index()]
            {
                return Act::Rewrite(InstData::Call { callee: fid, args });
            }
            Act::Keep
        }
        InstData::Call { callee, args } => simplify_call(c, inst, callee, args),
        InstData::MemOp { kind, args: [dst, src, len] } => match c.ic(len) {
            Some(0) => Act::Delete,
            Some(n) if n <= MAX_MEMOP_INLINE => {
                if expand_memop(c, kind, dst, src, n as u64) { Act::Delete } else { Act::Keep }
            }
            _ => Act::Keep,
        },
        InstData::Brif { cond, then_dest, else_dest } => {
            if let Some(cv) = c.ic(cond) {
                return Act::Rewrite(InstData::Jump { dest: if cv != 0 { then_dest } else { else_dest } });
            }
            if known_nonzero(c.f, c.decls, cond) {
                return Act::Rewrite(InstData::Jump { dest: then_dest });
            }
            // brif on an Ordering: x != y.
            if let Some((x, y, _, vals)) = ord3(c.f, cond, 0)
                && vals[1] == 0
                && vals[0] != 0
                && vals[2] != 0
            {
                let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
                return Act::Rewrite(InstData::Brif { cond: ne, then_dest, else_dest });
            }
            match c.def(cond) {
                Some(InstData::Icmp { cc: cc @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) if c.ic(y) == Some(0) => {
                    let (t, e) = if cc == IntCC::Ne { (then_dest, else_dest) } else { (else_dest, then_dest) };
                    Act::Rewrite(InstData::Brif { cond: x, then_dest: t, else_dest: e })
                }
                Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
                    Act::Rewrite(InstData::Brif { cond: arg, then_dest, else_dest })
                }
                Some(InstData::Select { cond: sc, args: [x, y] }) => {
                    // Truthiness of each arm: constants, or provably nonzero
                    // (e.g. `Option<&T>` = select(done, null, nonnull(p))).
                    let truth = |c: &Cx, v: Value, on_true: bool| match c.ic(v) {
                        Some(k) => Some(k != 0),
                        None => (known_nonzero(c.f, c.decls, v) || compare_at(c.f, sc, v, 0) == Some(!on_true)).then_some(true),
                    };
                    match (truth(c, x, true), truth(c, y, false)) {
                        (Some(p), Some(q)) if p != q => {
                            let (t, e) = if p { (then_dest, else_dest) } else { (else_dest, then_dest) };
                            Act::Rewrite(InstData::Brif { cond: sc, then_dest: t, else_dest: e })
                        }
                        _ => Act::Keep,
                    }
                }
                _ => Act::Keep,
            }
        }
        _ => Act::Keep,
    }
}

/// `memcmp`/`bcmp` of a constant length up to this many bytes, whose result
/// is only compared with zero, becomes loads + xor/or.
const MAX_MEMCMP_INLINE: u128 = 32;

fn simplify_call(c: &mut Cx, inst: Inst, callee: FuncId, args: ValueList) -> Act {
    // `alloc::alloc::alloc` calls this empty function of the allocator shim
    // before every `__rust_alloc`, only so that linking fails without the
    // shim. It does nothing at run time (LLVM drops it under LTO); the
    // allocation that follows still needs the allocator symbols at link time.
    if c.f.list(args).is_empty() && c.f.num_results(inst) == 0 && crate::heapfwd::callee_is(c.decls, callee, "__rust_no_alloc_shim_is_unstable_v2") {
        return Act::Delete;
    }
    // is_val_statically_known(x): true once x is a constant.
    if c.decls.funcs.get(callee.index()).is_some_and(|d| d.name.starts_with("__forge_is_constant") && d.linkage == Linkage::Import) {
        let known = c.f.list(args).first().is_some_and(|&a| {
            let a = c.f.resolve(a);
            const_of(c.f, a).is_some() || matches!(c.f.value_inst_data(a), Some(InstData::SymbolAddr { .. }))
        });
        if known && c.f.num_results(inst) == 1 {
            return c.konst(Type::I8, 1).map_or(Act::Keep, Act::Replace);
        }
        return Act::Keep;
    }
    let Some(d) = c.decls.funcs.get(callee.index()) else { return Act::Keep };
    let is_bcmp = d.name == "bcmp";
    if !(is_bcmp || d.name == "memcmp") || d.linkage != Linkage::Import || c.f.num_results(inst) != 1 {
        return Act::Keep;
    }
    let &[a, b, len] = c.f.list(args) else { return Act::Keep };
    let Some(n) = c.ic(len) else { return Act::Keep };
    if n > MAX_MEMCMP_INLINE {
        return Act::Keep;
    }
    let r = c.f.first_result(inst);
    let rty = c.ty(r);
    if n == 0 {
        return c.konst(rty, 0).map_or(Act::Keep, Act::Replace);
    }
    // memcmp's sign carries the ordering, but not its value: the three-way
    // form computes the sign (-1, 0 or 1), not memcmp's exact result (the
    // difference of the first differing bytes), so it may stand in for the
    // call only where every use reads the result as a sign.
    if !is_bcmp && !c.memcmp_eq.contains(&inst) {
        return if n <= MAX_MEMCMP_ORDER_INLINE && c.memcmp_sign.contains(&inst) {
            memcmp_order(c, a, b, n as u32, rty)
        } else {
            Act::Keep
        };
    }
    let n = n as u32;
    let size = [8u32, 4, 2, 1].into_iter().find(|&s| s <= n).unwrap();
    let ty = Type::int(size * 8).unwrap();
    // Chunks of `size` bytes; the last one may overlap the previous.
    let mut offs: smallvec::SmallVec<[i32; 4]> = (0..n / size).map(|k| (k * size) as i32).collect();
    if !n.is_multiple_of(size) {
        offs.push((n - size) as i32);
    }
    let fl = MemFlags::default();
    let mut acc = None;
    for off in offs {
        let la = c.ins(InstData::Load { ty, flags: fl, addr: a, offset: off }, ty);
        let lb = c.ins(InstData::Load { ty, flags: fl, addr: b, offset: off }, ty);
        let x = c.bin(BinaryOp::Bxor, la, lb);
        acc = Some(match acc {
            None => x,
            Some(p) => c.bin(BinaryOp::Bor, p, x),
        });
    }
    let zero = c.konst(ty, 0).unwrap();
    let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [acc.unwrap(), zero] }, Type::I8);
    let v = if rty == Type::I8 { ne } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty: rty, arg: ne }, rty) };
    Act::Replace(v)
}

/// `memcmp` of a constant length up to this many bytes whose sign is used
/// (the `Ord` of a byte array: a UUID, a hash, a short key) becomes loads,
/// byte swaps and a three-way compare.
const MAX_MEMCMP_ORDER_INLINE: u128 = 16;

/// The ordering of two runs of `n` bytes (1 to 16), without a call nor a
/// branch: each run is read as one or two big-endian integers (the second
/// may overlap the first: the bytes they share are equal when it decides),
/// and the first pair that differs is compared, as `(x > y) - (x < y)`
/// (which [`ord3`] recognizes in the tests of the result).
fn memcmp_order(c: &mut Cx, a: Value, b: Value, n: u32, rty: Type) -> Act {
    if !rty.is_int() || rty.bits() < 8 {
        return Act::Keep;
    }
    let size = [8u32, 4, 2, 1].into_iter().find(|&s| s <= n).unwrap();
    // One chunk, two (the second ending at `n`), or too many for this form.
    let offs: smallvec::SmallVec<[i32; 2]> = match n {
        _ if n == size => smallvec::smallvec![0],
        _ if n <= 2 * size => smallvec::smallvec![0, (n - size) as i32],
        _ => return Act::Keep,
    };
    let ty = Type::int(size * 8).unwrap();
    let fl = MemFlags::default();
    let be = |c: &mut Cx, p: Value, off: i32| {
        let l = c.ins(InstData::Load { ty, flags: fl, addr: p, offset: off }, ty);
        if size == 1 { l } else { c.ins(InstData::Unary { op: UnaryOp::Bswap, ty, arg: l }, ty) }
    };
    let (mut x, mut y) = (be(c, a, offs[0]), be(c, b, offs[0]));
    if let Some(&off) = offs.get(1) {
        let (x1, y1) = (be(c, a, off), be(c, b, off));
        let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        x = c.ins(InstData::Select { cond: ne, args: [x, x1] }, ty);
        y = c.ins(InstData::Select { cond: ne, args: [y, y1] }, ty);
    }
    let gt = c.ins(InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = c.ins(InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let ext = |c: &mut Cx, v: Value| if rty == Type::I8 { v } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty: rty, arg: v }, rty) };
    let (gt, lt) = (ext(c, gt), ext(c, lt));
    Act::Replace(c.bin(BinaryOp::Isub, gt, lt))
}

/// Filters `memcmp` calls (collected during the use-count pass) into those
/// whose result is only used by `icmp eq/ne` against zero or as a branch
/// condition (`eq`), and those whose every use reads at most its sign, an
/// `icmp` against zero (`sign`: the three-way expansion returns -1, 0 or 1,
/// not memcmp's exact result).
fn finish_memcmp_use_sets(f: &Function, calls: &mut [(Value, Inst, bool)], eq: &mut Vec<Inst>, sign: &mut Vec<Inst>) {
    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    let mut sign_ok = vec![true; calls.len()];
    for (_, i) in f.layout_insts() {
        let (ok_use, sign_use) = match *f.inst(i) {
            InstData::Icmp { cc, args: [x, y] } => {
                let zero_side = if is_zero(y) { Some(f.resolve(x)) } else if is_zero(x) { Some(f.resolve(y)) } else { None };
                (matches!(cc, IntCC::Eq | IntCC::Ne).then_some(zero_side).flatten(), zero_side)
            }
            // Branch on truthiness (`brif (icmp ne r, 0)` is folded to this).
            InstData::Brif { cond, then_dest, else_dest } => {
                let c = f.resolve(cond);
                let in_args = [then_dest, else_dest].iter().any(|d| f.list(d.args).iter().any(|&a| f.resolve(a) == c));
                ((!in_args).then_some(c), None)
            }
            _ => (None, None),
        };
        f.for_each_arg(i, |v| {
            let v = f.resolve(v);
            if Some(v) != ok_use {
                for c in calls.iter_mut().filter(|c| c.0 == v) {
                    c.2 = false;
                }
            }
            if Some(v) != sign_use {
                for (k, _) in calls.iter().enumerate().filter(|(_, c)| c.0 == v) {
                    sign_ok[k] = false;
                }
            }
        });
    }
    eq.extend(calls.iter().filter(|c| c.2).map(|c| c.1));
    sign.extend(calls.iter().zip(&sign_ok).filter(|&(_, &ok)| ok).map(|(c, _)| c.1));
}

/// Constant-length memory operations up to this size become loads/stores.
const MAX_MEMOP_INLINE: u128 = 64;

/// Expands a small memcpy/memmove/memset between non-stack pointers (stack
/// slots are left to SROA, which chunks along their field layout).
fn expand_memop(c: &mut Cx, kind: MemOpKind, dst: Value, src: Value, len: u64) -> bool {
    use crate::alias::{Base, decompose};
    let is_slot = |c: &Cx, v: Value| matches!(decompose(c.f, v, 0).0, Base::Slot(_));
    if is_slot(c, dst) || (kind != MemOpKind::Set && is_slot(c, src)) {
        return false;
    }
    let mut chunks: smallvec::SmallVec<[(i32, Type); 8]> = smallvec::SmallVec::new();
    let mut p = 0u64;
    while p < len {
        let sz = [8u64, 4, 2, 1].into_iter().find(|&s| s <= len - p).unwrap();
        chunks.push((p as i32, Type::int(sz as u32 * 8).unwrap()));
        p += sz;
    }
    let fl = MemFlags::default();
    match kind {
        MemOpKind::Set => {
            let byte = src;
            let kb = c.ic(byte);
            for &(off, ty) in &chunks {
                let splat = (0..ty.bytes()).fold(0u128, |acc, _| (acc << 8) | 1);
                let v = match kb {
                    Some(k) => c.konst(ty, splat * k).unwrap(),
                    None if ty == Type::I8 => byte,
                    None => {
                        let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: byte }, ty);
                        let m = c.konst(ty, splat).unwrap();
                        c.bin(BinaryOp::Imul, e, m)
                    }
                };
                let si = c.f.make_inst(InstData::Store { flags: fl, value: v, addr: dst, offset: off }, &[]);
                c.out.push(si);
            }
        }
        MemOpKind::Copy | MemOpKind::Move => {
            let mut vals: smallvec::SmallVec<[Value; 8]> = smallvec::SmallVec::new();
            for &(off, ty) in &chunks {
                vals.push(c.ins(InstData::Load { ty, flags: fl, addr: src, offset: off }, ty));
            }
            for (&(off, _), &v) in chunks.iter().zip(&vals) {
                let si = c.f.make_inst(InstData::Store { flags: fl, value: v, addr: dst, offset: off }, &[]);
                c.out.push(si);
            }
        }
    }
    true
}

/// Loads from defined read-only data at a constant offset fold to the bytes
/// (or to a `symbol_addr` for a pointer-sized load of a relocation). A
/// vector folds only to zero or all-ones, which need no memory of their
/// own; a 256- or 512-bit one to a `splat` of that 64-bit constant.
fn fold_const_load(c: &mut Cx, ty: Type, addr: Value, offset: i32) -> Option<Value> {
    let (base, off) = crate::alias::decompose(c.f, addr, offset as i64);
    let crate::alias::Base::Sym(Symbol::Data(d)) = base else { return None };
    if matches!(ty, Type::V256 | Type::V512) {
        let bytes = crate::devirt::read_plain_bytes(c.decls, c.f.ptr_32, d, off, ty.bytes() as usize)?;
        let word = match bytes {
            [0, ..] => 0,
            [0xFF, ..] => u128::from(u64::MAX),
            _ => return None,
        };
        if bytes.iter().any(|&b| b != bytes[0]) {
            return None;
        }
        let shape = VecShape::with_lane(Type::I64, ty.bits())?;
        let arg = c.konst(Type::I64, word)?;
        return Some(c.ins(InstData::Splat { shape, arg }, ty));
    }
    match crate::devirt::read_slot(c.decls, c.f.ptr_32, d, off, ty)? {
        crate::devirt::Slot::Addr(sym, offset) => Some(c.ins(InstData::SymbolAddr { sym, offset }, ty)),
        crate::devirt::Slot::Bits(bits) if ty == Type::V128 => (bits == 0 || bits == u128::MAX).then(|| c.vkonst(bits)),
        crate::devirt::Slot::Bits(bits) => c.konst(ty, bits),
    }
}

/// A switch can consume the guard or the unguarded value directly when
/// the constant arm and every live case agree on the default destination.
pub(crate) fn guarded_switch(f: &Function, arg: Value, table: SwitchRef) -> Option<InstData> {
    if let Some(InstData::Select { cond, args: arms }) = f.value_inst_data(arg).copied() {
        for (v, other, on_true) in [(arms[0], arms[1], true), (arms[1], arms[0], false)] {
            let Some((_, other)) = iconst_of(f, other) else { continue };
            let t = &f.switches[table.index()];
            // If only the constant arm can hit the single case, the
            // range check itself selects the destination.
            if let [(key, dest)] = t.cases.as_slice()
                && u128::from(*key) == other
                && compare_at(f, cond, v, other) == Some(!on_true)
            {
                let (then_dest, else_dest) = if on_true { (t.default, *dest) } else { (*dest, t.default) };
                return Some(InstData::Brif { cond, then_dest, else_dest });
            }
            // Outside the range the select gives the default. Switching
            // directly on v also gives the default there if every case
            // value implies the guard of the variable arm.
            if t.cases.len() <= 16
                && t.cases.iter().all(|&(k, _)| u128::from(k) != other && compare_at(f, cond, v, u128::from(k)) == Some(on_true))
            {
                return Some(InstData::Switch { arg: v, table });
            }
        }
    }
    None
}

fn simplify_switch(c: &mut Cx, arg: Value, table: SwitchRef) -> Act {
    let dest_for = |c: &Cx, k: u128| -> BlockCall {
        let t = &c.f.switches[table.index()];
        t.cases.iter().find(|(v, _)| *v as u128 == k).map_or(t.default, |(_, bc)| *bc)
    };
    if let Some(InstData::Select { cond, args: [x, y] }) = c.def(arg)
        && let (Some(kx), Some(ky)) = (c.ic(x), c.ic(y))
    {
        let (t, e) = (dest_for(c, kx), dest_for(c, ky));
        return Act::Rewrite(InstData::Brif { cond, then_dest: t, else_dest: e });
    }
    if let Some(term) = guarded_switch(c.f, arg, table) {
        return Act::Rewrite(term);
    }
    if umax_of(c.f, arg, 0) <= 1 {
        let (t, e) = (dest_for(c, 1), dest_for(c, 0));
        return Act::Rewrite(InstData::Brif { cond: arg, then_dest: t, else_dest: e });
    }
    if let Some(InstData::Unary { op: UnaryOp::Uext, arg: y, .. }) = c.def(arg) {
        let m = mask(c.ty(y), u128::MAX);
        c.f.switches[table.index()].cases.retain(|(v, _)| (*v as u128) <= m);
        return Act::Rewrite(InstData::Switch { arg: y, table });
    }
    Act::Keep
}

/// Folds a constant address addition into a memory access offset where
/// the target can preserve the effective-address semantics.
///
/// Not with 32-bit pointers: the fold would be sound there (the access
/// offset wraps modulo 2^32 like the `iadd`), but wasm32 already moves a
/// small offset of a `notrap` access into its memarg and adds any other
/// one at the access, so each access then recomputes what one shared sum
/// held (`sort` at `-Oz`: 4% more instructions executed).
fn fold_addr(c: &Cx, addr: Value, offset: i32) -> Option<(Value, i32)> {
    // Memory accesses don't need the non-null fact: look through it.
    if let Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = c.def(addr) {
        return Some(fold_addr(c, arg, offset).unwrap_or((arg, offset)));
    }
    if !c.f.ptr_32
        && let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = c.def(addr)
        && let Some(k) = c.ic(y)
    {
        let o = (offset as i64).checked_add(k as u64 as i64)?;
        let o = i32::try_from(o).ok()?;
        return Some((x, o));
    }
    None
}

fn simplify_unary(c: &mut Cx, op: UnaryOp, ty: Type, arg: Value) -> Act {
    use UnaryOp::*;
    let from = c.ty(arg);
    if op == NonNull && known_nonzero(c.f, c.decls, arg) {
        return Act::Replace(arg);
    }
    if let Some((_, x)) = const_of(c.f, arg) {
        if let Some(r) = fold::unary(op, from, ty, x)
            && let Some(v) = c.konst(ty, r)
        {
            return Act::Replace(v);
        }
        return Act::Keep;
    }
    let Some(inner) = c.def(arg) else { return Act::Keep };
    match (op, inner) {
        (Ineg, InstData::Unary { op: Ineg, arg: y, .. })
        | (Bnot, InstData::Unary { op: Bnot, arg: y, .. })
        | (Fneg, InstData::Unary { op: Fneg, arg: y, .. }) => Act::Replace(y),
        // `-(x >>_u (w - 1))` broadcasts the sign bit (`x >>_s (w - 1)`).
        (Ineg, InstData::Binary { op: BinaryOp::Ushr, args: [x, k] })
            if ty.is_int() && c.ic(k) == Some((ty.bits() - 1) as u128) =>
        {
            Act::Rewrite(InstData::Binary { op: BinaryOp::Sshr, args: [x, k] })
        }
        (Bitcast, InstData::Unary { op: Bitcast, arg: y, .. }) if c.ty(y) == ty => Act::Replace(y),
        (Uext, InstData::Unary { op: Uext, arg: y, .. }) | (Sext, InstData::Unary { op: Uext, arg: y, .. }) => {
            Act::Rewrite(InstData::Unary { op: Uext, ty, arg: y })
        }
        (Sext, InstData::Unary { op: Sext, arg: y, .. }) => Act::Rewrite(InstData::Unary { op: Sext, ty, arg: y }),
        // Narrowed and widened again, and it fitted all along (a state id
        // taken out of a transition word: `(t >> 43) as u32 as usize`).
        (Uext, InstData::Unary { op: Trunc, arg: y, .. }) if c.ty(y) == ty && umax_of(c.f, y, 0) <= mask(from, u128::MAX) => {
            Act::Replace(y)
        }
        (Trunc, InstData::Unary { op: iop @ (Uext | Sext), arg: y, .. }) => {
            let yt = c.ty(y);
            if yt == ty {
                Act::Replace(y)
            } else if yt.bits() > ty.bits() {
                Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y })
            } else {
                Act::Rewrite(InstData::Unary { op: iop, ty, arg: y })
            }
        }
        (Trunc, InstData::Unary { op: Trunc, arg: y, .. }) => Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y }),
        (Trunc, InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [a, b] })
            if let Some(InstData::Unary { op: Uext | Sext, arg: x, .. }) = c.def(a)
                && let Some(InstData::Unary { op: Uext | Sext, arg: y, .. }) = c.def(b)
                && c.ty(x) == ty && c.ty(y) == ty =>
        {
            Act::Rewrite(InstData::Binary { op, args: [x, y] })
        }
        // The high part: trunc ((x | y << k) >> k) is trunc y when x fits
        // in k bits and the result in the bits left.
        (Trunc, InstData::Binary { op: BinaryOp::Ushr, args: [w, k] }) => {
            if let Some(k) = c.ic(k)
                && k < from.bits() as u128
                && ty.bits() as u128 <= from.bits() as u128 - k
                && let Some(InstData::Binary { op: BinaryOp::Bor, args: [p, q] }) = c.def(w)
            {
                for (x, y) in [(p, q), (q, p)] {
                    if let Some(InstData::Binary { op: BinaryOp::Ishl, args: [hi, k2] }) = c.def(y)
                        && c.ic(k2) == Some(k)
                        && umax_of(c.f, x, 0) < (1u128 << k)
                    {
                        return Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: hi });
                    }
                }
            }
            Act::Keep
        }
        // trunc of a value assembled from pieces: only the low piece counts.
        // Nothing below a left shift or a mask of the high bits.
        (Trunc, _) if ty.is_int() && ty.bits() <= 64 && c.ic(arg).is_none() && low_bits_zero(c, arg, ty.bits()) => {
            c.konst(ty, 0).map_or(Act::Keep, Act::Replace)
        }
        (Trunc, _) if ty.is_int() && ty.bits() <= 64 => match low_bits_source(c, arg, ty.bits(), 0) {
            Some(y) if c.ty(y) == ty => Act::Replace(y),
            Some(y) => Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y }),
            None => Act::Keep,
        },
        _ => Act::Keep,
    }
}

/// Whether the low `bits` bits of `v` are zero: a constant, a left shift by
/// at least `bits`, or a mask without low bits.
fn low_bits_zero(c: &Cx, v: Value, bits: u32) -> bool {
    let low = (1u128 << bits) - 1;
    if let Some(k) = c.ic(v) {
        return k & low == 0;
    }
    match c.def(v) {
        Some(InstData::Binary { op: BinaryOp::Ishl, args: [_, s] }) => {
            c.ic(s).is_some_and(|s| s >= bits as u128 && s < c.ty(v).bits() as u128)
        }
        Some(InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => {
            c.ic(y).is_some_and(|k| k & low == 0) || c.ic(x).is_some_and(|k| k & low == 0)
        }
        _ => false,
    }
}

/// A value other than `v`, at least `bits` wide, with the same low `bits`
/// bits: looks through `or`/`xor` with values whose low bits are zero (an
/// SROA'd wide slot rebuilt as `lo | hi << 32`), masks that keep the low
/// bits, and extensions.
fn low_bits_source(c: &Cx, v: Value, bits: u32, depth: u32) -> Option<Value> {
    if depth > 4 {
        return None;
    }
    let low = (1u128 << bits) - 1;
    let next = match c.def(v)? {
        InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] } => {
            if low_bits_zero(c, y, bits) {
                x
            } else if low_bits_zero(c, x, bits) {
                y
            } else {
                return None;
            }
        }
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
            if c.ic(y).is_some_and(|k| k & low == low) {
                x
            } else if c.ic(x).is_some_and(|k| k & low == low) {
                y
            } else {
                return None;
            }
        }
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg: y, .. } if depth > 0 && c.ty(y).bits() >= bits => y,
        _ => return None,
    };
    Some(low_bits_source(c, next, bits, depth + 1).unwrap_or(next))
}

/// The value `a | b` puts back together from its two parts: `lo | hi << k`
/// is `x` when `lo` is the low `k` bits of `x` and `hi` has the bits above
/// them (a word split in halves by SROA or a piecewise copy and rebuilt
/// unchanged, also through a copy that sat 4 bytes off the words).
fn rejoined(c: &Cx, a: Value, b: Value) -> Option<Value> {
    let ty = c.ty(a);
    let w = ty.bits();
    if !ty.is_int() || w > 64 {
        return None;
    }
    for (lo, hi) in [(a, b), (b, a)] {
        let Some(InstData::Binary { op: BinaryOp::Ishl, args: [h, k] }) = c.def(hi) else { continue };
        let Some(k) = c.ic(k).filter(|&k| k > 0 && k < w as u128) else { continue };
        let k = k as u32;
        let Some(x) = low_part(c, lo, k) else { continue };
        if c.ty(x) == ty && shifted_part(c, h, k) == Some(x) {
            return Some(x);
        }
    }
    None
}

/// `x` when `v` is the low `k` bits of `x`, zero-extended: `uext (trunc x)`,
/// `x & mask`, or `(p | x << s) >> s` with `p` below `1 << s` and `s` the
/// bits above `k`.
fn low_part(c: &Cx, v: Value, k: u32) -> Option<Value> {
    let w = c.ty(v).bits();
    let x = match c.def(v)? {
        InstData::Unary { op: UnaryOp::Uext, arg: t, .. } if c.ty(t).bits() == k => match c.def(t)? {
            InstData::Unary { op: UnaryOp::Trunc, arg: x, .. } => x,
            _ => return None,
        },
        InstData::Binary { op: BinaryOp::Band, args: [x, m] } if c.ic(m) == Some((1u128 << k) - 1) => x,
        InstData::Binary { op: BinaryOp::Ushr, args: [o, s] } if c.ic(s) == Some((w - k) as u128) => {
            let InstData::Binary { op: BinaryOp::Bor, args: [p, q] } = c.def(o)? else { return None };
            let mut found = None;
            for (p, q) in [(p, q), (q, p)] {
                if let Some(InstData::Binary { op: BinaryOp::Ishl, args: [x, s2] }) = c.def(q)
                    && c.ic(s2) == Some((w - k) as u128)
                    && umax_of(c.f, p, 0) < 1u128 << (w - k)
                {
                    found = Some(x);
                    break;
                }
            }
            found?
        }
        _ => return None,
    };
    Some(c.f.resolve(x))
}

/// `x` when the low bits of `h` that a left shift by `k` keeps are those of
/// `x >> k`.
fn shifted_part(c: &Cx, h: Value, k: u32) -> Option<Value> {
    let w = c.ty(h).bits();
    let mut src = h;
    if let Some(InstData::Unary { op: UnaryOp::Uext, arg: t, .. }) = c.def(src)
        && c.ty(t).bits() >= w - k
        && let Some(InstData::Unary { op: UnaryOp::Trunc, arg: y, .. }) = c.def(t)
        && c.ty(y).bits() == w
    {
        src = y;
    }
    for cand in [Some(src), low_bits_source(c, src, w - k, 0)].into_iter().flatten() {
        if let Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, k2] }) = c.def(cand)
            && c.ic(k2) == Some(k as u128)
        {
            return Some(c.f.resolve(x));
        }
    }
    None
}

/// The bits of `1 / c` when `c` (bits of an `f32`/`f64`) is a power of two,
/// either sign, and both it and its reciprocal are normal numbers.
fn pow2_reciprocal(ty: Type, c: u128) -> Option<u128> {
    let (mant_bits, exp_bits) = match ty {
        Type::F32 => (23, 8),
        Type::F64 => (52, 11),
        _ => return None,
    };
    let exp_max = (1u128 << exp_bits) - 1;
    let bias = exp_max >> 1;
    let sign = c & (1 << (mant_bits + exp_bits));
    let exp = (c >> mant_bits) & exp_max;
    if c & ((1 << mant_bits) - 1) != 0 || exp == 0 || exp == exp_max {
        return None;
    }
    let inv = (2 * bias).checked_sub(exp).filter(|&e| e != 0 && e < exp_max)?;
    Some(sign | inv << mant_bits)
}

fn simplify_binary(c: &mut Cx, _inst: Inst, op: BinaryOp, [a, b]: [Value; 2]) -> Act {
    use BinaryOp::*;
    let ty = c.ty(a);
    let ca = const_of(c.f, a).map(|x| x.1);
    let cb = const_of(c.f, b).map(|x| x.1);
    if let (Some(x), Some(y)) = (ca, cb) {
        if let Some(r) = fold::binary(op, ty, x, y)
            && let Some(v) = c.konst(ty, r)
        {
            return Act::Replace(v);
        }
        return Act::Keep;
    }
    if op.is_float() {
        // x * 2.0 is exactly x + x, and an add has a shorter latency.
        if op == Fmul {
            let two = match ty {
                Type::F64 => Some(2.0f64.to_bits() as u128),
                Type::F32 => Some(2.0f32.to_bits() as u128),
                _ => None,
            };
            if two.is_some() && cb == two {
                return Act::Rewrite(InstData::Binary { op: Fadd, args: [a, a] });
            }
            if two.is_some() && ca == two {
                return Act::Rewrite(InstData::Binary { op: Fadd, args: [b, b] });
            }
        }
        // x / 2^k is exactly x * 2^-k when both are normal: each is the one
        // rounding of the same real number (NaN, inf and zero included).
        if op == Fdiv
            && let Some(c_bits) = cb
            && let Some(r_bits) = pow2_reciprocal(ty, c_bits)
            && let Some(r) = c.konst(ty, r_bits)
        {
            return Act::Rewrite(InstData::Binary { op: Fmul, args: [a, r] });
        }
        return Act::Keep;
    }
    let w = ty.bits();
    let all = mask(ty, u128::MAX);
    // Canonicalize constants to the right.
    if op.is_commutative() && ca.is_some() {
        return Act::Rewrite(InstData::Binary { op, args: [b, a] });
    }
    let zero = |c: &mut Cx| c.konst(ty, 0).map_or(Act::Keep, Act::Replace);
    if ty == Type::I8 && matches!(op, Band | Bor)
        && let Some(act) = combine_compares(c, op, a, b)
    {
        return act;
    }
    if a == b {
        match op {
            Isub | Bxor => return zero(c),
            Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
            Udiv | Sdiv => return c.konst(ty, 1).map_or(Act::Keep, Act::Replace),
            Urem | Srem => return zero(c),
            _ => {}
        }
    }
    if let Some(k) = ca {
        // Non-commutative op with a constant left operand.
        match op {
            Isub if k == 0 => return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: b }),
            Ishl | Ushr | Sshr | Rotl | Rotr if k == 0 => return Act::Replace(a),
            Sshr | Rotl | Rotr if k == all => return Act::Replace(a),
            Udiv | Urem | Sdiv | Srem if k == 0 => return Act::Replace(a),
            _ => {}
        }
    }
    // Shift amounts are taken modulo the width: `x >> (y & (w - 1))` is
    // `x >> y`.
    if matches!(op, Ishl | Ushr | Sshr | Rotl | Rotr)
        && matches!(w, 32 | 64)
        && let Some(InstData::Binary { op: Band, args: [y, m] }) = c.def(b)
        && let Some(k) = c.ic(m)
        && k & (w as u128 - 1) == w as u128 - 1
        && c.f.value_type(y) == c.f.value_type(b)
    {
        return Act::Rewrite(InstData::Binary { op, args: [a, y] });
    }
    // Patterns on the defining instructions.
    let da = c.def(a);
    let db = c.def(b);
    // Fields of one word put back together: `x & k1 | x & k2` is
    // `x & (k1 | k2)`, also with another field in between (`x & k1 |
    // (y | x & k2)`: a word of bitfields rebuilt with one field replaced).
    if op == Bor
        && let Some(x) = rejoined(c, a, b)
    {
        return Act::Replace(x);
    }
    if op == Bor {
        for (p, q) in [(a, b), (b, a)] {
            let Some(InstData::Binary { op: Band, args: [x, k1] }) = c.def(p) else { continue };
            let Some(k1) = c.ic(k1) else { continue };
            let x = c.f.resolve(x);
            let same_word = |c: &Cx, v: Value| match c.def(v) {
                Some(InstData::Binary { op: Band, args: [x2, k2] }) if c.f.resolve(x2) == x => c.ic(k2),
                _ => None,
            };
            if let Some(k2) = same_word(c, q) {
                return c.konst(ty, k1 | k2).map_or(Act::Keep, |kv| Act::Rewrite(InstData::Binary { op: Band, args: [x, kv] }));
            }
            let Some(InstData::Binary { op: Bor, args: [r, s] }) = c.def(q) else { continue };
            for (m, y) in [(r, s), (s, r)] {
                if let Some(k2) = same_word(c, m) {
                    let Some(kv) = c.konst(ty, k1 | k2) else { return Act::Keep };
                    let masked = c.bin(Band, x, kv);
                    return Act::Rewrite(InstData::Binary { op: Bor, args: [y, masked] });
                }
            }
        }
    }
    // A common operand of two masks is taken out: `(p & n) | (q & n)` is
    // `(p | q) & n`, the same with `^` (the `!x` of several SWAR byte
    // tests, `(x - k) & !x`, once the tested bytes are dropped from it).
    if matches!(op, Bor | Bxor)
        && c.single_use(a)
        && c.single_use(b)
        && let Some(InstData::Binary { op: Band, args: [p0, p1] }) = da
        && let Some(InstData::Binary { op: Band, args: [q0, q1] }) = db
    {
        for (p, n, q, m) in [(p0, p1, q0, q1), (p1, p0, q0, q1), (p0, p1, q1, q0), (p1, p0, q1, q0)] {
            if same_value(c.f, n, m) {
                let pq = c.bin(op, p, q);
                return Act::Rewrite(InstData::Binary { op: Band, args: [pq, n] });
            }
        }
    }
    // The low bits of a slot address follow from the slot's alignment
    // (`fmt::Arguments` tags the low bit of the pointer to its pieces).
    if op == Band
        && let Some(k) = cb
        && let Some(InstData::StackAddr { slot, offset }) = da
    {
        let align = c.f.slots[slot.index()].align.max(1) as u128;
        if align.is_power_of_two() && k < align {
            return c.konst(ty, offset as i64 as u128 & k).map_or(Act::Keep, Act::Replace);
        }
    }
    match (op, da, db) {
        // Two addresses in one stack slot, or off one symbol, are apart by
        // the difference of their offsets wherever the slot or the symbol
        // is (the length of `slice::IterMut` over a local array, which
        // `rewalk` leaves as `end - start`).
        (Isub, Some(InstData::StackAddr { slot: s1, offset: o1 }), Some(InstData::StackAddr { slot: s2, offset: o2 }))
            if s1 == s2 =>
        {
            let d = i64::from(o1) - i64::from(o2);
            return c.konst(ty, mask(ty, d as u128)).map_or(Act::Keep, Act::Replace);
        }
        (Isub, Some(InstData::SymbolAddr { sym: s1, offset: o1 }), Some(InstData::SymbolAddr { sym: s2, offset: o2 }))
            if s1 == s2 =>
        {
            let d = i64::from(o1) - i64::from(o2);
            return c.konst(ty, mask(ty, d as u128)).map_or(Act::Keep, Act::Replace);
        }
        (Iadd, _, Some(InstData::Unary { op: UnaryOp::Ineg, arg: y, .. })) => {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [a, y] });
        }
        (Iadd, Some(InstData::Unary { op: UnaryOp::Ineg, arg: x, .. }), _) => {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [b, x] });
        }
        (Isub, _, Some(InstData::Unary { op: UnaryOp::Ineg, arg: y, .. })) => {
            return Act::Rewrite(InstData::Binary { op: Iadd, args: [a, y] });
        }
        (Isub, Some(InstData::Binary { op: Iadd, args: [x, y] }), _) if y == b => return Act::Replace(x),
        (Isub, Some(InstData::Binary { op: Iadd, args: [x, y] }), _) if x == b => return Act::Replace(y),
        (Isub, _, Some(InstData::Binary { op: Iadd, args: [x, y] })) if x == a => {
            return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: y });
        }
        (Iadd, Some(InstData::Binary { op: Isub, args: [x, y] }), _) if y == b => return Act::Replace(x),
        (Iadd, _, Some(InstData::Binary { op: Isub, args: [x, y] })) if y == a => return Act::Replace(x),
        // (x - y) - (x - w)  =>  w - y
        (Isub, Some(InstData::Binary { op: Isub, args: [x, y] }), Some(InstData::Binary { op: Isub, args: [z, w] }))
            if c.f.resolve(x) == c.f.resolve(z) =>
        {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [w, y] });
        }
        (Isub, Some(InstData::Binary { op: Isub, args: [x, y] }), _) if x == b => {
            return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: y });
        }
        // (x + k)*n - x*n  =>  k*n   (exact in wrapping arithmetic; slice
        // lengths like `&v[i*n..(i+1)*n]`), same for shifts.
        (Isub, Some(InstData::Binary { op: op1 @ (Imul | Ishl), args: [p, q] }), Some(InstData::Binary { op: op2, args: [r, t] }))
            if op1 == op2 =>
        {
            let pairs: &[(Value, Value, Value, Value)] =
                if op1 == Imul { &[(p, q, r, t), (q, p, r, t), (p, q, t, r), (q, p, t, r)] } else { &[(p, q, r, t)] };
            for &(x1, n1, x2, n2) in pairs {
                if n1 != n2 {
                    continue;
                }
                if let Some(d) = const_diff(c, x1, x2) {
                    // result = op1(d, n)
                    let Some(dv) = c.konst(ty, d) else { break };
                    return Act::Rewrite(InstData::Binary { op: op1, args: if op1 == Imul { [n1, dv] } else { [dv, n1] } });
                }
            }
        }
        _ => {}
    }
    let Some(k) = cb else { return Act::Keep };
    let sk = sext(ty, k);
    match op {
        Iadd => {
            if k == 0 {
                return Act::Replace(a);
            }
            let ko = k as u64 as i64;
            match da {
                Some(InstData::StackAddr { slot, offset }) => {
                    // Check the step before adding it: a step wider than i32
                    // cannot move an i32 offset, and offset + step would
                    // overflow i64 (wrapping to a value that still misses).
                    if ko.unsigned_abs() < 1 << 31
                        && let Some(o) = i32::try_from(i64::from(offset) + ko).ok()
                    {
                        return Act::Rewrite(InstData::StackAddr { slot, offset: o });
                    }
                }
                Some(InstData::SymbolAddr { sym, offset }) => {
                    // As above, for a symbol address's offset.
                    if ko.unsigned_abs() < 1 << 31
                        && let Some(o) = i32::try_from(i64::from(offset) + ko).ok()
                    {
                        return Act::Rewrite(InstData::SymbolAddr { sym, offset: o });
                    }
                }
                _ => {}
            }
            if let Some(InstData::Binary { op: Iadd, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_add(k1))
            {
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [x, v] });
            }
            // nonnull(x + k1) + k  =>  x + (k1 + k): pointer steps of an
            // unrolled slice iteration (`ptr.add(1)` is `nonnull(p + 1)`).
            if let Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = da
                && let Some(InstData::Binary { op: Iadd, args: [x, y] }) = c.def(arg)
                && let Some(k1) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_add(k1))
            {
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [x, v] });
            }
            if let Some(InstData::Binary { op: Isub, args: [x, y] }) = da {
                // ((x + c) - y) - c and (x - (y + c)) + c both give
                // x - y, also when an increment of a slice index wraps.
                if let Some(InstData::Binary { op: Iadd, args: [base, offset] }) = c.def(x)
                    && c.ic(offset) == Some(mask(ty, k.wrapping_neg()))
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [base, y] });
                }
                if let Some(InstData::Binary { op: Iadd, args: [base, offset] }) = c.def(y)
                    && c.ic(offset) == Some(k)
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [x, base] });
                }
                // (k1 - y) + k  =>  (k1 + k) - y
                if let Some(k1) = c.ic(x)
                    && let Some(v) = c.konst(ty, k.wrapping_add(k1))
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [v, y] });
                }
            }
            Act::Keep
        }
        Isub => {
            if k == 0 {
                return Act::Replace(a);
            }
            match c.konst(ty, k.wrapping_neg()) {
                Some(v) => Act::Rewrite(InstData::Binary { op: Iadd, args: [a, v] }),
                None => Act::Keep,
            }
        }
        Imul => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == 1 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: a });
            }
            if k.is_power_of_two() {
                return c
                    .konst(ty, k.trailing_zeros() as u128)
                    .map_or(Act::Keep, |s| Act::Rewrite(InstData::Binary { op: Ishl, args: [a, s] }));
            }
            if let Some(InstData::Binary { op: Imul, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_mul(k1))
            {
                return Act::Rewrite(InstData::Binary { op: Imul, args: [x, v] });
            }
            if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = da
                && let Some(s) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_shl(s as u32 % w))
            {
                return Act::Rewrite(InstData::Binary { op: Imul, args: [x, v] });
            }
            Act::Keep
        }
        Band => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == all {
                return Act::Replace(a);
            }
            let um = umax_of(c.f, a, 0);
            let mut maybe = if um == 0 { 0 } else { u128::MAX >> um.leading_zeros() };
            // A left shift leaves zeros below (a payload packed above its
            // tag byte, masked again when the word is taken apart).
            if let Some(InstData::Binary { op: Ishl, args: [_, s] }) = da
                && let Some(s) = c.ic(s)
                && s < w as u128
            {
                maybe &= all << s;
            }
            // The bits masks, shifts, extensions and selects leave (a field
            // masked when it was packed and masked again when read back,
            // through a narrower type: `(w >> 40) as u32 & 0xff_ffff`).
            maybe &= possible_bits(c.f, a, 0);
            if maybe & !k == 0 {
                // `a` only has bits inside the mask.
                return Act::Replace(a);
            }
            // The mask keeps none of the bits an arithmetic shift fills with
            // the sign: a logical shift gives the same bits, and `(x >> s) &
            // m` is then one bitfield extract (`ubfx`), not `asr` + `and`.
            if let Some(InstData::Binary { op: Sshr, args: [x, s] }) = da
                && let Some(n) = c.ic(s)
                && n > 0
                && n < w as u128
                && k & !(all >> n) == 0
            {
                let u = c.bin(Ushr, x, s);
                return Act::Rewrite(InstData::Binary { op: Band, args: [u, b] });
            }
            // Only the bits of the mask are read: what `a` ors in or masks
            // off elsewhere is skipped (a 32-bit field put into a word
            // piece by piece, then taken out again).
            match demanded(c.f, a, k, 0) {
                Demanded::Val(x) if c.ty(x) == ty => return Act::Rewrite(InstData::Binary { op, args: [x, b] }),
                Demanded::Const(v) => {
                    if let Some(v) = c.konst(ty, v & k) {
                        return Act::Replace(v);
                    }
                }
                _ => {}
            }
            // The same deeper in a tree of bit operations that only feeds
            // this mask.
            if let Some(x) = narrow_demanded(c, a, k, 0) {
                return Act::Rewrite(InstData::Binary { op, args: [x, b] });
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Bor => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Replace(b);
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Bxor => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Bnot, ty, arg: a });
            }
            if k == 1 {
                // Boolean not of a comparison: invert the comparison.
                match da {
                    Some(InstData::Icmp { cc, args }) => {
                        return Act::Rewrite(InstData::Icmp { cc: cc.inverse(), args });
                    }
                    Some(InstData::Fcmp { cc, args }) => {
                        let inv = match cc {
                            FloatCC::Eq => Some(FloatCC::Ne),
                            FloatCC::Ne => Some(FloatCC::Eq),
                            FloatCC::Ord => Some(FloatCC::Uno),
                            FloatCC::Uno => Some(FloatCC::Ord),
                            _ => None,
                        };
                        if let Some(cc) = inv {
                            return Act::Rewrite(InstData::Fcmp { cc, args });
                        }
                    }
                    _ => {}
                }
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Ishl | Ushr | Sshr | Rotl | Rotr => {
            let amt = k % w as u128;
            if amt == 0 {
                return Act::Replace(a);
            }
            if amt != k {
                return c.konst(ty, amt).map_or(Act::Keep, |v| Act::Rewrite(InstData::Binary { op, args: [a, v] }));
            }
            // `(x << k) >> k` and `((x << k) | low) >> k` (or `^`/`+` when
            // `low < (1 << k)` so low bits cannot reach bit `k` or carry into it):
            // fold directly to `x` (when high bits are already zero) or `x & mask`.
            if op == Ushr {
                let unpack_shift = |v: Value| -> Option<Value> {
                    if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = c.def(v)
                        && c.ic(y) == Some(amt)
                    {
                        return Some(x);
                    }
                    if let Some(InstData::Binary { op: Bor | Bxor | Iadd, args: [p, q] }) = c.def(v) {
                        let low_bound = 1u128.checked_shl(amt as u32);
                        let low_fits = |u: Value| {
                            low_bound.is_some_and(|lim| umax_of(c.f, u, 0) < lim)
                                || possible_bits(c.f, u, 0) & (all & (all << amt)) == 0
                        };
                        for (hi, lo) in [(p, q), (q, p)] {
                            if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = c.def(hi)
                                && c.ic(y) == Some(amt)
                                && low_fits(lo)
                            {
                                return Some(x);
                            }
                        }
                    }
                    None
                };
                if let Some(x) = unpack_shift(a) {
                    if umax_of(c.f, x, 0) <= all >> amt {
                        return Act::Replace(x);
                    }
                    if let Some(m) = c.konst(ty, all >> amt) {
                        return Act::Rewrite(InstData::Binary { op: Band, args: [x, m] });
                    }
                }
            }
            if matches!(op, Ishl | Ushr) {
                if let Some(InstData::Binary { op: op2, args: [x, y] }) = da
                    && op2 == op
                    && let Some(k1) = c.ic(y)
                {
                    let k1 = k1 % w as u128;
                    let tot = k1 + amt;
                    if tot >= w as u128 {
                        return zero(c);
                    }
                    if let Some(v) = c.konst(ty, tot) {
                        return Act::Rewrite(InstData::Binary { op, args: [x, v] });
                    }
                }
                if op == Ushr && umax_of(c.f, a, 0) >> amt == 0 {
                    return zero(c);
                }
            }
            if op == Sshr
                && let Some(InstData::Binary { op: Sshr, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                let tot = ((k1 % w as u128) + amt).min(w as u128 - 1);
                if let Some(v) = c.konst(ty, tot) {
                    return Act::Rewrite(InstData::Binary { op, args: [x, v] });
                }
            }
            // Only the bits the shift keeps are read: an `or`/`xor` operand
            // without such bits, or a mask that keeps them all, is left out
            // (`(x & 0xff) << 56`, `(lo | hi << 32) >> 32`).
            if matches!(op, Ishl | Ushr | Sshr) {
                let want = if op == Ishl { all >> amt } else { all & (all << amt) };
                match demanded(c.f, a, want, 0) {
                    Demanded::Val(x) if c.ty(x) == ty && x != c.f.resolve(a) => {
                        return Act::Rewrite(InstData::Binary { op, args: [x, b] });
                    }
                    Demanded::Const(v) => {
                        if let Some(r) = fold::binary(op, ty, v, amt)
                            && let Some(v) = c.konst(ty, r)
                        {
                            return Act::Replace(v);
                        }
                    }
                    _ => {}
                }
            }
            Act::Keep
        }
        Udiv => {
            if k == 1 {
                return Act::Replace(a);
            }
            if k == 0 {
                return Act::Keep;
            }
            if k.is_power_of_two() {
                return c
                    .konst(ty, k.trailing_zeros() as u128)
                    .map_or(Act::Keep, |s| Act::Rewrite(InstData::Binary { op: Ushr, args: [a, s] }));
            }
            if umax_of(c.f, a, 0) < k {
                return zero(c);
            }
            match udiv_const(c, a, k) {
                Some(q) => Act::Replace(q),
                None => Act::Keep,
            }
        }
        Urem => {
            if k == 1 {
                return zero(c);
            }
            if k == 0 {
                return Act::Keep;
            }
            if k.is_power_of_two() {
                return c.konst(ty, k - 1).map_or(Act::Keep, |m| Act::Rewrite(InstData::Binary { op: Band, args: [a, m] }));
            }
            if umax_of(c.f, a, 0) < k {
                return Act::Replace(a);
            }
            match udiv_const(c, a, k) {
                Some(q) => {
                    let Some(kv) = c.konst(ty, k) else { return Act::Keep };
                    let p = c.bin(Imul, q, kv);
                    Act::Rewrite(InstData::Binary { op: Isub, args: [a, p] })
                }
                None => Act::Keep,
            }
        }
        Sdiv => {
            if sk == 1 {
                return Act::Replace(a);
            }
            if sk == -1 {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: a });
            }
            if k == 0 {
                return Act::Keep;
            }
            match sdiv_const(c, a, sk) {
                Some(q) => Act::Replace(q),
                None => Act::Keep,
            }
        }
        Srem => {
            if sk == 1 || sk == -1 {
                return zero(c);
            }
            if k == 0 {
                return Act::Keep;
            }
            let Some(q) = sdiv_const(c, a, sk) else { return Act::Keep };
            let p = if sk.unsigned_abs().is_power_of_two() {
                let Some(s) = c.konst(ty, sk.unsigned_abs().trailing_zeros() as u128) else { return Act::Keep };
                let t = c.bin(Ishl, q, s);
                if sk < 0 { c.ins(InstData::Unary { op: UnaryOp::Ineg, ty, arg: t }, ty) } else { t }
            } else {
                let Some(kv) = c.konst(ty, k) else { return Act::Keep };
                c.bin(Imul, q, kv)
            };
            Act::Rewrite(InstData::Binary { op: Isub, args: [a, p] })
        }
        Umin => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == all || umax_of(c.f, a, 0) <= k {
                return Act::Replace(a);
            }
            Act::Keep
        }
        Umax => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all || umax_of(c.f, a, 0) <= k {
                return Act::Replace(b);
            }
            Act::Keep
        }
        Smin => {
            if k == fold::signed_min_bits(ty) {
                return Act::Replace(b);
            }
            if k == fold::signed_max_bits(ty) {
                return Act::Replace(a);
            }
            Act::Keep
        }
        Smax => {
            if k == fold::signed_max_bits(ty) {
                return Act::Replace(b);
            }
            if k == fold::signed_min_bits(ty) {
                return Act::Replace(a);
            }
            Act::Keep
        }
        Umulhi | Smulhi => {
            if k == 0 {
                return Act::Replace(b);
            }
            if op == Umulhi && k == 1 {
                return zero(c);
            }
            Act::Keep
        }
        _ => Act::Keep,
    }
}

/// If `a - b` is a known constant (`a = b + k`, `b = a + k`, both constants).
fn const_diff(c: &Cx, a: Value, b: Value) -> Option<u128> {
    if a == b {
        return Some(0);
    }
    let ty = c.ty(a);
    if let (Some(x), Some(y)) = (c.ic(a), c.ic(b)) {
        return Some(mask(ty, x.wrapping_sub(y)));
    }
    if let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, k] }) = c.def(a)
        && x == b
    {
        return c.ic(k);
    }
    if let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, k] }) = c.def(b)
        && x == a
    {
        return c.ic(k).map(|k| mask(ty, k.wrapping_neg()));
    }
    None
}

fn reassoc_bitop(c: &mut Cx, op: BinaryOp, _a: Value, k: u128, da: Option<InstData>) -> Act {
    if let Some(InstData::Binary { op: op2, args: [x, y] }) = da
        && op2 == op
        && let Some(k1) = c.ic(y)
    {
        let ty = c.ty(x);
        let r = match op {
            BinaryOp::Band => k & k1,
            BinaryOp::Bor => k | k1,
            _ => k ^ k1,
        };
        if let Some(v) = c.konst(ty, r) {
            return Act::Rewrite(InstData::Binary { op, args: [x, v] });
        }
    }
    Act::Keep
}

/// `a / k` (unsigned, k not a power of two, k > 1) via multiply-high.
fn udiv_const(c: &mut Cx, a: Value, k: u128) -> Option<Value> {
    let ty = c.ty(a);
    let w = ty.bits();
    if w == 128 {
        return None;
    }
    if k > (1u128 << (w - 1)) {
        // Quotient is 0 or 1.
        let kv = c.konst(ty, k)?;
        let cmp = c.ins(InstData::Icmp { cc: IntCC::Uge, args: [a, kv] }, Type::I8);
        return Some(if ty == Type::I8 { cmp } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: cmp }, ty) });
    }
    if w < 32 {
        // Widen to i32 and use the i32 sequence with a narrow input range.
        let x = c.ins(InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: a }, Type::I32);
        let q = udiv_magic(c, x, k as u64, 32, w)?;
        return Some(c.ins(InstData::Unary { op: UnaryOp::Trunc, ty, arg: q }, ty));
    }
    let bits = w.min(umax_bits(c.f, a));
    udiv_magic(c, a, k as u64, w, bits)
}

fn umax_bits(f: &Function, v: Value) -> u32 {
    let m = umax_of(f, v, 0);
    128 - m.leading_zeros()
}

fn udiv_magic(c: &mut Cx, x: Value, k: u64, n: u32, input_bits: u32) -> Option<Value> {
    use BinaryOp::*;
    match magic::unsigned(k, n, input_bits.max(1)) {
        UMagic::Simple { pre, m, post } => {
            let x1 = if pre > 0 { c.bin_imm(Ushr, x, pre as u128)? } else { x };
            let mv = c.konst(c.ty(x), m)?;
            let h = c.bin(Umulhi, x1, mv);
            if post > 0 { c.bin_imm(Ushr, h, post as u128) } else { Some(h) }
        }
        UMagic::Add { m, post } => {
            let mv = c.konst(c.ty(x), m)?;
            let t = c.bin(Umulhi, x, mv);
            let d = c.bin(Isub, x, t);
            let d1 = c.bin_imm(Ushr, d, 1)?;
            let s = c.bin(Iadd, d1, t);
            if post > 0 { c.bin_imm(Ushr, s, post as u128) } else { Some(s) }
        }
    }
}

/// `a / k` (signed, |k| >= 2).
fn sdiv_const(c: &mut Cx, a: Value, k: i128) -> Option<Value> {
    use BinaryOp::*;
    let ty = c.ty(a);
    let w = ty.bits();
    if w == 128 {
        return None;
    }
    let ak = k.unsigned_abs();
    if ak.is_power_of_two() {
        let s = ak.trailing_zeros();
        if s >= w {
            return None;
        }
        // q = (a + ((a >>s (w-1)) >>u (w-s))) >>s s
        let sign = c.bin_imm(Sshr, a, (w - 1) as u128)?;
        let bias = c.bin_imm(Ushr, sign, (w - s) as u128)?;
        let t = c.bin(Iadd, a, bias);
        let q = c.bin_imm(Sshr, t, s as u128)?;
        return Some(if k < 0 { c.ins(InstData::Unary { op: UnaryOp::Ineg, ty, arg: q }, ty) } else { q });
    }
    if w < 32 {
        let x = c.ins(InstData::Unary { op: UnaryOp::Sext, ty: Type::I32, arg: a }, Type::I32);
        let q = sdiv_magic(c, x, k as i64, 32)?;
        return Some(c.ins(InstData::Unary { op: UnaryOp::Trunc, ty, arg: q }, ty));
    }
    sdiv_magic(c, a, k as i64, w)
}

fn sdiv_magic(c: &mut Cx, x: Value, k: i64, n: u32) -> Option<Value> {
    use BinaryOp::*;
    let ty = c.ty(x);
    let (m, s) = magic::signed(k, n);
    let ms = sext(ty, m);
    let mv = c.konst(ty, m)?;
    let mut q = c.bin(Smulhi, x, mv);
    if k > 0 && ms < 0 {
        q = c.bin(Iadd, q, x);
    }
    if k < 0 && ms > 0 {
        q = c.bin(Isub, q, x);
    }
    if s > 0 {
        q = c.bin_imm(Sshr, q, s as u128)?;
    }
    let t = c.bin_imm(Ushr, q, (n - 1) as u128)?;
    Some(c.bin(Iadd, q, t))
}

fn simplify_overflow(c: &mut Cx, op: OverflowOp, [a, b]: [Value; 2]) -> Act {
    use OverflowOp::*;
    let ty = c.ty(a);
    let (ca, cb) = (c.ic(a), c.ic(b));
    if let (Some(x), Some(y)) = (ca, cb) {
        let (r, o) = fold::overflow(op, ty, x, y);
        if let (Some(v), Some(fl)) = (c.konst(ty, r), c.konst(Type::I8, o as u128)) {
            return Act::Replace2(v, fl);
        }
        return Act::Keep;
    }
    let commutative = matches!(op, Uadd | Sadd | Umul | Smul);
    if commutative && ca.is_some() {
        return Act::Rewrite(InstData::Overflow { op, args: [b, a] });
    }
    if matches!(op, Usub | Ssub)
        && a == b
        && let (Some(value), Some(flag)) = (c.konst(ty, 0), c.konst(Type::I8, 0))
    {
        return Act::Replace2(value, flag);
    }
    if let Some(k) = cb {
        let keep = match op {
            Uadd | Sadd | Usub | Ssub => k == 0,
            Umul | Smul => k == 1,
        };
        if keep && let Some(z) = c.konst(Type::I8, 0) {
            return Act::Replace2(a, z);
        }
        if matches!(op, Umul | Smul)
            && k == 0
            && let Some(z) = c.konst(Type::I8, 0)
        {
            return Act::Replace2(b, z);
        }
        // `x * 2^n`, unsigned (`Layout::array::<T>(len)`, a capacity times
        // the size of an element): a shift, and it overflows when one of
        // the top `n` bits of `x` is set. No multiplication, no high half.
        if op == Umul && k.is_power_of_two() && ty.is_int() && ty.bits() <= 64 {
            let (n, bits) = (k.trailing_zeros(), ty.bits());
            if n >= 1
                && n < bits
                && let (Some(p), Some(hi), Some(z)) =
                    (c.bin_imm(BinaryOp::Ishl, a, n as u128), c.bin_imm(BinaryOp::Ushr, a, (bits - n) as u128), c.konst(ty, 0))
            {
                let o = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [hi, z] }, Type::I8);
                return Act::Replace2(p, o);
            }
        }
    }
    let plain = match op {
        Uadd if umax_of(c.f, a, 0) <= mask(ty, u128::MAX) - umax_of(c.f, b, 0) => Some(BinaryOp::Iadd),
        Usub if unsigned_min(c, a, 0) >= umax_of(c.f, b, 0) => Some(BinaryOp::Isub),
        Sadd | Ssub => {
            let (alo, ahi) = signed_bounds(c, a);
            let (blo, bhi) = signed_bounds(c, b);
            let (plain, low_rhs, high_rhs) = if op == Sadd { (BinaryOp::Iadd, blo, bhi) } else { (BinaryOp::Isub, bhi, blo) };
            // The extremal sums or differences bound all the mathematical
            // results. `overflow` also checks the endpoints at width 128.
            (!fold::overflow(op, ty, alo, low_rhs).1 && !fold::overflow(op, ty, ahi, high_rhs).1).then_some(plain)
        }
        _ => None,
    };
    if let Some(plain) = plain && let Some(z) = c.konst(Type::I8, 0) {
        return Act::Replace2(c.bin(plain, a, b), z);
    }
    Act::Keep
}

fn unsigned_min(c: &Cx, v: Value, depth: u32) -> u128 {
    if depth > 4 {
        return 0;
    }
    match c.def(v) {
        Some(InstData::Iconst { .. }) => c.ic(v).unwrap(),
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => unsigned_min(c, arg, depth + 1),
        Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Umax, args: [a, b] }) => {
            unsigned_min(c, a, depth + 1).max(unsigned_min(c, b, depth + 1))
        }
        Some(InstData::Select { args: [a, b], .. }) => unsigned_min(c, a, depth + 1).min(unsigned_min(c, b, depth + 1)),
        _ => 0,
    }
}

/// Signed lower and upper bounds represented by their original type's bits.
fn signed_bounds(c: &Cx, v: Value) -> (u128, u128) {
    if let Some(k) = c.ic(v) {
        return (k, k);
    }
    let ty = c.ty(v);
    let hi = umax_of(c.f, v, 0);
    if hi <= fold::signed_max_bits(ty) {
        return (0, hi);
    }
    let from = match c.def(v) {
        Some(InstData::Unary { op: UnaryOp::Sext, arg, .. }) => c.ty(arg),
        _ => ty,
    };
    let lo = mask(ty, sext(from, fold::signed_min_bits(from)) as u128);
    (lo, fold::signed_max_bits(from))
}

/// `v` is a three-way comparison `(x > y) - (x < y)` (an `Ordering`),
/// possibly extended or truncated: returns `x`, `y`, whether the compares
/// are signed, and `v`'s bits for Less, Equal, Greater.
pub(crate) fn ord3(f: &Function, v: Value, depth: u32) -> Option<(Value, Value, bool, [u128; 3])> {
    let v = f.resolve(v);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Unary { op: op @ (UnaryOp::Sext | UnaryOp::Uext | UnaryOp::Trunc), ty, arg } if depth < 4 => {
            let from = f.value_type(arg);
            let (x, y, s, vals) = ord3(f, arg, depth + 1)?;
            let m = |k: u128| fold::unary(op, from, ty, k);
            Some((x, y, s, [m(vals[0])?, m(vals[1])?, m(vals[2])?]))
        }
        InstData::Binary { op: BinaryOp::Isub, args: [p, q] } => {
            let ty = f.value_type(v);
            if !ty.is_int() {
                return None;
            }
            // Each side: icmp (possibly zero-extended).
            let cmp = |w: Value| -> Option<(IntCC, Value, Value)> {
                let w = f.resolve(w);
                match *f.value_inst_data(w)? {
                    InstData::Icmp { cc, args: [a, b] } => Some((cc, f.resolve(a), f.resolve(b))),
                    InstData::Unary { op: UnaryOp::Uext, arg, .. } => match *f.value_inst_data(f.resolve(arg))? {
                        InstData::Icmp { cc, args: [a, b] } => Some((cc, f.resolve(a), f.resolve(b))),
                        _ => None,
                    },
                    _ => None,
                }
            };
            let (c1, a1, b1) = cmp(p)?;
            let (mut c2, a2, b2) = cmp(q)?;
            if (a2, b2) == (b1, a1) {
                c2 = c2.swap();
            } else if (a2, b2) != (a1, b1) {
                return None;
            }
            let k = |x: i64| mask(ty, x as i128 as u128);
            match (c1, c2) {
                (IntCC::Sgt, IntCC::Slt) | (IntCC::Ugt, IntCC::Ult) => Some((a1, b1, c1.is_signed(), [k(-1), k(0), k(1)])),
                (IntCC::Slt, IntCC::Sgt) | (IntCC::Ult, IntCC::Ugt) => Some((a1, b1, c1.is_signed(), [k(1), k(0), k(-1)])),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Value of `v` if it is an i128 constant expression (constants combined
/// with `bor`/`band`/`bxor`/`ishl`/`ushr`/`iadd`: wide constants are built
/// that way since `iconst` holds 64 bits).
fn const128(f: &Function, v: Value, depth: u32) -> Option<u128> {
    if depth > 8 {
        return None;
    }
    let v = f.resolve(v);
    if let Some((_, k)) = const_of(f, v) {
        return Some(k);
    }
    let InstData::Binary { op, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let ty = f.value_type(v);
    let (x, y) = (const128(f, a, depth + 1)?, const128(f, b, depth + 1)?);
    fold::binary(op, ty, x, y)
}

/// A test `p` of the value of a three-way comparison `t` (see [`ord3`]):
/// a constant, or the compare of its operands.
pub(crate) fn ord_test(f: &Function, t: Value, p: impl Fn(u128) -> bool) -> Option<Result<bool, InstData>> {
    let (x, y, signed, vals) = ord3(f, t, 0)?;
    let r = vals.map(p);
    let s = signed;
    let new_cc = match r {
        [a, b, d] if a == b && b == d => return Some(Ok(a)),
        [true, false, false] => if s { IntCC::Slt } else { IntCC::Ult },
        [false, false, true] => if s { IntCC::Sgt } else { IntCC::Ugt },
        [true, true, false] => if s { IntCC::Sle } else { IntCC::Ule },
        [false, true, true] => if s { IntCC::Sge } else { IntCC::Uge },
        [false, true, false] => IntCC::Eq,
        [true, false, true] => IntCC::Ne,
        _ => return None,
    };
    Some(Err(InstData::Icmp { cc: new_cc, args: [x, y] }))
}

/// `k` holds the most significant bits of the integer type `ty` (a run of
/// ones from the top bit down, neither empty nor all of `ty`), so
/// `(x & k) == k` is just `x >= k`.
fn high_mask(k: u128, ty: Type) -> bool {
    if !ty.is_int() {
        return false;
    }
    let width = ty.bits();
    let all = if width >= 128 { u128::MAX } else { (1u128 << width) - 1 };
    let m = k & all;
    let low = all ^ m;
    m != 0 && low != 0 && low & low.wrapping_add(1) == 0
}

fn simplify_icmp(c: &mut Cx, cc: IntCC, [a, b]: [Value; 2]) -> Act {
    let ty = c.ty(a);
    let ca = c.ic(a);
    let cb = c.ic(b);
    let res = |c: &mut Cx, x: bool| c.konst(Type::I8, x as u128).map_or(Act::Keep, Act::Replace);
    if let (Some(x), Some(y)) = (ca, cb) {
        return res(c, fold::icmp(cc, ty, x, y));
    }
    // (x & C) == C  =>  x >= C (and != becomes <) when C is a mask of the
    // high bits: every bit of C sits above every bit outside it, so x has
    // all of the bits of C set exactly when x is at least C. NaN-boxing tag
    // tests (`(bits & BOX_MASK) == BOX_MASK`) are the common case.
    if matches!(cc, IntCC::Eq | IntCC::Ne) {
        let band = |v: Value| -> Option<(Value, Value)> {
            let v = c.f.resolve(v);
            match *c.f.value_inst_data(v)? {
                InstData::Binary { op: BinaryOp::Band, args: [p, q] } => {
                    if c.ic(q).is_some() {
                        Some((p, q))
                    } else if c.ic(p).is_some() {
                        Some((q, p))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let Some((x, m, k)) = band(a).map(|(x, m)| (x, m, b)).or_else(|| band(b).map(|(x, m)| (x, m, a)))
            && let Some(mask) = c.ic(m)
            && c.ic(k) == Some(mask)
            && high_mask(mask, ty)
        {
            let cc = if cc == IntCC::Eq { IntCC::Uge } else { IntCC::Ult };
            return Act::Rewrite(InstData::Icmp { cc, args: [x, m] });
        }
    }
    // (x ^ y) ==/!= 0  =>  x ==/!= y
    if matches!(cc, IntCC::Eq | IntCC::Ne)
        && cb == Some(0)
        && let Some(&InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }) = c.f.value_inst_data(c.f.resolve(a))
    {
        return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
    }
    // Same-slot pointer equality cancellation:
    // `(stack_addr ss+o1) + x ==/!= (stack_addr ss+o2)` => `x ==/!= (o2 - o1)`
    // (modular addition cancels identical bases unconditionally; also removes
    // dead dynamic end-pointer uses after unrolling slice iterators, enabling SROA).
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty.is_int() && ty.bits() <= 64 {
        let split_slot = |v: Value| -> Option<(StackSlot, i64, Option<Value>)> {
            let v = c.f.resolve(v);
            match c.def(v)? {
                InstData::StackAddr { slot, offset } => Some((slot, i64::from(offset), None)),
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    if let Some(InstData::StackAddr { slot, offset }) = c.def(x) {
                        Some((slot, i64::from(offset), Some(y)))
                    } else if let Some(InstData::StackAddr { slot, offset }) = c.def(y) {
                        Some((slot, i64::from(offset), Some(x)))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let (Some((sa, oa, da)), Some((sb, ob, db))) = (split_slot(a), split_slot(b))
            && sa == sb
        {
            match (da, db) {
                (None, None) => {
                    let eq = mask(ty, oa as u64 as u128) == mask(ty, ob as u64 as u128);
                    return res(c, if cc == IntCC::Eq { eq } else { !eq });
                }
                (Some(x), None) => {
                    if let Some(k) = c.konst(ty, mask(ty, ob.wrapping_sub(oa) as u64 as u128)) {
                        return Act::Rewrite(InstData::Icmp { cc, args: [x, k] });
                    }
                }
                (None, Some(y)) => {
                    if let Some(k) = c.konst(ty, mask(ty, oa.wrapping_sub(ob) as u64 as u128)) {
                        return Act::Rewrite(InstData::Icmp { cc, args: [y, k] });
                    }
                }
                (Some(x), Some(y)) if oa == ob => {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
                }
                _ => {}
            }
        }
    }
    // `(C & (1 << x)) ==/!= 0` on i128 with a constant C (an
    // ASCII class bitmap, `unicode-ident`'s ASCII_CONTINUE): test the bit in
    // the right 64-bit half.
    if ty == Type::I128 && matches!(cc, IntCC::Eq | IntCC::Ne) && (ca == Some(0) || cb == Some(0)) {
        let t = if cb == Some(0) { a } else { b };
        if let Some(&InstData::Binary { op: BinaryOp::Band, args: [p, q] }) = c.f.value_inst_data(c.f.resolve(t)) {
            for (m, sh) in [(p, q), (q, p)] {
                let Some(k) = const128(c.f, m, 0) else { continue };
                let Some(&InstData::Binary { op: BinaryOp::Ishl, args: [one, x] }) = c.f.value_inst_data(c.f.resolve(sh)) else { continue };
                // (Shift amounts are taken modulo 128.)
                if c.ic(one) != Some(1) {
                    continue;
                }
                let x64 = c.ins(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I64, arg: x }, Type::I64);
                let (Some(lo), Some(hi), Some(c64), Some(c63), Some(one64)) = (
                    c.konst(Type::I64, k & u64::MAX as u128),
                    c.konst(Type::I64, k >> 64),
                    c.konst(Type::I64, 64),
                    c.konst(Type::I64, 63),
                    c.konst(Type::I64, 1),
                ) else {
                    continue;
                };
                let b6 = c.bin(BinaryOp::Band, x64, c64);
                let Some(z0) = c.konst(Type::I64, 0) else { continue };
                let up = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [b6, z0] }, Type::I8);
                let half = c.ins(InstData::Select { cond: up, args: [hi, lo] }, Type::I64);
                let s6 = c.bin(BinaryOp::Band, x64, c63);
                let sh2 = c.bin(BinaryOp::Ushr, half, s6);
                let bit = c.bin(BinaryOp::Band, sh2, one64);
                let Some(z) = c.konst(Type::I64, 0) else { continue };
                return Act::Rewrite(InstData::Icmp { cc, args: [bit, z] });
            }
        }
    }
    // A three-way comparison against a constant: compare the operands; a
    // select between such values (or constants): compare each arm.
    for (t, k, cc2) in [(a, cb, cc), (b, ca, cc.swap())] {
        let Some(k) = k else { continue };
        // An interval or two-key test can insert an offset or mask
        // before control-flow simplification exposes the Ordering.
        let (t, adjust) = match c.def(t) {
            Some(InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Band), args: [x, y] })
                if let Some(imm) = c.ic(y) =>
            {
                (x, Some((op, imm)))
            }
            _ => (t, None),
        };
        let test = |v| {
            let v = adjust.map_or(v, |(op, imm)| fold::binary(op, ty, v, imm).unwrap());
            fold::icmp(cc2, ty, v, k)
        };
        if let Some(r) = ord_test(c.f, t, test) {
            return match r {
                Ok(x) => res(c, x),
                Err(d) => Act::Rewrite(d),
            };
        }
        let Some(&InstData::Select { cond, args: [p, q] }) = c.f.value_inst_data(c.f.resolve(t)) else { continue };
        if let (Some(p), Some(q)) = (c.ic(p), c.ic(q)) {
            let (p, q) = (test(p), test(q));
            if p == q {
                return res(c, p);
            }
            if p && is_bool(c.f, cond) {
                return Act::Replace(cond);
            }
            // Select accepts any integer condition. Preserve its full
            // zero/nonzero test when producing an i8 comparison result.
            let Some(z) = c.konst(c.ty(cond), 0) else { return Act::Keep };
            return Act::Rewrite(InstData::Icmp { cc: if p { IntCC::Ne } else { IntCC::Eq }, args: [cond, z] });
        }
        let (rp, rq) = (ord_test(c.f, p, test), ord_test(c.f, q, test));
        let arm = |c: &mut Cx, v: Value, r: Option<Result<bool, InstData>>| -> Option<Value> {
            match r {
                Some(Ok(x)) => c.konst(Type::I8, x as u128),
                Some(Err(d)) => Some(c.ins(d, Type::I8)),
                None => {
                    let x = c.ic(v)?;
                    c.konst(Type::I8, test(x) as u128)
                }
            }
        };
        if rp.is_none() && rq.is_none() {
            continue;
        }
        if (rp.is_none() && c.ic(p).is_none()) || (rq.is_none() && c.ic(q).is_none()) {
            continue;
        }
        let (Some(ip), Some(iq)) = (arm(c, p, rp), arm(c, q, rq)) else { continue };
        return Act::Rewrite(InstData::Select { cond, args: [ip, iq] });
    }
    if a == b {
        return res(c, matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge));
    }
    if let Some(InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg: x, .. }) = c.def(a)
        && let Some(InstData::Unary { op, arg: y, .. }) = c.def(b)
        && ext == op && c.ty(x) == c.ty(y)
    {
        // Zero extension puts the source's unsigned order in the wider
        // type's nonnegative range. Sign extension preserves both orders.
        let cc = if ext == UnaryOp::Uext {
            match cc {
                IntCC::Slt => IntCC::Ult,
                IntCC::Sle => IntCC::Ule,
                IntCC::Sgt => IntCC::Ugt,
                IntCC::Sge => IntCC::Uge,
                _ => cc,
            }
        } else {
            cc
        };
        return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
    }
    // Two addresses into the same symbol (`symbol_addr @s+k`, through
    // constant adds): equality is decided by the offsets.
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty == Type::I64 {
        let (ba, oa) = crate::alias::decompose(c.f, a, 0);
        let (bb, ob) = crate::alias::decompose(c.f, b, 0);
        if let (crate::alias::Base::Sym(x), crate::alias::Base::Sym(y)) = (ba, bb)
            && x == y
        {
            return res(c, (oa == ob) == (cc == IntCC::Eq));
        }
    }
    // `x - k > x` holds only when the subtraction wraps: `x < k` (the
    // start `len - k` of a slice tested against `len`: a test of `len`
    // above then decides it). Not the wrap test of a sum, `x + k < x`:
    // that one is an `adds` and a branch.
    if ca.is_none() && cb.is_none() && ty.is_int() && ty != Type::I128 && matches!(cc, IntCC::Ugt | IntCC::Ule | IntCC::Ult | IntCC::Uge) {
        for (sum, x, cc) in [(a, b, cc), (b, a, cc.swap())] {
            if let Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = c.def(c.f.resolve(sum))
                && c.f.resolve(p) == c.f.resolve(x)
                && let Some(k) = c.ic(q)
                && k > fold::signed_max_bits(ty)
            {
                // No wrap is `x >= -k`; with it the "sum" is above `x`.
                let wraps = matches!(cc, IntCC::Ugt | IntCC::Uge);
                if let Some(kv) = c.konst(ty, mask(ty, k.wrapping_neg())) {
                    return Act::Rewrite(InstData::Icmp { cc: if wraps { IntCC::Ult } else { IntCC::Uge }, args: [x, kv] });
                }
            }
        }
    }
    if ca.is_some() {
        return Act::Rewrite(InstData::Icmp { cc: cc.swap(), args: [b, a] });
    }
    let Some(k) = cb else { return Act::Keep };
    if k == 0 && known_nonzero(c.f, c.decls, a) {
        match cc {
            IntCC::Eq | IntCC::Ule => return res(c, false),
            IntCC::Ne | IntCC::Ugt => return res(c, true),
            _ => {}
        }
    }
    let all = mask(ty, u128::MAX);
    let smin = fold::signed_min_bits(ty);
    let smax = fold::signed_max_bits(ty);
    // Trivially true/false comparisons against the type's extremes.
    match (cc, k) {
        (IntCC::Ult, 0) => return res(c, false),
        (IntCC::Ugt, _) if k == all => return res(c, false),
        (IntCC::Uge, 0) => return res(c, true),
        (IntCC::Ule, _) if k == all => return res(c, true),
        (IntCC::Slt, _) if k == smin => return res(c, false),
        (IntCC::Sge, _) if k == smin => return res(c, true),
        (IntCC::Sle, _) if k == smax => return res(c, true),
        (IntCC::Sgt, _) if k == smax => return res(c, false),
        _ => {}
    }
    // Range facts.
    let um = umax_of(c.f, a, 0);
    if let Some(t) = icmp_unsigned_limit(cc, um, k) {
        return res(c, t);
    }
    if cc.is_signed() && um <= smax {
        let lo = fold::icmp(cc, ty, 0, k);
        if lo == fold::icmp(cc, ty, um, k) {
            return res(c, lo);
        }
    }
    // Canonical forms.
    match (cc, k) {
        (IntCC::Ult, 1) | (IntCC::Ule, 0) => {
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [a, z] });
            }
        }
        (IntCC::Ugt, 0) | (IntCC::Uge, 1) => {
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Icmp { cc: IntCC::Ne, args: [a, z] });
            }
        }
        _ => {}
    }
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty.is_int() {
        let maybe = possible_bits(c.f, a, 0);
        // A bit of `k` that `a` cannot have: never equal (`x & 0xf0 == 1`).
        if k & !maybe != 0 {
            return res(c, cc == IntCC::Ne);
        }
    }
    if matches!(cc, IntCC::Eq | IntCC::Ne) {
        let da = c.def(a);
        // Boolean producers compared with 0/1.
        if is_bool(c.f, a) && (k == 0 || k == 1) {
            let same = (cc == IntCC::Ne) == (k == 0);
            if same {
                return Act::Replace(a);
            }
            match da {
                Some(InstData::Icmp { cc: icc, args }) => {
                    return Act::Rewrite(InstData::Icmp { cc: icc.inverse(), args });
                }
                Some(InstData::Fcmp { cc: fcc, args }) => {
                    let inv = match fcc {
                        FloatCC::Eq => Some(FloatCC::Ne),
                        FloatCC::Ne => Some(FloatCC::Eq),
                        FloatCC::Ord => Some(FloatCC::Uno),
                        FloatCC::Uno => Some(FloatCC::Ord),
                        _ => None,
                    };
                    if let Some(inv) = inv {
                        return Act::Rewrite(InstData::Fcmp { cc: inv, args });
                    }
                }
                _ => {}
            }
        }
        match da {
            Some(InstData::Unary { op: UnaryOp::Uext, arg: y, .. }) => {
                let yt = c.ty(y);
                if k > mask(yt, u128::MAX) {
                    return res(c, cc == IntCC::Ne);
                }
                if let Some(kv) = c.konst(yt, k) {
                    return Act::Rewrite(InstData::Icmp { cc, args: [y, kv] });
                }
            }
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                if let Some(k1) = c.ic(y)
                    && let Some(kv) = c.konst(ty, k.wrapping_sub(k1))
                {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, kv] });
                }
            }
            Some(InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) if k == 0 => {
                // `(x - y) == 0` <=> `x == y` unconditionally in modular arithmetic.
                return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
            }
            Some(InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }) => {
                if let Some(k1) = c.ic(y)
                    && let Some(kv) = c.konst(ty, k ^ k1)
                {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, kv] });
                }
                if k == 0 {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
                }
            }
            // Niche-decoded discriminants: (c ? x : k2) == k with k2 != k
            // is c && x == k (and the mirrored form).
            Some(InstData::Select { cond, args: [x, y] }) => {
                let arm = match (c.ic(x), c.ic(y)) {
                    (_, Some(k2)) if k2 != k => Some((cond, x, false)),
                    (Some(k1), _) if k1 != k => Some((cond, y, true)),
                    _ => None,
                };
                if let Some((cond, v, negate)) = arm {
                    let kv = c.konst(ty, k).unwrap();
                    let e = c.ins(InstData::Icmp { cc: IntCC::Eq, args: [v, kv] }, Type::I8);
                    let cond = if negate {
                        let z = c.konst(c.ty(cond), 0).unwrap();
                        c.ins(InstData::Icmp { cc: IntCC::Eq, args: [cond, z] }, Type::I8)
                    } else if !is_bool(c.f, cond) {
                        let z = c.konst(c.ty(cond), 0).unwrap();
                        c.ins(InstData::Icmp { cc: IntCC::Ne, args: [cond, z] }, Type::I8)
                    } else {
                        cond
                    };
                    let both = c.bin(BinaryOp::Band, cond, e);
                    if cc == IntCC::Eq {
                        return Act::Replace(both);
                    }
                    let z = c.konst(Type::I8, 0).unwrap();
                    return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [both, z] });
                }
            }
            _ => {}
        }
    }
    Act::Keep
}

/// Evaluate a comparison when `v == k`. If both expressions are offsets
/// of the same integer, the substitution holds modulo that integer's width.
/// In a decoded niche tag, e.g. `(x-9 <= 2) ? x-8 : 0`, substituting 8
/// proves that the true arm cannot be zero.
fn compare_at(f: &Function, cmp: Value, v: Value, k: u128) -> Option<bool> {
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(cmp)? else { return None };
    let (x, cc, bound) = match iconst_of(f, y) {
        Some((_, k)) => (x, cc, k),
        None => (y, cc.swap(), iconst_of(f, x)?.1),
    };
    let split = |v| match f.value_inst_data(v).copied() {
        Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => iconst_of(f, q).map_or((v, 0), |(_, off)| (p, off)),
        _ => (v, 0),
    };
    let (xb, xo) = split(x);
    let (vb, vo) = if xb == v { (v, 0) } else { split(v) };
    if vb != xb { return None; }
    let ty = f.value_type(x);
    Some(fold::icmp(cc, ty, mask(ty, k.wrapping_sub(vo).wrapping_add(xo)), bound))
}

/// Result of matching a two-sided signed range check `(x >=s 0) && (x <s/<=s/<u/<=u n)`
/// (or its `||` dual), including widened `x` (`sext`/`uext`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct NonnegUpperMatch {
    /// Value compared in the combined unsigned check (`f.value_type(x) == f.value_type(n)`).
    pub(crate) x: Value,
    /// Upper bound value.
    pub(crate) n: Value,
    /// Combined unsigned comparison (`Ult`/`Ule` for `&&`, `Uge`/`Ugt` for `||`).
    pub(crate) combined: IntCC,
    /// Type whose `signed_max_bits` the upper bound `n` must not exceed.
    /// Equal to `f.value_type(n)` unless `x` is a `uext` of a narrower signed
    /// value, in which case `n` must fit in that narrower type's signed max.
    pub(crate) bound_ty: Type,
}

/// True if `v` is provably non-negative as a signed integer (its sign bit is 0).
pub(crate) fn is_nonnegative(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    ty.is_int() && umax_of(f, v, 0) <= fold::signed_max_bits(ty)
}

/// Matches a two-sided signed range check `(x >=s 0) && (x <s n)` (or `<=s`,
/// `<u`, `<=u`, or `||` dual `(x <s 0) || (x >=s n)` / `>s` / `>=u` / `>u`),
/// including when the upper check compares `sext(x)` or `uext(x)` in a wider
/// integer type.
/// Does not check `n <= signed_max_bits(bound_ty)` (the caller verifies from
/// static `umax` or dominating facts).
pub(crate) fn match_nonneg_upper_check(
    f: &Function,
    cc1: IntCC,
    args1: [Value; 2],
    cc2: IntCC,
    args2: [Value; 2],
    outside: bool,
) -> Option<NonnegUpperMatch> {
    use IntCC::*;
    let (cc1, cc2) = if outside { (cc1.inverse(), cc2.inverse()) } else { (cc1, cc2) };
    let a1 = [f.resolve(args1[0]), f.resolve(args1[1])];
    let a2 = [f.resolve(args2[0]), f.resolve(args2[1])];
    let is_sge_zero = |cc: IntCC, args: [Value; 2]| -> Option<Value> {
        let ty = f.value_type(args[0]);
        if !ty.is_int() {
            return None;
        }
        let neg1 = mask(ty, u128::MAX);
        match cc {
            Sge if iconst_of(f, args[1]).is_some_and(|(_, k)| k == 0) => Some(args[0]),
            Sgt if iconst_of(f, args[1]).is_some_and(|(_, k)| k == neg1) => Some(args[0]),
            Sle if iconst_of(f, args[0]).is_some_and(|(_, k)| k == 0) => Some(args[1]),
            Slt if iconst_of(f, args[0]).is_some_and(|(_, k)| k == neg1) => Some(args[1]),
            _ => None,
        }
    };
    // Match `cand` against `x`: exact match, `sext(x)` (bound_ty = ty(cand)),
    // or `uext(x)` (bound_ty = ty(x)).
    let matches_x = |x: Value, cand: Value| -> Option<Type> {
        if cand == x {
            return Some(f.value_type(cand));
        }
        match f.value_inst_data(cand) {
            Some(&InstData::Unary { op: UnaryOp::Sext, arg, .. }) if f.resolve(arg) == x => {
                Some(f.value_type(cand))
            }
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.resolve(arg) == x => {
                Some(f.value_type(x))
            }
            _ => None,
        }
    };
    let is_upper_of = |x: Value, cc: IntCC, args: [Value; 2]| -> Option<(Value, Value, bool, Type)> {
        if matches!(cc, Slt | Sle | Ult | Ule)
            && let Some(bound_ty) = matches_x(x, args[0])
        {
            Some((args[0], args[1], matches!(cc, Slt | Ult), bound_ty))
        } else if matches!(cc, Sgt | Sge | Ugt | Uge)
            && let Some(bound_ty) = matches_x(x, args[1])
        {
            Some((args[1], args[0], matches!(cc, Sgt | Ugt), bound_ty))
        } else {
            None
        }
    };
    for ((lc, la), (uc, ua)) in [((cc1, a1), (cc2, a2)), ((cc2, a2), (cc1, a1))] {
        if let Some(x) = is_sge_zero(lc, la)
            && let Some((x_cmp, n, strict, bound_ty)) = is_upper_of(x, uc, ua)
            && f.value_type(n) == f.value_type(x_cmp)
            && f.value_type(n).is_int()
        {
            let combined = match (strict, outside) {
                (true, false) => Ult,
                (false, false) => Ule,
                (true, true) => Uge,
                (false, true) => Ugt,
            };
            return Some(NonnegUpperMatch { x: x_cmp, n, combined, bound_ty });
        }
    }
    None
}

fn combine_compares(c: &mut Cx, op: BinaryOp, a: Value, b: Value) -> Option<Act> {
    use IntCC::*;
    let outside = op == BinaryOp::Bor;
    // Signed two-sided range check `(x >= 0) && (x < n)` (or `<=`, `<u`, `<=u`,
    // or `||` dual) with a provably bounded upper bound `n` -> single `x ult n`
    // (or `ule`/`uge`/`ugt`). This is a 1-for-1 replacement of the `band`/`bor`,
    // so it is profitable even when `a` or `b` is shared (e.g. unrolled neighbor
    // rows sharing `nr >= 0`).
    if let (Some(InstData::Icmp { cc: cc1, args: a1 }), Some(InstData::Icmp { cc: cc2, args: a2 })) = (c.def(a), c.def(b))
        && let Some(m) = match_nonneg_upper_check(c.f, cc1, a1, cc2, a2, outside)
        && umax_of(c.f, m.n, 0) <= fold::signed_max_bits(m.bound_ty)
    {
        return Some(Act::Rewrite(InstData::Icmp { cc: m.combined, args: [m.x, m.n] }));
    }
    let cmp = |c: &Cx, v: Value| match c.def(v) {
        Some(InstData::Icmp { cc, args: [x, y] }) => {
            if let Some(k) = c.ic(y) { Some((cc, x, k)) } else { c.ic(x).map(|k| (cc.swap(), y, k)) }
        }
        _ => None,
    };
    let (left, right) = (cmp(c, a)?, cmp(c, b)?);
    if !outside {
        // An equality decides a second comparison of the same value or
        // of an offset from it.
        for ((cc, x, k), keep, other) in [(left, a, b), (right, b, a)] {
            if cc == Eq && let Some(matches) = compare_at(c.f, other, x, k) {
                return Some(if matches { Act::Replace(keep) } else { Act::Replace(c.konst(Type::I8, 0)?) });
            }
        }
    }

    let ((cc1, x, k1), (cc2, y, k2)) = (left, right);
    if x != y || !c.single_use(a) || !c.single_use(b) {
        return None;
    }
    let ty = c.ty(x);
    let (cc1, cc2) = if outside { (cc1.inverse(), cc2.inverse()) } else { (cc1, cc2) };
    if cc1 == Ne && cc2 == Ne {
        // Two keys differing in one bit share a masked key, for example
        // ASCII upper- and lowercase letters. Adjacent keys share a range.
        let diff = k1 ^ k2;
        if diff == 1 && k1.min(k2) == 0 {
            return range_check(c, x, 0, 1, !outside);
        }
        if diff.is_power_of_two() {
            let k = c.konst(ty, k1 & k2)?;
            let key = c.bin_imm(BinaryOp::Band, x, !diff)?;
            return Some(Act::Rewrite(InstData::Icmp { cc: if outside { Eq } else { Ne }, args: [key, k] }));
        }
        for (lo, hi) in [(k1, k2), (k2, k1)] {
            if mask(ty, lo.wrapping_add(1)) == hi {
                return range_check(c, x, lo, hi, !outside);
            }
        }
        return None;
    }

    let (lo, hi, signed) = fold::inclusive_bounds(ty, (cc1, k1), (cc2, k2))
        .or_else(|| fold::inclusive_bounds(ty, (cc2, k2), (cc1, k1)))?;
    if fold::icmp(if signed { Sgt } else { Ugt }, ty, lo, hi) {
        return Some(Act::Replace(c.konst(Type::I8, outside as u128)?));
    }
    range_check(c, x, lo, hi, outside)
}

/// The modular distance from `lo` is at most the distance to `hi` for
/// exactly the values in the interval. This also works across signed zero.
fn range_check(c: &mut Cx, x: Value, lo: u128, hi: u128, outside: bool) -> Option<Act> {
    use IntCC::*;
    let ty = c.ty(x);
    let span = mask(ty, hi.wrapping_sub(lo));
    if span == mask(ty, u128::MAX) {
        return Some(Act::Replace(c.konst(Type::I8, !outside as u128)?));
    }
    let (value, bound, cc) = if span == 0 {
        (x, lo, if outside { Ne } else { Eq })
    } else {
        let value = if lo == 0 {
            x
        } else if ty == Type::I128 {
            // Legalization expands a wide add and compare into several ops.
            return None;
        } else {
            c.bin_imm(BinaryOp::Iadd, x, lo.wrapping_neg())?
        };
        (value, span, if outside { Ugt } else { Ule })
    };
    let bound = c.konst(ty, bound)?;
    Some(Act::Rewrite(InstData::Icmp { cc, args: [value, bound] }))
}

/// `v` is nonzero exactly when bit `k` of `x` is set: `x & (1 << k)`,
/// `(x >> s) & (1 << j)` (k = s + j), or such a 0/1 value compared with 1
/// (or anything of the kind compared with 0).
fn tested_bit(c: &Cx, v: Value) -> Option<(Value, u32)> {
    let mut t = v;
    if let Some(InstData::Icmp { cc, args: [p, q] }) = c.def(t) {
        let (p, q) = if c.ic(p).is_some() { (q, p) } else { (p, q) };
        let k = c.ic(q)?;
        match cc {
            IntCC::Eq if k == 1 && umax_of(c.f, p, 0) <= 1 => t = p,
            IntCC::Ne if k == 0 => t = p,
            _ => return None,
        }
    }
    let InstData::Binary { op: BinaryOp::Band, args: [u, m] } = c.def(t)? else { return None };
    let (u, m) = if c.ic(u).is_some() { (m, u) } else { (u, m) };
    let m = c.ic(m)?;
    if !m.is_power_of_two() {
        return None;
    }
    let bit = m.trailing_zeros();
    if let Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, s] }) = c.def(u)
        && let Some(s) = c.ic(s)
        && s + (bit as u128) < c.ty(x).bits() as u128
    {
        return Some((c.f.resolve(x), bit + s as u32));
    }
    Some((c.f.resolve(u), bit))
}

fn simplify_select(c: &mut Cx, cond: Value, a: Value, b: Value) -> Act {
    let ty = c.ty(a);
    if let Some(k) = c.ic(cond) {
        return Act::Replace(if k != 0 { a } else { b });
    }
    if a == b {
        return Act::Replace(a);
    }
    let cmp = c.def(cond);
    let same = |p, q| p == q || iconst_of(c.f, p).is_some_and(|k| iconst_of(c.f, q) == Some(k));
    // `x != y ? x < y : false` is `x < y`: the arm taken when the operands
    // are equal is what the other arm's compare of them gives then (the
    // last step of `a.cmp(b) == Less` on a key of several fields).
    if let Some(InstData::Icmp { cc: ec @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) = cmp {
        let (on_eq, other) = if ec == IntCC::Eq { (a, b) } else { (b, a) };
        // The equality arm gives the same value as the other arm when
        // both compare operands are also the two selected values.
        if (same(x, on_eq) && same(y, other)) || (same(y, on_eq) && same(x, other)) {
            return Act::Replace(other);
        }
        if let (Some(k), Some(InstData::Icmp { cc, args: [p, q] })) = (c.ic(on_eq), c.def(other)) {
            let (x, y, p, q) = (c.f.resolve(x), c.f.resolve(y), c.f.resolve(p), c.f.resolve(q));
            let when_equal = matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge);
            if ((x, y) == (p, q) || (x, y) == (q, p)) && k == when_equal as u128 {
                return Act::Replace(other);
            }
        }
    }
    // Canonicalize clamps with a literal bound. Keep a shared comparison
    // so the select can use the same flags as its peers.
    if matches!(ty, Type::I32 | Type::I64)
        && let Some(InstData::Icmp { mut cc, args: [x, y] }) = cmp
        && c.ic(y).is_some()
        && c.single_use(cond)
    {
        let swapped = same(x, b) && same(y, a);
        if swapped || (same(x, a) && same(y, b)) {
            if swapped {
                cc = cc.swap();
            }
            let op = match cc {
                IntCC::Ult | IntCC::Ule => Some(BinaryOp::Umin),
                IntCC::Ugt | IntCC::Uge => Some(BinaryOp::Umax),
                IntCC::Slt | IntCC::Sle => Some(BinaryOp::Smin),
                IntCC::Sgt | IntCC::Sge => Some(BinaryOp::Smax),
                _ => None,
            };
            if let Some(op) = op {
                return Act::Rewrite(InstData::Binary { op, args: [a, b] });
            }
        }
    }
    match cmp {
        Some(InstData::Icmp { cc: cc @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) if c.ic(y) == Some(0) => {
            let (p, q) = if cc == IntCC::Ne { (a, b) } else { (b, a) };
            return Act::Rewrite(InstData::Select { cond: x, args: [p, q] });
        }
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
            return Act::Rewrite(InstData::Select { cond: arg, args: [a, b] });
        }
        _ => {}
    }
    // One bit kept in place: `(x >> k & 1) == 1 ? 1 << k : 0` is
    // `x & (1 << k)` (a flag copied from one word of bitfields to another).
    if ty.is_int()
        && c.ic(b) == Some(0)
        && let Some(m) = c.ic(a)
        && m.is_power_of_two()
        && let Some((x, k)) = tested_bit(c, cond)
        && c.ty(x) == ty
        && m == 1u128 << k
    {
        return Act::Rewrite(InstData::Binary { op: BinaryOp::Band, args: [x, a] });
    }
    if ty.is_int() && is_bool(c.f, cond) {
        match (c.ic(a), c.ic(b)) {
            (Some(1), Some(0)) => {
                if ty == Type::I8 {
                    return Act::Replace(cond);
                }
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Uext, ty, arg: cond });
            }
            (Some(0), Some(1)) => {
                let Some(one) = c.konst(Type::I8, 1) else { return Act::Keep };
                let n = c.bin(BinaryOp::Bxor, cond, one);
                if ty == Type::I8 {
                    return Act::Replace(n);
                }
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Uext, ty, arg: n });
            }
            _ => {}
        }
        // A materialized boolean condition already supplies the bit an
        // AND/OR needs. Comparisons can feed a select directly as flags.
        if ty == Type::I8 && !matches!(cmp, Some(InstData::Icmp { .. } | InstData::Fcmp { .. })) {
            use BinaryOp::{Band, Bor, Bxor};
            let rule = match (c.ic(a), c.ic(b)) {
                (Some(1), _) => Some((Bor, b, false)),
                (Some(0), _) => Some((Band, b, true)),
                (_, Some(0)) => Some((Band, a, false)),
                (_, Some(1)) => Some((Bor, a, true)),
                _ => None,
            };
            if let Some((op, arm, invert)) = rule
                && is_bool(c.f, arm)
                // Testing a lone mask can feed the select without
                // materializing a boolean to invert for the OR.
                && !(invert && op == Bor && c.single_use(cond) && matches!(cmp, Some(InstData::Binary { op: Band, .. })))
            {
                let cond = if invert && op == Band {
                    c.ins(InstData::Unary { op: UnaryOp::Bnot, ty, arg: cond }, ty)
                } else if invert {
                    let Some(v) = c.bin_imm(Bxor, cond, 1) else { return Act::Keep };
                    v
                } else {
                    cond
                };
                return Act::Rewrite(InstData::Binary { op, args: [cond, arm] });
            }
        }
        // Counting: `c ? x + 1 : x` is `x + c` (and `c ? x : x + 1` is
        // `x + !c`) for a 0/1 condition.
        let plus_one = |c: &Cx, v: Value, x: Value| match c.def(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => {
                (c.f.resolve(p) == x && c.ic(q) == Some(1)) || (c.f.resolve(q) == x && c.ic(p) == Some(1))
            }
            _ => false,
        };
        let (ra, rb) = (c.f.resolve(a), c.f.resolve(b));
        if ty != Type::I8 && plus_one(c, ra, rb) {
            let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: cond }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [rb, e] });
        }
        if ty != Type::I8 && plus_one(c, rb, ra) {
            let Some(one) = c.konst(Type::I8, 1) else { return Act::Keep };
            let n = c.bin(BinaryOp::Bxor, cond, one);
            let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: n }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [ra, e] });
        }
    }
    // Conditional accumulation: `c ? a + x : a` is `a + (c ? x : 0)`, so the
    // accumulator chain is one add (a reduction the unroller can split).
    if ty.is_int() && ty != Type::I128 {
        let (ra, rb) = (c.f.resolve(a), c.f.resolve(b));
        let other = |c: &Cx, v: Value, acc: Value| match c.def(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => {
                if c.f.resolve(p) == acc {
                    Some(c.f.resolve(q))
                } else if c.f.resolve(q) == acc {
                    Some(c.f.resolve(p))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(x) = other(c, ra, rb)
            && let Some(z) = c.konst(ty, 0)
        {
            let s2 = c.ins(InstData::Select { cond, args: [x, z] }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [rb, s2] });
        }
        if let Some(x) = other(c, rb, ra)
            && let Some(z) = c.konst(ty, 0)
        {
            let s2 = c.ins(InstData::Select { cond, args: [z, x] }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [ra, s2] });
        }
    }
    Act::Keep
}

// ------------------------------------------------------------------ vectors

/// Same bits, possibly another type of the same width: `x` itself or a
/// `bitcast` (int <-> float lanes).
fn same_bits(c: &mut Cx, x: Value, ty: Type) -> Act {
    if c.ty(x) == ty {
        Act::Replace(x)
    } else {
        Act::Rewrite(InstData::Unary { op: UnaryOp::Bitcast, ty, arg: x })
    }
}

/// Byte range `[lo, hi)` of lane `lane` of `shape`.
fn lane_bytes(shape: VecShape, lane: u8) -> (u32, u32) {
    let w = shape.lane_bits() / 8;
    (lane as u32 * w, (lane as u32 + 1) * w)
}

/// The two 64-bit halves of `v` are known to be equal.
fn halves_equal(f: &Function, v: Value, depth: u32) -> bool {
    let v = f.resolve(v);
    let Some(d) = f.value_inst_data(v) else { return false };
    let rec = |x: Value| depth > 0 && halves_equal(f, x, depth - 1);
    match *d {
        InstData::Vconst { bits } => bits[0] == bits[1],
        InstData::Splat { .. } => true,
        InstData::VUnary { arg, .. } => rec(arg),
        InstData::VBinary { args: [a, b], .. }
        | InstData::VIcmp { args: [a, b], .. }
        | InstData::VFcmp { args: [a, b], .. } => rec(a) && rec(b),
        InstData::VSelect { args: [m, a, b] } => rec(m) && rec(a) && rec(b),
        // The high half selects the same source bytes as the low half.
        InstData::Shuffle { idx, .. } => (0..8).all(|i| idx[i] == idx[i + 8]),
        _ => false,
    }
}

/// Under `insertlane(v, _, lane)`, a chain of `InsertLane`s of the same
/// 128-bit lanes, each read only by the next, that writes every lane leaves
/// nothing of the vector at its bottom: its last insert, `insertlane(b, y,
/// l)`, can be `splat(y)` (`dup` and `ins`, with neither `b` nor the wait for
/// it, as when the vectorizer refills a loop-carried vector every trip).
/// Returns that insert and its splat, unless `b` is a constant, which a
/// single-lane insert may use for free (`movd` zeroes the other lanes).
fn covering_insert(c: &Cx, shape: VecShape, lane: u8, v: Value) -> Option<(Inst, InstData)> {
    let bits = shape.lane_bits();
    let lanes = shape.lanes() as usize;
    if shape.bits() != 128 || lanes > 16 {
        return None;
    }
    let all: u16 = if lanes == 16 { u16::MAX } else { (1u16 << lanes) - 1 };
    let mut filled: u16 = 1u16 << lane;
    let mut cur = c.f.resolve(v);
    // A chain still short of every lane after twice its lanes is left as is.
    for _ in 0..2 * lanes {
        let Some(InstData::InsertLane { shape: s2, lane: l2, args: [b, y] }) = c.def(cur) else { return None };
        if s2.lane_bits() != bits || s2.bits() != 128 || !c.single_use(cur) {
            return None;
        }
        filled |= 1u16 << l2;
        if filled == all {
            let ValueDef::Result(n, _) = c.f.value_def(cur) else { return None };
            return (c.vc(b).is_none()).then_some((n, InstData::Splat { shape: s2, arg: y }));
        }
        cur = c.f.resolve(b);
    }
    None
}

/// If an `InsertLane` chain (anchored at `src` or a `Splat` for the last
/// remaining lane) writes every lane of `shape` back from the corresponding
/// `ExtractLane` of the same `v128` value `src`, return `Some(src)`.
fn reassembled_vector_source(c: &Cx, shape: VecShape, lane: u8, v: Value, x: Value) -> Option<Value> {
    let bits = shape.lane_bits();
    let extract_src = |val: Value, want_lane: u8| -> Option<Value> {
        let mut cur = c.f.resolve(val);
        if let Some(InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) = c.def(cur) {
            cur = c.f.resolve(arg);
        }
        let Some(InstData::ExtractLane { shape: s2, lane: l2, arg }) = c.def(cur) else {
            return None;
        };
        // A wider extract reads the low lanes of a 256-bit value, so a
        // 128-bit chain rebuilt from them is its low half, not the whole.
        (s2.lane_bits() == bits && l2 == want_lane && s2.bits() == 128).then(|| c.f.resolve(arg))
    };
    let src = extract_src(x, lane)?;
    let lanes = shape.lanes() as usize;
    let all: u16 = if lanes == 16 { u16::MAX } else { (1u16 << lanes) - 1 };
    let mut filled: u16 = 1u16 << lane;
    let mut cur = c.f.resolve(v);
    for _ in 0..=lanes {
        if cur == src || filled == all {
            return Some(src);
        }
        match c.def(cur) {
            Some(InstData::InsertLane { shape: cs, lane: cl, args: [prev, val] }) if cs.lane_bits() == bits => {
                if (filled >> cl) & 1 == 0 {
                    if extract_src(val, cl) != Some(src) {
                        return None;
                    }
                    filled |= 1u16 << cl;
                }
                cur = c.f.resolve(prev);
            }
            Some(InstData::Splat { shape: cs, arg: val }) if cs.lane_bits() == bits => {
                let rem = all & !filled;
                if rem.count_ones() == 1 && extract_src(val, rem.trailing_zeros() as u8) == Some(src) {
                    return Some(src);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// The identities of a 256- or 512-bit integer operation with a constant,
/// which is a `splat` there (no constant folding): `x + 0`, `x & !0`,
/// `x * 1`, `x | !0`, `x ^ !0`, `x - x`, ..., as for 128 bits.
fn wide_identity(c: &mut Cx, op: BinaryOp, shape: VecShape, a: Value, b: Value) -> Act {
    use BinaryOp::*;
    // The lane value of a `splat` of an integer constant, read as
    // `shape`'s lanes: any splat of zero or all-ones, else one of the
    // same lane width.
    let splat_k = |c: &Cx, v: Value| -> Option<u128> {
        let Some(InstData::Splat { shape: s, arg }) = c.def(v) else { return None };
        let (_, x) = const_of(c.f, arg)?;
        let ones = mask(s.lane_ty(), u128::MAX);
        match x & ones {
            x if s.lane_bits() == shape.lane_bits() => Some(x),
            0 => Some(0),
            x if x == ones => Some(mask(shape.lane_ty(), u128::MAX)),
            _ => None,
        }
    };
    let (ka, kb) = (splat_k(c, a), splat_k(c, b));
    if op.is_commutative() && ka.is_some() && kb.is_none() {
        return Act::Rewrite(InstData::VBinary { op, shape, args: [b, a] });
    }
    if a == b {
        match op {
            Isub | Bxor => {
                let ty = c.f.value_type(a);
                let Some(zero) = c.konst(shape.lane_ty(), 0) else { return Act::Keep };
                return Act::Replace(c.ins(InstData::Splat { shape, arg: zero }, ty));
            }
            Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
            _ => {}
        }
    }
    let Some(k) = kb else { return Act::Keep };
    let all = mask(shape.lane_ty(), u128::MAX);
    let lane_amt = k % shape.lane_bits() as u128;
    match op {
        Iadd | Isub | Bor | Bxor if k == 0 => Act::Replace(a),
        Ishl | Ushr | Sshr if lane_amt == 0 => Act::Replace(a),
        Imul if k == 1 => Act::Replace(a),
        Imul | Band if k == 0 => Act::Replace(b),
        Band if k == all => Act::Replace(a),
        Bor if k == all => Act::Replace(b),
        Bxor if k == all => Act::Rewrite(InstData::VUnary { op: UnaryOp::Bnot, shape, arg: a }),
        _ => Act::Keep,
    }
}

/// Constant folding and identities of the vector instructions. Float lanes
/// only get bit-exact constant folding (as for scalars).
fn simplify_vector(c: &mut Cx, d: InstData) -> Act {
    use BinaryOp::*;
    match d {
        InstData::VBinary { op, shape, args: [a, b] } if shape.bits() != 128 && !shape.is_float() => {
            return wide_identity(c, op, shape, a, b);
        }
        InstData::Splat { shape, .. }
        | InstData::ExtractLane { shape, .. }
        | InstData::InsertLane { shape, .. }
        | InstData::VUnary { shape, .. }
        | InstData::VBinary { shape, .. }
        | InstData::VIcmp { shape, .. }
        | InstData::VFcmp { shape, .. }
        | InstData::VReduce { shape, .. }
            if shape.bits() != 128 =>
        {
            return Act::Keep;
        }
        InstData::VSelect { args: [m, a, b] } if matches!(c.f.value_type(m), Type::V256 | Type::V512) => {
            return if a == b { Act::Replace(a) } else { Act::Keep };
        }
        InstData::VHalf { hi, arg } => {
            if let Some(InstData::VConcat { args }) = c.def(arg) {
                return Act::Replace(args[usize::from(hi)]);
            }
            return Act::Keep;
        }
        InstData::VConcat { args: [lo, hi] } => {
            if let (
                Some(InstData::VHalf { hi: false, arg: a }),
                Some(InstData::VHalf { hi: true, arg: b }),
            ) = (c.def(lo), c.def(hi))
                && c.f.resolve(a) == c.f.resolve(b)
            {
                return Act::Replace(c.f.resolve(a));
            }
            return Act::Keep;
        }
        _ => {}
    }
    match d {
        InstData::Splat { shape, arg } => {
            if let Some((_, x)) = const_of(c.f, arg) {
                return Act::Replace(c.vkonst(fold::vsplat(shape, x)));
            }
            // splat.64(extractlane.64(v, 0)) is v when v's halves are equal
            // (8-byte vectors are kept duplicated in a v128 between
            // lane-wise operations).
            if shape.lane_bits() == 64
                && let Some(InstData::ExtractLane { shape: s2, lane: 0, arg: v }) = c.def(arg)
                && s2.lane_bits() == 64
                && s2.bits() == 128
                && halves_equal(c.f, v, 6)
            {
                return Act::Replace(v);
            }
            Act::Keep
        }
        InstData::ExtractLane { shape, lane, arg } => {
            let ty = shape.lane_ty();
            if let Some(v) = c.vc(arg) {
                return c.konst(ty, fold::lane(shape, v, lane as u32)).map_or(Act::Keep, Act::Replace);
            }
            match c.def(arg) {
                // Every lane of a splat is its operand.
                Some(InstData::Splat { shape: s2, arg: x }) if s2.lane_bits() == shape.lane_bits() => same_bits(c, x, ty),
                Some(InstData::InsertLane { shape: s2, lane: l2, args: [v, x] }) => {
                    let (a0, a1) = lane_bytes(shape, lane);
                    let (b0, b1) = lane_bytes(s2, l2);
                    if (a0, a1) == (b0, b1) {
                        same_bits(c, x, ty)
                    } else if a1 <= b0 || b1 <= a0 {
                        // The inserted lane does not overlap the extracted one.
                        Act::Rewrite(InstData::ExtractLane { shape, lane, arg: v })
                    } else {
                        Act::Keep
                    }
                }
                Some(InstData::Shuffle { args, idx }) => {
                    // The lane's bytes come in order from one lane of one source.
                    let (a0, a1) = lane_bytes(shape, lane);
                    let k = idx[a0 as usize] as u32;
                    let w = a1 - a0;
                    let contiguous = (a0..a1).all(|i| idx[i as usize] as u32 == k + (i - a0));
                    if contiguous && k.is_multiple_of(w) && (k % 16) + w <= 16 {
                        let src = if k < 16 { args[0] } else { args[1] };
                        return Act::Rewrite(InstData::ExtractLane { shape, lane: ((k % 16) / w) as u8, arg: src });
                    }
                    Act::Keep
                }
                _ => Act::Keep,
            }
        }
        InstData::InsertLane { shape, lane, args: [v, x] } => {
            if let (Some(vb), Some((_, xb))) = (c.vc(v), const_of(c.f, x)) {
                return Act::Replace(c.vkonst(fold::set_lane(shape, vb, lane as u32, xb)));
            }
            // insertlane(v, extractlane(v, l), l) => v
            if let Some(InstData::ExtractLane { shape: s2, lane: l2, arg }) = c.def(x)
                && arg == v
                && l2 == lane
                && s2.lane_bits() == shape.lane_bits()
            {
                return Act::Replace(v);
            }
            // Rebuilding a vector lane-by-lane from extracts of the same source
            // (e.g. SROA splitting a v128 through i64 copies and reassembling it
            // via `insert_lane(splat(extract_lane(src, 0)), 1, extract_lane(src, 1))`)
            // is the identity on `src`.
            if let Some(src) = reassembled_vector_source(c, shape, lane, v, x) {
                return Act::Replace(src);
            }
            // A later insert into the same lane overwrites an earlier one.
            if let Some(InstData::InsertLane { shape: s2, lane: l2, args: [v2, _] }) = c.def(v)
                && lane_bytes(s2, l2) == lane_bytes(shape, lane)
            {
                return Act::Rewrite(InstData::InsertLane { shape, lane, args: [v2, x] });
            }
            // insertlane(splat(x), x, l) => splat(x)
            if let Some(InstData::Splat { shape: s2, arg }) = c.def(v)
                && s2.lane_bits() == shape.lane_bits()
                && c.f.resolve(arg) == c.f.resolve(x)
            {
                return Act::Replace(v);
            }
            if let Some((n, d)) = covering_insert(c, shape, lane, v) {
                return Act::RewriteOperand(n, d);
            }
            Act::Keep
        }
        InstData::VUnary { op, shape, arg } => {
            if let Some(x) = c.vc(arg)
                && let Some(r) = fold::vunary(op, shape, x)
            {
                return Act::Replace(c.vkonst(r));
            }
            match (op, c.def(arg)) {
                (UnaryOp::Ineg | UnaryOp::Bnot | UnaryOp::Fneg, Some(InstData::VUnary { op: op2, shape: s2, arg: y }))
                    if op2 == op && (op == UnaryOp::Bnot || s2 == shape) =>
                {
                    Act::Replace(y)
                }
                _ => Act::Keep,
            }
        }
        InstData::VBinary { op, shape, args: [a, b] } => {
            let (ca, cb) = (c.vc(a), c.vc(b));
            if let (Some(x), Some(y)) = (ca, cb) {
                if let Some(r) = fold::vbinary(op, shape, x, y) {
                    return Act::Replace(c.vkonst(r));
                }
                return Act::Keep;
            }
            if shape.is_float() {
                return Act::Keep;
            }
            if op.is_commutative() && ca.is_some() {
                return Act::Rewrite(InstData::VBinary { op, shape, args: [b, a] });
            }
            if a == b {
                match op {
                    Isub | Bxor => return Act::Replace(c.vkonst(0)),
                    Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
                    _ => {}
                }
            }
            let Some(k) = cb.and_then(|v| fold::splat_value(shape, v)) else { return Act::Keep };
            let all = mask(shape.lane_ty(), u128::MAX);
            let lane_amt = k % shape.lane_bits() as u128;
            match op {
                Iadd | Isub | Bor | Bxor if k == 0 => Act::Replace(a),
                Ishl | Ushr | Sshr if lane_amt == 0 => Act::Replace(a),
                Imul if k == 1 => Act::Replace(a),
                Imul | Band if k == 0 => Act::Replace(b),
                Band if k == all => Act::Replace(a),
                Bor if k == all => Act::Replace(b),
                Bxor if k == all => Act::Rewrite(InstData::VUnary { op: UnaryOp::Bnot, shape, arg: a }),
                _ => Act::Keep,
            }
        }
        InstData::VIcmp { cc, shape, args: [a, b] } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::vicmp(cc, shape, x, y)));
            }
            if a == b {
                let t = matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge);
                return Act::Replace(c.vkonst(if t { u128::MAX } else { 0 }));
            }
            Act::Keep
        }
        InstData::VFcmp { cc, shape, args: [a, b] } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::vfcmp(cc, shape, x, y)));
            }
            Act::Keep
        }
        InstData::VSelect { args: [m, a, b] } => {
            if a == b {
                return Act::Replace(a);
            }
            match c.vc(m) {
                Some(u128::MAX) => Act::Replace(a),
                Some(0) => Act::Replace(b),
                Some(mb) => match (c.vc(a), c.vc(b)) {
                    (Some(x), Some(y)) => Act::Replace(c.vkonst(fold::vselect(mb, x, y))),
                    _ => Act::Keep,
                },
                None => Act::Keep,
            }
        }
        InstData::Shuffle { args: [a, b], idx } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::shuffle(x, y, &idx)));
            }
            if idx.iter().enumerate().all(|(i, &k)| k as usize == i) {
                return Act::Replace(a);
            }
            if idx.iter().enumerate().all(|(i, &k)| k as usize == i + 16) {
                return Act::Replace(b);
            }
            if a == b && idx.iter().any(|&k| k >= 16) {
                let mut n = idx;
                n.iter_mut().for_each(|k| *k &= 15);
                return Act::Rewrite(InstData::Shuffle { args: [a, b], idx: n });
            }
            if a != b && idx.iter().all(|&k| k < 16) {
                // Only the first operand is used.
                return Act::Rewrite(InstData::Shuffle { args: [a, a], idx });
            }
            if a != b && idx.iter().all(|&k| k >= 16) {
                let mut n = idx;
                n.iter_mut().for_each(|k| *k -= 16);
                return Act::Rewrite(InstData::Shuffle { args: [b, b], idx: n });
            }
            Act::Keep
        }
        InstData::VReduce { op, shape, arg } => {
            let ty = shape.lane_ty();
            if let Some(v) = c.vc(arg)
                && let Some(r) = fold::vreduce(op, shape, v) {
                    return c.konst(ty, r).map_or(Act::Keep, Act::Replace);
                }
            if let Some(InstData::Splat { shape: s2, arg: x }) = c.def(arg)
                && s2 == shape {
                    match op {
                        Smin | Smax | Umin | Umax => return Act::Replace(x),
                        Iadd => {
                            let n = c.konst(ty, shape.lanes() as u128);
                            return n.map_or(Act::Keep, |n| Act::Rewrite(InstData::Binary { op: Imul, args: [x, n] }));
                        }
                        _ => {}
                    }
                }
            Act::Keep
        }
        InstData::VBitmask { shape, arg } => {
            if shape.bits() == 128
                && let Some(v) = c.vc(arg)
            {
                let w = shape.lane_bits();
                let bits = (0..shape.lanes()).fold(0u128, |acc, i| acc | ((v >> (i * w + w - 1)) & 1) << i);
                return c.konst(Type::I32, bits).map_or(Act::Keep, Act::Replace);
            }
            let is_zero = |v: Value| -> bool {
                match c.def(v) {
                    Some(InstData::Vconst { bits }) => bits == [0, 0],
                    Some(InstData::VConcat { args: [lo, hi] }) => c.vc(lo) == Some(0) && c.vc(hi) == Some(0),
                    Some(InstData::Splat { arg: s, .. }) => const_of(c.f, s).is_some_and(|(_, x)| x == 0),
                    _ => false,
                }
            };
            // The sign bits of `x < 0` are those of `x` (`_mm_movemask_epi8` / `_mm256_movemask_epi8`).
            if let Some(InstData::VIcmp { cc, shape: s2, args: [a, b] }) = c.def(arg)
                && s2.bits() == shape.bits()
                && s2.lane_bits() == shape.lane_bits()
                && let Some(x) = match cc {
                    IntCC::Slt if is_zero(b) => Some(a),
                    IntCC::Sgt if is_zero(a) => Some(b),
                    _ => None,
                }
            {
                return Act::Rewrite(InstData::VBitmask { shape, arg: x });
            }
            Act::Keep
        }
        _ => Act::Keep,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn check<const N: usize>(src: &str, cases: impl IntoIterator<Item = [Val; N]>) -> String {
        let before = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap();
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let f = after.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("instcombine", f, &cx);
        crate::run_pass("dce", f, &cx);
        assert!(!crate::run_pass("instcombine", f, &cx), "{src}\n{f}");
        let ir = f.to_string();
        verify_module(&after).unwrap();
        for args in cases {
            let original = run_outcome(&before, id, &args, 100).result.unwrap();
            let optimized = run_outcome(&after, id, &args, 100).result.unwrap();
            assert_eq!(original, optimized, "{args:?}\n{src}\n{ir}");
        }
        ir
    }

    #[test]
    fn addresses_in_one_slot_or_symbol_are_a_constant_apart() {
        // The length of `slice::IterMut` over a local array: `end - start`.
        let ir = check(
            "func @f(i64) -> i64 export {
  ss0 = slot 72 align 8
block0(x: i64):
  a = stack_addr ss0
  b = stack_addr ss0+64
  d = isub b, a
  e = isub a, b
  t = iadd d, d
  u = iadd t, e
  r = imul u, x
  return r
}",
            [[Val::u64(3)], [Val::u64(u64::MAX)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("stack_addr"), "{ir}");
        let ir = check(
            "data @pair local data align 16 zero 16
func @f(i64) -> i64 export {
block0(x: i64):
  a = symbol_addr @pair
  b = symbol_addr @pair+12
  d = isub a, b
  r = imul d, x
  return r
}",
            [[Val::u64(5)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("symbol_addr"), "{ir}");
        // The difference wraps at the width of a pointer.
        let ir = check(
            "ptr32
func @f(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(x: i32):
  a = stack_addr ss0+4
  b = stack_addr ss0+12
  d = isub a, b
  r = imul d, x
  return r
}",
            [[Val::i32(7)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("stack_addr"), "{ir}");
        // Two slots, or two symbols, are wherever they were put.
        let ir = check(
            "data @one local data align 8 zero 8
data @two local data align 8 zero 8
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  c = symbol_addr @one
  d = symbol_addr @two
  e = isub b, a
  g = isub d, c
  r = bxor e, g
  return r
}",
            [[Val::u64(0)]],
        );
        assert_eq!(ir.matches("isub").count(), 2, "{ir}");
    }

    #[test]
    fn high_mask_accepts_only_a_run_of_the_top_bits_of_an_integer() {
        assert!(high_mask(0x80, Type::I8));
        assert!(high_mask(0xf0, Type::I8));
        assert!(high_mask(0xfe, Type::I8));
        assert!(high_mask(0xffff_0000, Type::I32));
        assert!(high_mask(0xfff8_0000_0000_0000, Type::I64));
        assert!(high_mask(1 << 127, Type::I128));
        assert!(high_mask(u128::MAX << 64, Type::I128));
        // Bits above the type are ignored: `iconst` sign-extends its immediate.
        assert!(high_mask(u128::MAX << 51, Type::I64));
        // An empty mask, or one that covers the whole type.
        assert!(!high_mask(0, Type::I8));
        assert!(!high_mask(0xff, Type::I8));
        assert!(!high_mask(u64::MAX.into(), Type::I64));
        assert!(!high_mask(u128::MAX, Type::I128));
        // Runs that do not start at the top bit, and masks with holes.
        assert!(!high_mask(0x7f, Type::I8));
        assert!(!high_mask(0x70, Type::I8));
        assert!(!high_mask(0xa0, Type::I8));
        assert!(!high_mask(0xff00_ff00_0000_0000, Type::I64));
        assert!(!high_mask(0xc0, Type::I16));
        // Vectors and floats are not integers, whatever their bits.
        for ty in [Type::V128, Type::V256, Type::V512, Type::F16, Type::F32, Type::F64] {
            assert!(!high_mask(u128::MAX << 64, ty), "{ty}");
            assert!(!high_mask(1 << (ty.bits().min(128) - 1), ty), "{ty}");
        }
    }

    #[test]
    fn top_mask_equality_becomes_an_unsigned_compare() {
        // Both predicates, with the mask on either side of the `band` and of
        // the `icmp`.
        let src = "func @f(i64, i8) -> i8 export {
block0(x: i64, w: i8):
  m = iconst.i64 -2251799813685248
  t = band x, m
  eq = icmp eq t, m
  u = band m, x
  ne = icmp ne m, u
  r = select w, eq, ne
  return r
}";
        let vals = [
            0u64,
            0x0007_ffff_ffff_ffff,
            0x7ff8_0000_0000_0000,
            0xfff7_ffff_ffff_ffff,
            0xfff8_0000_0000_0000,
            0xfff8_0000_0000_0001,
            u64::MAX,
        ];
        let cases = vals.into_iter().flat_map(|v| [0, 1].map(|w| [Val::u64(v), Val::new(Type::I8, w)]));
        let ir = check(src, cases);
        // `x` is v0 and `m` v2.
        assert!(ir.contains("= icmp uge v0, v2\n"), "{ir}");
        assert!(ir.contains("= icmp ult v0, v2\n"), "{ir}");
        assert!(!ir.contains("band") && !ir.contains("icmp eq") && !ir.contains("icmp ne"), "{ir}");

        // Every integer width, including pointer-width `i32` under `ptr32`.
        for (header, ty, k, vals) in [
            ("", Type::I8, -64i64, vec![0, 0x3f, 0xbf, 0xc0, 0xc1, 0xff]),
            ("", Type::I32, -65536, vec![0, 0xfffe_ffff, 0xffff_0000, 0xffff_0001, 0xffff_ffff]),
            ("ptr32\n", Type::I32, -2147483648, vec![0, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff]),
            ("", Type::I128, -1152921504606846976, vec![0, (1 << 124) - 1, u128::MAX << 60, u128::MAX]),
        ] {
            let src = format!(
                "{header}func @f({ty}) -> i8 export {{\nblock0(x: {ty}):\n  m = iconst.{ty} {k}\n  \
                 t = band x, m\n  r = icmp eq t, m\n  return r\n}}"
            );
            let ir = check(&src, vals.into_iter().map(|v| [Val::new(ty, v)]));
            assert!(ir.contains("= icmp uge v0, v1\n") && !ir.contains("band"), "{ir}");
        }
    }

    #[test]
    fn mask_equality_without_a_top_bit_mask_is_left_alone() {
        let vals = [0u64, 0x00ff_0000, 0x00ff_00ff, 0xff00_ff00_0000_0000, 0xfff8_0000_0000_0000, u64::MAX];
        let run = |k: i64, rhs: &str| {
            let src = format!(
                "func @f(i64, i64) -> i8 export {{\nblock0(x: i64, y: i64):\n  m = iconst.i64 {k}\n  \
                 n = iconst.i64 9221120237041090560\n  t = band x, m\n  r = icmp eq t, {rhs}\n  return r\n}}"
            );
            let ir = check(&src, vals.into_iter().map(|v| [Val::u64(v), Val::u64(v ^ 1)]));
            assert!(!ir.contains("icmp uge") && !ir.contains("icmp ult"), "{ir}");
            ir
        };
        // `x` is v0, `y` v1, `m` v2, `n` v3 and `t` v4.
        // A run of bits below the top, and top bits with a hole in them.
        for k in [0x00ff_0000, 0xff00_ff00_0000_0000u64 as i64] {
            let ir = run(k, "m");
            assert!(ir.contains("v4 = band v0, v2\n") && ir.contains("= icmp eq v4, v2\n"), "{ir}");
        }
        // A top-bit mask compared with something other than itself.
        for (rhs, v) in [("n", "v3"), ("y", "v1")] {
            let ir = run(-2251799813685248, rhs);
            assert!(ir.contains("v4 = band v0, v2\n") && ir.contains(&format!("= icmp eq v4, {v}\n")), "{ir}");
        }
        // An all-ones mask is no mask at all, and a zero mask a constant.
        let ir = run(-1, "m");
        assert!(!ir.contains("band") && ir.contains("= icmp eq v0, v2\n"), "{ir}");
        let ir = run(0, "m");
        assert!(!ir.contains("band") && !ir.contains("icmp"), "{ir}");
    }

    #[test]
    fn ptr32_keeps_wrapping_address_additions_and_invalid_function_relocs() {
        let mut m = parse_module(r#"
ptr32
decl @target() import
data @ptr local rodata align 4 = "\00\00\00\00" reloc 0 @target+1
func @f(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  k = iconst.i32 8
  q = iadd p, k
  store x, q
  y = load.i32 q
  a = symbol_addr @ptr
  b = load.i32 a
  r = iadd y, b
  return r
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_pass("instcombine", f, &cx);
        let mut accesses = 0;
        for (_, i) in f.layout_insts() {
            if let InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } = *f.inst(i) {
                assert_eq!(offset, 0);
                assert!(matches!(f.value_inst_data(addr), Some(InstData::Binary { op: BinaryOp::Iadd, .. }
                    | InstData::SymbolAddr { sym: Symbol::Data(_), .. })));
                accesses += 1;
            }
        }
        assert_eq!(accesses, 3);
    }

    #[test]
    fn unsigned_remainder_bound_survives_strength_reduction() {
        for (op, divisor, predicate, expected) in [
            ("urem", 123, "ult wide, k", Some(1)),
            ("urem", 123, "ule k, wide", Some(0)),
            ("urem", 251, "ult wide, k", None),
            ("srem", 123, "ult wide, k", None),
        ] {
            let src = format!(r#"
func @f(i8) -> i8 export {{
block0(x: i8):
  d = iconst.i8 {divisor}
  r = {op} x, d
  wide = uext.i16 r
  k = iconst.i16 123
  in_range = icmp {predicate}
  return in_range
}}
"#);
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            if let Some(truth) = expected {
                assert!(!ir.contains("icmp"), "{ir}");
                assert!(ir.contains(&format!("iconst.i8 {truth}")), "{ir}");
            } else {
                assert!(ir.contains("icmp"), "{ir}");
            }
        }
    }

    #[test]
    fn remainder_bound_requires_a_nonzero_divisor() {
        let mut m = parse_module(r#"
func @f(i8) -> i8 export {
block0(x: i8):
  d = iconst.i8 0
  r = urem x, d
  k = iconst.i8 123
  in_range = icmp ult r, k
  return in_range
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!simplify_remainder_tests(f));
        assert!(f.to_string().contains("icmp ult"));
    }

    #[test]
    fn merges_intervals_and_two_key_tests() {
        for (lo, hi, a, b, op, expected) in [
            (48, 57, "uge x, lo", "ule x, hi", "band", "icmp ule"),
            (48, 57, "ult x, lo", "ult hi, x", "bor", "icmp ugt"),
            (-5, 9, "sgt x, lo", "sge hi, x", "band", "icmp ule"),
            (-128, -100, "sle x, lo", "sge x, hi", "bor", "icmp ugt"),
            (127, -128, "sge x, lo", "sle x, hi", "band", "iconst.i8 0"),
            (250, 250, "ule x, hi", "uge x, lo", "band", "icmp eq"),
            (0, 250, "ugt x, lo", "ult x, hi", "band", "icmp ule"),
            (0, 1, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (0, 255, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (97, 65, "eq x, lo", "eq x, hi", "bor", "icmp eq"),
            (97, 65, "ne x, lo", "ne x, hi", "band", "icmp ne"),
            (3, 4, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (4, 7, "eq x, lo", "eq x, hi", "bor", "bor"),
            (1, 63, "sge x, lo", "ule x, hi", "band", "band"),
        ] {
            let src = format!(
                "func @f(i8) -> i8 export {{\nblock0(x: i8):\n  lo = iconst.i8 {lo}\n  hi = iconst.i8 {hi}\n  \
                 a = icmp {a}\n  b = icmp {b}\n  r = {op} b, a\n  return r\n}}"
            );
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            assert!(ir.contains(expected), "{src}\n{ir}");
            let compares = match expected {
                "band" | "bor" => 2,
                "iconst.i8 0" => 0,
                _ => 1,
            };
            assert_eq!(ir.matches("icmp").count(), compares, "{src}\n{ir}");
        }
    }

    #[test]
    fn range_merging_preserves_a_compare_shared_through_a_folded_select() {
        let src = r#"
func @f(i32) -> i8, i8 export {
block0(x: i32):
  lo = iconst.i32 48
  hi = iconst.i32 57
  t = iconst.i8 1
  f = iconst.i8 0
  lower = icmp uge x, lo
  upper = icmp ule x, hi
  shared = select t, lower, f
  inside = band shared, upper
  return shared, inside
}
"#;
        let ir = check(src, [0, 47, 48, 57, 58, u32::MAX as u128].map(|x| [Val::new(Type::I32, x)]));
        assert!(ir.contains("band"), "{ir}");
        assert!(!ir.contains("select"), "{ir}");
    }

    #[test]
    fn compares_constant_select_arms_using_full_condition_truth() {
        for &cc in IntCC::ALL {
            for (k, reverse) in [(-1, false), (0, true), (1, false)] {
                let args = if reverse { "k, s" } else { "s, k" };
                let src = format!(
                    "func @f(i128) -> i8 export {{\nblock0(c: i128):\n  a = iconst.i128 -1\n  b = iconst.i128 0\n  \
                     s = select c, a, b\n  k = iconst.i128 {k}\n  r = icmp {} {args}\n  return r\n}}",
                    cc.name()
                );
                let conds = [0, 1, 2, 1 << 64, 1 << 127, u128::MAX];
                let ir = check(&src, conds.map(|x| [Val::new(Type::I128, x)]));
                assert!(!ir.contains("select"), "{src}\n{ir}");
            }
        }
    }

    #[test]
    fn simplifies_selects_of_compared_values() {
        for (cc, args, expected) in [
            ("ule", "x, k2", "umin"),
            ("ugt", "k2, x", "umin"),
            ("ult", "k2, x", "umax"),
            ("sle", "x, k2", "smin"),
            ("sge", "x, k2", "smax"),
            ("slt", "k2, x", "smax"),
            ("eq", "k2, x", "return v0"),
            ("ne", "x, k2", "return v0"),
        ] {
            let src = format!(
                "func @f(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 47\n  k2 = iconst.i64 47\n  \
                 c = icmp {cc} x, k\n  r = select c, {args}\n  return r\n}}"
            );
            let ir = check(
                &src,
                [0, 1, 46, 47, 48, i64::MAX as u64, 1 << 63, u64::MAX].map(|x| [Val::u64(x)]),
            );
            assert!(ir.contains(expected), "{src}\n{ir}");
            assert!(!ir.contains("select"), "{src}\n{ir}");
        }
    }

    #[test]
    fn folds_the_sign_test_of_a_bounded_absolute_value() {
        for (limit, folds) in [(127, true), (255, false)] {
            let src = format!(
                "func @f(i8) -> i8 export {{\nblock0(x: i8):\n  k = iconst.i8 {limit}\n  a = band x, k\n  \
                 z = iconst.i8 0\n  c = icmp slt a, z\n  n = ineg.i8 a\n  r = select c, n, a\n  return r\n}}"
            );
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            assert_eq!(!ir.contains("select"), folds, "{src}\n{ir}");
        }
    }

    #[test]
    fn exact_power_of_two_divisions_become_multiplications() {
        let f64s = [
            0.0f64, -0.0, 1.0, -3.5, 0.1, 1e300, -1e-300, f64::MIN_POSITIVE, 5e-324, 2.2e-308, f64::MAX,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        let divisors = [
            (2.0f64, true), (4.0, true), (0.5, true), (-1024.0, true), (2f64.powi(1022), true), (2f64.powi(-1022), true),
            (2f64.powi(1023), false), (3.0, false), (0.0, false), (f64::INFINITY, false), (f64::MIN_POSITIVE / 2.0, false),
        ];
        for (d, folds) in divisors {
            let src = format!(
                "func @f(f64) -> f64 export {{\nblock0(x: f64):\n  k = fconst.f64 {}\n  r = fdiv x, k\n  return r\n}}",
                d.to_bits()
            );
            let ir = check(&src, f64s.map(|x| [Val::new(Type::F64, x.to_bits() as u128)]));
            assert_eq!(!ir.contains("fdiv"), folds, "{d}\n{ir}");
        }
        let f32s = [0.0f32, -0.0, 1.0, 0.1, 3e38, 1e-45, f32::MIN_POSITIVE, f32::INFINITY, f32::NAN];
        for (d, folds) in [(8.0f32, true), (-0.25, true), (2f32.powi(127), false), (2f32.powi(126), true), (6.0, false)] {
            let src = format!(
                "func @f(f32) -> f32 export {{\nblock0(x: f32):\n  k = fconst.f32 {}\n  r = fdiv x, k\n  return r\n}}",
                d.to_bits()
            );
            let ir = check(&src, f32s.map(|x| [Val::new(Type::F32, x.to_bits() as u128)]));
            assert_eq!(!ir.contains("fdiv"), folds, "{d}\n{ir}");
        }
    }

    #[test]
    fn boolean_selects_require_boolean_operands() {
        for (a, b, op) in [("one", "y", "bor"), ("zero", "y", "band"), ("y", "zero", "band"), ("y", "one", "bor")] {
            for (cond, arm, folds) in [("c", "y", true), ("raw", "y", false), ("c", "other", false)] {
                let src = format!(
                    "func @f(i8, i8) -> i8 export {{\nblock0(raw: i8, other: i8):\n  one = iconst.i8 1\n  zero = iconst.i8 0\n  \
                     shift = iconst.i8 7\n  c = ushr raw, shift\n  y = band other, one\n  r = select {cond}, {}, {}\n  return r\n}}",
                    if a == "y" { arm } else { a }, if b == "y" { arm } else { b }
                );
                let cases = [0, 1, 2, 127, 128, 255];
                let ir = check(&src, cases.into_iter().flat_map(|x| cases.map(move |y| [Val::new(Type::I8, x), Val::new(Type::I8, y)])));
                assert_eq!(!ir.contains("select"), folds, "{src}\n{ir}");
                if folds {
                    assert!(ir.contains(op), "{src}\n{ir}");
                }
            }
        }
    }

    #[test]
    fn overflow_flags_fold_only_for_proven_bounds() {
        let cases = [
            ("uadd", "band", 127, 128, true),
            ("uadd", "band", 128, 128, false),
            ("usub", "bor", 128, 127, true),
            ("usub", "bor", 64, 127, false),
            ("sadd", "band", 63, 64, true),
            ("sadd", "band", 127, 64, false),
            ("ssub", "band", 127, 127, true),
            ("ssub", "band", 255, 127, false),
        ];
        for (op, lhs, a, b, folds) in cases {
            let src = format!(
                "func @f(i8, i8) -> i8, i8 export {{\nblock0(x: i8, y: i8):\n  l = iconst.i8 {a}\n  h = iconst.i8 {b}\n  \
                 p = {lhs} x, l\n  q = band y, h\n  r, o = {op}_overflow p, q\n  return r, o\n}}"
            );
            let inputs = (0..=255).flat_map(|x| (0..=255).map(move |y| [Val::new(Type::I8, x), Val::new(Type::I8, y)]));
            let ir = check(&src, inputs);
            assert_eq!(!ir.contains("_overflow"), folds, "{src}\n{ir}");
        }
    }

    #[test]
    fn overflow_and_extension_folds_at_i128() {
        let values = [0, 1, i64::MAX as u64, 1 << 63, u64::MAX];
        for (ext, op) in [("sext", "sadd"), ("sext", "ssub"), ("uext", "uadd")] {
            let src = format!(
                "func @f(i64, i64) -> i128, i8 export {{\nblock0(x: i64, y: i64):\n  a = {ext}.i128 x\n  b = {ext}.i128 y\n  \
                 r, o = {op}_overflow a, b\n  return r, o\n}}"
            );
            let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
            assert!(!ir.contains("_overflow"), "{src}\n{ir}");
        }
        for op in ["uadd", "sadd", "usub", "ssub"] {
            let src = format!(
                "func @f(i128) -> i128, i8 export {{\nblock0(x: i128):\n  one = iconst.i128 1\n  \
                 r, o = {op}_overflow x, one\n  return r, o\n}}"
            );
            let wide = [0, 1, i128::MAX as u128, i128::MIN as u128, u128::MAX];
            let ir = check(&src, wide.map(|x| [Val::new(Type::I128, x)]));
            assert!(ir.contains("_overflow"), "{src}\n{ir}");
        }
        for &cc in IntCC::ALL {
            for (a, b) in [("uext", "uext"), ("sext", "sext"), ("sext", "uext")] {
                let src = format!(
                    "func @f(i64, i64) -> i8 export {{\nblock0(x: i64, y: i64):\n  p = {a}.i128 x\n  q = {b}.i128 y\n  \
                     r = icmp {} p, q\n  return r\n}}",
                    cc.name()
                );
                let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
                assert_eq!(!ir.contains("ext.i128"), a == b, "{src}\n{ir}");
            }
        }
        for op in ["band", "bor", "bxor"] {
            let src = format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = sext.i128 x\n  b = uext.i128 y\n  \
                 w = {op} a, b\n  r = trunc.i64 w\n  return r\n}}"
            );
            let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
            assert!(!ir.contains("i128") && !ir.contains("trunc"), "{src}\n{ir}");
        }
    }

    /// Runs instcombine and DCE on `f` of `src`; every input must refine
    /// the original (`check_refines`). Returns the optimized IR.
    fn check_ord(src: &str, inputs: &[Vec<Val>]) -> String {
        let before = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let f = after.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("instcombine", f, &cx);
        crate::run_pass("dce", f, &cx);
        let ir = f.to_string();
        verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{src}\n{ir}"));
        for args in inputs {
            let original = run_outcome(&before, id, args, 100);
            let optimized = run_outcome(&after, id, args, 100);
            assert!(original.result.is_ok(), "{args:?}\n{src}");
            if let Err(e) = forge_interp::check_refines(&original, &optimized) {
                panic!("{e}\n{args:?}\n{src}\n{ir}");
            }
        }
        ir
    }

    /// Two `Ordering`s of a lexicographic compare (`(a, b)` then `(c, d)`,
    /// the second only when `a == b`, Equal if also `c == d`) merged in a
    /// param `p`, tested twice: `cc p, k` and `p != 2` (the `None` niche of
    /// `Option<Ordering>`).
    fn ord_chain(t: &str, s1: bool, s2: bool, wrap: &str, cc: IntCC, k: i64) -> String {
        let (gt1, lt1) = if s1 { ("sgt", "slt") } else { ("ugt", "ult") };
        let (gt2, lt2) = if s2 { ("sgt", "slt") } else { ("ugt", "ult") };
        // The param's type, the first `Ordering` extended to it (an i8
        // compare difference), the second built at that width.
        let (pt, w1, o2) = match wrap {
            "" => ("i8", String::new(), "  o2 = isub g2, l2\n".to_string()),
            ext => (
                "i32",
                format!("  w1 = {ext}.i32 o1\n"),
                "  gw = uext.i32 g2\n  lw = uext.i32 l2\n  o2 = isub gw, lw\n".to_string(),
            ),
        };
        format!(
            "func @f({t}, {t}, {t}, {t}) -> i8 export {{\n\
             block0(a: {t}, b: {t}, c: {t}, d: {t}):\n\
             \x20 g1 = icmp {gt1} a, b\n  l1 = icmp {lt1} a, b\n  o1 = isub g1, l1\n{w1}\
             \x20 e = icmp ne a, b\n  brif e, block2({w}), block1\n\
             block1:\n  z = icmp eq c, d\n  brif z, block3, block4\n\
             block3:\n  zero = iconst.{pt} 0\n  jump block2(zero)\n\
             block4:\n  l2 = icmp {lt2} d, c\n  g2 = icmp {gt2} d, c\n  r2 = isub g2, l2\n  \
             g3 = icmp {lt2} c, d\n  l3 = icmp {gt2} c, d\n{o2}  jump block2(o2)\n\
             block2(p: {pt}):\n  k = iconst.{pt} {k}\n  r1 = icmp {cc} p, k\n  \
             two = iconst.{pt} 2\n  n = icmp ne p, two\n  one = iconst.i8 1\n  sh = ishl n, one\n  \
             r = bor r1, sh\n  return r\n}}\n",
            cc = cc.name(),
            w = if wrap.is_empty() { "o1" } else { "w1" }
        )
        // (`g2`/`l2` compare `c` with `d` through the swapped compares of
        // `d` with `c`; `r2`, `g3`, `l3` are dead.)
        .replace("  r2 = isub g2, l2\n  g3 = icmp", "  g3 = icmp")
    }

    #[test]
    fn ordering_param_tests_fold_into_compares_exhaustively() {
        let i8s: Vec<u128> = vec![0, 1, 0x7f, 0x80, 0xff];
        let i64s: Vec<u128> = vec![0, 1, i64::MAX as u128, i64::MIN as u64 as u128, u64::MAX as u128];
        let on = crate::options().threeway_fold;
        let mut folded = 0;
        for (t, ty, vals) in [("i8", Type::I8, &i8s), ("i64", Type::I64, &i64s)] {
            let mut inputs = Vec::new();
            for &a in vals {
                for &b in vals {
                    for &c in vals {
                        for &d in vals {
                            inputs.push([a, b, c, d].map(|x| Val::new(ty, x)).to_vec());
                        }
                    }
                }
            }
            for (s1, s2) in [(true, true), (false, false), (true, false)] {
                for wrap in ["", "sext", "uext"] {
                    for &cc in IntCC::ALL {
                        for k in [-1, 0, 1, 255] {
                            let src = ord_chain(t, s1, s2, wrap, cc, k);
                            let ir = check_ord(&src, &inputs);
                            if on {
                                assert!(!ir.contains("isub") && !ir.contains("block2(v"), "{src}\n{ir}");
                                folded += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(!on || folded == 2 * 3 * 3 * IntCC::ALL.len() * 4);
    }

    #[test]
    fn ordering_param_keeps_other_uses_and_float_compares() {
        let vals = [0u128, 1, 0x7f, 0x80, 0xff];
        let inputs: Vec<Vec<Val>> =
            vals.iter().flat_map(|&a| vals.map(|b| vec![Val::new(Type::I8, a), Val::new(Type::I8, b)])).collect();
        let base = |join: &str| {
            format!(
                "func @f(i8, i8) -> i8 export {{\nblock0(a: i8, b: i8):\n  g = icmp sgt a, b\n  l = icmp slt a, b\n  \
                 o = isub g, l\n  e = icmp ne a, b\n  brif e, block2(o), block1\nblock1:\n  g2 = icmp ugt b, a\n  \
                 l2 = icmp ult b, a\n  o2 = isub g2, l2\n  jump block2(o2)\nblock2(p: i8):\n{join}}}\n"
            )
        };
        // Folds: two tests, one constant, and a branch on the param.
        let ir = check_ord(
            &base("  z = iconst.i8 0\n  lt = icmp slt p, z\n  m = iconst.i8 254\n  n = icmp ne p, m\n  \
                   x = band lt, n\n  brif p, block3(x), block4\nblock3(y: i8):\n  return y\nblock4:\n  return z\n"),
            &inputs,
        );
        if crate::options().threeway_fold {
            assert!(!ir.contains("isub"), "{ir}");
        }
        // Not folded: the param itself is returned, added, or compared
        // with a non-constant.
        for join in [
            "  z = iconst.i8 0\n  lt = icmp slt p, z\n  r = bor lt, p\n  return r\n",
            "  return p\n",
            "  lt = icmp slt p, a\n  return lt\n",
        ] {
            let ir = check_ord(&base(join), &inputs);
            assert!(ir.contains("isub"), "{join}\n{ir}");
        }
        // Not an `Ordering`: a difference of float compares (unordered
        // NaN gives 0 although the operands differ).
        let src = "func @f(f64, f64) -> i8 export {\nblock0(a: f64, b: f64):\n  g = fcmp gt a, b\n  l = fcmp lt a, b\n  \
                   o = isub g, l\n  e = fcmp ne a, b\n  brif e, block2(o), block1\nblock1:\n  z0 = iconst.i8 0\n  \
                   jump block2(z0)\nblock2(p: i8):\n  z = iconst.i8 0\n  r = icmp eq p, z\n  return r\n}\n";
        let fs = [0.0f64, 1.0, -1.0, f64::NAN, f64::INFINITY];
        let finputs: Vec<Vec<Val>> = fs
            .iter()
            .flat_map(|&a| fs.map(|b| vec![Val::new(Type::F64, a.to_bits() as u128), Val::new(Type::F64, b.to_bits() as u128)]))
            .collect();
        let ir = check_ord(src, &finputs);
        assert!(ir.contains("fcmp gt") && ir.contains("isub"), "{ir}");
    }

    #[test]
    fn threeway_fold_by_env() {
        // The options are read once per process: again in a child with it set.
        const NAME: &str = "FORGE_NO_THREEWAY_FOLD";
        if std::env::var_os("FORGE_THREEWAY_FOLD_EXPECT").is_none() {
            for (val, on) in [("1", false), ("0", true), ("", true)] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "instcombine::tests::threeway_fold_by_env"])
                    .env_remove("FORGE_OPT_DISABLE")
                    .env(NAME, val)
                    .env("FORGE_THREEWAY_FOLD_EXPECT", if on { "1" } else { "0" })
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{val:?}: {out:?}");
            }
            return;
        }
        let on = std::env::var("FORGE_THREEWAY_FOLD_EXPECT").as_deref() == Ok("1");
        assert_eq!(crate::options().threeway_fold, on);
        let vals = [0u128, 1, 0x7f, 0x80, 0xff];
        let inputs: Vec<Vec<Val>> = vals
            .iter()
            .flat_map(|&a| vals.map(|b| [a, b, b, a].map(|x| Val::new(Type::I8, x)).to_vec()))
            .collect();
        let ir = check_ord(&ord_chain("i8", true, false, "sext", IntCC::Slt, 0), &inputs);
        assert_eq!(!ir.contains("isub"), on, "{ir}");
    }

    #[test]
    fn narrow_demanded_band_does_not_drop_both_zeroing_masks() {
        let src = r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 65534
  v3 = band v0, v2
  v4 = band v1, v2
  v5 = band v3, v4
  v6 = iconst.i32 255
  v7 = band v5, v6
  return v7
}
"#;
        let inputs: Vec<Vec<Val>> = [0u128, 1, 2, 3, 255, 0x101]
            .into_iter()
            .flat_map(|a| [0u128, 1, 2, 3, 255, 0x101].into_iter().map(move |b| vec![Val::new(Type::I32, a), Val::new(Type::I32, b)]))
            .collect();
        let _ = check_ord(src, &inputs);
    }

    #[test]
    fn sub_and_xor_zero_and_ult_one_fold_unconditionally_but_ult_two_does_not() {
        use forge_interp::{check_refines, run_outcome};
        let vals = [0u128, 1, 2, 3, 127, 128, 254, 255];
        for (op, cc, rhs, should_drop_op) in [
            ("isub", "ult", 1u8, true),
            ("isub", "ule", 0u8, true),
            ("isub", "eq", 0u8, true),
            ("isub", "ne", 0u8, true),
            ("isub", "uge", 1u8, true),
            ("isub", "ugt", 0u8, true),
            ("bxor", "eq", 0u8, true),
            ("bxor", "ne", 0u8, true),
            // Negative soundness check: `(cap - len) < 2` wraps when `len > cap`
            // (e.g. cap = 0, len = 255 -> 0 - 255 = 1 < 2), so `isub` must stay.
            ("isub", "ult", 2u8, false),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(cap: i8, len: i8):
  diff = {op} cap, len
  k = iconst.i8 {rhs}
  r = icmp {cc} diff, k
  return r
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert_eq!(!ir.contains(op), should_drop_op, "{op} {cc} {rhs}:\n{ir}");
            for &a in &vals {
                for &b in &vals {
                    let args = [Val::new(Type::I8, a), Val::new(Type::I8, b)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn combines_signed_zero_to_nonneg_upper_bound_into_single_unsigned_cmp() {
        use forge_interp::{check_refines, run_outcome};
        // Positive: `(x >= 0) && (x < (w as i64))` where `w: u32 -> uext.i64` is non-negative.
        for (op, cc1, cc2, expected_cc) in [
            ("band", "sge", "slt", "ult"),
            ("band", "sge", "sle", "ule"),
            ("bor", "slt", "sge", "uge"),
            ("bor", "slt", "sgt", "ugt"),
        ] {
            let src = format!(r#"
func @f(i64, i32) -> i8 export {{
block0(x: i64, w32: i32):
  w = uext.i64 w32
  z = iconst.i64 0
  c1 = icmp {cc1} x, z
  c2 = icmp {cc2} x, w
  r = {op} c1, c2
  return r
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(ir.contains(&format!("icmp {expected_cc}")), "{ir}");
            assert!(!ir.contains(op), "{ir}");
            for x in [i64::MIN, -1, 0, 1, 5, 10, i64::MAX] {
                for w in [0u32, 1, 5, 10, u32::MAX] {
                    let args = [Val::i64(x), Val::new(Type::I32, w as u128)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Negative: arbitrary signed `n: i64` may be negative (`n = -1`, `x = 0`),
        // where `(0 >= 0) && (0 < -1)` is false, while `0 ult u64::MAX` is true!
        let neg = r#"
func @f(i64, i64) -> i8 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  c1 = icmp sge x, z
  c2 = icmp slt x, n
  r = band c1, c2
  return r
}
"#;
        let orig = parse_module(neg).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("band"), "must not fold with possibly negative n:\n{ir}");
        for x in [-1i64, 0, 1] {
            for n in [-1i64, 0, 1] {
                let args = [Val::i64(x), Val::i64(n)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn folds_dead_bit_packing_shift_or_add_and_rejects_overflowing_low_bits() {
        use forge_interp::{check_refines, run_outcome};
        // Positive: `((x << 16) | low) >> 16` and `((x << 16) + low) >> 16` where
        // `low` is zero-extended from i16 (`< 1 << 16`) fold directly to `x & 0xffff`
        // (or `x` when `x` already fits in 16 bits).
        for op in ["bor", "bxor", "iadd"] {
            let src = format!(r#"
func @f(i32, i16) -> i32 export {{
block0(x: i32, lo16: i16):
  lo = uext.i32 lo16
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = {op} hi, lo
  out = ushr packed, k16
  return out
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(!ir.contains("ishl") && !ir.contains("ushr") && !ir.contains(op), "{op}:\n{ir}");
            assert!(ir.contains("band"), "{op}:\n{ir}");
            for x in [0u32, 1, 0x1234, 0xffff, 0x1234_5678, u32::MAX] {
                for lo in [0u16, 1, 0x7fff, u16::MAX] {
                    let args = [Val::new(Type::I32, x as u128), Val::new(Type::I16, lo as u128)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Positive with narrow `x: u16 -> uext.i32`: folds straight to `uext.i32 x` (no mask!).
        let narrow = r#"
func @f(i16, i16) -> i16 export {
block0(x16: i16, lo16: i16):
  x = uext.i32 x16
  lo = uext.i32 lo16
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = bor hi, lo
  out = ushr packed, k16
  res = trunc.i16 out
  return res
}
"#;
        let orig = parse_module(narrow).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("ishl") && !ir.contains("ushr") && !ir.contains("bor") && !ir.contains("band"), "{ir}");

        // Negative: `low` may have bit 16 set (`low = 0x10000`) -> must NOT fold!
        let neg = r#"
func @f(i32, i32) -> i32 export {
block0(x: i32, lo: i32):
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = bor hi, lo
  out = ushr packed, k16
  return out
}
"#;
        let orig = parse_module(neg).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("ushr"), "must keep shift when low bits can reach bit 16:\n{ir}");
        for x in [0u32, 1, 0x1234] {
            for lo in [0u32, 0xffff, 0x1_0000, u32::MAX] {
                let args = [Val::new(Type::I32, x as u128), Val::new(Type::I32, lo as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn combines_signed_nonneg_with_unsigned_and_widened_upper_bound_soundly() {
        use forge_interp::check_refines;
        // 1. `(x >=s 0) && (x <u n)` where `n = uext.i64(n32)` -> single `x ult n`,
        //    even when `x >=s 0` is shared by multiple `band` checks (neighbor row).
        let pos_ult = r#"
func @f(i64, i32, i32) -> i8 export {
block0(x: i64, w1_32: i32, w2_32: i32):
  w1 = uext.i64 w1_32
  w2 = uext.i64 w2_32
  z = iconst.i64 0
  ge = icmp sge x, z
  lt1 = icmp ult x, w1
  lt2 = icmp ult x, w2
  b1 = band ge, lt1
  b2 = band ge, lt2
  out = bor b1, b2
  return out
}
"#;
        let orig = parse_module(pos_ult).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("icmp sge"), "shared sge 0 should fold away:\n{ir}");
        for x in [i64::MIN, -1, 0, 1, 10, i64::MAX] {
            for (w1, w2) in [(0u32, 0u32), (1, 5), (u32::MAX, 10)] {
                let args = [Val::i64(x), Val::new(Type::I32, w1 as u128), Val::new(Type::I32, w2 as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 2. `(x_i32 >=s 0) && (sext.i64(x_i32) <u uext.i64(w_u32))` -> single `ult`.
        let pos_sext = r#"
func @f(i32, i32) -> i8 export {
block0(x: i32, w32: i32):
  z = iconst.i32 0
  ge = icmp sge x, z
  x64 = sext.i64 x
  w64 = uext.i64 w32
  lt = icmp ult x64, w64
  out = band ge, lt
  return out
}
"#;
        let orig = parse_module(pos_sext).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("icmp sge") && ir.contains("icmp ult"), "{ir}");
        for x in [i32::MIN, -1, 0, 1, i32::MAX] {
            for w in [0u32, 1, i32::MAX as u32, (i32::MAX as u32) + 1, u32::MAX] {
                let args = [Val::new(Type::I32, x as u32 as u128), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 3. Negative soundness: `(x_i32 >=s 0) && (uext.i64(x_i32) <u uext.i64(w_u32))`
        //    must NOT fold because `w_u32` can exceed `i32::MAX` (e.g. `x = i32::MIN`, `w = 0x8000_0001`).
        let neg_uext = pos_sext.replace("sext.i64 x", "uext.i64 x");
        let orig = parse_module(&neg_uext).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("icmp sge"), "uext with w > i32::MAX must NOT fold:\n{ir}");
        for x in [i32::MIN, -1, 0, i32::MAX] {
            for w in [0u32, i32::MAX as u32, 0x8000_0000, 0x8000_0001, u32::MAX] {
                let args = [Val::new(Type::I32, x as u32 as u128), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 4. Negative soundness: arbitrary signed `n: i64` (`n = -1`, `i64::MIN`) must NOT fold!
        let neg_signed = r#"
func @f(i64, i64) -> i8 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  ge = icmp sge x, z
  lt = icmp ult x, n
  out = band ge, lt
  return out
}
"#;
        let orig = parse_module(neg_signed).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("icmp sge"), "unknown-sign n must NOT fold:\n{ir}");
        for x in [i64::MIN, -2, -1, 0, 1] {
            for n in [i64::MIN, -1, 0, 1] {
                let args = [Val::i64(x), Val::i64(n)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn narrow_float_loads_splits_i64_and_direct_bitcasts() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
func @f(i64, i64) -> f32 export {
block0(src: i64, dst: i64):
  w = load.i64 notrap src
  z = load.i32 notrap src+8
  lo = trunc.i32 w
  f0 = bitcast.f32 lo
  c32 = iconst.i64 32
  sh = ushr w, c32
  hi = trunc.i32 sh
  f1 = bitcast.f32 hi
  f2 = bitcast.f32 z
  s0 = fadd f0, f1
  s1 = fadd s0, f2
  return s1
}
func @drive(f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(a: f32, b: f32, c: f32):
  p = stack_addr ss0
  q = stack_addr ss1
  store a, p
  store b, p+4
  store c, p+8
  r = call @f(p, q)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("bitcast"), "float bitcasts should disappear:\n{ir}");
        assert!(!ir.contains("load.i64") && !ir.contains("load.i32"), "int loads should become load.f32:\n{ir}");
        assert_eq!(ir.matches("load.f32").count(), 3, "expected 3 f32 loads:\n{ir}");
        let drive = orig.decls.func_by_name("drive").unwrap();
        for [a, b, c] in [[1.5f32, -2.25, 0.5], [0.0, -0.0, f32::INFINITY], [3.25, f32::NAN, 1.0]] {
            let args = [a, b, c].map(|x| Val::new(Type::F32, x.to_bits() as u128));
            check_refines(&run_outcome(&orig, drive, &args, 200), &run_outcome(&m, drive, &args, 200)).unwrap();
        }

        // Also handles load.i64 that still has a store copy (like set_listener slow path).
        let src_copy = r#"
func @f(i64, i64) -> f32 export {
block0(src: i64, dst: i64):
  w = load.i64 notrap src
  lo = trunc.i32 w
  f0 = bitcast.f32 lo
  c32 = iconst.i64 32
  sh = ushr w, c32
  hi = trunc.i32 sh
  f1 = bitcast.f32 hi
  store w, dst
  s = fadd f0, f1
  return s
}
"#;
        let orig_c = parse_module(src_copy).unwrap();
        let mut mc = orig_c.clone();
        let idc = mc.decls.func_by_name("f").unwrap();
        let cxc = PassCtx { decls: &mc.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], mc.bodies[idc.index()].as_mut().unwrap(), &cxc);
        verify_module(&mc).unwrap();
        let irc = forge_ir::print::function_to_string(mc.body(idc).unwrap(), Some(&mc.decls));
        assert!(!irc.contains("bitcast") && irc.contains("load.i64") && irc.matches("load.f32").count() == 2, "{irc}");
    }

    #[test]
    fn splat_reassembly_ignores_a_wider_extract() {
        use forge_interp::{check_refines, run_outcome};
        // A 64-bit lane of a 256-bit integer vector is a scalar; a splat of
        // it is a 128-bit vector. The equally wide 128-bit shape is only the
        // low half of the 256-bit value, so the splat is not that value even
        // when its halves are equal.
        let src = r#"
func @f(i16) -> v128 export {
block0(x: i16):
  w = splat.i16x16 x
  e = extractlane.f64x4 w, 0
  s = splat.f64x2 e
  return s
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("splat.f64x2"), "the splat must stay: a wide extract is not its source\n{ir}");
        for x in [0i16, 1, -1, 0x1234] {
            let args = [Val::new(Type::I16, x as u16 as u128)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn elides_vector_lane_reassembly_from_same_source() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
func @reassemble_i64x2(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  s = splat.i64x2 lo
  r = insertlane.i64x2 s, hi, 1
  return r
}
func @reassemble_bitcast_f64x2(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  flo = bitcast.f64 lo
  fhi = bitcast.f64 hi
  s = splat.f64x2 flo
  r = insertlane.f64x2 s, fhi, 1
  return r
}
func @reassemble_i32x4(v128) -> v128 export {
block0(v: v128):
  e0 = extractlane.i32x4 v, 0
  e1 = extractlane.i32x4 v, 1
  e2 = extractlane.i32x4 v, 2
  e3 = extractlane.i32x4 v, 3
  s = splat.i32x4 e0
  t1 = insertlane.i32x4 s, e1, 1
  t2 = insertlane.i32x4 t1, e2, 2
  t3 = insertlane.i32x4 t2, e3, 3
  return t3
}
func @swap_i64x2_kept(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  s = splat.i64x2 hi
  r = insertlane.i64x2 s, lo, 1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4", "swap_i64x2_kept"] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4"] {
            let id = m.decls.func_by_name(name).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(
                !ir.contains("extractlane") && !ir.contains("insertlane") && !ir.contains("splat"),
                "{name} should simplify to identity:\n{ir}"
            );
        }
        let swap_id = m.decls.func_by_name("swap_i64x2_kept").unwrap();
        let swap_ir = forge_ir::print::function_to_string(m.body(swap_id).unwrap(), Some(&m.decls));
        assert!(swap_ir.contains("insertlane"), "lane swap must NOT simplify to identity:\n{swap_ir}");
        for bits in [0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128, 0u128, u128::MAX] {
            let args = [Val::new(Type::V128, bits)];
            for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4", "swap_i64x2_kept"] {
                let id = orig.decls.func_by_name(name).unwrap();
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn lane_reassembly_ignores_a_wider_extract() {
        use forge_interp::{check_refines, run_outcome};
        // extractlane.i64x4 of a 256-bit value reads the same bits as the
        // low v128 half, so a chain rebuilding an i64x2 from two of its
        // lanes rebuilds vhalf.lo(src), not src.
        let src = r#"
func @f(v128, v128) -> v128 export {
block0(v0: v128, v1: v128):
  w = vconcat v0, v1
  lo = extractlane.i64x4 w, 0
  hi = extractlane.i64x4 w, 1
  s = splat.i64x2 lo
  r = insertlane.i64x2 s, hi, 1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("insertlane.i64x2"), "the chain must stay: it is not the v256 source\n{ir}");
        for bits in [0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128, 0u128, u128::MAX] {
            let args = [Val::new(Type::V128, bits), Val::new(Type::V128, !bits)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }
}
