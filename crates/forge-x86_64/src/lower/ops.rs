//! Lowering of non-terminator instructions.
//!
//! Operand discipline (keeps use counts exact): every IR operand reference
//! is turned into exactly one of `reg(v)`, `ext32/ext64(v)` or an absorbed
//! immediate (`consume(v)`), never two of them.
//!
//! The scalar operations are also available on plain registers
//! (`unary_rr`, `binary_rrr`): the lane-wise fallback of the vector
//! lowering reuses them.

use forge_codegen::{LibCall, TlsModel};

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in rax.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.vreg(r);
                    self.emit(MInst::Mov { rd, rm: rr(RAX) });
                }
            }
            InstData::Iconst { ty, imm } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::MovImm { sz: op_sz(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::FConst { sz: fsz(ty), rd, bits });
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => {
                let flag = f.result(inst, 1);
                let flag_used = self.c.uses[flag.index()] > 0;
                let cc = self.emit_overflow(inst, op, args[0], args[1]);
                if flag_used {
                    let rd = self.vreg(flag);
                    self.emit(MInst::Setcc { cc, rd });
                }
            }
            InstData::Icmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, addr, offset, .. } => {
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, offset, inst)?;
            }
            InstData::Store { .. } if self.pair_copy(inst) => {}
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && self.store_update(inst, value, addr, offset) => {}
            InstData::Store { flags, value, addr, offset } => {
                let ty = self.ty(value);
                if ty.is_int()
                    && let Some(imm) = self.imm(value)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.c.volatile_imm_store |= flags.contains(MemFlags::VOLATILE);
                    self.emit(MInst::StoreImm { sz: nat_sz(ty), imm, mem });
                } else if self.foldable_tls_addr(addr, inst)
                    && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
                    && store_op(ty) == StoreOp::Q64
                {
                    self.consume(addr);
                    let rs = self.reg(value);
                    self.emit(MInst::TlsStore { rs, target: RelocTarget::Data(data), offset });
                } else {
                    let rs = self.reg(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::VariadicStart if crate::abi::uses_win64(&self.f.sig, self.c.win64) => {
                if self.f.sig.variadic_from.is_none() {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                }
                // The cursor starts at the first variadic argument's home slot:
                // argument positions, where an i128 takes two slots.
                let (home, _) = crate::abi::variadic_home(&self.f.sig, self.c.win64)?;
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: home as i32 } });
            }
            // System V: the `va_list` that `lower_params` initialized next
            // to the register save area.
            InstData::VariadicStart => {
                let Some(slot) = self.c.va_area else {
                    return Err(CodegenError::Abi("va_start outside variadic function".into()));
                };
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::StackAddr { rd, slot, off: crate::abi::VA_LIST_OFFSET });
            }
            InstData::StackAddr { slot, offset } => {
                let rd = self.vreg(f.first_result(inst));
                self.stack_addr(rd, slot, offset);
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                self.emit(MInst::SymbolAddr { rd, target, offset, got });
            }
            InstData::TlsAddr { data } if let Some(initial) = self.static_tls_block(data) => {
                let rd = self.vreg(f.first_result(inst));
                self.emit(MInst::TlsExec { rd, target: RelocTarget::Data(data), initial });
            }
            InstData::TlsAddr { data } => {
                let rd = self.vreg(f.first_result(inst));
                // PE TLS reads the TEB using RAX and RCX. Other targets call
                // a TLS accessor and need the usual call-clobber set.
                let clobbers = if self.c.win64 {
                    PRegSet::EMPTY.with(RAX).with(RCX)
                } else {
                    self.c.has_calls = true;
                    call_clobbers(false)
                };
                let info = self.add_info(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY.with(RAX), clobbers, ..Default::default() });
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                if callee == forge_codegen::legalize::libcall_func_id(forge_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__forge_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.vreg(f.first_result(inst));
                    self.emit(MInst::MovImm { sz: Sz::L, rd, value: 0 });
                } else if let Some(lc) = forge_codegen::legalize::func_id_libcall(callee) {
                    let sig = forge_codegen::legalize::libcall_signature(lc);
                    if self.c.win64 && sig.params.iter().chain(&sig.returns).any(|p| p.ty == Type::I128) {
                        self.win64_wide_libcall(inst, lc, &sig, &args);
                    } else {
                        self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
                    }
                } else if let Some(desc) = self.decls.func(callee).name.strip_prefix(crate::X86_ASM_PREFIX) {
                    self.lower_asm(inst, desc, &args)?;
                } else {
                    let sig = &self.decls.func(callee).sig;
                    self.lower_call(inst, sig, Ok(RelocTarget::Func(callee)), &args)?;
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let sig = &f.sigs[sig.index()];
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                self.lower_call(inst, sig, Err(callee), &args)?;
            }
            InstData::MemOp { kind, args } => self.lower_memop(kind, args)?,
            InstData::AtomicLoad { ty, addr, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                // x86 loads are acquire loads (TSO).
                let rd = self.vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, 0, inst)?;
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.ty(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                if order == AtomicOrdering::SeqCst {
                    let rd = self.new_int();
                    self.emit(MInst::Xchg { sz: nat_sz(ty), rd, rs, mem });
                } else {
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::AtomicRmw { op, ty, addr, value, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let sz = nat_sz(ty);
                if self.c.uses[f.first_result(inst).index()] == 0
                    && let Some(imm) = self.imm(value)
                    && let Some(op) = match op {
                        AtomicRmwOp::Add => Some(AluOp::Add),
                        AtomicRmwOp::Sub => Some(AluOp::Sub),
                        AtomicRmwOp::And => Some(AluOp::And),
                        AtomicRmwOp::Or => Some(AluOp::Or),
                        AtomicRmwOp::Xor => Some(AluOp::Xor),
                        _ => None,
                    }
                {
                    self.consume(value);
                    let mem = self.amode(addr, 0, inst);
                    self.emit(MInst::AluMemImm { sz, op, mem, imm, locked: true });
                    return Ok(());
                }
                let rs = self.reg(value);
                let mem = self.amode(addr, 0, inst);
                let lop = match op {
                    AtomicRmwOp::Xchg => {
                        self.emit(MInst::Xchg { sz, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::Add | AtomicRmwOp::Sub => {
                        self.emit(MInst::LockXadd { sz, sub: op == AtomicRmwOp::Sub, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::And => RmwOp::And,
                    AtomicRmwOp::Nand => RmwOp::Nand,
                    AtomicRmwOp::Or => RmwOp::Or,
                    AtomicRmwOp::Xor => RmwOp::Xor,
                    AtomicRmwOp::Smin => RmwOp::Smin,
                    AtomicRmwOp::Smax => RmwOp::Smax,
                    AtomicRmwOp::Umin => RmwOp::Umin,
                    AtomicRmwOp::Umax => RmwOp::Umax,
                };
                self.emit(MInst::AtomicRmwLoop { op: lop, sz, mem, rs });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.vreg(f.first_result(inst));
                let rexp = self.reg(expected);
                let rnew = self.reg(replacement);
                let mem = self.amode(addr, 0, inst);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rexp });
                self.emit(MInst::LockCmpxchg { sz: nat_sz(ty), mem, rnew });
                self.emit(MInst::Mov { rd, rm: rr(RAX) });
            }
            InstData::Fence { order } => {
                if order == AtomicOrdering::SeqCst {
                    self.emit(MInst::Mfence);
                }
            }
            // Used by the frame layout (stack slot coloring) only.
            InstData::Lifetime { .. } => {}
            InstData::Vconst { .. }
            | InstData::Splat { .. }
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
            | InstData::VHalf { .. } => self.lower_vector(inst)?,
            InstData::Jump { .. }
            | InstData::Invoke { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Return { .. }
            | InstData::Trap { .. } => {
                return Err(CodegenError::Invalid("terminator in the middle of a block".into()));
            }
        }
        Ok(())
    }

    fn store_update(&mut self, store: Inst, value: Value, addr: Value, offset: i32) -> bool {
        let f = self.f;
        let ty = self.ty(value);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return false;
        }
        let Some(update) = self.fusable(value, store) else { return false };
        let InstData::Binary { op, args: [a, b] } = *f.inst(update) else { return false };
        let op = match op {
            BinaryOp::Iadd => AluOp::Add,
            BinaryOp::Isub => AluOp::Sub,
            BinaryOp::Band => AluOp::And,
            BinaryOp::Bor => AluOp::Or,
            BinaryOp::Bxor => AluOp::Xor,
            _ => return false,
        };
        let last_impure = f.block_insts(Block(self.cur_block))[..self.cur_pos]
            .iter()
            .rev()
            .find(|&&i| !f.inst(i).is_pure())
            .copied();
        let matching_load = |v: Value| -> Option<(Inst, Value)> {
            let load = self.fusable(v, update)?;
            if Some(load) != last_impure {
                return None;
            }
            let InstData::Load { flags: lflags, ty: lty, addr: from, offset: off } = *f.inst(load) else { return None };
            (!lflags.contains(MemFlags::VOLATILE) && lty == ty && f.resolve(from) == f.resolve(addr) && off == offset)
                .then_some((load, from))
        };
        let Some((load, from, rhs)) = matching_load(a)
            .map(|(l, from)| (l, from, b))
            .or_else(|| op.commutes().then(|| matching_load(b).map(|(l, from)| (l, from, a))).flatten())
        else {
            return false;
        };
        self.fuse(update);
        self.fuse(load);
        self.consume(from);
        if let Some(imm) = self.imm(rhs) {
            self.consume(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm, locked: false });
        } else {
            let rs = self.reg(rhs);
            let mem = self.amode(addr, offset as i64, store);
            self.emit(MInst::AluMemReg { sz: nat_sz(ty), op, mem, rs });
        }
        true
    }

    fn lower_load(&mut self, rd: Reg, ty: Type, addr: Value, offset: i32, inst: Inst) -> R<()> {
        let op = load_op(ty);
        // A Win64 symbol address is RIP-relative. Fold it directly into the
        // load, including an atomic acquire load of an import or heap handle.
        if self.c.win64 && let Some(&InstData::SymbolAddr { sym, offset: base }) = self.f.value_inst_data(self.f.resolve(addr))
            && let Some(offset) = offset.checked_add(base)
        {
            let (target, _) = self.symbol_target(sym)?;
            self.consume(addr);
            self.emit(MInst::LoadSymbol { op, rd, target, offset });
        } else if self.foldable_tls_addr(addr, inst)
            && let InstData::TlsAddr { data } = *self.f.inst(self.f.value_inst(self.f.resolve(addr)).unwrap())
            && op == LoadOp::Q64
        {
            // The one use of a local-exec TLS address is this 64-bit load:
            // read it straight from the segment instead of materializing
            // the address with `mov r, fs:0; lea r, [r + disp32]`.
            self.consume(addr);
            self.emit(MInst::TlsLoad { rd, target: RelocTarget::Data(data), offset });
        } else {
            let mem = self.amode(addr, i64::from(offset), inst);
            self.emit(MInst::Load { op, rd, mem });
        }
        Ok(())
    }

    /// Is the address of a symbol with linkage `l` loaded from the GOT?
    /// On ELF a default-visibility definition can be preempted when it ends
    /// up in a shared object, so it goes through the GOT too (the linker
    /// relaxes the load to a `lea` when the symbol binds locally).
    fn through_got(&self, l: Linkage) -> bool {
        if self.c.win64 { return false; }
        matches!(l, Linkage::Import | Linkage::Weak) || (!self.darwin && matches!(l, Linkage::Export | Linkage::WeakImport))
    }

    /// The stack-protector guard value (`forge_codegen::stack_protect`):
    /// `%fs:0x28` on Linux (the TCB's `stack_guard`, glibc and musl),
    /// `___stack_chk_guard` through the GOT on Darwin, `__security_cookie`
    /// (MSVC) or `__stack_chk_guard` (MinGW) on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.vreg(self.f.first_result(inst));
        if self.c.win64 {
            let target = if self.c.msvc { LibCall::SecurityCookie } else { LibCall::StackChkGuard };
            self.emit(MInst::LoadSymbol { op: LoadOp::Q64, rd, target: RelocTarget::LibCall(target), offset: 0 });
        } else if self.darwin {
            let addr = self.new_int();
            self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(LibCall::StackChkGuard), offset: 0, got: true });
            self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: addr, disp: 0 } });
        } else {
            self.emit(MInst::LoadFs { rd, disp: 0x28 });
        }
    }

    /// Some(initial exec?) for an ELF thread-local in the static TLS block, `None` for `__tls_get_addr`.
    fn static_tls_block(&self, data: DataId) -> Option<bool> {
        match self.c.tls?.model_for(self.decls.data(data).linkage) {
            TlsModel::LocalExec => Some(false),
            TlsModel::InitialExec => Some(true),
            TlsModel::GeneralDynamic | TlsModel::LocalDynamic => None,
        }
    }

    /// `v` is a local-exec TLS address defined once, in this block, used
    /// only here: the access can carry the TLS offset itself.
    fn foldable_tls_addr(&self, v: Value, user: Inst) -> bool {
        let v = self.f.resolve(v);
        let Some(d) = self.f.value_inst(v) else { return false };
        self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && self.c.uses[v.index()] == 1
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && matches!(*self.f.inst(d), InstData::TlsAddr { data } if self.static_tls_block(data) == Some(false))
    }

    pub(super) fn symbol_target(&self, sym: Symbol) -> R<(RelocTarget, bool)> {
        Ok(match sym {
            Symbol::Func(id) => {
                let l = self.decls.func(id).linkage;
                (RelocTarget::Func(id), self.through_got(l))
            }
            Symbol::Data(id) => {
                let d = self.decls.data(id);
                if d.kind == DataKind::ThreadLocal {
                    return Err(CodegenError::Invalid(format!("symbol_addr of thread-local @{}; use tls_addr", d.name)));
                }
                (RelocTarget::Data(id), self.through_got(d.linkage))
            }
        })
    }

    // ------------------------------------------------------------ helpers

    /// 8-byte loads from `[s + o]`, `[s + o + 8]` stored only to `[d + p]`,
    /// `[d + p + 8]`: one 16-byte `movups` load and store (8 bytes of code
    /// instead of 16), as a copy of 16 bytes or more is.
    ///
    /// * A run of stores ending at `last`, each of a single-use load, all
    ///   loads before the first store with no memory write since: the
    ///   loads, then the stores, in pairs where the offsets allow.
    /// * A copy that alternates (load, store, load, store) where the first
    ///   store cannot overlap the second load.
    fn pair_copy(&mut self, last: Inst) -> bool {
        let f = self.f;
        let k = self.cur_pos;
        let insts = f.block_insts(Block(self.cur_block));
        if k == 0 || insts.get(k) != Some(&last) {
            return false;
        }
        let store = |me: &Self, i: Inst| match *f.inst(i) {
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && !me.c.fused[i.index()] && me.c.hoist_to[i.index()] == NONE =>
            {
                Some((f.resolve(value), f.resolve(addr), offset))
            }
            _ => None,
        };
        let load = |me: &Self, v: Value| -> Option<(Inst, Value, i32)> {
            let i = f.value_inst(v)?;
            match *f.inst(i) {
                InstData::Load { ty: Type::I64, flags, addr, offset }
                    if !flags.contains(MemFlags::VOLATILE)
                        && me.c.uses[v.index()] == 1
                        && me.c.inst_block[i.index()] == me.cur_block
                        && !me.c.fused[i.index()]
                        && me.c.hoist_to[i.index()] == NONE =>
                {
                    Some((i, f.resolve(addr), offset))
                }
                _ => None,
            }
        };
        let color = |me: &Self, i: Inst| me.c.inst_color[i.index()];
        let Some((v_last, d, _)) = store(self, last) else { return false };
        // (store, load, store offset, load offset), last store first.
        let mut run: SmallVec<[(Inst, Inst, i32, i32); 8]> = SmallVec::new();
        let mut src = None;
        let mut j = k + 1;
        while j > 0 && run.len() < 16 {
            let si = insts[j - 1];
            let Some((v, sd, so)) = store(self, si) else { break };
            let Some((li, ls, lo)) = load(self, v) else { break };
            if sd != d || *src.get_or_insert(ls) != ls {
                break;
            }
            run.push((si, li, so, lo));
            j -= 1;
        }
        run.reverse();
        let pairs = |run: &[(Inst, Inst, i32, i32)]| {
            let mut out: SmallVec<[(usize, bool); 8]> = SmallVec::new();
            let mut i = 0;
            while i < run.len() {
                let pair = i + 1 < run.len()
                    && run[i].2.checked_add(8) == Some(run[i + 1].2)
                    && run[i].3.checked_add(8) == Some(run[i + 1].3);
                out.push((i, pair));
                i += if pair { 2 } else { 1 };
            }
            out
        };
        if run.len() >= 2 {
            // Drop leading stores whose loads follow an earlier one of the run.
            while run.len() >= 2 && !run.iter().all(|r| color(self, r.1) + 1 == color(self, run[0].0)) {
                run.remove(0);
            }
            let groups = pairs(&run);
            if run.len() >= 2 && groups.iter().any(|g| g.1) {
                let (s, n) = (src.unwrap(), run.len());
                for &(_, li, _, _) in &run {
                    self.fuse(li);
                }
                for &(si, ..) in &run[..n - 1] {
                    self.c.fused[si.index()] = true;
                }
                for _ in 1..n {
                    self.consume(s);
                    self.consume(d);
                }
                let (so0, lo0) = (run[0].2, run[0].3);
                let lm = self.amode(s, lo0 as i64, run[0].1);
                let sm = self.amode(d, so0 as i64, run[0].0);
                let mut regs: SmallVec<[Reg; 8]> = SmallVec::new();
                for &(i, pair) in &groups {
                    let (op, rd) = if pair { (LoadOp::V128, self.new_vec()) } else { (load_op(Type::I64), self.new_int()) };
                    self.emit(MInst::Load { op, rd, mem: shift_amode(lm, run[i].3 - lo0) });
                    regs.push(rd);
                }
                for (&(i, pair), &rs) in groups.iter().zip(&regs) {
                    let op = if pair { StoreOp::V128 } else { store_op(Type::I64) };
                    self.emit(MInst::Store { op, rs, mem: shift_amode(sm, run[i].2 - so0) });
                }
                return true;
            }
        }
        // Alternating: load, store `s1`, load (right before `last`), `last`.
        if k < 2 || f.value_inst(v_last) != Some(insts[k - 1]) {
            return false;
        }
        let s1 = insts[k - 2];
        let Some((v1, a1, o1)) = store(self, s1) else { return false };
        let o2 = match *f.inst(last) {
            InstData::Store { offset, .. } => offset,
            _ => return false,
        };
        if a1 != d || o1.checked_add(8) != Some(o2) {
            return false;
        }
        let (Some((l1, la1, lo1)), Some((l2, la2, lo2))) = (load(self, v1), load(self, v_last)) else { return false };
        if la1 != la2 || lo1.checked_add(8) != Some(lo2) {
            return false;
        }
        // The second load moves above the first store.
        if color(self, l1) + 1 != color(self, s1) || color(self, l2) != color(self, s1) {
            return false;
        }
        let disjoint = if la2 == a1 {
            lo2 as i64 >= o1 as i64 + 8 || lo2 as i64 + 8 <= o1 as i64
        } else {
            match (f.value_inst_data(la2), f.value_inst_data(a1)) {
                (Some(&InstData::StackAddr { slot: x, .. }), Some(&InstData::StackAddr { slot: y, .. })) => x != y,
                _ => false,
            }
        };
        if !disjoint {
            return false;
        }
        self.fuse(l1);
        self.fuse(l2);
        self.c.fused[s1.index()] = true;
        // The second users of both addresses (the other load, the other store).
        self.consume(la1);
        self.consume(a1);
        let x = self.new_vec();
        let lm = self.amode(la1, lo1 as i64, l1);
        self.emit(MInst::Load { op: LoadOp::V128, rd: x, mem: lm });
        let sm = self.amode(a1, o1 as i64, s1);
        self.emit(MInst::Store { op: StoreOp::V128, rs: x, mem: sm });
        true
    }

    /// Address mode for an access at `addr + offset`:
    /// `[base + index << shift + disp]`, folding constant offsets, stack
    /// slots, and one add with an optionally scaled index.
    pub(super) fn amode(&mut self, addr: Value, offset: i64, user: Inst) -> AMode {
        let mut a = self.f.resolve(addr);
        let mut disp = offset;
        let mut user = user;
        // a = x + const
        while let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
            let Some(c) = self.iconst(k) else { break };
            let Some(nd) = disp.checked_add(c as i64).filter(|&nd| i32::try_from(nd).is_ok()) else { break };
            if self.iconst(x).is_some() {
                break;
            }
            self.fuse(d);
            self.consume(k);
            disp = nd;
            a = self.f.resolve(x);
            user = d;
        }
        if disp != disp as i32 as i64 {
            let rn = self.reg(a);
            let c = self.load_const(Sz::Q, disp as u64);
            return AMode::Index { base: rn, index: c, shift: 0, disp: 0 };
        }
        let disp = disp as i32;
        if let Some((slot, off)) = self.frame_slot(a, disp) {
            self.consume(a);
            return AMode::Slot { slot, off };
        }
        if let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            && self.iconst(args[0]).is_none()
            && self.iconst(args[1]).is_none()
        {
            self.fuse(d);
            return self.add_amode(d, args[0], args[1], disp);
        }
        // `x + y` / `x + (y << k)` only used as the address of loads and
        // stores of its block: every one of them takes the indexed SIB mode
        // `[base + index*scale + disp]` and the add dies (its operands get
        // one more reader each).
        if self.ty(a) == Type::I64
            && self.c.other_uses[a.index()] == 0
            && let Some(d) = self.f.value_inst(a)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            && self.iconst(args[0]).is_none()
            && self.iconst(args[1]).is_none()
        {
            self.consume(a);
            let (x, y) = (self.f.resolve(args[0]), self.f.resolve(args[1]));
            for (b, i) in [(x, y), (y, x)] {
                if b != i && let Some((_, src, _, shift, _)) = self.scaled_index(i, d) {
                    let s = self.f.resolve(src);
                    self.c.uses[b.index()] += 1;
                    self.c.uses[s.index()] += 1;
                    return self.indexed_amode(b, s, shift, disp);
                }
            }
            self.c.uses[x.index()] += 1;
            self.c.uses[y.index()] += 1;
            return self.indexed_amode(x, y, 0, disp);
        }
        let base = self.reg(a);
        AMode::Base { base, disp }
    }

    fn frame_slot(&self, addr: Value, disp: i32) -> Option<(u32, i32)> {
        let InstData::StackAddr { slot, offset } = *self.f.value_inst_data(self.f.resolve(addr))? else { return None };
        if self.c.win64 && self.f.slots[slot.index()].align > 16 {
            return None;
        }
        Some((slot.0, offset.checked_add(disp)?))
    }

    fn indexed_amode(&mut self, base: Value, index: Value, shift: u8, disp: i32) -> AMode {
        if let Some((slot, off)) = self.frame_slot(base, disp) {
            self.consume(base);
            AMode::SlotIndex { slot, off, index: self.reg(index), shift }
        } else {
            AMode::Index { base: self.reg(base), index: self.reg(index), shift, disp }
        }
    }

    /// A value computed as a SIB scale times an index (`idx << 1..=3` or
    /// `idx * (2|4|8)`). Returns `(def, index, scale, shift, single_use)`.
    ///
    /// Single-use values match at 32-bit (for `lea`) and 64-bit widths.
    /// Multi-use values match only at 64-bit pointer width and only when
    /// every use is a same-block 64-bit `iadd` (`non_scale_uses == 0`), so
    /// folding every user eliminates the shift/mul without keeping both the
    /// index and the scaled value live.
    fn scaled_index(&self, v: Value, user: Inst) -> Option<(Inst, Value, Value, u8, bool)> {
        let rv = self.f.resolve(v);
        let (d, single) = if let Some(d) = self.fusable(rv, user) {
            (d, true)
        } else if self.ty(rv) == Type::I64
            && self.c.non_scale_uses[rv.index()] == 0
            && let Some(d) = self.f.value_inst(rv)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
        {
            (d, false)
        } else {
            return None;
        };
        let InstData::Binary { op, args: [a, b] } = *self.f.inst(d) else { return None };
        let (index, scale, shift) = match op {
            BinaryOp::Ishl => (a, b, self.iconst(b)? % u64::from(self.ty(rv).bits())),
            BinaryOp::Imul => {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                let k = self.iconst(scale)?;
                if !k.is_power_of_two() { return None; }
                (index, scale, u64::from(k.trailing_zeros()))
            }
            _ => return None,
        };
        if self.iconst(index).is_some() {
            return None;
        }
        (1..=3).contains(&shift).then_some((d, index, scale, shift as u8, single))
    }

    fn scaled_add(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> Option<AMode> {
        let (rx, ry) = (self.f.resolve(x), self.f.resolve(y));
        if rx == ry {
            return None;
        }
        for (base, scaled) in [(x, y), (y, x)] {
            if let Some((di, index, scale, shift, single)) = self.scaled_index(scaled, d) {
                if single {
                    self.fuse(di);
                    self.consume(scale);
                } else {
                    self.consume(scaled);
                    let s = self.f.resolve(index);
                    self.c.uses[s.index()] += 1;
                }
                return Some(self.indexed_amode(base, index, shift, disp));
            }
        }
        None
    }

    fn add_amode(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> AMode {
        if let Some(mem) = self.scaled_add(d, x, y, disp) {
            return mem;
        }
        self.indexed_amode(x, y, 0, disp)
    }

    /// The address of the load that reads `callee` (through `nonnull`),
    /// folded into the indirect call `call`: the load's one use, in its
    /// block, with no write to memory between them but the call's own.
    fn loaded_target(&mut self, callee: Value, call: Inst) -> Option<AMode> {
        // The jump reads its target after the epilogue frees the frame. A
        // slot's address held in a plain register (a block parameter, a
        // select, a Win64 slot aligned above 16) is no register the
        // emitter knows to read before it: such a function loads first.
        if self.c.has_stack_addr {
            return None;
        }
        let f = self.f;
        let mut v = f.resolve(callee);
        let mut marker = None;
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            if self.c.uses[v.index()] != 1 {
                return None;
            }
            marker = Some(v);
            v = f.resolve(arg);
        }
        let d = f.value_inst(v)?;
        let InstData::Load { ty: Type::I64, flags, addr, offset } = *f.inst(d) else { return None };
        // A call starts a color of its own: the load's is the one before.
        let color = self.c.inst_color[call.index()] - u32::from(f.inst(call).writes_memory());
        if flags.contains(MemFlags::VOLATILE)
            || self.c.uses[v.index()] != 1
            || self.c.inst_block[d.index()] != self.c.inst_block[call.index()]
            || self.c.inst_color[d.index()] != color
            || self.c.fused[d.index()]
            || self.c.hoist_to[d.index()] != NONE
        {
            return None;
        }
        self.fuse(d);
        if let Some(m) = marker {
            self.consume(m);
        }
        Some(self.amode(addr, offset as i64, d))
    }

    /// A single-use load of type `ty` that can be folded into `user` as a
    /// memory operand.
    pub(super) fn mem_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<AMode> {
        let d = self.fusable(v, user)?;
        let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d) else { return None };
        if lty != ty {
            return None;
        }
        self.fuse(d);
        Some(self.amode(addr, offset as i64, d))
    }

    /// `uext(lo) | (uext(hi) << 32)` of two i32 loads of adjacent words
    /// (`a | b`, computed by `inst`) with no store since: the address of
    /// the 64-bit word they make up (forwarding rebuilt an 8-byte copy
    /// from its two fields; a load is one instruction, the shift and the
    /// or are two).
    fn halves_word(&mut self, inst: Inst, a: Value, b: Value) -> Option<AMode> {
        let f = self.f;
        let color = self.c.inst_color[inst.index()];
        let blk = self.c.inst_block[inst.index()];
        let load32 = |me: &Self, v: Value| -> Option<(Value, i32)> {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(f.resolve(v))? else { return None };
            let d = f.value_inst(f.resolve(arg))?;
            let InstData::Load { ty: Type::I32, flags, addr, offset } = *f.inst(d) else { return None };
            (!flags.contains(MemFlags::VOLATILE) && me.c.inst_block[d.index()] == blk && me.c.inst_color[d.index()] == color)
                .then(|| (f.resolve(addr), offset))
        };
        for (lo, hi) in [(a, b), (b, a)] {
            let Some((p, o)) = load32(self, lo) else { continue };
            let Some(&InstData::Binary { op: BinaryOp::Ishl, args: sa }) = f.value_inst_data(f.resolve(hi)) else { continue };
            if self.iconst(sa[1]) != Some(32) {
                continue;
            }
            let Some((p2, o2)) = load32(self, sa[0]) else { continue };
            if p2 != p || o.checked_add(4) != Some(o2) {
                continue;
            }
            self.consume(a);
            self.consume(b);
            self.c.uses[p.index()] += 1;
            return Some(self.amode(p, o as i64, inst));
        }
        None
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.ty(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull {
            return Ok(()); // register alias, see `alias`
        }
        if forge_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.vreg(lo);
                self.emit(MInst::XmmToGpr { sz: Sz::Q, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.vreg(hi);
                self.emit(MInst::VExtr { size: 3, rd, rn, lane: 1 });
            }
            return Ok(());
        }
        if aty.is_vector() || ty.is_vector() {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.vreg(res);
        // The bits of a value read from memory (`f64::to_bits` of a field,
        // in every `total_cmp`): read them into the other kind of register,
        // instead of a load and a move between the two.
        if op == UnaryOp::Bitcast
            && ty.is_int() != aty.is_int()
            && matches!(ty, Type::I16 | Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64)
            && ty.bytes() == aty.bytes()
            && let Some(mem) = self.mem_operand(arg, inst, aty)
        {
            self.emit(MInst::Load { op: load_op(ty), rd, mem });
            return Ok(());
        }
        match op {
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let wide = ty.bits() == 64;
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, wide) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, true) => Some(LoadOp::S8Q),
                        (Type::I8, true, false) => Some(LoadOp::S8L),
                        (Type::I16, true, true) => Some(LoadOp::S16Q),
                        (Type::I16, true, false) => Some(LoadOp::S16L),
                        (Type::I32, true, _) => Some(LoadOp::S32Q),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
                }
            }
            UnaryOp::Ctz | UnaryOp::Clz if aty.bits() >= 32 && self.nonzero_at(inst, arg) => {
                let rn = self.reg(arg);
                let op = if op == UnaryOp::Ctz { BitOp::CtzNonZero } else { BitOp::ClzNonZero };
                self.emit(MInst::Bit { op, sz: op_sz(aty), rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if signed {
                    let rn = if fb < 32 { self.ext32(arg, true) } else { self.reg(arg) };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn });
                } else if fb < 32 {
                    let rn = self.ext32(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::L, fsz: fs, rd: dst, rn });
                } else if fb == 32 {
                    let rn = self.ext64(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::Q, fsz: fs, rd: dst, rn });
                } else {
                    let rn = self.reg(arg);
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            _ => {
                let rn = self.reg(arg);
                self.unary_rr(op, aty, ty, rd, rn)?;
            }
        }
        Ok(())
    }

    /// A `NonNull` marker or a unique incoming branch proved the input to
    /// this bit scan nonzero.
    fn nonzero_at(&self, inst: Inst, arg: Value) -> bool {
        let f = self.f;
        let arg = f.resolve(arg);
        if matches!(f.value_inst_data(arg), Some(InstData::Unary { op: UnaryOp::NonNull, .. })) { return true }
        let b = Block(self.c.inst_block[inst.index()]);
        if Some(b) == f.entry_block() || self.c.in_edges[b.index()] != 1 { return false }
        let Some(t) = f.terminator(self.c.last_pred[b.index()]) else { return false };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
        let cond = f.resolve(cond);
        if cond == arg { return then_dest.block == b }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { return false };
        let checks_arg = (f.resolve(x) == arg && self.iconst(y) == Some(0)) || (f.resolve(y) == arg && self.iconst(x) == Some(0));
        checks_arg && ((cc == IntCC::Ne && then_dest.block == b) || (cc == IntCC::Eq && else_dest.block == b))
    }

    /// `rd = op(rn)` on registers; `rn` holds a value of type `aty` (upper
    /// bits undefined), `rd` receives one of type `ty`.
    pub(super) fn unary_rr(&mut self, op: UnaryOp, aty: Type, ty: Type, rd: Reg, rn: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        // The operand zero-extended to 32 bits when it is narrower.
        let zext32 = |me: &mut Self| {
            if aty.bits() >= 32 {
                rn
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                t
            }
        };
        match op {
            UnaryOp::Ineg => self.emit(MInst::Un { op: UnOp::Neg, sz, rd, rn }),
            UnaryOp::Bnot => self.emit(MInst::Un { op: UnOp::Not, sz, rd, rn }),
            UnaryOp::Clz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: BitOp::Clz, sz, rd, rn });
                } else {
                    let t = zext32(self);
                    let c = self.new_int();
                    self.emit(MInst::Bit { op: BitOp::Clz, sz: Sz::L, rd: c, rn: t });
                    self.emit(MInst::AluImm { op: AluOp::Sub, sz: Sz::L, flags: false, rd, rn: c, imm: 32 - bits as i32 });
                }
            }
            UnaryOp::Ctz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: BitOp::Ctz, sz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::Or, sz: Sz::L, flags: false, rd: t, rn, imm: 1 << bits });
                    self.emit(MInst::Bit { op: BitOp::Ctz, sz: Sz::L, rd, rn: t });
                }
            }
            UnaryOp::Popcnt => {
                let t = zext32(self);
                self.emit(MInst::Bit { op: BitOp::Popcnt, sz, rd, rn: t });
            }
            UnaryOp::Bswap => match bits {
                64 | 32 => self.emit(MInst::Un { op: UnOp::Bswap, sz, rd, rn }),
                16 => self.emit(MInst::ShiftImm { op: ShOp::Rol, sz: Sz::W, rd, rn, amt: 8 }),
                _ => self.emit(MInst::Mov { rd, rm: rn }),
            },
            UnaryOp::Bitrev => {
                // Byte swap, then swap nibbles, bit pairs and bits.
                let wide = bits == 64;
                let mut t = self.new_int();
                self.emit(MInst::Un { op: UnOp::Bswap, sz, rd: t, rn });
                for (sh, mask) in [(4u8, 0x0F0F_0F0F_0F0F_0F0Fu64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
                    let (a, a2, b, b2, r) = (self.new_int(), self.new_int(), self.new_int(), self.new_int(), self.new_int());
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz, rd: a, rn: t, amt: sh });
                    if wide {
                        let m = self.load_const(Sz::Q, mask);
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: a2, rn: a, rm: m });
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: b, rn: t, rm: m });
                    } else {
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: a2, rn: a, imm: mask as u32 as i32 });
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: b, rn: t, imm: mask as u32 as i32 });
                    }
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: b2, rn: b, amt: sh });
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a2, rm: b2 });
                    t = r;
                }
                if bits < 32 {
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd, rn: t, amt: (32 - bits) as u8 });
                } else {
                    self.emit(MInst::Mov { rd, rm: t });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                self.emit(MInst::Ext { signed, from: nat_sz(aty), to: if bits == 64 && signed { Sz::Q } else { Sz::L }, rd, rn });
            }
            UnaryOp::Trunc | UnaryOp::NonNull => self.emit(MInst::Mov { rd, rm: rn }),
            UnaryOp::Fneg | UnaryOp::Fabs => self.emit(MInst::FNegAbs { abs: op == UnaryOp::Fabs, sz: fsz(ty), rd, rn }),
            UnaryOp::Sqrt => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUn { op: sse::SQRTSS, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::SQRTSS } else { sse::SQRTSD };
                    self.emit(MInst::VUn { op: o, rd, rn });
                }
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::VUnImm { op: sse::ROUNDSS, rd: t, rn: src, imm });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let o = if ty == Type::F32 { sse::ROUNDSS } else { sse::ROUNDSD };
                    self.emit(MInst::VUnImm { op: o, rd, rn, imm });
                }
            }
            UnaryOp::Round => {
                if ty == Type::F16 {
                    let src = self.promote_f16(rn);
                    let t = self.new_float();
                    self.emit(MInst::FRoundAway { sz: FSz::S, rd: t, rn: src });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FRoundAway { sz: fsz(ty), rd, rn });
                }
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let half = ty == Type::F16;
                let dst = if half { self.new_float() } else { rd };
                let fs = if half { FSz::S } else { fsz(ty) };
                if fb == 64 && !signed {
                    self.emit(MInst::U64ToF { fsz: fs, rd: dst, rn });
                } else if signed {
                    let t = if fb < 32 {
                        let t = self.new_int();
                        self.emit(MInst::Ext { signed: true, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                        t
                    } else {
                        rn
                    };
                    self.emit(MInst::IntToF { isz: Sz::op(fb), fsz: fs, rd: dst, rn: t });
                } else {
                    // Zero-extended (to 64 bits) and converted as signed.
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: false, from: nat_sz(aty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::IntToF { isz: if fb == 32 { Sz::Q } else { Sz::L }, fsz: fs, rd: dst, rn: t });
                }
                if half {
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: dst });
                }
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let (rn, fs) = if aty == Type::F16 { (self.promote_f16(rn), FSz::S) } else { (rn, fsz(aty)) };
                if bits >= 32 {
                    self.emit(MInst::FToInt { signed, isz: sz, fsz: fs, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FToInt { signed, isz: Sz::L, fsz: fs, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Sz::L, hi);
                        let clo = self.load_const(Sz::L, lo);
                        let t1 = self.new_int();
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: chi });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::L, rd: t1, rn: t, rm: chi });
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t1, rm: clo });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::G, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Sz::L, (1u64 << bits) - 1);
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: m });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::B, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => match (aty, ty) {
                (Type::F16, Type::F32) => self.emit(MInst::F16Cvt { kind: F16CvtKind::HToS, rd, rn }),
                (Type::F16, Type::F64) => {
                    let s = self.promote_f16(rn);
                    self.emit(MInst::VUn { op: sse::CVTSS2SD, rd, rn: s });
                }
                _ => self.emit(MInst::VUn { op: sse::CVTSS2SD, rd, rn }),
            },
            UnaryOp::FDemote => match (aty, ty) {
                (Type::F32, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn }),
                (Type::F64, Type::F16) => self.emit(MInst::F16Cvt { kind: F16CvtKind::DToH, rd, rn }),
                _ => self.emit(MInst::VUn { op: sse::CVTSD2SS, rd, rn }),
            },
            UnaryOp::Bitcast => {
                if ty.is_float() {
                    self.emit(MInst::GprToXmm { sz: Sz::from_bits(ty.bits()), rd, rn });
                } else {
                    self.emit(MInst::XmmToGpr { sz: Sz::from_bits(aty.bits()), rd, rn });
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ binary

    fn lower_binary(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        let rd = self.vreg(f.first_result(inst));
        if forge_codegen::legalize::is_v128_concat(f, inst) {
            // (lo, hi) i64 halves -> v128 (legalized `bitcast.v128`).
            let lo = self.reg(a);
            if self.iconst(b) == Some(0) {
                self.consume(b);
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd, rn: lo });
                return Ok(());
            }
            let hi = self.reg(b);
            let t = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn: lo });
            self.emit(MInst::VInsr { size: 3, rd, rn: t, rm: hi, lane: 1 });
            return Ok(());
        }
        if ty.is_vector() {
            return unsupported(format!("{} on {ty}", op.name()));
        }
        let bits = ty.bits();
        let sz = op_sz(ty);
        if bits >= 32 && matches!(op, BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi) && self.mul_both_words(op, a, b, rd) {
            return Ok(());
        }
        match op {
            BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                if bits == 64 && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && self.add_with_carry(inst, op, a, b, rd) {
                    return Ok(());
                }
                let aop = match op {
                    BinaryOp::Iadd => AluOp::Add,
                    BinaryOp::Isub => AluOp::Sub,
                    BinaryOp::Band => AluOp::And,
                    BinaryOp::Bor => AluOp::Or,
                    _ => AluOp::Xor,
                };
                if op == BinaryOp::Bor
                    && ty == Type::I64
                    && let Some(mem) = self.halves_word(inst, a, b)
                {
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                if op == BinaryOp::Bor && bits >= 32 && self.double_shift(inst, rd, a, b) {
                    return Ok(());
                }
                let (mut a, mut b) = (a, b);
                if aop.commutes() && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                if let Some(c) = self.iconst(b) {
                    // Zero-extending masks.
                    if op == BinaryOp::Band && matches!(c, 0xff | 0xffff | 0xffff_ffff) && c != ty.mask() {
                        self.consume(b);
                        let rn = self.reg(a);
                        let from = Sz::from_bits(64 - c.leading_zeros());
                        self.emit(MInst::Ext { signed: false, from, to: Sz::L, rd, rn });
                        return Ok(());
                    }
                    let dword_mask = op == BinaryOp::Band && bits == 64 && c <= u64::from(u32::MAX);
                    if let Some(imm) = if dword_mask { Some(c as i32) } else { self.imm(b) } {
                        let sz = if dword_mask { Sz::L } else { sz };
                        self.consume(b);
                        // x + c with x = y + (z << k): one lea.
                        if op == BinaryOp::Iadd
                            && bits >= 32
                            && let Some(d) = self.fusable(a, inst)
                            && let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(d)
                            && self.iconst(args[0]).is_none()
                            && self.iconst(args[1]).is_none()
                        {
                            self.fuse(d);
                            let mem = self.add_amode(d, args[0], args[1], imm);
                            self.emit(MInst::Lea { sz, rd, mem });
                            return Ok(());
                        }
                        let rn = self.reg(a);
                        if op == BinaryOp::Isub && imm != i32::MIN {
                            self.emit(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn, imm: imm.wrapping_neg() });
                        } else {
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                        }
                        return Ok(());
                    }
                }
                // x + (p <u q): the carry of `cmp p, q` (`adc x, 0`; for
                // `>=`, `sbb x, -1`).
                if op == BinaryOp::Iadd && bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some(du) = self.fusable(y, inst)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: c, .. } = *f.inst(du)
                            && let Some(dc) = self.fusable(c, du)
                            && let InstData::Icmp { cc, args } = *f.inst(dc)
                            && self.ty(args[0]).bits() <= 64
                            && f.resolve(x) != f.resolve(y)
                        {
                            let (p, q, lt) = match cc {
                                IntCC::Ult => (args[0], args[1], true),
                                IntCC::Ugt => (args[1], args[0], true),
                                IntCC::Uge => (args[0], args[1], false),
                                IntCC::Ule => (args[1], args[0], false),
                                _ => break,
                            };
                            // `emit_icmp` would swap a constant to the right,
                            // and reads the sign flag instead of the carry
                            // for a bound next to the sign bit.
                            if self.iconst(p).is_some() || self.sign_bit_test(if lt { IntCC::Ult } else { IntCC::Uge }, q).is_some() {
                                break;
                            }
                            self.fuse(du);
                            self.fuse(dc);
                            let rn = self.reg(x);
                            // Do not let emit_icmp fold a load by swapping the
                            // operands: ADC/SBB needs the carry from p - q,
                            // not an equivalent condition on different flags.
                            let got = self.emit_icmp(if lt { IntCC::Ult } else { IntCC::Uge }, p, q, None, inst);
                            debug_assert!(got == if lt { Cc::B } else { Cc::Ae });
                            let (aop, imm) = if lt { (AluOp::Adc, 0) } else { (AluOp::Sbb, -1) };
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Iadd && bits >= 32 && let Some(mem) = self.scaled_add(inst, a, b, 0) {
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                // Memory operand (the register operand is evaluated first).
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if (x == a || aop.commutes())
                            && f.resolve(x) != f.resolve(y)
                            && self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: aop, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: aop, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Imul => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(c) = self.iconst(y) {
                        if c.is_power_of_two() {
                            self.consume(y);
                            let rn = self.reg(x);
                            self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: c.trailing_zeros() as u8 });
                            return Ok(());
                        }
                        if matches!(c, 3 | 5 | 9) && bits >= 32 {
                            self.consume(y);
                            let rn = self.reg(x);
                            let shift = (c - 1).trailing_zeros() as u8;
                            self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift, disp: 0 } });
                            return Ok(());
                        }
                        if let Some(imm) = self.imm(y) {
                            self.consume(y);
                            if bits >= 32 && let Some(mem) = self.mem_operand(x, inst, ty) {
                                self.emit(MInst::ImulMemImm { sz, rd, mem, imm });
                                return Ok(());
                            }
                            let rn = self.reg(x);
                            self.emit(MInst::AluImm { op: AluOp::Imul, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                            let rn = self.reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: AluOp::Imul, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let count = self.shift_count(b, inst, bits);
                let rn = self.reg(a);
                if let Some(k) = self.iconst(count) {
                    self.consume(count);
                    self.shift_imm(op, ty, rd, rn, (k % u64::from(bits)) as u8);
                } else {
                    let rm = self.reg(count);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                    && (self.decls.commute_float_nans
                        || ((self.fprop(a) | self.fprop(b)) & F_NON_NAN) != 0
                        || self.is_known_non_nan_scalar(a)
                        || self.is_known_non_nan_scalar(b));
                if ty == Type::F16 {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    let pa = self.promote_f16(rn);
                    let pb = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd: t, rn: pa, rm: pb });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    // Fold nonzero scalar `FConst` directly into a RIP-relative
                    // literal-pool memory operand (scalar SSE2 ops have no
                    // alignment requirement).
                    if let Some((bits, size)) = self.fconst_bits(b).filter(|&(bits, _)| bits != 0) {
                        self.consume(b);
                        let rn = self.reg(a);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    if comm && let Some((bits, size)) = self.fconst_bits(a).filter(|&(bits, _)| bits != 0) {
                        self.consume(a);
                        let rn = self.reg(b);
                        self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                        return Ok(());
                    }
                    let pairs: &[(Value, Value)] = if comm { &[(a, b), (b, a)] } else { &[(a, b)] };
                    for &(reg_v, mem_v) in pairs {
                        if f.resolve(reg_v) != f.resolve(mem_v)
                            && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.reg(reg_v);
                            let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                            self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                            return Ok(());
                        }
                    }
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                let max = op == BinaryOp::Fmax;
                let (pa, pb) = (self.fprop(a), self.fprop(b));
                let safe_rhs = |pl: u8, pr: u8| {
                    if max {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_NEG_ZERO) != 0 || (pl & F_NOT_POS_ZERO) != 0)
                    } else {
                        (pr & F_NON_NAN) != 0 && ((pr & F_NOT_POS_ZERO) != 0 || (pl & F_NOT_NEG_ZERO) != 0)
                    }
                };
                let (ab, ba) = (safe_rhs(pa, pb), safe_rhs(pb, pa));
                if ab || ba {
                    let (lhs, rhs) = if ab { (a, b) } else { (b, a) };
                    let comm = ab && ba;
                    if ty == Type::F16 {
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        let la = self.promote_f16(rn);
                        let lb = self.promote_f16(rm);
                        let t = self.new_float();
                        let o = if max { sse::MAXSS } else { sse::MINSS };
                        self.emit(MInst::VAlu { op: o, comm, rd: t, rn: la, rm: lb });
                        self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                    } else {
                        let o = match (ty == Type::F32, max) {
                            (true, false) => sse::MINSS,
                            (true, true) => sse::MAXSS,
                            (false, false) => sse::MINSD,
                            (false, true) => sse::MAXSD,
                        };
                        let pairs: &[(Value, Value)] = if comm { &[(lhs, rhs), (rhs, lhs)] } else { &[(lhs, rhs)] };
                        for &(reg_v, mem_v) in pairs {
                            if let Some((bits, size)) = self.fconst_bits(mem_v).filter(|&(bits, _)| bits != 0) {
                                self.consume(mem_v);
                                let rn = self.reg(reg_v);
                                self.emit(MInst::VAluPool { op: o, rd, rn, bits, size });
                                return Ok(());
                            }
                        }
                        for &(reg_v, mem_v) in pairs {
                            if f.resolve(reg_v) != f.resolve(mem_v)
                                && self.fusable(mem_v, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                            {
                                let rn = self.reg(reg_v);
                                let mem = self.mem_operand(mem_v, inst, ty).unwrap();
                                self.emit(MInst::VAluMem { op: o, rd, rn, mem });
                                return Ok(());
                            }
                        }
                        let rn = self.reg(lhs);
                        let rm = self.reg(rhs);
                        self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                    }
                } else {
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let is_div = matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv);
                let partner_op = match op {
                    BinaryOp::Sdiv => BinaryOp::Srem,
                    BinaryOp::Srem => BinaryOp::Sdiv,
                    BinaryOp::Udiv => BinaryOp::Urem,
                    BinaryOp::Urem => BinaryOp::Udiv,
                    _ => unreachable!(),
                };
                // Fuse an adjacent same-operand div/rem pair in the same block
                // into one hardware `div`/`idiv` (quotient in RAX, rem in RDX).
                let mut partner: Option<Inst> = None;
                let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
                let (ra, rb) = (f.resolve(a), f.resolve(b));
                for &pi in preceding.iter().rev() {
                    if self.c.fused[pi.index()] {
                        continue;
                    }
                    let d = f.inst(pi);
                    if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                        && pop == partner_op
                        && f.resolve(pa) == ra
                        && f.resolve(pb) == rb
                    {
                        partner = Some(pi);
                        break;
                    }
                    if !d.is_pure() {
                        break;
                    }
                }
                let partner_rd = partner.and_then(|pi| {
                    let pr = f.first_result(pi);
                    if self.c.uses[pr.index()] == 0 {
                        return None;
                    }
                    // Ensure `pr` is not read between `pi` and `inst`, since we
                    // emit the fused division at `inst`.
                    let ppos = preceding.iter().position(|&x| x == pi)?;
                    let mut used_between = false;
                    for &mid in &preceding[ppos + 1..] {
                        if self.c.fused[mid.index()] {
                            continue;
                        }
                        f.for_each_arg(mid, |v| used_between |= f.resolve(v) == pr);
                        if used_between {
                            return None;
                        }
                    }
                    self.c.fused[pi.index()] = true;
                    self.consume(a);
                    self.consume(b);
                    Some(self.vreg(pr))
                });
                let rn = self.reg(a);
                let rm = self.reg(b);
                let ext = |me: &mut Self, r: Reg| -> Reg {
                    if bits >= 32 {
                        return r;
                    }
                    let t = me.new_int();
                    me.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn: r });
                    t
                };
                let (x, y) = (ext(self, rn), ext(self, rm));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let (res, other) = if is_div { (RAX, RDX) } else { (RDX, RAX) };
                self.emit(MInst::Mov { rd, rm: rr(res) });
                if let Some(prd) = partner_rd {
                    self.emit(MInst::Mov { rd: prd, rm: rr(other) });
                }
            }
            _ => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.binary_rrr(op, ty, rd, rn, rm)?;
            }
        }
        Ok(())
    }

    /// Both words of a product from one `mul`/`imul`: this multiply and one
    /// of the same two operands just before it in the block, one the low
    /// word (`imul`) and the other the high word (`umulhi`/`smulhi`), as
    /// i128 legalization leaves them. The one-operand form writes the low
    /// word to RAX and the high word to RDX, and the low word is the same
    /// signed or unsigned.
    fn mul_both_words(&mut self, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        /// Instructions before this one that are searched for its partner.
        const WINDOW: usize = 8;
        let f = self.f;
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        let (ra, rb) = (f.resolve(a), f.resolve(b));
        let low = op == BinaryOp::Imul;
        let mut found = None;
        for (at, &pi) in preceding.iter().enumerate().rev().take(WINDOW) {
            let d = f.inst(pi);
            if !d.is_pure() {
                break;
            }
            if self.c.fused[pi.index()] || self.c.hoist_to[pi.index()] != NONE {
                continue;
            }
            if let InstData::Binary { op: pop, args: [pa, pb] } = *d
                && (if low { matches!(pop, BinaryOp::Smulhi | BinaryOp::Umulhi) } else { pop == BinaryOp::Imul })
                && ((f.resolve(pa), f.resolve(pb)) == (ra, rb) || (f.resolve(pa), f.resolve(pb)) == (rb, ra))
            {
                found = Some((at, pi, pop));
                break;
            }
        }
        let Some((at, pi, pop)) = found else { return false };
        let pr = f.first_result(pi);
        if self.c.uses[pr.index()] == 0 {
            return false;
        }
        // The partner is computed here, at this multiply: nothing in between may
        // read it, fused instructions included. When this multiply is sunk into
        // a jump (`cur_pos` is the jump), the jump arguments sunk ahead of it are
        // fused and emitted before it.
        let mut read = false;
        for &mid in &preceding[at + 1..] {
            f.for_each_arg(mid, |v| read |= f.resolve(v) == pr);
        }
        if read {
            return false;
        }
        let prd = self.vreg(pr);
        self.c.fused[pi.index()] = true;
        self.consume(a);
        self.consume(b);
        let high_op = if low { pop } else { op };
        let (lo, hi) = if low { (rd, prd) } else { (prd, rd) };
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
        self.emit(MInst::Mul1 { signed: high_op == BinaryOp::Smulhi, sz: op_sz(self.ty(a)), rm });
        self.emit(MInst::Mov { rd: lo, rm: rr(RAX) });
        self.emit(MInst::Mov { rd: hi, rm: rr(RDX) });
        true
    }

    /// Combine complementary constant shifts, or the zero-count-safe
    /// variable carry from i128 legalization, into one SHLD/SHRD.
    fn double_shift(&mut self, user: Inst, rd: Reg, a: Value, b: Value) -> bool {
        let f = self.f;
        let bits = u64::from(self.ty(a).bits());
        for (word, carry) in [(a, b), (b, a)] {
            let (Some(w), Some(c)) = (self.fusable(word, user), self.fusable(carry, user)) else { continue };
            let InstData::Binary { op, args: [x, n] } = *f.inst(w) else { continue };
            let InstData::Binary { op: cross, args: [mut y, m] } = *f.inst(c) else { continue };
            if !matches!((op, cross), (BinaryOp::Ishl, BinaryOp::Ushr) | (BinaryOp::Ushr, BinaryOp::Ishl)) { continue; }
            let amt = if let (Some(k), Some(j)) = (self.iconst(n), self.iconst(m)) {
                if k % bits + j % bits != bits { continue; }
                self.consume(n);
                Some((k % bits) as u8)
            } else {
                // (x << n) | ((y >> 1) >> !n), and its right-shift mirror.
                // At n % bits == 0 the carry is zero, as required by x86.
                let Some(&InstData::Unary { op: UnaryOp::Bnot, arg, .. }) = f.value_inst_data(f.resolve(m)) else { continue };
                if f.resolve(arg) != f.resolve(n) { continue; }
                let Some(first) = self.fusable(y, c) else { continue };
                let InstData::Binary { op: first_op, args: [src, one] } = *f.inst(first) else { continue };
                if first_op != cross || self.iconst(one) != Some(1) { continue; }
                self.fuse(first);
                self.consume(one);
                y = src;
                None
            };
            self.fuse(w);
            self.fuse(c);
            self.consume(m);
            let rn = self.reg(x);
            let rm = self.reg(y);
            if amt.is_none() {
                let count = self.reg(n);
                self.emit(MInst::Mov { rd: rr(RCX), rm: count });
            }
            self.emit(MInst::DoubleShift { left: op == BinaryOp::Ishl, sz: op_sz(self.ty(a)), rd, rn, rm, amt });
            return true;
        }
        false
    }

    /// x86 and the narrow-shift expansion below only observe the low
    /// log2(width) bits. Strip single-use masks and extensions preserving them.
    fn shift_count(&mut self, mut count: Value, mut user: Inst, bits: u32) -> Value {
        let needed = u64::from(bits - 1);
        while let Some(d) = self.fusable(count, user) {
            count = match *self.f.inst(d) {
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. } => arg,
                InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
                    let (src, mask) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                    if !self.iconst(mask).is_some_and(|k| k & needed == needed) { break; }
                    self.consume(mask);
                    src
                }
                _ => break,
            };
            self.fuse(d);
            user = d;
        }
        count
    }

    /// The legalized high word is (a +/- b) +/- uext(carry), with the
    /// unsigned low-word overflow operation in the same block. Keep CF in
    /// flags from ADD/SUB to ADC/SBB. The low result may still be live.
    fn add_with_carry(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let f = self.f;
        let add = op == BinaryOp::Iadd;
        for (base, carry) in [(a, b), (b, a)] {
            if !add && carry != b { break; }
            let Some(ext) = self.fusable(carry, inst) else { continue };
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(ext) else { continue };
            let flag = f.resolve(arg);
            let ValueDef::Result(low, 1) = f.value_def(flag) else { continue };
            let InstData::Overflow { op: low_op @ (OverflowOp::Uadd | OverflowOp::Usub), args } = *f.inst(low) else { continue };
            if self.c.uses[flag.index()] != 1 || self.c.fused[low.index()] { continue; }
            let high = self.fusable(base, inst).and_then(|i| match *f.inst(i) {
                InstData::Binary { op: high_op, args } if high_op == op => Some((i, args)),
                _ => None,
            });
            // Sinking the low operation past a use of its value would break
            // SSA. Only the instructions replaced here and constants may lie
            // between it and the new carry reader.
            let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
            let previous = preceding.iter().rev().find(|&&i| {
                i != ext && high.is_none_or(|(h, _)| h != i) && !matches!(f.inst(i), InstData::Iconst { .. })
            });
            if previous != Some(&low) { continue; }

            self.fuse(ext);
            self.c.fused[low.index()] = true;
            self.c.uses[flag.index()] = 0;
            let (rn, rhs) = if let Some((i, [mut x, mut y])) = high {
                self.fuse(i);
                if add && self.imm(x).is_some() { std::mem::swap(&mut x, &mut y); }
                (self.reg(x), Some(y))
            } else {
                (self.reg(base), None)
            };
            let op = if add { AluOp::Adc } else { AluOp::Sbb };
            let high_imm = |imm| MInst::AluImm { op, sz: Sz::Q, flags: false, rd, rn, imm };
            let reader = if let Some(y) = rhs {
                if let Some(imm) = self.imm(y) {
                    self.consume(y);
                    high_imm(imm)
                } else {
                    MInst::Alu { op, sz: Sz::Q, flags: false, rd, rn, rm: self.reg(y) }
                }
            } else {
                high_imm(0)
            };
            self.emit_overflow(low, low_op, args[0], args[1]);
            self.emit(reader);
            return true;
        }
        false
    }

    /// `rd = rn op k` for a shift/rotate by the constant `k < bits`.
    fn shift_imm(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, k: u8) {
        let bits = ty.bits();
        let sz = op_sz(ty);
        if k == 0 {
            self.emit(MInst::Mov { rd, rm: rn });
            return;
        }
        match op {
            BinaryOp::Ishl => self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: k }),
            BinaryOp::Ushr | BinaryOp::Sshr => {
                let signed = op == BinaryOp::Sshr;
                let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                if bits < 32 {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: k });
                } else {
                    self.emit(MInst::ShiftImm { op: sop, sz, rd, rn, amt: k });
                }
            }
            _ => {
                let sop = if op == BinaryOp::Rotl { ShOp::Rol } else { ShOp::Ror };
                self.emit(MInst::ShiftImm { op: sop, sz: nat_sz(ty), rd, rn, amt: k });
            }
        }
    }

    /// `rd = rn op rm` on registers holding values of type `ty` (upper bits
    /// undefined).
    pub(super) fn binary_rrr(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = op_sz(ty);
        let nsz = nat_sz(ty);
        // Operands extended to 32 bits when narrower.
        let ext = |me: &mut Self, r: Reg, signed: bool| {
            if bits >= 32 {
                r
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed, from: nsz, to: Sz::L, rd: t, rn: r });
                t
            }
        };
        match op {
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return Err(CodegenError::Invalid(format!("{op:?} is a vector-only operation (AArch64 NEON)")));
            }
            BinaryOp::Iadd => self.emit(MInst::Alu { op: AluOp::Add, sz, flags: false, rd, rn, rm }),
            BinaryOp::Isub => self.emit(MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm }),
            BinaryOp::Imul => self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm }),
            BinaryOp::Band => self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bor => self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bxor => self.emit(MInst::Alu { op: AluOp::Xor, sz, flags: false, rd, rn, rm }),
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                if bits >= 32 {
                    self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                    self.emit(MInst::Mul1 { signed, sz, rm });
                    self.emit(MInst::Mov { rd, rm: rr(RDX) });
                } else {
                    let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                    let t = self.new_int();
                    self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: t, rn: x, rm: y });
                    let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: bits as u8 });
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                self.emit(MInst::Mov { rd: rr(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let res = if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) { RAX } else { RDX };
                self.emit(MInst::Mov { rd, rm: rr(res) });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
                let (sop, signed) = match op {
                    BinaryOp::Ishl => (ShOp::Shl, false),
                    BinaryOp::Ushr => (ShOp::Shr, false),
                    BinaryOp::Sshr => (ShOp::Sar, true),
                    BinaryOp::Rotl => (ShOp::Rol, false),
                    _ => (ShOp::Ror, false),
                };
                // The hardware masks the count to 5 (6) bits: enough for
                // 32/64-bit shifts and for rotates of any width.
                let cnt = if bits < 32 && !rot {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: rm, imm: bits as i32 - 1 });
                    t
                } else {
                    rm
                };
                let x = if matches!(op, BinaryOp::Ushr | BinaryOp::Sshr) { ext(self, rn, signed) } else { rn };
                self.emit(MInst::Mov { rd: rr(RCX), rm: cnt });
                self.emit(MInst::Shift { op: sop, sz: if rot { nsz } else { sz }, rd, rn: x });
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match op {
                    BinaryOp::Smin => Cc::L,
                    BinaryOp::Smax => Cc::G,
                    BinaryOp::Umin => Cc::B,
                    _ => Cc::A,
                };
                self.emit(MInst::Cmp { sz: nsz, rn, rm });
                self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul) && self.decls.commute_float_nans;
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    let o = match op {
                        BinaryOp::Fadd => sse::ADDSS,
                        BinaryOp::Fsub => sse::SUBSS,
                        BinaryOp::Fmul => sse::MULSS,
                        _ => sse::DIVSS,
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    let s = ty == Type::F32;
                    let o = match op {
                        BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                        BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                        BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                        _ => if s { sse::DIVSS } else { sse::DIVSD },
                    };
                    self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
                }
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                if ty == Type::F16 {
                    let a = self.promote_f16(rn);
                    let b = self.promote_f16(rm);
                    let t = self.new_float();
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, sz: FSz::S, rd: t, rn: a, rm: b });
                    self.emit(MInst::F16Cvt { kind: F16CvtKind::SToH, rd, rn: t });
                } else {
                    self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, sz: fsz(ty), rd, rn, rm });
                }
            }
            BinaryOp::Fcopysign => self.emit(MInst::FCopysign { sz: fsz(ty), rd, rn, rm }),
        }
        Ok(())
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow. The flags are valid right
    /// after the returned instruction sequence.
    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cc {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.ty(a);
        let bits = ty.bits();
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.vreg(val) } else { self.new_int() };
        match op {
            OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub => {
                // Native-width add/sub: the flags are exact for every width.
                let sz = nat_sz(ty);
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let aop = if add { AluOp::Add } else { AluOp::Sub };
                let (mut a, mut b) = (a, b);
                if add && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                let rn = self.reg(a);
                if let Some(imm) = self.imm(b) {
                    self.consume(b);
                    self.emit(MInst::AluImm { op: aop, sz, flags: true, rd: vd, rn, imm });
                } else {
                    let rm = self.reg(b);
                    self.emit(MInst::Alu { op: aop, sz, flags: true, rd: vd, rn, rm });
                }
                match op {
                    OverflowOp::Uadd | OverflowOp::Usub => Cc::B,
                    _ => Cc::O,
                }
            }
            OverflowOp::Smul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: op_sz(ty), flags: true, rd: vd, rn, rm });
                Cc::O
            }
            OverflowOp::Umul if bits >= 32 => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                self.emit(MInst::Mov { rd: rr(RAX), rm: rn });
                self.emit(MInst::Mul1 { signed: false, sz: op_sz(ty), rm });
                self.emit(MInst::Mov { rd: vd, rm: rr(RAX) });
                Cc::O
            }
            _ => {
                // 8/16-bit multiply: exact in 32 bits.
                let signed = op == OverflowOp::Smul;
                let rn = self.ext32(a, signed);
                let rm = self.ext32(b, signed);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: vd, rn, rm });
                if signed {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: true, from: nat_sz(ty), to: Sz::L, rd: t, rn: vd });
                    self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: vd });
                } else {
                    self.emit(MInst::TestImm { sz: Sz::L, rn: vd, imm: !(ty.mask() as u32) as i32 });
                }
                Cc::Ne
            }
        }
    }

    // ------------------------------------------------------------ select

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.ty(a);
        if ty.is_vector() {
            return unsupported(format!("select on {ty}"));
        }
        let rd = self.vreg(f.first_result(inst));
        if f.resolve(a) == f.resolve(b) {
            self.consume(cond);
            self.consume(b);
            let rn = self.reg(a);
            self.emit(copy_inst(ty, rd, rn));
            return Ok(());
        }
        if ty.is_float() {
            let rn = self.reg(a);
            let rm = self.reg(b);
            let cc = self.lower_cond(cond, inst);
            self.emit(MInst::FCmov { cc, rd, rn, rm });
            return Ok(());
        }
        match (self.iconst(a), self.iconst(b)) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                let one_first = self.iconst(a) == Some(1);
                self.consume(a);
                self.consume(b);
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Setcc { cc: if one_first { cc } else { cc.invert() }, rd });
            }
            _ => {
                let rn = self.reg(a);
                let rm = self.reg(b);
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::Cmov { sz: op_sz(ty), cc, rd, rn, rm });
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- calls

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((spec, imm)) = crate::lookup_x86_intrinsic(&self.decls.func(id).name)
            && self.lower_x86_intrinsic(inst, sig, spec, imm, args)?
        {
            return Ok(());
        }
        // A variadic call may omit parameters its signature lists after
        // `...` (the verifier only requires the fixed ones). Classify the
        // parameters the flattened arguments cover, and the leftover
        // arguments as anonymous ones of the types the call passes.
        let Some((nparams, nflat)) = crate::abi::covered_params(sig, args.len()) else {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        };
        let extra: SmallVec<[Type; 4]> = args[nflat..].iter().map(|&a| self.ty(a)).collect();
        let abi = crate::abi::classify_prefix(sig, nparams, &extra, self.c.win64)?;
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        let tail = self.c.tail_call == Some(inst);
        self.c.has_calls |= !tail;
        if !tail {
            self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
            self.c.outgoing_align = self.c.outgoing_align.max(abi.stack_align);
        }
        // Expand pair locations: (location, value, param index).
        let mut locs: SmallVec<[(ArgLoc, Value, usize); 12]> = SmallVec::new();
        let mut ai = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            match loc {
                ArgLoc::RegPair(a, b) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Reg(b), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::RegStack(a, off) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Stack(off), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::StackPair(off) => {
                    locs.push((ArgLoc::Stack(off), args[ai], k));
                    locs.push((ArgLoc::Stack(off + 8), args[ai + 1], k));
                    ai += 2;
                }
                l => {
                    locs.push((l, args[ai], k));
                    ai += 1;
                }
            }
        }
        if ai != args.len() {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        }
        let arg_reg = |me: &mut Self, a: Value, k: usize| {
            let ty = me.ty(a);
            let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
            if win64 && ty == Type::V128 {
                let slot = me.scratch_slot(16, 16);
                let mem = AMode::Slot { slot, off: 0 };
                let value = me.reg(a);
                me.emit(MInst::Store { op: store_op(ty), rs: value, mem });
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem });
                return ptr;
            }
            if win64 && ty == Type::V256 {
                // Win64 frames keep 16-byte stack alignment; allocate 48 bytes
                // and round `(slot + 16) & -32` for a 32-byte-aligned by-ref
                // temporary without realigning the frame.
                let slot = me.scratch_slot(48, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 16 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -32 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V256, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if win64 && ty == Type::V512 {
                // The same for a 64-byte-aligned temporary: 112 bytes on
                // 16-byte alignment always hold one, at `(slot + 48) & -64`.
                let slot = me.scratch_slot(112, 16);
                let base = me.new_int();
                me.emit(MInst::StackAddr { rd: base, slot, off: 48 });
                let ptr = me.new_int();
                me.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: ptr, rn: base, imm: -64 });
                let value = me.reg(a);
                me.emit(MInst::Store { op: StoreOp::V512, rs: value, mem: AMode::Base { base: ptr, disp: 0 } });
                return ptr;
            }
            if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None { me.ext32(a, ext == ArgExt::Sext) } else { me.reg(a) }
        };
        // Stack arguments (8-byte slots; integers are stored whole).
        for &(loc, a, k) in &locs {
            if let ArgLoc::StackValue { off, size } = loc {
                let dst = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::OutArg { off: off as i32 } });
                let src = self.reg(a);
                if size <= 64 {
                    self.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = self.load_const(Sz::Q, u64::from(size));
                    self.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
            } else if let ArgLoc::Stack(off) = loc {
                let ty = self.ty(a);
                let mem = AMode::OutArg { off: off as i32 };
                let ext = if k < nparams { sig.params[k].ext } else { ArgExt::None };
                if ty.is_int()
                    && let Some(c) = self.iconst(a)
                    && (ty.bits() >= 32 || ext != ArgExt::Sext)
                    && c as i64 == c as i64 as i32 as i64
                {
                    self.consume(a);
                    self.emit(MInst::StoreImm { sz: Sz::Q, imm: c as i32, mem });
                    continue;
                }
                let rs = arg_reg(self, a, k);
                let op = if ty.is_int() || (win64 && ty.is_vector()) { StoreOp::Q64 } else { store_op(ty) };
                self.emit(MInst::Store { op, rs, mem });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.ty(a);
            let r = arg_reg(self, a, k);
            if win64 && sig.variadic_from.is_some() && ty.is_float() {
                let bits = self.new_int();
                self.emit(MInst::XmmToGpr { sz: Sz::from_bits(ty.bits()), rd: bits, rn: r });
                let gp = crate::abi::WIN_ARGS[hw(p) as usize];
                moves.push((rr(gp), bits, Type::I64));
                uses.insert(gp);
            }
            let carrier = if win64 && ty.is_vector() { Type::PTR } else { ty };
            moves.push((Reg::preg(p), r, carrier));
            uses.insert(p);
        }
        // A tail call to what a load just read jumps through memory.
        let callee_mem = match target {
            Err(v) if tail => self.loaded_target(v, inst),
            _ => None,
        };
        let callee = match target {
            Err(v) if callee_mem.is_none() => Some(self.reg(v)),
            _ => None,
        };
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let rets = self.ret_regs(&abi)?;
        for &p in &rets {
            defs.insert(p);
        }
        let keeps_ymm =
            !win64 && locs.iter().any(|&(loc, a, _)| matches!(loc, ArgLoc::Reg(_)) && matches!(self.ty(a), Type::V256 | Type::V512));
        if sig.returns.iter().any(|r| r.ty == Type::V256) {
            self.c.has_v256_call_ret = true;
        }
        if sig.returns.iter().any(|r| r.ty == Type::V512) {
            self.c.has_v512_call_ret = true;
        }
        if tail {
            let info = self.add_info(CallInfo { uses, keeps_ymm, ..Default::default() });
            match (target, callee, callee_mem) {
                (Ok(t), ..) => self.emit(MInst::TailCall { target: t, info }),
                (Err(_), _, Some(mem)) => self.emit(MInst::TailCallIndMem { mem, info }),
                (Err(_), Some(rn), None) => self.emit(MInst::TailCallInd { rn, info }),
                _ => unreachable!(),
            }
            return Ok(());
        }
        let vararg_xmm = sig.variadic_from.filter(|_| !win64).map(|_| abi.num_xmm);
        let nounwind = matches!(target, Ok(RelocTarget::Func(id)) if self.decls.func(id).nounwind);
        // On ELF/Mach-O, an unwinding `invoke` passes through the SysV unwinder
        // (libgcc / libunwind), which clobbers SysV-volatile registers (`rsi`,
        // `rdi`, `xmm6..15`) even when the invoked callee itself uses Win64.
        let unwinder_is_sysv = !self.c.win64 && self.c.invoke_call == Some(inst);
        let info = self.add_info(CallInfo {
            uses,
            defs,
            clobbers: call_clobbers(win64 && !unwinder_is_sysv),
            vararg_xmm,
            nounwind,
            keeps_ymm,
        });
        match (target, callee) {
            (Ok(RelocTarget::Func(id)), _) if self.decls.func(id).name.starts_with(crate::X86_INTRINSIC_PREFIX) => {
                let kind = match crate::lookup_x86_intrinsic(&self.decls.func(id).name) {
                    Some((spec, _)) if spec.kind == crate::X86IntrinsicKind::RawCall => match spec.name {
                        "cpuid" => 0,
                        "xgetbv" => 1,
                        _ => return unsupported("x86 instruction intrinsic"),
                    },
                    _ => return unsupported("x86 instruction intrinsic"),
                };
                self.emit(MInst::RawCall { kind, win64_args: win64, info });
            }
            (Ok(t), _) => self.emit(MInst::Call { target: t, info }),
            (Err(_), Some(rn)) => self.emit(MInst::CallInd { rn, info }),
            _ => unreachable!(),
        }
        if self.c.invoke_call == Some(inst) {
            // The results are picked up on the normal edge.
            self.c.invoke_call = None;
        } else {
            self.emit_call_results(inst, &rets);
        }
        Ok(())
    }

    /// Lowers an inline `__forge_x86_*` pseudo-op resolved via [`crate::X86_INTRINSICS`].
    /// Returns `Ok(false)` when the op must continue through the ABI call path
    /// (e.g. `RawCall` ops like `cpuid`/`xgetbv`).
    fn lower_x86_intrinsic(
        &mut self,
        inst: Inst,
        sig: &Signature,
        spec: &crate::X86IntrinsicSpec,
        imm: Option<u8>,
        args: &[Value],
    ) -> R<bool> {
        use crate::X86IntrinsicKind as K;
        match spec.kind {
            K::RawCall => return Ok(false),
            K::Avx2Binary256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit binary intrinsic signature");
                }
                let (op, swap) = match spec.name {
                    "vpaddsb_256" => (sse::PADDSB, false),
                    "vpaddsw_256" => (sse::PADDSW, false),
                    "vpaddusb_256" => (sse::PADDUSB, false),
                    "vpaddusw_256" => (sse::PADDUSW, false),
                    "vpsubsb_256" => (sse::PSUBSB, false),
                    "vpsubsw_256" => (sse::PSUBSW, false),
                    "vpsubusb_256" => (sse::PSUBUSB, false),
                    "vpsubusw_256" => (sse::PSUBUSW, false),
                    "vpavgb_256" => (sse::PAVGB, false),
                    "vpavgw_256" => (sse::PAVGW, false),
                    "vpsignb_256" => (sse::PSIGNB, false),
                    "vpsignw_256" => (sse::PSIGNW, false),
                    "vpsignd_256" => (sse::PSIGND, false),
                    "vpmulhw_256" => (sse::PMULHW, false),
                    "vpmulhuw_256" => (sse::PMULHUW, false),
                    "vpmulhrsw_256" => (sse::PMULHRSW, false),
                    "vpmuludq_256" => (sse::PMULUDQ, false),
                    "vpmuldq_256" => (sse::PMULDQ, false),
                    "vpmaddwd_256" => (sse::PMADDWD, false),
                    "vpmaddubsw_256" => (sse::PMADDUBSW, false),
                    "vpsadbw_256" => (sse::PSADBW, false),
                    "vphaddw_256" => (sse::PHADDW, false),
                    "vphaddd_256" => (sse::PHADDD, false),
                    "vphaddsw_256" => (sse::PHADDSW, false),
                    "vphsubw_256" => (sse::PHSUBW, false),
                    "vphsubd_256" => (sse::PHSUBD, false),
                    "vphsubsw_256" => (sse::PHSUBSW, false),
                    "vpsllvd_256" => (sse::VPSLLVD, false),
                    "vpsllvq_256" => (sse::VPSLLVQ, false),
                    "vpsrlvd_256" => (sse::VPSRLVD, false),
                    "vpsrlvq_256" => (sse::VPSRLVQ, false),
                    "vpsravd_256" => (sse::VPSRAVD, false),
                    "vpshufb_256" => (sse::PSHUFB, false),
                    "vpacksswb_256" => (sse::PACKSSWB, false),
                    "vpackssdw_256" => (sse::PACKSSDW, false),
                    "vpackuswb_256" => (sse::PACKUSWB, false),
                    "vpackusdw_256" => (sse::PACKUSDW, false),
                    "vpunpcklbw_256" => (sse::PUNPCKLBW, false),
                    "vpunpcklwd_256" => (sse::PUNPCKLWD, false),
                    "vpunpckldq_256" => (sse::PUNPCKLDQ, false),
                    "vpunpcklqdq_256" => (sse::PUNPCKLQDQ, false),
                    "vpunpckhbw_256" => (sse::PUNPCKHBW, false),
                    "vpunpckhwd_256" => (sse::PUNPCKHWD, false),
                    "vpunpckhdq_256" => (sse::PUNPCKHDQ, false),
                    "vpunpckhqdq_256" => (sse::PUNPCKHQDQ, false),
                    // Hardware `vpermd ymm1, ymm2(idx), ymm3(src)` takes indices in VEX.vvvv;
                    // the pseudo-op matches LLVM's `(src, idx)` parameter order.
                    "vpermd_256" => (sse::VPERMD, true),
                    _ => return unsupported(format!("AVX2 256-bit binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let a = self.reg(args[0]);
                let b = self.reg(args[1]);
                let (rn, rm) = if swap { (b, a) } else { (a, b) };
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::Avx2BinaryImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit binary immediate intrinsic signature");
                }
                let imm = imm.unwrap();
                let op = match spec.name {
                    "vpalignr_256" => sse::PALIGNR,
                    "vpblendw_256" => sse::PBLENDW,
                    "vpblendd_256" => sse::VPBLENDD,
                    "vperm2i128_256" => sse::VPERM2I128,
                    "vmpsadbw_256" => sse::MPSADBW,
                    _ => return unsupported(format!("AVX2 256-bit binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                // A dword blend with zero keeps the dwords of the other input
                // under a mask: `vpand`, which has an `EVEX` form (so may take
                // `ymm16..ymm31`; `vpblendd` has none), and no register holds
                // the zero.
                let zero = |v: Value| self.zero_vector(v) == Some(Type::V256);
                let with_zero = match (op == sse::VPBLENDD, zero(args[0]), zero(args[1])) {
                    (true, true, _) => Some((args[0], args[1], true)),
                    (true, false, true) => Some((args[1], args[0], false)),
                    _ => None,
                };
                if let Some((z, x, zero_first)) = with_zero {
                    self.consume(z);
                    let rn = self.reg(x);
                    let idx = self.const256_idx(blend_zero_mask(imm, zero_first));
                    self.emit(MInst::VexAluPool256 { op: sse::PAND, rd, rn, idx });
                    return Ok(true);
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
            }
            K::Vpclmulqdq256 => {
                // `VEX.256.66.0F3A.WIG 44 /r ib` is its own CPUID bit: AVX2
                // does not provide it, and it does not need AVX2.
                if !self.c.vpclmulqdq {
                    return unsupported(format!(
                        "VPCLMULQDQ intrinsic `{}` requires the `vpclmulqdq` target feature",
                        spec.name
                    ));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("VPCLMULQDQ 256-bit intrinsic signature");
                }
                // Bits 0 and 4 select the qword of each operand in every
                // 128-bit lane; the processor ignores the others.
                let imm = imm.unwrap() & 0x11;
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd, rn, rm, imm });
            }
            K::Avx2ShiftCount256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::V256
                    || sig.params[1].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit shift-count intrinsic signature");
                }
                let op = match spec.name {
                    "vpsllw_256" => sse::PSLLW,
                    "vpslld_256" => sse::PSLLD,
                    "vpsllq_256" => sse::PSLLQ,
                    "vpsrlw_256" => sse::PSRLW,
                    "vpsrld_256" => sse::PSRLD,
                    "vpsrlq_256" => sse::PSRLQ,
                    "vpsraw_256" => sse::PSRAW,
                    "vpsrad_256" => sse::PSRAD,
                    _ => return unsupported(format!("AVX2 256-bit shift-count intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::Avx2ShiftImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit shift-imm intrinsic signature");
                }
                let amt = imm.unwrap();
                let ext = match spec.name {
                    "vpslldq_256" => 7,
                    "vpsrldq_256" => 3,
                    _ => return unsupported(format!("AVX2 256-bit shift-imm intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext, rd, rn, amt });
            }
            K::Avx2Unary256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit unary intrinsic signature");
                }
                let op = match spec.name {
                    "vpabsb_256" => sse::PABSB,
                    "vpabsw_256" => sse::PABSW,
                    "vpabsd_256" => sse::PABSD,
                    _ => return unsupported(format!("AVX2 256-bit unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::Avx2UnaryImm256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 256-bit unary immediate intrinsic signature");
                }
                let imm = imm.unwrap();
                let op = match spec.name {
                    "vpshufd_256" => sse::PSHUFD,
                    "vpshufhw_256" => sse::PSHUFHW,
                    "vpshuflw_256" => sse::PSHUFLW,
                    "vpermq_256" => sse::VPERMQ,
                    _ => return unsupported(format!("AVX2 256-bit unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUnImm256 { op, rd, rn, imm });
            }
            K::Avx2Widen128To256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 128-to-256 widen intrinsic signature");
                }
                let op = match spec.name {
                    "vpbroadcastb_256" => sse::VPBROADCASTB,
                    "vpbroadcastw_256" => sse::VPBROADCASTW,
                    "vpbroadcastd_256" => sse::VPBROADCASTD,
                    "vpbroadcastq_256" => sse::VPBROADCASTQ,
                    "vpmovsxbw_256" => sse::PMOVSXBW,
                    "vpmovsxbd_256" => sse::PMOVSXBD,
                    "vpmovsxbq_256" => sse::PMOVSXBQ,
                    "vpmovsxwd_256" => sse::PMOVSXWD,
                    "vpmovsxwq_256" => sse::PMOVSXWQ,
                    "vpmovsxdq_256" => sse::PMOVSXDQ,
                    "vpmovzxbw_256" => sse::PMOVZXBW,
                    "vpmovzxbd_256" => sse::PMOVZXBD,
                    "vpmovzxbq_256" => sse::PMOVZXBQ,
                    "vpmovzxwd_256" => sse::PMOVZXWD,
                    "vpmovzxwq_256" => sse::PMOVZXWQ,
                    "vpmovzxdq_256" => sse::PMOVZXDQ,
                    _ => return unsupported(format!("AVX2 128-to-256 widen intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::Avx2Insert128 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::V256
                    || sig.params[1].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 vinserti128 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op: sse::VINSERTI128, rd, rn, rm, imm: imm.unwrap() & 1 });
            }
            K::Avx2Blendv256 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX2 vpblendvb intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mask = self.reg(args[2]);
                self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn, rm, mask });
            }
            K::AvxPtest256 => {
                if !self.c.avx {
                    return unsupported(format!("AVX intrinsic `{}` requires the `avx` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX vptest intrinsic signature");
                }
                let cc = match spec.name {
                    "vptestz_256" => Cc::E,
                    "vptestc_256" => Cc::B,
                    "vptestnzc_256" => Cc::A,
                    _ => return unsupported(format!("AVX vptest intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexPtest256 { cc, rd, rn, rm });
            }
            K::Avx2Binary128 => {
                if !self.c.avx2 {
                    return unsupported(format!("AVX2 intrinsic `{}` requires the `avx2` target feature", spec.name));
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX2 128-bit binary intrinsic signature");
                }
                let op = match spec.name {
                    "vpsllvd_128" => sse::VPSLLVD,
                    "vpsllvq_128" => sse::VPSLLVQ,
                    "vpsrlvd_128" => sse::VPSRLVD,
                    "vpsrlvq_128" => sse::VPSRLVQ,
                    "vpsravd_128" => sse::VPSRAVD,
                    _ => return unsupported(format!("AVX2 128-bit binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::Prefetch => {
                if args.len() != 4
                    || sig.params.iter().map(|p| p.ty).collect::<Vec<_>>() != [Type::PTR, Type::I32, Type::I32, Type::I32]
                    || !sig.returns.is_empty()
                {
                    return unsupported("prefetch intrinsic signature");
                }
                // Hint expressions are normally constant after optimization.
                // At O0 an unresolved hint may conservatively use T0: prefetch
                // locality, read/write intent, and cache type are advisory.
                let locality = self.iconst(args[2]).filter(|&k| k < 4).unwrap_or(3) as usize;
                let instruction_cache = self.iconst(args[3]) == Some(0);
                for &hint in &args[1..] {
                    self.consume(hint);
                }
                if instruction_cache {
                    self.consume(args[0]);
                } else {
                    let base = self.reg(args[0]);
                    self.emit(MInst::Prefetch { hint: [0, 3, 2, 1][locality], mem: AMode::Base { base, disp: 0 } });
                }
            }
            K::SseBinaryImm => {
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE binary immediate intrinsic signature");
                }
                let raw_imm = imm.unwrap();
                let (op, imm) = match spec.name {
                    "pclmulqdq" => (sse::PCLMULQDQ, raw_imm & 0x11),
                    "sha1rnds4" => (sse::SHA1RNDS4, raw_imm),
                    "roundss" => (sse::ROUNDSS, raw_imm),
                    "roundsd" => (sse::ROUNDSD, raw_imm),
                    "insertps" => (sse::INSERTPS, raw_imm),
                    "dpps" => (sse::DPPS, raw_imm),
                    "dppd" => (sse::DPPD, raw_imm),
                    "mpsadbw" => (sse::MPSADBW, raw_imm),
                    "cmpps" => (sse::CMPPS, raw_imm),
                    "cmpss" => (sse::CMPSS, raw_imm),
                    "cmppd" => (sse::CMPPD, raw_imm),
                    "cmpsd" => (sse::CMPSD, raw_imm),
                    _ => return unsupported(format!("SSE binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
            }
            K::SseEstimate => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE estimate intrinsic signature");
                }
                let (op, scalar) = match spec.name {
                    "rcpps" => (sse::RCPPS, false),
                    "rcpss" => (sse::RCPSS, true),
                    "rsqrtps" => (sse::RSQRTPS, false),
                    "rsqrtss" => (sse::RSQRTSS, true),
                    _ => return unsupported(format!("SSE estimate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                if scalar {
                    // RCPSS/RSQRTSS leave the destination's upper lanes alone;
                    // LLVM requires the source's upper lanes in the result.
                    self.emit(MInst::VAlu { op, comm: false, rd, rn, rm: rn });
                } else {
                    self.emit(MInst::VUn { op, rd, rn });
                }
            }
            K::SseConvert => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE conversion intrinsic signature");
                }
                let op = match spec.name {
                    "cvtps2dq" => sse::CVTPS2DQ,
                    "cvttps2dq" => sse::CVTTPS2DQ,
                    "cvtpd2dq" => sse::CVTPD2DQ,
                    "cvttpd2dq" => sse::CVTTPD2DQ,
                    _ => return unsupported(format!("SSE conversion intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                // Native conversion honors MXCSR and returns integer-indefinite
                // on invalid inputs. The double forms also clear the upper lanes.
                self.emit(MInst::VUn { op, rd, rn });
            }
            K::SseScalarCvtToSi => {
                let (truncate, isz, fsz) = match spec.name {
                    "cvtss2si" => (false, Sz::L, FSz::S),
                    "cvttss2si" => (true, Sz::L, FSz::S),
                    "cvtss2si64" => (false, Sz::Q, FSz::S),
                    "cvttss2si64" => (true, Sz::Q, FSz::S),
                    "cvtsd2si" => (false, Sz::L, FSz::D),
                    "cvttsd2si" => (true, Sz::L, FSz::D),
                    "cvtsd2si64" => (false, Sz::Q, FSz::D),
                    "cvttsd2si64" => (true, Sz::Q, FSz::D),
                    _ => return unsupported(format!("SSE scalar conversion intrinsic {}", spec.name)),
                };
                let ret_ty = if isz == Sz::Q { Type::I64 } else { Type::I32 };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ret_ty
                {
                    return unsupported("SSE scalar float-to-int intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::CvtFToSi { truncate, isz, fsz, rd, rn });
            }
            K::SseBinary => {
                if args.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.params.len() != 2
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE binary intrinsic signature");
                }
                let op = match spec.name {
                    "pmulhw" => sse::PMULHW,
                    "pmulhuw" => sse::PMULHUW,
                    "pmaddubsw" => sse::PMADDUBSW,
                    "psignb" => sse::PSIGNB,
                    "psignw" => sse::PSIGNW,
                    "psignd" => sse::PSIGND,
                    "pmulhrsw" => sse::PMULHRSW,
                    "packusdw" => sse::PACKUSDW,
                    "pshufb" => sse::PSHUFB,
                    "minps" => sse::MINPS,
                    "maxps" => sse::MAXPS,
                    "minss" => sse::MINSS,
                    "maxss" => sse::MAXSS,
                    "minpd" => sse::MINPD,
                    "maxpd" => sse::MAXPD,
                    "minsd" => sse::MINSD,
                    "maxsd" => sse::MAXSD,
                    "psllw" => sse::PSLLW,
                    "pslld" => sse::PSLLD,
                    "psllq" => sse::PSLLQ,
                    "psrlw" => sse::PSRLW,
                    "psrld" => sse::PSRLD,
                    "psrlq" => sse::PSRLQ,
                    "psraw" => sse::PSRAW,
                    "psrad" => sse::PSRAD,
                    "aesenc" => sse::AESENC,
                    "aesenclast" => sse::AESENCLAST,
                    "aesdec" => sse::AESDEC,
                    "aesdeclast" => sse::AESDECLAST,
                    "sha1nexte" => sse::SHA1NEXTE,
                    "sha1msg1" => sse::SHA1MSG1,
                    "sha1msg2" => sse::SHA1MSG2,
                    "sha256msg1" => sse::SHA256MSG1,
                    "sha256msg2" => sse::SHA256MSG2,
                    _ => return unsupported(format!("SSE binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                // Operand order matters for shifts, NaNs and signed zero. Scalar forms
                // also retain the upper lanes of the first operand.
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::SseUnary => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE unary intrinsic signature");
                }
                let op = match spec.name {
                    "aesimc" => sse::AESIMC,
                    "phminposuw" => sse::PHMINPOSUW,
                    _ => return unsupported(format!("SSE unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUn { op, rd, rn });
            }
            K::SseUnaryImm => {
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SSE unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "aeskeygenassist" => sse::AESKEYGENASSIST,
                    "roundps" => sse::ROUNDPS,
                    "roundpd" => sse::ROUNDPD,
                    _ => return unsupported(format!("SSE unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUnImm { op, rd, rn, imm: imm.unwrap() });
            }
            K::Sha256Rnds2 => {
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("SHA256RNDS2 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let rk = self.reg(args[2]);
                self.emit(MInst::VMov { rd: rr(xmm(0)), rn: rk });
                self.emit(MInst::Sha256Rnds2 { rd, rn, rm });
            }
            K::Bmi => {
                let (op, sz, ty) = match spec.name {
                    "bextr_32" => (BmiOp::Bextr, Sz::L, Type::I32),
                    "bextr_64" => (BmiOp::Bextr, Sz::Q, Type::I64),
                    "bzhi_32" => (BmiOp::Bzhi, Sz::L, Type::I32),
                    "bzhi_64" => (BmiOp::Bzhi, Sz::Q, Type::I64),
                    "pdep_32" => (BmiOp::Pdep, Sz::L, Type::I32),
                    "pdep_64" => (BmiOp::Pdep, Sz::Q, Type::I64),
                    "pext_32" => (BmiOp::Pext, Sz::L, Type::I32),
                    "pext_64" => (BmiOp::Pext, Sz::Q, Type::I64),
                    _ => return unsupported(format!("BMI1/BMI2 intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != ty
                    || sig.params[1].ty != ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("BMI1/BMI2 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::Bmi { op, sz, rd, rn, rm });
            }
            K::Crc32 => {
                let (sz, acc_ty, src_ty) = match spec.name {
                    "crc32_8" => (Sz::B, Type::I32, Type::I8),
                    "crc32_16" => (Sz::W, Type::I32, Type::I16),
                    "crc32_32" => (Sz::L, Type::I32, Type::I32),
                    "crc32_64" => (Sz::Q, Type::I64, Type::I64),
                    _ => return unsupported(format!("SSE4.2 CRC32 intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != acc_ty
                    || sig.params[1].ty != src_ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != acc_ty
                {
                    return unsupported("SSE4.2 CRC32 intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::Crc32 { sz, rd, rn, rm });
            }
            K::Fma => {
                if !self.c.fma {
                    return unsupported("FMA3 instructions require the `fma` target feature on x86-64");
                }
                let (mut op, kind, ty) = match spec.name {
                    "vfmadd_ss" => (FmaOp::Fmadd, FmaKind::Ss, Type::F32),
                    "vfmadd_sd" => (FmaOp::Fmadd, FmaKind::Sd, Type::F64),
                    "vfmsub_ss" => (FmaOp::Fmsub, FmaKind::Ss, Type::F32),
                    "vfmsub_sd" => (FmaOp::Fmsub, FmaKind::Sd, Type::F64),
                    "vfnmadd_ss" => (FmaOp::Fnmadd, FmaKind::Ss, Type::F32),
                    "vfnmadd_sd" => (FmaOp::Fnmadd, FmaKind::Sd, Type::F64),
                    "vfnmsub_ss" => (FmaOp::Fnmsub, FmaKind::Ss, Type::F32),
                    "vfnmsub_sd" => (FmaOp::Fnmsub, FmaKind::Sd, Type::F64),
                    "vfmadd_ps_128" => (FmaOp::Fmadd, FmaKind::Ps128, Type::V128),
                    "vfmadd_pd_128" => (FmaOp::Fmadd, FmaKind::Pd128, Type::V128),
                    "vfmsub_ps_128" => (FmaOp::Fmsub, FmaKind::Ps128, Type::V128),
                    "vfmsub_pd_128" => (FmaOp::Fmsub, FmaKind::Pd128, Type::V128),
                    "vfnmadd_ps_128" => (FmaOp::Fnmadd, FmaKind::Ps128, Type::V128),
                    "vfnmadd_pd_128" => (FmaOp::Fnmadd, FmaKind::Pd128, Type::V128),
                    "vfnmsub_ps_128" => (FmaOp::Fnmsub, FmaKind::Ps128, Type::V128),
                    "vfnmsub_pd_128" => (FmaOp::Fnmsub, FmaKind::Pd128, Type::V128),
                    "vfmaddsub_ps_128" => (FmaOp::Fmaddsub, FmaKind::Ps128, Type::V128),
                    "vfmaddsub_pd_128" => (FmaOp::Fmaddsub, FmaKind::Pd128, Type::V128),
                    "vfmsubadd_ps_128" => (FmaOp::Fmsubadd, FmaKind::Ps128, Type::V128),
                    "vfmsubadd_pd_128" => (FmaOp::Fmsubadd, FmaKind::Pd128, Type::V128),
                    "vfmadd_ps_256" => (FmaOp::Fmadd, FmaKind::Ps256, Type::V256),
                    "vfmadd_pd_256" => (FmaOp::Fmadd, FmaKind::Pd256, Type::V256),
                    "vfmsub_ps_256" => (FmaOp::Fmsub, FmaKind::Ps256, Type::V256),
                    "vfmsub_pd_256" => (FmaOp::Fmsub, FmaKind::Pd256, Type::V256),
                    "vfnmadd_ps_256" => (FmaOp::Fnmadd, FmaKind::Ps256, Type::V256),
                    "vfnmadd_pd_256" => (FmaOp::Fnmadd, FmaKind::Pd256, Type::V256),
                    "vfnmsub_ps_256" => (FmaOp::Fnmsub, FmaKind::Ps256, Type::V256),
                    "vfnmsub_pd_256" => (FmaOp::Fnmsub, FmaKind::Pd256, Type::V256),
                    "vfmaddsub_ps_256" => (FmaOp::Fmaddsub, FmaKind::Ps256, Type::V256),
                    "vfmaddsub_pd_256" => (FmaOp::Fmaddsub, FmaKind::Pd256, Type::V256),
                    "vfmsubadd_ps_256" => (FmaOp::Fmsubadd, FmaKind::Ps256, Type::V256),
                    "vfmsubadd_pd_256" => (FmaOp::Fmsubadd, FmaKind::Pd256, Type::V256),
                    _ => return unsupported(format!("FMA3 intrinsic {}", spec.name)),
                };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("FMA3 intrinsic signature");
                }
                let (mut a, mut b, mut c) = (args[0], args[1], args[2]);
                // Fuse single-use `fneg` on inputs of `vfmadd_*` into `vfmsub`/`vfnmadd`/`vfnmsub`.
                if op == FmaOp::Fmadd {
                    let expected_shape = match kind {
                        FmaKind::Ps128 => Some(VecShape::F32x4),
                        FmaKind::Pd128 => Some(VecShape::F64x2),
                        FmaKind::Ps256 => Some(VecShape::F32x8),
                        FmaKind::Pd256 => Some(VecShape::F64x4),
                        FmaKind::Ss | FmaKind::Sd => None,
                    };
                    let strip_fneg = |me: &mut Self, v: Value| -> Option<Value> {
                        let d = me.fusable(v, inst)?;
                        let inner = match *me.f.inst(d) {
                            InstData::Unary { op: UnaryOp::Fneg, arg, .. } if expected_shape.is_none() => arg,
                            InstData::VUnary { op: UnaryOp::Fneg, shape, arg } if expected_shape == Some(shape) => arg,
                            _ => return None,
                        };
                        me.fuse(d);
                        Some(inner)
                    };
                    let mut neg_prod = false;
                    let mut neg_acc = false;
                    if let Some(inner) = strip_fneg(self, a) {
                        a = inner;
                        neg_prod = !neg_prod;
                    }
                    if let Some(inner) = strip_fneg(self, b) {
                        b = inner;
                        neg_prod = !neg_prod;
                    }
                    if let Some(inner) = strip_fneg(self, c) {
                        c = inner;
                        neg_acc = true;
                    }
                    op = match (neg_prod, neg_acc) {
                        (false, false) => FmaOp::Fmadd,
                        (false, true) => FmaOp::Fmsub,
                        (true, false) => FmaOp::Fnmadd,
                        (true, true) => FmaOp::Fnmsub,
                    };
                }
                let rd = self.vreg(self.f.first_result(inst));
                let ra = self.reg(a);
                let rb = self.reg(b);
                let rc = self.reg(c);
                self.emit(MInst::Fma { op, kind, rd, ra, rb, rc });
            }
            K::AvxFloatBinary256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float binary intrinsic signature");
                }
                let op = match spec.name {
                    "minps_256" => sse::MINPS,
                    "maxps_256" => sse::MAXPS,
                    "minpd_256" => sse::MINPD,
                    "maxpd_256" => sse::MAXPD,
                    "haddps_256" => sse::HADDPS,
                    "haddpd_256" => sse::HADDPD,
                    "hsubps_256" => sse::HSUBPS,
                    "hsubpd_256" => sse::HSUBPD,
                    "addsubps_256" => sse::ADDSUBPS,
                    "addsubpd_256" => sse::ADDSUBPD,
                    "unpcklps_256" => sse::UNPCKLPS,
                    "unpckhps_256" => sse::UNPCKHPS,
                    "unpcklpd_256" => sse::UNPCKLPD,
                    "unpckhpd_256" => sse::UNPCKHPD,
                    "permilvar_ps_256" => sse::PERMILPS_VAR,
                    "permilvar_pd_256" => sse::PERMILPD_VAR,
                    _ => return unsupported(format!("AVX 256-bit float binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAlu256 { op, rd, rn, rm });
            }
            K::AvxFloatBinary128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float binary intrinsic signature");
                }
                let op = match spec.name {
                    "permilvar_ps_128" => sse::PERMILPS_VAR,
                    "permilvar_pd_128" => sse::PERMILPD_VAR,
                    _ => return unsupported(format!("AVX 128-bit float binary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            K::AvxFloatBinaryImm256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V256)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float binary immediate intrinsic signature");
                }
                let raw_imm = imm.unwrap();
                // Fuse `vblendps/pd(vadd(x, y), vsub(x, y), 0x55/0x05)` -> `vaddsubps/pd(x, y)`
                // (emitted by stdarch `_mm256_addsub_ps` / `_mm256_addsub_pd`).
                if ((spec.name == "blendps_256" && raw_imm == 0x55)
                    || (spec.name == "blendpd_256" && (raw_imm & 0x0F) == 0x05))
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (
                        InstData::VBinary { op: BinaryOp::Fadd, shape: s1, args: [x1, y1] },
                        InstData::VBinary { op: BinaryOp::Fsub, shape: s2, args: [x2, y2] },
                    ) = (*self.f.inst(d1), *self.f.inst(d2))
                    && s1 == s2
                    && ((spec.name == "blendps_256" && s1 == VecShape::F32x8)
                        || (spec.name == "blendpd_256" && s1 == VecShape::F64x4))
                    && self.f.resolve(x1) == self.f.resolve(x2)
                    && self.f.resolve(y1) == self.f.resolve(y2)
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rd = self.vreg(self.f.first_result(inst));
                    let rn = self.reg(x1);
                    let rm = self.reg(y1);
                    self.consume(x2);
                    self.consume(y2);
                    let op = if spec.name == "blendps_256" { sse::ADDSUBPS } else { sse::ADDSUBPD };
                    self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                    return Ok(true);
                }
                let op = match spec.name {
                    "cmpps_256" => sse::CMPPS,
                    "cmppd_256" => sse::CMPPD,
                    "dpps_256" => sse::DPPS,
                    "blendps_256" => sse::BLENDPS,
                    "blendpd_256" => sse::BLENDPD,
                    "shufps_256" => sse::SHUFPS,
                    "shufpd_256" => sse::SHUFPD,
                    "perm2f128_256" => sse::PERM2F128,
                    _ => return unsupported(format!("AVX 256-bit float binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm: raw_imm });
            }
            K::AvxFloatBinaryImm128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != Type::V128)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float binary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "vcmpps_128" => sse::CMPPS,
                    "vcmppd_128" => sse::CMPPD,
                    "vcmpss" => sse::CMPSS,
                    "vcmpsd" => sse::CMPSD,
                    _ => return unsupported(format!("AVX 128-bit float binary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VAluImm { op, rd, rn, rm, imm: imm.unwrap() });
            }
            K::AvxFloatUnary256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float unary intrinsic signature");
                }
                let op = match spec.name {
                    "rcpps_256" => sse::RCPPS,
                    "rsqrtps_256" => sse::RSQRTPS,
                    "movsldup_256" => sse::MOVSLDUP,
                    "movshdup_256" => sse::MOVSHDUP,
                    "movddup_256" => sse::MOVDDUP,
                    "cvtdq2ps_256" => sse::CVTDQ2PS,
                    "cvtps2dq_256" => sse::CVTPS2DQ,
                    "cvttps2dq_256" => sse::CVTTPS2DQ,
                    _ => return unsupported(format!("AVX 256-bit float unary intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::AvxFloatUnaryImm256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V256
                {
                    return unsupported("AVX 256-bit float unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "roundps_256" => sse::ROUNDPS,
                    "roundpd_256" => sse::ROUNDPD,
                    "permilps_256" => sse::PERMILPS_IMM,
                    "permilpd_256" => sse::PERMILPD_IMM,
                    _ => return unsupported(format!("AVX 256-bit float unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUnImm256 { op, rd, rn, imm: imm.unwrap() });
            }
            K::AvxFloatUnaryImm128 => {
                if !self.c.avx {
                    return unsupported("AVX 128-bit float instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V128
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::V128
                {
                    return unsupported("AVX 128-bit float unary immediate intrinsic signature");
                }
                let op = match spec.name {
                    "permilps_128" => sse::PERMILPS_IMM,
                    "permilpd_128" => sse::PERMILPD_IMM,
                    _ => return unsupported(format!("AVX 128-bit float unary immediate intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VUnImm { op, rd, rn, imm: imm.unwrap() });
            }
            K::AvxFloatConvert => {
                if !self.c.avx {
                    return unsupported("AVX float conversion instructions require the `avx` target feature on x86-64");
                }
                let (op, in_ty, out_ty) = match spec.name {
                    "cvtdq2pd_256" => (sse::CVTDQ2PD, Type::V128, Type::V256),
                    "cvtps2pd_256" => (sse::CVTPS2PD, Type::V128, Type::V256),
                    "cvtpd2dq_256" => (sse::CVTPD2DQ, Type::V256, Type::V128),
                    "cvttpd2dq_256" => (sse::CVTTPD2DQ, Type::V256, Type::V128),
                    "cvtpd2ps_256" => (sse::CVTPD2PS, Type::V256, Type::V128),
                    _ => return unsupported(format!("AVX float conversion intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != in_ty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != out_ty
                {
                    return unsupported("AVX float conversion intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexUn256 { op, rd, rn });
            }
            K::AvxBlendv => {
                if !self.c.avx {
                    return unsupported("AVX blendv instructions require the `avx` target feature on x86-64");
                }
                let (op, wide, ty) = match spec.name {
                    "blendvps_128" => (sse::BLENDVPS, false, Type::V128),
                    "blendvpd_128" => (sse::BLENDVPD, false, Type::V128),
                    "blendvps_256" => (sse::BLENDVPS, true, Type::V256),
                    "blendvpd_256" => (sse::BLENDVPD, true, Type::V256),
                    _ => return unsupported(format!("AVX blendv intrinsic {}", spec.name)),
                };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != ty
                {
                    return unsupported("AVX blendv intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let mask = self.reg(args[2]);
                self.emit(MInst::VexBlendv { op, wide, rd, rn, rm, mask });
            }
            K::AvxVtest => {
                if !self.c.avx {
                    return unsupported("AVX vtest instructions require the `avx` target feature on x86-64");
                }
                let (op, cc, wide, ty) = match spec.name {
                    "vtestz_ps_128" => (sse::VTESTPS, Cc::E, false, Type::V128),
                    "vtestc_ps_128" => (sse::VTESTPS, Cc::B, false, Type::V128),
                    "vtestnzc_ps_128" => (sse::VTESTPS, Cc::A, false, Type::V128),
                    "vtestz_pd_128" => (sse::VTESTPD, Cc::E, false, Type::V128),
                    "vtestc_pd_128" => (sse::VTESTPD, Cc::B, false, Type::V128),
                    "vtestnzc_pd_128" => (sse::VTESTPD, Cc::A, false, Type::V128),
                    "vtestz_ps_256" => (sse::VTESTPS, Cc::E, true, Type::V256),
                    "vtestc_ps_256" => (sse::VTESTPS, Cc::B, true, Type::V256),
                    "vtestnzc_ps_256" => (sse::VTESTPS, Cc::A, true, Type::V256),
                    "vtestz_pd_256" => (sse::VTESTPD, Cc::E, true, Type::V256),
                    "vtestc_pd_256" => (sse::VTESTPD, Cc::B, true, Type::V256),
                    "vtestnzc_pd_256" => (sse::VTESTPD, Cc::A, true, Type::V256),
                    _ => return unsupported(format!("AVX vtest intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params.iter().any(|p| p.ty != ty)
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX vtest intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.emit(MInst::VTest { op, wide, rn, rm });
                self.emit(MInst::Setcc { cc, rd });
            }
            K::AvxMovmsk256 => {
                if !self.c.avx {
                    return unsupported("AVX 256-bit movmsk instructions require the `avx` target feature on x86-64");
                }
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::V256
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != Type::I32
                {
                    return unsupported("AVX 256-bit movmsk intrinsic signature");
                }
                let op = match spec.name {
                    "movmskps_256" => sse::MOVMSKPS,
                    "movmskpd_256" => sse::MOVMSKPD,
                    _ => return unsupported(format!("AVX 256-bit movmsk intrinsic {}", spec.name)),
                };
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                self.emit(MInst::VexMovmsk256 { op, rd, rn });
            }
            K::AvxBroadcastMem => {
                if !self.c.avx {
                    return unsupported("AVX broadcast instructions require the `avx` target feature on x86-64");
                }
                let (op, wide, out_ty) = match spec.name {
                    "broadcastss_128" => (sse::BROADCASTSS, false, Type::V128),
                    "broadcastss_256" => (sse::BROADCASTSS, true, Type::V256),
                    "broadcastsd_256" => (sse::BROADCASTSD, true, Type::V256),
                    "broadcastf128_256" => (sse::BROADCASTF128, true, Type::V256),
                    _ => return unsupported(format!("AVX broadcast intrinsic {}", spec.name)),
                };
                if args.len() != 1
                    || sig.params.len() != 1
                    || sig.params[0].ty != Type::PTR
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != out_ty
                {
                    return unsupported("AVX broadcast intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexBroadcastMem { op, wide, rd, mem });
            }
            K::AvxMaskLoad => {
                if !self.c.avx {
                    return unsupported("AVX masked load instructions require the `avx` target feature on x86-64");
                }
                let (pd, wide, vty) = match spec.name {
                    "maskload_ps_128" => (false, false, Type::V128),
                    "maskload_pd_128" => (true, false, Type::V128),
                    "maskload_ps_256" => (false, true, Type::V256),
                    "maskload_pd_256" => (true, true, Type::V256),
                    _ => return unsupported(format!("AVX masked load intrinsic {}", spec.name)),
                };
                if args.len() != 2
                    || sig.params.len() != 2
                    || sig.params[0].ty != Type::PTR
                    || sig.params[1].ty != vty
                    || sig.returns.len() != 1
                    || sig.returns[0].ty != vty
                {
                    return unsupported("AVX masked load intrinsic signature");
                }
                let rd = self.vreg(self.f.first_result(inst));
                let mask = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexMaskLoad { pd, wide, rd, mask, mem });
            }
            K::AvxMaskStore => {
                if !self.c.avx {
                    return unsupported("AVX masked store instructions require the `avx` target feature on x86-64");
                }
                let (pd, wide, vty) = match spec.name {
                    "maskstore_ps_128" => (false, false, Type::V128),
                    "maskstore_pd_128" => (true, false, Type::V128),
                    "maskstore_ps_256" => (false, true, Type::V256),
                    "maskstore_pd_256" => (true, true, Type::V256),
                    _ => return unsupported(format!("AVX masked store intrinsic {}", spec.name)),
                };
                if args.len() != 3
                    || sig.params.len() != 3
                    || sig.params[0].ty != Type::PTR
                    || sig.params[1].ty != vty
                    || sig.params[2].ty != vty
                    || !sig.returns.is_empty()
                {
                    return unsupported("AVX masked store intrinsic signature");
                }
                let rs = self.reg(args[2]);
                let mask = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::VexMaskStore { pd, wide, rs, mask, mem });
            }
            K::EvexBinary
            | K::EvexBinaryImm
            | K::EvexUnaryImm
            | K::EvexInsert
            | K::EvexTernary
            | K::EvexTernaryImm
            | K::EvexMadd52
            | K::EvexShiftCount
            | K::EvexCmpMask
            | K::EvexBlendMask
            | K::EvexCompress
            | K::EvexExpand
            | K::EvexNarrow
            | K::EvexUnaryMask
            | K::EvexMaskLoad
            | K::EvexMaskStore => self.lower_evex_intrinsic(inst, sig, spec, imm, args)?,
        }
        Ok(true)
    }

    /// The registers a call's results come back in, flattened.
    pub(super) fn ret_regs(&self, abi: &crate::abi::AbiInfo) -> R<SmallVec<[PReg; 4]>> {
        let mut rets: SmallVec<[PReg; 4]> = SmallVec::new();
        for r in &abi.rets {
            match *r {
                ArgLoc::Reg(p) => rets.push(p),
                ArgLoc::RegPair(a, b) => {
                    rets.push(a);
                    rets.push(b);
                }
                _ => return unsupported("stack call result"),
            }
        }
        Ok(rets)
    }

    /// Moves the results of call `inst` out of their ABI registers.
    pub(super) fn emit_call_results(&mut self, inst: Inst, rets: &[PReg]) {
        let f = self.f;
        for (k, r) in f.inst_results(inst).enumerate() {
            if self.c.uses[r.index()] == 0 {
                continue;
            }
            let p = rets[k];
            let rd = self.vreg(r);
            self.emit(copy_inst(self.ty(r), rd, Reg::preg(p)));
        }
    }

    // ------------------------------------------------------------ memops

    fn lower_memop(&mut self, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        // A copy is inline up to eight moves of its widest chunk (what LLVM
        // allows itself: 128 bytes in `xmm`, 256 in `ymm`, 512 in `zmm`).
        let chunk = u64::from(crate::emit::copy_chunk(self.c.ymm, self.c.zmm));
        let inline = match (kind, self.iconst(len)) {
            (MemOpKind::Move, Some(n)) => n <= 16 && n != 3,
            (MemOpKind::Copy, Some(n)) => n <= 8 * chunk,
            (_, Some(n)) => n <= 128,
            _ => false,
        };
        if inline {
            let n = self.iconst(len).unwrap();
            self.consume(len);
            if n == 0 {
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let d = self.reg(dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, self.reg(src)),
                MemOpKind::Move => (MemKind::Move, self.reg(src)),
                MemOpKind::Set => {
                    let s = if let Some(byte) = self.iconst(src) {
                        self.consume(src);
                        self.load_const(Sz::Q, (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101))
                    } else {
                        let b = self.ext32(src, false);
                        let k = self.load_const(Sz::Q, 0x0101_0101_0101_0101);
                        let t = self.new_int();
                        self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: t, rn: b, rm: k });
                        t
                    };
                    (MemKind::Set, s)
                }
            };
            self.emit(MInst::MemInline { kind: mk, dst: d, src: s, len: n as u32 });
            return Ok(());
        }
        let lc = match kind {
            MemOpKind::Copy => LibCall::Memcpy,
            MemOpKind::Move => LibCall::Memmove,
            MemOpKind::Set => LibCall::Memset,
        };
        let d = self.reg(dst);
        let s = if kind == MemOpKind::Set { self.ext32(src, false) } else { self.reg(src) };
        let l = self.reg(len);
        self.mem_libcall(lc, d, s, l);
        Ok(())
    }

    /// compiler-builtins uses the MinGW C ABI. The legalizer supplies each
    /// i128 as two SSA values; the helper takes a pointer and returns xmm0.
    fn win64_wide_libcall(&mut self, inst: Inst, lc: LibCall, sig: &Signature, args: &[Value]) {
        let mut regs = Vec::new();
        let mut args = args.iter().copied();
        let mut uses = PRegSet::EMPTY;
        for (i, param) in sig.params.iter().enumerate() {
            let value = self.reg(args.next().unwrap());
            let (value, ty, preg) = if param.ty == Type::I128 {
                let high = self.reg(args.next().unwrap());
                let slot = self.scratch_slot(16, 16);
                self.emit(MInst::Store { op: StoreOp::Q64, rs: value, mem: AMode::Slot { slot, off: 0 } });
                self.emit(MInst::Store { op: StoreOp::Q64, rs: high, mem: AMode::Slot { slot, off: 8 } });
                let ptr = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                (ptr, Type::PTR, crate::abi::WIN_ARGS[i])
            } else {
                (value, param.ty, xmm(i as u8))
            };
            uses.insert(preg);
            regs.push(copy_inst(ty, rr(preg), value));
        }
        for mi in regs { self.emit(mi); }
        self.c.has_calls = true;
        self.c.outgoing_size = self.c.outgoing_size.max(32);
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(xmm(0)), clobbers: call_clobbers(self.c.win64), ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        if sig.returns[0].ty == Type::I128 {
            let slot = self.scratch_slot(16, 16);
            self.emit(MInst::Store { op: StoreOp::V128, rs: rr(xmm(0)), mem: AMode::Slot { slot, off: 0 } });
            for (k, v) in self.f.inst_results(inst).enumerate() {
                if self.c.uses[v.index()] > 0 {
                    let rd = self.vreg(v);
                    self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Slot { slot, off: 8 * k as i32 } });
                }
            }
        } else {
            self.emit_call_results(inst, &[xmm(0)]);
        }
    }

    fn mem_libcall(&mut self, lc: LibCall, d: Reg, s: Reg, l: Reg) {
        let [dst, src, len] = if self.c.win64 {
            self.c.outgoing_size = self.c.outgoing_size.max(32);
            [RCX, RDX, R8]
        } else {
            [RDI, RSI, RDX]
        };
        self.emit(MInst::Mov { rd: rr(dst), rm: d });
        self.emit(MInst::Mov { rd: rr(src), rm: s });
        self.emit(MInst::Mov { rd: rr(len), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(dst).with(src).with(len);
        let info = self.add_info(CallInfo { uses, defs: PRegSet::EMPTY.with(RAX), clobbers: call_clobbers(self.c.win64), ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
    }
}

/// The mask of the dwords `vpblendd` with immediate `imm` keeps of its
/// input that is not zero: those it takes from its second input when the
/// first is the zero (`zero_first`), else those it takes from its first.
fn blend_zero_mask(imm: u8, zero_first: bool) -> [u64; 4] {
    let keep = if zero_first { imm } else { !imm };
    let dword = |i: u32| if keep >> i & 1 != 0 { u64::from(u32::MAX) } else { 0 };
    [0, 1, 2, 3].map(|q| dword(2 * q) | dword(2 * q + 1) << 32)
}

/// `m` moved `d` bytes up.
fn shift_amode(m: AMode, d: i32) -> AMode {
    match m {
        AMode::Base { base, disp } => AMode::Base { base, disp: disp + d },
        AMode::Index { base, index, shift, disp } => AMode::Index { base, index, shift, disp: disp + d },
        AMode::Slot { slot, off } => AMode::Slot { slot, off: off + d },
        AMode::SlotIndex { slot, off, index, shift } => AMode::SlotIndex { slot, off: off + d, index, shift },
        AMode::OutArg { off } => AMode::OutArg { off: off + d },
        AMode::InArg { off } => AMode::InArg { off: off + d },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `vpblendd` on dwords: bit `i` of `imm` takes dword `i` of `b`.
    fn vpblendd(a: [u32; 8], b: [u32; 8], imm: u8) -> [u32; 8] {
        std::array::from_fn(|i| if imm >> i & 1 != 0 { b[i] } else { a[i] })
    }

    /// A blend with zero is the other input under [`blend_zero_mask`], for
    /// every immediate and either input zero.
    #[test]
    fn a_blend_with_zero_is_an_and_with_its_mask() {
        let x: [u32; 8] = std::array::from_fn(|i| 0x9e37_79b9u32.wrapping_mul(i as u32 + 1) | 0x8000_0001);
        let and = |m: [u64; 4]| -> [u32; 8] { std::array::from_fn(|i| x[i] & (m[i / 2] >> (32 * (i % 2))) as u32) };
        for imm in 0..=255u8 {
            assert_eq!(and(blend_zero_mask(imm, true)), vpblendd([0; 8], x, imm), "{imm:#x}");
            assert_eq!(and(blend_zero_mask(imm, false)), vpblendd(x, [0; 8], imm), "{imm:#x}");
        }
    }

    /// `x.saturating_sub(1)` on a byte: the select reads the borrow of the
    /// subtraction from the flags (`sub; cmovae`), with no `setb` and test
    /// of a byte in between.
    #[test]
    fn a_select_on_an_overflow_flag_reads_the_flags() {
        let m = forge_ir::parse::parse_module(
            r#"
func @f(i8) -> i8 export {
block0(v0: i8):
  v1 = iconst.i8 1
  v2, v3 = usub_overflow v0, v1
  v4 = iconst.i8 0
  v5 = select v3, v4, v2
  return v5
}
"#,
        )
        .unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })), "{:?}", c.insts);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
    }

    /// Lowers the only function of `ir` and checks what the register
    /// allocator requires of the result: no register is read before an
    /// instruction of the same block defines it.
    fn lower_defs_first(ir: &str) -> super::super::LowerCtx {
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        for mb in &c.mblocks {
            let (start, end) = (mb.start as usize, mb.end as usize);
            let mut def_at = std::collections::HashMap::new();
            for i in start..end {
                let mut mi = c.insts[i];
                mi.visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Def | forge_codegen::OperandKind::EarlyDef) = (r.as_vreg(), k) {
                        def_at.entry(v.index()).or_insert(i);
                    }
                });
            }
            for i in start..end {
                let mut mi = c.insts[i];
                mi.visit_operands(&c.call_infos, &mut |r, k| {
                    if let (Some(v), forge_codegen::OperandKind::Use) = (r.as_vreg(), k)
                        && let Some(&d) = def_at.get(&v.index())
                    {
                        assert!(d < i, "%{} read by {i} and defined by {d}: {:?}", v.index(), &c.insts[start..end]);
                    }
                });
            }
        }
        c
    }

    /// `x.saturating_add(1)` passed to a jump: the select is sunk to the
    /// jump, and the add moves there with it to set the carry it reads
    /// (`add; cmovb`, no `setb`), its sum read by the jump after it.
    #[test]
    fn a_select_sunk_into_a_jump_reads_the_overflow_flags() {
        let c = lower_defs_first(
            r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  v1 = iconst.i32 1
  v2, v3 = uadd_overflow v0, v1
  v4 = iconst.i32 -1
  v5 = select v3, v4, v2
  jump block1(v5, v2)
block1(v6: i32, v7: i32):
  v8 = bxor v6, v7
  return v8
}
"#,
        );
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::Setcc { .. })), "{:?}", c.insts);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
    }

    /// The same select, the sum also read before the jump: by an
    /// instruction of its own, or by a jump argument sunk ahead of the
    /// select. The add cannot move to the jump (it would define the sum
    /// after those reads: "vreg used before its definition").
    #[test]
    fn an_overflow_sum_read_before_a_sunk_select_is_defined_first() {
        for ir in [
            r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3, v4 = uadd_overflow v0, v2
  v5 = iconst.i32 -1
  v6 = select v4, v5, v3
  v7 = isub v1, v3
  jump block1(v6)
block1(v8: i32):
  v9 = bxor v8, v7
  return v9
}
"#,
            r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3, v4 = uadd_overflow v0, v2
  v5 = iconst.i32 -1
  v6 = select v4, v5, v3
  v7 = isub v1, v3
  jump block1(v7, v6)
block1(v8: i32, v9: i32):
  v10 = bxor v8, v9
  return v10
}
"#,
        ] {
            let c = lower_defs_first(ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Cmov { .. })).count(), 1, "{:?}", c.insts);
        }
    }

    /// Two-operand `imul` instructions (the low word computed on its own).
    fn imul_count(c: &super::super::LowerCtx) -> usize {
        c.insts.iter().filter(|i| matches!(i, MInst::Alu { op: AluOp::Imul, .. })).count()
    }

    /// Both words of a product passed to a jump: the low word is sunk to
    /// the jump, and one `mul` there defines the high word too. The
    /// sibling sunk ahead of it does not read the high word.
    #[test]
    fn both_words_of_a_product_sunk_into_a_jump_share_one_mul() {
        for ir in [
            r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = umulhi v0, v1
  v3 = imul v0, v1
  jump block1(v3, v2)
block1(v4: i64, v5: i64):
  v6 = bxor v4, v5
  return v6
}
"#,
            r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = umulhi v0, v1
  v3 = iconst.i64 1
  v4 = iadd v0, v3
  v5 = imul v0, v1
  jump block1(v4, v5, v2)
block1(v6: i64, v7: i64, v8: i64):
  v9 = bxor v6, v7
  v10 = bxor v9, v8
  return v10
}
"#,
        ] {
            let c = lower_defs_first(ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { .. })).count(), 1, "{:?}", c.insts);
            assert_eq!(imul_count(&c), 0, "{:?}", c.insts);
        }
    }

    /// One word of a product read by a jump argument sunk ahead of the
    /// other word: the `mul` computing both words at the other word would
    /// define the first after that read ("vreg used before its
    /// definition"). Each word is computed on its own, high word first or
    /// low word first.
    #[test]
    fn a_product_word_read_by_an_earlier_sunk_jump_arg_is_defined_first() {
        for (first, second) in [("umulhi", "imul"), ("imul", "umulhi"), ("smulhi", "imul"), ("imul", "smulhi")] {
            let ir = format!(
                r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = {first} v0, v1
  v3 = iconst.i64 1
  v4 = iadd v2, v3
  v5 = {second} v0, v1
  jump block1(v4, v5)
block1(v6: i64, v7: i64):
  v8 = bxor v6, v7
  return v8
}}
"#
            );
            let c = lower_defs_first(&ir);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Mul1 { .. })).count(), 1, "{first}/{second}: {:?}", c.insts);
            assert_eq!(imul_count(&c), 1, "{first}/{second}: {:?}", c.insts);
        }
    }

    #[test]
    fn prefetch_is_a_native_hint_without_call_or_flag_clobbers() {
        for (locality, expected) in [(0, 0), (1, 3), (2, 2), (3, 1)] {
            let sig = Signature::new(&[Type::PTR], &[]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_prefetch",
                Signature::new(&[Type::PTR, Type::I32, Type::I32, Type::I32], &[]), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::PTR);
            b.switch_to_block(entry);
            let rw = b.iconst(Type::I32, 0);
            let locality = b.iconst(Type::I32, locality);
            let cache = b.iconst(Type::I32, 1);
            b.call(callee, &[a, rw, locality, cache], &[]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let hints: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Prefetch { hint, .. } if *hint == expected)).collect();
            assert_eq!(hints.len(), 1);
            assert!(hints[0].keeps_flags());
        }
    }

    #[test]
    fn sse_comparisons_keep_predicate_and_operand_order() {
        for (name, expected) in [("cmpps", sse::CMPPS), ("cmpss", sse::CMPSS),
            ("cmppd", sse::CMPPD), ("cmpsd", sse::CMPSD)] {
            for predicate in 0..8 {
                let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
                let mut decls = ModuleDecls::default();
                let callee = decls.declare_func(&format!("__forge_x86_{name}_{predicate}"), sig.clone(), forge_ir::Linkage::Import);
                let mut f = Function::new("test", sig);
                let mut ssa = forge_ir::builder::SsaState::default();
                let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
                let entry = b.create_block();
                let a = b.append_block_param(entry, Type::V128);
                let z = b.append_block_param(entry, Type::V128);
                b.switch_to_block(entry);
                let call = b.call(callee, &[a, z], &[Type::V128]);
                let r = b.func.first_result(call);
                b.ret(&[r]);
                b.seal_all_blocks();
                let mut c = super::super::LowerCtx::default();
                Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
                assert!(!c.has_calls);
                assert_eq!(c.insts.iter().filter(|i| matches!(i,
                    MInst::VAluImm { op, imm, .. } if *op == expected && *imm == predicate)).count(), 1);
            }
        }
    }

    #[test]
    fn sse_estimates_preserve_scalar_upper_lanes() {
        for (name, expected, scalar) in [("rcpps", sse::RCPPS, false), ("rcpss", sse::RCPSS, true),
            ("rsqrtps", sse::RSQRTPS, false), ("rsqrtss", sse::RSQRTSS, true)] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let native = c.insts.iter().filter(|i| match i {
                MInst::VAlu { op, comm: false, rn, rm, .. } => scalar && *op == expected && rn == rm,
                MInst::VUn { op, .. } => !scalar && *op == expected,
                _ => false,
            }).count();
            assert_eq!(native, 1);
        }
    }

    #[test]
    fn sse_conversions_use_native_rounding_and_no_call_clobbers() {
        for (name, expected) in [("cvtps2dq", sse::CVTPS2DQ), ("cvttps2dq", sse::CVTTPS2DQ),
            ("cvtpd2dq", sse::CVTPD2DQ), ("cvttpd2dq", sse::CVTTPD2DQ)] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op, .. } if *op == expected)).count(), 1);
        }
    }

    #[test]
    fn sse_scalar_cvt_to_si_uses_native_instruction_and_no_call_clobbers() {
        for (name, truncate, isz, fsz) in [
            ("cvtss2si", false, Sz::L, FSz::S),
            ("cvttss2si", true, Sz::L, FSz::S),
            ("cvtss2si64", false, Sz::Q, FSz::S),
            ("cvttss2si64", true, Sz::Q, FSz::S),
            ("cvtsd2si", false, Sz::L, FSz::D),
            ("cvttsd2si", true, Sz::L, FSz::D),
            ("cvtsd2si64", false, Sz::Q, FSz::D),
            ("cvttsd2si64", true, Sz::Q, FSz::D),
        ] {
            let ret_ty = if isz == Sz::Q { Type::I64 } else { Type::I32 };
            let sig = Signature::new(&[Type::V128], &[ret_ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[ret_ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::CvtFToSi { truncate: t, isz: iz, fsz: fz, .. }
                if *t == truncate && *iz == isz && *fz == fsz)).count(), 1);
        }
    }

    #[test]
    fn sse_binary_intrinsics_preserve_operand_order() {
        for (name, expected) in [
            ("minps", sse::MINPS), ("maxps", sse::MAXPS),
            ("minss", sse::MINSS), ("maxss", sse::MAXSS),
            ("minpd", sse::MINPD), ("maxpd", sse::MAXPD),
            ("minsd", sse::MINSD), ("maxsd", sse::MAXSD),
            ("psllw", sse::PSLLW), ("pslld", sse::PSLLD), ("psllq", sse::PSLLQ),
            ("psrlw", sse::PSRLW), ("psrld", sse::PSRLD), ("psrlq", sse::PSRLQ),
            ("psraw", sse::PSRAW), ("psrad", sse::PSRAD),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1);
        }
    }

    #[test]
    fn aesni_shani_and_crc32_lower_without_call_clobbers() {
        for (name, expected) in [
            ("aesenc", sse::AESENC),
            ("aesenclast", sse::AESENCLAST),
            ("aesdec", sse::AESDEC),
            ("aesdeclast", sse::AESDECLAST),
            ("sha1nexte", sse::SHA1NEXTE),
            ("sha1msg1", sse::SHA1MSG1),
            ("sha1msg2", sse::SHA1MSG2),
            ("sha256msg1", sse::SHA256MSG1),
            ("sha256msg2", sse::SHA256MSG2),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i,
                MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1);
        }

        // Unary AES-NI: aesimc and aeskeygenassist_<imm>.
        {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let imc = decls.declare_func("__forge_x86_aesimc", sig.clone(), forge_ir::Linkage::Import);
            let kga = decls.declare_func("__forge_x86_aeskeygenassist_27", sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let c1 = b.call(imc, &[a], &[Type::V128]);
            let r1 = b.func.first_result(c1);
            let c2 = b.call(kga, &[r1], &[Type::V128]);
            let r2 = b.func.first_result(c2);
            b.ret(&[r2]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::AESIMC, .. })).count(), 1);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::AESKEYGENASSIST, imm: 27, .. })).count(), 1);
        }

        // SHA-1 sha1rnds4_<0..3> and SHA-256 sha256rnds2.
        for imm in 0..4u8 {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_sha1rnds4_{imm}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAluImm { op: sse::SHA1RNDS4, imm: k, .. } if *k == imm)).count(), 1);
        }
        {
            let sig = Signature::new(&[Type::V128, Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_sha256rnds2", sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            let k = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z, k], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::Sha256Rnds2 { .. })).count(), 1);
        }

        // SSE4.2 CRC32C (8, 16, 32, 64-bit).
        for (name, acc_ty, src_ty, expected) in [
            ("crc32_8", Type::I32, Type::I8, Sz::B),
            ("crc32_16", Type::I32, Type::I16, Sz::W),
            ("crc32_32", Type::I32, Type::I32, Sz::L),
            ("crc32_64", Type::I64, Type::I64, Sz::Q),
        ] {
            let sig = Signature::new(&[acc_ty, src_ty], &[acc_ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, acc_ty);
            let z = b.append_block_param(entry, src_ty);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[acc_ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let crcs: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Crc32 { sz, .. } if *sz == expected)).collect();
            assert_eq!(crcs.len(), 1);
            assert!(crcs[0].keeps_flags());
        }
    }

    #[test]
    fn raw_call_records_the_call_abi() {
        for (target_win64, cc, want_win64) in [
            (false, forge_ir::CallConv::Default, false),
            (true, forge_ir::CallConv::Default, true),
            (false, forge_ir::CallConv::Win64, true),
            (true, forge_ir::CallConv::SysV64, false),
        ] {
            let mut sig = Signature::new(&[Type::I32, Type::I32], &[Type::I64, Type::I64]);
            sig.call_conv = cc;
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func("__forge_x86_cpuid", sig, forge_ir::Linkage::Import);
            let mut f = Function::new("test", Signature::new(&[Type::I32, Type::I32], &[]));
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let leaf = b.append_block_param(entry, Type::I32);
            let subleaf = b.append_block_param(entry, Type::I32);
            b.switch_to_block(entry);
            let _ = b.call(callee, &[leaf, subleaf], &[Type::I64, Type::I64]);
            b.ret(&[]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx { win64: target_win64, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: !target_win64, cur_block: 0, cur_pos: 0 }.run().unwrap();
            let raw: Vec<_> = c.insts.iter().filter_map(|i| match *i {
                MInst::RawCall { kind, win64_args, .. } => Some((kind, win64_args)),
                _ => None,
            }).collect();
            assert_eq!(raw, vec![(0, want_win64)], "{cc:?} on target_win64={target_win64}");
        }
    }

    #[test]
    fn bmi_and_ssse3_sse41_intrinsics_lower_without_call_clobbers() {
        // BMI1 / BMI2 32-bit and 64-bit helpers.
        for (name, ty, expected_op, expected_sz, keeps_flags) in [
            ("bextr_32", Type::I32, BmiOp::Bextr, Sz::L, false),
            ("bextr_64", Type::I64, BmiOp::Bextr, Sz::Q, false),
            ("bzhi_32", Type::I32, BmiOp::Bzhi, Sz::L, false),
            ("bzhi_64", Type::I64, BmiOp::Bzhi, Sz::Q, false),
            ("pdep_32", Type::I32, BmiOp::Pdep, Sz::L, true),
            ("pdep_64", Type::I64, BmiOp::Pdep, Sz::Q, true),
            ("pext_32", Type::I32, BmiOp::Pext, Sz::L, true),
            ("pext_64", Type::I64, BmiOp::Pext, Sz::Q, true),
        ] {
            let sig = Signature::new(&[ty, ty], &[ty]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, ty);
            let z = b.append_block_param(entry, ty);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[ty]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let bmis: Vec<_> = c.insts.iter().filter(|i| matches!(i, MInst::Bmi { op, sz, .. } if *op == expected_op && *sz == expected_sz)).collect();
            assert_eq!(bmis.len(), 1, "{name}");
            assert_eq!(bmis[0].keeps_flags(), keeps_flags, "{name} keeps_flags mismatch");
        }

        // SSSE3 / SSE4.1 two-operand packed helpers.
        for (name, expected) in [
            ("psignb", sse::PSIGNB),
            ("psignw", sse::PSIGNW),
            ("psignd", sse::PSIGND),
            ("pmaddubsw", sse::PMADDUBSW),
            ("pmulhrsw", sse::PMULHRSW),
            ("packusdw", sse::PACKUSDW),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAlu { op, comm: false, .. } if *op == expected)).count(), 1, "{name}");
        }

        // SSE4.1 unary (phminposuw) and unary-immediate (roundps, roundpd).
        for (name, expected_op, expected_imm) in [
            ("phminposuw", sse::PHMINPOSUW, None),
            ("roundps_11", sse::ROUNDPS, Some(11u8)),
            ("roundpd_12", sse::ROUNDPD, Some(12u8)),
        ] {
            let sig = Signature::new(&[Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            let count = c.insts.iter().filter(|i| match (i, expected_imm) {
                (MInst::VUn { op, .. }, None) => *op == expected_op,
                (MInst::VUnImm { op, imm, .. }, Some(e)) => *op == expected_op && *imm == e,
                _ => false,
            }).count();
            assert_eq!(count, 1, "{name}");
        }

        // SSE4.1 binary-immediate (roundss, roundsd, insertps, dpps, dppd, mpsadbw).
        for (name, expected_op, expected_imm) in [
            ("roundss_9", sse::ROUNDSS, 9u8),
            ("roundsd_10", sse::ROUNDSD, 10u8),
            ("insertps_213", sse::INSERTPS, 213u8),
            ("dpps_241", sse::DPPS, 241u8),
            ("dppd_51", sse::DPPD, 51u8),
            ("mpsadbw_5", sse::MPSADBW, 5u8),
        ] {
            let sig = Signature::new(&[Type::V128, Type::V128], &[Type::V128]);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&format!("__forge_x86_{name}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let a = b.append_block_param(entry, Type::V128);
            let z = b.append_block_param(entry, Type::V128);
            b.switch_to_block(entry);
            let call = b.call(callee, &[a, z], &[Type::V128]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();
            let mut c = super::super::LowerCtx::default();
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls, "{name} must not impose call clobbers");
            assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VAluImm { op, imm, .. } if *op == expected_op && *imm == expected_imm)).count(), 1, "{name}");
        }
    }

    fn lower_ir(ir: &str) -> super::super::LowerCtx {
        let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = module.defined_funcs().next().unwrap();
        let mut c = super::super::LowerCtx::default();
        Lower { f, decls: &module.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c
    }

    #[test]
    fn sib_with_displacement_and_multi_use_scaled_index_folds_cleanly() {
        // Two base pointers share `j << 3`, each accessed at offset 0 and +16,
        // plus negative and disp8/disp32 displacements.
        let c = lower_ir(
            "func @f(i64, i64, i64) -> i64 export {
block0(row: i64, out: i64, j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  p1 = iadd row, off
  p2 = iadd out, off
  a = load.i64 p1
  b = load.i64 p1+16
  d = load.i64 p1-128
  e = load.i64 p1+127
  g = load.i64 p1+128
  h = load.i64 p1-129
  x = load.i64 p2
  y = load.i64 p2+16
  s1 = iadd a, b
  s2 = iadd d, e
  s3 = iadd g, h
  s4 = iadd x, y
  store s1, p2
  store s4, p2+16
  r1 = iadd s2, s3
  return r1
}",
        );
        assert!(
            !c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::Lea { .. })),
            "expected shift and address adds to fold into SIB: {:?}",
            c.insts
        );
        let mut disps: Vec<i32> = c.insts.iter().filter_map(|i| match *i {
            MInst::Load { mem: AMode::Index { shift: 3, disp, .. }, .. }
            | MInst::AluMem { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp),
            _ => None,
        }).collect();
        disps.sort_unstable();
        assert_eq!(disps, vec![-129, -128, 0, 0, 16, 16, 127, 128]);
        let store_disps: Vec<i32> = c.insts.iter().filter_map(|i| match *i {
            MInst::Store { mem: AMode::Index { shift: 3, disp, .. }, .. } => Some(disp),
            _ => None,
        }).collect();
        assert_eq!(store_disps, vec![0, 16]);

        // Also test multi-use `imul` by 2, 4, 8.
        for (scale, expected_shift) in [(2, 1u8), (4, 2), (8, 3)] {
            let c = lower_ir(&format!(
                "func @f(i64, i64, i64) -> i64 export {{
block0(p: i64, q: i64, j: i64):
  k = iconst.i64 {scale}
  off = imul j, k
  a1 = iadd p, off
  a2 = iadd q, off
  v1 = load.i64 a1+8
  v2 = load.i64 a2-8
  r = iadd v1, v2
  return r
}}"
            ));
            assert!(
                !c.insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::AluImm { op: AluOp::Imul, .. })),
                "scale {scale} should fold into SIB: {:?}",
                c.insts
            );
            let indexed: Vec<(u8, i32)> = c.insts.iter().filter_map(|i| match *i {
                MInst::Load { mem: AMode::Index { shift, disp, .. }, .. }
                | MInst::AluMem { mem: AMode::Index { shift, disp, .. }, .. } => Some((shift, disp)),
                _ => None,
            }).collect();
            assert_eq!(indexed, vec![(expected_shift, 8), (expected_shift, -8)]);
        }
    }

    #[test]
    fn sib_guards_reject_overflow_extra_uses_and_narrow_scales() {
        // i32 displacement overflow must NOT fold and wrap.
        let c = lower_ir(
            "func @f(i64) -> i64 export {
block0(base: i64):
  big = iconst.i64 2147483640
  p = iadd base, big
  v = load.i64 p+16
  return v
}",
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::AluImm { op: AluOp::Add, imm: 2147483640, .. })),
            "overflowing displacement must keep the add separate: {:?}",
            c.insts
        );

        // `addr` with a non-address use (stored as value into `[addr]`) must NOT be dropped.
        let c = lower_ir(
            "func @f(i64, i64) -> i64 export {
block0(base: i64, idx: i64):
  p = iadd base, idx
  store p, p+8
  v = load.i64 p+16
  return v
}",
        );
        assert!(
            c.insts.iter().any(|i| matches!(i, MInst::Alu { op: AluOp::Add, .. })),
            "address with non-address use must remain materialized: {:?}",
            c.insts
        );

        // Multi-use scaled index with an extra non-iadd use must NOT fold.
        let c_non_iadd = lower_ir(
            "func @f(i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, j: i64):
  sh = iconst.i64 3
  off = ishl j, sh
  a1 = iadd p, off
  a2 = iadd q, off
  v1 = load.i64 a1
  v2 = load.i64 a2
  s = iadd v1, v2
  r = bxor s, off
  return r
}",
        );
        assert!(
            c_non_iadd.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, amt: 3, .. })),
            "scaled index with non-iadd use must keep its shift: {:?}",
            c_non_iadd.insts
        );

        // 32-bit shift/mul must NEVER be multi-use folded (upper 32 bits / wrap differ).
        let c32 = lower_ir(
            "func @f(i64, i64, i32) -> i64 export {
block0(p: i64, q: i64, j: i32):
  sh = iconst.i32 3
  off32 = ishl j, sh
  off64 = uext.i64 off32
  a1 = iadd p, off64
  a2 = iadd q, off64
  v1 = load.i64 a1
  v2 = load.i64 a2
  r = iadd v1, v2
  return r
}",
        );
        assert!(
            c32.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })),
            "32-bit shift must not fold into 64-bit SIB: {:?}",
            c32.insts
        );

        // Multi-use 32-bit `ishl` feeding two 32-bit `iadd`s must NOT multi-use fold.
        let c32_multi = lower_ir(
            "func @f(i32, i32, i32) -> i32 export {
block0(x: i32, y: i32, j: i32):
  sh = iconst.i32 3
  off = ishl j, sh
  a1 = iadd x, off
  a2 = iadd y, off
  r = bxor a1, a2
  return r
}",
        );
        assert!(
            c32_multi.insts.iter().any(|i| matches!(i, MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, amt: 3, .. })),
            "multi-use 32-bit shift must not fold: {:?}",
            c32_multi.insts
        );
    }

    #[test]
    fn f64x2_splat_and_extract_use_fp_domain_ops() {
        let c = lower_ir(
            "func @f(f64, v128) -> f64 export {
block0(s: f64, v: v128):
  sp = splat.f64x2 s
  sum = vfadd.f64x2 sp, v
  hi = extractlane.f64x2 sum, 1
  return hi
}",
        );
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::MOVDDUP, .. })).count(), 1);
        assert_eq!(c.insts.iter().filter(|i| matches!(i, MInst::VExtrHiF64 { .. })).count(), 1);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, .. })), "{:?}", c.insts);
    }

    #[test]
    fn vpclmulqdq_256_lowers_to_one_vex256_multiply_per_selector() {
        // Bits 0 and 4 of the immediate select the qwords; the rest is dropped.
        for (suffix, selector) in
            [(0x00u8, 0x00u8), (0x01, 0x01), (0x10, 0x10), (0x11, 0x11), (0xee, 0x00), (0xef, 0x01), (0xfe, 0x10), (0xff, 0x11)]
        {
            let sig = Signature::new(&[Type::V256, Type::V256], &[Type::V256]);
            let mut decls = ModuleDecls::default();
            let callee =
                decls.declare_func(&format!("__forge_x86_vpclmulqdq_256_{suffix}"), sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let x = b.append_block_param(entry, Type::V256);
            let y = b.append_block_param(entry, Type::V256);
            b.switch_to_block(entry);
            let call = b.call(callee, &[x, y], &[Type::V256]);
            let r = b.func.first_result(call);
            b.ret(&[r]);
            b.seal_all_blocks();

            // The feature implies AVX and nothing of AVX2.
            let mut c = super::super::LowerCtx { avx: true, vpclmulqdq: true, ymm: true, ..Default::default() };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap();
            assert!(!c.has_calls);
            let multiplies: Vec<(u8, bool)> = c
                .insts
                .iter()
                .filter_map(|i| match i {
                    MInst::VexAluImm256 { op, rn, rm, imm, .. } if *op == sse::PCLMULQDQ => Some((*imm, rn != rm)),
                    _ => None,
                })
                .collect();
            assert_eq!(multiplies, [(selector, true)], "vpclmulqdq_256_{suffix}");

            // AVX2 does not provide the instruction, and it needs the AVX state.
            for (avx, avx2) in [(true, true), (true, false), (false, false)] {
                let mut c = super::super::LowerCtx { avx, avx2, ymm: avx, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "avx={avx} avx2={avx2}: {err:?}");
            }
        }
    }

    #[test]
    fn every_registered_x86_intrinsic_lowers_and_matches_purity() {
        use crate::{X86ImmKind, X86IntrinsicKind as K, X86_INTRINSICS, X86_INTRINSIC_PREFIX};

        for spec in X86_INTRINSICS {
            let sym = match spec.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", spec.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", spec.name),
            };
            let (params, returns): (Vec<Type>, Vec<Type>) = match spec.kind {
                K::RawCall if spec.name == "cpuid" => (vec![Type::I32, Type::I32], vec![Type::I64, Type::I64]),
                K::RawCall => (vec![Type::I32], vec![Type::I64]),
                K::Prefetch => (vec![Type::PTR, Type::I32, Type::I32, Type::I32], vec![]),
                K::SseBinary | K::SseBinaryImm => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::SseUnary | K::SseUnaryImm | K::SseEstimate | K::SseConvert => (vec![Type::V128], vec![Type::V128]),
                K::SseScalarCvtToSi => {
                    let r = if spec.name.ends_with("64") { Type::I64 } else { Type::I32 };
                    (vec![Type::V128], vec![r])
                }
                K::Sha256Rnds2 => (vec![Type::V128, Type::V128, Type::V128], vec![Type::V128]),
                K::Bmi => {
                    let t = if spec.name.ends_with("_64") { Type::I64 } else { Type::I32 };
                    (vec![t, t], vec![t])
                }
                K::Crc32 => match spec.name {
                    "crc32_8" => (vec![Type::I32, Type::I8], vec![Type::I32]),
                    "crc32_16" => (vec![Type::I32, Type::I16], vec![Type::I32]),
                    "crc32_32" => (vec![Type::I32, Type::I32], vec![Type::I32]),
                    "crc32_64" => (vec![Type::I64, Type::I64], vec![Type::I64]),
                    other => panic!("unexpected crc32 op {other}"),
                },
                K::Avx2Binary256 | K::Avx2BinaryImm256 | K::Vpclmulqdq256 => (vec![Type::V256, Type::V256], vec![Type::V256]),
                K::Avx2ShiftCount256 | K::Avx2Insert128 => (vec![Type::V256, Type::V128], vec![Type::V256]),
                K::Avx2ShiftImm256 | K::Avx2Unary256 | K::Avx2UnaryImm256 => (vec![Type::V256], vec![Type::V256]),
                K::Avx2Widen128To256 => (vec![Type::V128], vec![Type::V256]),
                K::Avx2Blendv256 => (vec![Type::V256, Type::V256, Type::V256], vec![Type::V256]),
                K::AvxPtest256 => (vec![Type::V256, Type::V256], vec![Type::I32]),
                K::Avx2Binary128 => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::Fma => {
                    let t = if spec.name.ends_with("_ss") {
                        Type::F32
                    } else if spec.name.ends_with("_sd") {
                        Type::F64
                    } else if spec.name.ends_with("_128") {
                        Type::V128
                    } else {
                        Type::V256
                    };
                    (vec![t, t, t], vec![t])
                }
                K::AvxFloatBinary256 | K::AvxFloatBinaryImm256 => (vec![Type::V256, Type::V256], vec![Type::V256]),
                K::AvxFloatBinary128 | K::AvxFloatBinaryImm128 => (vec![Type::V128, Type::V128], vec![Type::V128]),
                K::AvxFloatUnary256 | K::AvxFloatUnaryImm256 => (vec![Type::V256], vec![Type::V256]),
                K::AvxFloatUnaryImm128 => (vec![Type::V128], vec![Type::V128]),
                K::AvxFloatConvert => match spec.name {
                    "cvtdq2pd_256" | "cvtps2pd_256" => (vec![Type::V128], vec![Type::V256]),
                    _ => (vec![Type::V256], vec![Type::V128]),
                },
                K::AvxBlendv => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t, t], vec![t])
                }
                K::AvxVtest => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![t, t], vec![Type::I32])
                }
                K::AvxMovmsk256 => (vec![Type::V256], vec![Type::I32]),
                K::AvxBroadcastMem => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR], vec![t])
                }
                K::AvxMaskLoad => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR, t], vec![t])
                }
                K::AvxMaskStore => {
                    let t = if spec.name.ends_with("_256") { Type::V256 } else { Type::V128 };
                    (vec![Type::PTR, t, t], vec![])
                }
                // Covered, with their features, by `lower::evex`'s tests.
                _ if spec.req != crate::X86Req::NONE => continue,
                _ => unreachable!("x86 intrinsic kind without a signature: `{}`", spec.name),
            };

            let sig = Signature::new(&params, &returns);
            let mut decls = ModuleDecls::default();
            let callee = decls.declare_func(&sym, sig.clone(), forge_ir::Linkage::Import);
            let mut f = Function::new("test", sig);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let call_args: Vec<Value> = if spec.kind == K::Prefetch {
                let p = b.append_block_param(entry, Type::PTR);
                let _rw = b.append_block_param(entry, Type::I32);
                let _loc = b.append_block_param(entry, Type::I32);
                let _cache = b.append_block_param(entry, Type::I32);
                b.switch_to_block(entry);
                let rw = b.iconst(Type::I32, 0);
                let loc = b.iconst(Type::I32, 3);
                let cache = b.iconst(Type::I32, 1);
                vec![p, rw, loc, cache]
            } else {
                let ps: Vec<Value> = params.iter().map(|&ty| b.append_block_param(entry, ty)).collect();
                b.switch_to_block(entry);
                ps
            };
            let call = b.call(callee, &call_args, &returns);
            let rets: Vec<Value> = (0..returns.len()).map(|i| b.func.result(call, i)).collect();
            b.ret(&rets);
            b.seal_all_blocks();

            let needs_avx2 = matches!(
                spec.kind,
                K::Avx2Binary256
                    | K::Avx2BinaryImm256
                    | K::Avx2ShiftCount256
                    | K::Avx2ShiftImm256
                    | K::Avx2Unary256
                    | K::Avx2UnaryImm256
                    | K::Avx2Widen128To256
                    | K::Avx2Insert128
                    | K::Avx2Blendv256
                    | K::Avx2Binary128
            );
            let needs_vpclmulqdq = spec.kind == K::Vpclmulqdq256;
            let needs_avx = needs_avx2
                || matches!(
                    spec.kind,
                    K::AvxPtest256
                        | K::Vpclmulqdq256
                        | K::Fma
                        | K::AvxFloatBinary256
                        | K::AvxFloatBinary128
                        | K::AvxFloatBinaryImm256
                        | K::AvxFloatBinaryImm128
                        | K::AvxFloatUnary256
                        | K::AvxFloatUnaryImm256
                        | K::AvxFloatUnaryImm128
                        | K::AvxFloatConvert
                        | K::AvxBlendv
                        | K::AvxVtest
                        | K::AvxMovmsk256
                        | K::AvxBroadcastMem
                        | K::AvxMaskLoad
                        | K::AvxMaskStore
                );
            let needs_fma = spec.kind == K::Fma;
            let uses_v256 = f.uses_v256();
            let mut c = super::super::LowerCtx {
                avx: needs_avx,
                avx2: needs_avx2,
                fma: needs_fma,
                vpclmulqdq: needs_vpclmulqdq,
                ymm: needs_avx && uses_v256,
                ..Default::default()
            };
            Lower { f: &f, decls: &decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }
                .run()
                .unwrap_or_else(|e| panic!("failed to lower `{sym}`: {e}"));

            // VPCLMULQDQ is not part of AVX2: the 256-bit carry-less multiply
            // must be rejected when only AVX and AVX2 are enabled.
            if needs_vpclmulqdq {
                let mut avx2_only = super::super::LowerCtx { avx: true, avx2: true, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut avx2_only, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("`{sym}` must be rejected without vpclmulqdq"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
                assert!(
                    c.insts.iter().any(|i| matches!(i, MInst::VexAluImm256 { op, imm: 0, .. } if *op == sse::PCLMULQDQ)),
                    "`{sym}` must lower to one 256-bit vpclmulqdq: {:?}",
                    c.insts
                );
            }

            // Strict AVX2 gating: every AVX2-only intrinsic must be rejected under AVX1-only.
            if needs_avx2 {
                let mut avx1_only = super::super::LowerCtx { avx: true, avx2: false, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut avx1_only, darwin: true, cur_block: 0, cur_pos: 0 }
                    .run()
                    .expect_err(&format!("AVX2 intrinsic `{sym}` must be rejected without avx2"));
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}`: expected Unsupported, got {err:?}");
            }

            let has_call_or_mem = c.insts.iter().any(|i| {
                matches!(
                    i,
                    MInst::Call { .. }
                        | MInst::CallInd { .. }
                        | MInst::RawCall { .. }
                        | MInst::Prefetch { .. }
                        | MInst::VexBroadcastMem { .. }
                        | MInst::VexMaskLoad { .. }
                        | MInst::VexMaskStore { .. }
                )
            });
            if spec.pure {
                assert!(!c.has_calls, "pure intrinsic `{sym}` must not mark has_calls");
                assert!(!has_call_or_mem, "pure intrinsic `{sym}` lowered to call/mem: {:?}", c.insts);
                if !c.win64 {
                    assert!(
                        !c.insts.iter().any(|i| matches!(i, MInst::Load { .. } | MInst::Store { .. })),
                        "pure intrinsic `{sym}` unexpectedly emitted memory ops: {:?}",
                        c.insts
                    );
                }
            } else {
                assert!(
                    c.has_calls || has_call_or_mem,
                    "impure intrinsic `{sym}` unexpectedly lowered as pure: {:?}",
                    c.insts
                );
            }
            // Verify FMA intrinsics strictly fail without `+fma`, and AVX-only intrinsics fail without `+avx`.
            if needs_fma {
                let mut no_fma = super::super::LowerCtx { avx: true, avx2: true, fma: false, ymm: uses_v256, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut no_fma, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` must fail without +fma, got {err:?}");
            } else if needs_avx {
                let mut no_avx = super::super::LowerCtx { avx: false, avx2: false, fma: false, ymm: false, ..Default::default() };
                let err = Lower { f: &f, decls: &decls, c: &mut no_avx, darwin: true, cur_block: 0, cur_pos: 0 }.run().unwrap_err();
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` must fail without +avx, got {err:?}");
            }
        }
    }
}
