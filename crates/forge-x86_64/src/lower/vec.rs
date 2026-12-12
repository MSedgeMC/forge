//! Lowering of the 128-bit vector instructions to SSE (up to SSE4.2).
//!
//! Operations SSE has no instruction for (64-bit multiplies and min/max,
//! per-lane variable shifts, 8-bit shifts and multiplies, unsigned
//! conversions, `round`, ...) are done lane by lane: the operands are
//! stored to scratch stack slots, each lane goes through the scalar
//! lowering, and the result is loaded back.

use super::*;

fn size_of(shape: VecShape) -> u8 {
    shape.lane_bits().trailing_zeros() as u8 - 3
}

type LaneOp<'a, 'op> = dyn FnMut(&mut Lower<'a>, Reg, Reg, Option<Reg>) -> R<()> + 'op;

impl<'a> Lower<'a> {
    pub(super) fn lower_vector(&mut self, inst: Inst) -> R<()> {
        if self.is_v512_inst(inst) {
            return self.lower_vector512(inst);
        }
        let f = self.f;
        let rd = self.vreg(f.first_result(inst));
        match *f.inst(inst) {
            InstData::Vconst { bits } => self.emit(MInst::VConst { rd, bits }),
            InstData::VConcat { args: [lo, hi] } => {
                if let (Some(InstData::Vconst { bits: lo_bits }), Some(InstData::Vconst { bits: hi_bits })) = (
                    f.value_inst_data(f.resolve(lo)),
                    f.value_inst_data(f.resolve(hi)),
                ) {
                    let bits = [lo_bits[0], lo_bits[1], hi_bits[0], hi_bits[1]];
                    self.consume(lo);
                    self.consume(hi);
                    self.emit(MInst::VConst256 { rd, bits });
                } else if let Some((a, a_hi, b, b_hi)) = self.halves_of_wide(lo, hi) {
                    // `vconcat(vhalf.hi a, vhalf.? b)`: one `vperm2i128`
                    // picks both halves, where extracting a high half takes
                    // a `vextracti128` of its own. It reads `a` and `b`
                    // itself: a half it leaves unused releases its own use.
                    self.c.uses[a.index()] += 1;
                    self.c.uses[b.index()] += 1;
                    self.consume(lo);
                    self.consume(hi);
                    let rn = self.reg(a);
                    let rm = self.reg(b);
                    let op = if self.c.avx2 { sse::VPERM2I128 } else { sse::PERM2F128 };
                    let imm = u8::from(a_hi) | ((2 + u8::from(b_hi)) << 4);
                    self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
                } else {
                    let lo = self.reg(lo);
                    let hi = self.reg(hi);
                    self.emit(MInst::VConcat { rd, lo, hi });
                }
            }
            InstData::VHalf { hi, arg } => {
                if self.fold_quarter(inst, hi, arg, rd)? {
                    return Ok(());
                }
                let rn = self.reg(arg);
                if hi {
                    self.emit(MInst::VHalfHi { rd, rn });
                } else {
                    self.emit(MInst::VMov { rd, rn });
                }
            }
            InstData::Splat { shape, arg } => {
                // A splat of an integer constant is a constant vector: one
                // load from the literal pool (or a zeroing idiom), which the
                // allocator recomputes where it would spill it.
                if shape.lane_ty().is_int()
                    && let Some(c) = self.iconst(arg)
                {
                    self.consume(arg);
                    let [lo, hi] = Self::lane_splat(shape, c);
                    if shape.bits() == 256 {
                        self.emit(MInst::VConst256 { rd, bits: [lo, hi, lo, hi] });
                    } else {
                        self.emit(MInst::VConst { rd, bits: [lo, hi] });
                    }
                    return Ok(());
                }
                if self.c.avx
                    && matches!(shape, VecShape::F32x4 | VecShape::F32x8 | VecShape::F64x4)
                    && let Some(mem) = self.mem_operand(arg, inst, shape.lane_ty())
                {
                    let (op, wide) = match shape {
                        VecShape::F32x4 => (sse::BROADCASTSS, false),
                        VecShape::F32x8 => (sse::BROADCASTSS, true),
                        VecShape::F64x4 => (sse::BROADCASTSD, true),
                        _ => unreachable!(),
                    };
                    self.emit(MInst::VexBroadcastMem { op, wide, rd, mem });
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.splat(shape, rd, rn);
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let rn = self.reg(arg);
                self.extract_lane(shape, lane, rd, rn);
            }
            InstData::InsertLane { shape, lane, args } => {
                // Both lanes of an f64x2 from scalars: lane 0 is its
                // scalar's register (the insert replaces the other lane).
                if shape == VecShape::F64x2
                    && lane == 1
                    && let Some(d) = self.fusable(args[0], inst)
                    && let InstData::Splat { shape: VecShape::F64x2, arg } = *f.inst(d)
                    && self.ty(arg) == Type::F64
                {
                    self.fuse(d);
                    let rn = self.reg(arg);
                    let rm = self.reg(args[1]);
                    self.emit(MInst::VAlu { op: sse::MOVLHPS, comm: false, rd, rn, rm });
                    return Ok(());
                }
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.insert_lane(shape, lane, rd, rn, rm);
            }
            InstData::VUnary { op, shape, arg } => {
                let rn = self.reg(arg);
                self.vunary(op, shape, rd, rn)?;
            }
            InstData::VBinary { op, shape, args } => {
                if let Some((x, bits)) = self.byte_rotate(inst, op, shape, args) {
                    let rn = self.reg(x);
                    self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: shape.bits() == 256 });
                    return Ok(());
                }
                // a ^ b ^ c with AVX512VL: `vpternlogq $0x96`.
                if op == BinaryOp::Bxor && self.fuse_xor3(inst, shape.bits(), args, rd) {
                    return Ok(());
                }
                if shape.bits() == 256 {
                    // Fuse `vaddpd/vsubpd(unpcklpd_256(a, b), unpckhpd_256(a, b))` -> `vhaddpd/vhsubpd(a, b)`
                    // (emitted by stdarch `_mm256_hadd_pd` / `_mm256_hsub_pd`).
                    if matches!(op, BinaryOp::Fadd | BinaryOp::Fsub)
                        && shape == VecShape::F64x4
                        && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                        && d1 != d2
                        && let (InstData::Call { callee: c1, args: a1 }, InstData::Call { callee: c2, args: a2 }) = (*f.inst(d1), *f.inst(d2))
                        && self.decls.func(c1).name == "__forge_x86_unpcklpd_256"
                        && self.decls.func(c2).name == "__forge_x86_unpckhpd_256"
                        && let ([x1, y1], [x2, y2]) = (f.list(a1), f.list(a2))
                        && f.resolve(*x1) == f.resolve(*x2)
                        && f.resolve(*y1) == f.resolve(*y2)
                    {
                        let (x1, y1, x2, y2) = (*x1, *y1, *x2, *y2);
                        self.fuse(d1);
                        self.fuse(d2);
                        let rn = self.reg(x1);
                        let rm = self.reg(y1);
                        self.consume(x2);
                        self.consume(y2);
                        let sop = if op == BinaryOp::Fadd { sse::HADDPD } else { sse::HSUBPD };
                        self.emit(MInst::VexAlu256 { op: sop, rd, rn, rm });
                        return Ok(());
                    }
                    self.lower_vbinary256(inst, op, shape, args, rd)?;
                    return Ok(());
                }
                if op == BinaryOp::Imul && shape == VecShape::I64x2 && let Some(mul) = self.widening_mul(args) {
                    let rn = self.low_dwords_reg(args[0], inst);
                    let rm = self.low_dwords_reg(args[1], inst);
                    self.emit(MInst::VAlu { op: mul, comm: true, rd, rn, rm });
                    return Ok(());
                }
                // Shifts by a constant splat.
                if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && let Some(k) = self.splat_const(args[1], shape)
                {
                    let k = (k % shape.lane_bits() as u64) as u8;
                    if k == 0 {
                        self.consume(args[1]);
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VMov { rd, rn });
                        return Ok(());
                    }
                    // `x << 1` is `x + x`, which more ports execute.
                    if op == BinaryOp::Ishl
                        && k == 1
                        && let Some(add) = Self::lane_add(shape)
                    {
                        self.consume(args[1]);
                        let rn = self.reg(args[0]);
                        self.emit(MInst::VAlu { op: add, comm: true, rd, rn, rm: rn });
                        return Ok(());
                    }
                    let grp = match shape {
                        VecShape::I16x8 => Some(sse::PSHIFTW),
                        VecShape::I32x4 => Some(sse::PSHIFTD),
                        VecShape::I64x2 if op != BinaryOp::Sshr => Some(sse::PSHIFTQ),
                        _ => None,
                    };
                    if let Some(grp) = grp {
                        let rn = self.reg(args[0]);
                        self.consume(args[1]);
                        let ext = match op {
                            BinaryOp::Ishl => 6,
                            BinaryOp::Ushr => 2,
                            _ => 4,
                        };
                        self.emit(MInst::VShiftImm { op: grp, ext, rd, rn, amt: k });
                        return Ok(());
                    }
                }
                // zip1(x, y) + zip2(x, y) = [x0 + x1, y0 + y1]: haddpd.
                if op == BinaryOp::Fadd
                    && shape == VecShape::F64x2
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (InstData::Shuffle { args: [x, y], idx: i1 }, InstData::Shuffle { args: [x2, y2], idx: i2 }) = (*f.inst(d1), *f.inst(d2))
                    && f.resolve(x) == f.resolve(x2)
                    && f.resolve(y) == f.resolve(y2)
                    && f.resolve(x) != f.resolve(y)
                    && i1.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { k } else { 8 + k })
                    && i2.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { 8 + k } else { 16 + k })
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rn = self.reg(x);
                    let rm = self.reg(y);
                    self.consume(x2);
                    self.consume(y2);
                    self.emit(MInst::VAlu { op: sse::HADDPD, comm: false, rd, rn, rm });
                    return Ok(());
                }
                // umax(x, b) - b -> psubusb (i8x16) / psubusw (i16x8): unsigned saturating subtraction.
                if op == BinaryOp::Isub
                    && matches!(shape, VecShape::I8x16 | VecShape::I16x8)
                    && let Some(d) = self.fusable(args[0], inst)
                    && let InstData::VBinary { op: BinaryOp::Umax, shape: s2, args: [x, y] } = *f.inst(d)
                    && s2 == shape
                {
                    let b_r = f.resolve(args[1]);
                    let (lhs, dup) = if f.resolve(y) == b_r {
                        (Some(x), y)
                    } else if f.resolve(x) == b_r {
                        (Some(y), x)
                    } else {
                        (None, y)
                    };
                    if let Some(lhs) = lhs {
                        self.fuse(d);
                        let rn = self.reg(lhs);
                        let rm = self.reg(args[1]);
                        self.consume(dup);
                        let op = if shape == VecShape::I8x16 { sse::PSUBUSB } else { sse::PSUBUSW };
                        self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                // a - umin(a, b) -> psubusb (i8x16) / psubusw (i16x8): unsigned saturating subtraction.
                if op == BinaryOp::Isub
                    && matches!(shape, VecShape::I8x16 | VecShape::I16x8)
                    && let Some(d) = self.fusable(args[1], inst)
                    && let InstData::VBinary { op: BinaryOp::Umin, shape: s2, args: [x, y] } = *f.inst(d)
                    && s2 == shape
                {
                    let a_r = f.resolve(args[0]);
                    let (rhs, dup) = if f.resolve(x) == a_r {
                        (Some(y), x)
                    } else if f.resolve(y) == a_r {
                        (Some(x), y)
                    } else {
                        (None, x)
                    };
                    if let Some(rhs) = rhs {
                        self.fuse(d);
                        let rn = self.reg(args[0]);
                        let rm = self.reg(rhs);
                        self.consume(dup);
                        let op = if shape == VecShape::I8x16 { sse::PSUBUSB } else { sse::PSUBUSW };
                        self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                let fp_comm = matches!(op, BinaryOp::Fadd | BinaryOp::Fmul)
                    && (self.decls.commute_float_nans
                        || self.is_known_non_nan_vec(args[0], shape)
                        || self.is_known_non_nan_vec(args[1], shape));
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.vbinary(op, shape, fp_comm, rd, rn, rm)?;
            }
            InstData::VIcmp { cc, shape, args } => {
                if shape.bits() == 256 {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    if self.c.avx2 {
                        self.vicmp256(cc, shape, rd, rn, rm);
                        return Ok(());
                    }
                    let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
                    self.emit(MInst::VHalfHi { rd: a_hi, rn });
                    self.emit(MInst::VHalfHi { rd: b_hi, rn: rm });
                    let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                    self.vicmp(cc, shape.half(), r_lo, rn, rm);
                    self.vicmp(cc, shape.half(), r_hi, a_hi, b_hi);
                    self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
                    return Ok(());
                }
                let cc = if shape == VecShape::I64x2 && args.iter().all(|&v| self.fits_u32_lanes(v)) {
                    match cc {
                        IntCC::Ult => IntCC::Slt,
                        IntCC::Ule => IntCC::Sle,
                        IntCC::Ugt => IntCC::Sgt,
                        IntCC::Uge => {
                            if let Some(bound) = self.splat_const(args[1], shape).filter(|&n| n != 0) {
                                self.consume(args[1]);
                                let rn = self.reg(args[0]);
                                let rm = self.vconst(Self::lane_splat(shape, bound - 1));
                                self.vicmp(IntCC::Sgt, shape, rd, rn, rm);
                                return Ok(());
                            }
                            IntCC::Sge
                        }
                        _ => cc,
                    }
                } else {
                    cc
                };
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                self.vicmp(cc, shape, rd, rn, rm);
            }
            InstData::VFcmp { cc, shape, args } => {
                let ra = self.reg(args[0]);
                let rb = self.reg(args[1]);
                if shape.bits() == 256 {
                    self.vfcmp256(cc, shape, rd, ra, rb);
                    return Ok(());
                }
                self.vfcmp128(cc, shape, rd, ra, rb);
            }
            InstData::VSelect { args } => {
                if self.ty(args[0]) == Type::V256 {
                    self.lower_vselect256(inst, args, rd);
                } else {
                    let m = self.reg(args[0]);
                    let a = self.reg(args[1]);
                    let b = self.reg(args[2]);
                    self.vselect(rd, m, a, b);
                }
            }
            InstData::Shuffle { args, idx } => {
                if self.widens_low_dwords(args, idx) {
                    self.consume(args[1]);
                    self.widen_low_dwords(rd, args[0], inst);
                    return Ok(());
                }
                let same = f.resolve(args[0]) == f.resolve(args[1]);
                // PSHUFD selects any four intact dwords from a single input.
                let source = usize::from(idx[0] >= 16);
                if (same || idx.iter().all(|&i| usize::from(i >= 16) == source))
                    && (0..16).all(|i| idx[i & !3] % 4 == 0 && idx[i] == idx[i & !3] + (i & 3) as u8)
                {
                    self.consume(args[1 - source]);
                    let rn = self.reg(args[source]);
                    let imm = (0..4).fold(0, |k, i| k | ((idx[i * 4] / 4) & 3) << (2 * i));
                    if imm == 0xe4 {
                        self.emit(MInst::VMov { rd, rn });
                    } else {
                        self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm });
                    }
                    return Ok(());
                }
                let a = self.reg(args[0]);
                let b = self.reg(args[1]);
                // The low (or high) 64-bit lane of each input.
                if (0..16).all(|i| idx[i] == idx[i & 8] + (i as u8 & 7)) && idx[0] % 8 == 0 && idx[8] % 8 == 0 {
                    let (l0, l1) = (idx[0] / 8, idx[8] / 8);
                    if l0 & 1 == l1 & 1 {
                        let op = if l0 & 1 == 0 { sse::PUNPCKLQDQ } else { sse::PUNPCKHQDQ };
                        let (rn, rm) = if l0 < 2 { (a, b) } else { (b, a) };
                        self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                // PALIGNR: concatenate (hi:lo) and shift right by k bytes (1..=15).
                let k0 = idx[0];
                if (1..16).contains(&k0) && (0..16).all(|i| idx[i] == k0 + i as u8) {
                    self.emit(MInst::VAluImm { op: sse::PALIGNR, rd, rn: b, rm: a, imm: k0 });
                    return Ok(());
                }
                if (17..32).contains(&k0) && (0..16).all(|i| idx[i] == (k0 + i as u8) & 31) {
                    self.emit(MInst::VAluImm { op: sse::PALIGNR, rd, rn: a, rm: b, imm: k0 - 16 });
                    return Ok(());
                }
                if same {
                    let k = k0 & 15;
                    if (1..16).contains(&k) && (0..16).all(|i| (idx[i] & 15) == ((k + i as u8) & 15)) {
                        self.emit(MInst::VAluImm { op: sse::PALIGNR, rd, rn: a, rm: a, imm: k });
                        return Ok(());
                    }
                }
                let mut ma = [0x80u8; 16];
                let mut mb = [0x80u8; 16];
                for i in 0..16 {
                    if idx[i] < 16 || same {
                        ma[i] = idx[i] & 15;
                    } else {
                        mb[i] = idx[i] - 16;
                    }
                }
                let bits = |m: [u8; 16]| [u64::from_le_bytes(m[..8].try_into().unwrap()), u64::from_le_bytes(m[8..].try_into().unwrap())];
                let uses_a = ma.iter().any(|&x| x < 16);
                let uses_b = mb.iter().any(|&x| x < 16);
                let ta = if uses_a || !uses_b {
                    let c = self.new_vec();
                    self.emit(MInst::VConst { rd: c, bits: bits(ma) });
                    let t = if uses_b { self.new_vec() } else { rd };
                    self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn: a, rm: c });
                    Some(t)
                } else {
                    None
                };
                if uses_b {
                    let c = self.new_vec();
                    self.emit(MInst::VConst { rd: c, bits: bits(mb) });
                    match ta {
                        Some(ta) => {
                            let t = self.new_vec();
                            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn: b, rm: c });
                            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: ta, rm: t });
                        }
                        None => self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn: b, rm: c }),
                    }
                }
            }
            InstData::VBitmask { shape, arg } => {
                if self.fuse_blend_bitmask(shape, arg, inst, rd) {
                    return Ok(());
                }
                if shape.bits() == 256 {
                    match shape {
                        VecShape::I8x32 if self.c.avx2 => {
                            let rn = self.byte_mask_reg_256(arg, inst);
                            self.emit(MInst::VexMovmsk256 { op: sse::PMOVMSKB, rd, rn });
                            return Ok(());
                        }
                        VecShape::I32x8 | VecShape::F32x8 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VexMovmsk256 { op: sse::MOVMSKPS, rd, rn });
                            return Ok(());
                        }
                        VecShape::I64x4 | VecShape::F64x4 => {
                            let rn = self.reg(arg);
                            self.emit(MInst::VexMovmsk256 { op: sse::MOVMSKPD, rd, rn });
                            return Ok(());
                        }
                        _ => {}
                    }
                    let rn = self.reg(arg);
                    let half = shape.half();
                    let hi = self.new_vec();
                    self.emit(MInst::VHalfHi { rd: hi, rn });
                    let (mlo, mhi, mhi_shifted) = (self.new_int(), self.new_int(), self.new_int());
                    self.vbitmask128(half, mlo, rn);
                    self.vbitmask128(half, mhi, hi);
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, rd: mhi_shifted, rn: mhi, amt: half.lanes() as u8 });
                    self.emit(MInst::Alu { op: AluOp::Or, sz: Sz::L, flags: false, rd, rn: mlo, rm: mhi_shifted });
                    return Ok(());
                }
                let rn = if shape == VecShape::I8x16 { self.byte_mask_reg(arg, inst) } else { self.reg(arg) };
                self.vbitmask128(shape, rd, rn);
            }
            InstData::VReduce { op, shape, arg } => {
                // Fold the lanes in order with the scalar operation.
                let rn = self.reg(arg);
                let lt = shape.lane_ty();
                let mut acc = self.new_vreg(class_of(lt));
                self.extract_lane(shape, 0, acc, rn);
                for lane in 1..shape.lanes() {
                    let x = self.new_vreg(class_of(lt));
                    self.extract_lane(shape, lane as u8, x, rn);
                    let r = if lane + 1 == shape.lanes() { rd } else { self.new_vreg(class_of(lt)) };
                    self.binary_rrr(op, lt, r, acc, x)?;
                    acc = r;
                }
            }
            _ => return unsupported("vector instruction"),
        }
        Ok(())
    }

    /// A rotation of every lane by whole bytes is one `pshufb` (BLAKE3's
    /// `rot16` and `rot8`): the shifts of `(x << k) | (x >> (bits - k))`,
    /// also joined by `^` or `+` (their bits are apart). Fuses the shifts
    /// and returns `x` with the shuffle control of a 128-bit lane. A
    /// 256-bit rotation needs AVX2.
    fn byte_rotate(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2]) -> Option<(Value, [u64; 2])> {
        let f = self.f;
        if !matches!(op, BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd) || (shape.bits() == 256 && !self.c.avx2) {
            return None;
        }
        let (d0, d1) = (self.fusable(args[0], inst)?, self.fusable(args[1], inst)?);
        let (InstData::VBinary { op: o0, shape: lanes, args: a0 }, InstData::VBinary { op: o1, shape: s1, args: a1 }) = (*f.inst(d0), *f.inst(d1)) else {
            return None;
        };
        let (shl, shr) = match (o0, o1) {
            (BinaryOp::Ishl, BinaryOp::Ushr) => (a0, a1),
            (BinaryOp::Ushr, BinaryOp::Ishl) => (a1, a0),
            _ => return None,
        };
        if d0 == d1 || lanes != s1 || lanes.bits() != shape.bits() || lanes.is_float() || f.resolve(shl[0]) != f.resolve(shr[0]) {
            return None;
        }
        let count = |v: Value| if lanes.bits() == 256 { self.splat_const_256(v, lanes) } else { self.splat_const(v, lanes) };
        let (left, right) = (count(shl[1])?, count(shr[1])?);
        if left == 0 || right == 0 || left % 8 != 0 || left + right != u64::from(lanes.lane_bits()) {
            return None;
        }
        self.fuse(d0);
        self.fuse(d1);
        self.consume(shl[1]);
        self.consume(shr[0]);
        self.consume(shr[1]);
        // Byte `i` of a lane comes from byte `i - left / 8` of it.
        let (lane, by) = ((lanes.lane_bits() / 8) as usize, (left / 8) as usize);
        let mut m = [0u8; 16];
        for (i, b) in m.iter_mut().enumerate() {
            *b = (i - i % lane + (i % lane + lane - by) % lane) as u8;
        }
        Some((shl[0], [u64::from_le_bytes(m[..8].try_into().unwrap()), u64::from_le_bytes(m[8..].try_into().unwrap())]))
    }

    fn widens_low_dwords(&self, args: [Value; 2], idx: [u8; 16]) -> bool {
        idx == VecShape::WIDEN_LOW_U32 && self.splat_const(args[1], VecShape::I64x2) == Some(0)
    }

    /// Whether every 64-bit lane of `v` (a `v128` or a `v256`) is known to
    /// be in `0..=u32::MAX`.
    fn fits_u32_lanes(&self, v: Value) -> bool {
        self.lanes_fit(v, false, 4)
    }

    /// Whether every 64-bit lane of `v` (a `v128` or a `v256`) is known to
    /// be a sign-extended `i32`.
    fn fits_i32_lanes(&self, v: Value) -> bool {
        self.lanes_fit(v, true, 4)
    }

    fn lanes_fit(&self, v: Value, signed: bool, depth: u8) -> bool {
        let fits = |q: u64| if signed { i32::try_from(q as i64).is_ok() } else { q <= u64::from(u32::MAX) };
        if self.const_qwords(v).is_some_and(|q| q.iter().all(|&q| fits(q))) {
            return true;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let Some(&d) = self.f.value_inst_data(self.f.resolve(v)) else { return false };
        match d {
            InstData::Shuffle { args, idx } => !signed && self.widens_low_dwords(args, idx),
            InstData::Splat { shape: VecShape::I64x2 | VecShape::I64x4, arg } => {
                let ext = if signed { UnaryOp::Sext } else { UnaryOp::Uext };
                matches!(self.f.value_inst_data(self.f.resolve(arg)), Some(InstData::Unary { op, arg, .. }) if *op == ext && self.ty(*arg).bits() <= 32)
            }
            // A bit clear in either operand is clear in the result.
            InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } => {
                !signed && (self.lanes_fit(a, false, depth) || self.lanes_fit(b, false, depth))
            }
            InstData::VBinary { op: op @ (BinaryOp::Ushr | BinaryOp::Sshr), shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [_, n] } => {
                // A logical shift by 32 leaves 32 bits, which are a
                // non-negative `i32` only from 33 on.
                let least = match (op, signed) {
                    (BinaryOp::Ushr, false) | (BinaryOp::Sshr, true) => 32,
                    (BinaryOp::Ushr, true) => 33,
                    _ => return false,
                };
                self.splat_const_of(n, shape).is_some_and(|n| n % 64 >= least)
            }
            InstData::VConcat { args: [lo, hi] } => self.lanes_fit(lo, signed, depth) && self.lanes_fit(hi, signed, depth),
            InstData::Call { callee, .. } => {
                self.decls.func(callee).name == if signed { "__forge_x86_vpmovsxdq_256" } else { "__forge_x86_vpmovzxdq_256" }
            }
            _ => false,
        }
    }

    /// The 64-bit words of a constant vector: two of a `v128`, four of a `v256`.
    fn const_qwords(&self, v: Value) -> Option<SmallVec<[u64; 4]>> {
        let half = |h: Value| match *self.f.value_inst_data(self.f.resolve(h))? {
            InstData::Vconst { bits } => Some(bits),
            InstData::Splat { shape, arg } if shape.bits() == 128 => Some(Self::lane_splat(shape, self.iconst(arg)?)),
            _ => None,
        };
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape, arg } if shape.bits() == 256 => Some(SmallVec::from_elem(Self::lane_splat(shape, self.iconst(arg)?)[0], 4)),
            InstData::VConcat { args: [lo, hi] } => {
                let (lo, hi) = (half(lo)?, half(hi)?);
                Some(SmallVec::from_slice(&[lo[0], lo[1], hi[0], hi[1]]))
            }
            _ => half(v).map(|bits| SmallVec::from_slice(&bits)),
        }
    }

    fn splat_const_of(&self, v: Value, shape: VecShape) -> Option<u64> {
        if shape.bits() == 256 { self.splat_const_256(v, shape) } else { self.splat_const(v, shape) }
    }

    /// `pmuludq` or `pmuldq` when it computes the 64-bit lane product of
    /// `args`: each multiplies the low 32 bits of every lane, zero- or
    /// sign-extended, to 64 bits, which is the whole product of lanes that
    /// already are such an extension.
    fn widening_mul(&self, args: [Value; 2]) -> Option<SseOp> {
        if args.iter().all(|&v| self.fits_u32_lanes(v)) {
            Some(sse::PMULUDQ)
        } else if args.iter().all(|&v| self.fits_i32_lanes(v)) {
            Some(sse::PMULDQ)
        } else {
            None
        }
    }

    /// The values and dwords that dword `k` of `v` is a copy of, from `v`
    /// itself on, looking through the instructions of `block` that only
    /// move or keep it.
    fn dword_sources(&self, mut v: Value, mut k: u8, block: u32) -> SmallVec<[(Value, u8); 8]> {
        let mut sources = SmallVec::new();
        for _ in 0..8 {
            v = self.f.resolve(v);
            sources.push((v, k));
            let Some(d) = self.f.value_inst(v) else { break };
            if self.c.inst_block[d.index()] != block {
                break;
            }
            match *self.f.inst(d) {
                InstData::Shuffle { args, idx } => {
                    let from = &idx[4 * k as usize..][..4];
                    if from[0] % 4 != 0 || from[0] >= 32 || !(1..4).all(|n| from[n] == from[0] + n as u8) {
                        break;
                    }
                    (v, k) = (args[usize::from(from[0] / 16)], from[0] % 16 / 4);
                }
                InstData::VHalf { hi, arg } => (v, k) = (arg, k + 4 * u8::from(hi)),
                InstData::VConcat { args: [lo, hi] } => (v, k) = if k < 4 { (lo, k) } else { (hi, k - 4) },
                InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } => {
                    let keeps = |m: Value| self.const_qwords(m).is_some_and(|q| (q[usize::from(k / 2)] >> (32 * (k % 2))) as u32 == u32::MAX);
                    v = if keeps(b) {
                        a
                    } else if keeps(a) {
                        b
                    } else {
                        break;
                    };
                }
                // The low half of a lane shifted right by 32 is its high half.
                InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [x, n] }
                    if k % 2 == 0 && self.splat_const_of(n, shape).is_some_and(|n| n % 64 == 32) =>
                {
                    (v, k) = (x, k + 1);
                }
                InstData::Call { callee, args }
                    if k % 2 == 0 && matches!(&*self.decls.func(callee).name, "__forge_x86_vpmovsxdq_256" | "__forge_x86_vpmovzxdq_256") =>
                {
                    (v, k) = (self.f.list(args)[0], k / 2);
                }
                _ => break,
            }
        }
        sources
    }

    /// A register with the low 32 bits of every 64-bit lane of `v`, which
    /// is all `pmuludq` and `pmuldq` read of an operand: the masks, shifts
    /// and extensions that only clear or sign-fill the high halves are
    /// skipped (`_mm_mul_epu32` masks both operands with `0xffff_ffff`).
    fn low_dwords_reg(&mut self, v: Value, user: Inst) -> Reg {
        let v = self.f.resolve(v);
        let block = self.c.inst_block[user.index()];
        let lanes = if self.ty(v) == Type::V256 { 4 } else { 2 };
        let sources: SmallVec<[_; 4]> = (0..lanes).map(|i| self.dword_sources(v, 2 * i, block)).collect();
        // The furthest value with every one of them in the same lane.
        let src = sources[0].iter().rev().map(|&(src, _)| src).find(|&src| {
            src != v && self.ty(src) == self.ty(v) && (0..lanes).all(|i| sources[usize::from(i)].contains(&(src, 2 * i)))
        });
        if let Some(src) = src {
            self.c.uses[src.index()] += 1;
            self.drop_use(v, user);
            return self.reg(src);
        }
        // The high halves, when no value has them as low halves: a logical
        // shift moves them there (64-bit arithmetic shifts go lane by lane).
        if let Some(d) = self.fusable(v, user)
            && let InstData::VBinary { op: BinaryOp::Sshr, shape: shape @ (VecShape::I64x2 | VecShape::I64x4), args: [x, n] } = *self.f.inst(d)
            && self.splat_const_of(n, shape).is_some_and(|n| n % 64 == 32)
        {
            self.fuse(d);
            self.consume(n);
            let rn = self.reg(x);
            let rd = self.new_vec();
            if shape.bits() == 256 {
                self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
            } else {
                self.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, rd, rn, amt: 32 });
            }
            return rd;
        }
        self.reg(v)
    }

    /// Removes the use `user` has of `v`, for an operand lowered another way.
    fn drop_use(&mut self, v: Value, user: Inst) {
        let Some(d) = self.fusable(v, user) else { return self.consume(v) };
        self.fuse(d);
        let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
        self.f.for_each_arg(d, |v| ops.push(v));
        for v in ops {
            self.consume(v);
        }
    }

    fn widen_low_dwords(&mut self, rd: Reg, src: Value, inst: Inst) {
        if let Some(splat) = self.fusable(src, inst)
            && let InstData::Splat { shape: VecShape::I64x2, arg } = *self.f.inst(splat)
        {
            let load = self.fusable(arg, inst);
            let preceding = &self.f.block_insts(Block(self.cur_block))[..self.cur_pos];
            if let Some(load) = load
                && preceding.iter().rev().take_while(|&&i| i != load).all(|&i| {
                    let d = self.f.inst(i);
                    d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))
                })
                && let Some(mem) = self.mem_operand(arg, inst, Type::I64)
            {
                self.fuse(splat);
                self.emit(MInst::Load { op: LoadOp::Z32x2, rd, mem });
                return;
            }
            self.fuse(splat);
            let scalar = self.reg(arg);
            let packed = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: packed, rn: scalar });
            self.emit(MInst::VUn { op: sse::PMOVZXDQ, rd, rn: packed });
            return;
        }
        let rn = self.reg(src);
        self.emit(MInst::VUn { op: sse::PMOVZXDQ, rd, rn });
    }

    /// The byte sign mask of a comparison against zero is already in the input.
    pub(super) fn byte_mask_reg(&mut self, arg: Value, user: Inst) -> Reg {
        if let Some(i) = self.fusable(arg, user)
            && let InstData::VIcmp { cc, shape: VecShape::I8x16, args: [a, b] } = *self.f.inst(i)
        {
            let pair = match cc {
                IntCC::Slt => Some((a, b)),
                IntCC::Sgt => Some((b, a)),
                _ => None,
            };
            if let Some((v, z)) = pair && self.splat_const(z, VecShape::I8x16) == Some(0) {
                self.fuse(i);
                self.consume(z);
                return self.reg(v);
            }
        }
        self.reg(arg)
    }

    /// The constant every lane of `v` holds when read as `shape`, if it is
    /// a constant splat there. A `splat` of another shape is one only if
    /// its lanes repeat at the width of `shape` too (`splat.i32x4
    /// 0x80003` is not a splat of i16 lanes).
    fn splat_const(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits = match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
            InstData::Vconst { bits } => bits,
            _ => return None,
        };
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// The byte sign mask of a 256-bit comparison against zero is already in the input.
    fn byte_mask_reg_256(&mut self, arg: Value, user: Inst) -> Reg {
        if let Some(i) = self.fusable(arg, user)
            && let InstData::VIcmp { cc, shape: VecShape::I8x32, args: [a, b] } = *self.f.inst(i)
        {
            let pair = match cc {
                IntCC::Slt => Some((a, b)),
                IntCC::Sgt => Some((b, a)),
                _ => None,
            };
            if let Some((v, z)) = pair && self.splat_const_256(z, VecShape::I8x32) == Some(0) {
                self.fuse(i);
                self.consume(z);
                return self.reg(v);
            }
        }
        self.reg(arg)
    }

    /// The constant every lane of `v` (a `v256`) holds when read as `shape`,
    /// if it is a constant splat across all 256 bits.
    fn splat_const_256(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits: [u64; 4] = match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape: s, arg } => {
                let half = Self::lane_splat(s, self.iconst(arg)?);
                [half[0], half[1], half[0], half[1]]
            }
            InstData::VConcat { args: [lo, hi] } => {
                let lb = match *self.f.value_inst_data(self.f.resolve(lo))? {
                    InstData::Vconst { bits } => bits,
                    InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
                    _ => return None,
                };
                let hb = match *self.f.value_inst_data(self.f.resolve(hi))? {
                    InstData::Vconst { bits } => bits,
                    InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
                    _ => return None,
                };
                [lb[0], lb[1], hb[0], hb[1]]
            }
            _ => return None,
        };
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// If `v` is a fusable `~x` (`VUnary(Bnot, x)` or `VBinary(Bxor, x, all_ones)`),
    /// fuses it and returns `Some(x)`.
    fn fuse_bnot_256(&mut self, v: Value, shape: VecShape, user: Inst) -> Option<Value> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => {
                self.fuse(d);
                Some(arg)
            }
            InstData::VBinary { op: BinaryOp::Bxor, args: [a, b], .. } => {
                let all = shape.lane_ty().mask();
                if self.splat_const_256(b, shape) == Some(all) {
                    self.fuse(d);
                    self.consume(b);
                    Some(a)
                } else if self.splat_const_256(a, shape) == Some(all) {
                    self.fuse(d);
                    self.consume(a);
                    Some(b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn splat(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        if shape.bits() == 256 {
            if self.c.avx2 {
                match shape {
                    VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8 | VecShape::I64x4 => {
                        let (sz, op) = match shape {
                            VecShape::I8x32 => (Sz::L, sse::VPBROADCASTB),
                            VecShape::I16x16 => (Sz::L, sse::VPBROADCASTW),
                            VecShape::I32x8 => (Sz::L, sse::VPBROADCASTD),
                            VecShape::I64x4 => (Sz::Q, sse::VPBROADCASTQ),
                            _ => unreachable!(),
                        };
                        let t = self.new_vec();
                        self.emit(MInst::GprToXmm { sz, rd: t, rn });
                        self.emit(MInst::VexUn256 { op, rd, rn: t });
                        return;
                    }
                    VecShape::F32x8 => {
                        self.emit(MInst::VexUn256 { op: sse::BROADCASTSS, rd, rn });
                        return;
                    }
                    VecShape::F64x4 => {
                        self.emit(MInst::VexUn256 { op: sse::BROADCASTSD, rd, rn });
                        return;
                    }
                    _ => {}
                }
            }
            let half = self.new_vec();
            self.splat(shape.half(), half, rn);
            self.emit(MInst::VConcat { rd, lo: half, hi: half });
            return;
        }
        match shape {
            VecShape::I8x16 => {
                let (t, z) = (self.new_vec(), self.new_vec());
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VConst { rd: z, bits: [0, 0] });
                self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn: t, rm: z });
            }
            VecShape::I16x8 => {
                let (t, u) = (self.new_vec(), self.new_vec());
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFLW, rd: u, rn: t, imm: 0 });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: u, imm: 0 });
            }
            VecShape::I32x4 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0 });
            }
            VecShape::I64x2 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0x44 });
            }
            VecShape::F32x4 => self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0 }),
            VecShape::F64x2 => self.emit(MInst::VUn { op: sse::MOVDDUP, rd, rn }),
            _ => unreachable!("handled above"),
        }
    }

    /// `rd` (scalar of the lane type) = lane `lane` of the vector `rn`.
    pub(super) fn extract_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg) {
        if shape.bits() == 256 {
            let half = shape.half();
            let half_lanes = half.lanes() as u8;
            if lane < half_lanes {
                self.extract_lane(half, lane, rd, rn);
            } else {
                let hi = self.new_vec();
                self.emit(MInst::VHalfHi { rd: hi, rn });
                self.extract_lane(half, lane - half_lanes, rd, hi);
            }
            return;
        }
        match shape {
            VecShape::F32x4 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: lane });
                }
            }
            VecShape::F64x2 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VExtrHiF64 { rd, rn });
                }
            }
            _ => self.emit(MInst::VExtr { size: size_of(shape), rd, rn, lane }),
        }
    }

    pub(super) fn insert_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg, rm: Reg) {
        if shape.bits() == 256 {
            let half = shape.half();
            let half_lanes = half.lanes() as u8;
            let hi = self.new_vec();
            self.emit(MInst::VHalfHi { rd: hi, rn });
            if lane < half_lanes {
                let new_lo = self.new_vec();
                self.insert_lane(half, lane, new_lo, rn, rm);
                self.emit(MInst::VConcat { rd, lo: new_lo, hi });
            } else {
                let new_hi = self.new_vec();
                self.insert_lane(half, lane - half_lanes, new_hi, hi, rm);
                self.emit(MInst::VConcat { rd, lo: rn, hi: new_hi });
            }
            return;
        }
        match shape {
            VecShape::F32x4 => self.emit(MInst::VAluImm { op: sse::INSERTPS, rd, rn, rm, imm: lane << 4 }),
            VecShape::F64x2 => {
                let op = if lane == 0 { sse::MOVSD } else { sse::MOVLHPS };
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            _ => self.emit(MInst::VInsr { size: size_of(shape), rd, rn, rm, lane }),
        }
    }

    fn vfcmp128(&mut self, cc: FloatCC, shape: VecShape, rd: Reg, ra: Reg, rb: Reg) {
        let op = if shape == VecShape::F32x4 { sse::CMPPS } else { sse::CMPPD };
        let (rn, rm, imm) = match cc {
            FloatCC::Eq => (ra, rb, 0),
            FloatCC::Lt => (ra, rb, 1),
            FloatCC::Le => (ra, rb, 2),
            FloatCC::Uno => (ra, rb, 3),
            FloatCC::Ne => (ra, rb, 4),
            FloatCC::Ord => (ra, rb, 7),
            FloatCC::Gt => (rb, ra, 1),
            FloatCC::Ge => (rb, ra, 2),
        };
        self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
    }

    pub(super) fn vfcmp256(&mut self, cc: FloatCC, shape: VecShape, rd: Reg, ra: Reg, rb: Reg) {
        let op = if shape == VecShape::F32x8 { sse::CMPPS } else { sse::CMPPD };
        let (rn, rm, imm) = match cc {
            FloatCC::Eq => (ra, rb, 0),
            FloatCC::Lt => (ra, rb, 1),
            FloatCC::Le => (ra, rb, 2),
            FloatCC::Uno => (ra, rb, 3),
            FloatCC::Ne => (ra, rb, 4),
            FloatCC::Ord => (ra, rb, 7),
            FloatCC::Gt => (rb, ra, 1),
            FloatCC::Ge => (rb, ra, 2),
        };
        self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
    }

    pub(super) fn vbitmask128(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        match shape {
            VecShape::I8x16 => self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn }),
            VecShape::I32x4 | VecShape::F32x4 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPS, rd, rn }),
            VecShape::I64x2 | VecShape::F64x2 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPD, rd, rn }),
            VecShape::I16x8 => {
                // The high byte of every lane to the low 8 bytes, the rest zero.
                let c = self.vconst([0x0F0D_0B09_0705_0301, 0x8080_8080_8080_8080]);
                let t = self.new_vec();
                self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn, rm: c });
                self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn: t });
            }
            _ => unreachable!("128-bit shape expected"),
        }
    }

    /// rd = (m & a) | (!m & b)
    fn vselect(&mut self, rd: Reg, m: Reg, a: Reg, b: Reg) {
        let (t1, t2) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: t1, rn: a, rm: m });
        self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: t2, rn: m, rm: b });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: t1, rm: t2 });
    }

    /// `lo` and `hi` as halves of 256-bit values, `(a, a_hi, b, b_hi)`,
    /// when at least one is a high half.
    fn halves_of_wide(&self, lo: Value, hi: Value) -> Option<(Value, bool, Value, bool)> {
        let half = |v: Value| match self.f.value_inst_data(self.f.resolve(v)) {
            Some(&InstData::VHalf { hi, arg }) if self.f.value_type(arg) == Type::V256 => Some((self.f.resolve(arg), hi)),
            _ => None,
        };
        let ((a, a_hi), (b, b_hi)) = (half(lo)?, half(hi)?);
        (a_hi || b_hi).then_some((a, a_hi, b, b_hi))
    }

    fn vconst(&mut self, bits: [u64; 2]) -> Reg {
        let c = self.new_vec();
        self.emit(MInst::VConst { rd: c, bits });
        c
    }

    fn vnot(&mut self, rd: Reg, rn: Reg) {
        let ones = self.vconst([u64::MAX, u64::MAX]);
        self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd, rn, rm: ones });
    }

    /// The add of `shape`'s lanes, for the integer lane widths x86 shifts:
    /// `x << 1` is `x + x`.
    fn lane_add(shape: VecShape) -> Option<SseOp> {
        match shape.lane_bits() {
            _ if shape.is_float() => None,
            16 => Some(sse::PADDW),
            32 => Some(sse::PADDD),
            64 => Some(sse::PADDQ),
            _ => None,
        }
    }

    /// The same 64-bit pattern in both halves, built from a lane pattern.
    pub(super) fn lane_splat(shape: VecShape, lane: u64) -> [u64; 2] {
        let lb = shape.lane_bits();
        let mut v = 0u64;
        let mut i = 0;
        while i < 64 {
            v |= (lane & shape.lane_ty().mask()) << i;
            i += lb;
        }
        [v, v]
    }

    fn vicmp(&mut self, cc: IntCC, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) {
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            // Unsigned: flip the sign bits, then compare signed.
            let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: x, rn: a, rm: sign });
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: y, rn: b, rm: sign });
            (a, b) = (x, y);
        }
        // (operands, negate)
        let (x, y, op, neg) = match cc {
            IntCC::Eq => (a, b, eq, false),
            IntCC::Ne => (a, b, eq, true),
            IntCC::Sgt | IntCC::Ugt => (a, b, gt, false),
            IntCC::Slt | IntCC::Ult => (b, a, gt, false),
            IntCC::Sle | IntCC::Ule => (a, b, gt, true),
            IntCC::Sge | IntCC::Uge => (b, a, gt, true),
        };
        if neg {
            let t = self.new_vec();
            self.emit(MInst::VAlu { op, comm: op == eq, rd: t, rn: x, rm: y });
            self.vnot(rd, t);
        } else {
            self.emit(MInst::VAlu { op, comm: op == eq, rd, rn: x, rm: y });
        }
    }

    fn vconst256(&mut self, bits: [u64; 4]) -> Reg {
        let c = self.new_vec();
        self.emit(MInst::VConst256 { rd: c, bits });
        c
    }

    fn lane_splat256(shape: VecShape, lane: u64) -> [u64; 4] {
        let h = Self::lane_splat(shape, lane);
        [h[0], h[1], h[0], h[1]]
    }

    pub(super) fn vicmp256(&mut self, cc: IntCC, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) {
        debug_assert!(self.c.avx2 && shape.bits() == 256);
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            let sign = self.vconst256(Self::lane_splat256(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: x, rn: a, rm: sign });
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd: y, rn: b, rm: sign });
            (a, b) = (x, y);
        }
        let (x, y, op, neg) = match cc {
            IntCC::Eq => (a, b, eq, false),
            IntCC::Ne => (a, b, eq, true),
            IntCC::Sgt | IntCC::Ugt => (a, b, gt, false),
            IntCC::Slt | IntCC::Ult => (b, a, gt, false),
            IntCC::Sle | IntCC::Ule => (a, b, gt, true),
            IntCC::Sge | IntCC::Uge => (b, a, gt, true),
        };
        if neg {
            let t = self.new_vec();
            self.emit(MInst::VexAlu256 { op, rd: t, rn: x, rm: y });
            let ones = self.vconst256([u64::MAX; 4]);
            self.emit(MInst::VexAlu256 { op: sse::PXOR, rd, rn: t, rm: ones });
        } else {
            self.emit(MInst::VexAlu256 { op, rd, rn: x, rm: y });
        }
    }

    fn lower_vselect256(&mut self, inst: Inst, args: [Value; 3], rd: Reg) {
        let [m_val, a_val, b_val] = args;
        if self.c.avx2 {
            // 1. Fuse `vselect(vicmp(..), a, b)` into `vpabs*`, `vpmin*`/`vpmax*`, or `vpblendvb`.
            if let Some(cmp_i) = self.fusable(m_val, inst)
                && let InstData::VIcmp { cc, shape, args: [x, y] } = *self.f.inst(cmp_i)
                && shape.bits() == 256
            {
                let (ar, br) = (self.f.resolve(a_val), self.f.resolve(b_val));
                let (xr, yr) = (self.f.resolve(x), self.f.resolve(y));
                // vpabsb/w/d: select(v < 0, -v, v) or select(0 > v, -v, v)
                if matches!(shape, VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8) {
                    let sign_pair = match cc {
                        IntCC::Slt if self.splat_const_256(y, shape) == Some(0) => Some((x, y)),
                        IntCC::Sgt if self.splat_const_256(x, shape) == Some(0) => Some((y, x)),
                        _ => None,
                    };
                    if let Some((v, z)) = sign_pair
                        && self.f.resolve(v) == br
                        && let Some(neg_i) = self.fusable(a_val, inst)
                        && let InstData::VUnary { op: UnaryOp::Ineg, shape: ns, arg: nv } = *self.f.inst(neg_i)
                        && ns == shape
                        && self.f.resolve(nv) == br
                    {
                        self.fuse(cmp_i);
                        self.fuse(neg_i);
                        self.consume(z);
                        self.consume(v);
                        self.consume(nv);
                        let rn = self.reg(b_val);
                        let op = match shape {
                            VecShape::I8x32 => sse::PABSB,
                            VecShape::I16x16 => sse::PABSW,
                            _ => sse::PABSD,
                        };
                        self.emit(MInst::VexUn256 { op, rd, rn });
                        return;
                    }
                }
                // vpmin*/vpmax*: select(x < y, x, y) etc. on i8x32 / i16x16 / i32x8
                if matches!(shape, VecShape::I8x32 | VecShape::I16x16 | VecShape::I32x8) {
                    let matched = if (ar, br) == (xr, yr) {
                        Some(false)
                    } else if (ar, br) == (yr, xr) {
                        Some(true)
                    } else {
                        None
                    };
                    if let Some(swapped) = matched {
                        let s = size_of(shape) as usize;
                        let op = match (cc, swapped) {
                            (IntCC::Slt | IntCC::Sle, false) | (IntCC::Sgt | IntCC::Sge, true) => {
                                Some([sse::PMINSB, sse::PMINSW, sse::PMINSD][s])
                            }
                            (IntCC::Sgt | IntCC::Sge, false) | (IntCC::Slt | IntCC::Sle, true) => {
                                Some([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s])
                            }
                            (IntCC::Ult | IntCC::Ule, false) | (IntCC::Ugt | IntCC::Uge, true) => {
                                Some([sse::PMINUB, sse::PMINUW, sse::PMINUD][s])
                            }
                            (IntCC::Ugt | IntCC::Uge, false) | (IntCC::Ult | IntCC::Ule, true) => {
                                Some([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s])
                            }
                            _ => None,
                        };
                        if let Some(op) = op {
                            self.fuse(cmp_i);
                            self.consume(x);
                            self.consume(y);
                            let rn = self.reg(a_val);
                            let rm = self.reg(b_val);
                            self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                            return;
                        }
                    }
                }
                // _mm256_blendv_epi8: select(mask <s 0, b, a) -> vpblendvb rd, a, b, mask
                if shape == VecShape::I8x32 {
                    let sign_pair = match cc {
                        IntCC::Slt if self.splat_const_256(y, VecShape::I8x32) == Some(0) => Some((x, y)),
                        IntCC::Sgt if self.splat_const_256(x, VecShape::I8x32) == Some(0) => Some((y, x)),
                        _ => None,
                    };
                    if let Some((mask_src, z)) = sign_pair {
                        self.fuse(cmp_i);
                        self.consume(z);
                        let mask = self.reg(mask_src);
                        let a = self.reg(a_val);
                        let b = self.reg(b_val);
                        self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn: b, rm: a, mask });
                        return;
                    }
                }
            }
            // Any VIcmp produces all-0s/all-1s per lane, so byte bit 7 equals every bit.
            if matches!(self.f.value_inst_data(self.f.resolve(m_val)), Some(InstData::VIcmp { .. })) {
                let m = self.reg(m_val);
                let a = self.reg(a_val);
                let b = self.reg(b_val);
                self.emit(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd, rn: b, rm: a, mask: m });
                return;
            }
        }
        let m = self.reg(m_val);
        let a = self.reg(a_val);
        let b = self.reg(b_val);
        let (t1, t2) = (self.new_vec(), self.new_vec());
        let (and_op, andn_op, or_op) = if self.c.avx2 {
            (sse::PAND, sse::PANDN, sse::POR)
        } else {
            (sse::ANDPS, sse::ANDNPS, sse::ORPS)
        };
        self.emit(MInst::VexAlu256 { op: and_op, rd: t1, rn: a, rm: m });
        self.emit(MInst::VexAlu256 { op: andn_op, rd: t2, rn: m, rm: b });
        self.emit(MInst::VexAlu256 { op: or_op, rd, rn: t1, rm: t2 });
    }

    fn lower_vbinary256(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2], rd: Reg) -> R<()> {
        // vpandn / vandnps: (~a) & b or a & (~b).
        if op == BinaryOp::Band {
            if let Some(a) = self.fuse_bnot_256(args[0], shape, inst) {
                let rn = self.reg(a);
                let rm = self.reg(args[1]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
                return Ok(());
            }
            if let Some(b) = self.fuse_bnot_256(args[1], shape, inst) {
                let rn = self.reg(b);
                let rm = self.reg(args[0]);
                let o = if self.c.avx2 { sse::PANDN } else { sse::ANDNPS };
                self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
                return Ok(());
            }
        }
        if self.c.avx2 {
            // 64-bit multiplies whose lanes fit in u32 or i32 -> vpmuludq / vpmuldq.
            if op == BinaryOp::Imul && shape == VecShape::I64x4 && let Some(mul) = self.widening_mul(args) {
                let rn = self.low_dwords_reg(args[0], inst);
                let rm = self.low_dwords_reg(args[1], inst);
                self.emit(MInst::VexAlu256 { op: mul, rd, rn, rm });
                return Ok(());
            }
            // Shifts by a constant splat -> vpsll/vpsrl/vpsra immediate.
            if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                && let Some(k) = self.splat_const_256(args[1], shape)
            {
                let k = (k % shape.lane_bits() as u64) as u8;
                if k == 0 {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VMov { rd, rn });
                    return Ok(());
                }
                if op == BinaryOp::Ishl
                    && k == 1
                    && let Some(add) = Self::lane_add(shape)
                {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    self.emit(MInst::VexAlu256 { op: add, rd, rn, rm: rn });
                    return Ok(());
                }
                let grp = match shape {
                    VecShape::I16x16 => Some(sse::PSHIFTW),
                    VecShape::I32x8 => Some(sse::PSHIFTD),
                    VecShape::I64x4 if op != BinaryOp::Sshr => Some(sse::PSHIFTQ),
                    _ => None,
                };
                if let Some(grp) = grp {
                    let rn = self.reg(args[0]);
                    self.consume(args[1]);
                    let ext = match op {
                        BinaryOp::Ishl => 6,
                        BinaryOp::Ushr => 2,
                        _ => 4,
                    };
                    self.emit(MInst::VexShiftImm256 { op: grp, ext, rd, rn, amt: k });
                    return Ok(());
                }
            }
            // Per-lane variable shifts on i32x8 / i64x4 (wrapping count mod lane width).
            if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) {
                let var_op = match (shape, op) {
                    (VecShape::I32x8, BinaryOp::Ishl) => Some((sse::VPSLLVD, 31u64)),
                    (VecShape::I32x8, BinaryOp::Ushr) => Some((sse::VPSRLVD, 31u64)),
                    (VecShape::I32x8, BinaryOp::Sshr) => Some((sse::VPSRAVD, 31u64)),
                    (VecShape::I64x4, BinaryOp::Ishl) => Some((sse::VPSLLVQ, 63u64)),
                    (VecShape::I64x4, BinaryOp::Ushr) => Some((sse::VPSRLVQ, 63u64)),
                    _ => None,
                };
                if let Some((vop, mask_val)) = var_op {
                    let rn = self.reg(args[0]);
                    let rm = self.reg(args[1]);
                    let mconst = self.vconst256(Self::lane_splat256(shape, mask_val));
                    let masked = self.new_vec();
                    self.emit(MInst::VexAlu256 { op: sse::PAND, rd: masked, rn: rm, rm: mconst });
                    self.emit(MInst::VexAlu256 { op: vop, rd, rn, rm: masked });
                    return Ok(());
                }
            }
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        self.vbinary256(op, shape, rd, rn, rm)
    }

    pub(super) fn vunary(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        if shape.bits() == 256 {
            let f32s = shape == VecShape::F32x8;
            match op {
                UnaryOp::Bnot => {
                    let ones = self.new_vec();
                    self.emit(MInst::VConst256 { rd: ones, bits: [u64::MAX; 4] });
                    let o = if self.c.avx2 { sse::PXOR } else { sse::XORPS };
                    self.emit(MInst::VexAlu256 { op: o, rd, rn, rm: ones });
                    return Ok(());
                }
                UnaryOp::Ineg if self.c.avx2 && !shape.is_float() => {
                    let z = self.vconst256([0; 4]);
                    let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][size_of(shape) as usize];
                    self.emit(MInst::VexAlu256 { op: sub, rd, rn: z, rm: rn });
                    return Ok(());
                }
                UnaryOp::Fneg | UnaryOp::Fabs => {
                    let sign = 1u64 << (shape.lane_bits() - 1);
                    let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                    let [w0, w1] = Self::lane_splat(shape.half(), mask);
                    let c = self.new_vec();
                    self.emit(MInst::VConst256 { rd: c, bits: [w0, w1, w0, w1] });
                    self.emit(MInst::VexAlu256 { op: o, rd, rn, rm: c });
                    return Ok(());
                }
                UnaryOp::Sqrt => {
                    let o = if f32s { sse::SQRTPS } else { sse::SQRTPD };
                    self.emit(MInst::VexUn256 { op: o, rd, rn });
                    return Ok(());
                }
                UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                    let imm = match op {
                        UnaryOp::Floor => 9,
                        UnaryOp::Ceil => 10,
                        UnaryOp::FTrunc => 11,
                        _ => 8,
                    };
                    let o = if f32s { sse::ROUNDPS } else { sse::ROUNDPD };
                    self.emit(MInst::VexUnImm256 { op: o, rd, rn, imm });
                    return Ok(());
                }
                UnaryOp::SToF if f32s => {
                    self.emit(MInst::VexUn256 { op: sse::CVTDQ2PS, rd, rn });
                    return Ok(());
                }
                _ => {
                    let hi = self.new_vec();
                    self.emit(MInst::VHalfHi { rd: hi, rn });
                    let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                    self.vunary(op, shape.half(), r_lo, rn)?;
                    self.vunary(op, shape.half(), r_hi, hi)?;
                    self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
                    return Ok(());
                }
            }
        }
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        match op {
            UnaryOp::Ineg if !shape.is_float() => {
                let z = self.vconst([0, 0]);
                let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s];
                self.emit(MInst::VAlu { op: sub, comm: false, rd, rn: z, rm: rn });
            }
            UnaryOp::Bnot => self.vnot(rd, rn),
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                let c = self.vconst(Self::lane_splat(shape, mask));
                self.emit(MInst::VAlu { op: o, comm: true, rd, rn, rm: c });
            }
            UnaryOp::Sqrt => self.emit(MInst::VUn { op: if f32s { sse::SQRTPS } else { sse::SQRTPD }, rd, rn }),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                self.emit(MInst::VUnImm { op: if f32s { sse::ROUNDPS } else { sse::ROUNDPD }, rd, rn, imm });
            }
            UnaryOp::SToF if f32s => self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd, rn }),
            UnaryOp::SToF | UnaryOp::UToF => {
                let from = shape.as_int();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_ty(), shape.lane_ty(), r, x))?;
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let from = shape.as_float().unwrap();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_ty(), shape.lane_ty(), r, x))?;
            }
            _ => {
                let lt = shape.lane_ty();
                self.lanewise(shape, shape, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, lt, lt, r, x))?;
            }
        }
        Ok(())
    }

    pub(super) fn vbinary256(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x8;
        let native = match op {
            BinaryOp::Band => Some(if self.c.avx2 { sse::PAND } else { sse::ANDPS }),
            BinaryOp::Bor => Some(if self.c.avx2 { sse::POR } else { sse::ORPS }),
            BinaryOp::Bxor => Some(if self.c.avx2 { sse::PXOR } else { sse::XORPS }),
            BinaryOp::Fadd => Some(if f32s { sse::ADDPS } else { sse::ADDPD }),
            BinaryOp::Fsub => Some(if f32s { sse::SUBPS } else { sse::SUBPD }),
            BinaryOp::Fmul => Some(if f32s { sse::MULPS } else { sse::MULPD }),
            BinaryOp::Fdiv => Some(if f32s { sse::DIVPS } else { sse::DIVPD }),
            BinaryOp::Iadd if self.c.avx2 => Some([sse::PADDB, sse::PADDW, sse::PADDD, sse::PADDQ][s]),
            BinaryOp::Isub if self.c.avx2 => Some([sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s]),
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I16x16 => Some(sse::PMULLW),
            BinaryOp::Imul if self.c.avx2 && shape == VecShape::I32x8 => Some(sse::PMULLD),
            BinaryOp::Smin if self.c.avx2 && s < 3 => Some([sse::PMINSB, sse::PMINSW, sse::PMINSD][s]),
            BinaryOp::Smax if self.c.avx2 && s < 3 => Some([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s]),
            BinaryOp::Umin if self.c.avx2 && s < 3 => Some([sse::PMINUB, sse::PMINUW, sse::PMINUD][s]),
            BinaryOp::Umax if self.c.avx2 && s < 3 => Some([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s]),
            _ => None,
        };
        if let Some(o) = native {
            self.emit(MInst::VexAlu256 { op: o, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // Rust min/max per lane in 256-bit YMM registers (AVX1-safe: FP bitwise ops).
                let (o, cmp) = match (op == BinaryOp::Fmin, f32s) {
                    (true, true) => (sse::MINPS, sse::CMPPS),
                    (true, false) => (sse::MINPD, sse::CMPPD),
                    (false, true) => (sse::MAXPS, sse::CMPPS),
                    (false, false) => (sse::MAXPD, sse::CMPPD),
                };
                let (t1, t2, ma, mb, u, v) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VexAlu256 { op: o, rd: t1, rn, rm });
                self.emit(MInst::VexAlu256 { op: o, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VexAluImm256 { op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VexAluImm256 { op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if op == BinaryOp::Fmin {
                    self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: u, rn: t1, rm: v });
                } else {
                    self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: u, rn: t1, rm: v });
                }
                let (s1, s2, r, zero) = (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: s1, rn: t2, rm: mb });
                self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: s2, rn: mb, rm: u });
                self.emit(MInst::VexAlu256 { op: sse::ORPS, rd: r, rn: s1, rm: s2 });
                self.emit(MInst::VConst256 { rd: zero, bits: [0; 4] });
                self.emit(MInst::VexAlu256 { op: if f32s { sse::SUBPS } else { sse::SUBPD }, rd, rn: r, rm: zero });
                return Ok(());
            }
            BinaryOp::Fcopysign => {
                let [w0, w1] = Self::lane_splat(shape.half(), 1 << (shape.lane_bits() - 1));
                let (sign, s1, s2) = (self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VConst256 { rd: sign, bits: [w0, w1, w0, w1] });
                self.emit(MInst::VexAlu256 { op: sse::ANDPS, rd: s1, rn: rm, rm: sign });
                self.emit(MInst::VexAlu256 { op: sse::ANDNPS, rd: s2, rn: sign, rm: rn });
                self.emit(MInst::VexAlu256 { op: sse::ORPS, rd, rn: s1, rm: s2 });
                return Ok(());
            }
            _ => {}
        }
        let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VHalfHi { rd: a_hi, rn });
        self.emit(MInst::VHalfHi { rd: b_hi, rn: rm });
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vbinary(op, shape.half(), false, r_lo, rn, rm)?;
        self.vbinary(op, shape.half(), false, r_hi, a_hi, b_hi)?;
        self.emit(MInst::VConcat { rd, lo: r_lo, hi: r_hi });
        Ok(())
    }

    fn vbinary(&mut self, op: BinaryOp, shape: VecShape, fp_comm: bool, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        let native = match op {
            BinaryOp::Iadd => Some(([sse::PADDB, sse::PADDW, sse::PADDD, sse::PADDQ][s], true)),
            BinaryOp::Isub => Some(([sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s], false)),
            BinaryOp::Imul => match shape {
                VecShape::I16x8 => Some((sse::PMULLW, true)),
                VecShape::I32x4 => Some((sse::PMULLD, true)),
                _ => None,
            },
            BinaryOp::Band => Some((sse::PAND, true)),
            BinaryOp::Bor => Some((sse::POR, true)),
            BinaryOp::Bxor => Some((sse::PXOR, true)),
            BinaryOp::Smin if s < 3 => Some(([sse::PMINSB, sse::PMINSW, sse::PMINSD][s], true)),
            BinaryOp::Smax if s < 3 => Some(([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s], true)),
            BinaryOp::Umin if s < 3 => Some(([sse::PMINUB, sse::PMINUW, sse::PMINUD][s], true)),
            BinaryOp::Umax if s < 3 => Some(([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s], true)),
            // Float add and multiply commute when either operand is known
            // non-NaN (bit-exact IEEE-754) or under `commute_float_nans`.
            BinaryOp::Fadd => Some((if f32s { sse::ADDPS } else { sse::ADDPD }, fp_comm)),
            BinaryOp::Fsub => Some((if f32s { sse::SUBPS } else { sse::SUBPD }, false)),
            BinaryOp::Fmul => Some((if f32s { sse::MULPS } else { sse::MULPD }, fp_comm)),
            BinaryOp::Fdiv => Some((if f32s { sse::DIVPS } else { sse::DIVPD }, false)),
            _ => None,
        };
        if let Some((o, comm)) = native {
            self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // Rust min/max per lane: t1 = op(a, b), t2 = op(b, a) differ
                // only for NaNs and zeros of opposite signs.
                //   neither NaN: min = t1 | t2, max = t1 & t2
                //   a NaN: t1 (= b);  b NaN: t2 (= a)
                let (o, cmp) = match (op == BinaryOp::Fmin, f32s) {
                    (true, true) => (sse::MINPS, sse::CMPPS),
                    (true, false) => (sse::MINPD, sse::CMPPD),
                    (false, true) => (sse::MAXPS, sse::CMPPS),
                    (false, false) => (sse::MAXPD, sse::CMPPD),
                };
                let (t1, t2, ma, mb, u, v) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { op: o, comm: false, rd: t1, rn, rm });
                self.emit(MInst::VAlu { op: o, comm: false, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VAluImm { op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VAluImm { op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if op == BinaryOp::Fmin {
                    // u = t1 | (!ma & t2)
                    self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: u, rn: t1, rm: v });
                } else {
                    // u = t1 & (ma | t2)
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: u, rn: t1, rm: v });
                }
                // r = mb ? t2 : u, and rd = r - 0: r, but for the lanes
                // where both are NaN, which get the first one (t2) quieted
                // as the reference has it.
                let (r, zero) = (self.new_vec(), self.vconst([0, 0]));
                self.vselect(r, mb, t2, u);
                self.emit(MInst::VAlu { op: if f32s { sse::SUBPS } else { sse::SUBPD }, comm: false, rd, rn: r, rm: zero });
            }
            BinaryOp::Fcopysign => {
                let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
                self.vselect(rd, sign, rm, rn);
            }
            _ => {
                let lt = shape.lane_ty();
                self.lanewise(shape, shape, rd, rn, Some(rm), &mut |me, r, x, y| me.binary_rrr(op, lt, r, x, y.unwrap()))?;
            }
        }
        Ok(())
    }

    /// Lane-by-lane fallback through scratch stack slots: for every lane,
    /// `body(self, result, a_lane, b_lane)` computes the result lane (of
    /// `to`'s lane type) from the operand lanes (of `from`'s lane type).
    #[allow(clippy::too_many_arguments)]
    fn lanewise(
        &mut self,
        to: VecShape,
        from: VecShape,
        rd: Reg,
        a: Reg,
        b: Option<Reg>,
        body: &mut LaneOp<'a, '_>,
    ) -> R<()> {
        let sa = self.scratch_slot(16, 16);
        let sb = self.scratch_slot(16, 16);
        let sr = self.scratch_slot(16, 16);
        self.emit(MInst::Store { op: StoreOp::V128, rs: a, mem: AMode::Slot { slot: sa, off: 0 } });
        if let Some(b) = b {
            self.emit(MInst::Store { op: StoreOp::V128, rs: b, mem: AMode::Slot { slot: sb, off: 0 } });
        }
        let (ft, tt) = (from.lane_ty(), to.lane_ty());
        for lane in 0..to.lanes() {
            let off = (lane * ft.bytes()) as i32;
            let x = self.new_vreg(class_of(ft));
            self.emit(MInst::Load { op: load_op(ft), rd: x, mem: AMode::Slot { slot: sa, off } });
            let y = b.map(|_| {
                let y = self.new_vreg(class_of(ft));
                self.emit(MInst::Load { op: load_op(ft), rd: y, mem: AMode::Slot { slot: sb, off } });
                y
            });
            let r = self.new_vreg(class_of(tt));
            body(self, r, x, y)?;
            self.emit(MInst::Store { op: store_op(tt), rs: r, mem: AMode::Slot { slot: sr, off: (lane * tt.bytes()) as i32 } });
        }
        self.emit(MInst::Load { op: LoadOp::V128, rd, mem: AMode::Slot { slot: sr, off: 0 } });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: &str = "0xffffffff, 0xffffffff";

    fn lower(ir: &str) -> Vec<MInst> {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let wide = f.uses_v256();
        let mut c = LowerCtx { avx: wide, avx2: wide, ymm: wide, ..Default::default() };
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c.insts
    }

    /// A function of two `v128` returning one, with `body` computing `r`.
    fn f128(body: &str) -> Vec<MInst> {
        lower(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n  return r\n}}\n"))
    }

    /// The same of `v256`, compiled for AVX2.
    fn f256(body: &str) -> Vec<MInst> {
        lower(&format!(
            "decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\ndecl @__forge_x86_vpmovzxdq_256(v128) -> v256 import\n\
             func @f(v256, v256) -> v256 export target_features \"avx2\" {{\nblock0(a: v256, b: v256):\n{body}\n  return r\n}}\n"
        ))
    }

    fn count(insts: &[MInst], op: SseOp) -> usize {
        insts.iter().filter(|i| matches!(i, MInst::VAlu { op: o, .. } | MInst::VexAlu256 { op: o, .. } if *o == op)).count()
    }

    /// Scalar multiplies and the scratch slots of the lane-by-lane fallback.
    fn scalarized(insts: &[MInst]) -> bool {
        insts.iter().any(|i| {
            matches!(
                i,
                MInst::Alu { op: AluOp::Imul, .. }
                    | MInst::Load { mem: AMode::Slot { .. }, .. }
                    | MInst::Store { mem: AMode::Slot { .. }, .. }
            )
        })
    }

    /// The vector instructions of `insts` are exactly `n` of the multiply `op`.
    #[track_caller]
    fn assert_only_mul(insts: &[MInst], op: SseOp, n: usize) {
        assert_eq!(count(insts, op), n, "{insts:#?}");
        assert!(!scalarized(insts), "{insts:#?}");
        let other = insts.iter().filter(|i| {
            matches!(
                i,
                MInst::VAlu { .. }
                    | MInst::VexAlu256 { .. }
                    | MInst::VAluImm { .. }
                    | MInst::VUn { .. }
                    | MInst::VUnImm { .. }
                    | MInst::VexUn256 { .. }
                    | MInst::VShiftImm { .. }
                    | MInst::VexShiftImm256 { .. }
                    | MInst::VConst { .. }
                    | MInst::VConst256 { .. }
            )
        });
        assert_eq!(other.count(), n, "{insts:#?}");
    }

    #[test]
    fn mul_epu32_is_one_pmuludq() {
        // `_mm_mul_epu32(a, b)` as stdarch writes it.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        // The mask on either side of the `and`, and one operand twice.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 m, a\n  r = vimul.i64x2 x, x"));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        // A mask that keeps more than the low halves keeps them too.
        let insts = f128(&format!(
            "  m = vconst {MASK}\n  ones = vconst 0xffffffffffffffff, 0xffffffffffffffff\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  \
             z = vband.i64x2 y, ones\n  r = vimul.i64x2 x, z"
        ));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
    }

    #[test]
    fn mul_epu32_256_is_one_vpmuludq() {
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_only_mul(&insts, sse::PMULUDQ, 1);
        let insts = f256("  k = iconst.i64 0xffffffff\n  m = splat.i64x4 k\n  x = vband.i64x4 a, m\n  y = vband.i64x4 m, b\n  r = vimul.i64x4 x, y");
        assert_only_mul(&insts, sse::PMULUDQ, 1);
    }

    #[test]
    fn constant_operands_with_clear_high_halves_multiply_with_pmuludq() {
        // The xxh3 scramble: `_mm_mul_epu32(x, _mm_set1_epi32(PRIME32_1))`.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x9e3779b1\n  r = vimul.i64x2 x, k"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  s = iconst.i64 7\n  k = splat.i64x2 s\n  r = vimul.i64x2 k, x"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  x = vband.i64x4 a, m\n  lo = vconst 0x9e3779b1, 1\n  hi = vconst 0xffffffff, 0\n  \
             k = vconcat lo, hi\n  r = vimul.i64x4 x, k"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        // One set bit in a high half, and the product needs all 64 bits.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  k = vconst 0x9e3779b1, 0x100000000\n  r = vimul.i64x2 x, k"));
        assert_eq!((count(&insts, sse::PMULUDQ), scalarized(&insts)), (0, true), "{insts:#?}");
    }

    #[test]
    fn narrower_masks_stay_and_still_multiply_with_pmuludq() {
        // `x & 0xffff` fits in 32 bits, and the `and` changes the low halves.
        let insts = f128(&format!("  m = vconst {MASK}\n  n = vconst 0xffff, 0xffff\n  x = vband.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  l = vconst 0xffff, 0xff\n  n = vconcat l, h\n  x = vband.i64x4 a, n\n  \
             y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
    }

    #[test]
    fn a_mask_with_another_use_stays_for_it_alone() {
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  y = vband.i64x2 b, m\n  p = vimul.i64x2 x, y\n  r = viadd.i64x2 p, x"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 1, false), "{insts:#?}");
    }

    #[test]
    fn high_halves_shifted_down_multiply_with_pmuludq() {
        for shift in [32, 33, 63, 96] {
            let insts = f128(&format!(
                "  m = vconst {MASK}\n  n = vconst {shift}, {shift}\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"
            ));
            assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{shift}: {insts:#?}");
            let shifts = insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, .. })).count();
            assert_eq!(shifts, 1, "{shift}: {insts:#?}");
        }
        // 31 bits down leaves 33, and a count of 64 is one of 0.
        for shift in [31, 64] {
            let insts = f128(&format!(
                "  m = vconst {MASK}\n  n = vconst {shift}, {shift}\n  x = vushr.i64x2 a, n\n  y = vband.i64x2 b, m\n  r = vimul.i64x2 x, y"
            ));
            assert_eq!((count(&insts, sse::PMULUDQ), scalarized(&insts)), (0, true), "{shift}: {insts:#?}");
        }
        let insts = f256(&format!(
            "  h = vconst {MASK}\n  m = vconcat h, h\n  s = iconst.i64 32\n  n = splat.i64x4 s\n  x = vushr.i64x4 a, n\n  \
             y = vband.i64x4 b, m\n  r = vimul.i64x4 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
    }

    #[test]
    fn the_xxh3_round_keeps_its_shuffle_and_drops_both_masks() {
        // `_mm_mul_epu32(k, _mm_shuffle_epi32(k, 0x31))`: the low halves of
        // the second operand are the high halves of the first.
        let insts = f128(&format!(
            "  k = vbxor.i64x2 a, b\n  hi = shuffle k, k, [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 0, 1, 2, 3]\n  m = vconst {MASK}\n  \
             x = vband.i64x2 k, m\n  y = vband.i64x2 hi, m\n  r = vimul.i64x2 x, y"
        ));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PAND), scalarized(&insts)), (1, 0, false), "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFD, imm: 0x31, .. })).count(), 1, "{insts:#?}");
        assert!(!insts.iter().any(|i| matches!(i, MInst::VConst { .. })), "{insts:#?}");
    }

    #[test]
    fn mul_epi32_is_one_pmuldq() {
        // `_mm_mul_epi32(a, b)`: stdarch truncates to `i32x2` and sign-extends back.
        const SEXT: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]";
        const DUP: &str = "[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]";
        let insts = f128(&format!(
            "  n = vconst 32, 32\n  a1 = shuffle a, a, {SEXT}\n  a2 = shuffle a1, a1, {DUP}\n  x = vsshr.i64x2 a2, n\n  \
             b1 = shuffle b, b, {SEXT}\n  b2 = shuffle b1, b1, {DUP}\n  y = vsshr.i64x2 b2, n\n  r = vimul.i64x2 x, y"
        ));
        assert_only_mul(&insts, sse::PMULDQ, 1);
        // `_mm256_mul_epi32(a, b)`.
        const LOW: &str = "[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]";
        let insts = f256(&format!(
            "  al = vhalf.lo a\n  ah = vhalf.hi a\n  a1 = shuffle al, ah, {LOW}\n  x = call @__forge_x86_vpmovsxdq_256(a1)\n  \
             bl = vhalf.lo b\n  bh = vhalf.hi b\n  b1 = shuffle bl, bh, {LOW}\n  y = call @__forge_x86_vpmovsxdq_256(b1)\n  r = vimul.i64x4 x, y"
        ));
        assert_only_mul(&insts, sse::PMULDQ, 1);
    }

    #[test]
    fn sign_extended_lanes_multiply_with_pmuldq() {
        // High halves shifted down arithmetically: `psrlq` moves them where
        // `pmuldq` reads, in place of two lane-by-lane `sar`.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  y = vsshr.i64x2 b, n\n  r = vimul.i64x2 x, y");
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, amt: 32, .. })).count(), 2, "{insts:#?}");
        // Constants that are an `i32`, negative ones too.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0xffffffff80000000, 0x7fffffff\n  r = vimul.i64x2 x, k");
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        let insts = f256(
            "  al = vhalf.lo a\n  x = call @__forge_x86_vpmovsxdq_256(al)\n  lo = vconst 0xffffffffffffffff, 5\n  \
             hi = vconst 0xffffffff80000000, 0x7fffffff\n  k = vconcat lo, hi\n  r = vimul.i64x4 x, k",
        );
        assert_eq!((count(&insts, sse::PMULDQ), scalarized(&insts)), (1, false), "{insts:#?}");
        // `0x80000000` is a `u32` and no `i32`: neither multiply has both operands.
        let insts = f128("  n = vconst 32, 32\n  x = vsshr.i64x2 a, n\n  k = vconst 0x80000000, 1\n  r = vimul.i64x2 x, k");
        assert_eq!((count(&insts, sse::PMULDQ), count(&insts, sse::PMULUDQ)), (0, 0), "{insts:#?}");
    }

    #[test]
    fn full_64_bit_multiplies_keep_every_bit() {
        // Nothing known about the high halves: no 32-bit multiply.
        let insts = f128("  r = vimul.i64x2 a, b");
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (0, 0, true), "{insts:#?}");
        // One operand alone is not enough.
        let insts = f128(&format!("  m = vconst {MASK}\n  x = vband.i64x2 a, m\n  r = vimul.i64x2 x, b"));
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (0, 0, true), "{insts:#?}");
        let insts = f256("  r = vimul.i64x4 a, b");
        assert_eq!((count(&insts, sse::PMULUDQ), count(&insts, sse::PMULDQ), scalarized(&insts)), (0, 0, true), "{insts:#?}");
    }
}
