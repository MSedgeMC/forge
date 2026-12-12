//! Lowering of the AVX-512 `__forge_x86_*` pseudo-ops (the `Evex*` kinds of
//! [`crate::X86IntrinsicKind`]).
//!
//! Each pseudo-op is one `EVEX` instruction at the width of its name's
//! suffix. An integer mask operand is moved into the opmask scratch `k1`
//! by the same machine instruction (`MInst::EvexK`, `MInst::EvexMaskLoad`,
//! `MInst::EvexMaskStore`, or `MInst::EvexToGpr` for a compare that
//! produces one), so `k1` is never live between machine instructions and
//! no other opmask register is used.
//!
//! A pseudo-op is lowered only when the function enables every feature of
//! its registry entry (`X86IntrinsicSpec::req`) and of the instruction
//! itself; anything else is `CodegenError::Unsupported`, never an
//! instruction the CPU may lack.

use super::*;
use crate::encode::{KWidth, VecLen};
use crate::evex::{self, EvexOp};
use crate::{X86IntrinsicKind as K, X86IntrinsicSpec, X86Req};

/// The vector type of a width in bits.
fn vec_type(bits: u32) -> Type {
    match bits {
        128 => Type::V128,
        256 => Type::V256,
        _ => Type::V512,
    }
}

fn vec_len(bits: u32) -> VecLen {
    match bits {
        128 => VecLen::L128,
        256 => VecLen::L256,
        _ => VecLen::L512,
    }
}

/// The opmask width that carries a mask of `lanes` lanes: `kmovw` up to
/// 16 (an 8-bit mask travels zero-extended; the instruction ignores the
/// bits past its lanes), `kmovd` and `kmovq` (AVX512BW, which every
/// instruction with 32 or 64 lanes needs anyway) above.
fn mask_width(lanes: u32) -> KWidth {
    match lanes {
        0..=16 => KWidth::W,
        17..=32 => KWidth::D,
        _ => KWidth::Q,
    }
}

/// Lane size in bits of an element suffix (`b`, `w`, `d`, `q`, `ps`, `pd`).
fn elem_bits(suffix: &str) -> Option<u32> {
    Some(match suffix {
        "b" | "ub" | "epi8" => 8,
        "w" | "uw" | "epi16" => 16,
        "d" | "ud" | "ps" | "epi32" => 32,
        "q" | "uq" | "pd" | "epi64" => 64,
        _ => return None,
    })
}

/// How the operands of a pseudo-op map onto the instruction.
#[derive(Copy, Clone)]
struct Sel {
    op: &'static EvexOp,
    /// The pseudo-op's two vector operands go in swapped (`vperm*`: the
    /// instruction takes the index in `vvvv`, the pseudo-op first).
    swap: bool,
    /// Lane size in bits: what one mask bit covers.
    lane: u32,
}

const fn sel(op: &'static EvexOp, lane: u32) -> Option<Sel> {
    Some(Sel { op, swap: false, lane })
}

const fn swapped(op: &'static EvexOp, lane: u32) -> Option<Sel> {
    Some(Sel { op, swap: true, lane })
}

/// The instruction of an `Evex*` pseudo-op from its name without the
/// width suffix.
fn select(kind: K, base: &str) -> Option<Sel> {
    use evex::*;
    match kind {
        K::EvexBinary => match base {
            "vpshufb" => sel(&VPSHUFB, 8),
            "vpsadbw" => sel(&VPSADBW, 64),
            "vpmaddubsw" => sel(&VPMADDUBSW, 16),
            "vpmaddwd" => sel(&VPMADDWD, 32),
            "vpacksswb" => sel(&VPACKSSWB, 8),
            "vpackssdw" => sel(&VPACKSSDW, 16),
            "vpackuswb" => sel(&VPACKUSWB, 8),
            "vpackusdw" => sel(&VPACKUSDW, 16),
            "vpavgb" => sel(&VPAVGB, 8),
            "vpavgw" => sel(&VPAVGW, 16),
            "vpmulhw" => sel(&VPMULHW, 16),
            "vpmulhuw" => sel(&VPMULHUW, 16),
            "vpmulhrsw" => sel(&VPMULHRSW, 16),
            "vpunpcklbw" => sel(&VPUNPCKLBW, 8),
            "vpunpcklwd" => sel(&VPUNPCKLWD, 16),
            "vpunpckhbw" => sel(&VPUNPCKHBW, 8),
            "vpunpckhwd" => sel(&VPUNPCKHWD, 16),
            "vpunpckldq" => sel(&VPUNPCKLDQ, 32),
            "vpunpcklqdq" => sel(&VPUNPCKLQDQ, 64),
            "vpunpckhdq" => sel(&VPUNPCKHDQ, 32),
            "vpunpckhqdq" => sel(&VPUNPCKHQDQ, 64),
            "vpsllvw" => sel(&VPSLLVW, 16),
            "vpsllvd" => sel(&VPSLLVD, 32),
            "vpsllvq" => sel(&VPSLLVQ, 64),
            "vpsrlvw" => sel(&VPSRLVW, 16),
            "vpsrlvd" => sel(&VPSRLVD, 32),
            "vpsrlvq" => sel(&VPSRLVQ, 64),
            "vpsravw" => sel(&VPSRAVW, 16),
            "vpsravd" => sel(&VPSRAVD, 32),
            "vpsravq" => sel(&VPSRAVQ, 64),
            "vprolvd" => sel(&VPROLVD, 32),
            "vprolvq" => sel(&VPROLVQ, 64),
            "vprorvd" => sel(&VPRORVD, 32),
            "vprorvq" => sel(&VPRORVQ, 64),
            "vmaxps" => sel(&VMAXPS, 32),
            "vmaxpd" => sel(&VMAXPD, 64),
            "vminps" => sel(&VMINPS, 32),
            "vminpd" => sel(&VMINPD, 64),
            // `(a, control)`: the instruction takes `a` in `vvvv`.
            "vpermilvarps" => sel(&VPERMILPS_V, 32),
            "vpermilvarpd" => sel(&VPERMILPD_V, 64),
            // `(a, idx)`, LLVM's order; the instruction takes `idx` in `vvvv`.
            "vpermvard" => swapped(&VPERMD, 32),
            "vpermvarq" => swapped(&VPERMQ, 64),
            "vpermvarps" => swapped(&VPERMPS, 32),
            "vpermvarpd" => swapped(&VPERMPD, 64),
            "vpermvarw" => swapped(&VPERMW, 16),
            "vpermvarb" => swapped(&VPERMB, 8),
            // `(control, data)`: the instruction takes the control in `vvvv`.
            "vpmultishiftqb" => sel(&VPMULTISHIFTQB, 8),
            _ => None,
        },
        K::EvexBinaryImm => match base {
            "vshufi32x4" => sel(&VSHUFI32X4, 32),
            "vshufi64x2" => sel(&VSHUFI64X2, 64),
            "vshufps" => sel(&VSHUFPS, 32),
            "vshufpd" => sel(&VSHUFPD, 64),
            "vpalignr" => sel(&VPALIGNR, 8),
            "vpclmulqdq" => sel(&VPCLMULQDQ, 64),
            _ => None,
        },
        K::EvexUnaryImm => match base {
            "vpshufd" => sel(&VPSHUFD, 32),
            "vpshufhw" => sel(&VPSHUFHW, 16),
            "vpshuflw" => sel(&VPSHUFLW, 16),
            "vpermqi" => sel(&VPERMQ_I, 64),
            "vpermpdi" => sel(&VPERMPD_I, 64),
            "vprold" => sel(&VPROLD_I, 32),
            "vprolq" => sel(&VPROLQ_I, 64),
            "vprord" => sel(&VPRORD_I, 32),
            "vprorq" => sel(&VPRORQ_I, 64),
            _ => None,
        },
        K::EvexInsert => match base {
            "vinserti32x4" => sel(&VINSERTI32X4, 32),
            _ => None,
        },
        K::EvexTernary => match base {
            "vpermi2b" => sel(&VPERMI2B, 8),
            "vpermi2w" => sel(&VPERMI2W, 16),
            "vpermi2d" => sel(&VPERMI2D, 32),
            "vpermi2q" => sel(&VPERMI2Q, 64),
            "vpermi2ps" => sel(&VPERMI2PS, 32),
            "vpermi2pd" => sel(&VPERMI2PD, 64),
            _ => None,
        },
        K::EvexTernaryImm => match base {
            "vpternlogd" => sel(&VPTERNLOGD, 32),
            "vpternlogq" => sel(&VPTERNLOGQ, 64),
            _ => None,
        },
        K::EvexMadd52 => match base {
            "vpmadd52luq" => sel(&VPMADD52LUQ, 64),
            "vpmadd52huq" => sel(&VPMADD52HUQ, 64),
            _ => None,
        },
        K::EvexShiftCount => match base {
            "vpsllw" => sel(&VPSLLW, 16),
            "vpslld" => sel(&VPSLLD, 32),
            "vpsllq" => sel(&VPSLLQ, 64),
            "vpsrlw" => sel(&VPSRLW, 16),
            "vpsrld" => sel(&VPSRLD, 32),
            "vpsrlq" => sel(&VPSRLQ, 64),
            "vpsraw" => sel(&VPSRAW, 16),
            "vpsrad" => sel(&VPSRAD, 32),
            "vpsraq" => sel(&VPSRAQ, 64),
            _ => None,
        },
        K::EvexCmpMask => {
            let base = base.strip_suffix("_mask")?;
            let op: &'static EvexOp = match base {
                "vpcmpb" => &VPCMPB,
                "vpcmpub" => &VPCMPUB,
                "vpcmpw" => &VPCMPW,
                "vpcmpuw" => &VPCMPUW,
                "vpcmpd" => &VPCMPD,
                "vpcmpud" => &VPCMPUD,
                "vpcmpq" => &VPCMPQ,
                "vpcmpuq" => &VPCMPUQ,
                "vcmpps" => &VCMPPS,
                "vcmppd" => &VCMPPD,
                _ => return None,
            };
            sel(op, elem_bits(base.trim_start_matches("vpcmp").trim_start_matches("vcmp"))?)
        }
        K::EvexBlendMask => match base {
            "vpblendmb" => sel(&VPBLENDMB, 8),
            "vpblendmw" => sel(&VPBLENDMW, 16),
            "vpblendmd" => sel(&VPBLENDMD, 32),
            "vpblendmq" => sel(&VPBLENDMQ, 64),
            _ => None,
        },
        K::EvexCompress => match base {
            "vpcompressd" => sel(&VPCOMPRESSD, 32),
            "vpcompressq" => sel(&VPCOMPRESSQ, 64),
            "vcompressps" => sel(&VCOMPRESSPS, 32),
            "vcompresspd" => sel(&VCOMPRESSPD, 64),
            _ => None,
        },
        K::EvexExpand => match base {
            "vpexpandd" => sel(&VPEXPANDD, 32),
            "vpexpandq" => sel(&VPEXPANDQ, 64),
            "vexpandps" => sel(&VEXPANDPS, 32),
            "vexpandpd" => sel(&VEXPANDPD, 64),
            _ => None,
        },
        K::EvexUnaryMask => match base {
            "vrcp14ps" => sel(&VRCP14PS, 32),
            "vrcp14pd" => sel(&VRCP14PD, 64),
            "vrsqrt14ps" => sel(&VRSQRT14PS, 32),
            "vrsqrt14pd" => sel(&VRSQRT14PD, 64),
            "vrndscaleps" => sel(&VRNDSCALEPS, 32),
            "vrndscalepd" => sel(&VRNDSCALEPD, 64),
            _ => None,
        },
        K::EvexNarrow => {
            let op: &'static EvexOp = match base {
                "vpmovqb" => &VPMOVQB,
                "vpmovqw" => &VPMOVQW,
                "vpmovqd" => &VPMOVQD,
                "vpmovdb" => &VPMOVDB,
                "vpmovdw" => &VPMOVDW,
                "vpmovwb" => &VPMOVWB,
                "vpmovsqb" => &VPMOVSQB,
                "vpmovsqw" => &VPMOVSQW,
                "vpmovsqd" => &VPMOVSQD,
                "vpmovsdb" => &VPMOVSDB,
                "vpmovsdw" => &VPMOVSDW,
                "vpmovswb" => &VPMOVSWB,
                "vpmovusqb" => &VPMOVUSQB,
                "vpmovusqw" => &VPMOVUSQW,
                "vpmovusqd" => &VPMOVUSQD,
                "vpmovusdb" => &VPMOVUSDB,
                "vpmovusdw" => &VPMOVUSDW,
                "vpmovuswb" => &VPMOVUSWB,
                _ => return None,
            };
            // The source lane is the first letter of the pair: `vpmov{,s,us}<src><dst>`.
            let pair = &base[base.len() - 2..];
            sel(op, elem_bits(&pair[..1])?)
        }
        K::EvexMaskLoad => {
            let lane = elem_bits(base.strip_prefix("maskload_")?)?;
            sel([&VMOVDQU8, &VMOVDQU16, &VMOVDQU32, &VMOVDQU64][lane.trailing_zeros() as usize - 3], lane)
        }
        K::EvexMaskStore => {
            let lane = elem_bits(base.strip_prefix("maskstore_")?)?;
            sel([&VMOVDQU8_ST, &VMOVDQU16_ST, &VMOVDQU32_ST, &VMOVDQU64_ST][lane.trailing_zeros() as usize - 3], lane)
        }
        _ => None,
    }
}

/// The lane size in bits of the result of a narrowing pseudo-op.
fn narrow_out_bits(base: &str) -> u32 {
    elem_bits(&base[base.len() - 1..]).expect("vpmov pair")
}

impl<'a> Lower<'a> {
    /// The bitmask of a lane-mask vector built from an integer mask
    /// (`vpblendm*(k, 0, !0)`, what `simd_select_bitmask(k, !0, 0)` is) is
    /// the integer mask itself, cut to the lanes: no blend and no
    /// `vpmov*2m` back. The masked loads and stores of `stdarch` build their
    /// lane masks that way.
    pub(super) fn fuse_blend_bitmask(&mut self, shape: VecShape, arg: Value, user: Inst, rd: Reg) -> bool {
        let v = self.f.resolve(arg);
        let Some(d) = self.f.value_inst(v) else { return false };
        let InstData::Call { callee, .. } = *self.f.inst(d) else { return false };
        let Some(decl) = self.decls.funcs.get(callee.index()) else { return false };
        let Some((spec, _)) = crate::lookup_x86_intrinsic(&decl.name) else { return false };
        if decl.linkage != forge_ir::Linkage::Import || spec.kind != K::EvexBlendMask {
            return false;
        }
        let Some(bits) = spec.evex_bits() else { return false };
        let Some(s) = select(spec.kind, &spec.name[..spec.name.len() - 4]) else { return false };
        if bits != shape.bits() || s.lane != shape.lane_bits() {
            return false;
        }
        let args = self.f.inst_args(d);
        let [k, a, b] = args[..] else { return false };
        let zero = self.const_words(a).is_some_and(|w| w.iter().all(|&w| w == 0));
        let ones = self.const_words(b).is_some_and(|w| w.iter().all(|&w| w == u64::MAX));
        let lanes = shape.lanes();
        if !zero || !ones || !self.ty(k).is_int() || self.ty(k).bits() < lanes {
            return false;
        }
        if self.fusable(v, user).is_some() {
            self.fuse(d);
            self.consume(a);
            self.consume(b);
        }
        // The result is zero-extended to 64 bits, as every `VBitmask` is.
        let kr = self.reg(k);
        match lanes {
            64 => self.emit(MInst::Mov { rd, rm: kr }),
            32 => self.emit(MInst::Ext { signed: false, from: Sz::L, to: Sz::Q, rd, rn: kr }),
            16 => self.emit(MInst::Ext { signed: false, from: Sz::W, to: Sz::Q, rd, rn: kr }),
            8 => self.emit(MInst::Ext { signed: false, from: Sz::B, to: Sz::Q, rd, rn: kr }),
            _ => {
                let t = self.new_int();
                self.emit(MInst::Ext { signed: false, from: Sz::B, to: Sz::Q, rd: t, rn: kr });
                self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd, rn: t, imm: (1 << lanes) - 1 });
            }
        }
        true
    }

    /// Whether the function enables every feature of `req`.
    fn has_req(&self, req: X86Req) -> bool {
        let f = &self.c.features;
        (!req.avx512f() || f.avx512f)
            && (!req.avx512bw() || f.avx512bw)
            && (!req.avx512dq() || f.avx512dq)
            && (!req.avx512vl() || f.avx512vl)
            && (!req.avx512ifma() || f.avx512ifma)
            && (!req.vpclmulqdq() || f.vpclmulqdq)
            && (!req.avx512vbmi() || f.avx512vbmi)
    }

    /// `a ^ b ^ c`: an `xor` of `bits`-bit vectors one of whose operands is
    /// a single-use `xor` of the same width, as one `vpternlogq $0x96`
    /// (three-input parity), the form LLVM gives the fold loops of CRC
    /// kernels. 512 bits need AVX512F, 128 and 256 bits AVX512VL too, and
    /// none under `FORGE_NO_V512=1`. Returns false, having emitted nothing,
    /// otherwise.
    pub(super) fn fuse_xor3(&mut self, inst: Inst, bits: u32, args: [Value; 2], rd: Reg) -> bool {
        let f = &self.c.features;
        if !f.avx512f || (bits != 512 && !f.avx512vl) || crate::no_v512() {
            return false;
        }
        for (k, other) in [(0, 1), (1, 0)] {
            let Some(d) = self.fusable(args[k], inst) else { continue };
            let InstData::VBinary { op: BinaryOp::Bxor, shape, args: [x, y] } = *self.f.inst(d) else { continue };
            if shape.bits() != bits {
                continue;
            }
            self.fuse(d);
            // Parity takes its inputs in any order. The result may take the
            // register of either of the first two (`MInst::reuse_commutes`):
            // put there the values computed here, and a value loaded from
            // memory last, where the instruction reads it from memory (or,
            // not fusable, from a register of its own). In a fold loop
            // (`v = b ^ clmul(v, k, 0) ^ clmul(v, k, 0x11)`) the result then
            // takes the register of a product, and the loop moves nothing.
            let ty = match bits {
                128 => Type::V128,
                256 => Type::V256,
                _ => Type::V512,
            };
            let mut ins = [x, y, args[other]];
            let loaded = |v: Value| matches!(self.f.value_inst_data(self.f.resolve(v)), Some(InstData::Load { ty: t, .. }) if *t == ty);
            if let Some(p) = ins.iter().position(|&v| loaded(v)) {
                ins[p..].rotate_left(1);
            }
            let (ll, (ra, rb)) = (vec_len(bits), (self.reg(ins[0]), self.reg(ins[1])));
            let (r0, r2) = (self.f.resolve(ins[0]), self.f.resolve(ins[2]));
            if r2 != r0
                && r2 != self.f.resolve(ins[1])
                && let Some(mem) = self.mem_operand(ins[2], inst, ty)
            {
                self.emit(MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, mem, imm: 0x96 });
                return true;
            }
            let rc = self.reg(ins[2]);
            self.emit(MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd, ra, rb, rc, imm: 0x96 });
            return true;
        }
        false
    }

    /// Lowers an `Evex*` pseudo-op.
    pub(super) fn lower_evex_intrinsic(
        &mut self,
        inst: Inst,
        sig: &Signature,
        spec: &X86IntrinsicSpec,
        imm: Option<u8>,
        args: &[Value],
    ) -> R<()> {
        let bits = spec.evex_bits().expect("AVX-512 pseudo-op without a width");
        let base = &spec.name[..spec.name.len() - 4];
        let ll = vec_len(bits);
        let Some(s) = select(spec.kind, base) else {
            return unsupported(format!("AVX-512 intrinsic `{}`", spec.name));
        };
        if !self.has_req(spec.req) || !s.op.enabled(ll, &self.c.features) {
            return unsupported(format!(
                "AVX-512 intrinsic `{}` requires target features the function does not enable",
                spec.name
            ));
        }
        let vty = vec_type(bits);
        let lanes = bits / s.lane;
        let kw = mask_width(lanes);
        let imm = imm.unwrap_or(0);
        let params: SmallVec<[Type; 4]> = sig.params.iter().map(|p| p.ty).collect();
        let rets: SmallVec<[Type; 1]> = sig.returns.iter().map(|p| p.ty).collect();
        let is_mask = |t: Type| t.is_int() && t.bits() <= 64;
        let shape_ok = args.len() == params.len()
            && match spec.kind {
                K::EvexBinary | K::EvexBinaryImm => params[..] == [vty, vty] && rets[..] == [vty],
                K::EvexUnaryImm => params[..] == [vty] && rets[..] == [vty],
                K::EvexInsert => params[..] == [vty, Type::V128] && rets[..] == [vty],
                K::EvexTernary | K::EvexTernaryImm | K::EvexMadd52 => params[..] == [vty, vty, vty] && rets[..] == [vty],
                K::EvexShiftCount => params[..] == [vty, Type::V128] && rets[..] == [vty],
                K::EvexCmpMask => params[..] == [vty, vty] && rets.len() == 1 && is_mask(rets[0]),
                K::EvexBlendMask => params.len() == 3 && is_mask(params[0]) && params[1..] == [vty, vty] && rets[..] == [vty],
                K::EvexCompress | K::EvexExpand | K::EvexUnaryMask => {
                    params.len() == 3 && params[..2] == [vty, vty] && is_mask(params[2]) && rets[..] == [vty]
                }
                K::EvexNarrow => {
                    let out = vec_type((lanes * narrow_out_bits(base)).max(128));
                    params.len() == 3 && params[..2] == [vty, out] && is_mask(params[2]) && rets[..] == [out]
                }
                K::EvexMaskLoad => {
                    params.len() == 3 && params[0] == Type::PTR && is_mask(params[1]) && params[2] == vty && rets[..] == [vty]
                }
                K::EvexMaskStore => {
                    params.len() == 3 && params[0] == Type::PTR && is_mask(params[1]) && params[2] == vty && rets.is_empty()
                }
                _ => false,
            };
        if !shape_ok {
            return unsupported(format!("AVX-512 intrinsic `{}` signature", spec.name));
        }
        match spec.kind {
            K::EvexBinary | K::EvexBinaryImm => {
                let rd = self.vreg(self.f.first_result(inst));
                let (a, b) = (self.reg(args[0]), self.reg(args[1]));
                let (rn, rm) = if s.swap { (b, a) } else { (a, b) };
                self.emit(MInst::Evex { op: s.op, ll, rd, rn, rm, imm });
            }
            K::EvexUnaryImm | K::EvexShiftCount | K::EvexInsert => {
                let rd = self.vreg(self.f.first_result(inst));
                let rn = self.reg(args[0]);
                // A one-source form reads ModRM.rm only (`rn` is ignored).
                let rm = if args.len() == 2 { self.reg(args[1]) } else { rn };
                self.emit(MInst::Evex { op: s.op, ll, rd, rn, rm, imm });
            }
            K::EvexTernary => {
                // `vpermi2*` overwrites the index operand: `rd` starts as `idx`,
                // `a` is the first table (`vvvv`), `b` the second (ModRM.rm).
                let rd = self.vreg(self.f.first_result(inst));
                let (a, idx, b) = (self.reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexTern { op: s.op, ll, rd, ra: idx, rb: a, rc: b, imm: 0 });
            }
            K::EvexTernaryImm | K::EvexMadd52 => {
                // `vpternlog` and `vpmadd52*` read their destination: the
                // first operand (the accumulator of `vpmadd52*`).
                let rd = self.vreg(self.f.first_result(inst));
                let (a, b, c) = (self.overwritten_reg(args[0]), self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexTern { op: s.op, ll, rd, ra: a, rb: b, rc: c, imm });
            }
            K::EvexCmpMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let (rn, rm) = (self.reg(args[0]), self.reg(args[1]));
                // Up to 8 lanes the compare zeroes the rest of `k1`: `kmovb`
                // with AVX512DQ, `kmovw` (just as exact) without.
                let kw = if lanes <= 8 && self.c.features.avx512dq { KWidth::B } else { kw };
                self.emit(MInst::EvexToGpr { op: s.op, ll, kw, rd, rn, rm, imm });
            }
            K::EvexBlendMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let k = self.reg(args[0]);
                let (a, b) = (self.reg(args[1]), self.reg(args[2]));
                self.emit(MInst::EvexK { op: s.op, ll, kw, mode: KMode::Blend, k, rd, src: a, rn: a, rm: b, imm: 0 });
            }
            K::EvexCompress | K::EvexExpand | K::EvexNarrow | K::EvexUnaryMask => {
                let rd = self.vreg(self.f.first_result(inst));
                let a = self.reg(args[0]);
                let all = if lanes >= 64 { u64::MAX } else { (1u64 << lanes) - 1 };
                let lane_wise = matches!(spec.kind, K::EvexNarrow | K::EvexUnaryMask);
                if lane_wise && self.iconst(args[2]).is_some_and(|m| m & all == all) {
                    // Every lane: the plain instruction.
                    self.consume(args[1]);
                    self.consume(args[2]);
                    self.emit(MInst::Evex { op: s.op, ll, rd, rn: a, rm: a, imm });
                    return Ok(());
                }
                let zero_src = self.const_words(args[1]).is_some_and(|w| w.iter().all(|&w| w == 0));
                let (mode, src) = if zero_src {
                    self.consume(args[1]);
                    (KMode::Zero, a)
                } else {
                    (KMode::Merge, self.reg(args[1]))
                };
                let k = self.reg(args[2]);
                // `vrndscale*` takes its immediate; the others have none.
                self.emit(MInst::EvexK { op: s.op, ll, kw, mode, k, rd, src, rn: a, rm: a, imm });
            }
            K::EvexMaskLoad => {
                let rd = self.vreg(self.f.first_result(inst));
                let zero_src = self.const_words(args[2]).is_some_and(|w| w.iter().all(|&w| w == 0));
                let src = if zero_src {
                    self.consume(args[2]);
                    rd
                } else {
                    self.reg(args[2])
                };
                let k = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::EvexMaskLoad { op: s.op, ll, kw, merge: !zero_src, k, rd, src, mem });
            }
            K::EvexMaskStore => {
                let rs = self.reg(args[2]);
                let k = self.reg(args[1]);
                let mem = self.amode(args[0], 0, inst);
                self.emit(MInst::EvexMaskStore { op: s.op, ll, kw, k, rs, mem });
            }
            _ => return unsupported(format!("AVX-512 intrinsic `{}`", spec.name)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{X86ImmKind, X86_INTRINSIC_PREFIX, X86_INTRINSICS};

    /// Parameter and result types of an `Evex*` pseudo-op.
    pub(crate) fn evex_sig(spec: &X86IntrinsicSpec) -> (Vec<Type>, Vec<Type>) {
        let bits = spec.evex_bits().unwrap();
        let v = vec_type(bits);
        let base = &spec.name[..spec.name.len() - 4];
        let s = select(spec.kind, base).unwrap_or_else(|| panic!("no instruction for `{}`", spec.name));
        let lanes = bits / s.lane;
        let m = match lanes {
            0..=8 => Type::I8,
            9..=16 => Type::I16,
            17..=32 => Type::I32,
            _ => Type::I64,
        };
        match spec.kind {
            K::EvexBinary | K::EvexBinaryImm => (vec![v, v], vec![v]),
            K::EvexUnaryImm => (vec![v], vec![v]),
            K::EvexInsert | K::EvexShiftCount => (vec![v, Type::V128], vec![v]),
            K::EvexTernary | K::EvexTernaryImm | K::EvexMadd52 => (vec![v, v, v], vec![v]),
            K::EvexCmpMask => (vec![v, v], vec![m]),
            K::EvexBlendMask => (vec![m, v, v], vec![v]),
            K::EvexCompress | K::EvexExpand | K::EvexUnaryMask => (vec![v, v, m], vec![v]),
            K::EvexNarrow => {
                let out = vec_type((lanes * narrow_out_bits(base)).max(128));
                (vec![v, out, m], vec![out])
            }
            K::EvexMaskLoad => (vec![Type::PTR, m, v], vec![v]),
            K::EvexMaskStore => (vec![Type::PTR, m, v], vec![]),
            _ => unreachable!(),
        }
    }

    fn features(req: X86Req) -> crate::X86Features {
        crate::X86Features {
            avx: true,
            avx2: true,
            fma: true,
            f16c: true,
            avx512f: req.avx512f(),
            avx512bw: req.avx512bw(),
            avx512dq: req.avx512dq(),
            avx512vl: req.avx512vl(),
            avx512ifma: req.avx512ifma(),
            vpclmulqdq: req.vpclmulqdq(),
            avx512vbmi: req.avx512vbmi(),
        }
    }

    fn lower_with(f: &Function, decls: &ModuleDecls, feat: crate::X86Features) -> R<super::super::LowerCtx> {
        let mut c = super::super::LowerCtx {
            avx: feat.avx,
            avx2: feat.avx2,
            fma: feat.fma,
            ymm: feat.avx && f.uses_v256(),
            zmm: feat.avx512f && f.uses_v512(),
            features: feat,
            ..Default::default()
        };
        Lower { f, decls, c: &mut c, darwin: true, cur_block: 0, cur_pos: 0 }.run()?;
        Ok(c)
    }

    fn one_call(sym: &str, params: &[Type], returns: &[Type]) -> (Function, ModuleDecls) {
        let sig = Signature::new(params, returns);
        let mut decls = ModuleDecls::default();
        let callee = decls.declare_func(sym, sig.clone(), forge_ir::Linkage::Import);
        let mut f = Function::new("test", sig);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let ps: Vec<Value> = params.iter().map(|&ty| b.append_block_param(entry, ty)).collect();
        b.switch_to_block(entry);
        let call = b.call(callee, &ps, returns);
        let rets: Vec<Value> = (0..returns.len()).map(|i| b.func.result(call, i)).collect();
        b.ret(&rets);
        b.seal_all_blocks();
        (f, decls)
    }

    /// Every AVX-512 pseudo-op lowers to one EVEX machine instruction with
    /// exactly the features of its entry, and is `Unsupported` when any one
    /// of them is missing.
    #[test]
    fn every_evex_pseudo_op_lowers_only_with_its_features() {
        let mut n = 0;
        for spec in X86_INTRINSICS.iter().filter(|s| s.req != X86Req::NONE) {
            n += 1;
            let sym = match spec.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", spec.name),
                _ => format!("{X86_INTRINSIC_PREFIX}{}_1", spec.name),
            };
            let (params, returns) = evex_sig(spec);
            let (f, decls) = one_call(&sym, &params, &returns);
            let c = lower_with(&f, &decls, features(spec.req)).unwrap_or_else(|e| panic!("`{sym}`: {e}"));
            assert!(!c.has_calls, "`{sym}` must not call");
            let evex: Vec<&MInst> = c
                .insts
                .iter()
                .filter(|i| {
                    matches!(
                        i,
                        MInst::Evex { .. }
                            | MInst::EvexTern { .. }
                            | MInst::EvexToGpr { .. }
                            | MInst::EvexK { .. }
                            | MInst::EvexMaskLoad { .. }
                            | MInst::EvexMaskStore { .. }
                    )
                })
                .collect();
            assert_eq!(evex.len(), 1, "`{sym}`: {:?}", c.insts);
            let memory = matches!(evex[0], MInst::EvexMaskLoad { .. } | MInst::EvexMaskStore { .. });
            assert_eq!(memory, !spec.pure, "`{sym}`");

            // Without any one of the features: a clean error.
            let all = features(spec.req);
            let mut missing = Vec::new();
            if spec.req.avx512f() {
                missing.push(crate::X86Features { avx512f: false, ..all });
            }
            if spec.req.avx512bw() {
                missing.push(crate::X86Features { avx512bw: false, ..all });
            }
            if spec.req.avx512vl() {
                missing.push(crate::X86Features { avx512vl: false, ..all });
            }
            if spec.req.avx512ifma() {
                missing.push(crate::X86Features { avx512ifma: false, ..all });
            }
            if spec.req.vpclmulqdq() {
                missing.push(crate::X86Features { vpclmulqdq: false, ..all });
            }
            if spec.req.avx512vbmi() {
                missing.push(crate::X86Features { avx512vbmi: false, ..all });
            }
            for feat in missing {
                let err = lower_with(&f, &decls, feat).map(|_| ()).expect_err(&sym);
                assert!(matches!(err, CodegenError::Unsupported(_)), "`{sym}` without {feat:?}: {err:?}");
            }
        }
        assert!(n > 200);
    }

    #[test]
    fn masks_and_merges_pick_their_forms() {
        // A blend reads its mask through k1 and does not tie its result.
        let (f, decls) = one_call("__forge_x86_vpblendmd_512", &[Type::I16, Type::V512, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Blend, kw: KWidth::W, .. })));

        // 64 byte lanes travel in a 64-bit mask.
        let (f, decls) = one_call("__forge_x86_vpblendmb_512", &[Type::I64, Type::V512, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::BW)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { kw: KWidth::Q, .. })));

        // A compress into a register source merges; into zero, it zeroes.
        let sig = [Type::V512, Type::V512, Type::I16];
        let (f, decls) = one_call("__forge_x86_vpcompressd_512", &sig, &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Merge, .. })));
        assert!(MInst::EvexK {
            op: &evex::VPCOMPRESSD,
            ll: VecLen::L512,
            kw: KWidth::W,
            mode: KMode::Merge,
            k: Reg::vreg(VReg(0)),
            rd: Reg::vreg(VReg(1)),
            src: Reg::vreg(VReg(2)),
            rn: Reg::vreg(VReg(3)),
            rm: Reg::vreg(VReg(3)),
            imm: 0
        }
        .wants_reuse());

        let mut decls = ModuleDecls::default();
        let callee = decls.declare_func("__forge_x86_vpcompressd_512", Signature::new(&sig, &[Type::V512]), forge_ir::Linkage::Import);
        let mut f = Function::new("test", Signature::new(&[Type::V512, Type::I16], &[Type::V512]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let a = b.append_block_param(entry, Type::V512);
        let k = b.append_block_param(entry, Type::I16);
        b.switch_to_block(entry);
        let z = b.vconst(0);
        let z = b.vconcat(z, z);
        let z = b.vconcat(z, z);
        let call = b.call(callee, &[a, z, k], &[Type::V512]);
        let r = b.func.first_result(call);
        b.ret(&[r]);
        b.seal_all_blocks();
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexK { mode: KMode::Zero, .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::VConst512 { .. })), "the zero source is folded: {:?}", c.insts);
    }

    /// Up to eight lanes a compare reads `k1` back with `kmovb` only with
    /// AVX512DQ, `kmovw` without it (the compare clears the bits above its
    /// lanes, so both are exact).
    #[test]
    fn compare_masks_of_eight_lanes_use_kmovb_only_with_dq() {
        let (f, decls) = one_call("__forge_x86_vpcmpq_mask_256_4", &[Type::V256, Type::V256], &[Type::I8]);
        let vl = X86Req::F.with(X86Req::VL);
        let c = lower_with(&f, &decls, features(vl)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::W, ll: VecLen::L256, .. })), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::B, .. })), "{:?}", c.insts);
        let c = lower_with(&f, &decls, features(vl.with(X86Req::DQ))).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexToGpr { kw: KWidth::B, ll: VecLen::L256, .. })), "{:?}", c.insts);
    }

    /// `vpmadd52{l,h}uq` accumulates into its first operand: one
    /// `EvexTern` with the instruction of the name and no immediate.
    #[test]
    fn madd52_accumulates_into_its_first_operand() {
        for (sym, ty, op, req) in [
            ("__forge_x86_vpmadd52luq_512", Type::V512, &evex::VPMADD52LUQ, X86Req::IFMA),
            ("__forge_x86_vpmadd52huq_256", Type::V256, &evex::VPMADD52HUQ, X86Req::IFMA.with(X86Req::VL)),
            ("__forge_x86_vpmadd52luq_128", Type::V128, &evex::VPMADD52LUQ, X86Req::IFMA.with(X86Req::VL)),
        ] {
            let (f, decls) = one_call(sym, &[ty, ty, ty], &[ty]);
            let c = lower_with(&f, &decls, features(req)).unwrap();
            let tern: Vec<_> = c.insts.iter().filter_map(|i| match i {
                MInst::EvexTern { op: o, imm, ra, rb, rc, .. } => Some((*o, *imm, *ra, *rb, *rc)),
                _ => None,
            }).collect();
            assert_eq!(tern.len(), 1, "`{sym}`: {:?}", c.insts);
            let (o, imm, ra, rb, rc) = tern[0];
            assert!(o.name == op.name && imm == 0, "`{sym}`: {} {imm}", o.name);
            assert!(ra != rb && rb != rc && ra != rc, "`{sym}`: three distinct operands");
        }
    }

    /// `vrndscale*` keeps its immediate (rounding and fraction bits) in its
    /// merge-masked form and in the plain form a constant all-ones mask
    /// gives.
    #[test]
    fn rndscale_keeps_its_immediate() {
        let sig = [Type::V512, Type::V512, Type::I16];
        let (f, decls) = one_call("__forge_x86_vrndscaleps_512_33", &sig, &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        let masked = |i: &MInst| matches!(i, MInst::EvexK { op, mode: KMode::Merge, imm: 33, .. } if op.name == "vrndscaleps");
        assert!(c.insts.iter().any(masked), "{:?}", c.insts);

        let mut decls = ModuleDecls::default();
        let sig = Signature::new(&[Type::V256, Type::V256, Type::I8], &[Type::V256]);
        let callee = decls.declare_func("__forge_x86_vrndscalepd_256_9", sig, forge_ir::Linkage::Import);
        let mut f = Function::new("test", Signature::new(&[Type::V256, Type::V256], &[Type::V256]));
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let a = b.append_block_param(entry, Type::V256);
        let src = b.append_block_param(entry, Type::V256);
        b.switch_to_block(entry);
        let k = b.iconst(Type::I8, 0x0f);
        let call = b.call(callee, &[a, src, k], &[Type::V256]);
        let r = b.func.first_result(call);
        b.ret(&[r]);
        b.seal_all_blocks();
        let c = lower_with(&f, &decls, features(X86Req::F.with(X86Req::VL))).unwrap();
        let plain = |i: &MInst| matches!(i, MInst::Evex { op, ll: VecLen::L256, imm: 9, .. } if op.name == "vrndscalepd");
        assert!(c.insts.iter().any(plain), "{:?}", c.insts);
        assert!(!c.insts.iter().any(|i| matches!(i, MInst::EvexK { .. })), "{:?}", c.insts);
    }

    /// The AVX512-VBMI forms put their operands where their word or
    /// unswapped siblings do: `vpermb` the index (the pseudo-op's second
    /// operand) in `vvvv` like `vpermw`, `vpermi2b` the index in the
    /// destination like `vpermi2w`, and `vpmultishiftqb` the control (its
    /// first operand) in `vvvv` like `vpshufb` its table (`vpsllvw` its
    /// data at 256 bits).
    #[test]
    fn vbmi_forms_take_their_operands_like_their_siblings() {
        let vbmi = X86Req::VBMI.with(X86Req::BW);
        let lower = |sym: &str, ty: Type, n: usize, req: X86Req| {
            let (f, decls) = one_call(sym, &vec![ty; n], &[ty]);
            let c = lower_with(&f, &decls, features(req)).unwrap_or_else(|e| panic!("`{sym}`: {e:?}"));
            let ops: Vec<_> = c
                .insts
                .iter()
                .filter_map(|i| match i {
                    MInst::Evex { op, ll, rd, rn, rm, .. } => Some((op.name, *ll, vec![*rd, *rn, *rm])),
                    MInst::EvexTern { op, ll, rd, ra, rb, rc, .. } => Some((op.name, *ll, vec![*rd, *ra, *rb, *rc])),
                    _ => None,
                })
                .collect();
            assert_eq!(ops.len(), 1, "`{sym}`: {:?}", c.insts);
            ops.into_iter().next().unwrap()
        };
        for (byte, sibling, ty, n, op, req) in [
            ("vpermvarb_512", "vpermvarw_512", Type::V512, 2, "vpermb", vbmi),
            ("vpermvarb_128", "vpermvarw_128", Type::V128, 2, "vpermb", vbmi.with(X86Req::VL)),
            ("vpermi2b_256", "vpermi2w_256", Type::V256, 3, "vpermi2b", vbmi.with(X86Req::VL)),
            ("vpmultishiftqb_512", "vpshufb_512", Type::V512, 2, "vpmultishiftqb", vbmi),
            ("vpmultishiftqb_256", "vpsllvw_256", Type::V256, 2, "vpmultishiftqb", vbmi.with(X86Req::VL)),
        ] {
            let (name, ll, regs) = lower(&format!("__forge_x86_{byte}"), ty, n, req);
            let (_, sibling_ll, sibling_regs) = lower(&format!("__forge_x86_{sibling}"), ty, n, req);
            assert_eq!(name, op, "`{byte}`");
            assert_eq!((ll, regs), (sibling_ll, sibling_regs), "`{byte}` and `{sibling}`");
        }
    }

    #[test]
    fn masked_loads_and_stores_are_memory_operations() {
        let (f, decls) = one_call("__forge_x86_maskload_epi32_512", &[Type::PTR, Type::I16, Type::V512], &[Type::V512]);
        let c = lower_with(&f, &decls, features(X86Req::F)).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexMaskLoad { merge: true, .. })));
        let (f, decls) = one_call("__forge_x86_maskstore_epi8_256", &[Type::PTR, Type::I32, Type::V256], &[]);
        let c = lower_with(&f, &decls, features(X86Req::BW.with(X86Req::VL))).unwrap();
        assert!(c.insts.iter().any(|i| matches!(i, MInst::EvexMaskStore { kw: KWidth::D, ll: VecLen::L256, .. })));
    }
}
