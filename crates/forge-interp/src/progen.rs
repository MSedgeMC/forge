//! Random Forge IR program generator for differential testing.
//!
//! Programs are built with the SSA builder from structured statements
//! (assignments, if/else, bounded loops, switches, early returns, bounds-check
//! style panics, stack slot and global memory traffic, memcpy/memset, calls,
//! indirect calls, bounded recursion, 128-bit vector values and every
//! lane-wise vector instruction), so they always terminate and avoid
//! undefined behaviour in most runs (divisors are made non-zero, indices are
//! masked into bounds). Every generated module passes the verifier.

use forge_ir::builder::{FunctionBuilder, SsaState, Variable};
use forge_ir::*;

use crate::Val;

/// SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x5DEE_CE66_D1CE_4E5B)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (n > 0).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len() as u64) as usize]
    }
}

#[derive(Clone, Debug)]
pub struct GenConfig {
    /// Number of functions; each may call the previous ones.
    pub funcs: usize,
    /// Statement budget per function.
    pub stmts: usize,
    /// Maximum nesting of control-flow statements.
    pub max_nest: usize,
    pub floats: bool,
    pub memory: bool,
    pub calls: bool,
    pub loops: bool,
    /// Use i128 values.
    pub wide: bool,
    /// Use v128 values and the vector instructions.
    pub vectors: bool,
    /// Slots that live for a few statements only, between lifetime markers
    /// (off by default: the programs of a seed stay what they were).
    pub scopes: bool,
}

impl Default for GenConfig {
    fn default() -> Self {
        GenConfig {
            funcs: 3,
            stmts: 24,
            max_nest: 3,
            floats: true,
            memory: true,
            calls: true,
            loops: true,
            wide: true,
            vectors: true,
            scopes: false,
        }
    }
}

/// A generated module plus the calls to run on it.
pub struct TestProgram {
    pub module: Module,
    pub cases: Vec<(FuncId, Vec<Val>)>,
}

struct Imports {
    sink: FuncId,
    sink_mem: FuncId,
    clobber: FuncId,
    panic: FuncId,
    ext: FuncId,
    g: DataId,
    ro: DataId,
}

const G_SIZE: u32 = 64;

pub fn generate(seed: u64, cfg: &GenConfig) -> TestProgram {
    let mut rng = Rng::new(seed);
    let mut m = Module::new();
    let sink = m.declare_func("sink", Signature::new(&[Type::I64], &[]), Linkage::Import);
    let sink_mem = m.declare_func("sink_mem", Signature::new(&[Type::PTR, Type::I64], &[]), Linkage::Import);
    let clobber = m.declare_func("clobber", Signature::new(&[Type::PTR, Type::I64], &[]), Linkage::Import);
    let panic = m.declare_func("panic_bounds", Signature::new(&[Type::I64, Type::I64], &[]), Linkage::Import);
    m.decls.funcs[panic.index()].noreturn = true;
    m.decls.funcs[panic.index()].cold = true;
    let ext = m.declare_func("ext_val", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Import);
    let g = m.declare_data("g", Linkage::Local, DataKind::Writable);
    let gbytes: Vec<u8> = (0..G_SIZE).map(|_| rng.next_u64() as u8).collect();
    m.decls.define_data(g, 8, gbytes, vec![]);
    let ro = m.declare_data("ro", Linkage::Local, DataKind::ReadOnly);
    let robytes: Vec<u8> = (0..G_SIZE).map(|_| rng.next_u64() as u8).collect();
    m.decls.define_data(ro, 8, robytes, vec![]);
    let imports = Imports { sink, sink_mem, clobber, panic, ext, g, ro };

    let mut funcs: Vec<FuncId> = Vec::new();
    let mut ssa = SsaState::default();
    let nfuncs = cfg.funcs.max(1);
    for k in 0..nfuncs {
        let is_entry = k + 1 == nfuncs;
        let mut params = Vec::new();
        let np = 1 + rng.below(4) as usize;
        for i in 0..np {
            params.push(if i == 0 && rng.chance(3, 4) { Type::I64 } else { rand_type(&mut rng, cfg) });
        }
        let mut rets = vec![rand_type(&mut rng, cfg)];
        if rng.chance(1, 4) {
            rets.push(rand_type(&mut rng, cfg));
        }
        let linkage = if is_entry || rng.chance(1, 4) { Linkage::Export } else { Linkage::Local };
        let id = m.declare_func(&format!("f{k}"), Signature::new(&params, &rets), linkage);
        let d = &mut m.decls.funcs[id.index()];
        d.inline = *rng.pick(&[InlineHint::None, InlineHint::None, InlineHint::Hint, InlineHint::Always, InlineHint::Never]);
        let mut func = Function::new(format!("f{k}"), Signature::new(&params, &rets));
        {
            let b = FunctionBuilder::new(&mut func, &mut ssa);
            let lo = funcs.len().saturating_sub(48);
            let callees: Vec<(FuncId, Signature)> =
                funcs[lo..].iter().map(|&f| (f, m.decls.func(f).sig.clone())).collect();
            let mut fg = FnGen {
                b,
                rng: &mut rng,
                cfg,
                vars: Vec::new(),
                ro_vars: Vec::new(),
                slots: Vec::new(),
                budget: cfg.stmts,
                callees,
                imp: &imports,
                self_id: id,
                rets: rets.clone(),
                entry_params: Vec::new(),
                vvars: Vec::new(),
            };
            fg.gen_body(&params);
            fg.b.finalize();
        }
        m.define_func(id, func);
        funcs.push(id);
    }

    let mut cases = Vec::new();
    for &f in &funcs {
        if m.decls.func(f).linkage != Linkage::Export {
            continue;
        }
        let sig = m.decls.func(f).sig.clone();
        for _ in 0..3 {
            let args = sig.params.iter().map(|p| rand_val(&mut rng, p.ty)).collect();
            cases.push((f, args));
        }
    }
    TestProgram { module: m, cases }
}

fn rand_type(rng: &mut Rng, cfg: &GenConfig) -> Type {
    loop {
        let t = *rng.pick(&[Type::I64, Type::I64, Type::I32, Type::I32, Type::I8, Type::I16, Type::I128, Type::F64, Type::F32]);
        if t.is_float() && !cfg.floats {
            continue;
        }
        if t == Type::I128 && !cfg.wide {
            continue;
        }
        return t;
    }
}

fn interesting_int(rng: &mut Rng, ty: Type) -> u128 {
    let w = ty.bits();
    let max = crate::mask(ty, u128::MAX);
    match rng.below(12) {
        0 => 0,
        1 => 1,
        2 => max,
        3 => max >> 1,
        4 => 1u128 << (w - 1),
        5 => 1u128 << rng.below(w as u64),
        6 => (1u128 << rng.below(w as u64)).wrapping_sub(1) & max,
        7 => rng.below(16) as u128,
        8 => crate::mask(ty, (rng.below(16) as u128).wrapping_neg()),
        _ => crate::mask(ty, (rng.next_u64() as u128) | ((rng.next_u64() as u128) << 64)),
    }
}

fn interesting_float(rng: &mut Rng) -> f64 {
    match rng.below(14) {
        0 => 0.0,
        1 => -0.0,
        2 => 1.0,
        3 => -1.5,
        4 => f64::NAN,
        5 => f64::INFINITY,
        6 => f64::NEG_INFINITY,
        7 => 0.5,
        8 => 1e10,
        9 => -3e-5,
        10 => 2.5,
        11 => 4294967296.0,
        _ => (rng.next_u64() as i64 as f64) / (1u64 << rng.below(64)) as f64,
    }
}

pub fn rand_val(rng: &mut Rng, ty: Type) -> Val {
    match ty {
        Type::F32 => Val::f32(interesting_float(rng) as f32),
        Type::F64 => Val::f64(interesting_float(rng)),
        Type::V256 => Val::v256(interesting_int(rng, Type::V128), interesting_int(rng, Type::V128)),
        Type::V512 => Val::v512(std::array::from_fn(|_| interesting_int(rng, Type::V128))),
        _ => Val::new(ty, interesting_int(rng, ty)),
    }
}

struct FnGen<'a, 'b> {
    b: FunctionBuilder<'b>,
    rng: &'a mut Rng,
    cfg: &'a GenConfig,
    /// Assignable variables.
    vars: Vec<(Variable, Type)>,
    /// Read-only variables (loop counters).
    ro_vars: Vec<(Variable, Type)>,
    slots: Vec<(StackSlot, u32)>,
    budget: usize,
    callees: Vec<(FuncId, Signature)>,
    imp: &'a Imports,
    self_id: FuncId,
    rets: Vec<Type>,
    entry_params: Vec<Value>,
    /// v128 variables (kept apart from `vars`: scalar statements never see them).
    vvars: Vec<Variable>,
}

impl FnGen<'_, '_> {
    fn gen_body(&mut self, params: &[Type]) {
        let entry = self.b.create_block();
        for &t in params {
            let p = self.b.append_block_param(entry, t);
            self.entry_params.push(p);
        }
        self.b.switch_to_block(entry);
        self.b.seal_block(entry);
        for (i, &t) in params.iter().enumerate() {
            let v = self.b.declare_var(t);
            let p = self.entry_params[i];
            self.b.def_var(v, p);
            self.vars.push((v, t));
        }
        let extra = 2 + self.rng.below(3);
        for _ in 0..extra {
            let t = rand_type(self.rng, self.cfg);
            let v = self.b.declare_var(t);
            let c = self.konst(t);
            self.b.def_var(v, c);
            self.vars.push((v, t));
        }
        if self.cfg.vectors {
            for _ in 0..1 + self.rng.below(3) {
                let v = self.b.declare_var(Type::V128);
                let c = self.vconst_any();
                self.b.def_var(v, c);
                self.vvars.push(v);
            }
        }
        if self.cfg.memory {
            let n = 1 + self.rng.below(3);
            for _ in 0..n {
                let size = 16 + 8 * self.rng.below(7) as u32;
                let s = self.b.func.create_stack_slot(size, 8);
                self.slots.push((s, size));
                // Always initialize: reading uninitialized stack memory is UB
                // (and its value changes once the function is inlined into a loop).
                let a = self.b.stack_addr(s, 0);
                if self.rng.chance(1, 2) {
                    let z = self.b.iconst(Type::I8, self.rng.below(256) as i64);
                    let l = self.b.iconst(Type::I64, size as i64);
                    self.b.memop(MemOpKind::Set, a, z, l);
                } else {
                    for k in 0..size / 8 {
                        let v = self.konst(Type::I64);
                        self.b.store(MemFlags::trusted(), v, a, (k * 8) as i32);
                    }
                }
            }
        }
        // Bounded self-recursion on the first parameter.
        if self.cfg.calls && params.first() == Some(&Type::I64) && self.rng.chance(1, 5) {
            self.recursion();
        }
        self.stmts(0);
        if !self.b.is_filled() {
            self.ret();
        }
    }

    fn recursion(&mut self) {
        let p0 = self.entry_params[0];
        let seven = self.b.iconst(Type::I64, 7);
        let n = self.b.band(p0, seven);
        let zero = self.b.iconst(Type::I64, 0);
        let c = self.b.icmp(IntCC::Ne, n, zero);
        let then_b = self.b.create_block();
        let join = self.b.create_block();
        self.b.brif(c, then_b, &[], join, &[]);
        self.b.switch_to_block(then_b);
        self.b.seal_block(then_b);
        let one = self.b.iconst(Type::I64, 1);
        let n1 = self.b.isub(n, one);
        let sig = self.b.func.sig.clone();
        let mut args = vec![n1];
        for p in &sig.params[1..] {
            args.push(self.expr(p.ty, 1));
        }
        let rets: Vec<Type> = sig.returns.iter().map(|r| r.ty).collect();
        let call = self.b.call(self.self_id, &args, &rets);
        let r0 = self.b.func.first_result(call);
        self.assign_value(r0);
        self.b.jump(join, &[]);
        self.b.switch_to_block(join);
        self.b.seal_block(join);
    }

    fn konst(&mut self, t: Type) -> Value {
        if t.is_float() {
            let x = interesting_float(self.rng);
            if t == Type::F32 { self.b.f32const(x as f32) } else { self.b.f64const(x) }
        } else {
            let bits = interesting_int(self.rng, t);
            let imm = if t == Type::I128 { bits as u64 as i64 } else { bits as i64 };
            self.b.iconst(t, imm)
        }
    }

    fn all_vars(&self) -> Vec<(Variable, Type)> {
        self.vars.iter().chain(self.ro_vars.iter()).copied().collect()
    }

    /// A value of type `t` built from variables and constants.
    fn leaf(&mut self, t: Type) -> Value {
        let cands: Vec<Variable> = self.all_vars().iter().filter(|(_, vt)| *vt == t).map(|(v, _)| *v).collect();
        if !cands.is_empty() && self.rng.chance(4, 5) {
            let v = *self.rng.pick(&cands);
            return self.b.use_var(v);
        }
        if self.rng.chance(1, 2) {
            // Convert another variable.
            let all = self.all_vars();
            let (v, vt) = *self.rng.pick(&all);
            let x = self.b.use_var(v);
            return self.convert(x, vt, t);
        }
        self.konst(t)
    }

    fn convert(&mut self, x: Value, from: Type, to: Type) -> Value {
        if from == to {
            return x;
        }
        match (from.is_float(), to.is_float()) {
            (false, false) => {
                if to.bits() > from.bits() {
                    let op = if self.rng.chance(1, 2) { UnaryOp::Sext } else { UnaryOp::Uext };
                    self.b.unary(op, to, x)
                } else {
                    self.b.unary(UnaryOp::Trunc, to, x)
                }
            }
            (false, true) => {
                if from.bits() == to.bits() && self.rng.chance(1, 3) {
                    self.b.unary(UnaryOp::Bitcast, to, x)
                } else {
                    let op = if self.rng.chance(1, 2) { UnaryOp::SToF } else { UnaryOp::UToF };
                    self.b.unary(op, to, x)
                }
            }
            (true, false) => {
                if from.bits() == to.bits() && self.rng.chance(1, 3) {
                    self.b.unary(UnaryOp::Bitcast, to, x)
                } else {
                    let op = if self.rng.chance(1, 2) { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                    self.b.unary(op, to, x)
                }
            }
            (true, true) => {
                if to == Type::F64 {
                    self.b.unary(UnaryOp::FPromote, to, x)
                } else {
                    self.b.unary(UnaryOp::FDemote, to, x)
                }
            }
        }
    }

    fn expr(&mut self, t: Type, depth: usize) -> Value {
        if depth >= 3 || self.rng.chance(1, 4) {
            return self.leaf(t);
        }
        if t.is_float() {
            return self.fexpr(t, depth);
        }
        let d = depth + 1;
        match self.rng.below(if self.cfg.vectors && t != Type::I128 { 22 } else { 20 }) {
            20..=21 => self.vec_to_scalar(t, d),
            0..=5 => {
                let op = *self.rng.pick(&[
                    BinaryOp::Iadd,
                    BinaryOp::Isub,
                    BinaryOp::Imul,
                    BinaryOp::Band,
                    BinaryOp::Bor,
                    BinaryOp::Bxor,
                    BinaryOp::Ishl,
                    BinaryOp::Ushr,
                    BinaryOp::Sshr,
                    BinaryOp::Rotl,
                    BinaryOp::Rotr,
                    BinaryOp::Smin,
                    BinaryOp::Smax,
                    BinaryOp::Umin,
                    BinaryOp::Umax,
                    BinaryOp::Umulhi,
                    BinaryOp::Smulhi,
                ]);
                let a = self.expr(t, d);
                let b = if self.rng.chance(1, 2) { self.konst(t) } else { self.expr(t, d) };
                self.b.binary(op, a, b)
            }
            6..=7 => {
                // Division by a constant (strength reduction target).
                let op = *self.rng.pick(&[BinaryOp::Udiv, BinaryOp::Urem, BinaryOp::Sdiv, BinaryOp::Srem]);
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let mut c: i128 = *self.rng.pick(&[2, 3, 5, 6, 7, 8, 10, 12, 16, 25, 100, 641, 1000, 7919, 65536, 3, 9]);
                if self.rng.chance(1, 5) {
                    c = (self.rng.next_u64() >> self.rng.below(64)) as i128 | 1;
                }
                if signed && self.rng.chance(1, 3) {
                    c = -c;
                }
                let bits = crate::mask(t, c as u128);
                if bits == 0 || (signed && crate::sext(t, bits) == -1) {
                    return self.leaf(t);
                }
                let a = self.expr(t, d);
                let imm = if t == Type::I128 { crate::sext(t, bits) as i64 } else { bits as i64 };
                if t == Type::I128 && crate::sext(t, bits) != imm as i128 {
                    return a;
                }
                let k = self.b.iconst(t, imm);
                self.b.binary(op, a, k)
            }
            8 => {
                // Division by a variable made safe.
                let op = *self.rng.pick(&[BinaryOp::Udiv, BinaryOp::Urem, BinaryOp::Sdiv, BinaryOp::Srem]);
                let a = self.expr(t, d);
                let y = self.expr(t, d);
                let one = self.b.iconst(t, 1);
                let y1 = self.b.bor(y, one);
                let max = crate::mask(t, u128::MAX) >> 1;
                let maxv = if t == Type::I128 { self.b.iconst(t, i64::MAX) } else { self.b.iconst(t, max as i64) };
                let y2 = self.b.band(y1, maxv);
                self.b.binary(op, a, y2)
            }
            9..=10 => {
                let op = *self.rng.pick(&[
                    UnaryOp::Ineg,
                    UnaryOp::Bnot,
                    UnaryOp::Clz,
                    UnaryOp::Ctz,
                    UnaryOp::Popcnt,
                    UnaryOp::Bswap,
                    UnaryOp::Bitrev,
                ]);
                let a = self.expr(t, d);
                self.b.unary(op, t, a)
            }
            11..=12 => {
                let ot = rand_type(self.rng, self.cfg);
                let a = self.expr(ot, d);
                self.convert(a, ot, t)
            }
            13..=14 => {
                let c = self.cond(d);
                let a = self.expr(t, d);
                let b = self.expr(t, d);
                self.b.select(c, a, b)
            }
            15 => {
                let op = *self.rng.pick(OverflowOp::ALL);
                let a = self.expr(t, d);
                let b = self.expr(t, d);
                let (v, o) = self.b.overflow(op, a, b);
                let o = self.convert(o, Type::I8, t);
                self.b.bxor(v, o)
            }
            16 => {
                // Masked value compared against a constant bound (range facts).
                let a = self.expr(t, d);
                let m = self.b.iconst(t, *self.rng.pick(&[1, 3, 7, 15, 255]));
                let x = self.b.band(a, m);
                let c = self.b.icmp_imm(*self.rng.pick(&[IntCC::Ult, IntCC::Ule, IntCC::Ugt, IntCC::Eq]), x, 16);
                let k = self.konst(t);
                self.b.select(c, x, k)
            }
            _ => {
                // Reassociation fodder: ((a + c1) + c2) - c3
                let a = self.expr(t, d);
                let c1 = self.konst(t);
                let c2 = self.konst(t);
                let x = self.b.iadd(a, c1);
                let y = self.b.iadd(x, c2);
                let c3 = self.konst(t);
                self.b.isub(y, c3)
            }
        }
    }

    fn fexpr(&mut self, t: Type, depth: usize) -> Value {
        let d = depth + 1;
        match self.rng.below(if self.cfg.vectors { 11 } else { 10 }) {
            10 => self.vec_to_scalar(t, d),
            0..=4 => {
                let op = *self.rng.pick(&[
                    BinaryOp::Fadd,
                    BinaryOp::Fsub,
                    BinaryOp::Fmul,
                    BinaryOp::Fdiv,
                    BinaryOp::Fmin,
                    BinaryOp::Fmax,
                    BinaryOp::Fcopysign,
                ]);
                let a = self.expr(t, d);
                let b = self.expr(t, d);
                self.b.binary(op, a, b)
            }
            5..=6 => {
                let op = *self.rng.pick(&[
                    UnaryOp::Fneg,
                    UnaryOp::Fabs,
                    UnaryOp::Sqrt,
                    UnaryOp::Floor,
                    UnaryOp::Ceil,
                    UnaryOp::FTrunc,
                    UnaryOp::Nearest,
                    UnaryOp::Round,
                ]);
                let a = self.expr(t, d);
                self.b.unary(op, t, a)
            }
            7 => {
                let ot = rand_type(self.rng, self.cfg);
                let a = self.expr(ot, d);
                self.convert(a, ot, t)
            }
            _ => {
                let c = self.cond(d);
                let a = self.expr(t, d);
                let b = self.expr(t, d);
                self.b.select(c, a, b)
            }
        }
    }

    /// An i8 0/1 condition.
    fn cond(&mut self, depth: usize) -> Value {
        let t = rand_type(self.rng, self.cfg);
        let a = self.expr(t, depth + 1);
        let b = if self.rng.chance(1, 2) { self.konst(t) } else { self.expr(t, depth + 1) };
        if t.is_float() {
            let cc = *self.rng.pick(FloatCC::ALL);
            self.b.fcmp(cc, a, b)
        } else {
            let cc = *self.rng.pick(IntCC::ALL);
            self.b.icmp(cc, a, b)
        }
    }

    fn assign_value(&mut self, v: Value) {
        let t = self.b.func.value_type(v);
        let cands: Vec<Variable> = self.vars.iter().filter(|(_, vt)| *vt == t).map(|(x, _)| *x).collect();
        if let Some(&var) = cands.first() {
            let var = if cands.len() > 1 { *self.rng.pick(&cands) } else { var };
            self.b.def_var(var, v);
        } else {
            let var = self.b.declare_var(t);
            self.b.def_var(var, v);
            self.vars.push((var, t));
        }
    }

    fn stmts(&mut self, nest: usize) {
        let n = 1 + self.rng.below(5);
        for _ in 0..n {
            if self.budget == 0 || self.b.is_filled() {
                return;
            }
            self.budget -= 1;
            self.stmt(nest);
        }
    }

    fn stmt(&mut self, nest: usize) {
        let can_nest = nest < self.cfg.max_nest;
        if self.cfg.scopes && self.cfg.memory && can_nest && self.rng.chance(1, 6) {
            self.scoped_slot(nest);
            return;
        }
        let k = self.rng.below(if self.cfg.vectors { 37 } else { 33 });
        match k {
            33..=34 => {
                let v = *self.rng.pick(&self.vvars);
                let x = self.vexpr(0);
                self.b.def_var(v, x);
            }
            35 if self.cfg.memory => self.vec_mem_stmt(),
            36 if self.cfg.loops && can_nest => self.vec_loop(nest),
            24 if can_nest => self.rel_chain(nest),
            25 if self.cfg.memory => self.punning(),
            26 if self.cfg.memory && self.cfg.calls => self.store_call_store(),
            27 if can_nest => self.repeated_cond(nest),
            28 if self.cfg.memory && can_nest => self.forward_across_diamond(nest),
            29..=30 if can_nest => self.tag_match(nest),
            0..=6 => {
                let (var, t) = *self.rng.pick(&self.vars.clone());
                let v = self.expr(t, 0);
                self.b.def_var(var, v);
            }
            7..=8 if can_nest => self.if_else(nest),
            9 if can_nest && self.cfg.loops => self.counted_loop(nest),
            10 if can_nest => self.switch(nest),
            11..=13 if self.cfg.memory => self.mem_stmt(),
            14 if self.cfg.memory => self.global_stmt(),
            15 if self.cfg.calls => self.call_stmt(),
            16 => {
                let (var, t) = *self.rng.pick(&self.all_vars());
                let x = self.b.use_var(var);
                let x = if t == Type::I64 { x } else { self.convert(x, t, Type::I64) };
                self.b.call(self.imp.sink, &[x], &[]);
            }
            17 if can_nest => self.bounds_check(nest),
            18 if can_nest => self.early_return(),
            19 if self.cfg.calls => {
                let x = self.expr(Type::I64, 1);
                let c = self.b.call(self.imp.ext, &[x], &[Type::I64]);
                let r = self.b.func.first_result(c);
                self.assign_value(r);
            }
            _ => {
                let (var, t) = *self.rng.pick(&self.vars.clone());
                let v = self.expr(t, 0);
                self.b.def_var(var, v);
            }
        }
    }

    /// A slot that lives for the statements of a scope (MIR's `StorageLive`
    /// .. `StorageDead`): started, filled, used by them like the others
    /// (escaping to `sink_mem` and `clobber`), and ended where they do not
    /// leave the function. Nothing uses it afterwards.
    fn scoped_slot(&mut self, nest: usize) {
        let size = 16 + 8 * self.rng.below(7) as u32;
        let s = self.b.func.create_stack_slot(size, 8);
        self.b.lifetime(LifetimeKind::Start, s);
        let a = self.b.stack_addr(s, 0);
        if self.rng.chance(1, 2) {
            let z = self.b.iconst(Type::I8, self.rng.below(256) as i64);
            let l = self.b.iconst(Type::I64, size as i64);
            self.b.memop(MemOpKind::Set, a, z, l);
        } else {
            for k in 0..size / 8 {
                let v = self.expr(Type::I64, 1);
                self.b.store(MemFlags::trusted(), v, a, (k * 8) as i32);
            }
        }
        self.slots.push((s, size));
        self.stmts(nest + 1);
        self.slots.retain(|&(x, _)| x != s);
        if !self.b.is_filled() {
            self.b.lifetime(LifetimeKind::End, s);
        }
    }

    fn if_else(&mut self, nest: usize) {
        let c = self.cond(0);
        let then_b = self.b.create_block();
        let else_b = self.b.create_block();
        let join = self.b.create_block();
        if self.rng.chance(1, 8) {
            self.b.set_cold(else_b);
        }
        self.b.brif(c, then_b, &[], else_b, &[]);
        self.b.switch_to_block(then_b);
        self.b.seal_block(then_b);
        self.stmts(nest + 1);
        let mut preds = 0;
        if !self.b.is_filled() {
            self.b.jump(join, &[]);
            preds += 1;
        }
        self.b.switch_to_block(else_b);
        self.b.seal_block(else_b);
        if self.rng.chance(2, 3) {
            self.stmts(nest + 1);
        }
        if !self.b.is_filled() {
            self.b.jump(join, &[]);
            preds += 1;
        }
        self.b.switch_to_block(join);
        self.b.seal_block(join);
        if preds == 0 {
            // Both arms returned: the join is unreachable; end it.
            self.ret();
        }
    }

    fn early_return(&mut self) {
        let c = self.cond(0);
        let then_b = self.b.create_block();
        let join = self.b.create_block();
        self.b.brif(c, then_b, &[], join, &[]);
        self.b.switch_to_block(then_b);
        self.b.seal_block(then_b);
        self.ret();
        self.b.switch_to_block(join);
        self.b.seal_block(join);
    }

    fn ret(&mut self) {
        let rets = self.rets.clone();
        let vals: Vec<Value> = rets.iter().map(|&t| self.expr(t, 1)).collect();
        self.b.ret(&vals);
    }

    fn counted_loop(&mut self, nest: usize) {
        let i = self.b.declare_var(Type::I64);
        let z = self.b.iconst(Type::I64, 0);
        self.b.def_var(i, z);
        let n = if self.rng.chance(1, 2) {
            self.b.iconst(Type::I64, self.rng.below(7) as i64)
        } else {
            let x = self.expr(Type::I64, 1);
            let m = self.b.iconst(Type::I64, 7);
            self.b.band(x, m)
        };
        let header = self.b.create_block();
        let body = self.b.create_block();
        let exit = self.b.create_block();
        self.b.jump(header, &[]);
        self.b.switch_to_block(header);
        let iv = self.b.use_var(i);
        let c = self.b.icmp(IntCC::Ult, iv, n);
        self.b.brif(c, body, &[], exit, &[]);
        self.b.switch_to_block(body);
        self.b.seal_block(body);
        self.ro_vars.push((i, Type::I64));
        self.stmts(nest + 1);
        // Optional `break`.
        if !self.b.is_filled() && self.rng.chance(1, 5) {
            let c = self.cond(1);
            let cont = self.b.create_block();
            self.b.brif(c, exit, &[], cont, &[]);
            self.b.switch_to_block(cont);
            self.b.seal_block(cont);
        }
        self.ro_vars.pop();
        if !self.b.is_filled() {
            let iv = self.b.use_var(i);
            let one = self.b.iconst(Type::I64, 1);
            let next = self.b.iadd(iv, one);
            self.b.def_var(i, next);
            self.b.jump(header, &[]);
        }
        self.b.seal_block(header);
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
    }

    fn switch(&mut self, nest: usize) {
        let t = *self.rng.pick(&[Type::I8, Type::I32, Type::I64]);
        let x = self.expr(t, 1);
        let m = self.b.iconst(t, 3);
        let sel = self.b.band(x, m);
        let ncase = 1 + self.rng.below(3) as usize;
        let blocks: Vec<Block> = (0..ncase).map(|_| self.b.create_block()).collect();
        let default = self.b.create_block();
        let join = self.b.create_block();
        let cases: Vec<(u64, Block)> = blocks.iter().enumerate().map(|(i, &b)| (i as u64, b)).collect();
        self.b.switch(sel, &cases, default);
        let mut any = false;
        for &blk in blocks.iter().chain(std::iter::once(&default)) {
            self.b.switch_to_block(blk);
            self.b.seal_block(blk);
            if self.rng.chance(3, 4) {
                self.stmts(nest + 1);
            }
            if !self.b.is_filled() {
                self.b.jump(join, &[]);
                any = true;
            }
        }
        self.b.switch_to_block(join);
        self.b.seal_block(join);
        if !any {
            self.ret();
        }
    }

    fn bounds_check(&mut self, _nest: usize) {
        let idx = self.expr(Type::I64, 1);
        let len = if self.rng.chance(1, 2) {
            self.b.iconst(Type::I64, 1 + self.rng.below(64) as i64)
        } else {
            self.expr(Type::I64, 2)
        };
        let c = self.b.icmp(IntCC::Ult, idx, len);
        let ok = self.b.create_block();
        let panic = self.b.create_block();
        self.b.set_cold(panic);
        self.b.brif(c, ok, &[], panic, &[]);
        self.b.switch_to_block(panic);
        self.b.seal_block(panic);
        self.b.call(self.imp.panic, &[idx, len], &[]);
        self.b.trap(1);
        self.b.switch_to_block(ok);
        self.b.seal_block(ok);
        // Use the index: a second (redundant) check plus a memory access.
        let c2 = self.b.icmp(IntCC::Ult, idx, len);
        let x = self.convert(c2, Type::I8, Type::I64);
        let s = self.b.iadd(idx, x);
        self.b.call(self.imp.sink, &[s], &[]);
    }

    /// `if a cc1 b { use(a cc2 b) } else { use(b cc3 a) }`: dominating
    /// condition facts.
    fn rel_chain(&mut self, nest: usize) {
        let t = *self.rng.pick(&[Type::I64, Type::I32, Type::I8]);
        let a = self.expr(t, 2);
        let b = if self.rng.chance(1, 3) { self.konst(t) } else { self.expr(t, 2) };
        let cc1 = *self.rng.pick(IntCC::ALL);
        let c = self.b.icmp(cc1, a, b);
        let then_b = self.b.create_block();
        let else_b = self.b.create_block();
        let join = self.b.create_block();
        self.b.brif(c, then_b, &[], else_b, &[]);
        for blk in [then_b, else_b] {
            self.b.switch_to_block(blk);
            self.b.seal_block(blk);
            for _ in 0..2 {
                let cc = *self.rng.pick(IntCC::ALL);
                let x = if self.rng.chance(1, 2) { self.b.icmp(cc, a, b) } else { self.b.icmp(cc, b, a) };
                let y = self.b.unary(UnaryOp::Uext, Type::I64, x);
                let k = self.b.iconst(Type::I64, 1 + self.rng.below(1000) as i64);
                let z = self.b.imul(y, k);
                self.b.call(self.imp.sink, &[z], &[]);
            }
            // Overflow checks on the compared value (`i + k` inside `i < n`).
            for _ in 0..2 {
                let op = *self.rng.pick(&[OverflowOp::Uadd, OverflowOp::Sadd, OverflowOp::Uadd, OverflowOp::Sadd, OverflowOp::Usub]);
                let k = self.b.iconst(t, *self.rng.pick(&[1i64, 1, 2, 3, 100, -1]));
                let x = if self.rng.chance(1, 4) { b } else { a };
                let (v, o) = self.b.overflow(op, x, k);
                let o64 = self.b.unary(UnaryOp::Uext, Type::I64, o);
                self.b.call(self.imp.sink, &[o64], &[]);
                let v64 = self.convert(v, t, Type::I64);
                self.b.call(self.imp.sink, &[v64], &[]);
            }
            if self.rng.chance(1, 3) {
                self.stmts(nest + 1);
            }
            if !self.b.is_filled() {
                self.b.jump(join, &[]);
            }
        }
        self.b.switch_to_block(join);
        self.b.seal_block(join);
    }

    /// Stores and loads of different sizes/types at overlapping offsets of
    /// one stack slot (little-endian punning).
    fn punning(&mut self) {
        let (s, size) = *self.rng.pick(&self.slots.clone());
        let o = (self.rng.below((size / 8) as u64) * 8) as i32;
        let wide = *self.rng.pick(&[Type::I64, Type::F64, Type::I32, Type::I64]);
        let v = self.expr(wide, 1);
        let a = self.b.stack_addr(s, 0);
        self.b.store(MemFlags::trusted(), v, a, o);
        for _ in 0..1 + self.rng.below(3) {
            let nt = *self.rng.pick(&[Type::I8, Type::I16, Type::I32, Type::F32, Type::I64]);
            if nt.bytes() > wide.bytes() || self.rng.chance(1, 3) {
                // Partial overwrite.
                let pt = *self.rng.pick(&[Type::I8, Type::I16]);
                let po = o + self.rng.below((wide.bytes() - pt.bytes() + 1) as u64) as i32;
                let pv = self.expr(pt, 2);
                self.b.store(MemFlags::trusted(), pv, a, po);
                continue;
            }
            let lo = o + (self.rng.below(((wide.bytes() - nt.bytes()) / nt.bytes().min(2) + 1) as u64) as i32) * nt.bytes().min(2) as i32;
            let x = self.b.load(nt, MemFlags::trusted(), a, lo);
            self.assign_value(x);
        }
        if self.rng.chance(1, 2) {
            let x = self.b.load(wide, MemFlags::trusted(), a, o);
            self.assign_value(x);
        }
    }

    /// store; call (that may read/write memory); store to the same place;
    /// plus a redundant load.
    fn store_call_store(&mut self) {
        let use_slot = self.rng.chance(1, 2);
        let (addr, len) = if use_slot {
            let (s, size) = *self.rng.pick(&self.slots.clone());
            (self.b.stack_addr(s, 0), size)
        } else {
            (self.b.symbol_addr(Symbol::Data(self.imp.g), 0), G_SIZE)
        };
        let off = (self.rng.below((len / 8) as u64) * 8) as i32;
        let v1 = self.expr(Type::I64, 1);
        self.b.store(MemFlags::trusted(), v1, addr, off);
        let l = self.b.iconst(Type::I64, len as i64);
        match self.rng.below(4) {
            0 => {
                self.b.call(self.imp.sink_mem, &[addr, l], &[]);
            }
            1 => {
                self.b.call(self.imp.clobber, &[addr, l], &[]);
            }
            2 => {
                let x = self.b.load(Type::I64, MemFlags::trusted(), addr, off);
                self.b.call(self.imp.sink, &[x], &[]);
            }
            _ => {
                self.call_stmt();
            }
        }
        if self.rng.chance(1, 2) {
            let x = self.b.load(Type::I64, MemFlags::trusted(), addr, off);
            self.assign_value(x);
        }
        let v2 = self.expr(Type::I64, 1);
        self.b.store(MemFlags::trusted(), v2, addr, off);
        if self.rng.chance(1, 2) {
            self.b.call(self.imp.sink_mem, &[addr, l], &[]);
        }
    }

    /// `c = cond; if c {..}; if c { if c {..} }`
    fn repeated_cond(&mut self, nest: usize) {
        let c = self.cond(1);
        for _ in 0..2 {
            let then_b = self.b.create_block();
            let join = self.b.create_block();
            self.b.brif(c, then_b, &[], join, &[]);
            self.b.switch_to_block(then_b);
            self.b.seal_block(then_b);
            let x = self.b.select(c, self.entry_params[0], self.entry_params[0]);
            let _ = x;
            let s = self.b.unary(UnaryOp::Uext, Type::I64, c);
            self.b.call(self.imp.sink, &[s], &[]);
            if self.rng.chance(1, 2) {
                self.stmts(nest + 1);
            }
            if !self.b.is_filled() {
                self.b.jump(join, &[]);
            }
            self.b.switch_to_block(join);
            self.b.seal_block(join);
        }
    }

    /// store g; diamond of pure code (or a call on one side); load g.
    fn forward_across_diamond(&mut self, _nest: usize) {
        let g = self.b.symbol_addr(Symbol::Data(self.imp.g), 0);
        let off = (self.rng.below((G_SIZE / 8) as u64) * 8) as i32;
        let v = self.expr(Type::I64, 1);
        self.b.store(MemFlags::trusted(), v, g, off);
        let c = self.cond(1);
        let t = self.b.create_block();
        let e = self.b.create_block();
        let j = self.b.create_block();
        self.b.brif(c, t, &[], e, &[]);
        self.b.switch_to_block(t);
        self.b.seal_block(t);
        let (var, ty) = *self.rng.pick(&self.vars.clone());
        let x = self.expr(ty, 1);
        self.b.def_var(var, x);
        if self.rng.chance(1, 3) {
            let w = self.expr(Type::I64, 2);
            self.b.store(MemFlags::trusted(), w, g, off);
        }
        self.b.jump(j, &[]);
        self.b.switch_to_block(e);
        self.b.seal_block(e);
        if self.rng.chance(1, 4) {
            self.call_stmt();
        }
        self.b.jump(j, &[]);
        self.b.switch_to_block(j);
        self.b.seal_block(j);
        let y = self.b.load(Type::I64, MemFlags::trusted(), g, off);
        self.assign_value(y);
    }

    /// Option-like value merged at a join then matched (inlined `next()`):
    /// `let (tag, x) = if c { (1, e) } else { (0, 0) }; match tag { .. }`.
    fn tag_match(&mut self, nest: usize) {
        let tag = self.b.declare_var(Type::I8);
        let payload = self.b.declare_var(Type::I64);
        let arms = 2 + self.rng.below(2);
        let blocks: Vec<Block> = (0..arms).map(|_| self.b.create_block()).collect();
        let join = self.b.create_block();
        if arms == 2 {
            let c = self.cond(1);
            self.b.brif(c, blocks[0], &[], blocks[1], &[]);
        } else {
            let x = self.expr(Type::I32, 1);
            let m = self.b.iconst(Type::I32, 3);
            let sel = self.b.band(x, m);
            self.b.switch(sel, &[(0, blocks[0]), (1, blocks[1])], blocks[2]);
        }
        for (k, &blk) in blocks.iter().enumerate() {
            self.b.switch_to_block(blk);
            self.b.seal_block(blk);
            let t = if self.rng.chance(1, 6) {
                self.expr(Type::I8, 2)
            } else {
                self.b.iconst(Type::I8, (k as i64 + self.rng.below(2) as i64) % 3)
            };
            self.b.def_var(tag, t);
            let p = if k == 0 { self.expr(Type::I64, 1) } else { self.b.iconst(Type::I64, k as i64) };
            self.b.def_var(payload, p);
            self.b.jump(join, &[]);
        }
        self.b.switch_to_block(join);
        self.b.seal_block(join);
        let t = self.b.use_var(tag);
        let some = self.b.create_block();
        let none = self.b.create_block();
        let other = self.b.create_block();
        let after = self.b.create_block();
        if self.rng.chance(1, 2) {
            self.b.switch(t, &[(0, none), (1, some)], other);
        } else {
            let one = self.b.iconst(Type::I8, 1);
            let c = self.b.icmp(IntCC::Eq, t, one);
            self.b.brif(c, some, &[], none, &[]);
        }
        for blk in [some, none, other] {
            self.b.switch_to_block(blk);
            self.b.seal_block(blk);
            let x = self.b.use_var(payload);
            let k = self.b.iconst(Type::I64, 1 + self.rng.below(100) as i64);
            let y = self.b.imul(x, k);
            self.b.call(self.imp.sink, &[y], &[]);
            if blk == some && self.rng.chance(1, 2) {
                self.stmts(nest + 1);
            }
            if !self.b.is_filled() {
                self.b.jump(after, &[]);
            }
        }
        self.b.switch_to_block(after);
        self.b.seal_block(after);
    }

    // ---------------------------------------------------------- vectors

    /// A random 128-bit constant built from interesting lane values.
    fn vconst_any(&mut self) -> Value {
        let shape = *self.rng.pick(VecShape::ALL);
        let bits = self.vbits(shape);
        self.b.vconst(bits)
    }

    fn vbits(&mut self, shape: VecShape) -> u128 {
        let t = shape.lane_ty();
        let lb = shape.lane_bits();
        let uniform = self.rng.chance(1, 3);
        let first = rand_val(self.rng, t).bits;
        (0..shape.lanes()).fold(0u128, |acc, i| {
            let x = if uniform { first } else { rand_val(self.rng, t).bits };
            acc | ((x & (u128::MAX >> (128 - lb))) << (i * lb))
        })
    }

    fn vleaf(&mut self) -> Value {
        if !self.vvars.is_empty() && self.rng.chance(3, 5) {
            let v = *self.rng.pick(&self.vvars);
            return self.b.use_var(v);
        }
        match self.rng.below(4) {
            0 => self.vconst_any(),
            1 => {
                let shape = *self.rng.pick(VecShape::ALL);
                let x = self.leaf(shape.lane_ty());
                self.b.splat(shape, x)
            }
            2 if self.cfg.memory => {
                let (base, off, ..) = self.slot_addr(16);
                self.b.load(Type::V128, MemFlags::trusted(), base, off)
            }
            _ => {
                let a = self.b.symbol_addr(Symbol::Data(self.imp.ro), 0);
                let off = (self.rng.below((G_SIZE / 16) as u64) * 16) as i32;
                let fl = MemFlags::trusted().with(MemFlags::READONLY);
                self.b.load(Type::V128, fl, a, off)
            }
        }
    }

    /// A random shuffle index pattern (zip/uzp/trn/ext/rev/dup/ins-like or random).
    fn shuffle_idx(&mut self) -> [u8; 16] {
        let es = 1usize << self.rng.below(4);
        let n = 16 / es;
        let h = n / 2;
        let two = self.rng.chance(2, 3);
        let (p, q) = if !two {
            (0, 0)
        } else if self.rng.chance(1, 2) {
            (0, n)
        } else {
            (n, 0)
        };
        let lanes: Vec<usize> = match self.rng.below(10) {
            0 => (0..n).map(|i| if i % 2 == 0 { p + i / 2 } else { q + i / 2 }).collect(),
            1 => (0..n).map(|i| if i % 2 == 0 { p + h + i / 2 } else { q + h + i / 2 }).collect(),
            2 => (0..n).map(|i| if i < h { p + 2 * i } else { q + 2 * (i - h) }).collect(),
            3 => (0..n).map(|i| if i < h { p + 2 * i + 1 } else { q + 2 * (i - h) + 1 }).collect(),
            4 => (0..n).map(|i| if i % 2 == 0 { p + i + (self.rng.below(2) as usize) } else { q + i - 1 }).collect(),
            5 => {
                let k = self.rng.below(2 * n as u64) as usize;
                vec![k; n]
            }
            6 => {
                let c = [2usize, 4, 8][self.rng.below(3) as usize].max(es * 2);
                (0..n).map(|i| p + (i ^ (c / es - 1)) % n).collect()
            }
            7 => {
                let mut l: Vec<usize> = (p..p + n).collect();
                let j = self.rng.below(n as u64) as usize;
                l[j] = self.rng.below(2 * n as u64) as usize;
                l
            }
            8 => {
                let sft = 1 + self.rng.below(n as u64 - 1) as usize;
                (0..n).map(|i| if two { (p + i + sft) % (2 * n) } else { (i + sft) % n }).collect()
            }
            _ => (0..n).map(|_| self.rng.below(if two { 2 * n as u64 } else { n as u64 }) as usize).collect(),
        };
        let mut idx = [0u8; 16];
        for (j, &k) in lanes.iter().enumerate() {
            for t in 0..es {
                idx[j * es + t] = ((k % (2 * n)) * es + t) as u8;
            }
        }
        idx
    }

    fn vexpr(&mut self, depth: usize) -> Value {
        if depth >= 3 || self.rng.chance(1, 4) {
            return self.vleaf();
        }
        let d = depth + 1;
        let shape = *self.rng.pick(VecShape::ALL);
        let fl = shape.is_float();
        match self.rng.below(14) {
            0..=4 => {
                let ops: &[BinaryOp] = if fl {
                    &[BinaryOp::Fadd, BinaryOp::Fsub, BinaryOp::Fmul, BinaryOp::Fdiv, BinaryOp::Fmin, BinaryOp::Fmax, BinaryOp::Fcopysign]
                } else {
                    &[
                        BinaryOp::Iadd,
                        BinaryOp::Isub,
                        BinaryOp::Imul,
                        BinaryOp::Band,
                        BinaryOp::Bor,
                        BinaryOp::Bxor,
                        BinaryOp::Ishl,
                        BinaryOp::Ushr,
                        BinaryOp::Sshr,
                        BinaryOp::Smin,
                        BinaryOp::Smax,
                        BinaryOp::Umin,
                        BinaryOp::Umax,
                    ]
                };
                let op = *self.rng.pick(ops);
                let a = self.vexpr(d);
                let b = if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) && self.rng.chance(1, 2) {
                    // Constant amounts (uniform: immediate shifts), sometimes >= the lane width.
                    let k = self.rng.below(2 * shape.lane_bits() as u64 + 2) as i64;
                    let c = self.b.iconst(shape.lane_ty(), k);
                    self.b.splat(shape, c)
                } else if self.rng.chance(1, 5) {
                    a
                } else {
                    self.vexpr(d)
                };
                self.b.vbinary(op, shape, a, b)
            }
            5..=6 => {
                let ops: &[UnaryOp] = match shape {
                    VecShape::F32x4 | VecShape::F64x2 => &[
                        UnaryOp::Fneg,
                        UnaryOp::Fabs,
                        UnaryOp::Sqrt,
                        UnaryOp::Floor,
                        UnaryOp::Ceil,
                        UnaryOp::FTrunc,
                        UnaryOp::Nearest,
                        UnaryOp::Round,
                        UnaryOp::SToF,
                        UnaryOp::UToF,
                    ],
                    VecShape::I8x16 => &[UnaryOp::Ineg, UnaryOp::Bnot, UnaryOp::Popcnt],
                    VecShape::I32x4 | VecShape::I64x2 => {
                        &[UnaryOp::Ineg, UnaryOp::Bnot, UnaryOp::FToSSat, UnaryOp::FToUSat]
                    }
                    VecShape::I16x8 => &[UnaryOp::Ineg, UnaryOp::Bnot],
                    VecShape::I8x32
                    | VecShape::I16x16
                    | VecShape::I32x8
                    | VecShape::I64x4
                    | VecShape::F32x8
                    | VecShape::F64x4
                    | VecShape::I8x64
                    | VecShape::I16x32
                    | VecShape::I32x16
                    | VecShape::I64x8
                    | VecShape::F32x16
                    | VecShape::F64x8 => unreachable!("progen only generates 128-bit vector shapes"),
                };
                let op = *self.rng.pick(ops);
                let a = self.vexpr(d);
                self.b.vunary(op, shape, a)
            }
            7..=8 => {
                let a = self.vexpr(d);
                let b = if self.rng.chance(1, 6) {
                    self.b.vconst(0)
                } else if self.rng.chance(1, 6) {
                    a
                } else {
                    self.vexpr(d)
                };
                if fl {
                    let cc = *self.rng.pick(FloatCC::ALL);
                    self.b.vfcmp(cc, shape, a, b)
                } else {
                    let cc = *self.rng.pick(IntCC::ALL);
                    self.b.vicmp(cc, shape, a, b)
                }
            }
            9 => {
                let m = if self.rng.chance(2, 3) {
                    let x = self.vexpr(d);
                    let y = self.vexpr(d);
                    if fl {
                        let cc = *self.rng.pick(FloatCC::ALL);
                        self.b.vfcmp(cc, shape, x, y)
                    } else {
                        let cc = *self.rng.pick(IntCC::ALL);
                        self.b.vicmp(cc, shape, x, y)
                    }
                } else {
                    self.vexpr(d)
                };
                let a = self.vexpr(d);
                let b = if self.rng.chance(1, 6) { self.b.vconst(0) } else { self.vexpr(d) };
                self.b.vselect(m, a, b)
            }
            10..=11 => {
                let a = self.vexpr(d);
                let b = if self.rng.chance(1, 6) { self.b.vconst(0) } else { self.vexpr(d) };
                let idx = self.shuffle_idx();
                self.b.shuffle(a, b, idx)
            }
            12 => {
                let a = self.vexpr(d);
                let lane = self.rng.below(shape.lanes() as u64) as u8;
                let x = self.expr(shape.lane_ty(), d);
                self.b.insert_lane(shape, a, lane, x)
            }
            _ => {
                let x = self.expr(shape.lane_ty(), d);
                self.b.splat(shape, x)
            }
        }
    }

    /// A scalar of lane type `t` taken from a vector expression.
    fn vec_to_scalar(&mut self, t: Type, d: usize) -> Value {
        let shape = VecShape::from_lane(t).expect("lane type");
        let v = self.vexpr(d);
        if self.rng.chance(1, 2) {
            let lane = self.rng.below(shape.lanes() as u64) as u8;
            self.b.extract_lane(shape, v, lane)
        } else {
            let ops: &[BinaryOp] = if shape.is_float() {
                &[BinaryOp::Fadd, BinaryOp::Fmin, BinaryOp::Fmax]
            } else {
                &[BinaryOp::Iadd, BinaryOp::Smin, BinaryOp::Smax, BinaryOp::Umin, BinaryOp::Umax]
            };
            let op = *self.rng.pick(ops);
            self.b.vreduce(op, shape, v)
        }
    }

    fn vec_mem_stmt(&mut self) {
        let v = *self.rng.pick(&self.vvars);
        match self.rng.below(4) {
            0 => {
                let (base, off, ..) = self.slot_addr(16);
                let x = self.b.use_var(v);
                self.b.store(MemFlags::trusted(), x, base, off);
            }
            1 => {
                let x = self.vexpr(1);
                let (base, off, ..) = self.slot_addr(16);
                self.b.store(MemFlags::trusted(), x, base, off);
            }
            2 => {
                let a = self.b.symbol_addr(Symbol::Data(self.imp.g), 0);
                let off = (self.rng.below((G_SIZE / 16) as u64) * 16) as i32;
                let x = self.b.use_var(v);
                self.b.store(MemFlags::trusted(), x, a, off);
            }
            _ => {
                let (base, off, ..) = self.slot_addr(16);
                let x = self.b.load(Type::V128, MemFlags::trusted(), base, off);
                self.b.def_var(v, x);
            }
        }
    }

    /// A counted loop over a vector accumulator (the shape of vectorized
    /// code): acc = op(acc, f(i)) with loop-invariant vector constants.
    fn vec_loop(&mut self, nest: usize) {
        let acc = *self.rng.pick(&self.vvars);
        let i = self.b.declare_var(Type::I64);
        let z = self.b.iconst(Type::I64, 0);
        self.b.def_var(i, z);
        let n = self.b.iconst(Type::I64, 1 + self.rng.below(6) as i64);
        let header = self.b.create_block();
        let body = self.b.create_block();
        let exit = self.b.create_block();
        self.b.jump(header, &[]);
        self.b.switch_to_block(header);
        let iv = self.b.use_var(i);
        let c = self.b.icmp(IntCC::Ult, iv, n);
        self.b.brif(c, body, &[], exit, &[]);
        self.b.switch_to_block(body);
        self.b.seal_block(body);
        self.ro_vars.push((i, Type::I64));
        let shape = *self.rng.pick(VecShape::ALL);
        let x = self.vexpr(1);
        let a = self.b.use_var(acc);
        let op = if shape.is_float() {
            *self.rng.pick(&[BinaryOp::Fadd, BinaryOp::Fmul, BinaryOp::Fmin, BinaryOp::Fmax])
        } else {
            *self.rng.pick(&[BinaryOp::Iadd, BinaryOp::Bxor, BinaryOp::Imul, BinaryOp::Umax, BinaryOp::Smin])
        };
        let y = self.b.vbinary(op, shape, a, x);
        self.b.def_var(acc, y);
        if self.rng.chance(1, 3) {
            self.stmts(nest + 1);
        }
        self.ro_vars.pop();
        if !self.b.is_filled() {
            let iv = self.b.use_var(i);
            let one = self.b.iconst(Type::I64, 1);
            let next = self.b.iadd(iv, one);
            self.b.def_var(i, next);
            self.b.jump(header, &[]);
        }
        self.b.seal_block(header);
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
    }

    fn slot_addr(&mut self, bytes: u32) -> (Value, i32, StackSlot, u32) {
        let (s, size) = *self.rng.pick(&self.slots.clone());
        let nslots = (size / bytes).max(1);
        let mut off = self.rng.below(nslots as u64) as u32 * bytes;
        if self.rng.chance(1, 10) && size > bytes {
            off = self.rng.below((size - bytes + 1) as u64) as u32; // unaligned / overlapping
        }
        let split = if off > 0 && self.rng.chance(1, 2) { self.rng.below(off as u64 + 1) as u32 } else { 0 };
        let base = if self.rng.chance(1, 4) {
            let a = self.b.stack_addr(s, 0);
            let c = self.b.iconst(Type::I64, split as i64);
            self.b.iadd(a, c)
        } else {
            self.b.stack_addr(s, split as i32)
        };
        (base, (off - split) as i32, s, off)
    }

    fn mem_stmt(&mut self) {
        match self.rng.below(10) {
            0..=3 => {
                let (var, t) = *self.rng.pick(&self.all_vars());
                let (base, off, ..) = self.slot_addr(t.bytes());
                let v = self.b.use_var(var);
                self.b.store(MemFlags::trusted(), v, base, off);
            }
            4..=6 => {
                let (var, t) = *self.rng.pick(&self.vars.clone());
                let (base, off, ..) = self.slot_addr(t.bytes());
                let v = self.b.load(t, MemFlags::trusted(), base, off);
                self.b.def_var(var, v);
            }
            7 => {
                // memcpy / memmove / memset with constant length.
                let (s1, size1) = *self.rng.pick(&self.slots.clone());
                let (s2, size2) = *self.rng.pick(&self.slots.clone());
                let len = 1 + self.rng.below(size1.min(size2) as u64) as u32;
                let o1 = self.rng.below((size1 - len + 1) as u64) as i32;
                let o2 = self.rng.below((size2 - len + 1) as u64) as i32;
                let d = self.b.stack_addr(s1, o1);
                let l = self.b.iconst(Type::I64, len as i64);
                match self.rng.below(3) {
                    0 => {
                        let b = self.b.iconst(Type::I8, self.rng.below(256) as i64);
                        self.b.memop(MemOpKind::Set, d, b, l);
                    }
                    1 if s1 != s2 => {
                        let src = self.b.stack_addr(s2, o2);
                        self.b.memop(MemOpKind::Copy, d, src, l);
                    }
                    _ => {
                        let src = self.b.stack_addr(s2, o2);
                        self.b.memop(MemOpKind::Move, d, src, l);
                    }
                }
            }
            8 => {
                // Escape: let an external function read or write the slot.
                let (s, size) = *self.rng.pick(&self.slots.clone());
                let a = self.b.stack_addr(s, 0);
                let l = self.b.iconst(Type::I64, size as i64);
                let f = if self.rng.chance(1, 2) { self.imp.sink_mem } else { self.imp.clobber };
                self.b.call(f, &[a, l], &[]);
            }
            _ => {
                // Dynamic index into a slot (not promotable).
                let (s, size) = *self.rng.pick(&self.slots.clone());
                let x = self.expr(Type::I64, 2);
                let m = self.b.iconst(Type::I64, (size / 8 - 1) as i64);
                let i = self.b.band(x, m);
                let eight = self.b.iconst(Type::I64, 8);
                let o = self.b.imul(i, eight);
                let a = self.b.stack_addr(s, 0);
                let p = self.b.iadd(a, o);
                if self.rng.chance(1, 2) {
                    let v = self.expr(Type::I64, 2);
                    self.b.store(MemFlags::trusted(), v, p, 0);
                } else {
                    let v = self.b.load(Type::I64, MemFlags::trusted(), p, 0);
                    self.assign_value(v);
                }
            }
        }
    }

    fn global_stmt(&mut self) {
        let (var, t) = *self.rng.pick(&self.vars.clone());
        let n = G_SIZE / t.bytes();
        let off = (self.rng.below(n as u64) as u32 * t.bytes()) as i32;
        match self.rng.below(4) {
            0 => {
                let a = self.b.symbol_addr(Symbol::Data(self.imp.ro), 0);
                let fl = MemFlags::trusted().with(MemFlags::READONLY);
                let v = self.b.load(t, fl, a, off);
                self.b.def_var(var, v);
            }
            1 => {
                let a = self.b.symbol_addr(Symbol::Data(self.imp.g), 0);
                let v = self.b.load(t, MemFlags::trusted(), a, off);
                self.b.def_var(var, v);
            }
            2 => {
                let a = self.b.symbol_addr(Symbol::Data(self.imp.g), off);
                let v = self.b.use_var(var);
                self.b.store(MemFlags::trusted(), v, a, 0);
            }
            _ => {
                // Dynamic in-bounds index into the global.
                let x = self.expr(Type::I64, 2);
                let m = self.b.iconst(Type::I64, (n - 1) as i64);
                let i = self.b.band(x, m);
                let sz = self.b.iconst(Type::I64, t.bytes() as i64);
                let o = self.b.imul(i, sz);
                let a = self.b.symbol_addr(Symbol::Data(self.imp.g), 0);
                let p = self.b.iadd(a, o);
                let v = self.b.use_var(var);
                self.b.store(MemFlags::trusted(), v, p, 0);
            }
        }
    }

    fn call_stmt(&mut self) {
        if self.callees.is_empty() {
            return;
        }
        let (callee, sig) = self.rng.pick(&self.callees).clone();
        let args: Vec<Value> = sig.params.iter().map(|p| p.ty).collect::<Vec<_>>().iter().map(|&t| self.expr(t, 1)).collect();
        let rets: Vec<Type> = sig.returns.iter().map(|r| r.ty).collect();
        let call = if self.rng.chance(1, 4) {
            let sr = self.b.func.import_signature(sig.clone());
            let fp = self.b.symbol_addr(Symbol::Func(callee), 0);
            self.b.call_indirect(sr, fp, &args)
        } else {
            self.b.call(callee, &args, &rets)
        };
        let results: Vec<Value> = self.b.func.inst_results(call).collect();
        for r in results {
            self.assign_value(r);
        }
    }
}
