//! # forge-interp
//!
//! A reference interpreter for Forge IR, used for differential testing of the
//! optimizer and the code generators, plus a random program generator
//! ([`progen`]).
//!
//! * Values are typed bit patterns ([`Val`]).
//! * Memory is a flat little-endian byte space split in regions: data objects
//!   (relocations resolved), the stack (one frame per call, zero-initialized),
//!   and a bump heap. Functions get fake addresses so `symbol_addr` of a
//!   function and `call_indirect` work.
//! * Imports are served by host functions: builtins (`malloc`, `calloc`,
//!   `realloc`, `free`, `memcpy`, `memmove`, `memset`, `memcmp`, `abort`,
//!   `sink_mem`, `clobber`) plus user-registered closures. Any other import is
//!   recorded in [`Interpreter::log`] and returns deterministic pseudo-random
//!   values, which makes differential testing of calls to unknown functions
//!   possible.
//! * A step limit catches infinite loops.
//!
//! Undefined behaviour (division by zero, `sdiv MIN, -1`, out-of-bounds
//! access) is reported as a [`Trap`] with [`Trap::is_ub`] = true; differential
//! tests must skip such runs because the optimizer may change their outcome.

// `f16` values are computed as binary16, not decoded as something wider.
#![feature(f16)]

pub mod eval;
pub mod progen;

use std::fmt;

use forge_ir::*;
use rustc_hash::FxHashMap;

pub use eval::{mask, sext};

/// A typed value: integers are zero-extended bit patterns, floats raw IEEE bits.
/// `v256` stores the low 128 bits in `bits` and the high 128 bits in `hi`;
/// `v512` adds bits 256..384 in `upper[0]` and bits 384..512 in `upper[1]`.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Val {
    pub ty: Type,
    pub bits: u128,
    pub hi: u128,
    pub upper: [u128; 2],
}

/// The four 128-bit words of a value, least significant first. A value
/// narrower than 512 bits leaves its upper words zero.
pub type Words = [u128; 4];

impl Val {
    pub fn new(ty: Type, bits: u128) -> Val {
        let bits = match ty {
            Type::F16 => bits as u16 as u128,
            Type::F32 => bits as u32 as u128,
            Type::F64 => bits as u64 as u128,
            _ => mask(ty, bits),
        };
        Val { ty, bits, hi: 0, upper: [0; 2] }
    }
    pub fn v256(lo: u128, hi: u128) -> Val {
        Val { ty: Type::V256, bits: lo, hi, upper: [0; 2] }
    }
    /// A `v512` from its four 128-bit words, least significant first.
    pub fn v512(words: Words) -> Val {
        Val { ty: Type::V512, bits: words[0], hi: words[1], upper: [words[2], words[3]] }
    }
    /// A value of `ty` from `words`, dropping the words `ty` does not have.
    pub fn from_words(ty: Type, words: Words) -> Val {
        match ty {
            Type::V512 => Val::v512(words),
            Type::V256 => Val::v256(words[0], words[1]),
            _ => Val::new(ty, words[0]),
        }
    }
    pub fn words(self) -> Words {
        [self.bits, self.hi, self.upper[0], self.upper[1]]
    }
    pub fn zero(ty: Type) -> Val {
        Val { ty, bits: 0, hi: 0, upper: [0; 2] }
    }
    pub fn i8(x: i8) -> Val {
        Val::new(Type::I8, x as u8 as u128)
    }
    pub fn i16(x: i16) -> Val {
        Val::new(Type::I16, x as u16 as u128)
    }
    pub fn i32(x: i32) -> Val {
        Val::new(Type::I32, x as u32 as u128)
    }
    pub fn i64(x: i64) -> Val {
        Val::new(Type::I64, x as u64 as u128)
    }
    pub fn u64(x: u64) -> Val {
        Val::new(Type::I64, x as u128)
    }
    pub fn i128(x: i128) -> Val {
        Val::new(Type::I128, x as u128)
    }
    pub fn ptr(x: u64) -> Val {
        Val::u64(x)
    }
    pub fn f32(x: f32) -> Val {
        Val { ty: Type::F32, bits: x.to_bits() as u128, hi: 0, upper: [0; 2] }
    }
    pub fn f64(x: f64) -> Val {
        Val { ty: Type::F64, bits: x.to_bits() as u128, hi: 0, upper: [0; 2] }
    }
    pub fn as_v256(self) -> [u128; 2] {
        [self.bits, self.hi]
    }
    pub fn as_v512(self) -> Words {
        self.words()
    }
    pub fn as_u64(self) -> u64 {
        self.bits as u64
    }
    pub fn as_i64(self) -> i64 {
        sext(self.ty, self.bits) as i64
    }
    pub fn as_i128(self) -> i128 {
        sext(self.ty, self.bits)
    }
    pub fn as_f32(self) -> f32 {
        f32::from_bits(self.bits as u32)
    }
    pub fn as_f64(self) -> f64 {
        f64::from_bits(self.bits as u64)
    }
}

impl fmt::Debug for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.ty {
            Type::F32 => write!(f, "f32:{}({:#x})", self.as_f32(), self.bits),
            Type::F64 => write!(f, "f64:{}({:#x})", self.as_f64(), self.bits),
            Type::V128 => write!(f, "v128:{:#034x}", self.bits),
            Type::V256 => write!(f, "v256:{:#034x}_{:032x}", self.hi, self.bits),
            Type::V512 => {
                write!(f, "v512:{:#034x}_{:032x}_{:032x}_{:032x}", self.upper[1], self.upper[0], self.hi, self.bits)
            }
            t => write!(f, "{}:{}", t, self.as_i128()),
        }
    }
}

/// Why execution stopped abnormally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trap {
    /// A `trap` instruction (well-defined abort).
    User(u16),
    /// `abort()` host call.
    Abort,
    /// Integer division or remainder by zero (UB).
    DivByZero,
    /// `sdiv`/`srem` of MIN by -1 (UB).
    IntOverflow,
    /// Memory access outside any allocated region (UB).
    OutOfBounds { addr: u64, size: u64 },
    /// `call_indirect` to something that is not a function address (UB).
    BadIndirectCall(u64),
    /// Step limit exceeded (likely an infinite loop).
    StepLimit,
    /// Call depth limit exceeded.
    StackOverflow,
    /// A write to a scoped stack slot outside its lifetime (UB, see
    /// [`InstData::Lifetime`]).
    DeadSlot { addr: u64 },
    /// Wrong number of arguments passed to a function by the embedder.
    BadArity,
    /// Error raised by a host function.
    Host(String),
    /// A call is unwinding (`_Unwind_Resume`, or a host function returning
    /// this); the payload is the exception pointer. Caught by the unwind
    /// edge of an `invoke`.
    Unwind(u64),
}

impl Trap {
    /// True for traps caused by undefined behaviour, whose outcome an
    /// optimizer is free to change.
    pub fn is_ub(&self) -> bool {
        matches!(
            self,
            Trap::DivByZero
                | Trap::IntOverflow
                | Trap::OutOfBounds { .. }
                | Trap::DeadSlot { .. }
                | Trap::BadIndirectCall(_)
                | Trap::BadArity
        )
    }
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for Trap {}

/// Region bases of the 64-bit pointer layout. [`Memory`] derives its bases
/// from the address width, so a `ptr32` module gets 256 MiB regions below
/// 2^32 instead (every pointer then fits in an `i32`).
pub const DATA_BASE: u64 = 0x1_0000_0000;
pub const STACK_BASE: u64 = 0x2_0000_0000;
pub const HEAP_BASE: u64 = 0x3_0000_0000;
pub const FUNC_BASE: u64 = 0x4_0000_0000;
/// Region width of the 32-bit pointer layout: 256 MiB regions keep every
/// address in an `i32`, so a pointer survives a round trip through a
/// 32-bit argument.
const PTR32_REGION_SHIFT: u32 = 28;
const FUNC_STRIDE: u64 = 16;
const MAX_STACK: usize = 64 << 20;
const MAX_HEAP: usize = 256 << 20;

/// Flat byte memory split in regions (data, stack, heap).
#[derive(Clone, Debug, Default)]
pub struct Memory {
    pub data: Vec<u8>,
    pub stack: Vec<u8>,
    pub heap: Vec<u8>,
    /// Size of each live heap allocation (for `realloc`).
    pub heap_sizes: FxHashMap<u64, u64>,
    /// Pointers are 32 bits wide (`ptr32` modules): region bases and all
    /// offsets fit in an `i32`, so pointer values round-trip through
    /// 32-bit arguments and still reach the region they name.
    pub ptr32: bool,
    /// `[start, end)` of every scoped stack slot that is dead (outside its
    /// `lifetime_start`..`lifetime_end`), in every frame: writing one is UB.
    pub dead: Vec<(u64, u64)>,
}

impl Memory {
    fn region_shift(&self) -> u32 {
        if self.ptr32 { PTR32_REGION_SHIFT } else { 32 }
    }
    fn region_mask(&self) -> u64 {
        (1 << self.region_shift()) - 1
    }
    /// Base address of region `index` (1 data, 2 stack, 3 heap, 4 functions).
    fn region_base(&self, index: u64) -> u64 {
        index << self.region_shift()
    }
    pub fn data_base(&self) -> u64 {
        self.region_base(1)
    }
    pub fn stack_base(&self) -> u64 {
        self.region_base(2)
    }
    pub fn heap_base(&self) -> u64 {
        self.region_base(3)
    }
    pub fn func_base(&self) -> u64 {
        self.region_base(4)
    }
    /// Width of a pointer in this memory's address space.
    pub fn ptr_bytes(&self) -> u32 {
        if self.ptr32 { 4 } else { 8 }
    }
    fn region(&self, addr: u64) -> Option<&Vec<u8>> {
        match addr >> self.region_shift() {
            1 => Some(&self.data),
            2 => Some(&self.stack),
            3 => Some(&self.heap),
            _ => None,
        }
    }
    fn region_mut(&mut self, addr: u64) -> Option<&mut Vec<u8>> {
        match addr >> self.region_shift() {
            1 => Some(&mut self.data),
            2 => Some(&mut self.stack),
            3 => Some(&mut self.heap),
            _ => None,
        }
    }
    pub fn slice(&self, addr: u64, len: u64) -> Result<&[u8], Trap> {
        let oob = Trap::OutOfBounds { addr, size: len };
        let r = self.region(addr).ok_or_else(|| oob.clone())?;
        let off = (addr & self.region_mask()) as usize;
        let end = off.checked_add(len as usize).ok_or_else(|| oob.clone())?;
        if end > r.len() || len > u32::MAX as u64 {
            return Err(oob);
        }
        Ok(&r[off..end])
    }
    pub fn slice_mut(&mut self, addr: u64, len: u64) -> Result<&mut [u8], Trap> {
        if !self.dead.is_empty() && len != 0 && self.dead.iter().any(|&(s, e)| addr < e && s < addr.wrapping_add(len)) {
            return Err(Trap::DeadSlot { addr });
        }
        let oob = Trap::OutOfBounds { addr, size: len };
        let off = (addr & self.region_mask()) as usize;
        let r = self.region_mut(addr).ok_or_else(|| oob.clone())?;
        let end = off.checked_add(len as usize).ok_or_else(|| oob.clone())?;
        if end > r.len() || len > u32::MAX as u64 {
            return Err(oob);
        }
        Ok(&mut r[off..end])
    }
    /// Little-endian read of `bytes` bytes.
    pub fn read_uint(&self, addr: u64, bytes: u32) -> Result<u128, Trap> {
        let s = self.slice(addr, bytes as u64)?;
        let mut buf = [0u8; 16];
        buf[..bytes as usize].copy_from_slice(s);
        Ok(u128::from_le_bytes(buf))
    }
    pub fn write_uint(&mut self, addr: u64, bytes: u32, v: u128) -> Result<(), Trap> {
        let s = self.slice_mut(addr, bytes as u64)?;
        s.copy_from_slice(&v.to_le_bytes()[..bytes as usize]);
        Ok(())
    }
    pub fn load(&self, ty: Type, addr: u64) -> Result<Val, Trap> {
        if matches!(ty, Type::V256 | Type::V512) {
            let s = self.slice(addr, u64::from(ty.bytes()))?;
            let mut words: Words = [0; 4];
            for (word, chunk) in words.iter_mut().zip(s.as_chunks::<16>().0) {
                *word = u128::from_le_bytes(*chunk);
            }
            Ok(Val::from_words(ty, words))
        } else {
            Ok(Val::new(ty, self.read_uint(addr, ty.bytes())?))
        }
    }
    pub fn store(&mut self, v: Val, addr: u64) -> Result<(), Trap> {
        if matches!(v.ty, Type::V256 | Type::V512) {
            let s = self.slice_mut(addr, u64::from(v.ty.bytes()))?;
            for (chunk, word) in s.as_chunks_mut::<16>().0.iter_mut().zip(v.words()) {
                *chunk = word.to_le_bytes();
            }
            Ok(())
        } else {
            self.write_uint(addr, v.ty.bytes(), v.bits)
        }
    }
    /// Bump allocation on the heap (16-byte aligned, zero-initialized).
    pub fn malloc(&mut self, size: u64) -> Result<u64, Trap> {
        let off = self.heap.len().div_ceil(16) * 16 + 16;
        let end = usize::try_from(size)
            .ok()
            .and_then(|size| off.checked_add(size))
            .filter(|&end| end <= MAX_HEAP)
            .ok_or_else(|| Trap::Host("out of heap memory".into()))?;
        self.heap.resize(end, 0);
        let addr = self.heap_base() + off as u64;
        self.heap_sizes.insert(addr, size);
        Ok(addr)
    }
    pub fn copy(&mut self, dst: u64, src: u64, len: u64) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let tmp = self.slice(src, len)?.to_vec();
        self.slice_mut(dst, len)?.copy_from_slice(&tmp);
        Ok(())
    }
    pub fn fill(&mut self, dst: u64, byte: u8, len: u64) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        self.slice_mut(dst, len)?.fill(byte);
        Ok(())
    }
}

/// A host implementation of an imported function.
pub type HostFn<'a> = Box<dyn FnMut(&mut Memory, &[Val]) -> Result<Vec<Val>, Trap> + 'a>;

/// One call to a logged import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEntry {
    pub name: String,
    pub args: Vec<Val>,
    /// Memory contents captured by `sink_mem(ptr, len)`.
    pub mem: Vec<u8>,
}

/// Reference to a function to call.
#[derive(Copy, Clone, Debug)]
pub enum Callee<'s> {
    Id(FuncId),
    Name(&'s str),
}

impl From<FuncId> for Callee<'_> {
    fn from(f: FuncId) -> Self {
        Callee::Id(f)
    }
}
impl<'s> From<&'s str> for Callee<'s> {
    fn from(s: &'s str) -> Self {
        Callee::Name(s)
    }
}

pub struct Interpreter<'m> {
    pub module: &'m Module,
    pub mem: Memory,
    /// Address of each data object.
    pub data_addr: Vec<u64>,
    hosts: FxHashMap<String, HostFn<'m>>,
    /// Calls to unknown imports and `sink_mem`, in order.
    pub log: Vec<LogEntry>,
    pub step_limit: u64,
    pub steps: u64,
    pub max_depth: u32,
    depth: u32,
    import_counter: u64,
    /// Exception pointer of the unwind edge taken last.
    exception: u64,
    /// Per function body (by address): its scoped slots, those with
    /// [`InstData::Lifetime`] markers.
    scoped: FxHashMap<usize, std::rc::Rc<[u32]>>,
}

fn align_up(x: usize, a: usize) -> usize {
    let a = a.max(1);
    x.div_ceil(a) * a
}

/// The address of an access at `base + offset`.
///
/// `base` is a pointer value, already masked to the pointer width (a
/// `ptr32` pointer is an `i32`), and the IR offset wraps in that width:
/// `i32` arithmetic for `ptr32`, 64-bit otherwise. Adding a sign-extended
/// offset to the zero-extended base in 64-bit arithmetic instead would
/// leave the address space on a carry, where the wrapped address names a
/// different region.
fn effective_addr(base: u64, offset: i32, ptr_32: bool) -> u64 {
    if ptr_32 {
        u64::from((base as u32).wrapping_add(offset as u32))
    } else {
        base.wrapping_add(offset as i64 as u64)
    }
}

impl<'m> Interpreter<'m> {
    pub fn new(module: &'m Module) -> Self {
        let mut mem = Memory { ptr32: module.decls.ptr_32, ..Default::default() };
        let data_base = mem.data_base();
        // Lay out data objects.
        let mut data_addr = Vec::with_capacity(module.decls.datas.len());
        let mut top = 16usize;
        for d in &module.decls.datas {
            top = align_up(top, d.align as usize);
            data_addr.push(data_base + top as u64);
            let len = if d.linkage == Linkage::Import && d.bytes.is_empty() { 64 } else { d.bytes.len().max(1) };
            top += len;
        }
        mem.data = vec![0u8; top + 16];
        for (i, d) in module.decls.datas.iter().enumerate() {
            let off = (data_addr[i] - data_base) as usize;
            if d.kind != DataKind::Zeroed {
                mem.data[off..off + d.bytes.len()].copy_from_slice(&d.bytes);
            }
        }
        let mut it = Interpreter {
            module,
            mem,
            data_addr,
            hosts: FxHashMap::default(),
            log: Vec::new(),
            step_limit: 50_000_000,
            steps: 0,
            max_depth: 200,
            depth: 0,
            import_counter: 0,
            exception: 0,
            scoped: FxHashMap::default(),
        };
        for (i, d) in module.decls.datas.iter().enumerate() {
            for r in &d.relocs {
                let target = it.symbol_addr(r.target).wrapping_add(r.addend as u64);
                let bytes = it.mem.ptr_bytes();
                let _ = it.mem.write_uint(it.data_addr[i] + r.offset as u64, bytes, target as u128);
            }
        }
        it
    }

    /// Registers a host function serving calls to the import `name`.
    pub fn register_host(
        &mut self,
        name: &str,
        f: impl FnMut(&mut Memory, &[Val]) -> Result<Vec<Val>, Trap> + 'm,
    ) {
        self.hosts.insert(name.to_string(), Box::new(f));
    }

    pub fn func_addr(&self, f: FuncId) -> u64 {
        self.mem.func_base() + f.0 as u64 * FUNC_STRIDE
    }

    pub fn symbol_addr(&self, s: Symbol) -> u64 {
        match s {
            Symbol::Func(f) => self.func_addr(f),
            Symbol::Data(d) => self.data_addr[d.index()],
        }
    }

    /// Contents of a data object (as currently in memory).
    pub fn data_bytes(&self, d: DataId) -> &[u8] {
        let decl = &self.module.decls.datas[d.index()];
        let off = (self.data_addr[d.index()] - self.mem.data_base()) as usize;
        &self.mem.data[off..off + decl.bytes.len()]
    }

    /// Calls a function by id or name.
    pub fn call<'s>(&mut self, callee: impl Into<Callee<'s>>, args: &[Val]) -> Result<Vec<Val>, Trap> {
        let id = match callee.into() {
            Callee::Id(id) => id,
            Callee::Name(n) => {
                self.module.decls.func_by_name(n).ok_or_else(|| Trap::Host(format!("unknown function {n}")))?
            }
        };
        self.call_id(id, args)
    }

    fn call_id(&mut self, id: FuncId, args: &[Val]) -> Result<Vec<Val>, Trap> {
        match self.module.body(id) {
            Some(f) => self.exec(f, args),
            None => {
                let sig = &self.module.decls.funcs[id.index()].sig;
                let fixed = sig.variadic_from.map_or(sig.params.len(), |v| v as usize);
                if args.len() < fixed || (sig.variadic_from.is_none() && args.len() != sig.params.len()) {
                    return Err(Trap::BadArity);
                }
                self.call_host(id, args)
            }
        }
    }

    /// Calls a host function. A `byval` argument is the address of a private
    /// copy (see [`ArgPurpose::ByVal`]): the copy lives in the stack region
    /// for the duration of the call, so a host writing through it does not
    /// change the caller's object, as with a defined callee (`run` copies
    /// there too).
    fn call_host(&mut self, id: FuncId, args: &[Val]) -> Result<Vec<Val>, Trap> {
        let frame_base = self.mem.stack.len();
        let r = self.call_host_args(id, args);
        self.mem.stack.truncate(frame_base);
        r
    }

    fn call_host_args(&mut self, id: FuncId, args: &[Val]) -> Result<Vec<Val>, Trap> {
        let decl = &self.module.decls.funcs[id.index()];
        let name = decl.name.as_str();
        let orig = args;
        let mut copies: Option<Vec<Val>> = None;
        for (i, p) in decl.sig.params.iter().enumerate() {
            if let ArgPurpose::ByVal { size, align } = p.purpose
                && let Some(arg) = args.get(i)
            {
                let at = align_up(self.mem.stack.len(), align as usize);
                let end = at.checked_add(size as usize).filter(|&end| end <= MAX_STACK).ok_or(Trap::StackOverflow)?;
                let bytes = self.mem.slice(arg.bits as u64, u64::from(size))?.to_vec();
                self.mem.stack.resize(end, 0);
                self.mem.stack[at..end].copy_from_slice(&bytes);
                // The stack region's base depends on the pointer width.
                let copy = self.mem.stack_base() + at as u64;
                copies.get_or_insert_with(|| args.to_vec())[i] = Val::new(p.ty, u128::from(copy));
            }
        }
        let args = copies.as_deref().unwrap_or(args);
        if let Some(h) = self.hosts.get_mut(name) {
            return h(&mut self.mem, args);
        }
        let arg = |i: usize| args.get(i).copied().map_or(0, |v| v.bits as u64);
        let ret_ptr = |v: u64| vec![Val::u64(v)];
        match name {
            "malloc" => return self.mem.malloc(arg(0)).map(ret_ptr),
            "calloc" => {
                // libc returns a null pointer when count * size overflows.
                let Some(size) = arg(0).checked_mul(arg(1)) else {
                    return Ok(ret_ptr(0));
                };
                return self.mem.malloc(size).map(ret_ptr);
            }
            "realloc" => {
                let old = arg(0);
                let size = arg(1);
                // C leaves realloc(p, 0) implementation-defined; follow glibc,
                // which frees a live block and returns NULL. realloc(NULL, 0)
                // is malloc(0), which returns a pointer.
                if old != 0 && size == 0 {
                    self.mem.heap_sizes.remove(&old);
                    return Ok(ret_ptr(0));
                }
                let new = self.mem.malloc(size)?;
                if old != 0 {
                    let n = self.mem.heap_sizes.get(&old).copied().unwrap_or(0).min(size);
                    self.mem.copy(new, old, n)?;
                }
                return Ok(ret_ptr(new));
            }
            "free" => return Ok(vec![]),
            "memcpy" | "memmove" => {
                self.mem.copy(arg(0), arg(1), arg(2))?;
                return Ok(ret_ptr(arg(0)));
            }
            "memset" => {
                self.mem.fill(arg(0), arg(1) as u8, arg(2))?;
                return Ok(ret_ptr(arg(0)));
            }
            "memcmp" | "bcmp" => {
                // Comparing nothing reads nothing: like libc, the pointers
                // need not point anywhere when the length is 0 (`&[]`'s
                // pointer is dangling), so do not look them up in a region.
                if arg(2) == 0 {
                    return Ok(vec![Val::i32(0)]);
                }
                let a = self.mem.slice(arg(0), arg(2))?.to_vec();
                let b = self.mem.slice(arg(1), arg(2))?;
                let r = a.iter().zip(b).find(|(x, y)| x != y).map_or(0i32, |(x, y)| *x as i32 - *y as i32);
                return Ok(vec![Val::i32(r)]);
            }
            "abort" => return Err(Trap::Abort),
            "_Unwind_Resume" | "__forge_test_throw" => return Err(Trap::Unwind(arg(0))),
            "sink_mem" => {
                // A zero length touches no memory, so the pointer need not
                // name a region (as for memcpy, memmove, memset and memcmp).
                let len = arg(1);
                let bytes = if len == 0 { Vec::new() } else { self.mem.slice(arg(0), len)?.to_vec() };
                self.log.push(LogEntry { name: name.into(), args: vec![args[1]], mem: bytes });
                return Ok(vec![]);
            }
            "clobber" => {
                // Writes a deterministic pattern derived from the call count.
                self.import_counter += 1;
                let seed = self.import_counter;
                let len = arg(1);
                if len != 0 {
                    let s = self.mem.slice_mut(arg(0), len)?;
                    for (i, b) in s.iter_mut().enumerate() {
                        *b = (seed.wrapping_mul(31).wrapping_add(i as u64 * 7)) as u8;
                    }
                }
                self.log.push(LogEntry { name: name.into(), args: vec![args[1]], mem: vec![] });
                return Ok(vec![]);
            }
            _ => {}
        }
        // Unknown import: log it and return deterministic values.
        self.log.push(LogEntry { name: name.into(), args: orig.to_vec(), mem: vec![] });
        let mut out = Vec::new();
        for r in &decl.sig.returns {
            self.import_counter += 1;
            let x = self.import_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
            let val = match r.ty {
                Type::F32 => Val::new(Type::F32, ((x % 1000) as f32 * 0.25).to_bits() as u128),
                Type::F64 => Val::new(Type::F64, ((x % 100000) as f64 * 0.125).to_bits() as u128),
                Type::V256 => {
                    let lo = (x as u128) ^ ((x as u128) << 64);
                    let y = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
                    let hi = (y as u128) ^ ((y as u128) << 64);
                    Val::v256(lo, hi)
                }
                Type::V512 => {
                    let mut words: Words = [0; 4];
                    let mut y = x;
                    for word in &mut words {
                        *word = (y as u128) ^ ((y as u128) << 64);
                        y = y.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
                    }
                    Val::v512(words)
                }
                _ => Val::new(r.ty, (x as u128) ^ ((x as u128) << 64)),
            };
            out.push(val);
        }
        Ok(out)
    }

    fn exec(&mut self, f: &'m Function, args: &[Val]) -> Result<Vec<Val>, Trap> {
        if self.depth >= self.max_depth {
            return Err(Trap::StackOverflow);
        }
        let frame_base = self.mem.stack.len();
        let mut top = frame_base;
        let stack_base = self.mem.stack_base();
        let mut slot_addr = Vec::with_capacity(f.slots.len());
        for s in &f.slots {
            top = align_up(top, s.align as usize);
            slot_addr.push(stack_base + top as u64);
            top += s.size as usize;
        }
        // Keep frames apart so off-by-one accesses are not silently absorbed.
        top = align_up(top + 16, 16);
        if top > MAX_STACK {
            return Err(Trap::StackOverflow);
        }
        self.mem.stack.resize(top, 0);
        // Scoped slots start dead, filled with a pattern that a read
        // before their `lifetime_start` would show.
        let scoped = self.scoped_slots(f);
        for &s in scoped.iter() {
            self.kill_slot(slot_addr[s as usize], f.slots[s as usize].size);
        }
        self.depth += 1;
        let r = self.run(f, &slot_addr, args);
        self.depth -= 1;
        if !self.mem.dead.is_empty() {
            let frame_start = stack_base + frame_base as u64;
            self.mem.dead.retain(|&(s, _)| s < frame_start);
        }
        self.mem.stack.truncate(frame_base);
        r
    }

    /// The slots of `f` with lifetime markers.
    fn scoped_slots(&mut self, f: &Function) -> std::rc::Rc<[u32]> {
        let key = f as *const Function as usize;
        if let Some(s) = self.scoped.get(&key) {
            return s.clone();
        }
        let mut seen = vec![false; f.slots.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Lifetime { slot, .. } = *f.inst(i) {
                    seen[slot.index()] = true;
                }
            }
        }
        let s: std::rc::Rc<[u32]> = (0..seen.len() as u32).filter(|&s| seen[s as usize]).collect();
        self.scoped.insert(key, s.clone());
        s
    }

    /// Scrambles a slot's bytes (its contents are unspecified at both ends
    /// of a lifetime).
    fn scramble_slot(&mut self, addr: u64, size: u32) {
        let off = (addr & self.mem.region_mask()) as usize;
        for (k, b) in self.mem.stack[off..off + size as usize].iter_mut().enumerate() {
            *b = 0xA5 ^ (k as u8).wrapping_mul(0x3B);
        }
    }

    /// `lifetime_end` (or a scoped slot at function entry).
    fn kill_slot(&mut self, addr: u64, size: u32) {
        self.scramble_slot(addr, size);
        let end = addr + u64::from(size);
        if !self.mem.dead.contains(&(addr, end)) {
            self.mem.dead.push((addr, end));
        }
    }

    /// `lifetime_start`.
    fn revive_slot(&mut self, addr: u64, size: u32) {
        let end = addr + u64::from(size);
        self.mem.dead.retain(|&r| r != (addr, end));
        self.scramble_slot(addr, size);
    }

    fn run(&mut self, f: &'m Function, slots: &[u64], args: &[Val]) -> Result<Vec<Val>, Trap> {
        let entry = f.entry_block().ok_or_else(|| Trap::Host(format!("{} has no body", f.name)))?;
        let mut regs = vec![[0u128; 4]; f.values.len()];
        let params = f.block_params(entry);
        let variadic = f.sig.variadic_from == Some(params.len() as u16);
        if args.len() < params.len() || (!variadic && args.len() != params.len()) {
            return Err(Trap::BadArity);
        }
        // Expose optional scalar arguments in the same naturally aligned
        // eight-byte slots as a pointer-based va_list. Each invocation owns
        // this memory until exec releases the frame.
        let stack_base = self.mem.stack_base();
        let variadic_start = stack_base + self.mem.stack.len() as u64;
        for &arg in &args[params.len()..] {
            let size = arg.ty.bytes().max(8) as usize;
            let at = align_up(self.mem.stack.len(), size);
            if at + size > MAX_STACK {
                return Err(Trap::StackOverflow);
            }
            self.mem.stack.resize(at + size, 0);
            self.mem.store(arg, stack_base + at as u64)?;
        }
        for ((&p, a), param) in params.iter().zip(args).zip(&f.sig.params) {
            regs[p.index()] = if let ArgPurpose::ByVal { size, align } = param.purpose {
                let at = align_up(self.mem.stack.len(), align as usize);
                let end = at.checked_add(size as usize).filter(|&end| end <= MAX_STACK).ok_or(Trap::StackOverflow)?;
                let bytes = self.mem.slice(a.bits as u64, u64::from(size))?.to_vec();
                self.mem.stack.resize(end, 0);
                self.mem.stack[at..end].copy_from_slice(&bytes);
                [u128::from(stack_base + at as u64), 0, 0, 0]
            } else {
                Val::from_words(f.value_type(p), a.words()).words()
            };
        }
        let mut block = entry;
        let mut tmp: Vec<Words> = Vec::new();
        loop {
            let insts = f.block_insts(block);
            let mut next: Option<Block> = None;
            for &inst in insts {
                self.steps += 1;
                if self.steps > self.step_limit {
                    return Err(Trap::StepLimit);
                }
                macro_rules! get {
                    ($v:expr) => {
                        regs[f.resolve($v).index()][0]
                    };
                }
                macro_rules! get_wide {
                    ($v:expr) => {
                        regs[f.resolve($v).index()]
                    };
                }
                macro_rules! ty {
                    ($v:expr) => {
                        f.value_type(f.resolve($v))
                    };
                }
                macro_rules! set {
                    ($n:expr, $bits:expr) => {{
                        let r = f.result(inst, $n);
                        regs[r.index()] = [Val::new(f.value_type(r), $bits).bits, 0, 0, 0];
                    }};
                }
                macro_rules! set_wide {
                    ($n:expr, $words:expr) => {{
                        let r = f.result(inst, $n);
                        regs[r.index()] = Val::from_words(f.value_type(r), $words).words();
                    }};
                }
                let ptr_32 = f.ptr_32;
                let addr_of = |regs: &[Words], a: Value, off: i32| -> u64 {
                    effective_addr(regs[f.resolve(a).index()][0] as u64, off, ptr_32)
                };
                match *f.inst(inst) {
                    ref d @ (InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. }) => {
                        set!(0, eval::const_bits(d).unwrap())
                    }
                    InstData::Splat { shape, arg } => set_wide!(0, eval::splat_wide(shape, get!(arg))),
                    InstData::ExtractLane { shape, lane, arg } => {
                        set!(0, eval::lane_wide(shape, get_wide!(arg), lane as u32))
                    }
                    InstData::InsertLane { shape, lane, args } => {
                        set_wide!(0, eval::set_lane_wide(shape, get_wide!(args[0]), lane as u32, get!(args[1])))
                    }
                    InstData::VUnary { op, shape, arg } => set_wide!(0, eval::vunary_wide(op, shape, get_wide!(arg))),
                    InstData::VBinary { op, shape, args } => {
                        set_wide!(0, eval::vbinary_wide(op, shape, get_wide!(args[0]), get_wide!(args[1])))
                    }
                    InstData::VIcmp { cc, shape, args } => {
                        set_wide!(0, eval::vicmp_wide(cc, shape, get_wide!(args[0]), get_wide!(args[1])))
                    }
                    InstData::VFcmp { cc, shape, args } => {
                        set_wide!(0, eval::vfcmp_wide(cc, shape, get_wide!(args[0]), get_wide!(args[1])))
                    }
                    InstData::VSelect { args } => {
                        set_wide!(0, eval::vselect_wide(get_wide!(args[0]), get_wide!(args[1]), get_wide!(args[2])))
                    }
                    InstData::Shuffle { args, ref idx } => set!(0, eval::shuffle(get!(args[0]), get!(args[1]), idx)),
                    InstData::VBitmask { shape, arg } => set!(0, eval::vbitmask_wide(shape, get_wide!(arg))),
                    InstData::VReduce { op, shape, arg } => set!(0, eval::vreduce_wide(op, shape, get_wide!(arg))),
                    InstData::VConcat { args } => {
                        let (lo, hi) = (get_wide!(args[0]), get_wide!(args[1]));
                        // Two `v128` halves fill words 0 and 1, two `v256` halves all four.
                        if ty!(args[0]) == Type::V256 {
                            set_wide!(0, [lo[0], lo[1], hi[0], hi[1]])
                        } else {
                            set_wide!(0, [lo[0], hi[0], 0, 0])
                        }
                    }
                    InstData::VHalf { hi, arg } => {
                        let w = get_wide!(arg);
                        if ty!(arg) == Type::V512 {
                            set_wide!(0, if hi { [w[2], w[3], 0, 0] } else { [w[0], w[1], 0, 0] })
                        } else {
                            set!(0, if hi { w[1] } else { w[0] })
                        }
                    }
                    InstData::Unary { op, ty, arg } => set!(0, eval::unary(op, ty!(arg), ty, get!(arg))),
                    InstData::Binary { op, args } => {
                        set!(0, eval::binary(op, ty!(args[0]), get!(args[0]), get!(args[1]))?)
                    }
                    InstData::Overflow { op, args } => {
                        let (v, o) = eval::overflow(op, ty!(args[0]), get!(args[0]), get!(args[1]));
                        set!(0, v);
                        set!(1, o as u128);
                    }
                    InstData::Icmp { cc, args } => {
                        set!(0, eval::icmp(cc, ty!(args[0]), get!(args[0]), get!(args[1])) as u128)
                    }
                    InstData::Fcmp { cc, args } => {
                        set!(0, eval::fcmp(cc, ty!(args[0]), get!(args[0]), get!(args[1])) as u128)
                    }
                    InstData::Select { cond, args } => {
                        let c = mask(ty!(cond), get!(cond)) != 0;
                        set_wide!(0, if c { get_wide!(args[0]) } else { get_wide!(args[1]) })
                    }
                    InstData::Load { ty, addr, offset, .. } => {
                        let a = addr_of(&regs, addr, offset);
                        let v = self.mem.load(ty, a)?;
                        set_wide!(0, v.words())
                    }
                    InstData::Store { value, addr, offset, .. } => {
                        let a = addr_of(&regs, addr, offset);
                        self.mem.store(Val::from_words(ty!(value), get_wide!(value)), a)?;
                    }
                    InstData::VariadicStart => set!(0, variadic_start as u128),
                    InstData::StackAddr { slot, offset } => {
                        set!(0, slots[slot.index()].wrapping_add(offset as i64 as u64) as u128)
                    }
                    InstData::Lifetime { kind, slot } => {
                        let (addr, size) = (slots[slot.index()], f.slots[slot.index()].size);
                        match kind {
                            LifetimeKind::Start => self.revive_slot(addr, size),
                            LifetimeKind::End => self.kill_slot(addr, size),
                        }
                    }
                    InstData::SymbolAddr { sym, offset } => {
                        set!(0, self.symbol_addr(sym).wrapping_add(offset as i64 as u64) as u128)
                    }
                    InstData::TlsAddr { data } => set!(0, self.data_addr[data.index()] as u128),
                    InstData::Call { callee, args } => {
                        let a: Vec<Val> = f.list(args).iter().map(|&v| Val::from_words(ty!(v), get_wide!(v))).collect();
                        match self.call_id(callee, &a) {
                            Err(Trap::Unwind(e)) => match self.unwind_edge(f, block, inst) {
                                Some(d) => {
                                    self.exception = e;
                                    next = Some(self.take_edge(f, &d, &mut regs, &mut tmp));
                                    break;
                                }
                                None => return Err(Trap::Unwind(e)),
                            },
                            r => self.write_results(f, inst, &r?, &mut regs)?,
                        }
                    }
                    InstData::CallIndirect { callee, args, .. } => {
                        let addr = get!(callee) as u64;
                        let func_base = self.mem.func_base();
                        let id = if addr >= func_base && (addr - func_base).is_multiple_of(FUNC_STRIDE) {
                            let i = (addr - func_base) / FUNC_STRIDE;
                            if (i as usize) < self.module.decls.funcs.len() { Some(FuncId(i as u32)) } else { None }
                        } else {
                            None
                        };
                        let id = id.ok_or(Trap::BadIndirectCall(addr))?;
                        let a: Vec<Val> = f.list(args).iter().map(|&v| Val::from_words(ty!(v), get_wide!(v))).collect();
                        match self.call_id(id, &a) {
                            Err(Trap::Unwind(e)) => match self.unwind_edge(f, block, inst) {
                                Some(d) => {
                                    self.exception = e;
                                    next = Some(self.take_edge(f, &d, &mut regs, &mut tmp));
                                    break;
                                }
                                None => return Err(Trap::Unwind(e)),
                            },
                            r => self.write_results(f, inst, &r?, &mut regs)?,
                        }
                    }
                    InstData::MemOp { kind, args } => {
                        let dst = get!(args[0]) as u64;
                        let len = get!(args[2]) as u64;
                        match kind {
                            MemOpKind::Copy | MemOpKind::Move => self.mem.copy(dst, get!(args[1]) as u64, len)?,
                            MemOpKind::Set => self.mem.fill(dst, get!(args[1]) as u8, len)?,
                        }
                    }
                    InstData::AtomicLoad { ty, addr, .. } => {
                        let a = addr_of(&regs, addr, 0);
                        let v = self.mem.load(ty, a)?;
                        set_wide!(0, v.words())
                    }
                    InstData::AtomicStore { value, addr, .. } => {
                        let a = addr_of(&regs, addr, 0);
                        self.mem.store(Val::from_words(ty!(value), get_wide!(value)), a)?;
                    }
                    InstData::AtomicRmw { op, ty, addr, value, .. } => {
                        let a = addr_of(&regs, addr, 0);
                        let old = self.mem.load(ty, a)?.bits;
                        let new = eval::atomic_rmw(op, ty, old, get!(value));
                        self.mem.store(Val::new(ty, new), a)?;
                        set!(0, old)
                    }
                    InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                        let a = addr_of(&regs, addr, 0);
                        let old = self.mem.load(ty, a)?.bits;
                        if old == mask(ty, get!(expected)) {
                            self.mem.store(Val::new(ty, get!(replacement)), a)?;
                        }
                        set!(0, old)
                    }
                    InstData::Fence { .. } => {}
                    InstData::Jump { dest } => {
                        next = Some(self.take_edge(f, &dest, &mut regs, &mut tmp));
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        let c = mask(ty!(cond), get!(cond)) != 0;
                        let d = if c { then_dest } else { else_dest };
                        next = Some(self.take_edge(f, &d, &mut regs, &mut tmp));
                    }
                    InstData::Switch { arg, table } => {
                        let x = mask(ty!(arg), get!(arg));
                        let t = &f.switches[table.index()];
                        let d = t.cases.iter().find(|(c, _)| *c as u128 == x).map_or(&t.default, |(_, bc)| bc);
                        next = Some(self.take_edge(f, d, &mut regs, &mut tmp));
                    }
                    InstData::Return { args } => {
                        return Ok(f.list(args).iter().map(|&v| Val::from_words(ty!(v), get_wide!(v))).collect());
                    }
                    InstData::Trap { code } => return Err(Trap::User(code.0)),
                    InstData::LandingPad => set!(0, self.exception as u128),
                    // The invoking call returned.
                    InstData::Invoke { normal, .. } => {
                        next = Some(self.take_edge(f, &normal, &mut regs, &mut tmp));
                    }
                }
            }
            block = next.ok_or_else(|| Trap::Host(format!("{}: block {block} has no terminator", f.name)))?;
        }
    }

    /// The unwind edge of `call`, if it is the invoking call of `block`.
    fn unwind_edge(&self, f: &Function, block: Block, call: Inst) -> Option<BlockCall> {
        let insts = f.block_insts(block);
        match *f.inst(*insts.last()?) {
            InstData::Invoke { unwind, .. } if f.invoking_call(block) == Some(call) => Some(unwind),
            _ => None,
        }
    }

    fn write_results(&self, f: &Function, inst: Inst, r: &[Val], regs: &mut [Words]) -> Result<(), Trap> {
        if r.len() != f.num_results(inst) {
            return Err(Trap::Host(format!("call returned {} values, expected {}", r.len(), f.num_results(inst))));
        }
        for (i, v) in r.iter().enumerate() {
            let res = f.result(inst, i);
            regs[res.index()] = Val::from_words(f.value_type(res), v.words()).words();
        }
        Ok(())
    }

    fn take_edge(&self, f: &Function, bc: &BlockCall, regs: &mut [Words], tmp: &mut Vec<Words>) -> Block {
        tmp.clear();
        tmp.extend(f.list(bc.args).iter().map(|&v| regs[f.resolve(v).index()]));
        for (&p, &x) in f.block_params(bc.block).iter().zip(tmp.iter()) {
            regs[p.index()] = x;
        }
        bc.block
    }
}

/// Outcome of running one function, for differential testing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub result: Result<Vec<Val>, Trap>,
    pub log: Vec<LogEntry>,
    /// Final contents of all writable data objects, by name.
    pub data: Vec<(String, Vec<u8>)>,
    pub heap: Vec<u8>,
}

/// Runs `func(args)` on a fresh interpreter and captures everything observable.
pub fn run_outcome(m: &Module, func: FuncId, args: &[Val], step_limit: u64) -> Outcome {
    let mut it = Interpreter::new(m);
    it.step_limit = step_limit;
    let result = it.call(func, args);
    let data = m
        .decls
        .datas
        .iter()
        .enumerate()
        .filter(|(_, d)| matches!(d.kind, DataKind::Writable | DataKind::Zeroed | DataKind::ThreadLocal))
        .map(|(i, d)| (d.name.clone(), it.data_bytes(DataId::new(i)).to_vec()))
        .collect();
    Outcome { result, log: it.log, data, heap: it.mem.heap }
}

/// Compares an outcome of an original program with that of a transformed one.
/// Returns `Ok` when the original hit UB / the step limit (anything goes) or
/// the outcomes match.
pub fn check_refines(orig: &Outcome, new: &Outcome) -> Result<(), String> {
    if let Err(t) = &orig.result
        && (t.is_ub() || matches!(t, Trap::StepLimit | Trap::StackOverflow))
    {
        return Ok(());
    }
    if orig.result != new.result {
        return Err(format!("result differs: original {:?}, optimized {:?}", orig.result, new.result));
    }
    if orig.log != new.log {
        let i = orig.log.iter().zip(&new.log).position(|(a, b)| a != b).unwrap_or(orig.log.len().min(new.log.len()));
        return Err(format!(
            "call log differs at entry {i}: original {:?}, optimized {:?} (lengths {} vs {})",
            orig.log.get(i),
            new.log.get(i),
            orig.log.len(),
            new.log.len()
        ));
    }
    // The objects the transformed program still has (an optimizer removes
    // the local ones nothing reaches any more), by name.
    if orig.data != new.data {
        let before: std::collections::HashMap<&str, &[u8]> = orig.data.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
        if new.data.iter().any(|(n, b)| before.get(n.as_str()) != Some(&b.as_slice())) {
            return Err("final data memory differs".into());
        }
    }
    if orig.heap != new.heap {
        return Err("final heap differs".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
