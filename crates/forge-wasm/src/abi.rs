//! WebAssembly 32-bit calling convention matching LLVM's `wasm32-unknown-unknown`,
//! `wasm32-wasip1` and `wasm32-wasip2` ABI.

use forge_codegen::{CodegenError, LibCall};
use forge_ir::{FuncDecl, Linkage, Signature, Type};
use smallvec::{SmallVec, smallvec};

use crate::encode::ValType;

/// A concrete WebAssembly function type (`(params) -> (results)`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct WasmFuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

/// Layout of a hidden sret buffer used whenever an IR signature returns more
/// than one WebAssembly value (e.g. `i128` or a `ScalarPair`).
#[derive(Clone, Debug)]
pub struct SretLayout {
    pub size: u32,
    pub align: u32,
    /// `(byte_offset, ir_type)` for each IR return value.
    pub fields: SmallVec<[(u32, Type); 4]>,
}

/// Lowered WebAssembly signature metadata for a Forge IR [`Signature`].
#[derive(Clone, Debug)]
pub struct WasmSig {
    pub wasm_type: WasmFuncType,
    /// Present when the IR return values are returned through a hidden `i32`
    /// sret pointer passed as Wasm parameter 0.
    pub sret: Option<SretLayout>,
    /// Present for C-variadic signatures: index of the first variadic IR param.
    pub variadic_from: Option<usize>,
}

/// ABI alignment in bytes for an IR type under wasm32.
#[inline]
pub fn abi_align(ty: Type) -> u32 {
    match ty {
        Type::I8 => 1,
        Type::I16 | Type::F16 => 2,
        Type::I32 | Type::F32 => 4,
        Type::I64 | Type::F64 => 8,
        Type::I128 | Type::V128 => 16,
        Type::V256 => 32,
        Type::V512 => 64,
    }
}

/// Number of WebAssembly value slots occupied by an IR type.
#[inline]
pub fn val_slots(ty: Type) -> usize {
    match ty {
        Type::I128 => 2,
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64 | Type::V128 => 1,
        Type::V256 | Type::V512 => unreachable!("256-bit and 512-bit vectors (v256, v512) are not supported on wasm32"),
    }
}

/// Map a Forge IR type to its WebAssembly value type(s).
pub fn ir_type_to_wasm(ty: Type) -> SmallVec<[ValType; 2]> {
    match ty {
        Type::I8 | Type::I16 | Type::I32 => smallvec![ValType::I32],
        Type::I64 => smallvec![ValType::I64],
        Type::I128 => smallvec![ValType::I64, ValType::I64],
        Type::F32 => smallvec![ValType::F32],
        Type::F64 => smallvec![ValType::F64],
        Type::V128 => smallvec![ValType::V128],
        Type::F16 => smallvec![ValType::I32],
        Type::V256 | Type::V512 => unreachable!("256-bit and 512-bit vectors (v256, v512) are not supported on wasm32"),
    }
}

/// Align `val` up to `align` (must be power of two).
#[inline]
pub fn align_up(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

pub(crate) fn checked_align_up(val: u32, align: u32) -> Option<u32> {
    debug_assert!(align.is_power_of_two());
    val.checked_add(val.wrapping_neg() & (align - 1))
}

/// Lower a Forge IR [`Signature`] to the wasm32 calling convention.
///
/// For the pinned rustc/LLVM ABI, a Rust scalar pair returned as an LLVM
/// struct is lowered to a hidden pointer even with `+multivalue`. Its
/// fields keep their natural widths and alignment. The frontend already
/// represents C aggregate returns and larger Rust returns with an explicit
/// return pointer, so those signatures have no IR results to legalize.
pub fn lower_sig(sig: &Signature) -> Result<WasmSig, CodegenError> {
    if sig.uses_v256() {
        return Err(CodegenError::Unsupported("256-bit vectors (v256) are not supported on wasm32".into()));
    }
    if sig.uses_v512() {
        return Err(CodegenError::Unsupported("512-bit vectors (v512) are not supported on wasm32".into()));
    }
    let total_ret_slots: usize = sig.returns.iter().map(|r| val_slots(r.ty)).sum();
    let (sret, results) = if total_ret_slots <= 1 {
        let mut r = Vec::with_capacity(total_ret_slots);
        for ret in &sig.returns {
            r.extend(ir_type_to_wasm(ret.ty));
        }
        (None, r)
    } else {
        let too_large = || CodegenError::Unsupported("wasm32 return area exceeds the 32-bit address space".into());
        let mut off = 0u32;
        let mut max_align = 1u32;
        let mut fields = SmallVec::new();
        for ret in &sig.returns {
            let a = abi_align(ret.ty);
            max_align = max_align.max(a);
            off = checked_align_up(off, a).ok_or_else(too_large)?;
            fields.push((off, ret.ty));
            off = off.checked_add(ret.ty.bytes()).ok_or_else(too_large)?;
        }
        let size = checked_align_up(off, max_align).ok_or_else(too_large)?;
        (Some(SretLayout { size, align: max_align, fields }), Vec::new())
    };

    let mut params = Vec::new();
    if sret.is_some() {
        params.push(ValType::I32);
    }

    let variadic_from = sig.variadic_from.map(usize::from);
    let fixed_count = variadic_from.unwrap_or(sig.params.len()).min(sig.params.len());
    for p in &sig.params[..fixed_count] {
        params.extend(ir_type_to_wasm(p.ty));
    }
    if variadic_from.is_some() {
        // C variadic arguments on wasm32 travel as one trailing `i32` pointer
        // to a caller-allocated varargs buffer on the shadow stack.
        params.push(ValType::I32);
    }

    Ok(WasmSig {
        wasm_type: WasmFuncType { params, results },
        sret,
        variadic_from,
    })
}

/// Whether calls of `decl` take its results on the operand stack
/// (`+multivalue`) instead of through a hidden sret pointer: a function
/// local to its object with more than one result slot. Every direct call
/// is in the object, which also gives its address (the table) and its
/// runtime-library name a thunk with the sret convention
/// ([`crate::object::write`]).
pub fn multivalue_returns(decl: &FuncDecl) -> bool {
    decl.linkage == Linkage::Local
        && decl.sig.variadic_from.is_none()
        && decl.wasm_import.is_none()
        && decl.sig.returns.iter().map(|r| val_slots(r.ty)).sum::<usize>() > 1
}

/// The wasm32 signature of the function `decl`: [`lower_sig`], with the
/// results on the operand stack when [`multivalue_returns`].
pub fn lower_decl_sig(decl: &FuncDecl) -> Result<WasmSig, CodegenError> {
    let mut wsig = lower_sig(&decl.sig)?;
    if multivalue_returns(decl) && wsig.sret.take().is_some() {
        wsig.wasm_type.params.remove(0);
        wsig.wasm_type.results = decl.sig.returns.iter().flat_map(|r| ir_type_to_wasm(r.ty)).collect();
    }
    Ok(wsig)
}

/// Compute the memory layout for C variadic arguments stored into the shadow-stack
/// varargs buffer. Returns `(total_size, max_align, offsets_per_arg)`.
pub fn varargs_layout(arg_tys: &[Type]) -> Option<(u32, u32, SmallVec<[u32; 8]>)> {
    let mut off = 0u32;
    let mut max_align = 4u32;
    let mut offsets = SmallVec::with_capacity(arg_tys.len());
    for &ty in arg_tys {
        // In C varargs on wasm32, narrow integers are promoted to at least i32
        // and each slot is aligned to at least 4 bytes (8 for i64/f64, 16 for i128/v128).
        let (size, align) = match ty {
            Type::I8 | Type::I16 | Type::I32 | Type::F16 => (4, 4),
            Type::F32 => (4, 4),
            Type::I64 | Type::F64 => (8, 8),
            Type::I128 | Type::V128 => (16, 16),
            Type::V256 | Type::V512 => return None,
        };
        max_align = max_align.max(align);
        off = checked_align_up(off, align)?;
        offsets.push(off);
        off = off.checked_add(size)?;
    }
    Some((checked_align_up(off, max_align)?, max_align, offsets))
}

/// Forge IR signature for a runtime [`LibCall`] on wasm32.
pub fn libcall_sig(lc: LibCall) -> Signature {
    match lc {
        LibCall::Memcpy | LibCall::Memmove => Signature::new(&[Type::I32, Type::I32, Type::I32], &[Type::I32]),
        LibCall::Memset => Signature::new(&[Type::I32, Type::I32, Type::I32], &[Type::I32]),
        LibCall::Udivti3 | LibCall::Divti3 | LibCall::Umodti3 | LibCall::Modti3 => {
            Signature::new(&[Type::I128, Type::I128], &[Type::I128])
        }
        LibCall::FixDfTi | LibCall::FixUnsDfTi => Signature::new(&[Type::F64], &[Type::I128]),
        LibCall::FixSfTi | LibCall::FixUnsSfTi => Signature::new(&[Type::F32], &[Type::I128]),
        LibCall::FloatTiDf | LibCall::FloatUnTiDf => Signature::new(&[Type::I128], &[Type::F64]),
        LibCall::FloatTiSf | LibCall::FloatUnTiSf => Signature::new(&[Type::I128], &[Type::F32]),
        // Native-only helpers; wasm32 gets no stack protector
        // (`forge_codegen::stack_protect::needs_canary`).
        LibCall::WinTlsIndex
        | LibCall::WinChkstk
        | LibCall::WinChkstkMsvc
        | LibCall::TlsGetAddr
        | LibCall::StackChkGuard
        | LibCall::StackChkFail
        | LibCall::SecurityCookie
        | LibCall::SecurityCheckCookie => {
            Signature::new(&[], &[])
        }
    }
}
