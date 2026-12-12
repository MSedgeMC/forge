//! Shared registry of `__forge_wasm_*` backend pseudo-op intrinsics.
//!
//! Calls to imported functions whose names start with
//! [`WASM_INTRINSIC_PREFIX`] are lowered in place by `forge-wasm` instead of
//! emitting a call of an import. Keeping the canonical table in `forge-ir`
//! lets the frontend (the names it declares), `forge-opt` (purity) and
//! `forge-wasm` (instruction selection) share one source of truth with zero
//! drift.

/// Prefix for backend-lowered WebAssembly instruction pseudo-ops.
pub const WASM_INTRINSIC_PREFIX: &str = "__forge_wasm_";

/// The instruction a WebAssembly backend pseudo-op lowers to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WasmIntrinsicKind {
    /// `memory.size` of memory 0: `() -> i32`, in pages
    /// (`core::arch::wasm32::memory_size`).
    MemorySize,
    /// `memory.grow` of memory 0: `(i32) -> i32`, the size before in pages
    /// or -1 (`core::arch::wasm32::memory_grow`).
    MemoryGrow,
    /// `memory.atomic.wait32`: `(addr: i32, expected: i32, timeout_ns: i64)
    /// -> i32`, 0 woken, 1 not equal, 2 timed out
    /// (`core::arch::wasm32::memory_atomic_wait32`). Needs the `atomics`
    /// feature; traps on an unshared memory.
    MemoryAtomicWait32,
    /// `memory.atomic.wait64`: `(addr: i32, expected: i64, timeout_ns: i64)
    /// -> i32` (`core::arch::wasm32::memory_atomic_wait64`).
    MemoryAtomicWait64,
    /// `memory.atomic.notify`: `(addr: i32, count: i32) -> i32`, the number
    /// of waiters woken (`core::arch::wasm32::memory_atomic_notify`).
    MemoryAtomicNotify,
    /// The marker of a guaranteed tail call (Rust's `become`): `(ptr) ->
    /// ptr`, the address of the callee, which it returns. It emits no
    /// instruction. The indirect call of its result, followed by the
    /// `return` of exactly that call's results, is a `return_call` of the
    /// callee (`return_call_indirect` when the address is not that of a
    /// known function): the caller's frame is gone when the callee runs.
    ///
    /// The marker is tied to its call by that value rather than by its
    /// place, so no pass can hand it to another call: a call through an
    /// address that an opaque call returns is never inlined, devirtualized
    /// or given another signature. A marker whose result nothing reads marks
    /// no call. In every other shape the tail call cannot be guaranteed and
    /// the backend refuses the function instead of growing the stack.
    MustTail,
    /// `throw` of the `__cpp_exception` tag: `(tag: i32, exception: ptr)`,
    /// which never returns (`llvm.wasm.throw`, what std's
    /// `_Unwind_RaiseException` is on `wasm32-unknown-unknown`). The tag
    /// must be the constant 0, LLVM's number for that tag. Needs the
    /// `exception-handling` feature.
    Throw,
    /// What a landing pad that catches does first with its exception:
    /// `(exception: ptr) -> ptr`, the address of the `_Unwind_Exception`
    /// when the exception is of the `__cpp_exception` tag. Any other one
    /// (the embedder's: a JavaScript `Error`, another tag) has no address
    /// and is not Rust's to catch: it is thrown again, unchanged, to the
    /// pad this call unwinds to or out of the function, as it goes past
    /// LLVM's `catch` of the tag. Needs the `exception-handling` feature.
    Catch,
    /// A baseline WebAssembly SIMD128 instruction (`simd128`): `0xFD opcode`,
    /// which pops `arity` `v128` operands, pushed in argument order, and pushes
    /// either one `i32` (`ret_i32 = true`) or one `v128` (`ret_i32 = false`).
    /// It has no immediate.
    Simd128 { opcode: u32, arity: u8, ret_i32: bool },
    /// A relaxed SIMD instruction (`relaxed-simd`): `0xFD opcode`, which
    /// pops `arity` `v128` operands, pushed in argument order, and pushes
    /// one `v128`. It has no immediate.
    ///
    /// Where the specification lets engines differ (out-of-range swizzle
    /// indices and conversions, fused or unfused multiply-add, NaN and
    /// signed-zero operands of min/max, ...), the result is the engine's:
    /// the instruction is an opaque value, never folded and never
    /// rewritten into a generic vector operation.
    RelaxedSimd { opcode: u32, arity: u8 },
}

/// Declarative entry in [`WASM_INTRINSICS`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WasmIntrinsic {
    /// Suffix after [`WASM_INTRINSIC_PREFIX`].
    pub name: &'static str,
    /// The instruction it lowers to.
    pub kind: WasmIntrinsicKind,
    /// Whether the lowered instruction only computes its results from its
    /// operands: it reads and writes no memory or other state, never traps
    /// and never transfers control.
    pub pure: bool,
}

const fn spec(name: &'static str, kind: WasmIntrinsicKind, pure: bool) -> WasmIntrinsic {
    WasmIntrinsic { name, kind, pure }
}

/// A baseline SIMD128 instruction: pure, as it only computes its result from
/// its operands.
const fn simd128(name: &'static str, opcode: u32, arity: u8, ret_i32: bool) -> WasmIntrinsic {
    spec(name, WasmIntrinsicKind::Simd128 { opcode, arity, ret_i32 }, true)
}

/// A relaxed SIMD instruction: pure, as it only computes its result from
/// its operands (the same result for the same operands on one engine).
const fn relaxed(name: &'static str, opcode: u32, arity: u8) -> WasmIntrinsic {
    spec(name, WasmIntrinsicKind::RelaxedSimd { opcode, arity }, true)
}

/// Canonical table of all `__forge_wasm_*` backend pseudo-ops.
///
/// Extending Forge with a new pseudo-op starts by adding an entry here;
/// `forge-wasm`'s lowering matches on its [`WasmIntrinsicKind`].
pub const WASM_INTRINSICS: &[WasmIntrinsic] = &[
    // Linear memory size: read by one, changed by the other (not pure).
    spec("memory_size", WasmIntrinsicKind::MemorySize, false),
    spec("memory_grow", WasmIntrinsicKind::MemoryGrow, false),
    // Threads: they block, wake other threads and read shared memory. Never
    // pure: no pass may fold, move or remove one.
    spec("memory_atomic_wait32", WasmIntrinsicKind::MemoryAtomicWait32, false),
    spec("memory_atomic_wait64", WasmIntrinsicKind::MemoryAtomicWait64, false),
    spec("memory_atomic_notify", WasmIntrinsicKind::MemoryAtomicNotify, false),
    // Not pure: where it is says where the caller's frame ends, so it is
    // never moved, merged with another one or removed.
    spec("musttail", WasmIntrinsicKind::MustTail, false),
    // Never returns: control goes to whatever catches the exception.
    spec("throw", WasmIntrinsicKind::Throw, false),
    // Throws again what it does not catch.
    spec("catch", WasmIntrinsicKind::Catch, false),
    // Baseline SIMD128, in opcode order: the instructions of
    // `core::arch::wasm32` (LLVM's `llvm.wasm.*`) that have no
    // target-independent IR op, with the operand order of both.
    simd128("v128_any_true", 0x53, 1, true),
    simd128("i8x16_all_true", 0x63, 1, true),
    simd128("i8x16_avgr_u", 0x7B, 2, false),
    simd128("i16x8_extadd_pairwise_i8x16_s", 0x7C, 1, false),
    simd128("i16x8_extadd_pairwise_i8x16_u", 0x7D, 1, false),
    simd128("i32x4_extadd_pairwise_i16x8_s", 0x7E, 1, false),
    simd128("i32x4_extadd_pairwise_i16x8_u", 0x7F, 1, false),
    simd128("i16x8_all_true", 0x83, 1, true),
    simd128("i16x8_avgr_u", 0x9B, 2, false),
    simd128("i32x4_all_true", 0xA3, 1, true),
    simd128("i32x4_dot_i16x8_s", 0xBA, 2, false),
    simd128("i64x2_all_true", 0xC3, 1, true),
    // Relaxed SIMD, in opcode order: the instructions of
    // `core::arch::wasm32`'s `*_relaxed_*` functions (LLVM's
    // `llvm.wasm.relaxed.*`), with the operand order of both.
    relaxed("relaxed_swizzle", 0x100, 2),
    relaxed("relaxed_trunc_f32x4_s", 0x101, 1),
    relaxed("relaxed_trunc_f32x4_u", 0x102, 1),
    relaxed("relaxed_trunc_f64x2_s_zero", 0x103, 1),
    relaxed("relaxed_trunc_f64x2_u_zero", 0x104, 1),
    // `a * b + c` and `-(a * b) + c`, fused or not.
    relaxed("relaxed_madd_f32x4", 0x105, 3),
    relaxed("relaxed_nmadd_f32x4", 0x106, 3),
    relaxed("relaxed_madd_f64x2", 0x107, 3),
    relaxed("relaxed_nmadd_f64x2", 0x108, 3),
    // `(a, b, mask)`: `a` where the mask is set, `b` elsewhere.
    relaxed("relaxed_laneselect_i8x16", 0x109, 3),
    relaxed("relaxed_laneselect_i16x8", 0x10A, 3),
    relaxed("relaxed_laneselect_i32x4", 0x10B, 3),
    relaxed("relaxed_laneselect_i64x2", 0x10C, 3),
    relaxed("relaxed_min_f32x4", 0x10D, 2),
    relaxed("relaxed_max_f32x4", 0x10E, 2),
    relaxed("relaxed_min_f64x2", 0x10F, 2),
    relaxed("relaxed_max_f64x2", 0x110, 2),
    relaxed("relaxed_q15mulr_s", 0x111, 2),
    relaxed("relaxed_dot_i8x16_i7x16_s", 0x112, 2),
    // `(a, b, acc)`: the dot product of `a` and `b`, added to `acc`.
    relaxed("relaxed_dot_i8x16_i7x16_add_s", 0x113, 3),
];

/// Symbol of the [`WasmIntrinsicKind::MustTail`] marker.
pub const MUSTTAIL: &str = "__forge_wasm_musttail";

/// Symbol of the [`WasmIntrinsicKind::Throw`] pseudo-op.
pub const THROW: &str = "__forge_wasm_throw";

/// Symbol of the [`WasmIntrinsicKind::Catch`] pseudo-op.
pub const CATCH: &str = "__forge_wasm_catch";

/// Resolves a `__forge_wasm_*` symbol name against [`WASM_INTRINSICS`].
pub fn lookup(symbol: &str) -> Option<WasmIntrinsic> {
    let rest = symbol.strip_prefix(WASM_INTRINSIC_PREFIX)?;
    WASM_INTRINSICS.iter().find(|s| s.name == rest).copied()
}

/// Whether `symbol` names a pure `__forge_wasm_*` pseudo-op.
#[inline]
pub fn is_pure(symbol: &str) -> bool {
    lookup(symbol).is_some_and(|s| s.pure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_has_unique_names_and_roundtrips() {
        let mut seen = HashSet::new();
        for entry in WASM_INTRINSICS {
            assert!(seen.insert(entry.name), "duplicate wasm intrinsic name `{}`", entry.name);
            let symbol = format!("{WASM_INTRINSIC_PREFIX}{}", entry.name);
            assert_eq!(lookup(&symbol), Some(*entry), "failed to resolve `{symbol}`");
            assert_eq!(is_pure(&symbol), entry.pure);
            // The bare suffix is another symbol.
            assert_eq!(lookup(entry.name), None);
        }
    }

    #[test]
    fn memory_intrinsics_keep_their_names_and_are_not_pure() {
        let size = lookup("__forge_wasm_memory_size").unwrap();
        assert_eq!((size.kind, size.pure), (WasmIntrinsicKind::MemorySize, false));
        let grow = lookup("__forge_wasm_memory_grow").unwrap();
        assert_eq!((grow.kind, grow.pure), (WasmIntrinsicKind::MemoryGrow, false));
    }

    #[test]
    fn thread_intrinsics_keep_their_names_and_are_not_pure() {
        for (name, kind) in [
            ("__forge_wasm_memory_atomic_wait32", WasmIntrinsicKind::MemoryAtomicWait32),
            ("__forge_wasm_memory_atomic_wait64", WasmIntrinsicKind::MemoryAtomicWait64),
            ("__forge_wasm_memory_atomic_notify", WasmIntrinsicKind::MemoryAtomicNotify),
        ] {
            let found = lookup(name).unwrap();
            assert_eq!((found.kind, found.pure), (kind, false), "{name}");
            assert!(!is_pure(name), "{name}");
        }
    }

    #[test]
    fn musttail_marker_is_registered_and_never_pure() {
        let marker = lookup(MUSTTAIL).unwrap();
        assert_eq!((marker.kind, marker.pure), (WasmIntrinsicKind::MustTail, false));
        assert!(!is_pure(MUSTTAIL));
        assert_eq!(MUSTTAIL, format!("{WASM_INTRINSIC_PREFIX}musttail"));
        assert_eq!(lookup("__forge_wasm_musttail_call"), None);
    }

    #[test]
    fn throw_is_registered_and_never_pure() {
        let throw = lookup(THROW).unwrap();
        assert_eq!((throw.kind, throw.pure), (WasmIntrinsicKind::Throw, false));
        assert!(!is_pure(THROW));
        assert_eq!(THROW, format!("{WASM_INTRINSIC_PREFIX}throw"));
        assert_eq!(lookup("__forge_wasm_throw_ref"), None);
        assert_eq!(lookup("__forge_wasm_rethrow"), None);
    }

    #[test]
    fn catch_is_registered_and_never_pure() {
        let catch = lookup(CATCH).unwrap();
        assert_eq!((catch.kind, catch.pure), (WasmIntrinsicKind::Catch, false));
        assert!(!is_pure(CATCH));
        assert_eq!(CATCH, format!("{WASM_INTRINSIC_PREFIX}catch"));
        assert_eq!(lookup("__forge_wasm_catch_all"), None);
    }

    #[test]
    fn simd128_intrinsics_match_their_opcodes_in_order() {
        let simd: Vec<(&str, u32, u8, bool)> = WASM_INTRINSICS
            .iter()
            .filter_map(|entry| match entry.kind {
                WasmIntrinsicKind::Simd128 { opcode, arity, ret_i32 } => {
                    assert!(entry.pure, "`{}` is pure", entry.name);
                    assert!(is_pure(&format!("{WASM_INTRINSIC_PREFIX}{}", entry.name)));
                    Some((entry.name, opcode, arity, ret_i32))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            simd,
            vec![
                ("v128_any_true", 0x53, 1, true),
                ("i8x16_all_true", 0x63, 1, true),
                ("i8x16_avgr_u", 0x7B, 2, false),
                ("i16x8_extadd_pairwise_i8x16_s", 0x7C, 1, false),
                ("i16x8_extadd_pairwise_i8x16_u", 0x7D, 1, false),
                ("i32x4_extadd_pairwise_i16x8_s", 0x7E, 1, false),
                ("i32x4_extadd_pairwise_i16x8_u", 0x7F, 1, false),
                ("i16x8_all_true", 0x83, 1, true),
                ("i16x8_avgr_u", 0x9B, 2, false),
                ("i32x4_all_true", 0xA3, 1, true),
                ("i32x4_dot_i16x8_s", 0xBA, 2, false),
                ("i64x2_all_true", 0xC3, 1, true),
            ]
        );
    }

    #[test]
    fn relaxed_simd_intrinsics_cover_the_opcode_range_in_order() {
        let relaxed: Vec<(&str, u32, u8)> = WASM_INTRINSICS
            .iter()
            .filter_map(|entry| match entry.kind {
                WasmIntrinsicKind::RelaxedSimd { opcode, arity } => {
                    assert!(entry.pure, "`{}` is pure", entry.name);
                    assert!(entry.name.starts_with("relaxed_"), "`{}`", entry.name);
                    Some((entry.name, opcode, arity))
                }
                _ => None,
            })
            .collect();
        // One entry per instruction of the proposal, `0x100..=0x113`.
        assert_eq!(relaxed.iter().map(|&(_, opcode, _)| opcode).collect::<Vec<_>>(), (0x100..=0x113).collect::<Vec<_>>());
        let of = |name: &str| {
            let symbol = format!("{WASM_INTRINSIC_PREFIX}{name}");
            assert!(is_pure(&symbol), "`{symbol}`");
            match lookup(&symbol).unwrap().kind {
                WasmIntrinsicKind::RelaxedSimd { opcode, arity } => (opcode, arity),
                kind => panic!("`{symbol}` is {kind:?}"),
            }
        };
        assert_eq!(of("relaxed_swizzle"), (0x100, 2));
        assert_eq!(of("relaxed_trunc_f32x4_s"), (0x101, 1));
        assert_eq!(of("relaxed_trunc_f32x4_u"), (0x102, 1));
        assert_eq!(of("relaxed_trunc_f64x2_s_zero"), (0x103, 1));
        assert_eq!(of("relaxed_trunc_f64x2_u_zero"), (0x104, 1));
        assert_eq!(of("relaxed_madd_f32x4"), (0x105, 3));
        assert_eq!(of("relaxed_nmadd_f32x4"), (0x106, 3));
        assert_eq!(of("relaxed_madd_f64x2"), (0x107, 3));
        assert_eq!(of("relaxed_nmadd_f64x2"), (0x108, 3));
        assert_eq!(of("relaxed_laneselect_i8x16"), (0x109, 3));
        assert_eq!(of("relaxed_laneselect_i16x8"), (0x10A, 3));
        assert_eq!(of("relaxed_laneselect_i32x4"), (0x10B, 3));
        assert_eq!(of("relaxed_laneselect_i64x2"), (0x10C, 3));
        assert_eq!(of("relaxed_min_f32x4"), (0x10D, 2));
        assert_eq!(of("relaxed_max_f32x4"), (0x10E, 2));
        assert_eq!(of("relaxed_min_f64x2"), (0x10F, 2));
        assert_eq!(of("relaxed_max_f64x2"), (0x110, 2));
        assert_eq!(of("relaxed_q15mulr_s"), (0x111, 2));
        assert_eq!(of("relaxed_dot_i8x16_i7x16_s"), (0x112, 2));
        assert_eq!(of("relaxed_dot_i8x16_i7x16_add_s"), (0x113, 3));
    }

    #[test]
    fn other_symbols_are_not_intrinsics() {
        for symbol in [
            "__forge_wasm_",
            "__forge_wasm_unknown",
            "__forge_wasm_memory_size_0",
            "__forge_wasm_memory",
            "__forge_wasm_memory_atomic",
            "__forge_wasm_memory_atomic_wait",
            "__forge_wasm_atomic_fence",
            "__forge_wasm_relaxed_",
            "__forge_wasm_relaxed_madd",
            "__forge_wasm_relaxed_swizzle_i8x16",
            "__forge_x86_cpuid",
            "memory_size",
            "memcpy",
            "",
        ] {
            assert_eq!(lookup(symbol), None, "`{symbol}`");
            assert!(!is_pure(symbol), "`{symbol}`");
        }
    }
}
