//! Low-level WebAssembly binary encoding helpers (LEB128, opcodes, sections).

/// WebAssembly value types.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum ValType {
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
    /// `exnref` (`exception-handling`): a caught exception, or null.
    ExnRef = 0x69,
}

/// WebAssembly section IDs (standard binary format).
pub mod sec {
    pub const CUSTOM: u8 = 0;
    pub const TYPE: u8 = 1;
    pub const IMPORT: u8 = 2;
    pub const FUNCTION: u8 = 3;
    pub const ELEMENT: u8 = 9;
    pub const CODE: u8 = 10;
    pub const DATA: u8 = 11;
    pub const DATA_COUNT: u8 = 12;
    /// Exception tags (`exception-handling`); between Memory and Global.
    pub const TAG: u8 = 13;
}

/// Kinds of the catch clauses of a `try_table` (`exception-handling`).
/// A clause is its kind, a tag index for the two `catch` kinds, then the
/// label it branches to, counted from outside the `try_table`.
pub mod catch {
    /// `catch <tag> <label>`: the exception's values.
    pub const CATCH: u8 = 0x00;
    /// `catch_ref <tag> <label>`: the exception's values and its `exnref`.
    pub const CATCH_REF: u8 = 0x01;
    /// `catch_all <label>`: nothing.
    pub const CATCH_ALL: u8 = 0x02;
    /// `catch_all_ref <label>`: the `exnref`.
    pub const CATCH_ALL_REF: u8 = 0x03;
}

/// WebAssembly instruction opcodes.
#[allow(dead_code)]
pub mod op {
    // Control
    pub const UNREACHABLE: u8 = 0x00;
    pub const NOP: u8 = 0x01;
    pub const BLOCK: u8 = 0x02;
    pub const LOOP: u8 = 0x03;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    /// `throw <tag>` (`exception-handling`).
    pub const THROW: u8 = 0x08;
    /// `throw_ref` (`exception-handling`): rethrows the `exnref` on the stack.
    pub const THROW_REF: u8 = 0x0A;
    pub const END: u8 = 0x0B;
    pub const BR: u8 = 0x0C;
    pub const BR_IF: u8 = 0x0D;
    pub const BR_TABLE: u8 = 0x0E;
    pub const RETURN: u8 = 0x0F;
    pub const CALL: u8 = 0x10;
    pub const CALL_INDIRECT: u8 = 0x11;
    /// `return_call <func>` (`tail-call`).
    pub const RETURN_CALL: u8 = 0x12;
    /// `return_call_indirect <type> <table>` (`tail-call`).
    pub const RETURN_CALL_INDIRECT: u8 = 0x13;
    /// `try_table <blocktype> <catch clauses>` (`exception-handling`); the
    /// clause kinds are in [`catch`](super::catch).
    pub const TRY_TABLE: u8 = 0x1F;

    // Parametric
    pub const DROP: u8 = 0x1A;
    pub const SELECT: u8 = 0x1B;

    // Variable
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;
    pub const GLOBAL_GET: u8 = 0x23;
    pub const GLOBAL_SET: u8 = 0x24;

    // Memory
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const F32_LOAD: u8 = 0x2A;
    pub const F64_LOAD: u8 = 0x2B;
    pub const I32_LOAD8_S: u8 = 0x2C;
    pub const I32_LOAD8_U: u8 = 0x2D;
    pub const I32_LOAD16_S: u8 = 0x2E;
    pub const I32_LOAD16_U: u8 = 0x2F;
    pub const I64_LOAD8_S: u8 = 0x30;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_S: u8 = 0x32;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_S: u8 = 0x34;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const F32_STORE: u8 = 0x38;
    pub const F64_STORE: u8 = 0x39;
    pub const I32_STORE8: u8 = 0x3A;
    pub const I32_STORE16: u8 = 0x3B;
    pub const I64_STORE8: u8 = 0x3C;
    pub const I64_STORE16: u8 = 0x3D;
    pub const I64_STORE32: u8 = 0x3E;

    // Constants
    pub const MEMORY_SIZE: u8 = 0x3F;
    pub const MEMORY_GROW: u8 = 0x40;
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;
    pub const F32_CONST: u8 = 0x43;
    pub const F64_CONST: u8 = 0x44;

    // i32 comparisons
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_EQ: u8 = 0x46;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_GT_S: u8 = 0x4A;
    pub const I32_GT_U: u8 = 0x4B;
    pub const I32_LE_S: u8 = 0x4C;
    pub const I32_LE_U: u8 = 0x4D;
    pub const I32_GE_S: u8 = 0x4E;
    pub const I32_GE_U: u8 = 0x4F;

    // i64 comparisons
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_EQ: u8 = 0x51;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_S: u8 = 0x53;
    pub const I64_LT_U: u8 = 0x54;
    pub const I64_GT_S: u8 = 0x55;
    pub const I64_GT_U: u8 = 0x56;
    pub const I64_LE_S: u8 = 0x57;
    pub const I64_LE_U: u8 = 0x58;
    pub const I64_GE_S: u8 = 0x59;
    pub const I64_GE_U: u8 = 0x5A;

    // f32 comparisons
    pub const F32_EQ: u8 = 0x5B;
    pub const F32_NE: u8 = 0x5C;
    pub const F32_LT: u8 = 0x5D;
    pub const F32_GT: u8 = 0x5E;
    pub const F32_LE: u8 = 0x5F;
    pub const F32_GE: u8 = 0x60;

    // f64 comparisons
    pub const F64_EQ: u8 = 0x61;
    pub const F64_NE: u8 = 0x62;
    pub const F64_LT: u8 = 0x63;
    pub const F64_GT: u8 = 0x64;
    pub const F64_LE: u8 = 0x65;
    pub const F64_GE: u8 = 0x66;

    // i32 numeric
    pub const I32_CLZ: u8 = 0x67;
    pub const I32_CTZ: u8 = 0x68;
    pub const I32_POPCNT: u8 = 0x69;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_DIV_S: u8 = 0x6D;
    pub const I32_DIV_U: u8 = 0x6E;
    pub const I32_REM_S: u8 = 0x6F;
    pub const I32_REM_U: u8 = 0x70;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I32_ROTL: u8 = 0x77;
    pub const I32_ROTR: u8 = 0x78;

    // i64 numeric
    pub const I64_CLZ: u8 = 0x79;
    pub const I64_CTZ: u8 = 0x7A;
    pub const I64_POPCNT: u8 = 0x7B;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_DIV_S: u8 = 0x7F;
    pub const I64_DIV_U: u8 = 0x80;
    pub const I64_REM_S: u8 = 0x81;
    pub const I64_REM_U: u8 = 0x82;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I64_ROTL: u8 = 0x89;
    pub const I64_ROTR: u8 = 0x8A;

    // f32 numeric
    pub const F32_ABS: u8 = 0x8B;
    pub const F32_NEG: u8 = 0x8C;
    pub const F32_CEIL: u8 = 0x8D;
    pub const F32_FLOOR: u8 = 0x8E;
    pub const F32_TRUNC: u8 = 0x8F;
    pub const F32_NEAREST: u8 = 0x90;
    pub const F32_SQRT: u8 = 0x91;
    pub const F32_ADD: u8 = 0x92;
    pub const F32_SUB: u8 = 0x93;
    pub const F32_MUL: u8 = 0x94;
    pub const F32_DIV: u8 = 0x95;
    pub const F32_MIN: u8 = 0x96;
    pub const F32_MAX: u8 = 0x97;
    pub const F32_COPYSIGN: u8 = 0x98;

    // f64 numeric
    pub const F64_ABS: u8 = 0x99;
    pub const F64_NEG: u8 = 0x9A;
    pub const F64_CEIL: u8 = 0x9B;
    pub const F64_FLOOR: u8 = 0x9C;
    pub const F64_TRUNC: u8 = 0x9D;
    pub const F64_NEAREST: u8 = 0x9E;
    pub const F64_SQRT: u8 = 0x9F;
    pub const F64_ADD: u8 = 0xA0;
    pub const F64_SUB: u8 = 0xA1;
    pub const F64_MUL: u8 = 0xA2;
    pub const F64_DIV: u8 = 0xA3;
    pub const F64_MIN: u8 = 0xA4;
    pub const F64_MAX: u8 = 0xA5;
    pub const F64_COPYSIGN: u8 = 0xA6;

    // Conversions
    pub const I32_WRAP_I64: u8 = 0xA7;
    pub const I64_EXTEND_I32_S: u8 = 0xAC;
    pub const I64_EXTEND_I32_U: u8 = 0xAD;
    pub const F32_CONVERT_I32_S: u8 = 0xB2;
    pub const F32_CONVERT_I32_U: u8 = 0xB3;
    pub const F32_CONVERT_I64_S: u8 = 0xB4;
    pub const F32_CONVERT_I64_U: u8 = 0xB5;
    pub const F32_DEMOTE_F64: u8 = 0xB6;
    pub const F64_CONVERT_I32_S: u8 = 0xB7;
    pub const F64_CONVERT_I32_U: u8 = 0xB8;
    pub const F64_CONVERT_I64_S: u8 = 0xB9;
    pub const F64_CONVERT_I64_U: u8 = 0xBA;
    pub const F64_PROMOTE_F32: u8 = 0xBB;
    pub const I32_REINTERPRET_F32: u8 = 0xBC;
    pub const I64_REINTERPRET_F64: u8 = 0xBD;
    pub const F32_REINTERPRET_I32: u8 = 0xBE;
    pub const F64_REINTERPRET_I64: u8 = 0xBF;

    // Sign-extension ops (+sign-ext)
    pub const I32_EXTEND8_S: u8 = 0xC0;
    pub const I32_EXTEND16_S: u8 = 0xC1;
    pub const I64_EXTEND8_S: u8 = 0xC2;
    pub const I64_EXTEND16_S: u8 = 0xC3;
    pub const I64_EXTEND32_S: u8 = 0xC4;

    // Reference
    /// `ref.null <heaptype>`.
    pub const REF_NULL: u8 = 0xD0;

    // 0xFC prefix: saturating float-to-int & bulk-memory
    pub const PREFIX_FC: u8 = 0xFC;
    pub const FC_I32_TRUNC_SAT_F32_S: u32 = 0;
    pub const FC_I32_TRUNC_SAT_F32_U: u32 = 1;
    pub const FC_I32_TRUNC_SAT_F64_S: u32 = 2;
    pub const FC_I32_TRUNC_SAT_F64_U: u32 = 3;
    pub const FC_I64_TRUNC_SAT_F32_S: u32 = 4;
    pub const FC_I64_TRUNC_SAT_F32_U: u32 = 5;
    pub const FC_I64_TRUNC_SAT_F64_S: u32 = 6;
    pub const FC_I64_TRUNC_SAT_F64_U: u32 = 7;
    pub const FC_MEMORY_COPY: u32 = 10;
    pub const FC_MEMORY_FILL: u32 = 11;

    // 0xFD prefix: SIMD128
    pub const PREFIX_FD: u8 = 0xFD;
    pub const FD_V128_LOAD: u32 = 0;
    pub const FD_V128_LOAD64_SPLAT: u32 = 10;
    pub const FD_V128_STORE: u32 = 11;
    pub const FD_V128_CONST: u32 = 12;
    pub const FD_I8X16_SHUFFLE: u32 = 13;
    pub const FD_I8X16_SWIZZLE: u32 = 14;
    pub const FD_I8X16_SPLAT: u32 = 15;
    pub const FD_I16X8_SPLAT: u32 = 16;
    pub const FD_I32X4_SPLAT: u32 = 17;
    pub const FD_I64X2_SPLAT: u32 = 18;
    pub const FD_F32X4_SPLAT: u32 = 19;
    pub const FD_F64X2_SPLAT: u32 = 20;
    pub const FD_I8X16_EXTRACT_LANE_U: u32 = 22;
    pub const FD_I8X16_REPLACE_LANE: u32 = 23;
    pub const FD_I16X8_EXTRACT_LANE_U: u32 = 25;
    pub const FD_I16X8_REPLACE_LANE: u32 = 26;
    pub const FD_I32X4_EXTRACT_LANE: u32 = 27;
    pub const FD_I32X4_REPLACE_LANE: u32 = 28;
    pub const FD_I64X2_EXTRACT_LANE: u32 = 29;
    pub const FD_I64X2_REPLACE_LANE: u32 = 30;
    pub const FD_F32X4_EXTRACT_LANE: u32 = 31;
    pub const FD_F32X4_REPLACE_LANE: u32 = 32;
    pub const FD_F64X2_EXTRACT_LANE: u32 = 33;
    pub const FD_F64X2_REPLACE_LANE: u32 = 34;
    pub const FD_V128_NOT: u32 = 77;
    pub const FD_V128_AND: u32 = 78;
    pub const FD_V128_OR: u32 = 80;
    pub const FD_V128_XOR: u32 = 81;
    pub const FD_V128_BITSELECT: u32 = 82;
    pub const FD_V128_ANY_TRUE: u32 = 83;
    pub const FD_I8X16_ALL_TRUE: u32 = 99;
    pub const FD_I8X16_AVGR_U: u32 = 123;
    pub const FD_I16X8_EXTADD_PAIRWISE_I8X16_S: u32 = 124;
    pub const FD_I16X8_EXTADD_PAIRWISE_I8X16_U: u32 = 125;
    pub const FD_I32X4_EXTADD_PAIRWISE_I16X8_S: u32 = 126;
    pub const FD_I32X4_EXTADD_PAIRWISE_I16X8_U: u32 = 127;
    pub const FD_I16X8_ALL_TRUE: u32 = 131;
    pub const FD_I16X8_AVGR_U: u32 = 155;
    pub const FD_I32X4_ALL_TRUE: u32 = 163;
    pub const FD_I32X4_DOT_I16X8_S: u32 = 186;
    pub const FD_I64X2_ALL_TRUE: u32 = 195;
    pub const FD_I64X2_EXTEND_LOW_I32X4_U: u32 = 201;
    pub const FD_I64X2_EXTEND_HIGH_I32X4_U: u32 = 202;
    pub const FD_I64X2_EXTMUL_LOW_I32X4_U: u32 = 222;
    pub const FD_I64X2_EXTMUL_HIGH_I32X4_U: u32 = 223;

    // 0xFD prefix, 0x100..=0x113: relaxed SIMD (`relaxed-simd`). The
    // subopcode is a two-byte ULEB (`0x100` is `80 02`).
    pub const FD_I8X16_RELAXED_SWIZZLE: u32 = 0x100;
    pub const FD_I32X4_RELAXED_TRUNC_F32X4_S: u32 = 0x101;
    pub const FD_I32X4_RELAXED_TRUNC_F32X4_U: u32 = 0x102;
    pub const FD_I32X4_RELAXED_TRUNC_F64X2_S_ZERO: u32 = 0x103;
    pub const FD_I32X4_RELAXED_TRUNC_F64X2_U_ZERO: u32 = 0x104;
    pub const FD_F32X4_RELAXED_MADD: u32 = 0x105;
    pub const FD_F32X4_RELAXED_NMADD: u32 = 0x106;
    pub const FD_F64X2_RELAXED_MADD: u32 = 0x107;
    pub const FD_F64X2_RELAXED_NMADD: u32 = 0x108;
    pub const FD_I8X16_RELAXED_LANESELECT: u32 = 0x109;
    pub const FD_I16X8_RELAXED_LANESELECT: u32 = 0x10A;
    pub const FD_I32X4_RELAXED_LANESELECT: u32 = 0x10B;
    pub const FD_I64X2_RELAXED_LANESELECT: u32 = 0x10C;
    pub const FD_F32X4_RELAXED_MIN: u32 = 0x10D;
    pub const FD_F32X4_RELAXED_MAX: u32 = 0x10E;
    pub const FD_F64X2_RELAXED_MIN: u32 = 0x10F;
    pub const FD_F64X2_RELAXED_MAX: u32 = 0x110;
    pub const FD_I16X8_RELAXED_Q15MULR_S: u32 = 0x111;
    pub const FD_I16X8_RELAXED_DOT_I8X16_I7X16_S: u32 = 0x112;
    pub const FD_I32X4_RELAXED_DOT_I8X16_I7X16_ADD_S: u32 = 0x113;

    // 0xFE prefix: threads (`atomics`). The memarg of every access is its
    // natural alignment; the narrow forms zero-extend.
    pub const PREFIX_FE: u8 = 0xFE;
    pub const FE_MEMORY_ATOMIC_NOTIFY: u32 = 0x00;
    pub const FE_MEMORY_ATOMIC_WAIT32: u32 = 0x01;
    pub const FE_MEMORY_ATOMIC_WAIT64: u32 = 0x02;
    /// `atomic.fence`, followed by one zero byte.
    pub const FE_ATOMIC_FENCE: u32 = 0x03;
    pub const FE_I32_ATOMIC_LOAD: u32 = 0x10;
    pub const FE_I64_ATOMIC_LOAD: u32 = 0x11;
    pub const FE_I32_ATOMIC_LOAD8_U: u32 = 0x12;
    pub const FE_I32_ATOMIC_LOAD16_U: u32 = 0x13;
    pub const FE_I64_ATOMIC_LOAD8_U: u32 = 0x14;
    pub const FE_I64_ATOMIC_LOAD16_U: u32 = 0x15;
    pub const FE_I64_ATOMIC_LOAD32_U: u32 = 0x16;
    pub const FE_I32_ATOMIC_STORE: u32 = 0x17;
    pub const FE_I64_ATOMIC_STORE: u32 = 0x18;
    pub const FE_I32_ATOMIC_STORE8: u32 = 0x19;
    pub const FE_I32_ATOMIC_STORE16: u32 = 0x1A;
    pub const FE_I64_ATOMIC_STORE8: u32 = 0x1B;
    pub const FE_I64_ATOMIC_STORE16: u32 = 0x1C;
    pub const FE_I64_ATOMIC_STORE32: u32 = 0x1D;
    pub const FE_I32_ATOMIC_RMW_ADD: u32 = 0x1E;
    pub const FE_I64_ATOMIC_RMW_ADD: u32 = 0x1F;
    pub const FE_I32_ATOMIC_RMW8_ADD_U: u32 = 0x20;
    pub const FE_I32_ATOMIC_RMW16_ADD_U: u32 = 0x21;
    pub const FE_I64_ATOMIC_RMW8_ADD_U: u32 = 0x22;
    pub const FE_I64_ATOMIC_RMW16_ADD_U: u32 = 0x23;
    pub const FE_I64_ATOMIC_RMW32_ADD_U: u32 = 0x24;
    pub const FE_I32_ATOMIC_RMW_SUB: u32 = 0x25;
    pub const FE_I64_ATOMIC_RMW_SUB: u32 = 0x26;
    pub const FE_I32_ATOMIC_RMW8_SUB_U: u32 = 0x27;
    pub const FE_I32_ATOMIC_RMW16_SUB_U: u32 = 0x28;
    pub const FE_I64_ATOMIC_RMW8_SUB_U: u32 = 0x29;
    pub const FE_I64_ATOMIC_RMW16_SUB_U: u32 = 0x2A;
    pub const FE_I64_ATOMIC_RMW32_SUB_U: u32 = 0x2B;
    pub const FE_I32_ATOMIC_RMW_AND: u32 = 0x2C;
    pub const FE_I64_ATOMIC_RMW_AND: u32 = 0x2D;
    pub const FE_I32_ATOMIC_RMW8_AND_U: u32 = 0x2E;
    pub const FE_I32_ATOMIC_RMW16_AND_U: u32 = 0x2F;
    pub const FE_I64_ATOMIC_RMW8_AND_U: u32 = 0x30;
    pub const FE_I64_ATOMIC_RMW16_AND_U: u32 = 0x31;
    pub const FE_I64_ATOMIC_RMW32_AND_U: u32 = 0x32;
    pub const FE_I32_ATOMIC_RMW_OR: u32 = 0x33;
    pub const FE_I64_ATOMIC_RMW_OR: u32 = 0x34;
    pub const FE_I32_ATOMIC_RMW8_OR_U: u32 = 0x35;
    pub const FE_I32_ATOMIC_RMW16_OR_U: u32 = 0x36;
    pub const FE_I64_ATOMIC_RMW8_OR_U: u32 = 0x37;
    pub const FE_I64_ATOMIC_RMW16_OR_U: u32 = 0x38;
    pub const FE_I64_ATOMIC_RMW32_OR_U: u32 = 0x39;
    pub const FE_I32_ATOMIC_RMW_XOR: u32 = 0x3A;
    pub const FE_I64_ATOMIC_RMW_XOR: u32 = 0x3B;
    pub const FE_I32_ATOMIC_RMW8_XOR_U: u32 = 0x3C;
    pub const FE_I32_ATOMIC_RMW16_XOR_U: u32 = 0x3D;
    pub const FE_I64_ATOMIC_RMW8_XOR_U: u32 = 0x3E;
    pub const FE_I64_ATOMIC_RMW16_XOR_U: u32 = 0x3F;
    pub const FE_I64_ATOMIC_RMW32_XOR_U: u32 = 0x40;
    pub const FE_I32_ATOMIC_RMW_XCHG: u32 = 0x41;
    pub const FE_I64_ATOMIC_RMW_XCHG: u32 = 0x42;
    pub const FE_I32_ATOMIC_RMW8_XCHG_U: u32 = 0x43;
    pub const FE_I32_ATOMIC_RMW16_XCHG_U: u32 = 0x44;
    pub const FE_I64_ATOMIC_RMW8_XCHG_U: u32 = 0x45;
    pub const FE_I64_ATOMIC_RMW16_XCHG_U: u32 = 0x46;
    pub const FE_I64_ATOMIC_RMW32_XCHG_U: u32 = 0x47;
    pub const FE_I32_ATOMIC_RMW_CMPXCHG: u32 = 0x48;
    pub const FE_I64_ATOMIC_RMW_CMPXCHG: u32 = 0x49;
    pub const FE_I32_ATOMIC_RMW8_CMPXCHG_U: u32 = 0x4A;
    pub const FE_I32_ATOMIC_RMW16_CMPXCHG_U: u32 = 0x4B;
    pub const FE_I64_ATOMIC_RMW8_CMPXCHG_U: u32 = 0x4C;
    pub const FE_I64_ATOMIC_RMW16_CMPXCHG_U: u32 = 0x4D;
    pub const FE_I64_ATOMIC_RMW32_CMPXCHG_U: u32 = 0x4E;

    /// Empty block type (`[] -> []`).
    pub const BLOCK_VOID: u8 = 0x40;
}

/// Write an unsigned LEB128 integer.
#[inline]
pub fn uleb32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a signed LEB128 32-bit integer.
#[inline]
pub fn sleb32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a signed LEB128 64-bit integer.
#[inline]
pub fn sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Write a fixed 5-byte padded unsigned LEB128 (for relocatable immediates).
#[inline]
pub fn uleb32_padded5(out: &mut Vec<u8>, v: u32) {
    out.push(((v & 0x7F) as u8) | 0x80);
    out.push((((v >> 7) & 0x7F) as u8) | 0x80);
    out.push((((v >> 14) & 0x7F) as u8) | 0x80);
    out.push((((v >> 21) & 0x7F) as u8) | 0x80);
    out.push(((v >> 28) & 0x0F) as u8);
}

/// Patch a 5-byte padded unsigned LEB128 in place.
#[inline]
pub fn patch_uleb32_padded5(buf: &mut [u8], offset: usize, v: u32) {
    buf[offset] = ((v & 0x7F) as u8) | 0x80;
    buf[offset + 1] = (((v >> 7) & 0x7F) as u8) | 0x80;
    buf[offset + 2] = (((v >> 14) & 0x7F) as u8) | 0x80;
    buf[offset + 3] = (((v >> 21) & 0x7F) as u8) | 0x80;
    buf[offset + 4] = ((v >> 28) & 0x0F) as u8;
}

/// Write a fixed 5-byte padded signed LEB128 (for relocatable `i32.const`).
#[inline]
pub fn sleb32_padded5(out: &mut Vec<u8>, v: i32) {
    let u = v as u32;
    let sign = if v < 0 { 0x70 } else { 0x00 };
    out.push(((u & 0x7F) as u8) | 0x80);
    out.push((((u >> 7) & 0x7F) as u8) | 0x80);
    out.push((((u >> 14) & 0x7F) as u8) | 0x80);
    out.push((((u >> 21) & 0x7F) as u8) | 0x80);
    out.push((((u >> 28) & 0x0F) as u8) | sign);
}

/// Patch a 5-byte padded signed LEB128 in place.
#[inline]
pub fn patch_sleb32_padded5(buf: &mut [u8], offset: usize, v: i32) {
    let u = v as u32;
    let sign = if v < 0 { 0x70 } else { 0x00 };
    buf[offset] = ((u & 0x7F) as u8) | 0x80;
    buf[offset + 1] = (((u >> 7) & 0x7F) as u8) | 0x80;
    buf[offset + 2] = (((u >> 14) & 0x7F) as u8) | 0x80;
    buf[offset + 3] = (((u >> 21) & 0x7F) as u8) | 0x80;
    buf[offset + 4] = (((u >> 28) & 0x0F) as u8) | sign;
}

/// Write a length-prefixed UTF-8 string.
#[inline]
pub fn write_str(out: &mut Vec<u8>, s: &str) {
    uleb32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Write a standard or custom section header + payload.
pub fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    uleb32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Write a custom section (`id = 0`) with its name prefix.
pub fn write_custom_section(out: &mut Vec<u8>, name: &str, body: &[u8]) {
    let mut name_buf = Vec::with_capacity(name.len() + 5);
    write_str(&mut name_buf, name);
    out.push(sec::CUSTOM);
    uleb32(out, (name_buf.len() + body.len()) as u32);
    out.extend_from_slice(&name_buf);
    out.extend_from_slice(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxed_simd_subopcodes_are_two_byte_ulebs() {
        let enc = |v: u32| {
            let mut out = Vec::new();
            uleb32(&mut out, v);
            out
        };
        assert_eq!(enc(op::FD_I8X16_RELAXED_SWIZZLE), [0x80, 0x02]);
        assert_eq!(enc(op::FD_F32X4_RELAXED_MADD), [0x85, 0x02]);
        assert_eq!(enc(op::FD_I32X4_RELAXED_DOT_I8X16_I7X16_ADD_S), [0x93, 0x02]);
        // The last plain SIMD128 instruction and the first relaxed one.
        assert_eq!(enc(0xFF), [0xFF, 0x01]);
    }

    #[test]
    fn atomic_subopcodes_come_in_families_of_seven() {
        // i32, i64, i32 8-bit, i32 16-bit, i64 8-bit, i64 16-bit, i64 32-bit.
        let families = [
            (op::FE_I32_ATOMIC_LOAD, op::FE_I64_ATOMIC_LOAD32_U),
            (op::FE_I32_ATOMIC_STORE, op::FE_I64_ATOMIC_STORE32),
            (op::FE_I32_ATOMIC_RMW_ADD, op::FE_I64_ATOMIC_RMW32_ADD_U),
            (op::FE_I32_ATOMIC_RMW_SUB, op::FE_I64_ATOMIC_RMW32_SUB_U),
            (op::FE_I32_ATOMIC_RMW_AND, op::FE_I64_ATOMIC_RMW32_AND_U),
            (op::FE_I32_ATOMIC_RMW_OR, op::FE_I64_ATOMIC_RMW32_OR_U),
            (op::FE_I32_ATOMIC_RMW_XOR, op::FE_I64_ATOMIC_RMW32_XOR_U),
            (op::FE_I32_ATOMIC_RMW_XCHG, op::FE_I64_ATOMIC_RMW32_XCHG_U),
            (op::FE_I32_ATOMIC_RMW_CMPXCHG, op::FE_I64_ATOMIC_RMW32_CMPXCHG_U),
        ];
        for (i, (first, last)) in families.into_iter().enumerate() {
            assert_eq!(first, 0x10 + 7 * i as u32);
            assert_eq!(last, first + 6);
        }
        assert_eq!(op::FE_I64_ATOMIC_RMW32_CMPXCHG_U, 0x4E);
        // The encodings LLVM emits for `wait32`, `wait64` and `fence`.
        assert_eq!((op::FE_MEMORY_ATOMIC_WAIT32, op::FE_MEMORY_ATOMIC_WAIT64, op::FE_ATOMIC_FENCE), (1, 2, 3));
        assert_eq!((op::FE_I32_ATOMIC_RMW8_XCHG_U, op::FE_I32_ATOMIC_RMW16_CMPXCHG_U), (0x43, 0x4B));
    }
}
