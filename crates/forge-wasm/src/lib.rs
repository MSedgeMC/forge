//! Native WebAssembly 32-bit backend for Forge (`wasm32-unknown-unknown` and
//! `wasm32-wasip1`).
//!
//! Compiles `forge-ir` directly into relocatable WebAssembly object files
//! (`.o` / Linking Convention v2) understood by `wasm-ld` and `rust-lld -flavor wasm`.
//!
//! A module that unwinds (`decls.unwind`, with the `exception-handling`
//! feature) uses WebAssembly 3.0 exception handling: an invoke is its call
//! in a `try_table` whose clause branches to the landing pad, a throw is
//! `throw` of the `__cpp_exception` tag, and a resume is `throw_ref`
//! ([`lower`]). The tag is imported as in LLVM's objects ([`object`]). The
//! assembly that defines it needs no assembler ([`tag_asm`]).

pub mod abi;
pub mod cfg;
pub mod encode;
pub mod features;
mod locals;
pub mod lower;
pub mod object;
pub mod shrink;
pub mod tag_asm;

#[cfg(test)]
mod tests;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple};
use forge_ir::{Function, ModuleDecls};

/// WebAssembly 32-bit [`TargetIsa`] implementation.
pub struct WasmIsa {
    triple: Triple,
}

impl WasmIsa {
    pub fn new(triple: Triple) -> Self {
        Self { triple }
    }
}

/// Construct a boxed [`TargetIsa`] for a `wasm32-*` triple.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(WasmIsa::new(triple))
}

impl TargetIsa for WasmIsa {
    fn name(&self) -> &'static str {
        "wasm32"
    }

    fn triple(&self) -> &Triple {
        &self.triple
    }

    fn cache_features(&self) -> Option<u64> {
        Some(6)
    }

    fn pointer_bytes(&self) -> u32 {
        4
    }

    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        _ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        lower::compile_function(decls, func)
    }
}
