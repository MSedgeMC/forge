//! Loads and stores around a reload, lowered and run (shared by
//! `forward_pairing.rs` and `forward_pairing_off.rs`).

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::MInst;
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;

/// One word stored and read straight back with its neighbour.
pub const RELOAD: &str = "func @f(i64, i64) -> i64 export {
block0(p: i64, a: i64):
  store a, p+8
  x = load.i64 p
  y = load.i64 p+8
  k = iconst.i64 1
  z = ishl y, k
  r = bxor x, z
  return r
}";

/// The same with the reload in the block the store's block jumps to (the
/// shape of unoptimized code).
pub const RELOAD_ACROSS_JUMP: &str = "func @f(i64, i64) -> i64 export {
block0(p: i64, a: i64):
  store a, p+8
  jump block1
block1:
  x = load.i64 p
  y = load.i64 p+8
  k = iconst.i64 1
  z = ishl y, k
  r = bxor x, z
  return r
}";

/// The machine instructions of the single function of `src`, after
/// instruction selection (and pairing), before register allocation.
pub fn lower(src: &str) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    std::mem::take(&mut c.insts)
}

/// The `ldp`s and the `stp`s of `v`.
pub fn pairs(v: &[MInst]) -> (usize, usize) {
    let loads = v.iter().filter(|i| matches!(i, MInst::LoadPair { .. })).count();
    let stores = v.iter().filter(|i| matches!(i, MInst::StorePair { .. })).count();
    (loads, stores)
}

/// The single loads and stores of `v`.
pub fn singles(v: &[MInst]) -> (usize, usize) {
    let loads = v.iter().filter(|i| matches!(i, MInst::Load { .. })).count();
    let stores = v.iter().filter(|i| matches!(i, MInst::Store { .. })).count();
    (loads, stores)
}

/// Compiles `src` (one of the reloads above) and checks what it computes
/// and leaves in memory.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn run_reload(src: &str) {
    use forge_codegen::{CodegenContext, Triple};
    let m = parse_module(src).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(cf.relocs.is_empty());
    let w: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let jit = super::guards::Jit::new(&w);
    const FILL: u64 = 0x5555_5555_5555_5555;
    for a in [0u64, 2, u64::MAX, 0x0123_4567_89ab_cdef] {
        let mut buf = [FILL; 4];
        let r = jit.call([buf.as_mut_ptr().wrapping_add(1) as u64, a, 0, 0]);
        assert_eq!(r, FILL ^ (a << 1), "{a:x}");
        assert_eq!(buf, [FILL, FILL, a, FILL]);
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn run_reload(_: &str) {}
