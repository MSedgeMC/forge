//! Vector loads of 16 bytes assembled from adjacent scalar loads.
//!
//! ```text
//! a = load.i64 p               v = load.v128 p
//! b = load.i64 p+8        =>   (the word copy dies when the slot has no
//! store a, ss                   other reader)
//! store b, ss+8
//! v = load.v128 ss
//! ```
//! An unaligned vector load (`vld1q_u8`, `_mm_loadu_si128`: a
//! `read_unaligned`) can reach the backend as a two-word copy into the
//! vector's slot followed by the load of the slot. Left alone, each load
//! costs two stores and a 16-byte reload the store buffer cannot forward
//! (memchr's memmem prefilter does two per step).
//!
//! Two 64-bit or four 32-bit loads may pass through a temporary or through
//! lane inserts. Both targets are little-endian: the lowest address supplies
//! lane zero.

use forge_ir::*;
use smallvec::SmallVec;

use crate::util::*;

/// How far back the word loads are looked for.
const WINDOW: usize = 32;

pub fn run(f: &mut Function) -> bool {
    if !f.values.iter().any(|v| v.ty == Type::V128) {
        return false;
    }
    let mut changed = join_loaded_lanes(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 2;
        while k < f.blocks[b.index()].insts.len() {
            if let Some((p, off, flags, at)) = find(f, b, k) {
                let l = f.blocks[b.index()].insts[k];
                let (ni, nv) = make1(f, InstData::Load { ty: Type::V128, flags, addr: p, offset: off }, Type::V128);
                let old = f.first_result(l);
                f.replace_uses(old, nv);
                let insts = &mut f.blocks[b.index()].insts;
                insts.remove(k);
                insts.insert(at, ni);
                changed = true;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Combine words assembled into a vector even when the loads are in a
/// dominating block. Put the wide load at the first word and check for
/// interfering instructions between the scalar reads.
fn join_loaded_lanes(f: &mut Function) -> bool {
    let mut matches = Vec::new();
    let mut uses = None;
    for (_, i) in f.layout_insts() {
        if let InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } = *f.inst(i) {
            // The two words of an `i128` (a `u128` read from bytes and
            // handed to a vector intrinsic).
            if let Some(words) = joined_words(f, arg)
                && let Some((loads, addr, offset, flags)) = wide_load(f, &words, Type::I64)
            {
                matches.push((i, loads, addr, offset, flags));
            }
            continue;
        }
        let InstData::InsertLane { shape, .. } = *f.inst(i) else { continue };
        let count = match shape {
            VecShape::I32x4 => 4,
            VecShape::I64x2 => 2,
            _ => continue,
        };
        if let Some((lanes, bases)) = inserted_lanes(f, i, shape, count)
            && let Some((loads, addr, offset, flags)) = wide_load(f, &lanes[..count], shape.lane_ty())
            && (count == 2 || bases.iter().all(|v| uses.get_or_insert_with(|| use_counts(f))[v.index()] == 1))
        {
            matches.push((i, loads, addr, offset, flags));
        }
    }
    if matches.is_empty() { return false }
    let mut positions = vec![(Block::INVALID, 0); f.insts.len()];
    for &block in &f.layout {
        for (index, &i) in f.block_insts(block).iter().enumerate() {
            positions[i.index()] = (block, index);
        }
    }
    let mut loads = Vec::new();
    let mut removed = BitSet::new(f.insts.len());
    for (assemble, parts, addr, offset, flags) in matches {
        let (block, index) = positions[parts[0].index()];
        if !block.is_valid() || parts[1..].iter().any(|i| positions[i.index()].0 != block) {
            continue;
        }
        let (first, last) = parts[1..].iter().fold((index, index), |(lo, hi), i| {
            let pos = positions[i.index()].1;
            (lo.min(pos), hi.max(pos))
        });
        if last - first > WINDOW {
            continue;
        }
        let between = &f.block_insts(block)[first + 1..last];
        if !between.iter().all(|&i| {
            let d = f.inst(i);
            parts.contains(&i) || d.is_pure() || matches!(d, InstData::Load { flags, .. }
                if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
        }) {
            continue;
        }
        let (load, result) = make1(f, InstData::Load { ty: Type::V128, flags, addr, offset }, Type::V128);
        loads.push((block, first, load));
        removed.insert(assemble.index());
        f.replace_uses(f.first_result(assemble), result);
    }
    if loads.is_empty() { return false }
    // Insert backwards so that the original positions stay valid.
    loads.sort_unstable_by_key(|&(block, index, _)| (block, std::cmp::Reverse(index)));
    for (block, index, load) in loads {
        f.blocks[block.index()].insts.insert(index, load);
    }
    for &block in &f.layout {
        f.blocks[block.index()].insts.retain(|i| !removed.contains(i.index()));
    }
    resolve_aliases(f);
    true
}

/// A splat, or one more insert, supplies the one lane the inserts leave
/// alone. Collect the intermediate vectors so the caller can check that
/// their construction dies.
fn inserted_lanes(f: &Function, mut i: Inst, shape: VecShape, count: usize) -> Option<([Value; 4], SmallVec<[Value; 3]>)> {
    let mut lanes = [Value::INVALID; 4];
    let mut bases = SmallVec::new();
    for _ in 1..count {
        let InstData::InsertLane { shape: sh, lane, args: [base, value] } = *f.inst(i) else { return None };
        let k = lane as usize;
        if sh != shape || k >= count || lanes[k].is_valid() {
            return None;
        }
        lanes[k] = value;
        let base = f.resolve(base);
        i = f.value_inst(base)?;
        bases.push(base);
    }
    let missing = lanes[..count].iter().position(|v| !v.is_valid())?;
    lanes[missing] = match *f.inst(i) {
        InstData::Splat { shape: sh, arg } if sh == shape => arg,
        // Every lane inserted (a slot filled word by word and promoted):
        // nothing of the vector underneath is left.
        InstData::InsertLane { shape: sh, lane, args: [_, value] } if sh == shape && lane as usize == missing => value,
        _ => return None,
    };
    Some((lanes, bases))
}

/// The words of an `i128` assembled as `uext(lo) | uext(hi) << 64`, low
/// word first.
fn joined_words(f: &Function, v: Value) -> Option<[Value; 2]> {
    let word = |v: Value| match *f.value_inst_data(f.resolve(v))? {
        InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => Some(f.resolve(arg)),
        _ => None,
    };
    let InstData::Binary { op: BinaryOp::Bor, args } = *f.value_inst_data(f.resolve(v))? else { return None };
    for (lo, hi) in [(args[0], args[1]), (args[1], args[0])] {
        if let Some(lo) = word(lo)
            && let Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, n] }) = f.value_inst_data(f.resolve(hi))
            && iconst_of(f, n).map(|c| c.1) == Some(64)
            && let Some(hi) = word(x)
        {
            return Some([lo, hi]);
        }
    }
    None
}

fn lane_load(f: &Function, v: Value, ty: Type) -> Option<(Inst, MemFlags, Value, i32)> {
    let i = f.value_inst(f.resolve(v))?;
    match *f.inst(i) {
        InstData::Load { ty: t, flags, addr, offset } if t == ty && !flags.contains(MemFlags::VOLATILE) => {
            Some((i, flags, f.resolve(addr), offset))
        }
        _ => None,
    }
}

/// Find one contiguous 16-byte read supplying the lanes in address order.
fn wide_load(f: &Function, lanes: &[Value], ty: Type) -> Option<(SmallVec<[Inst; 4]>, Value, i32, MemFlags)> {
    let (first, mut flags, addr, offset) = lane_load(f, lanes[0], ty)?;
    let mut loads = SmallVec::new();
    loads.push(first);
    for (k, &v) in lanes.iter().enumerate().skip(1) {
        let (i, fl, a, off) = lane_load(f, v, ty)?;
        if a != addr || i64::from(off) != i64::from(offset) + k as i64 * i64::from(ty.bytes()) {
            return None;
        }
        loads.push(i);
        flags = flags.common(fl);
    }
    Some((loads, addr, offset, flags.widened()))
}

/// The vector load at position `k` of `b` reads lanes just stored:
/// returns the address they were loaded from (base, offset), the flags of
/// the vector load to make and the position to put it at.
fn find(f: &Function, b: Block, k: usize) -> Option<(Value, i32, MemFlags, usize)> {
    let insts = &f.blocks[b.index()].insts;
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(insts[k]) else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Store { value, .. } = *f.inst(insts[k - 1]) else { return None };
    let ty = f.value_type(value);
    let count = match ty {
        Type::I32 => 4,
        Type::I64 => 2,
        _ => return None,
    };
    let at = k.checked_sub(count)?;
    let addr = f.resolve(addr);
    let bytes = i64::from(ty.bytes());
    let mut lanes = [Value::INVALID; 4];
    for &s in &insts[at..k] {
        let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(s) else { return None };
        let rel = i64::from(so) - i64::from(offset);
        if sf.contains(MemFlags::VOLATILE) || f.resolve(sa) != addr || !(0..16).contains(&rel) || rel % bytes != 0 {
            return None;
        }
        let lane = &mut lanes[(rel / bytes) as usize];
        if lane.is_valid() {
            return None;
        }
        *lane = value;
    }
    let (parts, source, source_off, flags) = wide_load(f, &lanes[..count], ty)?;
    // The lanes were loaded in this block. Delay the wide load only as far
    // as the first store, with no intervening write or observable access.
    let start = at.saturating_sub(WINDOW);
    let mut seen = 0;
    for &i in insts[start..at].iter().rev() {
        let d = f.inst(i);
        if parts.contains(&i) {
            seen += 1;
            if seen == count {
                return Some((source, source_off, flags, at));
            }
        } else if !(d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
            break;
        }
    }
    None
}

/// Two adjacent 4-byte loads put together as `lo | hi << 32` are one
/// 8-byte load (little-endian on both targets):
///
/// ```text
/// a = load.i32 p               w = load.i64 p
/// b = load.i32 p+4        =>
/// w = uext a | uext b << 32
/// ```
/// Both halves are loaded in the block of the `or`, and nothing writes
/// memory or synchronizes between the first of them and the `or`, where the
/// wide load goes.
pub fn join_words(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 2;
        while k < f.blocks[b.index()].insts.len() {
            let l = f.blocks[b.index()].insts[k];
            if matches!(*f.inst(l), InstData::Binary { op: BinaryOp::Bor, .. })
                && let Some((p, off, flags)) = find_halves(f, b, k)
            {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::I64, flags, addr: p, offset: off }, Type::I64);
                let old = f.first_result(l);
                f.replace_uses(old, nv);
                f.blocks[b.index()].insts[k] = ni;
                changed = true;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// The `or` at position `k` of `b` joins two adjacent 4-byte loads: the
/// address of the low one and the flags of the 8-byte load to make.
fn find_halves(f: &Function, b: Block, k: usize) -> Option<(Value, i32, MemFlags)> {
    let insts = &f.blocks[b.index()].insts;
    let InstData::Binary { op: BinaryOp::Bor, args: [x, y] } = *f.inst(insts[k]) else { return None };
    if f.value_type(x) != Type::I64 {
        return None;
    }
    let def = |v: Value| -> Option<InstData> {
        let ValueDef::Result(i, 0) = f.value_def(f.resolve(v)) else { return None };
        Some(*f.inst(i))
    };
    // A zero-extended 4-byte load: its instruction, flags and address.
    let half = |v: Value| -> Option<(Inst, MemFlags, Value, i32)> {
        let InstData::Unary { op: UnaryOp::Uext, arg, .. } = def(v)? else { return None };
        let ValueDef::Result(i, 0) = f.value_def(f.resolve(arg)) else { return None };
        match *f.inst(i) {
            InstData::Load { ty: Type::I32, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                Some((i, flags, f.resolve(addr), offset))
            }
            _ => None,
        }
    };
    for (lo, hi) in [(x, y), (y, x)] {
        let Some(InstData::Binary { op: BinaryOp::Ishl, args: [h, s] }) = def(hi) else { continue };
        if iconst_of(f, s).map(|(_, bits)| bits) != Some(32) {
            continue;
        }
        let (Some((il, fl, pl, ol)), Some((ih, fh, ph, oh))) = (half(lo), half(h)) else { continue };
        if pl != ph || oh as i64 != ol as i64 + 4 {
            continue;
        }
        let start = k.saturating_sub(WINDOW);
        let pos_l = insts[start..k].iter().position(|&i| i == il)?;
        let pos_h = insts[start..k].iter().position(|&i| i == ih)?;
        let first = start + pos_l.min(pos_h);
        // Nothing between the first half and the `or` may write memory or
        // synchronize: the wide load goes at the `or`, so a half would move
        // below a synchronizing access, and read what it publishes.
        if insts[first..k].iter().any(|&i| {
            let d = f.inst(i);
            d.writes_memory() || d.is_sync_barrier()
        }) {
            return None;
        }
        return Some((pl, ol, fl.common(fh).widened()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const READ: &str = r#"
func @read(i64) -> v128 local {
  ss0 = slot 16 align 16
block0(p: i64):
  a = load.i32 notrap aligned p+4
  d = load.i32 notrap aligned p+16
  b = load.i32 aligned p+8
  c = load.i32 notrap aligned p+12
  ASSEMBLE
  return result
}
func @drive() -> v128 export {
  ss0 = slot 32 align 16
block0:
  p = stack_addr ss0
  a = iconst.i32 16909060
  b = iconst.i32 84281096
  c = iconst.i32 151653132
  d = iconst.i32 219025168
  store a, p
  store a, p+4
  store b, p+8
  store c, p+12
  store d, p+16
  store a, p+20
  result = call @read(p)
  return result
}
"#;

    const THROUGH_SLOT: &str = "
  tmp = stack_addr ss0
  store c, tmp+8
  store b, tmp+4
  store a, tmp
  store d, tmp+12
  result = load.v128 notrap aligned tmp";

    const THROUGH_LANES: &str = "
  splat = splat.i32x4 b
  first = insertlane.i32x4 splat, d, 3
  second = insertlane.i32x4 first, a, 0
  result = insertlane.i32x4 second, c, 2";

    fn check(source: &str, should_widen: bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let id = optimized.decls.func_by_name("read").unwrap();
        let f = optimized.bodies[id.index()].as_mut().unwrap();
        assert_eq!(run(f), should_widen, "{source}");
        if should_widen {
            let p = f.block_params(f.entry_block().unwrap())[0];
            assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i),
                InstData::Load { ty: Type::V128, addr, offset: 4, flags }
                if addr == p && flags == MemFlags::default()
            )));
            let cx = crate::PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["dse", "dce"], f, &cx);
            assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::InsertLane { .. } | InstData::Store { .. })));
        }
        verify_module(&optimized).unwrap();
        let driver = original.decls.func_by_name("drive").unwrap();
        let before = run_outcome(&original, driver, &[], 1000);
        assert!(before.result.is_ok(), "{:?}", before.result);
        check_refines(&before, &run_outcome(&optimized, driver, &[], 1000)).unwrap();
    }

    #[test]
    fn four_words_through_a_slot_or_lane_inserts_become_one_load() {
        for assembly in [THROUGH_SLOT, THROUGH_LANES] {
            check(&READ.replace("ASSEMBLE", assembly), true);
        }
    }

    /// Joining the halves of a word moves the first half down to the `or`:
    /// an acquire load or a fence between them may publish a write of those
    /// bytes, which the moved half must not read. A `relaxed` load orders
    /// nothing and still lets them join.
    #[test]
    fn joining_two_halves_stops_at_a_sync_barrier() {
        for (barrier, joined) in [
            ("", true),
            ("ignored = atomic_load.i32 acquire p", false),
            ("fence acquire", false),
            ("ignored = atomic_load.i32 relaxed p", true),
        ] {
            let src = format!(r#"
func @f(i64) -> i64 export {{
block0(p: i64):
  lo = load.i32 notrap p
  e = uext.i64 lo
  {barrier}
  hi = load.i32 notrap p+4
  eh = uext.i64 hi
  s = iconst.i64 32
  sh = ishl eh, s
  w = bor e, sh
  return w
}}
"#);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let changed = join_words(m.bodies[id.index()].as_mut().unwrap());
            assert_eq!(changed, joined, "{barrier}:\n{}", forge_ir::print::function_to_string(m.body(id).unwrap(), None));
        }
    }

    #[test]
    fn four_word_load_preserves_aliasing_and_ordered_accesses() {
        for assembly in [THROUGH_SLOT, THROUGH_LANES] {
            let source = READ.replace("ASSEMBLE", assembly);
            for blocked in [
                source.replace("  b = load", "  store a, p+8\n  b = load"),
                source.replace("  b = load", "  ignored = atomic_load.i32 acquire p\n  b = load"),
                source.replace("load.i32 aligned p+8", "load.i32 volatile aligned p+8"),
                source.replace("d = load.i32 notrap aligned p+16", "d = load.i32 notrap aligned p+20"),
            ] {
                check(&blocked, false);
            }
        }
        check(&READ.replace("ASSEMBLE", &THROUGH_LANES.replace("c, 2", "c, 3")), false);
        check(&READ.replace("ASSEMBLE", &THROUGH_LANES.replace("  result =", "  store first, p\n  result =")), false);
    }
}
