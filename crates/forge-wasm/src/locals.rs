//! Local-variable cleanup of a lowered function body.
//!
//! The lowering gives SSA values local slots, but `plan_values` may defer,
//! rematerialize, or omit their definitions instead of writing `local.set`
//! after each instruction. This pass runs once over the finished body and:
//!
//! * removes `local.set $x; local.get $x` when that `get` is the only read
//!   of `$x` (the value simply stays on the operand stack), and turns it
//!   into `local.tee $x` when `$x` is read again later;
//! * turns a `local.set` of a local nobody reads into `drop`, and removes a
//!   `local.tee` of one;
//! * computes which locals are live where, over the structured control
//!   flow of the body (loops included), and from that which locals
//!   interfere: a local written while another one is live;
//! * coalesces the two sides of a copy (`local.get $a; local.set $b`: block
//!   arguments, mostly) that do not interfere, which deletes the copy, then
//!   colours the remaining locals so that locals of one type that never
//!   interfere share an index;
//! * drops the locals left without any access from the declarations and
//!   renumbers the others so the most used ones get a one-byte index.
//!
//! It never decodes instructions: the lowering records where each local
//! access ([`LocalOp`]) and each control instruction ([`CtlOp`]) sits, and
//! everything else is copied through. `set`/`get` are only paired when their
//! bytes are adjacent, so no label separates them.

use forge_codegen::Reloc;
use smallvec::SmallVec;

use crate::encode::{ValType, op, uleb32};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum LocalOpKind {
    Get,
    Set,
    Tee,
}

/// One `local.get` / `local.set` / `local.tee` of the body.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LocalOp {
    /// Offset of the opcode byte in the body.
    pub off: u32,
    pub idx: u32,
    pub kind: LocalOpKind,
}

impl LocalOp {
    fn len(self) -> u32 {
        1 + uleb_len(self.idx)
    }
}

/// A control instruction of the body, for the liveness of the locals. A
/// `try_table` is a [`Ctl::Block`] (its block type follows its opcode too)
/// with [`Ctl::Catch`] edges inside.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Ctl {
    Block,
    Loop,
    If,
    Else,
    /// The `end` of a `block` / `loop` / `if`, or of the function.
    End,
    Br(u32),
    BrIf(u32),
    /// `br_table`: its depths, default last, are `targets[start..start + len]`.
    BrTable { start: u32, len: u32 },
    /// `return` or `unreachable`: control leaves the function.
    Exit,
    /// Not an instruction: from here inside a `try_table`, an exception
    /// may take control to the label this many levels up (the label of a
    /// catch clause, counted from here), or execution goes on. Recorded
    /// around what the `try_table` runs, so that what its landing pad
    /// reads is live across it.
    Catch(u32),
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct CtlOp {
    /// Offset of the opcode byte in the body.
    pub off: u32,
    pub kind: Ctl,
}

fn uleb_len(v: u32) -> u32 {
    match v {
        0..=0x7F => 1,
        0x80..=0x3FFF => 2,
        0x4000..=0x1F_FFFF => 3,
        0x20_0000..=0xFFF_FFFF => 4,
        _ => 5,
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Action {
    Keep,
    Remove,
    Tee,
    Drop,
}

pub(crate) struct Compacted {
    pub code: Vec<u8>,
    /// Types of the locals after the parameters, in index order.
    pub locals: Vec<ValType>,
    /// Instructions the pass removed.
    pub removed: u32,
}

/// Above this many words of liveness or interference bits, the locals keep
/// their own index (the analysis would take too long or too much memory).
const MAX_WORDS: usize = 1 << 21;

/// Rewrites `code` (a body without its local declarations, `ops` and `ctl`
/// in offset order) and moves the offsets of `relocs` along. `types` holds
/// the type of every local, parameters first.
///
/// `cmps` holds the offsets of the integer comparisons and `eqz`s written
/// just before a `br_if`, which [`fold_ifs`] may invert, and `zeros` the
/// offsets of the `const 0`s, which [`zero_inits`] may drop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact(
    code: &[u8],
    relocs: &mut [Reloc],
    ops: &[LocalOp],
    ctl: &[CtlOp],
    targets: &[u32],
    cmps: &[u32],
    zeros: &[u32],
    num_params: u32,
    types: &[ValType],
) -> Compacted {
    let total = types.len();
    let np = num_params as usize;
    let mut gets = vec![0u32; total];
    for o in ops {
        if o.kind == LocalOpKind::Get {
            gets[o.idx as usize] += 1;
        }
    }

    let mut actions = vec![Action::Keep; ops.len()];
    let mut removed = 0u32;
    for i in 1..ops.len() {
        let (set, get) = (ops[i - 1], ops[i]);
        if set.kind == LocalOpKind::Set && get.kind == LocalOpKind::Get && set.idx == get.idx && set.off + set.len() == get.off {
            actions[i] = Action::Remove;
            gets[get.idx as usize] -= 1;
            // The last read gone, the write goes with it.
            actions[i - 1] = if gets[get.idx as usize] == 0 { Action::Remove } else { Action::Tee };
            removed += 1 + u32::from(actions[i - 1] == Action::Remove);
        }
    }
    for (o, a) in ops.iter().zip(&mut actions) {
        if gets[o.idx as usize] != 0 {
            continue;
        }
        match (*a, o.kind) {
            (Action::Keep, LocalOpKind::Set) => *a = Action::Drop,
            // A `tee` (or a `set` whose read was removed, its value left on
            // the stack) of a local nobody reads any more.
            (Action::Keep, LocalOpKind::Tee) | (Action::Tee, _) => {
                *a = Action::Remove;
                removed += 1;
            }
            _ => {}
        }
    }

    // The accesses left, and the local each ends up in.
    let kept: Vec<usize> = (0..ops.len()).filter(|&k| matches!(actions[k], Action::Keep | Action::Tee)).collect();
    let color = assign(ops, &kept, ctl, targets, np, types).unwrap_or_else(|| (0..total as u32).collect());

    // After colouring, `local.get $c; local.set $c` is no copy at all,
    // `local.set $c; local.get $c` is a `local.tee $c`, and `local.tee $c;
    // local.set $c` drops the redundant `tee`. Track the last surviving op and
    // the end offset of the contiguous run (including removed ops) so chained
    // `set; get; set` folds cleanly into a single `set`.
    //
    // An access the first pass removed (a `set; get` pair, a `tee` of a
    // local nobody reads) leaves the stack as it was: it does not break
    // the run.
    let mut prev: Option<(usize, u32)> = None;
    for b in 0..ops.len() {
        let y = ops[b];
        if !matches!(actions[b], Action::Keep | Action::Tee) {
            prev = match (actions[b], prev) {
                (Action::Remove, Some((a, end))) if end == y.off => Some((a, end + y.len())),
                _ => None,
            };
            continue;
        }
        if let Some((a, prev_end)) = prev
            && prev_end == y.off
            && color[ops[a].idx as usize] == color[y.idx as usize]
        {
            let x = ops[a];
            let a_tee = x.kind == LocalOpKind::Tee || actions[a] == Action::Tee;
            let b_tee = y.kind == LocalOpKind::Tee || actions[b] == Action::Tee;
            if a_tee && y.kind != LocalOpKind::Get {
                // `local.tee $c; local.set $c` (or `tee`): the second write
                // stores the same value.
                actions[a] = Action::Remove;
                removed += 1;
                prev = Some((b, y.off + y.len()));
                continue;
            } else if x.kind == LocalOpKind::Get && y.kind != LocalOpKind::Get {
                // The value read is written back where it was: a `tee` goes,
                // a `set` goes with the read.
                actions[b] = Action::Remove;
                removed += 1;
                if !b_tee {
                    actions[a] = Action::Remove;
                    removed += 1;
                    prev = None;
                } else {
                    prev = Some((a, y.off + y.len()));
                }
                continue;
            } else if x.kind == LocalOpKind::Set && !a_tee && y.kind == LocalOpKind::Get {
                actions[a] = Action::Tee;
                actions[b] = Action::Remove;
                removed += 1;
                prev = Some((a, y.off + y.len()));
                continue;
            }
        }
        prev = Some((b, y.off + y.len()));
    }

    // `const 0; local.set $c` where `$c` still holds the zero it starts with.
    let (zero_len, zero_copies) = zero_inits(code, ops, &mut actions, ctl, zeros, np, &|x| color[x as usize]);
    removed += 2 * (zero_copies + zero_len.iter().filter(|&&n| n != 0).count() as u32);

    // Re-fold adjacent accesses that `zero_inits` brought together, and drop
    // `local.get $x; drop` (dead read fed straight to an unused `local.set`).
    let mut prev: Option<(usize, u32)> = None;
    for b in 0..ops.len() {
        let y = ops[b];
        if actions[b] == Action::Drop {
            if let Some((a, prev_end)) = prev
                && prev_end == y.off
                && ops[a].kind == LocalOpKind::Get
                && actions[a] == Action::Keep
            {
                actions[a] = Action::Remove;
                actions[b] = Action::Remove;
                removed += 2;
                prev = None;
                continue;
            }
            prev = None;
            continue;
        }
        if !matches!(actions[b], Action::Keep | Action::Tee) {
            prev = match (actions[b], prev) {
                (Action::Remove, Some((a, end))) if end == y.off => Some((a, end + y.len())),
                (Action::Remove, Some((a, end))) if zero_len[b] != 0 && end + zero_len[b] == y.off => Some((a, y.off + y.len())),
                _ => None,
            };
            continue;
        }
        if let Some((a, prev_end)) = prev
            && prev_end == y.off
            && color[ops[a].idx as usize] == color[y.idx as usize]
        {
            let x = ops[a];
            let a_tee = x.kind == LocalOpKind::Tee || actions[a] == Action::Tee;
            let b_tee = y.kind == LocalOpKind::Tee || actions[b] == Action::Tee;
            if a_tee && y.kind != LocalOpKind::Get {
                actions[a] = Action::Remove;
                removed += 1;
                prev = Some((b, y.off + y.len()));
                continue;
            } else if x.kind == LocalOpKind::Get && y.kind != LocalOpKind::Get {
                actions[b] = Action::Remove;
                removed += 1;
                if !b_tee {
                    actions[a] = Action::Remove;
                    removed += 1;
                    prev = None;
                } else {
                    prev = Some((a, y.off + y.len()));
                }
                continue;
            } else if x.kind == LocalOpKind::Set && !a_tee && y.kind == LocalOpKind::Get {
                actions[a] = Action::Tee;
                actions[b] = Action::Remove;
                removed += 1;
                prev = Some((a, y.off + y.len()));
                continue;
            }
        }
        prev = Some((b, y.off + y.len()));
    }

    const TYPES: [ValType; 6] = [ValType::I32, ValType::I64, ValType::F32, ValType::F64, ValType::V128, ValType::ExnRef];
    let rank = |t: ValType| TYPES.iter().position(|&x| x == t).unwrap();

    // Accesses left on each colour.
    let mut uses = vec![0u32; total];
    for (o, a) in ops.iter().zip(&actions) {
        if matches!(a, Action::Keep | Action::Tee) {
            uses[color[o.idx as usize] as usize] += 1;
        }
    }

    // The new numbering: unused locals go. An index below 128 takes one
    // byte, so the most used locals take those, whatever their type; inside
    // each of the two ranges the locals are grouped by type (one
    // declaration run each).
    let mut order: Vec<u32> = (num_params..total as u32).filter(|&i| uses[i as usize] != 0).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(uses[i as usize]), i));
    let short = order.len().min(128usize.saturating_sub(np));
    let (one_byte, longer) = order.split_at_mut(short);
    for part in [one_byte, longer] {
        part.sort_by_key(|&i| (rank(types[i as usize]), std::cmp::Reverse(uses[i as usize]), i));
    }
    let mut renumber: Vec<u32> = (0..total as u32).collect();
    let mut new_locals = Vec::with_capacity(order.len());
    for (new, &old) in order.iter().enumerate() {
        renumber[old as usize] = num_params + new as u32;
        new_locals.push(types[old as usize]);
    }
    let renumber = |x: u32| renumber[color[x as usize] as usize];

    // How many bytes each kept access shrinks by (negative when renumbering
    // moves a low local above 127), to move the control instructions along
    // ([`fold_ifs`]).
    let mut shrink: Vec<(u32, i32)> = Vec::with_capacity(ops.len());
    let mut out = Vec::with_capacity(code.len());
    let mut cursor = 0usize;
    let mut next_reloc = 0usize;
    debug_assert!(relocs.windows(2).all(|w| w[0].offset <= w[1].offset), "relocations out of order");
    // Copies `code[cursor..upto]` and moves the relocations inside it.
    let mut copy = |out: &mut Vec<u8>, cursor: &mut usize, upto: usize, relocs: &mut [Reloc]| {
        while next_reloc < relocs.len() && (relocs[next_reloc].offset as usize) < upto {
            let old = relocs[next_reloc].offset as usize;
            debug_assert!(old >= *cursor, "relocation inside a local access");
            relocs[next_reloc].offset = (out.len() + old - *cursor) as u32;
            next_reloc += 1;
        }
        out.extend_from_slice(&code[*cursor..upto]);
        *cursor = upto;
    };
    for (k, (o, &a)) in ops.iter().zip(&actions).enumerate() {
        copy(&mut out, &mut cursor, o.off as usize, relocs);
        cursor += o.len() as usize;
        if zero_len[k] != 0 {
            // The `const 0` before it goes too (no relocation in it).
            let n = zero_len[k];
            out.truncate(out.len() - n as usize);
            shrink.push((o.off - n, (n + o.len()) as i32));
            continue;
        }
        let opcode = match (a, o.kind) {
            (Action::Remove, _) => {
                shrink.push((o.off, o.len() as i32));
                continue;
            }
            (Action::Drop, _) => {
                // `const 0; drop` is a no-op: remove both instructions.
                if let Some(n) = [2u32, 5, 9].into_iter().find(|&n| {
                    o.off >= n
                        && zeros.binary_search(&(o.off - n)).is_ok()
                        && zero_const_len(code, (o.off - n) as usize) == n
                        && out.len() >= n as usize
                        && out[out.len() - n as usize..] == code[(o.off - n) as usize..o.off as usize]
                }) {
                    out.truncate(out.len() - n as usize);
                    shrink.push((o.off - n, (n + o.len()) as i32));
                    removed += 2;
                    continue;
                }
                shrink.push((o.off, (o.len() - 1) as i32));
                out.push(op::DROP);
                continue;
            }
            (Action::Tee, _) | (Action::Keep, LocalOpKind::Tee) => op::LOCAL_TEE,
            (Action::Keep, LocalOpKind::Get) => op::LOCAL_GET,
            (Action::Keep, LocalOpKind::Set) => op::LOCAL_SET,
        };
        out.push(opcode);
        let new_idx = renumber(o.idx);
        uleb32(&mut out, new_idx);
        shrink.push((o.off, o.len() as i32 - 1 - uleb_len(new_idx) as i32));
    }
    copy(&mut out, &mut cursor, code.len(), relocs);

    // The control instructions where they now are.
    let mut moved: Vec<CtlOp> = Vec::with_capacity(ctl.len());
    let (mut k, mut gone) = (0usize, 0i64);
    for c in ctl {
        while k < shrink.len() && shrink[k].0 < c.off {
            gone += i64::from(shrink[k].1);
            k += 1;
        }
        moved.push(CtlOp { off: (i64::from(c.off) - gone) as u32, kind: c.kind });
    }
    let (mut k, mut gone) = (0usize, 0i64);
    let mut moved_cmps: Vec<u32> = Vec::with_capacity(cmps.len());
    for &c in cmps {
        while k < shrink.len() && shrink[k].0 < c {
            gone += i64::from(shrink[k].1);
            k += 1;
        }
        moved_cmps.push((i64::from(c) - gone) as u32);
    }
    let (out, folded) = fold_ifs(out, relocs, &moved, &moved_cmps);
    Compacted { code: out, locals: new_locals, removed: removed + folded }
}

/// Byte length of the `const 0` at `off` of `code`.
fn zero_const_len(code: &[u8], off: usize) -> u32 {
    match code[off] {
        op::I32_CONST | op::I64_CONST => 2,
        op::F32_CONST => 5,
        op::F64_CONST => 9,
        op::PREFIX_FD if code.get(off + 1) == Some(&(op::FD_V128_CONST as u8)) => 18,
        _ => 0,
    }
}

/// A local other than a parameter starts at zero: the first write of
/// one, `const 0; local.set $c`, is not needed when no other write of `$c`
/// can come before it (none earlier in the body, and none later inside a
/// loop around it). Returns, per access of `ops`, the length of the
/// `const` that goes with it (0: kept), and the number of removed copies.
fn zero_inits(code: &[u8], ops: &[LocalOp], actions: &mut [Action], ctl: &[CtlOp], zeros: &[u32], np: usize, color: &dyn Fn(u32) -> u32) -> (Vec<u32>, u32) {
    let mut len = vec![0u32; ops.len()];
    if zeros.is_empty() {
        return (len, 0);
    }
    // The extent of each `loop`: [opcode, its `end`].
    let mut loops: Vec<(u32, u32)> = Vec::new();
    let mut open: Vec<(Ctl, u32)> = Vec::new();
    for c in ctl {
        match c.kind {
            Ctl::Block | Ctl::Loop | Ctl::If => open.push((c.kind, c.off)),
            Ctl::End => {
                if let Some((Ctl::Loop, start)) = open.pop() {
                    loops.push((start, c.off));
                }
            }
            _ => {}
        }
    }
    // The accesses left that write their local (a `set` may have become a
    // `tee`, never a `get`).
    let writes: Vec<bool> =
        (0..ops.len()).map(|k| matches!(actions[k], Action::Keep | Action::Tee) && ops[k].kind != LocalOpKind::Get).collect();
    // Colour -> offsets of its writes.
    let mut seen: Vec<bool> = Vec::new();
    let mut all_writes: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    for k in 0..ops.len() {
        if writes[k] {
            all_writes.entry(color(ops[k].idx)).or_default().push(ops[k].off);
        }
    }
    let mut copies = 0;
    let has_backedge_write = |c: u32, at: u32| {
        all_writes.get(&c).is_some_and(|w| loops.iter().any(|&(s, e)| {
            s < at && at < e && w.iter().any(|&x| x > at && x < e)
        }))
    };
    for k in 0..ops.len() {
        if !writes[k] {
            continue;
        }
        let o = ops[k];
        let c = color(o.idx);
        if seen.len() <= c as usize {
            seen.resize(c as usize + 1, false);
        }
        if seen[c as usize] || (c as usize) < np || o.kind != LocalOpKind::Set || actions[k] != Action::Keep {
            seen[c as usize] = true;
            continue;
        }
        if let Some(n) = [2u32, 5, 9, 18].into_iter().find(|&n| {
            o.off >= n && zeros.binary_search(&(o.off - n)).is_ok() && zero_const_len(code, (o.off - n) as usize) == n
        }) && !has_backedge_write(c, o.off) {
            actions[k] = Action::Remove;
            len[k] = n;
            continue;
        }
        if let Some(j) = k.checked_sub(1) {
            let get = ops[j];
            let src = color(get.idx) as usize;
            if actions[j] == Action::Keep && get.kind == LocalOpKind::Get && get.off + get.len() == o.off
                && src >= np && !seen.get(src).copied().unwrap_or(false)
                && !has_backedge_write(c, o.off) && !has_backedge_write(src as u32, get.off)
            {
                actions[j] = Action::Remove;
                actions[k] = Action::Remove;
                copies += 1;
                continue;
            }
        }
        seen[c as usize] = true;
    }
    (len, copies)
}

/// What computes the negation of `opcode` (an integer comparison or
/// `eqz`) as a branch condition: the inverse comparison, nothing for an
/// `i32.eqz` (the `br_if` tests the value itself), and `i64.eqz; i32.eqz`
/// for an `i64.eqz`.
fn inverse_cmp(opcode: u8) -> Option<SmallVec<[u8; 6]>> {
    // eq ne lt_s lt_u gt_s gt_u le_s le_u ge_s ge_u
    const INV: [u8; 10] = [1, 0, 8, 9, 6, 7, 4, 5, 2, 3];
    match opcode {
        op::I32_EQ..=op::I32_GE_U => Some(SmallVec::from_slice(&[op::I32_EQ + INV[(opcode - op::I32_EQ) as usize]])),
        op::I64_EQ..=op::I64_GE_U => Some(SmallVec::from_slice(&[op::I64_EQ + INV[(opcode - op::I64_EQ) as usize]])),
        op::I32_EQZ => Some(SmallVec::new()),
        op::I64_EQZ => Some(SmallVec::from_slice(&[op::I64_EQZ, op::I32_EQZ])),
        _ => None,
    }
}

/// Control-flow peepholes on the compacted body:
///
/// * `if; br $d; end` (the copies of a branch's block arguments that used
///   to sit before the `br` deleted) is `br_if $d-1`, and `if; end` is
///   `drop`;
/// * `cmp; if; ..; return; end; br $d` is `!cmp; br_if $d; ..; return`;
/// * `cmp; br_if $x; br $y` where falling through leads where `$x` goes
///   (a loop that ends in `cmp; br_if 1; br 0; end; end`, most often) is
///   `!cmp; br_if $y`, and a `br` that falls through goes.
///
/// Returns the new body and how many instructions went.
fn fold_ifs(code: Vec<u8>, relocs: &mut [Reloc], ctl: &[CtlOp], cmps: &[u32]) -> (Vec<u8>, u32) {
    // (offset, bytes replaced, replacement)
    let mut edits: Vec<(usize, usize, SmallVec<[u8; 6]>)> = Vec::new();
    let mut removed = 0u32;
    // The kinds of the open `block` / `loop` / `if`s, and whether each
    // has a result (a `br` to it carries a value: it cannot be dropped
    // where it would leave that value in a void construct).
    let mut open: Vec<(Ctl, bool)> = Vec::new();
    let typed = |open: &[(Ctl, bool)], d: u32| open.len() > d as usize && open[open.len() - 1 - d as usize].1;
    let mut j = 0;
    while j + 1 < ctl.len() {
        let (a, b) = (ctl[j], ctl[j + 1]);
        // Whether the `end`s from `ctl[k]` on, the first at `off`, lead out
        // of the construct `d` deep: a `br $d` there is falling through.
        let falls_to = |k: usize, off: u32, d: u32, open: &[(Ctl, bool)]| {
            let d = d as usize;
            open.len() > d
                && open[open.len() - 1 - d].0 != Ctl::Loop
                && (d == 0 || !open[open.len() - 1 - d].1)
                && (0..=d).all(|t| ctl.get(k + t).is_some_and(|c| c.kind == Ctl::End && c.off == off + t as u32))
        };
        if let Ctl::BrIf(x) = a.kind
            && let Ctl::Br(y) = b.kind
            && b.off == a.off + 1 + uleb_len(x)
            && !typed(&open, x)
            && !typed(&open, y)
            && falls_to(j + 2, b.off + 1 + uleb_len(y), x, &open)
            && cmps.binary_search(&(a.off - 1)).is_ok()
            && let Some(mut rep) = inverse_cmp(code[a.off as usize - 1])
        {
            // `cmp; br_if $x; br $y` where falling through goes to `$x`.
            removed += 2 - rep.len() as u32;
            rep.push(op::BR_IF);
            uleb32_small(&mut rep, y);
            edits.push((a.off as usize - 1, (b.off + 1 + uleb_len(y) - (a.off - 1)) as usize, rep));
            j += 2;
            continue;
        }
        if let Ctl::Br(d) = a.kind
            && falls_to(j + 1, a.off + 1 + uleb_len(d), d, &open)
        {
            edits.push((a.off as usize, (1 + uleb_len(d)) as usize, SmallVec::new()));
            removed += 1;
            j += 1;
            continue;
        }
        match a.kind {
            Ctl::Block | Ctl::Loop => {
                open.push((a.kind, code[a.off as usize + 1] != op::BLOCK_VOID));
                j += 1;
                continue;
            }
            Ctl::End => {
                open.pop();
                j += 1;
                continue;
            }
            Ctl::If => {}
            _ => {
                j += 1;
                continue;
            }
        }
        open.push((Ctl::If, code[a.off as usize + 1] != op::BLOCK_VOID));
        let at = a.off as usize;
        debug_assert_eq!(code[at], op::IF);
        // `cmp; if; ..; return; end; br $d`: `!cmp; br_if $d; ..; return`.
        if b.kind == Ctl::Exit
            && !open.last().unwrap().1
            && a.off >= 1
            && let Some(&end) = ctl.get(j + 2)
            && end.kind == Ctl::End
            && end.off == b.off + 1
            && let Some(&br) = ctl.get(j + 3)
            && let Ctl::Br(d) = br.kind
            && br.off == end.off + 1
            && !typed(&open, d + 1)
            && cmps.binary_search(&(a.off - 1)).is_ok()
            && let Some(mut rep) = inverse_cmp(code[at - 1])
        {
            removed += 3 - rep.len() as u32;
            rep.push(op::BR_IF);
            uleb32_small(&mut rep, d);
            edits.push((at - 1, 3, rep));
            edits.push((end.off as usize, (2 + uleb_len(d)) as usize, SmallVec::new()));
            open.pop();
            j += 4;
            continue;
        }
        // `cmp; if; <body>; br $k; end; br $d` (non-empty straight-line body, `k >= 1`):
        // `!cmp; br_if $d; <body>; br $(k - 1)` (dropping `br $(k - 1)` when it falls through).
        if let Ctl::Br(k) = b.kind
            && k >= 1
            && b.off > a.off + 2
            && !open.last().unwrap().1
            && a.off >= 1
            && let Some(&end) = ctl.get(j + 2)
            && end.kind == Ctl::End
            && end.off == b.off + 1 + uleb_len(k)
            && let Some(&br) = ctl.get(j + 3)
            && let Ctl::Br(d) = br.kind
            && br.off == end.off + 1
            && !typed(&open, d + 1)
            && cmps.binary_search(&(a.off - 1)).is_ok()
            && let Some(mut rep) = inverse_cmp(code[at - 1])
        {
            let rep_len = rep.len() as u32;
            rep.push(op::BR_IF);
            uleb32_small(&mut rep, d);
            edits.push((at - 1, 3, rep));
            let outer = &open[..open.len() - 1];
            let fall = falls_to(j + 4, br.off + 1 + uleb_len(d), k - 1, outer);
            let mut tail = SmallVec::new();
            if !fall {
                tail.push(op::BR);
                uleb32_small(&mut tail, k - 1);
            }
            removed += (if fall { 4 } else { 3 }) - rep_len;
            edits.push((b.off as usize, (br.off + 1 + uleb_len(d) - b.off) as usize, tail));
            open.pop();
            j += 4;
            continue;
        }
        // `cmp; if; <body>; br $k; end` right before the enclosing void block's `end`:
        // `!cmp; br_if 0; <body>; br $(k - 1)` (dropping `br $(k - 1)` when it falls through).
        // Restrict to `Ctl::Block` so we never synthesize a branch targeting an `if` label
        // (Binaryen 129's `IRBuilder` leaves a wrapped `if ... else ... end` with an unset
        // `end` span, aborting `wasm-opt --debuginfo`).
        if let Ctl::Br(k) = b.kind
            && k >= 1
            && b.off > a.off + 2
            && !open.last().unwrap().1
            && open.len() >= 2
            && open[open.len() - 2].0 == Ctl::Block
            && !open[open.len() - 2].1
            && a.off >= 1
            && let Some(&end) = ctl.get(j + 2)
            && end.kind == Ctl::End
            && end.off == b.off + 1 + uleb_len(k)
            && ctl.get(j + 3).is_some_and(|c| c.kind == Ctl::End && c.off == end.off + 1)
            && cmps.binary_search(&(a.off - 1)).is_ok()
            && let Some(mut rep) = inverse_cmp(code[at - 1])
            && rep.len() <= 1
        {
            let rep_len = rep.len() as u32;
            rep.push(op::BR_IF);
            rep.push(0);
            edits.push((at - 1, 3, rep));
            let outer = &open[..open.len() - 1];
            let fall = falls_to(j + 3, end.off + 1, k - 1, outer);
            let mut tail = SmallVec::new();
            if !fall {
                tail.push(op::BR);
                uleb32_small(&mut tail, k - 1);
            }
            removed += (if fall { 3 } else { 2 }) - rep_len;
            edits.push((b.off as usize, (end.off + 1 - b.off) as usize, tail));
            open.pop();
            j += 3;
            continue;
        }
        if b.kind == Ctl::End && b.off == a.off + 2 {
            edits.push((at, 3, SmallVec::from_slice(&[op::DROP])));
            removed += 1;
            open.pop();
            j += 2;
            continue;
        }
        if let Ctl::Br(d) = b.kind
            && d >= 1
            && b.off == a.off + 2
            && let Some(c) = ctl.get(j + 2)
            && c.kind == Ctl::End
            && c.off == b.off + 1 + uleb_len(d)
        {
            let mut rep = SmallVec::new();
            rep.push(op::BR_IF);
            uleb32_small(&mut rep, d - 1);
            edits.push((at, (c.off + 1 - a.off) as usize, rep));
            removed += 2;
            open.pop();
            j += 3;
            continue;
        }
        j += 1;
    }
    if edits.is_empty() {
        return (code, 0);
    }
    let mut out = Vec::with_capacity(code.len());
    let mut cursor = 0usize;
    let mut r = 0usize;
    let mut shift = 0isize;
    for (at, len, rep) in edits {
        while r < relocs.len() && (relocs[r].offset as usize) < at {
            relocs[r].offset = (relocs[r].offset as isize + shift) as u32;
            r += 1;
        }
        out.extend_from_slice(&code[cursor..at]);
        out.extend_from_slice(&rep);
        cursor = at + len;
        shift += rep.len() as isize - len as isize;
    }
    for rel in &mut relocs[r..] {
        rel.offset = (rel.offset as isize + shift) as u32;
    }
    out.extend_from_slice(&code[cursor..]);
    (out, removed)
}

fn uleb32_small(out: &mut SmallVec<[u8; 6]>, mut v: u32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Bit set rows of `w` words.
struct Rows {
    w: usize,
    bits: Vec<u64>,
}

impl Rows {
    fn new(n: usize, w: usize) -> Self {
        Self { w, bits: vec![0; n * w] }
    }
    #[inline]
    fn row(&self, r: usize) -> &[u64] {
        &self.bits[r * self.w..(r + 1) * self.w]
    }
    #[inline]
    fn row_mut(&mut self, r: usize) -> &mut [u64] {
        &mut self.bits[r * self.w..(r + 1) * self.w]
    }
    #[inline]
    fn get(&self, r: usize, x: usize) -> bool {
        self.bits[r * self.w + x / 64] >> (x % 64) & 1 != 0
    }
    #[inline]
    fn set(&mut self, r: usize, x: usize) {
        self.bits[r * self.w + x / 64] |= 1 << (x % 64);
    }
    #[inline]
    fn clear(&mut self, r: usize, x: usize) {
        self.bits[r * self.w + x / 64] &= !(1 << (x % 64));
    }
    /// `self[r] |= other`.
    fn or_into(&mut self, r: usize, other: &[u64]) {
        for (a, b) in self.row_mut(r).iter_mut().zip(other) {
            *a |= b;
        }
    }
}

#[inline]
fn bit(set: &[u64], x: usize) -> bool {
    set[x / 64] >> (x % 64) & 1 != 0
}

/// The colour (the local it is merged into) of every local, from the
/// liveness of the accesses `kept` (indices in `ops`). Parameters keep
/// their index. `None` when the function is too large to analyse.
fn assign(ops: &[LocalOp], kept: &[usize], ctl: &[CtlOp], targets: &[u32], np: usize, types: &[ValType]) -> Option<Vec<u32>> {
    let n = types.len();
    let w = n.div_ceil(64);
    // Segment `s`: the accesses between control instructions `s - 1` and `s`.
    let nseg = ctl.len() + 1;
    if n <= np || w.saturating_mul(nseg) > MAX_WORDS || w.saturating_mul(n) > MAX_WORDS {
        return None;
    }

    // The `end` (and `else`) matching each `block` / `loop` / `if`.
    let mut end_of = vec![u32::MAX; ctl.len()];
    let mut else_of = vec![u32::MAX; ctl.len()];
    let mut opener_of_else = vec![u32::MAX; ctl.len()];
    let mut stack: Vec<u32> = Vec::new();
    for (j, c) in ctl.iter().enumerate() {
        match c.kind {
            Ctl::Block | Ctl::Loop | Ctl::If => stack.push(j as u32),
            Ctl::Else => {
                let o = *stack.last()?;
                else_of[o as usize] = j as u32;
                opener_of_else[j] = o;
            }
            Ctl::End => {
                // The last `end` closes the function.
                if let Some(o) = stack.pop() {
                    end_of[o as usize] = j as u32;
                }
            }
            _ => {}
        }
    }
    if !stack.is_empty() {
        return None;
    }

    // Successor segments of each segment.
    let mut succs: Vec<SmallVec<[u32; 2]>> = vec![SmallVec::new(); nseg];
    let target = |stack: &[u32], d: u32| -> Option<u32> {
        // Past the outermost label: the function's, whose end returns.
        let o = *stack.get(stack.len().checked_sub(1 + d as usize)?)? as usize;
        Some(if ctl[o].kind == Ctl::Loop { o as u32 + 1 } else { end_of[o] + 1 })
    };
    stack.clear();
    for (j, c) in ctl.iter().enumerate() {
        let s = &mut succs[j];
        let next = j as u32 + 1;
        match c.kind {
            Ctl::Block | Ctl::Loop => {
                stack.push(j as u32);
                s.push(next);
            }
            Ctl::If => {
                stack.push(j as u32);
                s.push(next);
                s.push(if else_of[j] != u32::MAX { else_of[j] + 1 } else { end_of[j] + 1 });
            }
            Ctl::Else => s.push(end_of[opener_of_else[j] as usize] + 1),
            Ctl::End => {
                stack.pop();
                s.push(next);
            }
            Ctl::Br(d) => s.extend(target(&stack, d)),
            Ctl::BrIf(d) | Ctl::Catch(d) => {
                s.push(next);
                s.extend(target(&stack, d));
            }
            Ctl::BrTable { start, len } => {
                for &d in &targets[start as usize..(start + len) as usize] {
                    if let Some(t) = target(&stack, d)
                        && !s.contains(&t)
                    {
                        s.push(t);
                    }
                }
            }
            Ctl::Exit => {}
        }
    }

    // Segment of each kept access.
    let mut seg_of = Vec::with_capacity(kept.len());
    let mut j = 0usize;
    for &k in kept {
        while j < ctl.len() && ctl[j].off < ops[k].off {
            j += 1;
        }
        seg_of.push(j as u32);
    }
    let is_def = |k: usize| ops[k].kind != LocalOpKind::Get;
    // `k` writes the value of the `local.get` just before it (a copy):
    // the local read. That `get` may have been removed, its value left on
    // the stack by a `tee` of the same local: still a copy.
    let copy_src = |i: usize| -> Option<usize> {
        let k = kept[i];
        if k == 0 || !is_def(k) {
            return None;
        }
        let g = ops[k - 1];
        (g.kind == LocalOpKind::Get && g.off + g.len() == ops[k].off).then_some(g.idx as usize)
    };

    // Upward-exposed reads and writes of each segment.
    let mut uses = Rows::new(nseg, w);
    let mut defs = Rows::new(nseg, w);
    for (i, &k) in kept.iter().enumerate() {
        let (s, x) = (seg_of[i] as usize, ops[k].idx as usize);
        if is_def(k) {
            defs.set(s, x);
        } else if !defs.get(s, x) {
            uses.set(s, x);
        }
    }

    // Live-in sets, to a fixed point (backwards, so loops take few rounds).
    let mut live_in = Rows::new(nseg, w);
    let mut out = vec![0u64; w];
    loop {
        let mut changed = false;
        for s in (0..nseg).rev() {
            out.iter_mut().for_each(|x| *x = 0);
            for &t in &succs[s] {
                for (a, b) in out.iter_mut().zip(live_in.row(t as usize)) {
                    *a |= b;
                }
            }
            let (u, d) = (uses.row(s), defs.row(s));
            let base = s * w;
            for q in 0..w {
                let v = u[q] | (out[q] & !d[q]);
                if v != live_in.bits[base + q] {
                    live_in.bits[base + q] = v;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Interference: a local written while another is live (but for the
    // local a copy reads, which holds the same value).
    let mut inter = Rows::new(n, w);
    let mut first = vec![usize::MAX; n];
    let mut live = vec![0u64; w];
    let mut i_end = kept.len();
    for s in (0..nseg).rev() {
        let mut i_start = i_end;
        while i_start > 0 && seg_of[i_start - 1] as usize == s {
            i_start -= 1;
        }
        live.iter_mut().for_each(|x| *x = 0);
        for &t in &succs[s] {
            for (a, b) in live.iter_mut().zip(live_in.row(t as usize)) {
                *a |= b;
            }
        }
        for i in (i_start..i_end).rev() {
            let k = kept[i];
            let x = ops[k].idx as usize;
            first[x] = first[x].min(i);
            if is_def(k) {
                let src = copy_src(i);
                let had = src.is_some_and(|a| inter.get(x, a));
                inter.or_into(x, &live);
                inter.clear(x, x);
                if let Some(a) = src
                    && !had
                {
                    inter.clear(x, a);
                }
                live[x / 64] &= !(1 << (x % 64));
            } else {
                live[x / 64] |= 1 << (x % 64);
            }
        }
        i_end = i_start;
    }
    // The parameters are written on entry.
    let entry: Vec<u64> = live_in.row(0).to_vec();
    for p in 0..np {
        inter.or_into(p, &entry);
        inter.clear(p, p);
        for q in 0..np {
            if q != p {
                inter.set(p, q);
            }
        }
    }
    // Symmetric.
    for x in 0..n {
        for q in 0..w {
            let mut word = inter.bits[x * w + q];
            while word != 0 {
                let y = q * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                inter.set(y, x);
            }
        }
    }

    // Coalescing: the two sides of a copy become one class when no member
    // of one interferes with a member of the other. `inter[rep]` is the
    // union of its members' rows.
    let mut rep: Vec<u32> = (0..n as u32).collect();
    let mut members: Vec<SmallVec<[u32; 2]>> = (0..n as u32).map(|x| SmallVec::from_elem(x, 1)).collect();
    fn find(rep: &mut [u32], mut x: u32) -> u32 {
        while rep[x as usize] != x {
            rep[x as usize] = rep[rep[x as usize] as usize];
            x = rep[x as usize];
        }
        x
    }
    for i in 0..kept.len() {
        let Some(a) = copy_src(i) else { continue };
        let x = ops[kept[i]].idx as usize;
        if types[a] != types[x] {
            continue;
        }
        let (ra, rx) = (find(&mut rep, a as u32) as usize, find(&mut rep, x as u32) as usize);
        if ra == rx || (ra < np && rx < np) {
            continue;
        }
        // The parameter, if any, stays the representative.
        let (keep, gone) = if rx < np || (ra >= np && members[rx].len() > members[ra].len()) { (rx, ra) } else { (ra, rx) };
        if members[gone].iter().any(|&m| bit(inter.row(keep), m as usize)) {
            continue;
        }
        let row: Vec<u64> = inter.row(gone).to_vec();
        inter.or_into(keep, &row);
        let moved = std::mem::take(&mut members[gone]);
        members[keep].extend(moved);
        rep[gone] = keep as u32;
        first[keep] = first[keep].min(first[gone]);
    }

    // Colouring of the classes by first access: each takes the first colour
    // of its type that no local it interferes with has. The parameters are
    // colours of their own from the start.
    let mut color: Vec<u32> = (0..n as u32).collect();
    // Colour of each local (an index in `colors`), once it has one.
    let mut assigned = vec![u32::MAX; n];
    let mut colors: Vec<(u32, ValType)> = Vec::new();
    for (p, &ty) in types.iter().enumerate().take(np) {
        let r = find(&mut rep, p as u32) as usize;
        for &m in &members[r] {
            assigned[m as usize] = p as u32;
            color[m as usize] = p as u32;
        }
        colors.push((p as u32, ty));
    }
    let mut classes: Vec<usize> = (np..n).filter(|&x| rep[x] == x as u32 && first[x] != usize::MAX).collect();
    classes.sort_unstable_by_key(|&x| first[x]);
    let mut stamp: Vec<usize> = Vec::new();
    for r in classes {
        stamp.resize(colors.len(), usize::MAX);
        for (q, &word) in inter.row(r).iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let y = q * 64 + word.trailing_zeros() as usize;
                word &= word - 1;
                if assigned[y] != u32::MAX {
                    stamp[assigned[y] as usize] = r;
                }
            }
        }
        let c = match (0..colors.len()).find(|&c| colors[c].1 == types[r] && stamp[c] != r) {
            Some(c) => c,
            None => {
                colors.push((r as u32, types[r]));
                colors.len() - 1
            }
        };
        let local = colors[c].0;
        for &m in &members[r] {
            assigned[m as usize] = c as u32;
            color[m as usize] = local;
        }
    }
    Some(color)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_later_loop_write_keeps_the_zero_copy() {
        let code = [0x03, 0x40, 0x20, 0, 0x21, 1, 0x41, 1, 0x21, 0, 0x0c, 0, 0x0b, 0x41, 0, 0x21, 2];
        let ctl = [CtlOp { off: 0, kind: Ctl::Loop }, CtlOp { off: 10, kind: Ctl::Br(0) }, CtlOp { off: 12, kind: Ctl::End }];
        let mut ops = [
            LocalOp { off: 2, idx: 0, kind: LocalOpKind::Get },
            LocalOp { off: 4, idx: 1, kind: LocalOpKind::Set },
            LocalOp { off: 8, idx: 0, kind: LocalOpKind::Set },
            LocalOp { off: 15, idx: 2, kind: LocalOpKind::Set },
        ];
        let mut code = code;
        for color in [0, 1, 2] {
            ops[2].idx = color;
            code[9] = color as u8;
            let mut actions = [Action::Keep; 4];
            let (_, copies) = zero_inits(&code, &ops, &mut actions, &ctl, &[13], 0, &|x| x);
            let removable = color == 2;
            assert_eq!(copies, u32::from(removable), "later write to color {color}");
            assert_eq!(actions[0] == Action::Remove, removable);
            assert_eq!(actions[1] == Action::Remove, removable);
        }
    }

    #[test]
    fn a_write_to_a_coalesced_local_keeps_the_zero_copy() {
        let code = [0x41, 1, 0x21, 0, 0x20, 1, 0x21, 2, 0x41, 0, 0x21, 3];
        let ops = [
            LocalOp { off: 2, idx: 0, kind: LocalOpKind::Set },
            LocalOp { off: 4, idx: 1, kind: LocalOpKind::Get },
            LocalOp { off: 6, idx: 2, kind: LocalOpKind::Set },
            LocalOp { off: 10, idx: 3, kind: LocalOpKind::Set },
        ];
        for colors in [[0, 0, 2, 3], [0, 1, 0, 3], [0, 1, 2, 3]] {
            let mut actions = [Action::Keep; 4];
            let (len, copies) = zero_inits(&code, &ops, &mut actions, &[], &[8], 0, &|x| colors[x as usize]);
            let removable = colors[0] != colors[1] && colors[0] != colors[2];
            assert_eq!(copies, u32::from(removable), "{colors:?}");
            assert_eq!(actions[1] == Action::Remove, removable);
            assert_eq!(actions[2] == Action::Remove, removable);
            assert_eq!(len, [0, 0, 0, 2]);
        }
    }

    #[test]
    fn fold_ifs_only_targets_enclosing_block_not_if() {
        // Enclosing `block`: `cmp; if; <body>; br 1; end` right before `end` folds to `!cmp; br_if 0; <body>`.
        let block_code = vec![
            op::BLOCK, op::BLOCK_VOID, // 0..2
            op::I32_EQ,                // 2
            op::IF, op::BLOCK_VOID,    // 3..5
            op::NOP,                   // 5
            op::BR, 1,                 // 6..8
            op::END,                   // 8
            op::END,                   // 9
            op::END,                   // 10
        ];
        let block_ctl = [
            CtlOp { off: 0, kind: Ctl::Block },
            CtlOp { off: 3, kind: Ctl::If },
            CtlOp { off: 6, kind: Ctl::Br(1) },
            CtlOp { off: 8, kind: Ctl::End },
            CtlOp { off: 9, kind: Ctl::End },
            CtlOp { off: 10, kind: Ctl::End },
        ];
        let (folded_block, removed) = fold_ifs(block_code, &mut [], &block_ctl, &[2]);
        assert!(removed > 0, "expected fold inside enclosing `block`: {folded_block:02x?}");
        assert_eq!(folded_block, [op::BLOCK, op::BLOCK_VOID, op::I32_NE, op::BR_IF, 0, op::NOP, op::END, op::END]);
        let mut with_locals = vec![0];
        with_locals.extend_from_slice(&folded_block);
        crate::shrink::check_no_branch_to_if(&with_locals).unwrap();

        // Enclosing `if ... else ... end`: must NOT fold into `br_if 0` targeting the outer `if`.
        let if_else_code = vec![
            op::BLOCK, op::BLOCK_VOID, // 0..2
            op::IF, op::BLOCK_VOID,    // 2..4
            op::NOP,                   // 4
            op::ELSE,                  // 5
            op::I32_EQ,                // 6
            op::IF, op::BLOCK_VOID,    // 7..9
            op::NOP,                   // 9
            op::BR, 2,                 // 10..12 (jumps past trailing `nop` to outer `block`)
            op::END,                   // 12
            op::END,                   // 13
            op::NOP,                   // 14
            op::END,                   // 15
            op::END,                   // 16
        ];
        let if_else_ctl = [
            CtlOp { off: 0, kind: Ctl::Block },
            CtlOp { off: 2, kind: Ctl::If },
            CtlOp { off: 5, kind: Ctl::Else },
            CtlOp { off: 7, kind: Ctl::If },
            CtlOp { off: 10, kind: Ctl::Br(2) },
            CtlOp { off: 12, kind: Ctl::End },
            CtlOp { off: 13, kind: Ctl::End },
            CtlOp { off: 15, kind: Ctl::End },
            CtlOp { off: 16, kind: Ctl::End },
        ];
        let (out_if_else, removed) = fold_ifs(if_else_code.clone(), &mut [], &if_else_ctl, &[6]);
        assert_eq!(removed, 0, "must not fold into `br_if 0` targeting enclosing `if ... else`: {out_if_else:02x?}");
        assert_eq!(out_if_else, if_else_code);
        let mut with_locals = vec![0];
        with_locals.extend_from_slice(&out_if_else);
        crate::shrink::check_no_branch_to_if(&with_locals).unwrap();

        // Enclosing `if ... end` without `else`: must NOT fold into `br_if 0` targeting the outer `if`
        // (walrus / wasm-bindgen materializes an empty `else` arm on it).
        let if_only_code = vec![
            op::BLOCK, op::BLOCK_VOID, // 0..2
            op::IF, op::BLOCK_VOID,    // 2..4
            op::I32_EQ,                // 4
            op::IF, op::BLOCK_VOID,    // 5..7
            op::NOP,                   // 7
            op::BR, 2,                 // 8..10 (jumps past trailing `nop` to outer `block`)
            op::END,                   // 10
            op::END,                   // 11
            op::NOP,                   // 12
            op::END,                   // 13
            op::END,                   // 14
        ];
        let if_only_ctl = [
            CtlOp { off: 0, kind: Ctl::Block },
            CtlOp { off: 2, kind: Ctl::If },
            CtlOp { off: 5, kind: Ctl::If },
            CtlOp { off: 8, kind: Ctl::Br(2) },
            CtlOp { off: 10, kind: Ctl::End },
            CtlOp { off: 11, kind: Ctl::End },
            CtlOp { off: 13, kind: Ctl::End },
            CtlOp { off: 14, kind: Ctl::End },
        ];
        let (out_if_only, removed) = fold_ifs(if_only_code.clone(), &mut [], &if_only_ctl, &[4]);
        assert_eq!(removed, 0, "must not fold into `br_if 0` targeting enclosing `if`: {out_if_only:02x?}");
        assert_eq!(out_if_only, if_only_code);
        let mut with_locals = vec![0];
        with_locals.extend_from_slice(&out_if_only);
        crate::shrink::check_no_branch_to_if(&with_locals).unwrap();
    }
}
