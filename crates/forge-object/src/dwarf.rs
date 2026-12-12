//! DWARF line tables (version 4): `.debug_line`, and a compile unit in
//! `.debug_info` / `.debug_abbrev` with one subprogram per function (name,
//! address range, declaration line). Strings are inline (`DW_FORM_string`),
//! so no `.debug_str` and no relocations into it.
//!
//! On ELF each function is its own line-table sequence (its own section:
//! the linker is free to move or drop it). On Mach-O, where the functions
//! are at known offsets of one text section, the functions that follow
//! each other share a sequence, as LLVM writes it: one `DW_LNE_set_address`
//! (and its relocation) and one `DW_LNE_end_sequence` per run instead of
//! per function. A function's rows start with its own line (the
//! prologue); the first row of its code after that is marked
//! `prologue_end`, where a debugger stops for a breakpoint on the function.
//! Rows have file, line and column.

use forge_ir::{DebugFunc, DebugInfo};
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{BinaryFormat, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};

use crate::ObjectError;

/// A function with code of its own in the object.
pub(crate) struct DebugRange<'a> {
    /// The function starts at `sym + addend`. Mach-O: the text section's
    /// symbol and the function's offset (readers of the object take the
    /// addresses as written, without applying relocations).
    pub sym: SymbolId,
    pub addend: i64,
    pub size: u64,
    pub func: &'a DebugFunc,
    /// `(code offset, packed location)` rows, by increasing offset (see
    /// [`forge_ir::pack_loc`]); the function's own line covers the code
    /// before the first row.
    pub rows: &'a [(u32, u64)],
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

#[inline]
fn cstr(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    if !bytes.contains(&0) {
        out.extend_from_slice(bytes);
    } else {
        out.extend(bytes.iter().copied().filter(|&b| b != 0));
    }
    out.push(0);
}

fn abs(size: u8) -> RelocationFlags {
    RelocationFlags::Generic { kind: RelocationKind::Absolute, encoding: RelocationEncoding::Generic, size }
}

// The special opcodes of the line program: one byte appends a row after
// advancing the address by `(op - OPCODE_BASE) / LINE_RANGE` and the line
// by `LINE_BASE + (op - OPCODE_BASE) % LINE_RANGE`.
const LINE_BASE: i8 = -5;
const LINE_RANGE: u32 = 14;
const OPCODE_BASE: u32 = 13;
/// What `DW_LNS_const_add_pc` adds to the address.
const CONST_ADD_PC: u32 = (255 - OPCODE_BASE) / LINE_RANGE;

/// The state of the line-number machine within one sequence.
struct Seq {
    file: u32,
    ln: u32,
    col: u32,
    /// The address, from the start of the sequence.
    at: u64,
}

impl Seq {
    fn new() -> Seq {
        Seq { file: 1, ln: 1, col: 0, at: 0 }
    }
}

/// Whether a function's own location is a row (see [`line_rows`]).
fn has_head(files: u32, head: u64) -> bool {
    let (file, line, _) = forge_ir::unpack_loc(head);
    line != 0 && file < files
}

/// The rows `(code offset, packed location)` of a function that starts
/// `base` bytes into the sequence. `head` is the function's own location
/// (its row is at offset 0; no line: none). A location in none of the
/// unit's `files` is no location.
fn line_rows(line: &mut Vec<u8>, seq: &mut Seq, files: u32, base: u64, head: u64, rows: impl Iterator<Item = (u32, u64)>) {
    // Rows written: the first one of the code (the one after the
    // function's own) ends the prologue.
    let mut written = 0u32;
    let body = u32::from(has_head(files, head));
    for (k, (off, loc)) in std::iter::once((0, head)).chain(rows).enumerate() {
        let (f, l, c) = forge_ir::unpack_loc(loc);
        if l == 0 || f >= files {
            continue;
        }
        // (The row that ends the prologue is written even where it
        // repeats the function's own: a debugger stops there. The first
        // row of a function is written even where it repeats the last
        // one of the function before it.)
        let prologue_end = k != 0 && written == body;
        if written != 0 && !prologue_end && f + 1 == seq.file && l == seq.ln && c == seq.col {
            continue;
        }
        if f + 1 != seq.file {
            line.push(4); // DW_LNS_set_file
            uleb(line, f as u64 + 1);
            seq.file = f + 1;
        }
        if c != seq.col {
            line.push(5); // DW_LNS_set_column
            uleb(line, c as u64);
            seq.col = c;
        }
        if prologue_end {
            line.push(10); // DW_LNS_set_prologue_end
        }
        written += 1;
        let mut step = l as i64 - seq.ln as i64 - i64::from(LINE_BASE);
        seq.ln = l;
        if !(0..i64::from(LINE_RANGE)).contains(&step) {
            line.push(3); // DW_LNS_advance_line
            sleb(line, step + i64::from(LINE_BASE));
            step = -i64::from(LINE_BASE);
        }
        let step = step as u32;
        let mut pc = (base + u64::from(off)).saturating_sub(seq.at);
        seq.at += pc;
        // The furthest a special opcode advances the address with `step`.
        let reach = u64::from((255 - OPCODE_BASE - step) / LINE_RANGE);
        if pc > reach {
            if (u64::from(CONST_ADD_PC)..=u64::from(CONST_ADD_PC) + reach).contains(&pc) {
                line.push(8); // DW_LNS_const_add_pc
                pc -= u64::from(CONST_ADD_PC);
            } else {
                line.push(2); // DW_LNS_advance_pc
                uleb(line, pc);
                pc = 0;
            }
        }
        line.push((u64::from(OPCODE_BASE + step) + u64::from(LINE_RANGE) * pc) as u8);
    }
}

/// The end of the sequence, `end` bytes from its start.
fn line_end(line: &mut Vec<u8>, seq: &Seq, end: u64) {
    line.push(2);
    uleb(line, end.saturating_sub(seq.at));
    line.extend_from_slice(&[0, 1, 1]); // DW_LNE_end_sequence
}

/// A sequence of one function of `size` bytes, after its
/// `DW_LNE_set_address`.
#[cfg(test)]
fn line_sequence(line: &mut Vec<u8>, files: u32, head: u64, rows: impl Iterator<Item = (u32, u64)>, size: u64) {
    let mut seq = Seq::new();
    line_rows(line, &mut seq, files, 0, head, rows);
    line_end(line, &seq, size);
}

/// The sequences of `fns`, and where each `DW_LNE_set_address` takes the
/// address of `(symbol, addend)`. `shared`: the functions are at offsets
/// of one symbol, and those that follow each other share a sequence. (A
/// function without a line of its own starts a sequence: its first bytes
/// are then no line, not the last line of the function before it.)
fn line_program(line: &mut Vec<u8>, relocs: &mut Vec<(u64, SymbolId, i64)>, files: u32, fns: &[DebugRange], shared: bool) {
    let mut order: Vec<usize> = (0..fns.len()).collect();
    if shared {
        order.sort_by_key(|&k| fns[k].addend);
    }
    // The open sequence: its symbol and start, its state, and where its
    // last function ends.
    let mut open: Option<(SymbolId, i64, Seq, i64)> = None;
    for k in order {
        let r = &fns[k];
        let head = forge_ir::pack_loc(r.func.file, r.func.line, 0);
        let joins = shared
            && has_head(files, head)
            && open.as_ref().is_some_and(|&(sym, _, _, end)| sym == r.sym && r.addend >= end);
        if !joins {
            if let Some((_, start, seq, end)) = open.take() {
                line_end(line, &seq, (end - start) as u64);
            }
            line.extend_from_slice(&[0, 9, 2]); // DW_LNE_set_address
            relocs.push((line.len() as u64, r.sym, r.addend));
            line.extend_from_slice(&[0; 8]);
            open = Some((r.sym, r.addend, Seq::new(), r.addend));
        }
        let (_, start, seq, end) = open.as_mut().unwrap();
        line_rows(line, seq, files, (r.addend - *start) as u64, head, r.rows.iter().copied());
        *end = r.addend + r.size as i64;
    }
    if let Some((_, start, seq, end)) = open {
        line_end(line, &seq, (end - start) as u64);
    }
}

/// `cu_ranges`: contiguous `(symbol, addend, size)` code ranges covered by this
/// compile unit (Mach-O: `lldb` / `dsymutil` finds the unit of an address by
/// them). One range emits `DW_AT_low_pc` + `DW_AT_high_pc`; multiple ranges
/// (e.g. `__text` + `__text_cold` under PGO) emit `DW_AT_low_pc = 0` +
/// `DW_AT_ranges` backed by `.debug_ranges` / `__debug_ranges`.
pub(crate) fn emit(
    obj: &mut Object,
    dbg: &DebugInfo,
    fns: &[DebugRange],
    cu_ranges: &[(SymbolId, i64, u64)],
) -> Result<(), ObjectError> {
    if fns.is_empty() {
        return Ok(());
    }
    let macho = obj.format() == BinaryFormat::MachO;
    let section = |obj: &mut Object, name: &str| -> SectionId {
        if macho {
            obj.add_section(b"__DWARF".to_vec(), format!("__debug_{name}").into_bytes(), SectionKind::Debug)
        } else {
            obj.add_section(Vec::new(), format!(".debug_{name}").into_bytes(), SectionKind::Debug)
        }
    };
    let abbrev_sec = section(obj, "abbrev");
    let info_sec = section(obj, "info");
    let line_sec = section(obj, "line");
    // The functions of one text section share line sequences.
    let shared = cu_ranges.iter().filter(|&&(_, _, size)| size > 0).count() == 1;
    // No ranges given (ELF, a section per function): the unit covers its
    // functions. Without them a reader can't find the unit of an address
    // (`llvm-symbolizer` then names another unit's file).
    let derived: Vec<(SymbolId, i64, u64)>;
    let cu_ranges = if cu_ranges.is_empty() && !macho {
        derived = fns.iter().map(|r| (r.sym, r.addend, r.size)).collect();
        &derived[..]
    } else {
        cu_ranges
    };
    let non_empty_ranges: Vec<(SymbolId, i64, u64)> =
        cu_ranges.iter().copied().filter(|&(_, _, size)| size > 0).collect();
    let use_range_list = non_empty_ranges.len() > 1;
    let single_range = (!use_range_list).then(|| non_empty_ranges.first().copied()).flatten();
    let ranges_sec = use_range_list.then(|| section(obj, "ranges"));
    let err = |e: object::write::Error| ObjectError(e.to_string());

    // ---- .debug_abbrev
    #[rustfmt::skip]
    let mut abbrev: Vec<u8> = vec![
        // 1: DW_TAG_compile_unit, has children
        1, 0x11, 1,
        0x25, 0x08, // producer, string
        0x13, 0x05, // language, data2
        0x03, 0x08, // name, string
        0x1b, 0x08, // comp_dir, string
        0x10, 0x17, // stmt_list, sec_offset
    ];
    if single_range.is_some() {
        abbrev.extend_from_slice(&[0x11, 0x01, 0x12, 0x06]); // low_pc, addr; high_pc, data4
    } else if use_range_list {
        abbrev.extend_from_slice(&[0x11, 0x01, 0x55, 0x17]); // low_pc, addr (0); ranges, sec_offset
    }
    #[rustfmt::skip]
    abbrev.extend_from_slice(&[
        0, 0,
        // 2: DW_TAG_subprogram, no children
        2, 0x2e, 0,
        0x11, 0x01, // low_pc, addr
        0x12, 0x06, // high_pc, data4 (size)
        0x03, 0x08, // name, string
        0x6e, 0x08, // linkage_name, string
        0x3a, 0x0f, // decl_file, udata
        0x3b, 0x0f, // decl_line, udata
        0, 0,
        0,
    ]);
    obj.append_section_data(abbrev_sec, &abbrev, 1);

    // ---- .debug_line
    let line_cap = 64
        + dbg.files.iter().map(|f| f.len() + 4).sum::<usize>()
        + fns.iter().map(|r| 24 + r.rows.len() * 4).sum::<usize>();
    let mut line = Vec::with_capacity(line_cap);
    line.extend_from_slice(&[0; 4]); // unit_length
    line.extend_from_slice(&4u16.to_le_bytes());
    line.extend_from_slice(&[0; 4]); // header_length
    line.extend_from_slice(&[1, 1, 1, LINE_BASE as u8, LINE_RANGE as u8, OPCODE_BASE as u8]);
    line.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    line.push(0); // no include directories: names are relative to comp_dir
    for f in &dbg.files {
        cstr(&mut line, f);
        line.extend_from_slice(&[0, 0, 0]);
    }
    line.push(0);
    let header_len = (line.len() - 10) as u32;
    line[6..10].copy_from_slice(&header_len.to_le_bytes());
    let mut line_relocs = Vec::with_capacity(fns.len());
    line_program(&mut line, &mut line_relocs, dbg.files.len() as u32, fns, shared);
    let len = (line.len() - 4) as u32;
    line[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(line_sec, &line, 1);
    for (at, sym, addend) in line_relocs {
        obj.add_relocation(line_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
    }

    // ---- .debug_ranges (when CU spans multiple code ranges, e.g. `__text` + `__text_cold`)
    if let Some(ranges_sec) = ranges_sec {
        let mut ranges_data = Vec::with_capacity((non_empty_ranges.len() + 1) * 16);
        let mut ranges_relocs = Vec::with_capacity(non_empty_ranges.len() * 2);
        for &(sym, addend, size) in &non_empty_ranges {
            ranges_relocs.push((ranges_data.len() as u64, sym, addend));
            ranges_data.extend_from_slice(&[0; 8]);
            ranges_relocs.push((ranges_data.len() as u64, sym, addend + size as i64));
            ranges_data.extend_from_slice(&[0; 8]);
        }
        // End-of-list entry: (0, 0).
        ranges_data.extend_from_slice(&[0; 16]);
        obj.append_section_data(ranges_sec, &ranges_data, 1);
        for (at, sym, addend) in ranges_relocs {
            obj.add_relocation(ranges_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
        }
    }

    // ---- .debug_info
    let info_cap = 128
        + dbg.producer.len()
        + dbg.name.len()
        + dbg.comp_dir.len()
        + fns.iter().map(|r| 24 + r.func.name.len() + r.func.linkage_name.len()).sum::<usize>();
    let mut info = Vec::with_capacity(info_cap);
    info.extend_from_slice(&[0; 4]); // unit_length
    info.extend_from_slice(&4u16.to_le_bytes());
    let abbrev_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]); // abbrev offset
    info.push(8); // address size
    info.push(1);
    cstr(&mut info, &dbg.producer);
    info.extend_from_slice(&0x1cu16.to_le_bytes()); // DW_LANG_Rust
    cstr(&mut info, &dbg.name);
    cstr(&mut info, &dbg.comp_dir);
    let stmt_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]);
    let mut info_relocs = Vec::with_capacity(fns.len() + 1);
    let mut ranges_at = None;
    if let Some((sym, addend, size)) = single_range {
        info_relocs.push((info.len() as u64, sym, addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(size as u32).to_le_bytes());
    } else if use_range_list {
        // DW_AT_low_pc = 0 (base address 0), DW_AT_ranges = 0 (start of __debug_ranges).
        info.extend_from_slice(&[0; 8]);
        ranges_at = Some(info.len() as u64);
        info.extend_from_slice(&[0; 4]);
    }
    for r in fns {
        info.push(2);
        info_relocs.push((info.len() as u64, r.sym, r.addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(r.size as u32).to_le_bytes());
        cstr(&mut info, &r.func.name);
        cstr(&mut info, crate::parse_symbol_name(&r.func.linkage_name).0);
        // (0: no file, for an index that is none of the unit's files.)
        uleb(&mut info, if (r.func.file as usize) < dbg.files.len() { r.func.file as u64 + 1 } else { 0 });
        uleb(&mut info, r.func.line as u64);
    }
    info.push(0); // end of the unit's children
    let len = (info.len() - 4) as u32;
    info[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(info_sec, &info, 1);
    for (at, sym, addend) in info_relocs {
        obj.add_relocation(info_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
    }
    if !macho {
        // Section offsets are relocated on ELF (the linker
        // concatenates the sections); Mach-O keeps them as written.
        let a = obj.section_symbol(abbrev_sec);
        let l = obj.section_symbol(line_sec);
        obj.add_relocation(info_sec, Relocation { offset: abbrev_at, symbol: a, addend: 0, flags: abs(32) }).map_err(err)?;
        obj.add_relocation(info_sec, Relocation { offset: stmt_at, symbol: l, addend: 0, flags: abs(32) }).map_err(err)?;
        if let (Some(at), Some(rsec)) = (ranges_at, ranges_sec) {
            let r = obj.section_symbol(rsec);
            obj.add_relocation(info_sec, Relocation { offset: at, symbol: r, addend: 0, flags: abs(32) }).map_err(err)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{pack_loc, unpack_loc};

    fn read(p: &[u8], i: &mut usize, signed: bool) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let b = p[*i];
            *i += 1;
            v |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return if signed && b & 0x40 != 0 { v | -1 << shift } else { v };
            }
        }
    }

    /// A row of the line table: address, file, line, column, and whether
    /// it ends the prologue.
    type Row = (i64, i64, i64, i64, bool);

    /// The state machine of DWARF 4, 6.2: the rows, and the address of the
    /// end of the sequence.
    fn decode(p: &[u8]) -> (Vec<Row>, i64) {
        let (rows, end, len) = decode_one(p);
        assert_eq!(len, p.len(), "only the end of the sequence");
        (rows, end)
    }

    /// The rows and end of the sequence at the start of `p`, and its
    /// length.
    fn decode_one(p: &[u8]) -> (Vec<Row>, i64, usize) {
        let (mut pc, mut file, mut line, mut col, mut rows, mut i) = (0i64, 1, 1, 0, Vec::new(), 0);
        let mut prologue_end = false;
        loop {
            let op = p[i];
            i += 1;
            match op {
                0 => {
                    assert_eq!(p[i..i + 2], [1, 1], "DW_LNE_end_sequence");
                    return (rows, pc, i + 2);
                }
                2 => pc += read(p, &mut i, false),
                3 => line += read(p, &mut i, true),
                4 => file = read(p, &mut i, false),
                5 => col = read(p, &mut i, false),
                8 => pc += (255 - 13) / 14,
                10 => prologue_end = true,
                13.. => {
                    let op = i64::from(op) - 13;
                    pc += op / 14;
                    line += op % 14 - 5;
                    rows.push((pc, file, line, col, prologue_end));
                    prologue_end = false;
                }
                _ => panic!("opcode {op}"),
            }
        }
    }

    /// The rows `line_sequence` must describe.
    fn expected(files: u32, head: u64, rows: &[(u32, u64)], size: u64) -> (Vec<Row>, i64) {
        let (mut at, mut last, mut out) = (0, None, Vec::<Row>::new());
        let body = usize::from(unpack_loc(head).1 != 0 && unpack_loc(head).0 < files);
        for (k, &(off, loc)) in std::iter::once(&(0, head)).chain(rows).enumerate() {
            let (f, l, c) = unpack_loc(loc);
            let pos = (i64::from(f) + 1, i64::from(l), i64::from(c));
            let prologue_end = k != 0 && out.len() == body;
            if l == 0 || f >= files || (last == Some(pos) && !prologue_end) {
                continue;
            }
            at = at.max(i64::from(off));
            last = Some(pos);
            out.push((at, pos.0, pos.1, pos.2, prologue_end));
        }
        (out, at.max(size as i64))
    }

    /// The files of the unit of the tests.
    const FILES: u32 = 4;

    fn check_files(files: u32, head: u64, rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        let mut p = Vec::new();
        line_sequence(&mut p, files, head, rows.iter().copied(), size);
        assert_eq!(decode(&p), expected(files, head, rows, size), "{files} {head} {rows:?}");
        p
    }

    fn check_from(head: u64, rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        check_files(FILES, head, rows, size)
    }

    fn check(rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        check_from(0, rows, size)
    }

    #[test]
    fn common_rows_are_one_byte() {
        let row = |off, line| (off, pack_loc(0, line, 0));
        // +4 bytes, +1 line; then -5 lines at the same address; then +17, -5.
        // (10: the first row of the code ends the prologue.)
        let p = check(&[row(0, 10), row(4, 11), row(4, 6), row(21, 1)], 24);
        assert_eq!(p, [10, 3, 9, 18, 0x4b, 13, 251, 2, 3, 0, 1, 1]);
        // Out of reach: the line, the address (once 17 more), both.
        let p = check(&[row(0, 1), row(4, 10), row(39, 9), row(60, 9 + 8), row(1000, 1)], 1000);
        assert_eq!(p, [
            10, 18, // line 1
            3, 9, 18 + 4 * 14, // +9 lines, then +4 bytes
            2, 35, 17, // +35 bytes, then -1 line
            8, 13 + 13 + 4 * 14, // +17 bytes, then +4 bytes and +8 lines
            3, 0x70, 2, 0xac, 7, 18, // -16 lines, +940 bytes
            2, 0, 0, 1, 1,
        ]);
    }

    #[test]
    fn rows_have_columns_and_the_prologue_ends_at_the_first_one_of_the_code() {
        let row = |off, line, col| (off, pack_loc(0, line, col));
        // The function's line, then its code: the column is set where it
        // changes, a row differing in the column only is a row.
        let p = check_from(pack_loc(0, 7, 0), &[row(8, 8, 5), row(12, 8, 5), row(16, 8, 20), row(20, 9, 5)], 24);
        assert_eq!(p, [
            18 + 6, // line 7
            5, 5, 10, 18 + 1 + 8 * 14, // column 5, prologue end, +8 bytes and +1 line
            5, 20, 18 + 8 * 14, // column 20, +8 bytes (the row at 12 repeats the one before)
            5, 5, 18 + 1 + 4 * 14, // column 5, +4 bytes and +1 line
            2, 4, 0, 1, 1,
        ]);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (8, 1, 8, 5, true), (16, 1, 8, 20, false), (20, 1, 9, 5, false)]);
        // Code at the function's first byte: both rows are there.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 8, 9)], 4);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (0, 1, 8, 9, true)]);
        // A function without a line of its own.
        let p = check_from(0, &[row(4, 8, 9)], 8);
        assert_eq!(decode(&p).0, [(4, 1, 8, 9, true)]);
        // A column too large for a location is none.
        assert_eq!(unpack_loc(pack_loc(3, 8, 1 << 20)), (3, 8, 0));
    }

    #[test]
    fn the_prologue_ends_at_the_first_row_of_the_code_even_where_it_repeats_the_function_s() {
        let row = |off, line, col| (off, pack_loc(0, line, col));
        // A one-line function: its code is on its own line, without a
        // column. The row is written again, with `prologue_end`.
        let p = check_from(pack_loc(0, 7, 0), &[row(8, 7, 0), row(12, 7, 0), row(16, 8, 3)], 24);
        assert_eq!(p, [
            18 + 6, // line 7
            10, 18 + 8 * 14, // prologue end, +8 bytes
            5, 3, 18 + 1 + 8 * 14, // column 3, +8 bytes and +1 line (the row at 12 is a repeat)
            2, 8, 0, 1, 1,
        ]);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (8, 1, 7, 0, true), (16, 1, 8, 3, false)]);
        // The only row of the code, at the function's first byte.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 7, 0)], 4);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (0, 1, 7, 0, true)]);
        // Rows without a line before it are not the first row of the code.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 0, 0), row(4, 7, 0), row(8, 7, 0)], 12);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (4, 1, 7, 0, true)]);
    }

    #[test]
    fn a_file_index_out_of_the_table_is_no_location() {
        let row = |off, file, line| (off, pack_loc(file, line, 1));
        // Two files: indices 0 and 1 (files 1 and 2 of the table).
        let p = check_files(2, pack_loc(1, 7, 0), &[row(4, 2, 8), row(8, 1, 9), row(12, 70_000, 10), row(16, 0, 11)], 20);
        assert_eq!(decode(&p).0, [(0, 2, 7, 0, false), (8, 2, 9, 1, true), (16, 1, 11, 1, false)]);
        assert!(!p.windows(2).any(|w| w[0] == 4 && w[1] > 2), "no `DW_LNS_set_file` past the table: {p:?}");
        // The function's own file: no row for it, and the first row of
        // the code ends the prologue.
        let p = check_files(2, pack_loc(2, 7, 0), &[row(4, 0, 8)], 8);
        assert_eq!(decode(&p).0, [(4, 1, 8, 1, true)]);
        // No file at all.
        let p = check_files(0, pack_loc(0, 7, 0), &[row(4, 0, 8)], 8);
        assert_eq!(decode(&p), (vec![], 8));
    }

    #[test]
    fn decoded_rows_are_unchanged() {
        // Every line step and address step around the limits.
        for line in -20i64..=20 {
            for pc in (0..60).chain([127, 128, 16383, 16384, 1 << 20]) {
                check(&[(0, pack_loc(0, 100, 0)), (pc, pack_loc(0, (100 + line) as u32, 3)), (pc + 3, pack_loc(0, 7, 3))], u64::from(pc) + 9);
            }
        }
        // Other files, rows without a line, repeats, several rows at one
        // address, no first row, none at all.
        check(&[], 0);
        check(&[], 12);
        check_from(pack_loc(2, 30, 0), &[], 12);
        check(&[(5, pack_loc(3, 8, 0))], 5);
        check(&[(0, pack_loc(0, 1, 0)), (0, pack_loc(0, 1, 0)), (0, pack_loc(2, 1, 0)), (6, pack_loc(2, 1, 0)), (7, pack_loc(1, 900, 0))], 7);
        check(&[(0, pack_loc(1, 4, 1)), (8, pack_loc(1, 0, 1)), (9, pack_loc(1, 5, 2)), (9, pack_loc(0, 5, 2)), (9, pack_loc(0, 65000, 4000))], 40);
        let mut seed = 99u32;
        for _ in 0..2000 {
            let mut next = |n: u32| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) % n
            };
            let (mut off, mut line) = (0, 50i64);
            let head = if next(2) == 0 { 0 } else { pack_loc(next(3), 40 + next(20), 0) };
            let rows: Vec<_> = (0..next(20)).map(|_| {
                off += [0, 4, 17, 18, 35, 300][next(6) as usize];
                line = (line + i64::from(next(40)) - 20).max(0);
                (off, pack_loc(next(3), line as u32, [0, 5, 9, 200][next(4) as usize]))
            }).collect();
            // (Sometimes a file of the rows is not in the table.)
            check_files(2 + next(2), head, &rows, u64::from(off + next(50)));
        }
    }

    #[test]
    fn functions_that_follow_each_other_share_a_sequence() {
        let mut obj = Object::new(BinaryFormat::MachO, object::Architecture::X86_64, object::Endianness::Little);
        let text = obj.add_section(Vec::new(), b"__text".to_vec(), SectionKind::Text);
        let sym = obj.section_symbol(text);
        let func = |line| DebugFunc { func: forge_ir::FuncId::new(0), name: String::new(), linkage_name: String::new(), file: 0, line };
        let (f7, f20, f0) = (func(7), func(20), func(0));
        let row = |off, line, col| (off, pack_loc(0, line, col));
        let (a, b, c, d) = ([row(4, 8, 3), row(9, 9, 3)], [row(2, 21, 5)], [row(3, 30, 1)], [row(0, 40, 2)]);
        // A at 0 (12 bytes), B at 16 (10, after padding), C at 26 (no line
        // of its own), D at 40. Listed out of address order.
        let fns = [
            DebugRange { sym, addend: 16, size: 10, func: &f20, rows: &b },
            DebugRange { sym, addend: 0, size: 12, func: &f7, rows: &a },
            DebugRange { sym, addend: 40, size: 8, func: &f20, rows: &d },
            DebugRange { sym, addend: 26, size: 6, func: &f0, rows: &c },
        ];
        // Every row at its address, and the ends of the sequences.
        let decode_program = |p: &[u8], relocs: &[(u64, SymbolId, i64)]| {
            let (mut rows, mut ends, mut i) = (Vec::new(), Vec::new(), 0);
            for &(at, _, addend) in relocs {
                assert_eq!((p[i..i + 3].to_vec(), at), (vec![0, 9, 2], i as u64 + 3));
                i += 11;
                let (r, end, len) = decode_one(&p[i..]);
                rows.extend(r.into_iter().map(|(pc, f, l, c, e)| (pc + addend, f, l, c, e)));
                ends.push(end + addend);
                i += len;
            }
            assert_eq!(i, p.len());
            (rows, ends)
        };
        let (mut shared, mut shared_relocs) = (Vec::new(), Vec::new());
        line_program(&mut shared, &mut shared_relocs, FILES, &fns, true);
        let (mut apart, mut apart_relocs) = (Vec::new(), Vec::new());
        line_program(&mut apart, &mut apart_relocs, FILES, &fns, false);
        // A and B share one; C starts another (its first bytes are no
        // line), which D joins.
        assert_eq!(shared_relocs.iter().map(|r| r.2).collect::<Vec<_>>(), [0, 26]);
        assert_eq!(apart_relocs.len(), 4);
        assert!(shared.len() + 2 * 11 <= apart.len(), "{} {}", shared.len(), apart.len());
        let (rows, ends) = decode_program(&shared, &shared_relocs);
        assert_eq!(ends, [26, 48]);
        assert_eq!(rows, [
            (0, 1, 7, 0, false), (4, 1, 8, 3, true), (9, 1, 9, 3, false),
            (16, 1, 20, 0, false), (18, 1, 21, 5, true),
            (29, 1, 30, 1, true),
            (40, 1, 20, 0, false), (40, 1, 40, 2, true),
        ]);
        // The same rows as one sequence per function (sorted).
        let (mut apart_rows, _) = decode_program(&apart, &apart_relocs);
        apart_rows.sort_by_key(|r| r.0);
        assert_eq!(apart_rows, rows);
    }

    /// On ELF the unit's address ranges are its functions' (each in a
    /// section of its own): one function is `low_pc` + `high_pc`, more are
    /// a `.debug_ranges` list.
    #[test]
    fn elf_units_cover_their_functions() {
        use object::{Object as _, ObjectSection as _};
        let unit = |sizes: &[u64]| {
            let mut obj = Object::new(BinaryFormat::Elf, object::Architecture::X86_64, object::Endianness::Little);
            let funcs: Vec<_> = (0..sizes.len())
                .map(|k| DebugFunc { func: forge_ir::FuncId::new(k), name: format!("f{k}"), linkage_name: format!("f{k}"), file: 0, line: 3 })
                .collect();
            let dbg = DebugInfo { producer: "p".into(), name: "u".into(), comp_dir: "/".into(), files: vec!["a.rs".into()], funcs: funcs.clone() };
            let fns: Vec<_> = sizes
                .iter()
                .zip(&funcs)
                .map(|(&size, func)| {
                    let sec = obj.add_section(Vec::new(), format!(".text.{}", func.name).into_bytes(), SectionKind::Text);
                    obj.append_section_data(sec, &vec![0xc3; size as usize], 16);
                    DebugRange { sym: obj.section_symbol(sec), addend: 0, size, func, rows: &[] }
                })
                .collect();
            emit(&mut obj, &dbg, &fns, &[]).unwrap();
            let bytes = obj.write().unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let abbrev = file.section_by_name(".debug_abbrev").unwrap().data().unwrap().to_vec();
            let ranges = file.section_by_name(".debug_ranges").map(|s| (s.data().unwrap().len(), s.relocations().count()));
            (abbrev, ranges)
        };
        let unit_attrs = |abbrev: &[u8]| abbrev[..abbrev.windows(2).position(|w| w == [0, 0]).unwrap()].to_vec();
        let (abbrev, ranges) = unit(&[5]);
        assert!(unit_attrs(&abbrev).ends_with(&[0x11, 0x01, 0x12, 0x06]), "{abbrev:x?}");
        assert_eq!(ranges, None);
        // Two ranges and the end of the list; a relocation for each bound.
        let (abbrev, ranges) = unit(&[5, 9]);
        assert!(unit_attrs(&abbrev).ends_with(&[0x11, 0x01, 0x55, 0x17]), "{abbrev:x?}");
        assert_eq!(ranges, Some((48, 4)));
    }
}
