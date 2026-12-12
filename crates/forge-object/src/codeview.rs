//! CodeView debug information for COFF (`.debug$S` and `.debug$T`), as
//! LLVM writes it for MSVC targets: what the linker turns into the PDB
//! that debuggers, `dbghelp` (and so Rust's backtraces) and profilers read.
//!
//! * `.debug$S` starts with the object's `S_OBJNAME` and `S_COMPILE3`.
//!   Each function is an `S_GPROC32_ID` (`S_LPROC32_ID` when local) with
//!   its name, code range and `LF_FUNC_ID`, ended by `S_PROC_ID_END`, and
//!   has a line table: the line of each code offset, in blocks of one
//!   file each. The file names (in a string table) and their entries in
//!   the file checksum table, which the line tables refer to, end the
//!   object's `.debug$S`.
//! * A function in a COMDAT section has its records and its line table in
//!   a `.debug$S` of its own, which the caller puts in the function's
//!   COMDAT (associative): when the linker drops the function, they go
//!   with it. The other functions' records follow the header.
//! * `.debug$T` holds the type records the procedures name: one empty
//!   `LF_ARGLIST`, one `void ()` procedure type that refers to it, and an
//!   `LF_FUNC_ID` per name.

use forge_ir::{DebugFunc, DebugInfo};
use object::pe;
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{RelocationFlags, SectionKind};

use crate::ObjectError;

/// A function with code of its own in the object.
pub(crate) struct CvFunc<'a> {
    pub sym: SymbolId,
    pub size: u32,
    pub func: &'a DebugFunc,
    /// `(code offset, packed location)` rows, by increasing offset (see
    /// [`forge_ir::pack_loc`]); the function's own line covers the code
    /// before the first row.
    pub rows: &'a [(u32, u64)],
    /// External linkage (`S_GPROC32_ID`), else local (`S_LPROC32_ID`).
    pub global: bool,
    /// In a COMDAT: its records go to a `.debug$S` of its own.
    pub comdat: bool,
}

const CV_SIGNATURE_C13: u32 = 4;
const DEBUG_S_SYMBOLS: u32 = 0xf1;
const DEBUG_S_LINES: u32 = 0xf2;
const DEBUG_S_STRINGTABLE: u32 = 0xf3;
const DEBUG_S_FILECHKSMS: u32 = 0xf4;

const S_OBJNAME: u16 = 0x1101;
const S_COMPILE3: u16 = 0x113c;
const S_LPROC32_ID: u16 = 0x1146;
const S_GPROC32_ID: u16 = 0x1147;
const S_PROC_ID_END: u16 = 0x114f;

const LF_PROCEDURE: u16 = 0x1008;
const LF_ARGLIST: u16 = 0x1201;
const LF_FUNC_ID: u16 = 0x1601;
/// The first type index of an object's own records.
const FIRST_TYPE: u32 = 0x1000;
const T_VOID: u32 = 0x0003;

/// `CV_CFL_RUST`.
const LANGUAGE_RUST: u32 = 0x15;
/// `CV_CFL_X64` and `CV_CFL_ARM64`.
const MACHINE_X64: u16 = 0xd0;
const MACHINE_ARM64: u16 = 0xf6;

/// A file checksum entry without a checksum: name offset, size, kind.
const FILE_ENTRY: u32 = 8;

/// Cap on strings written into CodeView symbol/type records, leaving room
/// for fixed fields, the NUL terminator, and 4-byte padding well under
/// LLVM's `0xff00` record limit (`u16::MAX` wire cap).
const MAX_RECORD_NAME: usize = 0xf000;

fn truncate_name(s: &str) -> &str {
    if s.len() <= MAX_RECORD_NAME { s } else { &s[..s.floor_char_boundary(MAX_RECORD_NAME)] }
}

fn u16le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn u32le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn cstr(out: &mut Vec<u8>, s: &str) {
    out.extend(s.bytes().filter(|&b| b != 0));
    out.push(0);
}

/// The length field of a record with `body`: what follows the field,
/// with the padding that makes the whole record a multiple of 4 bytes.
fn record_len(body: &[u8]) -> u16 {
    let len = (4 + body.len()).next_multiple_of(4) - 2;
    u16::try_from(len).expect("CodeView record exceeds u16 length limit")
}

/// A symbol record: kind and `body`, padded with zeros as LLVM pads it.
fn symbol(out: &mut Vec<u8>, kind: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len);
    u16le(out, kind);
    out.extend_from_slice(body);
    out.resize(out.len() + usize::from(len) - 2 - body.len(), 0);
}

/// A type record, padded with `LF_PAD` bytes.
fn type_record(out: &mut Vec<u8>, leaf: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len);
    u16le(out, leaf);
    out.extend_from_slice(body);
    let pad = usize::from(len) - 2 - body.len();
    out.extend((0..pad).map(|k| 0xf0 + (pad - k) as u8));
}

/// The contents of a `.debug$S` section, and where in it a function's
/// address goes: `(offset of a SECREL / SECTION pair, symbol)`.
struct DebugS {
    data: Vec<u8>,
    relocs: Vec<(usize, SymbolId)>,
}

impl DebugS {
    fn new() -> DebugS {
        DebugS { data: CV_SIGNATURE_C13.to_le_bytes().to_vec(), relocs: Vec::new() }
    }

    /// Appends a subsection of `kind` with `body`, whose address pairs are
    /// at `relocs` (offsets into `body`).
    fn subsection(&mut self, kind: u32, body: &[u8], relocs: &[(usize, SymbolId)]) {
        u32le(&mut self.data, kind);
        u32le(&mut self.data, body.len() as u32);
        let base = self.data.len();
        self.data.extend_from_slice(body);
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        self.relocs.extend(relocs.iter().map(|&(at, sym)| (base + at, sym)));
    }

    /// Writes it to `sec`, with its relocations.
    fn write(self, obj: &mut Object<'_>, sec: SectionId, amd64: bool) -> Result<(), ObjectError> {
        obj.append_section_data(sec, &self.data, 4);
        let (secrel, section) = if amd64 {
            (pe::IMAGE_REL_AMD64_SECREL, pe::IMAGE_REL_AMD64_SECTION)
        } else {
            (pe::IMAGE_REL_ARM64_SECREL, pe::IMAGE_REL_ARM64_SECTION)
        };
        for (at, symbol) in self.relocs {
            for (offset, typ) in [(at, secrel), (at + 4, section)] {
                let flags = RelocationFlags::Coff { typ };
                obj.add_relocation(sec, Relocation { offset: offset as u64, symbol, addend: 0, flags })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
        Ok(())
    }
}

/// Appends `f`'s procedure records to the symbol records `syms`, and its
/// address pair to `relocs`.
fn proc(syms: &mut Vec<u8>, relocs: &mut Vec<(usize, SymbolId)>, f: &CvFunc<'_>, type_index: u32) {
    let name = truncate_name(&f.func.name);
    let mut body = Vec::with_capacity(40 + name.len());
    u32le(&mut body, 0); // parent
    u32le(&mut body, 0); // end (the linker sets it)
    u32le(&mut body, 0); // next
    u32le(&mut body, f.size);
    u32le(&mut body, 0); // debug start
    u32le(&mut body, 0); // debug end
    u32le(&mut body, type_index);
    relocs.push((syms.len() + 4 + body.len(), f.sym));
    u32le(&mut body, 0); // offset (SECREL)
    u16le(&mut body, 0); // section (SECTION)
    body.push(0); // flags
    cstr(&mut body, name);
    symbol(syms, if f.global { S_GPROC32_ID } else { S_LPROC32_ID }, &body);
    symbol(syms, S_PROC_ID_END, &[]);
}

/// The line table of a function of `size` bytes with the location
/// `rows` (empty: none): its lines by code offset, in one
/// block per run of a file. Like the DWARF line table, it starts with the
/// function's own line; a row without a line, or in none of `files`,
/// continues the line before it. Of rows at the same offset the last one
/// counts, and a row with the line before it adds nothing.
fn lines(func: &DebugFunc, locs: &[(u32, u64)], size: u32, files: u32) -> Vec<u8> {
    let head = forge_ir::pack_loc(func.file, func.line, 0);
    let mut rows: Vec<(u32, u32, u32)> = Vec::new();
    for (off, loc) in std::iter::once((0, head)).chain(locs.iter().copied()) {
        let (file, line, _) = forge_ir::unpack_loc(loc);
        if line == 0 || file >= files || off >= size {
            continue;
        }
        if rows.last().is_some_and(|r| r.0 == off) {
            rows.pop();
        }
        if rows.last().is_none_or(|r| (r.1, r.2) != (file, line)) {
            rows.push((off, file, line));
        }
    }
    if rows.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(12 + 12 * 2 + rows.len() * 8);
    u32le(&mut out, 0); // offset (SECREL)
    u16le(&mut out, 0); // section (SECTION)
    u16le(&mut out, 0); // flags: no columns
    u32le(&mut out, size);
    for block in rows.chunk_by(|a, b| a.1 == b.1) {
        u32le(&mut out, block[0].1 * FILE_ENTRY);
        u32le(&mut out, block.len() as u32);
        u32le(&mut out, 12 + 8 * block.len() as u32);
        for &(off, _, line) in block {
            u32le(&mut out, off);
            // The line, no end delta, not a statement (as LLVM marks Rust's).
            u32le(&mut out, line.min(0xff_ffff));
        }
    }
    out
}

/// Appends the subsections of `f` (its procedure and line table) to `s`.
fn function(s: &mut DebugS, f: &CvFunc<'_>, type_index: u32, files: u32) {
    let (mut syms, mut relocs) = (Vec::new(), Vec::new());
    proc(&mut syms, &mut relocs, f, type_index);
    s.subsection(DEBUG_S_SYMBOLS, &syms, &relocs);
    let lines = lines(f.func, f.rows, f.size, files);
    if !lines.is_empty() {
        s.subsection(DEBUG_S_LINES, &lines, &[(0, f.sym)]);
    }
}

/// A file's name as the PDB has it, as LLVM writes it: joined to
/// `dir` when relative; with backslashes, and without `.` and `..`
/// components, when a Windows path.
fn full_path(dir: &str, name: &str) -> String {
    let windows_abs = |p: &str| p.starts_with(['\\', '/']) || p.as_bytes().get(1) == Some(&b':');
    if name.starts_with('/') || (dir.starts_with('/') && !windows_abs(name)) {
        // A Unix path, as it is, with one separator: the directory may
        // already end with '/' (as LLVM's getFullFilepath joins it).
        let sep = if dir.ends_with('/') { "" } else { "/" };
        return if name.starts_with('/') || dir.is_empty() { name.to_string() } else { format!("{dir}{sep}{name}") };
    }
    let path = if windows_abs(name) || dir.is_empty() { name.to_string() } else { format!("{dir}\\{name}") };
    let path = path.replace('/', "\\");
    // Keep a leading `\\` (a network path).
    let (lead, rest) = match path.strip_prefix("\\\\") {
        Some(rest) => ("\\\\", rest),
        None => ("", &path[..]),
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in rest.split('\\') {
        match part {
            "." => {}
            "" if !parts.is_empty() => {}
            ".." if parts.last().is_some_and(|p| !p.is_empty() && *p != "..") => {
                // Nothing is above a drive or UNC share root.
                let drive_root = parts.last().unwrap().ends_with(':');
                let unc_root = !lead.is_empty() && parts.len() <= 2;
                if !drive_root && !unc_root {
                    parts.pop();
                }
            }
            _ => parts.push(part),
        }
    }
    format!("{lead}{}", parts.join("\\"))
}

/// Writes the CodeView sections of `funcs` (in function order). Returns,
/// per function, the `.debug$S` of its own when it is in a COMDAT.
pub(crate) fn emit(obj: &mut Object<'_>, dbg: &DebugInfo, funcs: &[CvFunc<'_>], amd64: bool) -> Result<Vec<Option<SectionId>>, ObjectError> {
    // Types: `void ()`, then one function id per name.
    let mut types = Vec::new();
    u32le(&mut types, CV_SIGNATURE_C13);
    let mut arglist = Vec::new();
    u32le(&mut arglist, 0);
    type_record(&mut types, LF_ARGLIST, &arglist);
    let mut procedure = Vec::new();
    u32le(&mut procedure, T_VOID);
    procedure.push(0); // near C
    procedure.push(0); // attributes
    u16le(&mut procedure, 0); // parameters
    u32le(&mut procedure, FIRST_TYPE);
    type_record(&mut types, LF_PROCEDURE, &procedure);
    let mut ids: rustc_hash::FxHashMap<&str, u32> = rustc_hash::FxHashMap::default();
    let mut type_of = Vec::with_capacity(funcs.len());
    for f in funcs {
        let name = truncate_name(&f.func.name);
        let next = FIRST_TYPE + 2 + ids.len() as u32;
        type_of.push(*ids.entry(name).or_insert_with(|| {
            let mut body = Vec::with_capacity(9 + name.len());
            u32le(&mut body, 0); // scope
            u32le(&mut body, FIRST_TYPE + 1);
            cstr(&mut body, name);
            type_record(&mut types, LF_FUNC_ID, &body);
            next
        }));
    }

    let files = dbg.files.len() as u32;
    let main = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
    let mut head = DebugS::new();
    let mut syms = Vec::new();
    let mut objname = Vec::new();
    u32le(&mut objname, 0); // signature
    cstr(&mut objname, "");
    symbol(&mut syms, S_OBJNAME, &objname);
    let mut compile = Vec::new();
    u32le(&mut compile, LANGUAGE_RUST);
    u16le(&mut compile, if amd64 { MACHINE_X64 } else { MACHINE_ARM64 });
    for _ in 0..8 {
        u16le(&mut compile, 0); // front and back end versions
    }
    cstr(&mut compile, truncate_name(&dbg.producer));
    symbol(&mut syms, S_COMPILE3, &compile);
    head.subsection(DEBUG_S_SYMBOLS, &syms, &[]);

    let mut own = Vec::with_capacity(funcs.len());
    for (f, &type_index) in funcs.iter().zip(&type_of) {
        if f.comdat {
            let sec = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
            // A COMDAT's sections each need a symbol.
            obj.section_symbol(sec);
            let mut s = DebugS::new();
            function(&mut s, f, type_index, files);
            s.write(obj, sec, amd64)?;
            own.push(Some(sec));
        } else {
            function(&mut head, f, type_index, files);
            own.push(None);
        }
    }

    // The files, in order: a line table names file `k` by the offset of
    // its checksum entry, `k * FILE_ENTRY`.
    let mut strings = vec![0];
    let mut checksums = Vec::with_capacity(dbg.files.len() * FILE_ENTRY as usize);
    for name in &dbg.files {
        u32le(&mut checksums, strings.len() as u32);
        checksums.extend_from_slice(&[0, 0]); // no checksum
        u16le(&mut checksums, 0); // padding
        cstr(&mut strings, &full_path(&dbg.comp_dir, name));
    }
    head.subsection(DEBUG_S_STRINGTABLE, &strings, &[]);
    // MSVC's linker drops the whole object's debug info (LNK4209) when
    // the checksum table is empty.
    if !checksums.is_empty() {
        head.subsection(DEBUG_S_FILECHKSMS, &checksums, &[]);
    }
    head.write(obj, main, amd64)?;
    let tsec = obj.add_section(Vec::new(), b".debug$T".to_vec(), SectionKind::Debug);
    obj.append_section_data(tsec, &types, 4);
    Ok(own)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_full_windows_paths() {
        let dir = r"D:\work\app";
        assert_eq!(full_path(dir, r"src\main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, "src/lib/../main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, r".\src\.\main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, r"C:\rust\library\core\src\fmt\mod.rs"), r"C:\rust\library\core\src\fmt\mod.rs");
        assert_eq!(full_path(dir, "C:/rust//core/src/hint.rs"), r"C:\rust\core\src\hint.rs");
        assert_eq!(full_path(dir, r"\\server\share\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\share\..\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\share\dir\..\..\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\..\x.rs"), r"\\server\x.rs");
        assert_eq!(full_path("", r"src\main.rs"), r"src\main.rs");
        assert_eq!(full_path(r"C:\", r"..\x.rs"), r"C:\x.rs");
        // Unix paths (a remapped prefix) are kept.
        assert_eq!(full_path("/rustc/abc", "library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
        assert_eq!(full_path(dir, "/rustc/abc/library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
        // A Unix directory ending with '/' is not given a second separator
        // ("//x" is a network path on Windows).
        assert_eq!(full_path("/", "src/main.rs"), "/src/main.rs");
        assert_eq!(full_path("/rustc/abc/", "library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
    }

    #[test]
    fn line_tables_keep_the_last_row_of_an_offset() {
        use forge_ir::pack_loc;
        let func = DebugFunc { func: forge_ir::FuncId::new(0), name: "f".into(), linkage_name: String::new(), file: 0, line: 10 };
        let rows = [
            (0, pack_loc(0, 11, 5)), // replaces the function's own line
            (4, pack_loc(0, 11, 9)), // the same line
            (6, pack_loc(0, 0, 0)),  // no line
            (8, pack_loc(1, 3, 1)),  // another file
            (8, pack_loc(1, 4, 1)),  // the same offset
            (12, pack_loc(9, 7, 1)), // no such file
            (14, pack_loc(0, 12, 1)),
            (40, pack_loc(0, 13, 1)), // past the end
        ];
        let t = lines(&func, &rows, 20, 2);
        let words: Vec<u32> = t.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(
            words,
            [
                0, 0, 20, // offset, section and flags, size
                0, 1, 20, 0, 11, // file 0: offset 0, line 11
                8, 1, 20, 8, 4, // file 1: offset 8, line 4
                0, 1, 20, 14, 12, // file 0: offset 14, line 12
            ]
        );
        assert!(lines(&DebugFunc { line: 0, ..func }, &[], 20, 2).is_empty());
    }

    #[test]
    fn truncate_name_respects_utf8_boundaries() {
        assert_eq!(truncate_name("short"), "short");

        let exact = "a".repeat(MAX_RECORD_NAME);
        assert_eq!(truncate_name(&exact), exact);

        let long_ascii = "a".repeat(70_000);
        assert_eq!(truncate_name(&long_ascii).len(), MAX_RECORD_NAME);

        // 2-byte ('é'), 3-byte ('€'), and 4-byte ('🦀') chars straddling MAX_RECORD_NAME.
        for (ch, back) in [('é', 1), ('€', 2), ('🦀', 3)] {
            let prefix = "x".repeat(MAX_RECORD_NAME - back);
            let s = format!("{prefix}{ch}tail");
            assert!(!s.is_char_boundary(MAX_RECORD_NAME));
            let t = truncate_name(&s);
            assert_eq!(t, prefix);
            assert!(t.len() <= MAX_RECORD_NAME);
        }
    }

    #[test]
    #[should_panic(expected = "CodeView record exceeds u16 length limit")]
    fn symbol_rejects_oversized_record() {
        let mut out = Vec::new();
        symbol(&mut out, S_GPROC32_ID, &vec![0u8; 0x10000]);
    }

    #[test]
    #[should_panic(expected = "CodeView record exceeds u16 length limit")]
    fn type_record_rejects_oversized_record() {
        let mut out = Vec::new();
        type_record(&mut out, LF_FUNC_ID, &vec![0u8; 0x10000]);
    }
}
