//! Sections and symbols of ELF (32/64-bit), Mach-O (64-bit), PE/COFF and
//! WebAssembly files (modules, and the components of `wasm32-wasip2`), read
//! directly: what `forge size` measures.

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Code,
    ReadOnly,
    Data,
    Bss,
    Debug,
    Other,
}

impl SectionKind {
    pub fn name(self) -> &'static str {
        match self {
            SectionKind::Code => "code",
            SectionKind::ReadOnly => "rodata",
            SectionKind::Data => "data",
            SectionKind::Bss => "bss",
            SectionKind::Debug => "debug",
            SectionKind::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub size: u64,
    pub kind: SectionKind,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    /// The name as stored (mangled).
    pub name: String,
    pub size: u64,
    /// Index into [`Binary::sections`].
    pub section: usize,
}

#[derive(Debug, Clone)]
pub struct Binary {
    /// `ELF 64-bit`, `Mach-O 64-bit`, `PE32+`, `COFF`, `WebAssembly`,
    /// `WebAssembly component`...
    pub format: String,
    pub arch: String,
    pub file_size: u64,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
    /// Why there are no symbols, when there are none.
    pub note: Option<String>,
}

pub fn parse(data: &[u8]) -> Result<Binary, String> {
    let mut bin = if data.starts_with(b"\x7fELF") {
        elf(data)
    } else if data.starts_with(b"\0asm") {
        if wasm_layer(data) == Some(0) { wasm(data) } else { wasm_component(data) }
    } else if data.starts_with(b"MZ") {
        pe(data)
    } else if data.len() >= 4 && matches!(u32::from_le_bytes(data[..4].try_into().unwrap()), 0xfeed_facf | 0xfeed_face) {
        macho(data)
    } else if data.len() >= 4 && matches!(u32::from_be_bytes(data[..4].try_into().unwrap()), 0xcafe_babe | 0xcafe_babf) {
        fat_macho(data)
    } else if is_bigobj(data) || data.len() >= 20 && coff_machine(u16::from_le_bytes([data[0], data[1]])).is_some() {
        coff(data, 0, false, "COFF object")
    } else {
        Err("not an ELF, Mach-O, PE/COFF or WebAssembly file".to_string())
    }?;
    bin.file_size = data.len() as u64;
    if bin.symbols.is_empty() && bin.note.is_none() {
        bin.note = Some("no symbol table (stripped?)".into());
    }
    Ok(bin)
}

fn out_of_range() -> String {
    "offset out of range (malformed file)".to_string()
}

/// `a + b`, or an error: offsets and sizes come from the file.
fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(out_of_range)
}

/// `a * b`, or an error.
fn mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b).ok_or_else(out_of_range)
}

/// Bounds-checked little/big-endian reads.
#[derive(Clone, Copy)]
struct Reader<'a> {
    d: &'a [u8],
    be: bool,
}

impl<'a> Reader<'a> {
    fn bytes(&self, off: u64, len: u64) -> Result<&'a [u8], String> {
        let end = add(off, len)?;
        let range = usize::try_from(off).ok().zip(usize::try_from(end).ok());
        range
            .and_then(|(s, e)| self.d.get(s..e))
            .ok_or_else(|| format!("truncated file (needs {end} bytes, has {})", self.d.len()))
    }
    /// The `len` bytes at `off`, as a reader of their own: what is read
    /// through it stays within them.
    fn sub(&self, off: u64, len: u64) -> Result<Reader<'a>, String> {
        Ok(Reader { d: self.bytes(off, len)?, be: self.be })
    }
    fn u8(&self, off: u64) -> Result<u8, String> {
        Ok(self.bytes(off, 1)?[0])
    }
    fn u16(&self, off: u64) -> Result<u16, String> {
        let b: [u8; 2] = self.bytes(off, 2)?.try_into().unwrap();
        Ok(if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    fn u32(&self, off: u64) -> Result<u32, String> {
        let b: [u8; 4] = self.bytes(off, 4)?.try_into().unwrap();
        Ok(if self.be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }
    fn u64(&self, off: u64) -> Result<u64, String> {
        let b: [u8; 8] = self.bytes(off, 8)?.try_into().unwrap();
        Ok(if self.be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    }
    /// A string table of `len` bytes at `off`; empty when it is not in the
    /// file (its names are then empty, as with no table).
    fn strtab(&self, off: u64, len: u64) -> StrTab<'a> {
        StrTab(self.bytes(off, len).unwrap_or_default())
    }
}

/// A string table: a name is read within it, never past its end.
#[derive(Clone, Copy, Default)]
struct StrTab<'a>(&'a [u8]);

impl<'a> StrTab<'a> {
    /// The NUL-terminated string at `off` (empty when out of range; cut at
    /// the table's end).
    fn get(&self, off: u64) -> Cow<'a, str> {
        let Some(rest) = usize::try_from(off).ok().and_then(|o| self.0.get(o..)) else { return Cow::Borrowed("") };
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end])
    }
}

/// Symbols without a size of their own: each extends to the next symbol of
/// its section, or to the section's end. Aliases (same address) keep one
/// entry. A symbol outside its section (a Mach-O executable's
/// `__mh_execute_header` sits at the image base, before `__text`) is not in
/// it and gets no size.
fn sizes_from_addresses(mut syms: Vec<(String, u64, usize)>, section_range: impl Fn(usize) -> Option<(u64, u64)>) -> Vec<Symbol> {
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    syms.retain(|s| section_range(s.2).is_some_and(|(start, end)| (start..end).contains(&s.1)));
    let mut out = Vec::with_capacity(syms.len());
    for i in 0..syms.len() {
        let (name, addr, sec) = &syms[i];
        let end = match syms.get(i + 1) {
            Some(next) if next.2 == *sec => next.1,
            _ => match section_range(*sec) {
                Some((_, e)) => e,
                None => continue,
            },
        };
        if end > *addr {
            out.push(Symbol { name: name.clone(), size: end - addr, section: *sec });
        }
    }
    out
}

/// Among aliases, the Rust name first, then any named one.
fn prefer(name: &str) -> u8 {
    if name.starts_with("_ZN") || name.starts_with("__ZN") || name.starts_with("_R") || name.starts_with("__R") {
        0
    } else if name.starts_with("ltmp") || name.starts_with(".L") || name.starts_with("l_") {
        2
    } else {
        1
    }
}

/// Symbols with a size of their own: aliases (same section and address)
/// keep one entry.
fn dedup_sized(mut syms: Vec<(String, u64, usize, u64)>) -> Vec<Symbol> {
    syms.retain(|s| s.3 > 0);
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    syms.into_iter().map(|(name, _, section, size)| Symbol { name, size, section }).collect()
}

// ------------------------------------------------------------------- ELF

fn elf_machine(m: u16) -> String {
    match m {
        3 => "x86".into(),
        8 => "mips".into(),
        20 => "powerpc".into(),
        21 => "powerpc64".into(),
        40 => "arm".into(),
        62 => "x86_64".into(),
        183 => "aarch64".into(),
        243 => "riscv".into(),
        258 => "loongarch".into(),
        m => format!("machine {m}"),
    }
}

fn elf(data: &[u8]) -> Result<Binary, String> {
    // SHT_SYMTAB_SHNDX: the extended section indexes of a symbol table.
    const SHT_SYMTAB_SHNDX: u32 = 18;
    let class = *data.get(4).ok_or("truncated ELF header")?;
    let be = match data.get(5) {
        Some(1) => false,
        Some(2) => true,
        _ => return Err("ELF: unknown byte order".into()),
    };
    let r = Reader { d: data, be };
    let is64 = match class {
        1 => false,
        2 => true,
        _ => return Err("ELF: unknown class".into()),
    };
    let machine = r.u16(18)?;
    let (shoff, shentsize, mut shnum, mut shstrndx) = if is64 {
        (r.u64(0x28)?, r.u16(0x3a)? as u64, r.u16(0x3c)? as u64, r.u16(0x3e)? as u64)
    } else {
        (r.u32(0x20)? as u64, r.u16(0x2e)? as u64, r.u16(0x30)? as u64, r.u16(0x32)? as u64)
    };
    if shoff == 0 {
        return Err("ELF: no section headers".into());
    }
    // The fields read below end at 0x40 (64-bit) or 0x28 (32-bit).
    if shentsize < if is64 { 0x40 } else { 0x28 } {
        return Err("ELF: bad section header size".into());
    }
    struct Sh {
        name: u32,
        ty: u32,
        flags: u64,
        offset: u64,
        size: u64,
        link: u32,
        entsize: u64,
    }
    let sh = |i: u64| -> Result<Sh, String> {
        let h = r.sub(add(shoff, mul(i, shentsize)?)?, shentsize)?;
        Ok(if is64 {
            Sh { name: h.u32(0)?, ty: h.u32(4)?, flags: h.u64(8)?, offset: h.u64(0x18)?, size: h.u64(0x20)?, link: h.u32(0x28)?, entsize: h.u64(0x38)? }
        } else {
            Sh {
                name: h.u32(0)?,
                ty: h.u32(4)?,
                flags: h.u32(8)? as u64,
                offset: h.u32(0x10)? as u64,
                size: h.u32(0x14)? as u64,
                link: h.u32(0x18)?,
                entsize: h.u32(0x24)? as u64,
            }
        })
    };
    // Extended numbering: the real counts are in section header 0.
    if shnum == 0 {
        shnum = sh(0)?.size;
    }
    if shstrndx == 0xffff {
        shstrndx = sh(0)?.link as u64;
    }
    if shnum > 1 << 20 {
        return Err("ELF: too many sections".into());
    }
    let headers: Vec<Sh> = (0..shnum).map(sh).collect::<Result<_, _>>()?;
    let table_of = |i: u64| usize::try_from(i).ok().and_then(|i| headers.get(i)).map_or_else(StrTab::default, |h| r.strtab(h.offset, h.size));
    let shstrtab = table_of(shstrndx);
    // Section indexes (ELF's) → ours; SHT_NULL is skipped.
    let mut map = vec![usize::MAX; headers.len()];
    let mut sections = Vec::new();
    for (i, h) in headers.iter().enumerate() {
        if h.ty == 0 {
            continue;
        }
        let name = shstrtab.get(h.name as u64).into_owned();
        const SHF_WRITE: u64 = 1;
        const SHF_ALLOC: u64 = 2;
        const SHF_EXECINSTR: u64 = 4;
        let kind = if name.starts_with(".debug") || name.starts_with(".zdebug") {
            SectionKind::Debug
        } else if h.ty == 8 {
            SectionKind::Bss
        } else if h.flags & SHF_EXECINSTR != 0 {
            SectionKind::Code
        } else if h.flags & SHF_ALLOC != 0 && h.flags & SHF_WRITE != 0 {
            SectionKind::Data
        } else if h.flags & SHF_ALLOC != 0 {
            SectionKind::ReadOnly
        } else {
            SectionKind::Other
        };
        map[i] = sections.len();
        sections.push(Section { name, size: h.size, kind });
    }
    // The full symbol table, or the dynamic one of a stripped file.
    let symtab = headers.iter().position(|h| h.ty == 2).or_else(|| headers.iter().position(|h| h.ty == 11));
    let mut syms = Vec::new();
    if let Some(sti) = symtab {
        let st = &headers[sti];
        let strtab = table_of(st.link as u64);
        let min = if is64 { 24 } else { 16 };
        let ent = if st.entsize != 0 { st.entsize } else { min };
        if ent < min {
            return Err("ELF: bad symbol size".into());
        }
        let table = r.sub(st.offset, st.size)?;
        // SHN_XINDEX: a symbol whose section index is 0xffff has the real one,
        // a u32 per symbol in symbol order, in the SHT_SYMTAB_SHNDX section
        // linked to this table (`.symtab_shndx` or `.dynsym_shndx`). Without
        // it (or past its end) such a symbol names no section we can place
        // it in, and is dropped.
        let xindex = headers
            .iter()
            .find(|h| h.ty == SHT_SYMTAB_SHNDX && h.link as usize == sti)
            .and_then(|x| r.sub(x.offset, x.size).ok());
        for i in 1..st.size / ent {
            let e = table.sub(mul(i, ent)?, ent)?;
            let (name, info, shndx, value, size) = if is64 {
                (e.u32(0)?, e.u8(4)?, e.u16(6)? as u64, e.u64(8)?, e.u64(16)?)
            } else {
                (e.u32(0)?, e.u8(12)?, e.u16(14)? as u64, e.u32(4)? as u64, e.u32(8)? as u64)
            };
            let shndx = match shndx {
                // The real index. It is 0xff00 or more when it did not fit
                // in `st_shndx`: the reserved values are only reserved there.
                0xffff => match xindex.and_then(|x| x.u32(mul(i, 4).ok()?).ok()) {
                    Some(n) => u64::from(n),
                    None => continue,
                },
                // Absolute, common or processor-specific.
                0xff00.. => continue,
                n => n,
            };
            // Undefined.
            if shndx == 0 {
                continue;
            }
            let ty = info & 0xf;
            // Functions, objects and TLS objects defined in a section.
            // STT_GNU_IFUNC (10, the first OS-specific type, STT_LOOS) is a
            // function too: glibc's indirect functions (`memcpy`, `strlen`,
            // ...) are IFUNCs.
            if !matches!(ty, 1 | 2 | 6 | 10) {
                continue;
            }
            let Some(&sec) = map.get(shndx as usize).filter(|&&s| s != usize::MAX) else { continue };
            let name = strtab.get(name as u64);
            if name.is_empty() {
                continue;
            }
            syms.push((name.into_owned(), value, sec, size));
        }
    }
    Ok(Binary {
        format: format!("ELF {}-bit {}", if is64 { 64 } else { 32 }, if be { "MSB" } else { "LSB" }),
        arch: elf_machine(machine),
        file_size: 0,
        sections,
        symbols: dedup_sized(syms),
        note: None,
    })
}

// ---------------------------------------------------------------- Mach-O

fn macho_cpu(cpu: u32) -> String {
    match cpu {
        0x0100_000c => "arm64".into(),
        0x0200_000c => "arm64_32".into(),
        0x0100_0007 => "x86_64".into(),
        7 => "i386".into(),
        12 => "arm".into(),
        c => format!("cpu {c:#x}"),
    }
}

fn fat_macho(data: &[u8]) -> Result<Binary, String> {
    let r = Reader { d: data, be: true };
    let wide = r.u32(0)? == 0xcafe_babf;
    let n = r.u32(4)?;
    let entry = if wide { 32 } else { 20 };
    // The slice of this machine's architecture, or the first.
    let host: u32 = if cfg!(target_arch = "aarch64") { 0x0100_000c } else { 0x0100_0007 };
    let mut chosen = None;
    for i in 0..n.min(64) as u64 {
        let a = r.sub(8 + i * entry, entry)?;
        let cpu = a.u32(0)?;
        let (offset, size) = if wide { (a.u64(8)?, a.u64(16)?) } else { (a.u32(8)? as u64, a.u32(12)? as u64) };
        if chosen.is_none() || cpu == host {
            chosen = Some((offset, size));
        }
    }
    let (off, size) = chosen.ok_or("universal binary without architectures")?;
    // The architecture's slice only: what it says is relative to its start,
    // and nothing in it may point past its end.
    let mut bin = macho(r.bytes(off, size)?)?;
    bin.format = "Mach-O universal (64-bit slice)".into();
    Ok(bin)
}

fn macho(data: &[u8]) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let magic = r.u32(0)?;
    if magic == 0xfeed_face {
        return Err("32-bit Mach-O files are not supported".into());
    }
    if magic != 0xfeed_facf {
        return Err("Mach-O: bad magic".into());
    }
    let cpu = r.u32(4)?;
    let filetype = r.u32(12)?;
    let ncmds = r.u32(16)?;
    let sizeofcmds = r.u32(20)? as u64;
    // Every load command lies within `sizeofcmds`, each within its `cmdsize`.
    let cmds = r.sub(32, sizeofcmds)?;
    let mut off = 0u64;
    let mut sections: Vec<Section> = Vec::new();
    let mut sect_range: Vec<(u64, u64)> = Vec::new();
    let mut symtab = None;
    let mut linkedit = None;
    for _ in 0..ncmds {
        let cmd = cmds.u32(off)?;
        let size = cmds.u32(add(off, 4)?)? as u64;
        if size < 8 {
            return Err("Mach-O: bad load command".into());
        }
        let c = cmds.sub(off, size)?;
        match cmd {
            0x19 => {
                let segname = String::from_utf8_lossy(c.bytes(8, 16)?).trim_end_matches('\0').to_string();
                let nsects = c.u32(64)? as u64;
                if segname == "__LINKEDIT" {
                    linkedit = Some(c.u64(48)?);
                }
                for s in 0..nsects {
                    let sc = c.sub(add(72, mul(s, 80)?)?, 80)?;
                    let sect = String::from_utf8_lossy(sc.bytes(0, 16)?).trim_end_matches('\0').to_string();
                    let seg = String::from_utf8_lossy(sc.bytes(16, 16)?).trim_end_matches('\0').to_string();
                    let addr = sc.u64(32)?;
                    let size = sc.u64(40)?;
                    let flags = sc.u32(64)?;
                    let kind = if seg == "__DWARF" {
                        SectionKind::Debug
                    } else if matches!(flags & 0xff, 0x1 | 0xc | 0x12) {
                        SectionKind::Bss
                    } else if flags & 0x8000_0400 != 0 {
                        SectionKind::Code
                    } else if seg.starts_with("__DATA") {
                        SectionKind::Data
                    } else if seg == "__TEXT" || seg.is_empty() && sect.starts_with("__const") {
                        SectionKind::ReadOnly
                    } else {
                        SectionKind::Other
                    };
                    // Objects (MH_OBJECT) put every section in one unnamed segment.
                    let name = if seg.is_empty() { sect } else { format!("{seg},{sect}") };
                    sections.push(Section { name, size, kind });
                    sect_range.push((addr, addr.saturating_add(size)));
                }
            }
            0x2 => symtab = Some((c.u32(8)? as u64, c.u32(12)? as u64, c.u32(16)? as u64, c.u32(20)? as u64)),
            _ => {}
        }
        off = add(off, size)?;
    }
    if let Some(size) = linkedit.filter(|&s| s > 0) {
        // Not a section, but often a large part of an executable.
        sections.push(Section { name: "__LINKEDIT".into(), size, kind: SectionKind::Other });
    }
    let mut syms = Vec::new();
    if let Some((symoff, nsyms, stroff, strsize)) = symtab {
        let table = r.sub(symoff, mul(nsyms, 16)?)?;
        let strtab = r.strtab(stroff, strsize);
        for i in 0..nsyms {
            let e = table.sub(i * 16, 16)?;
            let strx = e.u32(0)? as u64;
            let ty = e.u8(4)?;
            let sect = e.u8(5)? as usize;
            let value = e.u64(8)?;
            // Defined in a section (N_SECT), not a debugging (stab) entry.
            if ty & 0xe0 != 0 || ty & 0x0e != 0x0e || sect == 0 || sect > sect_range.len() {
                continue;
            }
            let name = strtab.get(strx);
            if name.is_empty() {
                continue;
            }
            syms.push((name.into_owned(), value, sect - 1));
        }
    }
    let symbols = sizes_from_addresses(syms, |s| sect_range.get(s).copied());
    let kind = match filetype {
        1 => "object",
        2 => "executable",
        6 => "dylib",
        8 => "bundle",
        _ => "file",
    };
    Ok(Binary { format: format!("Mach-O 64-bit {kind}"), arch: macho_cpu(cpu), file_size: 0, sections, symbols, note: None })
}

// --------------------------------------------------------------- PE/COFF

fn coff_machine(m: u16) -> Option<&'static str> {
    Some(match m {
        0x8664 => "x86_64",
        0x14c => "x86",
        0xaa64 => "aarch64",
        0x1c4 => "arm",
        _ => return None,
    })
}

/// `ANON_OBJECT_HEADER_BIGOBJ` (bigobj): what MSVC and LLVM write past
/// 65279 sections. It stands in for the COFF header, with 32-bit section
/// counts and section numbers and 20-byte symbol entries.
fn is_bigobj(data: &[u8]) -> bool {
    const MAGIC: [u8; 16] = [0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc, 0xb8];
    data.len() >= 56 && data[..4] == [0, 0, 0xff, 0xff] && u16::from_le_bytes([data[4], data[5]]) >= 2 && data[12..28] == MAGIC
}

fn pe(data: &[u8]) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let lfanew = r.u32(0x3c)? as u64;
    if r.bytes(lfanew, 4)? != b"PE\0\0" {
        return Err("PE: missing signature".into());
    }
    let magic = r.u16(lfanew + 24)?;
    let format = if magic == 0x20b { "PE32+" } else { "PE32" };
    coff(data, lfanew + 4, true, format)
}

fn coff(data: &[u8], hdr: u64, image: bool, format: &str) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    // bigobj replaces the COFF header (see `is_bigobj`).
    let big = !image && is_bigobj(data);
    let machine = if big { r.u16(6)? } else { r.u16(hdr)? };
    let nsections = if big { r.u32(44)? as u64 } else { r.u16(hdr + 2)? as u64 };
    let symptr = if big { r.u32(48)? as u64 } else { r.u32(hdr + 8)? as u64 };
    let nsyms = if big { r.u32(52)? as u64 } else { r.u32(hdr + 12)? as u64 };
    let opt_size = if big { 0 } else { r.u16(hdr + 16)? as u64 };
    let sym_size = if big { 20 } else { 18 };
    // The string table follows the symbols; its size (first 4 bytes)
    // counts itself. No symbols, no table.
    let strtab = if symptr == 0 {
        StrTab::default()
    } else {
        let at = add(symptr, mul(nsyms, sym_size)?)?;
        r.u32(at).map_or_else(|_| StrTab::default(), |size| r.strtab(at, size as u64))
    };
    let long_name = |off: u64| strtab.get(off).into_owned();
    let mut sections = Vec::new();
    let mut ends = Vec::new();
    let table = if big { 56 } else { add(hdr + 20, opt_size)? };
    for i in 0..nsections {
        let sh = r.sub(add(table, i * 40)?, 40)?;
        let raw = sh.bytes(0, 8)?;
        let short = String::from_utf8_lossy(raw).trim_end_matches('\0').to_string();
        let name = match short.strip_prefix('/').and_then(|n| n.parse::<u64>().ok()) {
            Some(off) if symptr != 0 => long_name(off),
            _ => short,
        };
        let vsize = sh.u32(8)? as u64;
        let raw_size = sh.u32(16)? as u64;
        let flags = sh.u32(36)?;
        let size = if image && vsize != 0 { vsize } else { raw_size };
        let kind = if name.starts_with(".debug") {
            SectionKind::Debug
        } else if flags & 0x0000_0800 != 0 || flags & 0x0000_0200 != 0 {
            // LNK_REMOVE / LNK_INFO: directives, not loaded.
            SectionKind::Other
        } else if flags & 0x80 != 0 && raw_size == 0 || name == ".bss" {
            SectionKind::Bss
        } else if flags & 0x20 != 0 || flags & 0x2000_0000 != 0 {
            SectionKind::Code
        } else if flags & 0x8000_0000 != 0 {
            SectionKind::Data
        } else if flags & 0x4000_0000 != 0 {
            SectionKind::ReadOnly
        } else {
            SectionKind::Other
        };
        sections.push(Section { name, size, kind });
        ends.push(size);
    }
    let mut syms = Vec::new();
    let mut i = 0;
    while symptr != 0 && i < nsyms {
        let e = r.sub(add(symptr, i * sym_size)?, sym_size)?;
        let raw = e.bytes(0, 8)?;
        let name = if raw[..4] == [0, 0, 0, 0] {
            long_name(u32::from_le_bytes(raw[4..8].try_into().unwrap()) as u64)
        } else {
            String::from_utf8_lossy(raw).trim_end_matches('\0').to_string()
        };
        let value = e.u32(8)? as u64;
        let (secnum, class, aux) = if big {
            (e.u32(12)? as i32 as i64, e.u8(18)?, e.u8(19)? as u64)
        } else {
            (e.u16(12)? as i16 as i64, e.u8(16)?, e.u8(17)? as u64)
        };
        i += 1 + aux;
        // External (2) or static (3) symbols in a section; not the
        // section symbols themselves.
        if secnum <= 0 || !matches!(class, 2 | 3) || name.is_empty() {
            continue;
        }
        let sec = secnum as usize - 1;
        if sections.get(sec).is_none_or(|s| s.name == name || class == 3 && name.starts_with('.') || name.starts_with('$')) {
            continue;
        }
        syms.push((name, value, sec));
    }
    let note = (symptr == 0 && image).then(|| "no COFF symbol table (PE images keep their symbols in a PDB)".to_string());
    Ok(Binary {
        format: format.to_string(),
        arch: coff_machine(machine).map_or_else(|| format!("machine {machine:#x}"), str::to_string),
        file_size: 0,
        sections,
        symbols: sizes_from_addresses(syms, |s| ends.get(s).map(|&end| (0, end))),
        note,
    })
}

// ----------------------------------------------------------- WebAssembly

struct Leb<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Leb<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        let b = *self.d.get(self.pos).ok_or("wasm: truncated")?;
        self.pos += 1;
        Ok(b)
    }
    fn uleb(&mut self) -> Result<u64, String> {
        let mut x = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                x |= ((b & 0x7f) as u64) << shift;
            }
            if b & 0x80 == 0 {
                return Ok(x);
            }
            shift += 7;
            if shift > 70 {
                return Err("wasm: bad LEB128".into());
            }
        }
    }
    fn bytes(&mut self, n: u64) -> Result<&'a [u8], String> {
        let end = usize::try_from(n).ok().and_then(|n| self.pos.checked_add(n)).filter(|&e| e <= self.d.len()).ok_or("wasm: truncated")?;
        let b = &self.d[self.pos..end];
        self.pos = end;
        Ok(b)
    }
    fn name(&mut self) -> Result<String, String> {
        let n = self.uleb()?;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
    fn limits(&mut self) -> Result<(), String> {
        let flags = self.u8()?;
        self.uleb()?;
        if flags & 1 != 0 {
            self.uleb()?;
        }
        Ok(())
    }
    /// A value or reference type: one byte, except `(ref null? ht)`, whose
    /// heap type follows as an s33.
    fn valtype(&mut self) -> Result<(), String> {
        if matches!(self.u8()?, 0x63 | 0x64) {
            self.uleb()?;
        }
        Ok(())
    }
}

fn wasm_section_name(id: u8) -> &'static str {
    match id {
        1 => "type",
        2 => "import",
        3 => "function",
        4 => "table",
        5 => "memory",
        6 => "global",
        7 => "export",
        8 => "start",
        9 => "element",
        10 => "code",
        11 => "data",
        12 => "datacount",
        13 => "tag",
        _ => "unknown",
    }
}

/// The layer of a WebAssembly binary, the last two bytes of its header:
/// `0` for a core module, `1` for a component. `None` without a whole
/// header.
fn wasm_layer(data: &[u8]) -> Option<u16> {
    data.get(6..8).map(|layer| u16::from_le_bytes([layer[0], layer[1]]))
}

/// The header of a core module: version 1, layer 0.
const WASM_MODULE_HEADER: &[u8; 8] = b"\0asm\x01\0\0\0";
/// The header of a component: version 0x0d, layer 1 (`wasm-component-ld`,
/// the linker of `wasm32-wasip2`).
const WASM_COMPONENT_HEADER: &[u8; 8] = b"\0asm\x0d\0\x01\0";
/// How many components may be nested in one another.
const WASM_COMPONENT_DEPTH: u32 = 64;

fn wasm_component_section_name(id: u8) -> Option<&'static str> {
    Some(match id {
        2 => "core instance",
        3 => "core type",
        5 => "instance",
        6 => "alias",
        7 => "type",
        8 => "canon",
        9 => "start",
        10 => "import",
        11 => "export",
        12 => "value",
        _ => return None,
    })
}

/// What a component holds: its own sections and the ones of the core
/// modules in it, each name once with the sizes added up, and the symbols
/// of every module.
#[derive(Default)]
struct WasmComponent {
    sections: Vec<Section>,
    by_name: std::collections::HashMap<String, usize>,
    symbols: Vec<Symbol>,
    modules: u64,
    /// The modules whose functions have no name.
    unnamed: u64,
}

impl WasmComponent {
    /// Adds `size` bytes to the section `name`; its index.
    fn add(&mut self, name: String, kind: SectionKind, size: u64) -> usize {
        let index = *self.by_name.entry(name).or_insert_with_key(|name| {
            self.sections.push(Section { name: name.clone(), size: 0, kind });
            self.sections.len() - 1
        });
        self.sections[index].size = self.sections[index].size.saturating_add(size);
        index
    }

    /// The sections of the component `data` (its header was checked), and
    /// of what is nested in it. Every byte after the header is counted
    /// once: a core module as its own sections plus `core module header`
    /// (the component section's id and length, and the module's header), a
    /// nested component likewise.
    fn read(&mut self, data: &[u8], depth: u32) -> Result<(), String> {
        let mut p = Leb { d: data, pos: 8 };
        while p.pos < data.len() {
            let start = p.pos;
            let id = p.u8()?;
            let len = p.uleb()?;
            let payload = p.bytes(len)?;
            let total = (p.pos - start) as u64;
            // What wraps a nested module or component: all but its sections.
            let wrapper = total - (payload.len() as u64).saturating_sub(8);
            match id {
                0 => {
                    let n = Leb { d: payload, pos: 0 }.name()?;
                    let kind = if n == "component-name" { SectionKind::Debug } else { SectionKind::Other };
                    self.add(format!("component custom {n}"), kind, total);
                }
                1 => {
                    let k = self.modules;
                    self.modules += 1;
                    if !payload.starts_with(WASM_MODULE_HEADER) {
                        return Err(format!("wasm: core module {k} of the component has no module header"));
                    }
                    let module = wasm_module(payload, &format!("module[{k}].")).map_err(|e| format!("{e} (core module {k} of the component)"))?;
                    self.unnamed += module.note.is_some() as u64;
                    self.add("core module header".into(), SectionKind::Other, wrapper);
                    let sections: Vec<usize> = module.sections.into_iter().map(|s| self.add(s.name, s.kind, s.size)).collect();
                    self.symbols.extend(module.symbols.into_iter().map(|s| Symbol { section: sections[s.section], ..s }));
                }
                4 => {
                    if !payload.starts_with(WASM_COMPONENT_HEADER) {
                        return Err("wasm: a nested component has no component header".into());
                    }
                    if depth >= WASM_COMPONENT_DEPTH {
                        return Err(format!("wasm: more than {WASM_COMPONENT_DEPTH} components nested in one another"));
                    }
                    self.add("component header".into(), SectionKind::Other, wrapper);
                    self.read(payload, depth + 1)?;
                }
                _ => {
                    let name = wasm_component_section_name(id).map_or_else(|| format!("component section {id}"), |name| format!("component {name}"));
                    self.add(name, SectionKind::Other, total);
                }
            }
        }
        Ok(())
    }
}

/// A WebAssembly component (`wasm32-wasip2`): sections of its own (types,
/// imports, exports, canonical functions...) around core modules, the
/// program and the adapters the linker adds, and nested components. The
/// code is in the core modules: each is read as a module of its own
/// ([`wasm_module`]).
fn wasm_component(data: &[u8]) -> Result<Binary, String> {
    if data.len() < 8 {
        return Err("wasm: truncated header".into());
    }
    if !data.starts_with(WASM_COMPONENT_HEADER) {
        let (version, layer) = (u16::from_le_bytes([data[4], data[5]]), u16::from_le_bytes([data[6], data[7]]));
        return Err(format!("wasm: unsupported version {version:#x} of layer {layer} (a component is version 0xd of layer 1)"));
    }
    let mut c = WasmComponent::default();
    c.read(data, 0)?;
    let note = if c.modules == 0 {
        Some("no core module in the component".to_string())
    } else {
        (c.unnamed > 0).then(|| format!("no `name` section in {} of {} core modules: their functions are numbered", c.unnamed, c.modules))
    };
    Ok(Binary { format: "WebAssembly component".into(), arch: "wasm32".into(), file_size: 0, sections: c.sections, symbols: c.symbols, note })
}

fn wasm(data: &[u8]) -> Result<Binary, String> {
    wasm_module(data, "")
}

/// A core module. `unnamed` starts the name of a function that has none
/// (`func[3]`): the module it is in, for the modules of a component.
fn wasm_module(data: &[u8], unnamed: &str) -> Result<Binary, String> {
    if data.len() < 8 {
        return Err("wasm: truncated header".into());
    }
    let mut p = Leb { d: data, pos: 8 };
    let mut sections = Vec::new();
    let mut imported_funcs = 0u64;
    // The size of each function body, in function order.
    let mut bodies: Vec<u64> = Vec::new();
    let mut code_section = None;
    let mut data_section = None;
    let mut segments = 0u64;
    let mut names: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let mut export_names: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let mut data_syms: Vec<(String, u64, u64)> = Vec::new();
    while p.pos < data.len() {
        let start = p.pos;
        let id = p.u8()?;
        let len = p.uleb()?;
        let payload = p.bytes(len)?;
        let total = (p.pos - start) as u64;
        let mut s = Leb { d: payload, pos: 0 };
        let (name, kind) = match id {
            0 => {
                let n = s.name()?;
                let kind = if n.starts_with(".debug") || n == "name" || n.starts_with("sourceMappingURL") {
                    SectionKind::Debug
                } else {
                    SectionKind::Other
                };
                match n.as_str() {
                    "name" => wasm_names(&mut s, &mut names).ok(),
                    "linking" => wasm_linking(&mut s, &mut names, &mut data_syms).ok(),
                    _ => None,
                };
                (format!("custom {n}"), kind)
            }
            2 => {
                for _ in 0..s.uleb()? {
                    s.name()?;
                    s.name()?;
                    match s.u8()? {
                        0 => {
                            s.uleb()?;
                            imported_funcs += 1;
                        }
                        1 => {
                            s.valtype()?;
                            s.limits()?;
                        }
                        2 => s.limits()?,
                        3 => {
                            s.valtype()?;
                            s.u8()?;
                        }
                        4 => {
                            s.u8()?;
                            s.uleb()?;
                        }
                        k => return Err(format!("wasm: unknown import kind {k}")),
                    }
                }
                ("import".into(), SectionKind::Other)
            }
            7 => {
                for _ in 0..s.uleb()? {
                    let n = s.name()?;
                    let kind = s.u8()?;
                    let idx = s.uleb()?;
                    if kind == 0 {
                        export_names.entry(idx).or_insert(n);
                    }
                }
                ("export".into(), SectionKind::Other)
            }
            10 => {
                code_section = Some(sections.len());
                for _ in 0..s.uleb()? {
                    // The body itself (locals and instructions), not the
                    // LEB128 that gives its length.
                    let size = s.uleb()?;
                    s.bytes(size)?;
                    bodies.push(size);
                }
                ("code".into(), SectionKind::Code)
            }
            11 => {
                // Only the number of segments is needed (the `linking`
                // section's data symbols name them by index); the segments
                // themselves, offset expressions included, are not decoded.
                data_section = Some(sections.len());
                segments = s.uleb()?;
                ("data".into(), SectionKind::Data)
            }
            1 | 3 | 4 | 5 | 6 | 8 | 9 | 12 | 13 => (wasm_section_name(id).into(), SectionKind::Other),
            _ => (format!("section {id}"), SectionKind::Other),
        };
        sections.push(Section { name, size: total, kind });
    }
    let mut symbols = Vec::new();
    if let Some(code) = code_section {
        for (i, size) in bodies.iter().enumerate() {
            let idx = imported_funcs + i as u64;
            let name = names.get(&idx).or_else(|| export_names.get(&idx)).cloned().unwrap_or_else(|| format!("{unnamed}func[{idx}]"));
            symbols.push(Symbol { name, size: *size, section: code });
        }
    }
    if let Some(data) = data_section {
        for (name, seg, size) in data_syms {
            if seg < segments && size > 0 {
                symbols.push(Symbol { name, size, section: data });
            }
        }
    }
    let note = (code_section.is_some() && names.is_empty() && export_names.is_empty())
        .then(|| "no `name` section: functions are numbered".to_string());
    Ok(Binary { format: "WebAssembly".into(), arch: "wasm32".into(), file_size: 0, sections, symbols, note })
}

/// The function names of a `name` custom section.
fn wasm_names(s: &mut Leb, names: &mut std::collections::HashMap<u64, String>) -> Result<(), String> {
    while s.pos < s.d.len() {
        let id = s.u8()?;
        let len = s.uleb()?;
        let sub = s.bytes(len)?;
        if id == 1 {
            let mut f = Leb { d: sub, pos: 0 };
            for _ in 0..f.uleb()? {
                let idx = f.uleb()?;
                let n = f.name()?;
                names.insert(idx, n);
            }
        }
    }
    Ok(())
}

/// The symbol table of a relocatable object's `linking` section: function
/// names, and the data symbols with their sizes.
fn wasm_linking(
    s: &mut Leb,
    names: &mut std::collections::HashMap<u64, String>,
    data_syms: &mut Vec<(String, u64, u64)>,
) -> Result<(), String> {
    const UNDEFINED: u64 = 0x10;
    const EXPLICIT_NAME: u64 = 0x40;
    s.uleb()?;
    while s.pos < s.d.len() {
        let ty = s.u8()?;
        let len = s.uleb()?;
        let sub = s.bytes(len)?;
        if ty != 8 {
            continue;
        }
        let mut t = Leb { d: sub, pos: 0 };
        for _ in 0..t.uleb()? {
            let kind = t.u8()?;
            let flags = t.uleb()?;
            match kind {
                0 | 2 | 4 | 5 => {
                    let idx = t.uleb()?;
                    if flags & UNDEFINED == 0 || flags & EXPLICIT_NAME != 0 {
                        let n = t.name()?;
                        if kind == 0 && flags & UNDEFINED == 0 {
                            names.entry(idx).or_insert(n);
                        }
                    }
                }
                1 => {
                    let n = t.name()?;
                    if flags & UNDEFINED == 0 {
                        if flags & 0x3 == 0x3 {
                            // Common (WASM_SYM_BINDING_COMMON): no segment,
                            // a size and a one-byte alignment.
                            t.uleb()?;
                            t.u8()?;
                        } else {
                            let seg = t.uleb()?;
                            t.uleb()?;
                            let size = t.uleb()?;
                            data_syms.push((n, seg, size));
                        }
                    }
                }
                3 => {
                    t.uleb()?;
                }
                k => return Err(format!("wasm: unknown symbol kind {k}")),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LEB128 of a section or body length.
    fn leb(mut n: usize) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    #[test]
    fn wasm_function_sizes_are_the_bodies_not_their_length_prefix() {
        // Two functions `() -> ()`, one empty and one of 128 nops, so that
        // the second body length takes two bytes of LEB128.
        let mut wasm = b"\0asm\x01\0\0\0".to_vec();
        wasm.extend_from_slice(&[1, 4, 1, 0x60, 0, 0]); // type: 1 type, () -> ()
        wasm.extend_from_slice(&[3, 3, 2, 0, 0]); // function: 2 functions of type 0
        let body = |nops: usize| {
            let mut b = vec![0u8]; // no locals
            b.extend(std::iter::repeat_n(0x01, nops)); // nop
            b.push(0x0b); // end
            b
        };
        let bodies = [body(0), body(128)];
        let mut code = vec![bodies.len() as u8];
        for b in &bodies {
            code.extend_from_slice(&leb(b.len()));
            code.extend_from_slice(b);
        }
        wasm.push(10); // code section
        wasm.extend_from_slice(&leb(code.len()));
        wasm.extend_from_slice(&code);
        let bin = parse(&wasm).unwrap();
        let sizes: Vec<u64> = bin.symbols.iter().map(|s| s.size).collect();
        assert_eq!(sizes, [2, 130]);
        assert_eq!(bin.sections.last().unwrap().kind, SectionKind::Code);
    }

    #[test]
    fn wasm_imports_of_a_reference_type_are_read_whole() {
        // A global and a table of `(ref null 0)`: 0x63 is followed by the
        // heap type, an s33. Read as one byte, it becomes the next import.
        let mut w = b"\0asm\x01\0\0\0".to_vec();
        w.extend_from_slice(&[1, 4, 1, 0x60, 0, 0]); // type: 1 type, () -> ()
        let imports: [&[u8]; 3] = [
            &[3, b'e', b'n', b'v', 1, b'g', 3, 0x63, 0, 0], // global (ref null 0), immutable
            &[3, b'e', b'n', b'v', 1, b't', 1, 0x63, 0, 0, 1], // table (ref null 0), min 1
            &[3, b'e', b'n', b'v', 1, b'f', 0, 0], // function, type 0
        ];
        let mut import = vec![imports.len() as u8];
        for i in imports {
            import.extend_from_slice(i);
        }
        w.push(2); // import section
        w.extend_from_slice(&leb(import.len()));
        w.extend_from_slice(&import);
        w.extend_from_slice(&[3, 2, 1, 0]); // function: 1 function of type 0
        w.extend_from_slice(&[10, 4, 1, 2, 0, 0x0b]); // code: 1 body (no locals, end)
        // name: the defined function (index 1) is "named"
        let mut name = vec![4];
        name.extend_from_slice(b"name");
        name.push(1); // subsection: function names
        let mut sub = vec![1, 1, 5];
        sub.extend_from_slice(b"named");
        name.extend_from_slice(&leb(sub.len()));
        name.extend_from_slice(&sub);
        w.push(0);
        w.extend_from_slice(&leb(name.len()));
        w.extend_from_slice(&name);
        let bin = parse(&w).unwrap();
        let syms: Vec<(&str, u64)> = bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect();
        assert_eq!(syms, [("named", 2)]);
    }

    #[test]
    fn wasm_common_data_symbols_keep_the_rest_of_the_symbol_table() {
        // The linking symbol table: a function, a common data symbol (no
        // segment: a size and a one-byte alignment), then another function.
        // Read as segment/offset/size, the common symbol takes the next
        // symbol kind, and the second function loses its name.
        let mut w = b"\0asm\x01\0\0\0".to_vec();
        w.extend_from_slice(&[1, 4, 1, 0x60, 0, 0]); // type: 1 type, () -> ()
        w.extend_from_slice(&[3, 3, 2, 0, 0]); // function: 2 functions of type 0
        w.extend_from_slice(&[10, 7, 2, 2, 0, 0x0b, 2, 0, 0x0b]); // code: 2 bodies
        let mut syms = vec![3]; // 3 symbols
        syms.extend_from_slice(&[0, 0, 0, 5]); // function 0, defined
        syms.extend_from_slice(b"first");
        syms.extend_from_slice(&[1, 3, 6]); // data symbol, common
        syms.extend_from_slice(b"common");
        syms.extend_from_slice(&[4, 2]); // size 4, alignment 2
        syms.extend_from_slice(&[0, 0, 1, 6]); // function 1, defined
        syms.extend_from_slice(b"second");
        let mut linking = vec![2, 8]; // version 2, symbol table
        linking.extend_from_slice(&leb(syms.len()));
        linking.extend_from_slice(&syms);
        let mut payload = leb(7);
        payload.extend_from_slice(b"linking");
        payload.extend_from_slice(&linking);
        w.push(0); // custom section
        w.extend_from_slice(&leb(payload.len()));
        w.extend_from_slice(&payload);
        let bin = parse(&w).unwrap();
        let syms: Vec<(&str, u64)> = bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect();
        assert_eq!(syms, [("first", 2), ("second", 2)]);
    }
}
