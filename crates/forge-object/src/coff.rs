//! COFF objects for Windows ARM64 MSVC and x86-64 GNU/MSVC on top of
//! the `object` crate.
//!
//! * Functions and data normally get separate COMDAT sections for linker GC.
//!   Weak definitions use ANY selection, strong definitions NODUPLICATES.
//!   On AMD64 the COMDAT key already names the function, so strong text
//!   sections only need the name `.text`. Anonymous data uses short local
//!   keys. Read-only constants with identical referrers may share a COMDAT.
//!   Near the 16-bit COFF section limit only weak
//!   definitions have their own sections.
//! * COFF relocations have no addend field: the addend of an `adrp` / `add`
//!   pair is written into the instructions (byte offset, 21 bits).
//! * Thread-local variables live in `.tls$`; code reaches them through
//!   section-relative relocations (see the backend's TLS sequence).
//! * Unwind information is `.pdata` / `.xdata` (see [`xdata`]), associated
//!   with the function's COMDAT section. An x64 function can have further
//!   ranges with records of their own (MSVC EH funclets): one `.pdata` entry
//!   each. MSVC C++ EH tables (`FuncInfo`, see [`cxx_tables`]) follow the
//!   records in the function's `.xdata`; the function and its catch funclets
//!   name `__CxxFrameHandler3` and the table as their handler.

use std::borrow::Cow;

use forge_codegen::{Arch, CompiledFunction, CxxFuncInfo, RelocKind, RelocTarget, Triple, UnwindInfo, Win64Range};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::pe;
use object::write::{Comdat, Object, Relocation, SectionId, StandardSection, Symbol, SymbolId, SymbolSection};
use object::{Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope};

use crate::fold::{ANON_DATA_PREFIX, fold_identical_tagged};
use crate::symbols::Symbols;
use crate::{ObjectError, ObjectOptions};

/// Section numbers are 16 bits; stay well below the reserved range.
const MAX_SECTIONS: usize = 60_000;

fn scope_of(l: Linkage) -> SymbolScope {
    match l {
        Linkage::Local => SymbolScope::Compilation,
        // COFF has no symbol visibility: what a DLL exports is decided at
        // link time (rustc passes a .def file).
        _ => SymbolScope::Linkage,
    }
}

fn err<T>(m: impl Into<String>) -> Result<T, ObjectError> {
    Err(ObjectError(m.into()))
}

/// Compute sets of atoms that the linker must retain or discard together.
/// A private atom with just one referring atom lives exactly as long as
/// that referrer. Collapsing these pairs exposes more pairs further down
/// a chain. Equal sets of several referrers imply the same liveness too.
fn retention_groups(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
    dcanon: &[u32],
) -> Vec<usize> {
    let nf = funcs.len();
    let n = nf + dcanon.len();
    let mut function = vec![None; decls.funcs.len()];
    let mut independent = vec![false; n];
    for (k, (id, _)) in funcs.iter().enumerate() {
        let rep = fcanon[k] as usize;
        function[id.index()] = Some(rep);
        independent[rep] |= decls.func(*id).linkage != Linkage::Local;
    }
    // Unwind tables and libcalls can name definitions implicitly.
    if let Some(id) = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"))
        && let Some(k) = function[id.index()]
    {
        independent[k] = true;
    }
    let mut refs = vec![Vec::new(); n];
    let mut record = |source, target: Option<usize>| {
        if let Some(target) = target && source != target && refs[target].last() != Some(&source) {
            refs[target].push(source);
        }
    };
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] as usize != k { continue; }
        if let UnwindInfo::WindowsX64 { cxx: Some(info), .. } = &cf.unwind {
            for d in info.try_blocks.iter().flat_map(|t| &t.handlers).filter_map(|h| h.type_descriptor) {
                record(k, Some(nf + dcanon[d.index()] as usize));
            }
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(f) => record(k, function[f.index()]),
                RelocTarget::Data(d) => record(k, Some(nf + dcanon[d.index()] as usize)),
                RelocTarget::LibCall(call) => {
                    if let Some(i) = decls.func_by_name(call.symbol_name()).and_then(|f| function[f.index()]) {
                        independent[i] = true;
                    }
                    if let Some(d) = decls.data_by_name(call.symbol_name()) {
                        independent[nf + dcanon[d.index()] as usize] = true;
                    }
                }
                RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 | RelocTarget::WasmTlsBase | RelocTarget::WasmCppException => {}
            }
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if dcanon[i] as usize != i { continue; }
        independent[nf + i] |= d.linkage != Linkage::Local || !d.name.starts_with(ANON_DATA_PREFIX)
            || !matches!(d.kind, DataKind::ReadOnly | DataKind::Writable);
        for r in &d.relocs {
            let target = match r.target {
                IrSymbol::Func(f) => function[f.index()],
                IrSymbol::Data(d) => Some(nf + dcanon[d.index()] as usize),
            };
            record(nf + i, target);
        }
    }
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    let mut group: Vec<_> = (0..n).collect();
    // Bound work on adversarial graphs. Every completed union is valid,
    // so early termination just leaves more sections for the linker.
    for _ in 0..8 {
        let mut changed = false;
        for (i, sources) in refs.iter().enumerate() {
            if independent[i] || group[i] != i { continue; }
            let mut incoming = sources.iter().map(|&s| root(&mut group, s)).filter(|&s| s != i);
            if let Some(first) = incoming.next() && incoming.all(|s| s == first) {
                group[i] = first;
                changed = true;
            }
        }
        if !changed { break; }
    }
    // Distinct roots can also have the very same incoming sections.
    let mut sets = rustc_hash::FxHashMap::default();
    for i in 0..n {
        if independent[i] || group[i] != i { continue; }
        let mut incoming: Vec<_> = refs[i].iter().map(|&s| root(&mut group, s)).filter(|&s| s != i).collect();
        incoming.sort_unstable();
        incoming.dedup();
        if !incoming.is_empty() {
            group[i] = *sets.entry(incoming).or_insert(i);
        }
    }
    for i in 0..n { group[i] = root(&mut group, i); }
    group
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let amd64 = triple.arch == Arch::X86_64;
    let arch = if amd64 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let mut obj = Object::new(BinaryFormat::Coff, arch, Endianness::Little);
    let mut syms = Symbols::new(decls, SymbolScope::Linkage);
    let fold_tags: Vec<u32> = funcs.iter().map(|(_, cf)| u32::from(cf.cold)).collect();
    let (fcanon, dcanon) = fold_identical_tagged(decls, funcs, amd64 && opts.fold_identical, &fold_tags);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // Count canonical definitions. A frameless leaf has no unwind sections, and a
    // folded alias adds a symbol to its representative's existing section.
    let defined_datas = decls.datas.iter().enumerate().filter(|(i, d)| d.linkage != Linkage::Import && dcanon[*i] as usize == *i).count();
    let mut max_sections = defined_datas + 16;
    // MSVC debug info is CodeView; GNU targets have none here yet.
    let codeview = decls.debug.is_some() && triple.is_msvc();
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] as usize == k {
            max_sections += 1 + if opts.unwind_info && !matches!(cf.unwind, UnwindInfo::None) { 2 } else { 0 };
            // CodeView: a `.debug$S` of its own.
            max_sections += usize::from(codeview);
        }
    }
    let fine = max_sections < MAX_SECTIONS;
    let comdat = |obj: &mut Object<'_>, l: Linkage, symbol: SymbolId, sections: Vec<SectionId>| {
        let kind = if l == Linkage::Weak { ComdatKind::Any } else { ComdatKind::NoDuplicates };
        obj.add_comdat(Comdat { kind, symbol, sections });
    };
    let own_section = |l: Linkage| fine || l == Linkage::Weak;

    let groups = if amd64 && fine { retention_groups(decls, funcs, &fcanon, &dcanon) } else { Vec::new() };
    let mut text_by_group = rustc_hash::FxHashMap::default();
    let mut text_leader = Vec::with_capacity(funcs.len());
    let mut shared_cold_text: Option<SectionId> = None;
    // Functions. A COMDAT section's own symbol must come before the symbol
    // that names the group.
    let mut placements: Vec<(SectionId, u64)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return err(format!("function {} compiled twice", d.name));
        }
        let rep = fcanon[k] as usize;
        if rep != k {
            let (sec, off) = placements[rep];
            syms.funcs[id.index()] = if d.linkage == Linkage::Local {
                syms.funcs[funcs[rep].0.index()]
            } else {
                Some(obj.add_symbol(Symbol {
                    name: crate::parse_symbol_name(local_names.get(id).copied().unwrap_or(&d.name)).0.as_bytes().to_vec(),
                    value: off,
                    size: cf.code.len() as u64,
                    kind: SymbolKind::Text,
                    scope: scope_of(d.linkage),
                    weak: false,
                    section: SymbolSection::Section(sec),
                    flags: SymbolFlags::None,
                }))
            };
            placements.push((sec, off));
            text_leader.push(text_leader[rep]);
            continue;
        }
        // Addends go into the instructions. An Abs64 field is its own
        // addend (the object writer puts it in the 8 bytes), as on AMD64.
        let mut code = std::borrow::Cow::Borrowed(cf.code.as_slice());
        for r in &cf.relocs {
            if !amd64 && r.addend != 0 && r.kind != RelocKind::Abs64 {
                patch_addend(code.to_mut(), r.offset as usize, r.kind, r.addend)
                    .map_err(|m| ObjectError(format!("{}: {m}", d.name)))?;
            }
        }
        let cold = cf.cold || (decls.whole_program && (d.cold || d.noreturn));
        let pack = amd64 && fine && decls.whole_program && decls.debug.is_none() && d.linkage == Linkage::Local;
        let key = pack.then(|| (groups[k], cold));
        let leader = key.map_or(k, |key| *text_by_group.entry(key).or_insert(k));
        text_leader.push(leader);
        let sec = if leader != k {
            placements[leader].0
        } else if own_section(d.linkage) {
            let sec = if (cf.cold || (amd64 && cold)) && d.linkage != Linkage::Weak {
                // COFF linkers merge dollar-suffixed sections into `.text` in
                // lexicographical order. `.text$z` sorts after both `.text` and
                // MSVC's `.text$mn`, keeping cold and abort code off hot pages.
                obj.add_section(Vec::new(), b".text$z".to_vec(), SectionKind::Text)
            } else if amd64 && d.linkage != Linkage::Weak {
                obj.add_section(Vec::new(), b".text".to_vec(), SectionKind::Text)
            } else {
                obj.add_subsection(StandardSection::Text, crate::parse_symbol_name(&d.name).0.as_bytes())
            };
            obj.section_symbol(sec);
            sec
        } else if cf.cold {
            *shared_cold_text.get_or_insert_with(|| {
                let s = obj.add_section(Vec::new(), b".text$z".to_vec(), SectionKind::Text);
                obj.section_symbol(s);
                s
            })
        } else {
            obj.section_id(StandardSection::Text)
        };
        let sym = obj.add_symbol(Symbol {
            name: crate::parse_symbol_name(local_names.get(id).copied().unwrap_or(&d.name)).0.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: scope_of(d.linkage),
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.funcs[id.index()] = Some(sym);
        let off = obj.add_symbol_data(sym, sec, &code, cf.align.max(4) as u64);
        placements.push((sec, off));
    }

    // Private constants reached from the same set of sections survive GC
    // together. One COMDAT suffices, including its section symbol and aux record.
    let mut by_owner = rustc_hash::FxHashMap::default();
    // A packed allocation can use its section symbol plus its byte offset.
    let mut section_addends = vec![0i64; decls.datas.len()];
    let mut data_place: Vec<Option<(SectionId, u64)>> = vec![None; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage != Linkage::Import) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed);
            *section_writable.entry(name).or_insert(false) |= writable;
        }
    }
    let mut named_secs: rustc_hash::FxHashMap<&str, SectionId> = Default::default();
    for (i, d) in decls.datas.iter().enumerate() {
        if d.linkage == Linkage::Import {
            continue;
        }
        if dcanon[i] != i as u32 {
            syms.datas[i] = syms.datas[dcanon[i] as usize];
            section_addends[i] = section_addends[dcanon[i] as usize];
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let align = d.align.max(1) as u64;
        if let Some(name) = d.section.as_deref() {
            if tls || d.kind.is_macho_initializer() || name.is_empty() {
                return err(format!("link_section \"{name}\" on `{}` is not supported for this static", d.name));
            }
            // A section of its own name, with no COMDAT: the linker keeps it
            // and sorts the `$` suffixes (`.CRT$XCU`) itself.
            let writable = section_writable.get(name).copied().unwrap_or(false);
            let sec = *named_secs.entry(name).or_insert_with(|| {
                let kind = if writable { SectionKind::Data } else { SectionKind::ReadOnlyData };
                obj.add_section(Vec::new(), name.as_bytes().to_vec(), kind)
            });
            let sym = obj.add_symbol(Symbol {
                name: crate::parse_symbol_name(&d.name).0.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: scope_of(d.linkage),
                // No COMDAT for a link_section object: a weak one stays a weak
                // external (object writes its default) instead of a strong copy.
                weak: d.linkage == Linkage::Weak,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            syms.datas[i] = Some(sym);
            let off = obj.add_symbol_data(sym, sec, &d.bytes, align);
            data_place[i] = Some((sec, off));
            continue;
        }
        let std = match d.kind {
            DataKind::ReadOnly => StandardSection::ReadOnlyData,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            // One `.tls$` section: the linker lays it out between the CRT's
            // `.tls` and `.tls$ZZZ` markers. Zero-initialized variables
            // are stored too (COFF has no TLS bss).
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let own = own_section(d.linkage) && !tls;
        // Anonymous allocations need a COMDAT for lld's dead stripping, but
        // neither the section nor its private key needs a long IR name.
        let anon = amd64 && d.linkage == Linkage::Local && d.name.starts_with(ANON_DATA_PREFIX)
            && matches!(d.kind, DataKind::ReadOnly | DataKind::Writable);
        let group = groups.get(funcs.len() + i).filter(|_| anon && d.kind == DataKind::ReadOnly && !d.bytes.is_empty())
            .map(|&owner| (owner, align));
        let existing = group.and_then(|key| by_owner.get(&key).copied());
        let sec = if let Some(sec) = existing {
            sec
        } else if own {
            let compact = anon || (amd64 && decls.whole_program && decls.debug.is_none() && d.linkage != Linkage::Weak);
            let sec = if compact {
                // Each strong definition already supplies its own COMDAT key.
                // A second copy of its name in the section table is redundant.
                let (name, kind) = match d.kind {
                    DataKind::ReadOnly => (b".rdata".as_slice(), SectionKind::ReadOnlyData),
                    DataKind::Writable => (b".data".as_slice(), SectionKind::Data),
                    DataKind::Zeroed => (b".bss".as_slice(), SectionKind::UninitializedData),
                    _ => unreachable!(),
                };
                obj.add_section(Vec::new(), name.to_vec(), kind)
            } else {
                obj.add_subsection(std, crate::parse_symbol_name(&d.name).0.as_bytes())
            };
            obj.section_symbol(sec);
            sec
        } else {
            obj.section_id(std)
        };
        if anon && (!own || existing.is_some()) {
            let off = obj.append_section_data(sec, &d.bytes, align);
            syms.datas[i] = Some(obj.section_symbol(sec));
            section_addends[i] = off as i64;
            data_place[i] = Some((sec, off));
            continue;
        }
        let sym = obj.add_symbol(Symbol {
            name: if anon { format!(".Ld{i:x}").into_bytes() } else { crate::parse_symbol_name(&d.name).0.as_bytes().to_vec() },
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: scope_of(d.linkage),
            // Weak data is a weak external whose default symbol holds the
            // definition (object writes both). In a COMDAT, a strong
            // definition in another object must override it, not collide
            // with it; thread-locals have no COMDAT, so a weak one must not
            // become a strong copy either.
            weak: d.linkage == Linkage::Weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.datas[i] = Some(sym);
        if own && existing.is_none() {
            if let Some(key) = group {
                by_owner.insert(key, sec);
            }
            comdat(&mut obj, d.linkage, sym, vec![sec]);
        }
        let off = if std == StandardSection::UninitializedData {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align)
        } else {
            obj.add_symbol_data(sym, sec, &d.bytes, align)
        };
        data_place[i] = Some((sec, off));
    }

    // Data symbol aliases (e.g. externally implementable statics).
    for alias in &decls.data_aliases {
        let target_idx = dcanon[alias.target.index()] as usize;
        let Some((sec, off)) = data_place[target_idx] else {
            return err(format!(
                "data alias `{}` targets undefined data `{}`",
                alias.name, decls.datas[target_idx].name
            ));
        };
        let raw_name = crate::parse_symbol_name(&alias.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: off,
            size: 0,
            kind: SymbolKind::Data,
            scope: scope_of(alias.linkage),
            weak: alias.linkage == Linkage::Weak,
            section: SymbolSection::Section(sec),
            flags: SymbolFlags::None,
        });
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            syms.datas[import_id.index()] = Some(sym);
        }
    }

    // Code relocations.
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 { continue; }
        let (sec, base) = placements[k];
        for r in &cf.relocs {
            let (typ, addend) = if amd64 {
                match r.kind {
                    RelocKind::X86SecRel32 => (pe::IMAGE_REL_AMD64_SECREL, r.addend),
                    RelocKind::X86CallPc32 | RelocKind::X86PcRel32 => (pe::IMAGE_REL_AMD64_REL32, r.addend - 4),
                    RelocKind::Abs64 => (pe::IMAGE_REL_AMD64_ADDR64, r.addend),
                    _ => return err(format!("{}: unsupported AMD64 COFF relocation {:?}", decls.func(*id).name, r.kind)),
                }
            } else {
                let at = (base + u64::from(r.offset)) as usize;
                let word = obj.section(sec).data().get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
                let typ = aarch64_reloc(r.kind, word)
                    .ok_or_else(|| ObjectError(format!("{}: relocation {:?} on {word:#010x} has no COFF form", decls.func(*id).name, r.kind)))?;
                // An Abs64 field holds its addend itself, as on AMD64.
                (typ, if r.kind == RelocKind::Abs64 { r.addend } else { 0 })
            };
            let symbol = syms.target(&mut obj, r.target);
            let addend = match r.target {
                RelocTarget::Data(id) => addend.wrapping_add(section_addends[id.index()]),
                _ => addend,
            };
            obj.add_relocation(
                sec,
                Relocation { offset: base + r.offset as u64, symbol, addend, flags: RelocationFlags::Coff { typ } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations (the writer stores the addend in the data).
    for (i, d) in decls.datas.iter().enumerate() {
        let Some((sec, off)) = data_place[i] else { continue };
        for r in &d.relocs {
            let (symbol, addend) = match r.target {
                IrSymbol::Func(f) => (syms.func(&mut obj, f), r.addend),
                IrSymbol::Data(t) => (syms.data(&mut obj, t), r.addend.wrapping_add(section_addends[t.index()])),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: off + r.offset as u64,
                    symbol,
                    addend,
                    flags: RelocationFlags::Coff { typ: if amd64 { pe::IMAGE_REL_AMD64_ADDR64 } else { pe::IMAGE_REL_ARM64_ADDR64 } },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Unwind tables, and the COMDAT groups of the functions.
    let mut personality = None;
    let mut cxx_handler = None;
    let nb = |obj: &mut Object<'_>, sec: SectionId, offset: u64, symbol: SymbolId, addend| {
        obj.add_relocation(
            sec,
            Relocation { offset, symbol, addend, flags: RelocationFlags::Coff { typ: if amd64 { pe::IMAGE_REL_AMD64_ADDR32NB } else { pe::IMAGE_REL_ARM64_ADDR32NB } } },
        )
        .map_err(|e| ObjectError(e.to_string()))
    };
    let (mut shared_xdata, mut shared_pdata) = (None, None);
    // Both prologue operations and LSDA ranges are function-relative. All
    // handlers in the module use the same personality. One complete record
    // can therefore serve each live function with this pair of byte strings.
    let mut seen = rustc_hash::FxHashSet::default();
    let mut repeated = rustc_hash::FxHashSet::default();
    if amd64 && opts.unwind_info {
        for (k, (_, cf)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32
                && let UnwindInfo::WindowsX64 { record, ranges, cxx: None, .. } = &cf.unwind
                && ranges.is_empty()
                && !seen.insert((record.as_slice(), cf.lsda.as_slice()))
            {
                repeated.insert((record.as_slice(), cf.lsda.as_slice()));
            }
        }
    }
    let mut recipes = rustc_hash::FxHashMap::default();
    let mut associated = vec![(None, None); funcs.len()];
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if fcanon[k] != k as u32 { continue; }
        let fsym = syms.funcs[id.index()].unwrap();
        let leader = text_leader[k];
        let record = match cf.unwind {
            UnwindInfo::WindowsX64 { ref record, .. } if opts.unwind_info => Some(Cow::Borrowed(record.as_slice())),
            UnwindInfo::CompactUnwind(enc) if !amd64 && opts.unwind_info => {
                xdata(enc, cf.code.len(), false, false, &[]).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?.map(Cow::Owned)
            }
            UnwindInfo::WindowsArm64 { frame, varargs_home, reset_sp, ref epilogues } if opts.unwind_info => {
                xdata(frame, cf.code.len(), varargs_home, reset_sp, epilogues).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?.map(Cow::Owned)
            }
            _ => None,
        };
        let (x64_record, cxx, ranges): (Option<&[u8]>, Option<&CxxFuncInfo>, &[Win64Range]) = match &cf.unwind {
            UnwindInfo::WindowsX64 { record, cxx, ranges, .. } => (Some(record.as_slice()), cxx.as_deref(), ranges),
            _ => (None, None, &[]),
        };
        if let Some(info) = cxx {
            if !amd64 || !triple.is_msvc() {
                return err(format!("{}: C++ EH tables need an x86_64 MSVC target", d.name));
            }
            if !x64_record.is_some_and(plain_x64_record) {
                return err(format!("{}: malformed Win64 unwind record", d.name));
            }
            check_cxx(info, cf.code.len(), ranges).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?;
        } else if ranges.iter().any(|r| r.handler) {
            return err(format!("{}: a funclet range has a handler but the function has no C++ EH tables", d.name));
        }
        if !cf.lsda.is_empty() && triple.is_msvc() {
            return err(format!(
                "{}: Itanium LSDA unwinding is not supported on Windows MSVC targets (MSVC requires __CxxFrameHandler3 funclets; use -Cpanic=abort)",
                d.name
            ));
        }
        if let Some(rec) = x64_record && opts.unwind_info && !plain_x64_record(rec) {
            return err(format!("{}: malformed Win64 unwind record", d.name));
        }
        if let Some(mut record) = record {
            if !amd64 && !cf.lsda.is_empty() {
                // The ARM64 .xdata header's X bit says that an exception handler
                // RVA (and the handler data) follows the unwind codes.
                let mut header = u32::from_le_bytes(record[..4].try_into().unwrap());
                header |= 1 << 20;
                record.to_mut()[..4].copy_from_slice(&header.to_le_bytes());
            }
            let own = own_section(d.linkage);
            let section = |obj: &mut Object<'_>, name: &[u8], slot: &mut Option<SectionId>| {
                *slot.get_or_insert_with(|| {
                    let s = obj.add_section(Vec::new(), name.to_vec(), SectionKind::ReadOnlyData);
                    if own { obj.section_symbol(s); }
                    s
                })
            };
            let recipe = match &cf.unwind {
                UnwindInfo::WindowsX64 { record, ranges, cxx: None, .. } if (fine || !own) && ranges.is_empty() => {
                    let key = (record.as_slice(), cf.lsda.as_slice());
                    repeated.contains(&key).then_some(key)
                }
                _ => None,
            };
            // Where the records name the C++ EH table.
            let mut table_refs = Vec::new();
            let (xsec, xoff) = if let Some(placement) = recipe.as_ref().and_then(|r| recipes.get(r).copied()) {
                placement
            } else {
                if amd64 && (!cf.lsda.is_empty() || cxx.is_some()) {
                    record.to_mut()[0] |= 3 << 3; // EHANDLER | UHANDLER
                }
                let mut standalone = None;
                let slot = if !own { &mut shared_xdata } else if recipe.is_some() { &mut standalone } else { &mut associated[leader].0 };
                let sec = section(&mut obj, b".xdata", slot);
                let off = obj.append_section_data(sec, &record, 4);
                if !cf.lsda.is_empty() {
                    let handler = *personality.get_or_insert_with(|| {
                        if let Some(id) = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality")) {
                            return syms.func(&mut obj, id);
                        }
                        obj.add_symbol(Symbol {
                            name: b"rust_eh_personality".to_vec(), value: 0, size: 0, kind: SymbolKind::Text,
                            scope: SymbolScope::Linkage, weak: false, section: SymbolSection::Undefined, flags: SymbolFlags::None,
                        })
                    });
                    let at = obj.append_section_data(sec, &[0; 4], 4);
                    nb(&mut obj, sec, at, handler, 0)?;
                    // MinGW passes the bytes immediately following the handler RVA as LSDA.
                    obj.append_section_data(sec, &cf.lsda, 1);
                }
                if cxx.is_some() {
                    let at = obj.append_section_data(sec, &[0; 8], 4);
                    let handler = cxx_frame_handler(&mut obj, decls, &mut syms, &mut cxx_handler);
                    nb(&mut obj, sec, at, handler, 0)?;
                    table_refs.push(at + 4);
                }
                if let Some(recipe) = recipe {
                    if own {
                        let key = obj.add_symbol(Symbol {
                            name: format!(".Lu{k:x}").into_bytes(), value: 0, size: record.len() as u64,
                            kind: SymbolKind::Data, scope: SymbolScope::Compilation, weak: false,
                            section: SymbolSection::Section(sec), flags: SymbolFlags::None,
                        });
                        comdat(&mut obj, Linkage::Local, key, vec![sec]);
                    }
                    recipes.insert(recipe, (sec, off));
                }
                (sec, off)
            };
            let psec = section(&mut obj, b".pdata", if own { &mut associated[leader].1 } else { &mut shared_pdata });
            // ADDR32NB encodes the offset in place. A shared .xdata needs
            // just its section symbol, even when it holds thousands of records.
            let xsym = obj.section_symbol(xsec);
            if let UnwindInfo::WindowsX64 { code_len, ref ranges, .. } = cf.unwind {
                let at = obj.append_section_data(psec, &[0; 12], 4);
                nb(&mut obj, psec, at, fsym, 0)?;
                nb(&mut obj, psec, at + 4, fsym, i64::from(code_len))?;
                nb(&mut obj, psec, at + 8, xsym, xoff as i64)?;
                // One entry per further range; ranges with the same record
                // share it.
                let mut end = code_len;
                let mut written: Vec<(&[u8], bool, u64)> = Vec::new();
                for r in ranges {
                    if r.start < end || r.end <= r.start || r.end as usize > cf.code.len() {
                        return err(format!("{}: unwind range {}..{} is out of order or outside the code", d.name, r.start, r.end));
                    }
                    if !plain_x64_record(&r.record) {
                        return err(format!("{}: unwind range {}..{} has a malformed Win64 unwind record", d.name, r.start, r.end));
                    }
                    end = r.end;
                    let roff = match written.iter().find(|w| w.0 == r.record.as_slice() && w.1 == r.handler) {
                        Some(&(_, _, off)) => off,
                        None if r.handler => {
                            let mut record = r.record.clone();
                            record[0] |= 3 << 3; // EHANDLER | UHANDLER
                            let off = obj.append_section_data(xsec, &record, 4);
                            let at = obj.append_section_data(xsec, &[0; 8], 4);
                            let handler = cxx_frame_handler(&mut obj, decls, &mut syms, &mut cxx_handler);
                            nb(&mut obj, xsec, at, handler, 0)?;
                            table_refs.push(at + 4);
                            written.push((&r.record, true, off));
                            off
                        }
                        None => {
                            let off = obj.append_section_data(xsec, &r.record, 4);
                            written.push((&r.record, false, off));
                            off
                        }
                    };
                    let at = obj.append_section_data(psec, &[0; 12], 4);
                    nb(&mut obj, psec, at, fsym, i64::from(r.start))?;
                    nb(&mut obj, psec, at + 4, fsym, i64::from(r.end))?;
                    nb(&mut obj, psec, at + 8, xsym, roff as i64)?;
                }
                if let Some(info) = cxx {
                    let (bytes, relocs) = cxx_tables(info);
                    let base = obj.append_section_data(xsec, &bytes, 4);
                    for at in table_refs {
                        nb(&mut obj, xsec, at, xsym, base as i64)?;
                    }
                    for (off, target) in relocs {
                        let (symbol, addend) = match target {
                            Rva::Xdata(to) => (xsym, (base + to) as i64),
                            Rva::Code(to) => (fsym, i64::from(to)),
                            Rva::Data(t) => (syms.data(&mut obj, t), section_addends[t.index()]),
                        };
                        nb(&mut obj, xsec, base + off, symbol, addend)?;
                    }
                }
            } else {
                let at = obj.append_section_data(psec, &[0; 8], 4);
                nb(&mut obj, psec, at, fsym, 0)?;
                nb(&mut obj, psec, at + 4, xsym, xoff as i64)?;
            }
        }
    }
    let mut debug_s = vec![None; funcs.len()];
    if let Some(dbg) = decls.debug.as_deref().filter(|_| codeview) {
        let mut at = rustc_hash::FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let mut cv = Vec::with_capacity(dbg.funcs.len());
        let mut index = Vec::with_capacity(dbg.funcs.len());
        for f in &dbg.funcs {
            let (Some(&k), Some(sym)) = (at.get(&f.func), syms.funcs[f.func.index()]) else { continue };
            let linkage = decls.func(f.func).linkage;
            cv.push(crate::codeview::CvFunc {
                sym,
                size: funcs[k].1.code.len() as u32,
                func: f,
                rows: &funcs[k].1.lines,
                global: linkage != Linkage::Local,
                comdat: text_leader[k] == k && own_section(linkage),
            });
            index.push(k);
        }
        for (k, sec) in index.into_iter().zip(crate::codeview::emit(&mut obj, dbg, &cv, amd64)?) {
            debug_s[k] = sec;
        }
    }
    for (k, (id, _)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if text_leader[k] == k && own_section(d.linkage) {
            let mut group = vec![placements[k].0];
            group.extend(associated[k].0);
            group.extend(associated[k].1);
            group.extend(debug_s[k]);
            comdat(&mut obj, d.linkage, syms.funcs[id.index()].unwrap(), group);
        }
    }
    // `#[used]`: the linker drops an unreferenced COMDAT of an archive
    // member, so name each used global in `/INCLUDE:` as LLVM does on MSVC.
    if triple.is_msvc() {
        let mut directives = Vec::new();
        let mut seen = rustc_hash::FxHashSet::default();
        for (i, d) in decls.datas.iter().enumerate() {
            if !d.used || d.linkage == Linkage::Import { continue; }
            // A local symbol is invisible to the linker, which would fail
            // on its `/INCLUDE:`; its section is kept with its object anyway.
            let Some(sym) = syms.datas[i].filter(|&s| obj.symbol(s).scope != SymbolScope::Compilation) else { continue };
            if !seen.insert(sym) { continue; }
            let name = &obj.symbol(sym).name;
            let bare = name.iter().all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'@' | b'#'));
            directives.extend_from_slice(b" /INCLUDE:");
            if !bare { directives.push(b'"'); }
            directives.extend_from_slice(name);
            if !bare { directives.push(b'"'); }
        }
        if !directives.is_empty() {
            let sec = obj.add_section(Vec::new(), b".drectve".to_vec(), SectionKind::Linker);
            obj.append_section_data(sec, &directives, 1);
        }
    }

    obj.write().map_err(|e| ObjectError(e.to_string()))
}

/// `__CxxFrameHandler3`, the handler of functions with C++ EH tables.
fn cxx_frame_handler(obj: &mut Object<'_>, decls: &ModuleDecls, syms: &mut Symbols<'_>, slot: &mut Option<SymbolId>) -> SymbolId {
    *slot.get_or_insert_with(|| {
        if let Some(id) = decls.func_by_name("__CxxFrameHandler3") {
            return syms.func(obj, id);
        }
        obj.add_symbol(Symbol {
            name: b"__CxxFrameHandler3".to_vec(), value: 0, size: 0, kind: SymbolKind::Text,
            scope: SymbolScope::Linkage, weak: false, section: SymbolSection::Undefined, flags: SymbolFlags::None,
        })
    })
}

/// What a 32-bit image-relative word of the C++ EH tables points to.
#[derive(Debug, PartialEq)]
enum Rva {
    /// An offset in the tables themselves.
    Xdata(u64),
    /// An offset in the function's code.
    Code(u32),
    Data(DataId),
}

/// The `FuncInfo` of `info` and the tables it points to, laid out as by
/// MSVC and LLVM (`FuncInfo`, `UnwindMapEntry`s, `TryBlockMapEntry`s, the
/// `HandlerType`s of each try block, `IPtoStateMapEntry`s), and the
/// image-relative words to relocate: `(offset, target)`.
fn cxx_tables(info: &CxxFuncInfo) -> (Vec<u8>, Vec<(u64, Rva)>) {
    const FUNC_INFO: u64 = 40;
    let unwind_map = FUNC_INFO;
    let try_map = unwind_map + 8 * info.unwind_map.len() as u64;
    let handlers = try_map + 20 * info.try_blocks.len() as u64;
    let ip_to_state = handlers + 20 * info.try_blocks.iter().map(|t| t.handlers.len() as u64).sum::<u64>();
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();
    let word = |bytes: &mut Vec<u8>, w: u32| bytes.extend_from_slice(&w.to_le_bytes());
    let rva = |bytes: &mut Vec<u8>, relocs: &mut Vec<(u64, Rva)>, target: Option<Rva>| {
        if let Some(target) = target {
            relocs.push((bytes.len() as u64, target));
        }
        bytes.extend_from_slice(&[0; 4]);
    };
    let nonempty = |n: usize, at: u64| (n != 0).then_some(Rva::Xdata(at));
    word(&mut bytes, 0x1993_0522); // magic
    word(&mut bytes, info.unwind_map.len() as u32); // maxState
    rva(&mut bytes, &mut relocs, nonempty(info.unwind_map.len(), unwind_map));
    word(&mut bytes, info.try_blocks.len() as u32);
    rva(&mut bytes, &mut relocs, nonempty(info.try_blocks.len(), try_map));
    word(&mut bytes, info.ip_to_state.len() as u32);
    rva(&mut bytes, &mut relocs, nonempty(info.ip_to_state.len(), ip_to_state));
    word(&mut bytes, info.unwind_help as u32);
    word(&mut bytes, 0); // pESTypeList
    word(&mut bytes, 1); // EHFlags: synchronous exceptions only
    for e in &info.unwind_map {
        word(&mut bytes, e.to_state as u32);
        rva(&mut bytes, &mut relocs, e.action.map(Rva::Code));
    }
    let mut at = handlers;
    for t in &info.try_blocks {
        for w in [t.try_low, t.try_high, t.catch_high] {
            word(&mut bytes, w as u32);
        }
        word(&mut bytes, t.handlers.len() as u32);
        rva(&mut bytes, &mut relocs, nonempty(t.handlers.len(), at));
        at += 20 * t.handlers.len() as u64;
    }
    for h in info.try_blocks.iter().flat_map(|t| &t.handlers) {
        word(&mut bytes, h.adjectives);
        rva(&mut bytes, &mut relocs, h.type_descriptor.map(Rva::Data));
        word(&mut bytes, h.catch_obj as u32);
        rva(&mut bytes, &mut relocs, Some(Rva::Code(h.handler)));
        word(&mut bytes, h.frame);
    }
    for &(ip, state) in &info.ip_to_state {
        rva(&mut bytes, &mut relocs, Some(Rva::Code(ip)));
        word(&mut bytes, state as u32);
    }
    debug_assert_eq!(bytes.len() as u64, at + 8 * info.ip_to_state.len() as u64);
    (bytes, relocs)
}

/// Whether `r` is a plain version-1 Win64 `UNWIND_INFO` (no flags set yet)
/// long enough for its declared unwind-code slots.
fn plain_x64_record(r: &[u8]) -> bool {
    r.len() >= 4 && r[0] == 1 && r.len() >= 4 + 2 * usize::from(r[2])
}

/// Rejects C++ EH tables that `__CxxFrameHandler3` would misread: states
/// that do not unwind towards -1, try blocks outside the states or
/// overlapping, handlers and cleanups that are not the start of a funclet
/// range of their kind, and an IP-to-state map that is not ordered or leaves
/// the code.
fn check_cxx(info: &CxxFuncInfo, code_len: usize, ranges: &[Win64Range]) -> Result<(), String> {
    let states = info.unwind_map.len() as i32;
    let funclet = |at: u32, handler: bool| ranges.iter().any(|r| r.start == at && r.handler == handler);
    for (state, e) in (0..).zip(&info.unwind_map) {
        if !(-1..state).contains(&e.to_state) {
            return Err(format!("C++ EH state {state} unwinds to state {}", e.to_state));
        }
        if let Some(action) = e.action && !funclet(action, false) {
            return Err(format!("C++ EH state {state}: cleanup at {action} is not the start of a cleanup funclet"));
        }
    }
    for t in &info.try_blocks {
        if !(0 <= t.try_low && t.try_low <= t.try_high && t.try_high < t.catch_high && t.catch_high < states) || t.handlers.is_empty() {
            return Err(format!("bad C++ EH try block {}..={} (catch {}, {} handlers)", t.try_low, t.try_high, t.catch_high, t.handlers.len()));
        }
        if let Some(h) = t.handlers.iter().find(|h| !funclet(h.handler, true)) {
            return Err(format!("C++ EH handler at {} is not the start of a catch funclet", h.handler));
        }
    }
    // The handler searches try blocks in order and takes the first match.
    for (i, a) in info.try_blocks.iter().enumerate() {
        for (j, b) in info.try_blocks.iter().enumerate().skip(i + 1) {
            let apart = a.catch_high < b.try_low || b.catch_high < a.try_low;
            let b_try = a.try_low <= b.try_low && b.catch_high <= a.try_high;
            let b_catch = a.try_high < b.try_low && b.catch_high <= a.catch_high;
            let a_try = b.try_low <= a.try_low && a.catch_high <= b.try_high;
            let a_catch = b.try_high < a.try_low && a.catch_high <= b.catch_high;
            if !(apart || b_try || b_catch || a_try || a_catch) {
                return Err(format!("C++ EH try blocks {i} and {j} overlap"));
            }
            if b_try {
                return Err(format!("C++ EH try block {j} is nested in try block {i} but comes after it"));
            }
            if a_catch {
                return Err(format!("C++ EH try block {i} is nested in the handlers of try block {j} but comes before it"));
            }
        }
    }
    let mut last = None;
    for &(ip, state) in &info.ip_to_state {
        if last.is_some_and(|l| ip <= l) || ip as usize >= code_len || !(-1..states).contains(&state) {
            return Err(format!("bad C++ EH IP-to-state entry {ip}: {state}"));
        }
        last = Some(ip);
    }
    Ok(())
}

/// The COFF relocation type for `kind` applied to the instruction `word`.
fn aarch64_reloc(kind: RelocKind, word: u32) -> Option<u16> {
    Some(match kind {
        RelocKind::Arm64Call26 => pe::IMAGE_REL_ARM64_BRANCH26,
        RelocKind::Arm64Page21 => pe::IMAGE_REL_ARM64_PAGEBASE_REL21,
        RelocKind::Arm64PageOff12 => {
            if word & 0x1f00_0000 == 0x1100_0000 {
                pe::IMAGE_REL_ARM64_PAGEOFFSET_12A
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                pe::IMAGE_REL_ARM64_PAGEOFFSET_12L
            } else {
                return None;
            }
        }
        RelocKind::Arm64SecRelHigh12A => pe::IMAGE_REL_ARM64_SECREL_HIGH12A,
        RelocKind::Arm64SecRelLow12A => pe::IMAGE_REL_ARM64_SECREL_LOW12A,
        RelocKind::Abs64 => pe::IMAGE_REL_ARM64_ADDR64,
        // No GOT, no descriptors on COFF.
        _ => return None,
    })
}

/// Writes a relocation's addend into the instruction at `at`: the linker
/// reads the `adrp` immediate as a byte offset from the symbol, and adds
/// the 12-bit immediate of the `add` / load / store to the symbol's page
/// offset.
fn patch_addend(code: &mut [u8], at: usize, kind: RelocKind, addend: i64) -> Result<(), String> {
    let Some(bytes) = code.get_mut(at..at + 4) else { return Err("relocation outside the function".into()) };
    let mut word = u32::from_le_bytes((&*bytes).try_into().unwrap());
    match kind {
        RelocKind::Arm64Page21 => {
            if !(-(1 << 20)..(1 << 20)).contains(&addend) {
                return Err(format!("addend {addend} does not fit an adrp"));
            }
            let imm = addend as u32 & 0x1f_ffff;
            word = (word & !0x60ff_ffe0) | ((imm & 3) << 29) | ((imm >> 2) << 5);
        }
        RelocKind::Arm64PageOff12 if word & 0x1f00_0000 == 0x1100_0000 => {
            word = (word & !(0xfff << 10)) | ((addend as u32 & 0xfff) << 10);
        }
        RelocKind::Arm64PageOff12 if word & 0x3b00_0000 == 0x3900_0000 => {
            let mut scale = word >> 30;
            if word & 0x0480_0000 == 0x0480_0000 {
                scale += 4;
            }
            if addend & ((1 << scale) - 1) != 0 {
                return Err(format!("addend {addend} is not a multiple of the access size"));
            }
            word = (word & !(0xfff << 10)) | (((addend as u32 & 0xfff) >> scale) << 10);
        }
        _ => return Err(format!("addend on {kind:?} is not supported in COFF")),
    }
    bytes.copy_from_slice(&word.to_le_bytes());
    Ok(())
}

// ------------------------------------------------------------ .xdata

/// First register of each callee-saved pair, by compact-unwind bit: x19..x27
/// (unwind code register index = register - 19), d8..d14 (index = d - 8).
const PAIRS: [(u32, bool, u8); 9] = [
    (0x001, false, 0),
    (0x002, false, 2),
    (0x004, false, 4),
    (0x008, false, 6),
    (0x010, false, 8),
    (0x100, true, 0),
    (0x200, true, 2),
    (0x400, true, 4),
    (0x800, true, 6),
];

/// The `.xdata` record of an AArch64 function, from the frame description
/// in its compact unwind encoding (`None`: a leaf that keeps `lr` and `sp`,
/// which needs no record). With `ms_frame` the backend's prologue is
///
/// ```text
///   stp  a_n, b_n, [sp, #-(16 + cs + home)]!  // fp/lr if there are no pairs
///   stp  a_k, b_k, [sp, #cs - 16(k+1)]    // remaining pairs, k = 0..n-1
///   stp  x29, x30, [sp, #cs]
///   add  x29, sp, #cs                     // mov x29, sp when cs = 0
/// ```
///
/// The optional 64-byte home area holds the incoming variadic registers.
/// Its size only changes the first pre-indexed save. There is
/// one unwind code per instruction. What follows (`sub sp`, stack probes,
/// realignment) needs no code: unwinding restores `sp` from `x29`.
/// Epilogues use one code per restore instruction, in machine-code order.
fn xdata(enc: u32, code_len: usize, varargs_home: bool, reset_sp: bool, epilogues: &[u32]) -> Result<Option<Vec<u8>>, String> {
    match enc & 0x0f00_0000 {
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Ok(None),
        0x0400_0000 => {}
        _ => return Err(format!("unwind encoding {enc:#x} has no Windows form")),
    }
    let words = code_len / 4;
    if words >= 1 << 18 {
        return Err("function too large for one unwind record".into());
    }
    let pairs: Vec<(bool, u8)> = PAIRS.iter().filter(|(bit, ..)| enc & bit != 0).map(|&(_, fp, x)| (fp, x)).collect();
    let n = pairs.len() as u32;
    let cs = 16 * n;
    let allocation = 16 + cs + if varargs_home { 64 } else { 0 };
    // Codes in prologue order, reversed at the end.
    let mut prologue: Vec<Vec<u8>> = Vec::new();
    let pair = |(fp, x): (bool, u8), pre: bool, z: u32| -> Vec<u8> {
        // save_regp 110010xx xxzzzzzz / save_regp_x 110011xx xxzzzzzz
        // save_fregp 1101100x xxzzzzzz / save_fregp_x 1101101x xxzzzzzz
        let op = match (fp, pre) {
            (false, false) => 0xC8,
            (false, true) => 0xCC,
            (true, false) => 0xD8,
            (true, true) => 0xDA,
        };
        vec![op | (x >> 2), ((x & 3) << 6) | z as u8]
    };
    if n == 0 {
        prologue.push(vec![0x80 | (allocation / 8 - 1) as u8]); // save_fplr_x
    } else {
        prologue.push(pair(pairs[n as usize - 1], true, allocation / 8 - 1));
        for k in 0..n - 1 {
            prologue.push(pair(pairs[k as usize], false, (cs - 16 * (k + 1)) / 8));
        }
        prologue.push(vec![0x40 | (cs / 8) as u8]); // save_fplr: [sp, #cs]
    }
    prologue.push(if cs == 0 { vec![0xE1] } else { vec![0xE2, (cs / 8) as u8] }); // set_fp / add_fp
    let mut codes: Vec<u8> = prologue.iter().rev().flatten().copied().collect();
    codes.push(0xE4); // end (ret or tail branch)
    let mut ep_index = 0;
    if !epilogues.is_empty() {
        // restore_frame loads fp/lr first, then the regular pairs in
        // their storage order, then the pair that advances sp.
        let mut ep = Vec::new();
        if reset_sp {
            ep.extend_from_slice(prologue.last().unwrap());
        }
        if n > 0 {
            ep.extend_from_slice(&prologue[n as usize]); // fp/lr
            for code in &prologue[1..n as usize] {
                ep.extend_from_slice(code);
            }
        }
        ep.extend_from_slice(&prologue[0]); // post-indexed pair
        ep.push(0xE4);
        ep_index = codes.windows(ep.len()).position(|s| s == ep).unwrap_or_else(|| {
            let at = codes.len();
            codes.extend_from_slice(&ep);
            at
        }) as u32;
    }
    while codes.len() % 4 != 0 {
        codes.push(0xE3); // nop
    }
    let count = u16::try_from(epilogues.len()).map_err(|_| "too many epilogues for one unwind record")? as u32;
    let code_words = codes.len() as u32 / 4;
    let mut out = Vec::new();
    if count <= 31 && code_words <= 31 {
        out.extend_from_slice(&(words as u32 | count << 22 | code_words << 27).to_le_bytes());
    } else {
        out.extend_from_slice(&(words as u32).to_le_bytes());
        out.extend_from_slice(&(count | code_words << 16).to_le_bytes());
    }
    for &start in epilogues {
        out.extend_from_slice(&((start / 4) | (ep_index << 22)).to_le_bytes());
    }
    out.extend_from_slice(&codes);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, RelocKind as K, RelocTarget};
    use object::{Object as _, ObjectComdat as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags as RF};

    #[test]
    fn amd64_section_addends_and_unwind_handler() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let ext = m.declare_func("ext", Default::default(), Linkage::Import);
        let tls = m.declare_data("tls_var", Linkage::Import, DataKind::ThreadLocal);
        let body = CompiledFunction {
            code: vec![0; 16], align: 16, num_insts: 3, lines: vec![],
            relocs: vec![
                Reloc { offset: 1, kind: K::X86CallPc32, target: RelocTarget::Func(ext), addend: 0 },
                Reloc { offset: 8, kind: K::X86SecRel32, target: RelocTarget::Data(tls), addend: 24 },
            ],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 1, 1, 0, 1, 0x50, 0, 0], code_len: 13, ranges: vec![], cxx: None },
            lsda: vec![0xff, 0xff, 1, 0],
            cold: false,
        };
        let t = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let bytes = write(&t, &m.decls, &[(f, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.architecture(), Architecture::X86_64);
        let section = |name| obj.section_by_name(name).unwrap();
        let relocs = |name| section(name).relocations().map(|(off, r)| {
            let RF::Coff { typ } = r.flags() else { panic!() };
            let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
            (off, typ, obj.symbol_by_index(sym).unwrap().name().unwrap())
        }).collect::<Vec<_>>();
        assert_eq!(relocs(".text"), [(1, pe::IMAGE_REL_AMD64_REL32, "ext"), (8, pe::IMAGE_REL_AMD64_SECREL, "tls_var")]);
        assert_eq!(&section(".text").data().unwrap()[8..12], &24u32.to_le_bytes());
        assert_eq!(relocs(".pdata"), [(0, pe::IMAGE_REL_AMD64_ADDR32NB, "f"), (4, pe::IMAGE_REL_AMD64_ADDR32NB, "f"),
                                       (8, pe::IMAGE_REL_AMD64_ADDR32NB, ".xdata")]);
        assert_eq!(&section(".pdata").data().unwrap()[4..8], &13u32.to_le_bytes());
        assert_eq!(relocs(".xdata"), [(8, pe::IMAGE_REL_AMD64_ADDR32NB, "rust_eh_personality")]);
        let xdata = section(".xdata").data().unwrap();
        assert_eq!(xdata[0], 1 | (3 << 3));
        assert_eq!(&xdata[12..], &[0xff, 0xff, 1, 0]);
    }

    #[test]
    fn amd64_shared_exception_records_include_the_handler_and_lsda() {
        let mut m = forge_ir::Module::new();
        let mut funcs = Vec::new();
        for (name, landing_pad) in [("a", 4), ("b", 4), ("c", 8)] {
            let id = m.declare_func(name, Default::default(), Linkage::Export);
            funcs.push((id, CompiledFunction {
                code: vec![0x90; 12],
                unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 12, ranges: vec![], cxx: None },
                lsda: forge_codegen::build_lsda(&mut [forge_codegen::CallSite {
                    start: 0, len: 4, pad: landing_pad, catch: false,
                }], 12),
                ..Default::default()
            }));
        }
        let t = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let bytes = write(&t, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let records: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".pdata")).map(|s| {
            let (_, r) = s.relocations().find(|&(off, _)| off == 8).unwrap();
            let object::RelocationTarget::Symbol(id) = r.target() else { panic!() };
            obj.symbol_by_index(id).unwrap().section_index().unwrap()
        }).collect();
        assert_eq!(records.len(), 3);
        assert_eq!(records[0], records[1]);
        assert_ne!(records[0], records[2]);
        for (i, sec) in records.into_iter().enumerate() {
            let x = obj.section_by_index(sec).unwrap();
            assert_eq!(x.data().unwrap()[0], 1 | (3 << 3));
            assert_eq!(&x.data().unwrap()[8..], funcs[i].1.lsda);
            assert_eq!(x.relocations().map(|(off, _)| off).collect::<Vec<_>>(), [4]);
        }
    }

    #[test]
    fn amd64_further_unwind_ranges_get_their_own_pdata_entries() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let funclet = vec![1, 6, 2, 0, 6, 0x32, 1, 0x50];
        let range = |start, end| forge_codegen::Win64Range { start, end, record: funclet.clone(), handler: false };
        let body = CompiledFunction {
            code: vec![0x90; 48],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 16, ranges: vec![range(16, 30), range(30, 40)], cxx: None },
            ..Default::default()
        };
        let t = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&t, &m.decls, &[(f, body.clone())], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let section = |name| obj.section_by_name(name).unwrap();
        // Each entry: begin, end (both `f` plus the addend in place) and the
        // record in `.xdata`.
        let pdata = section(".pdata");
        let words: Vec<u32> = pdata.data().unwrap().chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(words, [0, 16, 0, 16, 30, 8, 30, 40, 8]);
        let targets: Vec<_> = pdata.relocations().map(|(off, r)| {
            let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
            (off, obj.symbol_by_index(sym).unwrap().name().unwrap())
        }).collect();
        assert_eq!(targets, [(0, "f"), (4, "f"), (8, ".xdata"), (12, "f"), (16, "f"), (20, ".xdata"), (24, "f"), (28, "f"), (32, ".xdata")]);
        assert_eq!(section(".xdata").data().unwrap(), [vec![1, 4, 1, 0, 4, 0x42, 0, 0], funclet.clone()].concat());
        // Both unwind sections go with the function's COMDAT.
        let text = section(".text").index();
        for name in [".pdata", ".xdata"] {
            let group = obj.comdats().find(|c| c.sections().any(|s| s == section(name).index())).unwrap();
            assert!(group.sections().any(|s| s == text), "{name}");
        }
        // Ranges must follow the function's own code, in order, inside it.
        for ranges in [vec![range(8, 30)], vec![range(30, 40), range(16, 30)], vec![range(16, 16)], vec![range(40, 49)]] {
            let mut bad = body.clone();
            let UnwindInfo::WindowsX64 { ranges: r, .. } = &mut bad.unwind else { unreachable!() };
            *r = ranges;
            let e = write(&t, &m.decls, &[(f, bad)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err();
            assert!(e.0.contains("unwind range"), "{}", e.0);
        }
    }

    /// A parent (0..32), a cleanup funclet (32..44) and a catch funclet
    /// (44..60) with the tables LLVM emits for one `catch_unwind` around a
    /// call and a cleanup outside it.
    fn cxx_function(m: &mut forge_ir::Module) -> (FuncId, CompiledFunction) {
        use forge_codegen::{CxxHandler, CxxTryBlock, CxxUnwindEntry};
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let ty = m.declare_data("rust_panic_type", Linkage::Import, DataKind::ReadOnly);
        let funclet = vec![1, 6, 2, 0, 6, 0x32, 1, 0x50];
        let range = |start, end, handler| Win64Range { start, end, record: funclet.clone(), handler };
        let handler = |adjectives, type_descriptor, catch_obj| CxxHandler { adjectives, type_descriptor, catch_obj, handler: 44, frame: 56 };
        let cxx = CxxFuncInfo {
            unwind_map: vec![
                CxxUnwindEntry { to_state: -1, action: None },
                CxxUnwindEntry { to_state: -1, action: None },
                CxxUnwindEntry { to_state: -1, action: Some(32) },
            ],
            try_blocks: vec![CxxTryBlock { try_low: 0, try_high: 0, catch_high: 1, handlers: vec![handler(8, Some(ty), 80), handler(64, None, 0)] }],
            ip_to_state: vec![(0, -1), (8, 0), (14, 2), (20, -1), (44, 1)],
            unwind_help: 72,
        };
        let body = CompiledFunction {
            code: vec![0x90; 64],
            unwind: UnwindInfo::WindowsX64 {
                record: vec![1, 4, 1, 0, 4, 0x42, 0, 0],
                code_len: 32,
                ranges: vec![range(32, 44, false), range(44, 60, true)],
                cxx: Some(Box::new(cxx)),
            },
            ..Default::default()
        };
        (f, body)
    }

    #[test]
    fn amd64_cxx_eh_tables_follow_the_records() {
        let mut m = forge_ir::Module::new();
        let (f, body) = cxx_function(&mut m);
        let t = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&t, &m.decls, &[(f, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let xdata = obj.section_by_name(".xdata").unwrap();
        let data = xdata.data().unwrap();
        let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        // Every image-relative word: its symbol and the addend in place.
        let rvas: Vec<_> = xdata.relocations().map(|(off, r)| {
            assert_eq!(r.flags(), RF::Coff { typ: pe::IMAGE_REL_AMD64_ADDR32NB });
            let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
            (off, obj.symbol_by_index(sym).unwrap().name().unwrap(), word(off as usize))
        }).collect();
        let base = 40;
        // The parent's record and the catch funclet's get EHANDLER | UHANDLER
        // and name the handler and the table; the cleanup funclet's does not.
        assert_eq!(data[..8], [0x19, 4, 1, 0, 4, 0x42, 0, 0]);
        assert_eq!(data[16..24], [1, 6, 2, 0, 6, 0x32, 1, 0x50]);
        assert_eq!(data[24..32], [0x19, 6, 2, 0, 6, 0x32, 1, 0x50]);
        assert_eq!(
            rvas,
            [
                (8, "__CxxFrameHandler3", 0),
                (32, "__CxxFrameHandler3", 0),
                (12, ".xdata", base),
                (36, ".xdata", base),
                // FuncInfo: unwind map, try map, IP-to-state map.
                (48, ".xdata", base + 40),
                (56, ".xdata", base + 64),
                (64, ".xdata", base + 124),
                // The cleanup of state 2.
                (100, "f", 32),
                // The handlers of the try block.
                (120, ".xdata", base + 84),
                (128, "rust_panic_type", 0),
                (136, "f", 44),
                (156, "f", 44),
                // IP-to-state.
                (164, "f", 0),
                (172, "f", 8),
                (180, "f", 14),
                (188, "f", 20),
                (196, "f", 44),
            ]
        );
        let words: Vec<i32> = data[base as usize..].chunks(4).map(|w| i32::from_le_bytes(w.try_into().unwrap())).collect();
        // Words with a relocation hold their addend (an `.xdata` or code offset).
        #[rustfmt::skip]
        assert_eq!(words, [
            0x1993_0522, 3, 80, 1, 104, 5, 164, 72, 0, 1, // FuncInfo
            -1, 0, -1, 0, -1, 32,                         // unwind map
            0, 0, 1, 2, 124,                              // try map
            8, 0, 80, 44, 56, 64, 0, 0, 44, 56,          // handlers
            0, -1, 8, 0, 14, 2, 20, -1, 44, 1,           // IP-to-state
        ]);
        // Three .pdata entries, the second and third for the funclets.
        let pdata = obj.section_by_name(".pdata").unwrap().data().unwrap();
        let entries: Vec<u32> = pdata.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(entries, [0, 32, 0, 32, 44, 16, 44, 60, 24]);
    }

    #[test]
    fn amd64_cxx_eh_tables_are_checked() {
        use forge_codegen::CxxUnwindEntry;
        let msvc = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let gnu = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let arm64_msvc = Triple::parse("aarch64-pc-windows-msvc").unwrap();
        let mut m = forge_ir::Module::new();
        let (f, body) = cxx_function(&mut m);
        let check = |t: &Triple, change: &dyn Fn(&mut Vec<Win64Range>, &mut CxxFuncInfo)| {
            let mut bad = body.clone();
            let UnwindInfo::WindowsX64 { ranges, cxx: Some(cxx), .. } = &mut bad.unwind else { unreachable!() };
            change(ranges, cxx);
            if cxx.unwind_map.is_empty() {
                let UnwindInfo::WindowsX64 { cxx, .. } = &mut bad.unwind else { unreachable!() };
                *cxx = None;
            }
            write(t, &m.decls, &[(f, bad)], &ObjectOptions { unwind_info: true, ..Default::default() }).map(|_| ()).map_err(|e| e.0)
        };
        assert_eq!(check(&msvc, &|_, _| {}), Ok(()));
        let fails = |t: &Triple, change: &dyn Fn(&mut Vec<Win64Range>, &mut CxxFuncInfo), message: &str| {
            let e = check(t, change).unwrap_err();
            assert!(e.contains(message), "{e}");
        };
        fails(&gnu, &|_, _| {}, "C++ EH tables need an x86_64 MSVC target");
        fails(&arm64_msvc, &|_, _| {}, "C++ EH tables need an x86_64 MSVC target");
        // States unwind towards -1.
        fails(&msvc, &|_, c| c.unwind_map[1].to_state = 1, "state 1 unwinds to state 1");
        fails(&msvc, &|_, c| c.unwind_map[0].to_state = -2, "state 0 unwinds to state -2");
        // Cleanups and handlers start funclets of their kind.
        fails(&msvc, &|_, c| c.unwind_map[2] = CxxUnwindEntry { to_state: -1, action: Some(44) }, "cleanup at 44");
        fails(&msvc, &|_, c| c.unwind_map[2].action = Some(36), "cleanup at 36");
        fails(&msvc, &|_, c| c.try_blocks[0].handlers[1].handler = 32, "handler at 32");
        fails(&msvc, &|r, _| r[1].handler = false, "handler at 44");
        // Try blocks lie inside the states.
        fails(&msvc, &|_, c| c.try_blocks[0].catch_high = 3, "bad C++ EH try block");
        fails(&msvc, &|_, c| c.try_blocks[0].try_high = 1, "bad C++ EH try block");
        fails(&msvc, &|_, c| c.try_blocks[0].handlers.clear(), "bad C++ EH try block");
        // Nested try blocks come in LLVM's order and may not partially overlap.
        let nested = |try_low, try_high, catch_high| forge_codegen::CxxTryBlock { try_low, try_high, catch_high, handlers: vec![forge_codegen::CxxHandler { adjectives: 64, type_descriptor: None, catch_obj: 0, handler: 44, frame: 56 }] };
        let six = |c: &mut CxxFuncInfo| c.unwind_map = vec![CxxUnwindEntry { to_state: -1, action: None }; 6];
        assert_eq!(check(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(1, 1, 2), nested(0, 2, 5), nested(4, 4, 5)] }), Ok(()));
        fails(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(0, 2, 5), nested(1, 1, 2)] }, "try block 1 is nested in try block 0 but comes after it");
        fails(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(4, 4, 5), nested(0, 2, 5)] }, "try block 0 is nested in the handlers of try block 1");
        fails(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(0, 1, 2), nested(1, 2, 3)] }, "try blocks 0 and 1 overlap");
        fails(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(0, 2, 5), nested(1, 1, 3)] }, "try blocks 0 and 1 overlap");
        fails(&msvc, &|_, c| { six(c); c.try_blocks = vec![nested(0, 1, 2), nested(0, 1, 2)] }, "try blocks 0 and 1 overlap");
        // IP-to-state is ordered and inside the code.
        fails(&msvc, &|_, c| c.ip_to_state[2].0 = 8, "IP-to-state entry 8");
        fails(&msvc, &|_, c| c.ip_to_state.push((64, -1)), "IP-to-state entry 64");
        fails(&msvc, &|_, c| c.ip_to_state[1].1 = 3, "IP-to-state entry 8: 3");
        // A catch funclet needs the tables.
        fails(&msvc, &|_, c| *c = CxxFuncInfo::default(), "has a handler but the function has no C++ EH tables");
    }

    #[test]
    fn amd64_malformed_unwind_records_return_err() {
        let msvc = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = forge_ir::Module::new();
        let (f, body) = cxx_function(&mut m);
        let opts = ObjectOptions { unwind_info: true, ..Default::default() };
        let bad_records = [
            vec![],
            vec![1, 0, 0],
            vec![1, 4, 2, 0, 4, 0x42],
            vec![0x19, 4, 1, 0, 4, 0x42, 0, 0],
        ];
        for rec in &bad_records {
            let mut bad = body.clone();
            let UnwindInfo::WindowsX64 { record, .. } = &mut bad.unwind else { unreachable!() };
            *record = rec.clone();
            let e = write(&msvc, &m.decls, &[(f, bad)], &opts).unwrap_err();
            assert!(e.0.contains("malformed Win64 unwind record"), "{rec:?}: {}", e.0);
        }
        for idx in [0, 1] {
            for rec in &bad_records {
                let mut bad = body.clone();
                let UnwindInfo::WindowsX64 { ranges, .. } = &mut bad.unwind else { unreachable!() };
                ranges[idx].record = rec.clone();
                let e = write(&msvc, &m.decls, &[(f, bad)], &opts).unwrap_err();
                assert!(e.0.contains("malformed Win64 unwind record"), "range {idx} {rec:?}: {}", e.0);
            }
        }
    }

    #[test]
    fn amd64_cxx_parent_record_does_not_split_plain_function_xdata() {
        let msvc = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = forge_ir::Module::new();
        let (f, cxx_body) = cxx_function(&mut m);
        let plain = m.declare_func("plain", Default::default(), Linkage::Export);
        let UnwindInfo::WindowsX64 { ref record, .. } = cxx_body.unwind else { unreachable!() };
        let plain_body = CompiledFunction {
            code: vec![0x90; 16],
            unwind: UnwindInfo::WindowsX64 { record: record.clone(), code_len: 16, ranges: vec![], cxx: None },
            ..Default::default()
        };
        let bytes = write(
            &msvc,
            &m.decls,
            &[(f, cxx_body), (plain, plain_body)],
            &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() },
        )
        .unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // No standalone shared-record `.Lu*` COMDAT should be created.
        assert!(!obj.symbols().any(|s| s.name().is_ok_and(|n| n.starts_with(".Lu"))));
        // `plain`'s `.xdata` stays in `plain`'s own COMDAT group.
        let plain_sym = obj.symbols().find(|s| s.name() == Ok("plain")).unwrap();
        let plain_text = plain_sym.section_index().unwrap();
        let plain_pdata = obj.sections().find(|s| {
            s.name() == Ok(".pdata")
                && s.relocations().any(|(off, r)| {
                    off == 0
                        && matches!(r.target(), object::RelocationTarget::Symbol(sym) if obj.symbol_by_index(sym).unwrap().name() == Ok("plain"))
                })
        }).unwrap();
        let (_, xrel) = plain_pdata.relocations().find(|&(off, _)| off == 8).unwrap();
        let object::RelocationTarget::Symbol(xsym) = xrel.target() else { panic!() };
        let plain_xdata = obj.symbol_by_index(xsym).unwrap().section_index().unwrap();
        let group = obj.comdats().find(|c| c.sections().any(|s| s == plain_text)).unwrap();
        assert!(group.sections().any(|s| s == plain_xdata));
    }

    #[test]
    fn amd64_folded_exports_share_code_and_unwind() {
        let mut m = forge_ir::Module::new();
        let first = m.declare_func("first", Default::default(), Linkage::Local);
        let alias = m.declare_func("alias", Default::default(), Linkage::Export);
        let weak = m.declare_func("weak", Default::default(), Linkage::Weak);
        let body = CompiledFunction {
            code: vec![0xc3],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 1, ranges: vec![], cxx: None },
            ..Default::default()
        };
        let funcs = [(first, body.clone()), (alias, body.clone()), (weak, body)];
        let target = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let opts = ObjectOptions { fold_identical: true, unwind_info: true, ..Default::default() };
        let bytes = write(&target, &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let location = |name| {
            let sym = obj.symbol_by_name(name).unwrap();
            (sym.section_index().unwrap(), sym.address())
        };
        assert_eq!(location("first"), location("alias"));
        assert_ne!(location("first"), location("weak"));
        assert_eq!(obj.sections().filter(|s| s.name() == Ok(".pdata")).count(), 2);
        assert_eq!(obj.sections().filter(|s| s.name() == Ok(".xdata")).count(), 1);
    }

    #[test]
    fn packed_private_functions_keep_their_own_runtime_ranges() {
        let mut m = forge_ir::Module::new();
        m.decls.whole_program = true;
        let first = m.declare_func("first", Default::default(), Linkage::Local);
        let second = m.declare_func("second", Default::default(), Linkage::Local);
        let alias = m.declare_func("alias", Default::default(), Linkage::Export);
        let distinct = m.declare_func("distinct", Default::default(), Linkage::Export);
        let leaf = CompiledFunction {
            code: vec![0xc3], align: 4,
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 1, ranges: vec![], cxx: None },
            ..Default::default()
        };
        let caller = CompiledFunction {
            code: vec![0xe8, 0, 0, 0, 0, 0xc3],
            relocs: vec![Reloc { offset: 1, kind: K::X86CallPc32, target: RelocTarget::Func(second), addend: 0 }],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 6, ranges: vec![], cxx: None },
            ..leaf.clone()
        };
        let independent = CompiledFunction { code: vec![0xcc, 0xc3], ..leaf.clone() };
        let funcs = [(first, caller.clone()), (second, leaf), (alias, caller), (distinct, independent)];
        let target = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let opts = ObjectOptions { fold_identical: true, unwind_info: true, ..Default::default() };
        let bytes = write(&target, &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let sym = |n| obj.symbol_by_name(n).unwrap();
        let first = sym("first");
        let second = sym("second");
        assert_eq!(first.section_index(), second.section_index());
        assert_eq!(first.section_index(), sym("alias").section_index());
        assert_eq!(first.address(), sym("alias").address());
        assert_eq!(second.address(), 8);
        assert_ne!(first.section_index(), sym("distinct").section_index());
        let ranges = obj.sections().find(|s| s.name() == Ok(".pdata") && s.size() == 24).unwrap();
        let bounds: Vec<_> = ranges.relocations().filter(|(off, _)| off % 12 != 8).map(|(off, r)| {
            let object::RelocationTarget::Symbol(id) = r.target() else { panic!() };
            let addend = &ranges.data().unwrap()[off as usize..][..4];
            obj.symbol_by_index(id).unwrap().address() + u64::from(u32::from_le_bytes(addend.try_into().unwrap()))
        }).collect();
        assert_eq!(bounds, [0, 6, 8, 9]);
    }

    #[test]
    fn amd64_anonymous_data_keeps_a_discardable_section() {
        let mut m = forge_ir::Module::new();
        let name = "__forge_alloc.0123456789";
        let data = m.declare_data(name, Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(data, 4, vec![1, 2, 3, 4], vec![]);
        let target = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let bytes = write(&target, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let section = obj.section_by_name(".rdata").unwrap();
        let object::SectionFlags::Coff { characteristics } = section.flags() else { panic!() };
        assert_ne!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0);
        assert_eq!(section.data().unwrap(), &[1, 2, 3, 4]);
        assert!(obj.symbol_by_name(name).is_none());
    }

    #[test]
    fn only_constants_kept_by_the_same_section_share_a_comdat() {
        let m = forge_ir::parse::parse_module(r#"
data @__forge_alloc.a local rodata align 1 = "a"
data @__forge_alloc.b local rodata align 1 = "b"
data @__forge_alloc.c local rodata align 1 = "c"
data @__forge_alloc.d local rodata align 1 = "d"
data @__forge_alloc.e local rodata align 1 = "a"
data @__forge_alloc.f local rodata align 1 = "f"
data @__forge_alloc.g local rodata align 1 = "g"
data @first export rodata align 8 zero 48 reloc 0 @__forge_alloc.a reloc 8 @__forge_alloc.b reloc 16 @__forge_alloc.c reloc 24 @__forge_alloc.f reloc 32 @__forge_alloc.g reloc 40 @__forge_alloc.g
data @second export rodata align 8 zero 24 reloc 0 @__forge_alloc.d reloc 8 @__forge_alloc.g reloc 16 @__forge_alloc.c
data @third export rodata align 8 zero 8 reloc 0 @__forge_alloc.e
"#).unwrap();
        let target = Triple::parse("x86_64-pc-windows-gnu").unwrap();
        let bytes = write(&target, &m.decls, &[], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // The reference to the folded copy of a in third also keeps a.
        let sections: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".rdata")).map(|s| s.data().unwrap()).collect();
        assert_eq!(sections, [b"a".as_slice(), b"bf", b"cg", b"d"]);
        // The pointer to f names the packed section plus one byte.
        let first = obj.section_by_name(".rdata$first").unwrap();
        assert_eq!(&first.data().unwrap()[24..32], &1u64.to_le_bytes());
        let (_, reloc) = first.relocations().find(|(off, _)| *off == 24).unwrap();
        let object::RelocationTarget::Symbol(id) = reloc.target() else { panic!() };
        let sec = obj.symbol_by_index(id).unwrap().section_index().unwrap();
        assert_eq!(obj.section_by_index(sec).unwrap().data().unwrap(), b"bf");
    }

    #[test]
    fn unwind_records() {
        // Leaf that keeps sp and lr: no record.
        assert_eq!(xdata(0x0200_0000, 8, false, false, &[]).unwrap(), None);
        // stp x29, x30, [sp, #-16]! / mov x29, sp
        let r = xdata(0x0400_0000, 8, false, false, &[]).unwrap().unwrap();
        assert_eq!(u32::from_le_bytes(r[..4].try_into().unwrap()), 2 | (1 << 27));
        assert_eq!(r[4..], [0xE1, 0x81, 0xE4, 0xE3]);
        // stp d8, d9, [sp, #-48]! / stp x19, x20, [sp, #16] / stp x29, x30, [sp, #32] / add x29, sp, #32
        let r = xdata(0x0400_0101, 48, false, false, &[]).unwrap().unwrap();
        assert_eq!(u32::from_le_bytes(r[..4].try_into().unwrap()), 12 | (2 << 27));
        assert_eq!(r[4..], [0xE2, 4, 0x44, 0xC8, 0x02, 0xDA, 0x05, 0xE4]);
        // x27/x28 and d14/d15 use the top register indices.
        let r = xdata(0x0400_0810, 48, false, false, &[]).unwrap().unwrap();
        assert_eq!(r[4..], [0xE2, 4, 0x44, 0xCA, 0x02, 0xDB, 0x85, 0xE4]);
        assert!(xdata(0x0300_0000, 8, false, false, &[]).is_err());
    }

    #[test]
    fn arm64_xdata_marks_the_exception_handler() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let cf = CompiledFunction {
            code: 0xD65F_03C0u32.to_le_bytes().to_vec(),
            align: 4,
            unwind: UnwindInfo::WindowsArm64 { frame: 0x0400_0000, varargs_home: false, reset_sp: false, epilogues: Vec::new().into() },
            lsda: vec![0xff, 0xff, 0x01, 0x00],
            num_insts: 1,
            ..Default::default()
        };
        // Not MSVC: the Itanium LSDA goes after the handler RVA.
        let target = Triple::parse("aarch64-pc-windows-gnu").unwrap();
        let bytes = write(&target, &m.decls, &[(f, cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let xdata = obj.section_by_name(".xdata").unwrap();
        let header = u32::from_le_bytes(xdata.data().unwrap()[..4].try_into().unwrap());
        assert_ne!(header & (1 << 20), 0, "the X bit marks the exception handler RVA");
        assert!(
            xdata.relocations().any(|(_, r)| matches!(r.flags(), RF::Coff { typ } if typ == pe::IMAGE_REL_ARM64_ADDR32NB)),
            "the handler RVA follows the unwind codes"
        );
    }

    #[test]
    fn windows_variadic_register_home_unwinds() {
        // With no saved pairs, fp/lr pop 16 + 64 bytes in the epilogue.
        let record = xdata(0x0400_0000, 64, true, true, &[48]).unwrap().unwrap();
        assert_eq!(&record[8..], &[0xe1, 0x89, 0xe4, 0xe3]);
        // With a GPR pair, fp/lr keep their normal offset. The pair pops
        // 96 bytes, recovering both the registers and the caller's sp.
        let record = xdata(0x0400_0001, 64, true, true, &[48]).unwrap().unwrap();
        assert_eq!(&record[8..14], &[0xe2, 2, 0x42, 0xcc, 11, 0xe4]);
    }

    #[test]
    fn windows_epilogue_scopes() {
        // Two saved GPR pairs plus an FPR pair, without the sp reset.
        // The two middle pairs are restored in emitter order, which is
        // different from reversing their prologue instructions.
        let r = xdata(0x0400_0103, 320, false, false, &[80, 192]).unwrap().unwrap();
        let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        assert_eq!((word(&r[..4]) >> 22) & 31, 2);
        let a = word(&r[4..8]);
        let b = word(&r[8..12]);
        assert_eq!((a & 0x3ffff, b & 0x3ffff), (20, 48));
        assert_eq!(a >> 22, b >> 22);
        let index = 12 + (a >> 22) as usize;
        assert_eq!(&r[index..index + 8], &[0x46, 0xc8, 4, 0xc8, 0x82, 0xda, 7, 0xe4]);
        // Extended count, full mirror of a single fp/lr save and sp reset.
        let starts: Vec<_> = (0..40).map(|i| 16 + i * 12).collect();
        let r = xdata(0x0400_0000, 512, false, true, &starts).unwrap().unwrap();
        assert_eq!(word(&r[..4]), 128);
        assert_eq!(word(&r[4..8]), 40 | 1 << 16);
        assert_eq!(word(&r[8..12]), 4);
        assert_eq!(word(&r[164..168]), starts[39] / 4);
    }

    #[test]
    fn addends_go_into_instructions() {
        let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        let mut code: Vec<u8> = [0x9000_0008u32, 0x9100_0108, 0xB940_0108].iter().flat_map(|w| w.to_le_bytes()).collect();
        patch_addend(&mut code, 0, K::Arm64Page21, 0x12345).unwrap();
        patch_addend(&mut code, 4, K::Arm64PageOff12, 0x12345).unwrap();
        patch_addend(&mut code, 8, K::Arm64PageOff12, 0x12348).unwrap();
        // adrp: immlo = low 2 bits, immhi = the rest; add: low 12 bits; ldr w: scaled by 4.
        assert_eq!(word(&code, 0), 0x9000_0008 | (1 << 29) | (0x48D1 << 5));
        assert_eq!(word(&code, 4), 0x9100_0108 | (0x345 << 10));
        assert_eq!(word(&code, 8), 0xB940_0108 | ((0x348 >> 2) << 10));
        let mut code: Vec<u8> = [0x9000_0008u32, 0x9100_0108].iter().flat_map(|w| w.to_le_bytes()).collect();
        patch_addend(&mut code, 0, K::Arm64Page21, -8).unwrap();
        patch_addend(&mut code, 4, K::Arm64PageOff12, -8).unwrap();
        assert_eq!(word(&code, 0), 0x9000_0008 | (0x7_FFFE << 5));
        assert_eq!(word(&code, 4), 0x9100_0108 | (0xFF8 << 10));
        assert!(patch_addend(&mut code, 0, K::Arm64Page21, 1 << 20).is_err());
        assert!(patch_addend(&mut code, 0, K::Arm64Call26, 4).is_err());
    }

    #[test]
    fn sections_symbols_relocations() {
        let m = forge_ir::parse::parse_module(
            r#"
decl @ext(i64) -> i64 import
decl @unused(i64) -> i64 import
data @msg local rodata align 1 = "hi\00"
data @tl hidden tls align 8 = "\07\00\00\00\00\00\00\00"
data @tab hidden rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @g
func @f(i64) -> i64 export {
block0(v0: i64):
  return v0
}
func @g(i64) -> i64 weak {
block0(v0: i64):
  return v0
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let r = |offset: u32, kind, target, addend| Reloc { offset, kind, target, addend };
        let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let f = CompiledFunction {
            lines: Vec::new(),
            code: words(&[0x9400_0000, 0x9000_0000, 0x9100_0000, 0x9140_0200, 0x9100_0000, 0x1400_0000]),
            relocs: vec![
                r(0, K::Arm64Call26, RelocTarget::Func(func("ext")), 0),
                r(4, K::Arm64Page21, data("msg"), 2),
                r(8, K::Arm64PageOff12, data("msg"), 2),
                r(12, K::Arm64SecRelHigh12A, data("tl"), 0),
                r(16, K::Arm64SecRelLow12A, data("tl"), 0),
                r(20, K::Arm64Call26, RelocTarget::Func(func("ext")), 0),
            ],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0400_0001),
            num_insts: 6,
            lsda: Vec::new(),
            cold: false,
        };
        let g = CompiledFunction { code: words(&[0xD65F_03C0]), relocs: vec![], align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), num_insts: 1, lsda: Vec::new(), lines: Vec::new(), cold: false };
        let triple = Triple::parse("aarch64-pc-windows-msvc").unwrap();
        let bytes = write(&triple, d, &[(func("f"), f), (func("g"), g)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.format(), obj.architecture()), (BinaryFormat::Coff, Architecture::Aarch64));
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for want in [".text$f", ".text$g", ".rdata$msg", ".rdata$tab", ".tls$", ".xdata", ".pdata"] {
            assert!(names.iter().any(|n| n == want), "{want} not in {names:?}");
        }
        // Only f has unwind info (g is a leaf).
        assert_eq!(names.iter().filter(|n| *n == ".pdata").count(), 1);
        assert!(obj.symbols().all(|s| s.name() != Ok("unused")));
        assert!(obj.symbols().find(|s| s.name() == Ok("ext")).unwrap().is_undefined());
        assert!(obj.symbols().find(|s| s.name() == Ok("f")).unwrap().is_global());
        assert!(obj.symbols().find(|s| s.name() == Ok("msg")).unwrap().is_local());
        let relocs = |sec: &str| -> Vec<(u64, u16, String)> {
            obj.section_by_name(sec)
                .unwrap()
                .relocations()
                .map(|(off, r)| {
                    let RF::Coff { typ } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, typ, obj.symbol_by_index(i).unwrap().name().unwrap().to_string())
                })
                .collect()
        };
        let text: Vec<(u64, u16, &str)> = vec![
            (0, pe::IMAGE_REL_ARM64_BRANCH26, "ext"),
            (4, pe::IMAGE_REL_ARM64_PAGEBASE_REL21, "msg"),
            (8, pe::IMAGE_REL_ARM64_PAGEOFFSET_12A, "msg"),
            (12, pe::IMAGE_REL_ARM64_SECREL_HIGH12A, "tl"),
            (16, pe::IMAGE_REL_ARM64_SECREL_LOW12A, "tl"),
            (20, pe::IMAGE_REL_ARM64_BRANCH26, "ext"),
        ];
        assert_eq!(relocs(".text$f").iter().map(|(o, t, n)| (*o, *t, n.as_str())).collect::<Vec<_>>(), text);
        // The addend 2 sits in the adrp and add immediates.
        let code = obj.section_by_name(".text$f").unwrap().data().unwrap();
        assert_eq!(u32::from_le_bytes(code[4..8].try_into().unwrap()), 0x9000_0000 | (2 << 29));
        assert_eq!(u32::from_le_bytes(code[8..12].try_into().unwrap()), 0x9100_0000 | (2 << 10));
        assert_eq!(relocs(".rdata$tab"), vec![(0, pe::IMAGE_REL_ARM64_ADDR64, "g".to_string())]);
        let pdata = relocs(".pdata");
        assert_eq!(pdata.iter().map(|(o, t, _)| (*o, *t)).collect::<Vec<_>>(), [(0, pe::IMAGE_REL_ARM64_ADDR32NB), (4, pe::IMAGE_REL_ARM64_ADDR32NB)]);
        assert_eq!(pdata[0].2, "f");
    }

    #[test]
    fn amd64_msvc_chkstk_tls_comdat_and_unwind() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let w = m.declare_func("w", Default::default(), Linkage::Weak);
        let tl = m.declare_data("tl_var", Linkage::Local, DataKind::ThreadLocal);
        m.decls.define_data(tl, 8, 7u64.to_le_bytes().to_vec(), Vec::new());
        let f_body = CompiledFunction {
            code: vec![0x90; 24],
            align: 16,
            num_insts: 5,
            lines: vec![],
            relocs: vec![
                Reloc { offset: 2, kind: K::X86CallPc32, target: RelocTarget::LibCall(forge_codegen::LibCall::WinChkstkMsvc), addend: 0 },
                Reloc { offset: 8, kind: K::X86PcRel32, target: RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex), addend: 0 },
                Reloc { offset: 16, kind: K::X86SecRel32, target: RelocTarget::Data(tl), addend: 0 },
            ],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 14, 3, 0, 14, 0x01, 0x04, 0x04, 1, 0x50, 0, 0], code_len: 24, ranges: vec![], cxx: None },
            lsda: Vec::new(),
            cold: false,
        };
        let w_body = CompiledFunction {
            code: vec![0xc3],
            align: 16,
            num_insts: 1,
            unwind: UnwindInfo::None,
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&triple, &m.decls, &[(f, f_body), (w, w_body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.format(), obj.architecture()), (BinaryFormat::Coff, Architecture::X86_64));
        let relocs = |sec_name: &str| {
            obj.section_by_name(sec_name)
                .unwrap()
                .relocations()
                .map(|(off, r)| {
                    let RF::Coff { typ } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
                    (off, typ, obj.symbol_by_index(sym).unwrap().name().unwrap().to_string())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            relocs(".text"),
            vec![
                (2, pe::IMAGE_REL_AMD64_REL32, "__chkstk".to_string()),
                (8, pe::IMAGE_REL_AMD64_REL32, "_tls_index".to_string()),
                (16, pe::IMAGE_REL_AMD64_SECREL, "tl_var".to_string()),
            ]
        );
        assert!(obj.symbol_by_name("___chkstk_ms").is_none());
        assert!(obj.section_by_name(".tls$").is_some());
        let weak_sec = obj.section_by_name(".text$w").unwrap();
        let object::SectionFlags::Coff { characteristics } = weak_sec.flags() else { panic!() };
        assert_ne!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0);
        assert_eq!(
            relocs(".pdata"),
            vec![
                (0, pe::IMAGE_REL_AMD64_ADDR32NB, "f".to_string()),
                (4, pe::IMAGE_REL_AMD64_ADDR32NB, "f".to_string()),
                (8, pe::IMAGE_REL_AMD64_ADDR32NB, ".xdata".to_string()),
            ]
        );
        let xdata = obj.section_by_name(".xdata").unwrap();
        assert_eq!(xdata.data().unwrap()[0], 1); // Version 1, Flags 0
        assert!(xdata.relocations().next().is_none());
        assert!(obj.symbol_by_name("rust_eh_personality").is_none());
    }

    /// The subsections of a `.debug$S`: `(kind, offset of the body, body)`.
    fn codeview_subsections(data: &[u8]) -> Vec<(u32, usize, &[u8])> {
        assert_eq!(data[..4], 4u32.to_le_bytes());
        let mut out = Vec::new();
        let mut at = 4;
        while at < data.len() {
            let kind = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            let len = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize;
            out.push((kind, at + 8, &data[at + 8..at + 8 + len]));
            at = (at + 8 + len).next_multiple_of(4);
        }
        assert_eq!(at, data.len());
        out
    }

    /// The records of a symbol subsection: `(kind, body)`.
    fn codeview_symbols(sub: &[u8]) -> Vec<(u16, Vec<u8>)> {
        let mut out = Vec::new();
        let mut rec = 0;
        while rec < sub.len() {
            let reclen = u16::from_le_bytes(sub[rec..rec + 2].try_into().unwrap()) as usize;
            assert_eq!((reclen + 2) % 4, 0, "records are padded to 4 bytes");
            let kind = u16::from_le_bytes(sub[rec + 2..rec + 4].try_into().unwrap());
            out.push((kind, sub[rec + 4..rec + 2 + reclen].to_vec()));
            rec += 2 + reclen;
        }
        out
    }

    fn words(b: &[u8]) -> Vec<u32> {
        b.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    fn cstr_at(body: &[u8], at: usize) -> &str {
        let end = at + body[at..].iter().position(|&b| b == 0).unwrap();
        std::str::from_utf8(&body[at..end]).unwrap()
    }

    #[test]
    fn msvc_codeview_names_each_function() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let g = m.declare_func("g", Default::default(), Linkage::Local);
        let w = m.declare_func("w", Default::default(), Linkage::Weak);
        let u = m.declare_func("u", Default::default(), Linkage::Export);
        let dbg = |func, name: &str| forge_ir::DebugFunc { func, name: name.into(), linkage_name: String::new(), file: 0, line: 1 };
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge test".into(),
            name: "t".into(),
            comp_dir: r"D:\w".into(),
            files: vec!["src/t.rs".into(), r"C:\rust\core\src\fmt\mod.rs".into()],
            // `u` has no debug info; `w` is a second copy of a name.
            funcs: vec![dbg(f, "t::f"), dbg(g, "t::g<u8>"), dbg(w, "t::f")],
        }));
        let body = |n, lines| CompiledFunction { code: vec![0x90; n], lines, unwind: UnwindInfo::None, ..Default::default() };
        // `f`: line 1, then line 3 of the other file from offset 2.
        let f_lines = vec![(2, forge_ir::pack_loc(1, 3, 1))];
        let funcs = [(f, body(5, f_lines)), (g, body(6, vec![])), (w, body(7, vec![])), (u, body(8, vec![]))];
        let opts = ObjectOptions::default();

        for (target, secrel, section) in [
            ("x86_64-pc-windows-msvc", pe::IMAGE_REL_AMD64_SECREL, pe::IMAGE_REL_AMD64_SECTION),
            ("aarch64-pc-windows-msvc", pe::IMAGE_REL_ARM64_SECREL, pe::IMAGE_REL_ARM64_SECTION),
        ] {
            let bytes = write(&Triple::parse(target).unwrap(), &m.decls, &funcs, &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let debug_s: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".debug$S")).collect();
            // The object's records, then one section per function with debug info.
            assert_eq!(debug_s.len(), 4, "{target}");
            let head_data = debug_s[0].data().unwrap();
            let subs = codeview_subsections(head_data);
            // Symbols, then the file names and their checksum entries.
            assert_eq!(subs.iter().map(|s| s.0).collect::<Vec<_>>(), [0xf1, 0xf3, 0xf4], "{target}");
            assert_eq!(subs[1].2, b"\0D:\\w\\src\\t.rs\0C:\\rust\\core\\src\\fmt\\mod.rs\0".as_slice());
            assert_eq!(words(subs[2].2), [1, 0, 15, 0], "name offsets, no checksums");
            let head = codeview_symbols(subs[0].2);
            assert_eq!(head.iter().map(|r| r.0).collect::<Vec<_>>(), [0x1101, 0x113c], "{target}");
            let compile = &head[1].1;
            assert_eq!(compile[0], 0x15, "language: Rust");
            let machine = u16::from_le_bytes([compile[4], compile[5]]);
            assert_eq!(machine, if target.starts_with("x86_64") { 0xd0 } else { 0xf6 });
            assert_eq!(cstr_at(compile, 22), "forge test");

            let mut procs = Vec::new();
            for sec in &debug_s[1..] {
                let object::SectionFlags::Coff { characteristics } = sec.flags() else { panic!() };
                assert_ne!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0, "{target}");
                assert_ne!(characteristics & pe::IMAGE_SCN_MEM_DISCARDABLE, 0, "{target}");
                let subs = codeview_subsections(sec.data().unwrap());
                assert_eq!(subs.iter().map(|s| s.0).collect::<Vec<_>>(), [0xf1, 0xf2], "{target}");
                let recs = codeview_symbols(subs[0].2);
                assert_eq!(recs.len(), 2);
                assert_eq!(recs[1], (0x114f, Vec::new()), "S_PROC_ID_END");
                let (kind, body) = &recs[0];
                let size = u32::from_le_bytes(body[12..16].try_into().unwrap());
                let ty = u32::from_le_bytes(body[24..28].try_into().unwrap());
                let relocs: Vec<_> = sec
                    .relocations()
                    .map(|(off, r)| {
                        let RF::Coff { typ } = r.flags() else { panic!() };
                        let object::RelocationTarget::Symbol(s) = r.target() else { panic!() };
                        (off, typ, obj.symbol_by_index(s).unwrap().name().unwrap().to_string())
                    })
                    .collect();
                let name = relocs[0].2.clone();
                // The code offset and section follow the type index, and
                // start the line table.
                let lines = subs[1].1 as u64;
                assert_eq!(
                    relocs,
                    [
                        (8 + 4 + 32, secrel, name.clone()),
                        (8 + 4 + 36, section, name.clone()),
                        (lines, secrel, name.clone()),
                        (lines + 4, section, name.clone()),
                    ],
                    "{target}"
                );
                // One block per file: (file entry, rows, size), then (offset, line) rows.
                let table = words(&subs[1].2[8..]);
                assert_eq!(subs[1].2[4..8], [0, 0, 0, 0]);
                if name == "f" {
                    assert_eq!(table, [size, 0, 1, 20, 0, 1, 8, 1, 20, 2, 3], "{target}");
                } else {
                    assert_eq!(table, [size, 0, 1, 20, 0, 1], "{target}");
                }
                // The function's COMDAT holds its records.
                let comdat = obj.comdats().find(|c| obj.symbol_by_index(c.symbol()).unwrap().name() == Ok(&name)).unwrap();
                assert!(comdat.sections().any(|s| s == sec.index()), "{target}: {name}");
                procs.push((name, *kind, size, ty, cstr_at(body, 35).to_string()));
            }
            assert_eq!(
                procs,
                [
                    ("f".to_string(), 0x1147, 5, 0x1002, "t::f".to_string()),
                    ("g".to_string(), 0x1146, 6, 0x1003, "t::g<u8>".to_string()),
                    ("w".to_string(), 0x1147, 7, 0x1002, "t::f".to_string()),
                ],
                "{target}"
            );

            // `void ()` and one function id per name.
            let types = obj.section_by_name(".debug$T").unwrap();
            let data = types.data().unwrap();
            assert_eq!(data[..4], 4u32.to_le_bytes());
            let mut leaves = Vec::new();
            let mut at = 4;
            while at < data.len() {
                let len = u16::from_le_bytes([data[at], data[at + 1]]) as usize;
                assert_eq!((len + 2) % 4, 0);
                let leaf = u16::from_le_bytes([data[at + 2], data[at + 3]]);
                let body = &data[at + 4..at + 2 + len];
                leaves.push(match leaf {
                    0x1601 => format!("func_id {:#x} {}", u32::from_le_bytes(body[4..8].try_into().unwrap()), cstr_at(body, 8)),
                    _ => format!("{leaf:#x}"),
                });
                at += 2 + len;
            }
            assert_eq!(leaves, ["0x1201", "0x1008", "func_id 0x1001 t::f", "func_id 0x1001 t::g<u8>"], "{target}");
        }

        // GNU targets have no CodeView.
        let bytes = write(&Triple::parse("x86_64-pc-windows-gnu").unwrap(), &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(obj.sections().all(|s| !s.name().unwrap().starts_with(".debug")));
    }

    #[test]
    fn msvc_codeview_has_no_empty_file_checksum_table() {
        // A module without source files, like rustc's allocator shim.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge test".into(),
            name: "t".into(),
            comp_dir: r"D:\w".into(),
            files: Vec::new(),
            funcs: Vec::new(),
        }));
        let funcs = [(f, CompiledFunction { code: vec![0xc3], unwind: UnwindInfo::None, ..Default::default() })];
        for target in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
            let bytes = write(&Triple::parse(target).unwrap(), &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let debug_s = obj.section_by_name(".debug$S").unwrap();
            let subs = codeview_subsections(debug_s.data().unwrap());
            // MSVC's link.exe reports an empty one as corrupt (LNK4209).
            assert_eq!(subs.iter().map(|s| s.0).collect::<Vec<_>>(), [0xf1, 0xf3], "{target}");
        }
    }

    #[test]
    fn msvc_codeview_truncates_long_symbol_names() {
        let mut m = forge_ir::Module::new();
        let f1 = m.declare_func("long_a", Default::default(), Linkage::Export);
        let f2 = m.declare_func("long_b", Default::default(), Linkage::Local);
        let f3 = m.declare_func("long_utf8", Default::default(), Linkage::Export);

        let long_prefix = "a".repeat(0xF000);
        let name1 = format!("{long_prefix}_tail_one_{}", "x".repeat(8_560));
        let name2 = format!("{long_prefix}_tail_two_{}", "y".repeat(8_560));
        assert!(name1.len() > 70_000);
        assert!(name2.len() > 70_000);

        // 4-byte UTF-8 char straddling byte offset 0xF000 (starts at 0xEFFF).
        let utf8_prefix = "z".repeat(0xEFFF);
        let name3 = format!("{utf8_prefix}\u{1F980}{}", "w".repeat(9_000));
        assert!(name3.len() > 70_000);
        assert!(!name3.is_char_boundary(0xF000));

        let dbg = |func, name: String| forge_ir::DebugFunc { func, name, linkage_name: String::new(), file: 0, line: 1 };
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge test".into(),
            name: "long".into(),
            comp_dir: r"D:\w".into(),
            files: vec!["src/long.rs".into()],
            funcs: vec![dbg(f1, name1), dbg(f2, name2), dbg(f3, name3)],
        }));
        let body = || CompiledFunction { code: vec![0x90; 8], unwind: UnwindInfo::None, ..Default::default() };
        let funcs = [(f1, body()), (f2, body()), (f3, body())];
        let opts = ObjectOptions::default();

        for target in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
            let bytes = write(&Triple::parse(target).unwrap(), &m.decls, &funcs, &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();

            // Parse `.debug$T` records cleanly and collect `LF_FUNC_ID` names by type index.
            let types = obj.section_by_name(".debug$T").unwrap();
            let tdata = types.data().unwrap();
            assert_eq!(tdata[..4], 4u32.to_le_bytes());
            let mut func_ids: Vec<(u32, String)> = Vec::new();
            let mut next_type = 0x1000u32;
            let mut at = 4;
            while at < tdata.len() {
                let len = u16::from_le_bytes([tdata[at], tdata[at + 1]]) as usize;
                assert!(len <= 0xFF00, "{target}: type record exceeds CodeView cap: {len}");
                assert_eq!((len + 2) % 4, 0, "{target}: misaligned type record");
                assert!(at + 2 + len <= tdata.len(), "{target}: truncated type record");
                let leaf = u16::from_le_bytes([tdata[at + 2], tdata[at + 3]]);
                let body = &tdata[at + 4..at + 2 + len];
                if leaf == 0x1601 {
                    let name = cstr_at(body, 8);
                    assert!(name.len() <= 0xF000, "{target}: LF_FUNC_ID name too long: {}", name.len());
                    func_ids.push((next_type, name.to_string()));
                }
                next_type += 1;
                at += 2 + len;
            }
            assert_eq!(at, tdata.len(), "{target}");
            // `f1` and `f2` truncate to the same name, so only 2 `LF_FUNC_ID` records are emitted.
            assert_eq!(func_ids.len(), 2, "{target}");
            assert_eq!(func_ids[0], (0x1002, long_prefix.clone()), "{target}");
            assert_eq!(func_ids[1], (0x1003, utf8_prefix.clone()), "{target}");

            // Parse `.debug$S` procedure records and verify names and type indices match `.debug$T`.
            let debug_s: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".debug$S")).collect();
            assert_eq!(debug_s.len(), 4, "{target}");
            let mut procs = Vec::new();
            for sec in &debug_s[1..] {
                let subs = codeview_subsections(sec.data().unwrap());
                let recs = codeview_symbols(subs[0].2);
                assert_eq!(recs.len(), 2, "{target}");
                assert_eq!(recs[1], (0x114f, Vec::new()), "{target}");
                let (kind, body) = &recs[0];
                assert!(body.len() + 2 <= 0xFF00, "{target}: symbol record exceeds CodeView cap: {}", body.len() + 2);
                let ty = u32::from_le_bytes(body[24..28].try_into().unwrap());
                let name = cstr_at(body, 35);
                assert!(name.len() <= 0xF000, "{target}: proc name too long: {}", name.len());
                procs.push((*kind, ty, name.to_string()));
            }
            assert_eq!(
                procs,
                [
                    (0x1147, 0x1002, long_prefix.clone()),
                    (0x1146, 0x1002, long_prefix.clone()),
                    (0x1147, 0x1003, utf8_prefix.clone()),
                ],
                "{target}"
            );
        }
    }

    #[test]
    fn amd64_msvc_rejects_itanium_lsda() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let body = CompiledFunction {
            code: vec![0x90; 12],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 12, ranges: vec![], cxx: None },
            lsda: vec![0xff, 0xff, 1, 0],
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let err = write(&triple, &m.decls, &[(f, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err();
        assert!(err.0.contains("__CxxFrameHandler3") && err.0.contains("-Cpanic=abort"), "{}", err.0);
    }

    #[test]
    fn verbatim_x01_symbols_strip_prefix_on_coff() {
        let mut m = forge_ir::Module::new();
        let imp_cpp = m.declare_func("\x01?setColor@SkPaint@@QEAAXI@Z", Default::default(), Linkage::Import);
        let imp_data = m.declare_data("\x01?gEmptyRec@SkString@@2URec@1@A", Linkage::Import, DataKind::ReadOnly);
        let exp_fn = m.declare_func("\x01?run@Demo@@SAXXZ", Default::default(), Linkage::Export);
        let exp_data = m.declare_data("\x01?value@Demo@@2HA", Linkage::Export, DataKind::ReadOnly);
        m.decls.datas[exp_data.index()].bytes = vec![7, 0, 0, 0];
        m.decls.datas[exp_data.index()].align = 4;

        let body = CompiledFunction {
            code: vec![0xE8, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3],
            relocs: vec![
                forge_codegen::Reloc { offset: 1, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(imp_cpp), addend: 0 },
                forge_codegen::Reloc { offset: 8, kind: RelocKind::X86PcRel32, target: RelocTarget::Data(imp_data), addend: 0 },
            ],
            align: 4,
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&triple, &m.decls, &[(exp_fn, body)], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let names: Vec<String> = obj.symbols().filter_map(|s| s.name().ok().map(str::to_string)).collect();
        assert!(names.iter().any(|n| n == "?setColor@SkPaint@@QEAAXI@Z"), "{names:?}");
        assert!(names.iter().any(|n| n == "?gEmptyRec@SkString@@2URec@1@A"), "{names:?}");
        assert!(names.iter().any(|n| n == "?run@Demo@@SAXXZ"), "{names:?}");
        assert!(names.iter().any(|n| n == "?value@Demo@@2HA"), "{names:?}");
        assert!(!names.iter().any(|n| n.contains('\x01')), "{names:?}");
    }

    #[test]
    fn link_section_coff_mixed_writability_and_crt_xcu() {
        let mut m = forge_ir::Module::new();
        let init_fn = m.declare_func("my_ctor", Default::default(), Linkage::Export);

        // ReadOnly static first, then Writable static in the same custom section:
        // the section must be writable so the mutable static is not placed in rodata.
        let ro = m.declare_data("first_ro", Linkage::Export, DataKind::ReadOnly);
        m.decls.define_data(ro, 4, 1u32.to_le_bytes().to_vec(), Vec::new());
        m.decls.datas[ro.index()].section = Some(".mysec".into());

        let rw = m.declare_data("second_rw", Linkage::Export, DataKind::Writable);
        m.decls.define_data(rw, 4, 2u32.to_le_bytes().to_vec(), Vec::new());
        m.decls.datas[rw.index()].section = Some(".mysec".into());

        // ReadOnly followed by Zeroed in a second custom section must also be writable.
        let ro2 = m.declare_data("z_ro", Linkage::Export, DataKind::ReadOnly);
        m.decls.define_data(ro2, 4, 3u32.to_le_bytes().to_vec(), Vec::new());
        m.decls.datas[ro2.index()].section = Some(".myz".into());

        let zero = m.declare_data("z_bss", Linkage::Export, DataKind::Zeroed);
        m.decls.define_data(zero, 4, vec![0; 8], Vec::new());
        m.decls.datas[zero.index()].section = Some(".myz".into());

        // CRT initializer table `.CRT$XCU`: read-only with a relocation and no COMDAT.
        let crt = m.declare_data("crt_init", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(
            crt,
            8,
            vec![0; 8],
            vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(init_fn), addend: 0 }],
        );
        m.decls.datas[crt.index()].section = Some(".CRT$XCU".into());

        let body = CompiledFunction { code: vec![0xc3], align: 4, ..Default::default() };
        let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&triple, &m.decls, &[(init_fn, body)], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();

        let mysec = obj.section_by_name(".mysec").unwrap();
        let object::SectionFlags::Coff { characteristics } = mysec.flags() else { panic!() };
        assert_ne!(characteristics & pe::IMAGE_SCN_MEM_WRITE, 0, ".mysec must be writable");
        assert_eq!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0);
        assert_eq!(obj.symbol_by_name("first_ro").unwrap().section_index(), Some(mysec.index()));
        assert_eq!(obj.symbol_by_name("second_rw").unwrap().section_index(), Some(mysec.index()));

        let myz = obj.section_by_name(".myz").unwrap();
        let object::SectionFlags::Coff { characteristics } = myz.flags() else { panic!() };
        assert_ne!(characteristics & pe::IMAGE_SCN_MEM_WRITE, 0, ".myz must be writable");

        let crt_sec = obj.section_by_name(".CRT$XCU").unwrap();
        let object::SectionFlags::Coff { characteristics } = crt_sec.flags() else { panic!() };
        assert_eq!(characteristics & pe::IMAGE_SCN_MEM_WRITE, 0, ".CRT$XCU should stay read-only");
        assert_eq!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0, ".CRT$XCU must not be COMDAT");
        let relocs: Vec<_> = crt_sec.relocations().collect();
        assert_eq!(relocs.len(), 1);
        assert_eq!(relocs[0].0, 0);
        let RF::Coff { typ } = relocs[0].1.flags() else { panic!() };
        assert_eq!(typ, pe::IMAGE_REL_AMD64_ADDR64);
        let object::RelocationTarget::Symbol(sym) = relocs[0].1.target() else { panic!() };
        assert_eq!(obj.symbol_by_index(sym).unwrap().name(), Ok("my_ctor"));
    }

    #[test]
    fn used_statics_are_included_on_msvc() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        for (name, linkage, used) in [("kept", Linkage::Export, true), ("a$b", Linkage::Export, true), ("hidden", Linkage::Local, true), ("plain", Linkage::Export, false)] {
            let d = m.declare_data(name, linkage, DataKind::ReadOnly);
            m.decls.define_data(d, 4, name.as_bytes().to_vec(), Vec::new());
            m.decls.datas[d.index()].used = used;
        }
        let body = CompiledFunction { code: vec![0xc3], align: 4, ..Default::default() };
        let drectve = |target: &str| {
            let bytes = write(&Triple::parse(target).unwrap(), &m.decls, &[(f, body.clone())], &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            obj.section_by_name(".drectve").map(|s| String::from_utf8(s.data().unwrap().to_vec()).unwrap())
        };
        assert_eq!(drectve("x86_64-pc-windows-msvc").as_deref(), Some(" /INCLUDE:kept /INCLUDE:\"a$b\""));
        assert_eq!(drectve("aarch64-pc-windows-msvc").as_deref(), Some(" /INCLUDE:kept /INCLUDE:\"a$b\""));
        assert_eq!(drectve("x86_64-pc-windows-gnu"), None);
    }

    #[test]
    fn cold_text_section_emits_text_cold_and_pdata() {
        let mut m = forge_ir::Module::new();
        let hot = m.declare_func("hot_fn", Default::default(), Linkage::Export);
        let cold = m.declare_func("cold_fn", Default::default(), Linkage::Export);
        let hot_cf = CompiledFunction {
            code: vec![0xc3],
            align: 16,
            num_insts: 1,
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 1, 1, 0, 1, 0x50, 0, 0], code_len: 1, ranges: vec![], cxx: None },
            ..Default::default()
        };
        let cold_cf = CompiledFunction {
            code: vec![0x90, 0xc3],
            align: 16,
            num_insts: 2,
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 1, 1, 0, 1, 0x50, 0, 0], code_len: 2, ranges: vec![], cxx: None },
            cold: true,
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&triple, &m.decls, &[(hot, hot_cf), (cold, cold_cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let cold_sym = obj.symbol_by_name("cold_fn").unwrap();
        let cold_sec = obj.section_by_index(cold_sym.section_index().unwrap()).unwrap();
        assert_eq!(cold_sec.name().unwrap(), ".text$z");
        let hot_sym = obj.symbol_by_name("hot_fn").unwrap();
        let hot_sec = obj.section_by_index(hot_sym.section_index().unwrap()).unwrap();
        assert_eq!(hot_sec.name().unwrap(), ".text");
    }

    #[test]
    fn weak_tls_and_link_section_data_stay_weak() {
        let mut m = forge_ir::Module::new();
        let tls = m.declare_data("weak_tls", Linkage::Weak, DataKind::ThreadLocal);
        m.decls.define_data(tls, 4, 7u32.to_le_bytes().to_vec(), vec![]);
        let sec = m.declare_data("weak_sec", Linkage::Weak, DataKind::Writable);
        m.decls.define_data(sec, 4, 9u32.to_le_bytes().to_vec(), vec![]);
        m.decls.datas[sec.index()].section = Some(".mysec".into());
        let strong = m.declare_data("strong_tls", Linkage::Local, DataKind::ThreadLocal);
        m.decls.define_data(strong, 4, 5u32.to_le_bytes().to_vec(), vec![]);
        let target = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&target, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // A weak definition outside a COMDAT is a weak external whose default
        // symbol holds the definition, as LLVM writes it (not a strong copy).
        for (name, section) in [("weak_tls", ".tls$"), ("weak_sec", ".mysec")] {
            let sym = obj.symbol_by_name(name).unwrap();
            assert!(sym.is_weak(), "{name} must stay a weak external");
            let default = obj.symbols().find(|s| s.name().unwrap_or("").starts_with(&format!(".weak.{name}"))).unwrap();
            assert_eq!(obj.section_by_index(default.section_index().unwrap()).unwrap().name().unwrap(), section, "{name}");
        }
        // Strong thread-locals keep their ordinary symbol.
        assert!(!obj.symbol_by_name("strong_tls").unwrap().is_weak());
    }

    #[test]
    fn absolute_code_relocations_use_addr64() {
        // An 8-byte absolute reference in code (`Abs64`, which `check_bounds`
        // measures as 8 bytes) is an ADDR64 relocation on both COFF
        // architectures, with its addend in the field.
        for (target, text) in [("x86_64-pc-windows-msvc", ".text"), ("aarch64-pc-windows-msvc", ".text$f")] {
            let mut m = forge_ir::Module::new();
            let f = m.declare_func("f", Default::default(), Linkage::Export);
            let d = m.declare_data("d", Linkage::Export, DataKind::ReadOnly);
            m.decls.define_data(d, 8, vec![0; 8], vec![]);
            let body = CompiledFunction {
                code: vec![0x90; 12],
                align: 8,
                relocs: vec![Reloc { offset: 4, kind: K::Abs64, target: RelocTarget::Data(d), addend: 0x1234 }],
                ..Default::default()
            };
            let bytes = write(&Triple::parse(target).unwrap(), &m.decls, &[(f, body)], &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let sec = obj.section_by_name(text).unwrap();
            let relocs: Vec<_> = sec.relocations().collect();
            assert_eq!(relocs.len(), 1, "{target}");
            let (off, r) = &relocs[0];
            assert_eq!(*off, 4, "{target}");
            let RF::Coff { typ } = r.flags() else { panic!() };
            assert_eq!(typ, if text == ".text" { pe::IMAGE_REL_AMD64_ADDR64 } else { pe::IMAGE_REL_ARM64_ADDR64 }, "{target}");
            let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
            assert_eq!(obj.symbol_by_index(sym).unwrap().name(), Ok("d"), "{target}");
            assert_eq!(u64::from_le_bytes(sec.data().unwrap()[4..12].try_into().unwrap()), 0x1234, "{target}");
        }
    }

    #[test]
    fn weak_data_in_a_comdat_stays_weak() {
        let mut m = forge_ir::Module::new();
        let weak = m.declare_data("weak_data", Linkage::Weak, DataKind::Writable);
        m.decls.define_data(weak, 4, 1u32.to_le_bytes().to_vec(), Vec::new());
        let strong = m.declare_data("strong_data", Linkage::Export, DataKind::Writable);
        m.decls.define_data(strong, 4, 2u32.to_le_bytes().to_vec(), Vec::new());
        let target = Triple::parse("x86_64-pc-windows-msvc").unwrap();
        let bytes = write(&target, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // The weak definition keeps its COMDAT, but its symbol is a weak
        // external whose default holds the data: a strong definition in
        // another object overrides it instead of being a duplicate.
        let sym = obj.symbol_by_name("weak_data").unwrap();
        assert!(sym.is_weak(), "a weak definition in a COMDAT must stay a weak external");
        let default = obj.symbols().find(|s| s.name().unwrap_or("").starts_with(".weak.weak_data")).unwrap();
        assert!(!default.is_weak() && default.section_index().is_some(), "the default symbol holds the definition");
        let section = obj.section_by_index(default.section_index().unwrap()).unwrap();
        let object::SectionFlags::Coff { characteristics } = section.flags() else { panic!() };
        assert_ne!(characteristics & pe::IMAGE_SCN_LNK_COMDAT, 0, "the data keeps its discardable COMDAT");
        assert!(!obj.symbol_by_name("strong_data").unwrap().is_weak());
    }
}
