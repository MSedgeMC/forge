use super::*;

const BIG: &str = "_ZN6my_app3big17h0123456789abcdefE";
const SMALL: &str = "_ZN5other5small17h0123456789abcdefE";
const V0: &str = "_RNvCs1234_6my_app2v0";
/// An indirect function, as glibc defines `memcpy` and friends.
const IFUNC: &str = "_ZN5other5ifunc17h0123456789abcdefE";

/// A module with a big and a small function (legacy Rust names), one with a
/// v0 name and a read-only string.
fn module() -> forge::ir::Module {
    module_for(false)
}

fn module_for(ptr32: bool) -> forge::ir::Module {
    let mut body = String::new();
    for k in 0..40 {
        body.push_str(&format!("  m{k} = imul a{k}, b\n  a{} = iadd m{k}, b\n", k + 1));
    }
    let text = format!(
        "{}data @msg export rodata align 1 = \"hello forge size\\00\"\n\
         func @{BIG}(i64, i64) -> i64 export {{\nblock0(a0: i64, b: i64):\n{body}  return a40\n}}\n\
         func @{SMALL}(i64) -> i64 export {{\nblock0(x: i64):\n  return x\n}}\n\
         func @{V0}(i64) -> i64 export {{\nblock0(x: i64):\n  y = iadd x, x\n  return y\n}}\n",
        if ptr32 { "ptr32\n" } else { "" }
    );
    forge::ir::parse::parse_module(&text).unwrap()
}

fn object(triple: &str) -> Vec<u8> {
    let opts = forge::CompileOptions { triple: triple.into(), ..Default::default() };
    forge::compile_module(module_for(triple.starts_with("wasm32")), &opts).unwrap()
}

#[track_caller]
fn check_functions(r: &Report) {
    let names: Vec<&str> = r.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names.first(), Some(&"my_app::big"), "{names:?}\n{r:#?}");
    assert!(names.contains(&"other::small"), "{names:?}");
    assert!(names.contains(&"my_app::v0"), "{names:?}");
    let krate = |n: &str| r.crates.iter().find(|c| c.name == n).map(|c| (c.size, c.count));
    let big = r.functions.iter().find(|f| f.name == "my_app::big").unwrap().size;
    let v0 = r.functions.iter().find(|f| f.name == "my_app::v0").unwrap().size;
    assert_eq!(krate("my_app"), Some((big + v0, 2)));
    assert!(krate("other").is_some_and(|(s, _)| s > 0 && s < big));
    assert!(r.code_total() >= r.crates.iter().map(|c| c.size).sum::<u64>());
}

#[test]
fn elf64_objects() {
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let bin = parse(&object(triple)).unwrap();
        assert_eq!(bin.format, "ELF 64-bit LSB");
        assert_eq!(bin.arch, triple.split('-').next().unwrap());
        let r = Report::of("t.o", &bin);
        assert!(r.sections.iter().any(|s| s.name.starts_with(".text") && s.kind == "code"), "{:?}", r.sections);
        assert!(r.sections.iter().any(|s| s.name.starts_with(".rodata") && s.kind == "rodata"), "{:?}", r.sections);
        check_functions(&r);
    }
}

#[test]
fn macho_objects() {
    for (triple, arch) in [("aarch64-apple-darwin", "arm64"), ("x86_64-apple-darwin", "x86_64")] {
        let bin = parse(&object(triple)).unwrap();
        assert_eq!(bin.format, "Mach-O 64-bit object");
        assert_eq!(bin.arch, arch);
        let r = Report::of("t.o", &bin);
        assert!(r.sections.iter().any(|s| s.name.ends_with("__text") && s.kind == "code"), "{:?}", r.sections);
        check_functions(&r);
    }
}

/// A Mach-O executable's `__mh_execute_header` is an `N_SECT` symbol of
/// `__TEXT,__text` whose address is the image base, before the section:
/// not a function, and with no size to give. Sized from the next symbol's
/// address, it took the whole gap before the section.
#[test]
fn macho_header_symbol_is_not_given_the_space_before_text() {
    let names = b"\0__mh_execute_header\0_first\0_second\0";
    let mut f = vec![0u8; 0x220];
    put32(&mut f, 0, 0xfeed_facf); // MH_MAGIC_64
    put32(&mut f, 4, 0x0100_0007); // CPU_TYPE_X86_64
    put32(&mut f, 8, 3);
    put32(&mut f, 12, 2); // MH_EXECUTE
    put32(&mut f, 16, 2); // ncmds
    put32(&mut f, 20, 176); // sizeofcmds
    // LC_SEGMENT_64 __TEXT, one section: __text at 0x1000, 0x20 bytes.
    let seg = 0x20;
    put32(&mut f, seg, 0x19);
    put32(&mut f, seg + 4, 152);
    f[seg + 8..seg + 14].copy_from_slice(b"__TEXT");
    put64(&mut f, seg + 24, 0x1000);
    put64(&mut f, seg + 32, 0x100);
    put64(&mut f, seg + 48, 0x120);
    put32(&mut f, seg + 64, 1); // nsects
    let sc = seg + 72;
    f[sc..sc + 6].copy_from_slice(b"__text");
    f[sc + 16..sc + 22].copy_from_slice(b"__TEXT");
    put64(&mut f, sc + 32, 0x1000);
    put64(&mut f, sc + 40, 0x20);
    put32(&mut f, sc + 48, 0x200);
    put32(&mut f, sc + 64, 0x8000_0400); // S_ATTR_PURE_INSTRUCTIONS
    // LC_SYMTAB: three nlist64 entries, then their string table.
    let st = seg + 152;
    put32(&mut f, st, 2);
    put32(&mut f, st + 4, 24);
    put32(&mut f, st + 8, 0xd0); // symoff
    put32(&mut f, st + 12, 3); // nsyms
    put32(&mut f, st + 16, 0x100); // stroff
    put32(&mut f, st + 20, names.len() as u32);
    let nlist = |f: &mut [u8], i: usize, strx: u32, value: u64| {
        let o = 0xd0 + i * 16;
        put32(f, o, strx);
        f[o + 4] = 0x0f; // N_SECT | N_EXT
        f[o + 5] = 1; // __text
        put64(f, o + 8, value);
    };
    nlist(&mut f, 0, 1, 0); // the image base, before __text
    nlist(&mut f, 1, 21, 0x1000);
    nlist(&mut f, 2, 28, 0x1010);
    f[0x100..0x100 + names.len()].copy_from_slice(names);
    let bin = parse(&f).unwrap();
    let syms: Vec<(&str, u64)> = bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect();
    assert_eq!(syms, [("_first", 0x10), ("_second", 0x10)]);
}

#[test]
fn coff_objects() {
    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let isa = forge_x86_64::isa(triple);
    let mut m = module();
    forge::optimize_module(&mut m, forge::OptLevel::O0);
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    let obj = forge::codegen_object(&*isa, &m, &funcs);
    let bin = parse(&obj).unwrap();
    assert_eq!(bin.format, "COFF object");
    assert_eq!(bin.arch, "x86_64");
    let r = Report::of("t.obj", &bin);
    assert!(r.sections.iter().any(|s| s.name.starts_with(".text") && s.kind == "code"), "{:?}", r.sections);
    check_functions(&r);
}

#[test]
fn wasm_objects() {
    let bin = parse(&object("wasm32-unknown-unknown")).unwrap();
    assert_eq!(bin.format, "WebAssembly");
    let r = Report::of("t.o", &bin);
    assert!(r.sections.iter().any(|s| s.name == "code" && s.kind == "code"), "{:?}", r.sections);
    assert!(r.sections.iter().any(|s| s.name == "custom linking"), "{:?}", r.sections);
    // Sections and headers add up to the file.
    assert_eq!(r.section_total() + 8, r.file_size);
    check_functions(&r);
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn wasm_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    uleb(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// A linked module: one imported function, two bodies, names in a `name`
/// section, and a data segment.
fn named_module() -> Vec<u8> {
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    wasm_section(&mut m, 1, &[1, 0x60, 0, 0]);
    wasm_section(&mut m, 2, &[1, 3, b'e', b'n', b'v', 1, b'f', 0, 0]);
    wasm_section(&mut m, 3, &[2, 0, 0]);
    let big: Vec<u8> = [vec![0], vec![0x01; 30], vec![0x0b]].concat();
    let mut code = vec![2];
    uleb(&mut code, big.len() as u64);
    code.extend_from_slice(&big);
    code.extend_from_slice(&[2, 0, 0x0b]);
    wasm_section(&mut m, 10, &code);
    wasm_section(&mut m, 11, &[1, 0, 0x41, 0, 0x0b, 4, 1, 2, 3, 4]);
    let mut names = vec![4, b'n', b'a', b'm', b'e', 1];
    let mut sub = vec![3];
    for (i, n) in [(0u8, "env_f"), (1, BIG), (2, SMALL)] {
        sub.push(i);
        sub.push(n.len() as u8);
        sub.extend_from_slice(n.as_bytes());
    }
    uleb(&mut names, sub.len() as u64);
    names.extend_from_slice(&sub);
    wasm_section(&mut m, 0, &names);
    m
}

#[test]
fn wasm_modules_with_a_name_section() {
    let bin = parse(&named_module()).unwrap();
    assert_eq!(bin.format, "WebAssembly");
    let r = Report::of("t.wasm", &bin);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    assert_eq!(f, [("my_app::big", 32), ("other::small", 2)]);
    assert!(r.sections.iter().any(|s| s.name == "custom name" && s.kind == "debug"));
    assert!(r.sections.iter().any(|s| s.name == "data" && s.kind == "data"));
    assert_eq!(r.section_total() + 8, r.file_size);
}

/// A module without a name: one function `() -> ()` of `nops` nops.
fn unnamed_module(nops: usize) -> Vec<u8> {
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    wasm_section(&mut m, 1, &[1, 0x60, 0, 0]);
    wasm_section(&mut m, 3, &[1, 0]);
    let body: Vec<u8> = [vec![0], vec![0x01; nops], vec![0x0b]].concat();
    let mut code = vec![1];
    uleb(&mut code, body.len() as u64);
    code.extend_from_slice(&body);
    wasm_section(&mut m, 10, &code);
    m
}

const COMPONENT: &[u8; 8] = b"\0asm\x0d\0\x01\0";

/// The component of a `wasm32-wasip2` link, as `wasm-component-ld` lays it
/// out: the program's module, the adapters' (no names), sections of the
/// component itself between them, and a component nested in it.
fn component() -> Vec<u8> {
    let mut nested = COMPONENT.to_vec();
    wasm_section(&mut nested, 7, &[0]); // type: none
    wasm_section(&mut nested, 1, &named_module());
    let mut c = COMPONENT.to_vec();
    wasm_section(&mut c, 7, &[1, 0x40, 0, 1, 0]); // type: one function, () -> ()
    wasm_section(&mut c, 10, &[0]); // import: none
    wasm_section(&mut c, 1, &named_module());
    wasm_section(&mut c, 1, &unnamed_module(4));
    wasm_section(&mut c, 2, &[0]); // core instance: none
    wasm_section(&mut c, 6, &[0]); // alias: none
    wasm_section(&mut c, 7, &[0]); // type: none, again
    wasm_section(&mut c, 4, &nested);
    wasm_section(&mut c, 1, &unnamed_module(200));
    wasm_section(&mut c, 8, &[0]); // canon: none
    wasm_section(&mut c, 11, &[0]); // export: none
    wasm_section(&mut c, 0, &[14, b'c', b'o', b'm', b'p', b'o', b'n', b'e', b'n', b't', b'-', b'n', b'a', b'm', b'e', 0, 1, b'c']);
    wasm_section(&mut c, 0, &[9, b'p', b'r', b'o', b'd', b'u', b'c', b'e', b'r', b's', 0]);
    wasm_section(&mut c, 42, &[1, 2, 3]); // a section of a later version
    c
}

/// A component is read as the core modules in it: their functions, and
/// their sections added up by name with the component's own.
#[test]
fn wasm_components_are_read_as_their_core_modules() {
    let c = component();
    let bin = parse(&c).unwrap();
    assert_eq!((bin.format.as_str(), bin.arch.as_str()), ("WebAssembly component", "wasm32"));
    assert_eq!(bin.note.as_deref(), Some("no `name` section in 2 of 4 core modules: their functions are numbered"));
    let r = Report::of("t.wasm", &bin);
    // The named module twice (once in the nested component); the unnamed
    // functions of each module apart, though both are its function 0.
    let f: Vec<(&str, u64, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size, f.count)).collect();
    assert_eq!(f, [("module[3].func[0]", 202, 1), ("my_app::big", 64, 2), ("module[1].func[0]", 6, 1), ("other::small", 4, 2)]);
    let section = |name: &str| {
        let mut found = r.sections.iter().filter(|s| s.name == name);
        let s = found.next().unwrap_or_else(|| panic!("no section `{name}` in {:?}", r.sections));
        assert!(found.next().is_none(), "`{name}` twice in {:?}", r.sections);
        (s.size, s.kind.as_str())
    };
    // The code of the four modules is one section.
    let of = |module: &[u8], name: &str| parse(module).unwrap().sections.iter().find(|s| s.name == name).unwrap().size;
    let (named, small, large) = (named_module(), unnamed_module(4), unnamed_module(200));
    assert_eq!(section("code"), (2 * of(&named, "code") + of(&small, "code") + of(&large, "code"), "code"));
    assert_eq!(r.code_total(), section("code").0);
    assert_eq!(section("data"), (2 * of(&named, "data"), "data"));
    assert_eq!(section("custom name"), (2 * of(&named, "custom name"), "debug"));
    assert_eq!(section("type"), (2 * of(&named, "type") + of(&small, "type") + of(&large, "type"), "other"));
    // A component's own sections are not a module's of the same id.
    assert_eq!(section("component type"), (7 + 3 + 3, "other"));
    assert_eq!(section("component import"), (3, "other"));
    assert_eq!(section("component core instance"), (3, "other"));
    assert_eq!(section("component alias"), (3, "other"));
    assert_eq!(section("component canon"), (3, "other"));
    assert_eq!(section("component export"), (3, "other"));
    assert_eq!(section("component custom component-name"), (20, "debug"));
    assert_eq!(section("component custom producers"), (13, "other"));
    assert_eq!(section("component section 42"), (5, "other"));
    // What wraps a module or a nested component: the section's id, its
    // length (two bytes of LEB128 from 128 on) and the 8 bytes of the
    // header of what is nested.
    let wrapper = |nested: usize| {
        let mut length = Vec::new();
        uleb(&mut length, nested as u64);
        1 + length.len() as u64 + 8
    };
    assert_eq!((wrapper(small.len()), wrapper(large.len())), (10, 11));
    assert_eq!(section("core module header"), (2 * wrapper(named.len()) + wrapper(small.len()) + wrapper(large.len()), "other"));
    assert_eq!(section("component header"), (wrapper(8 + 3 + 1 + 2 + named.len()), "other"));
    // Sections and the header add up to the file, as for a module.
    assert_eq!(r.section_total() + 8, r.file_size);
    assert_eq!(r.file_size, c.len() as u64);
    let text = render(&r, &View { sections: true, crates: true, functions: true, top: 5 });
    assert!(text.starts_with(&format!("t.wasm: WebAssembly component wasm32, {}", human(c.len() as u64))), "{text}");
    assert!(text.contains("my_app::big") && text.contains("my_app"), "{text}");

    // One module with names: nothing to note.
    let mut one = COMPONENT.to_vec();
    wasm_section(&mut one, 1, &named_module());
    let bin = parse(&one).unwrap();
    assert_eq!((bin.format.as_str(), bin.note.as_deref()), ("WebAssembly component", None));
    assert_eq!(bin.symbols.len(), 2);
    // No module at all (an encoded WIT package), or an empty component.
    let mut types = COMPONENT.to_vec();
    wasm_section(&mut types, 7, &[0]);
    for empty in [&types[..], COMPONENT] {
        let bin = parse(empty).unwrap();
        assert_eq!(bin.format, "WebAssembly component");
        assert_eq!(bin.note.as_deref(), Some("no core module in the component"));
        assert!(bin.symbols.is_empty());
        assert_eq!(bin.sections.iter().map(|s| s.size).sum::<u64>() + 8, empty.len() as u64);
    }
}

#[test]
fn malformed_wasm_components_are_refused() {
    let whole = component();
    assert!(parse(&whole).is_ok());
    // Cut anywhere after the header but at the end of a top-level section.
    let mut ends = vec![8];
    let mut at = 8;
    while at < whole.len() {
        let mut len = 0usize;
        let mut shift = 0;
        let mut p = at + 1;
        loop {
            let b = whole[p];
            p += 1;
            len |= ((b & 0x7f) as usize) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        at = p + len;
        ends.push(at);
    }
    assert_eq!(ends.last(), Some(&whole.len()));
    for cut in 0..whole.len() {
        let parsed = crate::fuzz::no_panic("size::binfmt::parse", &whole[..cut], || parse(&whole[..cut]));
        assert_eq!(parsed.is_ok(), ends.contains(&cut), "cut at {cut} of {}: {:?}", whole.len(), parsed.map(|b| b.format));
    }

    let err = |bytes: &[u8]| parse(bytes).unwrap_err();
    // A module cut short inside a whole component section.
    let module = named_module();
    let mut c = COMPONENT.to_vec();
    wasm_section(&mut c, 1, &module[..module.len() - 3]);
    assert_eq!(err(&c), "wasm: truncated (core module 0 of the component)");
    // A core module section that holds something else.
    for inner in [&b""[..], b"\0asm", b"\x7fELF\x02\x01\x01\0", COMPONENT] {
        let mut c = COMPONENT.to_vec();
        wasm_section(&mut c, 1, &named_module());
        wasm_section(&mut c, 1, inner);
        assert_eq!(err(&c), "wasm: core module 1 of the component has no module header", "{inner:02x?}");
    }
    // A nested component that is a module, or nothing.
    for inner in [&b""[..], b"\0asm\x01\0\0\0"] {
        let mut c = COMPONENT.to_vec();
        wasm_section(&mut c, 4, inner);
        assert_eq!(err(&c), "wasm: a nested component has no component header", "{inner:02x?}");
    }
    // Components all the way down.
    let nest = |levels: usize| {
        let mut c = COMPONENT.to_vec();
        wasm_section(&mut c, 1, &unnamed_module(1));
        for _ in 0..levels {
            let mut outer = COMPONENT.to_vec();
            wasm_section(&mut outer, 4, &c);
            c = outer;
        }
        c
    };
    let deepest = parse(&nest(64)).unwrap();
    assert_eq!(deepest.symbols.len(), 1);
    assert_eq!(deepest.sections.iter().map(|s| s.size).sum::<u64>() + 8, nest(64).len() as u64);
    assert_eq!(err(&nest(65)), "wasm: more than 64 components nested in one another");
    assert!(crate::fuzz::no_panic("size::binfmt::parse", &nest(3000), || parse(&nest(3000))).is_err());
    // Another version of the component format, or another layer.
    assert_eq!(err(b"\0asm\x0c\0\x01\0"), "wasm: unsupported version 0xc of layer 1 (a component is version 0xd of layer 1)");
    assert_eq!(err(b"\0asm\x0d\0\x02\0"), "wasm: unsupported version 0xd of layer 2 (a component is version 0xd of layer 1)");
    assert_eq!(err(b"\0asm\x01\0\x01\0"), "wasm: unsupported version 0x1 of layer 1 (a component is version 0xd of layer 1)");
    assert_eq!(err(b"\0asm\x0d\0\x01"), "wasm: truncated header");
    // A bad length, and a custom section without a name.
    let mut c = COMPONENT.to_vec();
    c.extend_from_slice(&[1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    assert_eq!(err(&c), "wasm: bad LEB128");
    let mut c = COMPONENT.to_vec();
    wasm_section(&mut c, 0, &[9, b'x']);
    assert_eq!(err(&c), "wasm: truncated");
}

fn put16(v: &mut [u8], o: usize, x: u16) {
    v[o..o + 2].copy_from_slice(&x.to_le_bytes());
}
fn put32(v: &mut [u8], o: usize, x: u32) {
    v[o..o + 4].copy_from_slice(&x.to_le_bytes());
}

/// A 32-bit ELF executable: `.text`, `.data`, `.bss`, a symbol table.
#[test]
fn elf32_files() {
    let shstr = b"\0.text\0.data\0.bss\0.symtab\0.strtab\0.shstrtab\0";
    let strtab = [b"\0".as_slice(), BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0", V0.as_bytes(), b"\0", IFUNC.as_bytes(), b"\0counter\0"].concat();
    let text_off = 0x34;
    let text = vec![0x90u8; 0x68];
    let data_off = text_off + text.len();
    let data = vec![1u8; 0x10];
    let sym_off = data_off + data.len();
    let mut syms = vec![0u8; 16 * 6];
    let sym = |s: &mut [u8], i: usize, name: u32, value: u32, size: u32, info: u8, shndx: u16| {
        let o = i * 16;
        put32(s, o, name);
        put32(s, o + 4, value);
        put32(s, o + 8, size);
        s[o + 12] = info;
        put16(s, o + 14, shndx);
    };
    sym(&mut syms, 1, 1, 0x1000, 0x40, 0x12, 1);
    let small = BIG.len() as u32 + 2;
    // An alias without a size precedes the sized function at the same address.
    sym(&mut syms, 2, small + SMALL.len() as u32 + 1, 0x1040, 0, 0x12, 1);
    sym(&mut syms, 3, small, 0x1040, 0x20, 0x12, 1);
    sym(&mut syms, 4, (strtab.len() - 8) as u32, 0x2000, 4, 0x11, 2);
    // STT_GNU_IFUNC: a function, not a plain object.
    sym(&mut syms, 5, small + SMALL.len() as u32 + V0.len() as u32 + 2, 0x1060, 8, 0x1a, 1);
    let str_off = sym_off + syms.len();
    let shstr_off = str_off + strtab.len();
    let sh_off = (shstr_off + shstr.len() + 3) & !3;
    let mut f = vec![0u8; sh_off + 7 * 40];
    f[..4].copy_from_slice(b"\x7fELF");
    f[4] = 1;
    f[5] = 1;
    f[6] = 1;
    put16(&mut f, 16, 2);
    put16(&mut f, 18, 3);
    put32(&mut f, 0x20, sh_off as u32);
    put16(&mut f, 0x2e, 40);
    put16(&mut f, 0x30, 7);
    put16(&mut f, 0x32, 6);
    f[text_off..data_off].copy_from_slice(&text);
    f[data_off..sym_off].copy_from_slice(&data);
    f[sym_off..str_off].copy_from_slice(&syms);
    f[str_off..shstr_off].copy_from_slice(&strtab);
    f[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
    let sh = |f: &mut [u8], i: usize, name: u32, ty: u32, flags: u32, off: usize, size: usize, link: u32, entsize: u32| {
        let o = sh_off + i * 40;
        put32(f, o, name);
        put32(f, o + 4, ty);
        put32(f, o + 8, flags);
        put32(f, o + 0x10, off as u32);
        put32(f, o + 0x14, size as u32);
        put32(f, o + 0x18, link);
        put32(f, o + 0x24, entsize);
    };
    sh(&mut f, 1, 1, 1, 6, text_off, text.len(), 0, 0);
    sh(&mut f, 2, 7, 1, 3, data_off, data.len(), 0, 0);
    sh(&mut f, 3, 13, 8, 3, 0, 0x100, 0, 0);
    sh(&mut f, 4, 18, 2, 0, sym_off, syms.len(), 5, 16);
    sh(&mut f, 5, 26, 3, 0, str_off, strtab.len(), 0, 0);
    sh(&mut f, 6, 34, 3, 0, shstr_off, shstr.len(), 0, 0);
    let bin = parse(&f).unwrap();
    assert_eq!(bin.format, "ELF 32-bit LSB");
    assert_eq!(bin.arch, "x86");
    let r = Report::of("t", &bin);
    let s: Vec<(&str, u64, &str)> = r.sections.iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect();
    assert_eq!(&s[..3], [(".text", 0x68, "code"), (".data", 0x10, "data"), (".bss", 0x100, "bss")]);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    // `counter` is data: not among the functions. The IFUNC is one.
    assert_eq!(f, [("my_app::big", 0x40), ("other::small", 0x20), ("other::ifunc", 8)]);
}

/// A PE32+ image with a COFF symbol table (as MinGW leaves it), and the
/// same image without (MSVC's: symbols are in the PDB).
#[test]
fn pe_images() {
    let build = |with_symbols: bool| {
        let pe = 0x80;
        let opt = 240;
        let table = pe + 24 + opt;
        let mut f = vec![0u8; 0x400];
        f[..2].copy_from_slice(b"MZ");
        put32(&mut f, 0x3c, pe as u32);
        f[pe..pe + 4].copy_from_slice(b"PE\0\0");
        put16(&mut f, pe + 4, 0x8664);
        put16(&mut f, pe + 6, 3);
        put16(&mut f, pe + 20, opt as u16);
        put16(&mut f, pe + 24, 0x20b);
        for (i, (name, vsize, raw, flags)) in
            [(".text", 0x150u32, 0x200u32, 0x6000_0020u32), (".rdata", 0x40, 0x200, 0x4000_0040), (".bss", 0x80, 0, 0xc000_0080)].iter().enumerate()
        {
            let o = table + i * 40;
            f[o..o + name.len()].copy_from_slice(name.as_bytes());
            put32(&mut f, o + 8, *vsize);
            put32(&mut f, o + 16, *raw);
            put32(&mut f, o + 36, *flags);
        }
        if with_symbols {
            let symptr = 0x300;
            put32(&mut f, pe + 4 + 8, symptr as u32);
            put32(&mut f, pe + 4 + 12, 3);
            let strtab = symptr + 3 * 18;
            let names = [BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0"].concat();
            f.resize(strtab + 4 + names.len(), 0);
            put32(&mut f, strtab, (4 + names.len()) as u32);
            f[strtab + 4..].copy_from_slice(&names);
            for (i, (name_off, value, sec)) in [(4u32, 0x0u32, 1u16), (4 + BIG.len() as u32 + 1, 0x100, 1), (0, 0x10, 2)].iter().enumerate() {
                let o = symptr + i * 18;
                if *name_off == 0 {
                    f[o..o + 4].copy_from_slice(b"data");
                } else {
                    put32(&mut f, o + 4, *name_off);
                }
                put32(&mut f, o + 8, *value);
                put16(&mut f, o + 12, *sec);
                put16(&mut f, o + 14, 0x20);
                f[o + 16] = 2;
            }
        }
        f
    };
    let bin = parse(&build(true)).unwrap();
    assert_eq!((bin.format.as_str(), bin.arch.as_str()), ("PE32+", "x86_64"));
    let r = Report::of("t.exe", &bin);
    let s: Vec<(&str, u64, &str)> = r.sections.iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect();
    assert_eq!(s, [(".text", 0x150, "code"), (".rdata", 0x40, "rodata"), (".bss", 0x80, "bss")]);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    assert_eq!(f, [("my_app::big", 0x100), ("other::small", 0x50)]);
    let bare = parse(&build(false)).unwrap();
    assert!(bare.symbols.is_empty());
    assert!(bare.note.as_deref().is_some_and(|n| n.contains("PDB")), "{:?}", bare.note);
}

/// A bigobj COFF object (`ANON_OBJECT_HEADER_BIGOBJ`): no COFF header, a
/// 32-bit section count, and 20-byte symbol entries with 32-bit section
/// numbers.
#[test]
fn bigobj_coff() {
    let symptr = 56 + 2 * 40;
    let names = b"a_very_long_function_name\0";
    let mut f = vec![0u8; 56];
    put16(&mut f, 2, 0xffff);
    put16(&mut f, 4, 2);
    put16(&mut f, 6, 0x8664);
    f[12..28].copy_from_slice(&[0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc, 0xb8]);
    put32(&mut f, 44, 2); // sections
    put32(&mut f, 48, symptr as u32);
    put32(&mut f, 52, 5); // symbol entries, the section symbol's aux record included
    f.resize(symptr + 5 * 20, 0);
    for (i, (name, raw, flags)) in [(".text", 0x40u32, 0x6050_0020u32), (".data", 0x10, 0xC030_0040)].iter().enumerate() {
        let o = 56 + i * 40;
        f[o..o + name.len()].copy_from_slice(name.as_bytes());
        put32(&mut f, o + 16, *raw);
        put32(&mut f, o + 36, *flags);
    }
    f.extend_from_slice(&((4 + names.len()) as u32).to_le_bytes());
    f.extend_from_slice(names);
    let sym = |f: &mut [u8], i: usize, name: &[u8], value: u32, sec: u32, class: u8, aux: u8| {
        let o = symptr + i * 20;
        if name.len() > 8 {
            put32(f, o + 4, 4);
        } else {
            f[o..o + name.len()].copy_from_slice(name);
        }
        put32(f, o + 8, value);
        put32(f, o + 12, sec);
        f[o + 18] = class;
        f[o + 19] = aux;
    };
    sym(&mut f, 0, b".text", 0, 1, 3, 1);
    sym(&mut f, 2, b"main", 0, 1, 2, 0);
    sym(&mut f, 3, b"a_very_long_function_name", 0x10, 1, 2, 0);
    sym(&mut f, 4, b"helper", 0x20, 1, 3, 0);
    let bin = parse(&f).unwrap();
    assert_eq!((bin.format.as_str(), bin.arch.as_str()), ("COFF object", "x86_64"));
    let r = Report::of("t.obj", &bin);
    let s: Vec<(&str, u64, &str)> = r.sections.iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect();
    assert_eq!(s, [(".text", 0x40, "code"), (".data", 0x10, "data")]);
    let funcs: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    assert_eq!(funcs, [("helper", 0x20), ("a_very_long_function_name", 0x10), ("main", 0x10)]);
    // A symbol table cut in the middle of an entry.
    let mut cut = f.clone();
    cut.truncate(symptr + 3 * 20 + 5);
    assert!(parse(&cut).is_err());
}

/// This test executable: a real linked program, with std in it.
#[test]
#[cfg_attr(target_env = "msvc", ignore = "MSVC keeps function symbols in the PDB, which `forge size` does not read")]
fn the_running_executable() {
    let exe = std::env::current_exe().unwrap();
    let r = analyze(&exe).unwrap();
    assert!(r.code_total() > 100_000, "{r:#?}");
    let crates: Vec<&str> = r.crates.iter().map(|c| c.name.as_str()).collect();
    for c in ["std", "core", "forge"] {
        assert!(crates.contains(&c), "{c} not in {crates:?}");
    }
    assert!(r.functions.iter().any(|f| f.name.contains("size::tests::the_running_executable")), "{:?}", &r.functions[..20]);
    let text = render(&r, &View { sections: true, crates: true, functions: true, top: 5 });
    assert!(text.contains("Section") && text.contains("Crate") && text.contains("Function"), "{text}");
}

#[test]
fn garbage_is_refused() {
    assert!(parse(b"hello world, not a binary").is_err());
    assert!(parse(b"\x7fELF\x02\x01").is_err());
    let mut wasm = b"\0asm\x01\0\0\0".to_vec();
    wasm.extend_from_slice(&[10, 50, 1]);
    assert!(parse(&wasm).is_err());
}

fn report(sections: &[(&str, u64)], funcs: &[(&str, &str, u64)]) -> Report {
    let mut r = Report {
        file: "x".into(),
        file_size: sum_sizes(sections.iter().map(|s| s.1)),
        sections: sections.iter().map(|(n, s)| Entry { name: n.to_string(), size: *s, kind: "code".into(), count: 0 }).collect(),
        functions: funcs.iter().map(|(n, c, s)| Function { name: n.to_string(), krate: c.to_string(), size: *s, count: 1 }).collect(),
        ..Report::default()
    };
    let mut crates: BTreeMap<&str, u64> = BTreeMap::new();
    for (_, c, s) in funcs {
        let e = crates.entry(c).or_default();
        *e = e.saturating_add(*s);
    }
    r.crates = crates.into_iter().map(|(n, s)| Entry { name: n.into(), size: s, kind: String::new(), count: 1 }).collect();
    r.crates.sort_by_key(|c| std::cmp::Reverse(c.size));
    r
}

#[test]
fn diffs_and_baselines() {
    let old = report(&[(".text", 100_000), (".rodata", 50_000)], &[("a::f", "a", 60_000), ("b::g", "b", 30_000), ("a::gone", "a", 1000)]);
    let new = report(&[(".text", 112_700), (".rodata", 50_000), (".tbss", 64)], &[("a::f", "a", 72_000), ("b::g", "b", 30_700), ("c::new", "c", 10)]);
    // A saved baseline reads back as it was.
    let saved = serde_json::to_string(&old.to_json(0)).unwrap();
    let back = Report::from_json(&serde_json::from_str(&saved).unwrap()).unwrap();
    assert_eq!(back, old);
    let d = diff(&back, &new);
    let row = |l: &[Delta]| l.iter().map(|d| (d.name.clone(), d.change())).collect::<Vec<_>>();
    assert_eq!(row(&d.sections), [(".text".to_string(), 12_700), (".tbss".to_string(), 64)]);
    assert_eq!(row(&d.crates), [("a".to_string(), 11_000), ("b".to_string(), 700), ("c".to_string(), 10)]);
    assert_eq!(row(&d.functions), [("a::f".to_string(), 12_000), ("a::gone".to_string(), -1000), ("b::g".to_string(), 700), ("c::new".to_string(), 10)]);
    assert_eq!(d.file_size.change(), 12_764);
    let text = render_diff(&back, &new, &d, &View { sections: true, crates: true, functions: true, top: 3 });
    assert!(text.contains("+12.4 KiB"), "{text}");
    assert!(text.contains("+12.7%"), "{text}");
    assert!(text.contains("-1000 B") && text.contains("removed"), "{text}");
    assert!(text.contains("new"), "{text}");
    assert!(text.contains("(1 more)"), "{text}");
    let j = d.to_json(2);
    assert_eq!(j["functions"].as_array().unwrap().len(), 2);
    assert_eq!(j["sections"][0]["delta"], 12_700);
    // No change: said so.
    let same = diff(&old, &old);
    assert!(render_diff(&old, &old, &same, &View { sections: true, crates: true, functions: true, top: 3 }).contains("(no change)"));
}

#[test]
fn diff_and_baseline_through_the_command() {
    let dir = crate::store::test_dir("size-cmd");
    let a = dir.join("a.o");
    let b = dir.join("b.o");
    std::fs::write(&a, object("x86_64-unknown-linux-gnu")).unwrap();
    let mut m = module();
    let text = "func @_ZN5extra5added17h0123456789abcdefE(i64) -> i64 export {\nblock0(x: i64):\n  y = imul x, x\n  return y\n}\n";
    let extra = forge::ir::parse::parse_module(text).unwrap();
    m = forge::ir::parse::parse_module(&(forge::ir::print::module_to_string(&m) + &forge::ir::print::module_to_string(&extra))).unwrap();
    let opts = forge::CompileOptions { triple: "x86_64-unknown-linux-gnu".into(), ..Default::default() };
    std::fs::write(&b, forge::compile_module(m, &opts).unwrap()).unwrap();
    let base = dir.join("base.json");
    let s = |p: &std::path::Path| p.display().to_string();
    assert_eq!(cmd(&[s(&a), "--save-baseline".into(), s(&base), "--json".into()]), 0);
    let saved: Value = serde_json::from_slice(&std::fs::read(&base).unwrap()).unwrap();
    assert!(saved["functions"].as_array().unwrap().iter().any(|f| f["name"] == "my_app::big"));
    let old = load_baseline(&s(&base)).unwrap();
    let new = analyze(&b).unwrap();
    let d = diff(&old, &new);
    assert!(d.functions.iter().any(|f| f.name == "extra::added" && f.old == 0 && f.new > 0), "{d:?}");
    assert!(d.crates.iter().any(|c| c.name == "extra"), "{d:?}");
    // The other binary as the baseline gives the same answer.
    let d2 = diff(&load_baseline(&s(&a)).unwrap(), &new);
    assert_eq!(d2.functions, d.functions);
    assert_eq!(cmd(&[s(&b), "--diff".into(), s(&base)]), 0);
    assert_eq!(cmd(&[s(&b), "--crates".into(), "--filter".into(), "my_app".into()]), 0);
    assert_eq!(cmd(&[s(&dir.join("missing"))]), 1);
    assert_eq!(cmd(&["--bogus".into()]), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn options() {
    let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let o = parse_opts(&a("app --release --bin=x --target wasm32-unknown-unknown --crates -n 5 --filter serde --diff b.json --save-baseline n.json --json")).unwrap();
    assert_eq!(o.path.as_deref(), Some("app"));
    assert!(o.release && o.crates && o.json && !o.sections);
    assert_eq!((o.bin.as_deref(), o.target.as_deref(), o.top), (Some("x"), Some("wasm32-unknown-unknown"), 5));
    assert_eq!((o.filter.as_deref(), o.diff.as_deref(), o.save_baseline.as_deref()), (Some("serde"), Some("b.json"), Some("n.json")));
    assert_eq!(parse_opts(&a("")).unwrap().top, 20);
    assert!(parse_opts(&a("-n x")).is_err());
    assert_eq!(parse_opts(&a("--top 7")).unwrap().top, 7);
    assert_eq!(parse_opts(&a("--top=0")).unwrap().top, 0);
    assert_eq!(parse_opts(&a("-n x")), Err("-n needs a number".into()));
    assert_eq!(parse_opts(&a("--top x")), Err("--top needs a number".into()));
    assert_eq!(parse_opts(&a("--top=x")), Err("--top needs a number".into()));
    assert_eq!(parse_opts(&a("--top")), Err("--top needs a value".into()));
    assert_eq!(parse_opts(&a("-n")), Err("-n needs a value".into()));
    assert!(parse_opts(&a("a b")).is_err());
    let tc = parse_opts(&a("+nightly-2026-11-13 --release -p foo")).unwrap();
    assert_eq!(tc.path, None);
    assert_eq!(build_args(&tc), a("+nightly-2026-11-13 build --message-format=json-render-diagnostics --release -p=foo"));
    let pre = parse_opts_with(Some("+nightly-2026-11-13"), &a("app --release")).unwrap();
    assert_eq!(pre.path.as_deref(), Some("app"));
    assert_eq!(build_args(&pre), a("+nightly-2026-11-13 build --message-format=json-render-diagnostics --release"));
    assert_eq!(cmd_with_toolchain(Some("+nightly-2026-11-13"), &a("--help")), 0);
}

#[test]
fn boolean_options_reject_attached_values() {
    for option in ["--release=false", "-r=false", "--crates=false", "--sections=false", "--json=false"] {
        let args = [option.to_string()];
        assert!(parse_opts(&args).is_err(), "{option}");
    }
}

#[test]
fn filters_and_sizes() {
    let r = report(&[(".text", 1000)], &[("serde::a", "serde", 300), ("my::serde_glue", "my", 200), ("x::y", "x", 100)]).filtered("serde", None);
    assert_eq!(r.functions.len(), 2);
    let c: Vec<(&str, u64)> = r.crates.iter().map(|c| (c.name.as_str(), c.size)).collect();
    assert_eq!(c, [("serde", 300), ("my", 200)]);
    assert_eq!(human(512), "512 B");
    assert_eq!(human(1536), "1.5 KiB");
    assert_eq!(human(3 * 1024 * 1024), "3.0 MiB");
    assert_eq!(signed_human(-49_357), "-48.2 KiB");
    assert_eq!(signed_human(0), "0 B");
    let msgs = r#"{"reason":"compiler-artifact","target":{"kind":["lib"],"name":"l"},"executable":null}
{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"app"},"executable":"/t/debug/app"}
{"reason":"build-finished","success":true}"#;
    assert_eq!(built_executables(msgs), [("app".to_string(), PathBuf::from("/t/debug/app"))]);
}

/// A size that rounds to a full unit is shown as the next unit, never as
/// its "1024.0": 1048575 bytes is 1023.999 KiB, which rounds to "1024.0".
#[test]
fn a_size_rounding_to_a_full_unit_steps_into_the_next() {
    assert_eq!(human(1023), "1023 B");
    assert_eq!(human(1024), "1.0 KiB");
    assert_eq!(human(1024 * 1024 - 1024), "1023.0 KiB");
    assert_eq!(human(1024 * 1024 - 1), "1.0 MiB");
    assert_eq!(human(1024 * 1024), "1.0 MiB");
    assert_eq!(human(1024 * 1024 * 1024 - 1), "1.0 GiB");
    assert_eq!(signed_human(-(1024 * 1024 - 1)), "-1.0 MiB");
}

/// An active data segment whose offset is `i32.const 11`: the immediate
/// is the byte 0x0b, as `end` is. Only the section's size and its number of
/// segments are read.
#[test]
fn wasm_data_segments_are_not_scanned() {
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    // Three segments: active (memory 0), passive, active with a memory
    // index; immediates 11 (0x0b) and 0x0b0b.
    let data = [3, 0, 0x41, 0x0b, 0x0b, 2, 0x0b, 0x0b, 1, 1, 0x0b, 2, 0, 0x41, 0x8b, 0x16, 0x0b, 1, 0x0b];
    wasm_section(&mut m, 11, &data);
    let bin = parse(&m).unwrap();
    assert_eq!(bin.sections.len(), 1);
    assert_eq!((bin.sections[0].name.as_str(), bin.sections[0].size), ("data", 2 + data.len() as u64));
}

fn put64(v: &mut [u8], o: usize, x: u64) {
    v[o..o + 8].copy_from_slice(&x.to_le_bytes());
}
fn get16(v: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(v[o..o + 2].try_into().unwrap())
}
fn get32(v: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(v[o..o + 4].try_into().unwrap())
}
fn get64(v: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(v[o..o + 8].try_into().unwrap())
}

/// Offsets and sizes that overflow or point past the file are refused, not
/// a panic; string tables are read within their own bounds.
#[test]
fn malformed_elf() {
    let good = object("x86_64-unknown-linux-gnu");
    let (shoff, shentsize, shnum, shstrndx) = (get64(&good, 0x28) as usize, get16(&good, 0x3a) as usize, get16(&good, 0x3c) as usize, get16(&good, 0x3e) as usize);
    let header = |i: usize| shoff + i * shentsize;
    // Section headers at the end of the address space.
    let mut bad = good.clone();
    put64(&mut bad, 0x28, u64::MAX - 8);
    assert!(parse(&bad).is_err());
    // A section header size too small for its fields.
    let mut bad = good.clone();
    put16(&mut bad, 0x3a, 0);
    assert!(parse(&bad).is_err());
    // A symbol table whose offset overflows.
    let symtab = (0..shnum).find(|&i| get32(&good, header(i) + 4) == 2).unwrap();
    let mut bad = good.clone();
    put64(&mut bad, header(symtab) + 0x18, u64::MAX - 4);
    assert!(parse(&bad).is_err());
    // Section names: the table cut to its first byte. The names are empty,
    // not read from what follows it.
    let mut cut = good.clone();
    put64(&mut cut, header(shstrndx) + 0x20, 1);
    let bin = parse(&cut).unwrap();
    assert!(bin.sections.iter().all(|s| s.name.is_empty()), "{:?}", bin.sections);
    // Symbol names: an empty string table, no symbols.
    let strtab = get32(&good, header(symtab) + 0x28) as usize;
    let mut cut = good.clone();
    put64(&mut cut, header(strtab) + 0x20, 0);
    assert!(parse(&cut).unwrap().symbols.is_empty());
}

#[test]
fn malformed_macho() {
    let good = object("aarch64-apple-darwin");
    assert!(parse(&good).is_ok());
    // The first load command (a segment with sections) says it is 72 bytes:
    // its sections are not read past it.
    assert_eq!(get32(&good, 32), 0x19);
    assert!(get32(&good, 32 + 64) > 0);
    let mut bad = good.clone();
    put32(&mut bad, 36, 72);
    assert!(parse(&bad).is_err());
    // Load commands longer than `sizeofcmds`.
    let mut bad = good.clone();
    put32(&mut bad, 20, 16);
    assert!(parse(&bad).is_err());
    // A symbol table at the end of the address space, with many symbols.
    let mut off = 32;
    let symtab = loop {
        if get32(&good, off) == 2 {
            break off;
        }
        off += get32(&good, off + 4) as usize;
    };
    let mut bad = good.clone();
    put32(&mut bad, symtab + 8, u32::MAX);
    put32(&mut bad, symtab + 12, u32::MAX);
    assert!(parse(&bad).is_err());
    // Its string table cut to nothing: no names, no symbols.
    let mut cut = good.clone();
    put32(&mut cut, symtab + 20, 0);
    assert!(parse(&cut).unwrap().symbols.is_empty());

    // A universal binary: the slice is cut to its declared size.
    let fat = |size: u32| {
        let mut f = vec![0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 1];
        f.extend_from_slice(&0x0100_000cu32.to_be_bytes());
        f.extend_from_slice(&0u32.to_be_bytes());
        f.extend_from_slice(&28u32.to_be_bytes());
        f.extend_from_slice(&size.to_be_bytes());
        f.extend_from_slice(&0u32.to_be_bytes());
        f.extend_from_slice(&good);
        f
    };
    let whole = parse(&fat(good.len() as u32)).unwrap();
    assert_eq!(whole.format, "Mach-O universal (64-bit slice)");
    assert!(!whole.symbols.is_empty());
    // Its header and load commands only: what they point at is past it.
    let sizeofcmds = get32(&good, 20);
    assert!(parse(&fat(32 + sizeofcmds)).is_err());
    // Past the end of the file.
    assert!(parse(&fat(good.len() as u32 + 1)).is_err());
}

#[test]
fn malformed_coff() {
    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let isa = forge_x86_64::isa(triple);
    let mut m = module();
    forge::optimize_module(&mut m, forge::OptLevel::O0);
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    let good = forge::codegen_object(&*isa, &m, &funcs);
    let (symptr, nsyms) = (get32(&good, 8) as usize, get32(&good, 12) as usize);
    // The string table says it is only its size field: long names are
    // empty, not read past it (our Rust names are long: no functions).
    let mut cut = good.clone();
    put32(&mut cut, symptr + nsyms * 18, 4);
    let r = Report::of("t.obj", &parse(&cut).unwrap());
    assert!(r.functions.iter().all(|f| !f.name.contains("my_app")), "{:?}", r.functions);
    // A symbol table past the end of the file.
    let mut bad = good.clone();
    put32(&mut bad, 8, u32::MAX - 4);
    assert!(parse(&bad).is_err());
    // An optional header that puts the sections past the end.
    let mut bad = good.clone();
    put16(&mut bad, 16, u16::MAX);
    assert!(parse(&bad).is_err());
}

/// More functions than `-n` shows: the baseline keeps all of them, and a
/// binary compared with its own baseline has not changed.
#[test]
fn baselines_keep_every_function() {
    let funcs: Vec<(String, u64)> = (0..50).map(|i| (format!("a::f{i}"), 100 + i)).collect();
    let funcs: Vec<(&str, &str, u64)> = funcs.iter().map(|(n, s)| (n.as_str(), "a", *s)).collect();
    let mut r = report(&[(".text", 100_000)], &funcs);
    sort_functions(&mut r.functions);
    let saved = Report::from_json(&serde_json::from_str(&serde_json::to_string(&r.to_baseline_json()).unwrap()).unwrap()).unwrap();
    assert_eq!(saved.functions.len(), 50);
    assert_eq!(saved.functions_total, None);
    let d = diff(&saved, &r);
    assert!(d.sections.is_empty() && d.crates.is_empty() && d.functions.is_empty(), "{d:?}");
    // `--json -n 5` output as the baseline: only its functions compared.
    let cut = Report::from_json(&r.to_json(5)).unwrap();
    assert_eq!((cut.functions.len(), cut.functions_total), (5, Some(50)));
    assert!(diff(&cut, &r).functions.is_empty());
    let mut grown = r.clone();
    grown.functions[0].size += 10;
    let d = diff(&cut, &grown);
    assert_eq!(d.functions.iter().map(|d| (d.name.as_str(), d.change())).collect::<Vec<_>>(), [("a::f49", 10)]);
}

#[test]
fn filtering_a_short_baseline_keeps_crate_deltas_comparable() {
    let old = report(&[], &[("app::parse_big", "app", 50), ("app::parse_small", "app", 20), ("app::other", "app", 10)]);
    let baseline = Report::from_json(&old.to_json(1)).unwrap();
    let changes = |new: &Report, filter: &str| {
        let old = baseline.clone().filtered(filter, None);
        let new = new.clone().filtered(filter, Some(&baseline));
        diff(&old, &new)
    };
    for filter in ["app", "parse", "other"] {
        assert!(changes(&old, filter).crates.is_empty(), "{filter}");
    }
    let grown = report(&[], &[("app::parse_big", "app", 53), ("app::parse_small", "app", 27), ("app::other", "app", 10)]);
    let whole = changes(&grown, "app");
    assert_eq!((whole.crates[0].old, whole.crates[0].new), (80, 90));
    let partial = changes(&grown, "parse");
    assert_eq!((partial.crates[0].old, partial.crates[0].new), (50, 53));
    assert_eq!(partial.functions.len(), 1);
}

/// `--diff F --save-baseline F`: F is read before it is replaced.
#[test]
fn diff_reads_the_baseline_before_saving_it() {
    let dir = crate::store::test_dir("size-same-baseline");
    let a = dir.join("a.o");
    std::fs::write(&a, object("x86_64-unknown-linux-gnu")).unwrap();
    let base = dir.join("base.json");
    let s = |p: &std::path::Path| p.display().to_string();
    // A broken baseline: the command fails, and leaves it as it was.
    std::fs::write(&base, "{ not json").unwrap();
    assert_eq!(cmd(&[s(&a), "--diff".into(), s(&base), "--save-baseline".into(), s(&base)]), 1);
    assert_eq!(std::fs::read_to_string(&base).unwrap(), "{ not json");
    // A baseline of something else: compared with, then replaced.
    let empty = Report { file: "old".into(), ..Report::default() };
    std::fs::write(&base, serde_json::to_string(&empty.to_baseline_json()).unwrap()).unwrap();
    assert_eq!(cmd(&[s(&a), "--diff".into(), s(&base), "--save-baseline".into(), s(&base), "--json".into()]), 0);
    let now = load_baseline(&s(&base)).unwrap();
    assert!(diff(&now, &analyze(&a).unwrap()).functions.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sizes_do_not_overflow() {
    let d = Delta { name: "x".into(), old: u64::MAX, new: 0 };
    assert_eq!(d.change(), -i128::from(u64::MAX));
    assert!(signed_human(d.change()).starts_with('-'));
    let j = Diff { file_size: d.clone(), sections: vec![d.clone()], crates: vec![], functions: vec![] }.to_json(0);
    assert!(j["file_size"]["delta"].as_f64().unwrap() < -1e19);
    let r = report(&[(".text", u64::MAX), (".text2", u64::MAX)], &[("a::f", "a", u64::MAX), ("a::g", "a", 1)]);
    assert_eq!(r.section_total(), u64::MAX);
    assert_eq!(r.code_total(), u64::MAX);
    let _ = render(&r, &View { sections: true, crates: true, functions: true, top: 1 });
}

/// A fat (universal) Mach-O wrapping `thin` (cputype arm64) at offset 4096.
fn fat_of(thin: &[u8]) -> Vec<u8> {
    let mut f = vec![0u8; 4096];
    f[..4].copy_from_slice(&0xcafe_babe_u32.to_be_bytes());
    f[4..8].copy_from_slice(&1u32.to_be_bytes());
    for (k, x) in [0x0100_000c_u32, 0, 4096, thin.len() as u32, 12].into_iter().enumerate() {
        f[8 + 4 * k..12 + 4 * k].copy_from_slice(&x.to_be_bytes());
    }
    f.extend_from_slice(thin);
    f
}

#[test]
fn binaries_survive_adversarial_input() {
    use crate::fuzz::{adversarial, no_panic};
    let macho = object("aarch64-apple-darwin");
    let mut seeds = vec![
        object("x86_64-unknown-linux-gnu"),
        object("aarch64-unknown-linux-gnu"),
        object("x86_64-apple-darwin"),
        fat_of(&macho),
        macho,
        object("wasm32-unknown-unknown"),
        component(),
    ];
    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let isa = forge_x86_64::isa(triple);
    let mut m = module();
    forge::optimize_module(&mut m, forge::OptLevel::O0);
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    seeds.push(forge::codegen_object(&*isa, &m, &funcs));
    for (k, seed) in seeds.iter().enumerate() {
        assert!(parse(seed).is_ok(), "seed {k}");
        for input in adversarial(seed, 1500, 0xb1f + k as u64) {
            if let Ok(bin) = no_panic("size::binfmt::parse", &input, || parse(&input)) {
                no_panic("size::Report::of", &input, || Report::of("fuzz", &bin));
            }
        }
    }
}

#[test]
fn huge_counts_and_offsets_are_refused() {
    use crate::fuzz::no_panic;
    // Headers alone, claiming u32::MAX sections / commands / symbols.
    let mut elf = b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0".to_vec();
    elf.resize(64, 0xff);
    let mut macho = 0xfeed_facf_u32.to_le_bytes().to_vec();
    macho.resize(32, 0xff);
    let mut fat = 0xcafe_babe_u32.to_be_bytes().to_vec();
    fat.extend_from_slice(&[0x7f, 0xff, 0xff, 0xff]);
    let mut coff = vec![0x64, 0x86, 0xff, 0xff];
    coff.resize(20, 0xff);
    let mut pe = b"MZ".to_vec();
    pe.resize(0x40, 0);
    pe[0x3c..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut wasm = b"\0asm\x01\0\0\0\x00".to_vec();
    wasm.extend_from_slice(&[0xff; 10]);
    let mut component = b"\0asm\x0d\0\x01\0\x01".to_vec();
    component.extend_from_slice(&[0xff; 10]);
    for input in [elf, macho, fat, coff, pe, wasm, component] {
        assert!(no_panic("size::binfmt::parse", &input, || parse(&input)).is_err(), "{input:02x?}");
    }
}
/// An ELF64 with more than 0xff00 sections: the section indexes of its
/// symbols do not fit in `st_shndx`, so they are 0xffff (SHN_XINDEX) and the
/// real ones live in a SHT_SYMTAB_SHNDX table linked to the symbol table.
/// `symtab_name` names the symbol table (`.symtab` or `.dynsym`); `shndx`
/// is the extended table's link and size in bytes (`None`: no table).
fn many_section_elf64(symtab_name: &str, shndx: Option<(u32, u64)>) -> Vec<u8> {
    let nsec = 0x10020; // more than 0xff00
    let shstr = [b"\0.text\0.shstrtab\0".as_slice(), symtab_name.as_bytes(), b"\0.strtab\0", symtab_name.as_bytes(), b"_shndx\0"].concat();
    let strtab = [b"\0".as_slice(), BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0", V0.as_bytes(), b"\0"].concat();
    let sym_name = 17;
    let str_name = 17 + symtab_name.len() as u32 + 1;
    let shndx_name = str_name + b".strtab\0".len() as u32;
    let text_size = 0x200u64;
    let text_off = 0x40;
    let nsyms = 4;
    let ent = 24;
    let sym_off = text_off + text_size as usize;
    let str_off = sym_off + nsyms * ent;
    let shndx_off = str_off + strtab.len();
    let shndx_len = nsyms * 4;
    let shstr_off = shndx_off + shndx_len;
    let sh_off = (shstr_off + shstr.len() + 7) & !7;
    let sh = 64;
    let mut f = vec![0u8; sh_off + (nsec + 1) * sh];
    f[..4].copy_from_slice(b"\x7fELF");
    f[4] = 2;
    f[5] = 1;
    f[6] = 1;
    put16(&mut f, 16, 1);
    put16(&mut f, 18, 62);
    put32(&mut f, 20, 1);
    put64(&mut f, 0x28, sh_off as u64);
    put16(&mut f, 0x34, 64);
    put16(&mut f, 0x3a, sh as u16);
    // Extended numbering: the real count and name table index in header 0.
    put16(&mut f, 0x3c, 0);
    put16(&mut f, 0x3e, 2);
    f[text_off..text_off + text_size as usize].fill(0x90);
    let sym = |f: &mut [u8], i: usize, name: u32, value: u64, size: u64, info: u8| {
        let o = sym_off + i * ent;
        put32(f, o, name);
        f[o + 4] = info;
        put16(f, o + 6, 0xffff);
        put64(f, o + 8, value);
        put64(f, o + 16, size);
    };
    // Two functions and an object: all with st_shndx = SHN_XINDEX.
    sym(&mut f, 1, 1, 0x1000, 0x40, 0x12);
    sym(&mut f, 2, BIG.len() as u32 + 2, 0x1040, 0x20, 0x12);
    sym(&mut f, 3, BIG.len() as u32 + SMALL.len() as u32 + 3, 0x1080, 8, 0x11);
    f[str_off..str_off + strtab.len()].copy_from_slice(&strtab);
    // The extended indexes, one u32 per symbol: section 1 (.text) for the
    // functions, section 6 (a data section) for the object.
    for (i, sec) in [0u32, 1, 1, 6].into_iter().enumerate() {
        put32(&mut f, shndx_off + i * 4, sec);
    }
    f[shstr_off..shstr_off + shstr.len()].copy_from_slice(&shstr);
    let h = |f: &mut [u8], i: usize, name: u32, ty: u32, flags: u64, off: usize, size: usize, link: u32, info: u32, entsize: usize| {
        let o = sh_off + i * sh;
        put32(f, o, name);
        put32(f, o + 4, ty);
        put64(f, o + 8, flags);
        put64(f, o + 0x18, off as u64);
        put64(f, o + 0x20, size as u64);
        put32(f, o + 0x28, link);
        put32(f, o + 0x2c, info);
        put64(f, o + 0x30, 1);
        put64(f, o + 0x38, entsize as u64);
    };
    put64(&mut f, sh_off + 0x20, (nsec + 1) as u64);
    put32(&mut f, sh_off + 0x28, 2);
    h(&mut f, 1, 1, 1, 6, text_off, text_size as usize, 0, 0, 0);
    h(&mut f, 2, 7, 3, 0, shstr_off, shstr.len(), 0, 0, 0);
    let sym_ty = if symtab_name == ".symtab" { 2 } else { 11 };
    h(&mut f, 3, sym_name, sym_ty, 0, sym_off, nsyms * ent, 4, 1, ent);
    h(&mut f, 4, str_name, 3, 0, str_off, strtab.len(), 0, 0, 0);
    if let Some((link, size)) = shndx {
        h(&mut f, 5, shndx_name, 18, 0, shndx_off, size as usize, link, 0, 4);
    }
    for i in 6..=nsec {
        // Section 6 is data; the rest are code.
        h(&mut f, i, 0, 1, if i == 6 { 3 } else { 6 }, text_off, 0x10, 0, 0, 0);
    }
    f
}

/// A symbol's section index of 0xffff (SHN_XINDEX) is read from the
/// SHT_SYMTAB_SHNDX table linked to its symbol table, for `.symtab` and
/// `.dynsym` alike (readelf resolves them the same way): each symbol keeps
/// the section the extended table names for it. Without that table (or with
/// one linked to another table, or one cut short) the symbol cannot be
/// placed, and is dropped rather than put in a bogus section.
#[test]
fn shn_xindex_symbols_keep_their_section() {
    let full = 4 * 4; // one u32 per symbol, the null one included
    for (name, shndx) in [(".symtab", Some((3, full))), (".dynsym", Some((3, full))), (".symtab", Some((4, full))), (".symtab", Some((3, 4))), (".symtab", None)] {
        let f = many_section_elf64(name, shndx);
        let bin = parse(&f).unwrap();
        let names: Vec<(&str, u64)> = bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect();
        if shndx != Some((3, full)) {
            assert!(names.is_empty(), "{name} {shndx:?}: {names:?}");
            continue;
        }
        assert_eq!(names, [(BIG, 0x40), (SMALL, 0x20), (V0, 8)], "{name}");
        let text = bin.sections.iter().position(|s| s.name == ".text").unwrap();
        assert_eq!(bin.symbols[0].section, text, "{name}");
        assert_eq!(bin.symbols[1].section, text, "{name}");
        // The object is in the data section the extended table names for it.
        let data = bin.sections.iter().position(|s| s.kind == SectionKind::Data).unwrap();
        assert_eq!(bin.sections[data].size, 0x10, "{name}");
        assert_eq!(bin.symbols[2].section, data, "{name}");
        let r = Report::of("t.o", &bin);
        assert_eq!(r.functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["my_app::big", "other::small"], "{name}");
    }
    // An extended index of 0xff00 or more is what SHN_XINDEX is for (an
    // assembler uses it only then): a real section, not a reserved value.
    let mut f = many_section_elf64(".symtab", Some((3, full)));
    let sh_off = u64::from_le_bytes(f[0x28..0x30].try_into().unwrap()) as usize;
    let shndx_off = u64::from_le_bytes(f[sh_off + 5 * 64 + 0x18..][..8].try_into().unwrap()) as usize;
    put32(&mut f, shndx_off + 2 * 4, 0xff10);
    let bin = parse(&f).unwrap();
    let small = bin.symbols.iter().find(|s| s.name == SMALL).expect("the symbol in section 0xff10 is kept");
    // Ours are ELF's minus header 0 (SHT_NULL, no section).
    assert_eq!(small.section, 0xff10 - 1);
    assert_eq!(bin.sections[small.section].kind, SectionKind::Code);
}
