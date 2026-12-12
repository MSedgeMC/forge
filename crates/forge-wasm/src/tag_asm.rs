//! Assembly that only defines WebAssembly tags, assembled without an
//! assembler.
//!
//! std's `unwind` defines the tag every Rust panic throws in `global_asm!`:
//!
//! ```text
//! .globl __cpp_exception
//! .tagtype __cpp_exception i32
//! __cpp_exception:
//! ```
//!
//! The host's assembler may not know wasm32 at all (an Apple clang,
//! MSVC's), and such assembly holds no instruction and no data.
//! [`assemble`] writes the object LLVM's assembler writes for it: the types,
//! the tags and their symbols, in the same order and with the same flags.
//! Any other assembly is not for it.

use crate::encode::{sec, uleb32, write_custom_section, write_section, write_str};
use crate::object::{
    LINKING_VERSION, SYMTAB_TAG, WASM_SYM_BINDING_LOCAL, WASM_SYM_BINDING_WEAK, WASM_SYM_VISIBILITY_HIDDEN,
    WASM_SYMBOL_TABLE,
};

/// A symbol the assembly names, in the order LLVM registers them: at its
/// first `.globl`, `.weak` or `.hidden`, or at its label.
struct Symbol<'a> {
    name: &'a str,
    defined: bool,
    global: bool,
    weak: bool,
    hidden: bool,
}

impl Symbol<'_> {
    /// The flags of the symbol table: a symbol is local unless a directive
    /// makes it global or weak, and a weak one is never local.
    fn flags(&self) -> u32 {
        let binding = if self.weak {
            WASM_SYM_BINDING_WEAK
        } else if self.global {
            0
        } else {
            WASM_SYM_BINDING_LOCAL
        };
        binding | if self.hidden { WASM_SYM_VISIBILITY_HIDDEN } else { 0 }
    }
}

/// A plain symbol name. Not one LLVM gives a meaning to: a leading `.` (a
/// directive, a private `.L` label), quotes, `@` (a relocation suffix).
fn ident(name: &str) -> Option<&str> {
    let mut chars = name.chars();
    let first = chars.next()?;
    let plain = (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'));
    plain.then_some(name)
}

/// The value type `name` is in a `.tagtype`.
fn valtype(name: &str) -> Option<u8> {
    Some(match name {
        "i32" => 0x7F,
        "i64" => 0x7E,
        "f32" => 0x7D,
        "f64" => 0x7C,
        "v128" => 0x7B,
        "funcref" => 0x70,
        "externref" => 0x6F,
        "exnref" => 0x69,
        _ => return None,
    })
}

/// `.section .text.name,"",@`: the section of code, of which there is none.
fn text_section(args: &str) -> bool {
    let args: String = args.split_whitespace().collect();
    args.strip_suffix(",\"\",@")
        .is_some_and(|name| name == ".text" || name.strip_prefix(".text.").is_some_and(|rest| ident(rest).is_some()))
}

/// The symbol `name`, registered now if the assembly did not name it yet.
fn symbol<'s, 'a>(symbols: &'s mut Vec<Symbol<'a>>, name: &'a str) -> &'s mut Symbol<'a> {
    let at = symbols.iter().position(|s| s.name == name).unwrap_or_else(|| {
        symbols.push(Symbol { name, defined: false, global: false, weak: false, hidden: false });
        symbols.len() - 1
    });
    &mut symbols[at]
}

/// The relocatable object of `text` when all it does is define tags:
/// `.globl`, `.weak` and `.hidden` of a tag, its `.tagtype` and its label,
/// with comments (`#`, `//`), several statements to a line (`;`, or after a
/// label) and `.text` or `.section .text.*`.
///
/// `None` for anything else, which the caller gives to a real assembler: an
/// instruction, another directive, a label without a `.tagtype` (a function,
/// data), a `.tagtype` or a `.globl` without a label (an import), a symbol
/// defined twice, no tag at all.
///
/// The object is LLVM's but for two things. Its sizes are not padded to five
/// bytes. And it has a `target_features` section of one entry,
/// `+exception-handling`, which a tag section needs: LLVM's assembler writes
/// none without `-mattr`, and its compiler the features of the whole module.
/// Nothing says whether the memory is shared (`+atomics`, `-shared-mem`):
/// the object has no code and no data, and links either way.
pub fn assemble(text: &str) -> Option<Vec<u8>> {
    // A block comment may hold a line break, or hide a statement.
    if text.contains("/*") {
        return None;
    }
    let mut symbols: Vec<Symbol> = Vec::new();
    // The last `.tagtype` of a name is its type.
    let mut signatures: Vec<(&str, Vec<u8>)> = Vec::new();
    for line in text.lines() {
        let line = line.find('#').map_or(line, |at| &line[..at]);
        let line = line.find("//").map_or(line, |at| &line[..at]);
        for statement in line.split(';') {
            let mut rest = statement.trim();
            // `name:`, and what follows on the line is one more statement.
            while let Some((name, after)) = rest.split_once(':')
                && let Some(name) = ident(name.trim_end())
            {
                let label = symbol(&mut symbols, name);
                if label.defined {
                    return None;
                }
                label.defined = true;
                rest = after.trim_start();
            }
            if rest.is_empty() {
                continue;
            }
            let (directive, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            let args = args.trim();
            match directive {
                ".globl" | ".global" | ".weak" | ".hidden" => {
                    for name in args.split(',') {
                        let named = symbol(&mut symbols, ident(name.trim())?);
                        match directive {
                            ".weak" => named.weak = true,
                            ".hidden" => named.hidden = true,
                            _ => named.global = true,
                        }
                    }
                }
                ".tagtype" => {
                    let (name, types) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
                    let name = ident(name)?;
                    let types = types.trim();
                    let params = if types.is_empty() {
                        Vec::new()
                    } else {
                        types.split(',').map(|ty| valtype(ty.trim())).collect::<Option<Vec<u8>>>()?
                    };
                    match signatures.iter_mut().find(|(of, _)| *of == name) {
                        Some((_, old)) => *old = params,
                        None => signatures.push((name, params)),
                    }
                }
                ".text" if args.is_empty() => {}
                ".section" if text_section(args) => {}
                _ => return None,
            }
        }
    }
    // Every symbol is a tag this object defines, and every type is a
    // symbol's: nothing is left for another object to define.
    if symbols.is_empty()
        || symbols.iter().any(|s| !s.defined)
        || signatures.iter().any(|(of, _)| symbols.iter().all(|s| s.name != *of))
    {
        return None;
    }

    // Function types `(params) -> ()`, each once, in the order of the tags.
    let mut types: Vec<&[u8]> = Vec::new();
    let mut tags = Vec::with_capacity(symbols.len());
    for s in &symbols {
        let params = signatures.iter().find(|(of, _)| *of == s.name)?.1.as_slice();
        let index = types.iter().position(|ty| *ty == params).unwrap_or_else(|| {
            types.push(params);
            types.len() - 1
        });
        tags.push(index as u32);
    }

    let mut out = b"\0asm\x01\x00\x00\x00".to_vec();
    let mut payload = Vec::new();
    uleb32(&mut payload, types.len() as u32);
    for params in types {
        payload.push(0x60);
        uleb32(&mut payload, params.len() as u32);
        payload.extend_from_slice(params);
        payload.push(0);
    }
    write_section(&mut out, sec::TYPE, &payload);

    // The memory every object imports: `env.__linear_memory`, no page.
    payload.clear();
    payload.push(1);
    write_str(&mut payload, "env");
    write_str(&mut payload, "__linear_memory");
    payload.extend_from_slice(&[0x02, 0x00, 0x00]);
    write_section(&mut out, sec::IMPORT, &payload);

    // Each tag: the attribute 0 (an exception), and its type.
    payload.clear();
    uleb32(&mut payload, tags.len() as u32);
    for ty in tags {
        payload.push(0);
        uleb32(&mut payload, ty);
    }
    write_section(&mut out, sec::TAG, &payload);

    // The symbols: defined, so each has its name and none is
    // `WASM_SYM_UNDEFINED`.
    payload.clear();
    uleb32(&mut payload, symbols.len() as u32);
    for (index, s) in symbols.iter().enumerate() {
        payload.push(SYMTAB_TAG);
        uleb32(&mut payload, s.flags());
        uleb32(&mut payload, index as u32);
        write_str(&mut payload, s.name);
    }
    let mut linking = Vec::new();
    uleb32(&mut linking, LINKING_VERSION);
    linking.push(WASM_SYMBOL_TABLE);
    uleb32(&mut linking, payload.len() as u32);
    linking.extend_from_slice(&payload);
    write_custom_section(&mut out, "linking", &linking);

    let mut features = vec![1, b'+'];
    write_str(&mut features, "exception-handling");
    write_custom_section(&mut out, "target_features", &features);
    Some(out)
}
