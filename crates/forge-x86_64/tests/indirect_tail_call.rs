//! Indirect sibling tail call (`call_indirect` in tail position) codegen tests
//! across SysV and Win64 targets.

use forge_codegen::{CodegenContext, CompiledFunction, Triple};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

/// True if `code` contains an indirect `jmp *%r64` (`FF /4`, mod=11).
fn has_jmp_reg(code: &[u8]) -> bool {
    code.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xe0)
}

/// True if `code` contains an indirect `jmp` through memory (`FF /4`,
/// mod=00/01/10), with or without REX.
fn has_jmp_mem(code: &[u8]) -> bool {
    code.windows(2).any(|w| w[0] == 0xff && (w[1] >> 3) & 7 == 4 && w[1] >> 6 != 3)
}

/// True if `code` contains `mov r11, [mem]` (`4C/4D 8B /3`, mod=00/01/10).
fn has_load_r11(code: &[u8]) -> bool {
    code.windows(3).any(|w| (w[0] & 0xfe) == 0x4c && w[1] == 0x8b && (w[2] >> 3) & 7 == 3 && w[2] >> 6 != 3)
}

/// True if `code` contains an indirect `call *%r64` (`FF /2`, mod=11).
fn has_call_reg(code: &[u8]) -> bool {
    code.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xd0)
}

/// True if `code` ends with `jmp *%r11` (`41 FF E3` on SysV or `49 FF E3` on Win64).
fn ends_with_jmp_r11(code: &[u8]) -> bool {
    code.len() >= 3 && (code[code.len() - 3] == 0x41 || code[code.len() - 3] == 0x49)
        && code[code.len() - 2] == 0xff
        && code[code.len() - 1] == 0xe3
}

/// True if `code` contains a Win64 `rex64 jmp [mem]` with a displacement
/// (`48/49 FF /4`, ModRM mod=01/10), which a framed epilogue may not end in.
fn has_win64_jmp_mem_disp(code: &[u8]) -> bool {
    code.windows(3).any(|w| (w[0] & 0xfe) == 0x48 && w[1] == 0xff && (w[2] >> 3) & 7 == 4 && matches!(w[2] >> 6, 1 | 2))
}

/// True if `code` ends with `pop rbp` then `jmp *%r64` (`5D`, optional
/// REX, `FF /4` mod=11): the frame is gone and the jump reads no memory.
fn ends_with_pop_rbp_jmp_reg(code: &[u8]) -> bool {
    let n = code.len();
    let jmp_reg = |at: usize| code[at] == 0xff && (code[at + 1] & 0xf8) == 0xe0;
    (n >= 3 && jmp_reg(n - 2) && code[n - 3] == 0x5d)
        || (n >= 4 && jmp_reg(n - 2) && (code[n - 3] & 0xf0) == 0x40 && code[n - 4] == 0x5d)
}

/// True if `code` ends with Win64 `rex64 jmp [mem]` (`48/49 FF /4`, mod=00/01/10).
fn ends_with_win64_jmp_mem(code: &[u8]) -> bool {
    (3..=8).any(|len| {
        let Some(at) = code.len().checked_sub(len) else { return false };
        let (rex, op, modrm) = (code[at], code[at + 1], code[at + 2]);
        let (md, rm) = (modrm >> 6, modrm & 7);
        let sib = usize::from(md != 3 && rm == 4);
        let base5 = sib == 1 && code.get(at + 3).is_some_and(|b| b & 7 == 5);
        let disp = match md {
            0 if rm == 5 || base5 => 4,
            1 => 1,
            2 => 4,
            _ => 0,
        };
        (rex & 0xfe) == 0x48 && op == 0xff && (modrm >> 3) & 7 == 4 && md != 3 && 3 + sib + disp == len
    })
}

#[test]
fn leaf_indirect_tail_call_sysv_and_win64() {
    let ir = r#"
func @dispatch(i64, i64, i64) -> i8 zext export {
  sig0 = (i64, i64, i64) -> i8 zext
block0(ip: i64, sp: i64, acc: i64):
  k = iconst.i64 8
  next_ip = iadd ip, k
  fp = load.i64 next_ip
  r = call_indirect sig0, fp(next_ip, sp, acc)
  nn = nonnull.i8 r
  return nn
}
"#;
    // The target is the one use of a load: the jump reads it, `jmp [rdi+8]`
    // (`FF 67 08`) after `add rdi, 8`, or through the copy of `ip`.
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let cf = compile(triple, ir, "dispatch");
        assert!(has_jmp_mem(&cf.code), "{triple}: expected jmp [mem]: {:02x?}", cf.code);
        assert!(!has_jmp_reg(&cf.code), "{triple}: the load should fold into the jump: {:02x?}", cf.code);
        assert!(!has_call_reg(&cf.code), "{triple}: unexpected call *%r: {:02x?}", cf.code);
    }

    let win = compile("x86_64-pc-windows-msvc", ir, "dispatch");
    assert!(ends_with_win64_jmp_mem(&win.code), "win64: expected rex64 jmp [mem] last: {:02x?}", win.code);
    assert!(!has_call_reg(&win.code), "win64: unexpected call *%r: {:02x?}", win.code);
}

#[test]
fn a_target_read_before_a_store_or_used_twice_stays_in_a_register() {
    // A store between the load and the call may change what it read; a
    // second use needs the value in a register anyway.
    for body in [
        "  fp = load.i64 next_ip\n  store acc, sp\n  r = call_indirect sig0, fp(next_ip, sp, acc)",
        "  fp = load.i64 next_ip\n  r = call_indirect sig0, fp(next_ip, fp, acc)",
    ] {
        let ir = format!(
            "func @dispatch(i64, i64, i64) -> i64 export {{\n  sig0 = (i64, i64, i64) -> i64\nblock0(ip: i64, sp: i64, acc: i64):\n  k = iconst.i64 8\n  next_ip = iadd ip, k\n{body}\n  return r\n}}\n"
        );
        let cf = compile("x86_64-unknown-linux-gnu", &ir, "dispatch");
        assert!(has_jmp_reg(&cf.code), "{body}: expected jmp *%r: {:02x?}", cf.code);
        assert!(!has_jmp_mem(&cf.code), "{body}: unexpected jmp [mem]: {:02x?}", cf.code);
    }
}

#[test]
fn a_target_addressed_by_a_restored_register_is_read_before_the_epilogue() {
    // `p` is live across an earlier call, so it lives in a callee-saved
    // register that the epilogue restores: the target is loaded into r11
    // first (`mov r11, [p]; ...; jmp r11`).
    let ir = r#"
decl @helper(i64) -> i64 import
func @saved_base(i64, i64) -> i64 export {
  sig0 = (i64, i64) -> i64
block0(p: i64, x: i64):
  y = call @helper(x)
  fp = load.i64 p
  r = call_indirect sig0, fp(y, x)
  return r
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "saved_base");
        assert!(ends_with_jmp_r11(&cf.code), "{triple}: expected jmp *%r11 last: {:02x?}", cf.code);
        assert!(has_load_r11(&cf.code), "{triple}: expected the target read into r11: {:02x?}", cf.code);
        assert!(!has_jmp_mem(&cf.code), "{triple}: the epilogue restores the base: {:02x?}", cf.code);
        assert!(!has_call_reg(&cf.code), "{triple}: unexpected call *%r: {:02x?}", cf.code);
    }
}

#[test]
fn callee_saved_target_preserved_across_epilogue_via_r11() {
    // `fp` is live across an earlier call, so regalloc places it in a
    // callee-saved register; emission must copy it to `r11` before `epilogue()`
    // restores callee-saved registers and emit `jmp *%r11`.
    let ir = r#"
decl @helper(i64) -> i64 import
func @saved_target(i64, i64) -> i64 export {
  ss0 = slot 4096 align 16
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  p = stack_addr ss0
  store x, p
  return z
block2:
  y = call @helper(x)
  r = call_indirect sig0, fp(y, x)
  return r
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "saved_target");
        assert!(has_jmp_reg(&cf.code), "{triple}: expected jmp *%r: {:02x?}", cf.code);
        assert!(!has_call_reg(&cf.code), "{triple}: unexpected call *%r: {:02x?}", cf.code);
        assert!(ends_with_jmp_r11(&cf.code), "{triple}: callee-saved target should be copied to r11 before epilogue: {:02x?}", cf.code);
    }
}

#[test]
fn escaping_stack_addr_prevents_indirect_tail_call() {
    let ir = r#"
func @escapes(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  p = stack_addr ss0
  store x, p
  r = call_indirect sig0, fp(p, x)
  return r
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "escapes");
        assert!(has_call_reg(&cf.code), "{triple}: escaping stack_addr must keep call *%r: {:02x?}", cf.code);
        assert!(!has_jmp_reg(&cf.code), "{triple}: escaping stack_addr must not emit jmp *%r: {:02x?}", cf.code);
    }
}

#[test]
fn win64_v128_arg_rejects_indirect_tail_call() {
    let ir = r#"
func @v128_tail(i64, v128) -> v128 export {
  sig0 = (v128) -> v128
block0(fp: i64, v: v128):
  r = call_indirect sig0, fp(v)
  return r
}
"#;
    let win = compile("x86_64-pc-windows-msvc", ir, "v128_tail");
    assert!(has_call_reg(&win.code), "win64 v128 indirect call must not tail-call: {:02x?}", win.code);
    assert!(!has_jmp_reg(&win.code), "win64 v128 indirect call must not emit jmp *%r: {:02x?}", win.code);
}

#[test]
fn a_target_read_through_a_stack_address_is_read_before_the_epilogue() {
    // A stack slot's address reaching the load in a plain register (a
    // block parameter, a select, or on Win64 a slot aligned above 16, which
    // is not addressed from the frame) is no register the epilogue
    // restores, yet `pop rbp; jmp [rax]` would read the freed frame: the
    // target is loaded first and the jump goes through a register.
    let block_param = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  sig0 = (i64, i64) -> i64
block0(t: i64, x: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store t, p
  store t, q
  z = iconst.i64 0
  c = icmp ne x, z
  brif c, block1, block2
block1:
  jump block3(p)
block2:
  jump block3(q)
block3(a: i64):
  fp = load.i64 a
  r = call_indirect sig0, fp(x, x)
  return r
}
"#;
    let select = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  sig0 = (i64, i64) -> i64
block0(t: i64, x: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store t, p
  store t, q
  z = iconst.i64 0
  c = icmp ne x, z
  a = select c, p, q
  fp = load.i64 a
  r = call_indirect sig0, fp(x, x)
  return r
}
"#;
    let aligned = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 32
  sig0 = (i64, i64) -> i64
block0(t: i64, x: i64):
  p = stack_addr ss0
  store t, p
  fp = load.i64 p
  r = call_indirect sig0, fp(x, x)
  return r
}
"#;
    let both = ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"];
    let cases = [("block param", block_param, &both[..]), ("select", select, &both[..]), ("align 32", aligned, &both[1..])];
    for (what, ir, triples) in cases {
        for &triple in triples {
            let cf = compile(triple, ir, "f");
            assert!(!has_call_reg(&cf.code), "{what} {triple}: expected a tail call: {:02x?}", cf.code);
            assert!(!has_jmp_mem(&cf.code), "{what} {triple}: jmp [mem] after the epilogue reads the freed frame: {:02x?}", cf.code);
            assert!(
                ends_with_pop_rbp_jmp_reg(&cf.code),
                "{what} {triple}: expected the target in a register before `pop rbp; jmp *%r`: {:02x?}",
                cf.code
            );
        }
    }
}

#[test]
fn a_framed_win64_epilogue_jumps_through_memory_only_without_displacement() {
    // The x64 unwinder accepts only ModRM mod=00 for a `jmp [mem]` ending a
    // framed epilogue. A target address with a displacement is read into
    // r11 first; without one the jump keeps `jmp [rax]`.
    let ir = |disp: i64| {
        format!(
            r#"
decl @helper(i64) -> i64 import
func @framed(i64, i64) -> i64 export {{
  sig0 = (i64, i64) -> i64
block0(p: i64, x: i64):
  y = call @helper(p)
  k = iconst.i64 {disp}
  a = iadd y, k
  fp = load.i64 a
  r = call_indirect sig0, fp(x, x)
  return r
}}
"#
        )
    };
    let win = "x86_64-pc-windows-msvc";
    for disp in [8, 0x1000] {
        let cf = compile(win, &ir(disp), "framed");
        assert!(!has_call_reg(&cf.code), "disp {disp}: expected a tail call: {:02x?}", cf.code);
        assert!(!has_win64_jmp_mem_disp(&cf.code), "disp {disp}: framed epilogue ends in a mod=01/10 jmp [mem]: {:02x?}", cf.code);
        assert!(has_load_r11(&cf.code), "disp {disp}: expected the target read into r11: {:02x?}", cf.code);
        assert!(ends_with_jmp_r11(&cf.code), "disp {disp}: expected jmp *%r11 last: {:02x?}", cf.code);
    }

    let cf = compile(win, &ir(0), "framed");
    assert!(ends_with_win64_jmp_mem(&cf.code), "disp 0: expected rex64 jmp [mem] last: {:02x?}", cf.code);
    assert!(!has_win64_jmp_mem_disp(&cf.code), "disp 0: unexpected mod=01/10 jmp [mem]: {:02x?}", cf.code);

    // System V has no such rule: the displacement stays in the jump.
    let cf = compile("x86_64-unknown-linux-gnu", &ir(8), "framed");
    assert!(has_jmp_mem(&cf.code), "sysv: expected jmp [mem]: {:02x?}", cf.code);
    assert!(!has_load_r11(&cf.code), "sysv: unexpected load into r11: {:02x?}", cf.code);
}
