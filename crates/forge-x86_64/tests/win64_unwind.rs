//! Decodes the Win64 `UNWIND_INFO` records of `forge-x86_64` and checks every
//! entry against the prologue bytes it describes: each code offset is the end
//! of a prologue instruction with that effect, the codes come in descending
//! offset order, and together they describe exactly the stack the prologue
//! allocated. The same check runs on the records of a function's `.pdata`
//! ranges, whose offsets are relative to their own range.

use forge_codegen::{CompiledFunction, Triple, UnwindInfo};

const WIN64: &str = "x86_64-pc-windows-gnu";
const WIN64_MSVC: &str = "x86_64-pc-windows-msvc";

fn compile(ir: &str, triple: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    PushNonVol { reg: u8 },
    AllocLarge { size: u32 },
    AllocSmall { size: u32 },
    SaveXmm { reg: u8, off: u32 },
    SetFpreg,
}

/// Decodes a version-1 x64 `UNWIND_INFO` record into `(code offset, effect)`,
/// with the multi-slot operations (`ALLOC_LARGE`, `SAVE_XMM128_FAR`) as one
/// entry each.
fn decode(record: &[u8]) -> Vec<(u8, Op)> {
    assert!(record.len() >= 4, "short UNWIND_INFO {record:02x?}");
    assert_eq!(record[0], 1, "version 1 with no flags, got {record:02x?}");
    assert_eq!(record[3], 0, "no frame register or offset in this prologue, got {record:02x?}");
    let count = usize::from(record[2]);
    assert!(record.len() >= 4 + 2 * count, "truncated UNWIND_INFO {record:02x?}");
    let mut codes = Vec::new();
    let mut i = 0;
    while i < count {
        let at = 4 + 2 * i;
        let (off, op) = (record[at], record[at + 1] & 0xf);
        let info = record[at + 1] >> 4;
        let op = match op {
            0 => Op::PushNonVol { reg: info },
            1 if info == 0 => {
                i += 1;
                Op::AllocLarge { size: u32::from(u16::from_le_bytes([record[at + 2], record[at + 3]])) * 8 }
            }
            1 => {
                i += 2;
                Op::AllocLarge { size: u32::from_le_bytes(record[at + 2..at + 6].try_into().unwrap()) }
            }
            2 => Op::AllocSmall { size: (u32::from(info) + 1) * 8 },
            3 => Op::SetFpreg,
            8 => {
                i += 1;
                Op::SaveXmm { reg: info, off: u32::from(u16::from_le_bytes([record[at + 2], record[at + 3]])) * 16 }
            }
            9 => {
                i += 2;
                Op::SaveXmm { reg: info, off: u32::from_le_bytes(record[at + 2..at + 6].try_into().unwrap()) }
            }
            other => panic!("unexpected unwind op {other} in {record:02x?}"),
        };
        codes.push((off, op));
        i += 1;
    }
    codes
}

/// One prologue instruction: where it ends, what it is, and the `rsp` delta
/// so far (`rbp - rsp` once the frame pointer is set).
struct Step {
    end: usize,
    what: String,
    delta: i64,
    rbp_minus_rsp: Option<i64>,
}

/// Decodes the prologue instructions of the Win64 prologue far enough to know
/// where each ends and what it does to `rsp`.
fn prologue(code: &[u8], len: usize) -> Vec<Step> {
    let mut out: Vec<Step> = Vec::new();
    let (mut i, mut delta, mut rbp) = (0, 0i64, None);
    while i < len {
        let start = i;
        let b = code[i];
        let (what, d) = if (0x53..=0x57).contains(&b) {
            i += 1;
            (format!("push {}", b - 0x50), -8)
        } else if b == 0x41 && (0x50..=0x57).contains(&code[i + 1]) {
            i += 2;
            (format!("push {}", code[i - 1] - 0x50 + 8), -8)
        } else if b == 0x48 && code[i + 1] == 0x89 && code[i + 2] == 0xe5 {
            i += 3;
            rbp = Some(0);
            ("mov rbp, rsp".to_string(), 0)
        } else if b == 0x48 && code[i + 1] == 0x89 && code[i + 2] == 0xd5 {
            i += 3;
            ("mov rbp, rdx".to_string(), 0)
        } else if b == 0x48 && code[i + 1] == 0x89 && code[i + 2] == 0x54 && code[i + 3] == 0x24 {
            i += 5;
            (format!("mov [rsp+{}], rdx", code[i - 1]), 0)
        } else if b == 0x48 && code[i + 1] == 0x83 && code[i + 2] == 0xec {
            i += 4;
            (format!("sub rsp, {}", code[i - 1] as i8), -(code[i - 1] as i8 as i64))
        } else if b == 0x48 && code[i + 1] == 0x81 && code[i + 2] == 0xec {
            let imm = i32::from_le_bytes(code[i + 3..i + 7].try_into().unwrap()) as i64;
            i += 7;
            (format!("sub rsp, {imm}"), -imm)
        } else if b == 0xb8 {
            i += 5;
            (format!("mov eax, {}", u32::from_le_bytes(code[i - 4..i].try_into().unwrap())), 0)
        } else if b == 0xe8 {
            i += 5;
            ("call chkstk".to_string(), 0)
        } else if b == 0x48 && code[i + 1] == 0xc7 && code[i + 2] == 0x44 && code[i + 3] == 0x24 {
            i += 9;
            (format!("mov qword [rsp+{}], -2", code[i - 5]), 0)
        } else if (b == 0x0f && code[i + 1] == 0x11) || (b == 0x44 && code[i + 1] == 0x0f && code[i + 2] == 0x11) {
            // movups [rsp|rbp + disp], xmmN
            let (rex, m) = if b == 0x44 { (true, i + 3) } else { (false, i + 2) };
            let modrm = code[m];
            let reg = ((modrm >> 3) & 7) + if rex { 8 } else { 0 };
            let (base, disp, n) = match (modrm >> 6, modrm & 7) {
                (1, 4) => {
                    assert_eq!(code[m + 1], 0x24, "sib");
                    (4, code[m + 2] as i8 as i64, m + 3 - i)
                }
                (2, 4) => {
                    assert_eq!(code[m + 1], 0x24, "sib");
                    (4, i32::from_le_bytes(code[m + 2..m + 6].try_into().unwrap()) as i64, m + 6 - i)
                }
                (1, 5) => (5, code[m + 1] as i8 as i64, m + 2 - i),
                (2, 5) => (5, i32::from_le_bytes(code[m + 1..m + 5].try_into().unwrap()) as i64, m + 5 - i),
                (md, rm) => panic!("unexpected movups mod {md} base {rm}"),
            };
            i += n;
            let base = if base == 4 { "rsp" } else { "rbp" };
            (format!("movups [{base}{disp:+}], xmm{reg}"), 0)
        } else if b == 0x90 {
            i += 1;
            ("nop".to_string(), 0)
        } else {
            panic!("unknown prologue bytes at {start}: {:02x?}", &code[start..(start + 16).min(code.len())]);
        };
        delta += d;
        if let Some(r) = rbp {
            rbp = Some(r - d);
        }
        out.push(Step { end: i, what, delta, rbp_minus_rsp: rbp });
        assert!(i > start, "the decoder made no progress");
    }
    out
}

/// Checks `record` against `code`, the code it unwinds: every code describes a
/// prologue instruction, and the codes add up to the prologue's stack.
fn validate(code: &[u8], record: &[u8]) {
    let codes = decode(record);
    let prologue = prologue(code, usize::from(record[1]));
    for pair in codes.windows(2) {
        assert!(pair[0].0 > pair[1].0, "codes not in descending offset order: {codes:?}");
    }
    let (mut alloc, mut pushes) = (0u32, 0u32);
    for &(off, op) in &codes {
        let step = prologue
            .iter()
            .find(|s| s.end == usize::from(off))
            .unwrap_or_else(|| panic!("code offset {off} is not the end of a prologue instruction: {prologue:?}", prologue = prologue.iter().map(|s| (s.end, s.what.as_str())).collect::<Vec<_>>()));
        match op {
            Op::PushNonVol { reg } => {
                let want = format!("push {reg}");
                assert_eq!(step.what, want, "push code at {off}");
                pushes += 1;
            }
            Op::AllocLarge { size } | Op::AllocSmall { size } => {
                assert!(step.what.starts_with("sub rsp"), "alloc code at {off} but {}", step.what);
                alloc += size;
            }
            Op::SaveXmm { reg, off: saved } => {
                assert_eq!(step.what.split_once(", ").unwrap().1, format!("xmm{reg}"), "xmm code at {off} saves xmm{reg}: {}", step.what);
                let inner = step.what.split_once('[').unwrap().1.split_once(']').unwrap().0;
                let (base, disp) = inner.find(['+', '-']).map_or((inner, 0), |at| (&inner[..at], inner[at..].parse().unwrap()));
                let disp: i64 = disp;
                let from_rsp = if base == "rsp" { disp } else { disp + step.rbp_minus_rsp.unwrap() };
                assert_eq!(from_rsp, i64::from(saved), "xmm code at {off} saves xmm{reg} at {saved} but {}", step.what);
            }
            Op::SetFpreg => panic!("unexpected UWOP_SET_FPREG"),
        }
    }
    let Some(&(last, _)) = codes.first() else { panic!("a framed function has unwind codes: {record:02x?}") };
    assert_eq!(usize::from(last), usize::from(record[1]), "the last code ends the prologue: {record:02x?}");
    let delta = prologue.last().unwrap().delta;
    assert_eq!(-delta, i64::from(alloc) + 8 * i64::from(pushes), "the codes describe the prologue stack: {record:02x?}");
}

fn check_with(ir: &str, triple: &str) -> usize {
    let cf = compile(ir, triple);
    let UnwindInfo::WindowsX64 { record, code_len, ranges, .. } = &cf.unwind else { panic!("no Win64 unwind info:\n{ir}") };
    assert!(*code_len as usize <= cf.code.len());
    validate(&cf.code[..*code_len as usize], record);
    for r in ranges {
        validate(&cf.code[r.start as usize..r.end as usize], &r.record);
    }
    ranges.len()
}

fn check(ir: &str) -> usize {
    check_with(ir, WIN64)
}

#[test]
fn win64_small_and_large_frames_are_described() {
    let frame = |size, align| {
        format!(
            "decl @use(ptr) import
func @f(i64) -> i64 export {{
  ss0 = slot {size} align {align}
block0(v0: i64):
  p = stack_addr ss0
  call @use(p)
  v = load.i64 p
  return v
}}
"
        )
    };
    // ALLOC_SMALL.
    check(&frame(8, 8));
    // __chkstk, then ALLOC_LARGE with the scaled 16-bit size.
    check(&frame(8192, 16));
    // ALLOC_LARGE with the unscaled 32-bit size.
    check(&frame(600_000, 16));
}

#[test]
fn win64_xmm_saves_are_described() {
    let mut ir = String::from("decl @use(i64) import\nfunc @f(i64, f64, f64) -> f64 export {\nblock0(v0: i64, v1: f64, v2: f64):\n");
    for k in 0..10 {
        ir += &format!("  x{k} = fmul v1, v2\n  y{k} = fadd x{k}, v1\n");
    }
    ir += "  call @use(v0)\n  s = fadd y9, v1\n  return s\n}\n";
    check(&ir);
}

/// Every Win64 callee-saved register and all ten nonvolatile XMM registers
/// saved, with a large allocation: the longest record the emitter builds.
#[test]
fn win64_longest_record_is_described() {
    let mut ir = String::from("decl @thrower(i64) -> i64 import\nfunc @f(i64, f64) -> i64 export {\nblock0(v0: i64, v1: f64):\n");
    for k in 0..14 {
        ir += &format!("  k{k} = iconst.i64 {}\n  x{k} = imul v0, k{k}\n", k + 3);
    }
    for k in 0..10 {
        ir += &format!("  c{k} = fconst.f64 {:#x}\n  g{k} = fmul v1, c{k}\n", (k as f64 + 1.25).to_bits());
    }
    ir += "  r = call @thrower(v0)\n";
    let mut int = String::from("r");
    for k in 0..14 {
        ir += &format!("  i{k} = iadd {int}, x{k}\n");
        int = format!("i{k}");
    }
    let mut float = String::from("g0");
    for k in 1..10 {
        ir += &format!("  h{k} = fadd {float}, g{k}\n");
        float = format!("h{k}");
    }
    ir += &format!("  fi = ftos_sat.i64 {float}\n  res = iadd {int}, fi\n  return res\n}}\n");
    check(&ir);
}

/// The MSVC funclets: each `.pdata` range's record describes code starting at
/// the range, not at the function.
#[test]
fn win64_funclet_ranges_are_described() {
    let mut ir = String::from(
        "decl @thrower(i64) -> i64 import
decl @note(i64) import
func @f(i64, f64, f64) -> f64 export {
block0(v0: i64, v1: f64, v2: f64):
  v3 = call @thrower(v0)
  invoke block1, catch block2
block1:
  return v1
block2: cold
  v4 = landingpad
",
    );
    for k in 0..8 {
        ir += &format!("  x{k} = fmul v1, v2\n  y{k} = fadd x{k}, v1\n");
    }
    ir += "  call @note(v0)\n  return y7\n}\n";
    assert!(check_with(&ir, WIN64_MSVC) > 0, "expected a funclet range");
}
