//! Shared helpers for end-to-end tests: compile Forge IR text to an object
//! file, link it with a C driver using the system `cc`, run, capture output.
//!
//! Cross targets: `FORGE_TEST_TRIPLE` selects the target, `FORGE_TEST_CC` /
//! `FORGE_TEST_CXX` the C and C++ compiler commands, `FORGE_TEST_RUNNER` a
//! command the test program is run under (each split on whitespace). See
//! `scripts/linux/test-e2e.sh` for aarch64 Linux in a container.

#![allow(dead_code)]

pub mod reference;
pub mod win64;

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A command from the whitespace-separated words of the environment
/// variable `var`, or `default` when it is not set.
fn env_command(var: &str, default: &str) -> Command {
    let v = std::env::var(var).unwrap_or_default();
    let mut words = v.split_whitespace();
    let mut c = Command::new(words.next().unwrap_or(default));
    c.args(words);
    c
}

pub fn test_triple() -> String {
    std::env::var("FORGE_TEST_TRIPLE").unwrap_or_else(|_| forge::Triple::host().text)
}

pub fn have_cc() -> bool {
    env_command("FORGE_TEST_CC", "cc").arg("--version").output().is_ok_and(|o| o.status.success())
}

/// True when the C compiler is GCC rather than Clang: on Win64 the two pass
/// `_Float16` differently (see `win64`).
pub fn cc_is_gcc() -> bool {
    static GCC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GCC.get_or_init(|| {
        env_command("FORGE_TEST_CC", "cc")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).contains("clang"))
    })
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

pub fn tmpdir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("forge-e2e");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `FORGE_TEST_TRIPLE=x86_64-apple-darwin` runs the end-to-end tests for
/// another target of this machine (x86-64 binaries run under Rosetta 2).
pub fn test_triple_override() -> Option<String> {
    std::env::var("FORGE_TEST_TRIPLE").ok().filter(|s| !s.is_empty())
}

/// Compile options for the test target.
pub fn options() -> forge::CompileOptions {
    let mut o = forge::CompileOptions::default();
    if let Some(t) = test_triple_override() {
        o.triple = t;
    }
    o
}

/// True when the tests run for the host target (codegen-quality tests that
/// look for AArch64 mnemonics only make sense there).
pub fn native() -> bool {
    test_triple_override().is_none_or(|t| forge::Triple::parse(&t).is_ok_and(|t| t.arch == forge::Triple::host().arch))
}

pub fn aarch64() -> bool {
    let t = test_triple();
    t.starts_with("aarch64") || t.starts_with("arm64")
}

/// Extra C compiler arguments selecting the test target.
pub fn cc_target_args() -> Vec<String> {
    match test_triple_override() {
        Some(t) if t.starts_with("x86_64") && t.contains("apple") => vec!["-arch".into(), "x86_64".into()],
        _ => vec![],
    }
}

/// The NEON subset the C drivers use, on SSE (so the same drivers test the
/// x86-64 backend).
const X86_NEON_SHIM: &str = "#include <immintrin.h>
typedef __m128i uint8x16_t;
#define vld1q_u8(p) _mm_loadu_si128((const __m128i *)(p))
#define vst1q_u8(p, v) _mm_storeu_si128((__m128i *)(p), (v))
#define vaddq_u8(a, b) _mm_add_epi8((a), (b))
#define vsubq_u8(a, b) _mm_sub_epi8((a), (b))
#define veorq_u8(a, b) _mm_xor_si128((a), (b))
#define vdupq_n_u8(x) _mm_set1_epi8((char)(x))
";

/// Adapts a C driver written for the host (AArch64) to the test target.
fn port_c(src: &str) -> String {
    let x86 = test_triple().starts_with("x86_64");
    if !x86 || !src.contains("#include <arm_neon.h>") {
        return src.to_string();
    }
    let mut s = src.replace("#include <arm_neon.h>", X86_NEON_SHIM);
    // The "clobber every vector register" macro.
    if let Some(a) = s.find("#define CLOBBER_ALL_V() asm volatile(")
        && let Some(len) = s[a..].find("\"memory\")")
    {
        let mut m = String::from("#define CLOBBER_ALL_V() asm volatile(");
        let regs: Vec<String> = (0..16).map(|i| format!("xmm{i}")).collect();
        for r in &regs {
            m += &format!("\"pcmpeqd %%{r}, %%{r}\\n\" ");
        }
        m += ":::";
        for r in &regs {
            m += &format!(" \"{r}\",");
        }
        m += " \"memory\")";
        s.replace_range(a..a + len + "\"memory\")".len(), &m);
    }
    s
}

pub fn compile_ir(ir: &str, opt: forge::OptLevel) -> Vec<u8> {
    compile_ir_with(ir, &forge::CompileOptions { opt_level: opt, verify: true, threads: 1, ..options() })
}

pub fn compile_ir_with(ir: &str, opts: &forge::CompileOptions) -> Vec<u8> {
    let m = forge::ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("parse error: {e}\n{ir}"));
    forge::ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("verify error: {e}\n{ir}"));
    forge::compile_module(m, opts).unwrap_or_else(|e| panic!("compile error: {e}"))
}

/// Compiles `ir`, links it with the C program `c_src`, runs it and returns
/// stdout. Panics (with the disassembly) if the program fails.
pub fn run(name: &str, ir: &str, c_src: &str) -> String {
    run_opt(name, ir, c_src, forge::OptLevel::O0)
}

pub fn run_opt(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel) -> String {
    run_lang(name, ir, c_src, opt, "c")
}

/// Like [`run`] with a C++ driver (compiled with `c++`).
pub fn run_cpp(name: &str, ir: &str, src: &str) -> String {
    run_lang(name, ir, src, forge::OptLevel::O0, "cpp")
}

pub fn run_lang(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel, ext: &str) -> String {
    build_driver(name, ir, c_src, opt, ext).run(&[])
}

/// A linked driver can run several independent cases without recompiling
/// the same generated IR for each new process.
pub struct Driver {
    exe: PathBuf,
    obj: PathBuf,
    csrc: PathBuf,
}

impl Drop for Driver {
    fn drop(&mut self) {
        // Keep the executable and inputs available to reproduce a failure.
        if std::thread::panicking() {
            return;
        }
        for path in [&self.exe, &self.obj, &self.csrc] {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub fn build_driver(name: &str, ir: &str, c_src: &str, opt: forge::OptLevel, ext: &str) -> Driver {
    link_driver(name, compile_ir(ir, opt), c_src, ext)
}

/// Links the object `object` with the C program `c_src`, runs it and returns stdout.
pub fn run_object(name: &str, object: Vec<u8>, c_src: &str) -> String {
    link_driver(name, object, c_src, "c").run(&[])
}

fn link_driver(name: &str, object: Vec<u8>, c_src: &str, ext: &str) -> Driver {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = tmpdir();
    let tag = format!("{name}-{}-{n}", std::process::id());
    let obj = dir.join(format!("{tag}.o"));
    let csrc = dir.join(format!("{tag}.{ext}"));
    let exe = dir.join(format!("{tag}.exe"));
    std::fs::write(&obj, object).unwrap();
    std::fs::write(&csrc, port_c(c_src)).unwrap();
    let mut cc = if ext == "c" { env_command("FORGE_TEST_CC", "cc") } else { env_command("FORGE_TEST_CXX", "c++") };
    if ext == "cpp" && test_triple() == "x86_64-pc-windows-gnu" {
        // Keep the driver's GCC personality and unwinder from the same toolchain.
        cc.args(["-static-libstdc++", "-static-libgcc"]);
    }
    cc.arg("-I")
        .arg(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/common"))
        .args(cc_target_args())
        .args(["-O1", "-w", "-o"])
        .arg(&exe)
        .arg(&csrc)
        .arg(&obj);
    if !test_triple().contains("apple") && !test_triple().contains("windows") {
        cc.arg("-lm");
    }
    let out = cc.output().expect("running cc");
    if !out.status.success() {
        panic!("link failed for {name}:\n{}\n{}", String::from_utf8_lossy(&out.stderr), disasm_any(&obj));
    }
    Driver { exe, obj, csrc }
}

impl Driver {
    pub fn run(&self, args: &[&str]) -> String {
        let mut program = if std::env::var_os("FORGE_TEST_RUNNER").is_some() {
            let mut runner = env_command("FORGE_TEST_RUNNER", "env");
            runner.arg(&self.exe);
            runner
        } else {
            Command::new(&self.exe)
        };
        let res = program.args(args).output().expect("running test program");
        if !res.status.success() {
            panic!(
                "{}: program failed ({:?})\nstdout:\n{}\nstderr:\n{}\n{}",
                self.exe.display(),
                res.status,
                String::from_utf8_lossy(&res.stdout),
                String::from_utf8_lossy(&res.stderr),
                disasm_any(&self.obj)
            );
        }
        let out = String::from_utf8(res.stdout).unwrap();
        if test_triple().contains("-windows-") {
            out.replace("\r\n", "\n")
        } else {
            out
        }
    }
}

/// `llvm-objdump`: the one of the `llvm-tools` component of the toolchain
/// that builds the tests (rust-toolchain.toml pins it and CI installs it),
/// else the one of the `nightly` toolchain of an Apple silicon Mac.
pub fn objdump() -> Option<PathBuf> {
    static OBJDUMP: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    OBJDUMP.get_or_init(|| sysroot_objdump().or_else(nightly_objdump)).clone()
}

fn sysroot_objdump() -> Option<PathBuf> {
    let out = Command::new("rustc").args(["--print", "sysroot"]).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    let exe = format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX);
    // Only the host's directory has a `bin`.
    std::fs::read_dir(sysroot.join("lib/rustlib")).ok()?.filter_map(|e| Some(e.ok()?.path().join("bin").join(&exe))).find(|p| p.is_file())
}

fn nightly_objdump() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let p = PathBuf::from(home).join(".rustup/toolchains/nightly-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/llvm-objdump");
    p.exists().then_some(p)
}

/// Disassembly for codegen-quality assertions, which look for AArch64
/// instructions: empty (nothing to check) when there is no disassembler or
/// the tests do not run for the host's AArch64 target.
pub fn disasm(obj: &std::path::Path) -> String {
    if native() && aarch64() { disasm_any(obj) } else { String::new() }
}

/// Disassembly for failure messages.
pub fn disasm_any(obj: &std::path::Path) -> String {
    match objdump() {
        Some(od) => Command::new(od)
            .args(["-d", "-r", "--no-show-raw-insn"])
            .arg(obj)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default(),
        None => String::new(),
    }
}

/// Disassembles compiled IR (for codegen-quality assertions).
pub fn disasm_ir(ir: &str) -> String {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let obj = tmpdir().join(format!("dis-{}-{n}.o", std::process::id()));
    std::fs::write(&obj, compile_ir(ir, forge::OptLevel::O0)).unwrap();
    disasm(&obj)
}

#[macro_export]
macro_rules! require_cc {
    () => {
        if !common::have_cc() {
            eprintln!("skipping: no C compiler");
            return;
        }
    };
}
