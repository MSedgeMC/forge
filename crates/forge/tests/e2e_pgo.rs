//! End-to-end tests for native Forge PGO profile flushing (`.fprof`):
//! - Exact counter serialization and FNV-1a trailer validation across stack
//!   snapshot chunk boundaries (1, 512, 513, and 1050 counters).
//! - Concurrent live-thread counter mutation during process teardown (verifies
//!   the chunked snapshot flush never emits a mismatched FNV-1a checksum).

mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge::ir::pgo::PgoProfile;

fn targets() -> Vec<(String, Vec<String>)> {
    let mut out = vec![(common::test_triple(), common::cc_target_args())];
    let host = forge::Triple::host().text;
    if common::test_triple_override().is_none()
        && host.starts_with("aarch64-apple")
        && Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status().is_ok_and(|s| s.success())
    {
        out.push(("x86_64-apple-darwin".into(), vec!["-arch".into(), "x86_64".into()]));
    }
    out
}

/// Builds a Forge IR module containing `n_funcs` single-block functions
/// (`f0`..`f{n_funcs-1}`), each producing exactly 1 MST counter.
fn make_n_counter_ir(n_funcs: usize) -> String {
    let mut ir = String::with_capacity(n_funcs * 64);
    for i in 0..n_funcs {
        writeln!(
            ir,
            "func @pgo_fn_{i}(i64) -> i64 export {{\nblock0(v0: i64):\n  c1 = iconst.i64 1\n  v1 = iadd v0, c1\n  return v1\n}}"
        )
        .unwrap();
    }
    ir
}

fn compile_and_link(
    triple: &str,
    cc_args: &[String],
    extra_cc_args: &[&str],
    ir: &str,
    c_src: &str,
    prof_dir: &Path,
    tag: &str,
) -> std::path::PathBuf {
    let m = forge::ir::parse::parse_module(ir).unwrap();
    forge::ir::verify::verify_module(&m).unwrap();
    let opts = forge::CompileOptions {
        opt_level: forge::OptLevel::O2,
        verify: true,
        threads: 1,
        triple: triple.to_string(),
        pgo: forge::PgoMode::Gen {
            output_path: prof_dir.to_string_lossy().into_owned(),
            atomic: false,
        },
        ..common::options()
    };
    let obj = forge::compile_module(m, &opts).unwrap();
    let dir = common::tmpdir();
    let o = dir.join(format!("{tag}.o"));
    let c = dir.join(format!("{tag}.c"));
    let exe = dir.join(format!("{tag}.exe"));
    std::fs::write(&o, obj).unwrap();
    std::fs::write(&c, c_src).unwrap();
    let cc = std::env::var("FORGE_TEST_CC").unwrap_or_else(|_| "cc".into());
    let mut words = cc.split_whitespace();
    let out = Command::new(words.next().unwrap())
        .args(words)
        .args(cc_args)
        .args(extra_cc_args)
        .args(["-O1", "-w", "-o"])
        .arg(&exe)
        .arg(&c)
        .arg(&o)
        .output()
        .unwrap();
    assert!(out.status.success(), "link failed for {tag}: {}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_file(&o);
    let _ = std::fs::remove_file(&c);
    exe
}

fn run_exe(exe: &Path, prof_dir: &Path) -> std::process::Output {
    let mut cmd = if let Ok(r) = std::env::var("FORGE_TEST_RUNNER") {
        let mut words = r.split_whitespace();
        let mut c = Command::new(words.next().unwrap());
        c.args(words).arg(exe);
        c
    } else {
        Command::new(exe)
    };
    cmd.env("FORGE_PGO_GEN_OUT", prof_dir).output().unwrap()
}

fn collect_fprof_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "fprof"))
        .collect();
    out.sort();
    out
}

#[test]
fn pgo_flush_chunk_boundaries_exact() {
    if !common::have_cc() {
        return;
    }
    let pid = std::process::id();
    for (triple, cc_args) in targets() {
        for &n_counters in &[1usize, 512, 513, 1050] {
            let prof_dir = common::tmpdir().join(format!("pgo-chunks-{triple}-{n_counters}-{pid}"));
            let _ = std::fs::remove_dir_all(&prof_dir);
            std::fs::create_dir_all(&prof_dir).unwrap();

            let ir = make_n_counter_ir(n_counters);
            let last = n_counters - 1;
            let mid = n_counters / 2;
            let c_src = if n_counters == 1 {
                r#"
#include <stdint.h>
int64_t pgo_fn_0(int64_t);
int main(void) {
    int64_t s = 0;
    for (int i = 0; i < 5; i++) s += pgo_fn_0(i);
    return s == 15 ? 0 : 1;
}
"#
                .to_string()
            } else {
                format!(
                    r#"
#include <stdint.h>
int64_t pgo_fn_0(int64_t);
int64_t pgo_fn_{mid}(int64_t);
int64_t pgo_fn_{last}(int64_t);
int main(void) {{
    int64_t s = 0;
    for (int i = 0; i < 3; i++) s += pgo_fn_0(i);
    for (int i = 0; i < 5; i++) s += pgo_fn_{mid}(i);
    for (int i = 0; i < 7; i++) s += pgo_fn_{last}(i);
    return s == (6 + 15 + 28) ? 0 : 1;
}}
"#
                )
            };

            let tag = format!("pgo-chunk-{triple}-{n_counters}-{pid}");
            let exe = compile_and_link(&triple, &cc_args, &[], &ir, &c_src, &prof_dir, &tag);
            let out = run_exe(&exe, &prof_dir);
            let _ = std::fs::remove_file(&exe);
            assert!(
                out.status.success(),
                "{tag}: binary failed: {:?}",
                String::from_utf8_lossy(&out.stderr)
            );

            let files = collect_fprof_files(&prof_dir);
            assert_eq!(files.len(), 1, "{tag}: expected 1 .fprof file, got {files:?}");
            let bytes = std::fs::read(&files[0]).unwrap();
            let profile = PgoProfile::read_bytes(&bytes)
                .unwrap_or_else(|e| panic!("{tag}: invalid .fprof: {e}"));
            assert_eq!(profile.len(), n_counters, "{tag}: function count mismatch");

            let count_of = |name: &str| -> u64 {
                profile
                    .iter()
                    .find(|f| f.name == name)
                    .unwrap_or_else(|| panic!("{tag}: missing {name}"))
                    .counters[0]
            };
            if n_counters == 1 {
                assert_eq!(count_of("pgo_fn_0"), 5, "{tag}: pgo_fn_0 count");
            } else {
                assert_eq!(count_of("pgo_fn_0"), 3, "{tag}: pgo_fn_0 count");
                assert_eq!(count_of(&format!("pgo_fn_{mid}")), 5, "{tag}: mid count");
                assert_eq!(count_of(&format!("pgo_fn_{last}")), 7, "{tag}: last count");
                if n_counters > 3 {
                    assert_eq!(count_of("pgo_fn_1"), 0, "{tag}: untouched function must be 0");
                }
            }
            let _ = std::fs::remove_dir_all(&prof_dir);
        }
    }
}

#[cfg(unix)]
#[test]
fn pgo_flush_concurrent_thread_teardown_checksum_valid() {
    if !common::have_cc() {
        return;
    }
    let pid = std::process::id();
    let n_funcs = 600usize;
    let mut ir = make_n_counter_ir(n_funcs);
    ir.push_str(
        r#"
func @spin_work(i64) -> i64 export {
block0(x: i64):
  v0 = iconst.i64 0
  c256 = iconst.i64 256
  c1 = iconst.i64 1
  c0 = iconst.i64 0
  c3 = iconst.i64 3
  c5 = iconst.i64 5
  jump block1(v0, x)
block1(i: i64, acc: i64):
  v1 = icmp ult i, c256
  brif v1, block2, block5
block2:
  v2 = band acc, c1
  v3 = icmp eq v2, c0
  brif v3, block3, block4
block3:
  v4 = iadd acc, c3
  jump block6(v4)
block4:
  v5 = imul acc, c5
  v6 = iadd v5, c1
  jump block6(v6)
block6(next_acc: i64):
  v7 = iadd i, c1
  jump block1(v7, next_acc)
block5:
  return acc
}
"#,
    );

    let c_src = r#"
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>

int64_t spin_work(int64_t);
int64_t pgo_fn_0(int64_t);
int64_t pgo_fn_511(int64_t);
int64_t pgo_fn_512(int64_t);
int64_t pgo_fn_599(int64_t);

static volatile int64_t sink = 0;
static volatile int worker_started = 0;

static void *worker(void *arg) {
    (void)arg;
    int64_t x = 1;
    for (;;) {
        x = spin_work(x);
        x = pgo_fn_0(x);
        x = pgo_fn_511(x);
        x = pgo_fn_512(x);
        x = pgo_fn_599(x);
        sink = x;
        worker_started = 1;
    }
    return 0;
}

int main(void) {
    pthread_t th;
    if (pthread_create(&th, 0, worker, 0) != 0) return 2;
    pthread_detach(th);
    // Wait (bounded) for the worker to complete at least one iteration instead of
    // assuming a fixed sleep is enough: on a loaded machine the thread may not be
    // scheduled within 3ms, and the first flushed profile would then legitimately
    // contain only zero counters.
    for (int i = 0; i < 5000 && !worker_started; i++) usleep(1000);
    return 0;
}
"#;

    for (triple, cc_args) in targets() {
        let prof_dir = common::tmpdir().join(format!("pgo-race-{triple}-{pid}"));
        let _ = std::fs::remove_dir_all(&prof_dir);
        std::fs::create_dir_all(&prof_dir).unwrap();

        let tag = format!("pgo-race-{triple}-{pid}");
        let exe = compile_and_link(&triple, &cc_args, &["-pthread"], &ir, c_src, &prof_dir, &tag);

        let runs = 15usize;
        for run_idx in 0..runs {
            let out = run_exe(&exe, &prof_dir);
            assert!(
                out.status.success(),
                "{tag} run {run_idx}: failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = std::fs::remove_file(&exe);

        let files = collect_fprof_files(&prof_dir);
        assert_eq!(files.len(), runs, "{tag}: expected {runs} .fprof files, got {}", files.len());
        for path in &files {
            let bytes = std::fs::read(path).unwrap();
            let profile = PgoProfile::read_bytes(&bytes)
                .unwrap_or_else(|e| panic!("{tag}: {} failed validation: {e}", path.display()));
            assert_eq!(profile.len(), n_funcs + 1);
            let spin = profile.iter().find(|f| f.name == "spin_work").unwrap();
            assert!(
                spin.counters.iter().any(|&c| c > 0),
                "{tag}: expected non-zero spin_work counters in {}",
                path.display()
            );
        }
        let _ = std::fs::remove_dir_all(&prof_dir);
    }
}
