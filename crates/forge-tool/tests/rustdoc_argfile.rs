//! When a doc test's command line would be too long for the system (32 KiB
//! on Windows), Cargo starts rustdoc with one `@file` argument holding the
//! arguments, one a line. Forge, as `RUSTDOC`, must take that call as
//! rustdoc's, read the options it looks at in the file, and keep the
//! command line short.

#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BACKEND: &str = "-Zcodegen-backend=/forge/plugin";
const MSVC_DOCTEST: &[&str] = &["--crate-name", "app", "--edition=2021", "--test", "src/lib.rs", "--target", "x86_64-pc-windows-msvc"];

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("forge-rustdoc-argfile-{tag}-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // A fake rustdoc and rustc that log their arguments, the lines of
        // the argfiles among them (Forge removes its own when rustdoc is
        // done), and what Forge sets in their environment.
        for tool in ["rustdoc", "rustc"] {
            let log = dir.join(format!("{tool}.log"));
            common::write_executable(
                &dir.join(tool),
                &format!(
                    "#!/bin/sh\n{{\n  for a in \"$@\"; do\n    echo \"arg:$a\"\n    case \"$a\" in @*) sed 's/^/file:/' \"${{a#@}}\" ;; esac\n  done\n  echo \"RUSTC_BOOTSTRAP=${{RUSTC_BOOTSTRAP-unset}}\"\n  echo \"__FORGE_RUSTDOC=${{__FORGE_RUSTDOC-unset}}\"\n}} > '{}'\n",
                    log.display()
                ),
            );
        }
        Dir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Cargo's argfile for these options, after a thousand dependencies:
    /// about 100 KiB of arguments.
    fn cargo_argfile(&self, options: &[&str]) -> (PathBuf, Vec<String>) {
        let mut args: Vec<String> = options.iter().map(|arg| arg.to_string()).collect();
        for i in 0..1000 {
            args.push("--extern".into());
            args.push(format!("dep_{i:04}={}/target/debug/deps/libdep_{i:04}-0123456789abcdef.rlib", self.0.display()));
        }
        let path = self.0.join("cargo-argfile.38Ntxh");
        fs::write(&path, args.join("\n") + "\n").unwrap();
        (path, args)
    }

    /// `forge <args>`, run by Cargo as `RUSTDOC` with the fake rustdoc.
    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        for tool in ["rustdoc", "rustc"] {
            let _ = fs::remove_file(self.0.join(format!("{tool}.log")));
        }
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("FORGE_") || name.starts_with("__FORGE_") || name == "RUSTC_BOOTSTRAP" {
                cmd.env_remove(&key);
            }
        }
        cmd.current_dir(&self.0)
            .args(args)
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_STORE", self.0.join("store"))
            .env("__FORGE_RUSTDOC", self.0.join("rustdoc"))
            .env("__FORGE_HOST", "aarch64-apple-darwin")
            .envs(env.iter().copied())
            .output()
            .unwrap()
    }

    /// What the fake `tool` logged, None if it did not run.
    fn log(&self, tool: &str) -> Option<String> {
        fs::read_to_string(self.0.join(format!("{tool}.log"))).ok()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn succeeded(out: &Output) {
    assert!(out.status.success(), "forge failed: {}\nstdout: {}\nstderr: {}", out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

/// The arguments the logged tool got, and the lines of the argfiles among them.
fn logged(log: &str, prefix: &str) -> Vec<String> {
    log.lines().filter_map(|line| line.strip_prefix(prefix)).map(str::to_string).collect()
}

fn at(path: &Path) -> String {
    format!("@{}", path.display())
}

#[test]
fn rustdoc_gets_cargos_argfile_after_the_flags_forge_adds() {
    let dir = Dir::new("doctest");
    // The options Forge reads are in the file: a doc test for MSVC from
    // another host links with rust-lld, and the backend flag Forge added
    // needs RUSTC_BOOTSTRAP on a stable toolchain.
    let (argfile, args) = dir.cargo_argfile(&[MSVC_DOCTEST, &[BACKEND]].concat());
    let env = [("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND), ("__FORGE_RUSTC_BOOTSTRAP", "1")];
    succeeded(&dir.forge(&[at(&argfile).as_str()], &env));
    let log = dir.log("rustdoc").expect("rustdoc did not run");
    // Not the 100 KiB of arguments on the command line: the file, as it is.
    assert_eq!(logged(&log, "arg:"), ["-Clinker=rust-lld".to_string(), at(&argfile)]);
    assert_eq!(logged(&log, "file:"), args);
    assert_eq!(fs::read_to_string(&argfile).unwrap(), args.join("\n") + "\n");
    assert!(log.contains("\nRUSTC_BOOTSTRAP=1\n") && log.contains("\n__FORGE_RUSTDOC=unset\n"), "{log}");
    assert!(dir.log("rustc").is_none());
}

#[test]
fn rustdoc_argfiles_without_test_or_with_options_after_them() {
    let dir = Dir::new("options");
    let (argfile, _) = dir.cargo_argfile(&["--crate-name", "app", "--edition=2021", "src/lib.rs"]);
    let target = dir.path().join("target-argfile");
    fs::write(&target, "--target\nx86_64-pc-windows-msvc\n").unwrap();
    for (forge_args, rustdoc_args) in [
        // Documentation, not doc tests: nothing to add.
        (vec![at(&argfile)], vec![at(&argfile)]),
        (vec![at(&argfile), at(&target)], vec![at(&argfile), at(&target)]),
        // Rustdoc reads more options after a file, and every file.
        (vec![at(&argfile), at(&target), "--test".into()], vec!["-Clinker=rust-lld".into(), at(&argfile), at(&target), "--test".into()]),
        (vec!["--test".into(), at(&target), at(&argfile)], vec!["-Clinker=rust-lld".into(), "--test".into(), at(&target), at(&argfile)]),
    ] {
        let forge_args: Vec<&str> = forge_args.iter().map(String::as_str).collect();
        succeeded(&dir.forge(&forge_args, &[]));
        let log = dir.log("rustdoc").expect("rustdoc did not run");
        assert_eq!(logged(&log, "arg:"), rustdoc_args, "{forge_args:?}");
        let files: Vec<String> = rustdoc_args.iter().filter_map(|arg| arg.strip_prefix('@')).flat_map(|path| fs::read_to_string(path).unwrap().lines().map(str::to_string).collect::<Vec<_>>()).collect();
        assert_eq!(logged(&log, "file:"), files);
        assert!(log.contains("\nRUSTC_BOOTSTRAP=unset\n"), "{log}");
    }
}

#[test]
fn a_backend_flag_forge_drops_from_an_argfile_goes_with_a_file_of_its_own() {
    let dir = Dir::new("edited");
    for (options, env, bootstrap) in [
        // `RUSTC_BOOTSTRAP=-1`: rustdoc refuses `-Z` flags.
        (MSVC_DOCTEST.to_vec(), vec![("RUSTC_BOOTSTRAP", "-1")], "-1"),
        // Doc tests for wasm32 that unwind are LLVM's.
        (vec!["--test", "src/lib.rs", "--target=wasm32-unknown-unknown"], vec![("__FORGE_RUSTC_BOOTSTRAP", "1")], "unset"),
    ] {
        let (argfile, args) = dir.cargo_argfile(&[&options[..], &[BACKEND]].concat());
        let env = [&[("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND)][..], &env[..]].concat();
        succeeded(&dir.forge(&[at(&argfile).as_str()], &env));
        let log = dir.log("rustdoc").expect("rustdoc did not run");
        let rustdoc_args = logged(&log, "arg:");
        let edited = rustdoc_args.last().unwrap().strip_prefix('@').expect("an argfile");
        assert_ne!(Path::new(edited), argfile);
        let linker = options.contains(&"x86_64-pc-windows-msvc");
        assert_eq!(rustdoc_args.len(), 1 + linker as usize, "{rustdoc_args:?}");
        let mut expected = args.clone();
        expected.retain(|arg| arg != BACKEND);
        assert_eq!(logged(&log, "file:"), expected);
        assert!(log.contains(&format!("\nRUSTC_BOOTSTRAP={bootstrap}\n")), "{log}");
        // Forge's file is gone, Cargo's is as Cargo wrote it.
        assert!(!Path::new(edited).exists());
        assert_eq!(fs::read_to_string(&argfile).unwrap(), args.join("\n") + "\n");
    }
}

#[test]
fn a_rustc_wrapper_call_with_an_argfile_stays_rustcs() {
    let dir = Dir::new("rustc");
    let (argfile, _) = dir.cargo_argfile(&["--crate-name", "app", "src/lib.rs"]);
    let rustc = dir.path().join("rustc");
    for args in [vec![rustc.to_str().unwrap().to_string(), at(&argfile)], vec![rustc.to_str().unwrap().to_string(), "-vV".into()]] {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        succeeded(&dir.forge(&args, &[("__FORGE_WRAPPER", "1")]));
        let log = dir.log("rustc").expect("rustc did not run");
        assert_eq!(logged(&log, "arg:"), args[1..]);
        assert!(dir.log("rustdoc").is_none());
    }
}

/// Rustdoc itself, with Forge's flags before Cargo's file and the backend
/// flag dropped from it: it would refuse `-Z` with `RUSTC_BOOTSTRAP=-1`.
#[test]
fn rustdoc_runs_doc_tests_from_an_argfile() {
    let dir = Dir::new("real");
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    assert!(sysroot.status.success());
    let rustdoc = Path::new(String::from_utf8(sysroot.stdout).unwrap().trim()).join("bin/rustdoc");
    assert!(rustdoc.is_file(), "no rustdoc at {}", rustdoc.display());
    let lib = dir.path().join("lib.rs");
    fs::write(&lib, "//! ```\n//! let answer = 6 * 7;\n//! assert_eq!(answer, 42);\n//! ```\n").unwrap();
    let mut args = vec!["--crate-type".to_string(), "lib".into(), "--crate-name".into(), "argfile_doc".into(), "--edition=2021".into(), "--test".into()];
    args.push(lib.to_str().unwrap().into());
    args.push(BACKEND.into());
    args.extend((0..3000).map(|i| format!("--cfg=filler_{i:04}")));
    let argfile = dir.path().join("cargo-argfile.real");
    fs::write(&argfile, args.join("\n") + "\n").unwrap();
    let out = dir.forge(
        &[at(&argfile).as_str()],
        &[("__FORGE_RUSTDOC", rustdoc.to_str().unwrap()), ("__FORGE_RUSTDOC_BACKEND_FLAG", BACKEND), ("RUSTC_BOOTSTRAP", "-1")],
    );
    succeeded(&out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("test result: ok. 1 passed"), "{stdout}");
}
