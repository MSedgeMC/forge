//! `forge --version` and `forge -V` print Forge's version first, then the
//! version of the cargo Forge wraps; `forge --forge-version` prints Forge's
//! alone. The calls Cargo makes stay rustdoc's and rustc's: as `RUSTDOC` or
//! as the rustc wrapper, forge hands `--version` and `-vV` to them.

#[cfg(unix)]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A scratch directory, removed on drop, even when an assertion fails.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("forge-version-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// `forge <args>` with a scratch `FORGE_HOME` and none of the caller's
    /// Forge settings.
    fn forge(&self, args: &[&str], env: &[(&str, &Path)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("FORGE_") || name.starts_with("__FORGE_") {
                cmd.env_remove(&key);
            }
        }
        cmd.current_dir(&self.0).args(args).env("FORGE_HOME", self.path("home")).env("FORGE_STORE", self.path("store"));
        cmd.envs(env.iter().map(|(key, value)| (key, value.as_os_str())));
        cmd.output().unwrap()
    }

    /// What `forge --forge-version` prints.
    fn forge_lines(&self) -> String {
        stdout(&self.forge(&["--forge-version"], &[("FORGE_CARGO", &self.path("no-such-cargo"))]))
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The standard output of a run that succeeded without a word on stderr.
fn stdout(out: &Output) -> String {
    let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && stderr.is_empty(), "{}\nstdout: {stdout}\nstderr: {stderr}", out.status);
    stdout.into_owned()
}

fn first_line(text: &str) -> String {
    format!("{}\n", text.lines().next().unwrap())
}

#[test]
fn forge_version_prints_forges_lines_alone() {
    let dir = Dir::new("alias");
    let lines = dir.forge_lines();
    assert!(lines.starts_with("forge v") || lines.starts_with("forge nightly"), "{lines}");
    assert!(lines.contains("\nhost "), "{lines}");
    assert!(!lines.contains("cargo "), "{lines}");
    // The cargo on PATH does not change it.
    assert_eq!(stdout(&dir.forge(&["--forge-version"], &[])), lines);
}

/// Forge's version is the answer; the cargo line is left out when that
/// cargo is not there.
#[test]
fn version_without_a_cargo_is_forges_alone() {
    let dir = Dir::new("no-cargo");
    let lines = dir.forge_lines();
    let missing = dir.path("no-such-cargo");
    for args in [&["--version"][..], &["-V"], &["+nightly", "-V"]] {
        assert_eq!(stdout(&dir.forge(args, &[("FORGE_CARGO", &missing)])), first_line(&lines), "{args:?}");
    }
    for args in [&["-vV"][..], &["--version", "--verbose"]] {
        assert_eq!(stdout(&dir.forge(args, &[("FORGE_CARGO", &missing)])), lines, "{args:?}");
    }
}

/// The cargo that `forge --version` printed the version of until now comes
/// second.
#[test]
fn version_ends_with_the_version_of_cargo() {
    let dir = Dir::new("cargo");
    let lines = dir.forge_lines();
    let out = stdout(&dir.forge(&["--version"], &[]));
    let rest = out.strip_prefix(&first_line(&lines)).unwrap_or_else(|| panic!("{out}"));
    assert!(rest.starts_with("cargo ") && rest.lines().count() == 1, "{out}");
    let out = stdout(&dir.forge(&["-vV"], &[]));
    let rest = out.strip_prefix(&lines).unwrap_or_else(|| panic!("{out}"));
    assert!(rest.starts_with("cargo ") && rest.contains("\nrelease: "), "{out}");
}

#[cfg(unix)]
fn fake(dir: &Dir, name: &str, script: &str) -> PathBuf {
    let path = dir.path(name);
    common::write_executable(&path, &format!("#!/bin/sh\n{script}\n"));
    path
}

/// The cargo line is cargo's own output for the same arguments, toolchain
/// included.
#[cfg(unix)]
#[test]
fn version_puts_forges_line_before_the_wrapped_cargos() {
    let dir = Dir::new("fake-cargo");
    let lines = dir.forge_lines();
    let cargo = fake(&dir, "cargo", r#"printf 'cargo 9.9.9 (fake)\nargs: %s\n' "$*""#);
    let env = [("FORGE_CARGO", cargo.as_path())];
    for args in [&["--version"][..], &["-V"], &["+nightly", "--version"], &["+1.100.1", "-V"]] {
        let expected = format!("{}cargo 9.9.9 (fake)\nargs: {}\n", first_line(&lines), args.join(" "));
        assert_eq!(stdout(&dir.forge(args, &env)), expected, "{args:?}");
    }
    for args in [&["-vV"][..], &["--version", "--verbose"], &["+nightly", "-vV"]] {
        let expected = format!("{lines}cargo 9.9.9 (fake)\nargs: {}\n", args.join(" "));
        assert_eq!(stdout(&dir.forge(args, &env)), expected, "{args:?}");
    }
    // In a build Forge runs (a build script that asks), the same.
    let wrapper = dir.forge(&["--version"], &[env[0], ("__FORGE_WRAPPER", Path::new("1"))]);
    assert_eq!(stdout(&wrapper), format!("{}cargo 9.9.9 (fake)\nargs: --version\n", first_line(&lines)));
    // Not only the version: cargo's command, as before.
    let out = dir.forge(&["--version", "--color", "never"], &env);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "cargo 9.9.9 (fake)\nargs: --version --color never\n");
}

/// A cargo that fails says why on stderr; the version is still Forge's.
#[cfg(unix)]
#[test]
fn version_leaves_out_a_cargo_that_fails() {
    let dir = Dir::new("failing-cargo");
    let lines = dir.forge_lines();
    let cargo = fake(&dir, "cargo", "echo \"error: toolchain '${1#+}' is not installed\" >&2\nexit 1");
    let out = dir.forge(&["+nope", "--version"], &[("FORGE_CARGO", &cargo)]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), first_line(&lines));
    assert_eq!(stderr, "error: toolchain 'nope' is not installed\n");
}

/// Forge as Cargo's `RUSTDOC`: `--version`, `-V` and `-vV` are rustdoc's.
#[cfg(unix)]
#[test]
fn rustdoc_version_questions_stay_rustdocs() {
    let dir = Dir::new("rustdoc");
    let rustdoc = fake(&dir, "rustdoc", r#"printf 'rustdoc 9.9.9 (fake)\nargs: %s\n' "$*""#);
    let cargo = fake(&dir, "cargo", &format!("touch '{}'", dir.path("cargo-ran").display()));
    for args in [&["--version"][..], &["-V"], &["-vV"]] {
        let out = dir.forge(args, &[("__FORGE_RUSTDOC", &rustdoc), ("FORGE_CARGO", &cargo)]);
        assert_eq!(stdout(&out), format!("rustdoc 9.9.9 (fake)\nargs: {}\n", args.join(" ")), "{args:?}");
    }
    assert!(!dir.path("cargo-ran").exists());
}

/// Forge as Cargo's rustc wrapper: `forge <rustc> --version` and
/// `forge <rustc> -vV` are rustc's.
#[cfg(unix)]
#[test]
fn rustc_version_questions_stay_rustcs() {
    let dir = Dir::new("rustc");
    let rustc = fake(&dir, "rustc", r#"printf 'rustc 9.9.9 (fake)\nargs: %s\n' "$*""#);
    let cargo = fake(&dir, "cargo", &format!("touch '{}'", dir.path("cargo-ran").display()));
    let rustc_arg = rustc.to_str().unwrap();
    for flag in ["--version", "-V", "-vV"] {
        let out = dir.forge(&[rustc_arg, flag], &[("__FORGE_WRAPPER", Path::new("1")), ("FORGE_CARGO", &cargo)]);
        assert_eq!(stdout(&out), format!("rustc 9.9.9 (fake)\nargs: {flag}\n"), "{flag}");
    }
    assert!(!dir.path("cargo-ran").exists());
}
