//! `-h` / `--help` prints the usage to stdout and exits 0, as cargo does, for
//! `forge` itself and for every command Forge answers itself, and runs
//! nothing; a bad option is still a usage error on stderr with status 2.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A scratch `FORGE_HOME`, removed on drop, even when an assertion fails.
struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-help-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }
}

impl std::ops::Deref for Home {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Home {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `forge` with `FORGE_HOME` pointing at `home`.
fn forge(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.env("FORGE_HOME", home);
    cmd
}

fn run(home: &Path, args: &[&str]) -> Output {
    forge(home).args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn help_prints_the_usage_to_stdout_and_exits_zero() {
    for args in [&["--help"][..], &["-h"], &["help"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(args).output().unwrap();
        let err = text(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
        let stdout = text(&out.stdout);
        assert!(stdout.contains("usage:") && stdout.contains("forge gen out.fir"), "{args:?}: {stdout}");
        assert!(out.stderr.is_empty(), "{args:?}: {err}");
    }
}

#[test]
fn a_bad_option_is_still_a_usage_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(["gen", "--bogus"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty(), "{}", text(&out.stdout));
    assert!(text(&out.stderr).contains("usage:"));
}

/// `forge help CMD` for a command Forge answers itself is `forge CMD --help`,
/// not cargo's `help`, which knows no such command.
#[test]
fn help_for_a_forge_command_prints_its_usage() {
    let home = Home::new("command");
    let call = |args: &[&str]| {
        forge(&home).args(args).current_dir(&home).env("FORGE_CARGO", "forge-test-no-such-cargo").output().unwrap()
    };
    for cmd in [
        "store", "worktree", "du", "dist", "cross", "setup", "doctor", "self-update", "audit", "unused", "outdated", "size",
        "bloat", "timings", "watch", "docker",
    ] {
        let help = call(&["help", cmd]);
        let flag = call(&[cmd, "--help"]);
        let err = text(&help.stderr);
        assert_eq!(help.status.code(), flag.status.code(), "forge help {cmd}: {err}");
        assert_eq!((help.stdout, help.stderr), (flag.stdout, flag.stderr), "forge help {cmd}");
    }
}

/// `-h` / `--help` after a `forge store` subcommand prints its usage and
/// runs nothing.
#[test]
fn store_subcommands_print_their_usage_for_help() {
    let home = Home::new("store");
    // Something `gc --all` would remove, were it run.
    let blob = home.join("store/v2/blobs/ab/keep");
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"keep").unwrap();
    for (args, usage) in [
        (&["gc", "--help"][..], "usage: forge store gc [--older-than AGE]"),
        (&["gc", "--all", "-h"], "usage: forge store gc [--older-than AGE]"),
        (&["verify", "--help"], "usage: forge store verify [--dry-run]"),
        (&["status", "-h"], "usage: forge store status"),
        (&["path", "--help"], "usage: forge store path"),
    ] {
        let out = forge(&home).arg("store").args(args).current_dir(&home).env_remove("FORGE_STORE").output().unwrap();
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stdout}{stderr}");
        assert!(stdout.starts_with(usage), "{args:?}: {stdout}{stderr}");
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
        assert!(blob.exists(), "{args:?} ran the command");
    }
}

/// `forge store s3 check --help` prints the usage and contacts nothing, as
/// `forge store s3 --help` does; other extra arguments are still an error.
#[test]
fn s3_check_help_prints_the_usage() {
    let home = Home::new("s3");
    let call = |args: &[&str]| {
        let mut cmd = forge(&home);
        cmd.args(args).env("FORGE_OFFLINE", "1");
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("FORGE_STORE_S3") {
                cmd.env_remove(name);
            }
        }
        cmd.output().unwrap()
    };
    for args in [&["store", "s3", "check", "--help"][..], &["store", "s3", "check", "-h"], &["store", "s3", "--help"]] {
        let out = call(args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert_eq!(stdout, "usage: forge store s3 check\n", "{args:?}: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = call(&["store", "s3", "check", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert_eq!(text(&out.stderr), "usage: forge store s3 check\n");
}

/// `forge worktree --help` prints the usage to stdout and exits 0, as
/// `forge worktree seed --help` does; a missing or unknown subcommand is
/// still an error.
#[cfg(unix)]
#[test]
fn worktree_help_goes_to_stdout() {
    let home = Home::new("worktree");
    for args in [&["worktree", "--help"][..], &["worktree", "-h"], &["worktree", "seed", "--help"]] {
        let out = run(&home, args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge worktree seed"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    for args in [&["worktree"][..], &["worktree", "bogus"], &["worktree", "--help", "seed"]] {
        let out = run(&home, args);
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert_eq!(text(&out.stdout), "", "{args:?}");
        assert!(stderr.starts_with("usage: forge worktree seed"), "{args:?}: {stderr}");
    }
}

/// `forge audit --help` prints the usage to stdout; errors keep it on stderr.
#[test]
fn audit_help_goes_to_stdout() {
    let home = Home::new("audit");
    for help in ["--help", "-h"] {
        let out = run(&home, &["audit", help]);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{stderr}");
        assert!(stdout.starts_with("usage: forge audit"), "stdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "");
    }
    let out = run(&home, &["audit", "--frobnicate"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(text(&out.stderr).contains("usage: forge audit"));
}

/// `forge size --help` (and its alias `forge bloat`) prints the usage to
/// stdout; errors stay on stderr.
#[test]
fn size_help_goes_to_stdout() {
    let home = Home::new("size");
    for args in [["size", "--help"], ["size", "-h"], ["bloat", "--help"]] {
        let out = run(&home, &args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge size"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = run(&home, &["size", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(text(&out.stderr).contains("unknown option --bogus"));
}

/// `forge timings --help` prints the usage to stdout.
#[test]
fn timings_help_goes_to_stdout() {
    let home = Home::new("timings");
    for args in [["timings", "--help"], ["timings", "-h"]] {
        let out = run(&home, &args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge timings"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
}

/// `forge self-update --help` prints the usage to stdout; a bad argument
/// still goes to stderr.
#[test]
fn self_update_help_goes_to_stdout() {
    let home = Home::new("self-update");
    let call = |args: &[&str]| forge(&home).args(args).env("FORGE_OFFLINE", "1").output().unwrap();
    for args in [["self-update", "--help"], ["self-update", "-h"]] {
        let out = call(&args);
        let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stdout.starts_with("usage: forge self-update"), "{args:?}\nstdout: {stdout}\nstderr: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
    let out = call(&["self-update", "--bogus"]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stdout), "");
    assert!(stderr.contains("unknown argument: --bogus") && stderr.contains("usage: forge self-update"), "{stderr}");
}
