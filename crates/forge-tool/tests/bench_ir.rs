//! `forge bench` on a `.fir` file benchmarks the code generator, wherever
//! the file is on the command line.

#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir =
            std::env::temp_dir().join(format!("forge-bench-ir-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // A cargo that must not run: `bench -O2 x.fir` is the IR tool, not `cargo bench`.
        let cargo = dir.join("cargo");
        fs::write(&cargo, "#!/bin/sh\necho cargo was called >&2\nexit 42\n").unwrap();
        fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(
            dir.join("x.fir"),
            "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n",
        )
        .unwrap();
        Fixture(dir)
    }

    fn run(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP"]
                .iter()
                .any(|p| name.starts_with(p))
            {
                cmd.env_remove(name);
            }
        }
        cmd.args(args)
            .current_dir(&self.0)
            .env("FORGE_CARGO", self.0.join("cargo"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .output()
            .unwrap()
    }
}

#[test]
fn bench_takes_the_fir_file_after_flags() {
    let fixture = Fixture::new("after-flags");
    let out = fixture.run(&["bench", "-O2", "-n", "1", "x.fir"]);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        out.status.success(),
        "exit {:?}\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    assert!(stdout.contains("functions"), "stdout: {stdout}");
    assert!(!stderr.contains("cargo was called"), "stderr: {stderr}");
}

#[test]
fn bench_passes_a_fir_file_after_double_dash_to_cargo() {
    let fixture = Fixture::new("after-double-dash");
    let out = fixture.run(&["bench", "--", "x.fir"]);
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // Not the IR tool: the Cargo route, which rejects or calls the stub cargo.
    assert!(!out.status.success(), "stdout: {stdout}\nstderr: {stderr}");
    assert!(!stdout.contains("functions"), "stdout: {stdout}");
    assert!(
        stderr.contains("cargo was called") || stderr.contains("FORGE_CARGO"),
        "stderr: {stderr}"
    );
}
