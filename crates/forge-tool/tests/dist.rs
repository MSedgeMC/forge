//! `forge dist` and `forge cross`, on a real package: the plan, then a
//! release build for the host, its archives and their checksums.
//!
//! Compiles with LLVM, or with the plugin `FORGE_BACKEND` names.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FILES: &[(&str, &str)] = &[
    (
        "Cargo.toml",
        "[package]\nname = \"distdemo\"\nversion = \"0.4.2\"\nedition = \"2021\"\n\n\
         [package.metadata.forge.dist]\ntargets = [\"macos-arm64\", \"linux-x64\", \"windows-x64\", \"wasi\"]\n",
    ),
    ("src/main.rs", "fn main() { println!(\"hello from distdemo {}\", env!(\"CARGO_PKG_VERSION\")); }\n"),
    ("README.md", "# distdemo\n"),
    ("LICENSE", "MIT\n"),
    ("notes.txt", "not packed\n"),
];

struct Sandbox(PathBuf);

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-dist-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (file, text) in FILES {
            let path = dir.join("project").join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        // `/var` is a symbolic link on macOS; cargo names the real path.
        Sandbox(dir.canonicalize().unwrap())
    }

    fn project(&self) -> PathBuf {
        self.0.join("project")
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_", "SOURCE_DATE_EPOCH"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME" | "FORGE_BACKEND") {
                cmd.env_remove(name);
            }
        }
        cmd.env("FORGE_CARGO", std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into()));
        cmd.env("FORGE_HOME", self.0.join("home")).env("FORGE_NATIVE_CACHE", "0").env("CARGO_NET_OFFLINE", "true");
        cmd.current_dir(self.project());
        cmd
    }

    /// `forge dist <args>`.
    fn dist(&self, args: &[&str]) -> Output {
        self.command().arg("dist").args(args).output().unwrap()
    }

    /// `forge dist <args>`, with builds that every toolchain can do.
    fn build(&self, args: &[&str]) -> Output {
        let mut cmd = self.command();
        cmd.arg("dist").args(args);
        if std::env::var_os("FORGE_BACKEND").is_none() {
            cmd.args(["--", "--llvm"]);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "forge dist {args:?}:\n{}\n{}", text(&out.stdout), text(&out.stderr));
        out
    }
}

fn json(out: &Output) -> serde_json::Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}:\n{}\n{}", text(&out.stdout), text(&out.stderr)))
}

/// `tool args...` in `dir`; its output.
fn run(dir: &Path, tool: &str, args: &[&str]) -> String {
    let out = Command::new(tool).args(args).current_dir(dir).output().unwrap_or_else(|e| panic!("{tool}: {e}"));
    assert!(out.status.success(), "{tool} {args:?}: {}{}", text(&out.stdout), text(&out.stderr));
    text(&out.stdout)
}

/// The SHA-256 of a file by the system's tool, not by Forge's own code.
fn system_sha256(dir: &Path, name: &str) -> String {
    let out = Command::new("shasum").args(["-a", "256", name]).current_dir(dir).output();
    let out = out.ok().filter(|o| o.status.success()).unwrap_or_else(|| Command::new("sha256sum").arg(name).current_dir(dir).output().expect("shasum or sha256sum"));
    assert!(out.status.success(), "{}", text(&out.stderr));
    text(&out.stdout).split_whitespace().next().unwrap().to_string()
}

/// The lines of `SHA256SUMS`: (hash, name).
fn sums(dir: &Path) -> Vec<(String, String)> {
    let text = fs::read_to_string(dir.join("SHA256SUMS")).unwrap();
    text.lines().map(|line| line.split_once("  ").map(|(hash, name)| (hash.to_string(), name.to_string())).unwrap()).collect()
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

#[test]
fn dry_run_plans_every_target_and_builds_nothing() {
    let sandbox = Sandbox::new("plan");
    let project = sandbox.project();

    // The targets of [package.metadata.forge.dist].
    let out = sandbox.dist(&["--dry-run"]);
    let plan = text(&out.stdout);
    assert!(out.status.success(), "{plan}\n{}", text(&out.stderr));
    assert!(plan.contains("forge dist: plan for distdemo 0.4.2 (profile release); nothing is compiled"), "{plan}");
    assert!(plan.contains("binaries:  distdemo"), "{plan}");
    assert!(plan.contains("docs:      README.md, LICENSE"), "{plan}");
    assert!(plan.contains("1. aarch64-apple-darwin (macos-arm64)"), "{plan}");
    assert!(plan.contains("2. x86_64-unknown-linux-musl (linux-x64)"), "{plan}");
    assert!(plan.contains("3. x86_64-pc-windows-msvc (windows-x64)"), "{plan}");
    assert!(plan.contains("4. wasm32-wasip1 (wasi)"), "{plan}");
    let manifest = project.join("Cargo.toml");
    assert!(plan.contains(&format!("forge build --release --target wasm32-wasip1 --manifest-path {}", manifest.display())), "{plan}");
    for artifact in [
        "dist/distdemo-0.4.2-aarch64-apple-darwin.tar.gz (tar.gz)",
        "dist/distdemo-0.4.2-x86_64-unknown-linux-musl.tar.gz (tar.gz)",
        "dist/distdemo-0.4.2-x86_64-pc-windows-msvc.zip (zip)",
        "dist/distdemo-0.4.2-wasm32-wasip1.wasm (none)",
    ] {
        assert!(plan.contains(artifact), "{artifact}:\n{plan}");
    }

    // The command line wins, and the plan is JSON for scripts.
    let out = sandbox.dist(&[
        "--dry-run", "--json", "--targets", "all-desktop,wasm", "--out-dir", "out", "--version", "1.0.0-rc.1", "--format", "tar.gz", "--no-strip", "--", "--locked",
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let plan = json(&out);
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["package"], "distdemo");
    assert_eq!(plan["version"], "1.0.0-rc.1");
    assert_eq!(plan["profile"], "release");
    assert_eq!(plan["strip"], false);
    assert_eq!(plan["bins"], serde_json::json!(["distdemo"]));
    assert_eq!(plan["docs"], serde_json::json!(["README.md", "LICENSE"]));
    assert_eq!(plan["out_dir"], project.join("out").display().to_string());
    assert_eq!(plan["checksums"], project.join("out/SHA256SUMS").display().to_string());
    let targets = plan["targets"].as_array().unwrap();
    let triples: Vec<&str> = targets.iter().map(|t| t["target"].as_str().unwrap()).collect();
    assert_eq!(triples, [
        "aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl", "x86_64-pc-windows-msvc", "wasm32-unknown-unknown",
    ]);
    for target in targets {
        let triple = target["target"].as_str().unwrap();
        assert_eq!(target["format"], "tar.gz");
        assert_eq!(target["artifacts"][0]["name"], format!("distdemo-1.0.0-rc.1-{triple}.tar.gz"));
        assert_eq!(target["artifacts"][0]["path"], project.join(format!("out/distdemo-1.0.0-rc.1-{triple}.tar.gz")).display().to_string());
        let build: Vec<&str> = target["build"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
        assert_eq!(build[..5], ["forge", "build", "--release", "--target", triple]);
        assert_eq!(build.last(), Some(&"--locked"));
    }
    assert_eq!(targets[4]["requested"], "all-desktop");
    assert_eq!(targets[5]["requested"], "wasm");

    // Nothing was compiled or written.
    assert_eq!(names(&project), ["Cargo.toml", "LICENSE", "README.md", "notes.txt", "src"]);

    // What cannot be planned is refused before any build.
    let refused = |args: &[&str], why: &str| {
        let out = sandbox.dist(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(text(&out.stderr).contains(why), "{args:?}: {}", text(&out.stderr));
        assert!(out.stdout.is_empty());
    };
    refused(&["--targets", "linux-x86"], "forge dist: unknown target `linux-x86`");
    refused(&["--targets", "macos-arm64,not-a-real-triple"], "unknown target `not-a-real-triple`");
    refused(&["--frobnicate"], "unknown option `--frobnicate`");
    refused(&["--bin", "other"], "has no binary `other`");
    refused(&["--package", "other"], "no package `other`");
    refused(&["--format", "rar"], "unknown format `rar`");
    refused(&["--out-dir", "--dry-run"], "missing value for --out-dir: `--dry-run` is an option");
    refused(&["--dry-run", "--version", "../../1.0"], "`../../1.0` cannot be the version in a file name");
    refused(&["--dry-run", "--targets", "linux-x64", "--", "--target", "wasi"], "`--target wasi` after `--` conflicts with the targets to build (x86_64-unknown-linux-musl)");
    assert_eq!(names(&project), ["Cargo.toml", "LICENSE", "README.md", "notes.txt", "src"]);

    // `forge cross` without a target is `forge dist`.
    let out = sandbox.command().args(["cross", "--targets", "wasi", "--dry-run"]).output().unwrap();
    assert!(out.status.success() && text(&out.stdout).contains("1. wasm32-wasip1 (wasi)"), "{}", text(&out.stderr));
    let out = sandbox.command().args(["dist", "--help"]).output().unwrap();
    assert!(out.status.success() && text(&out.stdout).contains("forge dist [--targets <LIST>]"));
}

#[test]
fn a_wrong_metadata_table_is_refused() {
    let sandbox = Sandbox::new("config");
    let manifest = sandbox.project().join("Cargo.toml");
    fs::write(&manifest, fs::read_to_string(&manifest).unwrap().replace("targets = [", "target = [")).unwrap();
    let out = sandbox.dist(&["--dry-run"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("metadata.forge.dist: unknown key `target`"), "{}", text(&out.stderr));

    // `include` names files of the package, not what is around it.
    fs::write(sandbox.0.join("secret.txt"), "not the package's\n").unwrap();
    std::os::unix::fs::symlink(sandbox.0.join("secret.txt"), sandbox.project().join("NOTICE")).unwrap();
    let absolute = sandbox.0.join("secret.txt").display().to_string();
    for (include, why) in [
        ("../secret.txt", "`..` leaves the package's directory"),
        (absolute.as_str(), "not a path from the package's directory"),
        ("NOTICE", "a symbolic link leads out of the package"),
        ("src/../../secret.txt", "`..` leaves the package's directory"),
    ] {
        fs::write(&manifest, format!("{}include = [\"{include}\"]\n", FILES[0].1)).unwrap();
        let out = sandbox.dist(&["--dry-run"]);
        assert_eq!(out.status.code(), Some(2), "{include}");
        assert!(text(&out.stderr).contains(&format!("metadata.forge.dist: include `{include}`: {why}")), "{include}: {}", text(&out.stderr));
    }
    // A document under the name of the binary would hide it in the archive.
    fs::write(sandbox.project().join("src/distdemo"), "not the binary\n").unwrap();
    fs::write(&manifest, format!("{}include = [\"src/distdemo\"]\n", FILES[0].1)).unwrap();
    let out = sandbox.dist(&["--dry-run", "--targets", "linux-x64"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("`distdemo` is the name of a binary of the archive"), "{}", text(&out.stderr));
}

#[test]
fn builds_the_selected_package_outside_the_default_members() {
    let sandbox = Sandbox::new("workspace-root");
    let project = sandbox.project();
    fs::write(project.join("Cargo.toml"), format!("{}\n[workspace]\nmembers = [\"other\"]\ndefault-members = [\"other\"]\n", FILES[0].1)).unwrap();
    fs::create_dir_all(project.join("other/src")).unwrap();
    fs::write(project.join("other/Cargo.toml"), "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    fs::write(project.join("other/src/main.rs"), "fn main() {}\n").unwrap();

    let out = sandbox.build(&["--package", "distdemo", "--targets", "host", "--format", "none", "--json"]);
    let result = json(&out);
    let artifact = result["targets"][0]["artifacts"][0]["path"].as_str().unwrap();
    assert_eq!(run(&project, artifact, &[]), "hello from distdemo 0.4.2\n");
}

#[test]
fn the_host_is_built_packed_and_checksummed() {
    let sandbox = Sandbox::new("host");
    let out_dir = sandbox.0.join("out");
    let out_arg = out_dir.to_str().unwrap();

    // The archive of the host, which the manifest's own list may not have.
    let out = sandbox.build(&["--targets", "host", "--out-dir", out_arg, "--checksums", "--json"]);
    let result = json(&out);
    assert_eq!(result["ok"], true, "{result:#}");
    assert_eq!(result["dry_run"], false);
    assert_eq!(result["package"], "distdemo");
    assert_eq!(result["version"], "0.4.2");
    let target = &result["targets"][0];
    let triple = target["target"].as_str().unwrap().to_string();
    assert_eq!(target["status"], "ok");
    assert_eq!(target["format"], "tar.gz");
    let archive = format!("distdemo-0.4.2-{triple}.tar.gz");
    let artifact = &target["artifacts"][0];
    assert_eq!(artifact["name"], archive.as_str());
    assert_eq!(artifact["path"], out_dir.join(&archive).display().to_string());
    assert_eq!(artifact["size"], fs::metadata(out_dir.join(&archive)).unwrap().len());
    assert_eq!(names(&out_dir), ["SHA256SUMS".to_string(), archive.clone(), format!("{archive}.sha256")]);

    // The checksum is the archive's, by the system's own tool.
    let hash = system_sha256(&out_dir, &archive);
    assert_eq!(hash.len(), 64);
    assert_eq!(artifact["sha256"], hash.as_str());
    assert_eq!(sums(&out_dir), [(hash.clone(), archive.clone())]);
    assert_eq!(result["checksums"], out_dir.join("SHA256SUMS").display().to_string());
    assert_eq!(fs::read_to_string(out_dir.join(format!("{archive}.sha256"))).unwrap(), format!("{hash}  {archive}\n"));
    let check = if Command::new("shasum").arg("--version").output().is_ok_and(|o| o.status.success()) { vec!["shasum", "-a", "256", "-c", "SHA256SUMS"] } else { vec!["sha256sum", "-c", "SHA256SUMS"] };
    assert!(run(&out_dir, check[0], &check[1..]).contains(&format!("{archive}: OK")));

    // The archive holds the binary, which runs, and the documents.
    let unpacked = sandbox.0.join("unpacked");
    fs::create_dir_all(&unpacked).unwrap();
    run(&unpacked, "tar", &["-xzf", out_dir.join(&archive).to_str().unwrap()]);
    let root = unpacked.join(format!("distdemo-0.4.2-{triple}"));
    assert_eq!(names(&unpacked), [format!("distdemo-0.4.2-{triple}")]);
    assert_eq!(names(&root), ["LICENSE", "README.md", "distdemo"]);
    assert_eq!(fs::read_to_string(root.join("README.md")).unwrap(), "# distdemo\n");
    assert_eq!(run(&root, root.join("distdemo").to_str().unwrap(), &[]), "hello from distdemo 0.4.2\n");
    let stripped = fs::metadata(root.join("distdemo")).unwrap().len();

    // Again: nothing to compile, and the same bytes.
    let out = sandbox.build(&["--targets", &triple, "--out-dir", out_arg]);
    let table = text(&out.stdout);
    assert!(table.contains(&format!("forge dist: distdemo 0.4.2 (profile release) -> {}", out_dir.display())), "{table}");
    let row = table.lines().find(|l| l.contains(&archive)).unwrap_or_else(|| panic!("{table}"));
    assert!(row.contains(&triple) && row.contains(&hash[..12]) && row.trim_end().ends_with("ok"), "{row}");
    assert!(table.contains(&format!("checksums: {}", out_dir.join("SHA256SUMS").display())), "{table}");
    assert_eq!(system_sha256(&out_dir, &archive), hash);
    // No temporary file and no lock stay with the artifacts.
    assert_eq!(names(&out_dir), ["SHA256SUMS".to_string(), archive.clone(), format!("{archive}.sha256")]);

    // A zip with the symbols left in, under another version: SHA256SUMS
    // keeps the first archive's line.
    let out = sandbox.build(&["--targets", "host", "--out-dir", out_arg, "--format", "zip", "--no-strip", "--version", "9.9.9", "--json"]);
    let zipped = format!("distdemo-9.9.9-{triple}.zip");
    assert_eq!(json(&out)["targets"][0]["artifacts"][0]["name"], zipped.as_str());
    assert_eq!(sums(&out_dir), [(hash.clone(), archive.clone()), (system_sha256(&out_dir, &zipped), zipped.clone())]);
    if Command::new("unzip").arg("-v").output().is_ok_and(|o| o.status.success()) {
        let unzipped = sandbox.0.join("unzipped");
        fs::create_dir_all(&unzipped).unwrap();
        run(&unzipped, "unzip", &["-q", out_dir.join(&zipped).to_str().unwrap()]);
        let root = unzipped.join(format!("distdemo-9.9.9-{triple}"));
        assert_eq!(names(&root), ["LICENSE", "README.md", "distdemo"]);
        assert_eq!(run(&root, root.join("distdemo").to_str().unwrap(), &[]), "hello from distdemo 0.4.2\n");
        // With llvm-strip or strip, the first archive's binary is smaller.
        let whole = fs::metadata(root.join("distdemo")).unwrap().len();
        assert!(stripped <= whole, "{stripped} > {whole}");
    }

    // The bare binary.
    let bare_dir = sandbox.0.join("bare");
    let out = sandbox.build(&["--targets", "host", "--out-dir", bare_dir.to_str().unwrap(), "--format", "none", "--json"]);
    let bare = format!("distdemo-0.4.2-{triple}");
    assert_eq!(json(&out)["targets"][0]["artifacts"][0]["name"], bare.as_str());
    assert_eq!(names(&bare_dir), ["SHA256SUMS".to_string(), bare.clone()]);
    assert_eq!(run(&bare_dir, bare_dir.join(&bare).to_str().unwrap(), &[]), "hello from distdemo 0.4.2\n");
    assert_eq!(sums(&bare_dir), [(system_sha256(&bare_dir, &bare), bare.clone())]);

    // The archive is replaced by one with other bytes (the symbols stay),
    // without --checksums: the .sha256 of the first run follows it.
    sandbox.build(&["--targets", "host", "--out-dir", out_arg, "--no-strip"]);
    let replaced = system_sha256(&out_dir, &archive);
    assert_eq!(fs::read_to_string(out_dir.join(format!("{archive}.sha256"))).unwrap(), format!("{replaced}  {archive}\n"));
    assert!(sums(&out_dir).contains(&(replaced, archive.clone())));
    assert_eq!(names(&out_dir), ["SHA256SUMS".to_string(), archive.clone(), format!("{archive}.sha256"), zipped.clone()]);
}

#[test]
fn a_failed_build_fails_the_command_and_writes_nothing() {
    let sandbox = Sandbox::new("broken");
    fs::write(sandbox.project().join("src/main.rs"), "fn main() { let x: u32 = \"no\"; }\n").unwrap();
    let out_dir = sandbox.0.join("out");
    let mut cmd = sandbox.command();
    cmd.args(["dist", "--targets", "host", "--json", "--out-dir", out_dir.to_str().unwrap()]);
    if std::env::var_os("FORGE_BACKEND").is_none() {
        cmd.args(["--", "--llvm"]);
    }
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    let result = json(&out);
    assert_eq!(result["ok"], false);
    assert_eq!(result["checksums"], serde_json::Value::Null);
    assert_eq!(result["targets"][0]["status"], "failed");
    assert!(result["targets"][0]["error"].as_str().unwrap().starts_with("build failed (exit code "), "{result:#}");
    assert_eq!(result["targets"][0]["artifacts"], serde_json::json!([]));
    assert!(text(&out.stderr).contains("mismatched types"), "the compiler's own message is shown: {}", text(&out.stderr));
    assert!(!out_dir.exists());
}

#[test]
fn cross_runs_cargo_for_the_target() {
    let sandbox = Sandbox::new("cross");
    let llvm: &[&str] = if std::env::var_os("FORGE_BACKEND").is_none() { &["--llvm"] } else { &[] };
    let out = sandbox.command().args(["cross", "host", "check"]).args(llvm).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    // The check was the target's: cargo keeps it under target/<triple>.
    let target = sandbox.project().join("target");
    let triples: Vec<String> = names(&target).into_iter().filter(|n| target.join(n).join("debug").is_dir()).collect();
    assert_eq!(triples.len(), 1, "{:?}", names(&target));
    assert!(triples[0].contains('-'), "{triples:?}");

    let out = sandbox.command().args(["cross", "check"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    let err = text(&out.stderr);
    assert!(err.contains("forge cross: unknown target `check`") && err.contains("usage: forge cross <TARGET>"), "{err}");
}

#[test]
fn a_comma_in_an_include_stays_in_its_path() {
    let sandbox = Sandbox::new("include-comma");
    let project = sandbox.project();
    fs::write(project.join("NOTES,extra.md"), "notes\n").unwrap();
    let manifest = project.join("Cargo.toml");
    let manifest_text = fs::read_to_string(&manifest).unwrap();
    fs::write(&manifest, format!("{manifest_text}include = \"NOTES,extra.md\"\n")).unwrap();
    let out = sandbox.dist(&["--dry-run", "--targets", "host"]);
    let plan = text(&out.stdout);
    assert!(out.status.success(), "{plan}\n{}", text(&out.stderr));
    assert!(plan.contains("docs:      README.md, LICENSE, NOTES,extra.md"), "{plan}");
}
