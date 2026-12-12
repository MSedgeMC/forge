//! Persistent store configuration (`$FORGE_HOME/config.toml`), CLI management
//! (`forge store config`), security boundaries, and cross-filesystem diagnostics.

#[cfg(unix)]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// BLAKE3 of `hello`.
const DIGEST: &str = "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f";

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-store-config-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap_or(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_forge(home: &Path, cwd: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
    cmd.args(args)
        .current_dir(cwd)
        .env("FORGE_HOME", home)
        .env_remove("FORGE_STORE")
        .env_remove("FORGE_STORE_NO_CLONE")
        .env_remove("FORGE_STORE_LINK_MODE")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET_DIR");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn combined(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn seed_unit(store_root: &Path) {
    let v2 = store_root.join("v2");
    let blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"hello").unwrap();
    let k1 = "a".repeat(64);
    let unit = v2.join("units/aa").join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = format!(
        "forge-manifest\t2\ncrate\tdemo\ncreated\t0\nms\t1\nout\t{DIGEST}\t5\t0\tlibdemo.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"
    );
    fs::write(unit.join("b".repeat(64)), manifest).unwrap();
}

#[test]
fn store_config_cli_lifecycle_precedence_and_subcommands() {
    let tmp = TempDir::new("lifecycle");
    let home = tmp.path().join("forge-home");
    let repo_a = tmp.path().join("work/repo-a");
    let repo_a_sub = repo_a.join("crates/sub");
    let repo_a2 = tmp.path().join("work/repo-a2");
    let repo_b = tmp.path().join("work/repo-b");
    for d in [&repo_a_sub, &repo_a2, &repo_b] {
        fs::create_dir_all(d).unwrap();
    }
    let global_store = tmp.path().join("stores/global");
    let proj_a_store = tmp.path().join("stores/proj-a");
    let proj_b_store = tmp.path().join("stores/proj-b");
    let env_store = tmp.path().join("stores/env");

    // 1. Default before config.toml exists.
    let out = run_forge(&home, &repo_a, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&home.join("store").display().to_string()), "{stdout}");
    assert!(stdout.contains("default"), "{stdout}");
    assert!(stdout.contains("(not set)"), "{stdout}");
    assert!(!home.exists(), "read-only `forge store config` must not create $FORGE_HOME");

    // 2. `forge store config set <path>` sets [store] path globally and writes 0600 config in 0700 home.
    let out = run_forge(&home, &repo_a, &["store", "config", "set", global_store.to_str().unwrap()], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::symlink_metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(fs::symlink_metadata(home.join("config.toml")).unwrap().permissions().mode() & 0o777, 0o600);
    }

    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("global config"), "{stdout}");
    assert!(stdout.contains("[store]"), "{stdout}");

    // 3. `forge store config set --project <path>` (default dir = `.`) and `--project <dir> <path>`.
    let out = run_forge(&home, &repo_a, &["store", "config", "set", "--project", proj_a_store.to_str().unwrap()], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(
        &home,
        tmp.path(),
        &["store", "config", "set", "--project", repo_b.to_str().unwrap(), proj_b_store.to_str().unwrap()],
        &[],
    );
    assert!(out.status.success(), "{}", combined(&out));

    // Nested subdirectory matches repo_a.
    let out = run_forge(&home, &repo_a_sub, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), proj_a_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a_sub, &["store", "config"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("project config"), "{}", combined(&out));

    // Sibling `repo-a2` must NOT match `repo-a`; it falls back to global store.
    let out = run_forge(&home, &repo_a2, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    // Explicit `--project <dir>` works for repo_b.
    let out = run_forge(&home, &repo_b, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), proj_b_store.to_str().unwrap());

    // 4. `FORGE_STORE` overrides project config.
    let out = run_forge(&home, &repo_a_sub, &["store", "path"], &[("FORGE_STORE", env_store.to_str().unwrap())]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), env_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a_sub, &["store", "config"], &[("FORGE_STORE", env_store.to_str().unwrap())]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("env FORGE_STORE"), "{}", combined(&out));

    // 5. `store status`, `store verify`, `store gc`, and `forge doctor` all respect the resolved store.
    seed_unit(&proj_a_store);
    seed_unit(&home.join("store"));

    let out = run_forge(&home, &repo_a_sub, &["store", "status"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&proj_a_store.display().to_string()), "{stdout}");
    assert!(stdout.contains("project config"), "{stdout}");
    assert!(stdout.contains("compiled units   1 "), "{stdout}");

    let out = run_forge(&home, &repo_a_sub, &["store", "verify"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&proj_a_store.display().to_string()), "{stdout}");
    assert!(stdout.contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{stdout}");

    let out = run_forge(&home, &repo_a_sub, &["doctor"], &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!("{}: 1 units", proj_a_store.display())) && stdout.contains("project config"),
        "{stdout}"
    );

    let out = run_forge(&home, &repo_a_sub, &["store", "gc", "--all"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("removed 1 units"), "{}", combined(&out));
    // Default store was untouched by GC on the project store.
    assert!(home.join("store/v2/blobs").join(&DIGEST[..2]).join(DIGEST).exists());

    // 6. `unset --project` removes project override; `unset` removes global override.
    let out = run_forge(&home, &repo_a, &["store", "config", "unset", "--project"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), global_store.to_str().unwrap());

    let out = run_forge(&home, &repo_a, &["store", "config", "unset"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let out = run_forge(&home, &repo_a, &["store", "path"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());

    // Bad usage exits 2.
    let out = run_forge(&home, &repo_a, &["store", "config", "set"], &[]);
    assert_eq!(out.status.code(), Some(2));
    let out = run_forge(&home, &repo_a, &["store", "config", "bogus"], &[]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn repo_local_and_parent_dot_forge_config_are_completely_ignored() {
    let tmp = TempDir::new("ignore-local");
    let home = tmp.path().join("forge-home");
    let parent = tmp.path().join("parent");
    let repo = parent.join("repo");
    let evil_store = tmp.path().join("evil-store");
    fs::create_dir_all(parent.join(".forge")).unwrap();
    fs::create_dir_all(repo.join(".forge")).unwrap();
    let payload = format!("[store]\npath = \"{}\"\n", evil_store.display());
    fs::write(parent.join(".forge/config.toml"), &payload).unwrap();
    fs::write(repo.join(".forge/config.toml"), &payload).unwrap();

    for args in [
        &["store", "path"][..],
        &["store", "config"][..],
        &["store", "status"][..],
        &["doctor"][..],
    ] {
        let out = run_forge(&home, &repo, args, &[]);
        let text = combined(&out);
        assert!(
            !text.contains(&evil_store.display().to_string()),
            "args {args:?} leaked repo-local config: {text}"
        );
        assert!(
            text.contains(&home.join("store").display().to_string()),
            "args {args:?} did not use default store: {text}"
        );
    }
    assert!(!evil_store.exists(), "repo-local config must never cause store creation");
}

#[cfg(unix)]
#[test]
fn untrusted_forge_home_config_is_refused_with_warning() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    let tmp = TempDir::new("untrusted");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    let evil_store = tmp.path().join("evil-store");
    fs::create_dir_all(&home).unwrap();
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(&repo).unwrap();
    let cfg = home.join("config.toml");
    let content = format!("[store]\npath = \"{}\"\n", evil_store.display());

    // The user's primary group, from `id -g` rather than from a new file:
    // on macOS and the BSDs a file takes the group of its directory, and
    // one under `/private/tmp` is in `wheel` (gid 0), which the user may not
    // be in, and could then not `chown` the file back to.
    let id = |flag| String::from_utf8(Command::new("id").arg(flag).output().unwrap().stdout).unwrap();
    let primary: u32 = id("-g").trim().parse().unwrap();

    // World-writable (0666) configs, and group-writable (0664) ones in a
    // group other users can be in (a supplementary group of the user), are
    // ignored with a warning.
    let shared = id("-G").split_whitespace().filter_map(|g| g.parse::<u32>().ok()).find(|&g| g != primary && g != 0);
    let mut cases = vec![(0o666, primary)];
    cases.extend(shared.map(|gid| (0o664, gid)));
    for (mode, gid) in cases {
        fs::write(&cfg, &content).unwrap();
        std::os::unix::fs::chown(&cfg, None, Some(gid)).unwrap();
        fs::set_permissions(&cfg, fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(fs::metadata(&cfg).unwrap().gid(), gid);
        let out = run_forge(&home, &repo, &["store", "path"], &[]);
        assert!(out.status.success(), "{}", combined(&out));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("warning:") && stderr.contains("group- or world-writable"), "{stderr}");

        // `forge store config set` refuses to overwrite an untrusted config file.
        let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
        assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    }

    // Hardlinked config.toml (nlink != 1) is refused even when mode is 0600.
    std::os::unix::fs::chown(&cfg, None, Some(primary)).unwrap();
    fs::set_permissions(&cfg, fs::Permissions::from_mode(0o600)).unwrap();
    let hardlink = tmp.path().join("hardlink.toml");
    fs::hard_link(&cfg, &hardlink).unwrap();
    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("hard links"), "{stderr}");
    let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    fs::remove_file(&hardlink).unwrap();

    // World-writable $FORGE_HOME directory (0777) is refused even when config.toml is 0600.
    fs::set_permissions(&home, fs::Permissions::from_mode(0o777)).unwrap();
    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("group- or world-writable"), "{stderr}");
    let set = run_forge(&home, &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();

    // Relative FORGE_HOME=.forge ignores repo-local ./.forge/config.toml even when 0600 in 0700.
    let rel_dir = repo.join(".forge");
    fs::create_dir_all(&rel_dir).unwrap();
    fs::set_permissions(&rel_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let rel_cfg = rel_dir.join("config.toml");
    fs::write(&rel_cfg, &content).unwrap();
    fs::set_permissions(&rel_cfg, fs::Permissions::from_mode(0o600)).unwrap();
    let out = run_forge(Path::new(".forge"), &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), ".forge/store");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("must be an absolute path"), "{stderr}");
    let set = run_forge(Path::new(".forge"), &repo, &["store", "config", "set", tmp.path().join("good").to_str().unwrap()], &[]);
    assert_eq!(set.status.code(), Some(1), "{}", combined(&set));

    // Symlinked config.toml pointing at a 0600 file is also refused.
    let target = tmp.path().join("target.toml");
    fs::write(&target, &content).unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
    fs::remove_file(&cfg).unwrap();
    symlink(&target, &cfg).unwrap();

    let out = run_forge(&home, &repo, &["store", "path"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), home.join("store").to_str().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning:") && stderr.contains("symbolic link"), "{stderr}");
}

#[cfg(unix)]
#[test]
fn cross_filesystem_warning_in_doctor_and_store_status() {
    use std::os::unix::fs::MetadataExt;

    let tmp = TempDir::new("xdev");
    let dev = Path::new("/dev");
    let (Ok(m_tmp), Ok(m_dev)) = (fs::metadata(tmp.path()), fs::metadata(dev)) else {
        return;
    };
    if m_tmp.dev() == m_dev.dev() {
        return;
    }

    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    // Point CARGO_TARGET_DIR at a nonexistent path under /dev so st_dev resolves
    // to /dev's mount without writing anything there.
    let fake_target = "/dev/forge-nonexistent-target";

    let status = run_forge(&home, &repo, &["store", "status"], &[("CARGO_TARGET_DIR", fake_target)]);
    assert!(status.status.success(), "{}", combined(&status));
    let out = String::from_utf8_lossy(&status.stdout);
    assert!(
        out.contains("different filesystems") && out.contains("forge store config set --project"),
        "{out}"
    );

    let doctor = run_forge(&home, &repo, &["doctor"], &[("CARGO_TARGET_DIR", fake_target)]);
    let out = String::from_utf8_lossy(&doctor.stdout);
    assert!(
        out.contains("warn  store") && out.contains("different filesystems") && out.contains("forge store config set --project"),
        "{out}"
    );

    // FORGE_STORE_NO_CLONE and FORGE_STORE_LINK_MODE=copy suppress the cross-filesystem warning.
    for extra in [("FORGE_STORE_NO_CLONE", "1"), ("FORGE_STORE_LINK_MODE", "copy")] {
        let suppressed = run_forge(
            &home,
            &repo,
            &["store", "status"],
            &[("CARGO_TARGET_DIR", fake_target), extra],
        );
        assert!(suppressed.status.success(), "{}", combined(&suppressed));
        assert!(!String::from_utf8_lossy(&suppressed.stdout).contains("different filesystems"), "{extra:?}");

        let suppressed_doc = run_forge(
            &home,
            &repo,
            &["doctor"],
            &[("CARGO_TARGET_DIR", fake_target), extra],
        );
        assert!(!String::from_utf8_lossy(&suppressed_doc.stdout).contains("different filesystems"), "{extra:?}");
    }
}

#[cfg(unix)]
#[test]
fn build_passes_configured_project_store_and_ignores_repo_dot_forge() {
    let tmp = TempDir::new("build-store");
    let home = tmp.path().join("forge-home");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    let store_a = tmp.path().join("store-a");
    let store_b = tmp.path().join("store-b");
    let evil_store = tmp.path().join("evil-store");
    for d in [&repo_a, &repo_b] {
        fs::create_dir_all(d.join(".forge")).unwrap();
        fs::write(d.join(".forge/config.toml"), format!("[store]\npath = \"{}\"\n", evil_store.display())).unwrap();
    }

    let set_a = run_forge(&home, &repo_a, &["store", "config", "set", "--project", store_a.to_str().unwrap()], &[]);
    assert!(set_a.status.success(), "{}", combined(&set_a));
    let set_b = run_forge(
        &home,
        tmp.path(),
        &["store", "config", "set", "--project", repo_b.to_str().unwrap(), store_b.to_str().unwrap()],
        &[],
    );
    assert!(set_b.status.success(), "{}", combined(&set_b));

    let fake_rustc = tmp.path().join("fake-rustc");
    let fake_cargo = tmp.path().join("fake-cargo");
    common::write_executable(
        &fake_rustc,
        "#!/bin/sh\nprintf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'\n",
    );
    common::write_executable(
        &fake_cargo,
        "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\nprintf 'FORGE_STORE_RESOLVED=%s\\n' \"$__FORGE_STORE\"\n",
    );

    let env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
    ];

    let build_a = run_forge(&home, &repo_a, &["build", "--llvm"], &env);
    assert!(build_a.status.success(), "{}", combined(&build_a));
    assert!(
        String::from_utf8_lossy(&build_a.stdout).contains(&format!("FORGE_STORE_RESOLVED={}", store_a.display())),
        "{}",
        combined(&build_a)
    );

    // `-C <repo_b>` resolves repo_b's per-project store.
    let build_b = run_forge(&home, &repo_a, &["-C", repo_b.to_str().unwrap(), "build", "--llvm"], &env);
    assert!(build_b.status.success(), "{}", combined(&build_b));
    assert!(
        String::from_utf8_lossy(&build_b.stdout).contains(&format!("FORGE_STORE_RESOLVED={}", store_b.display())),
        "{}",
        combined(&build_b)
    );

    assert!(!evil_store.exists());
}

#[cfg(unix)]
#[test]
fn exdev_session_note_printed_once_by_front_and_suppressed_by_quiet() {
    let tmp = TempDir::new("exdev-front");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();

    let fake_rustc = tmp.path().join("fake-rustc");
    let fake_cargo = tmp.path().join("fake-cargo");
    common::write_executable(
        &fake_rustc,
        "#!/bin/sh\nprintf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'\n",
    );
    // Simulate two parallel wrapper processes hitting EXDEV and appending to
    // $__FORGE_SESSION while emitting nothing on stderr.
    common::write_executable(
        &fake_cargo,
        "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\n\
         printf 'QUIET_ENV=%s\\n' \"${__FORGE_QUIET:-unset}\"\n\
         if [ -n \"$__FORGE_SESSION\" ] && [ -z \"$SIMULATE_NOOP\" ]; then\n\
           printf 'exdev\\t%s\\n' \"$__FORGE_STORE\" >> \"$__FORGE_SESSION\"\n\
           printf 'exdev\\t%s\\n' \"$__FORGE_STORE\" >> \"$__FORGE_SESSION\"\n\
         fi\n",
    );

    let env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
    ];

    // Front-end prints the exdev hint exactly once on stderr.
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    assert!(String::from_utf8_lossy(&build.stdout).contains("QUIET_ENV=unset"));
    let stderr = String::from_utf8_lossy(&build.stderr);
    assert_eq!(stderr.matches("different filesystems; reflinks disabled").count(), 1, "{stderr}");
    assert!(stderr.contains(&home.join("store").display().to_string()), "{stderr}");
    assert!(stderr.contains("forge store config set --project"), "{stderr}");

    // `-q` and `--quiet` suppress the note completely (without setting __FORGE_QUIET).
    for flag in ["-q", "--quiet"] {
        let quiet = run_forge(&home, &repo, &["build", flag, "--llvm"], &env);
        assert!(quiet.status.success(), "{}", combined(&quiet));
        assert!(String::from_utf8_lossy(&quiet.stdout).contains("QUIET_ENV=unset"));
        let stderr = String::from_utf8_lossy(&quiet.stderr);
        assert!(!stderr.contains("different filesystems"), "{flag}: {stderr}");
    }

    // No-op build (no exdev logged in session) emits no note.
    let noop_env = [
        ("FORGE_RUSTC", fake_rustc.to_str().unwrap()),
        ("FORGE_CARGO", fake_cargo.to_str().unwrap()),
        ("SIMULATE_NOOP", "1"),
    ];
    let noop = run_forge(&home, &repo, &["build", "--llvm"], &noop_env);
    assert!(noop.status.success(), "{}", combined(&noop));
    assert!(!String::from_utf8_lossy(&noop.stderr).contains("different filesystems"));
}

/// A unit of `len` bytes, named by `n`, as old as `age_secs`.
fn seed_sized_unit(store_root: &Path, n: u8, len: usize, age_secs: u64) -> PathBuf {
    let v2 = store_root.join("v2");
    let sha = format!("{n:02x}").repeat(32);
    let blob = v2.join("blobs").join(&sha[..2]).join(&sha);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, vec![n; len]).unwrap();
    let k1 = format!("{:02x}", n.wrapping_add(1)).repeat(32);
    let unit = v2.join("units").join(&k1[..2]).join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = unit.join("b".repeat(64));
    fs::write(
        &manifest,
        format!("forge-manifest\t2\ncrate\tdemo{n}\ncreated\t0\nms\t1\nout\t{sha}\t{len}\t0\tlibdemo{n}.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"),
    )
    .unwrap();
    let when = std::time::SystemTime::now() - std::time::Duration::from_secs(age_secs);
    fs::File::options().write(true).open(&manifest).unwrap().set_modified(when).unwrap();
    manifest
}

#[test]
fn manual_gc_uses_the_configured_max_size_unless_given_one() {
    let tmp = TempDir::new("manual-gc-max-size");
    let home = tmp.path().join("forge-home");
    let store = home.join("store");
    let set = run_forge(&home, tmp.path(), &["store", "config", "set", "--max-size", "20K"], &[]);
    assert!(set.status.success(), "{}", combined(&set));
    seed_unit(&store);
    let older = seed_sized_unit(&store, 0x22, 16_000, 4 * 3600);
    let old = seed_sized_unit(&store, 0x11, 16_000, 3 * 3600);
    let newest = seed_sized_unit(&store, 0x33, 16_000, 60);
    let gc = |args: &[&str]| {
        let out = run_forge(&home, tmp.path(), &[&["store", "gc"], args].concat(), &[]);
        assert!(out.status.success(), "{args:?}: {}", combined(&out));
    };

    // A larger `--max-size` overrides the configured 20 kB: nothing goes.
    gc(&["--max-size=100K"]);
    assert!(older.exists() && old.exists() && newest.exists());
    // Without it, `store.max_size` applies: the least recently used go.
    gc(&[]);
    assert!(!older.exists() && !old.exists() && newest.exists());
    // A smaller one overrides it the other way, in either spelling.
    gc(&["--max-size", "10K"]);
    assert!(!newest.exists());
    let bad = run_forge(&home, tmp.path(), &["store", "gc", "--max-size=lots"], &[]);
    assert_eq!(bad.status.code(), Some(2), "{}", combined(&bad));
}

/// `--older-than=AGE` is `--older-than AGE`, as `--max-size=N` is
/// `--max-size N`: the `=` spelling used to be a usage error.
#[test]
fn gc_takes_older_than_in_either_spelling() {
    let tmp = TempDir::new("gc-older-than");
    let home = tmp.path().join("forge-home");
    let store = home.join("store");
    let two_days = seed_sized_unit(&store, 0x11, 100, 2 * 86400);
    let two_hours = seed_sized_unit(&store, 0x22, 100, 2 * 3600);
    let gc = |args: &[&str]| run_forge(&home, tmp.path(), &[&["store", "gc"], args].concat(), &[]);

    // An age that is missing or not one is still the usage error.
    for bad in [&["--older-than="][..], &["--older-than=bogus"], &["--older-than=-1d"], &["--older-than"]] {
        let out = gc(bad);
        assert_eq!(out.status.code(), Some(2), "{bad:?}: {}", combined(&out));
        assert!(combined(&out).contains("usage: forge store gc"), "{bad:?}: {}", combined(&out));
        assert!(two_days.exists() && two_hours.exists(), "{bad:?} collected the store");
    }

    for (age, days_left, hours_left) in [("7d", true, true), ("1d", false, true), ("12h", false, true), ("1h", false, false)] {
        let out = gc(&[&format!("--older-than={age}")]);
        assert!(out.status.success(), "{age}: {}", combined(&out));
        assert_eq!((two_days.exists(), two_hours.exists()), (days_left, hours_left), "--older-than={age}");
    }
}

/// What an older Forge left in the legacy `v1/` directories of the store
/// (and of the C/C++ object cache) shows in `forge store status`, and a
/// plain `forge store gc` reclaims all of it but what changed in the last
/// hour, though it keeps 30 days of units.
#[test]
fn legacy_v1_directories_are_reported_and_collected() {
    let tmp = TempDir::new("legacy-v1");
    let home = tmp.path().join("forge-home");
    let write_aged = |path: &Path, len: usize, age_secs: u64| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![7; len]).unwrap();
        let when = std::time::SystemTime::now() - std::time::Duration::from_secs(age_secs);
        fs::File::options().write(true).open(path).unwrap().set_modified(when).unwrap();
    };
    let (old, fresh) = (home.join("store/v1/blobs/ab/old"), home.join("store/v1/blobs/cd/fresh"));
    write_aged(&old, 3000, 2 * 3600);
    write_aged(&fresh, 500, 0);
    #[cfg(unix)]
    let cached = home.join("native-cache/v1/units/ab/k1/k2");
    #[cfg(unix)]
    write_aged(&cached, 4000, 2 * 3600);
    let status = || {
        let out = run_forge(&home, tmp.path(), &["store", "status"], &[]);
        assert!(out.status.success(), "{}", combined(&out));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let before = status();
    let total = if cfg!(unix) { "7.5 kB" } else { "3.5 kB" };
    assert!(before.contains(&format!("legacy v1        {total} left by an older Forge")), "{before}");

    let gc = run_forge(&home, tmp.path(), &["store", "gc"], &[]);
    assert!(gc.status.success(), "{}", combined(&gc));
    assert!(!old.exists() && fresh.exists());
    #[cfg(unix)]
    assert!(!cached.exists() && !home.join("native-cache/v1").exists());
    let after = status();
    assert!(after.contains("legacy v1        500 B left by an older Forge"), "{after}");
}

/// A `rustc` and a `cargo` whose build compiled (and stored) one unit, as
/// the wrapper logs it.
#[cfg(unix)]
fn fake_toolchain(dir: &Path) -> (PathBuf, PathBuf) {
    let fake_rustc = dir.join("fake-rustc");
    let fake_cargo = dir.join("fake-cargo");
    common::write_executable(
        &fake_rustc,
        "#!/bin/sh\nprintf 'rustc 1.102.0-nightly (deadbeef)\\ncommit-hash: deadbeef\\nhost: aarch64-apple-darwin\\nrelease: 1.102.0-nightly\\n'\n",
    );
    common::write_executable(
        &fake_cargo,
        "#!/bin/sh\nif [ \"$1\" = \"-vV\" ]; then echo 'cargo 1.102.0-nightly (deadbeef)'; exit 0; fi\n\
         [ -n \"$__FORGE_SESSION\" ] && printf 'miss\\tdemo\\t16000\\t5\\tstored\\n' >> \"$__FORGE_SESSION\"\n\
         exit 0\n",
    );
    (fake_rustc, fake_cargo)
}

/// Records that the last automatic collection of the store started `at`.
#[cfg(unix)]
fn auto_gc_started(store_root: &Path, at: std::time::SystemTime) {
    fs::File::options().write(true).open(store_root.join("v2/gc.auto")).unwrap().set_modified(at).unwrap();
}

#[cfg(unix)]
fn wait_for(what: &str, done: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Returns once nothing holds the lock of `file`: a collection holds the
/// store's `gc.lock` while it removes, and an automatic one its `gc.auto`
/// to its end.
#[cfg(unix)]
fn wait_unlocked(file: &Path) {
    let lock = fs::File::options().read(true).write(true).open(file).unwrap();
    lock.lock().unwrap();
    // Not left to the close of the file: a child another test forks
    // meanwhile has it open, and so its lock, until its `exec`.
    lock.unlock().unwrap();
}

/// Waits for the collection that is removing from the store to finish.
#[cfg(unix)]
fn gc_done(store_root: &Path) {
    wait_unlocked(&store_root.join("v2/gc.lock"));
}

/// The bytes of the files under `path`. A collection may be removing them
/// meanwhile: what is gone by the time it is read counts for nothing.
#[cfg(unix)]
fn tree_bytes(path: &Path) -> u64 {
    fn unless_gone<T>(result: std::io::Result<T>) -> Option<T> {
        match result {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            result => Some(result.unwrap()),
        }
    }
    let Some(md) = unless_gone(fs::symlink_metadata(path)) else { return 0 };
    if !md.is_dir() {
        return md.len();
    }
    let Some(entries) = unless_gone(fs::read_dir(path)) else { return 0 };
    entries.filter_map(unless_gone).map(|entry| tree_bytes(&entry.path())).sum()
}

/// The bytes of the store's units and files.
#[cfg(unix)]
fn store_bytes(store_root: &Path) -> u64 {
    tree_bytes(&store_root.join("v2/units")) + tree_bytes(&store_root.join("v2/blobs"))
}

#[cfg(unix)]
#[test]
fn max_size_is_configured_and_enforced_in_the_background_after_builds() {
    let tmp = TempDir::new("max-size");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    let store = home.join("store");

    for bad in ["0", "lots", "-1G"] {
        let out = run_forge(&home, &repo, &["store", "config", "set", "--max-size", bad], &[]);
        assert_eq!(out.status.code(), Some(2), "{bad}: {}", combined(&out));
    }
    let set = run_forge(&home, &repo, &["store", "config", "set", "--max-size=20K"], &[]);
    assert!(set.status.success(), "{}", combined(&set));
    assert!(fs::read_to_string(home.join("config.toml")).unwrap().contains("max_size = \"20K\""));
    // Setting the store path keeps the limit.
    let path = run_forge(&home, &repo, &["store", "config", "set", store.to_str().unwrap()], &[]);
    assert!(path.status.success(), "{}", combined(&path));
    let config = fs::read_to_string(home.join("config.toml")).unwrap();
    assert!(config.contains("max_size = \"20K\"") && config.contains("path = "), "{config}");
    let status = run_forge(&home, &repo, &["store", "status"], &[]);
    assert!(String::from_utf8_lossy(&status.stdout).contains("max size         20.0 kB"), "{}", combined(&status));

    // 3 units of 16 kB: the two least recently used have to go.
    seed_unit(&store);
    let old = seed_sized_unit(&store, 0x11, 16_000, 3 * 3600);
    let older = seed_sized_unit(&store, 0x22, 16_000, 4 * 3600);
    let newest = seed_sized_unit(&store, 0x33, 16_000, 60);

    let (fake_rustc, fake_cargo) = fake_toolchain(tmp.path());
    let env = [("FORGE_RUSTC", fake_rustc.to_str().unwrap()), ("FORGE_CARGO", fake_cargo.to_str().unwrap())];

    // A collection (or a unit being stored) holds the lock: neither the
    // build nor its background collection waits for it.
    let lock = fs::File::options().read(true).write(true).create(true).truncate(false).open(store.join("v2/gc.lock")).unwrap();
    lock.lock().unwrap();
    let started = std::time::Instant::now();
    let auto = run_forge(&home, &repo, &["store", "gc", "--auto"], &[]);
    assert!(auto.status.success(), "{}", combined(&auto));
    let gc_auto = store.join("v2/gc.auto");
    auto_gc_started(&store, std::time::UNIX_EPOCH);
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "waited {:?} for the store's lock", started.elapsed());
    // The build's collection gives `gc.auto` a time once it has its lock,
    // which it holds to its end. Waited for here: still running when the
    // next build starts one, it would make that one leave, and leave too.
    // (The time first: with the lock of `gc.auto` taken before it starts,
    // it would leave without giving one.)
    wait_for("the collection that finds the lock held", || fs::metadata(&gc_auto).unwrap().modified().unwrap() != std::time::UNIX_EPOCH);
    wait_unlocked(&gc_auto);
    assert!(old.exists() && older.exists() && newest.exists(), "collected while the lock was held");
    lock.unlock().unwrap();

    // Once nothing holds it, the build's collection brings the store under
    // 20 kB. (Due at once, whatever time the one that left gave it.)
    auto_gc_started(&store, std::time::UNIX_EPOCH);
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    wait_for("the collection after the build", || !old.exists() && !older.exists());
    // The units go first, their files after them.
    gc_done(&store);
    assert!(newest.exists(), "the most recently used unit must stay");
    let blobs = tree_bytes(&store.join("v2/blobs"));
    assert!(blobs <= 20_000, "{blobs} bytes of files left");

    let unset = run_forge(&home, &repo, &["store", "config", "unset", "--max-size"], &[]);
    assert!(unset.status.success(), "{}", combined(&unset));
    let config = fs::read_to_string(home.join("config.toml")).unwrap();
    assert!(!config.contains("max_size") && config.contains("path = "), "{config}");
}

/// `forge build && forge test` with the store over `store.max_size`: the
/// first build's collection leaves it at 90%, so what the second command
/// stores stays, and for `AUTO_GC_INTERVAL` no build collects again, even
/// over the limit. After that, the next build does.
#[cfg(unix)]
#[test]
fn back_to_back_builds_keep_their_units_below_max_size() {
    let tmp = TempDir::new("max-size-back-to-back");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    let store = home.join("store");
    let set = run_forge(&home, &repo, &["store", "config", "set", "--max-size", "100K"], &[]);
    assert!(set.status.success(), "{}", combined(&set));
    // 12 units of 10 kB, the first the least recently used.
    let units: Vec<PathBuf> = (0..12u8).map(|n| seed_sized_unit(&store, 0x40 + n, 10_000, 3600 * (24 - u64::from(n)))).collect();
    assert!(store_bytes(&store) > 100_000);
    let (fake_rustc, fake_cargo) = fake_toolchain(tmp.path());
    let env = [("FORGE_RUSTC", fake_rustc.to_str().unwrap()), ("FORGE_CARGO", fake_cargo.to_str().unwrap())];
    let build = || {
        let out = run_forge(&home, &repo, &["build", "--llvm"], &env);
        assert!(out.status.success(), "{}", combined(&out));
    };

    // `forge build`: its collection takes the store to 90 kB, not 100.
    build();
    wait_for("the collection after `forge build`", || store_bytes(&store) <= 90_000);
    gc_done(&store);
    let kept = units.iter().position(|unit| unit.exists()).unwrap();
    assert!(units[kept..].iter().all(|unit| unit.exists()), "evicted out of LRU order");
    assert!(store_bytes(&store) > 80_000, "collected more than to 90%: {} bytes left", store_bytes(&store));

    // `forge test` right after stores a unit of 9 kB: it fits, and stays.
    let tested = seed_sized_unit(&store, 0x60, 9_000, 0);
    assert!(store_bytes(&store) <= 100_000);
    build();
    // Within the interval, no build or `gc --auto` walks or collects the
    // store, even over its limit.
    let large = seed_sized_unit(&store, 0x61, 30_000, 0);
    build();
    let auto = run_forge(&home, &repo, &["store", "gc", "--auto"], &[]);
    assert!(auto.status.success(), "{}", combined(&auto));
    assert!(units[kept..].iter().chain([&tested, &large]).all(|unit| unit.exists()));

    // Once the interval is over, the next build collects it to 90% again.
    auto_gc_started(&store, std::time::SystemTime::now() - std::time::Duration::from_secs(6 * 60));
    build();
    wait_for("the collection once the interval is over", || store_bytes(&store) <= 90_000);
    gc_done(&store);
    assert!(tested.exists() && large.exists(), "the most recently used units must stay");
}

/// The counts in `forge store status` read as singulars at one: the rustc
/// store, the remote S3 stats and the C/C++ object cache.
#[cfg(unix)]
#[test]
fn store_status_counts_at_one_read_as_singulars() {
    let tmp = TempDir::new("status-counts");
    let home = tmp.path().join("forge-home");
    let store = home.join("store");
    seed_unit(&store);
    // One hit of each kind: rustc, S3 (hit, miss, put and error), C/C++.
    fs::write(store.join("v2/stats.log"), "hit\t4096\t120\tclone\ns3-hit\t100\t5\tclone\ns3-miss\t0\t0\t\ns3-put\t200\t7\tclone\ns3-err\t0\t1\t\n").unwrap();
    let cache = home.join("native-cache/v2");
    fs::create_dir_all(&cache).unwrap();
    fs::write(cache.join("stats.log"), "hit\t8192\t230\thardlink\n").unwrap();
    let out = run_forge(&home, tmp.path(), &["store", "status"], &[]);
    assert!(out.status.success(), "{}", combined(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("1 time, 0.1 s of rustc skipped"), "{stdout}");
    assert!(stdout.contains("reused 1 time, 0.2 s of compilation skipped"), "{stdout}");
    assert!(stdout.contains("1 hit (100 B), 1 miss, 1 uploaded (200 B), 1 error"), "{stdout}");
}

/// The C/C++ object cache keeps its own `v2/gc.auto`: a build starts the
/// collection when the cache is due, even though the store is not.
#[cfg(unix)]
#[test]
fn a_build_collects_the_object_cache_when_only_it_is_due() {
    let tmp = TempDir::new("max-size-object-cache");
    let home = tmp.path().join("forge-home");
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    let set = run_forge(&home, &repo, &["store", "config", "set", "--max-size", "20K"], &[]);
    assert!(set.status.success(), "{}", combined(&set));
    let store = home.join("store");
    seed_unit(&store);
    fs::write(store.join("v2/gc.auto"), "").unwrap();
    let cache = home.join("native-cache");
    let old = seed_sized_unit(&cache, 0x11, 16_000, 3 * 3600);
    let newest = seed_sized_unit(&cache, 0x33, 16_000, 60);
    let (fake_rustc, fake_cargo) = fake_toolchain(tmp.path());
    let env = [("FORGE_RUSTC", fake_rustc.to_str().unwrap()), ("FORGE_CARGO", fake_cargo.to_str().unwrap())];
    let build = run_forge(&home, &repo, &["build", "--llvm"], &env);
    assert!(build.status.success(), "{}", combined(&build));
    wait_for("the object cache's collection", || !old.exists());
    gc_done(&cache);
    assert!(newest.exists());
}
