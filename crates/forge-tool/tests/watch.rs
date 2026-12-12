//! `forge watch`, driven like a user does: files change, the commands run
//! again, Ctrl-C stops everything.
#![cfg(unix)]

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct Project(PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A running `forge watch`, with what it wrote so far.
struct Watch {
    child: Child,
    stderr: Arc<Mutex<String>>,
}

/// Waits until `ready` says so.
#[track_caller]
fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

impl Project {
    fn new(name: &str) -> Project {
        let dir = std::env::temp_dir().join(format!("forge-watch-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let project = Project(dir.canonicalize().unwrap());
        project.write("Cargo.toml", "[package]\nname = \"watched\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
        project.write("src/lib.rs", "pub fn one() -> u32 { 1 }\n");
        project
    }

    fn write(&self, file: &str, text: &str) {
        let path = self.0.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn log(&self) -> String {
        fs::read_to_string(self.0.join("log")).unwrap_or_default()
    }

    fn forge(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p)) && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(&self.0).env("FORGE_HOME", self.0.join("home")).env("NO_COLOR", "1");
        cmd
    }

    fn watch(&self, args: &[&str]) -> Watch {
        let mut child = self.forge().arg("watch").args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let stderr = Arc::new(Mutex::new(String::new()));
        let (mut pipe, seen) = (child.stderr.take().unwrap(), stderr.clone());
        std::thread::spawn(move || {
            let mut buffer = [0u8; 4096];
            while let Ok(n @ 1..) = pipe.read(&mut buffer) {
                seen.lock().unwrap().push_str(&String::from_utf8_lossy(&buffer[..n]));
            }
        });
        Watch { child, stderr }
    }
}

impl Watch {
    fn stderr(&self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    #[track_caller]
    fn wait_for(&self, text: &str) {
        wait_for(&format!("`{text}` in:\n{}", self.stderr()), || self.stderr().contains(text));
    }

    /// The exit code, and everything it wrote.
    #[track_caller]
    fn finish(mut self) -> (Option<i32>, String, String) {
        let deadline = Instant::now() + Duration::from_secs(60);
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                panic!("forge watch did not end:\n{}", self.stderr());
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let mut stdout = String::new();
        self.child.stdout.take().unwrap().read_to_string(&mut stdout).unwrap();
        // The reader thread sees the end of the pipe a moment later.
        std::thread::sleep(Duration::from_millis(50));
        (status.code(), stdout, self.stderr())
    }

    fn signal(&self, signal: &str) {
        assert!(Command::new("kill").args([signal, &self.child.id().to_string()]).status().unwrap().success());
    }
}

impl Drop for Watch {
    /// After a failed assertion too: an interrupt first, so that forge
    /// stops what it started.
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            let _ = Command::new("kill").args(["-INT", &self.child.id().to_string()]).status();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && matches!(self.child.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn alive(pid: &str) -> bool {
    Command::new("kill").args(["-0", pid]).stderr(Stdio::null()).status().unwrap().success()
}

/// One change, several files: the chain runs once, in order.
fn runs_once_after_a_change(project: &Project, extra: &[&str], notifier: &str) {
    let mut args = vec!["--once", "--postpone", "--debounce-ms", "200", "-s", "echo one >> log", "-s", "echo two >> log"];
    args.extend(extra);
    let watch = project.watch(&args);
    watch.wait_for("waiting for a change");
    assert!(watch.stderr().contains(notifier), "{}", watch.stderr());
    assert_eq!(project.log(), "");
    project.write("src/lib.rs", "pub fn one() -> u32 { 11 }\n");
    std::thread::sleep(Duration::from_millis(40));
    project.write("src/new/mod.rs", "pub fn two() -> u32 { 2 }\n");
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(project.log(), "one\ntwo\n", "{stderr}");
    assert!(stderr.contains("changed src/lib.rs, src/new/mod.rs"), "{stderr}");
    assert!(stderr.contains("[1/2] echo one >> log") && stderr.contains("[2/2] echo two >> log") && stderr.contains("forge watch: ok in "), "{stderr}");
}

#[test]
fn a_change_runs_the_chain_once() {
    let native = if cfg!(target_os = "macos") {
        "fsevents"
    } else if cfg!(target_os = "linux") {
        "inotify"
    } else {
        "polling"
    };
    runs_once_after_a_change(&Project::new("once"), &[], native);
}

#[test]
fn polling_sees_changes_too() {
    runs_once_after_a_change(&Project::new("poll"), &["--poll"], "polling");
}

#[test]
fn the_chain_stops_at_the_first_failure() {
    let project = Project::new("fail");
    let (code, _, stderr) = project.watch(&["--once", "-s", "echo one >> log", "-s", "echo two >> log; exit 3", "-s", "echo three >> log"]).finish();
    assert_eq!(code, Some(3), "{stderr}");
    assert_eq!(project.log(), "one\ntwo\n");
    assert!(stderr.contains("failed in ") && stderr.contains("`echo two >> log; exit 3` exited with 3"), "{stderr}");
}

/// `-x` and what follows `--` are forge commands, run by this forge.
#[test]
fn commands_run_through_forge() {
    let project = Project::new("forge");
    let (code, stdout, stderr) = project.watch(&["--once", "-x", "--version", "--", "--version", "--verbose"]).finish();
    assert_eq!(code, Some(0), "{stderr}");
    // Forge's version, then cargo's, each time.
    assert_eq!(stdout.lines().filter(|line| line.starts_with("forge ")).count(), 2, "{stdout}");
    assert_eq!(stdout.matches("cargo ").count(), 2, "{stdout}");
    assert!(stdout.contains("release: "), "{stdout}");
    assert!(stderr.contains("[1/2] forge --version") && stderr.contains("[2/2] forge --version --verbose"), "{stderr}");

    // The default is `forge check`.
    let (code, _, stderr) = project.watch(&["--once", "--no-vcs-ignores"]).finish();
    assert!(stderr.contains("to run `forge check`"), "{stderr}");
    assert_eq!(code, Some(0), "{stderr}");
    assert!(project.0.join("target").is_dir());
}

#[test]
fn ignored_files_start_nothing() {
    let project = Project::new("ignore");
    project.write(".gitignore", "/generated\n");
    let mut watch = project.watch(&["--once", "--postpone", "--debounce-ms", "50", "-i", "*.snap", "-s", "echo ran >> log"]);
    watch.wait_for("waiting for a change");
    for file in ["target/debug/out", "target/CACHEDIR.TAG", ".git/index", "tests/a.snap", "generated/code.rs", "src/lib.rs~", "src/.lib.rs.swp"] {
        project.write(file, "x");
    }
    std::thread::sleep(Duration::from_millis(1500));
    assert!(watch.child.try_wait().unwrap().is_none(), "{}", watch.stderr());
    assert_eq!(project.log(), "");
    project.write("src/lib.rs", "pub fn one() -> u32 { 111 }\n");
    let (code, _, stderr) = watch.finish();
    assert_eq!((code, project.log().as_str()), (Some(0), "ran\n"), "{stderr}");
    assert!(stderr.contains("changed src/lib.rs\n"), "{stderr}");
}

/// A watched file, and nothing else in its directory.
#[test]
fn a_single_file_can_be_watched() {
    let project = Project::new("file");
    let mut watch = project.watch(&["--once", "--postpone", "--debounce-ms", "50", "-w", "Cargo.toml", "-s", "echo ran >> log"]);
    watch.wait_for("waiting for a change");
    project.write("src/lib.rs", "pub fn one() -> u32 { 5 }\n");
    std::thread::sleep(Duration::from_millis(1000));
    assert!(watch.child.try_wait().unwrap().is_none(), "{}", watch.stderr());
    project.write("Cargo.toml", "[package]\nname = \"watched\"\nversion = \"0.2.0\"\nedition = \"2021\"\n");
    let (code, _, stderr) = watch.finish();
    assert_eq!((code, project.log().as_str()), (Some(0), "ran\n"), "{stderr}");
    assert!(stderr.contains("changed Cargo.toml"), "{stderr}");
}

/// An edit stops the running command, with what it started, and runs it
/// again; so does Ctrl-C, without the "again".
#[test]
fn a_change_restarts_and_an_interrupt_stops() {
    let project = Project::new("restart");
    // (The command writes in the watched tree: without `-i`, it would start itself again.)
    let watch = project.watch(&["--debounce-ms", "50", "--clear", "-i", "/log", "-s", "echo $$ >> log; sleep 300 & echo $! >> log; wait"]);
    wait_for("the first run", || project.log().lines().count() == 2);
    project.write("src/lib.rs", "pub fn one() -> u32 { 2 }\n");
    wait_for("the second run", || project.log().lines().count() == 4);
    watch.wait_for("changed src/lib.rs: restarting");
    assert!(watch.stderr().contains("\x1b[2J"), "--clear clears the screen");
    let log = project.log();
    let pids: Vec<&str> = log.lines().collect();
    wait_for("the first run to be gone", || !alive(pids[0]) && !alive(pids[1]));
    assert!(alive(pids[2]) && alive(pids[3]));

    watch.signal("-INT");
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(130), "{stderr}");
    wait_for("the second run to be gone", || !alive(pids[2]) && !alive(pids[3]));
}

/// A second interrupt ends the run at once: the first one only asked the
/// command to stop, and one that ignores SIGTERM would outlive it.
#[test]
fn a_second_interrupt_ends_the_command() {
    let project = Project::new("second");
    // (The command and what it started ignore SIGTERM.)
    let watch = project.watch(&["-i", "/log", "-s", "trap '' TERM; echo $$ >> log; sleep 300 & echo $! >> log; wait"]);
    wait_for("the first run", || project.log().lines().count() == 2);
    let pids: Vec<String> = project.log().lines().map(str::to_owned).collect();
    watch.signal("-INT");
    std::thread::sleep(Duration::from_millis(300));
    watch.signal("-INT");
    // (Before `finish`, which reads the output to its end: what is left
    // would keep it open until `sleep` ends.)
    wait_for("the command to be gone", || pids.iter().all(|pid| !alive(pid)));
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(130), "{stderr}");
}

/// What a command writes while it is being stopped is part of the same
/// restart: the next run starts once, on the tree as it is then.
#[test]
fn changes_made_while_stopping_do_not_restart_twice() {
    let project = Project::new("teardown");
    let watch = project.watch(&["--debounce-ms", "100", "-i", "/log", "-s", "trap 'echo late >> src/late.rs; exit 0' TERM; echo run >> log; sleep 300 & wait"]);
    wait_for("the first run", || project.log().lines().count() == 1);
    project.write("src/lib.rs", "pub fn one() -> u32 { 3 }\n");
    wait_for("the second run", || project.log().lines().count() == 2);
    // Long enough for a second restart, if one was coming.
    std::thread::sleep(Duration::from_millis(2500));
    let stderr = watch.stderr();
    assert_eq!(project.log().lines().count(), 2, "{stderr}");
    assert_eq!(stderr.matches("changed ").count(), 1, "{stderr}");
    assert!(stderr.contains("changed src/late.rs, src/lib.rs: restarting"), "{stderr}");
    assert_eq!(fs::read_to_string(project.0.join("src/late.rs")).unwrap(), "late\n");

    watch.signal("-INT");
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(130), "{stderr}");
}

/// A command that ends leaves nothing running behind it.
#[test]
fn a_step_that_ends_takes_its_children_with_it() {
    let project = Project::new("left");
    // (Without an init to reap it, what was killed is a zombie.)
    let seen = "pid=$(cat log); if kill -0 $pid 2> /dev/null && ! grep -q ') Z ' /proc/$pid/stat 2> /dev/null; then echo running; else echo gone; fi > seen";
    let (code, _, stderr) = project.watch(&["--once", "-s", "sleep 300 & echo $! > log", "-s", seen]).finish();
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(fs::read_to_string(project.0.join("seen")).unwrap(), "gone\n", "{stderr}");
}

/// A signal that stops a running command keeps its number in the exit
/// code, as it does when nothing runs.
#[test]
fn a_busy_watch_ends_on_sigterm_with_its_number() {
    let project = Project::new("busy-term");
    let watch = project.watch(&["-i", "/log", "-s", "echo run >> log; sleep 300 & wait"]);
    wait_for("the first run", || project.log().lines().count() >= 1);
    watch.signal("-TERM");
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(128 + 15), "{stderr}");
}

/// With nothing running, an interrupt is the default one.
#[test]
fn an_idle_watch_ends_on_sigterm() {
    let project = Project::new("idle");
    let watch = project.watch(&["--postpone", "-s", "true"]);
    watch.wait_for("waiting for a change");
    watch.signal("-TERM");
    let (code, _, stderr) = watch.finish();
    assert_eq!(code, Some(128 + 15), "{stderr}");
}

#[test]
fn bad_options_are_refused() {
    let project = Project::new("usage");
    let run = |args: &[&str]| {
        let out = project.forge().arg("watch").args(args).output().unwrap();
        (out.status.code(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let (code, stdout, _) = run(&["--help"]);
    assert!(code == Some(0) && stdout.contains("usage: forge watch") && stdout.contains("--debounce-ms"), "{stdout}");
    for bad in [&["--frobnicate"][..], &["-x"], &["--debounce-ms", "soon"], &["-x", "test 'unbalanced"]] {
        let (code, _, stderr) = run(bad);
        assert!(code == Some(2) && stderr.starts_with("forge watch: "), "{bad:?}: {stderr}");
    }
    let (code, _, stderr) = run(&["--once", "-w", "no/such/dir"]);
    assert!(code == Some(1) && stderr.contains("cannot watch no/such/dir"), "{stderr}");
    assert!(!Path::new(&project.0).join("log").exists());
}
