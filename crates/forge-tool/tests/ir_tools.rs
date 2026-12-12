//! The IR tools' command line: `forge gen` writes the module it was asked for,
//! and a count that is not a number is a usage error. An option that takes a
//! value is given once: a second `-o`, `-j`, `-n` or `--target` is a usage
//! error, as in rustc and Cargo, and writes nothing. So is an option or an
//! argument that the tool does not read, and the output `-` is stdout.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let dir = std::env::temp_dir().join(format!("forge-ir-tools-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    Dir(dir)
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

#[test]
fn gen_refuses_a_count_that_is_not_a_number() {
    let dir = dir("gen-count");
    let out = dir.0.join("out.fir");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).arg("gen").arg(&out).args(args).output().unwrap();

    // An argument that is neither the count nor --big is a usage error, and
    // writes nothing (it used to write the default 1000 functions).
    for args in [&["abc"][..], &["1O00"], &["--big", "5x"], &["18446744073709551616"]] {
        let bad = run(args);
        assert_eq!(bad.status.code(), Some(2), "gen {args:?}: {}", text(&bad));
        assert!(text(&bad).contains("usage:"), "gen {args:?}: {}", text(&bad));
        assert!(!out.exists(), "gen {args:?} wrote {}", out.display());
    }

    // A number is the count: one function each, or one diamond segment each.
    let good = run(&["3"]);
    assert!(good.status.success(), "{}", text(&good));
    assert_eq!(fs::read_to_string(&out).unwrap().matches("func @f").count(), 3);

    let good = run(&["2", "--big"]);
    assert!(good.status.success(), "{}", text(&good));
    assert_eq!(fs::read_to_string(&out).unwrap().matches("iconst.i64").count(), 2);
}

#[test]
fn an_ir_tool_option_is_given_once() {
    let dir = dir("option-once");
    let input = dir.0.join("in.fir");
    fs::write(&input, "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).args(args).output().unwrap();

    let out_o = dir.0.join("out.o");
    let other_o = dir.0.join("other.o");
    let (out_o, other_o) = (out_o.to_str().unwrap(), other_o.to_str().unwrap());
    let input = input.to_str().unwrap();
    // A second occurrence of a value option is the usage error (exit 2), and
    // the first one's output file is not written either.
    for args in [
        &["compile", input, "-o", out_o, "-o", other_o][..],
        &["compile", input, "-j", "1", "-j", "2", "-o", out_o],
        &["compile", input, "--target", "x86_64-unknown-linux-gnu", "--target=x86_64-unknown-linux-gnu", "-o", out_o],
        &["bench", input, "-n", "1", "-n", "2"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out));
        assert!(text(&out).contains("usage:"), "{args:?}: {}", text(&out));
        assert!(!dir.0.join("out.o").exists(), "{args:?} wrote out.o");
        assert!(!dir.0.join("other.o").exists(), "{args:?} wrote other.o");
    }

    // Each once still works, and -O may repeat: one setting, the last wins.
    let out = run(&["compile", input, "-o", out_o, "-O2", "-O3"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(dir.0.join("out.o").exists());
}

const FIR: &str = "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n";

/// The files in `dir`, sorted.
fn files(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    names
}

/// `-o -` is stdout, as it says: it used to write a file named `-`.
#[test]
fn the_output_dash_is_stdout() {
    let dir = dir("stdout");
    fs::write(dir.0.join("f.fir"), FIR).unwrap();
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).args(args).current_dir(&dir.0).output().unwrap();

    let file = run(&["compile", "f.fir", "-o", "f.o", "-O2"]);
    assert!(file.status.success(), "{}", text(&file));
    let object = fs::read(dir.0.join("f.o")).unwrap();
    assert!(!object.is_empty());
    let piped = run(&["compile", "f.fir", "-o", "-", "-O2"]);
    assert!(piped.status.success(), "{}", text(&piped));
    assert!(piped.stdout == object, "stdout is not the object: {} bytes, not {}", piped.stdout.len(), object.len());
    assert_eq!(files(&dir.0), ["f.fir", "f.o"], "compile -o - wrote a file");

    // `forge gen -` prints the module.
    let generated = run(&["gen", "-", "2"]);
    assert!(generated.status.success(), "{}", text(&generated));
    assert_eq!(String::from_utf8_lossy(&generated.stdout).matches("func @f").count(), 2);
    assert_eq!(files(&dir.0), ["f.fir", "f.o"], "gen - wrote a file");

    // A file named `-` is still `./-`.
    let named = run(&["compile", "f.fir", "-o", "./-", "-O2"]);
    assert!(named.status.success() && named.stdout.is_empty(), "{}", text(&named));
    assert!(fs::read(dir.0.join("-")).unwrap() == object);
}

/// The IR tools share one parser, but each refuses an option or an argument
/// that it does not read, rather than doing something else than was asked:
/// `compile f.fir out.o` wrote `f.o`, `opt f.fir -o out.opt` printed the IR
/// and wrote nothing, and `gen g.fir --verify` verified nothing.
#[test]
fn an_ir_tool_refuses_what_it_does_not_read() {
    let dir = dir("unread");
    fs::write(dir.0.join("f.fir"), FIR).unwrap();
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_forge")).args(args).current_dir(&dir.0).output().unwrap();
    let target = "--target=x86_64-unknown-linux-gnu";
    for args in [
        &["compile", "f.fir", "out.o"][..],
        &["compile", "f.fir", "-o", "out.o", "extra.o"],
        &["compile", "f.fir", "-n", "3"],
        &["compile", "f.fir", "--big"],
        &["disasm", "f.fir", "-o", "out.o"],
        &["disasm", "f.fir", "-n", "3"],
        &["disasm", "f.fir", "g.fir"],
        &["opt", "f.fir", "-o", "out.opt"],
        &["opt", "f.fir", "--verify"],
        &["opt", "f.fir", target],
        &["opt", "f.fir", "-j", "2"],
        &["opt", "f.fir", "-n", "2"],
        &["opt", "f.fir", "g.fir"],
        &["bench", "f.fir", "-o", "out.o"],
        &["bench", "f.fir", "--verify"],
        &["bench", "f.fir", "--big"],
        &["bench", "f.fir", "g.fir"],
        &["gen", "g.fir", "--verify"],
        &["gen", "g.fir", "-O2"],
        &["gen", "g.fir", "-o", "out.fir"],
        &["gen", "g.fir", target],
        &["gen", "g.fir", "-j", "2"],
        &["gen", "g.fir", "-n", "2"],
        &["gen", "g.fir", "3", "4"],
        &["gen", "g.fir", "--big", "--big"],
        &["gen", "g.fir", "3", "--big", "4"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out));
        assert!(text(&out).contains("usage:"), "{args:?}: {}", text(&out));
        assert!(out.stdout.is_empty(), "{args:?}: {}", text(&out));
        assert_eq!(files(&dir.0), ["f.fir"], "{args:?} wrote a file");
    }

    // What each one reads still works.
    let ok = |args: &[&str]| {
        let out = run(args);
        assert!(out.status.success(), "{args:?}: {}", text(&out));
        out
    };
    ok(&["compile", "f.fir", "-o", "out.o", "-O1", "--verify", target, "-j", "2"]);
    assert!(dir.0.join("out.o").is_file());
    assert!(String::from_utf8_lossy(&ok(&["opt", "f.fir", "-O2"]).stdout).contains("func @f"));
    assert!(String::from_utf8_lossy(&ok(&["bench", "f.fir", "-O2", target, "-j", "1", "-n", "1"]).stdout).contains("functions"));
    ok(&["gen", "g.fir", "3", "--big"]);
    assert_eq!(fs::read_to_string(dir.0.join("g.fir")).unwrap().matches("iconst.i64").count(), 3);
}
