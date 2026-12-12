//! `forge du` counts each inode once, like `du` does across its arguments.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

/// A scratch directory, removed when the test ends, pass or fail.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("forge-du-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir.canonicalize().unwrap())
    }

    fn dir(&self, rel: &str) -> PathBuf {
        let p = self.0.join(rel);
        fs::create_dir_all(&p).unwrap();
        p
    }

    /// One report line per operand, in order: what follows `<dir>: `.
    fn du(&self, dirs: &[&Path]) -> Vec<String> {
        let out = Command::new(FORGE)
            .arg("du")
            .args(dirs)
            .env("FORGE_HOME", self.0.join("forge-home"))
            .env("FORGE_STORE", self.0.join("forge-store"))
            .output()
            .unwrap();
        assert!(out.status.success(), "forge du failed: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let lines: Vec<&str> = stdout.lines().filter(|l| !l.starts_with(' ')).collect();
        assert_eq!(lines.len(), dirs.len(), "{stdout}");
        dirs.iter()
            .zip(lines)
            .map(|(dir, line)| {
                let prefix = format!("{}: ", dir.display());
                line.strip_prefix(&prefix).unwrap_or_else(|| panic!("no line for {} in {stdout}", dir.display())).to_owned()
            })
            .collect()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `(allocated, shared, exclusive)` as printed in a report line.
fn sizes(report: &str) -> (&str, &str, &str) {
    let (allocated, rest) = report.split_once(" allocated across files, ").unwrap_or_else(|| panic!("{report}"));
    let (shared, rest) = rest.split_once(" shared with clones, ").unwrap_or_else(|| panic!("{report}"));
    let exclusive = rest.strip_suffix(" exclusive to individual files").unwrap_or_else(|| panic!("{report}"));
    (allocated, shared, exclusive)
}

const NOTHING: (&str, &str, &str) = ("0 B", "0 B", "0 B");

/// A file hard-linked into two operands is one file on disk: `du` counts it once in the whole
/// invocation (`du -c a b`), and so must `forge du`. The first operand owns it, but deleting that
/// directory would free nothing while the other link remains, so its blocks are shared there.
#[test]
fn a_hard_link_is_counted_once_across_directory_arguments() {
    let tmp = TempDir::new("hardlink");
    let (a, b) = (tmp.dir("a"), tmp.dir("b"));
    fs::write(a.join("file"), vec![7u8; 128 * 1024]).unwrap();
    fs::hard_link(a.join("file"), b.join("file")).unwrap();

    let reports = tmp.du(&[&a, &b]);
    let (allocated, shared, exclusive) = sizes(&reports[0]);
    assert_ne!(allocated, "0 B", "{reports:?}");
    assert_eq!((shared, exclusive), (allocated, "0 B"), "{reports:?}");
    // The second operand only has the link: nothing allocated, nothing exclusive.
    assert_eq!(sizes(&reports[1]), NOTHING, "{reports:?}");
}

/// The same directory named twice is reported once: the second operand finds every file
/// already counted.
#[test]
fn a_repeated_directory_argument_is_counted_once() {
    let tmp = TempDir::new("repeat");
    let a = tmp.dir("a");
    fs::write(a.join("file"), vec![8u8; 128 * 1024]).unwrap();

    let reports = tmp.du(&[&a, &a]);
    assert_eq!(reports[0], tmp.du(&[&a])[0]);
    let (allocated, _, exclusive) = sizes(&reports[0]);
    assert_ne!(allocated, "0 B", "{reports:?}");
    assert_eq!(exclusive, allocated, "{reports:?}");
    assert_eq!(sizes(&reports[1]), NOTHING, "{reports:?}");
}

/// A directory nested in another operand shares its files with it: whichever operand comes
/// first counts them, and the other leaves them out.
#[test]
fn a_nested_directory_argument_is_not_counted_twice() {
    let tmp = TempDir::new("nested");
    let (outer, inner) = (tmp.dir("outer"), tmp.dir("outer/inner"));
    fs::write(outer.join("top"), vec![9u8; 64 * 1024]).unwrap();
    fs::write(inner.join("deep"), vec![10u8; 1024 * 1024]).unwrap();
    let alone = |dir: &Path| tmp.du(&[dir]).remove(0);
    let (outer_alone, inner_alone) = (alone(&outer), alone(&inner));

    // Outer first: it holds both files, and the inner directory has nothing left.
    let reports = tmp.du(&[&outer, &inner]);
    assert_eq!(reports[0], outer_alone, "{reports:?}");
    assert_eq!(sizes(&reports[1]), NOTHING, "{reports:?}");

    // Inner first: it keeps its own file, and the outer one counts only `top`.
    let reports = tmp.du(&[&inner, &outer]);
    assert_eq!(reports[0], inner_alone, "{reports:?}");
    let (allocated, _, _) = sizes(&reports[1]);
    assert_ne!(allocated, "0 B", "{reports:?}");
    assert_ne!(allocated, sizes(&outer_alone).0, "{reports:?}");
}
