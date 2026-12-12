//! The built-in C object cache, through an alias of the forge binary.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

struct Fixture {
    dir: PathBuf,
    path: String,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    /// `cc` is an alias of forge, and the compiler behind it a program that
    /// notes each run and calls the system's.
    fn new(name: &str) -> Fixture {
        Fixture::new_with_options(name, false)
    }

    fn new_without_prefix_map(name: &str) -> Fixture {
        Fixture::new_with_options(name, true)
    }

    fn new_with_options(name: &str, reject_prefix_map: bool) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-native-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (wrappers, tools) = (dir.join("cache/native-wrappers/x"), dir.join("tools"));
        for d in [&wrappers, &tools, &dir.join("src")] {
            fs::create_dir_all(d).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        symlink(env!("CARGO_BIN_EXE_forge"), wrappers.join("cc")).unwrap();
        let counter = dir.join("counter.c");
        let reject = if reject_prefix_map {
            "for (int i = 1; i < argc; i++) { if (!strncmp(argv[i], \"-ffile-prefix-map=\", 18)) return 1; }\n"
        } else {
            ""
        };
        fs::write(
            &counter,
            format!(
                "#include <stdio.h>\n#include <string.h>\n#include <unistd.h>\n\
                 int main(int argc, char **argv) {{\n\
                 {reject}\
                 const char *kind = \"other\";\n\
                 for (int i = 1; i < argc; i++) {{ if (!strcmp(argv[i], \"-E\")) kind = \"preprocess\"; if (!strcmp(argv[i], \"-c\")) kind = \"compile\"; }}\n\
                 FILE *f = fopen(\"{}\", \"a\"); fprintf(f, \"%s\\n\", kind); fclose(f);\n\
                 FILE *a = fopen(\"{}\", \"a\");\n\
                 for (int i = 1; i < argc; i++) {{ fprintf(a, \"%s%s\", i > 1 ? \" \" : \"\", argv[i]); }}\n\
                 fprintf(a, \"\\n\"); fclose(a);\n\
                 argv[0] = \"/usr/bin/cc\"; execv(argv[0], argv); return 127; }}\n",
                dir.join("runs").display(),
                dir.join("argvs").display(),
            ),
        )
        .unwrap();
        assert!(Command::new("/usr/bin/cc").arg(&counter).arg("-o").arg(dir.join("tools/cc")).status().unwrap().success());
        let path = std::env::join_paths([dir.join("cache/native-wrappers/x"), dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap();
        Fixture { path: path.into_string().unwrap(), dir }
    }

    fn cc(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        self.cc_in(&self.dir.join("src"), args, envs)
    }

    fn cc_in(&self, cwd: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        Command::new(self.dir.join("cache/native-wrappers/x/cc"))
            .args(args)
            .current_dir(cwd)
            .env("PATH", &self.path)
            .env("PWD", cwd)
            .env("__FORGE_NATIVE_STORE", self.dir.join("native-cache"))
            .env("__FORGE_SESSION", self.dir.join("session"))
            .env_remove("OUT_DIR")
            .env_remove("__FORGE_WORKSPACE_ROOT")
            .envs(envs.iter().copied())
            .output()
            .unwrap()
    }

    fn argvs(&self) -> String {
        fs::read_to_string(self.dir.join("argvs")).unwrap_or_default()
    }

    fn compilations(&self) -> usize {
        fs::read_to_string(self.dir.join("runs")).unwrap_or_default().lines().filter(|l| *l == "compile").count()
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.dir.join("src").join(name), text).unwrap();
    }

    /// A target directory, and the `OUT_DIR` of a build script in it.
    fn out(&self, worktree: &str) -> PathBuf {
        let target = self.dir.join(worktree).join("target");
        let out = target.join("debug/build/lib-0123/out");
        fs::create_dir_all(&out).unwrap();
        fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
        out
    }
}

#[test]
fn a_second_output_directory_reuses_the_object() {
    let f = Fixture::new("reuse");
    f.write("value.h", "#define VALUE 1\n");
    f.write("a.c", "#include \"value.h\"\n#include \"gen.h\"\n#warning careful\nint answer(void) { return VALUE + GEN; }\n");
    let build = |worktree: &str, flags: &[&str]| {
        let out = f.out(worktree);
        if !out.join("gen.h").exists() {
            fs::write(out.join("gen.h"), "#define GEN 2\n").unwrap();
        }
        let (include, object) = (format!("-I{}", out.display()), out.join("a.o"));
        let _ = fs::remove_file(&object);
        let result = f.cc(&[flags, &[&include, "-c", "-o", object.to_str().unwrap(), "a.c"]].concat(), &[("OUT_DIR", &out)]);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        (fs::read(object).unwrap(), result.stderr)
    };
    for (n, flags) in [&["-O1"][..], &["-O1", "-g"]].into_iter().enumerate() {
        let first = build("one", flags);
        assert_eq!(f.compilations(), n + 1);
        assert!(String::from_utf8_lossy(&first.1).contains("careful"));
        // The second directory has the same object and the same warnings
        // without running the compiler.
        assert_eq!(build("two", flags), first);
        assert_eq!(f.compilations(), n + 1);
    }
    // Other options, another header, and a header that appears.
    build("two", &["-O2"]);
    assert_eq!(f.compilations(), 3);
    f.write("value.h", "#define VALUE 10\n");
    let changed = build("two", &["-O1"]);
    assert_eq!(f.compilations(), 4);
    assert_eq!(build("one", &["-O1"]), changed);
    assert_eq!(f.compilations(), 4);
    fs::write(f.out("one").join("gen.h"), "#define GEN 3\n").unwrap();
    assert_ne!(build("one", &["-O1"]).0, changed.0);
    assert_eq!(f.compilations(), 5);
    f.write("optional.c", "#if __has_include(\"later.h\")\n#include \"later.h\"\n#else\nint x = 1;\n#endif\n");
    let optional = || {
        assert!(f.cc(&["-c", "optional.c", "-o", "optional.o"], &[]).status.success());
        fs::read(f.dir.join("src/optional.o")).unwrap()
    };
    let before = optional();
    f.write("later.h", "int x = 2;\n");
    assert_ne!(optional(), before);
}

#[test]
fn target_dir_debug_paths_are_remapped_and_shared_across_worktrees() {
    let f = Fixture::new("remapped-paths");
    f.write("a.c", "#include \"gen.h\"\n");
    let build = |worktree: &str| {
        let out = f.out(worktree);
        fs::write(
            out.join("gen.h"),
            "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { int y = x * 2; return y; }\n",
        )
        .unwrap();
        let object = out.join("a.o");
        let include = format!("-I{}", out.display());
        assert!(f.cc(&["-g", &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
        fs::read(object).unwrap()
    };
    let one = build("one");
    let two = build("two");
    // `-ffile-prefix-map=<target_dir>/=/forge-target/` removes the target directory
    // from DWARF and `__FILE__` so both worktrees produce and reuse the same relocatable object.
    assert_eq!(one, two);
    assert_eq!(f.compilations(), 1);
    for worktree in ["one", "two"] {
        let needle = f.dir.join(worktree);
        let needle = needle.to_str().unwrap().as_bytes();
        assert!(!one.windows(needle.len()).any(|w| w == needle), "target_dir leaked for {worktree}");
    }
    assert!(one.windows(b"/forge-target/".len()).any(|w| w == b"/forge-target/"));

    // Sibling directories such as `<target_dir>-other` must NOT be remapped.
    let out = f.out("one");
    let sibling = f.dir.join("one/target-other");
    fs::create_dir_all(&sibling).unwrap();
    fs::write(sibling.join("sib.h"), "const char *sib_file(void) { return __FILE__; }\n").unwrap();
    f.write("sib.c", "#include \"sib.h\"\n");
    let sib_obj = out.join("sib.o");
    let sib_inc = format!("-I{}", sibling.display());
    assert!(f.cc(&["-g", &sib_inc, "-c", "sib.c", "-o", sib_obj.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
    let sib_bytes = fs::read(&sib_obj).unwrap();
    assert!(!sib_bytes.windows(b"/forge-target-other".len()).any(|w| w == b"/forge-target-other"));
    let sib_needle = sibling.to_str().unwrap().as_bytes();
    assert!(sib_bytes.windows(sib_needle.len()).any(|w| w == sib_needle));
}

#[test]
fn an_object_with_a_path_stays_where_the_path_is_right() {
    let f = Fixture::new("paths");
    let build = |worktree: &str, flag: &str| {
        let ws = f.dir.join(worktree);
        let src = ws.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.c"), "#include \"gen.h\"\n").unwrap();
        fs::write(src.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let out = f.out(worktree);
        let object = out.join("a.o");
        let res = f.cc_in(
            &src,
            &[flag, "-c", "a.c", "-o", object.to_str().unwrap()],
            &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)],
        );
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        fs::read(object).unwrap()
    };
    // Workspace C files keep their real paths (never remapped to /forge-workspace)
    // and stay non-shared when debug info embeds the workspace path.
    let one = build("one", "-g");
    let two = build("two", "-g");
    assert_eq!(f.compilations(), 2);
    let one_needle = f.dir.join("one");
    let one_needle = one_needle.to_str().unwrap().as_bytes();
    let two_needle = f.dir.join("two");
    let two_needle = two_needle.to_str().unwrap().as_bytes();
    assert!(one.windows(one_needle.len()).any(|w| w == one_needle));
    assert!(two.windows(two_needle.len()).any(|w| w == two_needle));
    assert!(!one.windows(b"/forge-workspace".len()).any(|w| w == b"/forge-workspace"));
    assert!(!two.windows(one_needle.len()).any(|w| w == one_needle));
    build("two", "-g");
    assert_eq!(f.compilations(), 2);
    build("one", "-g0");
    build("two", "-g0");
    assert_eq!(f.compilations(), 3);
}

#[test]
fn compiler_without_file_prefix_map_falls_back_without_leaking_paths() {
    let f = Fixture::new_without_prefix_map("no-prefix-map");
    f.write("a.c", "#include \"gen.h\"\n");
    let build = |worktree: &str, flag: &str| {
        let out = f.out(worktree);
        fs::write(out.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let object = out.join("a.o");
        let include = format!("-I{}", out.display());
        let res = f.cc(&[flag, &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]);
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        fs::read(object).unwrap()
    };
    // Without `-ffile-prefix-map`, debug info for a header in `OUT_DIR` keeps its
    // real worktree path and must not be reused across worktrees.
    build("one", "-g");
    let two = build("two", "-g");
    assert_eq!(f.compilations(), 2);
    let needle = f.dir.join("one");
    let needle = needle.to_str().unwrap().as_bytes();
    assert!(!two.windows(needle.len()).any(|w| w == needle));
    build("two", "-g");
    assert_eq!(f.compilations(), 2);
    build("one", "-g0");
    build("two", "-g0");
    assert_eq!(f.compilations(), 3);
}

#[test]
fn passthrough_and_coverage_compiles_are_not_remapped() {
    let f = Fixture::new("no-remap-passthrough-coverage");
    f.write("a.c", "#include \"gen.h\"\n");
    let ws = f.dir.join("one");
    let out = f.out("one");
    fs::write(
        out.join("gen.h"),
        "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { int y = x * 2; return y; }\n",
    )
    .unwrap();
    let include = format!("-I{}", out.display());
    let needle = f.dir.join("one");
    let needle = needle.to_str().unwrap().as_bytes();

    // Pass-through compile (`-fsanitize=address`): goes to compiler unchanged, no prefix map.
    let asan_obj = out.join("asan.o");
    let res = f.cc(
        &["-g", "-fsanitize=address", &include, "-c", "a.c", "-o", asan_obj.to_str().unwrap()],
        &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)],
    );
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    let asan_bytes = fs::read(&asan_obj).unwrap();
    assert!(asan_bytes.windows(needle.len()).any(|w| w == needle), "expected real path in asan object");
    assert!(!asan_bytes.windows(b"/forge-target".len()).any(|w| w == b"/forge-target"));
    assert!(!asan_bytes.windows(b"/forge-workspace".len()).any(|w| w == b"/forge-workspace"));

    // Coverage compiles (`--coverage`, plus `-fprofile-instr-generate -fcoverage-mapping`
    // when supported by the system compiler): no prefix map.
    let mut expected_compiles = 1;
    let mut cov_cases: Vec<(&str, Vec<&str>)> = vec![("cov-gcov.o", vec!["--coverage"])];
    if Command::new("/usr/bin/cc")
        .args(["-fprofile-instr-generate", "-fcoverage-mapping", "-E", "-x", "c", "/dev/null"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        cov_cases.push(("cov-llvm.o", vec!["-fprofile-instr-generate", "-fcoverage-mapping"]));
    }
    for (obj_name, flags) in cov_cases {
        let cov_obj = out.join(obj_name);
        let mut args = vec!["-g"];
        args.extend(flags);
        args.extend([include.as_str(), "-c", "a.c", "-o", cov_obj.to_str().unwrap()]);
        let res = f.cc(&args, &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)]);
        assert!(res.status.success(), "{obj_name}: {}", String::from_utf8_lossy(&res.stderr));
        let cov_bytes = fs::read(&cov_obj).unwrap();
        assert!(cov_bytes.windows(needle.len()).any(|w| w == needle), "expected real path in {obj_name}");
        assert!(!cov_bytes.windows(b"/forge-target".len()).any(|w| w == b"/forge-target"));
        assert!(!cov_bytes.windows(b"/forge-workspace".len()).any(|w| w == b"/forge-workspace"));
        expected_compiles += 1;
    }

    // None of the pass-through/coverage invocations should have passed `-ffile-prefix-map=`.
    let argvs = f.argvs();
    assert!(!argvs.contains("-ffile-prefix-map="), "unexpected prefix map in argvs:\n{argvs}");
    assert_eq!(f.compilations(), expected_compiles);
}

#[test]
fn failures_and_other_commands_are_the_compiler_s() {
    let f = Fixture::new("failures");
    f.write("bad.c", "int f(void) { return missing; }\n");
    for runs in 1..=2 {
        let out = f.cc(&["-c", "bad.c", "-o", "bad.o"], &[]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("missing"));
        assert_eq!(f.compilations(), runs);
    }
    f.write("main.c", "int main(void) { return 7; }\n");
    for runs in 3..=4 {
        // A dependency file without its name is not understood.
        assert!(f.cc(&["-MD", "-c", "main.c", "-o", "main.o"], &[]).status.success());
        assert!(f.dir.join("src/main.d").exists());
        assert_eq!(f.compilations(), runs);
    }
    assert!(f.cc(&["main.o", "-o", "main"], &[]).status.success());
    assert_eq!(Command::new(f.dir.join("src/main")).status().unwrap().code(), Some(7));
    assert_eq!(f.cc(&["-c", "absent.c", "-o", "absent.o"], &[]).status.code(), Some(1));
    // A hit still writes the dependency file that was asked for.
    for _ in 0..2 {
        let _ = fs::remove_file(f.dir.join("src/x.d"));
        assert!(f.cc(&["-MD", "-MT", "x.o", "-MF", "x.d", "-c", "main.c", "-o", "x.o"], &[]).status.success());
        assert!(fs::read_to_string(f.dir.join("src/x.d")).unwrap().contains("main.c"));
    }
    assert_eq!(f.compilations(), 6, "the missing file and one of the two");
    // Without the front-end's variable the alias is only the compiler.
    let plain = || f.cc(&["-c", "main.c", "-o", "y.o"], &[("__FORGE_NATIVE_STORE", Path::new(""))]).status.success();
    assert!(plain() && plain());
    assert_eq!(f.compilations(), 8);
}

#[test]
fn a_damaged_entry_is_compiled_again() {
    let f = Fixture::new("damaged");
    f.write("a.c", "int a(void) { return 1; }\n");
    let build = || {
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
        fs::read(f.dir.join("src/a.o")).unwrap()
    };
    let first = build();
    for shard in fs::read_dir(f.dir.join("native-cache/v2/blobs")).unwrap() {
        for blob in fs::read_dir(shard.unwrap().path()).unwrap() {
            fs::write(blob.unwrap().path(), "damaged").unwrap();
        }
    }
    assert_eq!(build(), first);
    assert_eq!(f.compilations(), 2);
    assert_eq!(build(), first);
    assert_eq!(f.compilations(), 2);
}

#[test]
fn a_compilation_without_an_object_stores_nothing() {
    let f = Fixture::new("syntax-only");
    f.write("a.c", "int a(void) { return 1; }\n");
    fs::write(f.dir.join("src/a.o"), "stale").unwrap();
    for runs in 1..=2 {
        assert!(f.cc(&["-fsyntax-only", "-c", "a.c", "-o", "a.o"], &[]).status.success());
        assert_eq!(f.compilations(), runs);
        assert_eq!(fs::read(f.dir.join("src/a.o")).unwrap(), b"stale");
    }
    // The stale file is not taken for the object.
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/a.o")).unwrap(), b"stale");
}

#[test]
fn sources_that_name_the_clock_are_compiled_each_time() {
    let f = Fixture::new("clock");
    f.write("stamp.h", "#define STAMP __DATE__ \" \" __TIME__\n");
    f.write("a.c", "#include \"stamp.h\"\nconst char *a = STAMP;\n");
    f.write("b.c", "const char *b = STAMP;\n");
    let builds = [&["-c", "a.c", "-o", "a.o"][..], &["-DSTAMP=__TIME__", "-c", "b.c", "-o", "b.o"]];
    for (n, args) in builds.iter().flat_map(|args| [args, args]).enumerate() {
        assert!(f.cc(args, &[]).status.success());
        assert_eq!(f.compilations(), n + 1);
    }
}

#[test]
fn store_commands_include_the_objects() {
    let f = Fixture::new("store");
    f.write("a.c", "int a(void) { return 1; }\n");
    for _ in 0..2 {
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    }
    assert_eq!(f.compilations(), 1);
    let store = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).arg("store").args(args).env("FORGE_HOME", &f.dir).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines().find(|l| l.contains("C/C++ objects")).unwrap_or_else(|| panic!("{text}")).to_string()
    };
    let status = store(&["status"]);
    assert!(status.starts_with("C/C++ objects    1 (") && status.contains("reused 1 time,"), "{status}");
    let gc = store(&["gc", "--all"]);
    assert!(gc.starts_with("removed 1 C/C++ objects") && gc.contains("; 0 left"), "{gc}");
    assert!(store(&["status"]).starts_with("C/C++ objects    0 ("));
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 2);
}
