//! `forge docker`: container builds that compile the dependencies once.
//!
//! ```text
//! forge docker init      # Dockerfile + .dockerignore for this project
//! forge docker build     # docker build, with BuildKit
//! ```
//!
//! In the image, `forge` compiles with its own backend: the Dockerfile builds
//! `forge` and the plugin (`librustc_codegen_forge.so`, for the image's
//! `aarch64` or `x86_64` glibc Linux host), `forge setup` installs both, and
//! `cook` and `forge build` use them. `forge docker init --llvm` writes a
//! Dockerfile that builds `forge` alone and compiles with LLVM instead.
//!
//! The generated Dockerfile splits the build the way `cargo-chef` does:
//!
//! * `forge docker prepare` reduces the workspace to a **recipe**: the
//!   manifests, the lockfile, `.cargo/config.toml`, `rust-toolchain.toml`,
//!   and where each target's source file is. Never what a source file
//!   contains: editing `src/main.rs` gives the same recipe, byte for byte,
//!   so Docker keeps the layer below.
//! * `forge docker cook` rebuilds the workspace from the recipe with empty
//!   sources and builds it: every dependency is compiled into `target/` (a
//!   Docker layer) and the Forge store (a BuildKit cache mount). It then
//!   removes the stubs and what was compiled from them, so the real build
//!   that follows `COPY . .` compiles the workspace's own crates, and only
//!   those, whatever the modification times of the copied files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_json::{Map, Value};

/// Bumped when the recipe's meaning changes.
const RECIPE_VERSION: u64 = 1;

/// The nightly the Forge plugin is built with (from the workspace's
/// `rust-toolchain.toml`).
fn forge_toolchain() -> &'static str {
    include_str!("../../../rust-toolchain.toml")
        .lines()
        .find_map(|l| l.trim().strip_prefix("channel"))
        .and_then(|rest| rest.split('"').nth(1))
        .unwrap_or("nightly")
}

const USAGE: &str = "usage:\n  \
forge docker init [--output PATH] [--target musl|gnu|TRIPLE] [--base scratch|distroless|alpine|debian]\n  \
\x20                 [--bin NAME] [--port PORT] [--manifest-path PATH] [--llvm] [--force]\n  \
forge docker build [-t TAG] [-f DOCKERFILE] [--platform P] [--forge-src DIR|GIT] [CONTEXT] [-- <docker args>...]\n  \
forge docker prepare [--recipe-path PATH] [--manifest-path PATH]\n  \
forge docker cook [--recipe-path PATH] [--release] [--profile P] [--target TRIPLE] [--bin NAME]\n  \
\x20                 [-p PKG] [--features F] [--all-features] [--no-default-features] [--locked]\n  \
\x20                 [--offline] [--frozen] [--target-dir DIR] [--llvm] [--no-build]";

pub fn cmd(args: &[String]) -> i32 {
    // `forge docker cook --help`; what follows `--` is docker's or cargo's.
    if let [sub, rest @ ..] = args
        && matches!(sub.as_str(), "init" | "build" | "prepare" | "cook")
        && rest.iter().take_while(|a| *a != "--").any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE}");
        return 0;
    }
    let result = match args.first().map(String::as_str) {
        Some("prepare") => prepare_cmd(&args[1..]),
        Some("cook") => cook_cmd(&args[1..]),
        Some("init") => init_cmd(&args[1..]),
        Some("build") => return build_cmd(&args[1..]),
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            return 0;
        }
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge docker: {e}");
            1
        }
    }
}

// ---------------------------------------------------------------------------
// The recipe

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetKind {
    BuildScript,
    Lib,
    ProcMacro,
    Bin,
    Example,
    Test,
    Bench,
}

impl TargetKind {
    fn as_str(self) -> &'static str {
        match self {
            TargetKind::BuildScript => "build-script",
            TargetKind::Lib => "lib",
            TargetKind::ProcMacro => "proc-macro",
            TargetKind::Bin => "bin",
            TargetKind::Example => "example",
            TargetKind::Test => "test",
            TargetKind::Bench => "bench",
        }
    }

    fn parse(s: &str) -> Option<TargetKind> {
        Some(match s {
            "build-script" => TargetKind::BuildScript,
            "lib" => TargetKind::Lib,
            "proc-macro" => TargetKind::ProcMacro,
            "bin" => TargetKind::Bin,
            "example" => TargetKind::Example,
            "test" => TargetKind::Test,
            "bench" => TargetKind::Bench,
            _ => return None,
        })
    }

    /// What `cook` writes in place of the real source.
    fn stub(self) -> &'static str {
        match self {
            TargetKind::Lib | TargetKind::ProcMacro => "",
            TargetKind::Bin | TargetKind::Example | TargetKind::BuildScript => "fn main() {}\n",
            // A test or bench with libtest's harness never calls it.
            TargetKind::Test | TargetKind::Bench => "#![allow(dead_code)]\nfn main() {}\n",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub kind: TargetKind,
    pub name: String,
    /// Relative to the workspace root, `/`-separated.
    pub path: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub name: String,
    /// Relative to the workspace root, `/`-separated.
    pub manifest: String,
    pub targets: Vec<Target>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    /// Manifests, lockfile and configuration: path → exact content.
    pub files: BTreeMap<String, String>,
    /// Sorted by manifest path.
    pub packages: Vec<Package>,
}

impl Recipe {
    /// Sorted keys, sorted lists, and a final newline: the same workspace
    /// gives the same bytes.
    pub fn to_json(&self) -> String {
        let mut files = Map::new();
        for (path, text) in &self.files {
            files.insert(path.clone(), Value::String(text.clone()));
        }
        let packages = self
            .packages
            .iter()
            .map(|p| {
                let targets = p
                    .targets
                    .iter()
                    .map(|t| {
                        let mut o = Map::new();
                        o.insert("kind".into(), t.kind.as_str().into());
                        o.insert("name".into(), t.name.clone().into());
                        o.insert("path".into(), t.path.clone().into());
                        Value::Object(o)
                    })
                    .collect();
                let mut o = Map::new();
                o.insert("manifest".into(), p.manifest.clone().into());
                o.insert("name".into(), p.name.clone().into());
                o.insert("targets".into(), Value::Array(targets));
                Value::Object(o)
            })
            .collect();
        let mut root = Map::new();
        root.insert("files".into(), Value::Object(files));
        root.insert("forge_recipe".into(), RECIPE_VERSION.into());
        root.insert("packages".into(), Value::Array(packages));
        let mut text = serde_json::to_string_pretty(&Value::Object(root)).expect("JSON");
        text.push('\n');
        text
    }

    pub fn from_json(text: &str) -> Result<Recipe, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("invalid recipe: {e}"))?;
        let bad = || "invalid recipe: unexpected structure".to_string();
        match v.get("forge_recipe").and_then(Value::as_u64) {
            Some(RECIPE_VERSION) => {}
            Some(n) => return Err(format!("recipe version {n} is not supported (this forge reads version {RECIPE_VERSION})")),
            None => return Err("not a forge recipe (no `forge_recipe` key)".into()),
        }
        let mut recipe = Recipe::default();
        for (path, text) in v.get("files").and_then(Value::as_object).ok_or_else(bad)? {
            check_relative(path)?;
            recipe.files.insert(path.clone(), text.as_str().ok_or_else(bad)?.to_string());
        }
        for p in v.get("packages").and_then(Value::as_array).ok_or_else(bad)? {
            let s = |o: &Value, k: &str| o.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(bad);
            let mut pkg = Package { name: s(p, "name")?, manifest: s(p, "manifest")?, targets: Vec::new() };
            check_relative(&pkg.manifest)?;
            for t in p.get("targets").and_then(Value::as_array).ok_or_else(bad)? {
                let kind = TargetKind::parse(&s(t, "kind")?).ok_or_else(bad)?;
                let target = Target { kind, name: s(t, "name")?, path: s(t, "path")? };
                check_relative(&target.path)?;
                pkg.targets.push(target);
            }
            recipe.packages.push(pkg);
        }
        Ok(recipe)
    }
}

/// A recipe only writes below the directory it is cooked in.
fn check_relative(path: &str) -> Result<(), String> {
    let p = Path::new(path);
    if path.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("invalid recipe: path {path:?} leaves the workspace"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// prepare

/// Files of the workspace root that the build reads besides the manifests.
const ROOT_FILES: &[&str] = &["Cargo.lock", ".cargo/config.toml", ".cargo/config", "rust-toolchain.toml", "rust-toolchain"];

type Toml = toml_edit::Document<String>;

fn read_toml(path: &Path) -> Result<(String, Toml), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = Toml::parse(text.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((text, doc))
}

/// `a/./b/../c` → `a/c`; `None` when it climbs above the root.
fn normalize(path: &Path) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for c in path.components() {
        match c {
            Component::Normal(s) => parts.push(s.to_str()?.to_string()),
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(parts.join("/"))
}

fn join(dir: &str, rel: &str) -> String {
    if dir.is_empty() { rel.to_string() } else { format!("{dir}/{rel}") }
}

/// Whether `path` stays inside `canonical_root` once symbolic links are
/// resolved.
fn inside_root(canonical_root: Option<&Path>, path: &Path) -> bool {
    let Some(root) = canonical_root else { return true };
    fs::canonicalize(path).is_ok_and(|real| real.starts_with(root))
}

/// One path component against one glob component: `*`, `?`, `[abc]`,
/// `[a-z]`, `[!a-z]` (or `[^a-z]`), the rest literal (as Cargo's `glob`).
/// Every token but `*` takes exactly one byte, so retrying from the last
/// `*` is enough: O(pattern x name) steps and no recursion, whatever a
/// crafted manifest asks for (`*a*a*a*a*b` used to backtrack
/// exponentially).
fn wildcard(pattern: &[u8], name: &[u8]) -> bool {
    let (mut p, mut n) = (0, 0);
    // Where to resume after the last `*`: the pattern after it, and the
    // name position it has consumed up to.
    let mut star: Option<(usize, usize)> = None;
    loop {
        let next = match pattern.get(p) {
            None if n == name.len() => return true,
            None => None,
            Some(b'*') => {
                p += 1;
                star = Some((p, n));
                continue;
            }
            Some(b'?') => (n < name.len()).then_some(p + 1),
            Some(b'[') => name.get(n).and_then(|&c| match class(&pattern[p + 1..], c) {
                Some((true, rest)) => Some(pattern.len() - rest.len()),
                Some((false, _)) => None,
                // An unclosed `[` is a literal.
                None => (c == b'[').then_some(p + 1),
            }),
            Some(&c) => (name.get(n) == Some(&c)).then_some(p + 1),
        };
        match (next, star) {
            (Some(np), _) => {
                p = np;
                n += 1;
            }
            (None, Some((sp, sn))) if sn < name.len() => {
                star = Some((sp, sn + 1));
                (p, n) = (sp, sn + 1);
            }
            _ => return false,
        }
    }
}

/// `[...]` after its `[`: whether `c` is in the class, and the pattern
/// after the `]`; `None` without a `]`.
fn class(pattern: &[u8], c: u8) -> Option<(bool, &[u8])> {
    let (negated, mut i) = match pattern.first() {
        Some(b'!' | b'^') => (true, 1),
        _ => (false, 0),
    };
    let mut found = false;
    let mut first = true;
    loop {
        let &lo = pattern.get(i)?;
        if lo == b']' && !first {
            return Some((found != negated, &pattern[i + 1..]));
        }
        first = false;
        if pattern.get(i + 1) == Some(&b'-') && pattern.get(i + 2).is_some_and(|&hi| hi != b']') {
            let hi = pattern[i + 2];
            found |= lo <= c && c <= hi;
            i += 3;
        } else {
            found |= lo == c;
            i += 1;
        }
    }
}

fn is_glob(s: &str) -> bool {
    s.contains(['*', '?', '['])
}

fn components(path: &str) -> Vec<&str> {
    path.split('/').filter(|p| !p.is_empty() && *p != ".").collect()
}

/// Subdirectories of `dir` (following symbolic links, as Cargo does), sorted.
fn subdirs(root: &Path, dir: &str) -> Vec<String> {
    let Ok(entries) = fs::read_dir(root.join(dir)) else { return Vec::new() };
    let mut names: Vec<String> = entries
        .flatten()
        // `is_dir` follows links: Cargo keeps a member behind a symlinked directory.
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

/// Directories under `root` that match a `members` entry, sorted: `*`,
/// `?`, `[...]` within a component and `**` across components.
fn expand_members(root: &Path, pattern: &str) -> Vec<String> {
    let canonical_root = fs::canonicalize(root).ok();
    let mut found = vec![String::new()];
    for part in components(pattern) {
        let mut next = Vec::new();
        for dir in &found {
            if part == "**" {
                // The directory itself and all those below it. A path is
                // visited once: a symbolic link can lead back up.
                let mut stack = vec![dir.clone()];
                let mut visited = BTreeSet::new();
                while let Some(d) = stack.pop() {
                    let key = fs::canonicalize(root.join(&d)).unwrap_or_else(|_| root.join(&d));
                    if !visited.insert(key.clone()) {
                        continue;
                    }
                    next.push(d.clone());
                    if canonical_root.as_deref().is_some_and(|r| !key.starts_with(r)) {
                        continue;
                    }
                    let mut children: Vec<String> = subdirs(root, &d).into_iter().map(|n| join(&d, &n)).collect();
                    children.reverse();
                    stack.extend(children);
                }
            } else if is_glob(part) {
                next.extend(subdirs(root, dir).into_iter().filter(|n| wildcard(part.as_bytes(), n.as_bytes())).map(|n| join(dir, &n)));
            } else {
                next.push(join(dir, part));
            }
        }
        found = next;
    }
    found.sort();
    found.dedup();
    found
}

/// Whether `[workspace] exclude` leaves `dir` out, as Cargo decides it: the
/// path is below an `exclude` entry, and not below a `members` entry either
/// (a member named by hand stays, whatever `exclude` says). Cargo reads both
/// lists as literal paths, so a glob in either is not expanded.
fn excluded(members: &[String], exclude: &[String], dir: &str) -> bool {
    let under = |list: &[String]| list.iter().any(|x| x.is_empty() || dir == x || dir.starts_with(&format!("{x}/")));
    under(exclude) && !under(members)
}

/// The `[workspace.dependencies]` path entries that apply to the package in
/// `dir`: those of its nearest ancestor (itself included) whose manifest has a
/// `[workspace]` table. A path dependency can be a workspace of its own, and
/// Cargo then resolves its `workspace = true` dependencies there, not in the
/// outer workspace.
fn workspace_dep_paths(root: &Path, dir: &str) -> BTreeMap<String, String> {
    let mut d = dir.to_string();
    loop {
        if let Ok((_, doc)) = read_toml(&root.join(join(&d, "Cargo.toml")))
            && let Some(ws) = doc.get("workspace").and_then(|w| w.as_table_like())
        {
            let mut entries = Vec::new();
            entry_paths(ws.get("dependencies").and_then(|e| e.as_table_like()), &mut entries);
            return entries
                .into_iter()
                .filter_map(|(name, p)| Some((name, normalize(&Path::new(&d).join(&p))?)))
                .collect();
        }
        match d.rsplit_once('/') {
            Some((parent, _)) => d = parent.to_string(),
            None if !d.is_empty() => d.clear(),
            None => return BTreeMap::new(),
        }
    }
}

/// The tables of `[[bin]]` (or `bin = [{...}]`).
fn target_tables<'a>(doc: &'a Toml, key: &str) -> Vec<&'a dyn toml_edit::TableLike> {
    match doc.get(key) {
        Some(toml_edit::Item::ArrayOfTables(a)) => a.iter().map(|t| t as &dyn toml_edit::TableLike).collect(),
        Some(item) => item
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_inline_table()).map(|t| t as &dyn toml_edit::TableLike).collect())
            .unwrap_or_default(),
        None => Vec::new(),
    }
}

fn str_key<'a>(t: &'a dyn toml_edit::TableLike, key: &str) -> Option<&'a str> {
    t.get(key).and_then(|v| v.as_str())
}

fn bool_key(t: &dyn toml_edit::TableLike, key: &str) -> Option<bool> {
    t.get(key).and_then(|v| v.as_bool()).or_else(|| t.get(&key.replace('-', "_")).and_then(|v| v.as_bool()))
}

/// Sorted file names of `dir` (relative to `root`).
fn list_dir(root: &Path, dir: &str) -> Vec<(String, bool)> {
    let Ok(entries) = fs::read_dir(root.join(dir)) else { return Vec::new() };
    let mut v: Vec<(String, bool)> =
        entries.flatten().filter_map(|e| Some((e.file_name().into_string().ok()?, e.path().is_dir()))).collect();
    v.sort();
    v
}

/// Cargo's target discovery: `foo.rs` and `foo/main.rs` in `dir`.
fn discover(root: &Path, dir: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for (name, is_dir) in list_dir(root, dir) {
        if name.starts_with('.') {
            continue;
        }
        if !is_dir && let Some(stem) = name.strip_suffix(".rs") {
            found.push((stem.to_string(), join(dir, &name)));
        } else if is_dir && root.join(dir).join(&name).join("main.rs").is_file() {
            found.push((name.clone(), format!("{}/main.rs", join(dir, &name))));
        }
    }
    found
}

/// The targets of the package in `dir` (relative to `root`).
///
/// `ws_edition` is `[workspace.package] edition`, for a package whose own
/// edition is inherited.
fn package_targets(root: &Path, dir: &str, doc: &Toml, name: &str, ws_edition: Option<&str>) -> Vec<Target> {
    let pkg = doc.get("package").and_then(|p| p.as_table_like());
    // Cargo's auto-discovery default: on, except that a 2015-edition package
    // that manually defines a target of a kind does not discover that kind,
    // unless an `autobins` (and so on) says otherwise. Any `bin` key counts,
    // `[[bin]]` tables or an inline `bin = [...]`, even an empty one.
    let edition = match pkg.and_then(|p| p.get("edition")) {
        None => Some("2015"),
        Some(v) => match v.as_str() {
            Some(s) => Some(s),
            None if v.get("workspace").and_then(|w| w.as_bool()) == Some(true) => ws_edition,
            None => None,
        },
    };
    let auto = |key: &str, section: &str| {
        if let Some(v) = pkg.and_then(|p| p.get(key)).and_then(|v| v.as_bool()) {
            return v;
        }
        !(edition == Some("2015") && doc.get(section).is_some())
    };
    let exists = |rel: &str| root.join(dir).join(rel).is_file();
    let mut targets: Vec<Target> = Vec::new();
    let push = |targets: &mut Vec<Target>, kind, name: String, rel: &str| {
        if let Some(path) = normalize(Path::new(&join(dir, rel))) {
            targets.push(Target { kind, name, path });
        }
    };

    // Build script.
    match pkg.and_then(|p| p.get("build")) {
        Some(v) if v.as_bool() == Some(false) => {}
        Some(v) if v.as_str().is_some() => push(&mut targets, TargetKind::BuildScript, "build-script-build".into(), v.as_str().unwrap()),
        _ if exists("build.rs") => push(&mut targets, TargetKind::BuildScript, "build-script-build".into(), "build.rs"),
        _ => {}
    }

    // Library.
    let crate_name = name.replace('-', "_");
    if let Some(lib) = doc.get("lib").and_then(|l| l.as_table_like()) {
        let proc_macro = bool_key(lib, "proc-macro") == Some(true);
        let kind = if proc_macro { TargetKind::ProcMacro } else { TargetKind::Lib };
        let lib_name = str_key(lib, "name").unwrap_or(&crate_name).to_string();
        push(&mut targets, kind, lib_name, str_key(lib, "path").unwrap_or("src/lib.rs"));
    } else if auto("autolib", "lib") && exists("src/lib.rs") {
        push(&mut targets, TargetKind::Lib, crate_name, "src/lib.rs");
    }

    // Binaries, examples, tests, benches: the declared ones, then the
    // discovered ones that do not have the name or file of a declared one.
    let kinds = [
        (TargetKind::Bin, "bin", "autobins", "src/bin"),
        (TargetKind::Example, "example", "autoexamples", "examples"),
        (TargetKind::Test, "test", "autotests", "tests"),
        (TargetKind::Bench, "bench", "autobenches", "benches"),
    ];
    for (kind, key, auto_key, auto_dir) in kinds {
        let mut declared = Vec::new();
        for t in target_tables(doc, key) {
            let Some(tname) = str_key(t, "name") else { continue };
            let rel = match str_key(t, "path") {
                Some(p) => p.to_string(),
                None => {
                    let file = format!("{auto_dir}/{tname}.rs");
                    let main = format!("{auto_dir}/{tname}/main.rs");
                    if exists(&file) {
                        file
                    } else if exists(&main) {
                        main
                    } else if kind == TargetKind::Bin && (tname == name || exists("src/main.rs")) {
                        "src/main.rs".into()
                    } else {
                        file
                    }
                }
            };
            declared.push((tname.to_string(), rel));
        }
        let mut found = Vec::new();
        if auto(auto_key, key) {
            if kind == TargetKind::Bin && exists("src/main.rs") {
                found.push((name.to_string(), "src/main.rs".to_string()));
            }
            let base = join(dir, auto_dir);
            for (n, p) in discover(root, &base) {
                let rel = p.strip_prefix(&format!("{}/", dir)).unwrap_or(&p).to_string();
                found.push((n, if dir.is_empty() { p } else { rel }));
            }
        }
        for (n, rel) in &declared {
            push(&mut targets, kind, n.clone(), rel);
        }
        for (n, rel) in found {
            if !declared.iter().any(|(dn, drel)| *dn == n || normalize(Path::new(drel)) == normalize(Path::new(&rel))) {
                push(&mut targets, kind, n, &rel);
            }
        }
    }
    targets.sort();
    targets.dedup();
    targets
}

/// The `path` of every entry of a table such as `[workspace.dependencies]`
/// or `[patch.crates-io]`, with the entry's name.
fn entry_paths(table: Option<&dyn toml_edit::TableLike>, out: &mut Vec<(String, String)>) {
    for (name, dep) in table.into_iter().flat_map(|t| t.iter()) {
        if let Some(p) = dep.as_table_like().and_then(|d| d.get("path")).and_then(|p| p.as_str()) {
            out.push((name.to_string(), p.to_string()));
        }
    }
}

/// The directories (relative to the root) of the path dependencies of the
/// manifest in `dir`, including the ones a dependency inherits from
/// `[workspace.dependencies]` with `workspace = true`.
fn dependency_dirs(root: &Path, dir: &str, doc: &Toml, manifest_rel: &str) -> Vec<String> {
    let ws_deps = workspace_dep_paths(root, dir);
    let mut dirs = Vec::new();
    let mut add = |table: &dyn toml_edit::TableLike| {
        for key in ["dependencies", "dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies"] {
            let Some(deps) = table.get(key).and_then(|d| d.as_table_like()) else { continue };
            for (name, dep) in deps.iter() {
                let Some(dep) = dep.as_table_like() else { continue };
                if let Some(p) = dep.get("path").and_then(|p| p.as_str()) {
                    match normalize(&Path::new(dir).join(p)) {
                        Some(d) => dirs.push(d),
                        None => eprintln!("forge docker: warning: {p} (from {manifest_rel}) is outside the workspace; the recipe leaves it out"),
                    }
                } else if dep.get("workspace").and_then(|w| w.as_bool()) == Some(true)
                    && let Some(d) = ws_deps.get(name)
                {
                    dirs.push(d.clone());
                }
            }
        }
    };
    add(doc.as_table());
    if let Some(targets) = doc.get("target").and_then(|t| t.as_table_like()) {
        for (_, t) in targets.iter() {
            if let Some(t) = t.as_table_like() {
                add(t);
            }
        }
    }
    dirs
}

/// Every file of the package in `dir` but its build outputs, hidden files
/// and nested packages.
fn package_sources(root: &Path, dir: &str, files: &mut BTreeMap<String, String>) -> Result<(), String> {
    let mut stack = vec![dir.to_string()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(root.join(&d)) else { continue };
        for e in entries.flatten() {
            let Ok(name) = e.file_name().into_string() else { continue };
            let Ok(ty) = e.file_type() else { continue };
            let rel = join(&d, &name);
            if name.starts_with('.') || ty.is_symlink() {
                continue;
            }
            if ty.is_dir() {
                if !(d == dir && name == "target") && !e.path().join("Cargo.toml").is_file() {
                    stack.push(rel);
                }
            } else if ty.is_file() {
                match fs::read(e.path()).map(String::from_utf8) {
                    Ok(Ok(text)) => drop(files.insert(rel, text)),
                    Ok(Err(_)) => eprintln!("forge docker: warning: {rel} is not UTF-8 text; the recipe leaves it out"),
                    Err(err) => return Err(format!("{}: {err}", e.path().display())),
                }
            }
        }
    }
    Ok(())
}

/// The recipe of the workspace whose root manifest is `manifest`.
///
/// A crate that `[patch]` or `[replace]` substitutes for a dependency (and
/// the path dependencies of such a crate) is a dependency too: other
/// dependencies are compiled against it. Its sources go into the recipe
/// whole, instead of a stub, and `cook` keeps what is compiled from them.
pub fn prepare(manifest: &Path) -> Result<Recipe, String> {
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let (root_text, root_doc) = read_toml(manifest)?;
    // What `edition.workspace = true` inherits.
    let ws_edition = root_doc.get("workspace").and_then(|w| w.get("package")).and_then(|p| p.get("edition")).and_then(|e| e.as_str());
    let mut recipe = Recipe::default();
    recipe.files.insert("Cargo.toml".into(), root_text);
    for file in ROOT_FILES {
        let path = root.join(file);
        if path.is_file() {
            let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            recipe.files.insert(file.to_string(), text);
        }
    }

    // Package directories to visit, relative to the root ("" is the root).
    let mut queue: Vec<String> = Vec::new();
    if root_doc.get("package").is_some() {
        queue.push(String::new());
    }
    let mut root_paths = Vec::new();
    if let Some(ws) = root_doc.get("workspace").and_then(|w| w.as_table_like()) {
        let paths = |key: &str| -> Vec<String> {
            ws.get(key)
                .and_then(|e| e.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).filter_map(|s| normalize(Path::new(s))).collect())
                .unwrap_or_default()
        };
        let (member_paths, exclude) = (paths("members"), paths("exclude"));
        for pattern in ws.get("members").and_then(|m| m.as_array()).into_iter().flatten().filter_map(|v| v.as_str()) {
            for dir in expand_members(root, pattern) {
                let Some(dir) = normalize(Path::new(&dir)) else {
                    eprintln!("forge docker: warning: member {pattern} is outside the workspace; the recipe leaves it out");
                    continue;
                };
                if !excluded(&member_paths, &exclude, &dir) && root.join(&dir).join("Cargo.toml").is_file() {
                    queue.push(dir);
                }
            }
        }
        entry_paths(ws.get("dependencies").and_then(|d| d.as_table_like()), &mut root_paths);
    }
    // `[patch.<source>]` and `[replace]` entries with a path.
    let mut patches = Vec::new();
    for (_, source) in root_doc.get("patch").and_then(|p| p.as_table_like()).into_iter().flat_map(|p| p.iter()) {
        entry_paths(source.as_table_like(), &mut patches);
    }
    entry_paths(root_doc.get("replace").and_then(|r| r.as_table_like()), &mut patches);
    let mut real_queue = Vec::new();
    for (name, p) in root_paths.iter().cloned().chain(patches.iter().cloned()) {
        let is_patch = patches.iter().any(|(n, q)| *n == name && *q == p);
        match normalize(Path::new(&p)) {
            // A `[workspace.dependencies]` path joins the queue where a package
            // inherits it (`workspace = true`): Cargo only makes it a member then.
            Some(dir) => {
                if is_patch {
                    real_queue.push(dir.clone());
                    queue.push(dir);
                }
            }
            None => eprintln!("forge docker: warning: {p} is outside the workspace; the recipe leaves it out"),
        }
    }

    let canonical_root = fs::canonicalize(root).ok();

    // The patches and what they depend on by path (including `workspace = true`
    // path dependencies inherited from `[workspace.dependencies]`): kept whole.
    let mut real = BTreeSet::new();
    while let Some(dir) = real_queue.pop() {
        if !real.insert(dir.clone()) {
            continue;
        }
        let manifest_rel = join(&dir, "Cargo.toml");
        let path = root.join(&manifest_rel);
        if !dir.is_empty() && !inside_root(canonical_root.as_deref(), &path) {
            continue;
        }
        if let Ok((_, doc)) = read_toml(&path) {
            real_queue.extend(dependency_dirs(root, &dir, &doc, &manifest_rel));
        }
    }

    let mut seen = BTreeSet::new();
    let mut packages = BTreeMap::new();
    while let Some(dir) = queue.pop() {
        if !seen.insert(dir.clone()) {
            continue;
        }
        let manifest_rel = join(&dir, "Cargo.toml");
        let path = root.join(&manifest_rel);
        if !path.is_file() {
            eprintln!("forge docker: warning: {} does not exist; the recipe leaves it out", path.display());
            continue;
        }
        if !dir.is_empty() && !inside_root(canonical_root.as_deref(), &path) {
            eprintln!("forge docker: warning: {dir} is outside the workspace; the recipe leaves it out");
            continue;
        }
        let (text, doc) = read_toml(&path)?;
        queue.extend(dependency_dirs(root, &dir, &doc, &manifest_rel));
        recipe.files.insert(manifest_rel.clone(), text);
        let Some(name) = doc.get("package").and_then(|p| p.as_table_like()).and_then(|p| str_key(p, "name")) else {
            continue;
        };
        if real.contains(&dir) {
            eprintln!(
                "forge docker: note: {name} ({}) replaces a dependency ([patch] or [replace]): the recipe holds its \
                 sources, so the dependencies are compiled against it, and editing it rebuilds them",
                if dir.is_empty() { "." } else { &dir }
            );
            package_sources(root, &dir, &mut recipe.files)?;
            continue;
        }
        let targets = package_targets(root, &dir, &doc, name, ws_edition);
        packages.insert(manifest_rel.clone(), Package { name: name.to_string(), manifest: manifest_rel, targets });
    }
    recipe.packages = packages.into_values().collect();
    Ok(recipe)
}

/// `--flag VALUE` or `--flag=VALUE`.
fn take_value(args: &[String], i: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let a = &args[*i];
    if a == flag {
        *i += 1;
        return args.get(*i).cloned().map(Some).ok_or_else(|| format!("{flag} needs a value"));
    }
    Ok(a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')).map(str::to_string))
}

fn prepare_cmd(args: &[String]) -> Result<(), String> {
    let (mut recipe_path, mut manifest) = ("recipe.json".to_string(), "Cargo.toml".to_string());
    let mut i = 0;
    while i < args.len() {
        if let Some(v) = take_value(args, &mut i, "--recipe-path")? {
            recipe_path = v;
        } else if let Some(v) = take_value(args, &mut i, "--manifest-path")? {
            manifest = v;
        } else {
            return Err(format!("unexpected argument {}\n{USAGE}", args[i]));
        }
        i += 1;
    }
    let recipe = prepare(Path::new(&manifest))?;
    fs::write(&recipe_path, recipe.to_json()).map_err(|e| format!("{recipe_path}: {e}"))?;
    eprintln!("forge docker: wrote {recipe_path} ({} packages)", recipe.packages.len());
    Ok(())
}

// ---------------------------------------------------------------------------
// cook

/// What `materialize` wrote: removed after the build.
#[derive(Debug, Default)]
pub struct Skeleton {
    pub files: Vec<PathBuf>,
    pub stubs: Vec<PathBuf>,
    pub dirs: Vec<PathBuf>,
}

/// Creates `root/rel` with `text` without following a symbolic link: each
/// directory on the way is a real directory (created when missing, and
/// then pushed to `dirs`), and the file is created, never opened. `None`:
/// a file is already there, and is kept.
fn create_below(root: &Path, rel: &str, text: &str, dirs: &mut Vec<PathBuf>) -> Result<Option<PathBuf>, String> {
    use std::io::{ErrorKind, Write};
    check_relative(rel)?;
    let parts: Vec<Component> = Path::new(rel).components().collect();
    let Some((file, parents)) = parts.split_last() else { return Err(format!("invalid recipe: empty path {rel:?}")) };
    let escape = |p: &Path, what: &str| format!("{}: {what}; the recipe does not write through it", p.display());
    let mut path = root.to_path_buf();
    for c in parents {
        path.push(c);
        match fs::symlink_metadata(&path) {
            Ok(m) if m.file_type().is_symlink() => return Err(escape(&path, "a symbolic link")),
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(escape(&path, "not a directory")),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                // Fails if something appeared there in the meantime.
                fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                dirs.push(path.clone());
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    path.push(file);
    match fs::symlink_metadata(&path) {
        // A link that leads nowhere would be written through.
        Ok(m) if m.file_type().is_symlink() && fs::metadata(&path).is_err() => return Err(escape(&path, "a dangling symbolic link")),
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    let mut options = fs::OpenOptions::new();
    // `create_new` (`O_EXCL`) neither opens an existing file nor follows a
    // link in the last component; `O_NOFOLLOW` says so twice.
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = options.open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(path))
}

/// Writes the recipe's files and a stub for every target under `root`.
/// Never replaces an existing file: cooking in a checkout keeps its sources.
/// Never writes outside `root` either: a symbolic link on the way (a
/// directory, or a file that leads nowhere) is an error.
pub fn materialize(recipe: &Recipe, root: &Path) -> Result<Skeleton, String> {
    let mut sk = Skeleton::default();
    for (rel, text) in &recipe.files {
        if let Some(path) = create_below(root, rel, text, &mut sk.dirs)? {
            sk.files.push(path);
        }
    }
    for pkg in &recipe.packages {
        for t in &pkg.targets {
            if let Some(path) = create_below(root, &t.path, t.kind.stub(), &mut sk.dirs)? {
                sk.stubs.push(path);
            }
        }
    }
    Ok(sk)
}

impl Skeleton {
    /// Removes the stubs, and the directories that only held them.
    pub fn remove_stubs(&self) {
        for f in &self.stubs {
            let _ = fs::remove_file(f);
        }
        for d in self.dirs.iter().rev() {
            // Fails, as it should, on a directory that still holds a file.
            let _ = fs::remove_dir(d);
        }
    }
}

/// `name-0123456789abcdef` (Cargo's metadata hash suffix): the hash.
fn hash_of<'a>(entry: &'a str, name: &str) -> Option<&'a str> {
    entry.strip_prefix(name).and_then(|r| r.strip_prefix('-')).filter(|h| h.len() >= 8 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// The files a Makefile-style dep-info (rustc's `.d`) lists: each has a
/// rule of its own, `path:`.
fn dep_info_files(text: &str) -> impl Iterator<Item = String> + '_ {
    text.lines().filter_map(|l| l.strip_suffix(':')).filter(|p| !p.is_empty()).map(|p| p.replace("\\ ", " "))
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// What a fingerprint directory (`.fingerprint/<pkg>-<hash>`, or
/// `build/<pkg>/<hash>/fingerprint`) was compiled from. `Some(false)` only
/// on evidence that it is another package with the same name (a registry
/// or git crate): Cargo tracks no source file of those, and fingerprints a
/// build script's run by the version. `Some(true)` when it tracks one of
/// the stubs (`needles`) or is anything else; `None`: no fingerprint.
fn compiled_from_stub(dir: &Path, needles: &[String]) -> Option<bool> {
    let Ok(rd) = fs::read_dir(dir) else { return None };
    let mut any = false;
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        any = true;
        let Some(fp) = fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { return Some(true) };
        let Some(local) = fp.get("local").and_then(Value::as_array) else { return Some(true) };
        for l in local {
            if let Some(dep_info) = l.get("CheckDepInfo").and_then(|c| c.get("dep_info")).and_then(Value::as_str) {
                let Some(file) = Path::new(dep_info).file_name() else { return Some(true) };
                let Ok(bytes) = fs::read(dir.join(file)) else { return Some(true) };
                if needles.iter().any(|n| contains(&bytes, n)) {
                    return Some(true);
                }
            } else if let Some(p) = l.get("Precalculated").and_then(Value::as_str) {
                // A version (`1.0.2`), not a path's mtime (`1796369102.2s (build.rs)`).
                let version = p.starts_with(|c: char| c.is_ascii_digit()) && p.bytes().all(|b| b.is_ascii_alphanumeric() || b".+-".contains(&b));
                if !version {
                    return Some(true);
                }
            } else {
                return Some(true);
            }
        }
    }
    any.then_some(false)
}

/// Removes what the build compiled from the workspace's stubs, in one
/// profile directory, so that the next build compiles the real sources.
/// `root` is the directory the recipe was cooked in.
///
/// Outputs are found by name, then kept when they are, beyond doubt, a
/// registry or git crate with the name of a workspace package (removing
/// one more output only costs its compilation; keeping a stub's would
/// break the build).
fn forget_workspace(profile_dir: &Path, recipe: &Recipe, root: &Path) -> usize {
    // Package names; library crate names (`lib<name>-<hash>.rlib`); and the
    // crate names of binaries and examples (`<name>-<hash>`). Tests and
    // benches are not built by `cook`: their names, which may well be a
    // dependency's, never match.
    let mut packages: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (mut libs, mut bins, mut outputs) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    // How the dep-info of the build names a stub: relative to its package
    // (Cargo's fingerprints), to the root, or absolute (rustc's `.d`).
    let mut roots = vec![std::env::current_dir().map(|d| d.join(root)).unwrap_or_else(|_| root.to_path_buf())];
    if let Ok(c) = root.canonicalize() {
        roots.push(c);
    }
    let mut absolute = Vec::new();
    for p in &recipe.packages {
        let dir = p.manifest.strip_suffix("Cargo.toml").unwrap_or("");
        let needles = packages.entry(p.name.clone()).or_default();
        for t in &p.targets {
            needles.push(t.path.strip_prefix(dir).unwrap_or(&t.path).to_string());
            needles.push(t.path.clone());
            for r in &roots {
                absolute.push(r.join(&t.path).to_string_lossy().into_owned());
            }
            match t.kind {
                TargetKind::Lib | TargetKind::ProcMacro => drop(libs.insert(t.name.replace('-', "_"))),
                TargetKind::Bin | TargetKind::Example => {
                    bins.insert(t.name.replace('-', "_"));
                    outputs.insert(t.name.clone());
                }
                TargetKind::BuildScript | TargetKind::Test | TargetKind::Bench => {}
            }
        }
    }
    if !fs::symlink_metadata(profile_dir).is_ok_and(|m| m.is_dir()) {
        return 0;
    }
    let entries = |dir: &Path| -> Vec<(String, PathBuf)> {
        if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
            return Vec::new();
        }
        let mut v: Vec<(String, PathBuf)> = fs::read_dir(dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_type().is_ok_and(|ft| !ft.is_symlink()))
                    .filter_map(|e| Some((e.file_name().into_string().ok()?, e.path())))
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        v
    };

    // Hashes of the units that are another package's.
    let mut foreign = BTreeSet::new();
    for (name, path) in entries(&profile_dir.join(".fingerprint")) {
        if let Some((hash, needles)) = packages.iter().find_map(|(p, n)| Some((hash_of(&name, p)?, n)))
            && compiled_from_stub(&path, needles) == Some(false)
        {
            foreign.insert(hash.to_string());
        }
    }
    for (pkg, needles) in &packages {
        for (hash, path) in entries(&profile_dir.join("build").join(pkg)) {
            if compiled_from_stub(&path.join("fingerprint"), needles) == Some(false) {
                foreign.insert(hash);
            }
        }
    }
    // rustc's own dep-info, `deps/<crate>-<hash>.d`, names the sources.
    for (name, path) in entries(&profile_dir.join("deps")) {
        let Some(stem) = name.strip_suffix(".d") else { continue };
        let Some(hash) = libs.iter().chain(&bins).find_map(|c| hash_of(stem, c)) else { continue };
        let text = fs::read_to_string(&path).unwrap_or_default();
        if dep_info_files(&text).any(|f| roots.iter().any(|r| absolute.contains(&r.join(&f).to_string_lossy().into_owned()))) {
            foreign.remove(hash);
        }
    }

    let mut removed = 0;
    let mut remove = |path: PathBuf| {
        let Ok(md) = fs::symlink_metadata(&path) else { return };
        if md.file_type().is_symlink() {
            return;
        }
        let ok = if md.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
        if ok.is_ok() {
            removed += 1;
        }
    };
    let ours = |hash: &str| !foreign.contains(hash);
    // `.fingerprint/<pkg>-<hash>` and `build/<pkg>-<hash>`, and Cargo's
    // newer build-dir layout, `build/<pkg>/<hash>/{fingerprint,out,run}`.
    for sub in [".fingerprint", "build"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            if sub == "build" && path.is_dir() && packages.contains_key(&name) {
                for (hash, unit) in entries(&path) {
                    if ours(&hash) {
                        remove(unit);
                    }
                }
                let _ = fs::remove_dir(&path);
            } else if packages.keys().any(|p| hash_of(&name, p).is_some_and(ours)) {
                remove(path);
            }
        }
    }
    let any_ours = |set: &BTreeSet<String>, stem: &str| set.iter().any(|c| hash_of(stem, c).is_some_and(ours));
    for sub in ["deps", "examples", "incremental"] {
        for (name, path) in entries(&profile_dir.join(sub)) {
            let stem = name.split('.').next().unwrap_or("");
            // `libfoo-<hash>.rlib` (a library), `foo-<hash>` and `foo-<hash>.d` (either).
            let lib_file = stem.strip_prefix("lib").is_some_and(|s| any_ours(&libs, s));
            if lib_file || any_ours(&libs, stem) || any_ours(&bins, stem) || (sub == "examples" && outputs.contains(stem)) {
                remove(path);
            }
        }
    }
    // Uplifted outputs: `target/release/app`, `libapp.rlib`, `app.d`, ...
    // (only what was asked for is uplifted: never a dependency).
    for (name, path) in entries(profile_dir) {
        if path.is_dir() {
            continue;
        }
        let stem = name.split('.').next().unwrap_or("");
        let lib = stem.strip_prefix("lib").is_some_and(|s| libs.contains(s));
        if lib || outputs.contains(stem) || libs.contains(stem) {
            remove(path);
        }
    }
    removed
}

#[derive(Debug, Default)]
struct CookArgs {
    recipe_path: String,
    profile: Option<String>,
    release: bool,
    targets: Vec<String>,
    target_dir: Option<String>,
    no_build: bool,
    /// Passed to `forge build` as they are.
    build: Vec<String>,
}

fn parse_cook(args: &[String]) -> Result<CookArgs, String> {
    let mut c = CookArgs { recipe_path: "recipe.json".into(), ..Default::default() };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(v) = take_value(args, &mut i, "--recipe-path")? {
            c.recipe_path = v;
        } else if let Some(v) = take_value(args, &mut i, "--target-dir")? {
            c.build.extend(["--target-dir".into(), v.clone()]);
            c.target_dir = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--target")? {
            c.build.extend(["--target".into(), v.clone()]);
            c.targets.push(v);
        } else if let Some(v) = take_value(args, &mut i, "--profile")? {
            c.build.extend(["--profile".into(), v.clone()]);
            c.profile = Some(v);
        } else if a == "--release" || a == "-r" {
            c.release = true;
            c.build.push("--release".into());
        } else if a == "--no-build" {
            c.no_build = true;
        } else if matches!(a, "--all-features" | "--no-default-features" | "--locked" | "--offline" | "--frozen" | "--llvm" | "--workspace" | "--bins" | "--no-store") {
            c.build.push(a.into());
        } else if let Some(flag) = ["--bin", "--package", "-p", "--features", "-F", "--example", "--exclude", "--power", "-j", "--jobs"]
            .iter()
            .find(|f| a == **f || a.starts_with(&format!("{f}=")))
        {
            match take_value(args, &mut i, flag)? {
                Some(v) => c.build.extend([flag.to_string(), v]),
                None => return Err(format!("{flag} needs a value")),
            }
        } else {
            return Err(format!("unexpected argument {a}\n{USAGE}"));
        }
        i += 1;
    }
    Ok(c)
}

impl CookArgs {
    fn profile_dir(&self) -> String {
        match self.profile.as_deref() {
            Some("dev" | "test") => "debug".into(),
            Some("release" | "bench") => "release".into(),
            Some(p) => p.into(),
            None if self.release => "release".into(),
            None => "debug".into(),
        }
    }

    fn target_dir(&self, root: &Path) -> PathBuf {
        if let Some(d) = &self.target_dir {
            return root.join(d);
        }
        if let Some(d) = std::env::var_os("CARGO_TARGET_DIR").or_else(|| std::env::var_os("CARGO_BUILD_TARGET_DIR")) {
            return root.join(d);
        }
        config_build_key(root, "target-dir").map(|d| root.join(d)).unwrap_or_else(|| root.join("target"))
    }

    /// Cargo's `build.build-dir`, where the intermediate outputs go
    /// (fingerprints, `deps/`, `build/`); the target directory by default.
    /// `None` when it cannot be known here.
    fn build_dir(&self, root: &Path) -> Option<PathBuf> {
        let Some(d) = std::env::var("CARGO_BUILD_BUILD_DIR").ok().or_else(|| config_build_key(root, "build-dir")) else {
            return Some(self.target_dir(root));
        };
        let workspace = std::env::current_dir().map(|c| c.join(root)).unwrap_or_else(|_| root.to_path_buf());
        let mut d = d.replace("{workspace-root}", &workspace.to_string_lossy());
        if d.contains("{cargo-cache-home}") {
            let home = std::env::var_os("CARGO_HOME")
                .map(PathBuf::from)
                .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cargo")))?;
            d = d.replace("{cargo-cache-home}", &home.to_string_lossy());
        }
        if d.contains('{') {
            eprintln!("forge docker: warning: build.build-dir {d:?} has a template this cannot resolve; its outputs of the stubs stay");
            return None;
        }
        Some(root.join(d))
    }
}

/// `[build] <key>` of the workspace's `.cargo/config.toml` (or `config`).
fn config_build_key(root: &Path, key: &str) -> Option<String> {
    [".cargo/config.toml", ".cargo/config"].iter().find_map(|cfg| {
        let (_, doc) = read_toml(&root.join(cfg)).ok()?;
        doc.get("build").and_then(|b| b.as_table_like()).and_then(|b| str_key(b, key)).map(str::to_string)
    })
}

/// The packages of the lockfile that are not the workspace's.
fn lock_dependencies(lock: &str, workspace: &BTreeSet<&str>) -> usize {
    let Ok(doc) = toml_edit::Document::parse(lock) else { return 0 };
    let Some(packages) = doc.get("package").and_then(|p| p.as_array_of_tables()) else { return 0 };
    packages.iter().filter(|p| p.get("name").and_then(|n| n.as_str()).is_some_and(|n| !workspace.contains(n))).count()
}

/// Whether one of the profile directories has a unit's fingerprint
/// (`.fingerprint/<unit>`, or `build/<pkg>/<hash>/fingerprint`).
fn has_fingerprints(dirs: &[PathBuf]) -> bool {
    let non_empty = |d: &Path| fs::read_dir(d).is_ok_and(|mut rd| rd.next().is_some());
    dirs.iter().any(|d| {
        non_empty(&d.join(".fingerprint"))
            || fs::read_dir(d.join("build")).is_ok_and(|rd| {
                rd.flatten().any(|pkg| fs::read_dir(pkg.path()).is_ok_and(|units| units.flatten().any(|u| u.path().join("fingerprint").is_dir())))
            })
    })
}

/// Removes the stubs' outputs from the profile directories `dirs`. Returns
/// whether the build left any unit there, looked at before the removal: when
/// every dependency is dev-only or for another target, only the stubs were
/// compiled, and that is still a build in the right place. And how many
/// outputs were removed.
fn forget_stubs(dirs: &[PathBuf], recipe: &Recipe, root: &Path) -> (bool, usize) {
    let cooked = has_fingerprints(dirs);
    (cooked, dirs.iter().map(|d| forget_workspace(d, recipe, root)).sum())
}

/// The build left its outputs where the next stage gets them (`cooked`,
/// from [`forget_stubs`]), unless the lockfile `lock` has no dependency.
fn check_cooked(recipe: &Recipe, lock: &str, cooked: bool, shown: &Path) -> Result<(), String> {
    let workspace: BTreeSet<&str> = recipe.packages.iter().map(|p| p.name.as_str()).collect();
    let deps = lock_dependencies(lock, &workspace);
    if deps == 0 || cooked {
        return Ok(());
    }
    Err(format!(
        "the build left no outputs of the {deps} dependencies in {}: the cargo that ran keeps them elsewhere, and the next build would compile them again (FORGE_CARGO selects the cargo)",
        shown.display()
    ))
}

fn cook_cmd(args: &[String]) -> Result<(), String> {
    let c = parse_cook(args)?;
    let text = fs::read_to_string(&c.recipe_path).map_err(|e| format!("{}: {e}", c.recipe_path))?;
    let recipe = Recipe::from_json(&text)?;
    let root = Path::new(".");
    let skeleton = materialize(&recipe, root)?;
    eprintln!(
        "forge docker: skeleton of {} packages ({} files, {} stubs)",
        recipe.packages.len(),
        skeleton.files.len(),
        skeleton.stubs.len()
    );
    if c.no_build {
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let status = Command::new(exe).arg("build").args(&c.build).status();
    skeleton.remove_stubs();
    let profile = c.profile_dir();
    // `<dir>/<profile>` and `<dir>/<triple>/<profile>` (a `build.target` in
    // the configuration also moves the outputs), in the target directory
    // (the final outputs) and the build directory (the intermediate ones).
    let mut dirs: Vec<PathBuf> = Vec::new();
    let build_dir = c.build_dir(root);
    for base in [Some(c.target_dir(root)), build_dir.clone()].into_iter().flatten() {
        if !fs::symlink_metadata(&base).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        let direct = base.join(&profile);
        if fs::symlink_metadata(&direct).is_ok_and(|m| m.is_dir()) {
            dirs.push(direct);
        }
        if let Ok(rd) = fs::read_dir(&base) {
            let mut sub: Vec<PathBuf> = rd
                .flatten()
                .filter(|e| e.file_type().is_ok_and(|ft| ft.is_dir()))
                .map(|e| e.path().join(&profile))
                .filter(|p| fs::symlink_metadata(p).is_ok_and(|m| m.is_dir()))
                .collect();
            sub.sort();
            dirs.extend(sub);
        }
    }
    dirs.sort();
    dirs.dedup();
    let (cooked, removed) = forget_stubs(&dirs, &recipe, root);
    let status = status.map_err(|e| format!("could not run forge build: {e}"))?;
    if !status.success() {
        return Err(format!("forge build failed ({status})"));
    }
    // The next stage gets this directory, and only this one: a cargo that
    // kept the dependencies somewhere else cooked nothing for it.
    if build_dir.is_some() {
        let lock = fs::read_to_string(root.join("Cargo.lock")).unwrap_or_default();
        check_cooked(&recipe, &lock, cooked, &c.target_dir(root).join(&profile))?;
    }
    eprintln!("forge docker: dependencies cooked; {removed} outputs of the workspace's stubs removed");
    Ok(())
}

// ---------------------------------------------------------------------------
// init

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetSpec {
    /// Static musl for the architecture the image is built for.
    Musl,
    /// The builder's own glibc target.
    Gnu,
    Triple(String),
}

/// A target triple: `[A-Za-z0-9_.-]`, not starting with `-`. It goes into
/// the Dockerfile's shell commands and paths as it is.
fn check_triple(t: &str) -> Result<(), String> {
    let ok = !t.is_empty() && !t.starts_with(['-', '.']) && t.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b));
    if ok { Ok(()) } else { Err(format!("invalid target {t:?}: a target triple is made of [A-Za-z0-9_.-]")) }
}

/// A binary's name, as Cargo accepts it: `[A-Za-z0-9_-]`, not starting
/// with `-`. It goes into the Dockerfile's shell commands and paths as it is.
fn check_bin(name: &str) -> Result<(), String> {
    let ok = !name.is_empty() && !name.starts_with('-') && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b));
    if ok { Ok(()) } else { Err(format!("invalid binary name {name:?}: a binary name is made of [A-Za-z0-9_-]")) }
}

fn parse_port(s: &str) -> Result<u16, String> {
    s.parse::<u16>().ok().filter(|&p| p != 0).ok_or_else(|| format!("invalid port {s:?} (1-65535)"))
}

impl TargetSpec {
    fn parse(s: &str) -> Result<TargetSpec, String> {
        Ok(match s {
            "musl" => TargetSpec::Musl,
            "gnu" => TargetSpec::Gnu,
            t => {
                check_triple(t)?;
                TargetSpec::Triple(t.to_string())
            }
        })
    }

    fn is_static(&self) -> bool {
        match self {
            TargetSpec::Musl => true,
            TargetSpec::Gnu => false,
            TargetSpec::Triple(t) => t.contains("-musl"),
        }
    }

    /// The `--target` value in the Dockerfile's shell (`None`: the host's).
    fn shell_triple(&self) -> Option<String> {
        match self {
            TargetSpec::Musl => Some("\"$(uname -m)-unknown-linux-musl\"".into()),
            TargetSpec::Gnu => None,
            TargetSpec::Triple(t) => Some(t.clone()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Scratch,
    Distroless,
    Alpine,
    Debian,
}

impl Base {
    fn parse(s: &str) -> Result<Base, String> {
        Ok(match s {
            "scratch" => Base::Scratch,
            "distroless" => Base::Distroless,
            "alpine" => Base::Alpine,
            "debian" => Base::Debian,
            _ => return Err(format!("unknown base {s:?} (scratch, distroless, alpine or debian)")),
        })
    }
}

#[derive(Clone, Debug)]
pub struct InitOptions {
    pub bin: String,
    pub target: TargetSpec,
    pub base: Base,
    pub port: Option<u16>,
    pub locked: bool,
    /// Compile with LLVM (`--llvm`) instead of the Forge backend: the image
    /// then builds `forge` alone, not the plugin.
    pub llvm: bool,
}

const CACHE_MOUNTS: &str = "--mount=type=cache,id=forge-store,target=/root/.forge/store \\\n    \
--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    \
--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    ";

/// The multi-stage Dockerfile.
pub fn dockerfile(o: &InitOptions) -> Result<String, String> {
    // Every value below lands in `RUN`, `COPY` or `ENTRYPOINT` unquoted.
    check_bin(&o.bin)?;
    if let TargetSpec::Triple(t) = &o.target {
        check_triple(t)?;
    }
    if o.port == Some(0) {
        return Err("invalid port 0 (1-65535)".into());
    }
    let static_bin = o.target.is_static();
    let runtime = match (o.base, static_bin) {
        (Base::Scratch, false) => {
            return Err("a scratch image needs a static executable: use --target musl, or --base distroless|debian".into());
        }
        (Base::Alpine, false) => return Err("alpine has no glibc: use --target musl, or --base distroless|debian".into()),
        (Base::Scratch, true) => "scratch",
        (Base::Distroless, true) => "gcr.io/distroless/static-debian12:nonroot",
        (Base::Distroless, false) => "gcr.io/distroless/cc-debian12:nonroot",
        (Base::Alpine, true) => "alpine:3.20",
        (Base::Debian, _) => "debian:bookworm-slim",
    };
    let bin = &o.bin;
    let locked = if o.locked { " --locked" } else { "" };
    let llvm = if o.llvm { " --llvm" } else { "" };
    let target_flag = o.target.shell_triple().map(|t| format!(" --target {t}")).unwrap_or_default();
    let out_dir = match o.target.shell_triple() {
        Some(t) => format!("target/{}/release", t.trim_matches('"')),
        None => "target/release".into(),
    };
    // With the Forge backend, builds use the plugin's nightly, not the
    // image's default toolchain: the target's standard library goes there.
    let rustup_target = match (o.target.shell_triple(), o.llvm) {
        (Some(t), true) => format!("# The target's standard library.\nRUN rustup target add {t}\n"),
        (Some(t), false) => format!(
            "# The target's standard library, for the toolchain of the Forge backend.\n\
             ARG FORGE_TOOLCHAIN\nRUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\" {t}\n"
        ),
        (None, _) => String::new(),
    };
    let mut s = String::new();
    s += "# syntax=docker/dockerfile:1\n";
    s += "# Generated by `forge docker init`. Build it with `forge docker build`.\n#\n";
    if o.llvm {
        s += "# Stages: forge (the driver) -> planner (recipe.json) -> builder (dependencies,\n";
        s += "# cached until a manifest or Cargo.lock changes, then the workspace) -> runtime.\n\n";
    } else {
        s += "# Stages: forge (the driver and its backend, librustc_codegen_forge.so) -> planner\n";
        s += "# (recipe.json) -> builder (dependencies, cached until a manifest or Cargo.lock\n";
        s += "# changes, then the workspace) -> runtime. Compiled by Forge, not LLVM, on\n";
        s += "# linux/arm64 and linux/amd64 (`forge docker init --llvm` for LLVM).\n\n";
    }
    s += &format!("ARG RUST_IMAGE=rust:1-bookworm\nARG FORGE_TOOLCHAIN={}\n", forge_toolchain());
    s += "# Forge's sources: a git URL and a branch, tag or commit. A private repository\n";
    s += "# needs a token: forge docker build -- --secret id=GIT_AUTH_TOKEN,env=GITHUB_TOKEN\n";
    s += "# A local checkout instead: forge docker build --forge-src ../forge\n";
    s += "ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main\n\n";

    s += "# ---- forge-src (`--build-context forge-src=DIR` replaces it) -------------------\n";
    s += "FROM scratch AS forge-src\nARG FORGE_SRC\nADD ${FORGE_SRC} /\n\n";

    // `cargo build` of Forge's checkout, then what to keep of it.
    let forge_build = |packages: &str, keep: &str| {
        let mut s = String::from("RUN --mount=type=bind,from=forge-src,target=/opt/forge-src \\\n    ");
        s += "--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \\\n    ";
        s += "--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \\\n    ";
        s += "--mount=type=cache,id=forge-src-target,target=/opt/forge-target \\\n    ";
        s += "cargo +\"$FORGE_TOOLCHAIN\" build --release --locked --manifest-path /opt/forge-src/Cargo.toml \\\n";
        s += &format!("        --target-dir /opt/forge-target {packages} \\\n && {keep}\n\n");
        s
    };
    if o.llvm {
        s += "# ---- forge: the `forge` driver ------------------------------------------------\n";
        s += "# `forge` drives cargo with LLVM (`--llvm`), its shared store and `forge docker\n";
        s += "# cook`: the Forge backend is not built (`forge docker init` without `--llvm`).\n";
        s += "FROM ${RUST_IMAGE} AS forge-build\n";
        s += "ARG FORGE_TOOLCHAIN\n";
        s += "RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal\n";
        s += &forge_build("-p forge-tool", "install -D -m 755 /opt/forge-target/release/forge /root/.forge/bin/forge");
        s += "FROM ${RUST_IMAGE} AS forge\n";
        s += "COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge\n";
        s += "ENV PATH=/root/.forge/bin:$PATH\n\n";
    } else {
        s += "# ---- forge-toolchain: the nightly rustc that loads the Forge backend -----------\n";
        s += "FROM ${RUST_IMAGE} AS forge-toolchain\n";
        s += "ARG FORGE_TOOLCHAIN\n";
        s += "RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal\n\n";

        s += "# ---- forge-build: `forge` and its backend, librustc_codegen_forge.so -----------\n";
        s += "# The backend links against rustc itself (`rustc-dev`), for the image's host:\n";
        s += "# aarch64-unknown-linux-gnu on linux/arm64, x86_64-unknown-linux-gnu on linux/amd64.\n";
        s += "FROM forge-toolchain AS forge-build\n";
        s += "ARG FORGE_TOOLCHAIN\n";
        s += "RUN rustup component add --toolchain \"$FORGE_TOOLCHAIN\" rustc-dev llvm-tools\n";
        s += &forge_build(
            "-p forge-tool -p rustc_codegen_forge",
            "install -D -m 755 -t /opt/forge /opt/forge-target/release/forge \\\n        /opt/forge-target/release/librustc_codegen_forge.so",
        );
        s += "# ---- forge: `forge setup` installs both under /root/.forge --------------------\n";
        s += "# `forge doctor` fails the build here if rustc cannot load the backend.\n";
        s += "FROM forge-toolchain AS forge\n";
        s += "ENV PATH=/root/.forge/bin:$PATH\n";
        s += "RUN --mount=type=bind,from=forge-build,source=/opt/forge,target=/opt/forge \\\n    ";
        s += "/opt/forge/forge setup --backend /opt/forge/librustc_codegen_forge.so \\\n && forge doctor\n\n";
    }

    s += "# ---- planner: the recipe only changes with the manifests -----------------------\n";
    s += "FROM forge AS planner\nWORKDIR /app\nCOPY . .\n";
    s += "RUN forge docker prepare --recipe-path recipe.json\n\n";

    s += "# ---- builder ---------------------------------------------------------------\n";
    s += "FROM forge AS builder\nWORKDIR /app\n";
    s += &rustup_target;
    s += "ENV CARGO_PROFILE_RELEASE_STRIP=symbols\n";
    s += "COPY --from=planner /app/recipe.json recipe.json\n";
    s += "# Dependencies only: this layer stays cached while the manifests do not change.\n";
    s += &format!("RUN {CACHE_MOUNTS}forge docker cook --release{llvm}{locked}{target_flag} --bin {bin} --recipe-path recipe.json\n");
    s += "COPY . .\n";
    s += &format!(
        "RUN {CACHE_MOUNTS}forge build --release{llvm}{locked}{target_flag} --bin {bin} \\\n && mkdir -p /out && cp {out_dir}/{bin} /out/{bin}\n\n"
    );

    s += "# ---- runtime -----------------------------------------------------------------\n";
    s += &format!("FROM {runtime} AS runtime\n");
    match o.base {
        Base::Scratch => {
            s += "COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER 65534:65534\n";
        }
        Base::Distroless => {
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER nonroot:nonroot\n";
        }
        Base::Alpine => {
            s += "RUN apk add --no-cache ca-certificates && addgroup -S app && adduser -S -G app app\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER app\n";
        }
        Base::Debian => {
            s += "RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \\\n";
            s += " && rm -rf /var/lib/apt/lists/* && useradd --system --uid 10001 --no-create-home app\n";
            s += &format!("COPY --from=builder /out/{bin} /usr/local/bin/{bin}\n");
            s += "USER app\n";
        }
    }
    if let Some(port) = o.port {
        s += &format!("EXPOSE {port}\n");
    }
    let entrypoint = Value::Array(vec![Value::String(format!("/usr/local/bin/{bin}"))]);
    s += &format!("ENTRYPOINT {entrypoint}\n");
    Ok(s)
}

pub const DOCKERIGNORE: &str = "# Generated by `forge docker init`: keeps the build context small.\n\
target\n\
**/target\n\
.git\n\
.github\n\
.idea\n\
.vscode\n\
.DS_Store\n\
*.log\n\
*.swp\n\
node_modules\n\
.env\n\
.env.*\n\
Dockerfile*\n\
.dockerignore\n\
recipe.json\n";

/// The binary to ship: `--bin`, the only one, `default-run`, or the root
/// package's.
fn choose_bin(recipe: &Recipe, asked: Option<&str>) -> Result<String, String> {
    let bins: Vec<&Target> = recipe.packages.iter().flat_map(|p| &p.targets).filter(|t| t.kind == TargetKind::Bin).collect();
    if let Some(name) = asked {
        if bins.iter().any(|t| t.name == name) {
            return Ok(name.to_string());
        }
        return Err(format!("no binary named {name} (binaries: {})", names(&bins)));
    }
    let mut unique: Vec<&str> = bins.iter().map(|t| t.name.as_str()).collect();
    unique.sort();
    unique.dedup();
    match unique.as_slice() {
        [] => return Err("the workspace has no binary to put in an image".into()),
        [one] => return Ok(one.to_string()),
        _ => {}
    }
    if let Ok(doc) = Toml::parse(recipe.files.get("Cargo.toml").cloned().unwrap_or_default())
        && let Some(pkg) = doc.get("package").and_then(|p| p.as_table_like())
    {
        if let Some(run) = str_key(pkg, "default-run").filter(|r| unique.contains(r)) {
            return Ok(run.to_string());
        }
        if let Some(name) = str_key(pkg, "name").filter(|n| unique.contains(n)) {
            return Ok(name.to_string());
        }
    }
    Err(format!("several binaries ({}): choose one with --bin", names(&bins)))
}

fn names(bins: &[&Target]) -> String {
    let set: BTreeSet<&str> = bins.iter().map(|t| t.name.as_str()).collect();
    set.into_iter().collect::<Vec<_>>().join(", ")
}

fn init_cmd(args: &[String]) -> Result<(), String> {
    let (mut output, mut target, mut base, mut bin, mut port, mut force) = (None, "musl".to_string(), "distroless".to_string(), None, None, false);
    let (mut manifest, mut llvm) = ("Cargo.toml".to_string(), false);
    let mut i = 0;
    while i < args.len() {
        if let Some(v) = take_value(args, &mut i, "--output")? {
            output = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--target")? {
            target = v;
        } else if let Some(v) = take_value(args, &mut i, "--base")? {
            base = v;
        } else if let Some(v) = take_value(args, &mut i, "--bin")? {
            check_bin(&v)?;
            bin = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--port")? {
            port = Some(parse_port(&v)?);
        } else if let Some(v) = take_value(args, &mut i, "--manifest-path")? {
            manifest = v;
        } else if args[i] == "--force" || args[i] == "-f" {
            force = true;
        } else if args[i] == "--llvm" {
            llvm = true;
        } else {
            return Err(format!("unexpected argument {}\n{USAGE}", args[i]));
        }
        i += 1;
    }
    let manifest = PathBuf::from(manifest);
    let root = manifest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
    let recipe = prepare(&manifest)?;
    let opts = InitOptions {
        bin: choose_bin(&recipe, bin.as_deref())?,
        target: TargetSpec::parse(&target)?,
        base: Base::parse(&base)?,
        port,
        locked: recipe.files.contains_key("Cargo.lock"),
        llvm,
    };
    let text = dockerfile(&opts)?;
    let output = output.map(PathBuf::from).unwrap_or_else(|| root.join("Dockerfile"));
    if output.exists() && !force {
        return Err(format!("{} exists (--force replaces it)", output.display()));
    }
    fs::write(&output, text).map_err(|e| format!("{}: {e}", output.display()))?;
    let backend = if opts.llvm { "LLVM" } else { "the Forge backend" };
    println!("wrote {} (binary {}, {} runtime, compiled with {backend})", output.display(), opts.bin, base);
    let ignore = root.join(".dockerignore");
    if !ignore.exists() || force {
        fs::write(&ignore, DOCKERIGNORE).map_err(|e| format!("{}: {e}", ignore.display()))?;
        println!("wrote {}", ignore.display());
    }
    println!("next: forge docker build");
    Ok(())
}

// ---------------------------------------------------------------------------
// build

/// An image name from a package name: lowercase, `[a-z0-9._-]`.
fn image_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' })
        .collect();
    let s = s.trim_matches(|c: char| !c.is_ascii_alphanumeric()).to_string();
    if s.is_empty() { "app".into() } else { s }
}

/// `docker build` arguments for `forge docker build <args>`.
fn docker_build_args(args: &[String], default_tag: impl FnOnce(&Path) -> String) -> Result<Vec<String>, String> {
    let (mut tags, mut file, mut platform, mut context, mut forge_src) = (Vec::new(), None, None, None, None);
    let mut passthrough = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            passthrough.extend(args[i + 1..].iter().cloned());
            break;
        }
        if let Some(v) = take_value(args, &mut i, "--tag")? {
            tags.push(v);
        } else if let Some(v) = take_value(args, &mut i, "-t")? {
            tags.push(v);
        } else if let Some(v) = take_value(args, &mut i, "--file")? {
            file = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "-f")? {
            file = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--platform")? {
            platform = Some(v);
        } else if let Some(v) = take_value(args, &mut i, "--forge-src")? {
            forge_src = Some(v);
        } else if !a.starts_with('-') && context.is_none() {
            context = Some(a.to_string());
        } else {
            return Err(format!("unexpected argument {a} (docker's own options go after `--`)\n{USAGE}"));
        }
        i += 1;
    }
    let context = context.unwrap_or_else(|| ".".into());
    let file = file.unwrap_or_else(|| Path::new(&context).join("Dockerfile").to_string_lossy().into_owned());
    if !Path::new(&file).is_file() {
        return Err(format!("{file} not found: run `forge docker init` first"));
    }
    if tags.is_empty() {
        tags.push(default_tag(Path::new(&context)));
    }
    let mut out = vec!["build".to_string(), "--file".into(), file];
    for tag in tags {
        out.extend(["--tag".into(), tag]);
    }
    if let Some(p) = platform {
        out.extend(["--platform".into(), p]);
    }
    if let Some(src) = forge_src {
        out.extend(["--build-context".into(), format!("forge-src={src}")]);
    }
    out.extend(passthrough);
    out.push(context);
    Ok(out)
}

fn default_tag(context: &Path) -> String {
    let from_manifest = read_toml(&context.join("Cargo.toml"))
        .ok()
        .and_then(|(_, doc)| doc.get("package").and_then(|p| p.as_table_like()).and_then(|p| str_key(p, "name")).map(str::to_string));
    let name = from_manifest.or_else(|| {
        let dir = context.canonicalize().ok()?;
        dir.file_name()?.to_str().map(str::to_string)
    });
    format!("{}:latest", image_name(name.as_deref().unwrap_or("app")))
}

fn build_cmd(args: &[String]) -> i32 {
    let docker_args = match docker_build_args(args, default_tag) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("forge docker: {e}");
            return 2;
        }
    };
    let docker = std::env::var_os("FORGE_DOCKER").unwrap_or_else(|| "docker".into());
    eprintln!("forge docker: DOCKER_BUILDKIT=1 {} {}", docker.to_string_lossy(), docker_args.join(" "));
    match Command::new(&docker).args(&docker_args).env("DOCKER_BUILDKIT", "1").status() {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "forge docker: `{}` not found: install Docker (https://docs.docker.com/get-docker/) \
                 or set FORGE_DOCKER to its path",
                docker.to_string_lossy()
            );
            127
        }
        Err(e) => {
            eprintln!("forge docker: could not run {}: {e}", docker.to_string_lossy());
            1
        }
    }
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("forge-docker-unit-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            fs::create_dir_all(&d).unwrap();
            Dir(d)
        }

        fn write(&self, files: &[(&str, &str)]) {
            for (rel, text) in files {
                let p = self.0.join(rel);
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(p, text).unwrap();
            }
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn subcommand_help_prints_the_usage() {
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        for sub in ["init", "build", "prepare", "cook"] {
            for help in ["--help", "-h"] {
                assert_eq!(cmd(&a(&format!("{sub} {help}"))), 0, "forge docker {sub} {help}");
            }
        }
        assert_eq!(cmd(&a("cook --release --help")), 0);
        assert_eq!(cmd(&a("cook --bogus")), 1);
        assert_eq!(cmd(&a("nope --help")), 2);
    }

    const WORKSPACE: &[(&str, &str)] = &[
        ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\", \"app\"]\nexclude = [\"crates/ignored\"]\nresolver = \"2\"\n[workspace.dependencies]\nshared = { path = \"vendor/shared\" }\n"),
        ("Cargo.lock", "# lock\nversion = 4\n"),
        (".cargo/config.toml", "[build]\nrustflags = []\n"),
        ("rust-toolchain.toml", "[toolchain]\nchannel = \"stable\"\n"),
        ("crates/core/Cargo.toml", "[package]\nname = \"my-core\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nshared.workspace = true\n"),
        ("crates/core/build.rs", "fn main() { println!(\"real\"); }\n"),
        ("crates/core/src/lib.rs", "pub fn real() {}\n"),
        ("crates/core/src/bin/tool.rs", "fn main() {}\n"),
        ("crates/core/benches/speed.rs", "fn main() {}\n"),
        ("crates/core/tests/it/main.rs", "#[test] fn t() {}\n"),
        ("crates/derive/Cargo.toml", "[package]\nname = \"derive\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n"),
        ("crates/derive/src/lib.rs", "// real\n"),
        ("crates/ignored/Cargo.toml", "[package]\nname = \"ignored\"\nversion = \"0.1.0\"\n"),
        ("crates/ignored/src/lib.rs", ""),
        ("crates/notacrate/README.md", "no manifest\n"),
        ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"gen.rs\"\n[dependencies]\nmy-core = { path = \"../crates/core\" }\nderive = { path = \"../crates/derive\" }\nhelper = { path = \"../helper\" }\n[[bin]]\nname = \"server\"\npath = \"src/server.rs\"\n[[example]]\nname = \"demo\"\n"),
        ("app/gen.rs", "fn main() {}\n"),
        ("app/src/main.rs", "fn main() { println!(\"app\"); }\n"),
        ("app/src/server.rs", "fn main() {}\n"),
        ("app/examples/demo.rs", "fn main() {}\n"),
        ("app/examples/other.rs", "fn main() {}\n"),
        ("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("helper/src/lib.rs", "pub fn h() {}\n"),
        ("vendor/shared/Cargo.toml", "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("vendor/shared/src/lib.rs", ""),
    ];

    fn targets(recipe: &Recipe, pkg: &str) -> Vec<(TargetKind, String, String)> {
        let p = recipe.packages.iter().find(|p| p.name == pkg).unwrap_or_else(|| panic!("{pkg}: {recipe:?}"));
        p.targets.iter().map(|t| (t.kind, t.name.clone(), t.path.clone())).collect()
    }

    #[test]
    fn recipe_of_a_virtual_workspace() {
        let d = Dir::new("virtual");
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["app", "my-core", "derive", "helper", "shared"]);
        let files: Vec<&str> = r.files.keys().map(String::as_str).collect();
        assert_eq!(
            files,
            [
                ".cargo/config.toml",
                "Cargo.lock",
                "Cargo.toml",
                "app/Cargo.toml",
                "crates/core/Cargo.toml",
                "crates/derive/Cargo.toml",
                "helper/Cargo.toml",
                "rust-toolchain.toml",
                "vendor/shared/Cargo.toml",
            ]
        );
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        assert_eq!(
            targets(&r, "my-core"),
            [
                t(BuildScript, "build-script-build", "crates/core/build.rs"),
                t(Lib, "my_core", "crates/core/src/lib.rs"),
                t(Bin, "tool", "crates/core/src/bin/tool.rs"),
                t(Test, "it", "crates/core/tests/it/main.rs"),
                t(Bench, "speed", "crates/core/benches/speed.rs"),
            ]
        );
        assert_eq!(targets(&r, "derive"), [t(ProcMacro, "derive", "crates/derive/src/lib.rs")]);
        assert_eq!(
            targets(&r, "app"),
            [
                t(BuildScript, "build-script-build", "app/gen.rs"),
                t(Bin, "app", "app/src/main.rs"),
                t(Bin, "server", "app/src/server.rs"),
                t(Example, "demo", "app/examples/demo.rs"),
                t(Example, "other", "app/examples/other.rs"),
            ]
        );
        // The recipe holds no source.
        assert!(!r.to_json().contains("real"));
        assert_eq!(Recipe::from_json(&r.to_json()).unwrap(), r);
    }

    #[test]
    fn recipe_ignores_source_contents() {
        let d = Dir::new("determinism");
        d.write(WORKSPACE);
        let before = prepare(&d.0.join("Cargo.toml")).unwrap().to_json();
        d.write(&[("app/src/main.rs", "fn main() { println!(\"changed\"); }\n"), ("crates/core/src/lib.rs", "pub fn other() {}\n")]);
        assert_eq!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
        // A manifest change is a new recipe.
        d.write(&[("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n")]);
        assert_ne!(prepare(&d.0.join("Cargo.toml")).unwrap().to_json(), before);
    }

    #[test]
    fn recipe_of_a_single_package_with_declared_targets() {
        let d = Dir::new("single");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"solo\"\nversion = \"0.1.0\"\nautobins = false\nbuild = false\n[lib]\nname = \"solo_lib\"\npath = \"lib/mod.rs\"\n[[bin]]\nname = \"a\"\n[[bin]]\nname = \"b\"\npath = \"tools/b.rs\"\n"),
            ("build.rs", ""),
            ("src/main.rs", ""),
            ("src/bin/a/main.rs", ""),
            ("src/bin/ignored.rs", ""),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        assert_eq!(targets(&r, "solo"), [t(Lib, "solo_lib", "lib/mod.rs"), t(Bin, "a", "src/bin/a/main.rs"), t(Bin, "b", "tools/b.rs")]);
    }

    #[test]
    fn auto_discovery_defaults_follow_the_edition() {
        let d = Dir::new("auto-targets");
        d.write(&[
            ("src/main.rs", "fn main() {}\n"),
            ("src/bin/extra.rs", "fn main() {}\n"),
            ("src/declared.rs", "fn main() {}\n"),
            ("tests/extra.rs", "fn main() {}\n"),
            ("tests/declared.rs", "fn main() {}\n"),
        ]);
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        // 2015: a manually defined target of a kind turns that kind's
        // auto-discovery off by default.
        d.write(&[("Cargo.toml", "[package]\nname = \"old\"\nversion = \"0.1.0\"\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n[[test]]\nname = \"declared-test\"\npath = \"tests/declared.rs\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(targets(&r, "old"), [t(Bin, "declared-bin", "src/declared.rs"), t(Test, "declared-test", "tests/declared.rs")]);
        // 2018 and later always discover.
        d.write(&[("Cargo.toml", "[package]\nname = \"new\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n[[test]]\nname = \"declared-test\"\npath = \"tests/declared.rs\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(
            targets(&r, "new"),
            [
                t(Bin, "declared-bin", "src/declared.rs"),
                t(Bin, "extra", "src/bin/extra.rs"),
                t(Bin, "new", "src/main.rs"),
                t(Test, "declared-test", "tests/declared.rs"),
                t(Test, "extra", "tests/extra.rs"),
            ]
        );
        // An explicit `autobins` still wins.
        d.write(&[("Cargo.toml", "[package]\nname = \"forced\"\nversion = \"0.1.0\"\nautobins = true\n[[bin]]\nname = \"declared-bin\"\npath = \"src/declared.rs\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(
            targets(&r, "forced"),
            [
                t(Bin, "declared-bin", "src/declared.rs"),
                t(Bin, "extra", "src/bin/extra.rs"),
                t(Bin, "forced", "src/main.rs"),
                t(Test, "declared", "tests/declared.rs"),
                t(Test, "extra", "tests/extra.rs"),
            ]
        );
    }

    #[test]
    fn inline_target_arrays_turn_2015_auto_discovery_off_too() {
        let d = Dir::new("inline-targets");
        d.write(&[("src/lib.rs", ""), ("src/main.rs", "fn main() {}\n"), ("src/declared.rs", "fn main() {}\n"), ("src/bin/extra.rs", "fn main() {}\n")]);
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        // As `cargo metadata` reports: `bin = [{ ... }]` declares a binary
        // just as `[[bin]]` does.
        d.write(&[("Cargo.toml", "bin = [{ name = \"declared\", path = \"src/declared.rs\" }]\n[package]\nname = \"inline\"\nversion = \"0.1.0\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(targets(&r, "inline"), [t(Lib, "inline", "src/lib.rs"), t(Bin, "declared", "src/declared.rs")]);
        // `bin = []` declares none, and still turns discovery off.
        d.write(&[("Cargo.toml", "bin = []\n[package]\nname = \"empty\"\nversion = \"0.1.0\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(targets(&r, "empty"), [t(Lib, "empty", "src/lib.rs")]);
        // From 2018 on, neither does.
        d.write(&[("Cargo.toml", "bin = []\n[package]\nname = \"later\"\nversion = \"0.1.0\"\nedition = \"2018\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(targets(&r, "later"), [t(Lib, "later", "src/lib.rs"), t(Bin, "extra", "src/bin/extra.rs"), t(Bin, "later", "src/main.rs")]);
    }

    #[test]
    fn inherited_edition_selects_the_auto_discovery_default() {
        let d = Dir::new("inherited-edition");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"m\"]\n[workspace.package]\nedition = \"2015\"\n"),
            ("m/Cargo.toml", "[package]\nname = \"m\"\nversion = \"0.1.0\"\nedition.workspace = true\n[[bin]]\nname = \"declared\"\npath = \"src/declared.rs\"\n"),
            ("m/src/main.rs", "fn main() {}\n"),
            ("m/src/declared.rs", "fn main() {}\n"),
            ("m/src/bin/extra.rs", "fn main() {}\n"),
        ]);
        use TargetKind::*;
        let t = |k, n: &str, p: &str| (k, n.to_string(), p.to_string());
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(targets(&r, "m"), [t(Bin, "declared", "m/src/declared.rs")]);
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"m\"]\n[workspace.package]\nedition = \"2021\"\n")]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert_eq!(
            targets(&r, "m"),
            [t(Bin, "declared", "m/src/declared.rs"), t(Bin, "extra", "m/src/bin/extra.rs"), t(Bin, "m", "m/src/main.rs")]
        );
    }

    #[test]
    fn recipe_rejects_paths_out_of_the_workspace() {
        let bad = r#"{"files": {"../x": ""}, "forge_recipe": 1, "packages": []}"#;
        assert!(Recipe::from_json(bad).unwrap_err().contains("leaves the workspace"));
        let bad = r#"{"files": {}, "forge_recipe": 1, "packages": [{"name": "a", "manifest": "/etc/Cargo.toml", "targets": []}]}"#;
        assert!(Recipe::from_json(bad).is_err());
        assert!(Recipe::from_json(r#"{"forge_recipe": 99}"#).unwrap_err().contains("version 99"));
    }

    #[test]
    fn skeleton_has_every_target_and_keeps_existing_files() {
        let src = Dir::new("skel-src");
        src.write(WORKSPACE);
        let recipe = prepare(&src.0.join("Cargo.toml")).unwrap();
        let out = Dir::new("skel-out");
        out.write(&[("helper/src/lib.rs", "pub fn mine() {}\n")]);
        let sk = materialize(&recipe, &out.0).unwrap();
        for (rel, text) in &recipe.files {
            assert_eq!(&fs::read_to_string(out.0.join(rel)).unwrap(), text, "{rel}");
        }
        assert_eq!(fs::read_to_string(out.0.join("app/src/main.rs")).unwrap(), "fn main() {}\n");
        assert_eq!(fs::read_to_string(out.0.join("crates/derive/src/lib.rs")).unwrap(), "");
        assert_eq!(fs::read_to_string(out.0.join("crates/core/build.rs")).unwrap(), "fn main() {}\n");
        assert!(fs::read_to_string(out.0.join("crates/core/benches/speed.rs")).unwrap().contains("fn main"));
        // Not replaced.
        assert_eq!(fs::read_to_string(out.0.join("helper/src/lib.rs")).unwrap(), "pub fn mine() {}\n");
        assert!(!sk.stubs.contains(&out.0.join("helper/src/lib.rs")));
        sk.remove_stubs();
        assert!(!out.0.join("app/src").exists());
        assert!(!out.0.join("crates/core/tests").exists());
        assert!(out.0.join("app/Cargo.toml").is_file());
        assert!(out.0.join("helper/src/lib.rs").is_file());
    }

    #[test]
    fn forgetting_the_workspace_keeps_the_dependencies() {
        let d = Dir::new("forget");
        let recipe = Recipe {
            files: BTreeMap::new(),
            packages: vec![Package {
                name: "my-app".into(),
                manifest: "Cargo.toml".into(),
                targets: vec![
                    Target { kind: TargetKind::Lib, name: "my_app".into(), path: "src/lib.rs".into() },
                    Target { kind: TargetKind::Bin, name: "my-app".into(), path: "src/main.rs".into() },
                    Target { kind: TargetKind::Test, name: "serde".into(), path: "tests/serde.rs".into() },
                ],
            }],
        };
        let p = "target/release";
        let kept = [
            "target/release/.fingerprint/serde-0123456789abcdef/lib-serde",
            "target/release/.fingerprint/my-app-extra-0123456789abcdef/x",
            "target/release/deps/libserde-0123456789abcdef.rlib",
            "target/release/deps/libmy_app_extra-0123456789abcdef.rlib",
            "target/release/build/serde-0123456789abcdef/output",
            "target/release/build/serde/0123456789abcdef/out/libserde-0123456789abcdef.rlib",
            "target/release/build/my-app-extra/0123456789abcdef/out/x",
        ];
        let removed = [
            "target/release/.fingerprint/my-app-0123456789abcdef/bin-my-app",
            "target/release/build/my-app-fedcba9876543210/output",
            "target/release/deps/libmy_app-0123456789abcdef.rlib",
            "target/release/deps/libmy_app-0123456789abcdef.rmeta",
            "target/release/deps/my_app-0123456789abcdef",
            "target/release/deps/my_app-0123456789abcdef.d",
            "target/release/my-app",
            "target/release/my-app.d",
            "target/release/libmy_app.rlib",
            "target/release/build/my-app/0123456789abcdef/out/libmy_app-0123456789abcdef.rlib",
        ];
        let files: Vec<(&str, &str)> = kept.iter().chain(&removed).map(|f| (*f, "")).collect();
        d.write(&files);
        assert_eq!(forget_workspace(&d.0.join(p), &recipe, &d.0), removed.len());
        for f in kept {
            assert!(d.0.join(f).exists(), "{f}");
        }
        for f in removed {
            assert!(!d.0.join(f).exists(), "{f}");
        }
    }

    #[test]
    fn cook_arguments_go_to_forge_build() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let c = parse_cook(&s(&["--release", "--target=x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm", "--recipe-path", "r.json"])).unwrap();
        assert_eq!(c.recipe_path, "r.json");
        assert_eq!(c.profile_dir(), "release");
        assert_eq!(c.targets, ["x86_64-unknown-linux-musl"]);
        assert_eq!(c.build, s(&["--release", "--target", "x86_64-unknown-linux-musl", "--bin", "app", "-p", "core", "--features", "a,b", "--locked", "--llvm"]));
        assert_eq!(parse_cook(&s(&["--profile", "dev"])).unwrap().profile_dir(), "debug");
        assert_eq!(parse_cook(&s(&["--profile=dist"])).unwrap().profile_dir(), "dist");
        assert!(parse_cook(&s(&["--bogus"])).is_err());
        assert!(parse_cook(&s(&["--bin"])).is_err());
    }

    fn opts(target: &str, base: Base) -> InitOptions {
        InitOptions { bin: "srv".into(), target: TargetSpec::parse(target).unwrap(), base, port: Some(8080), locked: true, llvm: false }
    }

    /// The instructions of a Dockerfile: no comment, a continued line joined to its first.
    fn instructions(df: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut continued = false;
        for line in df.lines().filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty()) {
            let text = line.trim().trim_end_matches('\\').trim_end();
            match out.last_mut() {
                Some(last) if continued => *last = format!("{last} {text}"),
                _ => out.push(text.to_string()),
            }
            continued = line.trim_end().ends_with('\\');
        }
        out
    }

    #[test]
    fn dockerfiles_for_every_base_and_target() {
        for (llvm, base) in [false, true].into_iter().flat_map(|l| [Base::Scratch, Base::Distroless, Base::Alpine, Base::Debian].map(|b| (l, b))) {
            for target in ["musl", "gnu", "aarch64-unknown-linux-musl", "x86_64-unknown-linux-gnu"] {
                let static_bin = target.contains("musl");
                let df = dockerfile(&InitOptions { llvm, ..opts(target, base) });
                if !static_bin && matches!(base, Base::Scratch | Base::Alpine) {
                    assert!(df.is_err(), "{base:?} {target}");
                    continue;
                }
                let df = df.unwrap();
                assert!(df.starts_with("# syntax=docker/dockerfile:1\n"), "{df}");
                let flag = if llvm { " --llvm" } else { "" };
                let (cook, build) = (format!("forge docker cook --release{flag} --locked"), format!("forge build --release{flag} --locked"));
                for needle in [
                    "FROM scratch AS forge-src",
                    "ARG FORGE_SRC=https://github.com/0xtlt/forge.git#main",
                    "--mount=type=bind,from=forge-src,target=/opt/forge-src",
                    "AS planner",
                    "AS builder",
                    "AS runtime",
                    "forge docker prepare --recipe-path recipe.json",
                    "COPY --from=planner /app/recipe.json recipe.json",
                    "--mount=type=cache,id=forge-store,target=/root/.forge/store",
                    "--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry",
                    "--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git",
                    &cook,
                    &build,
                    "ENV PATH=/root/.forge/bin:$PATH",
                    "--bin srv",
                    "COPY --from=builder /out/srv /usr/local/bin/srv",
                    "EXPOSE 8080",
                    "ENTRYPOINT [\"/usr/local/bin/srv\"]",
                    "USER ",
                ] {
                    assert!(df.contains(needle), "{base:?} {target} llvm={llvm}: {needle}\n{df}");
                }
                // The recipe is cooked before the sources are copied.
                let cook = df.find("forge docker cook").unwrap();
                let copy = df[df.find("AS builder").unwrap()..].find("COPY . .").unwrap() + df.find("AS builder").unwrap();
                assert!(cook < copy);
                // Both commands of the builder are under the three cache mounts.
                let runs = instructions(&df);
                for command in ["forge docker cook", "forge build"] {
                    let run = runs.iter().find(|r| r.contains(command)).unwrap();
                    for id in ["forge-store", "cargo-registry", "cargo-git"] {
                        assert!(run.contains(&format!("--mount=type=cache,id={id},")), "{command}: {id}\n{df}");
                    }
                }
                let runtime = df.lines().find(|l| l.ends_with("AS runtime")).unwrap();
                let expected = match (base, static_bin) {
                    (Base::Scratch, _) => "FROM scratch",
                    (Base::Distroless, true) => "FROM gcr.io/distroless/static-debian12:nonroot",
                    (Base::Distroless, false) => "FROM gcr.io/distroless/cc-debian12:nonroot",
                    (Base::Alpine, _) => "FROM alpine:",
                    (Base::Debian, _) => "FROM debian:bookworm-slim",
                };
                assert!(runtime.starts_with(expected), "{runtime}");
                // The standard library of the target goes to the toolchain that compiles.
                let add = if llvm { "RUN rustup target add " } else { "RUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\" " };
                match target {
                    "musl" => assert!(df.contains("--target \"$(uname -m)-unknown-linux-musl\"") && df.contains(&format!("{add}\"$(uname -m)-unknown-linux-musl\"\n")), "{df}"),
                    "gnu" => assert!(!df.contains("--target ") && !df.contains("rustup target add") && df.contains("cp target/release/srv /out/srv")),
                    t => assert!(df.contains(&format!("--target {t}")) && df.contains(&format!("{add}{t}\n")) && df.contains(&format!("cp target/{t}/release/srv"))),
                }
            }
        }
        for llvm in [false, true] {
            let mut o = opts("musl", Base::Scratch);
            (o.port, o.locked, o.llvm) = (None, false, llvm);
            let df = dockerfile(&o).unwrap();
            let flag = if llvm { " --llvm" } else { "" };
            assert!(!df.contains("EXPOSE") && !df.contains("--locked --target"), "{df}");
            assert!(df.contains(&format!("cook --release{flag} --target")) && df.contains(&format!("forge build --release{flag} --target")), "{df}");
        }
    }

    #[test]
    fn the_forge_backend_is_built_and_installed_by_default() {
        let df = dockerfile(&opts("musl", Base::Distroless)).unwrap();
        let runs = instructions(&df);
        // Nothing is compiled with LLVM: the flag is in a comment only.
        assert!(runs.iter().all(|r| !r.contains("--llvm")), "{df}");
        let position = |needle: &str| runs.iter().position(|r| r.contains(needle)).unwrap_or_else(|| panic!("{needle}\n{df}"));
        // The nightly once, shared by the stage that builds and the one that compiles.
        let toolchain = position("FROM ${RUST_IMAGE} AS forge-toolchain");
        assert_eq!(runs[toolchain + 2], "RUN rustup toolchain install \"$FORGE_TOOLCHAIN\" --profile minimal");
        assert_eq!(runs.iter().filter(|r| r.contains("rustup toolchain install")).count(), 1);
        let stage = position("FROM forge-toolchain AS forge-build");
        let components = position("RUN rustup component add --toolchain \"$FORGE_TOOLCHAIN\" rustc-dev llvm-tools");
        let build = position("cargo +\"$FORGE_TOOLCHAIN\" build --release --locked");
        let forge = runs.iter().position(|r| r == "FROM forge-toolchain AS forge").unwrap();
        let setup = position("/opt/forge/forge setup --backend /opt/forge/librustc_codegen_forge.so");
        assert!(toolchain < stage && stage < components && components < build && build < forge && forge < setup, "{df}");
        // The driver and the plugin, from the checkout that is mounted, not copied.
        let cargo = &runs[build];
        for needle in [
            "--mount=type=bind,from=forge-src,target=/opt/forge-src",
            "--mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry",
            "--mount=type=cache,id=cargo-git,target=/usr/local/cargo/git",
            "--mount=type=cache,id=forge-src-target,target=/opt/forge-target",
            "--manifest-path /opt/forge-src/Cargo.toml --target-dir /opt/forge-target -p forge-tool -p rustc_codegen_forge",
            "install -D -m 755 -t /opt/forge /opt/forge-target/release/forge /opt/forge-target/release/librustc_codegen_forge.so",
        ] {
            assert!(cargo.contains(needle), "{needle}\n{cargo}");
        }
        // `forge setup` reads them from the build stage, and `forge doctor` checks the result.
        assert!(runs[setup].starts_with("RUN --mount=type=bind,from=forge-build,source=/opt/forge,target=/opt/forge "), "{}", runs[setup]);
        assert!(runs[setup].ends_with("&& forge doctor"), "{}", runs[setup]);
        assert!(position("ENV PATH=/root/.forge/bin:$PATH") < setup);
        // The builder compiles with that nightly: its musl standard library.
        let builder = position("FROM forge AS builder");
        let target = position("RUN rustup target add --toolchain \"$FORGE_TOOLCHAIN\"");
        assert!(builder < target && runs[target - 1] == "ARG FORGE_TOOLCHAIN" && target < position("forge docker cook"), "{df}");
        assert!(runs.iter().all(|r| !r.starts_with("COPY --from=forge-build")), "{df}");
        // The same file for both architectures: no triple, no platform.
        assert!(!df.contains("aarch64") || df.lines().filter(|l| l.contains("aarch64")).all(|l| l.starts_with('#')), "{df}");
        assert!(runs.iter().all(|r| !r.contains("x86_64") && !r.contains("--platform")), "{df}");
    }

    #[test]
    fn llvm_is_an_opt_in_that_builds_the_driver_alone() {
        let df = dockerfile(&InitOptions { llvm: true, ..opts("musl", Base::Distroless) }).unwrap();
        let runs = instructions(&df);
        for absent in ["rustc_codegen_forge", "forge setup", "forge doctor", "rustc-dev", "forge-toolchain"] {
            assert!(runs.iter().all(|r| !r.contains(absent)), "{absent}\n{df}");
        }
        assert!(df.contains("--target-dir /opt/forge-target -p forge-tool \\\n"), "{df}");
        assert!(df.contains("COPY --from=forge-build /root/.forge/bin/forge /root/.forge/bin/forge"), "{df}");
        // The image's own toolchain compiles: `forge` is copied into a fresh image.
        assert_eq!(runs.iter().filter(|r| *r == "FROM ${RUST_IMAGE} AS forge" || *r == "FROM ${RUST_IMAGE} AS forge-build").count(), 2);
        assert!(df.contains("RUN rustup target add \"$(uname -m)-unknown-linux-musl\"\n"), "{df}");
        assert_eq!(runs.iter().filter(|r| r.contains(" --llvm ")).count(), 2, "{df}");
    }

    #[cfg(unix)]
    #[test]
    fn skeleton_never_writes_through_a_symlink() {
        use std::os::unix::fs::symlink;
        let src = Dir::new("link-src");
        src.write(WORKSPACE);
        let recipe = prepare(&src.0.join("Cargo.toml")).unwrap();
        // A directory on the way is a link out of the cooking directory.
        let outside = Dir::new("link-outside");
        let out = Dir::new("link-parent");
        symlink(&outside.0, out.0.join("app")).unwrap();
        let err = materialize(&recipe, &out.0).unwrap_err();
        assert!(err.contains("symbolic link"), "{err}");
        assert!(fs::read_dir(&outside.0).unwrap().next().is_none(), "wrote through the link");
        // A file that is a link leading nowhere.
        let out = Dir::new("link-dangling");
        symlink(outside.0.join("evil"), out.0.join("Cargo.lock")).unwrap();
        let err = materialize(&recipe, &out.0).unwrap_err();
        assert!(err.contains("dangling"), "{err}");
        assert!(!outside.0.join("evil").exists());
        // A link deeper down, to a directory that does exist.
        let out = Dir::new("link-deep");
        fs::create_dir_all(out.0.join("crates/core")).unwrap();
        symlink(&outside.0, out.0.join("crates/core/src")).unwrap();
        assert!(materialize(&recipe, &out.0).is_err());
        assert!(fs::read_dir(&outside.0).unwrap().next().is_none());
    }

    #[test]
    fn forgetting_keeps_a_registry_crate_with_a_workspace_name() {
        let d = Dir::new("forget-same-name");
        let recipe = Recipe {
            files: BTreeMap::new(),
            packages: vec![Package {
                name: "memchr".into(),
                manifest: "vendor/memchr/Cargo.toml".into(),
                targets: vec![
                    Target { kind: TargetKind::BuildScript, name: "build-script-build".into(), path: "vendor/memchr/build.rs".into() },
                    Target { kind: TargetKind::Lib, name: "memchr".into(), path: "vendor/memchr/src/lib.rs".into() },
                ],
            }],
        };
        let check = |h: &str, dep: &str| format!(r#"{{"local":[{{"CheckDepInfo":{{"dep_info":"release/.fingerprint/memchr-{h}/{dep}","checksum":false}}}}]}}"#);
        let (reg, ours, unknown) = ("1111111111111111", "2222222222222222", "3333333333333333");
        let p = "target/release";
        let reg_json = check(reg, "dep-lib-memchr");
        let ours_json = check(ours, "dep-lib-memchr");
        let reg_d = format!("/x/deps/memchr-{reg}.d: /cargo/registry/src/memchr-2.7.4/src/lib.rs\n\n/cargo/registry/src/memchr-2.7.4/src/lib.rs:\n");
        d.write(&[
            // The registry's: its dep-info tracks no file.
            (&format!("{p}/.fingerprint/memchr-{reg}/lib-memchr.json") as &str, &reg_json as &str),
            (&format!("{p}/.fingerprint/memchr-{reg}/dep-lib-memchr"), "\u{1}\0\0\0\u{ff}\u{1}\0\0\0\0\0\0\0\0"),
            (&format!("{p}/deps/libmemchr-{reg}.rlib"), ""),
            (&format!("{p}/deps/memchr-{reg}.d"), &reg_d),
            // Its build script's run, fingerprinted by version (new layout).
            (&format!("{p}/build/memchr/4444444444444444/fingerprint/run-build-script-build-script-build.json"), r#"{"local":[{"Precalculated":"2.7.4"}]}"#),
            (&format!("{p}/build/memchr/4444444444444444/out/x"), ""),
            // The stub's.
            (&format!("{p}/.fingerprint/memchr-{ours}/lib-memchr.json"), &ours_json),
            (&format!("{p}/.fingerprint/memchr-{ours}/dep-lib-memchr"), "\u{1}\0\0\0\u{ff}\u{1}\u{1}\0\0\0\0\u{a}\0\0\0src/lib.rs\0\0\0\0\0"),
            (&format!("{p}/deps/libmemchr-{ours}.rlib"), ""),
            (&format!("{p}/build/memchr/5555555555555555/fingerprint/run-build-script-build-script-build.json"), r#"{"local":[{"Precalculated":"1796369102.205760435s (build.rs)"}]}"#),
            // No fingerprint at all: removed.
            (&format!("{p}/deps/libmemchr-{unknown}.rlib"), ""),
        ]);
        assert_eq!(forget_workspace(&d.0.join(p), &recipe, &d.0), 4);
        assert!(d.0.join(format!("{p}/.fingerprint/memchr-{reg}/lib-memchr.json")).exists());
        assert!(d.0.join(format!("{p}/deps/libmemchr-{reg}.rlib")).exists());
        assert!(d.0.join(format!("{p}/build/memchr/4444444444444444/out/x")).exists());
        assert!(!d.0.join(format!("{p}/.fingerprint/memchr-{ours}")).exists());
        assert!(!d.0.join(format!("{p}/deps/libmemchr-{ours}.rlib")).exists());
        assert!(!d.0.join(format!("{p}/build/memchr/5555555555555555")).exists());
        assert!(!d.0.join(format!("{p}/deps/libmemchr-{unknown}.rlib")).exists());
    }

    #[test]
    fn cook_fails_when_the_dependencies_were_built_elsewhere() {
        let d = Dir::new("cooked");
        let recipe = Recipe {
            packages: vec![Package { name: "app".into(), manifest: "Cargo.toml".into(), targets: Vec::new() }],
            ..Default::default()
        };
        let lock = "version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n[[package]]\nname = \"tinydep\"\nversion = \"0.1.0\"\n";
        let release = d.0.join("target/release");
        fs::create_dir_all(&release).unwrap();
        let dirs = [release.clone()];
        let cook = |lock: &str| {
            let (cooked, _) = forget_stubs(&dirs, &recipe, &d.0);
            check_cooked(&recipe, lock, cooked, &release)
        };
        // Only lock files: a cargo that keeps its units elsewhere.
        d.write(&[("target/release/.cargo-lock", "")]);
        let err = cook(lock).unwrap_err();
        assert!(err.contains("1 dependencies") && err.contains("FORGE_CARGO"), "{err}");
        // No dependency: nothing to cook.
        assert!(cook("version = 4\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n").is_ok());
        // Dependencies that are all dev-only or for another target: only the
        // stub was compiled. Its outputs are removed, and that is no failure.
        let stub = "target/release/.fingerprint/app-0123456789abcdef";
        d.write(&[(&format!("{stub}/bin-app.json") as &str, "{}")]);
        assert!(cook(lock).is_ok());
        assert!(!d.0.join(stub).exists());
        // Cargo's two layouts.
        d.write(&[("target/release/build/tinydep/0123456789abcdef/fingerprint/run.json", "{}")]);
        assert!(cook(lock).is_ok());
        fs::remove_dir_all(release.join("build")).unwrap();
        d.write(&[("target/release/.fingerprint/tinydep-0123456789abcdef/lib-tinydep.json", "{}")]);
        assert!(cook(lock).is_ok());
    }

    #[test]
    fn the_build_dir_comes_from_the_configuration() {
        if std::env::var_os("CARGO_BUILD_BUILD_DIR").is_some() {
            return;
        }
        let d = Dir::new("build-dir");
        let c = CookArgs { target_dir: Some("out".into()), ..Default::default() };
        assert_eq!(c.build_dir(&d.0), Some(d.0.join("out")));
        d.write(&[(".cargo/config.toml", "[build]\nbuild-dir = \"{workspace-root}/inter\"\n")]);
        assert_eq!(c.build_dir(&d.0), Some(d.0.join("inter")));
        d.write(&[(".cargo/config.toml", "[build]\nbuild-dir = \"inter\"\n")]);
        assert_eq!(c.build_dir(&d.0), Some(d.0.join("inter")));
        d.write(&[(".cargo/config.toml", "[build]\nbuild-dir = \"/b/{workspace-path-hash}\"\n")]);
        assert_eq!(c.build_dir(&d.0), None);
    }

    #[test]
    fn member_globs() {
        let pkg = |name: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n");
        let d = Dir::new("globs");
        let (a, b, c, x, t1, t2) = (pkg("a"), pkg("b"), pkg("c"), pkg("x"), pkg("tool1"), pkg("tool9"));
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/**\", \"tools/tool[0-5]\"]\nexclude = [\"crates/legacy/*\", \"crates/b\"]\n"),
            ("crates/a/Cargo.toml", &a),
            ("crates/nested/deep/c/Cargo.toml", &c),
            ("crates/b/Cargo.toml", &b),
            ("crates/legacy/x/Cargo.toml", &x),
            ("tools/tool1/Cargo.toml", &t1),
            ("tools/tool9/Cargo.toml", &t2),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: BTreeSet<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        // Cargo reads `exclude` literally: `crates/legacy/*` is no glob, so `crates/legacy/x` stays.
        assert_eq!(names, BTreeSet::from(["a", "c", "x", "tool1"]));
        assert!(wildcard(b"[!a-c]x?", b"dxy") && !wildcard(b"[!a-c]x?", b"bxy") && wildcard(b"[ab]*", b"b1"));
    }

    #[test]
    fn exclude_is_literal_and_a_listed_member_stays() {
        let pkg = |name: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n");
        let d = Dir::new("exclude-literal");
        d.write(&[
            // `crates/b*` is no glob to Cargo, and the hand-listed `crates/a`
            // is a member although `exclude` names it.
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\", \"crates/a\"]\nexclude = [\"crates/a\", \"crates/b*\"]\n"),
            ("crates/a/Cargo.toml", &pkg("a")),
            ("crates/a/src/lib.rs", ""),
            ("crates/b/Cargo.toml", &pkg("b")),
            ("crates/b/src/lib.rs", ""),
            ("crates/bb/Cargo.toml", &pkg("bb")),
            ("crates/bb/src/lib.rs", ""),
        ]);
        let names = |r: &Recipe| -> Vec<String> { r.packages.iter().map(|p| p.name.clone()).collect() };
        assert_eq!(names(&prepare(&d.0.join("Cargo.toml")).unwrap()), ["a", "b", "bb"]);
        // Without the hand-listed member, `crates/a` is excluded.
        d.write(&[("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/a\", \"crates/b*\"]\n")]);
        assert_eq!(names(&prepare(&d.0.join("Cargo.toml")).unwrap()), ["b", "bb"]);
    }

    #[test]
    fn a_workspace_dependency_no_one_inherits_is_not_a_package() {
        let d = Dir::new("ws-dep-unused");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n[workspace.dependencies]\nhelper = { path = \"helper\" }\n"),
            ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n"),
            ("app/src/main.rs", "fn main() {}\n"),
            ("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n"),
            ("helper/src/bin/helperbin.rs", "fn main() {}\n"),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["app"]);
        assert!(!r.files.contains_key("helper/Cargo.toml"));
        // The image ships the workspace's binary, not an unused dependency's.
        assert_eq!(choose_bin(&r, None).unwrap(), "app");
    }

    #[test]
    fn a_workspace_dependency_inherited_via_dev_dependencies_underscore_stays() {
        let d = Dir::new("ws-dep-dev-underscore");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n[workspace.dependencies]\nhelper = { path = \"helper\" }\n"),
            ("app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dev_dependencies]\nhelper = { workspace = true }\n"),
            ("app/src/main.rs", "fn main() {}\n"),
            ("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n"),
            ("helper/src/lib.rs", "pub fn help() {}\n"),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: BTreeSet<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["app", "helper"]));
        assert!(r.files.contains_key("helper/Cargo.toml"));
    }

    #[test]
    fn a_patched_crate_is_kept_whole() {
        let d = Dir::new("patch");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nserde = \"1\"\n[patch.crates-io]\nserde = { path = \"patches/serde\" }\n"),
            ("src/main.rs", "fn main() {}\n"),
            ("patches/serde/Cargo.toml", "[package]\nname = \"serde\"\nversion = \"1.0.999\"\n[dependencies]\nhelper = { path = \"../helper\" }\n"),
            ("patches/serde/src/lib.rs", "pub trait Serialize {}\n"),
            ("patches/serde/target/junk", "x"),
            ("patches/helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n"),
            ("patches/helper/src/lib.rs", "pub fn help() {}\n"),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["app"]);
        assert_eq!(r.files["patches/serde/src/lib.rs"], "pub trait Serialize {}\n");
        assert_eq!(r.files["patches/helper/src/lib.rs"], "pub fn help() {}\n");
        assert!(!r.files.contains_key("patches/serde/target/junk"));
        let out = Dir::new("patch-out");
        let sk = materialize(&r, &out.0).unwrap();
        sk.remove_stubs();
        assert_eq!(fs::read_to_string(out.0.join("patches/serde/src/lib.rs")).unwrap(), "pub trait Serialize {}\n");
    }

    #[test]
    fn a_path_dependency_that_is_a_workspace_inherits_from_it() {
        let d = Dir::new("nested-workspace");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\nfoo = { path = \"vendor/foo\" }\n"),
            ("src/main.rs", "fn main() {}\n"),
            (
                "vendor/foo/Cargo.toml",
                "[package]\nname = \"foo\"\nversion = \"0.1.0\"\n[workspace]\n[workspace.dependencies]\nbar = { path = \"bar\" }\nunused = { path = \"unused\" }\n[dependencies]\nbar.workspace = true\n",
            ),
            ("vendor/foo/src/lib.rs", ""),
            ("vendor/foo/bar/Cargo.toml", "[package]\nname = \"bar\"\nversion = \"0.1.0\"\n"),
            ("vendor/foo/bar/src/lib.rs", ""),
            ("vendor/foo/unused/Cargo.toml", "[package]\nname = \"unused\"\nversion = \"0.1.0\"\n"),
            ("vendor/foo/unused/src/lib.rs", ""),
        ]);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert!(names.contains(&"bar"), "{names:?}");
        // Only what foo inherits: an unused `[workspace.dependencies]` entry is no package.
        assert!(!names.contains(&"unused"), "{names:?}");
        // Cargo resolves the workspace the recipe rebuilds.
        let out = Dir::new("nested-workspace-out");
        materialize(&r, &out.0).unwrap();
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());
        let meta = Command::new(&cargo)
            .args(["metadata", "--offline", "--format-version", "1", "--manifest-path"])
            .arg(out.0.join("Cargo.toml"))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&meta.stderr);
        assert!(meta.status.success(), "cargo metadata failed: {stderr}");
    }

    #[test]
    fn dockerfile_values_are_checked() {
        for bad in ["a b", "a;rm -rf /", "$(id)", "../x", "a/b", "-x", "a\"b", "", "a\nRUN x"] {
            let mut o = opts("musl", Base::Distroless);
            o.bin = bad.into();
            assert!(dockerfile(&o).is_err(), "bin {bad:?}");
            assert!(check_bin(bad).is_err());
        }
        for bad in ["x86_64 linux", "$(uname)", "a;b", "a/b", "../x", "-x", "", "x\"y", "a`b`"] {
            assert!(TargetSpec::parse(bad).is_err(), "target {bad:?}");
            let o = InitOptions { bin: "srv".into(), target: TargetSpec::Triple(bad.into()), base: Base::Debian, port: None, locked: false, llvm: false };
            assert!(dockerfile(&o).is_err(), "target {bad:?}");
        }
        assert!(TargetSpec::parse("thumbv7em-none-eabihf").is_ok() && check_bin("my-app_2").is_ok());
        assert!(parse_port("0").is_err() && parse_port("70000").is_err() && parse_port("8080") == Ok(8080));
        let mut o = opts("gnu", Base::Debian);
        o.port = Some(0);
        assert!(dockerfile(&o).is_err());
    }

    #[test]
    fn binary_choice() {
        let d = Dir::new("bins");
        d.write(WORKSPACE);
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        assert!(choose_bin(&r, None).unwrap_err().contains("app, server, tool"));
        assert_eq!(choose_bin(&r, Some("server")).unwrap(), "server");
        assert!(choose_bin(&r, Some("nope")).is_err());
        let d = Dir::new("bins-root");
        d.write(&[
            ("Cargo.toml", "[package]\nname = \"root\"\nversion = \"0.1.0\"\ndefault-run = \"b\"\n"),
            ("src/main.rs", ""),
            ("src/bin/b.rs", ""),
        ]);
        assert_eq!(choose_bin(&prepare(&d.0.join("Cargo.toml")).unwrap(), None).unwrap(), "b");
    }

    #[test]
    fn docker_build_arguments() {
        let d = Dir::new("build-args");
        d.write(&[("Dockerfile", "FROM scratch\n")]);
        let ctx = d.0.to_str().unwrap().to_string();
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let args = docker_build_args(&s(&["-t", "me/app:1", "--platform=linux/arm64", "--forge-src", "../forge", &ctx, "--", "--no-cache", "--build-arg", "X=1"]), |_| unreachable!()).unwrap();
        let file = d.0.join("Dockerfile").display().to_string();
        let expected = ["build", "--file", &file, "--tag", "me/app:1", "--platform", "linux/arm64", "--build-context", "forge-src=../forge", "--no-cache", "--build-arg", "X=1", &ctx];
        assert_eq!(args, s(&expected));
        let args = docker_build_args(&s(&[&ctx]), |_| "x:latest".into()).unwrap();
        assert_eq!(args[4], "x:latest");
        // `docker build --tag` is a list: every tag is kept, in order.
        let args = docker_build_args(&s(&["-t", "me/app:1", "--tag=me/app:2", &ctx]), |_| unreachable!()).unwrap();
        let expected = ["build", "--file", &file, "--tag", "me/app:1", "--tag", "me/app:2", &ctx];
        assert_eq!(args, s(&expected));
        assert!(docker_build_args(&s(&["/nonexistent-forge-dir"]), |_| String::new()).unwrap_err().contains("forge docker init"));
        assert_eq!(image_name("My_Crate!"), "my_crate");
        assert_eq!(image_name("--"), "app");
    }

    /// The recursive matcher `wildcard` replaced: the reference for short
    /// inputs.
    fn wildcard_reference(pattern: &[u8], name: &[u8]) -> bool {
        match (pattern.first(), name.first()) {
            (None, None) => true,
            (Some(b'*'), _) => wildcard_reference(&pattern[1..], name) || (!name.is_empty() && wildcard_reference(pattern, &name[1..])),
            (Some(b'?'), Some(_)) => wildcard_reference(&pattern[1..], &name[1..]),
            (Some(b'['), Some(&n)) => match class(&pattern[1..], n) {
                Some((true, rest)) => wildcard_reference(rest, &name[1..]),
                Some((false, _)) => false,
                None => n == b'[' && wildcard_reference(&pattern[1..], &name[1..]),
            },
            (Some(p), Some(n)) if p == n => wildcard_reference(&pattern[1..], &name[1..]),
            _ => false,
        }
    }

    #[test]
    fn globs_match_like_the_recursive_matcher() {
        let mut rng = crate::fuzz::Rng::new(0x610b);
        let alphabet = b"ab*?[]!^-/";
        let word = |rng: &mut crate::fuzz::Rng, n: usize, from: &[u8]| -> String { (0..rng.below(n)).map(|_| from[rng.below(from.len())] as char).collect() };
        for _ in 0..20_000 * crate::fuzz::scale() {
            let p = word(&mut rng, 9, alphabet);
            let n = word(&mut rng, 7, b"ab[]-");
            assert_eq!(wildcard(p.as_bytes(), n.as_bytes()), wildcard_reference(p.as_bytes(), n.as_bytes()), "{p:?} {n:?}");
        }
    }

    #[test]
    fn adversarial_globs_finish_quickly() {
        // Exponential for the old recursive matcher; also one recursion
        // level per byte or component.
        let name = "a".repeat(10_000);
        let pattern = "*a".repeat(5_000) + "b";
        assert!(!wildcard(pattern.as_bytes(), name.as_bytes()));
        assert!(wildcard(&b"*".repeat(1 << 20), b"x"));
    }

    #[cfg(unix)]
    #[test]
    fn a_member_behind_a_symlinked_directory_is_found() {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());
        for (tag, pattern) in [("literal", "crates/x"), ("glob", "crates/*")] {
            let d = Dir::new(&format!("symlink-member-{tag}"));
            d.write(&[
                ("Cargo.toml", &format!("[workspace]\nmembers = [\"{pattern}\"]\n")),
                ("shared/x/Cargo.toml", "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
                ("shared/x/src/lib.rs", ""),
            ]);
            fs::create_dir_all(d.0.join("crates")).unwrap();
            std::os::unix::fs::symlink(d.0.join("shared/x"), d.0.join("crates/x")).unwrap();
            let r = prepare(&d.0.join("Cargo.toml")).unwrap();
            let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(names, ["x"], "{tag}");
            assert!(r.files.contains_key("crates/x/Cargo.toml"), "{tag}: {:?}", r.files.keys().collect::<Vec<_>>());
            assert!(!r.files.contains_key("shared/x/Cargo.toml"), "{tag}");
            assert_eq!(r.packages[0].manifest, "crates/x/Cargo.toml", "{tag}");
            // Materialize into a genuinely empty directory (no pre-existing symlink),
            // as in a Docker builder stage, and verify Cargo loads the workspace.
            let out = Dir::new(&format!("symlink-member-out-{tag}"));
            materialize(&r, &out.0).unwrap();
            assert!(out.0.join("crates/x/Cargo.toml").is_file(), "{tag}");
            assert!(out.0.join("crates/x/src/lib.rs").is_file(), "{tag}");
            let meta = Command::new(&cargo)
                .args(["metadata", "--no-deps", "--offline", "--format-version", "1", "--manifest-path"])
                .arg(out.0.join("Cargo.toml"))
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&meta.stdout);
            let stderr = String::from_utf8_lossy(&meta.stderr);
            assert!(meta.status.success(), "{tag}: cargo metadata failed:\n{stdout}{stderr}");
            assert!(stdout.contains("\"name\":\"x\""), "{tag}: {stdout}");
        }
        // `**` also traverses a symlinked intermediate directory.
        let d = Dir::new("symlink-member-globstar");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/**/x\"]\n"),
            ("shared/x/Cargo.toml", "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            ("shared/x/src/lib.rs", ""),
        ]);
        fs::create_dir_all(d.0.join("crates")).unwrap();
        std::os::unix::fs::symlink(d.0.join("shared"), d.0.join("crates/link")).unwrap();
        let r = prepare(&d.0.join("Cargo.toml")).unwrap();
        let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["x"]);
        assert!(r.files.contains_key("crates/link/x/Cargo.toml"));
        let out = Dir::new("symlink-member-out-globstar");
        materialize(&r, &out.0).unwrap();
        let meta = Command::new(&cargo)
            .args(["metadata", "--no-deps", "--offline", "--format-version", "1", "--manifest-path"])
            .arg(out.0.join("Cargo.toml"))
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&meta.stdout);
        let stderr = String::from_utf8_lossy(&meta.stderr);
        assert!(meta.status.success(), "globstar: cargo metadata failed:\n{stdout}{stderr}");
        assert!(stdout.contains("\"name\":\"x\""), "globstar: {stdout}");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_cycle_and_broken_symlink_are_handled() {
        let d = Dir::new("symlink-cycle");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/**\"]\n"),
            ("crates/a/Cargo.toml", "[package]\nname = \"a\"\nversion = \"0.1.0\"\n"),
            ("crates/a/src/lib.rs", ""),
        ]);
        // crates/loop is the workspace root again: ** must not walk it forever.
        std::os::unix::fs::symlink(&d.0, d.0.join("crates/loop")).unwrap();
        // A broken symlink must be ignored cleanly by both glob and literal expansion.
        std::os::unix::fs::symlink(d.0.join("does-not-exist"), d.0.join("crates/broken")).unwrap();
        let found = expand_members(&d.0, "crates/**");
        assert!(found.contains(&"crates/a".to_string()), "{found:?}");
        assert!(!found.contains(&"crates/broken".to_string()), "{found:?}");
        assert!(found.len() < 20, "{found:?}");
        for pattern in ["crates/*", "crates/**", "crates/broken"] {
            let ws = format!("[workspace]\nmembers = [\"crates/a\", \"{pattern}\"]\n");
            fs::write(d.0.join("Cargo.toml"), ws).unwrap();
            let r = prepare(&d.0.join("Cargo.toml")).unwrap();
            let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(names, ["a"], "{pattern}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_escaping_the_workspace_is_left_out() {
        let outside = Dir::new("symlink-outside-pkg");
        outside.write(&[
            ("Cargo.toml", "[package]\nname = \"ext\"\nversion = \"0.1.0\"\n"),
            ("src/lib.rs", ""),
        ]);
        let d = Dir::new("symlink-escape-ws");
        d.write(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\n"),
            ("crates/ok/Cargo.toml", "[package]\nname = \"ok\"\nversion = \"0.1.0\"\n"),
            ("crates/ok/src/lib.rs", ""),
        ]);
        std::os::unix::fs::symlink(&outside.0, d.0.join("crates/ext")).unwrap();
        for pattern in ["crates/*", "crates/ext", "crates/**"] {
            fs::write(d.0.join("Cargo.toml"), format!("[workspace]\nmembers = [\"crates/ok\", \"{pattern}\"]\n")).unwrap();
            let r = prepare(&d.0.join("Cargo.toml")).unwrap();
            let names: Vec<&str> = r.packages.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(names, ["ok"], "{pattern}");
            assert!(!r.files.contains_key("crates/ext/Cargo.toml"), "{pattern}");
        }
    }
}
