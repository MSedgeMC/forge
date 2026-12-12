//! `forge unused` and `forge outdated`: dependency hygiene without plugins.
//!
//! ```text
//! forge unused   [--manifest-path PATH] [--workspace] [--json]
//! forge outdated [--manifest-path PATH] [--workspace] [--root-deps-only] [--offline] [--json]
//! ```
//!
//! `unused` (like cargo-machete) reads each package's dependency tables and
//! looks for every dependency's crate name in the package's Rust sources:
//! paths (`name::item`, `::name`), `use` trees, `extern crate`, attribute
//! paths (`#[name::main]`) and string paths (`with = "name"`). Doc comments
//! count (doctests use dev-dependencies); other comments do not. Nothing is
//! compiled, so a dependency that is only needed for its side effects
//! (features, linking) is reported: list it under
//! `[package.metadata.forge.unused] ignored = [...]` or end its line with
//! `# forge-unused: ignore`.
//!
//! `outdated` (like cargo-outdated) compares each crates.io dependency's
//! locked version with the newest release its requirement accepts
//! (Compat) and the newest stable release, or the newest pre-release
//! if the crate has no stable release (Latest), from the crates.io
//! sparse index. Responses are cached in `$FORGE_HOME/index-cache`;
//! `--offline` reads that cache and Cargo's own index cache instead.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

use crate::audit::{Lockfile, Paint, cargo_home, find_upwards, is_crates_io_registry_dir, pad, parse_lockfile, valid_crate_name};
use crate::semver::{Version, VersionReq};

// ---------------------------------------------------------------- manifests

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Normal,
    Dev,
    Build,
}

impl Kind {
    fn table(self) -> &'static str {
        match self {
            Kind::Normal => "dependencies",
            Kind::Dev => "dev-dependencies",
            Kind::Build => "build-dependencies",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Normal => "normal",
            Kind::Dev => "dev",
            Kind::Build => "build",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Registry,
    /// An alternative registry (not crates.io).
    OtherRegistry,
    Path,
    Git,
}

#[derive(Clone, Debug)]
pub struct Dep {
    /// The key in the table: the name the code uses (with `_` for `-`).
    pub key: String,
    /// The crate on the registry (`package = "..."`, or the key).
    pub package: String,
    pub kind: Kind,
    pub req: Option<String>,
    pub source: Source,
    /// The directory of a path dependency.
    pub path: Option<PathBuf>,
    pub target: Option<String>,
    pub line: usize,
    /// `# forge-unused: ignore` on its line or the line before.
    pub ignored: bool,
}

impl Dep {
    pub fn renamed(&self) -> bool {
        self.key != self.package
    }
}

#[derive(Debug)]
pub struct Package {
    pub name: String,
    /// `package.version` when written out (not inherited).
    pub version: Option<String>,
    pub manifest: PathBuf,
    pub deps: Vec<Dep>,
    /// The build script (`build.rs`, or `package.build`), if any.
    pub build_script: Option<PathBuf>,
    /// `[[test]]`, `[[bench]]` and `[[example]]` paths named in the manifest.
    pub dev_targets: Vec<PathBuf>,
    /// From `[package.metadata.forge.unused]` (and cargo-machete's table).
    pub ignored: HashSet<String>,
}

/// `[workspace.dependencies]` and the workspace's own ignore list.
#[derive(Debug, Default)]
pub struct Workspace {
    pub manifest: PathBuf,
    pub deps: BTreeMap<String, Dep>,
    pub ignored: HashSet<String>,
    pub members: Vec<PathBuf>,
}

fn line_of(text: &str, offset: usize) -> usize {
    text[..offset.min(text.len())].bytes().filter(|&b| b == b'\n').count() + 1
}

fn has_ignore_comment(lines: &[&str], line: usize) -> bool {
    let marked = |n: usize| n >= 1 && lines.get(n - 1).is_some_and(|l| l.contains("forge-unused: ignore") || l.contains("forge-unused:ignore"));
    // Its own line, or a comment line just above it.
    marked(line) || (marked(line.wrapping_sub(1)) && lines.get(line.wrapping_sub(2)).is_some_and(|l| l.trim_start().starts_with('#')))
}

fn string_list(item: Option<&toml_edit::Item>) -> Vec<String> {
    item.and_then(|i| i.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn metadata_ignores(table: Option<&toml_edit::Item>) -> HashSet<String> {
    let Some(meta) = table.and_then(|t| t.get("metadata")) else { return HashSet::new() };
    let mut out = HashSet::new();
    for path in [&["forge", "unused"][..], &["cargo-machete"][..]] {
        let mut item = Some(meta);
        for p in path {
            item = item.and_then(|i| i.get(p));
        }
        out.extend(string_list(item.and_then(|i| i.get("ignored"))));
        out.extend(string_list(item.and_then(|i| i.get("ignore"))));
    }
    out
}

fn parse_dep(key: &str, item: &toml_edit::Item, kind: Kind, target: Option<&str>, line: usize, ws: Option<&Workspace>, base: &Path) -> Dep {
    let mut dep = Dep { key: key.to_string(), package: key.to_string(), kind, req: None, source: Source::Registry, path: None, target: target.map(str::to_string), line, ignored: false };
    if let Some(req) = item.as_str() {
        dep.req = Some(req.to_string());
        return dep;
    }
    let Some(t) = item.as_table_like() else { return dep };
    let s = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string);
    if t.get("workspace").and_then(|v| v.as_bool()) == Some(true)
        && let Some(w) = ws.and_then(|w| w.deps.get(key))
    {
        // Cargo inherits the workspace entry as it is: a member may only add
        // features, default-features and optional, so its own version, path,
        // git, registry and package keys are ignored.
        dep.package = w.package.clone();
        dep.req = w.req.clone();
        dep.source = w.source.clone();
        dep.path = w.path.clone();
        return dep;
    }
    if let Some(p) = s("package") {
        dep.package = p;
    }
    if let Some(v) = s("version") {
        dep.req = Some(v);
    }
    // The source: a path or git checkout, or a registry. Cargo reserves
    // `crates-io` for the default registry and accepts its index URLs, so
    // naming either explicitly is still crates.io, not an alternative.
    if let Some(p) = s("path") {
        dep.source = Source::Path;
        dep.path = Some(workspace_path(base, Path::new(&p)));
    } else if t.get("git").is_some() {
        dep.source = Source::Git;
    } else if let Some(name) = s("registry")
        && name != "crates-io"
    {
        dep.source = Source::OtherRegistry;
    } else if let Some(url) = s("registry-index")
        && !is_crates_io_index(&url)
    {
        dep.source = Source::OtherRegistry;
    }
    dep
}

/// Whether a `registry-index` URL is crates.io's: the git index or the
/// sparse one (Cargo accepts either, with or without `sparse+`).
fn is_crates_io_index(url: &str) -> bool {
    let url = url.strip_prefix("sparse+").unwrap_or(url).trim_end_matches('/');
    url == "https://github.com/rust-lang/crates.io-index" || url == "https://index.crates.io"
}

fn dep_tables(doc: &toml_edit::Document<String>) -> Vec<(Kind, Option<String>, &dyn toml_edit::TableLike)> {
    let mut out = Vec::new();
    for kind in [Kind::Normal, Kind::Dev, Kind::Build] {
        let names: &[&str] = match kind {
            Kind::Normal => &["dependencies"],
            Kind::Dev => &["dev-dependencies", "dev_dependencies"],
            Kind::Build => &["build-dependencies", "build_dependencies"],
        };
        for n in names {
            if let Some(t) = doc.get(n).and_then(|t| t.as_table_like()) {
                out.push((kind, None, t));
            }
        }
        if let Some(targets) = doc.get("target").and_then(|t| t.as_table_like()) {
            for (cfg, item) in targets.iter() {
                for n in names {
                    if let Some(t) = item.get(n).and_then(|t| t.as_table_like()) {
                        out.push((kind, Some(cfg.to_string()), t));
                    }
                }
            }
        }
    }
    out
}

fn read_doc(path: &Path) -> Result<(String, toml_edit::Document<String>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", shown(path)))?;
    let doc = toml_edit::Document::parse(text.clone()).map_err(|e| format!("{}: {e}", shown(path)))?;
    Ok((text, doc))
}

fn table_deps(text: &str, table: &dyn toml_edit::TableLike, kind: Kind, target: Option<&str>, ws: Option<&Workspace>, base: &Path) -> Vec<Dep> {
    let lines: Vec<&str> = text.lines().collect();
    table
        .iter()
        .map(|(key, item)| {
            let line = table.get_key_value(key).and_then(|(k, _)| k.span()).or_else(|| item.span()).map_or(0, |s| line_of(text, s.start));
            let mut dep = parse_dep(key, item, kind, target, line, ws, base);
            dep.ignored = line > 0 && has_ignore_comment(&lines, line);
            dep
        })
        .collect()
}

/// The tables of `key`: `[[key]]`, or the inline `key = [{ ... }]` Cargo
/// also accepts.
fn item_tables<'a>(doc: &'a toml_edit::Document<String>, key: &str) -> Vec<&'a dyn toml_edit::TableLike> {
    match doc.get(key) {
        Some(toml_edit::Item::ArrayOfTables(a)) => a.iter().map(|t| t as &dyn toml_edit::TableLike).collect(),
        Some(item) => item.as_array().map(|a| a.iter().filter_map(|v| v.as_inline_table()).map(|t| t as &dyn toml_edit::TableLike).collect()).unwrap_or_default(),
        None => Vec::new(),
    }
}

pub fn load_package(manifest: &Path, ws: Option<&Workspace>) -> Result<Package, String> {
    let (text, doc) = read_doc(manifest)?;
    let pkg = doc.get("package").ok_or_else(|| format!("{}: no [package]", shown(manifest)))?;
    let name = pkg.get("name").and_then(|n| n.as_str()).unwrap_or("?").to_string();
    let dir = manifest.parent().unwrap_or(Path::new("."));
    let mut deps = Vec::new();
    for (kind, target, table) in dep_tables(&doc) {
        deps.extend(table_deps(&text, table, kind, target.as_deref(), ws, dir));
    }
    let mut ignored = metadata_ignores(Some(pkg));
    if let Some(w) = ws {
        ignored.extend(w.ignored.iter().cloned());
    }
    let build_script = match pkg.get("build") {
        Some(b) if b.as_bool() == Some(false) => None,
        Some(b) if b.as_str().is_some() => b.as_str().map(|p| dir.join(p)),
        _ => Some(dir.join("build.rs")).filter(|p| p.is_file()),
    };
    let mut dev_targets = Vec::new();
    for section in ["test", "bench", "example"] {
        for t in item_tables(&doc, section) {
            if let Some(p) = t.get("path").and_then(|p| p.as_str()) {
                dev_targets.push(dir.join(p));
            }
        }
    }
    let version = pkg.get("version").and_then(|v| v.as_str()).map(str::to_string);
    Ok(Package { name, version, manifest: manifest.to_path_buf(), deps, build_script, dev_targets, ignored })
}

/// A `members` pattern: `*`, `?` and `[...]` match within one path
/// component, `**` any number of them.
fn glob(root: &Path, pattern: &str) -> Vec<PathBuf> {
    /// A `[...]` class at the start of `p`: whether `c` is in it, and the
    /// pattern after the closing `]`. `None` for a malformed class, which
    /// then matches a literal `[`.
    fn class(p: &[u8], c: u8) -> Option<(bool, &[u8])> {
        let in_set = |set: &[u8]| {
            let mut hit = false;
            let mut i = 0;
            while i < set.len() {
                if i + 3 <= set.len() && set[i + 1] == b'-' {
                    hit |= set[i] <= c && c <= set[i + 2];
                    i += 3;
                } else {
                    hit |= set[i] == c;
                    i += 1;
                }
            }
            hit
        };
        // As the glob crate Cargo uses: `[abc]`, `[a-z]`, `[!abc]`; the first
        // character may be `]` and `^` is not a negation.
        if let Some(body) = p.strip_prefix(b"!") {
            let j = body.get(1..)?.iter().position(|&b| b == b']')?;
            Some((!in_set(&body[..1 + j]), &body[2 + j..]))
        } else {
            let j = p.get(1..)?.iter().position(|&b| b == b']')?;
            Some((in_set(&p[..1 + j]), &p[2 + j..]))
        }
    }
    fn matches(p: &[u8], s: &[u8]) -> bool {
        match (p.first(), s.first()) {
            (None, None) => true,
            (Some(b'*'), _) => matches(&p[1..], s) || (!s.is_empty() && matches(p, &s[1..])),
            (Some(b'?'), Some(_)) => matches(&p[1..], &s[1..]),
            (Some(b'['), Some(c)) => match class(&p[1..], *c) {
                Some((hit, rest)) => hit && matches(rest, &s[1..]),
                None => *c == b'[' && matches(&p[1..], &s[1..]),
            },
            (Some(a), Some(b)) if a == b => matches(&p[1..], &s[1..]),
            _ => false,
        }
    }
    /// Every directory below `dir`, in name order. A link back to an ancestor
    /// is not followed, so a directory cycle ends.
    fn below(dir: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        let mut found: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        found.sort();
        for path in found {
            out.push(path.clone());
            let id = path.canonicalize().unwrap_or_else(|_| path.clone());
            if ancestors.contains(&id) {
                continue;
            }
            ancestors.push(id);
            below(&path, ancestors, out);
            ancestors.pop();
        }
    }
    let parts: Vec<&str> = pattern.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let mut dirs = vec![root.to_path_buf()];
    for (i, part) in parts.iter().enumerate() {
        let mut next = Vec::new();
        if *part == "**" {
            // As the glob crate Cargo uses: `**` matches zero or more whole
            // components, and a trailing `**` every directory below the one it
            // starts at, not that directory itself.
            let last = i + 1 == parts.len();
            for d in &dirs {
                if !last {
                    next.push(d.clone());
                }
                let mut ancestors = vec![d.canonicalize().unwrap_or_else(|_| d.clone())];
                below(d, &mut ancestors, &mut next);
            }
            next.sort();
            next.dedup();
        } else {
            for d in &dirs {
                if part.contains(['*', '?', '[']) {
                    let Ok(entries) = fs::read_dir(d) else { continue };
                    // `is_dir` follows links: Cargo keeps a member behind a symlinked directory.
                    let mut found: Vec<PathBuf> = entries.flatten().filter(|e| e.path().is_dir() && matches(part.as_bytes(), e.file_name().as_encoded_bytes())).map(|e| e.path()).collect();
                    found.sort();
                    next.extend(found);
                } else {
                    next.push(d.join(part));
                }
            }
        }
        dirs = next;
    }
    // Cargo falls back to the pattern as a literal path when it matches
    // nothing: a directory may be named like the pattern, brackets and all.
    if dirs.is_empty() { vec![root.join(pattern)] } else { dirs }
}

fn load_workspace(manifest: &Path, with_members: bool) -> Result<Workspace, String> {
    let (text, doc) = read_doc(manifest)?;
    let root = manifest.parent().unwrap_or(Path::new("."));
    let mut w = Workspace { manifest: manifest.to_path_buf(), ..Default::default() };
    let Some(ws) = doc.get("workspace") else { return Ok(w) };
    if let Some(t) = ws.get("dependencies").and_then(|t| t.as_table_like()) {
        for d in table_deps(&text, t, Kind::Normal, None, None, root) {
            w.deps.insert(d.key.clone(), d);
        }
    }
    w.ignored = metadata_ignores(Some(ws));
    if !with_members {
        return Ok(w);
    }
    let mut members = Vec::new();
    if doc.get("package").is_some() {
        members.push(manifest.to_path_buf());
    }
    for pattern in string_list(ws.get("members")) {
        for dir in glob(root, &pattern) {
            let m = dir.join("Cargo.toml");
            if m.is_file() && !is_excluded(root, ws, &m) && !members.contains(&m) {
                members.push(m);
            }
        }
    }
    add_path_members(&mut members, root, ws);
    w.members = members;
    Ok(w)
}

/// Follow path dependencies not already listed in `members`. An inherited
/// path is relative to the workspace root, not to the member using it.
fn add_path_members(members: &mut Vec<PathBuf>, root: &Path, ws: &toml_edit::Item) {
    let mut seen: HashSet<_> = members.iter().filter_map(|m| m.canonicalize().ok()).collect();
    let mut next = 0;
    while next < members.len() {
        let member = members[next].clone();
        next += 1;
        // load_package reports manifest errors for the selected packages.
        let Ok((_, package)) = read_doc(&member) else { continue };
        let dir = member.parent().unwrap_or(root);
        for (_, _, table) in dep_tables(&package) {
            for (name, dep) in table.iter() {
                let (base, spec) = if dep.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
                    let Some(shared) = ws.get("dependencies").and_then(|t| t.get(name)) else { continue };
                    (root, shared)
                } else {
                    (dir, dep)
                };
                let Some(path) = spec.get("path").and_then(|v| v.as_str()) else { continue };
                let m = workspace_path(base, Path::new(path)).join("Cargo.toml");
                let Ok(id) = m.canonicalize() else { continue };
                if seen.contains(&id) || is_excluded(root, ws, &m) {
                    continue;
                }
                if !m.starts_with(root) {
                    let Ok((_, external)) = read_doc(&m) else { continue };
                    let owner = external.get("package").and_then(|p| p.get("workspace")).and_then(|v| v.as_str());
                    if owner.and_then(|p| m.parent()?.join(p).canonicalize().ok()).as_deref() != Some(root) {
                        continue;
                    }
                }
                seen.insert(id);
                members.push(m);
            }
        }
    }
}

/// Cargo's `WorkspaceRootConfig::is_excluded`: the manifest is under an
/// `exclude` entry, and not under a `members` entry either. Both lists are
/// literal path prefixes to Cargo; a glob in either is not expanded here.
fn is_excluded(root: &Path, ws: &toml_edit::Item, manifest: &Path) -> bool {
    let under = |key: &str| string_list(ws.get(key)).iter().any(|p| manifest.starts_with(workspace_path(root, Path::new(p))));
    under("exclude") && !under("members")
}

fn workspace_path(base: &Path, path: &Path) -> PathBuf {
    let joined = crate::normalized_path(&base.join(path));
    // Match the root's verbatim drive or share prefix without resolving
    // links inside the volume.
    #[cfg(windows)]
    if path.is_absolute()
        && let Some(volume) = joined.ancestors().last()
        && let Ok(prefix) = volume.canonicalize()
    {
        return prefix.join(joined.strip_prefix(volume).unwrap());
    }
    joined
}

/// The workspace root manifest selected by `package.workspace`, or found above `manifest`.
fn workspace_root(manifest: &Path) -> Option<PathBuf> {
    let start = manifest.parent()?;
    let explicit = read_doc(manifest)
        .ok()
        .and_then(|(_, doc)| doc.get("package")?.get("workspace")?.as_str().map(str::to_string));
    if let Some(path) = explicit {
        return Some(workspace_path(start, Path::new(&path)).join("Cargo.toml"));
    }
    start.ancestors().map(|d| d.join("Cargo.toml")).find(|m| m.is_file() && read_doc(m).is_ok_and(|(_, d)| d.get("workspace").is_some()))
}

/// The packages a command looks at: the manifest's package, or every member
/// with `--workspace` (or for a virtual manifest).
pub fn targets(manifest_path: Option<&Path>, workspace: bool) -> Result<(Option<Workspace>, Vec<Package>), String> {
    let manifest = match manifest_path {
        Some(p) => p.to_path_buf(),
        None => {
            let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
            find_upwards(&cwd, "Cargo.toml").ok_or("no Cargo.toml here or in a parent directory")?
        }
    };
    let manifest = manifest.canonicalize().map_err(|e| format!("{}: {e}", manifest.display()))?;
    let (_, doc) = read_doc(&manifest)?;
    let virtual_manifest = doc.get("package").is_none();
    let ws = workspace_root(&manifest).map(|m| load_workspace(&m, workspace || m == manifest)).transpose()?;
    let manifests = if workspace || virtual_manifest {
        match &ws {
            Some(w) => w.members.clone(),
            None => vec![manifest.clone()],
        }
    } else {
        vec![manifest.clone()]
    };
    let packages = manifests.iter().map(|m| load_package(m, ws.as_ref())).collect::<Result<Vec<_>, _>>()?;
    if packages.is_empty() {
        return Err(format!("{}: no packages (a workspace without members?)", shown(&manifest)));
    }
    Ok((ws, packages))
}

// ---------------------------------------------------------------- unused

/// Blanks `//` and `/* */` comments (keeping newlines), but keeps doc
/// comments: doctests use the crate's dependencies too. String and char
/// literals are kept as they are and skipped over.
pub fn strip_comments(src: &str) -> String {
    scan_comments(src).0
}

/// `strip_comments`, and the byte ranges of the doc comments (the output
/// keeps every offset of the input).
fn scan_comments(src: &str) -> (String, Vec<std::ops::Range<usize>>) {
    let mut docs = Vec::new();
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let blank = |out: &mut Vec<u8>, s: &[u8]| out.extend(s.iter().map(|&c| if c == b'\n' { b'\n' } else { b' ' }));
    while i < b.len() {
        let c = b[i];
        // Raw strings may have a byte or C-string prefix (`br`, `cr`).
        let raw_prefix = match c {
            b'r' => 1,
            b'b' | b'c' if b.get(i + 1) == Some(&b'r') => 2,
            _ => 0,
        };
        let raw = raw_prefix > 0 && matches!(b.get(i + raw_prefix), Some(b'"' | b'#')) && (i == 0 || !is_ident(b[i - 1]));
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            let end = b[i..].iter().position(|&c| c == b'\n').map_or(b.len(), |p| i + p);
            let doc = (b.get(i + 2) == Some(&b'/') && b.get(i + 3) != Some(&b'/')) || b.get(i + 2) == Some(&b'!');
            if doc {
                // The text of a doc comment is code (doctests).
                out.extend_from_slice(b"   ");
                out.extend_from_slice(&b[i + 3..end]);
                docs.push(i..end);
            } else {
                blank(&mut out, &b[i..end]);
            }
            i = end;
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let doc = matches!(b.get(i + 2), Some(b'!')) || (b.get(i + 2) == Some(&b'*') && !matches!(b.get(i + 3), Some(b'*' | b'/')));
            let mut depth = 0;
            let mut j = i;
            while j < b.len() {
                if b[j] == b'/' && b.get(j + 1) == Some(&b'*') {
                    depth += 1;
                    j += 2;
                } else if b[j] == b'*' && b.get(j + 1) == Some(&b'/') {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            let j = j.min(b.len());
            if doc {
                let start = out.len();
                out.extend_from_slice(b"   ");
                out.extend_from_slice(&b[(i + 3).min(j)..j.saturating_sub(2).max(i + 3).min(j)]);
                out.extend_from_slice(b"  ");
                // Keep every offset, whatever an unterminated comment left.
                out.resize(start + (j - i), b' ');
                docs.push(i..j);
            } else {
                blank(&mut out, &b[i..j]);
            }
            i = j;
        } else if c == b'"' || raw {
            // String literal (raw strings: r"..", r#".."#, br"..", br#".."#, cr"..", cr#".."#).
            let start = i;
            if raw {
                let hashes = b[i + raw_prefix..].iter().take_while(|&&c| c == b'#').count();
                if b.get(i + raw_prefix + hashes) != Some(&b'"') {
                    out.push(c);
                    i += 1;
                    continue;
                }
                let close: Vec<u8> = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect();
                let body = i + raw_prefix + 1 + hashes;
                i = b[body..].windows(close.len()).position(|w| w == close.as_slice()).map_or(b.len(), |p| body + p + close.len());
            } else {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i = (i + 1).min(b.len());
            }
            out.extend_from_slice(&b[start..i]);
        } else if c == b'\'' {
            // A char literal ('x', '\n', '\u{..}'), or a lifetime.
            let end = if b.get(i + 1) == Some(&b'\\') {
                b[i + 2..].iter().skip(1).position(|&c| c == b'\'').map(|p| i + 4 + p)
            } else {
                let ch_len = src[i + 1..].chars().next().map_or(1, char::len_utf8);
                (b.get(i + 1 + ch_len) == Some(&b'\'')).then_some(i + 2 + ch_len)
            };
            let end = end.unwrap_or(i + 1).min(b.len());
            out.extend_from_slice(&b[i..end]);
            i = end;
        } else {
            out.push(c);
            i += 1;
        }
    }
    (String::from_utf8(out).unwrap_or_default(), docs)
}

/// The end of the item that starts at or after `i` (skipping attributes):
/// just past its `;` or its closing `}`.
fn item_end(b: &[u8], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => {
                i = skip_char(b, i);
                continue;
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return i + 1;
                }
            }
            b';' if depth == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    b.len()
}

/// The parts of a library or binary source that only tests compile: the
/// items under `#[cfg(test)]` (or a `cfg` that only test builds satisfy) and
/// the doc comments (doctests). Everything else is blanked, offsets kept.
/// A kept item keeps its nested items too, even ones a test build disables,
/// so names are over-approximated (never lost).
pub fn test_only_text(src: &str) -> String {
    let (stripped, docs) = scan_comments(src);
    let b = stripped.as_bytes();
    let mut keep = vec![false; b.len()];
    for r in docs {
        keep[r.start.min(b.len())..r.end.min(b.len())].fill(true);
    }
    let mut i = 0;
    while let Some(p) = b[i..].iter().position(|&c| c == b'#') {
        let at = i + p;
        i = at + 1;
        let mut j = at + 1;
        if b.get(j) == Some(&b'!') {
            continue;
        }
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if b.get(j) != Some(&b'[') {
            continue;
        }
        // The attribute, brackets balanced.
        let mut depth = 0;
        let mut end = j;
        while end < b.len() {
            match b[end] {
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            end += 1;
        }
        let attr: String = stripped[j + 1..end.min(b.len())].chars().filter(|c| !c.is_whitespace()).collect();
        // Test-only means no normal build can have this configuration:
        // `cfg(test)` or `cfg(all(test, ...))`, not `cfg(any(test, unix))`.
        let needs_test = attr
            .strip_prefix("cfg(")
            .and_then(|a| a.strip_suffix(')'))
            .and_then(parse_cfg)
            .is_some_and(|cfg| possible(std::slice::from_ref(&cfg), true) && !possible(&[cfg], false));
        if !needs_test {
            continue;
        }
        let stop = item_end(b, (end + 1).min(b.len()));
        keep[at..stop].fill(true);
        i = stop.max(at + 1);
    }
    b.iter().zip(&keep).map(|(&c, &k)| if k || c == b'\n' { c as char } else { ' ' }).collect::<String>()
}

/// Words before `::` that are not crate names.
const KEYWORDS: &[&[u8]] = &[b"use", b"pub", b"in", b"as", b"return", b"let", b"mut", b"ref", b"const", b"static", b"type", b"impl", b"for", b"where", b"dyn", b"match", b"if", b"else", b"move", b"crate", b"self", b"super", b"Self"];

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

/// The crate names a source file refers to: path roots, `use` roots,
/// `extern crate`, and quoted paths. A superset: `x::` counts whatever `x`
/// is, so a dependency is never called unused by mistake for that.
pub fn referenced_names(src: &str, into: &mut HashMap<String, usize>) {
    let text = strip_comments(src);
    let b = text.as_bytes();
    let skip_ws = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    };
    let back_ws = |mut i: usize| {
        while i > 0 && b[i - 1].is_ascii_whitespace() {
            i -= 1;
        }
        i
    };
    let ident_at = |i: usize| -> Option<(usize, usize)> {
        let i = skip_ws(i);
        let i = if b.get(i..i + 2) == Some(b"r#") { i + 2 } else { i };
        let end = b[i..].iter().position(|&c| !is_ident(c)).map_or(b.len(), |p| i + p);
        (end > i && !b[i].is_ascii_digit()).then_some((i, end))
    };
    let newlines: Vec<usize> = b.iter().enumerate().filter(|(_, c)| **c == b'\n').map(|(i, _)| i).collect();
    let add = |name: &[u8], at: usize, into: &mut HashMap<String, usize>| {
        if let Ok(n) = std::str::from_utf8(name) {
            let line = newlines.partition_point(|&nl| nl < at) + 1;
            into.entry(n.to_string()).or_insert(line);
        }
    };
    let mut i = 0;
    let mut prev_word: &[u8] = b"";
    while i < b.len() {
        if !is_ident(b[i]) || (i > 0 && is_ident(b[i - 1])) || b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let end = b[i..].iter().position(|&c| !is_ident(c)).map_or(b.len(), |p| i + p);
        let word = &b[i..end];
        let after = skip_ws(end);
        // A path root: `x::` not preceded by `y::` (but `::x::` is a root).
        // (Not a turbofish `f::<T>`, a method `.f::<T>`, or a keyword.)
        if b.get(after..after + 2) == Some(b"::") && b.get(skip_ws(after + 2)) != Some(&b'<') && !KEYWORDS.contains(&word) {
            let before = back_ws(i);
            // A `.` on an earlier line (`//! Keys.`) or a `..` range (`0..num_cpus::get()`)
            // is not a field/method access; a single `.` on the same line still is.
            let root = if before >= 1 && b[before - 1] == b'.' && !b[before..i].contains(&b'\n') {
                before >= 2 && b[before - 2] == b'.'
            } else if before >= 2 && &b[before - 2..before] == b"::" {
                let p = back_ws(before - 2);
                p == 0 || !(is_ident(b[p - 1]) || matches!(b[p - 1], b'>' | b')'))
            } else {
                true
            };
            if root {
                add(word, i, into);
            }
        }
        // `"x"`: a path in an attribute string (`with = "x"`).
        if i > 0 && b[i - 1] == b'"' && b.get(end) == Some(&b'"') {
            add(word, i, into);
        }
        if word == b"crate"
            && prev_word == b"extern"
            && let Some((s, e)) = ident_at(end)
        {
            add(&b[s..e], s, into);
        }
        if word == b"use" {
            // `use x;`, `use x as y;`, `use ::x;`, `use {x, y::z};`
            let mut j = skip_ws(end);
            if b.get(j..j + 2) == Some(b"::") {
                j = skip_ws(j + 2);
            }
            if b.get(j) == Some(&b'{') {
                let mut depth = 0;
                let mut expect = true;
                while j < b.len() {
                    match b[j] {
                        b'{' => {
                            depth += 1;
                            expect = depth == 1;
                        }
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        b',' if depth == 1 => expect = true,
                        b';' => break,
                        c if expect && depth == 1 && is_ident(c) => {
                            if let Some((s, e)) = ident_at(j) {
                                add(&b[s..e], s, into);
                                j = e;
                                expect = false;
                                continue;
                            }
                        }
                        c if !c.is_ascii_whitespace() && c != b':' => expect = false,
                        _ => {}
                    }
                    j += 1;
                }
            } else if let Some((s, e)) = ident_at(j) {
                add(&b[s..e], s, into);
            }
        }
        prev_word = word;
        i = end;
    }
}

/// The `.rs` files of a package, nested packages and `target` left out.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    /// Walks `d`, following links as rustc does, but never back into a
    /// directory already on this path (a link cycle).
    fn walk(d: &Path, ancestors: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
        let id = d.canonicalize().unwrap_or_else(|_| d.to_path_buf());
        if ancestors.contains(&id) {
            return;
        }
        ancestors.push(id);
        if let Ok(entries) = fs::read_dir(d) {
            for e in entries.flatten() {
                let path = e.path();
                let name = e.file_name();
                let name = name.to_string_lossy();
                if path.is_dir() {
                    if name.starts_with('.') || name == "target" || path.join("Cargo.toml").is_file() {
                        continue;
                    }
                    walk(&path, ancestors, out);
                } else if name.ends_with(".rs") {
                    out.push(path);
                }
            }
        }
        ancestors.pop();
    }
    let mut out = Vec::new();
    walk(dir, &mut Vec::new(), &mut out);
    out.sort();
    out
}

/// A `mod name;` declaration: the module name, and the inline modules
/// (`mod outer { ... }`) and `#[cfg(...)]` predicates it is nested in.
struct ModuleDecl {
    inline: Vec<String>,
    name: String,
    cfgs: Vec<Cfg>,
}

/// Skips a string literal at `i`, with its `b`, `c`, `r`, `br` or `cr`
/// prefix: a plain string honors escapes, a raw one ends at `"` plus its
/// `#`s. `None` when no literal starts there.
fn skip_string(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    if matches!(b.get(j), Some(b'b' | b'c')) {
        j += 1;
    }
    if b.get(j) == Some(&b'r') {
        j += 1;
    }
    let hashes = b[j..].iter().take_while(|&&c| c == b'#').count();
    if b.get(j + hashes) != Some(&b'"') {
        return None;
    }
    let start = j + hashes + 1;
    if hashes == 0 {
        let mut k = start;
        while k < b.len() {
            match b[k] {
                b'\\' => k += 2,
                b'"' => return Some(k + 1),
                _ => k += 1,
            }
        }
        return Some(b.len());
    }
    let close: Vec<u8> = std::iter::once(b'"').chain(std::iter::repeat_n(b'#', hashes)).collect();
    Some(b[start..].windows(close.len()).position(|w| w == close.as_slice()).map_or(b.len(), |p| start + p + close.len()))
}

/// Skips a char literal or a lifetime at `i`.
fn skip_char(b: &[u8], i: usize) -> usize {
    if b.get(i + 1) == Some(&b'\\') {
        // The escaped character may be a quote (`'\''`): find the closing
        // quote after it.
        return b[i + 3..].iter().position(|&c| c == b'\'').map_or(i + 1, |p| i + 4 + p);
    }
    let rest = b.get(i + 1..).and_then(|s| std::str::from_utf8(s).ok()).unwrap_or_default();
    let len = rest.chars().next().map_or(1, char::len_utf8);
    if b.get(i + 1 + len) == Some(&b'\'') { i + 2 + len } else { i + 1 }
}

/// A parsed `cfg` predicate.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Cfg {
    /// A bare name (`unix`, `test`).
    Atom(String),
    /// `name = "value"` (`feature = "x"`).
    KeyValue(String, String),
    All(Vec<Cfg>),
    Any(Vec<Cfg>),
    Not(Box<Cfg>),
}

/// Parses a `cfg` expression (`any(test, unix)`).
fn parse_cfg(text: &str) -> Option<Cfg> {
    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl Parser<'_> {
        fn ws(&mut self) {
            while self.b.get(self.i).is_some_and(u8::is_ascii_whitespace) {
                self.i += 1;
            }
        }
        fn eat(&mut self, c: u8) -> bool {
            self.ws();
            let found = self.b.get(self.i) == Some(&c);
            if found {
                self.i += 1;
            }
            found
        }
        fn ident(&mut self) -> Option<String> {
            self.ws();
            let start = self.i;
            while self.b.get(self.i).is_some_and(|&c| is_ident(c) || c == b'-') {
                self.i += 1;
            }
            std::str::from_utf8(&self.b[start..self.i]).ok().filter(|s| !s.is_empty()).map(str::to_string)
        }
        fn string(&mut self) -> Option<String> {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return None;
            }
            self.i += 1;
            let start = self.i;
            while self.b.get(self.i).is_some_and(|&c| c != b'"') {
                self.i += 1;
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).ok()?.to_string();
            self.i += 1;
            Some(s)
        }
        fn expr(&mut self) -> Option<Cfg> {
            let word = self.ident()?;
            match word.as_str() {
                "all" | "any" => {
                    self.eat(b'(').then_some(())?;
                    let mut list = Vec::new();
                    loop {
                        if self.eat(b')') {
                            break;
                        }
                        list.push(self.expr()?);
                        if self.eat(b',') {
                            continue;
                        }
                        if self.eat(b')') {
                            break;
                        }
                        return None;
                    }
                    Some(if word == "all" { Cfg::All(list) } else { Cfg::Any(list) })
                }
                "not" => {
                    self.eat(b'(').then_some(())?;
                    let inner = self.expr()?;
                    let _ = self.eat(b',');
                    self.eat(b')').then_some(Cfg::Not(Box::new(inner)))
                }
                name => {
                    if self.eat(b'=') {
                        Some(Cfg::KeyValue(name.to_string(), self.string()?))
                    } else {
                        Some(Cfg::Atom(name.to_string()))
                    }
                }
            }
        }
    }
    let mut p = Parser { b: text.as_bytes(), i: 0 };
    let cfg = p.expr()?;
    p.ws();
    (p.i == p.b.len()).then_some(cfg)
}

/// The attribute's `cfg(...)` predicate, if it has one.
fn cfg_attr(attr: &str) -> Option<Cfg> {
    let attr = attr.trim();
    let inner = attr.strip_prefix("cfg")?.trim_start().strip_prefix('(')?.strip_suffix(')')?;
    parse_cfg(inner)
}

/// Adds every non-`test` atom of `cfg` to `keys`.
fn cfg_keys<'a>(cfg: &'a Cfg, keys: &mut Vec<(&'a str, Option<&'a str>)>) {
    let add = |key: (&'a str, Option<&'a str>), keys: &mut Vec<(&'a str, Option<&'a str>)>| {
        if !keys.contains(&key) {
            keys.push(key);
        }
    };
    match cfg {
        Cfg::Atom(n) if n != "test" => add((n, None), keys),
        Cfg::Atom(_) => {}
        Cfg::KeyValue(k, v) => add((k, Some(v)), keys),
        Cfg::All(cs) | Cfg::Any(cs) => cs.iter().for_each(|c| cfg_keys(c, keys)),
        Cfg::Not(c) => cfg_keys(c, keys),
    }
}

fn holds(cfg: &Cfg, test: bool, atom: &dyn Fn(&str, Option<&str>) -> bool) -> bool {
    match cfg {
        Cfg::Atom(n) if n == "test" => test,
        Cfg::Atom(n) => atom(n, None),
        Cfg::KeyValue(k, v) => atom(k, Some(v)),
        Cfg::All(cs) => cs.iter().all(|c| holds(c, test, atom)),
        Cfg::Any(cs) => cs.iter().any(|c| holds(c, test, atom)),
        Cfg::Not(c) => !holds(c, test, atom),
    }
}

/// Whether all of `cfgs` can hold at once when `cfg(test)` is `test`.
/// Every other cfg is free to be either way.
fn possible(cfgs: &[Cfg], test: bool) -> bool {
    let mut keys = Vec::new();
    for cfg in cfgs {
        cfg_keys(cfg, &mut keys);
    }
    // Too many unknowns to try them all: assume they can hold.
    if keys.len() > 12 {
        return true;
    }
    (0..1u32 << keys.len()).any(|mask| {
        let atom = |name: &str, value: Option<&str>| {
            if name == "test" && value.is_none() {
                return test;
            }
            keys.iter().position(|&(k, v)| k == name && v == value).is_some_and(|p| mask >> p & 1 == 1)
        };
        cfgs.iter().all(|c| holds(c, test, &atom))
    })
}

/// The `mod name;` declarations of `text`, with the inline modules and
/// `#[cfg(...)]` predicates they are nested in. Literals are skipped;
/// comments are expected to be stripped. A declaration a macro expands to is
/// not seen.
fn module_decls(text: &str) -> Vec<ModuleDecl> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    // The brace stack: `true` for an inline module (module scope continues).
    let mut braces: Vec<bool> = Vec::new();
    // Open inline modules: their name, the cfgs they added, and their depth.
    let mut inline: Vec<(String, usize, usize)> = Vec::new();
    let mut inline_cfgs: Vec<Cfg> = Vec::new();
    // The `#[cfg(...)]`s of the item that follows.
    let mut pending: Vec<Cfg> = Vec::new();
    // A `mod name {` whose brace has not been counted yet.
    let mut open_inline: Option<(String, Vec<Cfg>)> = None;
    let mut depth = 0usize;
    let mut i = 0;
    let scope = |braces: &[bool]| braces.iter().all(|&inline| inline);
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => i = skip_char(b, i),
            b'#' if scope(&braces) => {
                if b.get(i + 1) == Some(&b'[')
                    && let Some(end) = attr_end(b, i + 1)
                {
                    if let Some(cfg) = cfg_attr(&text[i + 2..end]) {
                        pending.push(cfg);
                    }
                    i = end + 1;
                    continue;
                }
                i += 1;
            }
            b'{' => {
                let item = open_inline.take();
                braces.push(item.is_some());
                depth += 1;
                if let Some((name, cfgs)) = item {
                    inline.push((name, cfgs.len(), depth));
                    inline_cfgs.extend(cfgs);
                }
                pending.clear();
                i += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                if braces.pop() == Some(true)
                    && let Some((_, added, _)) = inline.pop()
                {
                    inline_cfgs.truncate(inline_cfgs.len() - added);
                }
                pending.clear();
                i += 1;
            }
            b';' if scope(&braces) => {
                pending.clear();
                i += 1;
            }
            c if is_ident(c) => {
                let start = i;
                while b.get(i).is_some_and(|&c| is_ident(c)) {
                    i += 1;
                }
                if &b[start..i] != b"mod" || !scope(&braces) {
                    continue;
                }
                let mut j = i;
                while b.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                // A raw identifier names the module without its `r#`.
                if b.get(j) == Some(&b'r') && b.get(j + 1) == Some(&b'#') && b.get(j + 2).is_some_and(|&c| is_ident(c)) {
                    j += 2;
                }
                let name_start = j;
                while b.get(j).is_some_and(|&c| is_ident(c)) {
                    j += 1;
                }
                let Some(name) = text.get(name_start..j) else { continue };
                while b.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                match b.get(j) {
                    Some(b';') if !name.is_empty() => {
                        let mut cfgs = inline_cfgs.clone();
                        cfgs.extend(pending.iter().cloned());
                        out.push(ModuleDecl { inline: inline.iter().map(|(n, _, _)| n.clone()).collect(), name: name.to_string(), cfgs });
                        pending.clear();
                        i = j + 1;
                    }
                    Some(b'{') if !name.is_empty() => {
                        // The brace itself is counted on the next pass.
                        open_inline = Some((name.to_string(), std::mem::take(&mut pending)));
                        i = j;
                    }
                    _ => {}
                }
            }
            _ => i += 1,
        }
    }
    out
}

/// The index of the `]` that closes the attribute whose `[` is at `i`.
fn attr_end(b: &[u8], mut i: usize) -> Option<usize> {
    let mut depth = 0usize;
    while i < b.len() {
        if let Some(end) = skip_string(b, i) {
            i = end;
            continue;
        }
        match b[i] {
            b'\'' => {
                i = skip_char(b, i);
                continue;
            }
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// The files a `mod name;` declaration can name under `base`, after its
/// inline modules.
fn resolve_module(base: &Path, decl: &ModuleDecl) -> Vec<PathBuf> {
    let mut dir = base.to_path_buf();
    for part in &decl.inline {
        dir.push(part);
    }
    [dir.join(format!("{}.rs", decl.name)), dir.join(&decl.name).join("mod.rs")].into_iter().filter(|p| p.is_file()).collect()
}

/// The directories a source's `mod name;` declarations resolve against: its
/// own module directory (beside a crate root or `mod.rs`, in `<stem>/` for
/// any other file), and the file's directory when Cargo also compiles it as a
/// target of its own (every `.rs` directly in `tests/`, `benches/`,
/// `examples/` and `src/bin/`).
fn module_bases(file: &Path, root: &Path) -> Vec<PathBuf> {
    let dir = file.parent().unwrap_or(Path::new("."));
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if matches!(name, "lib.rs" | "main.rs" | "build.rs" | "mod.rs") {
        return vec![dir.to_path_buf()];
    }
    let mut bases = vec![dir.join(file.file_stem().unwrap_or_default())];
    let bin_dir = root.join("src").join("bin");
    let target_dir = (dir.parent() == Some(root) && matches!(dir.file_name().and_then(|d| d.to_str()), Some("tests" | "benches" | "examples")))
        || dir == bin_dir;
    if target_dir {
        bases.push(dir.to_path_buf());
    }
    bases
}

/// The source files compiled only for tests: reachable from a crate root when
/// `cfg(test)` is set, but not when it is not. Their names are
/// dev-dependency uses. A `#[path]` override is not followed.
fn test_only_files(files: &[PathBuf], root: &Path) -> HashSet<PathBuf> {
    let mut test_edges: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    let mut normal_edges: HashMap<PathBuf, Vec<PathBuf>> = HashMap::new();
    for f in files {
        let Ok(src) = fs::read_to_string(f) else { continue };
        let bases = module_bases(f, root);
        let mut test = Vec::new();
        let mut normal = Vec::new();
        // Doctests may use dev-dependencies, but their examples are not
        // module declarations of the crate being scanned.
        let (code, docs) = scan_comments(&src);
        let mut code = code.into_bytes();
        for range in docs {
            for c in &mut code[range] {
                if *c != b'\n' {
                    *c = b' ';
                }
            }
        }
        let code = String::from_utf8(code).unwrap_or_default();
        for decl in module_decls(&code) {
            let in_test = possible(&decl.cfgs, true);
            let in_normal = possible(&decl.cfgs, false);
            for base in &bases {
                for path in resolve_module(base, &decl) {
                    if in_test && !test.contains(&path) {
                        test.push(path.clone());
                    }
                    if in_normal && !normal.contains(&path) {
                        normal.push(path.clone());
                    }
                }
            }
        }
        test_edges.insert(f.clone(), test);
        normal_edges.insert(f.clone(), normal);
    }
    let reach = |edges: &HashMap<PathBuf, Vec<PathBuf>>, from: Vec<PathBuf>| {
        let mut seen: HashSet<PathBuf> = HashSet::new();
        let mut queue = from;
        while let Some(f) = queue.pop() {
            if !seen.insert(f.clone()) {
                continue;
            }
            if let Some(next) = edges.get(&f) {
                queue.extend(next.iter().filter(|n| !seen.contains(*n)).cloned());
            }
        }
        seen
    };
    // Cargo compiles the library, the binaries and (for a build) the build
    // scripts; `cargo test` compiles the first two with the test harness too.
    // Integration test roots in tests/ and the like are dev targets.
    let src_dir = root.join("src");
    let bin_dir = src_dir.join("bin");
    let lib = src_dir.join("lib.rs");
    let main = src_dir.join("main.rs");
    let build = root.join("build.rs");
    // Only Cargo's conventional target paths are roots; a module may itself
    // be named main.rs or lib.rs. Custom [[bin]] paths are not inferred.
    let target = |f: &&PathBuf| {
        let path = f.as_path();
        path == lib.as_path()
            || path == main.as_path()
            || path.parent() == Some(bin_dir.as_path())
            || (path.file_name().and_then(|n| n.to_str()) == Some("main.rs") && path.parent().and_then(Path::parent) == Some(bin_dir.as_path()))
    };
    let test_roots: Vec<PathBuf> = files.iter().filter(target).cloned().collect();
    let normal_roots: Vec<PathBuf> = files.iter().filter(|f| target(f) || f.as_path() == build.as_path()).cloned().collect();
    let normal = reach(&normal_edges, normal_roots);
    let tests = reach(&test_edges, test_roots);
    tests.difference(&normal).cloned().collect()
}

/// The `[lib] name` of a crate in Cargo's registry sources, when it is not
/// the package name (`md-5` is `md5`).
fn registry_lib_names(package: &str, registries: &[PathBuf]) -> HashSet<String> {
    let mut out = HashSet::new();
    let prefix = format!("{package}-");
    for r in registries {
        let Ok(entries) = fs::read_dir(r) else { continue };
        for e in entries.flatten() {
            let n = e.file_name();
            let n = n.to_string_lossy();
            if n.strip_prefix(&prefix).is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit()))
                && let Ok((_, doc)) = read_doc(&e.path().join("Cargo.toml"))
                && let Some(lib) = doc.get("lib").and_then(|l| l.get("name")).and_then(|n| n.as_str())
            {
                out.insert(lib.replace('-', "_"));
            }
        }
    }
    out
}

/// The `[lib] name` of the path dependency in `dir`, if it sets one.
fn path_lib_name(dir: &Path) -> Option<String> {
    let (_, doc) = read_doc(&dir.join("Cargo.toml")).ok()?;
    Some(doc.get("lib")?.get("name")?.as_str()?.replace('-', "_"))
}

#[derive(Debug)]
pub struct Unused<'a> {
    pub package: &'a Package,
    pub deps: Vec<&'a Dep>,
}

/// Which dependency table a source file may use: the build script only
/// sees `[build-dependencies]`; `tests/`, `benches/`, `examples/` (and
/// the targets the manifest lists there) see the dev-dependencies; library,
/// binary and proc-macro sources see the normal ones.
fn file_kind(pkg: &Package, dir: &Path, file: &Path) -> Kind {
    let same = |a: &Path, b: &Path| a == b || a.canonicalize().ok().zip(b.canonicalize().ok()).is_some_and(|(a, b)| a == b);
    if pkg.build_script.as_deref().is_some_and(|b| same(b, file)) {
        return Kind::Build;
    }
    if pkg.dev_targets.iter().any(|t| same(t, file)) {
        return Kind::Dev;
    }
    let first = file.strip_prefix(dir).ok().and_then(|r| r.components().next()).map(|c| c.as_os_str().to_string_lossy().into_owned());
    match first.as_deref() {
        Some("tests" | "benches" | "examples") => Kind::Dev,
        _ => Kind::Normal,
    }
}

/// The dependencies of `pkg` that none of the sources allowed to use them
/// name (see `file_kind`; `#[cfg(test)]` items and doc comments of the
/// library and binaries count for dev-dependencies).
pub fn find_unused(pkg: &Package) -> Vec<&Dep> {
    let dir = pkg.manifest.parent().unwrap_or(Path::new("."));
    let mut used: HashMap<Kind, HashMap<String, usize>> = HashMap::new();
    let files = rust_files(dir);
    let test_only = test_only_files(&files, dir);
    for f in files {
        let Ok(src) = fs::read_to_string(&f) else { continue };
        let is_test_only = test_only.contains(&f);
        let kind = if is_test_only { Kind::Dev } else { file_kind(pkg, dir, &f) };
        referenced_names(&src, used.entry(kind).or_default());
        if is_test_only {
            // An out-of-line `#[cfg(test)]` module has the normal
            // dependencies in scope too, like an inline one.
            referenced_names(&src, used.entry(Kind::Normal).or_default());
        } else if kind == Kind::Normal {
            referenced_names(&test_only_text(&src), used.entry(Kind::Dev).or_default());
        }
    }
    let empty = HashMap::new();
    let names = |k: Kind| used.get(&k).unwrap_or(&empty);
    // A dev-dependency that repeats a normal one (for extra features in
    // tests) is used wherever the normal one is.
    let normal_keys: HashSet<&str> = pkg.deps.iter().filter(|d| d.kind == Kind::Normal).map(|d| d.key.as_str()).collect();
    let mut registries: Option<Vec<PathBuf>> = None;
    let mut out = Vec::new();
    for d in &pkg.deps {
        if d.ignored || pkg.ignored.contains(&d.key) || pkg.ignored.contains(&d.package) {
            continue;
        }
        let mut scopes = vec![names(d.kind)];
        if d.kind == Kind::Dev && normal_keys.contains(d.key.as_str()) {
            scopes.push(names(Kind::Normal));
        }
        let name = d.key.replace('-', "_");
        if scopes.iter().any(|u| u.contains_key(&name)) {
            continue;
        }
        if !d.renamed() {
            let libs = match &d.path {
                Some(p) => path_lib_name(p).into_iter().collect(),
                None => {
                    let regs = registries.get_or_insert_with(|| fs::read_dir(cargo_home().join("registry/src")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default());
                    registry_lib_names(&d.package, regs)
                }
            };
            if libs.iter().any(|lib| scopes.iter().any(|u| u.contains_key(lib))) {
                continue;
            }
        }
        out.push(d);
    }
    out
}

struct UnusedOpts {
    manifest: Option<PathBuf>,
    workspace: bool,
    json: bool,
}

const UNUSED_USAGE: &str = "usage: forge unused [--manifest-path PATH] [--workspace] [--json]\n\n\
\x20 Lists dependencies that no Rust source of the package names. Silence one with\n\
\x20 `# forge-unused: ignore` on its line, or [package.metadata.forge.unused] ignored = [..].\n\
\x20 exit status: 1 when unused dependencies are found";

pub fn unused_cmd(args: &[String]) -> i32 {
    let mut o = UnusedOpts { manifest: None, workspace: false, json: false };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--manifest-path" => match it.next() {
                Some(p) => o.manifest = Some(p.into()),
                None => return usage_error(UNUSED_USAGE, "--manifest-path needs a value"),
            },
            _ if a.starts_with("--manifest-path=") => o.manifest = Some(a["--manifest-path=".len()..].into()),
            "--workspace" | "--all" => o.workspace = true,
            "--json" => o.json = true,
            "-h" | "--help" => {
                println!("{UNUSED_USAGE}");
                return 0;
            }
            _ => return usage_error(UNUSED_USAGE, &format!("unknown option {a}")),
        }
    }
    match unused(&o) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("forge unused: {e}");
            2
        }
    }
}

fn usage_error(usage: &str, msg: &str) -> i32 {
    eprintln!("forge: {msg}\n{usage}");
    2
}

fn relative(path: &Path) -> String {
    let cwd = std::env::current_dir().ok().and_then(|c| c.canonicalize().ok());
    cwd.and_then(|c| path.strip_prefix(c).ok().map(|p| p.display().to_string())).unwrap_or_else(|| shown(path))
}

/// A canonical path as users write it: without the `\\?\` (or `\\?\UNC\`)
/// prefix `canonicalize` gives Windows paths.
fn shown(path: &Path) -> String {
    let s = path.display().to_string();
    #[cfg(windows)]
    {
        if let Some(share) = s.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{share}");
        }
        if let Some(disk) = s.strip_prefix(r"\\?\")
            && disk.as_bytes().get(1) == Some(&b':')
        {
            return disk.to_string();
        }
    }
    s
}

fn unused(o: &UnusedOpts) -> Result<i32, String> {
    let (ws, packages) = targets(o.manifest.as_deref(), o.workspace)?;
    let results: Vec<Unused> = packages.iter().map(|p| Unused { package: p, deps: find_unused(p) }).collect();
    // `[workspace.dependencies]` that no member inherits.
    let mut ws_unused: Vec<&Dep> = Vec::new();
    if let Some(w) = &ws
        && (o.workspace || packages.len() > 1 || packages.iter().any(|p| p.manifest == w.manifest))
        && packages.len() == w.members.len()
    {
        let manifests: Vec<String> = w.members.iter().filter_map(|m| fs::read_to_string(m).ok()).collect();
        for d in w.deps.values() {
            if d.ignored || w.ignored.contains(&d.key) {
                continue;
            }
            let inherited = manifests.iter().any(|text| {
                toml_edit::Document::parse(text.clone()).is_ok_and(|doc| dep_tables(&doc).iter().any(|(_, _, t)| t.get(&d.key).and_then(|i| i.as_table_like()).and_then(|t| t.get("workspace")).and_then(|v| v.as_bool()) == Some(true)))
            });
            if !inherited {
                ws_unused.push(d);
            }
        }
    }
    let total: usize = results.iter().map(|r| r.deps.len()).sum::<usize>() + ws_unused.len();
    if o.json {
        let dep = |d: &Dep, manifest: &Path| json!({ "name": d.key, "package": d.package, "kind": d.kind.table(), "target": d.target, "manifest": shown(manifest), "line": d.line });
        let out = json!({
            "packages": results.iter().map(|r| json!({
                "name": r.package.name,
                "manifest": shown(&r.package.manifest),
                "unused": r.deps.iter().map(|d| dep(d, &r.package.manifest)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "workspace_unused": ws.as_ref().map(|w| ws_unused.iter().map(|d| dep(d, &w.manifest)).collect::<Vec<_>>()).unwrap_or_default(),
            "unused_count": total,
        });
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(i32::from(total > 0));
    }
    let c = Paint::stdout();
    let mut out = String::new();
    let width = results.iter().flat_map(|r| &r.deps).chain(&ws_unused).map(|d| d.key.len()).max().unwrap_or(0);
    let row = |out: &mut String, d: &Dep, manifest: &Path| {
        let kind = match &d.target {
            Some(t) => format!("{} ({t})", d.kind.table()),
            None => d.kind.table().to_string(),
        };
        let _ = writeln!(out, "  {}  {}  {}", pad(&c.yellow(&d.key), d.key.len(), width), pad(&kind, kind.len(), 20), c.dim(&format!("{}:{}", relative(manifest), d.line)));
    };
    for r in results.iter().filter(|r| !r.deps.is_empty()) {
        let _ = writeln!(out, "{} {}", c.bold(&r.package.name), c.dim(&relative(&r.package.manifest)));
        for d in &r.deps {
            row(&mut out, d, &r.package.manifest);
        }
    }
    if let (Some(w), false) = (&ws, ws_unused.is_empty()) {
        let _ = writeln!(out, "{} {}", c.bold("[workspace.dependencies]"), c.dim("not inherited by any member"));
        for d in &ws_unused {
            row(&mut out, d, &w.manifest);
        }
    }
    if total == 0 {
        let _ = writeln!(out, "{}", c.green(&format!("ok: no unused dependencies in {} {}", packages.len(), if packages.len() == 1 { "package" } else { "packages" })));
    } else {
        let hit = results.iter().filter(|r| !r.deps.is_empty()).count();
        let _ = writeln!(
            out,
            "\n{}",
            c.yellow(&format!("{total} unused {} in {hit} of {} {}", if total == 1 { "dependency" } else { "dependencies" }, packages.len(), if packages.len() == 1 { "package" } else { "packages" }))
        );
        let _ = writeln!(out, "{}", c.dim("false positive? add `# forge-unused: ignore` to its line, or list it in [package.metadata.forge.unused] ignored"));
    }
    print!("{out}");
    Ok(i32::from(total > 0))
}

// ---------------------------------------------------------------- outdated

/// The sparse index path of a crate: `1/a`, `2/ab`, `3/a/abc`, `se/rd/serde`.
/// `None` for a name Cargo would not accept: names come from the project's
/// manifests and lock file, and never reach a URL or a path unchecked.
pub fn index_path(name: &str) -> Option<String> {
    if !valid_crate_name(name) {
        return None;
    }
    let n = name.to_ascii_lowercase();
    Some(match n.len() {
        1 => format!("1/{n}"),
        2 => format!("2/{n}"),
        3 => format!("3/{}/{n}", &n[..1]),
        _ => format!("{}/{}/{n}", &n[..2], &n[2..4]),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    pub version: Version,
    pub yanked: bool,
}

/// The releases in a sparse index file (one JSON object per line).
pub fn parse_index(text: &str) -> Vec<Release> {
    let mut out: Vec<Release> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            let v: Value = serde_json::from_str(l).ok()?;
            Some(Release { version: Version::parse(v.get("vers")?.as_str()?)?, yanked: v.get("yanked").and_then(Value::as_bool).unwrap_or(false) })
        })
        .collect();
    out.sort_by(|a, b| a.version.cmp(&b.version));
    out
}

/// Whether a downloaded index file is whole: newline-terminated, and every
/// line a JSON entry with a version. A transfer cut short leaves a last
/// line that is not, and the newest releases (listed last) would be lost.
pub fn complete_index(text: &str) -> bool {
    text.ends_with('\n')
        && text.lines().filter(|l| !l.trim().is_empty()).all(|l| {
            serde_json::from_str::<Value>(l).is_ok_and(|v| v.get("vers").is_some_and(Value::is_string))
        })
}

/// Cargo's cache of a sparse index file: a version byte, a u32 index
/// version, a header (ETag) and NUL-separated `version, JSON` pairs.
pub fn parse_cargo_cache(data: &[u8]) -> Option<String> {
    // Cargo's `CURRENT_CACHE_VERSION` and `INDEX_V_MAX`: another layout is
    // not read at all.
    const CACHE_VERSION: u8 = 3;
    const INDEX_VERSION: u32 = 2;
    if *data.first()? != CACHE_VERSION || u32::from_le_bytes(data.get(1..5)?.try_into().ok()?) != INDEX_VERSION {
        return None;
    }
    let rest = data.get(5..)?;
    let mut parts = rest.split(|&b| b == 0);
    parts.next()?;
    let mut text = String::new();
    while let (Some(_vers), Some(line)) = (parts.next(), parts.next()) {
        if line.is_empty() {
            continue;
        }
        text.push_str(std::str::from_utf8(line).ok()?);
        text.push('\n');
    }
    (!text.is_empty()).then_some(text)
}

fn cargo_cache_files(name: &str) -> Vec<PathBuf> {
    let Some(rel) = index_path(name) else { return Vec::new() };
    fs::read_dir(cargo_home().join("registry/index"))
        .map(|d| d.flatten().filter(|e| is_crates_io_registry_dir(&e.file_name().to_string_lossy())).map(|e| e.path().join(".cache").join(&rel)).filter(|p| p.is_file()).collect())
        .unwrap_or_default()
}

fn forge_cache(name: &str) -> Option<PathBuf> {
    Some(crate::store::forge_home().join("index-cache").join(index_path(name)?))
}

/// The freshest cached copy: forge's own cache or Cargo's.
fn cached_index(name: &str) -> Option<Vec<Release>> {
    let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    let mut candidates: Vec<(Option<std::time::SystemTime>, bool, PathBuf)> = Vec::new();
    if let Some(own) = forge_cache(name).filter(|p| p.is_file()) {
        candidates.push((mtime(&own), false, own));
    }
    for p in cargo_cache_files(name) {
        candidates.push((mtime(&p), true, p));
    }
    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    candidates.into_iter().find_map(|(_, cargo, p)| {
        let data = fs::read(&p).ok()?;
        let text = if cargo { parse_cargo_cache(&data)? } else { String::from_utf8(data).ok()? };
        let r = parse_index(&text);
        (!r.is_empty()).then_some(r)
    })
}

/// The sparse index base URL (`FORGE_INDEX_URL`, crates.io by default):
/// an `https`, `http` or `file` URL without spaces, quotes or controls.
fn index_base_url(configured: Option<String>) -> Result<String, String> {
    let base = configured.unwrap_or_else(|| "https://index.crates.io".into());
    let base = base.trim_end_matches('/').to_string();
    let scheme_ok = ["https://", "http://", "file://"].iter().any(|s| base.len() > s.len() && base.as_bytes()[..s.len()].eq_ignore_ascii_case(s.as_bytes()));
    if !scheme_ok || base.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '"' | '\'' | '\\')) {
        return Err(format!("invalid index URL {base:?} (FORGE_INDEX_URL must be an https, http or file URL)"));
    }
    Ok(base)
}

/// The `curl` command line for `jobs` (output file, crate name): every
/// transfer is an argument (no config file to inject into), the outputs
/// pair with the URLs in order, and `--` ends the options before them.
/// Invalid crate names are left out.
fn curl_args(base: &str, jobs: &[(PathBuf, String)]) -> Vec<std::ffi::OsString> {
    // `-q` first: no ~/.curlrc.
    let mut args: Vec<std::ffi::OsString> = ["-q", "--silent", "--fail", "--location", "--compressed", "--max-time", "60", "--parallel", "--parallel-max", "16"].iter().map(Into::into).collect();
    let valid: Vec<(&PathBuf, String)> = jobs.iter().filter_map(|(out, n)| Some((out, index_path(n)?))).collect();
    for (out, _) in &valid {
        args.push("--output".into());
        args.push(out.as_os_str().to_owned());
    }
    // One line per transfer, so a failed one is known by its output file.
    args.push("--write-out".into());
    args.push("%{exitcode} %{filename_effective}\n".into());
    args.push("--".into());
    args.extend(valid.iter().map(|(_, rel)| format!("{base}/{rel}").into()));
    args
}

fn completed_transfer_path(line: &[u8]) -> Option<PathBuf> {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let file = line.strip_prefix(b"0 ")?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(file)))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(file).ok().map(PathBuf::from)
    }
}

/// Downloads the index files of `names` into forge's cache with `curl
/// --parallel`. Names that fail keep their old cache: only a transfer curl
/// finished and a file that is whole ([`complete_index`]) replace it.
fn fetch_index(names: &[String]) -> Result<(), String> {
    let names: Vec<&String> = names.iter().filter(|n| valid_crate_name(n)).collect();
    if names.is_empty() {
        return Ok(());
    }
    let base = index_base_url(std::env::var("FORGE_INDEX_URL").ok())?;
    let dir = crate::private_tmp::PrivateDir::new("index").map_err(|e| e.to_string())?;
    let jobs: Vec<(PathBuf, String)> = names.iter().enumerate().map(|(i, n)| (dir.path().join(format!("{i}")), n.to_string())).collect();
    let mut failure = None;
    let mut done: HashSet<PathBuf> = HashSet::new();
    // A bounded command line, whatever the number of crates.
    for chunk in jobs.chunks(200) {
        let out = Command::new("curl").args(curl_args(&base, chunk)).stderr(std::process::Stdio::inherit()).output().map_err(|e| format!("curl: {e}"))?;
        if out.status.success() {
            done.extend(chunk.iter().map(|(tmp, _)| tmp.clone()));
        } else {
            failure = Some(out.status);
        }
        for line in out.stdout.split(|&b| b == b'\n') {
            if let Some(path) = completed_transfer_path(line) {
                done.insert(path);
            }
        }
    }
    let mut fetched = 0;
    let mut stale = Vec::new();
    for (tmp, n) in &jobs {
        let text = fs::read_to_string(tmp).unwrap_or_default();
        if !done.contains(tmp) || !complete_index(&text) || parse_index(&text).is_empty() {
            stale.push(n.as_str());
            continue;
        }
        let Some(dest) = forge_cache(n) else { continue };
        if let Some(p) = dest.parent() {
            let _ = crate::store::create_private_dir_all(p);
        }
        let staged = dest.with_extension(format!("tmp-{}", std::process::id()));
        if fs::write(&staged, &text).is_ok() && fs::rename(&staged, &dest).is_err() {
            let _ = fs::remove_file(&staged);
        }
        fetched += 1;
    }
    match failure {
        Some(status) if fetched == 0 => Err(format!("could not reach {base} (curl exited with {status})")),
        _ => {
            if !stale.is_empty() {
                eprintln!("forge: could not refresh the index of {}: using what was cached", stale.join(", "));
            }
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outdated {
    pub name: String,
    pub project: Option<Version>,
    pub compat: Option<Version>,
    pub latest: Option<Version>,
}

impl Outdated {
    pub fn is_outdated(&self) -> bool {
        match &self.project {
            Some(p) => self.latest.as_ref().is_some_and(|l| l > p) || self.compat.as_ref().is_some_and(|c| c > p),
            None => false,
        }
    }
}

/// Compat: the newest release `req` accepts. Latest: the newest stable
/// release (or the newest pre-release if there is no stable one). Yanked
/// releases count for neither.
pub fn classify(name: &str, project: Option<Version>, req: &VersionReq, releases: &[Release]) -> Outdated {
    let live = || releases.iter().filter(|r| !r.yanked).map(|r| &r.version);
    let compat = live().filter(|v| req.matches(v)).max().cloned();
    let latest = live().filter(|v| !v.is_pre()).max().or_else(|| live().max()).cloned();
    Outdated { name: name.to_string(), project, compat, latest }
}

/// The locked version of a dependency: the crates.io package of that name
/// among the owning member's `dependencies` edges in `Cargo.lock`. When the
/// member depends on several versions (renamed aliases, target or build
/// tables), the one the requirement accepts; when the member is not in the
/// lock file, the lock file's only candidate. Anything ambiguous is `None`.
fn locked_version(lock: &Lockfile, edges: &[Vec<usize>], owner: Option<usize>, package: &str, req: &VersionReq) -> Option<Version> {
    let unambiguous = |candidates: &mut dyn Iterator<Item = usize>| -> Option<Version> {
        let mut versions: Vec<Version> = candidates.filter(|&i| lock.packages[i].name == package && lock.packages[i].is_crates_io()).filter_map(|i| Version::parse(&lock.packages[i].version)).collect();
        versions.sort();
        versions.dedup();
        if versions.len() > 1 {
            versions.retain(|v| req.matches(v));
        }
        (versions.len() == 1).then(|| versions.remove(0))
    };
    match owner {
        Some(o) if edges[o].iter().any(|&i| lock.packages[i].name == package) => unambiguous(&mut edges[o].iter().copied()),
        _ => unambiguous(&mut (0..lock.packages.len())),
    }
}

struct OutdatedOpts {
    manifest: Option<PathBuf>,
    workspace: bool,
    root_only: bool,
    offline: bool,
    json: bool,
}

const OUTDATED_USAGE: &str = "usage: forge outdated [--manifest-path PATH] [--workspace] [--root-deps-only] [--offline] [--json]\n\n\
\x20 Compares the locked version of each crates.io dependency (Project) with the newest\n\
\x20 release its requirement accepts (Compat) and the newest stable release, or the newest\n\
\x20 pre-release if the crate has no stable release (Latest).\n\
\x20 --root-deps-only  leave out the transitive dependencies from Cargo.lock\n\
\x20 --offline         use the cached index only ($FORGE_HOME/index-cache, Cargo's cache)";

pub fn outdated_cmd(args: &[String]) -> i32 {
    let mut o = OutdatedOpts { manifest: None, workspace: false, root_only: false, offline: false, json: false };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--manifest-path" => match it.next() {
                Some(p) => o.manifest = Some(p.into()),
                None => return usage_error(OUTDATED_USAGE, "--manifest-path needs a value"),
            },
            _ if a.starts_with("--manifest-path=") => o.manifest = Some(a["--manifest-path=".len()..].into()),
            "--workspace" | "-w" => o.workspace = true,
            "--root-deps-only" | "-R" => o.root_only = true,
            "--offline" | "-o" => o.offline = true,
            "--json" => o.json = true,
            "-h" | "--help" => {
                println!("{OUTDATED_USAGE}");
                return 0;
            }
            _ => return usage_error(OUTDATED_USAGE, &format!("unknown option {a}")),
        }
    }
    match outdated(&o) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("forge outdated: {e}");
            2
        }
    }
}

struct Row {
    package: Option<String>,
    kind: Option<Kind>,
    target: Option<String>,
    result: Outdated,
}

fn outdated(o: &OutdatedOpts) -> Result<i32, String> {
    let (ws, packages) = targets(o.manifest.as_deref(), o.workspace)?;
    let lock_dir = ws.as_ref().map(|w| w.manifest.clone()).unwrap_or_else(|| packages[0].manifest.clone());
    let lock = lock_dir.parent().map(|d| d.join("Cargo.lock")).and_then(|p| fs::read_to_string(p).ok()).map(|t| parse_lockfile(&t)).transpose()?;
    let local: HashSet<&str> = lock.iter().flat_map(|l| &l.packages).filter(|p| p.source.is_none()).map(|p| p.name.as_str()).collect();

    let mut names: BTreeSet<String> = BTreeSet::new();
    for p in &packages {
        names.extend(p.deps.iter().filter(|d| d.source == Source::Registry).map(|d| d.package.clone()));
    }
    // Transitive: every crates.io package of the lock file that the
    // selected packages reach.
    let lock_edges = lock.as_ref().map(|l| l.edges()).unwrap_or_default();
    let mut transitive = BTreeSet::new();
    if !o.root_only && let Some(l) = &lock {
        let selected: HashSet<&str> = packages.iter().map(|p| p.name.as_str()).collect();
        let mut stack: Vec<usize> = l.packages.iter().enumerate().filter(|(_, p)| p.source.is_none() && selected.contains(p.name.as_str())).map(|(i, _)| i).collect();
        let mut seen: HashSet<usize> = stack.iter().copied().collect();
        while let Some(i) = stack.pop() {
            for &d in &lock_edges[i] {
                if seen.insert(d) {
                    stack.push(d);
                }
            }
        }
        transitive.extend(seen.iter().map(|&i| &l.packages[i]).filter(|p| p.is_crates_io()).filter_map(|p| Some((p.name.clone(), Version::parse(&p.version)?))));
        names.extend(transitive.iter().map(|(n, _)| n.clone()));
    }
    let names: Vec<String> = names.into_iter().filter(|n| !local.contains(n.as_str())).collect();
    if !o.offline
        && !crate::front::offline_mode()
        && let Err(e) = fetch_index(&names)
    {
        eprintln!("forge outdated: warning: {e}; using the cached index");
    }
    let mut index: HashMap<&str, Vec<Release>> = HashMap::new();
    let mut missing = Vec::new();
    for n in &names {
        match cached_index(n) {
            Some(r) => {
                index.insert(n.as_str(), r);
            }
            None => missing.push(n.clone()),
        }
    }

    let mut rows = Vec::new();
    for p in &packages {
        let owner = lock.as_ref().and_then(|l| l.local_package(&p.name, p.version.as_deref()));
        // Only exact repeats go: renamed aliases and target tables keep their row.
        let mut seen = HashSet::new();
        for d in p.deps.iter().filter(|d| d.source == Source::Registry) {
            if !seen.insert((d.key.clone(), d.package.clone(), d.kind, d.target.clone(), d.req.clone())) {
                continue;
            }
            let Some(releases) = index.get(d.package.as_str()) else { continue };
            let req = d.req.as_deref().and_then(VersionReq::parse).unwrap_or_else(|| VersionReq::parse("*").unwrap());
            let project = lock.as_ref().and_then(|l| locked_version(l, &lock_edges, owner, &d.package, &req));
            if let Some(version) = &project {
                transitive.remove(&(d.package.clone(), version.clone()));
            }
            let mut result = classify(&d.key, project, &req, releases);
            if lock.is_none() {
                // Without a lock file, the version cargo would lock.
                result.project.clone_from(&result.compat);
            }
            rows.push(Row { package: Some(p.name.clone()), kind: Some(d.kind), target: d.target.clone(), result });
        }
    }
    for (name, v) in &transitive {
        let Some(releases) = index.get(name.as_str()) else { continue };
        let req = VersionReq::parse(&format!("^{v}")).unwrap_or_else(|| VersionReq::parse("*").unwrap());
        rows.push(Row { package: None, kind: None, target: None, result: classify(name, Some(v.clone()), &req, releases) });
    }

    let outdated_count = rows.iter().filter(|r| r.result.is_outdated()).count();
    let vs = |v: &Option<Version>| v.as_ref().map(|v| v.to_string());
    if o.json {
        let out = json!({
            "dependencies": rows.iter().map(|r| json!({
                "name": r.result.name,
                "package": r.package,
                "kind": r.kind.map(Kind::label),
                "target": r.target,
                "transitive": r.package.is_none(),
                "project": vs(&r.result.project),
                "compat": vs(&r.result.compat),
                "latest": vs(&r.result.latest),
                "outdated": r.result.is_outdated(),
            })).collect::<Vec<_>>(),
            "outdated_count": outdated_count,
            "not_in_index": missing,
        });
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(0);
    }

    let c = Paint::stdout();
    let mut out = String::new();
    if !missing.is_empty() {
        eprintln!("forge outdated: warning: no index data for {} (offline and not cached?)", missing.join(", "));
    }
    let shown: Vec<&Row> = rows.iter().filter(|r| r.result.is_outdated()).collect();
    if shown.is_empty() {
        let _ = writeln!(out, "{}", c.green(&format!("ok: all {} dependencies are up to date", rows.len())));
        print!("{out}");
        return Ok(0);
    }
    let cell = |v: &Option<Version>, project: &Option<Version>| match v {
        Some(v) if Some(v) != project.as_ref() => v.to_string(),
        _ => "---".to_string(),
    };
    let mut groups: Vec<(String, Vec<&Row>)> = Vec::new();
    for r in &shown {
        let title = r.package.clone().unwrap_or_else(|| "transitive dependencies (Cargo.lock)".into());
        match groups.iter_mut().find(|(t, _)| *t == title) {
            Some((_, g)) => g.push(r),
            None => groups.push((title, vec![r])),
        }
    }
    let w_name = shown.iter().map(|r| r.result.name.len()).max().unwrap_or(0).max(4);
    let w_ver = shown.iter().flat_map(|r| [&r.result.project, &r.result.compat, &r.result.latest]).map(|v| v.as_ref().map_or(3, |v| v.to_string().len())).max().unwrap_or(0).max(7);
    for (gi, (title, group)) in groups.iter().enumerate() {
        if gi > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "{}", c.bold(title));
        let header = format!("{:w_name$}  {:w_ver$}  {:w_ver$}  {:w_ver$}  Kind", "Name", "Project", "Compat", "Latest");
        let _ = writeln!(out, "{}", c.dim(&header));
        for r in group {
            let project = r.result.project.as_ref().map_or("---".to_string(), |v| v.to_string());
            let compat = cell(&r.result.compat, &r.result.project);
            let latest = cell(&r.result.latest, &r.result.project);
            let compat_c = if compat == "---" { c.dim(&compat) } else { c.green(&compat) };
            let latest_c = if latest == "---" { c.dim(&latest) } else if r.result.latest != r.result.compat { c.red(&latest) } else { c.yellow(&latest) };
            let kind = match (r.kind, &r.target) {
                (None, _) => "transitive".to_string(),
                (Some(k), None) => k.label().to_string(),
                (Some(k), Some(t)) => format!("{} ({t})", k.label()),
            };
            let _ = writeln!(
                out,
                "{}  {}  {}  {}  {}",
                pad(&r.result.name, r.result.name.len(), w_name),
                pad(&project, project.len(), w_ver),
                pad(&compat_c, compat.len(), w_ver),
                pad(&latest_c, latest.len(), w_ver),
                c.dim(&kind)
            );
        }
    }
    let _ = writeln!(out, "\n{}", c.yellow(&format!("{outdated_count} of {} dependencies can be updated (Compat: `forge update`; Latest: edit Cargo.toml)", rows.len())));
    print!("{out}");
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(src: &str) -> BTreeSet<String> {
        let mut m = HashMap::new();
        referenced_names(src, &mut m);
        m.into_keys().collect()
    }

    fn set(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn finds_crate_references() {
        let src = r#"
use serde::Deserialize;
use anyhow;
use ::log as logging;
use {rand::Rng, regex::Regex};
extern crate libc;
#[tokio::main]
async fn main() {
    let _ = std::collections::HashMap::<u8, u8>::new();
    let x: Vec<u8> = itertools::repeat_n(0, 3).collect();
    <Vec<u8>>::new();
    foo.bar::<u8>();
    #[serde(with = "humantime_serde")]
    let s = "not_a_crate here";
    once_cell :: sync::Lazy::new(|| 0);
}
"#;
        assert_eq!(names(src), set(&["anyhow", "humantime_serde", "itertools", "libc", "log", "once_cell", "rand", "regex", "serde", "std", "tokio"]));
    }

    #[test]
    fn a_path_after_a_line_break_or_a_range_is_a_root() {
        // A doc sentence ends with `.` on its own line: `bitflags` is a crate
        // root, not a method of `Keys`.
        assert_eq!(names("//! Keys.\n\nbitflags::bitflags! {}\n"), set(&["bitflags"]));
        // `0..num_cpus::get()` and `0..=num_cpus::get()` are ranges, not field accesses.
        assert_eq!(names("for _ in 0..num_cpus::get() {}\n"), set(&["num_cpus"]));
        assert_eq!(names("for _ in 0..=num_cpus::get() {}\n"), set(&["num_cpus"]));
        // A single `.` is still a method access.
        assert_eq!(names("foo.bar::baz();\n"), set(&[]));
        // A path split across lines at `::` still treats only the first segment as root.
        assert_eq!(names("foo\n::bar::baz();\n"), set(&["foo"]));
        assert_eq!(names("a::\n inner::f();\n"), set(&["a"]));
    }

    #[test]
    fn byte_raw_strings_and_escaped_quotes_do_not_hide_code() {
        assert_eq!(names("let a = br#\"<a href=\"http://x\">\"#; dep_b::f();\n"), set(&["dep_b"]));
        assert_eq!(names("let a = cr\"C:\\\"; let u = \"http://x\"; dep_c::f();\n"), set(&["dep_c"]));
        assert_eq!(names("let q = ['\\'','\"'];\nlet u = \"http://x\"; dep_q::f();\n"), set(&["dep_q"]));
    }

    #[test]
    fn comments_do_not_count_but_doc_comments_do() {
        let src = "// uses fake_one::x\n/* fake_two::y /* nested */ fake_three::z */\n/// ```\n/// doc_crate::run();\n/// ```\n//! inner_doc::x\n/** block_doc::x */\nfn f() { let c = '\"'; let s = \"a // b\"; real::x(); }\n";
        assert_eq!(names(src), set(&["block_doc", "doc_crate", "inner_doc", "real"]));
        // Line numbers survive comment removal.
        let mut m = HashMap::new();
        referenced_names(src, &mut m);
        assert_eq!(m["real"], 8);
    }

    #[test]
    fn index_paths_follow_the_sparse_layout() {
        assert_eq!(index_path("a").as_deref(), Some("1/a"));
        assert_eq!(index_path("ab").as_deref(), Some("2/ab"));
        assert_eq!(index_path("abc").as_deref(), Some("3/a/abc"));
        assert_eq!(index_path("Serde_JSON").as_deref(), Some("se/rd/serde_json"));
    }

    #[test]
    fn only_whole_index_files_are_kept() {
        let one = r#"{"name":"a","vers":"1.0.0","deps":[],"cksum":"x","features":{},"yanked":false}"#;
        let two = r#"{"name":"a","vers":"2.0.0","deps":[],"cksum":"y","features":{},"yanked":false}"#;
        assert!(complete_index(&format!("{one}\n{two}\n")));
        // Cut in the last entry, or before its newline: the 2.0.0 line is gone.
        assert!(!complete_index(&format!("{one}\n{}", &two[..30])));
        assert!(!complete_index(&format!("{one}\n{two}")));
        assert!(!complete_index(&format!("{one}\n<html>oops</html>\n")));
        assert!(!complete_index(&format!("{one}\n{{\"name\":\"a\"}}\n")));
    }

    #[test]
    fn crafted_crate_names_never_reach_curl_or_the_cache() {
        let crafted = ["", "..", "../../etc/passwd", "a/b", "x\"\noutput = \"/tmp/pwned", "foo bar", "-o", "a\\b", "caf\u{e9}"];
        for n in crafted {
            assert_eq!(index_path(n), None, "{n:?}");
            assert!(forge_cache(n).is_none(), "{n:?}");
            assert!(cargo_cache_files(n).is_empty(), "{n:?}");
        }
        let jobs: Vec<(PathBuf, String)> = ["serde"].iter().chain(crafted.iter()).enumerate().map(|(i, n)| (PathBuf::from(format!("/out/{i}")), n.to_string())).collect();
        let args: Vec<String> = curl_args("https://index.example", &jobs).iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let dash = args.iter().position(|a| a == "--").unwrap();
        // One transfer: the valid name, its URL after `--`, its output before.
        assert_eq!(&args[dash + 1..], ["https://index.example/se/rd/serde"]);
        assert_eq!(args.iter().filter(|a| *a == "--output").count(), 1);
        assert_eq!(args[0], "-q");
        // Each transfer reports its exit code and output file.
        assert_eq!(args[dash - 2..dash], ["--write-out", "%{exitcode} %{filename_effective}\n"]);
        assert!(!args.iter().any(|a| a.contains("pwned") || a.contains("passwd") || a.contains("--config")), "{args:?}");
    }

    #[test]
    fn completed_transfer_matching_keeps_native_path_bytes() {
        assert_eq!(completed_transfer_path(b"0 /tmp/index/0"), Some(PathBuf::from("/tmp/index/0")));
        assert_eq!(completed_transfer_path(b"0 /tmp/index/0\r"), Some(PathBuf::from("/tmp/index/0")));
        assert_eq!(completed_transfer_path(b"22 /tmp/index/1"), None);
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let raw = b"/tmp/dir-\xff/0";
            let mut line = b"0 ".to_vec();
            line.extend_from_slice(raw);
            assert_eq!(completed_transfer_path(&line), Some(PathBuf::from(std::ffi::OsStr::from_bytes(raw))));
        }
    }

    #[test]
    fn index_urls_are_validated() {
        let check = |v: &str| index_base_url(Some(v.to_string()));
        assert_eq!(index_base_url(None).unwrap(), "https://index.crates.io");
        assert_eq!(check("https://index.crates.io/").unwrap(), "https://index.crates.io");
        assert!(check("file:///tmp/index").is_ok());
        assert!(check("https://example.com/caf\u{e9}").is_ok());
        for bad in ["ftp://x", "-K/etc/passwd", "https://x\"\nurl = \"y", "https://a b", "index.crates.io", "https:/\u{e9}"] {
            assert!(check(bad).is_err(), "{bad:?}");
        }
    }

    const INDEX: &str = r#"{"name":"rand","vers":"0.8.4","deps":[],"cksum":"x","features":{},"yanked":false}
{"name":"rand","vers":"0.8.5","deps":[],"cksum":"x","features":{},"yanked":false}
{"name":"rand","vers":"0.8.6","deps":[],"cksum":"x","features":{},"yanked":true}
{"name":"rand","vers":"0.9.0","deps":[],"cksum":"x","features":{},"yanked":false}
{"name":"rand","vers":"0.9.1","deps":[],"cksum":"x","features":{},"yanked":false}
{"name":"rand","vers":"0.10.0-rc.1","deps":[],"cksum":"x","features":{},"yanked":false}
"#;

    #[test]
    fn parses_index_lines_and_classifies() {
        let r = parse_index(INDEX);
        assert_eq!(r.len(), 6);
        assert!(r[2].yanked);
        let v = |s: &str| Some(Version::parse(s).unwrap());
        let c = classify("rand", v("0.8.4"), &VersionReq::parse("0.8").unwrap(), &r);
        assert_eq!((c.compat.clone(), c.latest.clone()), (v("0.8.5"), v("0.9.1")));
        assert!(c.is_outdated());
        let c = classify("rand", v("0.9.1"), &VersionReq::parse("0.9").unwrap(), &r);
        assert_eq!((c.compat.clone(), c.latest.clone()), (v("0.9.1"), v("0.9.1")));
        assert!(!c.is_outdated());
        // Pre-releases only when asked for.
        let c = classify("rand", v("0.10.0-rc.1"), &VersionReq::parse("^0.10.0-rc.1").unwrap(), &r);
        assert_eq!(c.compat, v("0.10.0-rc.1"));
        let only_pre = parse_index("{\"vers\":\"1.0.0-alpha\"}\n");
        assert_eq!(classify("x", None, &VersionReq::parse("*").unwrap(), &only_pre).latest, v("1.0.0-alpha"));
    }

    #[test]
    fn reads_cargos_index_cache() {
        let mut data = vec![3u8, 2, 0, 0, 0];
        data.extend_from_slice(b"etag: \"abc\"\0");
        for line in INDEX.lines().take(2) {
            let vers = serde_json::from_str::<Value>(line).unwrap()["vers"].as_str().unwrap().to_string();
            data.extend_from_slice(vers.as_bytes());
            data.push(0);
            data.extend_from_slice(line.as_bytes());
            data.push(0);
        }
        let text = parse_cargo_cache(&data).unwrap();
        assert_eq!(parse_index(&text).len(), 2);
        assert!(parse_cargo_cache(&[3, 2]).is_none());
        // Another cache or index layout version is not read.
        let mut other = data.clone();
        other[0] = 4;
        assert!(parse_cargo_cache(&other).is_none());
        let mut other = data.clone();
        other[1] = 1;
        assert!(parse_cargo_cache(&other).is_none());
    }

    const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

    #[test]
    fn locked_versions_follow_the_owners_lock_edges() {
        let lock = parse_lockfile(&format!(
            r#"version = 4
[[package]]
name = "app"
version = "0.1.0"
dependencies = ["foo 0.1.5", "foo 0.2.3", "bar"]

[[package]]
name = "other"
version = "0.1.0"
dependencies = ["bar 2.0.0"]

[[package]]
name = "foo"
version = "0.1.5"
source = "{CRATES_IO}"

[[package]]
name = "foo"
version = "0.2.3"
source = "{CRATES_IO}"

[[package]]
name = "foo"
version = "0.2.9"
source = "{CRATES_IO}"

[[package]]
name = "bar"
version = "1.0.0"
source = "{CRATES_IO}"

[[package]]
name = "bar"
version = "2.0.0"
source = "{CRATES_IO}"
"#
        ))
        .unwrap();
        let edges = lock.edges();
        let req = |r: &str| VersionReq::parse(r).unwrap();
        let v = |s: &str| Some(Version::parse(s).unwrap());
        // `foo = "0.1"` and `foo2 = { package = "foo", version = "0.2" }`.
        assert_eq!(locked_version(&lock, &edges, Some(0), "foo", &req("0.1")), v("0.1.5"));
        assert_eq!(locked_version(&lock, &edges, Some(0), "foo", &req("0.2")), v("0.2.3"), "not the newest 0.2 of the lock file");
        // `bar` resolves through app's edge (1.0.0), even with a loose requirement.
        assert_eq!(locked_version(&lock, &edges, Some(0), "bar", &req("*")), v("1.0.0"));
        assert_eq!(locked_version(&lock, &edges, Some(1), "bar", &req("*")), v("2.0.0"));
        // No owner: only an unambiguous candidate.
        assert_eq!(locked_version(&lock, &edges, None, "bar", &req("*")), None);
        assert_eq!(locked_version(&lock, &edges, None, "bar", &req("1")), v("1.0.0"));
        assert_eq!(locked_version(&lock, &edges, None, "foo", &req("0.2")), None);
    }

    #[test]
    fn unused_scopes_each_table_to_its_targets() {
        let dir = crate::private_tmp::PrivateDir::new("unused-scope-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "scoped"
version = "0.1.0"

[dependencies]
fx-only-build = "1"
fx-lib = "1"
fx-test-only = "1"
fx-shared = "1"

[dev-dependencies]
fx-cfg-test = "1"
fx-doc = "1"
fx-dev-in-lib = "1"
fx-shared = { version = "1", features = ["x"] }
fx-example = "1"

[build-dependencies]
fx-cc = "1"
fx-lib-in-build = "1"
"#,
        );
        write("build.rs", "fn main() { fx_cc::Build::new(); fx_only_build::go(); }\n");
        write(
            "src/lib.rs",
            "//! ```\n//! fx_doc::run();\n//! ```\npub fn f() { fx_lib::x(); fx_dev_in_lib::x(); fx_lib_in_build::x(); fx_shared::x(); }\n\n#[cfg(test)]\nmod tests {\n    use fx_cfg_test::Thing;\n    #[test]\n    fn t() { let s = \"}\"; }\n}\n\nfn after() { let _ = 1; }\n",
        );
        write("tests/it.rs", "use fx_test_only::*;\n");
        write("examples/demo.rs", "fn main() { fx_example::run(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        assert_eq!(pkg.build_script.as_deref(), Some(root.join("build.rs").as_path()));
        let unused: Vec<String> = find_unused(&pkg).iter().map(|d| format!("{} {}", d.key, d.kind.label())).collect();
        assert_eq!(unused, ["fx-only-build normal", "fx-test-only normal", "fx-dev-in-lib dev", "fx-lib-in-build build"]);
    }

    #[test]
    fn cfg_test_file_modules_use_dev_dependencies() {
        let dir = crate::private_tmp::PrivateDir::new("unused-cfg-file-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "cfg-files"
version = "0.1.0"

[dev-dependencies]
fx-unit = "1"
fx-nested = "1"
fx-mod-rs = "1"
"#,
        );
        // A `#[cfg(test)] mod tests;` file module, and the files it declares:
        // src/tests/helpers.rs resolves its own modules in src/tests/helpers/.
        write("src/lib.rs", "mod nested;\n\npub fn f() {}\n\n#[cfg(test)]\nmod tests;\n");
        write("src/tests.rs", "mod helpers;\n\n#[test]\nfn t() { fx_unit::x(); }\n");
        write("src/tests/helpers.rs", "mod data;\n");
        write("src/tests/helpers/data.rs", "fn d() { fx_nested::x(); }\n");
        // `mod.rs` looks for its modules beside it.
        write("src/nested/mod.rs", "#[cfg(test)]\nmod tests;\n");
        write("src/nested/tests.rs", "fn t() { fx_mod_rs::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn cfg_test_file_modules_use_normal_dependencies_too() {
        let dir = crate::private_tmp::PrivateDir::new("unused-cfg-file-normal").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "cfg-files-normal"
version = "0.1.0"

[dependencies]
fx-normal = "1"

[dev-dependencies]
fx-dev = "1"
"#,
        );
        // A normal dependency used only inside an out-of-line test module is
        // used, as it would be in an inline `#[cfg(test)] mod tests`.
        write("src/lib.rs", "pub fn f() {}\n\n#[cfg(test)]\nmod tests;\n");
        write("src/tests.rs", "#[test]\nfn t() { fx_normal::x(); fx_dev::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn skip_char_skips_a_quote_escaped_in_a_char_literal() {
        assert_eq!(skip_char(b"'\\''", 0), 4);
        assert_eq!(skip_char(b"'\\\\'", 0), 4);
        assert_eq!(skip_char(b"'\\n'", 0), 4);
        assert_eq!(skip_char(b"'x'", 0), 3);
    }

    #[test]
    fn cfg_test_bin_module_files_resolve_like_rustc() {
        let dir = crate::private_tmp::PrivateDir::new("unused-cfg-bin-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "cfg-bin"
version = "0.1.0"

[dev-dependencies]
fx-bin-data = "1"
"#,
        );
        // A bin target whose test module sits in src/bin/tool/tests/.
        write("src/bin/tool/main.rs", "fn main() {}\n\n#[cfg(test)]\nmod tests;\n");
        write("src/bin/tool/tests.rs", "mod helpers;\n");
        write("src/bin/tool/tests/helpers.rs", "mod data;\n");
        write("src/bin/tool/tests/helpers/data.rs", "fn d() { fx_bin_data::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn a_module_declared_for_tests_and_outside_them_is_normal() {
        let dir = crate::private_tmp::PrivateDir::new("unused-both-cfg-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "both-cfg"
version = "0.1.0"

[dependencies]
fx-both = "1"
"#,
        );
        // The same module, compiled with and without the test harness.
        write("src/lib.rs", "#[cfg(test)]\nmod imp;\n#[cfg(not(test))]\nmod imp;\n");
        write("src/imp.rs", "fn f() { fx_both::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn inline_cfg_test_modules_resolve_under_the_inline_name() {
        let dir = crate::private_tmp::PrivateDir::new("unused-inline-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "inline-test"
version = "0.1.0"

[dev-dependencies]
fx-inline = "1"
"#,
        );
        // `mod helper;` in an inline module resolves to src/outer/helper.rs.
        write("src/lib.rs", "pub fn f() {}\n\n#[cfg(test)]\nmod outer {\n    mod helper;\n}\n");
        write("src/outer/helper.rs", "fn h() { fx_inline::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn a_cfg_that_can_hold_without_tests_is_normal() {
        let dir = crate::private_tmp::PrivateDir::new("unused-any-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "any-test"
version = "0.1.0"

[dependencies]
fx-unix = "1"
fx-feature = "1"
"#,
        );
        // `any(test, ...)` also holds in a normal build, so these modules are
        // not test-only and the dependencies they name are normal ones.
        write("src/lib.rs", "#[cfg(any(test, unix))]\nmod a;\n\n#[cfg(any(test, feature = \"x\"))]\nmod b;\n");
        write("src/a.rs", "fn f() { fx_unix::x(); }\n");
        write("src/b.rs", "fn f() { fx_feature::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn raw_identifier_modules_are_resolved() {
        let dir = crate::private_tmp::PrivateDir::new("unused-raw-mod").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "raw-mod"
version = "0.1.0"

[dev-dependencies]
fx-raw = "1"
"#,
        );
        // `mod r#foo;` names src/foo.rs.
        write("src/lib.rs", "pub fn f() {}\n\n#[cfg(test)]\nmod r#foo;\n");
        write("src/foo.rs", "fn f() { fx_raw::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn nested_cfg_cannot_make_a_module_test_only() {
        let dir = crate::private_tmp::PrivateDir::new("unused-nested-cfg").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "nested-cfg"
version = "0.1.0"

[dependencies]
fx-never = "1"
fx-never2 = "1"
"#,
        );
        // `b` is inside a test module but disabled by `not(test)`, so a test
        // build never compiles it; the same for `d` under the test-only `c`.
        write("src/lib.rs", "#[cfg(test)]\nmod a {\n    #[cfg(not(test))]\n    mod b;\n}\n\n#[cfg(test)]\nmod c;\n");
        write("src/a/b.rs", "fn f() { fx_never::x(); }\n");
        write("src/c.rs", "#[cfg(not(test))]\nmod d;\n");
        write("src/c/d.rs", "fn f() { fx_never2::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn test_only_text_does_not_skip_closing_delimiters_after_chars() {
        for src in [
            "#[cfg(test)]\nmod t { fn g() -> char {'x'} }\nfn after() { real_after::x(); }\n",
            "#[cfg(test)]\nmod t { fn g() { let a = ['x']; } }\nfn after() { real_after::x(); }\n",
            "#[cfg(test)]\nmod t { fn g() { f('x'); } }\nfn after() { real_after::x(); }\n",
        ] {
            let t = test_only_text(src);
            assert_eq!(t.len(), src.len());
            assert!(names(&t).is_empty(), "normal code leaked into test-only text: {t}");
        }
    }

    #[test]
    fn doc_comments_do_not_declare_normal_modules() {
        let dir = crate::private_tmp::PrivateDir::new("unused-doc-normal-mod").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "doc-normal-mod"
version = "0.1.0"

[dev-dependencies]
fx-dev = "1"
"#,
        );
        // The doc comment is not a second, unconditional declaration.
        write("src/lib.rs", "/// mod tests;\n#[cfg(test)]\nmod tests;\n");
        write("src/tests.rs", "fn t() { fx_dev::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn doc_comments_do_not_declare_test_modules() {
        let dir = crate::private_tmp::PrivateDir::new("unused-doc-test-mod").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "doc-test-mod"
version = "0.1.0"

[dependencies]
fx-normal = "1"
"#,
        );
        // A module mentioned only by a doctest is not compiled at all.
        write("src/lib.rs", "#[cfg(test)]\nmod tests;\n");
        write("src/tests.rs", "/// ```\n/// mod ghost;\n/// ```\n");
        write("src/tests/ghost.rs", "fn f() { fx_normal::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn prefixed_raw_strings_do_not_hide_test_modules() {
        let dir = crate::private_tmp::PrivateDir::new("unused-prefixed-raw").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "prefixed-raw"
version = "0.1.0"

[dev-dependencies]
fx-raw = "1"
"#,
        );
        write("src/tests.rs", "fn t() { fx_raw::x(); }\n");
        let mut failures = Vec::new();
        for (prefix, ty) in [("br", "&[u8]"), ("cr", "&std::ffi::CStr"), ("r", "&str")] {
            let lib = format!("const S: {ty} = {prefix}#\"a \" // not a comment \"#;\n#[cfg(test)]\nmod tests;\n");
            write("src/lib.rs", &lib);
            if strip_comments(&lib) != lib {
                failures.push(format!("{prefix}: comment markers were blanked"));
            }
            let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
            let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
            if !unused.is_empty() {
                failures.push(format!("{prefix}: reported unused: {unused:?}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn nested_main_and_lib_modules_are_not_crate_roots() {
        let dir = crate::private_tmp::PrivateDir::new("unused-nested-root-names").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "nested-root-names"
version = "0.1.0"

[dev-dependencies]
fx-main = "1"
fx-lib = "1"
"#,
        );
        write("src/lib.rs", "#[cfg(test)]\nmod foo;\n");
        write("src/foo.rs", "mod lib;\nmod main;\n");
        write("src/foo/main.rs", "#[test]\nfn nested_main_test() { fx_main::x(); }\n");
        write("src/foo/lib.rs", "#[test]\nfn nested_lib_test() { fx_lib::x(); }\n");
        let files = ["src/lib.rs", "src/foo.rs", "src/foo/main.rs", "src/foo/lib.rs"].map(|f| root.join(f));
        let test_only = test_only_files(&files, root);
        assert!(test_only.contains(&root.join("src/foo/main.rs")), "nested main.rs was treated as a crate root");
        assert!(test_only.contains(&root.join("src/foo/lib.rs")), "nested lib.rs was treated as a crate root");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn genuine_bin_roots_keep_their_test_modules() {
        let dir = crate::private_tmp::PrivateDir::new("unused-real-bin-roots").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"[package]
name = "real-bin-roots"
version = "0.1.0"

[dev-dependencies]
fx-direct = "1"
fx-nested = "1"
"#,
        );
        write("src/bin/direct.rs", "#[cfg(test)]\nmod tests;\n");
        write("src/bin/direct/tests.rs", "fn t() { fx_direct::x(); }\n");
        write("src/bin/nested/main.rs", "#[cfg(test)]\nmod tests;\n");
        write("src/bin/nested/tests.rs", "fn t() { fx_nested::x(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "reported unused: {unused:?}");
    }

    #[test]
    fn test_only_text_skips_raw_strings_and_chars() {
        let src = "#[cfg(test)]\nmod t {\n    const A: &str = r#\"a \" } mod nope;\"#;\n    const B: char = '\"';\n    fn g() { test_c::x(); }\n}\nfn after() { real_d::x(); }\n";
        let t = test_only_text(src);
        assert_eq!(t.len(), src.len());
        assert_eq!(names(&t), set(&["test_c"]));
    }

    #[test]
    fn test_only_text_keeps_cfg_test_items_and_doc_comments() {
        let src = "/// doc_a::x\nfn f() { real_b::x(); }\n#[cfg(test)]\nmod t { fn g() { test_c::x(); } }\n#[cfg(not(test))]\nfn h() { not_test_d::x(); }\n#[cfg(all(test, unix))]\nuse test_e::Y;\nfn z() { after_f::x(); }\n";
        let t = test_only_text(src);
        assert_eq!(t.len(), src.len());
        assert_eq!(t.lines().count(), src.lines().count());
        assert_eq!(names(&t), set(&["doc_a", "test_c", "test_e"]));
    }

    #[test]
    fn finds_an_explicit_workspace_outside_the_package_ancestors() {
        let dir = crate::private_tmp::PrivateDir::new("explicit-workspace-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "ws/Cargo.toml",
            r#"[workspace]
members = ["../member"]

[workspace.dependencies]
serde = "1"

[workspace.metadata.forge.unused]
ignored = ["serde"]
"#,
        );
        write(
            "member/Cargo.toml",
            r#"[package]
name = "member"
version = "0.1.0"
workspace = "../ws"

[dependencies]
serde = { workspace = true }
"#,
        );
        write("member/src/lib.rs", "pub fn f() {}\n");
        let manifest = root.join("member/Cargo.toml").canonicalize().unwrap();
        let (ws, packages) = targets(Some(&manifest), false).unwrap();
        let ws = ws.unwrap();
        assert_eq!(ws.manifest, root.join("ws/Cargo.toml").canonicalize().unwrap());
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].deps[0].req.as_deref(), Some("1"));
        assert!(packages[0].ignored.contains("serde"));
        assert!(find_unused(&packages[0]).is_empty());
    }

    #[test]
    fn inline_target_tables_are_dev_targets() {
        let dir = crate::private_tmp::PrivateDir::new("inline-target-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "Cargo.toml",
            r#"test = [{ name = "it", path = "checks/it.rs" }]
bench = [{ name = "perf", path = "perf/bench.rs" }]

[package]
name = "inline-target"
version = "0.1.0"

[dev-dependencies]
fx-inline = "1"
"#,
        );
        write("src/lib.rs", "pub fn f() {}\n");
        write("checks/it.rs", "fn t() { fx_inline::go(); }\n");
        write("perf/bench.rs", "fn b() { fx_inline::go(); }\n");
        let pkg = load_package(&root.join("Cargo.toml"), None).unwrap();
        assert_eq!(pkg.dev_targets, [root.join("checks/it.rs"), root.join("perf/bench.rs")]);
        assert!(find_unused(&pkg).is_empty());
    }

    #[test]
    fn globs_members() {
        let dir = crate::private_tmp::PrivateDir::new("glob-test").unwrap();
        for d in ["crates/a", "crates/b", "crates/bb", "tools/x"] {
            fs::create_dir_all(dir.path().join(d)).unwrap();
        }
        let rel = |v: Vec<PathBuf>| v.iter().map(|p| p.strip_prefix(dir.path()).unwrap().to_string_lossy().replace('\\', "/")).collect::<Vec<_>>();
        assert_eq!(rel(glob(dir.path(), "crates/*")), ["crates/a", "crates/b", "crates/bb"]);
        assert_eq!(rel(glob(dir.path(), "crates/b?")), ["crates/bb"]);
        assert_eq!(rel(glob(dir.path(), "tools/x")), ["tools/x"]);
        // A directory reached through a link is a member, as Cargo finds it.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path().join("tools/x"), dir.path().join("crates/linked")).unwrap();
            assert_eq!(rel(glob(dir.path(), "crates/*")), ["crates/a", "crates/b", "crates/bb", "crates/linked"]);
        }
    }

    #[test]
    fn an_explicit_crates_io_registry_is_the_default_one() {
        let dir = crate::private_tmp::PrivateDir::new("explicit-crates-io").unwrap();
        fs::write(
            dir.path().join("Cargo.toml"),
            r#"[package]
name = "app"
version = "0.1.0"

[dependencies]
by-name = { version = "1", registry = "crates-io" }
by-index = { version = "1", registry-index = "https://github.com/rust-lang/crates.io-index" }
by-sparse = { version = "1", registry-index = "sparse+https://index.crates.io/" }
mirror = { version = "1", registry = "my-mirror" }
other = { version = "1", registry-index = "https://example.com/index" }
"#,
        )
        .unwrap();
        let pkg = load_package(&dir.path().join("Cargo.toml"), None).unwrap();
        let source = |key: &str| pkg.deps.iter().find(|d| d.key == key).unwrap().source.clone();
        // Cargo reserves `crates-io` for the default registry and accepts its
        // index URLs, so none of these is an alternative registry.
        assert_eq!(source("by-name"), Source::Registry);
        assert_eq!(source("by-index"), Source::Registry);
        assert_eq!(source("by-sparse"), Source::Registry);
        assert_eq!(source("mirror"), Source::OtherRegistry);
        assert_eq!(source("other"), Source::OtherRegistry);
    }

    #[test]
    fn globs_members_recursively_with_double_star() {
        let dir = crate::private_tmp::PrivateDir::new("glob-recursive-test").unwrap();
        let root = dir.path();
        for d in ["crates/b", "crates/x", "crates/x/bb", "crates/y", "crates/y/z", "crates/y/z/bbb"] {
            fs::create_dir_all(root.join(d)).unwrap();
            fs::write(root.join(d).join("Cargo.toml"), "[package]\nname = \"p\"\nversion = \"0.1.0\"\n").unwrap();
        }
        // The directories load_workspace keeps: those with a manifest.
        let members = |pattern: &str| {
            let mut v: Vec<String> = glob(root, pattern).into_iter().filter(|d| d.join("Cargo.toml").is_file()).map(|p| p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")).collect();
            v.sort();
            v
        };
        // Cargo's glob crate: a trailing `**` is every directory below, not the base.
        assert_eq!(members("crates/**"), ["crates/b", "crates/x", "crates/x/bb", "crates/y", "crates/y/z", "crates/y/z/bbb"]);
        // `**` matches zero or more whole components; `*` stays in one.
        assert_eq!(members("crates/**/b*"), ["crates/b", "crates/x/bb", "crates/y/z/bbb"]);
        assert_eq!(members("**/b*"), ["crates/b", "crates/x/bb", "crates/y/z/bbb"]);
        assert_eq!(members("crates/*"), ["crates/b", "crates/x", "crates/y"]);
        // Consecutive `**` are one, as in the glob crate.
        assert_eq!(members("crates/**/**"), members("crates/**"));
    }

    #[test]
    fn globs_members_with_cargo_character_classes() {
        let dir = crate::private_tmp::PrivateDir::new("glob-class-test").unwrap();
        for d in ["crates/a", "crates/b", "crates/c", "crates/[x]"] {
            fs::create_dir_all(dir.path().join(d)).unwrap();
        }
        let rel = |v: Vec<PathBuf>| v.iter().map(|p| p.strip_prefix(dir.path()).unwrap().to_string_lossy().replace('\\', "/")).collect::<Vec<_>>();
        // Cargo expands `[...]` sets, ranges and `[!...]` negation in members.
        assert_eq!(rel(glob(dir.path(), "crates/[ab]")), ["crates/a", "crates/b"]);
        assert_eq!(rel(glob(dir.path(), "crates/[a-c]")), ["crates/a", "crates/b", "crates/c"]);
        assert_eq!(rel(glob(dir.path(), "crates/[!a]")), ["crates/b", "crates/c"]);
        // `^` is a set character, not a negation: only `a` matches `[^a]`.
        assert_eq!(rel(glob(dir.path(), "crates/[^a]")), ["crates/a"]);
        // A pattern that matches nothing is its literal path, as in Cargo.
        assert_eq!(rel(glob(dir.path(), "crates/[x]")), ["crates/[x]"]);
    }

    #[test]
    fn globs_members_with_double_star_and_character_classes() {
        let dir = crate::private_tmp::PrivateDir::new("glob-recursive-class-test").unwrap();
        let root = dir.path();
        for d in ["crates/a", "crates/c", "crates/x/b1", "crates/x/c1", "crates/y/z/a2"] {
            fs::create_dir_all(root.join(d)).unwrap();
            fs::write(root.join(d).join("Cargo.toml"), "[package]\nname = \"p\"\nversion = \"0.1.0\"\n").unwrap();
        }
        let members = |pattern: &str| {
            let mut v: Vec<String> = glob(root, pattern).into_iter().filter(|d| d.join("Cargo.toml").is_file()).map(|p| p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")).collect();
            v.sort();
            v
        };
        // `**` reaches every depth and `[...]` still filters the last component.
        assert_eq!(members("crates/**/[ab]*"), ["crates/a", "crates/x/b1", "crates/y/z/a2"]);
        assert_eq!(members("crates/**/[!ab]*"), ["crates/c", "crates/x/c1"]);
    }

    #[test]
    fn excludes_are_literal_paths_like_cargo() {
        let dir = crate::private_tmp::PrivateDir::new("exclude-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        for name in ["a", "b", "bb"] {
            write(&format!("crates/{name}/Cargo.toml"), &format!("[package]\nname = \"p-{name}\"\nversion = \"0.1.0\"\n"));
        }
        let members = |ws: &Workspace| ws.members.iter().map(|m| m.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
        // Cargo does not expand a glob in `exclude`: "crates/b*" excludes nothing.
        write("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/b*\"]\n");
        assert_eq!(members(&load_workspace(&root.join("Cargo.toml"), true).unwrap()), ["a", "b", "bb"]);
        // An excluded parent directory excludes every glob member below it.
        write("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates\"]\n");
        assert!(load_workspace(&root.join("Cargo.toml"), true).unwrap().members.is_empty());
        // An exact path excludes one member.
        write("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\nexclude = [\"crates/b\"]\n");
        assert_eq!(members(&load_workspace(&root.join("Cargo.toml"), true).unwrap()), ["a", "bb"]);
        // A member named by hand stays, as Cargo keeps it.
        write("Cargo.toml", "[workspace]\nmembers = [\"crates/a\"]\nexclude = [\"crates\"]\n");
        assert_eq!(members(&load_workspace(&root.join("Cargo.toml"), true).unwrap()), ["a"]);
    }

    #[test]
    fn inherited_dependencies_keep_the_workspace_entry() {
        // Cargo resolves `workspace = true` to the [workspace.dependencies]
        // entry: a member's version, path, git, registry and package keys are
        // ignored (only features, default-features and optional are added).
        let dir = crate::private_tmp::PrivateDir::new("inherited-dep-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write(
            "ws/Cargo.toml",
            r#"[workspace]
members = ["../member", "shared"]

[workspace.dependencies]
shared = { path = "shared", version = "1" }
plain = "1"
"#,
        );
        write("ws/shared/Cargo.toml", "[package]\nname = \"shared\"\nversion = \"0.1.0\"\n");
        write("ws/shared/src/lib.rs", "");
        write(
            "member/Cargo.toml",
            r#"[package]
name = "member"
version = "0.1.0"
workspace = "../ws"

[dependencies]
shared = { workspace = true, version = "9", path = "../elsewhere" }
plain = { workspace = true, git = "https://example.com/plain.git", package = "other" }
"#,
        );
        write("member/src/lib.rs", "");
        let manifest = root.join("member/Cargo.toml").canonicalize().unwrap();
        let (_, packages) = targets(Some(&manifest), false).unwrap();
        let dep = |key: &str| packages[0].deps.iter().find(|d| d.key == key).unwrap().clone();
        let shared = dep("shared");
        assert_eq!(shared.req.as_deref(), Some("1"));
        assert_eq!(shared.source, Source::Path);
        assert_eq!(shared.path.as_deref().map(|p| p.canonicalize().unwrap()), Some(root.join("ws/shared").canonicalize().unwrap()));
        let plain = dep("plain");
        assert_eq!(plain.package, "plain");
        assert_eq!(plain.source, Source::Registry);
        assert_eq!(plain.req.as_deref(), Some("1"));
    }

    #[test]
    #[cfg(unix)]
    fn follows_a_symlinked_source_directory() {
        let dir = crate::private_tmp::PrivateDir::new("symlink-src-test").unwrap();
        let root = dir.path();
        let write = |rel: &str, text: &str| {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        };
        write("pkg/Cargo.toml", "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\n\n[dependencies]\nfx-linked = \"1\"\n");
        write("pkg/src/lib.rs", "mod shared;\n");
        write("shared/mod.rs", "pub fn f() { fx_linked::x(); }\n");
        std::os::unix::fs::symlink(root.join("shared"), root.join("pkg/src/shared")).unwrap();
        // A link back to an ancestor is not walked again.
        std::os::unix::fs::symlink(root.join("pkg/src"), root.join("pkg/src/loop")).unwrap();
        let pkg = load_package(&root.join("pkg/Cargo.toml"), None).unwrap();
        let unused: Vec<&str> = find_unused(&pkg).iter().map(|d| d.key.as_str()).collect();
        assert!(unused.is_empty(), "a dependency used behind a symlinked directory is used: {unused:?}");
    }
}
