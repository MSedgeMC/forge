//! `forge audit`: security advisories, licenses and SBOMs for `Cargo.lock`.
//!
//! Stands in for `cargo audit` (RustSec advisories), the license part of
//! `cargo deny`, and SBOM generators (CycloneDX 1.5, SPDX 2.3):
//!
//! ```text
//! forge audit [--lockfile PATH] [--db PATH] [--no-fetch] [--ignore ID]...
//!             [--deny-warnings] [--licenses] [--sbom cyclonedx|spdx] [--sbom-out PATH] [--json]
//! ```
//!
//! The advisory database is the official RustSec git repository, cloned
//! shallowly into `$FORGE_HOME/advisory-db` (refreshed at most hourly) with
//! the `git` command. `--db DIR` reads another copy, `--no-fetch` never
//! touches the network. Advisories are matched against every crates.io
//! package of the lock file with Cargo's version ranges (`semver.rs`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::semver::{Version, VersionReq};

const DB_URL: &str = "https://github.com/rustsec/advisory-db.git";
const REFRESH: Duration = Duration::from_secs(3600);

// ---------------------------------------------------------------- output

/// ANSI colors when stdout is a terminal and `NO_COLOR` is unset.
#[derive(Clone, Copy)]
pub struct Paint(pub bool);

impl Paint {
    pub fn stdout() -> Paint {
        Paint(std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()))
    }

    pub fn paint(self, code: &str, s: &str) -> String {
        if self.0 { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }

    pub fn bold(self, s: &str) -> String {
        self.paint("1", s)
    }

    pub fn dim(self, s: &str) -> String {
        self.paint("2", s)
    }

    pub fn red(self, s: &str) -> String {
        self.paint("1;31", s)
    }

    pub fn yellow(self, s: &str) -> String {
        self.paint("33", s)
    }

    pub fn green(self, s: &str) -> String {
        self.paint("32", s)
    }

    pub fn cyan(self, s: &str) -> String {
        self.paint("36", s)
    }
}

/// `s` padded to `width` display columns (ASCII), whatever its colors.
pub fn pad(colored: &str, plain_len: usize, width: usize) -> String {
    format!("{colored}{}", " ".repeat(width.saturating_sub(plain_len)))
}

pub fn cargo_home() -> PathBuf {
    if let Some(h) = std::env::var_os("CARGO_HOME") {
        return PathBuf::from(h);
    }
    std::env::home_dir().unwrap_or_else(std::env::temp_dir).join(".cargo")
}

/// The nearest `name` in `start` or one of its parents.
pub fn find_upwards(start: &Path, name: &str) -> Option<PathBuf> {
    start.ancestors().map(|d| d.join(name)).find(|p| p.is_file())
}

// ---------------------------------------------------------------- Cargo.lock

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockPackage {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
    /// As written: `name`, `name version` or `name version (source)`.
    pub dependencies: Vec<String>,
}

impl LockPackage {
    pub fn is_crates_io(&self) -> bool {
        self.source.as_deref().is_some_and(is_crates_io)
    }

    pub fn purl(&self) -> String {
        let mut p = format!("pkg:cargo/{}@{}", purl_escape(&self.name), purl_escape(&self.version));
        if let Some(src) = &self.source
            && !is_crates_io(src)
        {
            if let Some(git) = src.strip_prefix("git+") {
                // `vcs_url` takes the revision as `@<rev>` (the purl spec, SPDX
                // downloadLocation): the commit the lockfile pinned after `#`.
                let url = git.split(['?', '#']).next().unwrap_or(git);
                let rev = git.rsplit_once('#').map(|(_, rev)| rev).filter(|rev| !rev.is_empty());
                let vcs = match rev {
                    Some(rev) => format!("git+{url}@{rev}"),
                    None => format!("git+{url}"),
                };
                let _ = write!(p, "?vcs_url={}", purl_escape(&vcs));
            } else if let Some(reg) = src.split_once('+').map(|(_, u)| u) {
                let _ = write!(p, "?repository_url={}", purl_escape(reg));
            }
        }
        p
    }
}

pub fn is_crates_io(source: &str) -> bool {
    matches!(source, "registry+https://github.com/rust-lang/crates.io-index" | "sparse+https://index.crates.io/")
}

/// Whether a directory of Cargo's registry caches is crates.io's: Cargo
/// names it after the index, `index.crates.io-...` for the sparse one and
/// `github.com-...` for the git one (the protocol before it).
pub fn is_crates_io_registry_dir(name: &str) -> bool {
    name.starts_with("index.crates.io-") || name.starts_with("github.com-")
}

fn purl_escape(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b".-_~".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

#[derive(Debug)]
pub struct Lockfile {
    pub version: u32,
    pub packages: Vec<LockPackage>,
}

/// Parses every lock file format Cargo wrote: v1 (checksums in
/// `[metadata]`), v2, v3 and v4 (`version = N` at the top).
pub fn parse_lockfile(text: &str) -> Result<Lockfile, String> {
    let doc = toml_edit::Document::parse(text).map_err(|e| e.to_string())?;
    let root = doc.as_table();
    let explicit = root.get("version").and_then(|v| v.as_integer());
    let metadata = root.get("metadata").and_then(|m| m.as_table_like());
    // Early v1 lockfiles put the project's own package in [root].
    let root_package = root.get("root").and_then(|p| p.as_table());
    let list = root.get("package").and_then(|p| p.as_array_of_tables());
    let mut packages = Vec::new();
    for t in root_package.into_iter().chain(list.into_iter().flatten()) {
        let s = |k: &str| t.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let (Some(name), Some(version)) = (s("name"), s("version")) else {
            return Err("a lockfile package without a name or version".into());
        };
        let dependencies = t.get("dependencies").and_then(|d| d.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
        packages.push(LockPackage { checksum: s("checksum"), source: s("source"), name, version, dependencies });
    }
    // v1: `"checksum NAME VERSION (SOURCE)" = "HASH"`.
    if let Some(meta) = metadata {
        for (key, value) in meta.iter() {
            let Some(rest) = key.strip_prefix("checksum ") else { continue };
            let Some(hash) = value.as_str().filter(|h| *h != "<none>") else { continue };
            let mut parts = rest.splitn(3, ' ');
            let (Some(name), Some(version)) = (parts.next(), parts.next()) else { continue };
            let source = parts.next().map(|s| s.trim_start_matches('(').trim_end_matches(')'));
            if let Some(p) = packages.iter_mut().find(|p| p.name == name && p.version == version && p.source.as_deref() == source) {
                p.checksum = Some(hash.to_string());
            }
        }
    }
    let version = match explicit {
        Some(v) => v as u32,
        None if root_package.is_some() => 1,
        None if metadata.is_some_and(|m| m.iter().any(|(k, _)| k.starts_with("checksum "))) => 1,
        None if packages.iter().any(|p| p.dependencies.iter().any(|d| d.contains(" ("))) => 1,
        None => 2,
    };
    Ok(Lockfile { version, packages })
}

impl Lockfile {
    /// The package a `dependencies` entry names.
    fn resolve(&self, entry: &str) -> Option<usize> {
        let mut parts = entry.splitn(3, ' ');
        let name = parts.next()?;
        let version = parts.next();
        let source = match parts.next() {
            Some(s) => Some(s.strip_prefix('(')?.strip_suffix(')')?),
            None => None,
        };
        let matches_source = |p: &LockPackage| match (source, p.source.as_deref()) {
            (None, _) => true,
            (Some(wanted), Some(locked)) => {
                // Cargo leaves the commit off a Git dependency reference,
                // but includes it in the package's source.
                locked == wanted || (wanted.starts_with("git+") && locked.split_once('#').is_some_and(|(url, _)| url == wanted))
            }
            _ => false,
        };
        self.packages.iter().position(|p| p.name == name && version.is_none_or(|v| p.version == v) && matches_source(p))
    }

    /// Each package's dependencies, as indices.
    pub fn edges(&self) -> Vec<Vec<usize>> {
        self.packages.iter().map(|p| p.dependencies.iter().filter_map(|d| self.resolve(d)).collect()).collect()
    }

    /// The shortest chain from package `i` up to a package nothing depends
    /// on (a workspace member, usually).
    pub fn path_to_root(&self, i: usize, edges: &[Vec<usize>]) -> Vec<usize> {
        let mut parents: Vec<Vec<usize>> = vec![Vec::new(); self.packages.len()];
        for (from, deps) in edges.iter().enumerate() {
            for &to in deps {
                parents[to].push(from);
            }
        }
        let mut prev = vec![usize::MAX; self.packages.len()];
        let mut seen = vec![false; self.packages.len()];
        let mut queue = VecDeque::from([i]);
        seen[i] = true;
        while let Some(n) = queue.pop_front() {
            if parents[n].is_empty() {
                let mut chain = vec![n];
                while let Some(&last) = chain.last() {
                    if prev[last] == usize::MAX {
                        break;
                    }
                    chain.push(prev[last]);
                }
                chain.reverse();
                return chain;
            }
            for &p in &parents[n] {
                if !seen[p] {
                    seen[p] = true;
                    prev[p] = n;
                    queue.push_back(p);
                }
            }
        }
        vec![i]
    }

    /// The local package of this name, using the manifest's version when
    /// several path packages share it.
    pub fn local_package(&self, name: &str, version: Option<&str>) -> Option<usize> {
        let local: Vec<usize> = self.packages.iter().enumerate().filter(|(_, p)| p.source.is_none() && p.name == name).map(|(i, _)| i).collect();
        match local.as_slice() {
            [i] => Some(*i),
            _ => local.into_iter().find(|&i| version == Some(self.packages[i].version.as_str())),
        }
    }
}

// ---------------------------------------------------------------- advisories

#[derive(Debug, Clone)]
pub struct Advisory {
    pub id: String,
    pub package: String,
    pub title: String,
    pub date: String,
    pub url: Option<String>,
    pub aliases: Vec<String>,
    pub cvss: Option<String>,
    pub informational: Option<String>,
    pub withdrawn: bool,
    pub patched: Vec<VersionReq>,
    pub unaffected: Vec<VersionReq>,
}

impl Advisory {
    /// Vulnerable: neither patched nor unaffected.
    pub fn affects(&self, v: &Version) -> bool {
        !self.withdrawn && !self.patched.iter().chain(&self.unaffected).any(|r| r.rustsec_contains(v))
    }
}

/// The TOML between a ```` ```toml ```` line and the next line that is
/// only ```` ``` ````, and the Markdown after it. A fence inside a TOML
/// string (`description = "use ``` here"`) does not close the block.
fn markdown_front_matter(text: &str) -> Result<(&str, &str), String> {
    let mut offset = 0;
    let mut start = None;
    for line in text.split_inclusive('\n') {
        let end = offset + line.len();
        let bare = line.trim_end_matches(['\n', '\r']).trim_end();
        match start {
            None if bare.trim_start() == "```toml" => start = Some(end),
            None if !bare.trim().is_empty() => return Err("the file does not start with a ```toml front matter block".into()),
            Some(s) if bare.trim_start() == "```" => return Ok((&text[s..offset], &text[end..])),
            _ => {}
        }
        offset = end;
    }
    Err(if start.is_some() { "unterminated ```toml front matter (no closing ``` line)".into() } else { "no ```toml front matter".into() })
}

/// One advisory file: the TOML front matter of a `.md` (title from its `#`
/// heading), or a legacy `.toml`.
pub fn parse_advisory(text: &str, markdown: bool) -> Result<Advisory, String> {
    let (toml, body) = if markdown { markdown_front_matter(text)? } else {
        (text, "")
    };
    let doc = toml_edit::Document::parse(toml).map_err(|e| e.to_string())?;
    let adv = doc.get("advisory").and_then(|a| a.as_table_like()).ok_or("no [advisory] table")?;
    let s = |k: &str| adv.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let list = |t: Option<&dyn toml_edit::TableLike>, k: &str| -> Vec<String> {
        t.and_then(|t| t.get(k)).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
    };
    let versions = doc.get("versions").and_then(|v| v.as_table_like());
    let reqs = |k: &str| -> Result<Vec<VersionReq>, String> { list(versions, k).iter().map(|r| VersionReq::parse(r).ok_or_else(|| format!("bad version range {r:?}"))).collect() };
    let title = body
        .lines()
        .find_map(|l| l.trim().strip_prefix("# "))
        .map(|t| t.trim().to_string())
        .or_else(|| s("title"))
        .unwrap_or_default();
    Ok(Advisory {
        id: s("id").ok_or("no advisory id")?,
        package: s("package").ok_or("no advisory package")?,
        title,
        date: s("date").unwrap_or_default(),
        url: s("url"),
        aliases: list(Some(adv), "aliases"),
        cvss: s("cvss"),
        informational: s("informational"),
        // A date (`withdrawn = 2021-02-01` or as a string) says when; `false`
        // or an empty string is not a withdrawal.
        withdrawn: adv.get("withdrawn").and_then(|v| v.as_value()).is_some_and(|v| match v {
            toml_edit::Value::Datetime(_) => true,
            toml_edit::Value::String(s) => !s.value().trim().is_empty(),
            toml_edit::Value::Boolean(b) => *b.value(),
            _ => false,
        }),
        patched: reqs("patched")?,
        unaffected: reqs("unaffected")?,
    })
}

pub struct Database {
    pub advisories: Vec<Advisory>,
    /// Files that could not be read or parsed.
    pub errors: Vec<String>,
}

/// Every advisory under `<db>/crates/<name>/` (the `rust/` advisories are
/// about the toolchain, not a lock file).
pub fn load_database(dir: &Path) -> Result<Database, String> {
    let crates = dir.join("crates");
    let entries = fs::read_dir(&crates).map_err(|e| format!("{}: {e} (not a RustSec advisory database?)", crates.display()))?;
    let mut db = Database { advisories: Vec::new(), errors: Vec::new() };
    let mut files = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                db.errors.push(format!("{}: {e}", crates.display()));
                continue;
            }
        };
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        match fs::read_dir(entry.path()) {
            Ok(inner) => {
                for e in inner {
                    match e {
                        Ok(e) => files.push(e.path()),
                        Err(e) => db.errors.push(format!("{}: {e}", entry.path().display())),
                    }
                }
            }
            Err(e) => db.errors.push(format!("{}: {e}", entry.path().display())),
        }
    }
    files.sort();
    for path in files {
        let markdown = match path.extension().and_then(|e| e.to_str()) {
            Some("md") => true,
            Some("toml") => false,
            _ => continue,
        };
        match fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| parse_advisory(&t, markdown)) {
            Ok(a) => db.advisories.push(a),
            Err(e) => db.errors.push(format!("{}: {e}", path.display())),
        }
    }
    Ok(db)
}

/// Clones or refreshes the database in `dir` (shallow, at most hourly).
pub fn fetch_database(dir: &Path, url: &str) -> Result<(), String> {
    // `--` keeps the URL a URL, but an option-looking one is refused outright.
    if url.is_empty() || url.starts_with('-') || url.chars().any(char::is_control) {
        return Err(format!("invalid advisory database URL {url:?}"));
    }
    let git = |args: &[&str], cwd: Option<&Path>| -> Result<(), String> {
        let mut cmd = Command::new("git");
        if let Some(d) = cwd {
            cmd.arg("-C").arg(d);
        }
        let out = cmd.args(args).env("GIT_TERMINAL_PROMPT", "0").output().map_err(|e| format!("git: {e}"))?;
        if out.status.success() { Ok(()) } else { Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim())) }
    };
    let stamp = dir.join(".git/forge-fetched");
    if dir.join(".git").is_dir() {
        let fresh = fs::metadata(&stamp).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < REFRESH);
        if fresh {
            return Ok(());
        }
        git(&["fetch", "--quiet", "--depth", "1", "--", url, "HEAD"], Some(dir))?;
        git(&["reset", "--quiet", "--hard", "FETCH_HEAD"], Some(dir))?;
    } else {
        if dir.exists() {
            return Err(format!("{} exists but is not a git checkout", dir.display()));
        }
        let parent = dir.parent().ok_or("advisory db path has no parent")?;
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        // Clone next to it, then rename: never a half-cloned database.
        let tmp = parent.join(format!(".advisory-db.tmp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tmp_str = tmp.to_str().ok_or("non-UTF-8 path")?;
        let cloned = git(&["clone", "--quiet", "--depth", "1", "--", url, tmp_str], None);
        if let Err(e) = cloned {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        fs::rename(&tmp, dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let _ = fs::write(&stamp, b"");
    Ok(())
}

// ---------------------------------------------------------------- CVSS

/// The CVSS v3.x base score of a vector (`CVSS:3.1/AV:N/AC:L/...`). v4.0
/// vectors are not scored.
pub fn cvss3_score(vector: &str) -> Option<f64> {
    let mut parts = vector.split('/');
    if !matches!(parts.next()?, "CVSS:3.0" | "CVSS:3.1") {
        return None;
    }
    let mut metrics = HashMap::new();
    for part in parts {
        let (name, value) = part.split_once(':')?;
        if metrics.insert(name, value).is_some() {
            return None;
        }
    }
    let m = |k: &str| metrics.get(k).copied();
    let changed = match m("S")? {
        "U" => false,
        "C" => true,
        _ => return None,
    };
    let av = match m("AV")? { "N" => 0.85, "A" => 0.62, "L" => 0.55, "P" => 0.2, _ => return None };
    let ac = match m("AC")? { "L" => 0.77, "H" => 0.44, _ => return None };
    let pr = match (m("PR")?, changed) {
        ("N", _) => 0.85,
        ("L", false) => 0.62,
        ("L", true) => 0.68,
        ("H", false) => 0.27,
        ("H", true) => 0.5,
        _ => return None,
    };
    let ui = match m("UI")? { "N" => 0.85, "R" => 0.62, _ => return None };
    let cia = |k: &str| match m(k)? { "H" => Some(0.56), "L" => Some(0.22), "N" => Some(0.0), _ => None };
    let iss = 1.0 - (1.0 - cia("C")?) * (1.0 - cia("I")?) * (1.0 - cia("A")?);
    let impact = if changed { 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02f64).powi(15) } else { 6.42 * iss };
    let exploitability = 8.22 * av * ac * pr * ui;
    if impact <= 0.0 {
        return Some(0.0);
    }
    let raw = if changed { (1.08 * (impact + exploitability)).min(10.0) } else { (impact + exploitability).min(10.0) };
    // CVSS 3.1 Roundup: the smallest one-decimal number >= raw.
    let int = (raw * 100_000.0).round() as i64;
    Some(if int % 10_000 == 0 { int as f64 / 100_000.0 } else { ((int / 10_000) + 1) as f64 / 10.0 })
}

pub fn severity(score: Option<f64>) -> &'static str {
    match score {
        None => "unknown",
        Some(0.0) => "none",
        Some(s) if s < 4.0 => "low",
        Some(s) if s < 7.0 => "medium",
        Some(s) if s < 9.0 => "high",
        Some(_) => "critical",
    }
}

// ---------------------------------------------------------------- licenses

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LicenseKind {
    Permissive,
    WeakCopyleft,
    Unknown,
    Copyleft,
}

impl LicenseKind {
    fn label(self) -> &'static str {
        match self {
            LicenseKind::Permissive => "permissive",
            LicenseKind::WeakCopyleft => "weak copyleft",
            LicenseKind::Unknown => "unknown",
            LicenseKind::Copyleft => "copyleft",
        }
    }
}

const PERMISSIVE: &[&str] = &[
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear", "0BSD", "ISC", "Zlib", "Unlicense", "CC0-1.0", "BSL-1.0", "Unicode-DFS-2016", "Unicode-3.0",
    "CDLA-Permissive-2.0", "BlueOak-1.0.0", "NCSA", "Python-2.0", "PSF-2.0", "X11", "curl", "OpenSSL", "WTFPL", "Apache-1.1", "PostgreSQL", "MIT-CMU", "bzip2-1.0.6", "libpng-2.0",
    "Zlib-acknowledgement", "UPL-1.0", "CC-BY-4.0", "CC-BY-3.0", "Artistic-2.0", "BSD-1-Clause", "BSD-2-Clause-Patent", "BSD-3-Clause-LBNL", "Apache-1.0", "MIT-Modern-Variant",
    "Unicode-DFS-2015", "ICU", "MS-PL", "Beerware", "FSFAP", "HPND", "JSON", "Libpng", "OpenSSL-standalone", "SSLeay-standalone", "W3C", "Xnet", "ZPL-2.1", "AFL-3.0", "ECL-2.0",
];
const WEAK_COPYLEFT: &[&str] = &[
    "MPL-1.0", "MPL-1.1", "MPL-2.0", "MPL-2.0-no-copyleft-exception", "LGPL-2.0", "LGPL-2.1", "LGPL-3.0", "LGPL-2.0+", "LGPL-2.1+", "LGPL-3.0+", "LGPL-2.0-only", "LGPL-2.0-or-later",
    "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later", "EPL-1.0", "EPL-2.0", "CDDL-1.0", "CDDL-1.1", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "OFL-1.1", "MS-RL",
    "CECILL-C", "CPL-1.0",
];
const COPYLEFT: &[&str] = &[
    "GPL-1.0", "GPL-2.0", "GPL-3.0", "GPL-1.0+", "GPL-2.0+", "GPL-3.0+", "GPL-1.0-only", "GPL-1.0-or-later", "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
    "AGPL-1.0", "AGPL-3.0", "AGPL-1.0-only", "AGPL-1.0-or-later", "AGPL-3.0-only", "AGPL-3.0-or-later", "SSPL-1.0", "EUPL-1.0", "EUPL-1.1", "EUPL-1.2", "OSL-1.0", "OSL-2.0",
    "OSL-2.1", "OSL-3.0", "CPAL-1.0", "CECILL-2.1", "RPL-1.5", "Sleepycat",
];
/// Common SPDX license exceptions (`WITH ...`).
const EXCEPTIONS: &[&str] = &[
    "LLVM-exception", "Classpath-exception-2.0", "GCC-exception-2.0", "GCC-exception-3.1", "Autoconf-exception-2.0", "Autoconf-exception-3.0", "Bison-exception-2.2", "Font-exception-2.0",
    "OpenJDK-assembly-exception-1.0", "Qt-GPL-exception-1.0", "Qt-LGPL-exception-1.1", "u-boot-exception-2.0", "Linux-syscall-note", "WxWindows-exception-3.1", "GPL-3.0-linking-exception",
    "LGPL-3.0-linking-exception", "Swift-exception", "Universal-FOSS-exception-1.0", "eCos-exception-2.0", "freertos-exception-2.0", "mif-exception", "OCaml-LGPL-linking-exception",
];

fn find_ci<'a>(list: &[&'a str], id: &str) -> Option<&'a str> {
    list.iter().copied().find(|k| k.eq_ignore_ascii_case(id))
}

/// SPDX `idstring`: letters, digits, `.` and `-`.
fn is_idstring(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
}

/// A license reference: `LicenseRef-x` or `DocumentRef-y:LicenseRef-x`.
fn is_license_ref(s: &str) -> bool {
    let s = match s.split_once(':') {
        Some((doc, rest)) => match doc.strip_prefix("DocumentRef-") {
            Some(d) if is_idstring(d) => rest,
            _ => return false,
        },
        None => s,
    };
    s.strip_prefix("LicenseRef-").is_some_and(is_idstring)
}

/// One license term of an expression: its kind, and its canonical SPDX
/// spelling when it is on the SPDX license list (or a `LicenseRef-`).
/// `None` when the token is not a syntactically valid license id.
fn license_term(token: &str) -> Option<(LicenseKind, Option<String>)> {
    if is_license_ref(token) {
        return Some((LicenseKind::Unknown, Some(token.to_string())));
    }
    if token.contains(':') || token.get(..11).is_some_and(|p| p.eq_ignore_ascii_case("LicenseRef-")) || token.get(..12).is_some_and(|p| p.eq_ignore_ascii_case("DocumentRef-")) {
        return None;
    }
    let (id, plus) = match token.strip_suffix('+') {
        Some(id) => (id, "+"),
        None => (token, ""),
    };
    if !is_idstring(id) {
        return None;
    }
    // `GPL-2.0+` is on the list itself; `MIT+` is `MIT` or later.
    let lookup = |list: &[&str]| find_ci(list, token).map(str::to_string).or_else(|| find_ci(list, id).map(|k| format!("{k}{plus}")));
    Some(if let Some(k) = lookup(PERMISSIVE) {
        (LicenseKind::Permissive, Some(k))
    } else if let Some(k) = lookup(WEAK_COPYLEFT) {
        (LicenseKind::WeakCopyleft, Some(k))
    } else if let Some(k) = lookup(COPYLEFT) {
        (LicenseKind::Copyleft, Some(k))
    } else if ["GPL-", "AGPL-", "SSPL-", "EUPL-", "OSL-", "CPAL-"].iter().any(|p| id.len() > p.len() && id[..p.len()].eq_ignore_ascii_case(p)) {
        (LicenseKind::Copyleft, None)
    } else {
        (LicenseKind::Unknown, None)
    })
}

/// A parsed SPDX expression: its classification and, when every license
/// and exception is a known SPDX id, the normalized expression.
struct Spdx {
    kind: LicenseKind,
    normalized: Option<String>,
}

/// Deepest parenthesis nesting [`parse_spdx`] accepts.
const MAX_SPDX_DEPTH: usize = 64;

/// Parses an SPDX license expression (SPDX 2.3 annex D): license ids,
/// `LicenseRef-`s, `+`, `WITH` exceptions, `AND`, `OR` and parentheses,
/// with the legacy `/` separator read as `OR`. Each token is checked, so a
/// stray comma or quote makes the expression invalid.
fn parse_spdx(expr: &str) -> Option<Spdx> {
    let spaced = expr.replace('(', " ( ").replace(')', " ) ").replace('/', " OR ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    // The parser recurses once per `(`: a crafted `license` field of
    // thousands of parentheses in some dependency's manifest would
    // overflow the stack. Real expressions nest two or three deep.
    let mut depth = 0usize;
    for &t in &tokens {
        depth = match t {
            "(" => depth + 1,
            ")" => depth.saturating_sub(1),
            _ => depth,
        };
        if depth > MAX_SPDX_DEPTH {
            return None;
        }
    }
    let is_op = |w: &str| ["AND", "OR", "WITH"].iter().any(|op| w.eq_ignore_ascii_case(op));
    // (kind, normalized text, is an `OR` list: parenthesized inside `AND`)
    type Node = (LicenseKind, Option<String>, bool);
    fn or(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let mut parts = vec![and(t, i, is_op)?];
        while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("OR")) {
            *i += 1;
            parts.push(and(t, i, is_op)?);
        }
        if parts.len() == 1 {
            return parts.pop();
        }
        let kind = parts.iter().map(|p| p.0).min()?;
        let text: Option<Vec<String>> = parts.into_iter().map(|p| p.1).collect();
        Some((kind, text.map(|t| t.join(" OR ")), true))
    }
    fn and(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let mut parts = vec![atom(t, i, is_op)?];
        while t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("AND")) {
            *i += 1;
            parts.push(atom(t, i, is_op)?);
        }
        if parts.len() == 1 {
            return parts.pop();
        }
        let kind = parts.iter().map(|p| p.0).max()?;
        let text: Option<Vec<String>> = parts.into_iter().map(|(_, n, is_or)| n.map(|s| if is_or { format!("({s})") } else { s })).collect();
        Some((kind, text.map(|t| t.join(" AND ")), false))
    }
    fn atom(t: &[&str], i: &mut usize, is_op: &dyn Fn(&str) -> bool) -> Option<Node> {
        let w = *t.get(*i)?;
        *i += 1;
        if w == "(" {
            let node = or(t, i, is_op)?;
            (t.get(*i) == Some(&")")).then_some(())?;
            *i += 1;
            return Some(node);
        }
        if w == ")" || is_op(w) {
            return None;
        }
        let (k, mut n) = license_term(w)?;
        if t.get(*i).is_some_and(|w| w.eq_ignore_ascii_case("WITH")) {
            let exception = *t.get(*i + 1)?;
            if is_op(exception) || !is_idstring(exception) {
                return None;
            }
            *i += 2;
            n = n.zip(find_ci(EXCEPTIONS, exception)).map(|(l, e)| format!("{l} WITH {e}"));
        }
        Some((k, n, false))
    }
    let mut i = 0;
    let (kind, normalized, _) = or(&tokens, &mut i, &is_op)?;
    (i == tokens.len()).then_some(Spdx { kind, normalized })
}

/// Classifies an SPDX expression: `OR` takes the most permissive choice,
/// `AND` the most restrictive, `WITH` exceptions keep their license. The
/// legacy `/` separator means `OR`. `None` when it is not a valid
/// expression; ids that are well formed but not on the SPDX list are
/// `Unknown`.
pub fn classify_license(expr: &str) -> Option<LicenseKind> {
    parse_spdx(expr).map(|s| s.kind)
}

/// A normalized SPDX expression for an SBOM (`/` written as `OR`, ids in
/// their SPDX spelling), or `None` unless it is valid and every license and
/// exception is a known SPDX id or a `LicenseRef-`.
pub fn spdx_expression(expr: &str) -> Option<String> {
    parse_spdx(expr)?.normalized
}

/// The full identity of a lock file package: two registries (or a registry
/// and a git source) may ship the same name and version.
pub type PackageKey = (String, String, Option<String>);

pub fn package_key(p: &LockPackage) -> PackageKey {
    (p.name.clone(), p.version.clone(), p.source.clone())
}

/// A registry crate name as crates.io accepts it: an ASCII letter, then
/// letters, digits, `_` and `-` (at most 64). Anything else never reaches
/// a URL, a command line or a path.
pub fn valid_crate_name(name: &str) -> bool {
    name.len() <= 64 && name.bytes().next().is_some_and(|b| b.is_ascii_alphabetic()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Clone, Debug, Default)]
pub struct PackageMeta {
    pub license: Option<String>,
    pub license_file: bool,
    pub description: Option<String>,
    pub repository: Option<String>,
}

fn package_meta(dir: &Path) -> Option<(String, Option<String>, PackageMeta)> {
    let read = |dir: &Path| dir.join("Cargo.toml").is_file().then(|| crate::front::read_manifest(dir)).flatten();
    let doc = read(dir)?;
    let pkg = doc.get("package")?.as_table_like()?;
    let name = pkg.get("name")?.as_str()?.to_string();
    let workspace = std::cell::LazyCell::new(|| {
        let parents = dir.ancestors().skip(1).filter_map(|p| Some((p, Cow::Owned(read(p)?))));
        for (dir, doc) in std::iter::once((dir, Cow::Borrowed(&doc))).chain(parents) {
            if doc.contains_key("workspace") {
                return Some(doc);
            }
            if let Some(path) = doc.get("package").and_then(|p| p.get("workspace")).and_then(|v| v.as_str()) {
                return read(&dir.join(path)).map(Cow::Owned);
            }
        }
        None
    });
    let field = |key: &str| -> Option<String> {
        let item = pkg.get(key)?;
        if item.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
            workspace.as_ref()?.get("workspace")?.get("package")?.get(key)?.as_str().map(str::to_string)
        } else {
            item.as_str().map(str::to_string)
        }
    };
    let version = if pkg.contains_key("version") { field("version") } else { Some("0.0.0".to_string()) };
    let meta = PackageMeta {
        license: field("license"),
        license_file: pkg.get("license-file").is_some(),
        description: field("description"),
        repository: field("repository"),
    };
    Some((name, version, meta))
}

/// Package metadata from workspace members and path dependencies under `root`.
fn local_packages(root: &Path) -> HashMap<PackageKey, Option<PackageMeta>> {
    let mut found = HashMap::new();
    let mut stack = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if let Some((name, Some(version), meta)) = package_meta(&dir) {
            // The lockfile cannot distinguish two local manifests with the same name and version.
            found.entry((name, version, None)).and_modify(|m| *m = None).or_insert(Some(meta));
        }
        if depth >= 6 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if name.starts_with('.') || matches!(name.as_ref(), "target" | "node_modules") {
                continue;
            }
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                stack.push((e.path(), depth + 1));
            }
        }
    }
    found
}

/// Where each lock file package's manifest is: under the workspace, or
/// in Cargo's registry sources. Packages not downloaded yet are absent.
pub fn package_metas(lock: &Lockfile, root: &Path) -> HashMap<PackageKey, PackageMeta> {
    let local = local_packages(root);
    let registries: Vec<PathBuf> = fs::read_dir(cargo_home().join("registry/src")).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    let mut out = HashMap::new();
    for p in &lock.packages {
        let key = package_key(p);
        let meta = match &p.source {
            None => local.get(&key).cloned().flatten(),
            // Cargo unpacks crates.io sources under `registry/src`; other
            // registries are not told apart there, so they are left out.
            Some(src) if is_crates_io(src) && valid_crate_name(&p.name) && Version::parse(&p.version).is_some() => {
                registries.iter().filter(|r| r.file_name().is_some_and(|n| is_crates_io_registry_dir(&n.to_string_lossy()))).map(|r| r.join(format!("{}-{}", p.name, p.version))).find_map(|dir| package_meta(&dir).map(|(_, _, meta)| meta))
            }
            Some(_) => None,
        };
        if let Some(meta) = meta {
            out.insert(key, meta);
        }
    }
    out
}

// ---------------------------------------------------------------- SBOM

/// `YYYY-MM-DDTHH:MM:SSZ`.
pub fn rfc3339(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn sbom_time() -> String {
    let secs = std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    rfc3339(secs)
}

/// A UUID (RFC 9562 version 8) derived from the lock file: the same lock
/// file gives the same serial number.
fn content_uuid(seed: &[u8]) -> String {
    let mut h = crate::sha256::Sha256::new();
    h.update(b"forge-sbom\0");
    h.update(seed);
    let mut b = h.finish();
    b[6] = (b[6] & 0x0f) | 0x80;
    b[8] = (b[8] & 0x3f) | 0x80;
    let x = crate::sha256::hex(&b[..16]);
    format!("{}-{}-{}-{}-{}", &x[0..8], &x[8..12], &x[12..16], &x[16..20], &x[20..32])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbomFormat {
    CycloneDx,
    Spdx,
}

/// The workspace members first (the root package leading), then the rest.
fn sbom_order(lock: &Lockfile, root: Option<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lock.packages.len()).collect();
    order.sort_by_key(|&i| {
        let p = &lock.packages[i];
        (Some(i) != root, p.source.is_some(), p.name.clone(), Version::parse(&p.version))
    });
    order
}

pub fn sbom(format: SbomFormat, lock: &Lockfile, lock_text: &str, metas: &HashMap<PackageKey, PackageMeta>, root: Option<usize>) -> Value {
    let edges = lock.edges();
    let order = sbom_order(lock, root);
    // Unique references: two packages may share name and version.
    let mut refs = vec![String::new(); lock.packages.len()];
    let mut used = HashSet::new();
    for &i in &order {
        let mut r = lock.packages[i].purl();
        let base = r.clone();
        let mut n = 1;
        while !used.insert(r.clone()) {
            n += 1;
            r = format!("{base}#{n}");
        }
        refs[i] = r;
    }
    let meta = |i: usize| metas.get(&package_key(&lock.packages[i]));
    let uuid = content_uuid(lock_text.as_bytes());
    let tool_version = env!("CARGO_PKG_VERSION");
    match format {
        SbomFormat::CycloneDx => {
            let component = |i: usize, kind: &str| {
                let p = &lock.packages[i];
                let mut c = json!({ "type": kind, "bom-ref": refs[i], "name": p.name, "version": p.version, "purl": p.purl() });
                if let Some(sum) = &p.checksum {
                    c["hashes"] = json!([{ "alg": "SHA-256", "content": sum }]);
                }
                if let Some(m) = meta(i) {
                    if let Some(raw) = m.license.as_deref() {
                        // Not a valid SPDX expression of known ids: a named license.
                        c["licenses"] = match spdx_expression(raw) {
                            Some(expr) => json!([{ "expression": expr }]),
                            None => json!([{ "license": { "name": raw.trim() } }]),
                        };
                    }
                    if let Some(d) = &m.description {
                        c["description"] = json!(d.trim());
                    }
                    if let Some(r) = &m.repository {
                        c["externalReferences"] = json!([{ "type": "vcs", "url": r }]);
                    }
                }
                if p.is_crates_io() {
                    let refs = c.get("externalReferences").and_then(Value::as_array).cloned().unwrap_or_default();
                    let mut refs = refs;
                    refs.push(json!({ "type": "distribution", "url": format!("https://crates.io/api/v1/crates/{}/{}/download", p.name, p.version) }));
                    c["externalReferences"] = Value::Array(refs);
                }
                c
            };
            let mut metadata = json!({
                "timestamp": sbom_time(),
                "tools": { "components": [{ "type": "application", "name": "forge", "version": tool_version }] },
            });
            if let Some(r) = root {
                metadata["component"] = component(r, "application");
            }
            let components: Vec<Value> = order.iter().copied().filter(|&i| Some(i) != root).map(|i| component(i, "library")).collect();
            let dependencies: Vec<Value> = order
                .iter()
                .map(|&i| {
                    let mut deps: Vec<&String> = edges[i].iter().map(|&d| &refs[d]).collect();
                    deps.sort();
                    deps.dedup();
                    json!({ "ref": refs[i], "dependsOn": deps })
                })
                .collect();
            json!({
                "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "serialNumber": format!("urn:uuid:{uuid}"),
                "version": 1,
                "metadata": metadata,
                "components": components,
                "dependencies": dependencies,
            })
        }
        SbomFormat::Spdx => {
            let ids: Vec<String> = (0..lock.packages.len())
                .map(|i| {
                    let p = &lock.packages[i];
                    let clean = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>();
                    format!("SPDXRef-Package-{}-{}-{i}", clean(&p.name), clean(&p.version))
                })
                .collect();
            let packages: Vec<Value> = order
                .iter()
                .map(|&i| {
                    let p = &lock.packages[i];
                    // A `DocumentRef-x:` term needs an external document we cannot name.
                    let declared = meta(i).and_then(|m| m.license.as_deref()).and_then(spdx_expression).filter(|e| !e.contains(':')).unwrap_or_else(|| "NOASSERTION".into());
                    let download = if p.is_crates_io() { format!("https://crates.io/api/v1/crates/{}/{}/download", p.name, p.version) } else { "NOASSERTION".into() };
                    let mut pkg = json!({
                        "SPDXID": ids[i],
                        "name": p.name,
                        "versionInfo": p.version,
                        "downloadLocation": download,
                        "filesAnalyzed": false,
                        "licenseConcluded": "NOASSERTION",
                        "licenseDeclared": declared,
                        "copyrightText": "NOASSERTION",
                        "externalRefs": [{ "referenceCategory": "PACKAGE-MANAGER", "referenceType": "purl", "referenceLocator": p.purl() }],
                    });
                    if let Some(sum) = &p.checksum {
                        pkg["checksums"] = json!([{ "algorithm": "SHA256", "checksumValue": sum }]);
                    }
                    if let Some(d) = meta(i).and_then(|m| m.description.as_deref()) {
                        pkg["summary"] = json!(d.trim());
                    }
                    pkg
                })
                .collect();
            let described: Vec<usize> = match root {
                Some(r) => vec![r],
                None => order.iter().copied().filter(|&i| lock.packages[i].source.is_none()).collect(),
            };
            let mut relationships: Vec<Value> = described.iter().map(|&i| json!({ "spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": ids[i] })).collect();
            for &i in &order {
                let mut deps = edges[i].clone();
                deps.sort_by_key(|&d| &ids[d]);
                deps.dedup();
                for d in deps {
                    relationships.push(json!({ "spdxElementId": ids[i], "relationshipType": "DEPENDS_ON", "relatedSpdxElement": ids[d] }));
                }
            }
            // Every `LicenseRef-` used must be defined (SPDX 2.3, clause 10).
            let mut license_refs: Vec<&str> = packages.iter().filter_map(|p| p["licenseDeclared"].as_str()).flat_map(|e| e.split([' ', '(', ')'])).filter(|t| t.starts_with("LicenseRef-")).collect();
            license_refs.sort_unstable();
            license_refs.dedup();
            let extracted: Vec<Value> = license_refs.iter().map(|id| json!({ "licenseId": id, "extractedText": "NOASSERTION" })).collect();
            let name = root.map(|r| lock.packages[r].name.clone()).unwrap_or_else(|| "cargo-workspace".into());
            let mut doc = json!({
                "spdxVersion": "SPDX-2.3",
                "dataLicense": "CC0-1.0",
                "SPDXID": "SPDXRef-DOCUMENT",
                "name": name,
                "documentNamespace": format!("https://spdx.org/spdxdocs/forge-{name}-{uuid}"),
                "creationInfo": { "created": sbom_time(), "creators": [format!("Tool: forge-{tool_version}")] },
                "packages": packages,
                "relationships": relationships,
            });
            if !extracted.is_empty() {
                doc["hasExtractedLicensingInfos"] = json!(extracted);
            }
            doc
        }
    }
}

// ---------------------------------------------------------------- command

struct Opts {
    lockfile: Option<PathBuf>,
    db: Option<PathBuf>,
    no_fetch: bool,
    ignore: Vec<String>,
    deny_warnings: bool,
    licenses: bool,
    sbom: Option<SbomFormat>,
    sbom_out: Option<PathBuf>,
    json: bool,
}

const USAGE: &str = "usage: forge audit [--lockfile PATH] [--db PATH] [--no-fetch] [--ignore ID]...\n\
\x20                  [--deny-warnings] [--licenses] [--sbom cyclonedx|spdx] [--sbom-out PATH] [--json]\n\n\
\x20 Checks Cargo.lock against the RustSec advisory database (cloned into\n\
\x20 $FORGE_HOME/advisory-db; --db reads another copy, --no-fetch stays offline).\n\
\x20 --licenses      also report missing, unknown and copyleft licenses\n\
\x20 --sbom FORMAT   print a CycloneDX 1.5 or SPDX 2.3 JSON SBOM (no audit),\n\
\x20                 or write it to --sbom-out and audit as well\n\
\x20 exit status: 1 when vulnerabilities (or, with --deny-warnings, warnings) are found";

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { lockfile: None, db: None, no_fetch: false, ignore: Vec::new(), deny_warnings: false, licenses: false, sbom: None, sbom_out: None, json: false };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        // A flag takes no value: `--json=false` must not turn it on.
        if inline.is_some() && matches!(flag, "--no-fetch" | "-n" | "--deny-warnings" | "-D" | "--licenses" | "--json" | "-h" | "--help") {
            return Err(format!("{flag} does not take a value"));
        }
        let mut value = || inline.clone().or_else(|| it.next().cloned()).ok_or_else(|| format!("{flag} needs a value"));
        match flag {
            "--lockfile" | "-f" => o.lockfile = Some(value()?.into()),
            "--db" | "-d" => o.db = Some(value()?.into()),
            "--no-fetch" | "-n" => o.no_fetch = true,
            "--ignore" => o.ignore.push(value()?),
            "--deny-warnings" | "-D" => o.deny_warnings = true,
            "--licenses" => o.licenses = true,
            "--sbom" => {
                o.sbom = Some(match value()?.to_ascii_lowercase().as_str() {
                    "cyclonedx" | "cdx" => SbomFormat::CycloneDx,
                    "spdx" => SbomFormat::Spdx,
                    other => return Err(format!("unknown SBOM format {other:?} (cyclonedx or spdx)")),
                })
            }
            "--sbom-out" => o.sbom_out = Some(value()?.into()),
            "--json" => o.json = true,
            "-h" | "--help" => return Err(String::new()),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if o.sbom_out.is_some() && o.sbom.is_none() {
        o.sbom = Some(SbomFormat::CycloneDx);
    }
    Ok(o)
}

/// IDs in `.cargo/audit.toml` (`[advisories] ignore = [...]`) next to the
/// lock file, as cargo-audit reads them.
fn config_ignores(root: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(root.join(".cargo/audit.toml")) else { return Vec::new() };
    let Ok(doc) = toml_edit::Document::parse(text) else { return Vec::new() };
    doc.get("advisories")
        .and_then(|a| a.get("ignore"))
        .and_then(|i| i.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

struct Finding<'a> {
    advisory: &'a Advisory,
    package: usize,
    score: Option<f64>,
    path: Vec<usize>,
}

struct LicenseIssue {
    package: usize,
    license: Option<String>,
    kind: &'static str,
}

pub fn run(args: &[String]) -> i32 {
    let o = match parse_opts(args) {
        Ok(o) => o,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("forge audit: {e}");
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match audit(&o) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("forge audit: {e}");
            2
        }
    }
}

fn audit(o: &Opts) -> Result<i32, String> {
    let lock_path = match &o.lockfile {
        Some(p) => p.clone(),
        None => {
            let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
            find_upwards(&cwd, "Cargo.lock").ok_or("no Cargo.lock here or in a parent directory (run `forge generate-lockfile`)")?
        }
    };
    let lock_text = fs::read_to_string(&lock_path).map_err(|e| format!("{}: {e}", lock_path.display()))?;
    let lock = parse_lockfile(&lock_text).map_err(|e| format!("{}: {e}", lock_path.display()))?;
    let root = lock_path.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p }).unwrap_or(Path::new(".")).to_path_buf();
    let metas = if o.licenses || o.sbom.is_some() { package_metas(&lock, &root) } else { HashMap::new() };

    if let Some(format) = o.sbom {
        let root_package = package_meta(&root).and_then(|(name, version, _)| lock.local_package(&name, version.as_deref()));
        let doc = sbom(format, &lock, &lock_text, &metas, root_package);
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())? + "\n";
        match &o.sbom_out {
            Some(out) => {
                fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
                if !o.json {
                    eprintln!("forge audit: wrote {} SBOM for {} packages to {}", if format == SbomFormat::Spdx { "SPDX 2.3" } else { "CycloneDX 1.5" }, lock.packages.len(), out.display());
                }
            }
            None => {
                print!("{text}");
                return Ok(0);
            }
        }
    }

    let db_dir = o.db.clone().unwrap_or_else(|| crate::store::forge_home().join("advisory-db"));
    // An explicit --db is used as it is, unless it still has to be cloned.
    if !o.no_fetch && !crate::front::offline_mode() && (o.db.is_none() || !db_dir.exists()) {
        // `$FORGE_HOME`, when this creates it, is private like every
        // directory Forge creates there.
        if o.db.is_none() && let Some(home) = db_dir.parent() {
            let _ = crate::store::create_private_dir_all(home);
        }
        let url = std::env::var("FORGE_ADVISORY_DB_URL").unwrap_or_else(|_| DB_URL.to_string());
        if let Err(e) = fetch_database(&db_dir, &url) {
            if db_dir.join("crates").is_dir() {
                eprintln!("forge audit: warning: could not refresh the advisory database ({e}); using the cached copy");
            } else {
                return Err(format!("could not fetch the advisory database: {e}"));
            }
        }
    }
    let db = load_database(&db_dir)?;
    if !db.errors.is_empty() {
        // A skipped advisory could hide a vulnerability: never pass silently.
        let shown: Vec<&str> = db.errors.iter().take(5).map(String::as_str).collect();
        let more = if db.errors.len() > shown.len() { format!("\n  ... and {} more", db.errors.len() - shown.len()) } else { String::new() };
        return Err(format!(
            "{} advisory {} in {} could not be read or parsed; the audit would be incomplete:\n  {}{more}",
            db.errors.len(),
            if db.errors.len() == 1 { "file" } else { "files" },
            db_dir.display(),
            shown.join("\n  ")
        ));
    }

    let mut ignore: HashSet<String> = o.ignore.iter().cloned().collect();
    ignore.extend(config_ignores(&root));
    let mut by_name: HashMap<&str, Vec<&Advisory>> = HashMap::new();
    for a in &db.advisories {
        by_name.entry(a.package.as_str()).or_default().push(a);
    }
    let edges = lock.edges();
    let mut vulns = Vec::new();
    let mut warnings = Vec::new();
    let mut ignored = Vec::new();
    for (i, p) in lock.packages.iter().enumerate() {
        if !p.is_crates_io() {
            continue;
        }
        let Some(v) = Version::parse(&p.version) else { continue };
        for &a in by_name.get(p.name.as_str()).into_iter().flatten() {
            if !a.affects(&v) {
                continue;
            }
            let f = Finding { advisory: a, package: i, score: a.cvss.as_deref().and_then(cvss3_score), path: lock.path_to_root(i, &edges) };
            if ignore.contains(&a.id) || a.aliases.iter().any(|al| ignore.contains(al)) {
                ignored.push(f);
            } else if a.informational.is_some() {
                warnings.push(f);
            } else {
                vulns.push(f);
            }
        }
    }
    let rank = |f: &Finding| (std::cmp::Reverse((f.score.unwrap_or(-1.0) * 10.0) as i64), f.advisory.id.clone());
    vulns.sort_by_key(rank);
    warnings.sort_by_key(|f| (f.advisory.informational.clone(), f.advisory.id.clone()));

    let mut license_issues = Vec::new();
    if o.licenses {
        for (i, p) in lock.packages.iter().enumerate() {
            let meta = metas.get(&package_key(p));
            let issue = match meta {
                None => Some("not downloaded"),
                Some(m) => match m.license.as_deref() {
                    None if m.license_file => Some("license file only"),
                    None => Some("missing"),
                    Some(expr) => match classify_license(expr) {
                        None => Some("invalid expression"),
                        Some(LicenseKind::Permissive) => None,
                        Some(k) => Some(k.label()),
                    },
                },
            };
            if let Some(kind) = issue {
                license_issues.push(LicenseIssue { package: i, license: meta.and_then(|m| m.license.clone()), kind });
            }
        }
    }

    let failed = !vulns.is_empty() || (o.deny_warnings && (!warnings.is_empty() || !license_issues.is_empty()));
    if o.json {
        let finding = |f: &Finding| {
            let p = &lock.packages[f.package];
            let a = f.advisory;
            json!({
                "id": a.id, "package": p.name, "version": p.version, "title": a.title, "date": a.date, "url": a.url,
                "aliases": a.aliases, "cvss": a.cvss, "score": f.score, "severity": severity(f.score), "informational": a.informational,
                "patched": a.patched.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
                "unaffected": a.unaffected.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
                "dependency_path": f.path.iter().map(|&i| format!("{} {}", lock.packages[i].name, lock.packages[i].version)).collect::<Vec<_>>(),
            })
        };
        let mut out = json!({
            "lockfile": { "path": lock_path.display().to_string(), "version": lock.version, "dependency_count": lock.packages.len() },
            "database": { "path": db_dir.display().to_string(), "advisory_count": db.advisories.len(), "errors": db.errors.len() },
            "vulnerabilities": { "found": !vulns.is_empty(), "count": vulns.len(), "list": vulns.iter().map(finding).collect::<Vec<_>>() },
            "warnings": warnings.iter().map(finding).collect::<Vec<_>>(),
            "ignored": ignored.iter().map(finding).collect::<Vec<_>>(),
        });
        if o.licenses {
            out["licenses"] = license_issues
                .iter()
                .map(|l| json!({ "package": lock.packages[l.package].name, "version": lock.packages[l.package].version, "license": l.license, "issue": l.kind }))
                .collect();
        }
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
        return Ok(i32::from(failed));
    }

    let c = Paint::stdout();
    let mut out = String::new();
    let _ = writeln!(out, "{} {} packages in {} against {} advisories ({})\n", c.bold("Scanning"), lock.packages.len(), lock_path.display(), db.advisories.len(), db_dir.display());
    let show = |out: &mut String, f: &Finding, label: String, label_len: usize| {
        let p = &lock.packages[f.package];
        let a = f.advisory;
        let _ = writeln!(out, "{} {}  {} {}  {}", pad(&label, label_len, 12), c.bold(&a.id), c.cyan(&p.name), p.version, a.title);
        let mut detail = Vec::new();
        if let Some(s) = f.score {
            detail.push(format!("CVSS {s:.1}"));
        }
        if !a.aliases.is_empty() {
            detail.push(a.aliases.join(", "));
        }
        detail.push(if a.patched.is_empty() { "no patched version".into() } else { format!("patched: {}", a.patched.iter().map(|r| r.as_str()).collect::<Vec<_>>().join(" | ")) });
        if !a.date.is_empty() {
            detail.push(a.date.clone());
        }
        let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&detail.join(" · ")));
        let url = a.url.clone().unwrap_or_else(|| format!("https://rustsec.org/advisories/{}", a.id));
        let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&url));
        if f.path.len() > 1 {
            let chain: Vec<String> = f.path.iter().map(|&i| format!("{} {}", lock.packages[i].name, lock.packages[i].version)).collect();
            let _ = writeln!(out, "{}{}", " ".repeat(13), c.dim(&format!("via {}", chain.join(" ← "))));
        }
    };
    for f in &vulns {
        let sev = severity(f.score).to_ascii_uppercase();
        let label = match severity(f.score) {
            "critical" | "high" => c.red(&sev),
            "medium" => c.yellow(&sev),
            _ => c.bold(&sev),
        };
        show(&mut out, f, label, sev.len());
    }
    for f in &warnings {
        let kind = f.advisory.informational.clone().unwrap_or_default();
        show(&mut out, f, c.yellow(&kind), kind.len());
    }
    if o.licenses {
        if !license_issues.is_empty() && (!vulns.is_empty() || !warnings.is_empty()) {
            out.push('\n');
        }
        let width = license_issues.iter().map(|l| lock.packages[l.package].name.len() + lock.packages[l.package].version.len() + 1).max().unwrap_or(0);
        for l in &license_issues {
            let p = &lock.packages[l.package];
            let label = match l.kind {
                "copyleft" | "missing" | "invalid expression" => c.red(l.kind),
                _ => c.yellow(l.kind),
            };
            let who = format!("{} {}", p.name, p.version);
            let _ = writeln!(out, "{} {}  {}", pad("license", 7, 12), pad(&who, who.len(), width), pad(&label, l.kind.len(), 18) + &c.dim(l.license.as_deref().unwrap_or("")));
        }
    }
    if !vulns.is_empty() || !warnings.is_empty() || !license_issues.is_empty() {
        out.push('\n');
    }
    let mut summary = vec![format!("{} {}", vulns.len(), if vulns.len() == 1 { "vulnerability" } else { "vulnerabilities" })];
    summary.push(format!("{} {}", warnings.len(), if warnings.len() == 1 { "warning" } else { "warnings" }));
    if !ignored.is_empty() {
        summary.push(format!("{} ignored", ignored.len()));
    }
    if o.licenses {
        summary.push(format!("{} license {}", license_issues.len(), if license_issues.len() == 1 { "issue" } else { "issues" }));
    }
    let summary = summary.join(", ");
    let _ = writeln!(out, "{}", if failed { c.red(&format!("error: {summary}")) } else if vulns.is_empty() && warnings.is_empty() && license_issues.is_empty() { c.green(&format!("ok: {summary}")) } else { c.yellow(&format!("warning: {summary}")) });
    print!("{out}");
    Ok(i32::from(failed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCK_V4: &str = r#"
version = 4

[[package]]
name = "app"
version = "0.1.0"
dependencies = [
 "smallvec",
 "time 0.1.45",
]

[[package]]
name = "smallvec"
version = "1.6.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aa"

[[package]]
name = "time"
version = "0.1.45"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bb"

[[package]]
name = "time"
version = "0.3.36"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "cc"
"#;

    const LOCK_V1: &str = r#"
[[package]]
name = "app"
version = "0.1.0"
dependencies = [
 "libc 0.2.40 (registry+https://github.com/rust-lang/crates.io-index)",
]

[[package]]
name = "libc"
version = "0.2.40"
source = "registry+https://github.com/rust-lang/crates.io-index"

[metadata]
"checksum libc 0.2.40 (registry+https://github.com/rust-lang/crates.io-index)" = "6fd41f331ac7c5b8ac259b8bf82c75c0fb2e469bbf37d2becbba9a6a2221965b"
"#;

    #[test]
    fn legacy_root_packages_keep_their_dependencies() {
        let text = LOCK_V1.replacen("[[package]]", "[root]", 1);
        let lock = parse_lockfile(&text).unwrap();
        assert_eq!(lock.packages[0].name, "app");
        assert_eq!(lock.edges()[0], [1]);
        assert_eq!(lock.path_to_root(1, &lock.edges()), [1, 0]);

        let root_only = parse_lockfile("[root]\nname = 'app'\nversion = '0.1.0'").unwrap();
        assert_eq!(root_only.version, 1);
        assert_eq!(root_only.packages.len(), 1);
    }

    #[test]
    fn parses_lockfiles_of_every_version() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        assert_eq!(l.version, 4);
        assert_eq!(l.packages.len(), 4);
        assert_eq!(l.packages[1].checksum.as_deref(), Some("aa"));
        assert!(l.packages[1].is_crates_io());
        assert!(!l.packages[0].is_crates_io());
        assert_eq!(l.edges()[0], vec![1, 2]);
        let l = parse_lockfile(LOCK_V1).unwrap();
        assert_eq!(l.version, 1);
        assert_eq!(l.packages[1].checksum.as_deref(), Some("6fd41f331ac7c5b8ac259b8bf82c75c0fb2e469bbf37d2becbba9a6a2221965b"));
        assert_eq!(l.edges()[0], vec![1]);
        let v3 = LOCK_V4.replace("version = 4", "version = 3");
        assert_eq!(parse_lockfile(&v3).unwrap().version, 3);
        assert_eq!(parse_lockfile(&LOCK_V4.replace("version = 4", "")).unwrap().version, 2);
        assert!(parse_lockfile("[[package]]\nname = \"x\"\n").is_err());
    }

    #[test]
    fn git_dependency_edges_keep_the_requested_source() {
        let lock = parse_lockfile(r#"
version = 4
[[package]]
name = "app"
version = "1.0.0"
dependencies = [
 "shared 1.0.0 (git+https://example.org/shared?branch=right)",
 "shared 1.0.0 (git+https://example.org/shared?branch=left)",
 "shared 1.0.0 (git+https://example.org/shared(other))",
]
[[package]]
name = "shared"
version = "1.0.0"
source = "git+https://example.org/shared?branch=left#1111111111111111111111111111111111111111"
[[package]]
name = "shared"
version = "1.0.0"
source = "git+https://example.org/shared?branch=right#2222222222222222222222222222222222222222"
[[package]]
name = "shared"
version = "1.0.0"
source = "git+https://example.org/shared(other)#3333333333333333333333333333333333333333"
"#).unwrap();
        assert_eq!(lock.edges()[0], [2, 1, 3]);
        assert_eq!(lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=left#1111111111111111111111111111111111111111)"), Some(1));
        assert_eq!(lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=unknown)"), None);
        assert_eq!(lock.resolve("shared 1.0.0 (git+https://example.org/shared?branch=left#2222222222222222222222222222222222222222)"), None);
    }

    #[test]
    fn dependency_paths_climb_to_the_root() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        let e = l.edges();
        assert_eq!(l.path_to_root(2, &e), vec![2, 0]);
        assert_eq!(l.path_to_root(0, &e), vec![0]);
    }

    #[test]
    fn purls_name_the_source() {
        let mut p = LockPackage { name: "foo".into(), version: "1.0.0".into(), source: Some("registry+https://github.com/rust-lang/crates.io-index".into()), checksum: None, dependencies: vec![] };
        assert_eq!(p.purl(), "pkg:cargo/foo@1.0.0");
        // The locked commit is part of the source: two revisions are two packages.
        p.source = Some("git+https://github.com/a/b?branch=main#0123456789abcdef0123456789abcdef01234567".into());
        assert_eq!(p.purl(), "pkg:cargo/foo@1.0.0?vcs_url=git%2Bhttps%3A%2F%2Fgithub.com%2Fa%2Fb%400123456789abcdef0123456789abcdef01234567");
        p.source = Some("git+https://github.com/a/b".into());
        assert_eq!(p.purl(), "pkg:cargo/foo@1.0.0?vcs_url=git%2Bhttps%3A%2F%2Fgithub.com%2Fa%2Fb");
    }

    #[test]
    fn purls_encode_the_package_name_and_version() {
        let p = LockPackage { name: "café".into(), version: "2.0.0-rc.1+ffi.7".into(), source: None, checksum: None, dependencies: vec![] };
        assert_eq!(p.purl(), "pkg:cargo/caf%C3%A9@2.0.0-rc.1%2Bffi.7");
    }

    const ADVISORY: &str = r#"```toml
[advisory]
id = "RUSTSEC-2021-0003"
package = "smallvec"
date = "2021-01-08"
url = "https://github.com/servo/rust-smallvec/issues/252"
categories = ["memory-corruption"]
aliases = ["CVE-2021-25900", "GHSA-43w2-9j62-hq99"]
cvss = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"

[versions]
patched = [">= 0.6.14, < 1.0.0", ">= 1.6.1"]
unaffected = ["< 0.6.3"]
```

# Buffer overflow in SmallVec::insert_many

A bug in `insert_many` ...
"#;

    #[test]
    fn parses_and_matches_advisories() {
        let a = parse_advisory(ADVISORY, true).unwrap();
        assert_eq!(a.id, "RUSTSEC-2021-0003");
        assert_eq!(a.title, "Buffer overflow in SmallVec::insert_many");
        assert_eq!(a.aliases.len(), 2);
        let affected = |v: &str| a.affects(&Version::parse(v).unwrap());
        assert!(affected("1.6.0"));
        assert!(affected("1.0.0"));
        assert!(affected("0.6.13"));
        assert!(!affected("0.6.14"));
        assert!(!affected("1.6.1"));
        assert!(!affected("0.6.2"));
        assert!(!affected("2.0.0-alpha.1"));
        let legacy = "[advisory]\nid = \"RUSTSEC-2018-0001\"\npackage = \"x\"\ntitle = \"Old\"\ninformational = \"unmaintained\"\n[versions]\npatched = []\n";
        let a = parse_advisory(legacy, false).unwrap();
        assert_eq!(a.title, "Old");
        assert_eq!(a.informational.as_deref(), Some("unmaintained"));
        assert!(a.affects(&Version::new(9, 9, 9)));
        assert!(parse_advisory("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\n[versions]\npatched = [\"what\"]\n```", true).is_err());
        // RustSec bounds: missing version parts are 0.
        let a = parse_advisory("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\n[versions]\nunaffected = [\"<= 1.2\"]\n```\n", true).unwrap();
        assert!(!a.affects(&Version::new(1, 2, 0)));
        assert!(a.affects(&Version::new(1, 2, 1)), "`<= 1.2` caps at 1.2.0");
        let a = parse_advisory("```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\n[versions]\npatched = [\"> 1.2\"]\n```\n", true).unwrap();
        assert!(!a.affects(&Version::new(1, 2, 1)), "`> 1.2` includes 1.2.1");
        assert!(a.affects(&Version::new(1, 2, 0)));
        let withdrawn = ADVISORY.replace("[versions]", "withdrawn = \"2021-02-01\"\n[versions]");
        // `withdrawn` lands in [advisory] only before [versions].
        assert!(!parse_advisory(&withdrawn, true).unwrap().affects(&Version::new(1, 0, 0)));
        let bare_date = ADVISORY.replace("[versions]", "withdrawn = 2021-02-01\n[versions]");
        assert!(!parse_advisory(&bare_date, true).unwrap().affects(&Version::new(1, 0, 0)));
        // Not withdrawn: the advisory still applies.
        for not in ["withdrawn = false", "withdrawn = \"\""] {
            let text = ADVISORY.replace("[versions]", &format!("{not}\n[versions]"));
            assert!(parse_advisory(&text, true).unwrap().affects(&Version::new(1, 0, 0)), "{not}");
        }
    }

    #[test]
    fn front_matter_closes_only_on_a_fence_line() {
        let text = "```toml\n[advisory]\nid = \"X\"\npackage = \"p\"\ndescription = \"wrap code in ``` fences\"\n[versions]\npatched = [\">= 1.0.0\"]\n```\n\n# Title\n";
        let a = parse_advisory(text, true).unwrap();
        assert_eq!(a.title, "Title");
        assert_eq!(a.patched.len(), 1);
        // No closing line: an error, not a truncated advisory.
        assert!(parse_advisory("```toml\n[advisory]\nid = \"X\" # ```\npackage = \"p\"\n", true).unwrap_err().contains("unterminated"));
        assert!(parse_advisory("# Title\n```toml\n[advisory]\n```\n", true).is_err());
    }

    #[test]
    fn malformed_advisories_are_load_errors() {
        let dir = crate::private_tmp::PrivateDir::new("advisory-db-test").unwrap();
        let crates = dir.path().join("crates/p");
        fs::create_dir_all(&crates).unwrap();
        fs::write(crates.join("RUSTSEC-0000-0001.md"), ADVISORY).unwrap();
        fs::write(crates.join("RUSTSEC-0000-0002.md"), "```toml\n[advisory]\nid = \"RUSTSEC-0000-0002\"\n").unwrap();
        fs::write(crates.join("README.txt"), "not an advisory").unwrap();
        let db = load_database(dir.path()).unwrap();
        assert_eq!(db.advisories.len(), 1);
        assert_eq!(db.errors.len(), 1);
        assert!(db.errors[0].contains("RUSTSEC-0000-0002.md"), "{:?}", db.errors);
    }

    #[test]
    fn git_urls_cannot_be_options() {
        let dir = crate::private_tmp::PrivateDir::new("advisory-url-test").unwrap();
        let err = fetch_database(&dir.path().join("db"), "--upload-pack=touch /tmp/x").unwrap_err();
        assert!(err.contains("invalid advisory database URL"), "{err}");
        assert!(!dir.path().join("db").exists());
    }

    #[test]
    fn scores_cvss_vectors() {
        assert_eq!(cvss3_score("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"), Some(9.8));
        assert_eq!(cvss3_score("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"), Some(10.0));
        assert_eq!(cvss3_score("CVSS:3.0/AV:N/AC:H/PR:N/UI:N/S:U/C:N/I:N/A:H"), Some(5.9));
        assert_eq!(cvss3_score("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N"), Some(3.3));
        assert_eq!(cvss3_score("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N"), Some(0.0));
        assert_eq!(cvss3_score("CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N"), None);
        let valid = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H";
        assert_eq!(
            (
                cvss3_score(&format!("{valid}/AV:P")),
                cvss3_score(&format!("{valid}/not-a-metric")),
            ),
            (None, None)
        );
        assert_eq!(cvss3_score(&format!("{valid}/E:F/RL:O/RC:C")), Some(9.8));
        assert_eq!(severity(Some(9.8)), "critical");
        assert_eq!(severity(Some(7.5)), "high");
        assert_eq!(severity(Some(5.9)), "medium");
        assert_eq!(severity(Some(3.3)), "low");
        assert_eq!(severity(None), "unknown");
    }

    #[test]
    fn classifies_license_expressions() {
        use LicenseKind::*;
        assert_eq!(classify_license("MIT OR Apache-2.0"), Some(Permissive));
        assert_eq!(classify_license("MIT/Apache-2.0"), Some(Permissive));
        assert_eq!(classify_license("Apache-2.0 WITH LLVM-exception"), Some(Permissive));
        assert_eq!(classify_license("(MIT OR Apache-2.0) AND Unicode-3.0"), Some(Permissive));
        assert_eq!(classify_license("MPL-2.0"), Some(WeakCopyleft));
        assert_eq!(classify_license("GPL-3.0-only"), Some(Copyleft));
        assert_eq!(classify_license("MIT OR GPL-2.0+"), Some(Permissive));
        assert_eq!(classify_license("MIT AND GPL-2.0-or-later"), Some(Copyleft));
        assert_eq!(classify_license("Proprietary-Thing"), Some(Unknown));
        assert_eq!(classify_license("MIT OR"), None);
        assert_eq!(classify_license("(MIT"), None);
        assert_eq!(spdx_expression("MIT/Apache-2.0").as_deref(), Some("MIT OR Apache-2.0"));
    }

    #[test]
    fn validates_spdx_tokens_and_structure() {
        // Tokens that are not SPDX idstrings make the expression invalid.
        assert_eq!(classify_license("MIT, Apache-2.0"), None);
        assert_eq!(classify_license("\"MIT\""), None);
        assert_eq!(classify_license("MIT OR Apache 2.0 license"), None);
        assert_eq!(classify_license("Apache-2.0 WITH"), None);
        assert_eq!(classify_license("Apache-2.0 WITH OR MIT"), None);
        assert_eq!(classify_license("MIT AND"), None);
        assert_eq!(classify_license(""), None);
        assert_eq!(classify_license("()"), None);
        // Well-formed but not on the SPDX list: unknown, and not emitted as SPDX.
        assert_eq!(classify_license("Proprietary-Thing"), Some(LicenseKind::Unknown));
        assert_eq!(spdx_expression("Proprietary-Thing"), None);
        assert_eq!(spdx_expression("MIT OR Proprietary-Thing"), None);
        assert_eq!(spdx_expression("Apache-2.0 WITH Made-Up-exception"), None);
        // Known ids and references are normalized.
        assert_eq!(spdx_expression("mit or apache-2.0").as_deref(), Some("MIT OR Apache-2.0"));
        assert_eq!(spdx_expression("Apache-2.0 WITH LLVM-exception").as_deref(), Some("Apache-2.0 WITH LLVM-exception"));
        assert_eq!(spdx_expression("(MIT OR Apache-2.0) AND Unicode-3.0").as_deref(), Some("(MIT OR Apache-2.0) AND Unicode-3.0"));
        assert_eq!(spdx_expression("LicenseRef-Custom AND MIT").as_deref(), Some("LicenseRef-Custom AND MIT"));
        assert_eq!(spdx_expression("GPL-2.0+").as_deref(), Some("GPL-2.0+"));
        assert_eq!(classify_license("DocumentRef-x:LicenseRef-y"), Some(LicenseKind::Unknown));
        assert_eq!(classify_license("LicenseRef-"), None);
        assert_eq!(classify_license("DocumentRef-x:MIT"), None);
    }

    #[test]
    fn crate_names_are_validated() {
        assert!(valid_crate_name("serde_json"));
        assert!(valid_crate_name("md-5"));
        for bad in ["", "-o", "_x", "1a", "../etc", "a/b", "a\"b", "a\nb", "a b", "a.b", "é", &"x".repeat(65)] {
            assert!(!valid_crate_name(bad), "{bad:?}");
        }
    }

    #[test]
    fn formats_utc_timestamps() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_798_761_599), "2026-12-31T23:59:59Z");
    }

    fn metas() -> HashMap<PackageKey, PackageMeta> {
        let mut m = HashMap::new();
        let src = Some("registry+https://github.com/rust-lang/crates.io-index".to_string());
        m.insert(("smallvec".into(), "1.6.0".into(), src), PackageMeta { license: Some("MIT/Apache-2.0".into()), ..Default::default() });
        // Same name and version from another source: never mixed up.
        m.insert(("time".into(), "0.1.45".into(), Some("registry+https://example.com/index".into())), PackageMeta { license: Some("GPL-3.0-only".into()), ..Default::default() });
        m
    }

    #[test]
    fn cyclonedx_sbom_is_complete() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        let b = sbom(SbomFormat::CycloneDx, &l, LOCK_V4, &metas(), Some(0));
        assert_eq!(b["bomFormat"], "CycloneDX");
        assert_eq!(b["specVersion"], "1.5");
        let serial = b["serialNumber"].as_str().unwrap();
        assert!(serial.starts_with("urn:uuid:") && serial.len() == 45 && &serial[23..24] == "8", "{serial}");
        assert_eq!(b["metadata"]["component"]["name"], "app");
        let comps = b["components"].as_array().unwrap();
        assert_eq!(comps.len(), 3);
        let sv = comps.iter().find(|c| c["name"] == "smallvec").unwrap();
        assert_eq!(sv["purl"], "pkg:cargo/smallvec@1.6.0");
        assert_eq!(sv["hashes"][0]["alg"], "SHA-256");
        assert_eq!(sv["hashes"][0]["content"], "aa");
        assert_eq!(sv["licenses"][0]["expression"], "MIT OR Apache-2.0");
        // The other `time 0.1.45` comes from another registry: its license is not this one's.
        let time = comps.iter().find(|c| c["name"] == "time" && c["version"] == "0.1.45").unwrap();
        assert!(time.get("licenses").is_none(), "{time}");
        let deps = b["dependencies"].as_array().unwrap();
        let app = deps.iter().find(|d| d["ref"] == "pkg:cargo/app@0.1.0").unwrap();
        assert_eq!(app["dependsOn"], json!(["pkg:cargo/smallvec@1.6.0", "pkg:cargo/time@0.1.45"]));
        // Every reference resolves.
        let refs: HashSet<&str> = comps.iter().chain([&b["metadata"]["component"]]).map(|c| c["bom-ref"].as_str().unwrap()).collect();
        assert!(deps.iter().all(|d| refs.contains(d["ref"].as_str().unwrap()) && d["dependsOn"].as_array().unwrap().iter().all(|r| refs.contains(r.as_str().unwrap()))));
        // Same lock file, same serial number.
        assert_eq!(sbom(SbomFormat::CycloneDx, &l, LOCK_V4, &metas(), Some(0))["serialNumber"], b["serialNumber"]);
    }

    #[test]
    fn spdx_sbom_is_complete() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        let d = sbom(SbomFormat::Spdx, &l, LOCK_V4, &metas(), Some(0));
        assert_eq!(d["spdxVersion"], "SPDX-2.3");
        assert_eq!(d["dataLicense"], "CC0-1.0");
        assert_eq!(d["SPDXID"], "SPDXRef-DOCUMENT");
        assert!(d["documentNamespace"].as_str().unwrap().starts_with("https://spdx.org/spdxdocs/forge-app-"));
        let pkgs = d["packages"].as_array().unwrap();
        assert_eq!(pkgs.len(), 4);
        let ids: HashSet<&str> = pkgs.iter().map(|p| p["SPDXID"].as_str().unwrap()).collect();
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|id| id.starts_with("SPDXRef-") && id[8..].chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')));
        let sv = pkgs.iter().find(|p| p["name"] == "smallvec").unwrap();
        assert_eq!(sv["checksums"][0]["algorithm"], "SHA256");
        assert_eq!(sv["licenseDeclared"], "MIT OR Apache-2.0");
        assert_eq!(sv["externalRefs"][0]["referenceLocator"], "pkg:cargo/smallvec@1.6.0");
        assert_eq!(sv["downloadLocation"], "https://crates.io/api/v1/crates/smallvec/1.6.0/download");
        let rels = d["relationships"].as_array().unwrap();
        assert_eq!(rels[0]["relationshipType"], "DESCRIBES");
        assert_eq!(rels.iter().filter(|r| r["relationshipType"] == "DEPENDS_ON").count(), 2);
        assert!(rels.iter().all(|r| r["spdxElementId"] == "SPDXRef-DOCUMENT" || ids.contains(r["spdxElementId"].as_str().unwrap())));
        assert!(rels.iter().all(|r| ids.contains(r["relatedSpdxElement"].as_str().unwrap())));
    }

    #[test]
    fn spdx_sbom_defines_its_license_refs() {
        let l = parse_lockfile(LOCK_V4).unwrap();
        let mut m = metas();
        m.values_mut().for_each(|p| p.license = Some("LicenseRef-Custom AND (MIT OR LicenseRef-DocumentRef-Other)".into()));
        m.insert(("app".into(), "0.1.0".into(), None), PackageMeta { license: Some("DocumentRef-x:LicenseRef-y".into()), ..Default::default() });
        let d = sbom(SbomFormat::Spdx, &l, LOCK_V4, &m, Some(0));
        let ids: Vec<&str> = d["hasExtractedLicensingInfos"].as_array().unwrap().iter().map(|e| e["licenseId"].as_str().unwrap()).collect();
        assert_eq!(ids, ["LicenseRef-Custom", "LicenseRef-DocumentRef-Other"]);
        let app = d["packages"].as_array().unwrap().iter().find(|p| p["name"] == "app").unwrap();
        assert_eq!(app["licenseDeclared"], "NOASSERTION");
        assert!(sbom(SbomFormat::Spdx, &l, LOCK_V4, &metas(), Some(0)).get("hasExtractedLicensingInfos").is_none());
    }

    #[test]
    fn lockfiles_advisories_and_licenses_survive_adversarial_input() {
        use crate::fuzz::{adversarial, no_panic};
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        for (k, seed) in [LOCK_V4, LOCK_V1].iter().enumerate() {
            for input in adversarial(seed.as_bytes(), 1500, 0x10c + k as u64) {
                if let Ok(l) = no_panic("parse_lockfile", &input, || parse_lockfile(&text(&input))) {
                    no_panic("Lockfile::edges", &input, || {
                        let edges = l.edges();
                        (0..l.packages.len()).for_each(|i| drop(l.path_to_root(i, &edges)));
                    });
                }
            }
        }
        for input in adversarial(ADVISORY.as_bytes(), 1500, 0xad5) {
            let t = text(&input);
            let _ = no_panic("parse_advisory", &input, || (parse_advisory(&t, true), parse_advisory(&t, false)));
        }
        for (k, seed) in ["MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0+)", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", ">= 1.2.3, < 2 || ^0.4.0-alpha.1+b"]
            .iter()
            .enumerate()
        {
            for input in adversarial(seed.as_bytes(), 1500, 0x5bd + k as u64) {
                let t = text(&input);
                no_panic("license/cvss/semver", &input, || {
                    (classify_license(&t), spdx_expression(&t), cvss3_score(&t), VersionReq::parse(&t), Version::parse(&t))
                });
            }
        }
    }

    #[test]
    fn deeply_nested_documents_fail_cleanly() {
        // One stack frame per `(` used to overflow on a crafted `license`.
        let deep = format!("{}MIT{}", "(".repeat(200_000), ")".repeat(200_000));
        assert_eq!(classify_license(&deep), None);
        assert_eq!(classify_license(&format!("{}MIT{}", "(".repeat(MAX_SPDX_DEPTH), ")".repeat(MAX_SPDX_DEPTH))), Some(LicenseKind::Permissive));
        // TOML nesting is bounded by the parser itself.
        for doc in [format!("a = {}{}", "[".repeat(100_000), "]".repeat(100_000)), format!("a = {}", "{ b = ".repeat(100_000)), "[[package]]\n".repeat(100_000)] {
            let _ = parse_lockfile(&doc);
            let _ = parse_advisory(&doc, false);
        }
    }

    #[test]
    fn two_local_packages_of_one_name_keep_their_own_manifest() {
        let dir = crate::store::test_dir("audit-local-dup");
        let write = |rel: &str, text: &str| {
            let path = dir.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        };
        write("Cargo.toml", "[workspace]
members = [\"app\"]
exclude = [\"vendor/old\", \"vendor/new\", \"owner\"]
[workspace.package]
version = \"0.3.0\"
license = \"Apache-2.0\"
");
        write("app/Cargo.toml", "[package]
name = \"app\"
version.workspace = true
license.workspace = true
");
        write("vendor/old/Cargo.toml", "[package]
name = \"dup\"
version.workspace = true
license.workspace = true
[workspace.package]
version = \"0.1.0\"
license = \"MIT\"
");
        write("vendor/new/Cargo.toml", "[package]
name = \"container\"
workspace = \"../../owner\"
version.workspace = true
");
        write("vendor/new/member/Cargo.toml", "[package]
name = \"dup\"
version.workspace = true
license.workspace = true
");
        write("owner/Cargo.toml", "[workspace]
members = [\"../vendor/new\", \"../vendor/new/member\"]
[workspace.package]
version = \"0.2.0\"
license = \"GPL-3.0-only\"
");
        let pkg = |name: &str, version: &str| LockPackage { name: name.into(), version: version.into(), source: None, checksum: None, dependencies: vec![] };
        let lock = Lockfile { version: 4, packages: vec![pkg("app", "0.3.0"), pkg("dup", "0.1.0"), pkg("dup", "0.2.0")] };
        let metas = package_metas(&lock, &dir);
        let license = |p: &LockPackage| metas.get(&package_key(p)).and_then(|m| m.license.clone());
        assert_eq!(license(&lock.packages[1]).as_deref(), Some("MIT"));
        assert_eq!(license(&lock.packages[2]).as_deref(), Some("GPL-3.0-only"));
        // A workspace-inherited version still finds its manifest.
        assert_eq!(license(&lock.packages[0]).as_deref(), Some("Apache-2.0"));
        // A version outside the scanned tree must not borrow the remaining version's license.
        fs::remove_file(dir.join("vendor/new/member/Cargo.toml")).unwrap();
        let metas = package_metas(&lock, &dir);
        assert!(metas.contains_key(&package_key(&lock.packages[1])));
        assert!(!metas.contains_key(&package_key(&lock.packages[2])));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn boolean_options_reject_attached_values() {
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        for option in ["--no-fetch=false", "--deny-warnings=false", "--licenses=false", "--json=false", "--json=1", "--help=false"] {
            assert!(parse_opts(&a(option)).is_err(), "{option}");
        }
        // Options that take a value still accept one after `=`.
        let o = parse_opts(&a("--lockfile=Cargo.lock --db=db --ignore=RUSTSEC-2020-0001 --sbom=spdx --sbom-out=sbom.json")).unwrap();
        assert_eq!(o.lockfile.as_deref(), Some(Path::new("Cargo.lock")));
        assert_eq!(o.db.as_deref(), Some(Path::new("db")));
        assert_eq!(o.ignore, ["RUSTSEC-2020-0001"]);
        assert!(matches!(o.sbom, Some(SbomFormat::Spdx)));
        assert_eq!(o.sbom_out.as_deref(), Some(Path::new("sbom.json")));
    }
}
