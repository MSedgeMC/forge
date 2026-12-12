//! `forge install --path DIR`: `forge build --release` of that package, and
//! a copy of its binaries into `<root>/bin`.
//!
//! Cargo's path install can query the registry again even when the lockfile
//! pins the installed versions. Here the install is the project's
//! own release build (same lock file, same target directory, same store
//! keys), so installing a project that is already built costs a fingerprint
//! check and a file clone.
//!
//! What cargo keeps about installed packages (`.crates.toml`,
//! `.crates2.json` in the install root) is updated the way cargo does it, so
//! `cargo install --list` and `cargo uninstall` see these installs.
//!
//! Everything else (`forge install <crate>`, `--git`, `--locked`,
//! `--example`, an option not listed in [`Plan::new`], ...) is cargo's own
//! `install`, with the Forge backend and the store.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::file_lock::LockedFile;
use crate::front::{self, CargoArgs, Kind};

/// A JSON value. Numbers keep their text.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Option<Json> {
        let (v, rest) = Json::parse_prefix(text)?;
        rest.trim().is_empty().then_some(v)
    }

    /// The value at the start of `text`, and what follows it.
    pub fn parse_prefix(text: &str) -> Option<(Json, &str)> {
        let b = text.as_bytes();
        let mut i = 0;
        let v = parse_value(b, &mut i, 0)?;
        Some((v, &text[i..]))
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|f| f.0 == key).map(|f| &f.1),
            _ => None,
        }
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn strings(&self) -> Vec<String> {
        match self {
            Json::Arr(items) => items.iter().filter_map(|j| if let Json::Str(s) = j { Some(s.clone()) } else { None }).collect(),
            _ => Vec::new(),
        }
    }

    pub fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => out.push_str(n),
            Json::Str(s) => quote(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Obj(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    quote(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// `s` as a JSON string, which is also a TOML basic string.
fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while b.get(*i).is_some_and(|c| c.is_ascii_whitespace()) {
        *i += 1;
    }
}

fn parse_value(b: &[u8], i: &mut usize, depth: u32) -> Option<Json> {
    if depth > 64 {
        return None;
    }
    skip_ws(b, i);
    let lit = |i: &mut usize, word: &str, v: Json| {
        b[*i..].starts_with(word.as_bytes()).then(|| {
            *i += word.len();
            v
        })
    };
    match *b.get(*i)? {
        b'n' => lit(i, "null", Json::Null),
        b't' => lit(i, "true", Json::Bool(true)),
        b'f' => lit(i, "false", Json::Bool(false)),
        b'"' => parse_string(b, i).map(Json::Str),
        b'[' => {
            *i += 1;
            let mut items = Vec::new();
            loop {
                skip_ws(b, i);
                if b.get(*i) == Some(&b']') {
                    *i += 1;
                    return Some(Json::Arr(items));
                }
                if !items.is_empty() {
                    if b.get(*i) != Some(&b',') {
                        return None;
                    }
                    *i += 1;
                }
                items.push(parse_value(b, i, depth + 1)?);
            }
        }
        b'{' => {
            *i += 1;
            let mut fields = Vec::new();
            loop {
                skip_ws(b, i);
                if b.get(*i) == Some(&b'}') {
                    *i += 1;
                    return Some(Json::Obj(fields));
                }
                if !fields.is_empty() {
                    if b.get(*i) != Some(&b',') {
                        return None;
                    }
                    *i += 1;
                    skip_ws(b, i);
                }
                let k = parse_string(b, i)?;
                skip_ws(b, i);
                if b.get(*i) != Some(&b':') {
                    return None;
                }
                *i += 1;
                fields.push((k, parse_value(b, i, depth + 1)?));
            }
        }
        c if c == b'-' || c.is_ascii_digit() => {
            // `-?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?`: the text is
            // written back as it is, so it must be a JSON number.
            let start = *i;
            let digits = |i: &mut usize| {
                let from = *i;
                while b.get(*i).is_some_and(u8::is_ascii_digit) {
                    *i += 1;
                }
                *i > from
            };
            if b.get(*i) == Some(&b'-') {
                *i += 1;
            }
            if b.get(*i) == Some(&b'0') {
                *i += 1;
            } else if !digits(i) {
                return None;
            }
            if b.get(*i) == Some(&b'.') {
                *i += 1;
                if !digits(i) {
                    return None;
                }
            }
            if matches!(b.get(*i), Some(b'e' | b'E')) {
                *i += 1;
                if matches!(b.get(*i), Some(b'+' | b'-')) {
                    *i += 1;
                }
                if !digits(i) {
                    return None;
                }
            }
            Some(Json::Num(std::str::from_utf8(&b[start..*i]).ok()?.to_string()))
        }
        _ => None,
    }
}

fn parse_string(b: &[u8], i: &mut usize) -> Option<String> {
    if b.get(*i) != Some(&b'"') {
        return None;
    }
    *i += 1;
    let mut out: Vec<u8> = Vec::new();
    let hex4 = |i: &mut usize| -> Option<u32> {
        let h = b.get(*i..*i + 4)?;
        *i += 4;
        // `from_str_radix` would take a sign.
        h.iter().all(u8::is_ascii_hexdigit).then(|| u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok())?
    };
    loop {
        let c = *b.get(*i)?;
        *i += 1;
        match c {
            b'"' => return String::from_utf8(out).ok(),
            b'\\' => {
                let e = *b.get(*i)?;
                *i += 1;
                let ch = match e {
                    b'"' => '"',
                    b'\\' => '\\',
                    b'/' => '/',
                    b'b' => '\u{8}',
                    b'f' => '\u{c}',
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'u' => {
                        let mut cp = hex4(i)?;
                        if (0xd800..0xdc00).contains(&cp) {
                            if b.get(*i..*i + 2)? != b"\\u" {
                                return None;
                            }
                            *i += 2;
                            let lo = hex4(i)?;
                            if !(0xdc00..0xe000).contains(&lo) {
                                return None;
                            }
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        }
                        char::from_u32(cp)?
                    }
                    _ => return None,
                };
                out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
            }
            // Control characters must be escaped.
            c if c < 0x20 => return None,
            c => out.push(c),
        }
    }
}

/// An `install --path` that `forge` does itself.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    /// `--path`, as given.
    pub path: PathBuf,
    pub root: Option<PathBuf>,
    /// The `cargo build` that produces the binaries.
    pub build: Vec<String>,
    pub profile: String,
    pub target: Option<String>,
    pub features: BTreeSet<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub force: bool,
    pub no_track: bool,
}

impl Plan {
    /// `None` when this is not an `install --path` made only of options
    /// that mean the same to `cargo build`: cargo's own `install` runs.
    pub fn new(cargo_args: &[String]) -> Option<Plan> {
        if cargo_args.first().map(String::as_str) != Some("install") {
            return None;
        }
        let mut plan = Plan {
            path: PathBuf::new(),
            root: None,
            build: vec!["build".into()],
            profile: "release".into(),
            target: None,
            features: BTreeSet::new(),
            all_features: false,
            no_default_features: false,
            force: false,
            no_track: false,
        };
        let (mut path, mut some_bin, mut all_bins) = (None, false, false);
        let mut it = cargo_args[1..].iter();
        while let Some(a) = it.next() {
            let (flag, inline) = match a.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
                _ => (a.as_str(), None),
            };
            // A following option is not a value: cargo refuses
            // `--root --force` too, and only `--root=--force` names it.
            let mut value = || inline.clone().or_else(|| it.next().filter(|v| !v.starts_with('-') || v.as_str() == "-").cloned());
            match flag {
                "--path" if path.is_none() => path = Some(value()?),
                "--root" => plan.root = Some(PathBuf::from(value()?)),
                "--target" if plan.target.is_none() => {
                    let t = value()?;
                    plan.build.push(format!("--target={t}"));
                    plan.target = Some(t);
                }
                "--target-dir" => plan.build.push(format!("--target-dir={}", value()?)),
                "--profile" => plan.profile = value()?,
                "--debug" => plan.profile = "dev".into(),
                "--features" | "-F" => {
                    let v = value()?;
                    plan.features.extend(v.split([',', ' ']).filter(|f| !f.is_empty()).map(str::to_string));
                    plan.build.push(format!("--features={v}"));
                }
                "--bin" => {
                    plan.build.push(format!("--bin={}", value()?));
                    some_bin = true;
                }
                "--jobs" | "-j" => plan.build.push(format!("--jobs={}", value()?)),
                "--color" => plan.build.push(format!("--color={}", value()?)),
                _ if inline.is_some() => return None,
                "--all-features" => {
                    plan.all_features = true;
                    plan.build.push(a.clone());
                }
                "--no-default-features" => {
                    plan.no_default_features = true;
                    plan.build.push(a.clone());
                }
                "--bins" => all_bins = true,
                "--force" | "-f" => plan.force = true,
                "--no-track" => plan.no_track = true,
                "--offline" | "-q" | "--quiet" | "-v" | "--verbose" | "-vv" => plan.build.push(a.clone()),
                // A crate name, --git, --locked (whose meaning for a build
                // differs), --example, ...
                _ => return None,
            }
        }
        plan.path = PathBuf::from(path?);
        if plan.profile == "release" {
            plan.build.push("--release".into());
        } else {
            plan.build.push(format!("--profile={}", plan.profile));
        }
        if all_bins || !some_bin {
            plan.build.push("--bins".into());
        }
        plan.build.push(format!("--manifest-path={}", plan.path.join("Cargo.toml").display()));
        plan.build.push("--message-format=json-render-diagnostics".into());
        Some(plan)
    }

    /// Finish the build selection, or leave this install to Cargo.
    fn for_path(mut self, toolchain: Option<&str>) -> Option<Self> {
        if std::env::var_os("FORGE_CARGO_INSTALL").is_some() {
            return None;
        }
        let manifest = front::read_manifest(&self.path)?;
        let name = manifest.get("package")?.get("name")?.as_str()?;
        if manifest.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
            // A build of this manifest can select other members. Use the full
            // package ID since a dependency can have the root package's name.
            let tc = front::find_toolchain(toolchain).ok()?;
            let metadata = front::workspace_metadata(&tc, &self.path.join("Cargo.toml"), &[]).ok()?;
            let package = metadata["packages"].as_array()?.iter().find(|p| p["name"] == name)?;
            self.build.push(format!("--package={}", package["id"].as_str()?));
        }
        let root = self.install_root()?;
        // Tracking files this code cannot read are cargo's to deal with.
        (self.no_track || Tracking::read(&root).is_some()).then_some(self)
    }

    fn install_root(&self) -> Option<PathBuf> {
        let cwd = std::env::current_dir().ok()?;
        if let Some(r) = &self.root {
            return Some(cwd.join(r));
        }
        if let Some(r) = std::env::var_os("CARGO_INSTALL_ROOT").filter(|r| !r.is_empty()) {
            return Some(cwd.join(r));
        }
        let cargo_home = std::env::var_os("CARGO_HOME").filter(|p| !p.is_empty()).map(PathBuf::from).or_else(|| std::env::home_dir().map(|p| p.join(".cargo")))?;
        let package = cwd.join(&self.path);
        let dirs = package.ancestors().chain(cwd.ancestors().take_while(|d| !package.starts_with(d)))
            .map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home.clone()));
        for dir in dirs {
            let text = match fs::read_to_string(front::config_file(&dir)) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            // Let Cargo resolve the setting relative to the file defining it,
            // including settings inherited through a configuration include.
            let doc = toml_edit::Document::parse(text).ok()?;
            if doc.contains_key("install") || doc.contains_key("include") {
                return None;
            }
        }
        Some(cargo_home)
    }
}

/// `.crates.toml` and `.crates2.json` of an install root.
#[derive(Debug, PartialEq)]
struct Tracking {
    /// Package (`name version (source)`) to its installed binaries.
    v1: BTreeMap<String, BTreeSet<String>>,
    /// The whole of `.crates2.json`.
    v2: Json,
}

/// A single plain path component: not `..`, absolute, or with a separator.
fn is_file_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!((parts.next(), parts.next()), (Some(std::path::Component::Normal(n)), None) if n == name)
}

fn parse_v1(text: &str) -> Option<BTreeMap<String, BTreeSet<String>>> {
    // Cargo wraps a package's binary list over several lines once it is long,
    // so the file is read as the TOML document it is, not a line at a time.
    if text.trim().is_empty() {
        return Some(BTreeMap::new());
    }
    let doc = toml_edit::Document::parse(text).ok()?;
    // Only the [v1] table cargo writes: anything else is not read here.
    if doc.as_table().len() != 1 {
        return None;
    }
    let v1 = doc.get("v1")?.as_table()?;
    v1.iter()
        .map(|(key, value)| {
            let bins = value.as_array()?.iter().map(|bin| bin.as_str().map(str::to_string)).collect::<Option<BTreeSet<String>>>()?;
            Some((key.to_string(), bins))
        })
        .collect()
}

impl Tracking {
    fn parse(v1: &str, v2: &str) -> Option<Tracking> {
        let v1 = parse_v1(v1)?;
        let v2 = if v2.trim().is_empty() { Json::Obj(vec![("installs".into(), Json::Obj(Vec::new()))]) } else { Json::parse(v2)? };
        matches!(v2.get("installs"), Some(Json::Obj(_))).then_some(Tracking { v1, v2 })
    }

    fn read(root: &Path) -> Option<Tracking> {
        let text = |name: &str| match fs::read_to_string(root.join(name)) {
            Ok(t) => Some(t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(String::new()),
            Err(_) => None,
        };
        Tracking::parse(&text(".crates.toml")?, &text(".crates2.json")?)
    }

    fn owner(&self, bin: &str) -> Option<&String> {
        self.v1.iter().find(|(_, bins)| bins.contains(bin)).map(|(k, _)| k)
    }

    fn installs(&mut self) -> &mut Vec<(String, Json)> {
        let Json::Obj(top) = &mut self.v2 else { unreachable!() };
        match top.iter_mut().find(|f| f.0 == "installs") {
            Some((_, Json::Obj(installs))) => installs,
            _ => unreachable!(),
        }
    }

    /// Record the installed binaries. An overwritten package loses an
    /// unselected binary only if the new package no longer provides it.
    fn record(&mut self, key: &str, bins: &BTreeSet<String>, info: Json, replaced: &[String], available: &BTreeSet<String>) -> Vec<String> {
        let mut stale = Vec::new();
        for old in replaced {
            if let Some(old_bins) = self.v1.get_mut(old) {
                // The list is a file on disk: only ever remove from `bin/` itself.
                stale.extend(old_bins.difference(available).filter(|b| is_file_name(b)).cloned());
                old_bins.retain(|b| available.contains(b));
            }
        }
        // A binary taken over from another package (`--force`).
        for owned in self.v1.values_mut() {
            owned.retain(|b| !bins.contains(b));
        }
        self.v1.retain(|_, owned| !owned.is_empty());
        self.v1.entry(key.to_string()).or_default().extend(bins.iter().cloned());
        let v1 = self.v1.clone();
        let installs = self.installs();
        installs.retain(|(k, _)| k != key);
        installs.push((key.to_string(), info));
        installs.retain_mut(|(k, entry)| {
            let Some(owned) = v1.get(k) else { return false };
            if let Json::Obj(fields) = entry
                && let Some(f) = fields.iter_mut().find(|f| f.0 == "bins")
            {
                f.1 = Json::Arr(owned.iter().cloned().map(Json::Str).collect());
            }
            true
        });
        installs.sort_by(|a, b| a.0.cmp(&b.0));
        stale
    }

    fn v1_text(&self) -> String {
        let mut out = String::from("[v1]\n");
        for (key, bins) in &self.v1 {
            quote(key, &mut out);
            out.push_str(" = [");
            for (i, b) in bins.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                quote(b, &mut out);
            }
            out.push_str("]\n");
        }
        out
    }

    fn v2_text(&self) -> String {
        let mut out = String::new();
        self.v2.write(&mut out);
        out
    }
}

/// `(name, version, source)` of a package id as cargo prints it in its JSON
/// messages: `path+file:///dir#name@1.0.0`, `path+file:///dir/name#1.0.0`,
/// or (older cargo) `name 1.0.0 (path+file:///dir)`.
pub fn package_of(id: &str) -> Option<(String, String, String)> {
    if let Some((front, source)) = id.strip_suffix(')').and_then(|s| s.split_once(" (")) {
        let (name, version) = front.split_once(' ')?;
        return Some((name.into(), version.into(), source.into()));
    }
    let (source, fragment) = id.rsplit_once('#')?;
    let (name, version) = match fragment.split_once('@') {
        Some((n, v)) => (n, v),
        None => (source.trim_end_matches('/').rsplit('/').next()?, fragment),
    };
    (!name.is_empty() && !version.is_empty()).then(|| (name.into(), version.into(), source.into()))
}

/// A tracking key the way cargo shows a package: `name v1.0.0 (/dir)`.
fn shown(key: &str) -> String {
    match package_of(key) {
        Some((name, version, source)) => {
            let source = source.strip_prefix("path+file://").map_or(source.clone(), url_path);
            format!("{name} v{version} ({source})")
        }
        None => key.to_string(),
    }
}

/// The file path of the path part of a `file://` URL: `%20` is a space,
/// and on Windows `/C:/dir` is `C:\dir`.
fn url_path(path: &str) -> String {
    let mut bytes = Vec::with_capacity(path.len());
    let mut rest = path.as_bytes();
    while let Some((&b, tail)) = rest.split_first() {
        let hex = tail
            .get(..2)
            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
            .and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok());
        match hex {
            Some(decoded) if b == b'%' => {
                bytes.push(decoded);
                rest = &tail[2..];
            }
            _ => {
                bytes.push(b);
                rest = tail;
            }
        }
    }
    let path = String::from_utf8_lossy(&bytes).into_owned();
    match path.strip_prefix('/').filter(|p| cfg!(windows) && p.as_bytes().get(1) == Some(&b':')) {
        Some(drive) => drive.replace('/', "\\"),
        None => path,
    }
}

struct BuiltBinary {
    target: String,
    file: String,
    path: PathBuf,
}

/// The package ID and binaries of `manifest` among Cargo's JSON messages.
fn built_binaries(messages: &str, manifest: &Path) -> (Option<String>, Vec<BuiltBinary>) {
    let (mut id, mut bins) = (None, Vec::new());
    for line in messages.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Some(msg) = Json::parse(line) else { continue };
        let (Some(exe), Some(target)) = (msg.str("executable"), msg.get("target")) else { continue };
        let is_bin = target.get("kind").is_some_and(|k| k.strings().iter().any(|k| k == "bin"));
        let same = msg.str("manifest_path").and_then(|m| fs::canonicalize(m).ok()).is_some_and(|m| m == manifest);
        let exe = Path::new(exe);
        if let (true, true, Some(name), Some(file)) = (is_bin, same, target.str("name"), exe.file_name().and_then(|n| n.to_str())) {
            id = msg.str("package_id").map(str::to_string);
            bins.push(BuiltBinary { target: name.into(), file: file.into(), path: exe.into() });
        }
    }
    (id, bins)
}

/// All declared executables with the suffix Cargo actually built for this target.
fn executable_names(targets: &[serde_json::Value], built: &[BuiltBinary], manifest: &toml_edit::Document<String>) -> Result<BTreeSet<String>, String> {
    // Cargo metadata reports the target name even for a bin with a custom filename.
    let mut renamed = BTreeMap::new();
    if let Some(bins) = manifest.get("bin") {
        for bin in (0..).map_while(|i| bins.get(i)) {
            if let (Some(name), Some(file)) = (bin.get("name").and_then(|v| v.as_str()), bin.get("filename").and_then(|v| v.as_str())) {
                renamed.insert(name, file);
            }
        }
    }
    let mut suffixes = BTreeSet::new();
    for bin in built {
        let stem = renamed.get(bin.target.as_str()).copied().unwrap_or(&bin.target);
        let suffix = bin.file.strip_prefix(stem).ok_or_else(|| format!("cannot determine the executable suffix of {}", bin.file))?;
        suffixes.insert(suffix);
    }
    let mut names = BTreeSet::new();
    for target in targets {
        let Some(name) = target["name"].as_str() else { continue };
        let stem = match target["kind"][0].as_str() {
            Some("bin") => renamed.get(name).copied().unwrap_or(name),
            Some("example") if target["crate_types"][0] == "bin" => name,
            _ => continue,
        };
        names.extend(suffixes.iter().map(|suffix| format!("{stem}{suffix}")));
    }
    Ok(names)
}

fn rewrite(file: &mut File, text: &str) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    file.set_len(0)?;
    file.write_all(text.as_bytes())
}

/// Runs the install if `forge` does it itself; `None` hands it to cargo.
pub fn run(parsed: &CargoArgs) -> Option<i32> {
    let plan = Plan::new(&parsed.cargo)?.for_path(parsed.toolchain.as_deref())?;
    let root = plan.install_root()?;
    let build = CargoArgs {
        toolchain: parsed.toolchain.clone(),
        subcommand: Some("build".into()),
        cargo: plan.build.clone(),
        llvm: parsed.llvm,
        unwind: parsed.unwind,
        no_store: parsed.no_store,
        host_macros: parsed.host_macros,
        no_llvm_fallback: parsed.no_llvm_fallback,
        explain_misses: parsed.explain_misses,
        quiet: parsed.quiet,
        offline: parsed.offline,
        profile: plan.profile.clone(),
        targets: plan.target.iter().cloned().collect(),
        config_args: parsed.config_args.clone(),
        power: parsed.power.clone(),
        jobs: parsed.jobs.clone(),
        subcommand_at: 0,
        project: Some(plan.path.clone()),
        timings_log: parsed.timings_log.clone(),
    };
    let built = front::run_cargo(&build, Kind::Codegen, true);
    if built.code != 0 {
        return Some(built.code);
    }
    Some(match install(&plan, &root, &built.stdout, &built.rustc_version, parsed) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            101
        }
    })
}

fn install(plan: &Plan, root: &Path, messages: &str, rustc_version: &str, parsed: &CargoArgs) -> Result<(), String> {
    let quiet = parsed.quiet;
    let status = |what: &str, msg: &str| {
        if !quiet {
            eprintln!("{what:>12} {msg}");
        }
    };
    let manifest = fs::canonicalize(plan.path.join("Cargo.toml")).map_err(|e| format!("{}: {e}", plan.path.display()))?;
    let (id, bins) = built_binaries(messages, &manifest);
    let (name, version, source) = id.as_deref().and_then(package_of).ok_or("no binaries are available for install using the selected features")?;
    let key = format!("{name} {version} ({source})");
    let names: BTreeSet<String> = bins.iter().map(|b| b.file.clone()).collect();

    let dst = root.join("bin");
    fs::create_dir_all(&dst).map_err(|e| format!("failed to create `{}`: {e}", dst.display()))?;
    // cargo's lock on the install root: `.crates.toml`, held exclusively
    // and written in place.
    let open = |name: &str| OpenOptions::new().read(true).write(true).create(true).truncate(false).open(root.join(name)).map_err(|e| format!("{}: {e}", root.join(name).display()));
    let mut files = None;
    let mut tracking = None;
    if !plan.no_track {
        let (f1, f2) = (open(".crates.toml")?, open(".crates2.json")?);
        let lock = |file| LockedFile::exclusive(file).map_err(|e| format!("failed to lock `{}`: {e}", root.display()));
        let (mut f1, mut f2) = (lock(f1)?, lock(f2)?);
        let (mut t1, mut t2) = (String::new(), String::new());
        f1.read_to_string(&mut t1).and_then(|_| f2.read_to_string(&mut t2)).map_err(|e| format!("{}: {e}", root.display()))?;
        tracking = Some(Tracking::parse(&t1, &t2).ok_or_else(|| format!("cannot read the installed-package list in `{}`", root.display()))?);
        files = Some((f1, f2));
    }

    // Same package from the same source is always replaced; with `--force`,
    // a same-named package from another source is replaced only if it owns
    // one of the binaries being installed.
    let same_package = |k: &str| package_of(k).is_some_and(|(n, _, s)| n == name && s == source);
    let replaces_package = |k: &str, owned: &BTreeSet<String>| {
        same_package(k) || (plan.force && package_of(k).is_some_and(|(n, _, _)| n == name) && !owned.is_disjoint(&names))
    };
    let replaced: Vec<String> = tracking
        .as_ref()
        .map(|t| t.v1.iter().filter(|(k, owned)| replaces_package(k, owned)).map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    for bin in &names {
        if !dst.join(bin).exists() {
            continue;
        }
        match tracking.as_ref().and_then(|t| t.owner(bin)) {
            Some(owner) if same_package(owner) => {}
            _ if plan.force => {}
            Some(owner) => return Err(format!("binary `{bin}` already exists in destination as part of `{}`\nAdd --force to overwrite", shown(owner))),
            None => return Err(format!("binary `{bin}` already exists in destination\nAdd --force to overwrite")),
        }
    }
    let mut available = names.clone();
    if let Some(t) = &tracking
        && replaced.iter().any(|k| !t.v1[k].is_subset(&names))
    {
        // Build messages only name selected targets. Ask Cargo before
        // deciding that a previously installed target has disappeared.
        let tc = front::find_toolchain(parsed.toolchain.as_deref())?;
        let metadata = front::workspace_metadata(&tc, &plan.path.join("Cargo.toml"), &parsed.config_args.overrides)?;
        let targets = metadata["packages"].as_array().and_then(|pkgs| pkgs.iter().find(|p| p["id"].as_str() == id.as_deref()))
            .and_then(|p| p["targets"].as_array()).ok_or_else(|| format!("cargo metadata did not list targets for {key}"))?;
        let doc = front::read_manifest(&plan.path).ok_or_else(|| format!("cannot read {}", manifest.display()))?;
        available.extend(executable_names(targets, &bins, &doc)?);
    }
    for BuiltBinary { file: bin, path: exe, .. } in &bins {
        let to = dst.join(bin);
        status(if to.exists() { "Replacing" } else { "Installing" }, &to.display().to_string());
        // Through a temporary name: the binary may be running.
        let tmp = dst.join(format!(".forge-install-{}-{bin}", std::process::id()));
        let _ = fs::remove_file(&tmp);
        fs::copy(exe, &tmp).and_then(|_| fs::rename(&tmp, &to)).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("failed to copy `{}` to `{}`: {e}", exe.display(), to.display())
        })?;
    }
    if let (Some(mut tracking), Some((mut f1, mut f2))) = (tracking, files) {
        let list = |items: &BTreeSet<String>| Json::Arr(items.iter().cloned().map(Json::Str).collect());
        let target = plan.target.clone().or_else(|| rustc_version.lines().find_map(|l| l.strip_prefix("host: ")).map(str::to_string));
        let info = Json::Obj(vec![
            ("version_req".into(), Json::Null),
            ("bins".into(), list(&names)),
            ("features".into(), list(&plan.features)),
            ("all_features".into(), Json::Bool(plan.all_features)),
            ("no_default_features".into(), Json::Bool(plan.no_default_features)),
            ("profile".into(), Json::Str(plan.profile.clone())),
            ("target".into(), target.map_or(Json::Null, Json::Str)),
            ("rustc".into(), Json::Str(rustc_version.to_string())),
        ]);
        for stale in tracking.record(&key, &names, info, &replaced, &available) {
            let _ = fs::remove_file(dst.join(stale));
        }
        rewrite(&mut f1, &tracking.v1_text()).and_then(|_| rewrite(&mut f2, &tracking.v2_text())).map_err(|e| format!("failed to write the installed-package list in `{}`: {e}", root.display()))?;
    }
    let exes = names.iter().map(|b| format!("`{b}`")).collect::<Vec<_>>().join(", ");
    let exes = format!("(executable{} {exes})", if names.len() == 1 { "" } else { "s" });
    match replaced.first() {
        Some(old) => status("Replaced", &format!("package `{}` with `{}` {exes}", shown(old), shown(&key))),
        None => status("Installed", &format!("package `{}` {exes}", shown(&key))),
    }
    let on_path = std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d == dst));
    if !on_path && !quiet {
        eprintln!("warning: be sure to add `{}` to your PATH to be able to run the installed binaries", dst.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(s: &str) -> Option<Plan> {
        Plan::new(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn json_round_trips() {
        let text = r#"{"installs":{"a 1.0.0 (path+file:///x/a)":{"version_req":null,"bins":["a","b"],"n":-1.5e3,"ok":true,"s":"q\"\\\n\u00e9\ud83d\ude00"}},"other":[]}"#;
        let j = Json::parse(text).unwrap();
        assert_eq!(j.get("installs").unwrap().get("a 1.0.0 (path+file:///x/a)").unwrap().get("bins").unwrap().strings(), ["a", "b"]);
        let mut out = String::new();
        j.write(&mut out);
        assert_eq!(Json::parse(&out).unwrap(), j);
        assert!(out.contains("-1.5e3") && out.contains("é😀"));
        for bad in ["", "{", "[1,]", "{\"a\" 1}", "\"\\x\"", "1 2", "nul"] {
            assert_eq!(Json::parse(bad), None, "{bad}");
        }
        // Numbers and strings as JSON has them: what is read is written back as it is.
        for good in ["0", "-0", "7", "-12", "1.5", "1e9", "1E-9", "-2.5e+3"] {
            assert_eq!(Json::parse(good), Some(Json::Num(good.into())), "{good}");
        }
        for bad in ["-", "+1", "01", "1.", ".5", "1e", "1e+", "--1", "1.2.3", "\"a\u{1}b\"", "\"tab\there\"", "\"\\u+041\"", "{\"n\": -}"] {
            assert_eq!(Json::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn only_plain_path_installs_are_forge_s() {
        let p = plan("install --path app --root /r --target aarch64-apple-darwin -F a,b --features=c --bin x -j 4 -q --force").unwrap();
        assert_eq!(p.path, Path::new("app"));
        assert_eq!(p.root.as_deref(), Some(Path::new("/r")));
        assert_eq!(
            p.build.join(" ").replace(std::path::MAIN_SEPARATOR, "/"),
            "build --target=aarch64-apple-darwin --features=a,b --features=c --bin=x --jobs=4 -q --release --manifest-path=app/Cargo.toml --message-format=json-render-diagnostics"
        );
        assert!(p.force && !p.no_track && p.profile == "release");
        assert_eq!(p.features.iter().map(String::as_str).collect::<Vec<_>>(), ["a", "b", "c"]);
        let p = plan("install --path=. --debug --no-track").unwrap();
        assert_eq!(p.build.join(" ").replace(std::path::MAIN_SEPARATOR, "/"), "build --profile=dev --bins --manifest-path=./Cargo.toml --message-format=json-render-diagnostics");
        assert!(p.no_track);
        for flags in ["--bins --bin x", "--bin x --bins", "--bins --bins --bin x"] {
            let p = plan(&format!("install --path app {flags}")).unwrap();
            assert_eq!(p.build.iter().filter(|a| a.as_str() == "--bins").count(), 1);
            assert!(p.build.iter().any(|a| a == "--bin=x"));
        }
        assert_eq!(plan("install --path . --profile fast").unwrap().profile, "fast");
        // A following option is not the value of an option: cargo errors.
        for cargo_s in ["install --path . --root --force", "install --path . --root -q", "install --path --force"] {
            assert_eq!(plan(cargo_s), None, "{cargo_s}");
        }
        // The `=` form still names a path that starts with `-`.
        assert_eq!(plan("install --path . --root=--force").unwrap().root.as_deref(), Some(Path::new("--force")));
        assert_eq!(plan("install --path=-app").unwrap().path, Path::new("-app"));
        for cargo_s in [
            "install ripgrep",
            "install",
            "install --path . --locked",
            "install --path . --example ex",
            "install --git https://example.com/x",
            "install --path . extra",
            "install --path . --force=yes",
            "install --path . --path other",
            "install --path",
            "build --path .",
            "--config x=1 install --path .",
        ] {
            assert_eq!(plan(cargo_s), None, "{cargo_s}");
        }
    }

    #[test]
    fn package_ids() {
        let p = |s: &str| package_of(s).map(|(n, v, s)| format!("{n} {v} ({s})"));
        assert_eq!(p("path+file:///x/realworld#0.1.0").as_deref(), Some("realworld 0.1.0 (path+file:///x/realworld)"));
        assert_eq!(p("path+file:///x/dir#app@1.2.3").as_deref(), Some("app 1.2.3 (path+file:///x/dir)"));
        assert_eq!(p("app 1.2.3 (path+file:///x/dir)").as_deref(), Some("app 1.2.3 (path+file:///x/dir)"));
        assert_eq!(p("registry+https://github.com/rust-lang/crates.io-index#rg@14.0.0").as_deref(), Some("rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)"));
        assert_eq!(p("nonsense"), None);
        assert_eq!(shown("app 1.2.3 (path+file:///x/dir)"), "app v1.2.3 (/x/dir)");
        // As cargo shows it: the file path, not the URL's spelling of it.
        assert_eq!(shown("app 1.2.3 (path+file:///x/my%20dir%2525)"), "app v1.2.3 (/x/my dir%25)");
        assert_eq!(shown("app 1.2.3 (path+file:///x/100%zz%+1)"), "app v1.2.3 (/x/100%zz%+1)");
        let drive = shown("app 1.2.3 (path+file:///C:/my%20dir/app)");
        assert_eq!(drive, if cfg!(windows) { r"app v1.2.3 (C:\my dir\app)" } else { "app v1.2.3 (/C:/my dir/app)" });
    }

    #[test]
    fn a_partial_install_preserves_the_other_target_executable() {
        let tmp = crate::private_tmp::PrivateDir::new("partial-install").unwrap();
        let project = tmp.path().join("app");
        fs::create_dir_all(project.join("src/bin")).unwrap();
        fs::write(project.join("Cargo.toml"), "[package]\nname='app'\nversion='1.0.0'\nedition='2021'\n").unwrap();
        for name in ["alpha", "beta"] {
            fs::write(project.join(format!("src/bin/{name}.rs")), "fn main() {}").unwrap();
        }
        #[cfg(unix)]
        let project = {
            let link = tmp.path().join("linked");
            std::os::unix::fs::symlink(project, &link).unwrap();
            link
        };
        let manifest = project.join("Cargo.toml");
        let tc = front::find_toolchain(None).unwrap();
        let metadata = front::workspace_metadata(&tc, &manifest, &[]).unwrap();
        let id = &metadata["packages"][0]["id"];
        let message = |name: &str| {
            let exe = tmp.path().join(format!("{name}.efi"));
            fs::write(&exe, name).unwrap();
            serde_json::json!({"reason":"compiler-artifact", "package_id":id, "manifest_path":manifest,
                "target":{"kind":["bin"],"name":name}, "executable":exe}).to_string()
        };
        let root = tmp.path().join("installed");
        let args = ["install".into(), "--path".into(), project.to_str().unwrap().into()];
        let plan = Plan::new(&args).unwrap();
        let parsed = front::parse_cargo_args(&args);
        let (alpha, beta) = (message("alpha"), message("beta"));
        install(&plan, &root, &format!("{alpha}\n{beta}"), "", &parsed).unwrap();
        install(&plan, &root, &alpha, "", &parsed).unwrap();
        assert_eq!(fs::read_to_string(root.join("bin/beta.efi")).unwrap(), "beta");
        assert!(Tracking::read(&root).unwrap().owner("beta.efi").is_some());
    }

    #[test]
    fn an_upgrade_removes_binaries_dropped_by_the_new_version() {
        let tmp = crate::private_tmp::PrivateDir::new("upgrade-dropped-bin").unwrap();
        let project = tmp.path().join("app");
        fs::create_dir_all(project.join("src/bin")).unwrap();
        fs::write(project.join("Cargo.toml"), "[package]\nname='app'\nversion='1.0.0'\nedition='2021'\n").unwrap();
        fs::write(project.join("src/bin/old_bin.rs"), "fn main() {}").unwrap();
        let manifest = project.join("Cargo.toml");
        let tc = front::find_toolchain(None).unwrap();
        let msg = |name: &str| {
            let metadata = front::workspace_metadata(&tc, &manifest, &[]).unwrap();
            let id = &metadata["packages"][0]["id"];
            let exe = tmp.path().join(format!("{name}.efi"));
            fs::write(&exe, name).unwrap();
            serde_json::json!({"reason":"compiler-artifact", "package_id":id, "manifest_path":manifest,
                "target":{"kind":["bin"],"name":name}, "executable":exe}).to_string()
        };
        let root = tmp.path().join("installed");
        let args = ["install".into(), "--path".into(), project.to_str().unwrap().into()];
        let plan = Plan::new(&args).unwrap();
        let parsed = front::parse_cargo_args(&args);
        install(&plan, &root, &msg("old_bin"), "", &parsed).unwrap();

        fs::remove_file(project.join("src/bin/old_bin.rs")).unwrap();
        fs::write(project.join("Cargo.toml"), "[package]\nname='app'\nversion='2.0.0'\nedition='2021'\n").unwrap();
        fs::write(project.join("src/bin/new_bin.rs"), "fn main() {}").unwrap();
        install(&plan, &root, &msg("new_bin"), "", &parsed).unwrap();

        assert!(!root.join("bin/old_bin.efi").exists());
        assert_eq!(fs::read_to_string(root.join("bin/new_bin.efi")).unwrap(), "new_bin");
        let tracking = Tracking::read(&root).unwrap();
        assert_eq!(tracking.owner("old_bin.efi"), None);
        assert_eq!(tracking.v1.len(), 1);
    }

    #[test]
    fn force_install_from_another_source_keeps_unrelated_binaries() {
        let tmp = crate::private_tmp::PrivateDir::new("force-diff-source").unwrap();
        let project = tmp.path().join("foo");
        fs::create_dir_all(project.join("src/bin")).unwrap();
        fs::write(project.join("Cargo.toml"), "[package]\nname='foo'\nversion='1.0.0'\nedition='2021'\n").unwrap();
        fs::write(project.join("src/bin/foo.rs"), "fn main() {}").unwrap();
        let manifest = project.join("Cargo.toml");
        let tc = front::find_toolchain(None).unwrap();
        let metadata = front::workspace_metadata(&tc, &manifest, &[]).unwrap();
        let id = &metadata["packages"][0]["id"];
        let built_dir = tmp.path().join("built");
        fs::create_dir_all(&built_dir).unwrap();
        let exe_path = built_dir.join("foo");
        fs::write(&exe_path, "local-foo").unwrap();
        let msg = serde_json::json!({"reason":"compiler-artifact", "package_id":id, "manifest_path":manifest,
            "target":{"kind":["bin"],"name":"foo"}, "executable":exe_path}).to_string();

        let root = tmp.path().join("installed");
        fs::create_dir_all(root.join("bin")).unwrap();
        let registry_key = "foo 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)";
        fs::write(root.join("bin/foo-cli"), "registry-foo-cli").unwrap();
        fs::write(root.join(".crates.toml"), format!("[v1]\n\"{registry_key}\" = [\"foo-cli\"]\n")).unwrap();
        fs::write(root.join(".crates2.json"), format!(r#"{{"installs":{{"{registry_key}":{{"version_req":null,"bins":["foo-cli"],"profile":"release"}}}}}}"#)).unwrap();

        let args = ["install".into(), "--path".into(), project.to_str().unwrap().into(), "--force".into()];
        let plan = Plan::new(&args).unwrap();
        let parsed = front::parse_cargo_args(&args);
        install(&plan, &root, &msg, "", &parsed).unwrap();

        assert_eq!(fs::read_to_string(root.join("bin/foo-cli")).unwrap(), "registry-foo-cli");
        assert_eq!(fs::read_to_string(root.join("bin/foo")).unwrap(), "local-foo");
        let tracking = Tracking::read(&root).unwrap();
        assert_eq!(tracking.owner("foo-cli").map(String::as_str), Some(registry_key));
        assert!(tracking.owner("foo").is_some_and(|k| k != registry_key));
        assert_eq!(tracking.v1.len(), 2);
    }

    #[test]
    fn force_install_from_another_source_replaces_when_binary_overlaps() {
        let tmp = crate::private_tmp::PrivateDir::new("force-diff-source-overlap").unwrap();
        let project = tmp.path().join("foo");
        fs::create_dir_all(project.join("src/bin")).unwrap();
        fs::write(project.join("Cargo.toml"), "[package]\nname='foo'\nversion='1.0.0'\nedition='2021'\n").unwrap();
        fs::write(project.join("src/bin/foo.rs"), "fn main() {}").unwrap();
        fs::write(project.join("src/bin/extra.rs"), "fn main() {}").unwrap();
        let manifest = project.join("Cargo.toml");
        let tc = front::find_toolchain(None).unwrap();
        let metadata = front::workspace_metadata(&tc, &manifest, &[]).unwrap();
        let id = &metadata["packages"][0]["id"];
        let built_dir = tmp.path().join("built");
        fs::create_dir_all(&built_dir).unwrap();
        let exe_path = built_dir.join("foo");
        fs::write(&exe_path, "local-foo").unwrap();
        let msg = serde_json::json!({"reason":"compiler-artifact", "package_id":id, "manifest_path":manifest,
            "target":{"kind":["bin"],"name":"foo"}, "executable":exe_path}).to_string();

        let root = tmp.path().join("installed");
        fs::create_dir_all(root.join("bin")).unwrap();
        let registry_key = "foo 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)";
        fs::write(root.join("bin/foo"), "registry-foo").unwrap();
        fs::write(root.join("bin/foo-cli"), "registry-foo-cli").unwrap();
        fs::write(root.join("bin/extra"), "registry-extra").unwrap();
        fs::write(root.join(".crates.toml"), format!("[v1]\n\"{registry_key}\" = [\"extra\", \"foo\", \"foo-cli\"]\n")).unwrap();
        fs::write(
            root.join(".crates2.json"),
            format!(r#"{{"installs":{{"{registry_key}":{{"version_req":null,"bins":["extra","foo","foo-cli"],"profile":"release"}}}}}}"#),
        )
        .unwrap();

        let args = ["install".into(), "--path".into(), project.to_str().unwrap().into(), "--bin".into(), "foo".into(), "--force".into()];
        let plan = Plan::new(&args).unwrap();
        let parsed = front::parse_cargo_args(&args);
        install(&plan, &root, &msg, "", &parsed).unwrap();

        // `foo` is overwritten by the local package, `foo-cli` is dropped
        // because the local package doesn't declare it, and `extra` is kept
        // with its original owner because the local package still declares it.
        assert_eq!(fs::read_to_string(root.join("bin/foo")).unwrap(), "local-foo");
        assert!(!root.join("bin/foo-cli").exists());
        assert_eq!(fs::read_to_string(root.join("bin/extra")).unwrap(), "registry-extra");
        let tracking = Tracking::read(&root).unwrap();
        assert_eq!(tracking.owner("foo-cli"), None);
        assert_eq!(tracking.owner("extra").map(String::as_str), Some(registry_key));
        assert!(tracking.owner("foo").is_some_and(|k| k != registry_key));
        assert_eq!(tracking.v1.len(), 2);
    }

    #[test]
    fn installing_another_binary_keeps_the_first_one_tracked() {
        let key = "app 1.0.0 (path+file:///x/app)";
        let mut t = Tracking::parse("", "").unwrap();
        for bin in ["alpha", "beta"] {
            let bins = BTreeSet::from([bin.to_string()]);
            let info = Json::parse(&format!(r#"{{"bins":["{bin}"]}}"#)).unwrap();
            assert!(t.record(key, &bins, info, &[], &bins).is_empty());
        }
        assert_eq!(t.v1[key], BTreeSet::from(["alpha".into(), "beta".into()]));
        assert_eq!(t.v2.get("installs").unwrap().get(key).unwrap().get("bins").unwrap().strings(), ["alpha", "beta"]);
        // Updating just beta transfers it to the new version. Alpha still
        // belongs to the old version that installed it.
        let next = "app 2.0.0 (path+file:///x/app)";
        let available = t.v1[key].clone();
        let beta = BTreeSet::from(["beta".into()]);
        let info = Json::parse(r#"{"bins":["beta"]}"#).unwrap();
        assert!(t.record(next, &beta, info, &[key.into()], &available).is_empty());
        assert_eq!(t.v1[key], BTreeSet::from(["alpha".into()]));
        assert_eq!(t.v1[next], beta);
    }

    #[test]
    fn cargo_s_multiline_tracking_list_is_read() {
        // Cargo wraps a package's binary list over several lines once the
        // line is long: two binaries are enough.
        let v1 = "[v1]\n\"app 1.0.0 (path+file:///x/app)\" = [\n    \"app\",\n    \"app-extra\",\n]\n";
        let v2 = r#"{"installs":{"app 1.0.0 (path+file:///x/app)":{"version_req":null,"bins":["app","app-extra"],"profile":"release"}}}"#;
        let t = Tracking::parse(v1, v2).unwrap();
        assert_eq!(t.v1["app 1.0.0 (path+file:///x/app)"], BTreeSet::from(["app".into(), "app-extra".into()]));
        assert_eq!(t.owner("app-extra").map(String::as_str), Some("app 1.0.0 (path+file:///x/app)"));
        // Another table is still cargo's, not read here.
        assert_eq!(Tracking::parse("[v1]\n[v2]\n", ""), None);
    }

    #[test]
    fn tracking_is_cargo_s() {
        let v1 = "[v1]\n\"app 1.0.0 (path+file:///x/app)\" = [\"app\", \"old\"]\n\"rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)\" = [\"rg\"]\n";
        let v2 = r#"{"installs":{"app 1.0.0 (path+file:///x/app)":{"version_req":null,"bins":["app","old"],"profile":"release"},"rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)":{"version_req":null,"bins":["rg"],"profile":"release"}},"future":1}"#;
        let mut t = Tracking::parse(v1, v2).unwrap();
        assert_eq!(t.v1_text(), v1);
        assert_eq!(t.v2_text(), v2);
        assert_eq!(t.owner("rg").map(String::as_str), Some("rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)"));
        assert_eq!(t.owner("nope"), None);

        // A new version of `app`, which no longer has `old` and takes `rg` over.
        let bins: BTreeSet<String> = ["app".to_string(), "rg".to_string()].into();
        let info = Json::parse(r#"{"version_req":null,"bins":["app","rg"],"profile":"release"}"#).unwrap();
        let stale = t.record("app 2.0.0 (path+file:///x/app)", &bins, info, &["app 1.0.0 (path+file:///x/app)".to_string()], &bins);
        assert_eq!(stale, ["old"]);
        assert_eq!(t.v1_text(), "[v1]\n\"app 2.0.0 (path+file:///x/app)\" = [\"app\", \"rg\"]\n");
        assert_eq!(t.v2_text(), r#"{"installs":{"app 2.0.0 (path+file:///x/app)":{"version_req":null,"bins":["app","rg"],"profile":"release"}},"future":1}"#);

        // A hand-edited list cannot make forge delete outside `bin/`.
        let v1 = "[v1]
\"app 1.0.0 (path+file:///x/app)\" = [\"app\", \"../../x\", \"/etc/x\", \"a/b\", \"ok\"]
";
        let mut t = Tracking::parse(v1, "").unwrap();
        let bins: BTreeSet<String> = ["app".to_string()].into();
        let info = Json::parse(r#"{"bins":["app"]}"#).unwrap();
        assert_eq!(t.record("app 2.0.0 (path+file:///x/app)", &bins, info, &["app 1.0.0 (path+file:///x/app)".to_string()], &bins), ["ok"]);
        assert!(is_file_name("rg") && is_file_name("rg.exe"));
        for bad in ["", ".", "..", "../x", "a/b", "/x", "a/"] {
            assert!(!is_file_name(bad), "{bad}");
        }

        let empty = Tracking::parse("", "").unwrap();
        assert_eq!((empty.v1_text().as_str(), empty.v2_text().as_str()), ("[v1]\n", r#"{"installs":{}}"#));
        assert_eq!(Tracking::parse("[v1]\nkey = 1\n", ""), None);
        assert_eq!(Tracking::parse("[v2]\n", ""), None);
        assert_eq!(Tracking::parse("[v1]\n", "{}"), None);
    }
}
