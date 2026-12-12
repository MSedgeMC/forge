//! `forge size` (alias `forge bloat`): what takes the space in a binary,
//! by section, crate and function, and how that changed since a baseline.
//!
//! ```text
//! forge size [PATH] [--release] [--bin NAME] [--target T] [--crates] [--sections]
//!            [-n TOP] [--filter SUBSTR] [--diff BASELINE_OR_BIN] [--save-baseline FILE] [--json]
//! ```
//!
//! Without `PATH`, the project's binary is built (`forge build`) first.
//! ELF (32/64-bit), Mach-O (64-bit), PE/COFF and WebAssembly files are read
//! directly (see `binfmt`), and Rust symbols demangled (see `demangle`).

mod binfmt;
mod demangle;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

pub use binfmt::{Binary, SectionKind, parse};
pub use demangle::demangle;

/// What `forge size` measured, and what a baseline holds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Report {
    pub file: String,
    pub format: String,
    pub arch: String,
    pub file_size: u64,
    pub sections: Vec<Entry>,
    /// Code by crate (`[unknown]`: symbols that are not Rust's).
    pub crates: Vec<Entry>,
    /// Code by function, demangled; instances with the same name together.
    pub functions: Vec<Function>,
    pub note: Option<String>,
    /// A baseline whose function list was cut (`--json -n TOP`): how many
    /// functions the binary had. The other functions are not compared.
    pub functions_total: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Entry {
    pub name: String,
    pub size: u64,
    /// `code`, `data`... for sections; empty for crates.
    pub kind: String,
    /// The number of functions for crates; zero for sections.
    pub count: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Function {
    pub name: String,
    pub krate: String,
    pub size: u64,
    pub count: u64,
}

pub const UNKNOWN_CRATE: &str = "[unknown]";

impl Report {
    pub fn of(file: &str, bin: &Binary) -> Report {
        let sections = bin
            .sections
            .iter()
            .map(|s| Entry { name: s.name.clone(), size: s.size, kind: s.kind.name().into(), count: 0 })
            .collect();
        let mut funcs: HashMap<String, Function> = HashMap::new();
        for sym in &bin.symbols {
            if bin.sections.get(sym.section).is_none_or(|s| s.kind != SectionKind::Code) {
                continue;
            }
            let d = demangle(&sym.name);
            let f = funcs.entry(d.name.clone()).or_insert_with(|| Function {
                name: d.name,
                krate: d.krate.unwrap_or_else(|| UNKNOWN_CRATE.into()),
                size: 0,
                count: 0,
            });
            f.size = f.size.saturating_add(sym.size);
            f.count = f.count.saturating_add(1);
        }
        let mut functions: Vec<Function> = funcs.into_values().collect();
        sort_functions(&mut functions);
        let mut crates: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        for f in &functions {
            let c = crates.entry(f.krate.as_str()).or_default();
            c.0 = c.0.saturating_add(f.size);
            c.1 = c.1.saturating_add(f.count);
        }
        let mut crates: Vec<Entry> = crates
            .into_iter()
            .map(|(name, (size, count))| Entry { name: name.into(), size, kind: String::new(), count })
            .collect();
        crates.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.name.cmp(&b.name)));
        Report {
            file: file.to_string(),
            format: bin.format.clone(),
            arch: bin.arch.clone(),
            file_size: bin.file_size,
            sections,
            crates,
            functions,
            note: bin.note.clone(),
            functions_total: None,
        }
    }

    pub fn section_total(&self) -> u64 {
        sum_sizes(self.sections.iter().map(|s| s.size))
    }

    pub fn code_total(&self) -> u64 {
        sum_sizes(self.sections.iter().filter(|s| s.kind == "code").map(|s| s.size))
    }

    /// Keeps the functions (and crates) whose name contains `filter`.
    pub fn filtered(mut self, filter: &str, baseline: Option<&Report>) -> Report {
        let known = baseline.and_then(Report::listed_functions);
        self.functions.retain(|f| (f.name.contains(filter) || f.krate.contains(filter)) && known.as_ref().is_none_or(|names| names.contains(f.name.as_str())));
        let sizes: HashMap<&str, (u64, u64)> = self.functions.iter().fold(HashMap::new(), |mut m, f| {
            let e = m.entry(f.krate.as_str()).or_default();
            e.0 = e.0.saturating_add(f.size);
            e.1 = e.1.saturating_add(f.count);
            m
        });
        self.crates.retain_mut(|c| {
            // Even a truncated function list comes with complete crate totals.
            if c.name.contains(filter) {
                return true;
            }
            let Some(&(size, count)) = sizes.get(c.name.as_str()) else { return false };
            c.size = size;
            c.count = count;
            c.size > 0
        });
        self
    }

    fn listed_functions(&self) -> Option<HashSet<&str>> {
        self.functions_total.map(|_| self.functions.iter().map(|f| f.name.as_str()).collect())
    }

    /// Everything, every function included: what `--save-baseline` writes,
    /// so that `--diff` against the same binary finds no change.
    pub fn to_baseline_json(&self) -> Value {
        self.to_json(0)
    }

    /// `top`: how many functions to keep (0: all).
    pub fn to_json(&self, top: usize) -> Value {
        let take = if top == 0 { usize::MAX } else { top };
        json!({
            "file": self.file,
            "format": self.format,
            "arch": self.arch,
            "file_size": self.file_size,
            "section_total": self.section_total(),
            "code_total": self.code_total(),
            "note": self.note,
            "sections": self.sections.iter().map(|s| json!({"name": s.name, "size": s.size, "kind": s.kind})).collect::<Vec<_>>(),
            "crates": self.crates.iter().map(|c| json!({"name": c.name, "size": c.size, "functions": c.count})).collect::<Vec<_>>(),
            "functions": self.functions.iter().take(take).map(|f| json!({"name": f.name, "crate": f.krate, "size": f.size, "count": f.count})).collect::<Vec<_>>(),
            "functions_total": self.functions.len(),
        })
    }

    pub fn from_json(v: &Value) -> Result<Report, String> {
        let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
        let n = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).unwrap_or_default();
        let list = |k: &str| v.get(k).and_then(Value::as_array).ok_or_else(|| format!("baseline: no `{k}` list"));
        let mut functions: Vec<Function> = list("functions")?
            .iter()
            .map(|f| Function { name: s(f, "name"), krate: s(f, "crate"), size: n(f, "size"), count: n(f, "count").max(1) })
            .collect();
        sort_functions(&mut functions);
        let functions_total = v
            .get("functions_total")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > functions.len());
        Ok(Report {
            file: s(v, "file"),
            format: s(v, "format"),
            arch: s(v, "arch"),
            file_size: n(v, "file_size"),
            sections: list("sections")?.iter().map(|e| Entry { name: s(e, "name"), size: n(e, "size"), kind: s(e, "kind"), count: 0 }).collect(),
            crates: list("crates")?.iter().map(|e| Entry { name: s(e, "name"), size: n(e, "size"), kind: String::new(), count: n(e, "functions") }).collect(),
            functions,
            note: v.get("note").and_then(Value::as_str).map(str::to_string),
            functions_total,
        })
    }
}

/// A sum that stops at `u64::MAX` (sizes come from the file).
fn sum_sizes(sizes: impl Iterator<Item = u64>) -> u64 {
    sizes.fold(0u64, u64::saturating_add)
}

fn sort_functions(f: &mut [Function]) {
    f.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.name.cmp(&b.name)));
}

// ------------------------------------------------------------------ diff

#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    pub name: String,
    pub old: u64,
    pub new: u64,
}

impl Delta {
    /// `new - old`: exact for any two sizes.
    pub fn change(&self) -> i128 {
        i128::from(self.new) - i128::from(self.old)
    }
}

/// A byte delta in JSON: an integer (beyond `i64`, which no real file
/// reaches, a float).
fn delta_json(d: i128) -> Value {
    i64::try_from(d).map_or_else(|_| json!(d as f64), |d| json!(d))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Diff {
    pub file_size: Delta,
    pub sections: Vec<Delta>,
    pub crates: Vec<Delta>,
    pub functions: Vec<Delta>,
}

fn deltas<'a>(old: impl Iterator<Item = (&'a str, u64)>, new: impl Iterator<Item = (&'a str, u64)>) -> Vec<Delta> {
    let mut map: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for (k, v) in old {
        let e = map.entry(k).or_default();
        e.0 = e.0.saturating_add(v);
    }
    for (k, v) in new {
        let e = map.entry(k).or_default();
        e.1 = e.1.saturating_add(v);
    }
    let mut out: Vec<Delta> = map
        .into_iter()
        .filter(|(_, (o, n))| o != n)
        .map(|(k, (old, new))| Delta { name: k.to_string(), old, new })
        .collect();
    out.sort_by(|a, b| b.change().unsigned_abs().cmp(&a.change().unsigned_abs()).then_with(|| a.name.cmp(&b.name)));
    out
}

pub fn diff(old: &Report, new: &Report) -> Diff {
    // A baseline cut to its largest functions: only those are compared (any
    // other would look new).
    let known = old.listed_functions();
    let new_functions = new.functions.iter().filter(|f| known.as_ref().is_none_or(|k| k.contains(f.name.as_str())));
    Diff {
        file_size: Delta { name: "file".into(), old: old.file_size, new: new.file_size },
        sections: deltas(old.sections.iter().map(|s| (s.name.as_str(), s.size)), new.sections.iter().map(|s| (s.name.as_str(), s.size))),
        crates: deltas(old.crates.iter().map(|s| (s.name.as_str(), s.size)), new.crates.iter().map(|s| (s.name.as_str(), s.size))),
        functions: deltas(old.functions.iter().map(|s| (s.name.as_str(), s.size)), new_functions.map(|s| (s.name.as_str(), s.size))),
    }
}

impl Diff {
    pub fn to_json(&self, top: usize) -> Value {
        let take = if top == 0 { usize::MAX } else { top };
        let list = |d: &[Delta], n: usize| {
            d.iter().take(n).map(|d| json!({"name": d.name, "old": d.old, "new": d.new, "delta": delta_json(d.change())})).collect::<Vec<_>>()
        };
        json!({
            "file_size": {"old": self.file_size.old, "new": self.file_size.new, "delta": delta_json(self.file_size.change())},
            "sections": list(&self.sections, usize::MAX),
            "crates": list(&self.crates, usize::MAX),
            "functions": list(&self.functions, take),
        })
    }
}

// -------------------------------------------------------------- printing

/// `1.5 KiB`, `12.0 MiB`, `512 B`.
pub fn human(n: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1024.0;
    let mut u = 0;
    // The unit is picked before the value is rounded to the one decimal
    // printed, so a size just under a unit boundary would show the next
    // unit's "1024.0" (1048575 bytes read "1024.0 KiB"). Step up whenever
    // that is what the rounded text would be.
    while u + 1 < UNITS.len() && (v >= 1024.0 || format!("{v:.1}") == "1024.0") {
        v /= 1024.0;
        u += 1;
    }
    format!("{v:.1} {}", UNITS[u])
}

/// `+12.4 KiB`, `-48.2 KiB`, `0 B`.
pub fn signed_human(d: i128) -> String {
    let abs = u64::try_from(d.unsigned_abs()).unwrap_or(u64::MAX);
    match d.signum() {
        1 => format!("+{}", human(abs)),
        -1 => format!("-{}", human(abs)),
        _ => "0 B".into(),
    }
}

fn pct(part: u64, whole: u64) -> String {
    if whole == 0 { "-".into() } else { format!("{:.1}%", part as f64 * 100.0 / whole as f64) }
}

fn delta_pct(d: &Delta) -> String {
    match (d.old, d.new) {
        (0, _) => "new".into(),
        (_, 0) => "removed".into(),
        (o, _) => format!("{:+.1}%", d.change() as f64 * 100.0 / o as f64),
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

/// A row of a table: columns right-aligned to `widths`, the last one free.
fn row(out: &mut String, cells: &[&str], widths: &[usize]) {
    for (i, c) in cells.iter().enumerate() {
        if i + 1 == cells.len() {
            let _ = writeln!(out, "{c}");
        } else if i == 0 && widths[0] == 0 {
            let _ = write!(out, "{c}  ");
        } else {
            let _ = write!(out, "{c:>w$}  ", w = widths[i]);
        }
    }
}

pub struct View {
    pub sections: bool,
    pub crates: bool,
    pub functions: bool,
    pub top: usize,
}

pub fn render(r: &Report, view: &View) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}: {} {}, {}", r.file, r.format, r.arch, human(r.file_size));
    if let Some(note) = &r.note {
        let _ = writeln!(out, "note: {note}");
    }
    let total = r.section_total();
    let code = r.code_total();
    if view.sections {
        let _ = writeln!(out, "\n{:>10}  {:>6}  {:<7} Section", "Size", "%", "Kind");
        for s in &r.sections {
            let _ = writeln!(out, "{:>10}  {:>6}  {:<7} {}", human(s.size), pct(s.size, total), s.kind, s.name);
        }
        let _ = writeln!(out, "{:>10}  {:>6}  {:<7} (all sections)", human(total), "100%", "");
    }
    if view.crates {
        let attributed = sum_sizes(r.crates.iter().map(|c| c.size));
        let _ = writeln!(out, "\n{:>10}  {:>6}  {:>6}  Crate  ({} of code in named functions)", "Size", "%code", "Fns", pct(attributed, code));
        let shown = if view.top == 0 { r.crates.len() } else { view.top };
        for c in r.crates.iter().take(shown) {
            row(&mut out, &[&human(c.size), &pct(c.size, code), &c.count.to_string(), &c.name], &[10, 6, 6]);
        }
        if r.crates.len() > shown {
            let rest = sum_sizes(r.crates[shown..].iter().map(|c| c.size));
            let _ = writeln!(out, "{:>10}  {:>6}  {:>6}  ({} more crates)", human(rest), pct(rest, code), "", r.crates.len() - shown);
        }
    }
    if view.functions {
        let _ = writeln!(out, "\n{:>10}  {:>6}  Crate                Function", "Size", "%code");
        let shown = if view.top == 0 { r.functions.len() } else { view.top };
        for f in r.functions.iter().take(shown) {
            let name = if f.count > 1 { format!("{} (×{})", f.name, f.count) } else { f.name.clone() };
            let _ = writeln!(out, "{:>10}  {:>6}  {:<20} {}", human(f.size), pct(f.size, code), truncate(&f.krate, 20), truncate(&name, 120));
        }
        if r.functions.len() > shown {
            let rest = sum_sizes(r.functions[shown..].iter().map(|f| f.size));
            let _ = writeln!(out, "{:>10}  {:>6}  ({} more functions)", human(rest), pct(rest, code), r.functions.len() - shown);
        }
    }
    out
}

pub fn render_diff(old: &Report, new: &Report, d: &Diff, view: &View) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{} → {}", if old.file.is_empty() { "baseline" } else { &old.file }, new.file);
    let _ = writeln!(
        out,
        "file size: {} → {} ({}, {})",
        human(d.file_size.old),
        human(d.file_size.new),
        signed_human(d.file_size.change()),
        delta_pct(&d.file_size)
    );
    let table = |out: &mut String, title: &str, list: &[Delta], top: usize| {
        let _ = writeln!(out, "\n{:>11}  {:>8}  {:>10}  {:>10}  {title}", "Delta", "%", "Old", "New");
        if list.is_empty() {
            let _ = writeln!(out, "{:>11}", "(no change)");
        }
        let shown = if top == 0 { list.len() } else { top };
        for x in list.iter().take(shown) {
            let _ = writeln!(
                out,
                "{:>11}  {:>8}  {:>10}  {:>10}  {}",
                signed_human(x.change()),
                delta_pct(x),
                human(x.old),
                human(x.new),
                truncate(&x.name, 120)
            );
        }
        if list.len() > shown {
            let rest: i128 = list[shown..].iter().map(Delta::change).sum();
            let _ = writeln!(out, "{:>11}  ({} more)", signed_human(rest), list.len() - shown);
        }
    };
    if view.sections {
        table(&mut out, "Section", &d.sections, 0);
    }
    if view.crates {
        table(&mut out, "Crate", &d.crates, view.top);
    }
    if view.functions {
        table(&mut out, "Function", &d.functions, view.top);
    }
    out
}

// ------------------------------------------------------------------- CLI

#[derive(Debug, Default, PartialEq)]
struct Opts {
    toolchain: Option<String>,
    path: Option<String>,
    release: bool,
    bin: Option<String>,
    target: Option<String>,
    crates: bool,
    sections: bool,
    top: usize,
    filter: Option<String>,
    diff: Option<String>,
    save_baseline: Option<String>,
    json: bool,
    /// Passed to the build as they are.
    cargo: Vec<String>,
}

fn parse_opts_with(toolchain: Option<&str>, args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { toolchain: toolchain.map(str::to_string), top: 20, ..Opts::default() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| -> Result<String, String> {
            match a.split_once('=') {
                Some((_, v)) => Ok(v.to_string()),
                None => it.next().cloned().ok_or_else(|| format!("{name} needs a value")),
            }
        };
        let key = a.split_once('=').map_or(a.as_str(), |(k, _)| k);
        if a.contains("=") && matches!(key, "--release" | "-r" | "--crates" | "--sections" | "--json") {
            return Err(format!("{key} does not take a value"));
        }
        match key {
            "--release" | "-r" => o.release = true,
            "--bin" => o.bin = Some(value("--bin")?),
            "--target" => o.target = Some(value("--target")?),
            "--crates" => o.crates = true,
            "--sections" => o.sections = true,
            "-n" | "--top" => o.top = value(key)?.parse().map_err(|_| format!("{key} needs a number"))?,
            "--filter" => o.filter = Some(value("--filter")?),
            "--diff" => o.diff = Some(value("--diff")?),
            "--save-baseline" => o.save_baseline = Some(value("--save-baseline")?),
            "--json" => o.json = true,
            "--profile" | "--features" | "-F" | "--manifest-path" | "-p" | "--package" => {
                let v = value(key)?;
                o.cargo.push(format!("{key}={v}"));
            }
            "--all-features" | "--no-default-features" | "--locked" | "--offline" | "--frozen" => o.cargo.push(a.clone()),
            _ if a.starts_with('-') => return Err(format!("unknown option {a}")),
            _ if o.toolchain.is_none()
                && o.path.is_none()
                && o.cargo.is_empty()
                && a.len() > 1
                && a.starts_with('+')
                && !Path::new(a).exists() =>
            {
                o.toolchain = Some(a.clone());
            }
            _ if o.path.is_none() => o.path = Some(a.clone()),
            _ => return Err(format!("unexpected argument {a}")),
        }
    }
    Ok(o)
}

#[cfg(test)]
fn parse_opts(args: &[String]) -> Result<Opts, String> {
    parse_opts_with(None, args)
}

/// A report of the binary at `path`.
pub fn analyze(path: &Path) -> Result<Report, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bin = parse(&data).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Report::of(&path.display().to_string(), &bin))
}

/// A baseline (`--save-baseline` / `--json` output) or another binary.
fn load_baseline(path: &str) -> Result<Report, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if data.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        let v: Value = serde_json::from_slice(&data).map_err(|e| format!("{path}: {e}"))?;
        Report::from_json(&v).map_err(|e| format!("{path}: {e}"))
    } else {
        let bin = parse(&data).map_err(|e| format!("{path}: {e}"))?;
        Ok(Report::of(path, &bin))
    }
}

/// The binaries among cargo's JSON messages: (target name, executable).
fn built_executables(messages: &str) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for line in messages.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Ok(msg) = serde_json::from_str::<Value>(line) else { continue };
        let Some(exe) = msg.get("executable").and_then(Value::as_str) else { continue };
        let target = msg.get("target");
        let is_bin = target
            .and_then(|t| t.get("kind"))
            .and_then(Value::as_array)
            .is_some_and(|k| k.iter().any(|k| k.as_str() == Some("bin")));
        let name = target.and_then(|t| t.get("name")).and_then(Value::as_str).unwrap_or_default();
        if is_bin {
            out.push((name.to_string(), PathBuf::from(exe)));
        }
    }
    out
}

/// Arguments passed to `forge build` for `o`.
fn build_args(o: &Opts) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(tc) = &o.toolchain {
        args.push(tc.clone());
    }
    args.push("build".into());
    args.push("--message-format=json-render-diagnostics".into());
    if o.release {
        args.push("--release".into());
    }
    if let Some(b) = &o.bin {
        args.push(format!("--bin={b}"));
    }
    if let Some(t) = &o.target {
        args.push(format!("--target={t}"));
    }
    args.extend(o.cargo.iter().cloned());
    args
}

/// Builds the project with `forge build` and returns its executable.
fn build(o: &Opts) -> Result<PathBuf, i32> {
    let parsed = crate::front::parse_cargo_args(&build_args(o));
    let run = crate::front::run_cargo(&parsed, crate::front::Kind::Codegen, true);
    if run.code != 0 {
        return Err(run.code);
    }
    let exes = built_executables(&run.stdout);
    let pick = match &o.bin {
        Some(b) => exes.iter().find(|(n, _)| n == b),
        None => {
            if exes.len() > 1 {
                let names: Vec<&str> = exes.iter().map(|(n, _)| n.as_str()).collect();
                eprintln!("forge size: several binaries ({}): measuring `{}` (choose with --bin)", names.join(", "), names[0]);
            }
            exes.first()
        }
    };
    match pick {
        Some((_, p)) => Ok(p.clone()),
        None => {
            eprintln!("forge size: the build made no executable (give a PATH, or --bin NAME)");
            Err(1)
        }
    }
}

pub fn cmd(args: &[String]) -> i32 {
    cmd_with_toolchain(None, args)
}

pub fn cmd_with_toolchain(toolchain: Option<&str>, args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "usage: forge size [PATH] [--release] [--bin NAME] [--target T] [--crates] [--sections]\n\
             \x20                 [-n TOP] [--filter SUBSTR] [--diff BASELINE_OR_BIN] [--save-baseline FILE] [--json]\n\n\
             Without PATH, builds the project's binary with `forge build` and measures it.\n\
             Reads ELF (32/64-bit), Mach-O (64-bit), PE/COFF and WebAssembly files.\n\
             \x20 --crates          code size by crate (instead of the largest functions)\n\
             \x20 --sections        sections only\n\
             \x20 -n TOP            rows of the function and crate tables (default 20; 0: all)\n\
             \x20 --filter SUBSTR   functions and crates whose name contains SUBSTR\n\
             \x20 --diff FILE       compare with a baseline (--save-baseline, --json) or another binary\n\
             \x20 --save-baseline F write every section, crate and function to F (JSON)\n\
             \x20 --json            machine-readable output"
        );
        return 0;
    }
    let o = match parse_opts_with(toolchain, args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("forge size: {e} (see forge size --help)");
            return 2;
        }
    };
    let path = match &o.path {
        Some(p) => PathBuf::from(p),
        None => match build(&o) {
            Ok(p) => p,
            Err(code) => return code,
        },
    };
    let report = match analyze(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("forge size: {e}");
            return 1;
        }
    };
    // The baseline to compare with is read before a new one is written:
    // `--diff F --save-baseline F` compares with the old F, then replaces it.
    let old = match o.diff.as_deref().map(load_baseline).transpose() {
        Ok(old) => old,
        Err(e) => {
            eprintln!("forge size: {e}");
            return 1;
        }
    };
    if let Some(file) = &o.save_baseline {
        let text = serde_json::to_string_pretty(&report.to_baseline_json()).unwrap_or_default();
        if let Err(e) = std::fs::write(file, text + "\n") {
            eprintln!("forge size: {file}: {e}");
            return 1;
        }
        if !o.json {
            eprintln!("forge size: baseline saved to {file}");
        }
    }
    let filter = |r: Report, baseline: Option<&Report>| match &o.filter {
        Some(f) => r.filtered(f, baseline),
        None => r,
    };
    let view = View { sections: o.sections || !o.crates, crates: o.crates, functions: !o.crates && !o.sections, top: o.top };
    let report = filter(report, old.as_ref());
    if let Some(old) = old {
        let old = filter(old, None);
        if let Some(n) = old.functions_total {
            eprintln!(
                "forge size: the baseline lists {} of its {n} functions (saved with --json -n): only those are compared (save one with --save-baseline)",
                old.functions.len()
            );
        }
        let d = diff(&old, &report);
        if o.json {
            println!("{}", serde_json::to_string_pretty(&d.to_json(o.top)).unwrap_or_default());
        } else {
            let view = View { crates: true, functions: !o.sections, ..view };
            print!("{}", render_diff(&old, &report, &d, &view));
        }
        return 0;
    }
    if o.json {
        println!("{}", serde_json::to_string_pretty(&report.to_json(o.top)).unwrap_or_default());
    } else {
        print!("{}", render(&report, &view));
    }
    0
}

#[cfg(test)]
mod tests;
