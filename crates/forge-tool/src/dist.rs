//! `forge dist`: release archives of a package for several targets, in one
//! command. `forge cross`: a cargo command for another target, named the
//! short way.
//!
//! ```text
//! forge dist --targets all-desktop        # five archives + SHA256SUMS in ./dist
//! forge dist --dry-run --json             # the plan, nothing is compiled
//! forge cross linux-x64 test              # forge test --target x86_64-unknown-linux-musl
//! ```
//!
//! Each target is an ordinary `forge build --target <TRIPLE>` of the package
//! with the selected profile (`--release` by default, `--profile <PROF>`
//! otherwise), with the same target directory and store keys as a build by
//! hand, so a target that is already built costs a fingerprint check. What
//! the build left is then copied, stripped and packed:
//!
//! * `<name>-<version>-<triple>.tar.gz`, or `.zip` for Windows: the binaries,
//!   and the package's `README*` and license files, in a directory of the
//!   archive's name;
//! * for WebAssembly, the bare `<bin>-<version>-<triple>.wasm`;
//! * `SHA256SUMS`, in the format `sha256sum -c` and `shasum -a 256 -c` read.
//!
//! What the manifest and the command line name is checked before anything is
//! built: the files of `include` are in the package, the names of the
//! artifacts are in the output directory, each build is for one planned
//! target. Artifacts are written under a fresh temporary name and renamed,
//! one run at a time in an output directory ([`OutLock`]).
//!
//! The archives are written here, without `tar` or `zip`: the same bytes on
//! every host, entries in a fixed order, no user or group, and one time
//! stamp (`SOURCE_DATE_EPOCH`, or [`DEFAULT_MTIME`]). Two runs over the same
//! binaries give the same checksums.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{Value, json};

use crate::front::{self, Toolchain};
use crate::private_tmp::{self, PrivateDir};
use crate::sha256;
use crate::store::human;
use crate::wrapper::{self, FORGE_TARGETS, HOST_TARGET};

const HELP: &str = "\
forge dist: build a package for several targets and pack the release archives

usage:
  forge dist [--targets <LIST>] [--bin <NAME>]... [--package <PKG>] [--out-dir <DIR>]
             [--profile <PROF>] [--version <VER>] [--format auto|tar.gz|zip|none]
             [--no-strip] [--checksums] [--dry-run] [--json] [-- <cargo args>]
  forge cross <TARGET> [build|check|test|run|...] [cargo args]

options:
  --targets <LIST>     targets, separated by commas: triples or the names below (also --target;
                       default: `targets` of [package.metadata.forge.dist], else the host)
  --bin <NAME>         pack this binary only (default: every binary of the package)
  -p, --package <PKG>  the workspace member to pack
  --manifest-path <PATH>  the package's Cargo.toml
  -o, --out-dir <DIR>  where the archives go (default: dist)
  --profile <PROF>     the profile to build (default: release)
  --version <VER>      the version in the archive names (default: the package's)
  --format <FMT>       auto: .zip for Windows, the bare .wasm for WebAssembly, else .tar.gz;
                       none: the bare binaries
  --no-strip           keep the symbols and debug info of the binaries
  --checksums          also write <artifact>.sha256 next to each artifact
                       (SHA256SUMS is always written; a .sha256 that is there
                       follows its artifact when it is replaced)
  -n, --dry-run        print the plan and compile nothing
  --json               print the plan or the result as JSON on stdout
  -- <cargo args>      for every `forge build`: --features, --locked, --llvm, ...
                       (not --target: --targets names what is built)

A value is never an option: `--out-dir --dry-run` is refused. `--flag=<value>`
passes a value that starts with `-`.

targets:
  macos-arm64, macos-x64, linux-x64 / linux-x64-musl (musl), linux-arm64 / linux-arm64-musl (musl),
  linux-x64-gnu, linux-arm64-gnu,
  windows / windows-x64 / windows-msvc (msvc), windows-gnu,
  wasm / wasm32 (wasm32-unknown-unknown), wasi / wasip1 (wasm32-wasip1),
  wasip2 (wasm32-wasip2, a component),
  macos / linux / linux-musl / linux-gnu (the host's architecture), host,
  all-desktop (macos-arm64, macos-x64, linux-x64, linux-arm64, windows-x64)

[package.metadata.forge.dist] (or [workspace.metadata.forge.dist]) in Cargo.toml:
  targets = [\"all-desktop\", \"wasi\"]   format = \"auto\"   out-dir = \"dist\"
  include = [\"CHANGELOG.md\"]          strip = true
  (include: files inside the package, each under its own name in the archives)
";

/// What the entries of an archive are dated when `SOURCE_DATE_EPOCH` is not
/// set: 2006-07-24, the date cargo gives the files of a `.crate`.
const DEFAULT_MTIME: u64 = 1_153_704_088;

const MACOS_ARM64: &str = "aarch64-apple-darwin";
const MACOS_X64: &str = "x86_64-apple-darwin";
const LINUX_ARM64_MUSL: &str = "aarch64-unknown-linux-musl";
const LINUX_X64_MUSL: &str = "x86_64-unknown-linux-musl";
const LINUX_ARM64_GNU: &str = "aarch64-unknown-linux-gnu";
const LINUX_X64_GNU: &str = "x86_64-unknown-linux-gnu";
const WASM: &str = "wasm32-unknown-unknown";
const WASI: &str = "wasm32-wasip1";
/// WASI 0.2: the output is a component, not a core module. `wasi` stays
/// the name of WASI 0.1, as in rustc's `wasm32-wasi` before it.
const WASIP2: &str = "wasm32-wasip2";

/// Short names of targets.
const ALIASES: &[(&str, &[&str])] = &[
    ("macos-arm64", &[MACOS_ARM64]),
    ("macos-x64", &[MACOS_X64]),
    ("linux-arm64", &[LINUX_ARM64_MUSL]),
    ("linux-arm64-musl", &[LINUX_ARM64_MUSL]),
    ("linux-x64", &[LINUX_X64_MUSL]),
    ("linux-x64-musl", &[LINUX_X64_MUSL]),
    ("linux-arm64-gnu", &[LINUX_ARM64_GNU]),
    ("linux-x64-gnu", &[LINUX_X64_GNU]),
    ("windows", &[wrapper::WINDOWS_MSVC]),
    ("windows-x64", &[wrapper::WINDOWS_MSVC]),
    ("windows-msvc", &[wrapper::WINDOWS_MSVC]),
    ("windows-gnu", &[wrapper::WINDOWS_GNU]),
    ("wasm", &[WASM]),
    ("wasm32", &[WASM]),
    ("wasi", &[WASI]),
    ("wasip1", &[WASI]),
    ("wasip2", &[WASIP2]),
    ("all-desktop", &[MACOS_ARM64, MACOS_X64, LINUX_X64_MUSL, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC]),
];

/// Short names without an architecture: the host's.
const HOST_ARCH_ALIASES: &[(&str, &str)] = &[
    ("macos", "apple-darwin"),
    ("linux", "unknown-linux-musl"),
    ("linux-musl", "unknown-linux-musl"),
    ("linux-gnu", "unknown-linux-gnu"),
];

/// What target names are resolved against.
struct Resolver<'a> {
    /// The host triple.
    host: &'a dyn Fn() -> String,
    /// Whether rustc has this triple.
    known: &'a dyn Fn(&str) -> bool,
}

/// The triples of one name: a short name, or a triple rustc has.
fn resolve_spec(spec: &str, resolver: &Resolver) -> Result<Vec<String>, String> {
    let name = spec.trim();
    let lower = name.to_ascii_lowercase();
    if let Some((_, triples)) = ALIASES.iter().find(|(alias, _)| *alias == lower) {
        return Ok(triples.iter().map(|t| t.to_string()).collect());
    }
    if lower == "host" {
        return Ok(vec![(resolver.host)()]);
    }
    if let Some((_, os)) = HOST_ARCH_ALIASES.iter().find(|(alias, _)| *alias == lower) {
        let host = (resolver.host)();
        // The architecture is the first component of the host's triple:
        // `aarch64`, `x86_64`, `i686`, `armv7`, `riscv64gc`...
        let arch = host.split('-').next().filter(|arch| !arch.is_empty()).unwrap_or("x86_64");
        return Ok(vec![format!("{arch}-{os}")]);
    }
    if !name.is_empty() && (resolver.known)(name) {
        return Ok(vec![name.to_string()]);
    }
    let mut names: Vec<&str> = ALIASES.iter().map(|a| a.0).chain(HOST_ARCH_ALIASES.iter().map(|a| a.0)).collect();
    names.push("host");
    Err(format!("unknown target `{name}`: expected a Rust target triple or one of {}", names.join(", ")))
}

/// A target to build, and the name it was asked by.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    /// What `--target` takes: a triple, or the path of a target
    /// specification.
    triple: String,
    /// What the target is called in file names: the triple, or the stem of
    /// a specification's file (cargo's name for it too).
    label: String,
    requested: String,
}

impl Target {
    /// The target for what the archive depends on (its format, the `.exe` of
    /// its binaries): what the target is, not what its file is called.
    fn kind(&self) -> String {
        target_kind(&self.triple, &self.label)
    }
}

/// The name of a target in file names. `specs/board.json` is `board`: a
/// path never goes into the name of an artifact.
fn target_label(triple: &str) -> String {
    if !triple.ends_with(".json") {
        return triple.to_string();
    }
    Path::new(triple).file_stem().map(|stem| stem.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The target for what the archive depends on: the triple itself, or for a
/// target specification what its file says (`llvm-target`, or `arch` and
/// `os`), since the name of the file says nothing. A specification that does
/// not say falls back to its label.
fn target_kind(triple: &str, label: &str) -> String {
    if !triple.ends_with(".json") {
        return triple.to_string();
    }
    let spec = fs::read_to_string(triple).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    spec.and_then(|spec| {
        spec.get("llvm-target").and_then(Value::as_str).map(str::to_string).or_else(|| {
            let arch = spec.get("arch").and_then(Value::as_str)?;
            let os = spec.get("os").and_then(Value::as_str)?;
            Some(format!("{arch}-unknown-{os}"))
        })
    })
    .unwrap_or_else(|| label.to_string())
}

/// The targets of lists like `macos-arm64,linux-x64`, each once, in the
/// order they were first named.
fn resolve_targets(specs: &[String], resolver: &Resolver) -> Result<Vec<Target>, String> {
    let mut targets: Vec<Target> = Vec::new();
    for spec in specs {
        // A target specification is a path, and a path can have a comma: a
        // value that names one is not a list.
        let whole = spec.trim();
        let one = whole.contains(',') && (whole.contains('/') || whole.ends_with(".json")) && resolve_spec(whole, resolver).is_ok();
        let names: Vec<&str> = if one { vec![whole] } else { spec.split(',').map(str::trim).filter(|s| !s.is_empty()).collect() };
        for name in names {
            for triple in resolve_spec(name, resolver)? {
                if !targets.iter().any(|t| t.triple == triple) {
                    targets.push(Target { label: target_label(&triple), triple, requested: name.to_string() });
                }
            }
        }
    }
    if targets.is_empty() {
        return Err("no target: --targets needs a list like macos-arm64,linux-x64".into());
    }
    Ok(targets)
}

// What follows reads the target itself: a triple, or for a specification
// what its file says. The name of the file says nothing.

fn is_windows(triple: &str) -> bool {
    triple.contains("-windows")
}

fn is_wasm(triple: &str) -> bool {
    triple.starts_with("wasm32") || triple.starts_with("wasm64")
}

/// What the target adds to the name of a binary.
fn exe_suffix(triple: &str) -> &'static str {
    if is_windows(triple) {
        ".exe"
    } else if is_wasm(triple) {
        ".wasm"
    } else if triple.ends_with("-uefi") {
        ".efi"
    } else {
        ""
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Auto,
    TarGz,
    Zip,
    /// The bare binaries.
    Raw,
}

impl Format {
    fn parse(name: &str) -> Option<Format> {
        Some(match name {
            "auto" => Format::Auto,
            "tar.gz" | "tgz" => Format::TarGz,
            "zip" => Format::Zip,
            "none" | "raw" => Format::Raw,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Format::Auto => "auto",
            Format::TarGz => "tar.gz",
            Format::Zip => "zip",
            Format::Raw => "none",
        }
    }

    /// What `auto` means for a target.
    fn for_target(self, triple: &str) -> Format {
        match self {
            Format::Auto if is_windows(triple) => Format::Zip,
            Format::Auto if is_wasm(triple) => Format::Raw,
            Format::Auto => Format::TarGz,
            format => format,
        }
    }
}

fn parse_format(name: &str) -> Result<Format, String> {
    Format::parse(name).ok_or_else(|| format!("unknown format `{name}`: expected auto, tar.gz, zip or none"))
}

/// The command line of `forge dist`.
#[derive(Debug, Default, PartialEq, Eq)]
struct Opts {
    /// `+toolchain`, for the builds too.
    toolchain: Option<String>,
    targets: Vec<String>,
    bins: Vec<String>,
    package: Option<String>,
    manifest_path: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    profile: Option<String>,
    version: Option<String>,
    format: Option<Format>,
    no_strip: bool,
    checksums: bool,
    dry_run: bool,
    json: bool,
    help: bool,
    /// After `--`: for every `forge build`.
    extra: Vec<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut opts = Opts::default();
    let mut args = args;
    if let Some(toolchain) = args.first().and_then(|a| a.strip_prefix('+')) {
        opts.toolchain = Some(toolchain.to_string());
        args = &args[1..];
    }
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            opts.extra = args[i..].to_vec();
            break;
        }
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
            _ => (arg, None),
        };
        let takes_value = matches!(
            flag,
            "--targets" | "--target" | "--bin" | "--package" | "-p" | "--manifest-path" | "--out-dir" | "-o" | "--profile" | "--version" | "--format"
        );
        let value = if !takes_value {
            if inline.is_some() {
                return Err(format!("{flag} takes no value"));
            }
            String::new()
        } else if let Some(value) = inline {
            value.to_string()
        } else {
            // `--out-dir --dry-run` forgot the directory: an option is never
            // taken for a value (`--flag=<value>` passes one that starts
            // with `-`).
            match args.get(i) {
                Some(next) if !next.starts_with('-') => {
                    i += 1;
                    next.clone()
                }
                Some(next) => return Err(format!("missing value for {flag}: `{next}` is an option")),
                None => return Err(format!("missing value for {flag}")),
            }
        };
        if takes_value && value.is_empty() {
            return Err(format!("empty value for {flag}"));
        }
        match flag {
            "--targets" | "--target" => opts.targets.push(value),
            "--bin" => opts.bins.push(value),
            "--package" | "-p" => opts.package = Some(value),
            "--manifest-path" => opts.manifest_path = Some(value.into()),
            "--out-dir" | "-o" => opts.out_dir = Some(value.into()),
            "--profile" => opts.profile = Some(value),
            "--version" => opts.version = Some(value),
            "--format" => opts.format = Some(parse_format(&value)?),
            "--release" | "-r" => opts.profile = Some("release".into()),
            "--no-strip" => opts.no_strip = true,
            "--checksums" => opts.checksums = true,
            "--dry-run" | "-n" => opts.dry_run = true,
            "--json" => opts.json = true,
            "--help" | "-h" => opts.help = true,
            _ => return Err(format!("unknown option `{arg}` (cargo's own options go after `--`)")),
        }
    }
    Ok(opts)
}

/// `[package.metadata.forge.dist]`.
#[derive(Debug, Default, PartialEq, Eq)]
struct Config {
    targets: Vec<String>,
    format: Option<Format>,
    /// From the package's directory.
    out_dir: Option<String>,
    /// More files for the archives, from the package's directory.
    include: Vec<String>,
    strip: Option<bool>,
}

/// The `forge.dist` table of a `metadata` table of Cargo.toml, as cargo
/// prints it. `None` without one.
fn parse_config(metadata: &Value) -> Result<Option<Config>, String> {
    let Some(table) = metadata.pointer("/forge/dist") else { return Ok(None) };
    let table = table.as_object().ok_or("metadata.forge.dist is not a table")?;
    // A list in one string, the way the command line takes it: only
    // `targets` has such a form. An include is a path, and a path can have
    // a comma (an array is how several are written).
    let strings = |key: &str, value: &Value, comma_list: bool| -> Result<Vec<String>, String> {
        let wrong = || format!("metadata.forge.dist: `{key}` is not a list of strings");
        match value {
            Value::String(list) if comma_list => Ok(list.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()),
            Value::String(one) => Ok(if one.is_empty() { Vec::new() } else { vec![one.clone()] }),
            Value::Array(items) => items.iter().map(|item| item.as_str().map(str::to_string).ok_or_else(wrong)).collect(),
            _ => Err(wrong()),
        }
    };
    let mut config = Config::default();
    for (key, value) in table {
        match key.as_str() {
            "targets" => config.targets = strings(key, value, true)?,
            "include" => config.include = strings(key, value, false)?,
            "format" => config.format = Some(parse_format(value.as_str().ok_or("metadata.forge.dist: `format` is not a string")?)?),
            "out-dir" => config.out_dir = Some(value.as_str().ok_or("metadata.forge.dist: `out-dir` is not a string")?.to_string()),
            "strip" => config.strip = Some(value.as_bool().ok_or("metadata.forge.dist: `strip` is not true or false")?),
            _ => return Err(format!("metadata.forge.dist: unknown key `{key}` (expected targets, format, out-dir, include or strip)")),
        }
    }
    Ok(Some(config))
}

/// The package to pack.
#[derive(Debug, Default)]
struct Project {
    name: String,
    version: String,
    manifest: PathBuf,
    /// Cargo's package ID when building the manifest alone selects other members.
    build_package: Option<String>,
    /// The package's directory.
    dir: PathBuf,
    workspace_root: PathBuf,
    bins: Vec<String>,
    /// Binary targets that declare non-empty `required-features` (skipped by
    /// cargo's default build when those features are not enabled).
    gated_bins: BTreeSet<String>,
    /// The file names of its `cdylib`s: what a WebAssembly library ships.
    cdylibs: Vec<String>,
    config: Config,
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// The strings of the list `key` of `value`.
fn strs<'a>(value: &'a Value, key: &str) -> impl Iterator<Item = &'a str> {
    value.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str)
}

fn bins_of(package: &Value) -> Vec<String> {
    let targets = package.get("targets").and_then(Value::as_array).into_iter().flatten();
    targets.filter(|t| strs(t, "kind").any(|k| k == "bin")).filter_map(|t| t.get("name")?.as_str()).map(str::to_string).collect()
}

/// The package of `cargo metadata --no-deps` to pack: the one that was
/// named, the one of the manifest cargo starts from, or the only member
/// with a binary.
fn select_package<'a>(metadata: &'a Value, manifest: Option<&Path>, package: Option<&str>) -> Result<&'a Value, String> {
    let packages: Vec<&Value> = metadata.get("packages").and_then(Value::as_array).into_iter().flatten().collect();
    let name = |p: &Value| p.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    let with_bins = || -> Vec<&'a Value> {
        let default: Vec<&str> = strs(metadata, "workspace_default_members").collect();
        let in_default = |p: &Value| default.is_empty() || p.get("id").and_then(Value::as_str).is_some_and(|id| default.contains(&id));
        packages.iter().copied().filter(|p| in_default(p) && !bins_of(p).is_empty()).collect()
    };
    if let Some(wanted) = package {
        return packages.iter().copied().find(|p| name(p) == wanted).ok_or_else(|| {
            let names: Vec<String> = packages.iter().map(|p| name(p)).collect();
            format!("no package `{wanted}` in this workspace (members: {})", names.join(", "))
        });
    }
    let of_manifest = manifest.and_then(|manifest| {
        packages.iter().copied().find(|p| p.get("manifest_path").and_then(Value::as_str).is_some_and(|m| same_file(Path::new(m), manifest)))
    });
    if let Some(package) = of_manifest {
        return Ok(package);
    }
    match with_bins().as_slice() {
        [package] => Ok(package),
        [] => Err("no package with a binary target here".into()),
        several => {
            let names: Vec<String> = several.iter().map(|p| name(p)).collect();
            Err(format!("several packages have binaries ({}): name one with --package", names.join(", ")))
        }
    }
}

impl Project {
    fn read(metadata: &Value, package: &Value) -> Result<Project, String> {
        let text = |key: &str| package.get(key).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("cargo metadata: a package without `{key}`"));
        let manifest = PathBuf::from(text("manifest_path")?);
        let dir = manifest.parent().unwrap_or(Path::new("")).to_path_buf();
        let targets: Vec<&Value> = package.get("targets").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default();
        let cdylibs = targets.iter().copied().filter(|t| strs(t, "kind").any(|k| k == "cdylib")).filter_map(|t| t.get("name")?.as_str()).map(|n| n.replace('-', "_")).collect();
        let gated_bins: BTreeSet<String> = targets
            .iter()
            .copied()
            .filter(|t| strs(t, "kind").any(|k| k == "bin"))
            .filter(|t| t.get("required-features").and_then(Value::as_array).is_some_and(|rf| !rf.is_empty()))
            .filter_map(|t| t.get("name")?.as_str().map(str::to_string))
            .collect();
        let own = parse_config(package.get("metadata").unwrap_or(&Value::Null))?;
        let config = match own {
            Some(config) => config,
            None => parse_config(metadata.get("metadata").unwrap_or(&Value::Null))?.unwrap_or_default(),
        };
        let workspace_root = metadata.get("workspace_root").and_then(Value::as_str).map_or_else(|| dir.clone(), PathBuf::from);
        let id = text("id")?;
        let build_package = (dir == workspace_root && !strs(metadata, "workspace_default_members").eq([id.as_str()])).then_some(id);
        Ok(Project {
            name: text("name")?,
            version: text("version")?,
            workspace_root,
            build_package,
            bins: bins_of(package),
            gated_bins,
            cdylibs,
            manifest,
            dir,
            config,
        })
    }
}

/// The files every archive gets besides the binaries: `README*` and the
/// license files of the package, or of the workspace when the package has
/// none.
fn find_docs(dir: &Path, workspace_root: &Path) -> Vec<Doc> {
    const GROUPS: &[&[&str]] = &[&["readme"], &["license", "licence", "copying"]];
    let files = |dir: &Path, prefixes: &[&str]| -> Vec<PathBuf> {
        let entries = fs::read_dir(dir).into_iter().flatten().flatten();
        let mut found: Vec<PathBuf> = entries
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                prefixes.iter().any(|p| name.starts_with(p)) && e.path().is_file()
            })
            .map(|e| e.path())
            .collect();
        found.sort();
        found
    };
    let mut docs = Vec::new();
    for group in GROUPS {
        let mut found = files(dir, group);
        if found.is_empty() && !same_file(dir, workspace_root) {
            found = files(workspace_root, group);
        }
        docs.extend(found.into_iter().map(|path| Doc { name: file_name(&path), path }));
    }
    docs
}

/// A file packed next to the binaries.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Doc {
    /// Its name in the archives.
    name: String,
    path: PathBuf,
}

/// Whether `name` can be a file of an archive, on every system that unpacks
/// it: one component, no separator of any system, and a name Windows can
/// make too (no `<>:"|?*`, no trailing dot or space, not a device name).
fn entry_name(name: &str) -> Result<(), String> {
    // Windows ignores the case of a name and the extension of a device name:
    // `con.txt` is `CON`, and `COM1.log` is `COM1`. It reads the superscript
    // digits as digits too.
    const DEVICES: [&str; 28] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6",
        "LPT7", "LPT8", "LPT9", "COM¹", "COM²", "COM³", "LPT¹", "LPT²", "LPT³",
    ];
    let stem = name.split('.').next().unwrap_or_default().trim_end_matches([' ', '.']);
    let wrong = name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['/', '\\'])
        || name.chars().any(char::is_control)
        || name.contains(['<', '>', ':', '"', '|', '?', '*'])
        || name.ends_with(['.', ' '])
        || DEVICES.iter().any(|d| d.eq_ignore_ascii_case(stem));
    if wrong { Err(format!("`{}` cannot be the name of a file in an archive", name.escape_debug())) } else { Ok(()) }
}

/// Whether `value` can be a part of the name of an artifact: nothing that
/// leads out of the output directory.
fn name_component(what: &str, value: &str) -> Result<(), String> {
    let wrong = value.is_empty() || value.contains("..") || value.contains(['/', '\\']) || value.chars().any(|c| c.is_whitespace() || c.is_control());
    if wrong { Err(format!("`{}` cannot be the {what} in a file name", value.escape_debug())) } else { Ok(()) }
}

/// A file of `include`: named from the package's directory, and inside it
/// once every symbolic link is followed. `root` is that directory, resolved.
fn include_doc(dir: &Path, root: &Path, include: &str) -> Result<Doc, String> {
    let refused = |why: &str| format!("metadata.forge.dist: include `{include}`: {why}");
    let drive = include.as_bytes().get(1) == Some(&b':') && include.as_bytes()[0].is_ascii_alphabetic();
    if include.is_empty() || drive || include.starts_with(['/', '\\']) || Path::new(include).is_absolute() {
        return Err(refused("not a path from the package's directory"));
    }
    if include.split(['/', '\\']).any(|part| part == "..") {
        return Err(refused("`..` leaves the package's directory"));
    }
    let path = dir.join(include);
    let real = path.canonicalize().ok().filter(|real| real.is_file()).ok_or_else(|| refused(&format!("no such file in {}", dir.display())))?;
    if !real.starts_with(root) {
        return Err(refused(&format!("a symbolic link leads out of the package, to {}", real.display())));
    }
    let name = file_name(&path);
    entry_name(&name).map_err(|why| refused(&why))?;
    // The file that was checked is the file that is packed.
    Ok(Doc { name, path: real })
}

/// What a product of the package is to cargo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bin,
    /// The `.wasm` of a library.
    Cdylib,
}

/// A file a target packs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Product {
    name: String,
    kind: Kind,
    /// True for feature-gated binaries included implicitly (when `--bin` was
    /// not passed): cargo skips them if their `required-features` are off.
    optional: bool,
}

/// One target of the plan.
#[derive(Debug)]
struct TargetPlan {
    triple: String,
    /// The target in file names.
    label: String,
    requested: String,
    /// Never [`Format::Auto`].
    format: Format,
    /// Forge has a backend for it (else LLVM compiles it).
    native: bool,
    /// The toolchain has no standard library for it.
    std_missing: bool,
    /// The arguments of `forge`.
    build: Vec<String>,
    /// What the build has to leave, and nothing else is packed.
    products: Vec<Product>,
    /// The names of the files to write in the output directory: one per
    /// product without an archive.
    outputs: Vec<String>,
}

#[derive(Debug)]
struct Plan {
    name: String,
    version: String,
    profile: String,
    manifest: PathBuf,
    out_dir: PathBuf,
    bins: Vec<String>,
    /// Packed next to the binaries.
    docs: Vec<Doc>,
    strip: bool,
    /// `--checksums`: one `.sha256` per artifact.
    sidecars: bool,
    mtime: u64,
    targets: Vec<TargetPlan>,
}

/// What a target has to pack: the binaries, or the `.wasm` of a library.
fn products(project: &Project, bins: &[String], target: &Target) -> Result<Vec<Product>, String> {
    let of = |names: &[String], kind: Kind, allow_optional: bool| -> Vec<Product> {
        let mut products: Vec<Product> = Vec::new();
        for name in names {
            if !products.iter().any(|p| p.name == *name) {
                let optional = allow_optional && kind == Kind::Bin && project.gated_bins.contains(name);
                products.push(Product { name: name.clone(), kind, optional });
            }
        }
        products
    };
    if let Some(missing) = bins.iter().find(|b| !project.bins.contains(b)) {
        return Err(format!("package `{}` has no binary `{missing}` (binaries: {})", project.name, project.bins.join(", ")));
    }
    if !bins.is_empty() {
        return Ok(of(bins, Kind::Bin, false));
    }
    if !project.bins.is_empty() {
        return Ok(of(&project.bins, Kind::Bin, true));
    }
    if is_wasm(&target.kind()) && !project.cdylibs.is_empty() {
        return Ok(of(&project.cdylibs, Kind::Cdylib, false));
    }
    Err(format!("package `{}` has no binary target to pack for {} (--package names another member of the workspace)", project.name, target.triple))
}

/// The arguments after `--`, for every build. Each build is for one target
/// of the plan: a `--target` among them that names anything else would
/// have cargo build other targets than the ones that are packed. One that
/// names the plan's own targets again is dropped.
fn forwarded(extra: &[String], targets: &[Target], resolver: &Resolver) -> Result<Vec<String>, String> {
    let mut kept = Vec::new();
    let mut args = extra.iter();
    while let Some(arg) = args.next() {
        let value = if arg == "--target" {
            Some(args.next().filter(|v| !v.starts_with('-')).ok_or("missing value for --target after `--`")?.as_str())
        } else {
            arg.strip_prefix("--target=")
        };
        let Some(value) = value else {
            kept.push(arg.clone());
            continue;
        };
        let named = resolve_targets(&[value.to_string()], resolver).map_err(|why| format!("--target after `--`: {why}"))?;
        let same = named.len() == targets.len() && named.iter().all(|n| targets.iter().any(|t| t.triple == n.triple));
        if !same {
            let planned: Vec<&str> = targets.iter().map(|t| t.triple.as_str()).collect();
            return Err(format!("`--target {value}` after `--` conflicts with the targets to build ({}): name the targets with --targets", planned.join(", ")));
        }
    }
    Ok(kept)
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl Plan {
    fn new(opts: &Opts, project: &Project, cwd: &Path, resolver: &Resolver, has_std: &dyn Fn(&str) -> bool) -> Result<Plan, String> {
        let config = &project.config;
        let specs = if !opts.targets.is_empty() {
            opts.targets.clone()
        } else if !config.targets.is_empty() {
            config.targets.clone()
        } else {
            vec![(resolver.host)()]
        };
        let targets = resolve_targets(&specs, resolver)?;
        let extra = forwarded(&opts.extra, &targets, resolver)?;
        let version = opts.version.clone().unwrap_or_else(|| project.version.clone());
        name_component("version", &version)?;
        name_component("package", &project.name)?;
        let profile = opts.profile.clone().unwrap_or_else(|| "release".into());
        let format = opts.format.or(config.format).unwrap_or(Format::Auto);
        let out_dir = match (&opts.out_dir, &config.out_dir) {
            (Some(dir), _) => cwd.join(dir),
            (None, Some(dir)) => project.dir.join(dir),
            (None, None) => cwd.join("dist"),
        };
        let mut docs = find_docs(&project.dir, &project.workspace_root);
        if !config.include.is_empty() {
            let root = project.dir.canonicalize().map_err(|e| format!("{}: {e}", project.dir.display()))?;
            for include in &config.include {
                let doc = include_doc(&project.dir, &root, include)?;
                // Names that differ by their case are one file where the
                // archive is unpacked on macOS or Windows.
                match docs.iter().find(|d| d.name.eq_ignore_ascii_case(&doc.name)) {
                    Some(there) if same_file(&there.path, &doc.path) => {}
                    Some(there) => return Err(format!("metadata.forge.dist: include `{include}`: the archives already have a file named `{}`", there.name)),
                    None => docs.push(doc),
                }
            }
        }
        let mut plan = Plan {
            name: project.name.clone(),
            version,
            profile,
            manifest: project.manifest.clone(),
            out_dir,
            bins: Vec::new(),
            docs,
            strip: !opts.no_strip && config.strip.unwrap_or(true),
            sidecars: opts.checksums,
            mtime: std::env::var("SOURCE_DATE_EPOCH").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_MTIME),
            targets: Vec::new(),
        };
        let mut written: BTreeMap<String, String> = BTreeMap::new();
        for target in targets {
            let kind = target.kind();
            let packed = products(project, &opts.bins, &target)?;
            let Target { triple, label, requested } = target;
            name_component("target", &label)?;
            for Product { name, .. } in &packed {
                name_component("binary", name)?;
                if !plan.bins.contains(name) {
                    plan.bins.push(name.clone());
                }
            }
            let format = format.for_target(&kind);
            let stem = |name: &str| format!("{name}-{}-{label}", plan.version);
            let outputs: Vec<String> = match format {
                Format::Raw => packed.iter().map(|p| stem(&p.name) + exe_suffix(&kind)).collect(),
                format => vec![format!("{}.{}", stem(&plan.name), format.name())],
            };
            for output in &outputs {
                entry_name(output)?;
                // Two targets of one name (two specifications `board.json`),
                // or a binary and a library: one would replace the other.
                if let Some(other) = written.insert(output.to_lowercase(), triple.clone()) {
                    return Err(format!("{other} and {triple} would both write `{output}`"));
                }
            }
            if format != Format::Raw {
                for product in &packed {
                    let file = format!("{}{}", product.name, exe_suffix(&kind));
                    if let Some(doc) = plan.docs.iter().find(|d| d.name.eq_ignore_ascii_case(&file)) {
                        return Err(format!("{}: `{}` is the name of a binary of the archive for {triple}: it cannot be packed next to it", doc.path.display(), doc.name));
                    }
                }
            }
            let mut build: Vec<String> = opts.toolchain.iter().map(|t| format!("+{t}")).collect();
            build.push("build".into());
            if plan.profile == "release" {
                build.push("--release".into());
            } else {
                build.extend(["--profile".into(), plan.profile.clone()]);
            }
            build.extend(["--target".into(), triple.clone(), "--manifest-path".into(), plan.manifest.display().to_string()]);
            if let Some(id) = &project.build_package {
                build.extend(["--package".into(), id.clone()]);
            }
            build.extend(opts.bins.iter().flat_map(|bin| ["--bin".to_string(), bin.clone()]));
            build.push("--message-format=json-render-diagnostics".into());
            build.extend(extra.iter().cloned());
            plan.targets.push(TargetPlan {
                native: wrapper::supported_target(&triple),
                std_missing: !has_std(&triple),
                triple,
                label,
                requested,
                format,
                build,
                products: packed,
                outputs,
            });
        }
        Ok(plan)
    }

    fn checksums(&self) -> PathBuf {
        self.out_dir.join("SHA256SUMS")
    }

    fn json(&self) -> Value {
        let targets: Vec<Value> = self.targets.iter().map(|t| {
            let artifacts: Vec<Value> = t.outputs.iter().map(|name| json!({ "name": name, "path": self.out_dir.join(name).display().to_string() })).collect();
            let mut command = vec!["forge".to_string()];
            command.extend(t.build.iter().cloned());
            json!({
                "target": t.triple,
                "requested": t.requested,
                "format": t.format.name(),
                "native": t.native,
                "build": command,
                "artifacts": artifacts,
            })
        }).collect();
        json!({
            "dry_run": true,
            "package": self.name,
            "version": self.version,
            "profile": self.profile,
            "manifest_path": self.manifest.display().to_string(),
            "out_dir": self.out_dir.display().to_string(),
            "bins": self.bins,
            "docs": self.docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            "strip": self.strip,
            "checksums": self.checksums().display().to_string(),
            "targets": targets,
        })
    }

    fn text(&self) -> String {
        let yes_no = |b: bool| if b { "yes" } else { "no" };
        let docs: Vec<&str> = self.docs.iter().map(|d| d.name.as_str()).collect();
        let mut s = format!("forge dist: plan for {} {} (profile {}); nothing is compiled\n", self.name, self.version, self.profile);
        s += &format!("  out dir:   {}\n", self.out_dir.display());
        s += &format!("  binaries:  {}\n", self.bins.join(", "));
        s += &format!("  docs:      {}\n", if docs.is_empty() { "none".into() } else { docs.join(", ") });
        s += &format!("  strip:     {}\n", yes_no(self.strip));
        s += &format!("  checksums: {}{}\n", self.checksums().display(), if self.sidecars { ", and one .sha256 per artifact" } else { "" });
        s += &format!("  targets:   {}\n", self.targets.len());
        for (i, t) in self.targets.iter().enumerate() {
            let asked = if t.requested == t.triple { String::new() } else { format!(" ({})", t.requested) };
            let backend = if t.native { "Forge backend" } else { "LLVM" };
            s += &format!("\n  {}. {}{asked}: {backend}\n", i + 1, t.triple);
            s += &format!("     build:   forge {}\n", t.build.join(" "));
            for name in &t.outputs {
                s += &format!("     package: {} ({})\n", self.out_dir.join(name).display(), t.format.name());
            }
            if wrapper::is_experimental_windows(&t.triple) && !t.native {
                s += &format!("     note:    {}\n", wrapper::WINDOWS_OPT_IN);
            }
            if t.std_missing {
                s += &format!("     note:    the toolchain has no standard library for it: rustup target add {}\n", t.triple);
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Archives
// ---------------------------------------------------------------------------

/// A file or a directory of an archive.
struct Entry {
    /// With `/` between the components, and none at the end.
    path: String,
    data: Vec<u8>,
    mode: u32,
    dir: bool,
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// The CRC-32 of gzip and zip.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |c, b| CRC_TABLE[((c ^ *b as u32) & 0xff) as usize] ^ (c >> 8))
}

fn deflate(data: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec(data, 9)
}

/// A ustar name is at most 100 bytes, after a prefix of at most 155 that
/// ends where a `/` was.
fn split_tar_path(path: &str) -> Option<(&str, &str)> {
    if path.len() <= 100 {
        return Some(("", path));
    }
    path.match_indices('/').map(|(i, _)| (&path[..i], &path[i + 1..])).find(|(prefix, name)| prefix.len() <= 155 && !name.is_empty() && name.len() <= 100)
}

/// The start of `text`, in at most `max` bytes.
fn cut(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// `<length> <key>=<value>\n` of a PAX header; the length counts itself.
fn pax_record(key: &str, value: &str) -> Vec<u8> {
    let body = format!(" {key}={value}\n");
    let mut len = body.len();
    loop {
        let total = body.len() + len.to_string().len();
        if total == len {
            return format!("{len}{body}").into_bytes();
        }
        len = total;
    }
}

/// The largest time a ustar header holds: its 12-byte time field is 11
/// octal digits (2242-03-16 12:56:31 UTC).
const USTAR_MAX_TIME: u64 = (1 << 33) - 1;

/// A ustar archive: no owner, one time stamp. A path ustar has no room for
/// (a file name over 100 bytes, or directories over 155), or a time past what
/// its octal field holds, is in a PAX extended header in front of its entry,
/// which GNU tar, bsdtar and the others read.
fn tar(entries: &[Entry], mtime: u64) -> Result<Vec<u8>, String> {
    /// `value` in octal, in all of the field but its last byte (a NUL).
    fn octal(field: &mut [u8], value: u64) -> Option<()> {
        let width = field.len() - 1;
        let digits = format!("{value:0width$o}");
        (digits.len() == width).then(|| field[..width].copy_from_slice(digits.as_bytes()))
    }
    /// A header and its data, on whole blocks. `None`: too large.
    fn member(out: &mut Vec<u8>, (prefix, name): (&str, &str), kind: u8, mode: u32, data: &[u8], mtime: u64) -> Option<()> {
        let mut header = [0u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        let fields = [(100..108, mode as u64), (108..116, 0), (116..124, 0), (124..136, data.len() as u64), (136..148, mtime)];
        for (range, value) in fields {
            octal(&mut header[range], value)?;
        }
        header[156] = kind;
        header[257..265].copy_from_slice(b"ustar\x0000");
        header[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
        // The checksum counts its own field as spaces.
        header[148..156].fill(b' ');
        let sum: u32 = header.iter().map(|b| *b as u32).sum();
        header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(512), 0);
        Some(())
    }
    // A time past the 11 octal digits of a header's field (SOURCE_DATE_EPOCH
    // is any u64) stays exact in a PAX record; the header keeps the largest
    // time it holds, as GNU tar writes it.
    let header_time = mtime.min(USTAR_MAX_TIME);
    let time_record = (header_time != mtime).then(|| pax_record("mtime", &mtime.to_string()));
    let mut out = Vec::new();
    for entry in entries {
        let path = if entry.dir { format!("{}/", entry.path) } else { entry.path.clone() };
        let too_large = || format!("{path}: too large for a tar archive");
        let split = split_tar_path(&path);
        let mut records = Vec::new();
        if split.is_none() {
            records.extend_from_slice(&pax_record("path", &path));
        }
        if let Some(record) = &time_record {
            records.extend_from_slice(record);
        }
        if !records.is_empty() {
            let base = entry.path.rsplit('/').next().unwrap_or_default();
            let name = format!("PaxHeaders/{}", cut(base, 100 - "PaxHeaders/".len()));
            member(&mut out, ("", &name), b'x', 0o644, &records, header_time).ok_or_else(too_large)?;
        }
        // The whole path, then what fits of it for a tar that does not read
        // PAX.
        let split = split.unwrap_or(("", cut(&path, 100)));
        member(&mut out, split, if entry.dir { b'5' } else { b'0' }, entry.mode, &entry.data, header_time).ok_or_else(too_large)?;
    }
    out.resize(out.len() + 1024, 0);
    Ok(out)
}

/// A gzip member, without a time stamp or the name of a system.
fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 2, 255];
    out.extend(deflate(data));
    out.extend(crc32(data).to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out
}

/// The year, month and day of a day counted from 1970-01-01.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + (month <= 2) as i64, month, day)
}

/// The first and last time stamp a zip entry holds (UTC): 1980-01-01
/// 00:00:00 and 2107-12-31 23:59:58, the ends of its seven bits of years from
/// 1980 and its seconds in twos.
const ZIP_FIRST: u64 = 315_532_800;
const ZIP_LAST: u64 = 4_354_819_198;

/// The time and date of a zip entry (UTC), which start in 1980 and end in
/// 2107: a time stamp outside is clamped to the range, as reproducible builds
/// clamp to what the format holds.
fn dos_time(epoch: u64) -> (u16, u16) {
    let epoch = epoch.clamp(ZIP_FIRST, ZIP_LAST);
    let (year, month, day) = civil_from_days((epoch / 86_400) as i64);
    let secs = epoch % 86_400;
    let time = (secs / 3600) << 11 | (secs % 3600 / 60) << 5 | (secs % 60 / 2);
    (time as u16, (((year - 1980) as u32) << 9 | month << 5 | day) as u16)
}

const NO_ZIP64: &str = "it would need ZIP64, which forge dist does not write: use --format tar.gz";

/// A size or an offset of a zip archive: under 0xFFFF_FFFF, which in a
/// 32-bit field says "see the ZIP64 record".
fn zip32(n: u64, what: &str) -> Result<u32, String> {
    u32::try_from(n).ok().filter(|n| *n != u32::MAX).ok_or_else(|| format!("{what}: 4 GiB or more is too large for a zip archive ({NO_ZIP64})"))
}

/// The number of entries of a zip archive: under 0xFFFF, for the same
/// reason.
fn zip_count(n: usize) -> Result<u16, String> {
    u16::try_from(n).ok().filter(|n| *n != u16::MAX).ok_or_else(|| format!("{n} files are too many for a zip archive, which has at most 65534 ({NO_ZIP64})"))
}

/// A zip archive: deflated entries, Unix modes, UTF-8 names. Within the
/// limits of the format without ZIP64, or an error.
fn zip(entries: &[Entry], mtime: u64) -> Result<Vec<u8>, String> {
    fn u16le(out: &mut Vec<u8>, values: &[u16]) {
        values.iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    fn u32le(out: &mut Vec<u8>, values: &[u32]) {
        values.iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    let small = |n: usize, what: &str| zip32(n as u64, what);
    let count = zip_count(entries.len())?;
    let (time, date) = dos_time(mtime);
    let (mut out, mut directory) = (Vec::new(), Vec::new());
    for entry in entries {
        let name = if entry.dir { format!("{}/", entry.path) } else { entry.path.clone() };
        let packed = deflate(&entry.data);
        // Stored when deflate does not help.
        let (method, body) = if packed.len() < entry.data.len() { (8, &packed) } else { (0, &entry.data) };
        let offset = small(out.len(), &name)?;
        let sizes = [crc32(&entry.data), small(body.len(), &name)?, small(entry.data.len(), &name)?];
        let name_len = u16::try_from(name.len()).map_err(|_| format!("{name}: this name is too long for a zip archive"))?;
        // Version 2.0, names in UTF-8.
        let common = [20, 0x0800, method, time, date];
        u32le(&mut out, &[0x0403_4b50]);
        u16le(&mut out, &common);
        u32le(&mut out, &sizes);
        u16le(&mut out, &[name_len, 0]);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(body);
        // Made on Unix: the high half of the attributes is the file's mode.
        let kind = if entry.dir { 0o040_000 } else { 0o100_000 };
        u32le(&mut directory, &[0x0201_4b50]);
        u16le(&mut directory, &[3 << 8 | 20]);
        u16le(&mut directory, &common);
        u32le(&mut directory, &sizes);
        u16le(&mut directory, &[name_len, 0, 0, 0, 0]);
        u32le(&mut directory, &[(kind | entry.mode) << 16 | (entry.dir as u32) << 4, offset]);
        directory.extend_from_slice(name.as_bytes());
    }
    let (start, size) = (small(out.len(), "the archive")?, small(directory.len(), "the archive")?);
    out.extend_from_slice(&directory);
    u32le(&mut out, &[0x0605_4b50]);
    u16le(&mut out, &[0, 0, count, count]);
    u32le(&mut out, &[size, start]);
    u16le(&mut out, &[0]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------

/// `<hash>  <name>`, the way `sha256sum` writes it (also ` *` for binary).
fn parse_sum_line(line: &str) -> Option<(&str, &str)> {
    let (hash, name) = line.split_once("  ").or_else(|| line.split_once(" *"))?;
    (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) && !name.is_empty()).then_some((hash, name))
}

/// Writes `data` under a temporary name first: no half-written artifact.
///
/// The temporary file is new (`O_EXCL`: never a file or a symbolic link
/// that was there) under a name nobody could have guessed, so nothing
/// planted in the directory is written through and two runs never share
/// one. The rename then replaces what has the artifact's name, a symbolic
/// link included, and not what it points to.
fn write_atomic(path: &Path, data: &[u8], executable: bool) -> Result<(), String> {
    let err = |e: io::Error| format!("{}: {e}", path.display());
    let mut taken = None;
    for _ in 0..64 {
        let tmp = path.with_file_name(format!(".forge-dist-{:032x}.tmp", private_tmp::random_u128()));
        let mut file = match fs::File::options().write(true).create_new(true).open(&tmp) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                taken = Some(e);
                continue;
            }
            Err(e) => return Err(err(e)),
        };
        let written = file.write_all(data);
        #[cfg(unix)]
        let written = written.and_then(|()| {
            use std::os::unix::fs::PermissionsExt;
            if executable { file.set_permissions(fs::Permissions::from_mode(0o755)) } else { Ok(()) }
        });
        #[cfg(not(unix))]
        let _ = executable;
        drop(file);
        return written.and_then(|()| fs::rename(&tmp, path)).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            err(e)
        });
    }
    Err(err(taken.unwrap_or_else(|| io::Error::other("no fresh temporary file"))))
}

/// The lock of an output directory: one `forge dist` at a time replaces
/// artifacts and rewrites `SHA256SUMS` there, so no run loses the lines of
/// another. Held through the file `.SHA256SUMS.lock`, which goes away with
/// the lock on Unix.
#[derive(Debug)]
struct OutLock {
    file: fs::File,
    /// Only Unix removes the file on drop.
    #[cfg(unix)]
    path: PathBuf,
}

impl OutLock {
    /// Waits for the lock.
    fn acquire(out_dir: &Path) -> Result<OutLock, String> {
        let path = out_dir.join(".SHA256SUMS.lock");
        let err = |e: io::Error| format!("{}: {e}", path.display());
        loop {
            if fs::symlink_metadata(&path).is_ok_and(|m| !m.is_file()) {
                return Err(format!("{}: not a file: remove it", path.display()));
            }
            let mut options = fs::File::options();
            options.read(true).write(true).create(true).truncate(false);
            // A symbolic link planted since the check is not followed.
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
            let file = options.open(&path).map_err(err)?;
            file.lock().map_err(err)?;
            // The run that had the lock removed the file: this lock is on a
            // file nobody else will open. Again, on the one that is there.
            if !Self::still_named(&file, &path) {
                continue;
            }
            return Ok(OutLock {
                file,
                #[cfg(unix)]
                path,
            });
        }
    }

    /// Is `file` the one at `path`? Only Unix removes the file on drop.
    #[cfg(unix)]
    fn still_named(file: &fs::File, path: &Path) -> bool {
        use std::os::unix::fs::MetadataExt;
        matches!((file.metadata(), fs::symlink_metadata(path)), (Ok(ours), Ok(there)) if ours.dev() == there.dev() && ours.ino() == there.ino())
    }

    #[cfg(not(unix))]
    fn still_named(_: &fs::File, _: &Path) -> bool {
        true
    }
}

impl Drop for OutLock {
    fn drop(&mut self) {
        // Removed while it is locked: whoever waits on it sees that the
        // name is free and takes a new file. Windows does not remove an
        // open file; the empty file stays.
        #[cfg(unix)]
        let _ = fs::remove_file(&self.path);
        let _ = self.file.unlock();
    }
}

/// `SHA256SUMS` of the output directory: the new artifacts, and the lines
/// of an earlier run whose files are still there (targets are often built
/// one machine at a time). Sorted by name. For the holder of the
/// directory's [`OutLock`].
fn write_checksums(out_dir: &Path, artifacts: &[(String, String)]) -> Result<PathBuf, String> {
    let path = out_dir.join("SHA256SUMS");
    let old = fs::read_to_string(&path).unwrap_or_default();
    let kept = old.lines().filter_map(parse_sum_line).filter(|(_, name)| !name.contains(['/', '\\']) && out_dir.join(name).is_file());
    let mut sums: BTreeMap<String, String> = kept.map(|(hash, name)| (name.to_string(), hash.to_string())).collect();
    sums.extend(artifacts.iter().cloned());
    let text: String = sums.iter().map(|(name, hash)| format!("{hash}  {name}\n")).collect();
    write_atomic(&path, text.as_bytes(), false).map(|()| path)
}

// ---------------------------------------------------------------------------
// Build and pack
// ---------------------------------------------------------------------------

/// The files of `products` among cargo's JSON messages, in their order.
///
/// A message counts when it is the package's (by its manifest: another
/// member or a dependency can have a target of the same name), of the
/// product's kind and of its name. A package with a binary and a `cdylib`
/// of one name leaves two `.wasm`: only the one that was planned is taken.
/// A product the build did not leave, or left twice (a build for more than
/// one target), is an error: nothing is packed by guessing.
fn built_products(messages: &str, manifest: &Path, products: &[Product], suffix: &str) -> Result<Vec<(usize, PathBuf)>, String> {
    let mut found: Vec<Vec<PathBuf>> = vec![Vec::new(); products.len()];
    for line in messages.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Ok(msg) = serde_json::from_str::<Value>(line) else { continue };
        let ours = msg.get("manifest_path").and_then(Value::as_str).is_some_and(|m| same_file(Path::new(m), manifest));
        let Some(target) = msg.get("target").filter(|_| ours) else { continue };
        let Some(name) = target.get("name").and_then(Value::as_str) else { continue };
        let kind = |wanted: &str| strs(target, "kind").any(|k| k == wanted);
        for (product, paths) in products.iter().zip(&mut found) {
            let path = match product.kind {
                Kind::Bin if kind("bin") && name == product.name => {
                    let file = format!("{name}{suffix}");
                    msg.get("executable").and_then(Value::as_str).or_else(|| strs(&msg, "filenames").find(|f| file_name(Path::new(f)) == file))
                }
                // cargo names a library with `-` or with `_`, by its version.
                Kind::Cdylib if kind("cdylib") && name.replace('-', "_") == product.name => strs(&msg, "filenames").find(|f| f.ends_with(".wasm")),
                _ => None,
            };
            if let Some(path) = path.map(PathBuf::from).filter(|path| !paths.contains(path)) {
                paths.push(path);
            }
        }
    }
    let mut built = Vec::new();
    for (i, (product, mut paths)) in products.iter().zip(found).enumerate() {
        let what = if product.kind == Kind::Bin { "binary" } else { "library" };
        match paths.len() {
            1 => built.extend(paths.pop().map(|path| (i, path))),
            0 if product.optional => {}
            0 => return Err(format!("the build left no {what} `{}` of the package", product.name)),
            _ => {
                let paths: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
                return Err(format!("the build left the {what} `{}` more than once ({})", product.name, paths.join(", ")));
            }
        }
    }
    if !products.is_empty() && built.is_empty() {
        return Err("the build left no binary or library of the package".into());
    }
    Ok(built)
}

/// Removes symbols and debug info from copies of the binaries.
struct Stripper {
    /// `llvm-strip` of the toolchain's `llvm-tools`, when it is installed.
    bundled: Option<PathBuf>,
    host: String,
    tmp: PrivateDir,
}

impl Stripper {
    fn new(tc: &Toolchain) -> Result<Stripper, String> {
        let name = format!("llvm-strip{}", std::env::consts::EXE_SUFFIX);
        let bundled = tc.sysroot().join("lib/rustlib").join(tc.host()).join("bin").join(name);
        let tmp = PrivateDir::new("dist").map_err(|e| format!("temporary directory: {e}"))?;
        Ok(Stripper { bundled: bundled.is_file().then_some(bundled), host: tc.host().to_string(), tmp })
    }

    /// The stripped bytes of `binary`, which stays as it is. `None` for a
    /// target with nothing to strip.
    fn strip(&self, binary: &Path, triple: &str) -> Option<Result<Vec<u8>, String>> {
        // MSVC keeps the symbols in a .pdb next to the executable.
        if triple.ends_with("-windows-msvc") {
            return None;
        }
        let mut tools: Vec<PathBuf> = self.bundled.iter().cloned().collect();
        tools.push("llvm-strip".into());
        // The system's strip only knows the system's own binaries.
        if triple == self.host || (triple.ends_with("-apple-darwin") && self.host.ends_with("-apple-darwin")) {
            tools.push("strip".into());
        }
        let out = self.tmp.path().join("stripped");
        let mut why = "llvm-strip not found (rustup component add llvm-tools)".to_string();
        for tool in tools {
            let _ = fs::remove_file(&out);
            match Command::new(&tool).arg("-o").arg(&out).arg(binary).stdin(Stdio::null()).output() {
                Ok(run) if run.status.success() => match fs::read(&out) {
                    Ok(bytes) => return Some(Ok(bytes)),
                    Err(e) => why = format!("{}: {e}", tool.display()),
                },
                Ok(run) => why = format!("{}: {}", tool.display(), String::from_utf8_lossy(&run.stderr).trim()),
                Err(_) => {}
            }
        }
        Some(Err(why))
    }
}

/// A file written in the output directory.
#[derive(Debug, Clone)]
struct Artifact {
    name: String,
    path: PathBuf,
    size: u64,
    sha256: String,
}

fn write_artifact(out_dir: &Path, name: &str, data: &[u8], executable: bool) -> Result<Artifact, String> {
    let path = out_dir.join(name);
    write_atomic(&path, data, executable)?;
    Ok(Artifact { name: name.to_string(), path, size: data.len() as u64, sha256: sha256::hex_of(data) })
}

/// A file for the output directory.
struct Packed {
    name: String,
    data: Vec<u8>,
    executable: bool,
}

/// Writes the artifacts of a target and their checksums, as one step among
/// the runs that share the output directory.
///
/// An artifact that replaces an older one takes its `<artifact>.sha256`
/// along: the file of an earlier `--checksums` is rewritten (or it would
/// name the bytes that are gone), with or without the option now.
fn publish(out_dir: &Path, packed: &[Packed], sidecars: bool) -> Result<Vec<Artifact>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let _lock = OutLock::acquire(out_dir)?;
    // Collect planned artifact names and previously published artifact names
    // (from SHA256SUMS) so a `.sha256` sidecar can never overwrite another
    // artifact whose name happens to end in `.sha256`.
    let existing_artifacts: BTreeSet<String> = fs::read_to_string(out_dir.join("SHA256SUMS"))
        .unwrap_or_default()
        .lines()
        .filter_map(parse_sum_line)
        .map(|(_, name)| name.to_lowercase())
        .collect();
    let planned_names: BTreeSet<String> = packed.iter().map(|f| f.name.to_lowercase()).collect();
    if sidecars {
        for file in packed {
            let sidecar_lower = format!("{}.sha256", file.name).to_lowercase();
            if planned_names.contains(&sidecar_lower) || existing_artifacts.contains(&sidecar_lower) {
                return Err(format!("checksum sidecar `{}.sha256` collides with an artifact in {}", file.name, out_dir.display()));
            }
        }
    }
    let mut artifacts: Vec<Artifact> = Vec::new();
    let mut failure = None;
    for file in packed {
        let written = write_artifact(out_dir, &file.name, &file.data, file.executable).and_then(|artifact| {
            // Listed even when its sidecar cannot be written.
            artifacts.push(artifact.clone());
            let sidecar_name = format!("{}.sha256", artifact.name);
            let sidecar_lower = sidecar_name.to_lowercase();
            let sidecar = out_dir.join(&sidecar_name);
            let is_other_artifact = planned_names.contains(&sidecar_lower) || existing_artifacts.contains(&sidecar_lower);
            if sidecars || (!is_other_artifact && fs::symlink_metadata(&sidecar).is_ok()) {
                write_atomic(&sidecar, format!("{}  {}\n", artifact.sha256, artifact.name).as_bytes(), false)?;
            }
            Ok(())
        });
        if let Err(why) = written {
            failure = Some(why);
            break;
        }
    }
    // What was written is listed, whatever came after it.
    if !artifacts.is_empty() {
        let sums: Vec<(String, String)> = artifacts.iter().map(|a| (a.name.clone(), a.sha256.clone())).collect();
        let listed = write_checksums(out_dir, &sums);
        failure = failure.or(listed.err());
    }
    failure.map_or(Ok(artifacts), Err)
}

/// The entries of an archive: its directory, the binaries by name, the
/// documents. Two files of one name (also by their case: one file on macOS
/// and Windows) would be one that hides the other.
fn archive_entries(root: &str, mut files: Vec<(String, Vec<u8>)>, docs: Vec<(String, Vec<u8>)>) -> Result<Vec<Entry>, String> {
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut entries = vec![Entry { path: root.to_string(), data: Vec::new(), mode: 0o755, dir: true }];
    let mut names = BTreeSet::new();
    let modes = files.into_iter().map(|file| (file, 0o755)).chain(docs.into_iter().map(|doc| (doc, 0o644)));
    for ((name, data), mode) in modes {
        entry_name(&name)?;
        if !names.insert(name.to_lowercase()) {
            return Err(format!("the archive would have two files named `{name}`"));
        }
        entries.push(Entry { path: format!("{root}/{name}"), data, mode, dir: false });
    }
    Ok(entries)
}

/// Builds one target; its artifacts, not written yet.
fn dist_target(plan: &Plan, target: &TargetPlan, forge: &Path, stripper: &Stripper) -> Result<Vec<Packed>, String> {
    let mut cmd = Command::new(forge);
    // cargo's messages come back on stdout; what it shows goes to stderr.
    cmd.args(&target.build).stdin(Stdio::inherit()).stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e}", forge.display()))?;
    let mut messages = String::new();
    let read = child.stdout.take().map(|mut out| out.read_to_string(&mut messages));
    let status = child.wait().map_err(|e| format!("cannot run {}: {e}", forge.display()))?;
    if !status.success() || read.is_some_and(|r| r.is_err()) {
        let code = status.code().map_or("a signal".to_string(), |c| format!("exit code {c}"));
        let hint = if target.std_missing { format!("; the toolchain has no standard library for it: rustup target add {}", target.triple) } else { String::new() };
        return Err(format!("build failed ({code}){hint}"));
    }
    let built = built_products(&messages, &plan.manifest, &target.products, exe_suffix(&target_kind(&target.triple, &target.label)))?;
    let mut files = Vec::new();
    for (i, path) in &built {
        let read = || fs::read(path).map_err(|e| format!("{}: {e}", path.display()));
        let data = match plan.strip.then(|| stripper.strip(path, &target.label)).flatten() {
            Some(Ok(stripped)) => stripped,
            Some(Err(why)) => {
                eprintln!("forge dist: {} is not stripped: {why}", file_name(path));
                read()?
            }
            None => read()?,
        };
        files.push((*i, file_name(path), data));
    }
    if target.format == Format::Raw {
        // One planned name per product, whatever the build called its file.
        // Index by product: a skipped feature-gated binary must not shift the names.
        let named = files.into_iter().map(|(i, _, data)| Packed { name: target.outputs[i].clone(), data, executable: true });
        return Ok(named.collect());
    }
    let name = &target.outputs[0];
    let root = name.strip_suffix(&format!(".{}", target.format.name())).unwrap_or(name);
    let mut docs = Vec::new();
    for doc in &plan.docs {
        docs.push((doc.name.clone(), fs::read(&doc.path).map_err(|e| format!("{}: {e}", doc.path.display()))?));
    }
    let files = files.into_iter().map(|(_, name, data)| (name, data)).collect();
    let entries = archive_entries(root, files, docs)?;
    let data = match target.format {
        Format::Zip => zip(&entries, plan.mtime)?,
        _ => gzip(&tar(&entries, plan.mtime)?),
    };
    Ok(vec![Packed { name: name.clone(), data, executable: false }])
}

/// What became of a target.
struct Outcome {
    secs: f64,
    result: Result<Vec<Artifact>, String>,
}

fn summary_table(plan: &Plan, outcomes: &[Outcome]) -> String {
    let mut rows = vec![["target", "artifact", "size", "sha256", "time", "status"].map(str::to_string)];
    for (target, outcome) in plan.targets.iter().zip(outcomes) {
        let time = format!("{:.1}s", outcome.secs);
        match &outcome.result {
            Ok(artifacts) => rows.extend(artifacts.iter().enumerate().map(|(i, a)| {
                let first = |text: &str| if i == 0 { text.to_string() } else { String::new() };
                [first(&target.triple), a.name.clone(), human(a.size), a.sha256[..12].to_string(), first(&time), "ok".to_string()]
            })),
            Err(why) => rows.push([target.triple.clone(), "-".into(), "-".into(), "-".into(), time, format!("FAILED: {why}")]),
        }
    }
    let width = |col: usize| rows.iter().map(|r| r[col].chars().count()).max().unwrap_or(0);
    let widths: Vec<usize> = (0..5).map(width).collect();
    let mut out = String::new();
    for row in &rows {
        let mut line = String::from(" ");
        for (col, cell) in row.iter().enumerate() {
            // Sizes and times line up on the right; the last column is free.
            match col {
                2 | 4 => line += &format!(" {cell:>w$} ", w = widths[col]),
                5 => line += &format!(" {cell}"),
                _ => line += &format!(" {cell:<w$} ", w = widths[col]),
            }
        }
        out += line.trim_end();
        out.push('\n');
    }
    out
}

fn result_json(plan: &Plan, outcomes: &[Outcome], checksums: Option<&Path>) -> Value {
    let targets: Vec<Value> = plan.targets.iter().zip(outcomes).map(|(target, outcome)| {
        let artifacts: Vec<Value> = outcome.result.iter().flatten().map(|a| {
            json!({ "name": a.name, "path": a.path.display().to_string(), "size": a.size, "sha256": a.sha256 })
        }).collect();
        json!({
            "target": target.triple,
            "requested": target.requested,
            "format": target.format.name(),
            "status": if outcome.result.is_ok() { "ok" } else { "failed" },
            "error": outcome.result.as_ref().err(),
            "build_secs": (outcome.secs * 1000.0).round() / 1000.0,
            "artifacts": artifacts,
        })
    }).collect();
    json!({
        "dry_run": false,
        "ok": outcomes.iter().all(|o| o.result.is_ok()),
        "package": plan.name,
        "version": plan.version,
        "profile": plan.profile,
        "out_dir": plan.out_dir.display().to_string(),
        "checksums": checksums.map(|p| p.display().to_string()),
        "targets": targets,
    })
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// The toolchain the builds use, asked once and only when it matters.
struct Host {
    toolchain: Option<String>,
    found: OnceCell<Result<Toolchain, String>>,
    targets: OnceCell<Option<String>>,
}

impl Host {
    fn new(toolchain: Option<String>) -> Host {
        Host { toolchain, found: OnceCell::new(), targets: OnceCell::new() }
    }

    fn toolchain(&self) -> Result<&Toolchain, String> {
        self.found.get_or_init(|| front::find_toolchain(self.toolchain.as_deref())).as_ref().map_err(String::clone)
    }

    fn triple(&self) -> String {
        let host = self.toolchain().map(|tc| tc.host().to_string()).unwrap_or_default();
        if host.is_empty() { HOST_TARGET.to_string() } else { host }
    }

    /// Whether `triple` is a target of rustc, or a target specification.
    fn known(&self, triple: &str) -> bool {
        if FORGE_TARGETS.contains(&triple) || wrapper::is_experimental_windows(triple) {
            return true;
        }
        if triple.ends_with(".json") {
            return Path::new(triple).is_file();
        }
        let list = self.targets.get_or_init(|| {
            let rustc = &self.toolchain().ok()?.rustc;
            let out = Command::new(rustc).args(["--print", "target-list"]).output().ok().filter(|o| o.status.success())?;
            String::from_utf8(out.stdout).ok()
        });
        match list {
            Some(list) => list.lines().any(|l| l == triple),
            // rustc cannot tell: cargo will.
            None => triple.contains('-') && triple.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        }
    }

    fn has_std(&self, triple: &str) -> bool {
        // A target specification, or a launcher outside of its toolchain:
        // nothing to say.
        triple.ends_with(".json")
            || std::env::var("FORGE_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0")
            || self.toolchain().map_or(true, |tc| {
                let rustlib = tc.sysroot().join("lib/rustlib");
                !rustlib.is_dir() || rustlib.join(triple).join("lib").is_dir()
            })
    }
}

/// Exit code 2: the command line or the manifest is wrong. 1: the work
/// failed.
struct Fail {
    code: i32,
    msg: String,
}

fn usage(msg: String) -> Fail {
    Fail { code: 2, msg }
}

fn failed(msg: String) -> Fail {
    Fail { code: 1, msg }
}

fn cargo_metadata(tc: &Toolchain, manifest: Option<&Path>) -> Result<Value, Fail> {
    let mut cmd = Command::new(tc.cargo());
    cmd.env("RUSTC", &tc.rustc).args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(manifest) = manifest {
        cmd.arg("--manifest-path").arg(manifest);
    }
    let out = cmd.output().map_err(|e| failed(format!("cannot run cargo metadata: {e}")))?;
    if !out.status.success() {
        return Err(usage(String::from_utf8_lossy(&out.stderr).trim().to_string()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| failed(format!("cargo metadata: {e}")))
}

/// The manifest cargo starts from in `dir`.
fn nearest_manifest(dir: &Path) -> Option<PathBuf> {
    dir.ancestors().map(|d| d.join("Cargo.toml")).find(|m| m.is_file())
}

fn run(args: &[String]) -> Result<i32, Fail> {
    let opts = parse_opts(args).map_err(usage)?;
    if opts.help {
        print!("{HELP}");
        return Ok(0);
    }
    let host = Host::new(opts.toolchain.clone());
    let tc = host.toolchain().map_err(failed)?;
    let cwd = std::env::current_dir().map_err(|e| failed(format!("current directory: {e}")))?;
    let metadata = cargo_metadata(tc, opts.manifest_path.as_deref())?;
    let manifest = opts.manifest_path.as_ref().map(|m| cwd.join(m)).or_else(|| nearest_manifest(&cwd));
    let package = select_package(&metadata, manifest.as_deref(), opts.package.as_deref()).map_err(usage)?;
    let project = Project::read(&metadata, package).map_err(usage)?;
    let resolver = Resolver { host: &|| host.triple(), known: &|triple| host.known(triple) };
    let plan = Plan::new(&opts, &project, &cwd, &resolver, &|triple| host.has_std(triple)).map_err(usage)?;
    if opts.dry_run {
        if opts.json {
            println!("{:#}", plan.json());
        } else {
            print!("{}", plan.text());
        }
        return Ok(0);
    }

    let forge = std::env::current_exe().unwrap_or_else(|_| "forge".into());
    let stripper = Stripper::new(tc).map_err(failed)?;
    let mut outcomes = Vec::new();
    for (i, target) in plan.targets.iter().enumerate() {
        eprintln!("forge dist: [{}/{}] {}: forge {}", i + 1, plan.targets.len(), target.triple, target.build.join(" "));
        let start = Instant::now();
        let result = dist_target(&plan, target, &forge, &stripper).and_then(|packed| publish(&plan.out_dir, &packed, plan.sidecars));
        if let Err(why) = &result {
            eprintln!("forge dist: {}: {why}", target.triple);
        }
        outcomes.push(Outcome { secs: start.elapsed().as_secs_f64(), result });
    }
    drop(stripper);

    // Each target that was packed has its lines in SHA256SUMS already.
    let checksums = outcomes.iter().any(|o| o.result.as_ref().is_ok_and(|artifacts| !artifacts.is_empty())).then(|| plan.checksums());
    let ok = outcomes.iter().all(|o| o.result.is_ok());
    if opts.json {
        println!("{:#}", result_json(&plan, &outcomes, checksums.as_deref()));
    } else {
        println!("forge dist: {} {} (profile {}) -> {}", plan.name, plan.version, plan.profile, plan.out_dir.display());
        print!("{}", summary_table(&plan, &outcomes));
        if let Some(path) = &checksums {
            println!("  checksums: {}", path.display());
        }
    }
    Ok(if ok { 0 } else { 1 })
}

fn report(command: &str, result: Result<i32, Fail>) -> i32 {
    result.unwrap_or_else(|fail| {
        eprintln!("forge {command}: {}", fail.msg);
        if fail.code == 2 {
            eprintln!("(forge {command} --help for the options and the names of the targets)");
        }
        fail.code
    })
}

/// `forge dist`. Returns the exit code.
pub fn dist_cmd(args: &[String]) -> i32 {
    report("dist", run(args))
}

/// What `forge cross` stands for: `forge <subcommand> --target <TRIPLE>`
/// when a target is named (the first argument, or `--target`), `build`
/// without a subcommand. `None`: no target, these are options of `dist`.
fn cross_args(args: &[String], resolver: &Resolver) -> Result<Option<Vec<String>>, String> {
    let (toolchain, args) = match args.split_first() {
        Some((first, rest)) if first.starts_with('+') => (Some(first.clone()), rest),
        _ => (None, args),
    };
    // After `--`: the program's own arguments.
    let (cargo, program) = args.split_at(args.iter().position(|a| a == "--").unwrap_or(args.len()));
    let mut specs = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    let mut rest = cargo.iter();
    // The first argument is the target, unless it is the subcommand of a
    // `--target` that follows: a target is what `--target` itself takes, a
    // list like `macos-arm64,linux-x64` too.
    let named = cargo.iter().any(|a| a == "--target" || a.starts_with("--target="));
    let is_target = |arg: &String| resolve_targets(std::slice::from_ref(arg), resolver).is_ok();
    if let Some(first) = cargo.first().filter(|a| !a.starts_with('-') && !(named && !is_target(a))) {
        specs.push(first.clone());
        rest.next();
    }
    while let Some(arg) = rest.next() {
        if arg == "--target" {
            specs.push(rest.next().filter(|value| !value.starts_with('-')).ok_or("missing value for --target")?.clone());
        } else if let Some(value) = arg.strip_prefix("--target=") {
            specs.push(value.to_string());
        } else {
            kept.push(arg.clone());
        }
    }
    if specs.is_empty() {
        return Ok(None);
    }
    let targets = resolve_targets(&specs, resolver)?;
    let mut out: Vec<String> = toolchain.into_iter().collect();
    let subcommand = kept.first().is_some_and(|a| !a.starts_with('-'));
    out.push(if subcommand { kept.remove(0) } else { "build".into() });
    out.extend(targets.into_iter().flat_map(|t| ["--target".to_string(), t.triple]));
    out.extend(kept);
    out.extend(program.iter().cloned());
    Ok(Some(out))
}

/// `forge cross`. Returns the exit code.
pub fn cross_cmd(args: &[String]) -> i32 {
    let host = Host::new(args.first().and_then(|a| a.strip_prefix('+')).map(str::to_string));
    let resolver = Resolver { host: &|| host.triple(), known: &|triple| host.known(triple) };
    match cross_args(args, &resolver) {
        Ok(Some(cargo)) => front::cargo(&cargo),
        Ok(None) => report("cross", run(args)),
        Err(why) => report("cross", Err(usage(format!("{why}\nusage: forge cross <TARGET> [build|check|test|run|...] [cargo args]")))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM_MAC: &str = "aarch64-apple-darwin";

    /// rustc's targets, for the tests: Forge's own.
    fn known(triple: &str) -> bool {
        FORGE_TARGETS.contains(&triple) || wrapper::is_experimental_windows(triple) || triple == "riscv64gc-unknown-linux-gnu"
    }

    fn on(host: &'static str, specs: &[&str]) -> Result<Vec<String>, String> {
        let resolver = Resolver { host: &move || host.to_string(), known: &known };
        let specs: Vec<String> = specs.iter().map(|s| s.to_string()).collect();
        resolve_targets(&specs, &resolver).map(|targets| targets.into_iter().map(|t| t.triple).collect())
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_alias_resolves() {
        let expected: &[(&str, &[&str])] = &[
            ("macos-arm64", &["aarch64-apple-darwin"]),
            ("macos-x64", &["x86_64-apple-darwin"]),
            ("linux-arm64", &["aarch64-unknown-linux-musl"]),
            ("linux-arm64-musl", &["aarch64-unknown-linux-musl"]),
            ("linux-x64", &["x86_64-unknown-linux-musl"]),
            ("linux-x64-musl", &["x86_64-unknown-linux-musl"]),
            ("linux-arm64-gnu", &["aarch64-unknown-linux-gnu"]),
            ("linux-x64-gnu", &["x86_64-unknown-linux-gnu"]),
            ("windows-x64", &["x86_64-pc-windows-msvc"]),
            ("windows-msvc", &["x86_64-pc-windows-msvc"]),
            ("windows", &["x86_64-pc-windows-msvc"]),
            ("windows-gnu", &["x86_64-pc-windows-gnu"]),
            ("wasm", &["wasm32-unknown-unknown"]),
            ("wasm32", &["wasm32-unknown-unknown"]),
            ("wasi", &["wasm32-wasip1"]),
            ("wasip1", &["wasm32-wasip1"]),
            ("wasip2", &["wasm32-wasip2"]),
            (
                "all-desktop",
                &["aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl", "x86_64-pc-windows-msvc"],
            ),
        ];
        for (alias, triples) in expected {
            assert_eq!(on(ARM_MAC, &[alias]).unwrap(), strings(triples), "{alias}");
            assert_eq!(on(ARM_MAC, &[&alias.to_uppercase()]).unwrap(), strings(triples), "{alias} in capitals");
        }
        // Each alias of the table above is in ALIASES, and the other way.
        assert_eq!(expected.len(), ALIASES.len());
    }

    #[test]
    fn the_help_names_every_target() {
        // A name resolve_spec takes and --help does not show is a name only
        // the source knows: `windows` is MSVC, not the GNU target a Windows
        // user with MinGW might expect.
        let named = |name: &str| HELP.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')).any(|word| word == name);
        for name in ALIASES.iter().map(|(alias, _)| *alias).chain(HOST_ARCH_ALIASES.iter().map(|(alias, _)| *alias)) {
            assert!(named(name), "`{name}` is a target name but not in --help");
        }
        assert!(named("host"));
    }

    #[test]
    fn aliases_without_an_architecture_take_the_host_s() {
        assert_eq!(on(ARM_MAC, &["host"]).unwrap(), [ARM_MAC]);
        assert_eq!(on(ARM_MAC, &["linux-musl"]).unwrap(), ["aarch64-unknown-linux-musl"]);
        assert_eq!(on(ARM_MAC, &["linux"]).unwrap(), ["aarch64-unknown-linux-musl"]);
        assert_eq!(on(ARM_MAC, &["linux-gnu"]).unwrap(), ["aarch64-unknown-linux-gnu"]);
        assert_eq!(on(ARM_MAC, &["macos"]).unwrap(), [ARM_MAC]);
        assert_eq!(on("x86_64-unknown-linux-gnu", &["linux-musl"]).unwrap(), ["x86_64-unknown-linux-musl"]);
        assert_eq!(on("x86_64-pc-windows-msvc", &["macos"]).unwrap(), ["x86_64-apple-darwin"]);
        // The host's architecture, whichever it is: not only the two with a
        // Forge backend.
        for host in ["i686-unknown-linux-gnu", "armv7-unknown-linux-gnueabihf", "powerpc64le-unknown-linux-gnu"] {
            let arch = host.split('-').next().unwrap();
            assert_eq!(on(host, &["linux"]).unwrap(), [format!("{arch}-unknown-linux-musl")], "{host}");
            assert_eq!(on(host, &["macos"]).unwrap(), [format!("{arch}-apple-darwin")], "{host}");
        }
    }

    #[test]
    fn triples_pass_and_unknown_names_do_not() {
        for triple in FORGE_TARGETS.iter().chain(&[wrapper::WINDOWS_GNU, wrapper::WINDOWS_MSVC, "riscv64gc-unknown-linux-gnu"]) {
            assert_eq!(on(ARM_MAC, &[triple]).unwrap(), [*triple]);
        }
        for wrong in ["linux-x86", "macos-arm", "x86_64-unknown-linux-glibc", "all", "AARCH64-APPLE-DARWIN"] {
            let err = on(ARM_MAC, &[wrong]).unwrap_err();
            assert!(err.contains(&format!("unknown target `{wrong}`")), "{err}");
            assert!(err.contains("linux-x64") && err.contains("all-desktop"), "{err}");
        }
        // One wrong name refuses the whole list.
        assert!(on(ARM_MAC, &["macos-arm64,nope"]).is_err());
        assert!(on(ARM_MAC, &[" , "]).unwrap_err().contains("no target"));
    }

    #[test]
    fn lists_keep_their_order_and_each_target_once() {
        let got = on(ARM_MAC, &["wasi, linux-x64", "all-desktop,x86_64-unknown-linux-musl", "macos-arm64"]).unwrap();
        assert_eq!(got, [WASI, LINUX_X64_MUSL, MACOS_ARM64, MACOS_X64, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC]);
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &known };
        let targets = resolve_targets(&strings(&["macos-arm64", "aarch64-apple-darwin", "wasm"]), &resolver).unwrap();
        assert_eq!(targets, [
            Target { triple: MACOS_ARM64.into(), label: MACOS_ARM64.into(), requested: "macos-arm64".into() },
            Target { triple: WASM.into(), label: WASM.into(), requested: "wasm".into() },
        ]);
    }

    #[test]
    fn a_target_specification_is_a_path_to_cargo_and_a_stem_in_file_names() {
        assert_eq!(target_label(LINUX_X64_MUSL), LINUX_X64_MUSL);
        assert_eq!(target_label("specs/board.json"), "board");
        assert_eq!(target_label("/abs/../specs/wasm32-board.json"), "wasm32-board");
        let dir = crate::store::test_dir("dist-spec");
        fs::create_dir_all(dir.join("a")).unwrap();
        fs::create_dir_all(dir.join("b")).unwrap();
        let spec = |name: &str| {
            fs::write(dir.join(name), "{}").unwrap();
            dir.join(name).display().to_string()
        };
        let (board, other, wasm, dots) = (spec("a/board.json"), spec("b/board.json"), spec("a/wasm32-board.json"), spec("a/...json"));
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &|triple| known(triple) || Path::new(triple).is_file() };
        let plan = |targets: &str| {
            let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
            Plan::new(&parse_opts(&strings(&["--targets", targets])).unwrap(), &project, Path::new("/work"), &resolver, &|_| true)
        };
        // The path is cargo's; the artifacts are named by the stem, in the
        // output directory.
        let custom = plan(&format!("{board},{wasm}")).unwrap();
        assert_eq!(custom.targets[0].build[2..4], ["--target".to_string(), board.clone()]);
        assert_eq!(custom.targets[0].outputs, ["demo-1.0.0-board.tar.gz"]);
        assert_eq!((custom.targets[1].format, custom.targets[1].outputs.clone()), (Format::Raw, strings(&["demo-1.0.0-wasm32-board.wasm"])));
        for target in &custom.targets {
            for output in &target.outputs {
                assert_eq!(custom.out_dir.join(output).parent(), Some(Path::new("/work/dist")), "{output}");
            }
        }
        // Two specifications of one stem would write one file.
        let err = plan(&format!("{board},{other}")).unwrap_err();
        assert!(err.contains("would both write `demo-1.0.0-board.tar.gz`"), "{err}");
        assert!(plan(&dots).unwrap_err().contains("cannot be the target in a file name"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_target_specification_is_read_for_the_archive_it_gets() {
        let dir = crate::store::test_dir("dist-spec-kind");
        fs::create_dir_all(&dir).unwrap();
        let spec = |name: &str, json: &str| {
            fs::write(dir.join(name), json).unwrap();
            dir.join(name).display().to_string()
        };
        let win = spec("win.json", "{\"llvm-target\":\"x86_64-pc-windows-msvc\"}");
        let wasm = spec("wasm.json", "{\"arch\":\"wasm32\",\"os\":\"unknown\"}");
        // A specification that does not say keeps being read by its name.
        let quiet = spec("wasm32-quiet.json", "{}");
        let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &|triple| known(triple) || Path::new(triple).is_file() };
        let planned = |targets: &str| {
            Plan::new(&parse_opts(&strings(&["--targets", targets])).unwrap(), &project, Path::new("/work"), &resolver, &|_| true).unwrap()
        };
        // The archive follows the target, not what its file is called.
        let windows = planned(&win);
        assert_eq!(windows.targets[0].format, Format::Zip);
        assert_eq!(windows.targets[0].outputs, ["demo-1.0.0-win.zip"]);
        let web = planned(&wasm);
        assert_eq!(web.targets[0].format, Format::Raw);
        assert_eq!(web.targets[0].outputs, ["demo-1.0.0-wasm.wasm"]);
        let silent = planned(&quiet);
        assert_eq!(silent.targets[0].format, Format::Raw);
        assert_eq!(silent.targets[0].outputs, ["demo-1.0.0-wasm32-quiet.wasm"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_target_specification_path_may_have_a_comma() {
        let dir = crate::store::test_dir("dist-spec-comma");
        let spec = dir.join("board,rev2.json");
        fs::write(&spec, "{}").unwrap();
        let spec = spec.display().to_string();
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &|triple| known(triple) || Path::new(triple).is_file() };
        // The whole path is one specification, not a list `.../board` and
        // `rev2.json`.
        let targets = resolve_targets(&strings(&[spec.as_str()]), &resolver).unwrap();
        assert_eq!(targets.len(), 1);
        assert_eq!((targets[0].label.as_str(), targets[0].triple.as_str()), ("board,rev2", spec.as_str()));
        // A list without a path is still a list.
        assert_eq!(on(ARM_MAC, &["wasi,linux-x64"]).unwrap(), [WASI, LINUX_X64_MUSL]);
        // `wasi` is WASI 0.1; WASI 0.2 has its own name.
        assert_eq!(on(ARM_MAC, &["wasi,wasip1,wasip2,wasm32-wasip2"]).unwrap(), [WASI, WASIP2]);
        assert!(wrapper::supported_target(WASIP2));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn names_of_artifacts_stay_in_the_output_directory() {
        for wrong in ["", "..", "1..2", "../1.0", "1/2", "1\\2", "1 2", "1\n2", "..\\x"] {
            let err = name_component("version", wrong).unwrap_err();
            assert!(err.contains("cannot be the version in a file name"), "{wrong:?}: {err}");
        }
        for fine in ["1.0.0", "1.0.0-rc.1+build.5", "v2", "nightly-2026-11-13"] {
            name_component("version", fine).unwrap();
        }
        for wrong in ["", ".", "..", "a/b", "a\\b", "a\0b", "a\nb"] {
            assert!(entry_name(wrong).unwrap_err().contains("cannot be the name of a file in an archive"), "{wrong:?}");
        }
        for fine in ["README.md", "demo.exe", "LICENSE-MIT", "..hidden", "a b"] {
            entry_name(fine).unwrap();
        }
        // Windows unpacks them too: its rules for a file name apply.
        for wrong in ["CON", "con.txt", "AUX.tar.gz", "COM1.log", "lpt9", "COM¹", "trailing.", "trailing ", "a:b", "a<b", "a>b", "a\"b", "a|b", "a?b", "a*b"] {
            assert!(entry_name(wrong).unwrap_err().contains("cannot be the name of a file in an archive"), "{wrong:?}");
        }
        for fine in ["COM0", "LPT10", "console", "COM1foo", "foo.CON"] {
            entry_name(fine).unwrap();
        }
        let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
        for wrong in ["..", "../../etc", "1.0/../..", "a\\b"] {
            let err = plan(&[&format!("--version={wrong}")], &project).unwrap_err();
            assert!(err.contains("cannot be the version in a file name"), "{wrong}: {err}");
        }
        // The package's own version and name too: a manifest is not trusted
        // more than the command line.
        let odd = Project { version: "1.0/../../x".into(), ..Project { name: "demo".into(), bins: strings(&["demo"]), ..Project::default() } };
        assert!(plan(&[], &odd).unwrap_err().contains("cannot be the version in a file name"));
        let odd = Project { name: "../demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
        assert!(plan(&[], &odd).unwrap_err().contains("cannot be the package in a file name"));
    }

    #[test]
    fn formats_follow_the_target() {
        assert_eq!(Format::Auto.for_target(MACOS_ARM64), Format::TarGz);
        assert_eq!(Format::Auto.for_target(LINUX_X64_MUSL), Format::TarGz);
        assert_eq!(Format::Auto.for_target(wrapper::WINDOWS_MSVC), Format::Zip);
        assert_eq!(Format::Auto.for_target(wrapper::WINDOWS_GNU), Format::Zip);
        assert_eq!(Format::Auto.for_target(WASM), Format::Raw);
        assert_eq!(Format::Auto.for_target(WASI), Format::Raw);
        assert_eq!(Format::Auto.for_target(WASIP2), Format::Raw);
        assert_eq!(Format::TarGz.for_target(WASI), Format::TarGz);
        assert_eq!(Format::Zip.for_target(MACOS_ARM64), Format::Zip);
        for name in ["auto", "tar.gz", "zip", "none"] {
            assert_eq!(Format::parse(name).unwrap().name(), name);
        }
        assert_eq!(Format::parse("tgz"), Some(Format::TarGz));
        assert!(parse_format("7z").unwrap_err().contains("unknown format `7z`"));
        assert_eq!([exe_suffix(MACOS_ARM64), exe_suffix(wrapper::WINDOWS_MSVC), exe_suffix(WASI)], ["", ".exe", ".wasm"]);
        assert_eq!(exe_suffix(WASIP2), ".wasm");
        assert_eq!(exe_suffix("x86_64-unknown-uefi"), ".efi");
    }

    #[test]
    fn options_parse() {
        let opts = parse_opts(&strings(&[
            "+nightly", "--targets", "macos-arm64,linux-x64", "--target=wasi", "--bin", "a", "--bin=b", "-p", "app", "--out-dir", "out",
            "--profile", "dist", "--version", "1.2.3", "--format", "zip", "--no-strip", "--checksums", "--dry-run", "--json",
            "--manifest-path", "app/Cargo.toml", "--", "--features", "x", "--llvm",
        ])).unwrap();
        assert_eq!(opts, Opts {
            toolchain: Some("nightly".into()),
            targets: strings(&["macos-arm64,linux-x64", "wasi"]),
            bins: strings(&["a", "b"]),
            package: Some("app".into()),
            manifest_path: Some("app/Cargo.toml".into()),
            out_dir: Some("out".into()),
            profile: Some("dist".into()),
            version: Some("1.2.3".into()),
            format: Some(Format::Zip),
            no_strip: true,
            checksums: true,
            dry_run: true,
            json: true,
            help: false,
            extra: strings(&["--features", "x", "--llvm"]),
        });
        assert_eq!(parse_opts(&[]).unwrap(), Opts::default());
        assert!(parse_opts(&strings(&["-n", "-o", "d"])).unwrap().dry_run);
        assert!(parse_opts(&strings(&["--help"])).unwrap().help);
        assert!(parse_opts(&strings(&["--features", "x"])).unwrap_err().contains("unknown option `--features`"));
        assert!(parse_opts(&strings(&["--targets"])).unwrap_err().contains("missing value for --targets"));
        // An option is not the value of the one before it.
        let err = parse_opts(&strings(&["--out-dir", "--dry-run"])).unwrap_err();
        assert!(err.contains("missing value for --out-dir: `--dry-run` is an option"), "{err}");
        for (flag, next) in [("--targets", "--json"), ("--bin", "-n"), ("-p", "--"), ("-o", "-n"), ("--version", "--checksums"), ("--format", "--no-strip"), ("--profile", "-r"), ("--manifest-path", "--help")] {
            let err = parse_opts(&strings(&[flag, next, "x"])).unwrap_err();
            assert!(err.contains(&format!("missing value for {flag}")), "{flag} {next}: {err}");
        }
        assert!(parse_opts(&strings(&["--out-dir="])).unwrap_err().contains("empty value for --out-dir"));
        assert!(parse_opts(&strings(&["--version", ""])).unwrap_err().contains("empty value for --version"));
        // With `=`, a value may start with `-`.
        assert_eq!(parse_opts(&strings(&["--out-dir=-out", "--version=-1"])).unwrap(), Opts { out_dir: Some("-out".into()), version: Some("-1".into()), ..Opts::default() });
        assert!(parse_opts(&strings(&["--json=yes"])).unwrap_err().contains("takes no value"));
        assert!(parse_opts(&strings(&["--format", "rar"])).unwrap_err().contains("unknown format"));
    }

    #[test]
    fn metadata_table_parses() {
        let metadata = json!({ "forge": { "dist": {
            "targets": ["all-desktop", "wasi"], "format": "tar.gz", "out-dir": "release", "include": ["CHANGELOG.md"], "strip": false,
        }}});
        assert_eq!(parse_config(&metadata).unwrap().unwrap(), Config {
            targets: strings(&["all-desktop", "wasi"]),
            format: Some(Format::TarGz),
            out_dir: Some("release".into()),
            include: strings(&["CHANGELOG.md"]),
            strip: Some(false),
        });
        // A list in one string, the way the command line takes it.
        let one = parse_config(&json!({ "forge": { "dist": { "targets": "macos-arm64, linux-x64" } } })).unwrap().unwrap();
        assert_eq!(one.targets, ["macos-arm64", "linux-x64"]);
        // An include stays one path: a comma is a character of a file name.
        for include in [json!("NOTES,extra.md"), json!(["NOTES,extra.md"])] {
            let inc = parse_config(&json!({ "forge": { "dist": { "include": include } } })).unwrap().unwrap();
            assert_eq!(inc.include, ["NOTES,extra.md"]);
        }
        assert_eq!(parse_config(&json!({ "forge": { "dist": {} } })).unwrap(), Some(Config::default()));
        for none in [Value::Null, json!({}), json!({ "forge": {} }), json!({ "docs": { "rs": {} } })] {
            assert_eq!(parse_config(&none).unwrap(), None);
        }
        let err = |metadata: Value| parse_config(&json!({ "forge": { "dist": metadata } })).unwrap_err();
        assert!(err(json!({ "target": ["wasi"] })).contains("unknown key `target`"));
        assert!(err(json!({ "targets": [1] })).contains("`targets` is not a list of strings"));
        assert!(err(json!({ "targets": true })).contains("`targets` is not a list of strings"));
        assert!(err(json!({ "format": "rar" })).contains("unknown format `rar`"));
        assert!(err(json!({ "strip": "yes" })).contains("`strip` is not true or false"));
        assert!(err(json!("all")).contains("not a table"));
    }

    fn package(name: &str, manifest: &str, kinds: &[&str]) -> Value {
        let targets: Vec<Value> = kinds.iter().map(|kind| json!({ "name": name, "kind": [kind], "crate_types": [kind] })).collect();
        json!({ "name": name, "version": "1.0.0", "id": format!("path+file:///ws/{name}#1.0.0"), "manifest_path": manifest, "targets": targets })
    }

    #[test]
    fn the_package_is_named_or_found() {
        let name = |p: Result<&Value, String>| p.map(|p| p["name"].as_str().unwrap().to_string());
        let metadata = json!({ "packages": [
            package("lib", "/ws/lib/Cargo.toml", &["lib"]),
            package("cli", "/ws/cli/Cargo.toml", &["bin"]),
        ]});
        // The only member with a binary, from the workspace's root.
        assert_eq!(name(select_package(&metadata, Some(Path::new("/ws/Cargo.toml")), None)).unwrap(), "cli");
        assert_eq!(name(select_package(&metadata, None, None)).unwrap(), "cli");
        // The package cargo starts from, even without a binary.
        assert_eq!(name(select_package(&metadata, Some(Path::new("/ws/lib/Cargo.toml")), None)).unwrap(), "lib");
        assert_eq!(name(select_package(&metadata, Some(Path::new("/ws/lib/Cargo.toml")), Some("cli"))).unwrap(), "cli");
        let err = name(select_package(&metadata, None, Some("nope"))).unwrap_err();
        assert!(err.contains("no package `nope`") && err.contains("lib, cli"), "{err}");

        let two = json!({ "packages": [package("a", "/ws/a/Cargo.toml", &["bin"]), package("b", "/ws/b/Cargo.toml", &["bin"])] });
        let err = name(select_package(&two, None, None)).unwrap_err();
        assert!(err.contains("several packages have binaries (a, b)") && err.contains("--package"), "{err}");
        // The default members decide between them.
        let mut default = two.clone();
        default["workspace_default_members"] = json!(["path+file:///ws/b#1.0.0"]);
        assert_eq!(name(select_package(&default, None, None)).unwrap(), "b");
        let none = json!({ "packages": [package("lib", "/ws/lib/Cargo.toml", &["lib"])] });
        assert!(name(select_package(&none, None, None)).unwrap_err().contains("no package with a binary"));
    }

    fn project(dir: &Path) -> Project {
        Project {
            name: "demo".into(),
            version: "0.3.1".into(),
            manifest: dir.join("Cargo.toml"),
            dir: dir.to_path_buf(),
            workspace_root: dir.to_path_buf(),
            bins: strings(&["demo", "demo-admin"]),
            ..Project::default()
        }
    }

    fn plan(opts: &[&str], project: &Project) -> Result<Plan, String> {
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &known };
        Plan::new(&parse_opts(&strings(opts)).unwrap(), project, Path::new("/work"), &resolver, &|triple| triple != WASI)
    }

    #[test]
    fn the_plan_names_builds_and_artifacts() {
        let dir = crate::store::test_dir("dist-plan");
        fs::create_dir_all(&dir).unwrap();
        for file in ["README.md", "LICENSE-MIT", "LICENSE-APACHE", "notes.txt", "CHANGELOG.md"] {
            fs::write(dir.join(file), file).unwrap();
        }
        let mut project = project(&dir);
        let manifest = dir.join("Cargo.toml").display().to_string();

        // Without anything: the host, a tar.gz in ./dist.
        let default = plan(&[], &project).unwrap();
        assert_eq!(default.targets.len(), 1);
        assert_eq!(default.targets[0].triple, ARM_MAC);
        assert_eq!(default.targets[0].outputs, ["demo-0.3.1-aarch64-apple-darwin.tar.gz"]);
        assert_eq!(default.targets[0].build, strings(&["build", "--release", "--target", ARM_MAC, "--manifest-path", &manifest, "--message-format=json-render-diagnostics"]));
        assert_eq!(default.out_dir, Path::new("/work/dist"));
        assert_eq!(default.bins, ["demo", "demo-admin"]);
        assert_eq!(default.docs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["README.md", "LICENSE-APACHE", "LICENSE-MIT"]);
        assert!(default.strip && !default.sidecars);

        // The manifest's table, then the command line over it.
        project.config = Config { targets: strings(&["all-desktop", "wasi"]), out_dir: Some("release".into()), include: strings(&["CHANGELOG.md"]), strip: Some(false), format: None };
        let configured = plan(&[], &project).unwrap();
        let triples: Vec<&str> = configured.targets.iter().map(|t| t.triple.as_str()).collect();
        assert_eq!(triples, [MACOS_ARM64, MACOS_X64, LINUX_X64_MUSL, LINUX_ARM64_MUSL, wrapper::WINDOWS_MSVC, WASI]);
        assert_eq!(configured.targets[0].requested, "all-desktop");
        assert_eq!(configured.targets[4].outputs, ["demo-0.3.1-x86_64-pc-windows-msvc.zip"]);
        assert_eq!(configured.targets[5].outputs, ["demo-0.3.1-wasm32-wasip1.wasm", "demo-admin-0.3.1-wasm32-wasip1.wasm"]);
        assert!(configured.targets[5].std_missing && !configured.targets[0].std_missing);
        assert!(configured.targets[0].native && configured.targets[5].native);
        assert_eq!(configured.out_dir, dir.join("release"));
        assert!(!configured.strip);
        assert_eq!(configured.docs.last().unwrap().name, "CHANGELOG.md");
        assert_eq!(configured.targets[5].products, [Product { name: "demo".into(), kind: Kind::Bin, optional: false }, Product { name: "demo-admin".into(), kind: Kind::Bin, optional: false }]);

        let asked = plan(
            &["+nightly", "--targets", "linux-x64,windows-gnu", "--bin", "demo", "--out-dir", "out", "--profile", "dist", "--version", "9.9", "--format", "none", "--checksums", "--", "--locked"],
            &project,
        ).unwrap();
        assert_eq!(asked.targets[0].outputs, ["demo-9.9-x86_64-unknown-linux-musl"]);
        assert_eq!(asked.targets[1].outputs, ["demo-9.9-x86_64-pc-windows-gnu.exe"]);
        assert_eq!(asked.targets[0].build, strings(&[
            "+nightly", "build", "--profile", "dist", "--target", LINUX_X64_MUSL, "--manifest-path", &manifest, "--bin", "demo",
            "--message-format=json-render-diagnostics", "--locked",
        ]));
        assert_eq!(asked.out_dir, Path::new("/work/out"));
        assert_eq!(asked.bins, ["demo"]);
        assert!(asked.sidecars);

        // The JSON of --dry-run --json.
        let json = asked.json();
        assert_eq!(json["dry_run"], true);
        assert_eq!(json["package"], "demo");
        assert_eq!(json["version"], "9.9");
        assert_eq!(json["profile"], "dist");
        assert_eq!(json["targets"][0]["target"], LINUX_X64_MUSL);
        assert_eq!(json["targets"][0]["requested"], "linux-x64");
        assert_eq!(json["targets"][0]["format"], "none");
        assert_eq!(json["targets"][0]["build"][0], "forge");
        assert_eq!(json["targets"][1]["artifacts"][0]["name"], "demo-9.9-x86_64-pc-windows-gnu.exe");
        let out = |name: &str| asked.out_dir.join(name).display().to_string();
        assert_eq!(json["targets"][1]["artifacts"][0]["path"], out("demo-9.9-x86_64-pc-windows-gnu.exe"));
        assert_eq!(json["checksums"], out("SHA256SUMS"));
        let text = configured.text();
        assert!(text.contains("plan for demo 0.3.1 (profile release); nothing is compiled"), "{text}");
        assert!(text.contains("1. aarch64-apple-darwin (all-desktop): Forge backend"), "{text}");
        assert!(text.contains("rustup target add wasm32-wasip1"), "{text}");

        assert!(plan(&["--bin", "nope"], &project).unwrap_err().contains("has no binary `nope` (binaries: demo, demo-admin)"));
        assert!(plan(&["--version", "1/2"], &project).unwrap_err().contains("cannot be the version"));
        assert!(plan(&["--targets", "plan9"], &project).unwrap_err().contains("unknown target `plan9`"));
        project.config.include = strings(&["missing.md"]);
        assert!(plan(&[], &project).unwrap_err().contains("include `missing.md`"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn includes_stay_in_the_package() {
        let dir = crate::store::test_dir("dist-include");
        let _ = fs::remove_dir_all(&dir);
        let pkg = dir.join("pkg");
        fs::create_dir_all(pkg.join("docs/deep")).unwrap();
        fs::write(dir.join("secret.txt"), "outside").unwrap();
        for file in ["README.md", "CHANGELOG.md", "docs/GUIDE.md", "docs/README.md", "docs/deep/demo", "docs/Demo-Admin"] {
            fs::write(pkg.join(file), file).unwrap();
        }
        // Windows has no file whose name holds a backslash.
        #[cfg(unix)]
        fs::write(pkg.join("docs/back\\slash"), "x").unwrap();
        let mut project = project(&pkg);
        let mut with = |include: &[&str], opts: &[&str]| {
            project.config.include = strings(include);
            plan(opts, &project)
        };
        let names = |plan: Plan| plan.docs.iter().map(|d| d.name.clone()).collect::<Vec<_>>();

        // Files of the package, by their own names; the same file twice is
        // one entry.
        let fine = with(&["CHANGELOG.md", "docs/GUIDE.md", "./README.md", "CHANGELOG.md"], &[]).unwrap();
        assert_eq!(fine.docs[1].path, pkg.canonicalize().unwrap().join("CHANGELOG.md"));
        assert_eq!(names(fine), ["README.md", "CHANGELOG.md", "GUIDE.md"]);

        // Absolute paths, of this system or another.
        let secret = dir.join("secret.txt").display().to_string();
        for absolute in [secret.as_str(), "/etc/passwd", "\\\\server\\share\\x", "\\x", "C:\\x", "c:/x", ""] {
            let err = with(&[absolute], &[]).unwrap_err();
            assert!(err.contains(&format!("include `{absolute}`: not a path from the package's directory")), "{absolute}: {err}");
        }
        // `..`, wherever it is and whichever way the separators lean.
        for up in ["../secret.txt", "docs/../../secret.txt", "docs/../CHANGELOG.md", "docs\\..\\..\\secret.txt", ".."] {
            let err = with(&[up], &[]).unwrap_err();
            assert!(err.contains("`..` leaves the package's directory"), "{up}: {err}");
        }
        assert!(with(&["missing.md"], &[]).unwrap_err().contains("include `missing.md`: no such file in"));
        assert!(with(&["docs"], &[]).unwrap_err().contains("include `docs`: no such file in"));
        // A name with the separator of another system.
        #[cfg(unix)]
        assert!(with(&["docs/back\\slash"], &[]).unwrap_err().contains("cannot be the name of a file in an archive"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // A link out of the package, straight or through a directory.
            symlink(dir.join("secret.txt"), pkg.join("NOTICE")).unwrap();
            symlink(&dir, pkg.join("up")).unwrap();
            symlink("docs/GUIDE.md", pkg.join("MANUAL.md")).unwrap();
            symlink("nowhere", pkg.join("dangling")).unwrap();
            for escape in ["NOTICE", "up/secret.txt"] {
                let err = with(&[escape], &[]).unwrap_err();
                assert!(err.contains(&format!("include `{escape}`: a symbolic link leads out of the package")), "{err}");
            }
            assert!(with(&["dangling"], &[]).unwrap_err().contains("no such file"));
            // A link inside the package is the file it names, under the
            // link's name.
            let linked = with(&["MANUAL.md"], &[]).unwrap();
            assert_eq!(linked.docs[1], Doc { name: "MANUAL.md".into(), path: pkg.canonicalize().unwrap().join("docs/GUIDE.md") });
        }

        // Another file under a name the archive has: of a document, or of a
        // binary (`demo`, `demo-admin`; `.exe` for Windows), whatever the case.
        let err = with(&["docs/README.md"], &[]).unwrap_err();
        assert!(err.contains("include `docs/README.md`: the archives already have a file named `README.md`"), "{err}");
        let err = with(&["docs/deep/demo"], &[]).unwrap_err();
        assert!(err.contains("`demo` is the name of a binary of the archive for aarch64-apple-darwin"), "{err}");
        let err = with(&["docs/Demo-Admin"], &["--targets", "linux-x64"]).unwrap_err();
        assert!(err.contains("`Demo-Admin` is the name of a binary of the archive for x86_64-unknown-linux-musl"), "{err}");
        // Not the name of a binary there: `demo.exe`, or no archive at all.
        with(&["docs/deep/demo"], &["--targets", "windows-x64"]).unwrap();
        with(&["docs/deep/demo"], &["--format", "none"]).unwrap();
        fs::write(pkg.join("docs/demo.EXE"), "").unwrap();
        assert!(with(&["docs/demo.EXE"], &["--targets", "linux-x64,windows-x64"]).unwrap_err().contains("archive for x86_64-pc-windows-msvc"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn archives_have_each_name_once() {
        let file = |name: &str| (name.to_string(), name.as_bytes().to_vec());
        let entries = archive_entries("demo-1.0", vec![file("zeta"), file("alpha.exe")], vec![file("README.md"), file("LICENSE")]).unwrap();
        let listed: Vec<(&str, u32, bool)> = entries.iter().map(|e| (e.path.as_str(), e.mode, e.dir)).collect();
        assert_eq!(listed, [
            ("demo-1.0", 0o755, true),
            ("demo-1.0/alpha.exe", 0o755, false),
            ("demo-1.0/zeta", 0o755, false),
            ("demo-1.0/README.md", 0o644, false),
            ("demo-1.0/LICENSE", 0o644, false),
        ]);
        assert_eq!(entries[2].data, b"zeta");
        for (files, docs) in [(vec![file("demo")], vec![file("demo")]), (vec![file("demo")], vec![file("DEMO")]), (vec![file("a"), file("A")], vec![]), (vec![], vec![file("x"), file("x")])] {
            let Err(err) = archive_entries("r", files, docs) else { panic!("two files of one name") };
            assert!(err.contains("the archive would have two files named"), "{err}");
        }
        for wrong in ["a/b", "a\\b", "..", ""] {
            assert!(archive_entries("r", vec![file(wrong)], vec![]).is_err(), "{wrong:?}");
            assert!(archive_entries("r", vec![], vec![file(wrong)]).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn a_forwarded_target_is_the_plan_s_or_refused() {
        let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
        for forwarded in [&["--target", "wasi"][..], &["--target=wasm32-wasip1"], &["--locked", "--target", "x86_64-unknown-linux-gnu", "--features", "x"], &["--target", "linux-x64,wasi"]] {
            let mut args = vec!["--targets", "linux-x64", "--"];
            args.extend(forwarded);
            let err = plan(&args, &project).unwrap_err();
            assert!(err.contains("after `--` conflicts with the targets to build (x86_64-unknown-linux-musl): name the targets with --targets"), "{forwarded:?}: {err}");
        }
        // One of several targets is not all of them; nor is the host's
        // default the target that was forwarded.
        let err = plan(&["--targets", "linux-x64,wasi", "--", "--target=wasi"], &project).unwrap_err();
        assert!(err.contains("`--target wasi` after `--` conflicts with the targets to build (x86_64-unknown-linux-musl, wasm32-wasip1)"), "{err}");
        assert!(plan(&["--", "--target", "wasi"], &project).unwrap_err().contains("conflicts with the targets to build (aarch64-apple-darwin)"));
        assert!(plan(&["--", "--target", "plan9"], &project).unwrap_err().contains("--target after `--`: unknown target `plan9`"));
        assert!(plan(&["--", "--target"], &project).unwrap_err().contains("missing value for --target after `--`"));
        assert!(plan(&["--", "--target", "--locked"], &project).unwrap_err().contains("missing value for --target after `--`"));

        // The plan's own target again: one `--target` per build, as planned.
        for same in [&["--target", "linux-x64"][..], &["--target=x86_64-unknown-linux-musl"]] {
            let mut args = vec!["--targets", "linux-x64", "--", "--locked"];
            args.extend(same);
            args.extend(["--target-dir", "t", "--features=target"]);
            let build = &plan(&args, &project).unwrap().targets[0].build;
            assert_eq!(build.iter().filter(|a| a.starts_with("--target") && !a.starts_with("--target-dir")).count(), 1, "{build:?}");
            assert_eq!(build[build.len() - 4..], ["--locked", "--target-dir", "t", "--features=target"]);
        }
        let both = plan(&["--targets", "linux-x64,wasi", "--", "--target", "wasi,linux-x64"], &project).unwrap();
        assert!(both.targets.iter().all(|t| t.build.iter().filter(|a| *a == "--target").count() == 1));
    }

    #[test]
    fn a_library_ships_its_wasm_and_nothing_else() {
        let lib = Project { name: "engine".into(), version: "1.0.0".into(), cdylibs: strings(&["engine_core"]), ..Project::default() };
        let wasm = plan(&["--targets", "wasm"], &lib).unwrap();
        assert_eq!(wasm.targets[0].outputs, ["engine_core-1.0.0-wasm32-unknown-unknown.wasm"]);
        assert_eq!(wasm.targets[0].products, [Product { name: "engine_core".into(), kind: Kind::Cdylib, optional: false }]);
        // With a binary, the binary is what ships: one planned file.
        let both = Project { bins: strings(&["engine"]), ..Project { name: "engine".into(), version: "1.0.0".into(), cdylibs: strings(&["engine"]), ..Project::default() } };
        let wasm = plan(&["--targets", "wasm"], &both).unwrap();
        assert_eq!(wasm.targets[0].products, [Product { name: "engine".into(), kind: Kind::Bin, optional: false }]);
        assert_eq!(wasm.targets[0].outputs, ["engine-1.0.0-wasm32-unknown-unknown.wasm"]);
        let err = plan(&["--targets", "wasm,linux-x64"], &lib).unwrap_err();
        assert!(err.contains("has no binary target to pack for x86_64-unknown-linux-musl"), "{err}");
    }

    #[test]
    fn crc32_and_dos_times() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        // 2006-07-24 01:21:28 UTC.
        let (time, date) = dos_time(DEFAULT_MTIME);
        assert_eq!((date >> 9, date >> 5 & 15, date & 31), (2006 - 1980, 7, 24));
        assert_eq!((time >> 11, time >> 5 & 63, (time & 31) * 2), (1, 21, 28));
        // Zip has no date before 1980.
        assert_eq!(dos_time(0), (0, 1 << 5 | 1));
    }

    #[test]
    fn dos_times_clamp_to_the_zip_range() {
        // 2108 is a leap year and 2107 is not: clamping only the year names a
        // 29 February that never was.
        let (_, date) = dos_time(4_359_916_800); // 2108-02-29 00:00:00 UTC
        assert_eq!(((date >> 9) + 1980, date >> 5 & 15, date & 31), (2107, 12, 31));
        // Zip holds 1980-01-01 00:00:00 to 2107-12-31 23:59:58: seven bits of
        // years from 1980, five of days, and seconds in twos.
        let last = 4_354_819_198;
        assert_eq!(dos_time(last), (23 << 11 | 59 << 5 | 29, 127 << 9 | 12 << 5 | 31));
        assert_eq!(dos_time(u64::MAX), dos_time(last));
    }

    fn entries() -> Vec<Entry> {
        let binary: Vec<u8> = (0..70_000u32).flat_map(|i| ((i % 251) * (i % 13)).to_le_bytes()).collect();
        vec![
            Entry { path: "demo-1.0.0-x".into(), data: Vec::new(), mode: 0o755, dir: true },
            Entry { path: "demo-1.0.0-x/demo".into(), data: binary, mode: 0o755, dir: false },
            Entry { path: "demo-1.0.0-x/README.md".into(), data: b"# demo\n".to_vec(), mode: 0o644, dir: false },
            Entry { path: "demo-1.0.0-x/EMPTY".into(), data: Vec::new(), mode: 0o644, dir: false },
        ]
    }

    /// The entries of a ustar archive: (path, type, mode, mtime, data). A
    /// PAX header names the entry after it.
    fn read_tar(tar: &[u8]) -> Vec<(String, u8, u64, u64, Vec<u8>)> {
        let text = |field: &[u8]| String::from_utf8(field.iter().copied().take_while(|b| *b != 0).collect()).unwrap();
        let number = |field: &[u8]| u64::from_str_radix(text(field).trim(), 8).unwrap();
        let (mut at, mut found, mut pax_path, mut pax_time) = (0, Vec::new(), None, None);
        while tar[at..at + 512].iter().any(|b| *b != 0) {
            let header = &tar[at..at + 512];
            assert_eq!(&header[257..265], b"ustar\x0000");
            let sum: u64 = header.iter().enumerate().map(|(i, b)| if (148..156).contains(&i) { 32 } else { *b as u64 }).sum();
            assert_eq!(number(&header[148..156]), sum, "header checksum");
            assert_eq!((number(&header[108..116]), number(&header[116..124])), (0, 0), "no owner");
            let (name, prefix) = (text(&header[..100]), text(&header[345..500]));
            let size = number(&header[124..136]) as usize;
            let data = tar[at + 512..at + 512 + size].to_vec();
            at += 512 + size.next_multiple_of(512);
            if header[156] == b'x' {
                // Records: each starts with its length, which counts all of it.
                assert!(name.starts_with("PaxHeaders/") && name.len() <= 100, "{name}");
                let mut rest = String::from_utf8(data).unwrap();
                while !rest.is_empty() {
                    let (len, _) = rest.split_once(' ').unwrap();
                    let len: usize = len.parse().unwrap();
                    let record = rest[..len].to_string();
                    let body = record.split_once(' ').unwrap().1.strip_suffix('\n').unwrap();
                    match body.split_once('=').unwrap() {
                        ("path", value) => pax_path = Some(value.to_string()),
                        ("mtime", value) => pax_time = Some(value.parse().unwrap()),
                        (key, _) => panic!("unexpected PAX record {key}"),
                    }
                    rest = rest[len..].to_string();
                }
                continue;
            }
            let short = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            let path = pax_path.take().inspect(|long: &String| assert!(long.starts_with(&short), "{short}")).unwrap_or(short);
            let mtime = pax_time.take().unwrap_or_else(|| number(&header[136..148]));
            found.push((path, header[156], number(&header[100..108]), mtime, data));
        }
        assert!(pax_path.is_none() && pax_time.is_none(), "a PAX header without its entry");
        assert!(tar[at..].len() >= 1024 && tar[at..].iter().all(|b| *b == 0), "two empty blocks at the end");
        found
    }

    fn gunzip(gz: &[u8]) -> Vec<u8> {
        assert_eq!(&gz[..10], &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 2, 255]);
        let data = miniz_oxide::inflate::decompress_to_vec(&gz[10..gz.len() - 8]).unwrap();
        assert_eq!(gz[gz.len() - 8..gz.len() - 4], crc32(&data).to_le_bytes());
        assert_eq!(gz[gz.len() - 4..], (data.len() as u32).to_le_bytes());
        data
    }

    /// `tool args...` in `dir`, when the system has the tool.
    fn system(dir: &Path, tool: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(tool).args(args).current_dir(dir).output().ok()?;
        assert!(out.status.success(), "{tool} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[test]
    fn tar_gz_archives_read_back() {
        let entries = entries();
        let archive = gzip(&tar(&entries, DEFAULT_MTIME).unwrap());
        assert!(archive.len() < entries[1].data.len() / 2, "compressed");
        let read = read_tar(&gunzip(&archive));
        assert_eq!(read.len(), 4);
        assert_eq!(read[0], ("demo-1.0.0-x/".to_string(), b'5', 0o755, DEFAULT_MTIME, Vec::new()));
        assert_eq!(read[1], ("demo-1.0.0-x/demo".to_string(), b'0', 0o755, DEFAULT_MTIME, entries[1].data.clone()));
        assert_eq!(read[2], ("demo-1.0.0-x/README.md".to_string(), b'0', 0o644, DEFAULT_MTIME, b"# demo\n".to_vec()));
        assert_eq!(read[3].4, b"");
        // The same bytes every time.
        assert_eq!(archive, gzip(&tar(&entries, DEFAULT_MTIME).unwrap()));

        // The system's tar agrees.
        let dir = crate::store::test_dir("dist-tar");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.tar.gz"), &archive).unwrap();
        // `-p`: the modes of the archive, not those the umask leaves.
        if system(&dir, "tar", &["-xpzf", "a.tar.gz"]).is_some() {
            assert_eq!(fs::read(dir.join("demo-1.0.0-x/demo")).unwrap(), entries[1].data);
            assert_eq!(fs::read(dir.join("demo-1.0.0-x/README.md")).unwrap(), b"# demo\n");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = |name: &str| fs::metadata(dir.join("demo-1.0.0-x").join(name)).unwrap().permissions().mode() & 0o777;
                assert_eq!((mode("demo"), mode("README.md")), (0o755, 0o644));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_tar_names_use_the_prefix() {
        let dir = "d".repeat(90);
        let long = format!("{dir}/{}", "f".repeat(60));
        assert_eq!(split_tar_path(&long), Some((dir.as_str(), &long[91..])));
        assert_eq!(split_tar_path("short/name"), Some(("", "short/name")));
        let read = read_tar(&tar(&[Entry { path: long.clone(), data: b"x".to_vec(), mode: 0o644, dir: false }], 1).unwrap());
        assert_eq!(read[0].0, long);
    }

    #[test]
    fn tar_names_beyond_ustar_are_in_a_pax_header() {
        let file = |path: &str, data: &[u8]| Entry { path: path.to_string(), data: data.to_vec(), mode: 0o644, dir: false };
        let plain = |path: &str| !tar(&[file(path, b"")], 1).unwrap().chunks(512).any(|block| block[156] == b'x');
        // 100 bytes of name and 155 of directories are ustar's own; one more
        // of either is PAX.
        let (n100, n101, d155, d156) = ("n".repeat(100), "n".repeat(101), "d".repeat(155), "d".repeat(156));
        assert!(plain(&n100) && plain(&format!("{d155}/{n100}")) && plain(&format!("root/{n100}")));
        assert!(!plain(&n101) && !plain(&format!("root/{n101}")) && !plain(&format!("{d156}/name")) && !plain(&format!("{d156}/{n101}")));
        assert_eq!(split_tar_path(&n101), None);
        assert_eq!(split_tar_path(&format!("{d156}/name")), None);

        assert_eq!(pax_record("path", "a"), b"9 path=a\n");
        assert_eq!(pax_record("path", &"p".repeat(90)), format!("99 path={}\n", "p".repeat(90)).into_bytes());
        // 100 bytes with a length of two digits: its three digits make 101.
        assert_eq!(pax_record("path", &"p".repeat(91)), format!("101 path={}\n", "p".repeat(91)).into_bytes());
        assert_eq!(cut("héllo", 2), "h");
        assert_eq!(cut("héllo", 9), "héllo");

        let long_name = format!("demo-1.0.0-x/{}.md", "N".repeat(150));
        let deep = format!("{}/{}/README", "a".repeat(120), "b".repeat(120));
        let accents = format!("demo/{}", "é".repeat(60));
        let long_dir = "D".repeat(130);
        let entries = [
            Entry { path: "demo-1.0.0-x".into(), data: Vec::new(), mode: 0o755, dir: true },
            file(&long_name, b"long name"),
            file("demo-1.0.0-x/short", b"short"),
            file(&deep, b"deep"),
            file(&accents, b"accents"),
            Entry { path: long_dir.clone(), data: Vec::new(), mode: 0o755, dir: true },
        ];
        let archive = tar(&entries, DEFAULT_MTIME).unwrap();
        assert_eq!(archive, tar(&entries, DEFAULT_MTIME).unwrap());
        let read = read_tar(&archive);
        let paths: Vec<&str> = read.iter().map(|e| e.0.as_str()).collect();
        assert_eq!(paths, ["demo-1.0.0-x/", &long_name, "demo-1.0.0-x/short", &deep, &accents, &format!("{long_dir}/")]);
        assert_eq!(read[1], (long_name.clone(), b'0', 0o644, DEFAULT_MTIME, b"long name".to_vec()));
        assert_eq!((read[3].4.as_slice(), read[4].4.as_slice(), read[5].1), (&b"deep"[..], &b"accents"[..], b'5'));
        // Four PAX headers, each before its entry, and none for the others.
        let kinds: Vec<u8> = archive.chunks(512).filter(|b| &b[257..262] == b"ustar").map(|b| b[156]).collect();
        assert_eq!(kinds, [b'5', b'x', b'0', b'0', b'x', b'0', b'x', b'0', b'x', b'5']);

        // The system's tar reads the long names.
        let dir = crate::store::test_dir("dist-pax");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.tar.gz"), gzip(&archive)).unwrap();
        if system(&dir, "tar", &["-xzf", "a.tar.gz"]).is_some() {
            assert_eq!(fs::read(dir.join(&long_name)).unwrap(), b"long name");
            assert_eq!(fs::read(dir.join(&deep)).unwrap(), b"deep");
            assert_eq!(fs::read(dir.join(&accents)).unwrap(), b"accents");
            assert!(dir.join(&long_dir).is_dir());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// A time ustar cannot hold (its 11 octal digits end at 2242) stays
    /// exact in a PAX record, as GNU tar writes it.
    #[test]
    fn tar_times_past_ustar_are_in_a_pax_header() {
        assert_eq!(USTAR_MAX_TIME, 8_589_934_591);
        // The largest time ustar holds, like an ordinary one, needs no PAX
        // header: the archive is the same size whatever the time is.
        assert_eq!(tar(&entries(), USTAR_MAX_TIME).unwrap().len(), tar(&entries(), 1).unwrap().len());
        // One second later, and the largest u64: a PAX record, exact.
        for late in [1 << 33, u64::MAX] {
            let archive = tar(&entries(), late).unwrap();
            assert_eq!(archive, tar(&entries(), late).unwrap());
            let read = read_tar(&archive);
            assert_eq!(read.len(), 4);
            assert!(read.iter().all(|e| e.3 == late), "{read:?}");
            // The headers keep the largest time they hold, the record the real one.
            for block in archive.chunks(512).filter(|b| &b[257..265] == b"ustar\x0000") {
                let field = String::from_utf8(block[136..147].to_vec()).unwrap();
                assert_eq!(u64::from_str_radix(&field, 8).unwrap(), USTAR_MAX_TIME);
            }
        }
        // The system's tar reads the time.
        let late = 1 << 33;
        let dir = crate::store::test_dir("dist-pax-time");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.tar"), tar(&entries(), late).unwrap()).unwrap();
        if system(&dir, "tar", &["-xf", "a.tar"]).is_some() {
            let stamp = fs::metadata(dir.join("demo-1.0.0-x/EMPTY")).unwrap().modified().unwrap();
            assert_eq!(stamp, std::time::UNIX_EPOCH + std::time::Duration::from_secs(late));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// The entries of a zip archive, from its central directory:
    /// (path, mode, data).
    fn read_zip(zip: &[u8]) -> Vec<(String, u32, Vec<u8>)> {
        let u16at = |at: usize| u16::from_le_bytes([zip[at], zip[at + 1]]) as usize;
        let u32at = |at: usize| u32::from_le_bytes(zip[at..at + 4].try_into().unwrap()) as usize;
        let end = zip.len() - 22;
        assert_eq!(u32at(end), 0x0605_4b50);
        let (count, size, mut at) = (u16at(end + 10), u32at(end + 12), u32at(end + 16));
        assert_eq!(at + size, end);
        let mut found = Vec::new();
        for _ in 0..count {
            assert_eq!(u32at(at), 0x0201_4b50);
            let (method, crc, packed, len, name_len) = (u16at(at + 10), u32at(at + 16), u32at(at + 20), u32at(at + 24), u16at(at + 28));
            let (attributes, local) = (u32at(at + 38), u32at(at + 42));
            let name = String::from_utf8(zip[at + 46..at + 46 + name_len].to_vec()).unwrap();
            // The local header says the same.
            assert_eq!(u32at(local), 0x0403_4b50);
            assert_eq!(zip[local + 4..local + 26], zip[at + 6..at + 28]);
            assert_eq!(&zip[local + 30..local + 30 + name_len], name.as_bytes());
            let body = &zip[local + 30 + name_len..local + 30 + name_len + packed];
            let data = if method == 8 { miniz_oxide::inflate::decompress_to_vec(body).unwrap() } else { body.to_vec() };
            assert_eq!((data.len(), crc32(&data) as usize), (len, crc), "{name}");
            found.push((name, (attributes >> 16) as u32, data));
            at += 46 + name_len;
        }
        found
    }

    #[test]
    fn zip_archives_read_back() {
        let entries = entries();
        let archive = zip(&entries, DEFAULT_MTIME).unwrap();
        assert!(archive.len() < entries[1].data.len() / 2, "compressed");
        let read = read_zip(&archive);
        assert_eq!(read.len(), 4);
        assert_eq!(read[0], ("demo-1.0.0-x/".to_string(), 0o040_755, Vec::new()));
        assert_eq!(read[1], ("demo-1.0.0-x/demo".to_string(), 0o100_755, entries[1].data.clone()));
        assert_eq!(read[2], ("demo-1.0.0-x/README.md".to_string(), 0o100_644, b"# demo\n".to_vec()));
        assert_eq!(archive, zip(&entries, DEFAULT_MTIME).unwrap());

        // The system's unzip agrees.
        let dir = crate::store::test_dir("dist-zip");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.zip"), &archive).unwrap();
        if system(&dir, "unzip", &["-q", "a.zip"]).is_some() {
            assert_eq!(fs::read(dir.join("demo-1.0.0-x/demo")).unwrap(), entries[1].data);
            assert_eq!(fs::read(dir.join("demo-1.0.0-x/README.md")).unwrap(), b"# demo\n");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(fs::metadata(dir.join("demo-1.0.0-x/demo")).unwrap().permissions().mode() & 0o777, 0o755);
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_archives_stop_before_zip64() {
        // 0xFFFF_FFFF and 0xFFFF are not a size and a count: they send the
        // reader to a ZIP64 record that is not there.
        assert_eq!(zip32(0, "x"), Ok(0));
        assert_eq!(zip32(0xFFFF_FFFE, "x"), Ok(0xFFFF_FFFE));
        for over in [0xFFFF_FFFF, 0x1_0000_0000, u64::MAX] {
            let err = zip32(over, "demo/big").unwrap_err();
            assert!(err.contains("demo/big: 4 GiB or more is too large for a zip archive") && err.contains("ZIP64") && err.contains("--format tar.gz"), "{err}");
        }
        assert_eq!(zip_count(0xFFFE), Ok(0xFFFE));
        for over in [0xFFFF, 0x1_0000] {
            let err = zip_count(over).unwrap_err();
            assert!(err.contains(&format!("{over} files are too many for a zip archive")) && err.contains("ZIP64"), "{err}");
        }

        // The largest archive by its entries, and one entry more.
        let mut entries: Vec<Entry> = (0..0xFFFE).map(|i| Entry { path: format!("f{i}"), data: Vec::new(), mode: 0o644, dir: false }).collect();
        let archive = zip(&entries, DEFAULT_MTIME).unwrap();
        let end = archive.len() - 22;
        assert_eq!(archive[end + 8..end + 12], [0xFE, 0xFF, 0xFE, 0xFF]);
        let read = read_zip(&archive);
        assert_eq!(read.len(), 0xFFFE);
        assert_eq!(read[0xFFFD].0, "f65533");
        entries.push(Entry { path: "one-more".into(), data: Vec::new(), mode: 0o644, dir: false });
        let err = zip(&entries, DEFAULT_MTIME).unwrap_err();
        assert!(err.contains("65535 files are too many for a zip archive, which has at most 65534"), "{err}");
        // tar has no such limit.
        assert_eq!(read_tar(&tar(&entries, DEFAULT_MTIME).unwrap()).len(), 0xFFFF);
    }

    #[test]
    fn checksums_are_sha256sum_s() {
        let dir = crate::store::test_dir("dist-sums");
        fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, data: &[u8]| write_artifact(&dir, name, data, false).unwrap();
        let (b, a) = (write("b.tar.gz", b"second"), write("a.zip", b"first"));
        assert_eq!(a.sha256, sha256::hex_of(b"first"));
        assert_eq!((a.size, a.path.clone()), (5, dir.join("a.zip")));
        let sums = |artifacts: &[&Artifact]| -> Vec<(String, String)> { artifacts.iter().map(|a| (a.name.clone(), a.sha256.clone())).collect() };
        let path = write_checksums(&dir, &sums(&[&b, &a])).unwrap();
        assert_eq!(path, dir.join("SHA256SUMS"));
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{}  a.zip\n{}  b.tar.gz\n", sha256::hex_of(b"first"), sha256::hex_of(b"second")));
        // Every line checks out against the file it names.
        for (hash, name) in text.lines().map(|l| parse_sum_line(l).unwrap()) {
            assert!(sha256::matches(&fs::read(dir.join(name)).unwrap(), hash), "{name}");
        }

        // Another run: its artifacts are added or replaced, lines of files
        // that are gone are dropped.
        fs::remove_file(dir.join("b.tar.gz")).unwrap();
        let (a2, c) = (write("a.zip", b"first again"), write("c.wasm", b"third"));
        write_checksums(&dir, &sums(&[&c])).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{}  a.zip\n{}  c.wasm\n", sha256::hex_of(b"first"), sha256::hex_of(b"third")));
        write_checksums(&dir, &sums(&[&a2])).unwrap();
        assert!(fs::read_to_string(&path).unwrap().starts_with(&format!("{}  a.zip\n", sha256::hex_of(b"first again"))));
        // Nothing half-written is left.
        let names: Vec<String> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names.iter().filter(|n| n.starts_with('.')).count(), 0, "{names:?}");

        assert_eq!(parse_sum_line(&format!("{} *x.zip", "ab".repeat(32))), Some(("ab".repeat(32).as_str(), "x.zip")));
        assert_eq!(parse_sum_line("abc  x.zip"), None);
        assert_eq!(parse_sum_line(&format!("{}  ", "zz".repeat(32))), None);
        let _ = fs::remove_dir_all(&dir);
    }

    fn dir_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    #[cfg(unix)]
    #[test]
    fn artifacts_replace_links_and_never_write_through_them() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = crate::store::test_dir("dist-atomic");
        let _ = fs::remove_dir_all(&dir);
        let out = dir.join("out");
        fs::create_dir_all(&out).unwrap();
        let victim = dir.join("victim");
        fs::write(&victim, "untouched").unwrap();
        // What a `.partial` of a known name invited, and the artifact's own
        // name, both planted as links to a file elsewhere.
        for planted in [".a.zip.partial", "a.zip", "SHA256SUMS", "a.zip.sha256"] {
            symlink(&victim, out.join(planted)).unwrap();
        }
        let packed = [Packed { name: "a.zip".into(), data: b"archive".to_vec(), executable: false }, Packed { name: "tool".into(), data: b"binary".to_vec(), executable: true }];
        let artifacts = publish(&out, &packed, true).unwrap();
        assert_eq!(fs::read_to_string(&victim).unwrap(), "untouched");
        for replaced in ["a.zip", "SHA256SUMS", "a.zip.sha256"] {
            assert!(fs::symlink_metadata(out.join(replaced)).unwrap().is_file(), "{replaced} is a file of its own now");
        }
        assert_eq!(fs::read(out.join("a.zip")).unwrap(), b"archive");
        assert_eq!(artifacts[0].sha256, sha256::hex_of(b"archive"));
        assert_eq!(fs::metadata(out.join("tool")).unwrap().permissions().mode() & 0o777, 0o755);
        assert_eq!(fs::metadata(out.join("a.zip")).unwrap().permissions().mode() & 0o111, 0);
        // No temporary file and no lock are left.
        assert_eq!(dir_names(&out), [".a.zip.partial", "SHA256SUMS", "a.zip", "a.zip.sha256", "tool", "tool.sha256"]);

        // An artifact's name that cannot be replaced: nothing half-written
        // stays, and what was written before it is listed.
        fs::create_dir(out.join("b.zip")).unwrap();
        fs::write(out.join("b.zip/keep"), "").unwrap();
        let packed = [Packed { name: "c.zip".into(), data: b"c".to_vec(), executable: false }, Packed { name: "b.zip".into(), data: b"b".to_vec(), executable: false }];
        assert!(publish(&out, &packed, false).unwrap_err().contains("b.zip"));
        assert_eq!(dir_names(&out), [".a.zip.partial", "SHA256SUMS", "a.zip", "a.zip.sha256", "b.zip", "c.zip", "tool", "tool.sha256"]);
        assert!(fs::read_to_string(out.join("SHA256SUMS")).unwrap().contains(&format!("{}  c.zip\n", sha256::hex_of(b"c"))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecars_follow_the_artifact_they_name() {
        let dir = crate::store::test_dir("dist-sidecars");
        let _ = fs::remove_dir_all(&dir);
        let packed = |data: &[u8]| [Packed { name: "a.tar.gz".into(), data: data.to_vec(), executable: false }];
        let sidecar = || fs::read_to_string(dir.join("a.tar.gz.sha256")).ok();
        // Without --checksums: none.
        publish(&dir, &packed(b"one"), false).unwrap();
        assert_eq!(sidecar(), None);
        publish(&dir, &packed(b"two"), true).unwrap();
        assert_eq!(sidecar(), Some(format!("{}  a.tar.gz\n", sha256::hex_of(b"two"))));
        // The artifact is replaced without --checksums: its sidecar does not
        // keep the checksum of the bytes that are gone.
        publish(&dir, &packed(b"three"), false).unwrap();
        assert_eq!(sidecar(), Some(format!("{}  a.tar.gz\n", sha256::hex_of(b"three"))));
        assert_eq!(fs::read_to_string(dir.join("SHA256SUMS")).unwrap(), format!("{}  a.tar.gz\n", sha256::hex_of(b"three")));
        // Another artifact leaves it alone.
        publish(&dir, &[Packed { name: "b.zip".into(), data: b"b".to_vec(), executable: false }], false).unwrap();
        assert_eq!(sidecar(), Some(format!("{}  a.tar.gz\n", sha256::hex_of(b"three"))));
        // Windows keeps the (empty) lock file: see `OutLock`'s `Drop`.
        let names: Vec<String> = dir_names(&dir).into_iter().filter(|n| cfg!(unix) || n != ".SHA256SUMS.lock").collect();
        assert_eq!(names, ["SHA256SUMS", "a.tar.gz", "a.tar.gz.sha256", "b.zip"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runs_that_share_an_output_directory_take_turns() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = crate::store::test_dir("dist-lock");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let lock = OutLock::acquire(&dir).unwrap();
        assert!(dir.join(".SHA256SUMS.lock").is_file());
        let entered = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let lock = OutLock::acquire(&dir).unwrap();
                entered.store(true, Ordering::SeqCst);
                drop(lock);
            });
            std::thread::sleep(std::time::Duration::from_millis(150));
            assert!(!entered.load(Ordering::SeqCst), "the lock is held");
            drop(lock);
            waiter.join().unwrap();
        });
        assert!(entered.load(Ordering::SeqCst));
        #[cfg(unix)]
        assert!(dir_names(&dir).is_empty());

        // Every run's lines are in SHA256SUMS, whoever wrote it last.
        std::thread::scope(|scope| {
            for run in 0..8 {
                let dir = &dir;
                scope.spawn(move || {
                    for i in 0..6 {
                        let name = format!("r{run}-{i}.zip");
                        publish(dir, &[Packed { name: name.clone(), data: name.into_bytes(), executable: false }], false).unwrap();
                    }
                });
            }
        });
        let text = fs::read_to_string(dir.join("SHA256SUMS")).unwrap();
        assert_eq!(text.lines().count(), 48, "{text}");
        for (hash, name) in text.lines().map(|l| parse_sum_line(l).unwrap()) {
            assert_eq!(hash, sha256::hex_of(name.as_bytes()));
        }
        #[cfg(unix)]
        {
            assert_eq!(dir_names(&dir).len(), 49, "{:?}", dir_names(&dir));
            // Not a lock that leads elsewhere.
            std::os::unix::fs::symlink(dir.join("elsewhere"), dir.join(".SHA256SUMS.lock")).unwrap();
            let err = OutLock::acquire(&dir).unwrap_err();
            assert!(err.contains(".SHA256SUMS.lock: not a file"), "{err}");
            assert!(!dir.join("elsewhere").exists());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cargo_s_messages_name_the_binaries() {
        let dir = crate::store::test_dir("dist-messages");
        fs::create_dir_all(dir.join("dep")).unwrap();
        let manifest = dir.join("Cargo.toml");
        fs::write(&manifest, "").unwrap();
        fs::write(dir.join("dep/Cargo.toml"), "").unwrap();
        let artifact = |manifest: &Path, kind: &str, name: &str, files: &[&str], exe: Option<&str>| {
            json!({ "reason": "compiler-artifact", "manifest_path": manifest, "target": { "kind": [kind], "crate_types": [if kind == "example" { "cdylib" } else { kind }], "name": name }, "filenames": files, "executable": exe }).to_string()
        };
        let dep = dir.join("dep/Cargo.toml");
        let bin = |name: &str| Product { name: name.to_string(), kind: Kind::Bin, optional: false };
        let lib = |name: &str| Product { name: name.to_string(), kind: Kind::Cdylib, optional: false };
        let messages = [
            // Another member with a binary of the same name.
            artifact(&dep, "bin", "alpha", &["/t/dep/alpha"], Some("/t/dep/alpha")),
            artifact(&dep, "cdylib", "demo-core", &["/t/dep/demo_core.wasm"], None),
            artifact(&manifest, "lib", "demo", &["/t/libdemo.rlib"], None),
            artifact(&manifest, "cdylib", "demo-core", &["/t/demo_core.wasm"], None),
            artifact(&manifest, "example", "demo_core", &["/t/examples/demo_core.wasm"], None),
            artifact(&manifest, "test", "alpha", &["/t/deps/alpha-1234"], Some("/t/deps/alpha-1234")),
            artifact(&manifest, "bin", "zeta", &["/t/zeta"], Some("/t/zeta")),
            artifact(&manifest, "bin", "alpha", &["/t/alpha", "/t/alpha.dSYM"], Some("/t/alpha")),
            "{\"reason\":\"build-finished\",\"success\":true}".to_string(),
            "not json \"compiler-artifact\"".to_string(),
        ].join("\n");
        let built = |products: &[Product]| built_products(&messages, &manifest, products, "").map(|b| b.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
        // The planned products, in the plan's order, and nothing else.
        assert_eq!(built(&[bin("zeta"), bin("alpha")]).unwrap(), [Path::new("/t/zeta"), Path::new("/t/alpha")]);
        assert_eq!(built(&[bin("alpha")]).unwrap(), [Path::new("/t/alpha")]);
        assert_eq!(built(&[lib("demo_core")]).unwrap(), [Path::new("/t/demo_core.wasm")]);
        assert!(built(&[]).unwrap().is_empty());
        // A feature-gated binary cargo skipped keeps its slot: `alpha` is still product 1.
        let gated = Product { name: "gamma".into(), kind: Kind::Bin, optional: true };
        assert_eq!(built_products(&messages, &manifest, &[gated, bin("alpha")], "").unwrap(), [(1, PathBuf::from("/t/alpha"))]);
        assert!(built(&[bin("alpha"), bin("beta")]).unwrap_err().contains("the build left no binary `beta` of the package"));
        assert!(built(&[lib("zeta")]).unwrap_err().contains("the build left no library `zeta` of the package"));
        assert!(built_products(&messages, &dir.join("nowhere/Cargo.toml"), &[bin("alpha")], "").unwrap_err().contains("no binary `alpha`"));

        // A build for two targets leaves two files for one product: neither
        // is packed for the other.
        let twice = [messages.as_str(), &artifact(&manifest, "bin", "alpha", &["/t/other-triple/alpha"], Some("/t/other-triple/alpha"))].join("\n");
        let err = built_products(&twice, &manifest, &[bin("alpha")], "").unwrap_err();
        assert!(err.contains("the build left the binary `alpha` more than once (/t/alpha, /t/other-triple/alpha)"), "{err}");
        // The same record twice is one file.
        let again = [messages.as_str(), &artifact(&manifest, "bin", "alpha", &["/t/alpha"], Some("/t/alpha"))].join("\n");
        assert_eq!(built_products(&again, &manifest, &[bin("alpha")], "").unwrap(), [(0, PathBuf::from("/t/alpha"))]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_wasm_binary_and_a_library_of_its_name_are_told_apart() {
        let dir = crate::store::test_dir("dist-wasm-messages");
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("Cargo.toml");
        fs::write(&manifest, "").unwrap();
        let record = |kinds: &[&str], files: &[&str], exe: Option<&str>| {
            json!({ "reason": "compiler-artifact", "manifest_path": manifest, "target": { "kind": kinds, "crate_types": kinds, "name": "engine" }, "filenames": files, "executable": exe }).to_string()
        };
        // `engine.wasm` twice: the library's in deps/, the binary's.
        let messages = [
            record(&["cdylib", "rlib"], &["/t/wasm32-wasip1/release/deps/engine.wasm", "/t/wasm32-wasip1/release/libengine.rlib"], None),
            record(&["bin"], &["/t/wasm32-wasip1/release/engine.wasm"], Some("/t/wasm32-wasip1/release/engine.wasm")),
        ].join("\n");
        let bin = [Product { name: "engine".into(), kind: Kind::Bin, optional: false }];
        let lib = [Product { name: "engine".into(), kind: Kind::Cdylib, optional: false }];
        assert_eq!(built_products(&messages, &manifest, &bin, ".wasm").unwrap(), [(0, PathBuf::from("/t/wasm32-wasip1/release/engine.wasm"))]);
        assert_eq!(built_products(&messages, &manifest, &lib, ".wasm").unwrap(), [(0, PathBuf::from("/t/wasm32-wasip1/release/deps/engine.wasm"))]);
        // A cargo that names no `executable` for WebAssembly: the binary's
        // record still has its file.
        let unnamed = record(&["bin"], &["/t/release/engine.wasm", "/t/release/engine.d"], None);
        assert_eq!(built_products(&unnamed, &manifest, &bin, ".wasm").unwrap(), [(0, PathBuf::from("/t/release/engine.wasm"))]);
        assert!(built_products(&unnamed, &manifest, &lib, ".wasm").unwrap_err().contains("no library `engine`"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_summary_lines_up() {
        let project = Project { name: "demo".into(), version: "1.0.0".into(), bins: strings(&["demo"]), ..Project::default() };
        let plan = plan(&["--targets", "macos-arm64,windows-x64"], &project).unwrap();
        let artifact = Artifact { name: "demo-1.0.0-aarch64-apple-darwin.tar.gz".into(), path: "/work/dist/x".into(), size: 312_400, sha256: "9f86d081884c7d65".repeat(4) };
        let outcomes = [Outcome { secs: 1.26, result: Ok(vec![artifact]) }, Outcome { secs: 12.0, result: Err("build failed (exit code 101)".into()) }];
        let expected = [
            "  target                  artifact                                    size  sha256         time  status",
            "  aarch64-apple-darwin    demo-1.0.0-aarch64-apple-darwin.tar.gz  312.4 kB  9f86d081884c   1.3s  ok",
            "  x86_64-pc-windows-msvc  -                                              -  -             12.0s  FAILED: build failed (exit code 101)",
            "",
        ];
        assert_eq!(summary_table(&plan, &outcomes), expected.join("\n"));
        let json = result_json(&plan, &outcomes, Some(Path::new("/work/dist/SHA256SUMS")));
        assert_eq!(json["ok"], false);
        assert_eq!(json["checksums"], "/work/dist/SHA256SUMS");
        assert_eq!(json["targets"][0]["status"], "ok");
        assert_eq!(json["targets"][0]["build_secs"], 1.26);
        assert_eq!(json["targets"][0]["artifacts"][0]["size"], 312_400);
        assert_eq!(json["targets"][0]["artifacts"][0]["sha256"], "9f86d081884c7d65".repeat(4));
        assert_eq!(json["targets"][0]["error"], Value::Null);
        assert_eq!(json["targets"][1]["status"], "failed");
        assert_eq!(json["targets"][1]["error"], "build failed (exit code 101)");
        assert_eq!(json["targets"][1]["artifacts"], json!([]));
    }

    fn cross(args: &[&str]) -> Result<Option<String>, String> {
        let resolver = Resolver { host: &|| ARM_MAC.to_string(), known: &known };
        cross_args(&strings(args), &resolver).map(|cargo| cargo.map(|args| args.join(" ")))
    }

    #[test]
    fn cross_is_a_cargo_command_for_a_target() {
        let run = |args: &[&str]| cross(args).unwrap().unwrap();
        assert_eq!(run(&["linux-musl"]), "build --target aarch64-unknown-linux-musl");
        assert_eq!(run(&["wasm32"]), "build --target wasm32-unknown-unknown");
        assert_eq!(run(&["wasm32", "--release"]), "build --target wasm32-unknown-unknown --release");
        assert_eq!(run(&["linux-x64", "test", "--release", "--", "--nocapture"]), "test --target x86_64-unknown-linux-musl --release -- --nocapture");
        assert_eq!(run(&["--target", "wasi", "check", "-p", "app"]), "check --target wasm32-wasip1 -p app");
        assert_eq!(run(&["--target=windows-x64"]), "build --target x86_64-pc-windows-msvc");
        assert_eq!(run(&["check", "--target", "x86_64-unknown-linux-gnu"]).as_str(), "check --target x86_64-unknown-linux-gnu");
        assert_eq!(run(&["+nightly", "macos-x64", "run"]), "+nightly run --target x86_64-apple-darwin");
        assert_eq!(run(&["macos-arm64,linux-x64", "build"]), "build --target aarch64-apple-darwin --target x86_64-unknown-linux-musl");
        // A target after `--` is the program's.
        assert_eq!(run(&["wasi", "run", "--", "--target", "x"]), "run --target wasm32-wasip1 -- --target x");
        // No target: the options of `forge dist`.
        assert_eq!(cross(&[]).unwrap(), None);
        assert_eq!(cross(&["--targets", "all-desktop", "--dry-run"]).unwrap(), None);
        assert_eq!(cross(&["--dry-run", "--", "--target", "x"]).unwrap(), None);
        assert!(cross(&["build"]).unwrap_err().contains("unknown target `build`"));
        assert_eq!(run(&["linux-x64", "--target", "wasi"]), "build --target x86_64-unknown-linux-musl --target wasm32-wasip1");
        assert!(cross(&["--target", "plan9"]).unwrap_err().contains("unknown target `plan9`"));
        assert!(cross(&["--target"]).unwrap_err().contains("missing value for --target"));
        assert!(cross(&["--target", "--release"]).unwrap_err().contains("missing value for --target"));
        // With a `--target`, the first argument is a target by the rules of
        // `--target` itself: a list too, and a subcommand is not.
        assert_eq!(run(&["macos-arm64,linux-x64", "--target", "wasi"]), "build --target aarch64-apple-darwin --target x86_64-unknown-linux-musl --target wasm32-wasip1");
        assert_eq!(run(&["HOST", "--target=wasi", "test"]), "test --target aarch64-apple-darwin --target wasm32-wasip1");
        assert_eq!(run(&["test", "--target", "macos-arm64,linux-x64"]), "test --target aarch64-apple-darwin --target x86_64-unknown-linux-musl");
        assert_eq!(run(&["macos-arm64,check", "--target", "wasi"]), "macos-arm64,check --target wasm32-wasip1");
    }
}
