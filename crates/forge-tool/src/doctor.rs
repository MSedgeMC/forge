//! `forge doctor`: whether the installation works, and how to fix it.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::front::{self, Marker, Source, Toolchain, project_toolchain};
use crate::store::{self, ResolvedStore, Store, human};
use crate::wrapper::{self, HOST_TARGET};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Pass,
    /// Forge works, less well than it could.
    Warn,
    /// Builds do not get the Forge backend, or fail.
    Fail,
}

#[derive(Debug)]
pub struct Check {
    level: Level,
    what: &'static str,
    found: String,
    /// What to do about it.
    fix: Option<String>,
}

impl Check {
    fn new(level: Level, what: &'static str, found: impl Into<String>) -> Check {
        Check { level, what, found: found.into(), fix: None }
    }

    fn fix(mut self, fix: impl Into<String>) -> Check {
        self.fix = Some(fix.into());
        self
    }
}

impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<9}  {}", self.what, self.found)?;
        match &self.fix {
            Some(fix) => write!(f, "\n           {fix}"),
            None => Ok(()),
        }
    }
}

/// The first `name` on PATH that can be run.
fn on_path(name: &str) -> Option<PathBuf> {
    let dirs: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
    #[cfg(unix)]
    return crate::native_cache::find(&dirs, name.as_ref());
    #[cfg(not(unix))]
    dirs.iter().map(|d| d.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))).find(|p| p.is_file())
}

fn path_hint(dir: &Path) -> String {
    let dir = dir.display();
    if cfg!(windows) {
        return format!("$env:Path = \"{dir};$env:Path\"");
    }
    let shell = std::env::var("SHELL").unwrap_or_default();
    match shell.rsplit('/').next() {
        Some("fish") => format!("fish_add_path --move {dir}"),
        Some(sh @ ("zsh" | "bash")) => format!("export PATH=\"{dir}:$PATH\"   # in ~/.{sh}rc"),
        _ => format!("export PATH=\"{dir}:$PATH\"   # in your shell's profile"),
    }
}

pub fn install_hint(toolchain: &str) -> String {
    format!("rustup toolchain install {toolchain} --profile minimal")
}

/// Is `forge` the one `forge setup` installed (or this one)?
pub fn forge_on_path() -> Option<Check> {
    const WHAT: &str = "PATH";
    let bin = store::forge_home().join("bin");
    let installed = bin.join(format!("forge{}", std::env::consts::EXE_SUFFIX));
    let installed_here = installed.is_file();
    let same = |a: &Path, b: &Path| a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    let running = |found: &Path| std::env::current_exe().is_ok_and(|exe| same(found, &exe));
    Some(match on_path("forge") {
        Some(found) if installed_here && same(&found, &installed) => Check::new(Level::Pass, WHAT, found.display().to_string()),
        // This forge, a tool manager's say: the copy need not come first.
        Some(found) if installed_here && running(&found) => {
            Check::new(Level::Pass, WHAT, format!("{} (this forge; `forge setup` keeps a copy in {})", found.display(), bin.display()))
        }
        // Foundry has a `forge` too.
        Some(found) if installed_here => {
            Check::new(Level::Warn, WHAT, format!("`forge` is {}, not {}", found.display(), installed.display())).fix(path_hint(&bin))
        }
        None if installed_here => Check::new(Level::Warn, WHAT, format!("{} is not on PATH", bin.display())).fix(path_hint(&bin)),
        Some(found) if running(&found) => Check::new(Level::Pass, WHAT, format!("{} (not installed by `forge setup`)", found.display())),
        Some(found) => Check::new(Level::Warn, WHAT, format!("`forge` is {}, another program", found.display())).fix("forge setup"),
        None => Check::new(Level::Warn, WHAT, "no `forge` on PATH").fix("forge setup"),
    })
}

/// ccache, for the C and C++ of build scripts, or the built-in cache that
/// takes its place (see `native_cache.rs`).
#[cfg(not(unix))]
pub fn ccache() -> Option<Check> {
    None
}

#[cfg(unix)]
pub fn ccache() -> Option<Check> {
    const WHAT: &str = "ccache";
    let built_in = |why: &str| Check::new(Level::Pass, WHAT, format!("{why}: C and C++ objects are cached in {}", crate::native_objects::default_root().display()));
    let setting = std::env::var_os("FORGE_NATIVE_CACHE");
    Some(if setting.as_deref() == Some(std::ffi::OsStr::new("0")) {
        Check::new(Level::Pass, WHAT, "off (FORGE_NATIVE_CACHE=0)")
    } else if setting.as_deref() == Some(std::ffi::OsStr::new("1")) {
        built_in("not used (FORGE_NATIVE_CACHE=1)")
    } else if let Some(found) = on_path("ccache") {
        Check::new(Level::Pass, WHAT, found.display().to_string())
    } else {
        built_in("not on PATH")
    })
}

fn first_line(version: &str) -> &str {
    version.lines().next().unwrap_or("?")
}

/// What a build without `+toolchain` would use, and why.
fn toolchain(tc: &Result<Toolchain, String>, marker: Option<&Marker>) -> Check {
    const WHAT: &str = "toolchain";
    let install = format!(
        "rustup toolchain install {}, then build the plugin and run `forge setup`",
        crate::self_update::STABLE_TOOLCHAIN
    );
    // Whatever a build gets instead: the plugin's toolchain is broken.
    if let Some(pinned) = marker.and_then(|m| m.toolchain.as_deref())
        && !front::toolchain_chosen()
        && let Some(tool) = front::missing_tool(&front::rustup_home(), pinned)
    {
        return Check::new(Level::Fail, WHAT, format!("the pinned {pinned} has no working {tool}"))
            .fix(format!("rustup toolchain uninstall {pinned} && {}", install_hint(pinned)));
    }
    let tc = match tc {
        Ok(tc) => tc,
        Err(why) => return Check::new(Level::Fail, WHAT, why).fix(install),
    };
    let name = tc.name().unwrap_or_else(|| tc.rustc.display().to_string());
    let why = match tc.source {
        Source::ForgeCargo => "FORGE_CARGO",
        Source::Argument => "+toolchain",
        Source::Env => "RUSTUP_TOOLCHAIN",
        Source::Project => "project rust-toolchain",
        Source::Default => "rustup default",
        Source::Marker => "pinned by `forge setup`",
        Source::Plugin => "the one the plugin links against",
        Source::Nightly => "floating",
        Source::Rustup => "rustup's choice",
        Source::Path => "PATH / environment",
    };
    let found = format!("{name} ({why}): {}", first_line(&tc.version));
    if let Some(why) = front::host_mismatch(tc.host()) {
        return Check::new(Level::Fail, WHAT, format!("{found}: {why}")).fix(install);
    }
    let floating = matches!(name.as_str(), "nightly" | "stable" | "beta");
    if (matches!(tc.source, Source::Marker | Source::Project) && !floating) || tc.source.chosen() {
        return Check::new(Level::Pass, WHAT, found);
    }
    if tc.source == Source::Path && marker.and_then(|m| m.toolchain.as_deref()).is_none() {
        return Check::new(Level::Pass, WHAT, found);
    }
    if tc.source == Source::Default {
        let pinned_ok = !floating
            || marker
                .and_then(|m| m.toolchain.as_deref())
                .is_some_and(|p| front::toolchain_installed(&front::rustup_home(), p));
        if pinned_ok {
            return Check::new(Level::Pass, WHAT, found);
        }
    }
    match marker.and_then(|m| m.toolchain.as_deref()) {
        Some(pinned) if pinned != name => Check::new(Level::Warn, WHAT, format!("{found}; the pinned {pinned} is not installed")).fix(install_hint(pinned)),
        _ => Check::new(Level::Warn, WHAT, format!("{found}; no pinned toolchain, `rustup update` can disable the plugin")).fix("forge setup"),
    }
}

fn project(tc: &Toolchain, dir: &Path) -> Option<Check> {
    const WHAT: &str = "project";
    let (file, channel) = project_toolchain(dir)?;
    let name = tc.name().unwrap_or_default();
    let found = format!("{} asks for {channel}", file.display());
    let full = format!("{name}-{HOST_TARGET}");
    let matches_release = tc.release().is_some_and(|r| channel == r || channel == format!("{r}-{HOST_TARGET}"));
    Some(if channel == name || channel == full || matches_release {
        Check::new(Level::Pass, WHAT, found)
    } else {
        Check::new(Level::Warn, WHAT, format!("{found}; `forge` builds with {}", if name.is_empty() { first_line(&tc.version) } else { &name }))
            .fix(format!("`forge +{channel} build` uses the project's (with LLVM, unless it is the plugin's rustc)"))
    })
}

/// Compiling commands run the toolchain's `cargo` (`build`); every other
/// one (`clean`, `metadata`, `tree`, ...) runs `pass_through`, which is
/// `$CARGO_HOME/bin/cargo`. They only agree when that is rustup's proxy.
fn cargo(build: &Path, pass_through: &Path, rustup: &Path) -> Option<Check> {
    const WHAT: &str = "cargo";
    if !pass_through.is_file() || front::same_program(pass_through, build) || front::same_program(pass_through, rustup) {
        return None;
    }
    let found = format!(
        "`forge build` and the other compiling commands run {}; `forge clean`, `forge metadata` and other cargo commands run {}, which is not rustup's proxy",
        build.display(),
        pass_through.display()
    );
    Some(Check::new(Level::Warn, WHAT, found).fix("set FORGE_CARGO to the cargo every `forge` command should run"))
}

fn plugin_label(path: &Path) -> String {
    if let Some(m) = Marker::read(path)
        && let Some(tc) = m.toolchain
    {
        return tc;
    }
    if let Some(parent) = path.parent().and_then(Path::file_name).and_then(|n| n.to_str())
        && parent != "backend"
    {
        return parent.to_owned();
    }
    path.display().to_string()
}

/// Safe removal hint for a foreign-host plugin: only suggest `rm -r` on a
/// per-toolchain slot directory inside `backend/`, never on a shared directory
/// such as `backend/` itself or the `forge` binary's directory.
fn foreign_remove_cmd(foreign: &Path) -> String {
    if let Some(dir) = foreign.parent()
        && dir.parent().and_then(Path::file_name).is_some_and(|n| n == "backend")
    {
        return format!("rm -r {}", dir.display());
    }
    let marker = front::version_marker(foreign);
    if marker.is_file() {
        format!("rm {} {}", foreign.display(), marker.display())
    } else {
        format!("rm {}", foreign.display())
    }
}

/// How to get a plugin when none is installed: the `forge setup` of a
/// release downloads its own; a build from source has none to download.
fn missing_plugin_fix(channel: &str) -> &'static str {
    match channel {
        "stable" | "nightly" => "forge setup   # downloads this release's backend and checks it",
        _ => BUILD_PLUGIN,
    }
}

const BUILD_PLUGIN: &str = "cargo build --release -p rustc_codegen_forge -p forge-tool && target/release/forge setup   # in Forge's checkout";

fn plugin(tc: &Result<Toolchain, String>, plugin: Option<&Path>, marker: Option<&Marker>, others: &[PathBuf]) -> Check {
    const WHAT: &str = "plugin";
    let build = BUILD_PLUGIN;
    let Some(plugin) = plugin else {
        return match std::env::var_os("FORGE_BACKEND") {
            Some(p) => Check::new(Level::Fail, WHAT, format!("FORGE_BACKEND: {} is not a file", Path::new(&p).display())).fix(build),
            None => Check::new(Level::Fail, WHAT, "not installed: everything is compiled with LLVM")
                .fix(missing_plugin_fix(&crate::self_update::BuildInfo::current().channel)),
        };
    };
    let path = plugin.display();
    if let Some(why) = front::untrusted_plugin(plugin) {
        let level = if front::allow_untrusted_plugin() { Level::Warn } else { Level::Fail };
        return Check::new(level, WHAT, why)
            .fix("make the plugin and its directories writable by you only (chmod go-w), or set FORGE_ALLOW_UNTRUSTED_BACKEND=1");
    }
    let Ok(tc) = tc else { return Check::new(Level::Fail, WHAT, format!("{path}: no rustc to load it")) };
    if let Some(why) = front::plugin_mismatch(plugin, tc) {
        let check = Check::new(Level::Fail, WHAT, format!("{path}: {why}"));
        // The marker is wrong, not the toolchain.
        if marker.is_some_and(|m| m.built_for(tc)) {
            return check.fix("forge setup");
        }
        return match marker.and_then(|m| m.toolchain.as_deref()) {
            Some(_) if tc.source.chosen() => check.fix("build without selecting a toolchain (RUSTUP_TOOLCHAIN, FORGE_CARGO) to use the plugin's"),
            Some(pinned) if Some(pinned) != tc.name().as_deref() => check.fix(install_hint(pinned)),
            _ => check.fix(build),
        };
    }
    let extra = if others.is_empty() {
        String::new()
    } else {
        let labels: Vec<String> = others.iter().map(|p| plugin_label(p)).collect();
        format!(" (+{} other installed: {})", labels.len(), labels.join(", "))
    };
    match (front::plugin_links_to(plugin, tc), marker) {
        (_, Some(_)) => {
            // Left behind by a toolchain for another machine (x64 on Apple silicon).
            if let Some(foreign) = others.iter().find(|p| Marker::read(p).is_some_and(|m| m.foreign())) {
                Check::new(
                    Level::Warn,
                    WHAT,
                    format!("{path}, built for this rustc{extra}; {} is for another machine, nothing here loads it", foreign.display()),
                )
                .fix(foreign_remove_cmd(foreign))
            } else {
                Check::new(Level::Pass, WHAT, format!("{path}, built for this rustc{extra}"))
            }
        }
        (Some(_), None) => Check::new(Level::Warn, WHAT, format!("{path}, built for this rustc, has no marker{extra}")).fix("forge setup"),
        (None, None) => Check::new(Level::Warn, WHAT, format!("{path} does not say which rustc it was built for{extra}")).fix("forge setup"),
    }
}

fn store_check(resolved: &ResolvedStore, target: Option<&Path>) -> Check {
    const WHAT: &str = "store";
    let path = resolved.path.display();
    let source = resolved.source.label();
    let usable = Store::open(&resolved.path).and_then(|store| store.check_writable().map(|()| store));
    match usable {
        Ok(store) => {
            let st = store.status();
            let summary = format!(
                "{path}: {} units, {} files ({}), reused {} times ({source})",
                st.units,
                st.blobs,
                human(st.blob_bytes),
                st.hits
            );
            if let Some(target) = target
                && store::link_mode() != store::LinkMode::Copy
                && store::different_filesystems(&resolved.path, target)
            {
                Check::new(
                    Level::Warn,
                    WHAT,
                    format!("{summary}; store and {} are on different filesystems (reflinks disabled)", target.display()),
                )
                .fix("move the store onto the same filesystem: `forge store config set --project <path>` (or `forge store config set <path>`)")
            } else {
                Check::new(Level::Pass, WHAT, summary)
            }
        }
        Err(e) => Check::new(Level::Fail, WHAT, format!("cannot write to {path} ({source}): {e}"))
            .fix("fix its permissions, set FORGE_STORE, or run `forge store config set <path>`"),
    }
}

/// Is this process an x64 one that Rosetta runs on Apple silicon?
/// `__FORGE_ROSETTA=0|1` decides instead, for the tests.
fn under_rosetta() -> bool {
    match std::env::var("__FORGE_ROSETTA").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => translated(),
    }
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn translated() -> bool {
    let mut translated: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated and `translated` is `len` bytes.
    let ok = unsafe {
        libc::sysctlbyname(c"sysctl.proc_translated".as_ptr(), (&raw mut translated).cast(), &mut len, std::ptr::null_mut(), 0)
    };
    ok == 0 && translated == 1
}

#[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
fn translated() -> bool {
    false
}

/// The machine `forge` runs on, and what loads the plugin there.
fn host(host: &str, plugin: &str, rosetta: bool) -> Check {
    const WHAT: &str = "host";
    if wrapper::is_linux_gnu_host(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: native Linux host, rustc loads {plugin}"))
    } else if rosetta {
        // rustup's default host is x64 on Apple silicon: its toolchains, and
        // the `forge` they build, work but run translated.
        Check::new(Level::Warn, WHAT, format!("{host} under Rosetta: rustc loads {plugin}, translated and slower than native"))
            .fix("rustup set default-host aarch64-apple-darwin, reinstall the toolchains, then rebuild Forge and run `forge setup`")
    } else if wrapper::host_supported(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: rustc loads {plugin}"))
    } else {
        Check::new(Level::Fail, WHAT, format!("{host}: the Forge plugin does not run here, everything is compiled with LLVM"))
            .fix(format!("build on {}", wrapper::NATIVE_HOSTS.join(", ")))
    }
}

/// Linux hosts: rustc links with the system's C compiler driver (`cc`),
/// which a slim container image may not have.
fn linux_linker(host: &str, cc: Option<&Path>) -> Option<Check> {
    const WHAT: &str = "linker";
    wrapper::is_linux_gnu_host(host).then(|| match cc {
        Some(cc) => Check::new(Level::Pass, WHAT, cc.display().to_string()),
        None => Check::new(Level::Fail, WHAT, "no `cc` on PATH: rustc cannot link executables, build scripts or proc-macros")
            .fix("install a C toolchain (Debian/Ubuntu: apt install gcc libc6-dev; Fedora: dnf install gcc)"),
    })
}

/// Windows x64 hosts: the backend is opt-in there.
fn windows(host: &str, enabled: bool) -> Option<Check> {
    const WHAT: &str = "windows";
    wrapper::is_experimental_windows(host).then(|| {
        if enabled {
            return Check::new(Level::Pass, WHAT, "FORGE_EXPERIMENTAL_WINDOWS=1");
        }
        let found = format!("FORGE_EXPERIMENTAL_WINDOWS is not 1: everything for {host} is compiled with LLVM");
        Check::new(Level::Fail, WHAT, found).fix(format!("{}: $env:FORGE_EXPERIMENTAL_WINDOWS = \"1\"", wrapper::WINDOWS_OPT_IN))
    })
}

/// The wasm32 targets whose standard library the toolchain in `sysroot`
/// has (`rustup target add`), by name.
fn wasm_stds(sysroot: &Path) -> Vec<String> {
    let rustlib = sysroot.join("lib/rustlib");
    let mut found: Vec<String> = std::fs::read_dir(&rustlib)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|target| wrapper::is_wasm32(target) && rustlib.join(target).join("lib").is_dir())
        .collect();
    found.sort();
    found
}

/// WASI 0.2 (`wasm32-wasip2`): its standard library is installed apart
/// from the other wasm32 targets', and what it links is a component, which
/// Node's WASI (the runner of `wasm32-wasip1` modules) refuses. `stds` are
/// the wasm32 standard libraries of the toolchain rustup names `toolchain`.
/// Not reported when nothing shows that WebAssembly is built here: no
/// wasm32 standard library and no `wasmtime`.
fn wasip2(toolchain: Option<&str>, stds: &[String], wasmtime: Option<&Path>) -> Option<Check> {
    const WHAT: &str = "wasip2";
    const TARGET: &str = "wasm32-wasip2";
    let installed = stds.iter().any(|target| target == TARGET);
    Some(match (installed, wasmtime) {
        (true, Some(wasmtime)) => Check::new(Level::Pass, WHAT, format!("{TARGET} standard library installed; {} runs its components", wasmtime.display())),
        (true, None) => Check::new(
            Level::Warn,
            WHAT,
            format!("{TARGET} standard library installed, but no `wasmtime` on PATH: its components are built and cannot be run here (Node's WASI only runs wasm32-wasip1 modules)"),
        )
        .fix("install wasmtime (https://wasmtime.dev), or set `target.wasm32-wasip2.runner` in a cargo config"),
        (false, None) if stds.is_empty() => return None,
        (false, _) => {
            let seen = match (stds.is_empty(), wasmtime) {
                (false, _) => format!("the toolchain has {}", stds.join(", ")),
                (true, Some(wasmtime)) => format!("`wasmtime` is {}", wasmtime.display()),
                (true, None) => unreachable!("handled above"),
            };
            let toolchain = toolchain.map(|name| format!(" --toolchain {name}")).unwrap_or_default();
            Check::new(Level::Pass, WHAT, format!("no {TARGET} standard library ({seen}): `--target {TARGET}` does not build until it is installed"))
                .fix(format!("rustup target add{toolchain} {TARGET}"))
        }
    })
}

/// `forge doctor`. Exits with 1 if the installation is broken.
pub fn run(args: &[String]) -> i32 {
    if let [help] = args
        && (help == "-h" || help == "--help")
    {
        println!("usage: forge doctor");
        return 0;
    }
    if !args.is_empty() {
        eprintln!("usage: forge doctor");
        return 2;
    }
    let tc = front::find_toolchain(None);
    let plugins = front::find_plugins();
    let found = match &tc {
        Ok(tc) => front::find_plugin_for(tc),
        Err(_) => plugins.first().cloned(),
    };
    let others: Vec<PathBuf> = plugins.into_iter().filter(|p| found.as_ref() != Some(p)).collect();
    let marker = found.as_deref().and_then(Marker::read);
    let mut checks: Vec<Check> = forge_on_path().into_iter().collect();
    checks.push(host(HOST_TARGET, front::plugin_file_name(std::env::consts::OS), under_rosetta()));
    checks.push(toolchain(&tc, marker.as_ref()));
    if let (Ok(tc), Ok(dir)) = (&tc, std::env::current_dir()) {
        checks.extend(project(tc, &dir));
    }
    if let Ok(tc) = &tc
        && std::env::var_os("FORGE_CARGO").is_none_or(|v| v.is_empty())
    {
        checks.extend(cargo(tc.cargo(), &front::proxy("cargo"), &front::proxy("rustup")));
    }
    checks.push(plugin(&tc, found.as_deref(), marker.as_ref(), &others));
    checks.extend(windows(HOST_TARGET, wrapper::supported_target(HOST_TARGET)));
    checks.extend(linux_linker(HOST_TARGET, on_path("cc").as_deref()));
    if let Ok(tc) = &tc {
        checks.extend(wasip2(tc.name().as_deref(), &wasm_stds(tc.sysroot()), on_path("wasmtime").as_deref()));
    }
    checks.extend(ccache());
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let target = front::project_target_dir(&cwd);
    checks.push(store_check(&resolved, Some(&target)));
    for check in &checks {
        let level = match check.level {
            Level::Pass => "pass",
            Level::Warn => "warn",
            Level::Fail => "FAIL",
        };
        println!("{level}  {}", check.to_string().replace('\n', "\n      "));
    }
    let count = |level| checks.iter().filter(|c| c.level == level).count();
    let (warned, failed) = (count(Level::Warn), count(Level::Fail));
    match failed {
        0 => println!("\nForge works ({warned} warning{}).", if warned == 1 { "" } else { "s" }),
        _ => println!("\nForge is broken: {failed} failed, {warned} warning{}.", if warned == 1 { "" } else { "s" }),
    }
    (failed > 0) as i32
}

#[cfg(test)]
mod tests {
    use std::fs;
    use super::*;

    #[test]
    fn a_release_is_told_that_setup_downloads_its_backend() {
        for channel in ["stable", "nightly"] {
            let fix = missing_plugin_fix(channel);
            assert!(fix.starts_with("forge setup ") && fix.contains("downloads"), "{channel}: {fix}");
        }
        for channel in ["dev", "nix"] {
            assert_eq!(missing_plugin_fix(channel), BUILD_PLUGIN, "{channel}");
        }
    }

    #[test]
    fn checks_print_on_one_line_and_the_fix_below() {
        assert_eq!(Check::new(Level::Pass, "store", "here").to_string(), "store      here");
        assert_eq!(Check::new(Level::Warn, "ccache", "no").fix("do").to_string(), "ccache     no\n           do");
    }

    #[test]
    fn help_is_not_an_unknown_argument() {
        for help in ["--help", "-h"] {
            assert_eq!(run(&[help.to_string()]), 0, "{help}");
        }
        assert_eq!(run(&["--fix".to_string()]), 2);
    }

    #[test]
    fn windows_x64_hosts_are_told_to_opt_in() {
        for host in ["x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc"] {
            let off = windows(host, false).unwrap();
            assert_eq!(off.level, Level::Fail);
            assert!(off.to_string().contains("FORGE_EXPERIMENTAL_WINDOWS=1"), "{off}");
            assert_eq!(windows(host, true).unwrap().level, Level::Pass);
        }
        assert!(windows("aarch64-apple-darwin", true).is_none() && windows("aarch64-apple-darwin", false).is_none());
    }

    #[test]
    fn linux_gnu_hosts_are_native_and_need_a_linker() {
        for linux in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let check = host(linux, "librustc_codegen_forge.so", false);
            assert_eq!(check.level, Level::Pass);
            assert!(check.to_string().contains("native Linux host") && check.to_string().contains(".so"), "{check}");
            assert_eq!(linux_linker(linux, Some(Path::new("/usr/bin/cc"))).unwrap().level, Level::Pass);
            let missing = linux_linker(linux, None).unwrap();
            assert_eq!(missing.level, Level::Fail);
            assert!(missing.to_string().contains("apt install gcc"), "{missing}");
            // Not opt-in, unlike Windows.
            assert!(windows(linux, false).is_none());
        }
        for mac in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
            assert_eq!(host(mac, "librustc_codegen_forge.dylib", false).level, Level::Pass, "{mac}");
        }
        let translated = host("x86_64-apple-darwin", "librustc_codegen_forge.dylib", true);
        assert_eq!(translated.level, Level::Warn);
        assert!(translated.to_string().contains("rustup set default-host aarch64-apple-darwin"), "{translated}");
        assert!(linux_linker("aarch64-apple-darwin", None).is_none());
        for other in ["riscv64gc-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
            let check = host(other, "p", false);
            assert_eq!(check.level, Level::Fail, "{other}");
            assert!(check.to_string().contains("aarch64-unknown-linux-gnu"), "{check}");
            assert!(linux_linker(other, None).is_none());
        }
    }

    #[test]
    fn wasip2_reports_a_missing_standard_library_and_a_missing_wasmtime() {
        let stds = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
        let wasmtime = Path::new("/usr/local/bin/wasmtime");
        // Nothing of WebAssembly here: not a line.
        assert!(wasip2(Some("nightly-2026-11-13"), &[], None).is_none());
        assert!(wasip2(None, &[], None).is_none());

        // Installed, with something to run its components.
        let ready = wasip2(Some("nightly-2026-11-13"), &stds(&["wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2"]), Some(wasmtime)).unwrap();
        assert_eq!(ready.level, Level::Pass);
        assert_eq!(ready.to_string(), "wasip2     wasm32-wasip2 standard library installed; /usr/local/bin/wasmtime runs its components");

        // Installed, nothing to run them.
        let no_runner = wasip2(Some("nightly-2026-11-13"), &stds(&["wasm32-wasip2"]), None).unwrap();
        assert_eq!(no_runner.level, Level::Warn);
        let text = no_runner.to_string();
        assert!(text.starts_with("wasip2     wasm32-wasip2 standard library installed, but no `wasmtime` on PATH"), "{text}");
        assert!(text.ends_with("\n           install wasmtime (https://wasmtime.dev), or set `target.wasm32-wasip2.runner` in a cargo config"), "{text}");

        // Not installed where the other wasm32 targets are, or where
        // `wasmtime` is: how to install it, and not a warning.
        let other_stds = wasip2(Some("nightly-2026-11-13"), &stds(&["wasm32-unknown-unknown", "wasm32-wasip1"]), None).unwrap();
        assert_eq!(other_stds.level, Level::Pass);
        assert_eq!(
            other_stds.to_string(),
            "wasip2     no wasm32-wasip2 standard library (the toolchain has wasm32-unknown-unknown, wasm32-wasip1): `--target wasm32-wasip2` does not build until it is installed\n           \
             rustup target add --toolchain nightly-2026-11-13 wasm32-wasip2"
        );
        let only_wasmtime = wasip2(None, &[], Some(wasmtime)).unwrap();
        assert_eq!(only_wasmtime.level, Level::Pass);
        assert_eq!(
            only_wasmtime.to_string(),
            "wasip2     no wasm32-wasip2 standard library (`wasmtime` is /usr/local/bin/wasmtime): `--target wasm32-wasip2` does not build until it is installed\n           \
             rustup target add wasm32-wasip2"
        );
        // WASI 0.3 is another target.
        let p3 = wasip2(None, &stds(&["wasm32-wasip3"]), Some(wasmtime)).unwrap();
        assert!(p3.to_string().contains("no wasm32-wasip2 standard library (the toolchain has wasm32-wasip3)"), "{p3}");
    }

    #[test]
    fn the_wasm32_standard_libraries_of_a_toolchain_are_listed() {
        let dir = store::test_dir("doctor-wasm-stds");
        assert!(wasm_stds(&dir).is_empty());
        let rustlib = dir.join("lib/rustlib");
        for target in ["wasm32-wasip2", "wasm32-unknown-unknown", "aarch64-apple-darwin", "wasm64-unknown-unknown"] {
            fs::create_dir_all(rustlib.join(target).join("lib")).unwrap();
        }
        // A directory rustup left without a library, and a file.
        fs::create_dir_all(rustlib.join("wasm32-wasip1")).unwrap();
        fs::write(rustlib.join("wasm32-wasip3"), "").unwrap();
        assert_eq!(wasm_stds(&dir), ["wasm32-unknown-unknown", "wasm32-wasip2"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_store_probe_leaves_every_other_file_alone() {
        let root = store::test_dir("store-probe");
        let pid = std::process::id();
        let tmp = root.join(store::STORE_VERSION).join("tmp");
        fs::create_dir_all(&tmp).unwrap();
        // The names a probe or a build of this process could have had.
        let mine = [root.join(format!("doctor-{pid}")), tmp.join(format!("doctor-{pid}")), tmp.join(format!("{pid}-0"))];
        for file in &mine {
            fs::write(file, "mine").unwrap();
        }
        let resolved = ResolvedStore { path: root.clone(), source: store::StoreSource::Default };
        assert_eq!(store_check(&resolved, None).level, Level::Pass);
        for file in &mine {
            assert_eq!(fs::read_to_string(file).unwrap(), "mine");
        }
        assert_eq!(fs::read_dir(&tmp).unwrap().count(), 2);
        // Where the store writes, not its parent.
        fs::remove_dir_all(&tmp).unwrap();
        fs::write(&tmp, "").unwrap();
        assert_eq!(store_check(&resolved, None).level, Level::Fail);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_cargo_home_cargo_other_than_rustup_s_proxy_is_reported() {
        let dir = store::test_dir("doctor-cargo");
        let (rustup, home_cargo, toolchain_cargo) = (dir.join("rustup"), dir.join("cargo"), dir.join("toolchain-cargo"));
        fs::write(&rustup, "rustup").unwrap();
        fs::write(&toolchain_cargo, "toolchain cargo").unwrap();
        // No `$CARGO_HOME/bin/cargo`: `cargo` on PATH, nothing to compare.
        assert!(cargo(&toolchain_cargo, &home_cargo, &rustup).is_none());
        // rustup's proxy, a copy of `rustup`.
        fs::write(&home_cargo, "rustup").unwrap();
        assert!(cargo(&toolchain_cargo, &home_cargo, &rustup).is_none());
        // The toolchain's own cargo.
        assert!(cargo(&toolchain_cargo, &toolchain_cargo, &rustup).is_none());
        // Another cargo.
        fs::write(&home_cargo, "a cargo fork").unwrap();
        let check = cargo(&toolchain_cargo, &home_cargo, &rustup).unwrap();
        assert_eq!(check.level, Level::Warn);
        let text = check.to_string();
        assert!(text.contains(&toolchain_cargo.display().to_string()) && text.contains(&home_cargo.display().to_string()), "{text}");
        assert!(text.contains("FORGE_CARGO"), "{text}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_nearest_toolchain_file_is_the_project_s() {
        let dir = store::test_dir("project-toolchain");
        let inner = dir.join("a/b");
        fs::create_dir_all(&inner).unwrap();
        fs::write(dir.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.90\"\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("rust-toolchain.toml"), "1.90".into())));
        fs::write(dir.join("a/rust-toolchain"), "nightly-2026-11-13\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("a/rust-toolchain"), "nightly-2026-11-13".into())));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn foreign_remove_cmd_only_uses_rm_r_for_backend_slots() {
        let dir = store::test_dir("foreign-remove");
        let slot_dir = dir.join("home/backend/nightly-x86_64");
        let slot_plugin = slot_dir.join(front::PLUGIN);
        fs::create_dir_all(&slot_dir).unwrap();
        fs::write(&slot_plugin, "").unwrap();
        fs::write(front::version_marker(&slot_plugin), "").unwrap();
        assert_eq!(foreign_remove_cmd(&slot_plugin), format!("rm -r {}", slot_dir.display()));

        let top_plugin = dir.join("home/backend").join(front::PLUGIN);
        fs::write(&top_plugin, "").unwrap();
        let top_marker = front::version_marker(&top_plugin);
        fs::write(&top_marker, "").unwrap();
        assert_eq!(foreign_remove_cmd(&top_plugin), format!("rm {} {}", top_plugin.display(), top_marker.display()));

        let bin_dir = dir.join("cargo/bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let sibling_plugin = bin_dir.join(front::PLUGIN);
        fs::write(&sibling_plugin, "").unwrap();
        assert_eq!(foreign_remove_cmd(&sibling_plugin), format!("rm {}", sibling_plugin.display()));
        let sibling_marker = front::version_marker(&sibling_plugin);
        fs::write(&sibling_marker, "").unwrap();
        assert_eq!(foreign_remove_cmd(&sibling_plugin), format!("rm {} {}", sibling_plugin.display(), sibling_marker.display()));

        fs::remove_dir_all(dir).unwrap();
    }
}
