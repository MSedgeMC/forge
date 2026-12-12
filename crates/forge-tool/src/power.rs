//! How much of the machine a build uses (`--power`, `FORGE_POWER`).
//!
//! | mode               | cargo `-j`     | `-Zthreads`          | macOS QoS |
//! |--------------------|----------------|----------------------|-----------|
//! | `eco`, or `auto` on battery | half the P-cores | 1         | utility   |
//! | `auto` on AC (`build`/`test`, desktop or WSL) | cores − min(4, cores/4) (all cores if ≤ 4) | 2 (1 for LLVM units) | default |
//! | `auto` on AC (`check`/`clippy`/`doc`, desktop or WSL) | every core | min(4, cores) (1 for LLVM units) | default |
//! | `max`, or `auto` in CI / headless Linux (incl. containers) on AC | every core | 4 | default |
//!
//! `-j` on the command line, `FORGE_JOBS`, `CARGO_BUILD_JOBS` and cargo's
//! `build.jobs` replace the first, `FORGE_THREADS` the second. The machine's
//! budget, which every `forge` build shares, is in `scheduler.rs`.

use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

/// Cores `auto` leaves to whoever uses the machine.
const RESERVED_CORES: usize = 4;
const TASKPOLICY: &str = "/usr/sbin/taskpolicy";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Eco,
    Max,
}

impl Mode {
    /// `--power`, then `FORGE_POWER`, then `auto`.
    pub fn choose(flag: Option<&str>, env: Option<&str>) -> Result<Mode, String> {
        let (name, value) = match (flag, env.filter(|v| !v.is_empty())) {
            (Some(v), _) => ("--power", v),
            (None, Some(v)) => ("FORGE_POWER", v),
            (None, None) => return Ok(Mode::Auto),
        };
        match value {
            "auto" => Ok(Mode::Auto),
            "eco" => Ok(Mode::Eco),
            "max" => Ok(Mode::Max),
            _ => Err(format!("{name}: `{value}` is not `auto`, `eco` or `max`")),
        }
    }
}

/// What the modes ask about the machine.
pub trait Machine {
    /// The machine runs on its battery. False when that cannot be known.
    fn on_battery(&self) -> bool;
    /// Headless CI runner (no interactive user sharing the machine).
    fn in_ci(&self) -> bool {
        false
    }
    /// Headless server, VM, or container (Linux without a graphical session,
    /// outside WSL) where reserving cores for desktop responsiveness is
    /// unnecessary.
    fn headless(&self) -> bool {
        false
    }
    fn cores(&self) -> usize;
    fn p_cores(&self) -> usize;
}

/// Standard environment variables set by headless CI runners.
const CI_VARS: &[&str] = &[
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
    "TRAVIS",
    "BITBUCKET_BUILD_NUMBER",
];

fn ci_env(var: impl Fn(&str) -> Option<String>) -> bool {
    CI_VARS.iter().any(|name| {
        var(name).is_some_and(|v| {
            let v = v.trim();
            !v.is_empty() && !v.eq_ignore_ascii_case("false") && v != "0"
        })
    })
}

/// On Linux, a host or container without a graphical session (`DISPLAY` /
/// `WAYLAND_DISPLAY`) and outside WSL (`WSL_DISTRO_NAME` / `WSL_INTEROP`) is
/// headless rather than an interactive desktop. Containers (`/.dockerenv`,
/// `container=...`) already have their CPU budget bounded by the container
/// runtime/cgroups (reflected in `std::thread::available_parallelism`), so
/// reserving cores again inside a headless container would under-use its
/// allocation compared to Cargo.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_headless(var: impl Fn(&str) -> Option<String>) -> bool {
    !["DISPLAY", "WAYLAND_DISPLAY", "WSL_DISTRO_NAME", "WSL_INTEROP"]
        .iter()
        .any(|name| var(name).is_some_and(|v| !v.trim().is_empty()))
}

pub struct Host;

impl Machine for Host {
    fn in_ci(&self) -> bool {
        ci_env(|name| std::env::var(name).ok())
    }

    fn headless(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            linux_headless(|name| std::env::var(name).ok())
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    fn on_battery(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            if let Some(on_batt) = macos_on_battery() {
                return on_batt;
            }
            Command::new("/usr/bin/pmset")
                .args(["-g", "batt"])
                .output()
                .is_ok_and(|out| out.status.success() && draws_from_battery(&String::from_utf8_lossy(&out.stdout)))
        }
        #[cfg(target_os = "linux")]
        {
            linux_on_battery(Path::new(POWER_SUPPLY))
        }
        #[cfg(windows)]
        {
            windows_on_battery()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            false
        }
    }

    fn cores(&self) -> usize {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    }

    fn p_cores(&self) -> usize {
        // A process limited to fewer cores has no more P-cores than that.
        #[cfg(target_os = "linux")]
        let p_cores = std::fs::read_to_string(HYBRID_P_CORES).ok().and_then(|list| cpu_list_len(&list));
        #[cfg(windows)]
        let p_cores = windows_processor_cores().and_then(|records| windows_p_cores(&records));
        #[cfg(not(any(target_os = "linux", windows)))]
        let p_cores = sysctl_int(c"hw.perflevel0.physicalcpu");
        p_cores.map_or(self.cores(), |n| n.min(self.cores()))
    }
}

/// Where Linux lists the machine's power sources.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const POWER_SUPPLY: &str = "/sys/class/power_supply";

/// The performance cores of a hybrid Intel CPU, as a CPU list (`0-7`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const HYBRID_P_CORES: &str = "/sys/devices/cpu_core/cpus";

/// Linux runs on its battery when no mains adapter (or USB-C supply) is
/// online and a system battery is discharging. A desktop, a server or a
/// container without `/sys/class/power_supply` is on mains.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_on_battery(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let read = |dir: &Path, name: &str| std::fs::read_to_string(dir.join(name)).map(|v| v.trim().to_owned()).unwrap_or_default();
    let (mut external, mut discharging) = (false, false);
    for entry in entries.flatten() {
        let supply = entry.path();
        match read(&supply, "type").as_str() {
            // `scope` is `Device` for a mouse's or a headset's battery.
            "Battery" if read(&supply, "scope") != "Device" => discharging |= read(&supply, "status") == "Discharging",
            "Mains" | "USB" | "USB_C" | "USB_PD" | "Wireless" => external |= read(&supply, "online") == "1",
            _ => {}
        }
    }
    discharging && !external
}

/// The number of CPUs in a Linux CPU list (`0-3,8,10-11`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cpu_list_len(list: &str) -> Option<usize> {
    let list = list.trim();
    if list.is_empty() {
        return None;
    }
    list.split(',').try_fold(0usize, |n, range| {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let (first, last): (usize, usize) = (first.trim().parse().ok()?, last.trim().parse().ok()?);
        n.checked_add(last.checked_sub(first)?)?.checked_add(1)
    }).filter(|&n| n > 0)
}

/// Windows runs on its battery when the AC line is offline and the system
/// has a battery (`GetSystemPowerStatus`). A desktop reports no system
/// battery; an unknown line status counts as mains.
#[cfg(windows)]
fn windows_on_battery() -> bool {
    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    unsafe extern "system" {
        fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
    }
    let mut status = SystemPowerStatus::default();
    // SAFETY: the call fills the structure it is given, nothing else.
    let known = unsafe { GetSystemPowerStatus(&mut status) } != 0;
    known && windows_battery_status(status.ac_line_status, status.battery_flag)
}

/// `ACLineStatus` 0 is offline (1 online, 255 unknown). `BatteryFlag` 128
/// is "no system battery", 255 unknown.
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_battery_status(ac_line_status: u8, battery_flag: u8) -> bool {
    ac_line_status == 0 && battery_flag != 255 && battery_flag & 128 == 0
}

/// `GetLogicalProcessorInformationEx(RelationProcessorCore)`: one record
/// per physical core.
#[cfg(windows)]
fn windows_processor_cores() -> Option<Vec<u8>> {
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    // SAFETY: a null buffer of length 0 only asks for the size needed.
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    // The records hold pointer-sized masks: keep the buffer aligned for them.
    let mut buffer = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `buffer` holds at least `len` bytes; the call writes at most `len`.
    if len == 0 || unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer.as_mut_ptr().cast(), &mut len) } == 0 {
        return None;
    }
    let bytes: Vec<u8> = buffer.iter().flat_map(|w| w.to_ne_bytes()).take(len as usize).collect();
    Some(bytes)
}

/// The logical processors of the cores in the highest efficiency class: a
/// hybrid CPU's performance cores, counted like Linux's `cpu_core/cpus`.
/// `None` where every core is in the same class, or the records do not
/// parse.
///
/// Each `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` record: `Relationship`
/// (u32), `Size` (u32), then a `PROCESSOR_RELATIONSHIP`: `Flags` (u8),
/// `EfficiencyClass` (u8), 20 reserved bytes, `GroupCount` (u16) and, at
/// offset 32, that many `GROUP_AFFINITY` (a pointer-sized mask, a u16
/// group and three reserved u16).
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_p_cores(records: &[u8]) -> Option<usize> {
    let cores = windows_cores(records)?;
    let top = cores.iter().map(|&(class, _)| class).max()?;
    if cores.iter().all(|&(class, _)| class == top) {
        return None;
    }
    Some(cores.iter().filter(|&&(class, _)| class == top).map(|&(_, n)| n).sum()).filter(|&n| n > 0)
}

/// Each core's efficiency class and number of logical processors.
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_cores(mut records: &[u8]) -> Option<Vec<(u8, usize)>> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const MASK: usize = size_of::<usize>();
    const GROUP_AFFINITY: usize = MASK + 8;
    let u32_at = |b: &[u8], at: usize| Some(u32::from_ne_bytes(b.get(at..at + 4)?.try_into().ok()?));
    let mut cores = Vec::new();
    while !records.is_empty() {
        let size = u32_at(records, 4)? as usize;
        let record = records.get(..size).filter(|_| size >= 32)?;
        if u32_at(record, 0)? == RELATION_PROCESSOR_CORE {
            let class = record[9];
            let groups = u16::from_ne_bytes([record[30], record[31]]) as usize;
            let masks = record.get(32..32 + groups * GROUP_AFFINITY)?;
            let logical: u32 = masks.as_chunks::<GROUP_AFFINITY>().0.iter()
                .map(|group| usize::from_ne_bytes(group[..MASK].try_into().unwrap()).count_ones())
                .sum();
            cores.push((class, logical as usize));
        }
        records = &records[size..];
    }
    Some(cores)
}

/// Fast macOS battery check via IOKit (`IOPSCopyPowerSourcesInfo`), avoiding a
/// ~8-15 ms `pmset -g batt` subprocess on every `auto` invocation.
///
/// The frameworks are opened here, not linked: every rustc wrapper process
/// would load them at startup for nothing (see `crate::framework`).
#[cfg(target_os = "macos")]
fn macos_on_battery() -> Option<bool> {
    use crate::framework::Framework;
    use std::ffi::{CStr, c_char, c_void};
    type CopyPowerSourcesInfo = unsafe extern "C" fn() -> *const c_void;
    type GetProvidingPowerSourceType = unsafe extern "C" fn(snapshot: *const c_void) -> *const c_void;
    type Release = unsafe extern "C" fn(cf: *const c_void);
    type StringGetCString = unsafe extern "C" fn(the_string: *const c_void, buffer: *mut c_char, buffer_size: isize, encoding: u32) -> u8;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    let iokit = Framework::open(c"/System/Library/Frameworks/IOKit.framework/IOKit")?;
    let core_foundation = Framework::open(c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")?;
    // SAFETY: IOKit / CoreFoundation C API, each symbol with its documented
    // signature, with null checks and matching CFRelease.
    unsafe {
        let copy_power_sources_info: CopyPowerSourcesInfo = iokit.symbol(c"IOPSCopyPowerSourcesInfo")?;
        let get_providing_power_source_type: GetProvidingPowerSourceType = iokit.symbol(c"IOPSGetProvidingPowerSourceType")?;
        let release: Release = core_foundation.symbol(c"CFRelease")?;
        let string_get_c_string: StringGetCString = core_foundation.symbol(c"CFStringGetCString")?;
        let info = copy_power_sources_info();
        if info.is_null() {
            return None;
        }
        let kind = get_providing_power_source_type(info);
        let mut buf = [0 as c_char; 64];
        let on_batt = if !kind.is_null()
            && string_get_c_string(kind, buf.as_mut_ptr(), buf.len() as isize, K_CF_STRING_ENCODING_UTF8) != 0
        {
            Some(CStr::from_ptr(buf.as_ptr()).to_bytes() == b"Battery Power")
        } else {
            None
        };
        release(info);
        on_batt
    }
}

/// `pmset -g batt` starts with `Now drawing from 'Battery Power'`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn draws_from_battery(pmset: &str) -> bool {
    pmset.lines().any(|l| l.starts_with("Now drawing from") && l.contains("'Battery Power'"))
}

#[cfg(target_os = "macos")]
fn sysctl_int(name: &std::ffi::CStr) -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let mut value: c_int = 0;
    let mut len = size_of::<c_int>();
    // SAFETY: `value` is `len` bytes, and nothing is set.
    let failed = unsafe { sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0) };
    (failed == 0 && len == size_of::<c_int>() && value > 0).then_some(value as usize)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn sysctl_int(_: &std::ffi::CStr) -> Option<usize> {
    None
}

/// What a mode gives a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub jobs: usize,
    /// `-Zthreads`, and the same for the units LLVM generates code for
    /// (which have their own threads, one per codegen unit).
    pub threads: usize,
    pub llvm_threads: usize,
    /// Run the compilers at the utility quality of service.
    pub background: bool,
}

impl Budget {
    fn max_budget(cores: usize) -> Budget {
        let threads = cores.min(4);
        Budget { jobs: cores, threads, llvm_threads: threads, background: false }
    }

    #[cfg(test)]
    pub fn of(mode: Mode, machine: &impl Machine) -> Budget {
        Self::of_for(mode, false, machine)
    }

    pub fn of_for(mode: Mode, frontend_check: bool, machine: &impl Machine) -> Budget {
        let cores = machine.cores().max(1);
        match mode {
            Mode::Max => Self::max_budget(cores),
            Mode::Auto if machine.in_ci() => Self::max_budget(cores),
            Mode::Auto if !machine.on_battery() => {
                if machine.headless() {
                    Self::max_budget(cores)
                } else if frontend_check {
                    // Frontend-only commands (`check`, `c`, `clippy`, `doc`, `d`,
                    // `rustdoc`, `fix`) are short bursts without heavy backend
                    // codegen: use full AC concurrency while keeping
                    // `llvm_threads = 1` so proc-macros and build scripts share
                    // K1 store keys with `forge build`.
                    Budget { jobs: cores, threads: cores.min(4), llvm_threads: 1, background: false }
                } else {
                    // Reserve up to RESERVED_CORES proportionally on larger hosts so
                    // 2-4 core desktop/WSL hosts are never throttled to -j 1.
                    let reserved = if cores <= 4 { 0 } else { (cores / 4).min(RESERVED_CORES) };
                    let jobs = cores.saturating_sub(reserved).max(1);
                    Budget { jobs, threads: jobs.min(2), llvm_threads: 1, background: false }
                }
            }
            Mode::Auto | Mode::Eco => Budget { jobs: (machine.p_cores() / 2).max(1), threads: 1, llvm_threads: 1, background: true },
        }
    }

    /// `FORGE_THREADS`: the same for every unit (`0` and `1`: off).
    pub fn with_threads(mut self, threads: Option<&str>) -> Result<Budget, String> {
        if let Some(v) = threads.filter(|v| !v.is_empty()) {
            let n: usize = v.trim().parse().map_err(|_| format!("FORGE_THREADS: `{v}` is not a number"))?;
            (self.threads, self.llvm_threads) = (n.max(1), n.max(1));
        }
        Ok(self)
    }
}

/// Where a job count can come from, besides the mode.
#[derive(Default)]
pub struct JobSettings<'a> {
    /// `-j` / `--jobs`.
    pub flag: Option<&'a str>,
    /// `FORGE_JOBS`.
    pub forge: Option<&'a str>,
    /// Cargo's `build.jobs`: `CARGO_BUILD_JOBS` or its configuration.
    pub cargo: Option<&'a str>,
    /// Cargo is given a jobserver from outside (`make`, a build script): it
    /// ignores `-j`, with a warning.
    pub jobserver: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Jobs {
    pub count: usize,
    /// Cargo has to be told (`-j <count>`).
    pub forward: bool,
    /// The user's number, not the mode's.
    pub explicit: bool,
}

impl Jobs {
    pub fn choose(s: &JobSettings, budget: &Budget, cores: usize) -> Result<Jobs, String> {
        let explicit = |count, forward| Ok(Jobs { count, forward: forward && !s.jobserver, explicit: true });
        let mode = |forward| Ok(Jobs { count: budget.jobs, forward: forward && !s.jobserver, explicit: false });
        let given = |v: Option<&str>| v.map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
        if let Some(v) = given(s.flag) {
            // (What cargo does not understand, it says so itself.)
            return jobs(&v, cores).map_or(mode(false), |n| explicit(n, false));
        }
        if let Some(v) = given(s.forge) {
            let n = jobs(&v, cores).ok_or_else(|| format!("FORGE_JOBS: `{v}` is not a number of jobs"))?;
            return explicit(n, true);
        }
        match given(s.cargo) {
            Some(v) => jobs(&v, cores).map_or(mode(false), |n| explicit(n, false)),
            None => mode(true),
        }
    }
}

/// A job count the way cargo reads it: negative ones are relative to the
/// number of cores.
fn jobs(v: &str, cores: usize) -> Option<usize> {
    if v == "default" {
        return Some(cores);
    }
    match v.parse::<i32>().ok()? {
        0 => None,
        n if n > 0 => Some(n as usize),
        n => Some(cores.saturating_sub(n.unsigned_abs() as usize).max(1)),
    }
}

/// Is there a jobserver in the environment cargo would use? A pipe only
/// counts if cargo inherits it: make closes it for a recipe that is not
/// marked `+`, whose variables still name it, and cargo then makes its own.
pub fn inherited_jobserver(var: impl Fn(&str) -> Option<String>) -> bool {
    let Some(flags) = ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().find_map(|v| var(v)) else { return false };
    // (As in make, the last one wins.)
    let auth = flags.split_whitespace().rev().find_map(|f| f.strip_prefix("--jobserver-auth=").or_else(|| f.strip_prefix("--jobserver-fds=")));
    auth.is_some_and(|auth| match auth.split_once(',') {
        Some((read, write)) if !auth.starts_with("fifo:") => [read, write].iter().all(|fd| fd.parse().is_ok_and(is_inherited_pipe)),
        _ => true,
    })
}

/// Is `fd` a pipe the programs this process starts will have too? (The
/// number of one that was closed can have been used again, by a file of ours.)
#[cfg(unix)]
fn is_inherited_pipe(fd: i32) -> bool {
    // SAFETY: both only ask about the descriptor, which may be closed, and
    // `stat` is plain data.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        let mut stat: libc::stat = std::mem::zeroed();
        flags >= 0 && flags & libc::FD_CLOEXEC == 0 && libc::fstat(fd, &mut stat) == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFIFO
    }
}

#[cfg(not(unix))]
fn is_inherited_pipe(_: i32) -> bool {
    true
}

pub fn can_clamp() -> bool {
    cfg!(target_os = "macos") && Path::new(TASKPOLICY).exists()
}

/// `cmd`, at the utility quality of service: the scheduler keeps it off the
/// P-cores' highest clocks. Programs it starts are clamped too. The standard
/// streams are not copied.
///
/// `taskpolicy` is one of the system's protected programs, to which the
/// kernel does not let `DYLD_*` variables through, and cargo needs one (see
/// `run_cargo`): `env`, which it runs, sets them again. Both replace
/// themselves with what they run: the process, and how it ends, are `cmd`'s.
pub fn clamped(cmd: &Command) -> Command {
    let mut vars: std::collections::BTreeMap<OsString, OsString> = std::env::vars_os().collect();
    let mut out = Command::new(TASKPOLICY);
    for (name, value) in cmd.get_envs() {
        match value {
            Some(value) => {
                out.env(name, value);
                vars.insert(name.into(), value.into());
            }
            None => {
                out.env_remove(name);
                vars.remove(name);
            }
        }
    }
    if let Some(dir) = cmd.get_current_dir() {
        out.current_dir(dir);
    }
    out.args(["-c", "utility", "/usr/bin/env"]);
    for (name, value) in vars {
        if name.to_str().is_some_and(|n| n.starts_with("DYLD_")) {
            let mut set = name;
            set.push("=");
            set.push(value);
            out.arg(set);
        }
    }
    out.arg(cmd.get_program()).args(cmd.get_args());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_cpu_lists_count_their_cpus() {
        assert_eq!(cpu_list_len("0-7\n"), Some(8));
        assert_eq!(cpu_list_len("0-3,8,10-11"), Some(7));
        assert_eq!(cpu_list_len("5"), Some(1));
        for bad in ["", "\n", "x", "3-1", "0-", "1,,2"] {
            assert_eq!(cpu_list_len(bad), None, "{bad:?}");
        }
        // A list whose length does not fit in a usize is not a list.
        assert_eq!(cpu_list_len(&format!("0-{}", usize::MAX)), None);
        assert_eq!(cpu_list_len(&format!("0-{},0-{}", usize::MAX / 2, usize::MAX / 2)), None);
    }

    #[test]
    fn linux_power_supplies_say_when_the_battery_is_used() {
        let dir = crate::store::test_dir("power-supply");
        let supply = |name: &str, fields: &[(&str, &str)]| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            for (field, value) in fields {
                std::fs::write(d.join(field), format!("{value}\n")).unwrap();
            }
        };
        // No power supplies (a server, a container): mains.
        assert!(!linux_on_battery(&dir));
        assert!(!linux_on_battery(&dir.join("missing")));
        supply("BAT0", &[("type", "Battery"), ("status", "Discharging"), ("scope", "System")]);
        assert!(linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        assert!(linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "1")]);
        assert!(!linux_on_battery(&dir));
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        supply("ucsi-source-psy-0", &[("type", "USB"), ("online", "1")]);
        assert!(!linux_on_battery(&dir));
        std::fs::remove_dir_all(dir.join("ucsi-source-psy-0")).unwrap();
        supply("BAT0", &[("type", "Battery"), ("status", "Charging")]);
        assert!(!linux_on_battery(&dir));
        // A wireless mouse's battery is not the machine's.
        supply("BAT0", &[("type", "Battery"), ("status", "Full")]);
        supply("hid-mouse-battery", &[("type", "Battery"), ("status", "Discharging"), ("scope", "Device")]);
        assert!(!linux_on_battery(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// One `RelationProcessorCore` record the way Windows lays it out.
    fn core_record(class: u8, mask: usize) -> Vec<u8> {
        let size = 32 + size_of::<usize>() + 8;
        let mut r = vec![0u8; size];
        r[0..4].copy_from_slice(&0u32.to_ne_bytes());
        r[4..8].copy_from_slice(&(size as u32).to_ne_bytes());
        r[9] = class;
        r[30..32].copy_from_slice(&1u16.to_ne_bytes());
        r[32..32 + size_of::<usize>()].copy_from_slice(&mask.to_ne_bytes());
        r
    }

    #[test]
    fn windows_efficiency_classes_pick_the_performance_cores() {
        // A hybrid laptop: 6 P-cores with two threads each, 8 E-cores.
        let mut hybrid: Vec<u8> = (0..6).flat_map(|i| core_record(1, 0b11 << (2 * i))).collect();
        hybrid.extend((12..20).flat_map(|i| core_record(0, 1 << i)));
        assert_eq!(windows_p_cores(&hybrid), Some(12));
        // Every core alike: no answer, so the caller uses every core.
        let uniform: Vec<u8> = (0..6).flat_map(|i| core_record(0, 0b11 << (2 * i))).collect();
        assert_eq!(windows_p_cores(&uniform), None);
        assert_eq!(windows_p_cores(&[]), None);
        // A record whose size runs past the buffer, or is too small.
        assert_eq!(windows_p_cores(&hybrid[..hybrid.len() - 1]), None);
        let mut bad = core_record(1, 1);
        bad[4..8].copy_from_slice(&8u32.to_ne_bytes());
        assert_eq!(windows_p_cores(&bad), None);
        // Records of another relationship are skipped.
        let mut other = core_record(5, usize::MAX);
        other[0..4].copy_from_slice(&2u32.to_ne_bytes());
        hybrid.extend(other);
        assert_eq!(windows_p_cores(&hybrid), Some(12));
    }

    #[test]
    fn windows_power_status_says_when_the_battery_is_used() {
        assert!(windows_battery_status(0, 0));
        assert!(windows_battery_status(0, 8 | 2));
        assert!(!windows_battery_status(1, 8));
        assert!(!windows_battery_status(255, 0));
        // A desktop: no system battery, whatever the line says.
        assert!(!windows_battery_status(0, 128));
        assert!(!windows_battery_status(0, 255));
    }

    #[cfg(windows)]
    #[test]
    fn windows_host_reports_cores_and_power() {
        let cores = Host.cores();
        let p_cores = Host.p_cores();
        assert!(p_cores >= 1 && p_cores <= cores, "{p_cores} of {cores}");
        // Every logical processor this process may use is in a core.
        let records = windows_processor_cores().unwrap();
        let logical: usize = windows_cores(&records).unwrap().iter().map(|&(_, n)| n).sum();
        assert!(logical >= cores, "{logical} logical processors in the records, {cores} available");
        let _ = Host.on_battery();
    }

    struct Fake {
        battery: bool,
        ci: bool,
        headless: bool,
        cores: usize,
        p_cores: usize,
    }

    impl Machine for Fake {
        fn on_battery(&self) -> bool {
            self.battery
        }
        fn in_ci(&self) -> bool {
            self.ci
        }
        fn headless(&self) -> bool {
            self.headless
        }
        fn cores(&self) -> usize {
            self.cores
        }
        fn p_cores(&self) -> usize {
            self.p_cores
        }
    }

    /// An M4 Pro.
    const M4: Fake = Fake { battery: false, ci: false, headless: false, cores: 14, p_cores: 10 };

    #[test]
    fn the_flag_wins_over_the_variable_and_the_default_is_auto() {
        assert_eq!(Mode::choose(None, None), Ok(Mode::Auto));
        assert_eq!(Mode::choose(None, Some("")), Ok(Mode::Auto));
        assert_eq!(Mode::choose(None, Some("eco")), Ok(Mode::Eco));
        assert_eq!(Mode::choose(Some("max"), Some("eco")), Ok(Mode::Max));
        assert_eq!(Mode::choose(Some("auto"), Some("eco")), Ok(Mode::Auto));
        assert_eq!(Mode::choose(Some("turbo"), None).unwrap_err(), "--power: `turbo` is not `auto`, `eco` or `max`");
        assert!(Mode::choose(None, Some("ECO")).unwrap_err().starts_with("FORGE_POWER"));
        assert!(Mode::choose(Some(""), None).is_err());
    }

    #[test]
    fn budgets_follow_the_power_source() {
        let battery = Fake { battery: true, ..M4 };
        let ci = Fake { ci: true, ..M4 };
        let eco = Budget { jobs: 5, threads: 1, llvm_threads: 1, background: true };
        assert_eq!(Budget::of(Mode::Eco, &M4), eco);
        assert_eq!(Budget::of(Mode::Eco, &battery), eco);
        assert_eq!(Budget::of(Mode::Eco, &ci), eco);
        assert_eq!(Budget::of(Mode::Auto, &battery), eco);
        assert_eq!(Budget::of(Mode::Auto, &M4), Budget { jobs: 11, threads: 2, llvm_threads: 1, background: false });
        let max = Budget { jobs: 14, threads: 4, llvm_threads: 4, background: false };
        assert_eq!(Budget::of(Mode::Max, &M4), max);
        assert_eq!(Budget::of(Mode::Max, &battery), max);
        assert_eq!(Budget::of(Mode::Auto, &ci), max);
        // 16+ cores still cap the interactive reservation at RESERVED_CORES (4).
        let big = Fake { battery: false, ci: false, headless: false, cores: 24, p_cores: 16 };
        assert_eq!(Budget::of(Mode::Auto, &big), Budget { jobs: 20, threads: 2, llvm_threads: 1, background: false });
    }

    #[test]
    fn check_commands_use_full_ac_concurrency_with_shared_llvm_threads() {
        let battery = Fake { battery: true, ..M4 };
        let ci = Fake { ci: true, ..M4 };
        let headless = Fake { headless: true, ..M4 };

        let check_ac = Budget::of_for(Mode::Auto, true, &M4);
        let codegen_ac = Budget::of_for(Mode::Auto, false, &M4);
        assert_eq!(check_ac, Budget { jobs: 14, threads: 4, llvm_threads: 1, background: false });
        assert_eq!(codegen_ac, Budget { jobs: 11, threads: 2, llvm_threads: 1, background: false });
        // Proc-macros and build scripts built under `check` must keep the same
        // `llvm_threads` as `build` so they share K1 store keys.
        assert_eq!(check_ac.llvm_threads, codegen_ac.llvm_threads);

        // Small hosts cap `-Zthreads` at `cores`.
        for cores in [1, 2, 3, 4, 6, 8] {
            let m = Fake { battery: false, ci: false, headless: false, cores, p_cores: cores };
            assert_eq!(
                Budget::of_for(Mode::Auto, true, &m),
                Budget { jobs: cores, threads: cores.min(4), llvm_threads: 1, background: false },
                "cores={cores}"
            );
        }

        // Battery, explicit eco, max, CI, and headless Linux are unchanged.
        let eco = Budget { jobs: 5, threads: 1, llvm_threads: 1, background: true };
        assert_eq!(Budget::of_for(Mode::Auto, true, &battery), eco);
        assert_eq!(Budget::of_for(Mode::Eco, true, &M4), eco);
        let max = Budget { jobs: 14, threads: 4, llvm_threads: 4, background: false };
        assert_eq!(Budget::of_for(Mode::Max, true, &M4), max);
        assert_eq!(Budget::of_for(Mode::Auto, true, &ci), max);
        assert_eq!(Budget::of_for(Mode::Auto, true, &headless), max);
    }

    #[test]
    fn small_machines_and_ci_use_all_cores() {
        for (cores, expected_auto_jobs) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 4), (6, 5), (8, 6)] {
            let m = Fake { battery: false, ci: false, headless: false, cores, p_cores: 1 };
            assert_eq!(
                Budget::of(Mode::Auto, &m),
                Budget { jobs: expected_auto_jobs, threads: expected_auto_jobs.min(2), llvm_threads: 1, background: false },
                "cores={cores}"
            );
            assert_eq!(Budget::of(Mode::Eco, &m).jobs, 1);
            assert_eq!(Budget::of(Mode::Max, &m).jobs, cores);
            assert_eq!(Budget::of(Mode::Max, &m).threads, cores.min(4));
            let ci = Fake { ci: true, ..m };
            assert_eq!(Budget::of(Mode::Auto, &ci), Budget::of(Mode::Max, &ci), "ci cores={cores}");
        }
    }

    #[test]
    fn headless_linux_vms_use_full_cores_on_ac_but_respect_battery_and_eco() {
        for (cores, desktop_jobs) in [(6, 5), (8, 6), (16, 12)] {
            let desktop = Fake { battery: false, ci: false, headless: false, cores, p_cores: cores };
            let vm = Fake { headless: true, ..desktop };
            let tty_laptop = Fake { battery: true, ..vm };
            assert_eq!(Budget::of(Mode::Auto, &desktop), Budget { jobs: desktop_jobs, threads: 2, llvm_threads: 1, background: false });
            assert_eq!(Budget::of(Mode::Auto, &vm), Budget { jobs: cores, threads: 4, llvm_threads: 4, background: false });
            // Battery still switches auto to eco, even without a display server.
            assert_eq!(Budget::of(Mode::Auto, &tty_laptop), Budget { jobs: cores / 2, threads: 1, llvm_threads: 1, background: true });
            // Explicit --power eco still applies on headless VMs.
            assert_eq!(Budget::of(Mode::Eco, &vm), Budget { jobs: cores / 2, threads: 1, llvm_threads: 1, background: true });
        }
    }

    #[test]
    fn linux_headless_detection() {
        let with = |vars: &[(&str, &str)]| linux_headless(|name| vars.iter().find(|&&(k, _)| k == name).map(|&(_, v)| v.to_string()));
        assert!(with(&[]));
        assert!(with(&[("DISPLAY", "")]));
        assert!(with(&[("DISPLAY", "   ")]));
        assert!(with(&[("WAYLAND_DISPLAY", "")]));
        assert!(with(&[("WSL_DISTRO_NAME", "")]));
        assert!(with(&[("WSL_INTEROP", "  ")]));
        // Headless containers without a display server or WSL are headless.
        assert!(with(&[("container", "")]));
        assert!(with(&[("container", "docker")]));
        assert!(with(&[("container", "podman")]));
        assert!(with(&[("container", "oci")]));
        assert!(with(&[("container", "lxc")]));
        // Desktop sessions and WSL are excluded from headless mode, even in containers.
        assert!(!with(&[("DISPLAY", ":0")]));
        assert!(!with(&[("WAYLAND_DISPLAY", "wayland-0")]));
        assert!(!with(&[("WSL_DISTRO_NAME", "Ubuntu")]));
        assert!(!with(&[("WSL_INTEROP", "/run/WSL/123_interop")]));
        assert!(!with(&[("container", "docker"), ("DISPLAY", ":0")]));
        assert!(!with(&[("container", "podman"), ("WAYLAND_DISPLAY", "wayland-0")]));
        assert!(!with(&[("container", "docker"), ("WSL_DISTRO_NAME", "Ubuntu")]));
        assert!(!with(&[("container", "docker"), ("WSL_INTEROP", "/run/WSL/123_interop")]));
    }

    #[test]
    fn auto_budget_checks_battery_at_most_once() {
        use std::cell::Cell;
        struct Counting {
            battery: bool,
            headless: bool,
            calls: Cell<usize>,
        }
        impl Machine for Counting {
            fn on_battery(&self) -> bool {
                self.calls.set(self.calls.get() + 1);
                self.battery
            }
            fn headless(&self) -> bool {
                self.headless
            }
            fn cores(&self) -> usize {
                14
            }
            fn p_cores(&self) -> usize {
                10
            }
        }
        for (battery, headless) in [(false, false), (false, true), (true, false), (true, true)] {
            let m = Counting { battery, headless, calls: Cell::new(0) };
            let _ = Budget::of(Mode::Auto, &m);
            assert_eq!(m.calls.get(), 1, "battery={battery} headless={headless}");
        }
    }

    #[test]
    fn ci_env_detection() {
        let with = |k: &'static str, v: &'static str| ci_env(|name| (name == k).then(|| v.to_string()));
        assert!(with("CI", "true"));
        assert!(with("CI", "1"));
        assert!(with("GITHUB_ACTIONS", "true"));
        assert!(with("GITLAB_CI", "true"));
        assert!(!with("CI", ""));
        assert!(!with("CI", "false"));
        assert!(!with("CI", "FALSE"));
        assert!(!with("CI", "0"));
        assert!(!ci_env(|_| None));
    }

    #[test]
    fn forge_threads_replaces_every_unit_s() {
        let auto = Budget::of(Mode::Auto, &M4);
        let set = |v| auto.with_threads(Some(v)).map(|b| (b.threads, b.llvm_threads, b.jobs));
        assert_eq!(set("6"), Ok((6, 6, 11)));
        assert_eq!(set("0"), Ok((1, 1, 11)));
        assert_eq!(set(""), Ok((2, 1, 11)));
        assert!(set("all").is_err());
        assert_eq!(auto.with_threads(None), Ok(auto));
    }

    #[test]
    fn pmset_says_where_the_power_comes_from() {
        assert!(draws_from_battery("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t90%; discharging; 3:09 remaining present: true\n"));
        assert!(!draws_from_battery("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t90%; charging; present: true\n"));
        // A desktop, and something that is not `pmset`.
        assert!(!draws_from_battery("Now drawing from 'AC Power'\n"));
        assert!(!draws_from_battery(""));
        assert!(!draws_from_battery("'Battery Power'"));
    }

    #[test]
    fn the_host_answers() {
        assert!(Host.cores() >= 1);
        assert!((1..=Host.cores()).contains(&Host.p_cores()));
        let _ = Host.on_battery();
    }

    #[test]
    fn jobs_are_forwarded_unless_the_user_chose() {
        let budget = Budget::of(Mode::Auto, &M4);
        let choose = |s: JobSettings| Jobs::choose(&s, &budget, 14).map(|j| (j.count, j.forward, j.explicit));
        let none = JobSettings::default;
        assert_eq!(choose(none()), Ok((11, true, false)));
        assert_eq!(choose(JobSettings { flag: Some("3"), forge: Some("7"), cargo: Some("9"), ..none() }), Ok((3, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("-2"), ..none() }), Ok((12, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("-99"), ..none() }), Ok((1, false, true)));
        assert_eq!(choose(JobSettings { flag: Some("default"), ..none() }), Ok((14, false, true)));
        // Cargo's own error.
        assert_eq!(choose(JobSettings { flag: Some("x"), ..none() }), Ok((11, false, false)));
        assert_eq!(choose(JobSettings { forge: Some("7"), cargo: Some("9"), ..none() }), Ok((7, true, true)));
        assert!(choose(JobSettings { forge: Some("0"), ..none() }).is_err());
        assert_eq!(choose(JobSettings { cargo: Some("9"), ..none() }), Ok((9, false, true)));
        assert_eq!(choose(JobSettings { cargo: Some(""), ..none() }), Ok((11, true, false)));
        // Set, to what only cargo knows.
        assert_eq!(choose(JobSettings { cargo: Some("?"), ..none() }), Ok((11, false, false)));
        // Cargo would warn that it ignores `-j`.
        assert_eq!(choose(JobSettings { jobserver: true, ..none() }), Ok((11, false, false)));
        assert_eq!(choose(JobSettings { jobserver: true, forge: Some("7"), ..none() }), Ok((7, false, true)));
    }

    #[test]
    fn jobservers_are_recognized() {
        let inherited = |name: &'static str, value: &'static str| inherited_jobserver(|v| (v == name).then(|| value.to_string()));
        assert!(inherited("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x"));
        assert!(inherited("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/tmp/x,y"));
        assert!(inherited("CARGO_MAKEFLAGS", "-j --jobserver-auth=a_semaphore"));
        assert!(!inherited("MAKEFLAGS", "-k"));
        assert!(!inherited("PATH", "--jobserver-auth=fifo:/tmp/x"));
    }

    #[cfg(unix)]
    #[test]
    fn a_pipe_jobserver_is_one_that_is_open_and_inherited() {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        let inherited = |flags: String| inherited_jobserver(|v| (v == "MAKEFLAGS").then(|| flags.clone()));
        let auth = |r: i32, w: i32| format!(" -j8 --jobserver-fds={r},{w} --jobserver-auth={r},{w}");
        // Far from the numbers other tests of this process are given.
        let high = |fd: &dyn AsRawFd| {
            // SAFETY: a new descriptor, which is ours.
            let new = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD, 150) };
            assert!(new >= 150);
            unsafe { OwnedFd::from_raw_fd(new) }
        };
        let (read, write) = std::io::pipe().unwrap();
        // Ours alone: cargo will not have these.
        assert!(!inherited(auth(read.as_raw_fd(), write.as_raw_fd())));
        let (r, w) = (high(&read), high(&write));
        let (rn, wn) = (r.as_raw_fd(), w.as_raw_fd());
        assert!(inherited(auth(rn, wn)));
        assert!(inherited(format!("--jobserver-fds={rn},{wn}")));
        // The last one wins.
        assert!(!inherited(format!("--jobserver-auth={rn},{wn} --jobserver-auth=-2,-2")));
        // Open, and something else.
        let file = high(&std::fs::File::open("/dev/null").unwrap());
        assert!(!inherited(auth(file.as_raw_fd(), wn)));
        for bad in ["-2,-2", "x,y", ",", "99999999999,4"] {
            assert!(!inherited(format!("--jobserver-auth={bad}")), "{bad}");
        }
        // One end closed, then both.
        drop(w);
        assert!(!inherited(auth(rn, wn)));
        drop(r);
        assert!(!inherited(auth(rn, wn)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_clamped_command_keeps_its_environment_and_its_end() {
        use std::os::unix::process::ExitStatusExt;
        if !can_clamp() {
            return;
        }
        // A program of the system would lose the variable: this test binary,
        // which `clamped_child` turns into the child, does not. (A copy of
        // /bin/sh is killed by the launch constraints of recent macOS, and
        // reported with a crash dialog.)
        let dir = crate::store::test_dir("clamped");
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "power::tests::clamped_child", "--ignored", "--nocapture", "--test-threads=1", "a b"])
            .env("__FORGE_CLAMPED_CHILD", "1")
            .env("DYLD_FALLBACK_LIBRARY_PATH", "/x y")
            .env("OTHER", "o")
            .env_remove("HOME")
            .current_dir(&dir);
        let out = clamped(&cmd).output().unwrap();
        let dir_name = dir.file_name().unwrap().to_string_lossy();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
        let line = text.lines().find_map(|l| l.split_once("clamped child: ").map(|(_, rest)| rest)).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(line, format!("a b|/x y|o|unset|{dir_name}"));
        assert_eq!(clamped(Command::new("/bin/sh").args(["-c", "exit 7"])).status().unwrap().code(), Some(7));
        assert_eq!(clamped(Command::new("/bin/sh").args(["-c", "kill -9 $$"])).status().unwrap().signal(), Some(9));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// What `a_clamped_command_keeps_its_environment_and_its_end` runs.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "the child of a_clamped_command_keeps_its_environment_and_its_end"]
    fn clamped_child() {
        if std::env::var_os("__FORGE_CLAMPED_CHILD").is_none() {
            return;
        }
        let var = |name| std::env::var(name).unwrap_or_else(|_| "unset".into());
        let cwd = std::env::current_dir().unwrap();
        println!(
            "clamped child: {}|{}|{}|{}|{}",
            std::env::args().next_back().unwrap(),
            var("DYLD_FALLBACK_LIBRARY_PATH"),
            var("OTHER"),
            var("HOME"),
            cwd.file_name().unwrap().to_string_lossy()
        );
    }
}
