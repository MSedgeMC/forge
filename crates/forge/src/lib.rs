//! Forge facade: IR module in, object file out.
//!
//! ```text
//! verify -> forge_opt::optimize_module -> verify -> per-function codegen
//! (parallel, one CodegenContext per thread) -> object writer
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};

pub use forge_codegen as codegen;
pub use forge_codegen::{CodegenError, CompiledFunction, TargetIsa, TlsModel, TlsOptions, Triple};
pub use forge_ir as ir;
pub use forge_object::neutralize_unlinked_elf_addrsig;
pub use forge_opt::{InlinePolicy, OptLevel};
pub use forge_wasm::features as wasm_features;

/// Profile-guided optimization mode for a module compilation.
#[derive(Clone, Debug, Default)]
pub enum PgoMode {
    #[default]
    Off,
    /// Instrument the module with MST edge counters and emit a self-contained
    /// `.fprof` exit flush routine writing per-module profiles into the
    /// `output_path` directory (overridable at runtime via `FORGE_PGO_GEN_OUT`).
    Gen {
        output_path: String,
        atomic: bool,
    },
    /// Apply a pre-loaded merged `.fprof` profile to guide optimization and
    /// function/block layout.
    Use(std::sync::Arc<ir::pgo::PgoProfile>),
}

#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// LLVM-style target triple, e.g. `aarch64-apple-darwin` or `arm64-apple-macosx11.0.0`.
    pub triple: String,
    pub opt_level: OptLevel,
    /// Run the IR verifier before and after optimization.
    pub verify: bool,
    /// Worker threads for per-function work (0 = available parallelism).
    pub threads: usize,
    /// Put each function in its own section (enables dead-stripping). On
    /// Mach-O every object uses `MH_SUBSECTIONS_VIA_SYMBOLS`, which gives
    /// the same effect, so this flag is currently a no-op there.
    pub function_sections: bool,
    /// `(wrapper, target)` symbol names: calls of the imported `wrapper`
    /// go straight to `target` (after optimization, which knows the
    /// wrappers by name). For wrappers the caller knows to only forward,
    /// such as the allocator shim of the crate being linked.
    pub import_redirects: Vec<(String, String)>,
    /// The allocator entry points, when they are known to end in the C
    /// allocator: calls whose alignment is known to be small enough (after
    /// optimization) call the C function directly.
    pub system_alloc: Option<SystemAlloc>,
    /// Rust statics visible to other input modules but private to the final
    /// executable. Resolve them after optimization to preserve its inlining
    /// decisions for code that remains live.
    pub private_statics: Vec<String>,
    /// How freely shared bodies are copied (see [`InlinePolicy`]).
    pub inline_policy: InlinePolicy,
    /// ELF thread-local models the output allows (the default, general dynamic, is always valid).
    pub tls: TlsOptions,
    /// Static relocation model (`-Crelocation-model=static`): relocated
    /// read-only data on ELF can live in `.rodata` instead of `.data.rel.ro`.
    pub static_reloc: bool,
    /// `-Zno-unique-section-names`: on ELF, per-function and per-object
    /// sections are named `.text`, `.rodata`, ... instead of `.text.<name>`.
    pub no_unique_section_names: bool,
    /// Identical code folding (`-Z merge-functions`, on unless rustc's
    /// MergeFunctions option is `disabled`): functions with the same machine
    /// code share one body, and identical anonymous constants one copy.
    pub fold_identical: bool,
    /// Native Forge PGO mode (`FORGE_PGO_GEN` / `FORGE_PGO_USE`).
    pub pgo: PgoMode,
}

/// Allocator entry points that end in the C allocator the way Rust's
/// `System` does on Unix: `malloc(size)` / `realloc(ptr, new_size)` when
/// `align <= 16 && align <= size`, `free(ptr)` always.
#[derive(Clone, Debug)]
pub struct SystemAlloc {
    /// Symbol names of `alloc(size, align)`, `dealloc(ptr, size, align)`
    /// and `realloc(ptr, old_size, align, new_size)`.
    pub names: [String; 3],
    /// The alignment `malloc` gives blocks of every size (16 on Apple
    /// platforms; 1 when only `align <= size` is known to be enough, and
    /// then a constant size is needed for alignments above 1: a size of
    /// zero is not allowed by the entry points' contract).
    pub malloc_align: u64,
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            triple: Triple::host().text,
            opt_level: OptLevel::O0,
            verify: false,
            threads: 0,
            function_sections: true,
            import_redirects: Vec::new(),
            private_statics: Vec::new(),
            inline_policy: InlinePolicy::Default,
            system_alloc: None,
            tls: TlsOptions::default(),
            static_reloc: false,
            no_unique_section_names: false,
            fold_identical: true,
            pgo: PgoMode::Off,
        }
    }
}

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<CodegenError> for Error {
    fn from(e: CodegenError) -> Self {
        Error(e.to_string())
    }
}

/// Looks up the instruction-set backend for `triple`.
pub fn lookup_isa(triple: &str) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_with_tls(triple, TlsOptions::default())
}

/// [`lookup_isa`] for an output whose thread-locals may use the models `tls` allows.
pub fn lookup_isa_with_tls(triple: &str, tls: TlsOptions) -> Result<Box<dyn TargetIsa>, Error> {
    use codegen::{Arch, OperatingSystem as Os};
    let t = Triple::parse(triple).map_err(Error)?;
    // One arm per supported (architecture, OS) pair: a target without its
    // own ABI and object-format support must be refused, not compiled with
    // another platform's conventions.
    match (t.arch, t.os) {
        (Arch::Aarch64, Os::Darwin | Os::Linux) => Ok(forge_aarch64::isa(t)),
        (Arch::X86_64, Os::Darwin | Os::Linux) => Ok(forge_x86_64::isa_with_tls(t, tls)),
        (Arch::Wasm32, Os::Unknown | Os::Wasi) => Ok(forge_wasm::isa(t)),
        (Arch::X86_64, Os::Windows) if matches!(triple, "x86_64-pc-windows-gnu" | "x86_64-pc-windows-msvc") => {
            if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
                return Err(Error(format!("target `{triple}` is experimental in Forge: set FORGE_EXPERIMENTAL_WINDOWS=1 to use it")));
            }
            Ok(forge_x86_64::isa(t))
        }
        // Windows ARM64 is opt-in while SEH and DLL data support are incomplete.
        (Arch::Aarch64, Os::Windows) if t.text.contains("msvc") => {
            if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").is_ok_and(|v| v == "1") {
                Ok(forge_aarch64::isa(t))
            } else {
                Err(Error(format!(
                    "target `{triple}` is experimental in Forge: set FORGE_EXPERIMENTAL_WINDOWS=1 to use it"
                )))
            }
        }
        _ => Err(Error(format!(
            "target `{triple}` is not supported by Forge yet (supported: aarch64-apple-darwin, aarch64-unknown-linux-gnu, aarch64-unknown-linux-musl, x86_64-apple-darwin, x86_64-unknown-linux-gnu, x86_64-unknown-linux-musl, wasm32-unknown-unknown, wasm32-wasip1, wasm32-wasip1-threads, wasm32-wasip2)"
        ))),
    }
}

static OPT_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CODEGEN_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Time spent optimizing and generating code (instruction selection to
/// object file) by the compilations of this process so far, summed over
/// threads: the phases `forge timings` reports.
pub fn phase_times() -> (std::time::Duration, std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    (std::time::Duration::from_nanos(OPT_NANOS.load(Relaxed)), std::time::Duration::from_nanos(CODEGEN_NANOS.load(Relaxed)))
}

static PHASE_TIMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns on [`phase_times`] for this process. Off by default: a build that
/// does not ask for them reads no clock for them.
pub fn enable_phase_times() {
    PHASE_TIMES.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// When the phase starts, if [`phase_times`] are on.
fn phase_start() -> Option<std::time::Instant> {
    PHASE_TIMES.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now)
}

fn add_phase_time(counter: &std::sync::atomic::AtomicU64, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        let nanos = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counter.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Statistics of one [`compile_module_with_stats`] run.
#[derive(Clone, Debug, Default)]
pub struct CompileStats {
    pub functions: usize,
    /// IR instructions placed in function layouts (after optimization).
    pub ir_insts: usize,
    pub machine_insts: usize,
    pub code_bytes: usize,
    pub threads_used: usize,
}

/// Optimizes and compiles `module`, returning the bytes of a relocatable
/// object file for `opts.triple`.
pub fn compile_module(module: ir::Module, opts: &CompileOptions) -> Result<Vec<u8>, Error> {
    compile_module_with_stats(module, opts).map(|(o, _)| o)
}

pub fn compile_module_with_stats(module: ir::Module, opts: &CompileOptions) -> Result<(Vec<u8>, CompileStats), Error> {
    compile_module_hooked(module, opts, None)
}

/// [`compile_module_with_stats`]; `after_inline` sees the module between
/// the optimizer's two phases (see `forge_opt::optimize_module_hooked`).
pub fn compile_module_hooked(
    mut module: ir::Module,
    opts: &CompileOptions,
    after_inline: Option<&mut dyn FnMut(&ir::Module)>,
) -> Result<(Vec<u8>, CompileStats), Error> {
    let isa = lookup_isa_with_tls(&opts.triple, opts.tls)?;
    // `FORGE_TIME=1`: the wall time of each phase, to stderr.
    let time = std::env::var_os("FORGE_TIME").is_some_and(|v| !v.is_empty() && v != "0");
    let mut clock = std::time::Instant::now();
    let mut phases: Vec<(&str, std::time::Duration)> = Vec::new();
    let mut lap = |name: &'static str| {
        if time {
            let now = std::time::Instant::now();
            phases.push((name, now - clock));
            clock = now;
        }
    };
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let pgo_target = match isa.triple().format {
        codegen::BinaryFormat::MachO => Some(forge_opt::pgo::PgoTarget::MachO),
        codegen::BinaryFormat::Elf => Some(forge_opt::pgo::PgoTarget::Elf),
        codegen::BinaryFormat::Coff => Some(forge_opt::pgo::PgoTarget::Coff),
        codegen::BinaryFormat::Wasm => None,
    };
    let pre_opt_pgo = after_inline.is_none() && !matches!(opts.pgo, PgoMode::Off);
    let mut pgo_apply_stats = None;
    if pre_opt_pgo {
        if module.decls.whole_program
            && opts.opt_level != OptLevel::O0
            && std::env::var_os("FORGE_OPT_DEAD_FUNCTIONS").is_none()
        {
            forge_opt::inline::remove_dead_functions(&mut module);
        }
        if module.decls.unwind {
            for body in module.bodies.iter_mut().flatten() {
                ir::unwind::split_unwind_edges(body);
            }
        }
        match &opts.pgo {
            PgoMode::Off => {}
            PgoMode::Gen { output_path, atomic } => {
                if let Some(target) = pgo_target {
                    let pgo_stats = forge_opt::pgo::instrument_module(&mut module, target, output_path, *atomic);
                    if opts.verify {
                        ir::verify::verify_module(&module).map_err(|e| Error(format!("after PGO instrumentation: {e}")))?;
                    }
                    if time {
                        eprintln!(
                            "[forge] pgo-gen: instrumented {} fns ({} counters) -> {output_path}",
                            pgo_stats.instrumented_funcs, pgo_stats.total_counters
                        );
                    }
                }
            }
            PgoMode::Use(profile) => {
                pgo_apply_stats = Some(forge_opt::pgo::apply_profile(&mut module, profile));
            }
        }
    }
    let started = phase_start();
    forge_opt::optimize_module_hooked_for_target(&mut module, opts.opt_level, after_inline, &opts.triple, opts.inline_policy);
    add_phase_time(&OPT_NANOS, started);
    lap("optimize");
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(format!("after optimization: {e}")))?;
    }
    if module.decls.unwind {
        for body in module.bodies.iter_mut().flatten() {
            ir::unwind::split_unwind_edges(body);
        }
    }
    if let Some(sa) = &opts.system_alloc {
        call_system_allocator(&mut module, sa);
    }
    for (from, to) in &opts.import_redirects {
        module.decls.redirect_import(from, to);
    }
    if !opts.private_statics.is_empty() {
        for name in &opts.private_statics {
            if let Some(id) = module.decls.data_by_name(name) {
                module.decls.datas[id.index()].linkage = ir::Linkage::Local;
            }
        }
        forge_opt::inline::remove_dead_functions(&mut module);
    }
    let pgo_layout = match &opts.pgo {
        PgoMode::Off => None,
        PgoMode::Gen { output_path, atomic } => {
            if !pre_opt_pgo
                && let Some(target) = pgo_target
            {
                let pgo_stats = forge_opt::pgo::instrument_module(&mut module, target, output_path, *atomic);
                if opts.verify {
                    ir::verify::verify_module(&module).map_err(|e| Error(format!("after PGO instrumentation: {e}")))?;
                }
                if time {
                    eprintln!(
                        "[forge] pgo-gen: instrumented {} fns ({} counters) -> {output_path}",
                        pgo_stats.instrumented_funcs, pgo_stats.total_counters
                    );
                }
            }
            None
        }
        PgoMode::Use(profile) => {
            let pgo_stats = if let Some(stats) = pgo_apply_stats {
                stats
            } else {
                let stats = forge_opt::pgo::apply_profile(&mut module, profile);
                if opts.opt_level >= OptLevel::O2 {
                    let decls = &module.decls;
                    for body in module.bodies.iter_mut().flatten() {
                        if forge_opt::pgo::has_hot_pgo(body) {
                            let peeled = forge_opt::pgo::peel_hot_switches_func(body);
                            forge_opt::layout::layout(body, Some(decls));
                            if peeled {
                                forge_opt::compact::compact(body);
                            }
                        }
                    }
                    if !module.decls.ptr_32 {
                        forge_opt::pgo_split::run(&mut module);
                    }
                }
                stats
            };
            let layout = forge_opt::pgo::compute_c3_layout(&module);
            if time {
                eprintln!(
                    "[forge] pgo: matched {}/{} fns ({} hot, {} cold, {} mismatched)",
                    pgo_stats.matched, pgo_stats.total, pgo_stats.hot, pgo_stats.cold, pgo_stats.mismatched
                );
            }
            Some(layout)
        }
    };
    lap("prepare");
    let started = phase_start();
    let (funcs, mut stats) = compile_functions_with_layout(&*isa, &module, opts.threads, pgo_layout.as_ref())?;
    lap("codegen");
    let object_opts = forge_object::ObjectOptions {
        unwind_info: true,
        fold_identical: opts.opt_level != OptLevel::O0 && opts.fold_identical,
        static_reloc: opts.static_reloc,
        no_unique_section_names: opts.no_unique_section_names,
    };
    let obj = forge_object::write_object(isa.triple(), &module.decls, &funcs, &object_opts)
        .map_err(|e| Error(e.to_string()))?;
    add_phase_time(&CODEGEN_NANOS, started);
    lap("object");
    stats.code_bytes = funcs.iter().map(|(_, f)| f.code.len()).sum();
    // The object is written: a large module and its code are freed on
    // another thread (55 ms for carnet's bench executable, on the thread
    // the link waits for). If the thread cannot be started, the closure
    // is dropped here.
    if funcs.len() >= 2048 {
        let _ = std::thread::Builder::new().spawn(move || drop((funcs, module)));
    } else {
        drop(funcs);
        drop(module);
    }
    if time {
        lap("free");
        let text: Vec<String> = phases.iter().map(|(n, d)| format!("{n} {:.1}", d.as_secs_f64() * 1e3)).collect();
        eprintln!("[forge] phases (ms): {}", text.join(", "));
    }
    Ok((obj, stats))
}

/// A library whose native code is deferred: the optimizer's first phase
/// runs, `after_inline` sees the module (see
/// `forge_opt::optimize_module_early`) and the object returned is a stub
/// that only defines the data symbol `marker`. [`compile_module`] on the
/// module the hook saw gives the object this would otherwise have made.
pub fn compile_module_deferred(
    module: ir::Module,
    opts: &CompileOptions,
    after_inline: &mut dyn FnMut(&ir::Module),
    marker: &str,
) -> Result<Vec<u8>, Error> {
    compile_module_deferred_with_marker(module, opts, &mut |m| {
        after_inline(m);
        Ok(marker.to_owned())
    })
}

/// Emit the stub after the sidecar writer supplies its content-dependent
/// symbol. The archive and the sidecar can then be checked as a pair.
pub fn compile_module_deferred_with_marker(
    mut module: ir::Module,
    opts: &CompileOptions,
    after_inline: &mut dyn FnMut(&ir::Module) -> Result<String, String>,
) -> Result<Vec<u8>, Error> {
    let isa = lookup_isa(&opts.triple)?;
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let mut marker = Err("deferred module was not written".to_owned());
    let started = phase_start();
    module.decls.x86_64 = opts.triple.starts_with("x86_64-");
    module.decls.msvc_eh = opts.triple.ends_with("-windows-msvc");
    forge_opt::optimize_module_early_with_policy(&mut module, opts.opt_level, opts.inline_policy, &mut |m| marker = after_inline(m));
    add_phase_time(&OPT_NANOS, started);
    stub_object(&*isa, &marker.map_err(Error)?)
}

pub const DEFERRED_SYMBOL_PREFIX: &str = "__forge_deferred_native_code_";

/// Read the archive index, including when its sidecar is missing.
/// Reading individual archive ranges avoids loading object code or metadata.
pub fn deferred_symbol(rlib: &std::path::Path, crate_marker: Option<&str>) -> Option<String> {
    use object::read::{ReadCache, archive::ArchiveFile};
    let file = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&file).ok()?;
    archive.symbols().ok()??.flatten().find_map(|symbol| {
        let name = std::str::from_utf8(symbol.name()).ok()?;
        // Mach-O decorates the marker with a leading underscore. ELF and
        // AMD64 COFF record its IR spelling directly in the archive index.
        let name = [name, name.strip_prefix('_')?].into_iter().find(|s| s.starts_with(DEFERRED_SYMBOL_PREFIX))?;
        let matches_crate = crate_marker.is_none_or(|marker| {
            name == marker || name.strip_prefix(marker).and_then(|s| s.strip_prefix('_'))
                .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        });
        matches_crate.then(|| name.to_owned())
    })
}

/// The object [`compile_module_deferred`] returns.
pub fn stub_object(isa: &dyn TargetIsa, marker: &str) -> Result<Vec<u8>, Error> {
    let mut stub = ir::Module::new();
    stub.decls.ptr_32 = isa.pointer_bytes() == 4;
    let id = stub.decls.declare_data(marker, ir::Linkage::Export, ir::DataKind::ReadOnly);
    stub.decls.define_data(id, 1, vec![0], Vec::new());
    let object_opts = forge_object::ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() };
    forge_object::write_object(isa.triple(), &stub.decls, &[], &object_opts).map_err(|e| Error(e.to_string()))
}

/// Is `x << shift`, for an `x` of `bits` bits, a multiple of `align` (a
/// power of two) whenever it is not zero? Forge IR shifts by the amount
/// masked to the operand's width (`shift & (bits - 1)`), as the machines
/// do: an `i32` shifted by 32 is not shifted at all, so the amount must be
/// masked by the width of the value, not always by 63.
fn shift_meets_align(bits: u32, shift: u64, align: u64) -> bool {
    debug_assert!(bits.is_power_of_two() && align.is_power_of_two());
    (shift & u64::from(bits - 1)) >= u64::from(align.trailing_zeros())
}

/// See [`CompileOptions::system_alloc`].
fn call_system_allocator(module: &mut ir::Module, sa: &SystemAlloc) {
    use ir::{InstData, Linkage, Signature, Type};
    let (names, malloc_align) = (&sa.names, sa.malloc_align.max(1));
    const LIBC: [&str; 3] = ["malloc", "free", "realloc"];
    let signature = |k| match k {
        0 => Signature::new(&[Type::PTR], &[Type::PTR]),
        1 => Signature::new(&[Type::PTR], &[]),
        _ => Signature::new(&[Type::PTR, Type::PTR], &[Type::PTR]),
    };
    let ids = [0, 1, 2].map(|k| {
        // A CGU may only take the symbol's address, or have its own local
        // definition with this spelling. Such a declaration cannot serve as
        // the target of the C allocator call.
        let d = &module.decls;
        let wrapper = d.func_by_name(&names[k]).filter(|&id| d.func(id).linkage == Linkage::Import)?;
        if d.data_by_name(LIBC[k]).is_some()
            || d.func_by_name(LIBC[k]).is_some_and(|id| {
                let target = d.func(id);
                target.linkage != Linkage::Import || target.sig != signature(k)
            })
        {
            return None;
        }
        Some(wrapper)
    });
    if ids.iter().all(|i| i.is_none()) {
        return;
    }
    let mut libc: [Option<ir::FuncId>; 3] = [None; 3];
    let decls = &mut module.decls;
    let mut todo: Vec<(ir::Inst, usize)> = Vec::new();
    for body in module.bodies.iter_mut().flatten() {
        todo.clear();
        for (_, i) in body.layout_insts() {
            let InstData::Call { callee, args } = *body.inst(i) else { continue };
            let Some(k) = ids.iter().position(|&x| x == Some(callee)) else { continue };
            let a = body.list(args);
            let cst = |v: ir::Value| match body.value_inst_data(body.resolve(v)) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            let small = |align: ir::Value, size: ir::Value| {
                let Some(al @ (1 | 2 | 4 | 8 | 16)) = cst(align) else { return false };
                if al <= malloc_align || cst(size).is_some_and(|s| s >= al) {
                    return true;
                }
                // GlobalAlloc requires a nonzero size. An array's byte count
                // divisible by its alignment therefore meets glibc's size test.
                match body.value_inst_data(size) {
                    Some(&InstData::Binary { op: ir::BinaryOp::Ishl, args: [_, bits] }) =>
                        cst(bits).is_some_and(|b| shift_meets_align(body.value_type(size).bits(), b, al)),
                    Some(&InstData::Binary { op: ir::BinaryOp::Imul | ir::BinaryOp::Band, args }) =>
                        args.into_iter().any(|v| cst(v).is_some_and(|k| k.is_multiple_of(al))),
                    _ => false,
                }
            };
            let ok = match k {
                0 => a.len() == 2 && body.num_results(i) == 1 && small(a[1], a[0]),
                1 => a.len() == 3 && body.num_results(i) == 0,
                _ => a.len() == 4 && body.num_results(i) == 1 && small(a[2], a[3]),
            };
            if ok {
                todo.push((i, k));
            }
        }
        for &(i, k) in &todo {
            let InstData::Call { callee: old, args } = *body.inst(i) else { unreachable!() };
            let a = body.list(args);
            let (vals, n): ([ir::Value; 2], usize) = match k {
                0 => ([a[0], a[0]], 1),
                1 => ([a[0], a[0]], 1),
                _ => ([a[0], a[3]], 2),
            };
            let id = *libc[k].get_or_insert_with(|| {
                let id = decls.declare_func(LIBC[k], signature(k), Linkage::Import);
                let nounwind = decls.func(old).nounwind;
                decls.funcs[id.index()].nounwind |= nounwind;
                id
            });
            let args = body.make_list(&vals[..n]);
            body.insts[i.index()] = InstData::Call { callee: id, args };
        }
    }
}

/// Runs the optimizer on `module` (exposed for tools and benchmarks).
pub fn optimize_module(module: &mut ir::Module, level: OptLevel) {
    forge_opt::optimize_module(module, level);
}

/// Writes the object file for already compiled functions.
pub fn codegen_object(isa: &dyn TargetIsa, module: &ir::Module, funcs: &[(ir::FuncId, CompiledFunction)]) -> Vec<u8> {
    forge_object::write_object(isa.triple(), &module.decls, funcs, &forge_object::ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() })
        .expect("object writing failed")
}

impl CompileStats {
    pub fn code_bytes_or(&self, funcs: &[(ir::FuncId, CompiledFunction)]) -> usize {
        if self.code_bytes > 0 { self.code_bytes } else { funcs.iter().map(|(_, f)| f.code.len()).sum() }
    }
}

/// Compiles every defined function of `module` (in parallel when worth it).
/// Results are in `FuncId` order.
pub fn compile_functions(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    compile_functions_with_layout(isa, module, threads, None)
}

/// Compiles every defined function of `module`, emitting them in `layout.order`
/// and marking cold functions with `CompiledFunction::cold = true` when `layout`
/// is supplied.
fn compile_functions_with_layout(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
    layout: Option<&forge_opt::pgo::PgoLayout>,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    let work: Vec<(ir::FuncId, &ir::Function)> = match layout {
        Some(l) => l.order.iter().filter_map(|&id| module.body(id).map(|f| (id, f))).collect(),
        None => module.defined_funcs().collect(),
    };
    let sizes: Vec<usize> = work.iter().map(|(_, f)| f.num_live_insts()).collect();
    let total: usize = sizes.iter().sum();
    // 0: what the process was given (see `ir::threads`), which can grow
    // while the functions are compiled.
    let max_threads = if threads == 0 { ir::threads::limit() } else { threads };
    // Small modules don't pay thread start-up (~20-50us per thread).
    let nthreads = max_threads.min(work.len()).min(1 + total / 2000).max(1);
    let mut stats = CompileStats { functions: work.len(), ir_insts: total, threads_used: nthreads, ..Default::default() };
    let decls = &module.decls;
    let mut out: Vec<Option<Result<CompiledFunction, CodegenError>>> = (0..work.len()).map(|_| None).collect();
    let cache = if layout.is_some() {
        None
    } else {
        isa.cache_features().and_then(|features| {
            ir::body_cache::FunctionCache::open(module, "codegen", || (isa.name(), &isa.triple().text, features))
        })
    };
    let compile = |k: usize, ctx: &mut codegen::CodegenContext| {
        let (id, f) = work[k];
        let key = cache.as_ref().and_then(|c| c.key(f, decls));
        if let (Some(c), Some(key)) = (&cache, key)
            && let Some(compiled) = c.restore(id, key) {
            return Ok(compiled);
        }
        let mut compiled = isa.compile_function(decls, f, ctx)?;
        compiled.align = compiled.align.max(decls.func(id).align);
        if let (Some(c), Some(key)) = (&cache, key) {
            c.record(id, key, &compiled);
        }
        Ok(compiled)
    };
    if nthreads <= 1 {
        let mut ctx = codegen::CodegenContext::new();
        for (k, result) in out.iter_mut().enumerate() {
            *result = Some(compile(k, &mut ctx));
        }
    } else {
        // Biggest functions first for better load balance.
        let mut order: Vec<usize> = (0..work.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(sizes[k]));
        let next = AtomicUsize::new(0);
        let results = std::sync::Mutex::new(Vec::with_capacity(work.len()));
        let worker = || {
            let mut ctx = codegen::CodegenContext::new();
            let mut local = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= order.len() {
                    break;
                }
                let k = order[i];
                local.push((k, compile(k, &mut ctx)));
            }
            results.lock().unwrap().append(&mut local);
        };
        if threads == 0 {
            stats.threads_used = ir::threads::run(nthreads, worker);
        } else {
            ir::threads::run_exactly(nthreads, worker);
        }
        for (k, r) in results.into_inner().unwrap() {
            out[k] = Some(r);
        }
    }
    let mut funcs = Vec::with_capacity(work.len());
    for (k, r) in out.into_iter().enumerate() {
        let mut cf = r.unwrap()?;
        if let Some(l) = layout {
            cf.cold = l.is_cold.get(work[k].0.index()).copied().unwrap_or(false);
        }
        stats.machine_insts += cf.num_insts as usize;
        funcs.push((work[k].0, cf));
    }
    if let Some(c) = cache { c.publish(); }
    Ok((funcs, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `syn` 2's `PrivateIter::advance_back_by` after inlining: `promote`
    /// left the `brif` condition an alias, `compact` mapped it to no value
    /// and the AArch64 lowering indexed its use counts with u32::MAX
    /// (`forge-aarch64/src/lower.rs`, the `Brif` arm). Compiles it end to
    /// end for both native targets at every optimizing level.
    #[test]
    fn syn_advance_back_by_compiles_on_every_target() {
        const IR: &str = r#"
func @advance_back_by(i64, i64) -> i64 export {
  deref_args 0 24
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  brif v1, block1, block7
block1:
  v3 = nonnull.i64 v1
  jump block2(v3)
block2(v4: i64):
  v5 = load.i64 notrap v0+16
  store notrap v2, v0+16
  brif v5, block5, block3
block3:
  v6 = load.i64 notrap v0+8
  v7 = load.i64 notrap v0
  v8 = nonnull.i64 v7
  v9 = icmp eq v6, v8
  brif v9, block6, block4
block4:
  v10 = nonnull.i64 v6
  v11 = iconst.i64 -320
  v12 = iadd v10, v11
  store notrap v12, v0+8
  jump block5
block5:
  v13 = nonnull.i64 v4
  v14 = iconst.i64 -1
  v15 = iadd v13, v14
  brif v15, block2(v15), block7
block6:
  v16 = nonnull.i64 v4
  return v16
block7:
  return v2
}
"#;
        for triple in ["arm64-apple-macosx11.0.0", "x86_64-apple-darwin"] {
            for opt_level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
                let module = ir::parse::parse_module(IR).unwrap();
                let opts = CompileOptions {
                    triple: triple.to_string(),
                    opt_level,
                    verify: true,
                    threads: 1,
                    function_sections: false,
                    import_redirects: Vec::new(),
                    system_alloc: None,
                    private_statics: Vec::new(),
                    inline_policy: Default::default(),
                    tls: Default::default(),
                    static_reloc: false,
                    no_unique_section_names: false,
                    fold_identical: true,
                    pgo: PgoMode::Off,
                };
                let object = compile_module(module, &opts).unwrap_or_else(|e| panic!("{triple} {opt_level:?}: {e}"));
                assert!(!object.is_empty());
            }
        }
    }

    #[test]
    fn allocator_fast_path_respects_existing_libc_declarations() {
        let source = r#"
decl @alloc(i64, i64) -> i64 import
decl @dealloc(i64, i64, i64) import
decl @resize(i64, i64, i64, i64) -> i64 import
func @f() export {
block0:
  v0 = iconst.i64 16
  v1 = call @alloc(v0, v0)
  v2 = call @resize(v1, v0, v0, v0)
  call @dealloc(v2, v0, v0)
  return
}
"#;
        let sa = SystemAlloc { names: ["alloc", "dealloc", "resize"].map(str::to_owned), malloc_align: 1 };
        for (additional, expected) in [
            ("", ["malloc", "realloc", "free"]),
            ("decl @malloc() import", ["alloc", "realloc", "free"]),
            ("decl @realloc(i64, i64) -> f64 import", ["malloc", "resize", "free"]),
            ("data @free local rodata align 1 = \"x\"", ["malloc", "realloc", "dealloc"]),
        ] {
            let mut m = ir::parse::parse_module(&format!("{additional}\n{source}")).unwrap();
            call_system_allocator(&mut m, &sa);
            ir::verify::verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            let calls: Vec<_> = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
                _ => None,
            }).collect();
            assert_eq!(calls, expected);
        }
    }

    /// An array's byte count `x << k` is a multiple of 16 only if the
    /// shift, masked to the width of `x`, is at least 4: an `i64` shifted by
    /// 64, or an `i32` by 32, is not shifted at all.
    #[test]
    fn allocator_fast_path_masks_shifts_by_value_width() {
        for (bits, shifts) in [
            (32, [(3, false), (4, true), (31, true), (32, false), (36, true), (64, false), (u64::MAX, true)]),
            (64, [(3, false), (4, true), (32, true), (63, true), (64, false), (68, true), (u64::MAX, true)]),
        ] {
            for (shift, meets) in shifts {
                assert_eq!(shift_meets_align(bits, shift, 16), meets, "i{bits} << {shift}");
                assert!(shift_meets_align(bits, shift, 1), "i{bits} << {shift}");
            }
        }
        // The calls a system allocator may take, with the size `16 << k`.
        let mut source = String::from("decl @alloc(i64, i64) -> i64 import\nfunc @f() export {\nblock0:\n  a = iconst.i64 16\n");
        for (k, shift) in [4, 32, 64].into_iter().enumerate() {
            source += &format!("  s{k} = iconst.i64 {shift}\n  z{k} = ishl a, s{k}\n  c{k} = call @alloc(z{k}, a)\n");
        }
        source += "  return\n}\n";
        let sa = SystemAlloc { names: ["alloc", "dealloc", "resize"].map(str::to_owned), malloc_align: 1 };
        let mut m = ir::parse::parse_module(&source).unwrap();
        call_system_allocator(&mut m, &sa);
        ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let calls: Vec<_> = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
            ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
            _ => None,
        }).collect();
        assert_eq!(calls, ["malloc", "malloc", "alloc"]);
    }

    #[test]
    fn pgo_b3_b4_emits_valid_macho_and_elf_objects_with_cold_split_sections() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        let ir = r#"
decl @ext_work(i64) -> i64 import
func @hot_entry(i64, i8) -> i64 export {
block0(x: i64, cold_flag: i8):
  brif cold_flag, block1, block2
block1:
  k1 = iconst.i64 3
  a1 = iadd x, k1
  a2 = imul a1, k1
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k1
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k1
  a10 = imul a9, a2
  a11 = iadd a10, a4
  return a11
block2:
  r = call @ext_work(x)
  return r
}
"#;
        let base_mod = ir::parse::parse_module(ir).unwrap();
        let f = base_mod.defined_funcs().next().unwrap().1;
        let hash = ir::pgo::cfg_hash(f);
        let mst = forge_opt::pgo::CfgMst::build(f);
        // Synthesize MST counters matching 1000 executions of block0 -> block2, 0 of block1.
        let mut counters = vec![0u64; mst.num_counters as usize];
        for e in &mst.edges {
            if let Some(ci) = e.counter_idx
                && ((e.src == mst.v_root && e.dst == 0)
                    || (e.src == 0 && mst.rpo[e.dst] == f.layout[2])
                    || (e.dst == mst.v_root && mst.rpo[e.src] == f.layout[2]))
            {
                counters[ci as usize] = 1000;
            }
        }
        let profile = std::sync::Arc::new(ir::pgo::PgoProfile::from_entries(vec![ir::pgo::FuncProfile {
            name: "hot_entry".into(),
            cfg_hash: hash,
            num_blocks: mst.rpo.len() as u32,
            num_counters: mst.num_counters,
            counters,
        }]));

        for triple in ["arm64-apple-macosx11.0.0", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let opts = CompileOptions {
                triple: triple.to_string(),
                opt_level: OptLevel::O3,
                verify: true,
                threads: 1,
                pgo: PgoMode::Use(profile.clone()),
                ..Default::default()
            };
            let bytes = compile_module(base_mod.clone(), &opts)
                .unwrap_or_else(|e| panic!("PGO compile failed for {triple}: {e}"));
            let obj = object::File::parse(&*bytes).unwrap();
            let mut found_hot = false;
            let mut found_cold_split = false;
            for sym in obj.symbols() {
                let Ok(name) = sym.name() else { continue };
                let Some(sec_idx) = sym.section_index() else { continue };
                let sec_name = obj.section_by_index(sec_idx).unwrap().name().unwrap();
                if name == "hot_entry" || name == "_hot_entry" {
                    found_hot = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text");
                    } else {
                        assert!(sec_name.starts_with(".text") && !sec_name.starts_with(".text.unlikely"));
                    }
                }
                if name.contains("hot_entry.cold.") {
                    found_cold_split = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text_cold", "{triple}: {name} in {sec_name}");
                    } else {
                        assert!(sec_name.starts_with(".text.unlikely."), "{triple}: {name} in {sec_name}");
                    }
                }
            }
            assert!(found_hot, "{triple}: missing hot_entry");
            assert!(found_cold_split, "{triple}: expected outlined hot_entry.cold.* in cold section");
        }
    }

    /// `wasm32-wasip2` (WASI 0.2, whose link makes a component) has the
    /// wasm32 backend of `wasm32-wasip1`: same ABI, same relocatable
    /// objects. The lookup is what `rustc_codegen_forge` checks a session's
    /// target with.
    #[test]
    fn wasm32_wasip2_has_the_wasm_backend() {
        use codegen::{Arch, OperatingSystem as Os};
        for triple in ["wasm32-wasip2", "wasm32-unknown-wasip2"] {
            let t = Triple::parse(triple).unwrap();
            assert_eq!((t.arch, t.os), (Arch::Wasm32, Os::Wasi), "{triple}");
        }
        for triple in ["wasm32-wasip2", "wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-unknown-unknown"] {
            let isa = lookup_isa(triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(isa.triple().arch, Arch::Wasm32, "{triple}");
        }
        // A target without a backend is told the list, which names it.
        let e = lookup_isa("aarch64-unknown-none").err().expect("no bare-metal backend").to_string();
        assert!(e.contains("wasm32-wasip1, wasm32-wasip1-threads, wasm32-wasip2)"), "{e}");

        const IR: &str = "ptr32\nfunc @add(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = iadd v0, v1\n  return v2\n}\n";
        let object = |triple: &str| {
            let opts = CompileOptions { triple: triple.to_string(), verify: true, threads: 1, ..Default::default() };
            compile_module(ir::parse::parse_module(IR).unwrap(), &opts).unwrap()
        };
        let p2 = object("wasm32-wasip2");
        // A relocatable core module (the linker makes the component), and
        // the same one as for WASI 0.1.
        assert_eq!(&p2[..8], b"\0asm\x01\x00\x00\x00");
        assert_eq!(p2, object("wasm32-wasip1"));
    }
}
