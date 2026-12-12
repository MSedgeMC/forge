// Calls the exports of two builds of tests/rust/wasm_eh.rs with the same
// arguments and compares what they return, the cleanups they log and how
// they end (a value, a trap, an exception that leaves the module):
//
//   node eh_calls.mjs reference.wasm candidate.wasm
//
// Each build must also leave `__stack_pointer` where it was after every
// call that returns: a catch that does not restore it leaks the frames the
// exception unwound. Prints one line of totals.
//
// The import `host_throw` throws exceptions that are not the module's: a
// JavaScript `Error`, a `WebAssembly.Exception` of a tag of the harness and
// a value that is neither. Each must run the cleanups it unwinds through,
// pass the catches (which are for panics) and come back the object it was.
import { readFileSync } from "node:fs";

// A tag of the type of `__cpp_exception`: only its identity tells them apart.
const hostTag = new WebAssembly.Tag({ parameters: ["i32"] });
/// What `host_throw` last threw into each instance.
const hostThrown = new WeakMap();

function instantiate(path) {
    const module = new WebAssembly.Module(readFileSync(path));
    const imports = { env: {} };
    const host = { thrown: undefined, count: 0 };
    for (const { module: from, name, kind } of WebAssembly.Module.imports(module)) {
        if (from !== "env") throw new Error(`${path}: unexpected import ${from}.${name}`);
        if (kind === "memory") {
            // A build with `atomics` shares its memory (`--import-memory`).
            imports.env[name] = new WebAssembly.Memory({ initial: 32, maximum: 32, shared: true });
        } else if (kind === "tag") {
            imports.env[name] = new WebAssembly.Tag({ parameters: ["i32"] });
        } else if (kind === "function" && name === "host_throw") {
            imports.env[name] = what => {
                host.count++;
                if (what === 1) throw (host.thrown = new Error(`host error ${host.count}`));
                if (what === 2) throw (host.thrown = new WebAssembly.Exception(hostTag, [1000 + host.count]));
                if (what === 3) throw (host.thrown = { host: host.count });
                return what;
            };
        } else {
            throw new Error(`${path}: unexpected import ${from}.${name} (${kind})`);
        }
    }
    const exports = new WebAssembly.Instance(module, imports).exports;
    hostThrown.set(exports, host);
    return exports;
}

/// What `name(...args)` does in a build, and where it leaves the shadow
/// stack. `fresh` calls an instance of its own: one a trap or an escaping
/// exception leaves in no state to go on.
function call(path, shared, name, args, fresh) {
    const e = fresh ? instantiate(path) : shared;
    const before = e.__stack_pointer.value;
    let outcome;
    try {
        outcome = `${e[name](...args) >>> 0}`;
    } catch (error) {
        if (error instanceof WebAssembly.RuntimeError) outcome = `trap (${error.message})`;
        else if (error === hostThrown.get(e).thrown) {
            // What the host threw, and not a copy of it.
            if (error instanceof WebAssembly.Exception) outcome = `foreign exception of the host's tag (${error.getArg(hostTag, 0)})`;
            else if (error instanceof Error) outcome = `foreign Error (${error.message})`;
            else outcome = `foreign value (${JSON.stringify(error)})`;
        } else if (error instanceof WebAssembly.Exception) {
            // The address of the exception object, when the module exports its tag.
            const tag = e.__cpp_exception;
            outcome = tag && error.is(tag) ? "exception of __cpp_exception" : "exception";
        } else throw error;
        return `${outcome}; log ${e.log()}; thrown ${e.thrown()}`;
    }
    const after = e.__stack_pointer.value;
    if (after !== before) throw new Error(`${path}: ${name}(${args}) moved __stack_pointer from ${before} to ${after}`);
    return `${outcome}; log ${e.log()}; thrown ${e.thrown()}`;
}

const [reference, candidate] = process.argv.slice(2);
const exported = path => Object.keys(instantiate(path)).sort().join(",");
if (exported(reference) !== exported(candidate)) {
    throw new Error(`exports differ:\n  ${exported(reference)}\n  ${exported(candidate)}`);
}
const has = name => exported(candidate).split(",").includes(name);

const calls = [];
const add = (name, ...args) => calls.push({ name, args });
for (let n = 0; n < 8; n++) {
    add("drops", n);
    add("nested", n);
    add("drop_catches", n);
    add("conditional", n);
    add("shared_cleanup", n);
    add("indirect", n);
    add("indirect", n + 0x1000);
}
for (const depth of [0, 1, 2, 7, 64, 500]) {
    add("deep", 2, depth);
    add("deep", 3, depth);
}
for (const n of [0, 1, 2, 9, 1000, 100000]) add("looped", n);
// Many unwindings in one instance: a leak of the shadow stack (1 MiB) or of
// the engine's stack shows here.
for (let i = 0; i < 200; i++) add("deep", 2 * i + 1, 300);
if (has("tail_chain")) {
    for (const n of [0, 1, 6, 7]) {
        add("tail_chain", n, 0);
        add("tail_chain", n, 5);
        // Deeper than any stack: the calls must stay tail calls under a catch.
        add("tail_chain", n, 10_000_000);
        add("tail_after_catch", n);
    }
    add("tail_looped", 300);
}
if (has("atomic_drops")) for (let n = 0; n < 6; n++) add("atomic_drops", n);
for (const n of [2, 3]) {
    calls.push({ name: "aborts", args: [n], fresh: true, traps: n === 3 });
    calls.push({ name: "escapes", args: [n], fresh: true });
}
// A call that must end in what the host threw leaves the shadow stack where
// the exception found it: an instance of its own.
const foreign = (name, n, throws) => calls.push({ name, args: [n], fresh: throws, foreign: throws });
for (let kind = 0; kind < 4; kind++) {
    foreign("foreign", kind, kind !== 0);
    foreign("foreign_drop_catches", kind, kind !== 0);
}
// Two kinds in one argument, the first in the low bits.
for (let n = 0; n < 16; n++) foreign("foreign_nested", n, n !== 0);
// A kind in the low bits, and a panic before it when the bits above are odd.
for (let n = 0; n < 16; n++) {
    foreign("foreign_or_panic", n, (n & 3) !== 0 && (n & 4) === 0);
    foreign("foreign_past_catch", n, (n & 3) !== 0 && (n & 4) === 0);
    // A kind above the low bits, thrown by a cleanup: one that runs for a
    // panic (an odd `n`) must not unwind.
    if (n >> 2 !== 0 && n % 2 === 1) calls.push({ name: "foreign_in_cleanup", args: [n], fresh: true, traps: true });
    else foreign("foreign_in_cleanup", n, n >> 2 !== 0);
}

const instances = [instantiate(reference), instantiate(candidate)];
let traps = 0, escapes = 0, foreigners = 0;
for (const { name, args, fresh, foreign, traps: trap } of calls) {
    const [want, got] = [reference, candidate].map((path, i) => call(path, instances[i], name, args, fresh));
    if (want !== got) throw new Error(`${name}(${args}): the reference gives "${want}", the candidate "${got}"`);
    if (want.startsWith("foreign") !== !!foreign) throw new Error(`${name}(${args}): "${want}", ${foreign ? "expected" : "not"} what the host threw`);
    if (want.startsWith("trap") !== !!trap) throw new Error(`${name}(${args}): "${want}", ${trap ? "expected" : "not"} a trap`);
    traps += want.startsWith("trap");
    escapes += want.startsWith("exception");
    foreigners += want.startsWith("foreign");
}
const thrown = instances[1].thrown();
if (thrown === 0 || traps === 0 || escapes !== 1 || foreigners === 0) {
    throw new Error(`expected panics, traps, one escaping exception and the host's: ${thrown} thrown, ${traps} traps, ${escapes} escapes, ${foreigners} of the host`);
}
console.log(`${calls.length} calls match (${thrown} panics caught, ${traps} traps, ${escapes} uncaught exception, ${foreigners} exceptions of the host)`);
