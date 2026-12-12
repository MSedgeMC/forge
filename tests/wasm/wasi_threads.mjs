// Runs a wasm32-wasip1-threads command module in Node and forwards its exit
// code: `node wasi_threads.mjs module.wasm [args...]`.
//
// wasi-threads: the module imports a shared memory (`env.memory`) and
// `wasi.thread-spawn(start_arg) -> tid`, and exports
// `wasi_thread_start(tid, start_arg)`. Every thread is a Worker with its own
// instance of the module on the one shared memory. The main thread is a
// Worker too: a thread blocks in `memory.atomic.wait32`, and the process
// must stay able to exit when `_start` returns.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { WASI } from "node:wasi";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

const self = fileURLToPath(import.meta.url);

// The limits of the memory the module imports, in pages: the memory it is
// given must declare the same maximum.
function memoryLimits(bytes) {
    let p = 8;
    const u32 = () => {
        let r = 0, shift = 0, b;
        do {
            b = bytes[p++];
            r += (b & 0x7f) * 2 ** shift;
            shift += 7;
        } while (b & 0x80);
        return r;
    };
    const name = () => {
        const length = u32();
        p += length;
    };
    const limits = () => {
        const flags = u32();
        const initial = u32();
        return { flags, initial, maximum: flags & 1 ? u32() : undefined };
    };
    while (p < bytes.length) {
        const id = bytes[p++];
        const size = u32();
        const end = p + size;
        if (id === 2) {
            for (let n = u32(); n > 0; n--) {
                name(), name();
                const kind = bytes[p++];
                if (kind === 0) u32();
                else if (kind === 1) p++, limits();
                else if (kind === 2) return limits();
                else if (kind === 3) p += 2;
                else if (kind === 4) p++, u32();
                else throw new Error(`unknown import kind ${kind}`);
            }
        }
        p = end;
    }
    throw new Error("the module imports no memory: not a wasm32-wasip1-threads module");
}

if (isMainThread) {
    const bytes = readFileSync(process.argv[2]);
    const { flags, initial, maximum } = memoryLimits(bytes);
    if (!(flags & 2)) throw new Error("the module's memory is not shared");
    const mod = new WebAssembly.Module(bytes);
    const memory = new WebAssembly.Memory({ initial, maximum, shared: true });
    // The last thread id handed out.
    const tid = new SharedArrayBuffer(4);
    const main = new Worker(self, { workerData: { mod, memory, tid, args: process.argv.slice(2), main: true } });
    main.on("message", m => process.exit(m.exit));
    main.on("error", e => {
        console.error(e);
        process.exit(70);
    });
} else {
    const { mod, memory, tid, args, main, startArg, myTid } = workerData;
    const wasi = new WASI({ version: "preview1", args, env: {}, returnOnExit: true });
    // Returns at once: the thread starts on its own, even while its parent
    // blocks in `memory.atomic.wait32` for it.
    const spawn = startArg => {
        const id = Atomics.add(new Int32Array(tid), 0, 1) + 1;
        const thread = new Worker(self, { workerData: { mod, memory, tid, args, main: false, startArg, myTid: id } });
        thread.on("error", e => {
            console.error(e);
            process.exit(71);
        });
        thread.unref();
        return id;
    };
    const instance = new WebAssembly.Instance(mod, {
        env: { memory },
        wasi: { "thread-spawn": spawn },
        wasi_snapshot_preview1: wasi.wasiImport,
    });
    if (main) {
        parentPort.postMessage({ exit: wasi.start(instance) ?? 0 });
    } else {
        // A thread has no `_start` to run: only the memory is bound. (Older
        // Nodes have no `finalizeBindings`; starting an empty command does
        // the same.)
        if (wasi.finalizeBindings) wasi.finalizeBindings(instance, { memory });
        else wasi.start({ exports: { memory, _start() {} } });
        instance.exports.wasi_thread_start(myTid, startArg);
    }
}
