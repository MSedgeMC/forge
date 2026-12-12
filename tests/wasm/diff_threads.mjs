// Runs two builds of tests/rust/wasm_atomics.rs, each on its own shared
// memory, and compares what they compute:
//
//   node diff_threads.mjs reference.wasm candidate.wasm
//
// Every atomic export is called with the same arguments on the same cell
// contents; then several Workers, each an instance of the module with its
// own thread-local block, hammer the same cells, wake each other and use
// their thread-locals. A build that loses an update, never wakes a waiter
// or shares a thread-local between two threads differs from the other, or
// from the exact totals checked here.
//
// The modules are linked with `--import-memory --shared-memory
// --max-memory=2097152` (32 pages) and export `__wasm_init_tls`,
// `__tls_size`, `__tls_align` and `__heap_base`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Worker } from "node:worker_threads";

const PAGES = 32;
const THREADS = 4;
const N = 50_000;
const GUARD = 0xa5c3_5a3c_96e1_1e69n;

const WORKER = `
    const { workerData, parentPort } = require("node:worker_threads");
    const { mod, memory, tls, body, data } = workerData;
    const e = new WebAssembly.Instance(mod, { env: { memory } }).exports;
    e.__wasm_init_tls(tls);
    const run = new Function("e", "view", "tls", "data", body);
    parentPort.postMessage(run(e, new DataView(memory.buffer), tls, data));
`;

async function run(path) {
    const mod = new WebAssembly.Module(readFileSync(path));
    // An unshared memory is refused: the module was linked for threads.
    assert.throws(() => new WebAssembly.Instance(mod, { env: { memory: new WebAssembly.Memory({ initial: PAGES, maximum: PAGES }) } }), WebAssembly.LinkError);
    const memory = new WebAssembly.Memory({ initial: PAGES, maximum: PAGES, shared: true });
    const view = new DataView(memory.buffer);
    const e = new WebAssembly.Instance(mod, { env: { memory } }).exports;
    const tlsSize = e.__tls_size.value;
    const tlsStep = (tlsSize + e.__tls_align.value + 63) & ~63;
    const tlsArea = (e.__heap_base.value + 63) & ~63;
    let threads = 0;
    const block = () => tlsArea + tlsStep * threads++;
    const spawn = (body, data) => new Promise((resolve, reject) => {
        const w = new Worker(WORKER, { eval: true, workerData: { mod, memory, tls: block(), body, data } });
        w.once("message", resolve);
        w.once("error", reject);
    });
    e.__wasm_init_tls(block());
    const cells = tlsArea + 65536;
    const log = [`tls ${tlsSize} ${e.__tls_align.value}`];

    // One thread: every operation on every width.
    const P = cells;
    for (const bits of [8, 16, 32, 64]) {
        const mask = (1n << BigInt(bits)) - 1n;
        const sign = 1n << BigInt(bits - 1);
        const values = [0n, 1n, 2n, mask, mask - 1n, sign, sign - 1n, sign + 1n, 0x5bn & mask, 0xc3a5_96e1_0f1e_2d3cn & mask];
        for (const [ty, arg] of [[`u${bits}`, x => bits === 64 ? BigInt.asIntN(64, x) : Number(x)], [`i${bits}`, x => bits === 64 ? BigInt.asIntN(64, x) : Number(BigInt.asIntN(bits, x))]]) {
            const names = Object.keys(e).filter(n => n.endsWith(`_${ty}`) && !/^(hammer|count|raise)_/.test(n)).sort();
            for (const name of names) {
                for (const o of values) {
                    for (const v of values) {
                        for (const r of e[name].length === 3 ? [0n, mask, 0x77n & mask] : [0n]) {
                            view.setBigUint64(P, (GUARD & ~mask) | o, true);
                            const args = [arg(v), arg(r)].slice(0, e[name].length - 1);
                            log.push(`${name}(${o}, ${args.join(", ")}) = ${e[name](P, ...args)}, cell ${view.getBigUint64(P, true)}`);
                        }
                    }
                }
            }
        }
    }
    e.full_fence();
    // An atomic access is aligned or traps.
    for (const [name, at, ...args] of [["load_u32", P + 2], ["add_u64", P + 4, 1n], ["cas_u16", P + 1, 0, 0], ["store_u8", P + 3, 0]]) {
        let outcome = "returns";
        try {
            e[name](at, ...args);
        } catch (err) {
            if (!(err instanceof WebAssembly.RuntimeError)) throw err;
            outcome = "traps";
        }
        log.push(`${name} at an odd address ${outcome}`);
    }

    // Several threads on the same cells.
    const [A, B, C, D, E, F, G, H, W, L] = [...Array(10).keys()].map(i => cells + 64 + 8 * i);
    for (const at of [A, B, C, D, E, F, G, H, W, L]) view.setBigUint64(at, 0n, true);
    view.setInt16(G, -32768, true);
    view.setBigInt64(H, -(1n << 63n), true);
    const shared = e.shared_addr();
    const results = await Promise.all(Array.from({ length: THREADS }, (_, t) => spawn(`
        const { t, N, A, B, C, D, E, F, G, H } = data;
        const out = { t, tls, counterAt: e.counter_addr(), scratchAt: e.scratch_addr(), sharedAt: e.shared_addr() };
        out.first = [view.getUint32(out.counterAt, true), e.scratch_swap(BigInt(t) + 1000n)];
        e.hammer_u8(A, 3, N), e.hammer_u16(B, 5, N), e.hammer_u32(C, 1, N), e.hammer_u64(D, 4294967297n, N);
        e.count_u8(A + 1, 1, N), e.count_u16(B + 2, 7, N), e.count_u32(E, 1, N), e.count_u64(F, 4294967297n, N);
        e.raise_i16(G, 1000 * t - 3000, 900), e.raise_i64(H, BigInt(t) * 1000000n - 5n, N);
        out.counter = e.bump(N);
        out.scratch = e.scratch_swap(0n);
        return out;
    `, { t, N, A, B, C, D, E, F, G, H })));
    const total = THREADS * N;
    assert.equal(view.getUint8(A), (3 * total) & 0xff);
    assert.equal(view.getUint8(A + 1), total & 0xff);
    assert.equal(view.getUint16(B, true), (5 * total) & 0xffff);
    assert.equal(view.getUint16(B + 2, true), (7 * total) & 0xffff);
    assert.equal(view.getUint32(C, true), total);
    assert.equal(view.getBigUint64(D, true), BigInt(total) * 4294967297n);
    assert.equal(view.getUint32(E, true), total);
    assert.equal(view.getBigUint64(F, true), BigInt(total) * 4294967297n);
    assert.equal(view.getInt16(G, true), 1000 * (THREADS - 1) - 3000 + 899);
    assert.equal(view.getBigInt64(H, true), BigInt(THREADS - 1) * 1000000n - 5n + BigInt(N - 1));
    // The shared static counts every thread's increments, each thread-local
    // only its own, from its initial value.
    assert.equal(view.getUint32(shared, true), 7 + total);
    for (const r of results) {
        assert.deepEqual(r.first, [42, 0n], `thread ${r.t}: thread-locals start from their initial values`);
        assert.equal(r.counter, 42 + N, `thread ${r.t}`);
        assert.equal(r.scratch, BigInt(r.t) + 1000n, `thread ${r.t}`);
        assert.equal(r.sharedAt, shared);
        for (const at of [r.counterAt, r.scratchAt]) assert.ok(at >= r.tls && at < r.tls + tlsSize, `thread ${r.t}: a thread-local outside its block`);
    }
    results.sort((a, b) => a.t - b.t);
    log.push(`threads ${results.map(r => `${r.counterAt - r.tls}/${r.scratchAt - r.tls}`).join(" ")}`);

    // wait and notify: alone (nobody to wake, another value, a timeout),
    // then three sleepers the main thread wakes.
    log.push(`alone ${await spawn(`
        return [e.notify(data, 1), e.wait32(data, 1, -1n), e.wait64(data, 1n, -1n), e.wait32(data, 0, 20000000n), e.wait64(data, 0n, 20000000n)];
    `, L)}`);
    const sleepers = [spawn(`return e.wait32(data, 0, -1n);`, W), spawn(`return e.wait32(data, 0, -1n);`, W), spawn(`return e.wait64(data, 0n, -1n);`, W)];
    let woken = 0;
    while (woken < 3) {
        woken += e.notify(W, 3);
        await new Promise(resolve => setTimeout(resolve, 2));
    }
    log.push(`woken ${woken}: ${await Promise.all(sleepers)}, then ${e.notify(W, 3)}`);
    return log;
}

const [reference, candidate] = [await run(process.argv[2]), await run(process.argv[3])];
assert.equal(candidate.length, reference.length);
let failures = 0;
for (let i = 0; i < reference.length; i++) {
    if (reference[i] !== candidate[i] && failures++ < 20) console.error(`reference: ${reference[i]}\ncandidate: ${candidate[i]}`);
}
if (failures) {
    console.error(`${failures} of ${reference.length} results differ`);
    process.exit(1);
}
console.log(`${reference.length} results match on ${THREADS} threads: ${reference.at(-3)}; ${reference.at(-1)}`);
process.exit(0);
