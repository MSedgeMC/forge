// Calls every export of two builds of tests/rust/wasm_tail.rs with the same
// arguments and compares what they return:
//
//   node tail_calls.mjs reference.wasm candidate.wasm [export,...]
//
// (or, named last, the exports of two builds of
// tests/rust/wasm_tail_attr.rs). The recursions are ten million calls deep:
// a build whose `become` grows the stack (the engine's or the shadow stack)
// fails here, whatever the reference does. The candidate must also hold at
// least as many `return_call` / `return_call_indirect` instructions as the
// reference, whose every `become` is one, and a `return_call` for each
// `become` of a function by its name (`direct`).
import { readFileSync } from "node:fs";

/// The `return_call` (0x12) and `return_call_indirect` (0x13) instructions
/// of a module's code section, walked instruction by instruction (a raw
/// byte search would also find the opcodes inside immediates): how many in
/// all (`count`), and of each kind in every exported function (`of`).
function returnCalls(bytes) {
    let p = 8;
    let count = 0;
    let imported = 0;
    const exported = {};
    const bodies = [];
    let body;
    const u32 = () => {
        let r = 0, shift = 0, b;
        do {
            b = bytes[p++];
            r += (b & 0x7f) * 2 ** shift;
            shift += 7;
        } while (b & 0x80);
        return r;
    };
    const sleb = () => {
        let b;
        do b = bytes[p++]; while (b & 0x80);
    };
    const memarg = () => {
        const align = u32();
        if (align & 0x40) u32();
        u32();
    };
    const instr = () => {
        const op = bytes[p++];
        if (op >= 0x02 && op <= 0x04) {
            const b = bytes[p];
            if (b === 0x40 || (b >= 0x6f && b <= 0x7f)) p++;
            else sleb();
        } else if (op === 0x12) {
            count++;
            body.direct++;
            u32();
        } else if (op === 0x13) {
            count++;
            body.indirect++;
            u32(), u32();
        } else if (op === 0x0c || op === 0x0d || op === 0x10 || op === 0xd2) u32();
        else if (op === 0x0e) {
            for (let n = u32(); n > 0; n--) u32();
            u32();
        } else if (op === 0x11) u32(), u32();
        else if (op === 0x1c) p += u32();
        else if (op >= 0x20 && op <= 0x26) u32();
        else if (op >= 0x28 && op <= 0x3e) memarg();
        else if (op === 0x3f || op === 0x40) u32();
        else if (op === 0x41 || op === 0x42) sleb();
        else if (op === 0x43) p += 4;
        else if (op === 0x44) p += 8;
        else if (op === 0xd0) p++;
        else if (op === 0xfc) {
            const sub = u32();
            if (sub === 8 || sub === 10 || sub === 12 || sub === 14) u32(), u32();
            else if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) u32();
        } else if (op === 0xfd || op === 0xfe) {
            throw new Error("vector or atomic instruction in a module built without them");
        }
        // Everything else has no immediate.
    };
    while (p < bytes.length) {
        const id = bytes[p++];
        const end = u32() + p;
        const name = () => {
            const len = u32();
            p += len;
            return new TextDecoder().decode(bytes.subarray(p - len, p));
        };
        const limits = () => {
            const flags = u32();
            u32();
            if (flags & 1) u32();
        };
        if (id === 2) {
            // Imported functions come first in the function index space.
            for (let n = u32(); n > 0; n--) {
                name(), name();
                const kind = bytes[p++];
                if (kind === 0) imported++, u32();
                else if (kind === 1) p++, limits();
                else if (kind === 2) limits();
                else if (kind === 3) p += 2;
                else p++, u32();
            }
        } else if (id === 7) {
            for (let n = u32(); n > 0; n--) {
                const field = name();
                const kind = bytes[p++];
                const index = u32();
                if (kind === 0) exported[field] = index;
            }
        } else if (id === 10) {
            for (let n = u32(); n > 0; n--) {
                const bodyEnd = u32() + p;
                bodies.push(body = { direct: 0, indirect: 0 });
                for (let k = u32(); k > 0; k--) u32(), p++;
                while (p < bodyEnd) instr();
                if (p !== bodyEnd) throw new Error(`decoder lost sync in a function body (at ${p}, end ${bodyEnd})`);
            }
        }
        p = end;
    }
    const of = {};
    for (const [field, index] of Object.entries(exported)) of[field] = bodies[index - imported];
    return { count, of };
}

const DEEP = 10_000_001;
const cases = {
    has_tail_call: [[]],
    is_even: [[0], [1], [2], [DEEP], [DEEP + 1]],
    interp: [[0, 5n], [1, 5n], [17, 0x1234_5678_9abc_def0n], [DEEP, 3n], [DEEP + 6, -1n]],
    wide_lo: [[0n], [3n], [BigInt(DEEP)]],
    wide_hi: [[0n], [3n], [BigInt(DEEP)]],
    pair: [[0n], [1n], [90n], [BigInt(DEEP)]],
    small_pair: [[0], [1], [40], [DEEP]],
    exported_wide: [[0n, 1n, 2n], [5n, -1n, 7n], [BigInt(DEEP), 0x0123_4567_89ab_cdefn, 3n]],
    buffer: [[0], [1], [1000], [DEEP]],
    by_value: [[0, 9n], [7, 9n], [DEEP, 0x0fed_cba9_8765_4321n]],
    swapped: [[0, 4n], [1, 4n], [2, 4n], [DEEP, 11n], [DEEP + 1, 11n]],
    dynamic: [[0, 1n], [1, 1n], [15, 1n], [1000, 0x55n]],
    mixed: [[0, 6], [0, 7], [1, 7], [12, 3], [DEEP, 9], [DEEP + 1, 9]],
    picked: [[0], [1], [2], [41], [DEEP], [DEEP + 1]],
    alike: [[0, 0], [3, 4], [DEEP, 7], [0x8000_0001, 0xffff_ffff]],
    three_arms: [[0, 5n], [1, 5n], [2, 5n], [19, 0x1234_5678_9abc_def0n], [DEEP, 3n], [DEEP + 5, -1n]],
    not_in_tail_position: [[0], [5], [DEEP]],
};
// The exports of tests/rust/wasm_tail_attr.rs, called when named, and the
// `become`s behind each: the candidate holds a tail call for every one (the
// reference may hold more, where LLVM duplicated one).
const named = {
    per_function: [[0, 7], [1, 7], [2, 8], [DEEP, 7], [DEEP + 1, 0x8000_0001]],
};
const becomes = { per_function: 4 };

// What an export returns, for the calls the reference cannot make: at -O0
// LLVM's `become` of a function that returns two `u32` keeps its caller's
// frame, and the engine's stack overflows.
const models = {
    small_pair: n => {
        let [a, b] = [0, 1];
        for (; n > 0; n--) [a, b] = [b, (a + b) >>> 0];
        return String((a ^ ((b << 16) | (b >>> 16))) | 0);
    },
    picked: n => {
        let [a, b] = [1, 2];
        for (; n > 0; n--) [a, b] = n & 1 ? [a ^ b, (b << 3) | (b >>> 29)] : [b, (a + b) >>> 0];
        return String((a ^ ((b << 16) | (b >>> 16))) | 0);
    },
};

// Exports whose every `become` names its callee: how many `return_call`
// the candidate holds there, and no `return_call_indirect` (a callee that
// became an operand of a call shared by the arms is one).
const direct = { three_arms: 3 };

const OVERFLOW = "stack overflow";

function load(path) {
    const bytes = readFileSync(path);
    const exports = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
    const call = (name, args) => {
        const sp = exports.__stack_pointer.value;
        let r;
        try {
            if (name === "exported_wide") {
                // Its `u128` comes back through the pointer in front.
                const at = exports.out();
                exports[name](at, ...args);
                const m = new DataView(exports.memory.buffer);
                r = `${m.getBigUint64(at, true)}:${m.getBigUint64(at + 8, true)}`;
            } else {
                r = String(exports[name](...args));
            }
        } catch (e) {
            if (!(e instanceof RangeError)) throw e;
            exports.__stack_pointer.value = sp;
            return OVERFLOW;
        }
        if (exports.__stack_pointer.value !== sp) throw new Error(`${path}: ${name} left the shadow stack moved`);
        return r;
    };
    const { count, of } = returnCalls(bytes);
    return { call, returnCalls: count, returnCallsOf: of };
}

const [reference, candidate] = process.argv.slice(2, 4).map(load);
const chosen = process.argv[4]
    ? Object.fromEntries(process.argv[4].split(",").map(name => {
        if (!named[name]) throw new Error(`no cases for ${name}`);
        return [name, named[name]];
    }))
    : cases;
const least = process.argv[4] ? Object.keys(chosen).reduce((n, name) => n + becomes[name], 0) : reference.returnCalls;
let calls = 0, failures = 0;
for (const [name, argLists] of Object.entries(chosen)) {
    for (const args of argLists) {
        let [want, got] = [reference.call(name, args), candidate.call(name, args)];
        if (want === OVERFLOW && models[name]) want = models[name](...args);
        calls++;
        // An overflow of the candidate is never what was expected, even
        // where the reference overflows too and no model says what it
        // would have returned.
        if ((want !== got || got === OVERFLOW) && failures++ < 20) console.error(`${name}(${args.join(", ")}): reference ${want}, candidate ${got}`);
    }
}
if (chosen.has_tail_call && reference.call("has_tail_call", []) !== "1") {
    failures++;
    console.error('cfg(target_feature = "tail-call") is off');
}
if (reference.returnCalls === 0 || candidate.returnCalls < least) {
    failures++;
    console.error(`tail calls: reference ${reference.returnCalls}, candidate ${candidate.returnCalls}, expected ${least} or more`);
}
for (const [name, want] of Object.entries(direct)) {
    if (!chosen[name]) continue;
    const got = candidate.returnCallsOf[name];
    if (got?.direct !== want || got.indirect !== 0) {
        failures++;
        console.error(`${name}: candidate has ${got?.direct} return_call and ${got?.indirect} return_call_indirect, expected ${want} and 0`);
    }
}
if (failures) {
    console.error(`${failures} failures in ${calls} calls`);
    process.exit(1);
}
console.log(`${calls} calls agree (tail calls: reference ${reference.returnCalls}, candidate ${candidate.returnCalls})`);
