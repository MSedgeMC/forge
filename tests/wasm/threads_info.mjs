// What a wasm object or module holds of the threads proposal, one line per
// fact, to compare two builds with `cmp`:
//
//   node threads_info.mjs file.o|file.wasm
//
//   feature +atomics              an entry of the `target_features` section
//   memory shared imported 17 16384
//   op i32.atomic.rmw.add 12      an instruction (0xFE prefix) and its count
//   segment .tdata.COUNTER tls    a data segment of an object, and its flags
//   tls-symbols 2                 data symbols with WASM_SYM_TLS
//   tls-relocs 3                  R_WASM_MEMORY_ADDR_TLS_SLEB in the code
//   export __tls_size 16          an exported constant `i32` global
//
// Every function body is walked instruction by instruction (a raw byte
// search would also find 0xFE inside LEB128 immediates).
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
let p = 0;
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
    let r = 0n, shift = 0n, b;
    do {
        b = bytes[p++];
        r |= BigInt(b & 0x7f) << shift;
        shift += 7n;
    } while (b & 0x80);
    return Number(BigInt.asIntN(Number(shift), r));
};
const name = () => {
    const length = u32();
    p += length;
    return new TextDecoder().decode(bytes.subarray(p - length, p));
};
const memarg = () => {
    const align = u32();
    if (align & 0x40) u32();
    u32();
};
const blocktype = () => {
    const b = bytes[p];
    if (b === 0x40 || (b >= 0x6f && b <= 0x7f)) p++;
    else sleb();
};
const limits = () => {
    const flags = u32();
    const initial = u32();
    return { flags, initial, maximum: flags & 1 ? u32() : "none" };
};

const WIDTHS = ["i32.atomic.", "i64.atomic.", "i32.atomic.", "i32.atomic.", "i64.atomic.", "i64.atomic.", "i64.atomic."];
const NARROW = ["", "", "8", "16", "8", "16", "32"];
const RMW = ["add", "sub", "and", "or", "xor", "xchg", "cmpxchg"];
function atomicName(sub) {
    if (sub <= 3) return ["memory.atomic.notify", "memory.atomic.wait32", "memory.atomic.wait64", "atomic.fence"][sub];
    const k = (sub - 0x10) % 7;
    if (sub < 0x17) return `${WIDTHS[k]}load${NARROW[k]}${NARROW[k] ? "_u" : ""}`;
    if (sub < 0x1e) return `${WIDTHS[k]}store${NARROW[k]}`;
    const op = RMW[Math.floor((sub - 0x1e) / 7)];
    if (op === undefined) throw new Error(`unknown threads instruction 0xFE ${sub}`);
    return `${WIDTHS[(sub - 0x1e) % 7]}rmw${NARROW[(sub - 0x1e) % 7]}.${op}${NARROW[(sub - 0x1e) % 7] ? "_u" : ""}`;
}

const ops = new Map();
function instr() {
    const op = bytes[p++];
    if (op >= 0x02 && op <= 0x04) return blocktype();
    if (op === 0x0c || op === 0x0d || op === 0x10 || op === 0x12 || op === 0xd2) return void u32();
    if (op === 0x0e) {
        for (let n = u32(); n > 0; n--) u32();
        return void u32();
    }
    if (op === 0x11 || op === 0x13) return void (u32(), u32());
    if (op === 0x1c) {
        for (let n = u32(); n > 0; n--) p++;
        return;
    }
    if (op >= 0x20 && op <= 0x26) return void u32();
    if (op >= 0x28 && op <= 0x3e) return memarg();
    if (op === 0x3f || op === 0x40) return void u32();
    if (op === 0x41 || op === 0x42) return void sleb();
    if (op === 0x43) return void (p += 4);
    if (op === 0x44) return void (p += 8);
    if (op === 0xd0) return void p++;
    if (op === 0xfc) {
        const sub = u32();
        if (sub === 8 || sub === 10 || sub === 12 || sub === 14) u32(), u32();
        else if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) u32();
        return;
    }
    if (op === 0xfd) {
        const sub = u32();
        if (sub <= 11 || sub === 92 || sub === 93) memarg();
        else if (sub === 12 || sub === 13) p += 16;
        else if (sub >= 21 && sub <= 34) p++;
        else if (sub >= 84 && sub <= 91) memarg(), p++;
        return;
    }
    if (op === 0xfe) {
        const sub = u32();
        if (sub === 3) p++;
        else memarg();
        const what = atomicName(sub);
        ops.set(what, (ops.get(what) ?? 0) + 1);
    }
    // Everything else has no immediate.
}

const out = [];
const globals = [];
let importedGlobals = 0;
const exports = [];
p = 8;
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
            else if (kind === 2) {
                const m = limits();
                out.push(`memory ${m.flags & 2 ? "shared" : "unshared"} imported ${m.initial} ${m.maximum}`);
            } else if (kind === 3) p += 2, importedGlobals++;
            else if (kind === 4) p++, u32();
        }
    } else if (id === 5) {
        for (let n = u32(); n > 0; n--) {
            const m = limits();
            out.push(`memory ${m.flags & 2 ? "shared" : "unshared"} defined ${m.initial} ${m.maximum}`);
        }
    } else if (id === 6) {
        for (let n = u32(); n > 0; n--) {
            const type = bytes[p++];
            const mutable = bytes[p++];
            // Only `i32.const` initializers are read.
            let value;
            if (bytes[p] === 0x41) p++, value = sleb();
            while (bytes[p++] !== 0x0b);
            globals.push(type === 0x7f && !mutable ? value : undefined);
        }
    } else if (id === 7) {
        for (let n = u32(); n > 0; n--) {
            const what = name();
            const kind = bytes[p++];
            const index = u32();
            if (kind === 3) exports.push([what, index]);
        }
    } else if (id === 10) {
        for (let n = u32(); n > 0; n--) {
            const len = u32();
            const bodyEnd = p + len;
            for (let k = u32(); k > 0; k--) u32(), p++;
            while (p < bodyEnd) instr();
            if (p !== bodyEnd) throw new Error(`decoder lost sync in a function body (at ${p}, end ${bodyEnd})`);
        }
    } else if (id === 0) {
        const section = name();
        if (section === "target_features") {
            for (let n = u32(); n > 0; n--) {
                const prefix = String.fromCharCode(bytes[p++]);
                out.push(`feature ${prefix}${name()}`);
            }
        } else if (section === "linking") {
            u32();
            while (p < end) {
                const type = bytes[p++];
                const subEnd = u32() + p;
                if (type === 5) {
                    for (let n = u32(); n > 0; n--) {
                        const segment = name();
                        u32();
                        const flags = u32();
                        out.push(`segment ${segment}${flags & 2 ? " tls" : ""}${flags & 1 ? " strings" : ""}`);
                    }
                } else if (type === 8) {
                    let tls = 0;
                    for (let n = u32(); n > 0; n--) {
                        const kind = bytes[p++];
                        const flags = u32();
                        if (kind === 1) {
                            name();
                            if (!(flags & 0x10)) u32(), u32(), u32();
                            tls += (flags & 0x100) !== 0;
                        } else if (kind === 3) u32();
                        else {
                            u32();
                            if (!(flags & 0x10) || flags & 0x40) name();
                        }
                    }
                    out.push(`tls-symbols ${tls}`);
                }
                p = subEnd;
            }
        } else if (section === "reloc.CODE") {
            u32();
            let tls = 0;
            for (let n = u32(); n > 0; n--) {
                const type = bytes[p++];
                u32(), u32();
                if ([3, 4, 5, 8, 9, 11, 14, 15, 16, 17, 21, 22, 23, 25].includes(type)) sleb();
                tls += type === 21;
            }
            out.push(`tls-relocs ${tls}`);
        }
    }
    p = end;
}
for (const [what, index] of exports) {
    const value = globals[index - importedGlobals];
    if (value !== undefined && /^__tls_(size|align)$/.test(what)) out.push(`export ${what} ${value}`);
}
for (const [what, count] of ops) out.push(`op ${what} ${count}`);
console.log(out.sort().join("\n"));
