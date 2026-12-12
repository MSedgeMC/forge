// Counts the SIMD128 instructions (0xFD prefix) in a module's code section.
//
//   node simd_ops.mjs module.wasm           # prints the count
//   node simd_ops.mjs module.wasm relaxed   # prints the count of each relaxed
//                                           # SIMD instruction, 0x100 to 0x113
//
// Walks every function body instruction by instruction (a raw byte search
// would also find 0xFD inside LEB128 immediates).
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
    let b;
    do b = bytes[p++]; while (b & 0x80);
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
    if (op === 0x41 || op === 0x42) return sleb();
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
        simd++;
        const sub = u32();
        if (sub >= 0x100 && sub <= 0x113) relaxed[sub - 0x100]++;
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
        return;
    }
    // Everything else has no immediate.
}

let simd = 0;
const relaxed = new Array(20).fill(0);
p = 8;
while (p < bytes.length) {
    const id = bytes[p++];
    const size = u32();
    const end = p + size;
    if (id === 10) {
        for (let n = u32(); n > 0; n--) {
            const len = u32();
            const bodyEnd = p + len;
            for (let k = u32(); k > 0; k--) u32(), p++;
            while (p < bodyEnd) instr();
            if (p !== bodyEnd) throw new Error(`decoder lost sync in a function body (at ${p}, end ${bodyEnd})`);
        }
    }
    p = end;
}
console.log(process.argv[3] === "relaxed" ? relaxed.join(" ") : simd);
