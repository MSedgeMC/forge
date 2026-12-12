// What a wasm object or module holds of exception handling, one line per
// fact, to compare two builds:
//
//   node eh_info.mjs file.o|file.wasm
//
//   feature +exception-handling    an entry of the `target_features` section
//   tag import env.__cpp_exception (i32)
//   tag defined (i32)              an entry of the tag section
//   tag-symbol undefined 0x10      a tag of an object's symbol table, its flags
//   tag-relocs 7                   R_WASM_TAG_INDEX_LEB in the code
//   op try_table 12                an instruction and its count
//   clause catch_all_ref 9         a catch clause of a `try_table`
//   legacy try 1                   an instruction of the superseded proposal
//
// Every function body is walked instruction by instruction (a raw byte
// search would also find the opcodes inside immediates).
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
// A value type (`exnref` is 0x69), no result, or a type index.
const blocktype = () => {
    const b = bytes[p];
    if (b === 0x40 || (b >= 0x69 && b <= 0x7f)) p++;
    else sleb();
};
const limits = () => {
    const flags = u32();
    u32();
    if (flags & 1) u32();
};
const VALTYPES = { 0x7f: "i32", 0x7e: "i64", 0x7d: "f32", 0x7c: "f64", 0x7b: "v128", 0x70: "funcref", 0x6f: "externref", 0x69: "exnref" };

const counts = new Map();
const count = what => counts.set(what, (counts.get(what) ?? 0) + 1);
const CLAUSES = ["catch", "catch_ref", "catch_all", "catch_all_ref"];
const LEGACY = { 0x06: "try", 0x07: "catch", 0x09: "rethrow", 0x18: "delegate", 0x19: "catch_all" };
function instr() {
    const op = bytes[p++];
    if (op === 0x1f) {
        count("op try_table");
        blocktype();
        for (let n = u32(); n > 0; n--) {
            const kind = bytes[p++];
            if (kind > 3) throw new Error(`unknown catch clause ${kind}`);
            count(`clause ${CLAUSES[kind]}`);
            if (kind < 2) u32();
            u32();
        }
        return;
    }
    if (op === 0x08) return void (count("op throw"), u32());
    if (op === 0x0a) return void count("op throw_ref");
    if (op in LEGACY) {
        count(`legacy ${LEGACY[op]}`);
        if (op === 0x06) blocktype();
        else if (op !== 0x19) u32();
        return;
    }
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
    }
    // Everything else has no immediate.
}

const out = [];
const types = [];
const signature = index => `(${types[index].join(", ")})`;
p = 8;
while (p < bytes.length) {
    const id = bytes[p++];
    const size = u32();
    const end = p + size;
    if (id === 1) {
        for (let n = u32(); n > 0; n--) {
            if (bytes[p++] !== 0x60) throw new Error("not a function type");
            const params = [];
            for (let k = u32(); k > 0; k--) params.push(VALTYPES[bytes[p++]] ?? "?");
            for (let k = u32(); k > 0; k--) p++;
            types.push(params);
        }
    } else if (id === 2) {
        for (let n = u32(); n > 0; n--) {
            const from = name();
            const what = name();
            const kind = bytes[p++];
            if (kind === 0) u32();
            else if (kind === 1) p++, limits();
            else if (kind === 2) limits();
            else if (kind === 3) p += 2;
            else if (kind === 4) {
                const attribute = bytes[p++];
                out.push(`tag import ${from}.${what} ${signature(u32())}${attribute ? ` attribute ${attribute}` : ""}`);
            }
        }
    } else if (id === 13) {
        for (let n = u32(); n > 0; n--) {
            const attribute = bytes[p++];
            out.push(`tag defined ${signature(u32())}${attribute ? ` attribute ${attribute}` : ""}`);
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
                const feature = name();
                if (feature === "exception-handling") out.push(`feature ${prefix}${feature}`);
            }
        } else if (section === "linking") {
            u32();
            while (p < end) {
                const type = bytes[p++];
                const subEnd = u32() + p;
                if (type === 8) {
                    for (let n = u32(); n > 0; n--) {
                        const kind = bytes[p++];
                        const flags = u32();
                        if (kind === 1) {
                            name();
                            if (!(flags & 0x10)) u32(), u32(), u32();
                        } else if (kind === 3) u32();
                        else {
                            u32();
                            const named = !(flags & 0x10) || flags & 0x40;
                            const symbol = named ? name() : "";
                            if (kind === 4) {
                                out.push(`tag-symbol ${flags & 0x10 ? "undefined" : "defined"} 0x${flags.toString(16)}${symbol && ` ${symbol}`}`);
                            }
                        }
                    }
                }
                p = subEnd;
            }
        } else if (section === "reloc.CODE") {
            u32();
            let tags = 0;
            for (let n = u32(); n > 0; n--) {
                const type = bytes[p++];
                u32(), u32();
                if ([3, 4, 5, 8, 9, 11, 14, 15, 16, 17, 21, 22, 23, 25].includes(type)) sleb();
                tags += type === 10;
            }
            out.push(`tag-relocs ${tags}`);
        }
    }
    p = end;
}
for (const [what, n] of counts) out.push(`${what} ${n}`);
console.log(out.sort().join("\n"));
