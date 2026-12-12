// Prints the entries of the `target_features` section of a module or of an
// object, one per line (`+simd128`): the features its code uses.
//
//   node target_features.mjs module.wasm
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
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
    const len = u32();
    p += len;
    return bytes.toString("utf8", p - len, p);
};
while (p < bytes.length) {
    const id = bytes[p++];
    const size = u32();
    const end = p + size;
    if (id === 0 && name() === "target_features") {
        for (let n = u32(); n > 0; n--) console.log(String.fromCharCode(bytes[p++]) + name());
    }
    p = end;
}
