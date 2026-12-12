//! Rust symbol demangling (legacy `_ZN…E` and v0 `_R…`), and the crate a
//! symbol belongs to: enough for `forge size` to name functions and group
//! them, without a dependency.

/// A demangled symbol: its readable name and the crate that defines it
/// (`None`: not a Rust symbol).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Demangled {
    pub name: String,
    pub krate: Option<String>,
}

/// Demangles `sym` (with or without Mach-O's extra leading underscore). A
/// symbol that is not Rust's comes back as it is, without a crate.
pub fn demangle(sym: &str) -> Demangled {
    // LLVM and linkers add suffixes: `.llvm.123`, `.cold`, `$got`...
    let base = sym.split_once(".llvm.").map_or(sym, |(b, _)| b);
    for prefix in ["_R", "__R"] {
        if let Some(rest) = base.strip_prefix(prefix)
            && rest.starts_with(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit())
            && let Some(d) = v0(rest)
        {
            return d;
        }
    }
    for prefix in ["_ZN", "__ZN"] {
        if let Some(rest) = base.strip_prefix(prefix)
            && let Some(name) = legacy(rest)
        {
            let krate = crate_of_legacy(&name);
            return Demangled { name, krate };
        }
    }
    Demangled { name: sym.to_string(), krate: None }
}

// ---------------------------------------------------------------- legacy

fn legacy(mut s: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    loop {
        if let Some(rest) = s.strip_prefix('E') {
            // Anything after `E` but a `.suffix` is a C++ signature.
            if !(rest.is_empty() || rest.starts_with('.') || rest.starts_with('$')) {
                return None;
            }
            break;
        }
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return None;
        }
        let len: usize = s[..digits].parse().ok()?;
        let end = digits.checked_add(len)?;
        let ident = s.get(digits..end)?;
        s = &s[end..];
        parts.push(ident.to_string());
    }
    if parts.is_empty() {
        return None;
    }
    if parts.len() > 1 && is_legacy_hash(parts.last()?) {
        parts.pop();
    }
    Some(parts.iter().map(|p| unescape_legacy(p)).collect::<Vec<_>>().join("::"))
}

fn is_legacy_hash(s: &str) -> bool {
    s.len() == 17 && s.starts_with('h') && s[1..].bytes().all(|b| b.is_ascii_hexdigit())
}

fn unescape_legacy(ident: &str) -> String {
    let ident = if ident.starts_with("_$") { &ident[1..] } else { ident };
    let mut out = String::with_capacity(ident.len());
    let mut rest = ident;
    while let Some(c) = rest.chars().next() {
        if c == '.' {
            if rest.starts_with("..") {
                out.push_str("::");
                rest = &rest[2..];
            } else {
                out.push('.');
                rest = &rest[1..];
            }
            continue;
        }
        if c == '$'
            && let Some(end) = rest[1..].find('$')
        {
            let code = &rest[1..1 + end];
            let rep = match code {
                "SP" => Some('@'),
                "BP" => Some('*'),
                "RF" => Some('&'),
                "LT" => Some('<'),
                "GT" => Some('>'),
                "LP" => Some('('),
                "RP" => Some(')'),
                "C" => Some(','),
                _ => code.strip_prefix('u').and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32),
            };
            if let Some(r) = rep {
                out.push(r);
                rest = &rest[2 + end..];
                continue;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

const STD_CRATES: &[&str] = &["std", "core", "alloc", "proc_macro", "test"];
const PRIMITIVE_TYPES: &[&str] = &[
    "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64",
    "u128", "usize", "f16", "f32", "f64", "f128",
];

/// The crate of a legacy-demangled name. In `<A as B>::f`, A's crate, unless
/// A is a standard or primitive type and B is someone else's trait.
fn crate_of_legacy(name: &str) -> Option<String> {
    if let Some(inner) = name.strip_prefix('<') {
        let (ty, trait_) = split_as(inner);
        let ty_crate = path_root(ty);
        let tr_crate = trait_.and_then(path_root);
        return match (ty_crate, tr_crate) {
            (Some(t), Some(tr)) if STD_CRATES.contains(&t.as_str()) && !STD_CRATES.contains(&tr.as_str()) => Some(tr),
            (Some(t), _) => Some(t),
            (None, tr) => tr,
        };
    }
    path_root(name)
}

/// `A as B>::rest` → (`A`, `B`), at the outer nesting level.
fn split_as(s: &str) -> (&str, Option<&str>) {
    let mut depth = 0i32;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' if depth == 0 => return (&s[..i], None),
            b'>' | b')' | b']' => depth -= 1,
            b' ' if depth == 0 && s[i..].starts_with(" as ") => {
                let rest = &s[i + 4..];
                let mut d = 0i32;
                let end = rest
                    .char_indices()
                    .find(|&(_, c)| {
                        match c {
                            '<' | '(' | '[' => d += 1,
                            '>' if d == 0 => return true,
                            '>' | ')' | ']' => d -= 1,
                            _ => {}
                        }
                        false
                    })
                    .map_or(rest.len(), |(j, _)| j);
                return (&s[..i], Some(&rest[..end]));
            }
            _ => {}
        }
        i += 1;
    }
    (s, None)
}

fn path_root(path: &str) -> Option<String> {
    let first = path.split("::").next()?;
    let first = first.split('<').next()?;
    (!PRIMITIVE_TYPES.contains(&first)
        && !first.is_empty()
        && first.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !first.starts_with(|c: char| c.is_ascii_digit()))
    .then(|| first.to_string())
}

// -------------------------------------------------------------------- v0

/// The most a v0 symbol may print: backreferences can make a short symbol
/// expand exponentially, so the work and the output are bounded (a symbol
/// over either stays mangled).
const MAX_OUTPUT: usize = 16 * 1024;
const MAX_STEPS: u32 = 100_000;
/// Matches `rustc-demangle`'s `SMALL_PUNYCODE_LEN`: bounds `Vec::insert` work
/// and decoded identifier length against crafted long punycode inputs.
const MAX_PUNYCODE_LEN: usize = 128;

/// Demangles the part of a v0 symbol after `_R`.
fn v0(s: &str) -> Option<Demangled> {
    let mut p = V0 { s: s.as_bytes(), pos: 0, out: String::new(), krate: None, depth: 0, steps: 0, bound_lifetimes: 0 };
    // An encoding version (decimal) precedes the path when not 0.
    if p.peek()?.is_ascii_digit() {
        return None;
    }
    p.path(true)?;
    if p.out.len() > MAX_OUTPUT {
        return None;
    }
    // An instantiating crate may follow; it is not printed. Its path ends
    // where a nested item's suffix would begin.
    let mut rest = &s[p.pos..];
    if rest.starts_with(|c: char| c.is_ascii_uppercase()) {
        let saved = std::mem::take(&mut p.out);
        let parsed = p.path(false).is_some();
        p.out = saved;
        rest = if parsed { &s[p.pos..] } else { "" };
    }
    // A nested item's numeric suffix (`.0`, `.0.0`) is part of its name:
    // `THREAD_INFO.0` and `THREAD_INFO.1` are different symbols, not one.
    // Decoration suffixes (`.cold`, `.llvm.123`) are dropped: they name the
    // same item.
    if let Some(suffix) = rest.strip_prefix('.')
        && suffix.split('.').all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    {
        p.out.push_str(rest);
    }
    Some(Demangled { name: p.out, krate: p.krate })
}

/// Decodes a v0 identifier's punycode (`u`-prefixed): the ASCII part is
/// before the last `_`, and insertion codes after it place the other
/// characters (RFC 3492). `None`: no valid decoding or over `MAX_PUNYCODE_LEN`.
fn punycode_decode(text: &str) -> Option<String> {
    let (ascii, puny) = match text.rfind('_') {
        Some(i) => (&text[..i], &text[i + 1..]),
        None => ("", text),
    };
    if puny.is_empty() || !ascii.is_ascii() || ascii.len() >= MAX_PUNYCODE_LEN {
        return None;
    }
    let mut out: Vec<char> = ascii.chars().collect();
    let mut bytes = puny.bytes().peekable();
    const BASE: u64 = 36;
    const T_MIN: u64 = 1;
    const T_MAX: u64 = 26;
    const SKEW: u64 = 38;
    let mut damp = 700;
    let mut bias = 72;
    let mut i: u64 = 0;
    let mut n: u64 = 0x80;
    loop {
        // One delta: where the next character goes, and which one it is.
        let mut delta: u64 = 0;
        let mut w: u64 = 1;
        let mut k: u64 = 0;
        loop {
            k += BASE;
            let t = k.saturating_sub(bias).clamp(T_MIN, T_MAX);
            let d = match bytes.next()? {
                d @ b'a'..=b'z' => d - b'a',
                d @ b'0'..=b'9' => 26 + (d - b'0'),
                _ => return None,
            } as u64;
            delta = delta.checked_add(d.checked_mul(w)?)?;
            if d < t {
                break;
            }
            w = w.checked_mul(BASE - t)?;
        }
        if out.len() >= MAX_PUNYCODE_LEN {
            return None;
        }
        let len = out.len() as u64 + 1;
        i = i.checked_add(delta)?;
        n = n.checked_add(i / len)?;
        i %= len;
        out.insert(usize::try_from(i).ok()?, char::from_u32(u32::try_from(n).ok()?)?);
        i += 1;
        // No more deltas: the rest of the identifier is ASCII.
        if bytes.peek().is_none() {
            return Some(out.into_iter().collect());
        }
        // Bias adaptation, as in the RFC.
        delta /= damp;
        damp = 2;
        delta += delta / len;
        let mut k: u64 = 0;
        while delta > ((BASE - T_MIN) * T_MAX) / 2 {
            delta /= BASE - T_MIN;
            k += BASE;
        }
        bias = k + ((BASE - T_MIN + 1) * delta) / (delta + SKEW);
    }
}

struct V0<'a> {
    s: &'a [u8],
    pos: usize,
    out: String,
    krate: Option<String>,
    depth: u32,
    /// Nodes decoded so far, backreferences included.
    steps: u32,
    /// Late-bound lifetimes in scope (`for<...>`), innermost last.
    bound_lifetimes: u32,
}

impl V0<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn base62(&mut self) -> Option<u64> {
        if self.eat(b'_') {
            return Some(0);
        }
        let mut x: u64 = 0;
        loop {
            let c = self.next()?;
            if c == b'_' {
                return x.checked_add(1);
            }
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'z' => 10 + c - b'a',
                b'A'..=b'Z' => 36 + c - b'A',
                _ => return None,
            };
            x = x.checked_mul(62)?.checked_add(d as u64)?;
        }
    }

    fn opt_base62(&mut self, tag: u8) -> Option<u64> {
        if self.eat(tag) { self.base62().and_then(|x| x.checked_add(1)) } else { Some(0) }
    }

    fn decimal(&mut self) -> Option<usize> {
        // One digit, and more only after a nonzero first one: a length of 0
        // is the single `0` of an empty identifier, and the identifier after
        // it may start with a digit too (`...s9_00...` names two of them).
        let first = self.next()?;
        if !first.is_ascii_digit() {
            return None;
        }
        if first == b'0' {
            return Some(0);
        }
        let mut n = usize::from(first - b'0');
        while let Some(d) = self.peek().filter(|c| c.is_ascii_digit()) {
            self.pos += 1;
            n = n.checked_mul(10)?.checked_add(usize::from(d - b'0'))?;
        }
        Some(n)
    }

    fn ident(&mut self) -> Option<(String, u64)> {
        let dis = self.opt_base62(b's')?;
        let name = self.undisambiguated_ident()?;
        Some((name, dis))
    }

    fn undisambiguated_ident(&mut self) -> Option<String> {
        let puny = self.eat(b'u');
        let len = self.decimal()?;
        self.eat(b'_');
        let end = self.pos.checked_add(len)?;
        let bytes = self.s.get(self.pos..end)?;
        self.pos = end;
        if len > MAX_OUTPUT {
            return None;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        Some(if puny { punycode_decode(text).unwrap_or_else(|| format!("{{punycode:{text}}}")) } else { text.to_string() })
    }

    fn enter(&mut self) -> Option<()> {
        self.depth += 1;
        self.steps += 1;
        (self.depth < 200 && self.steps <= MAX_STEPS && self.out.len() <= MAX_OUTPUT).then_some(())
    }

    fn backref<F: FnOnce(&mut Self) -> Option<()>>(&mut self, f: F) -> Option<()> {
        let target = usize::try_from(self.base62()?).ok()?;
        // The position counts from the start of the symbol, after `_R`.
        if target >= self.pos {
            return None;
        }
        let saved = self.pos;
        self.pos = target;
        self.enter()?;
        let r = f(self);
        self.depth -= 1;
        self.pos = saved;
        r
    }

    fn path(&mut self, top: bool) -> Option<()> {
        self.enter()?;
        let tag = self.next()?;
        match tag {
            b'C' => {
                let (name, _) = self.ident()?;
                if self.krate.is_none() {
                    self.krate = Some(name.clone());
                }
                self.out.push_str(&name);
            }
            b'M' => {
                self.impl_path()?;
                self.out.push('<');
                self.ty()?;
                self.out.push('>');
            }
            b'X' => {
                self.impl_path()?;
                self.out.push('<');
                self.ty()?;
                self.out.push_str(" as ");
                self.path(false)?;
                self.out.push('>');
            }
            b'Y' => {
                self.out.push('<');
                self.ty()?;
                self.out.push_str(" as ");
                self.path(false)?;
                self.out.push('>');
            }
            b'N' => {
                let ns = self.next()?;
                self.path(top)?;
                let (name, dis) = self.ident()?;
                match ns {
                    b'C' => {
                        self.out.push_str("::{closure");
                        if !name.is_empty() {
                            self.out.push(':');
                            self.out.push_str(&name);
                        }
                        self.out.push_str(&format!("#{dis}}}"));
                    }
                    b'S' => {
                        self.out.push_str("::{shim");
                        if !name.is_empty() {
                            self.out.push(':');
                            self.out.push_str(&name);
                        }
                        self.out.push_str(&format!("#{dis}}}"));
                    }
                    b'A'..=b'Z' => {
                        self.out.push_str("::{");
                        self.out.push(ns as char);
                        if !name.is_empty() {
                            self.out.push(':');
                            self.out.push_str(&name);
                        }
                        self.out.push_str(&format!("#{dis}}}"));
                    }
                    _ => {
                        if !name.is_empty() {
                            self.out.push_str("::");
                            self.out.push_str(&name);
                        }
                    }
                }
            }
            b'I' => {
                // A path in a value position is still one with its own
                // turbofish: `a::f::<u8>::g`.
                self.path(top)?;
                // Generic arguments of a value path take a turbofish.
                if top {
                    self.out.push_str("::");
                }
                self.out.push('<');
                let mut first = true;
                while !self.eat(b'E') {
                    if !first {
                        self.out.push_str(", ");
                    }
                    first = false;
                    self.generic_arg()?;
                }
                self.out.push('>');
            }
            b'B' => self.backref(|p| p.path(top))?,
            _ => return None,
        }
        self.depth -= 1;
        Some(())
    }

    fn impl_path(&mut self) -> Option<()> {
        // The impl's own path is not printed; its crate is the symbol's.
        self.opt_base62(b's')?;
        let saved = std::mem::take(&mut self.out);
        let r = self.path(false);
        self.out = saved;
        r
    }

    fn generic_arg(&mut self) -> Option<()> {
        if self.eat(b'L') {
            let l = self.base62()?;
            self.lifetime(l)
        } else if self.eat(b'K') {
            self.konst()
        } else {
            self.ty()
        }
    }

    /// A lifetime by index: `'_` for 0, else a letter of the binder it is
    /// bound in (`'a` outermost; De Bruijn index 1, the innermost, gets the
    /// last letter), `'_123` past `z`.
    fn lifetime(&mut self, l: u64) -> Option<()> {
        self.out.push('\'');
        if l == 0 {
            self.out.push('_');
            return Some(());
        }
        let depth = (self.bound_lifetimes as u64).checked_sub(l)?;
        if depth < 26 {
            self.out.push((b'a' + depth as u8) as char);
        } else {
            self.out.push('_');
            self.out.push_str(&depth.to_string());
        }
        Some(())
    }

    /// Runs `f` in a `G` binder: its lifetimes are printed (`for<'a, ...>`)
    /// and named while it runs.
    fn in_binder<F: FnOnce(&mut Self) -> Option<()>>(&mut self, f: F) -> Option<()> {
        let bound = u32::try_from(self.opt_base62(b'G')?).ok()?;
        self.steps = self.steps.checked_add(bound).filter(|&s| s <= MAX_STEPS)?;
        if bound > 0 {
            self.out.push_str("for<");
            for i in 0..bound {
                if i > 0 {
                    self.out.push_str(", ");
                }
                if self.out.len() > MAX_OUTPUT {
                    return None;
                }
                self.bound_lifetimes += 1;
                self.lifetime(1)?;
            }
            self.out.push_str("> ");
        }
        let r = f(self);
        self.bound_lifetimes -= bound;
        r
    }

    fn basic(c: u8) -> Option<&'static str> {
        Some(match c {
            b'a' => "i8",
            b'b' => "bool",
            b'c' => "char",
            b'd' => "f64",
            b'e' => "str",
            b'f' => "f32",
            b'h' => "u8",
            b'i' => "isize",
            b'j' => "usize",
            b'l' => "i32",
            b'm' => "u32",
            b'n' => "i128",
            b'o' => "u128",
            b's' => "i16",
            b't' => "u16",
            b'u' => "()",
            b'v' => "...",
            b'x' => "i64",
            b'y' => "u64",
            b'z' => "!",
            b'p' => "_",
            _ => return None,
        })
    }

    fn ty(&mut self) -> Option<()> {
        self.enter()?;
        // The unstable splat feature marks a function argument type.
        if self.eat(b'w') {
            self.out.push_str("#[splat] ");
        }
        let c = self.peek()?;
        if let Some(b) = Self::basic(c) {
            self.pos += 1;
            self.out.push_str(b);
            self.depth -= 1;
            return Some(());
        }
        self.pos += 1;
        match c {
            b'R' | b'Q' => {
                self.out.push('&');
                if self.eat(b'L') {
                    let l = self.base62()?;
                    if l != 0 {
                        self.lifetime(l)?;
                        self.out.push(' ');
                    }
                }
                if c == b'Q' {
                    self.out.push_str("mut ");
                }
                self.ty()?;
            }
            b'P' => {
                self.out.push_str("*const ");
                self.ty()?;
            }
            b'O' => {
                self.out.push_str("*mut ");
                self.ty()?;
            }
            b'A' => {
                self.out.push('[');
                self.ty()?;
                self.out.push_str("; ");
                self.konst_value(true)?;
                self.out.push(']');
            }
            b'S' => {
                self.out.push('[');
                self.ty()?;
                self.out.push(']');
            }
            b'T' => {
                self.out.push('(');
                let mut n = 0;
                while !self.eat(b'E') {
                    if n > 0 {
                        self.out.push_str(", ");
                    }
                    self.ty()?;
                    n += 1;
                }
                if n == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            b'F' => {
                self.in_binder(|p| {
                    if p.eat(b'U') {
                        p.out.push_str("unsafe ");
                    }
                    if p.eat(b'K') {
                        if p.eat(b'C') {
                            p.out.push_str("extern \"C\" ");
                        } else {
                            let abi = p.undisambiguated_ident()?;
                            p.out.push_str(&format!("extern \"{}\" ", abi.replace('_', "-")));
                        }
                    }
                    p.out.push_str("fn(");
                    let mut n = 0;
                    while !p.eat(b'E') {
                        if n > 0 {
                            p.out.push_str(", ");
                        }
                        p.ty()?;
                        n += 1;
                    }
                    p.out.push(')');
                    if p.peek() == Some(b'u') {
                        p.pos += 1;
                    } else {
                        p.out.push_str(" -> ");
                        p.ty()?;
                    }
                    Some(())
                })?;
            }
            b'D' => {
                self.out.push_str("dyn ");
                self.in_binder(|p| {
                    let mut n = 0;
                    while !p.eat(b'E') {
                        if n > 0 {
                            p.out.push_str(" + ");
                        }
                        p.dyn_trait()?;
                        n += 1;
                    }
                    Some(())
                })?;
                // The object lifetime bound.
                if !self.eat(b'L') {
                    return None;
                }
                let l = self.base62()?;
                if l != 0 {
                    self.out.push_str(" + ");
                    self.lifetime(l)?;
                }
            }
            b'B' => self.backref(|p| p.ty())?,
            _ => {
                // A named type: a path.
                self.pos -= 1;
                self.path(false)?;
            }
        }
        self.depth -= 1;
        Some(())
    }

    fn dyn_trait(&mut self) -> Option<()> {
        self.path(false)?;
        let mut first = true;
        while self.eat(b'p') {
            // Associated type bindings: `Trait<Item = T>`.
            if first && self.out.ends_with('>') {
                self.out.pop();
                self.out.push_str(", ");
            } else if first {
                self.out.push('<');
            } else {
                self.out.push_str(", ");
            }
            first = false;
            let name = self.undisambiguated_ident()?;
            self.out.push_str(&name);
            self.out.push_str(" = ");
            if self.eat(b'K') {
                self.konst()?;
            } else {
                self.ty()?;
            }
        }
        if !first {
            self.out.push('>');
        }
        Some(())
    }

    fn konst(&mut self) -> Option<()> {
        self.konst_value(false)
    }

    /// A const value: a literal, or an expression. `in_value`: nested in
    /// another expression, where it needs no braces of its own.
    fn konst_value(&mut self, in_value: bool) -> Option<()> {
        self.enter()?;
        let c = self.next()?;
        // A non-literal outside an expression is written in braces.
        let mut braced = false;
        let mut open_brace = |this: &mut Self| {
            if !in_value {
                braced = true;
                this.out.push('{');
            }
        };
        match c {
            b'p' => self.out.push('_'),
            // Integers: their value, in decimal when it fits in 64 bits.
            b'h' | b't' | b'm' | b'y' | b'o' | b'j' => self.konst_uint()?,
            b'a' | b's' | b'l' | b'x' | b'n' | b'i' => {
                if self.eat(b'n') {
                    self.out.push('-');
                }
                self.konst_uint()?;
            }
            b'b' => match self.hex_value()? {
                0 => self.out.push_str("false"),
                1 => self.out.push_str("true"),
                _ => return None,
            },
            b'c' => {
                let c = char::from_u32(u32::try_from(self.hex_value()?).ok()?)?;
                self.out.push_str(&format!("{c:?}"));
            }
            b'e' => {
                open_brace(self);
                self.out.push('*');
                self.konst_str()?;
            }
            b'R' | b'Q' => {
                // A reference to a string prints as the string itself.
                if c == b'R' && self.eat(b'e') {
                    self.konst_str()?;
                } else {
                    open_brace(self);
                    self.out.push('&');
                    if c == b'Q' {
                        self.out.push_str("mut ");
                    }
                    self.konst_value(true)?;
                }
            }
            b'A' => {
                open_brace(self);
                self.out.push('[');
                let mut n = 0;
                while !self.eat(b'E') {
                    if n > 0 {
                        self.out.push_str(", ");
                    }
                    self.konst_value(true)?;
                    n += 1;
                }
                self.out.push(']');
            }
            b'T' => {
                open_brace(self);
                self.out.push('(');
                let mut n = 0;
                while !self.eat(b'E') {
                    if n > 0 {
                        self.out.push_str(", ");
                    }
                    self.konst_value(true)?;
                    n += 1;
                }
                if n == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            b'V' => {
                open_brace(self);
                self.path(true)?;
                match self.next()? {
                    b'U' => {}
                    b'T' => {
                        self.out.push('(');
                        let mut n = 0;
                        while !self.eat(b'E') {
                            if n > 0 {
                                self.out.push_str(", ");
                            }
                            self.konst_value(true)?;
                            n += 1;
                        }
                        self.out.push(')');
                    }
                    b'S' => {
                        self.out.push_str(" { ");
                        let mut n = 0;
                        while !self.eat(b'E') {
                            if n > 0 {
                                self.out.push_str(", ");
                            }
                            self.opt_base62(b's')?;
                            let name = self.undisambiguated_ident()?;
                            self.out.push_str(&name);
                            self.out.push_str(": ");
                            self.konst_value(true)?;
                            n += 1;
                        }
                        self.out.push_str(" }");
                    }
                    _ => return None,
                }
            }
            b'B' => self.backref(|p| p.konst_value(in_value))?,
            _ => return None,
        }
        if braced {
            self.out.push('}');
        }
        self.depth -= 1;
        Some(())
    }

    /// The hex nibbles of a leaf value, up to `_`.
    fn hex_nibbles(&mut self) -> Option<&str> {
        let start = self.pos;
        loop {
            match self.next()? {
                b'_' => break,
                d if d.is_ascii_hexdigit() => {}
                _ => return None,
            }
        }
        std::str::from_utf8(&self.s[start..self.pos - 1]).ok()
    }

    /// A leaf's value as a number (zero for no nibbles).
    fn hex_value(&mut self) -> Option<u128> {
        let hex = self.hex_nibbles()?;
        if hex.is_empty() { Some(0) } else { u128::from_str_radix(hex, 16).ok() }
    }

    /// An integer value: decimal, or as written in hex when over `u64`.
    fn konst_uint(&mut self) -> Option<()> {
        let hex = self.hex_nibbles()?.to_string();
        let digits = hex.trim_start_matches('0');
        let v = if digits.len() > 16 {
            None
        } else if digits.is_empty() {
            Some(0)
        } else {
            u64::from_str_radix(digits, 16).ok()
        };
        match v {
            Some(v) => self.out.push_str(&v.to_string()),
            None => {
                self.out.push_str("0x");
                self.out.push_str(&hex);
            }
        }
        Some(())
    }

    /// A string value: hex-encoded UTF-8, quoted.
    fn konst_str(&mut self) -> Option<()> {
        let hex = self.hex_nibbles()?;
        if hex.len() % 2 != 0 {
            return None;
        }
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        for pair in hex.as_bytes().chunks(2) {
            let hi = (pair[0] as char).to_digit(16)?;
            let lo = (pair[1] as char).to_digit(16)?;
            bytes.push((hi * 16 + lo) as u8);
        }
        let text = String::from_utf8(bytes).ok()?;
        self.out.push_str(&format!("{text:?}"));
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn check(sym: &str, name: &str, krate: Option<&str>) {
        let d = demangle(sym);
        assert_eq!(d.name, name, "{sym}");
        assert_eq!(d.krate.as_deref(), krate, "{sym}");
    }

    #[test]
    fn legacy_symbols() {
        check("_ZN4core3fmt5write17h0123456789abcdefE", "core::fmt::write", Some("core"));
        check("__ZN3std2rt10lang_start17h0123456789abcdefE", "std::rt::lang_start", Some("std"));
        check(
            "_ZN70_$LT$alloc..vec..Vec$LT$T$C$A$GT$$u20$as$u20$core..ops..drop..Drop$GT$4drop17h1111111111111111E",
            "<alloc::vec::Vec<T,A> as core::ops::drop::Drop>::drop",
            Some("alloc"),
        );
        // A standard type, with the trait of another crate: that crate's.
        check(
            "_ZN58_$LT$alloc..string..String$u20$as$u20$serde..Serialize$GT$9serialize17h2222222222222222E",
            "<alloc::string::String as serde::Serialize>::serialize",
            Some("serde"),
        );
        check("_ZN42_$LT$$RF$T$u20$as$u20$core..fmt..Debug$GT$3fmt17h3333333333333333E", "<&T as core::fmt::Debug>::fmt", Some("core"));
        check("_ZN6my_app4main17h0123456789abcdefE.llvm.12345", "my_app::main", Some("my_app"));
        check("_ZN3foo3bar17h0123456789abcdefE", "foo::bar", Some("foo"));
        // A primitive implementor has no crate of its own: use the trait crate.
        check(
            "_ZN48_$LT$bool$u20$as$u20$demangle_repro..Visible$GT$7visible17h315cd49126f1734fE",
            "<bool as demangle_repro::Visible>::visible",
            Some("demangle_repro"),
        );
        // C++ (a signature after `E`) and C stay as they are.
        check("_ZN3foo3barEv", "_ZN3foo3barEv", None);
        check("malloc", "malloc", None);
        check("_main", "_main", None);
    }

    #[test]
    fn v0_symbols() {
        // From the v0 RFC and rustc's tests.
        check("_RNvCs1234_7mycrate3foo", "mycrate::foo", Some("mycrate"));
        check("_RNvNtCs1234_7mycrate3bar3baz", "mycrate::bar::baz", Some("mycrate"));
        check("__RNvCsdjJBDNaxZG_6my_app4main", "my_app::main", Some("my_app"));
        check("_RNCNvCs1234_7mycrate3foo0", "mycrate::foo::{closure#0}", Some("mycrate"));
        check("_RNCNvCs1234_7mycrate3foos_0", "mycrate::foo::{closure#1}", Some("mycrate"));
        // A closure's name follows `closure`, when it has one.
        check("_RNCNvCs1234_7mycrate3foo3bar", "mycrate::foo::{closure:bar#0}", Some("mycrate"));
        // A namespace with an empty identifier has no `:` before `#`.
        check("_RNvNKNvC3foo3bar00", "foo::bar::{K#0}", Some("foo"));
        // An empty identifier is one `0`: the next one may start with a digit.
        check("_RNCNCNvCs1234_7mycrate3foos_00", "mycrate::foo::{closure#1}::{closure#0}", Some("mycrate"));
        // Generic function: `mycrate::foo::<u8, &str>`.
        check("_RINvCs1234_7mycrate3foohReE", "mycrate::foo::<u8, &str>", Some("mycrate"));
        // A generic argument keeps its turbofish inside a closure path:
        // `a::f::<u8>::{closure#0}`.
        check("_RNCINvCs1234_1a1fhE0", "a::f::<u8>::{closure#0}", Some("a"));
        // And in a value path inside another: `T::<()>::<u8>`.
        check("_RIIC1TuEhE", "T::<()>::<u8>", Some("T"));
        // Inherent impl: `<mycrate::Foo>::new`, with the impl in mycrate.
        check("_RNvMs_Cs1234_7mycrateNtB4_3Foo3new", "<mycrate::Foo>::new", Some("mycrate"));
        // Trait impl in crate `app`: `<u32 as core::fmt::Debug>::fmt`.
        check("_RNvXCs1234_3appmNtNtCs5678_4core3fmt5Debug3fmt", "<u32 as core::fmt::Debug>::fmt", Some("app"));
        // Tuples, slices, arrays and function pointers.
        check("_RINvCs1234_1a1fTlmEE", "a::f::<(i32, u32)>", Some("a"));
        check("_RINvCs1234_1a1fShE", "a::f::<[u8]>", Some("a"));
        check("_RINvCs1234_1a1fAhj4_E", "a::f::<[u8; 4]>", Some("a"));
        // Const generic arguments of every value form: a literal is printed as
        // it is, an expression gets braces only at the top of the argument.
        check("_RINvCs1234_1a1fKe616263_E", "a::f::<{*\"abc\"}>", Some("a"));
        check("_RINvCs1234_1a1fKRe616263_E", "a::f::<\"abc\">", Some("a"));
        check("_RINvCs1234_1a1fKRh7b_E", "a::f::<{&123}>", Some("a"));
        check("_RINvCs1234_1a1fKQAh1_h2_EE", "a::f::<{&mut [1, 2]}>", Some("a"));
        check("_RINvCs1234_1a1fKRAh1_h2_EE", "a::f::<{&[1, 2]}>", Some("a"));
        check("_RINvCs1234_1a1fKTh1_b0_EE", "a::f::<{(1, false)}>", Some("a"));
        check(
            "_RINvCs1234_1a1fKVNtC3foo3BarS1sRe616263_2chc78_EE",
            "a::f::<{foo::Bar { s: \"abc\", ch: 'x' }}>",
            Some("a"),
        );
        check("_RINvCs1234_1a1fKVNtC3foo3BarUE", "a::f::<{foo::Bar}>", Some("a"));
        check("_RINvCs1234_1a1fKc2202_E", "a::f::<'∂'>", Some("a"));
        // A value over `u64` stays in the hex it was written in.
        check("_RINvCs1234_1a1fKoff00ff00ff00ff00ff_E", "a::f::<0xff00ff00ff00ff00ff>", Some("a"));
        check("_RINvCs1234_1a1fFlEuE", "a::f::<fn(i32)>", Some("a"));
        check("_RINvCs1234_1a1fFKCEmE", "a::f::<extern \"C\" fn() -> u32>", Some("a"));
        // A splat marker on a function argument type.
        check("_RMNvCsiksvdpJ6Jnj_14splat_mangling4mainINtB0_4TypeFwThmEEuE", "<splat_mangling::main::Type<fn(#[splat] (u8, u32))>>", Some("splat_mangling"));
        check("_RMs2_NvCsiksvdpJ6Jnj_14splat_mangling4mainINtB3_4TypePFwTmaEEuE", "<splat_mangling::main::Type<*const fn(#[splat] (u32, i8))>>", Some("splat_mangling"));
        // A binder names its lifetimes and prints them: `for<'a> fn(&'a u8)`.
        check("_RINvC1a1fFG_RL0_hEuE", "a::f::<for<'a> fn(&'a u8)>", Some("a"));
        // Each bound lifetime gets its own name (`'a` outermost; De Bruijn index 1,
        // the innermost, gets the last letter).
        check("_RINvC1a1fFG0_RL0_hRL1_hEuE", "a::f::<for<'a, 'b> fn(&'b u8, &'a u8)>", Some("a"));
        // A dyn trait's associated const binding: `dyn ab::Trait<N = 0>`.
        check("_RINvC1a1fDNtC2ab5Traitp1NKj0_EL_E", "a::f::<dyn ab::Trait<N = 0>>", Some("a"));
        // A `u` identifier: its ASCII part, then punycode for the rest.
        check("_RNvCsaypaf2xHbBH_4richu15unicode_caf_lbb", "rich::unicode_café", Some("rich"));
        check("_RNqCs4fqI2P2rA04_11utf8_identsu30____7hkackfecea1cbdathfdh9hlq6y", "utf8_idents::საჭმელად_გემრიელი_სადილი", Some("utf8_idents"));
        // A truncated symbol stays mangled.
        check("_RNvCs1234_7mycra", "_RNvCs1234_7mycra", None);
        // A length that overflows stays mangled.
        check("_RNvCs1234_18446744073709551615x3foo", "_RNvCs1234_18446744073709551615x3foo", None);
        check("_ZN18446744073709551615xE", "_ZN18446744073709551615xE", None);
    }

    /// A nested item's numeric suffix (`.0`, `.0.0`) is part of its name:
    /// `THREAD_INFO.0` and `THREAD_INFO.1` are different symbols, not one.
    /// Decoration suffixes (`.cold`, `.llvm.123`) still name the same item.
    #[test]
    fn v0_nested_item_suffix() {
        // From rustc-demangle's `demangle_extra_suffix`.
        check(
            "_RNvNtNtNtNtCs92dm3009vxr_4rand4rngs7adapter9reseeding4fork23FORK_HANDLER_REGISTERED.0.0",
            "rand::rngs::adapter::reseeding::fork::FORK_HANDLER_REGISTERED.0.0",
            Some("rand"),
        );
        check(
            "_RNvNtNtNtNtCs92dm3009vxr_4rand4rngs7adapter9reseeding4fork23FORK_HANDLER_REGISTERED.1",
            "rand::rngs::adapter::reseeding::fork::FORK_HANDLER_REGISTERED.1",
            Some("rand"),
        );
        // An instantiating crate comes before the suffix; it is not printed.
        check("_RNvCs1234_1a3fooCs5678_1b.0", "a::foo.0", Some("a"));
        // The parts of one function (LLVM's `.cold`/`.warm`, ThinLTO's
        // `.llvm.123`) stay together: one item, one row in `forge size`.
        check("_RNvCs1234_1a3foo.cold", "a::foo", Some("a"));
        check("_RNvCs1234_1a3foo.llvm.12345", "a::foo", Some("a"));
    }

    /// Each tuple repeats the previous one twice through backreferences:
    /// the output doubles with every level. Demangling stops at its bounds
    /// and returns quickly, with the symbol as it is.
    #[test]
    fn v0_backreference_blowup_is_bounded() {
        // `a::f::<T>` with T = (((u8, u8), (u8, u8)), ...): each level `TB<x>_B<x>_E`
        // points at the previous level twice.
        let mut sym = String::from("_RINvCs1234_1a1f");
        let mut prev = sym.len() - 2; // position after `_R` of the first type
        sym.push('h');
        for _ in 0..60 {
            let here = sym.len() - 2;
            let b = base62(prev);
            sym.push_str(&format!("TB{b}B{b}E"));
            prev = here;
        }
        sym.push('E');
        let started = std::time::Instant::now();
        let d = demangle(&sym);
        assert!(started.elapsed() < std::time::Duration::from_secs(2), "{:?}", started.elapsed());
        assert!(d.name.len() <= MAX_OUTPUT + 1024 || d.name == sym, "{} bytes", d.name.len());
        assert_eq!(d.name, sym, "over the bounds: left mangled");
    }

    /// Repeated backreferenced big binders inside an `impl_path` (whose output
    /// is discarded, bypassing `MAX_OUTPUT`) must charge `bound` against
    /// `MAX_STEPS` so demangling stops quickly instead of expanding quadratically.
    #[test]
    fn v0_backreferenced_binder_in_impl_path_is_bounded() {
        // A single `M` whose `impl_path` is `a::<for<'a, ...> fn()>` with 1,500
        // bound lifetimes (~10.9 KiB < MAX_OUTPUT, discarded by `impl_path`) and
        // self type `u8` (only 4 bytes kept in `out`) demangles cleanly.
        let binder = format!("FG{}Eu", base62(1_499));
        check(&format!("_RMIC1a{binder}Eh"), "<u8>", Some("a"));

        // Chain 10 levels inside an outer `impl_path`, each referencing the
        // previous `M` twice via backreferences: `out` stays tiny (`<u8>`),
        // while total bound lifetimes reach 1,024 * 1,500 > MAX_STEPS (yet
        // total node visits stay well under MAX_STEPS if `bound` is not charged).
        let mut sym = String::from("_RMIC1a");
        let mut prev = sym.len() - 2;
        sym.push_str(&format!("MIC1a{binder}Eh"));
        for _ in 0..10 {
            let here = sym.len() - 2;
            let b = base62(prev);
            sym.push_str(&format!("MIB{b}B{b}Eh"));
            prev = here;
        }
        sym.push_str("Eh");

        let started = std::time::Instant::now();
        let d = demangle(&sym);
        assert!(started.elapsed() < std::time::Duration::from_secs(2), "{:?}", started.elapsed());
        assert_eq!(d.name, sym, "over MAX_STEPS: left mangled");
    }

    /// Long punycode identifiers must not trigger quadratic `Vec::insert` work
    /// or exceed `MAX_OUTPUT`: decoding stops at `MAX_PUNYCODE_LEN` and falls
    /// back to the placeholder (or leaves an oversized symbol mangled).
    #[test]
    fn v0_punycode_blowup_is_bounded() {
        // Over MAX_PUNYCODE_LEN (both via ASCII prefix and via deltas), under MAX_OUTPUT:
        // returns quickly and falls back to the placeholder within MAX_OUTPUT + 1024.
        let long_ascii = format!("{}_a", "x".repeat(MAX_PUNYCODE_LEN));
        assert!(punycode_decode(&long_ascii).is_none());
        let medium = "a".repeat(12_000);
        let medium_sym = format!("_RNvCs1234_1au{}_{medium}", medium.len());
        let started = std::time::Instant::now();
        let d = demangle(&medium_sym);
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "{:?}", started.elapsed());
        assert_eq!(d.name, format!("a::{{punycode:{medium}}}"));
        assert!(d.name.len() <= MAX_OUTPUT + 1024, "{} bytes", d.name.len());

        // Crafted 200k-char punycode identifier: punycode_decode rejects in <1ms
        // and demangle leaves the oversized symbol mangled within the time bound.
        let huge = "a".repeat(200_000);
        let started = std::time::Instant::now();
        assert!(punycode_decode(&huge).is_none());
        let huge_sym = format!("_RNvCs1234_1au{}_{huge}", huge.len());
        let d = demangle(&huge_sym);
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "{:?}", started.elapsed());
        assert!(d.name.len() <= MAX_OUTPUT + 1024 || d.name == huge_sym, "{} bytes", d.name.len());
        assert_eq!(d.name, huge_sym, "over MAX_OUTPUT: left mangled");
    }

    fn base62(n: usize) -> String {
        if n == 0 {
            return "_".into();
        }
        let digits = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let mut x = n - 1;
        let mut out = Vec::new();
        loop {
            out.push(digits[x % 62]);
            x /= 62;
            if x == 0 {
                break;
            }
        }
        out.reverse();
        String::from_utf8(out).unwrap() + "_"
    }
}
