//! Semantic versions and Cargo version requirements, for `forge audit`
//! (RustSec `patched`/`unaffected` ranges) and `forge outdated`.
//!
//! Requirements follow Cargo: a bare version is a caret requirement,
//! comparators are separated by commas (all must hold), and `||` separates
//! alternatives (any may hold, as RustSec ranges sometimes write them).

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ident {
    Num(u64),
    Alpha(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<Ident>,
}

fn parse_pre(s: &str) -> Option<Vec<Ident>> {
    s.split('.')
        .map(|p| {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                None
            } else if p.bytes().all(|b| b.is_ascii_digit()) {
                num(p).map(Ident::Num)
            } else {
                Some(Ident::Alpha(p.to_string()))
            }
        })
        .collect()
}

/// A numeric part: semver forbids leading zeros (`01`), as Cargo does.
fn num(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse().ok()
}

/// The version before its `+build` metadata. The metadata is dropped, but it
/// must contain only dot-separated non-empty identifiers of ASCII
/// alphanumerics or hyphens, as Cargo requires.
fn strip_build(s: &str) -> Option<&str> {
    let Some((version, build)) = s.split_once('+') else { return Some(s) };
    build.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')).then_some(version)
}

impl Version {
    #[cfg(test)]
    pub fn new(major: u64, minor: u64, patch: u64) -> Version {
        Version { major, minor, patch, pre: Vec::new() }
    }

    /// `1.2.3`, `1.2.3-rc.1`, `1.2.3+build` (build metadata is dropped).
    pub fn parse(s: &str) -> Option<Version> {
        let s = strip_build(s.trim())?;
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => (c, parse_pre(p)?),
            None => (s, Vec::new()),
        };
        let mut it = core.split('.');
        let v = Version { major: num(it.next()?)?, minor: num(it.next()?)?, patch: num(it.next()?)?, pre };
        it.next().is_none().then_some(v)
    }

    pub fn is_pre(&self) -> bool {
        !self.pre.is_empty()
    }
}

impl Ord for Ident {
    fn cmp(&self, other: &Ident) -> Ordering {
        match (self, other) {
            (Ident::Num(a), Ident::Num(b)) => a.cmp(b),
            (Ident::Num(_), Ident::Alpha(_)) => Ordering::Less,
            (Ident::Alpha(_), Ident::Num(_)) => Ordering::Greater,
            (Ident::Alpha(a), Ident::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for Ident {
    fn partial_cmp(&self, other: &Ident) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Version) -> Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch)).then_with(|| {
            match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                // A pre-release sorts before its release.
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            }
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Version) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        for (i, p) in self.pre.iter().enumerate() {
            f.write_str(if i == 0 { "-" } else { "." })?;
            match p {
                Ident::Num(n) => write!(f, "{n}")?,
                Ident::Alpha(s) => f.write_str(s)?,
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Exact,
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Tilde,
    Caret,
    Wildcard,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Comparator {
    op: Op,
    major: u64,
    minor: Option<u64>,
    patch: Option<u64>,
    pre: Vec<Ident>,
}

/// A version requirement: alternatives (`||`) of comparator sets (`,`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionReq {
    alternatives: Vec<Vec<Comparator>>,
    text: String,
}

fn parse_comparator(s: &str) -> Option<Option<Comparator>> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (op, rest) = [(">=", Op::GreaterEq), ("<=", Op::LessEq), (">", Op::Greater), ("<", Op::Less), ("=", Op::Exact), ("~", Op::Tilde), ("^", Op::Caret)]
        .iter()
        .find_map(|(p, op)| s.strip_prefix(p).map(|r| (Some(*op), r)))
        .unwrap_or((None, s));
    let rest = rest.trim();
    // `*` alone matches everything (bar pre-releases).
    if matches!(rest, "*" | "x" | "X") {
        return (op.is_none()).then_some(None);
    }
    // Build metadata follows a complete version (`1.2.3+b`), as Cargo's
    // parser has it: `1.2+b` is not a shorter way to write `1.2`.
    let has_build = rest.contains('+');
    let rest = strip_build(rest)?;
    let (core, pre) = match rest.split_once('-') {
        Some((c, p)) => (c, parse_pre(p)?),
        None => (rest, Vec::new()),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() > 3 {
        return None;
    }
    let wild = |p: &str| matches!(p, "*" | "x" | "X");
    let major = num(parts[0])?;
    let mut minor = None;
    let mut patch = None;
    let mut wildcard = false;
    if let Some(p) = parts.get(1) {
        if wild(p) {
            wildcard = true;
        } else {
            minor = Some(num(p)?);
        }
    }
    if let Some(p) = parts.get(2) {
        if wild(p) {
            wildcard = true;
        } else if wildcard {
            return None;
        } else {
            patch = Some(num(p)?);
        }
    }
    if (has_build || !pre.is_empty()) && patch.is_none() {
        return None;
    }
    let op = match (op, wildcard) {
        (None, true) | (Some(Op::Exact), true) => Op::Wildcard,
        (None, false) => Op::Caret,
        (Some(op), _) => op,
    };
    Some(Some(Comparator { op, major, minor, patch, pre }))
}

/// An end of a RustSec range: what `rustsec` builds from a comparator.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Bound {
    Unbounded,
    Inclusive(Version),
    Exclusive(Version),
}

/// Compares pre-release tags the semver way: none sorts after any.
fn cmp_pre(a: &[Ident], b: &[Ident]) -> Ordering {
    match (a.is_empty(), b.is_empty()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.cmp(b),
    }
}

impl Comparator {
    /// The version the comparator names, missing parts as 0.
    fn lower(&self) -> Version {
        Version { major: self.major, minor: self.minor.unwrap_or(0), patch: self.patch.unwrap_or(0), pre: self.pre.clone() }
    }

    /// Cargo's comparator test (`semver::Comparator::matches`, pre-release
    /// rule aside): a partial comparator compares only the parts it names,
    /// so `>1.2` accepts `1.3.0-alpha` and `<2` rejects `2.0.0-alpha`.
    fn matches_cargo(&self, v: &Version) -> bool {
        let exact = || {
            v.major == self.major && self.minor.is_none_or(|m| v.minor == m) && self.patch.is_none_or(|p| v.patch == p) && cmp_pre(&v.pre, &self.pre) == Ordering::Equal
        };
        // The order of the first named part that differs (pre-release last),
        // or `Err` when the comparator runs out of parts before one does.
        let cmp_parts = || -> Result<Ordering, ()> {
            if v.major != self.major {
                return Ok(v.major.cmp(&self.major));
            }
            let Some(minor) = self.minor else { return Err(()) };
            if v.minor != minor {
                return Ok(v.minor.cmp(&minor));
            }
            let Some(patch) = self.patch else { return Err(()) };
            if v.patch != patch {
                return Ok(v.patch.cmp(&patch));
            }
            Ok(cmp_pre(&v.pre, &self.pre))
        };
        let greater = || cmp_parts() == Ok(Ordering::Greater);
        let less = || cmp_parts() == Ok(Ordering::Less);
        match self.op {
            Op::Exact => exact(),
            Op::Greater => greater(),
            Op::GreaterEq => exact() || greater(),
            Op::Less => less(),
            Op::LessEq => exact() || less(),
            // A wildcard names no pre-release: it matches like `=` (Cargo, semver).
            Op::Wildcard => exact(),
            Op::Tilde => {
                if v.major != self.major || self.minor.is_some_and(|m| v.minor != m) {
                    return false;
                }
                if let Some(p) = self.patch
                    && v.patch != p
                {
                    return v.patch > p;
                }
                cmp_pre(&v.pre, &self.pre) != Ordering::Less
            }
            Op::Caret => {
                if v.major != self.major {
                    return false;
                }
                let Some(minor) = self.minor else { return true };
                let Some(patch) = self.patch else {
                    return if self.major > 0 { v.minor >= minor } else { v.minor == minor };
                };
                if self.major > 0 {
                    if v.minor != minor {
                        return v.minor > minor;
                    }
                    if v.patch != patch {
                        return v.patch > patch;
                    }
                } else if minor > 0 {
                    if v.minor != minor {
                        return false;
                    }
                    if v.patch != patch {
                        return v.patch > patch;
                    }
                } else if v.minor != minor || v.patch != patch {
                    return false;
                }
                cmp_pre(&v.pre, &self.pre) != Ordering::Less
            }
        }
    }

    /// The range RustSec reads a comparator as (`rustsec::osv`): missing
    /// parts are 0, so `<= 1.2` ends at `1.2.0` and `> 1.2` starts after
    /// `1.2.0`; caret and tilde end before the next breaking version.
    /// Membership is plain version order, pre-releases included.
    fn rustsec_bounds(&self) -> (Bound, Bound) {
        let lo = self.lower();
        let major = self.major;
        // The next breaking version; past `u64::MAX` there is none, so the range is open.
        let pre_zero = |major, minor, patch| Bound::Exclusive(Version { major, minor, patch, pre: vec![Ident::Num(0)] });
        let next_major = || major.checked_add(1).map_or(Bound::Unbounded, |major| pre_zero(major, 0, 0));
        let next_minor = |m: u64| m.checked_add(1).map_or_else(next_major, |m| pre_zero(major, m, 0));
        let caret_end = || match (self.minor, self.patch) {
            (Some(m), Some(p)) if major == 0 && m == 0 => p.checked_add(1).map_or_else(|| next_minor(0), |p| pre_zero(0, 0, p)),
            (Some(m), _) if major == 0 => next_minor(m),
            _ => next_major(),
        };
        let tilde_end = || match self.minor {
            Some(m) => next_minor(m),
            None => next_major(),
        };
        match self.op {
            Op::Exact => (Bound::Inclusive(lo.clone()), Bound::Inclusive(lo)),
            Op::Greater => (Bound::Exclusive(lo), Bound::Unbounded),
            Op::GreaterEq => (Bound::Inclusive(lo), Bound::Unbounded),
            Op::Less => (Bound::Unbounded, Bound::Exclusive(lo)),
            Op::LessEq => (Bound::Unbounded, Bound::Inclusive(lo)),
            Op::Caret => (Bound::Inclusive(lo), caret_end()),
            // `1.2.*` is not valid in RustSec; read it as `~1.2`.
            Op::Tilde | Op::Wildcard => (Bound::Inclusive(lo), tilde_end()),
        }
    }

    fn rustsec_contains(&self, v: &Version) -> bool {
        let (start, end) = self.rustsec_bounds();
        let after_start = match &start {
            Bound::Unbounded => true,
            Bound::Inclusive(s) => v >= s,
            Bound::Exclusive(s) => v > s,
        };
        let before_end = match &end {
            Bound::Unbounded => true,
            Bound::Inclusive(e) => v <= e,
            Bound::Exclusive(e) => v < e,
        };
        after_start && before_end
    }
}

impl VersionReq {
    /// Parses `>= 1.2.3, < 2`, `^0.4`, `~1.2`, `1.*`, `= 1.0.0 || >= 2.1`.
    pub fn parse(s: &str) -> Option<VersionReq> {
        let mut alternatives = Vec::new();
        for alt in s.split("||") {
            let mut set = Vec::new();
            for part in alt.split(',') {
                // `>= 1.2` is also written `>=1.2`; a stray space inside the
                // operator is not valid, but whitespace after it is.
                if let Some(c) = parse_comparator(part)? {
                    set.push(c);
                }
            }
            alternatives.push(set);
        }
        Some(VersionReq { alternatives, text: s.trim().to_string() })
    }

    /// Cargo's semantics (the `semver` crate): every comparator holds, and
    /// a pre-release only matches a comparator set that names a pre-release
    /// of the same `major.minor.patch`.
    pub fn matches(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| {
            set.iter().all(|c| c.matches_cargo(v))
                && (!v.is_pre() || set.iter().any(|c| !c.pre.is_empty() && (c.major, c.minor, c.patch) == (v.major, Some(v.minor), Some(v.patch))))
        })
    }

    /// RustSec's reading of a `patched` / `unaffected` range: each
    /// comparator becomes a bounded range (see `Comparator::rustsec_bounds`)
    /// and the version is tested by plain order, pre-releases included.
    /// Kept apart from `matches`, which is Cargo's resolver rule.
    pub fn rustsec_contains(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| set.iter().all(|c| c.rustsec_contains(v)))
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    fn m(req: &str, ver: &str) -> bool {
        VersionReq::parse(req).unwrap_or_else(|| panic!("bad req {req}")).matches(&v(ver))
    }

    #[test]
    fn parses_and_orders_versions() {
        assert_eq!(v("1.2.3"), Version::new(1, 2, 3));
        assert_eq!(v("1.2.3+build.5"), Version::new(1, 2, 3));
        assert!(Version::parse("1.2").is_none());
        assert!(Version::parse("1.2.3.4").is_none());
        assert!(Version::parse("01x.2.3").is_none());
        // Leading zeros are not valid semver, in the core or a numeric pre-release part.
        for bad in ["01.2.3", "1.02.3", "1.2.03", "1.2.3-01", "1.2.3-rc.007"] {
            assert!(Version::parse(bad).is_none(), "{bad}");
        }
        assert_eq!(v("0.0.0"), Version::new(0, 0, 0));
        assert_eq!(v("1.2.3-0").to_string(), "1.2.3-0");
        assert_eq!(v("1.2.3-0a").to_string(), "1.2.3-0a");
        assert!(VersionReq::parse(">= 01.2").is_none());
        // Build metadata is dropped, but an empty or malformed one is refused, as Cargo does.
        assert_eq!(v("1.2.3+build-5.x"), Version::new(1, 2, 3));
        for bad in ["1.2.3+", "1.2.3+a..b", "1.2.3+a.", "1.2.3+a+b", "1.2.3+é", "1.2.3-"] {
            assert!(Version::parse(bad).is_none(), "{bad}");
        }
        assert!(VersionReq::parse(">= 1.2.3+").is_none());
        // Build metadata needs a full version, as in Cargo.
        assert!(VersionReq::parse("1+b").is_none());
        assert!(VersionReq::parse("1.2+b").is_none());
        assert!(VersionReq::parse("1.2.3+b").is_some());
        let mut list: Vec<Version> = ["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "0.9.9"]
            .iter()
            .map(|s| v(s))
            .collect();
        list.sort();
        let sorted: Vec<String> = list.iter().map(|v| v.to_string()).collect();
        assert_eq!(sorted, ["0.9.9", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]);
    }

    #[test]
    fn caret_requirements() {
        assert!(m("1.2.3", "1.2.3"));
        assert!(m("^1.2.3", "1.9.0"));
        assert!(!m("^1.2.3", "2.0.0"));
        assert!(!m("^1.2.3", "1.2.2"));
        assert!(m("^0.2.3", "0.2.9"));
        assert!(!m("^0.2.3", "0.3.0"));
        assert!(m("^0.0.3", "0.0.3"));
        assert!(!m("^0.0.3", "0.0.4"));
        assert!(m("^0.0", "0.0.7"));
        assert!(!m("^0.0", "0.1.0"));
        assert!(m("^1", "1.99.0"));
        assert!(m("0.4", "0.4.20"));
        assert!(!m("0.4", "0.5.0"));
    }

    #[test]
    fn tilde_wildcard_and_comparisons() {
        assert!(m("~1.2.3", "1.2.9"));
        assert!(!m("~1.2.3", "1.3.0"));
        assert!(m("~1.2", "1.2.0"));
        assert!(m("~1", "1.7.0"));
        assert!(!m("~1", "2.0.0"));
        assert!(m("*", "3.4.5"));
        assert!(m("1.*", "1.4.5"));
        assert!(!m("1.*", "2.0.0"));
        assert!(m("1.2.*", "1.2.0"));
        assert!(m(">= 1.2.3", "1.2.3"));
        assert!(!m(">1.2.3", "1.2.3"));
        assert!(m(">1.2", "1.3.0"));
        assert!(!m(">1.2", "1.2.9"));
        assert!(m("<1.2.3", "1.2.2"));
        assert!(!m("<1.2", "1.2.0"));
        assert!(m("<=1.2", "1.2.9"));
        assert!(m("=1.2.3", "1.2.3"));
        assert!(!m("=1.2.3", "1.2.4"));
        assert!(m("=1.2", "1.2.4"));
    }

    #[test]
    fn explicit_comparators_accept_wildcards() {
        assert!(m("~1.*", "1.9.0"));
        assert!(!m("~1.*", "2.0.0"));
        assert!(m("^1.*", "1.9.0"));
        assert!(!m("^1.*", "2.0.0"));
        assert!(m(">1.*", "2.0.0"));
        assert!(!m(">1.*", "1.9.9"));
        assert!(m(">= 1.x", "1.0.0"));
        assert!(!m(">= 1.x", "0.9.9"));
        assert!(m("<1.*", "0.9.9"));
        assert!(!m("<1.*", "1.0.0"));
        assert!(m("<=1.*", "1.9.9"));
        assert!(!m("<=1.*", "2.0.0"));
        assert!(m("~1.2.*", "1.2.9"));
        assert!(!m("~1.2.*", "1.3.0"));
        assert!(m(">1.2.*", "1.3.0"));
        assert!(!m(">1.2.*", "1.2.9"));
        assert!(m(">= 1.2.x", "1.2.0"));
        assert!(!m(">= 1.2.x", "1.1.9"));
        assert!(m("<1.2.*", "1.1.9"));
        assert!(!m("<1.2.*", "1.2.0"));
        assert!(m("<=1.2.*", "1.2.9"));
        assert!(!m("<=1.2.*", "1.3.0"));
        // Wildcards do not opt in to pre-releases, just like partial comparators.
        assert!(!m(">=1.x", "1.0.0-alpha"));
        for bad in ["~1.*.3", ">=1.2.x.4"] {
            assert!(VersionReq::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn compound_and_alternative_ranges() {
        assert!(m(">= 1.2.3, < 1.3", "1.2.5"));
        assert!(!m(">= 1.2.3, < 1.3", "1.3.0"));
        assert!(!m(">= 1.2.3, < 1.3", "1.2.2"));
        assert!(m(">=0.9.1, <0.10.0", "0.9.5"));
        assert!(m("^0.8.1 || >= 0.9.2", "0.8.4"));
        assert!(m("^0.8.1 || >= 0.9.2", "1.0.0"));
        assert!(!m("^0.8.1 || >= 0.9.2", "0.9.0"));
        assert!(VersionReq::parse("bogus").is_none());
        assert!(VersionReq::parse("1.2.3.4").is_none());
    }

    #[test]
    fn pre_releases_follow_cargo_and_range_rules() {
        // Cargo: a pre-release is only picked when asked for.
        assert!(!m("^1.0.0", "1.1.0-beta.1"));
        assert!(m("^1.0.0-beta.1", "1.0.0-beta.2"));
        assert!(!m("^1.0.0-beta.1", "1.0.1-beta.1"));
        assert!(!m(">= 1.0.0", "2.0.0-rc.1"));
    }

    #[test]
    fn partial_comparators_with_pre_releases_follow_cargo() {
        // `>1.2` compares major.minor only: 1.3.0-alpha is greater.
        assert!(m(">1.2, >=1.3.0-alpha", "1.3.0-alpha"));
        // `<2` compares the major only: 2.0.0-alpha is not less.
        assert!(!m("<2, >=2.0.0-alpha", "2.0.0-alpha"));
        assert!(m("<2, >=1.9.0-alpha", "1.9.0-alpha"));
        assert!(!m("<=1.2, >=1.3.0-alpha", "1.3.0-alpha"));
        assert!(m(">=1.2, <=1.3.0-beta", "1.3.0-alpha"));
        assert!(m("~1.2.3-alpha", "1.2.3-beta"));
        assert!(!m("~1.2.3-beta", "1.2.3-alpha"));
        assert!(m("=1.2.3-alpha", "1.2.3-alpha"));
    }

    fn rs(req: &str, ver: &str) -> bool {
        VersionReq::parse(req).unwrap().rustsec_contains(&v(ver))
    }

    #[test]
    fn rustsec_ranges_at_u64_max_do_not_overflow() {
        let max = u64::MAX;
        // No next breaking version exists, so the range stays open above.
        assert!(rs(&format!("^{max}.0.0"), &format!("{max}.5.0")));
        assert!(rs(&format!("~{max}"), &format!("{max}.1.0")));
        assert!(rs(&format!("~1.{max}"), "1.18446744073709551615.7"));
        assert!(!rs(&format!("~1.{max}"), "1.0.0"));
        // `^0.0.MAX` and `^0.MAX` end at the next minor or major instead.
        assert!(rs(&format!("^0.0.{max}"), &format!("0.0.{max}")));
        assert!(!rs(&format!("^0.0.{max}"), "0.1.0"));
        assert!(rs(&format!("^0.{max}"), &format!("0.{max}.3")));
        assert!(!rs(&format!("^0.{max}"), "1.0.0"));
    }

    #[test]
    fn rustsec_ranges_fill_missing_parts_with_zero() {
        // `<= 1.2` stops at 1.2.0; `> 1.2` starts right after it.
        assert!(rs("<= 1.2", "1.2.0"));
        assert!(!rs("<= 1.2", "1.2.1"));
        assert!(rs("> 1.2", "1.2.1"));
        assert!(!rs("> 1.2", "1.2.0"));
        assert!(rs("= 1.2", "1.2.0"));
        assert!(!rs("= 1.2", "1.2.5"));
        assert!(!rs("< 1.2", "1.2.0"));
        // Plain order: pre-releases are inside a range like any version.
        assert!(rs(">= 1.0.0", "2.0.0-rc.1"));
        assert!(!rs(">= 1.0.0", "1.0.0-rc.1"));
        assert!(rs("^1.2", "1.9.0"));
        assert!(!rs("^1.2", "2.0.0-0"));
        assert!(!rs("^1.2", "2.0.0-alpha"));
        assert!(!rs("^1.2", "2.0.0"));
        assert!(rs("^0.2.3", "0.2.9"));
        assert!(!rs("^0.2.3", "0.3.0-alpha"));
        assert!(!rs("^0.2.3", "0.3.0"));
        assert!(rs("^0.0.3", "0.0.3"));
        assert!(!rs("^0.0.3", "0.0.4-alpha"));
        assert!(!rs("^0.0.3", "0.0.4"));
        assert!(rs("~1.2", "1.2.9"));
        assert!(!rs("~1.2", "1.3.0-0"));
        assert!(!rs("~1.2", "1.3.0-alpha"));
        assert!(!rs("~1.2", "1.3.0"));
        assert!(rs("~1.2.3", "1.2.9"));
        assert!(!rs("~1.2.3", "1.3.0-alpha"));
        assert!(!rs("~1.2.3", "1.3.0"));
        assert!(rs(">= 0.6.14, < 1.0.0", "0.9.0"));
        assert!(!rs(">= 0.6.14, < 1.0.0", "1.0.0"));
    }

    #[test]
    fn a_wildcard_compares_the_pre_release_like_an_exact_one() {
        // Cargo (semver): a wildcard ends in the exact test, which compares
        // the pre-release too, so `1.*` matches no pre-release version even
        // beside a comparator that names one.
        assert!(m("^1.2.3-alpha", "1.2.3-alpha"));
        assert!(!m("1.*, ^1.2.3-alpha", "1.2.3-alpha"));
        assert!(!m("1.2.*, >=1.2.3-alpha", "1.2.3-alpha"));
        assert!(!m("1.*, =1.2.3-rc.1", "1.2.3-rc.1"));
        // A release is still matched by both.
        assert!(m("1.*, ^1.2.3-alpha", "1.2.3"));
    }
}
