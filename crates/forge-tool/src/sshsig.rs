//! OpenSSH file signatures (`ssh-keygen -Y sign`, the `SSHSIG` format) made
//! with an Ed25519 key, checked against an `allowed_signers` file: how stable
//! releases are signed (`SECURITY.md`, `keys/allowed_signers`).
//!
//! Only what releases use is accepted: version 1 signatures by a plain
//! `ssh-ed25519` key (no certificates) over a `sha512` or `sha256` hash of the
//! message. An `allowed_signers` line with a restriction this does not check
//! (`cert-authority`, `valid-after`, ...) is not used.

use aws_lc_rs::{digest, signature};
use base64::Engine as _;

const MAGIC: &[u8] = b"SSHSIG";
const KEY_TYPE: &str = "ssh-ed25519";
const BEGIN: &str = "-----BEGIN SSH SIGNATURE-----";
const END: &str = "-----END SSH SIGNATURE-----";
const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

/// A usable line of an `allowed_signers` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Signer {
    principals: Vec<String>,
    /// None: every namespace.
    namespaces: Option<Vec<String>>,
    key: [u8; 32],
}

impl Signer {
    fn allows(&self, identity: &str, namespace: &str) -> bool {
        self.principals.iter().any(|p| p == identity) && self.namespaces.as_ref().is_none_or(|n| n.iter().any(|n| n == namespace))
    }
}

/// The Ed25519 keys of an `allowed_signers` file
/// (`principals [options] ssh-ed25519 <base64 key> [comment]` per line).
pub fn parse_allowed_signers(text: &str) -> Vec<Signer> {
    text.lines().filter_map(|line| parse_signer(line.trim())).collect()
}

fn parse_signer(line: &str) -> Option<Signer> {
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut words = line.split_ascii_whitespace();
    let principals: Vec<String> = words.next()?.split(',').filter(|p| !p.is_empty()).map(String::from).collect();
    let mut word = words.next()?;
    let mut namespaces = None;
    if word != KEY_TYPE {
        for option in split_options(word) {
            match option.split_once('=') {
                Some((name, value)) if name.eq_ignore_ascii_case("namespaces") => {
                    namespaces = Some(value.trim_matches('"').split(',').map(String::from).collect());
                }
                // A restriction this does not check: the key is not used.
                _ => return None,
            }
        }
        word = words.next()?;
    }
    if word != KEY_TYPE || principals.is_empty() {
        return None;
    }
    let key = public_key(&BASE64.decode(words.next()?).ok()?)?;
    Some(Signer { principals, namespaces, key })
}

/// The comma-separated options of an `allowed_signers` line; commas inside
/// quotes do not separate.
fn split_options(word: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut quoted) = (0, false);
    for (i, c) in word.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => {
                out.push(&word[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&word[start..]);
    out
}

/// The SSH wire format: `uint32` lengths, big-endian.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).map(|b| u32::from_be_bytes(b.try_into().unwrap()))
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let n = usize::try_from(self.u32()?).ok()?;
        self.bytes(n)
    }
}

fn put_string(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&u32::try_from(s.len()).expect("short SSH string").to_be_bytes());
    out.extend_from_slice(s);
}

/// The 32 bytes of an `ssh-ed25519` public key blob.
fn public_key(blob: &[u8]) -> Option<[u8; 32]> {
    let mut r = Reader(blob);
    if r.string()? != KEY_TYPE.as_bytes() {
        return None;
    }
    let key = r.string()?.try_into().ok()?;
    r.0.is_empty().then_some(key)
}

/// The 64 bytes of an `ssh-ed25519` signature blob.
fn signature_bytes(blob: &[u8]) -> Option<&[u8]> {
    let mut r = Reader(blob);
    if r.string()? != KEY_TYPE.as_bytes() {
        return None;
    }
    let sig = r.string().filter(|s| s.len() == 64)?;
    r.0.is_empty().then_some(sig)
}

fn unarmor(armored: &str) -> Result<Vec<u8>, String> {
    let bad = || "not an SSH signature (-----BEGIN SSH SIGNATURE-----)".to_string();
    let body = armored.trim().strip_prefix(BEGIN).and_then(|rest| rest.trim_end().strip_suffix(END)).ok_or_else(bad)?;
    let text: String = body.split_ascii_whitespace().collect();
    BASE64.decode(text).map_err(|_| bad())
}

/// Whether `armored` (an `ssh-keygen -Y sign` signature) is a good signature
/// of `message` in `namespace`, by a key `signers` allows for `identity`.
pub fn verify(armored: &str, message: &[u8], signers: &[Signer], identity: &str, namespace: &str) -> Result<(), String> {
    let blob = unarmor(armored)?;
    let malformed = || "malformed SSH signature".to_string();
    let mut r = Reader(&blob);
    if r.bytes(MAGIC.len()) != Some(MAGIC) {
        return Err(malformed());
    }
    if r.u32() != Some(1) {
        return Err("unsupported SSH signature version".into());
    }
    let (Some(key), Some(ns), Some(reserved), Some(hash), Some(sig)) = (r.string(), r.string(), r.string(), r.string(), r.string()) else {
        return Err(malformed());
    };
    if !r.0.is_empty() {
        return Err(malformed());
    }
    if ns != namespace.as_bytes() {
        return Err(format!("the signature is for the namespace {:?}, not {namespace:?}", String::from_utf8_lossy(ns)));
    }
    let key = public_key(key).ok_or("the signature is not made with an Ed25519 key")?;
    if !signers.iter().any(|s| s.key == key && s.allows(identity, namespace)) {
        return Err(format!("the signature is not made with the key of {identity}"));
    }
    let algorithm = match hash {
        b"sha512" => &digest::SHA512,
        b"sha256" => &digest::SHA256,
        other => return Err(format!("unsupported signature hash {:?}", String::from_utf8_lossy(other))),
    };
    let sig = signature_bytes(sig).ok_or_else(malformed)?;
    let mut signed = MAGIC.to_vec();
    for field in [ns, reserved, hash, digest::digest(algorithm, message).as_ref()] {
        put_string(&mut signed, field);
    }
    signature::UnparsedPublicKey::new(&signature::ED25519, key)
        .verify(&signed, sig)
        .map_err(|_| "BAD signature: the file is not the one that was signed".to_string())
}

/// What tests sign with: what `ssh-keygen -Y sign` makes.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair as _};

    pub fn key_pair(seed: u8) -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap()
    }

    fn key_blob(key: &Ed25519KeyPair) -> Vec<u8> {
        let mut blob = Vec::new();
        put_string(&mut blob, KEY_TYPE.as_bytes());
        put_string(&mut blob, key.public_key().as_ref());
        blob
    }

    /// The `allowed_signers` line of `key`.
    pub fn allowed(key: &Ed25519KeyPair, principals: &str, options: &str) -> String {
        let options = if options.is_empty() { String::new() } else { format!("{options} ") };
        format!("{principals} {options}{KEY_TYPE} {}", BASE64.encode(key_blob(key)))
    }

    /// `ssh-keygen -Y sign -n <namespace>` of `message`, hashed with `hash`.
    pub fn sign(key: &Ed25519KeyPair, message: &[u8], namespace: &str, hash: &str) -> String {
        let algorithm = if hash == "sha256" { &digest::SHA256 } else { &digest::SHA512 };
        let mut signed = MAGIC.to_vec();
        for field in [namespace.as_bytes(), b"", hash.as_bytes(), digest::digest(algorithm, message).as_ref()] {
            put_string(&mut signed, field);
        }
        let mut sig = Vec::new();
        put_string(&mut sig, KEY_TYPE.as_bytes());
        put_string(&mut sig, key.sign(&signed).as_ref());
        let mut blob = MAGIC.to_vec();
        blob.extend_from_slice(&1u32.to_be_bytes());
        for field in [&key_blob(key)[..], namespace.as_bytes(), b"", hash.as_bytes(), &sig] {
            put_string(&mut blob, field);
        }
        let text = BASE64.encode(blob);
        let lines: Vec<&str> = text.as_bytes().chunks(70).map(|c| std::str::from_utf8(c).unwrap()).collect();
        format!("{BEGIN}\n{}\n{END}\n", lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    /// `SHA256SUMS.txt` of the `v0.2.0` release, its `SHA256SUMS.txt.sig`,
    /// and the release key in `keys/allowed_signers`.
    const RELEASE_SUMS: &str = "\
fbf9df2e8b109f3241b2130adabb8c2313338194b38fccd4c4a3cb4fab2fefa0  forge-v0.2.0-aarch64-apple-darwin.tar.gz
f70bd7211f37cbd4bb38960b0fa789ee45fe9c6cf03247ea7138eb18e6de3fee  forge-v0.2.0-aarch64-unknown-linux-gnu.tar.gz
862892ffd862edc5d5d81eb24db211d0ed3e0c2a3624c73011212e1c8d59151c  forge-v0.2.0-x86_64-pc-windows-msvc.tar.gz
d7393143ce863f1f8987c6c6735146918d42846a2f5b22df7fa3643b02dabcd1  forge-v0.2.0-x86_64-unknown-linux-gnu.tar.gz
";
    const RELEASE_SIG: &str = "\
-----BEGIN SSH SIGNATURE-----
U1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAg/EpwvFPIRIHTfDkFG98yHBzLRu
YNXKBI+jogf9SW7Z8AAAAEZmlsZQAAAAAAAAAGc2hhNTEyAAAAUwAAAAtzc2gtZWQyNTUx
OQAAAEClGIvjJSkuc0FbXvwxUE36LyRQarXExsu02MD/PkivkWQ2MiTPELSCExauDFyq/y
V53cUfQz38sR8S2rs7bLoB
-----END SSH SIGNATURE-----
";
    const RELEASE_KEYS: &str = include_str!("../../../keys/allowed_signers");
    const IDENTITY: &str = "releases@forge.prismsdk.dev";

    #[test]
    fn a_release_signature_made_by_ssh_keygen_verifies() {
        let signers = parse_allowed_signers(RELEASE_KEYS);
        assert_eq!(signers.len(), 1, "{signers:?}");
        verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &signers, IDENTITY, "file").unwrap();
        // CRLF line ends in the signature file do not matter.
        verify(&RELEASE_SIG.replace('\n', "\r\n"), RELEASE_SUMS.as_bytes(), &signers, IDENTITY, "file").unwrap();

        // One digit of a checksum changed.
        let tampered = RELEASE_SUMS.replacen("fbf9", "fbf8", 1);
        let err = verify(RELEASE_SIG, tampered.as_bytes(), &signers, IDENTITY, "file").unwrap_err();
        assert!(err.contains("BAD signature"), "{err}");
        // Signed for files, by that identity only.
        let err = verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &signers, IDENTITY, "git").unwrap_err();
        assert!(err.contains("namespace \"file\", not \"git\""), "{err}");
        let err = verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &signers, "someone@else", "file").unwrap_err();
        assert!(err.contains("not made with the key of someone@else"), "{err}");
        // Another key.
        let other = parse_allowed_signers(&allowed(&key_pair(7), IDENTITY, ""));
        assert!(verify(RELEASE_SIG, RELEASE_SUMS.as_bytes(), &other, IDENTITY, "file").is_err());
    }

    #[test]
    fn signatures_are_checked_against_the_allowed_keys() {
        let key = key_pair(1);
        let signers = parse_allowed_signers(&format!("# release key\n\n{}\n", allowed(&key, "a@x,b@x", "namespaces=\"file,other\"")));
        assert_eq!(signers.len(), 1);
        for hash in ["sha512", "sha256"] {
            let sig = sign(&key, b"payload", "file", hash);
            verify(&sig, b"payload", &signers, "b@x", "file").unwrap();
            assert!(verify(&sig, b"payload!", &signers, "a@x", "file").unwrap_err().contains("BAD signature"));
        }
        // Signed with a key that is not allowed.
        let stranger = sign(&key_pair(2), b"payload", "file", "sha512");
        assert!(verify(&stranger, b"payload", &signers, "a@x", "file").unwrap_err().contains("not made with the key"));
        // A namespace the line does not allow.
        let sig = sign(&key, b"payload", "git", "sha512");
        assert!(verify(&sig, b"payload", &signers, "a@x", "git").unwrap_err().contains("not made with the key"));
        // Not a signature at all, or a broken one.
        assert!(verify("", b"payload", &signers, "a@x", "file").is_err());
        assert!(verify(&format!("{BEGIN}\nAAAA\n{END}\n"), b"payload", &signers, "a@x", "file").unwrap_err().contains("malformed"));
        let good = sign(&key, b"payload", "file", "sha512");
        let blob = unarmor(&good).unwrap();
        let rearmor = |b: &[u8]| format!("{BEGIN}\n{}\n{END}\n", BASE64.encode(b));
        assert!(verify(&rearmor(&blob[..blob.len() - 1]), b"payload", &signers, "a@x", "file").is_err());
        let mut longer = blob.clone();
        longer.push(0);
        assert!(verify(&rearmor(&longer), b"payload", &signers, "a@x", "file").unwrap_err().contains("malformed"));
        let mut v2 = blob;
        v2[9] = 2;
        assert!(verify(&rearmor(&v2), b"payload", &signers, "a@x", "file").unwrap_err().contains("version"));
    }

    #[test]
    fn allowed_signers_lines_with_unchecked_restrictions_are_not_used() {
        let key = key_pair(3);
        for options in ["cert-authority", "valid-after=\"20260101\"", "namespaces=\"file\",valid-before=\"20270101\""] {
            assert!(parse_allowed_signers(&allowed(&key, "a@x", options)).is_empty(), "{options}");
        }
        let line = allowed(&key, "a@x", "");
        assert_eq!(parse_allowed_signers(&format!("{line} a comment")).len(), 1);
        assert!(parse_allowed_signers(&line.replace("ssh-ed25519", "ssh-rsa")).is_empty());
        assert!(parse_allowed_signers("a@x ssh-ed25519 !!!").is_empty());
        assert_eq!(split_options("namespaces=\"a,b\",x"), ["namespaces=\"a,b\"", "x"]);
    }
}
