//! A load pair that would read a store in flight stays two loads
//! (`lower::Forwarding`): Apple cores forward a store to a load of the
//! same address and size, not to an `ldp` that reads it with other bytes.
//! Other adjacent accesses still pair.

mod common;

use common::pairs::*;

#[test]
fn a_load_pair_reading_a_fresh_store_stays_single() {
    let v = lower(RELOAD);
    assert_eq!(pairs(&v), (0, 0), "{v:#?}");
    assert_eq!(singles(&v), (2, 1), "{v:#?}");
    run_reload(RELOAD);
}

#[test]
fn a_reload_in_the_block_a_jump_leads_to_stays_single() {
    let v = lower(RELOAD_ACROSS_JUMP);
    assert_eq!(pairs(&v), (0, 0), "{v:#?}");
    run_reload(RELOAD_ACROSS_JUMP);
}

#[test]
fn a_load_pair_reading_two_separate_stores_stays_single() {
    // The load of `q` may read `p`: the stores stay apart, and so do the
    // loads that read them back.
    let v = lower(
        "func @f(i64, i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, a: i64, b: i64):
  store a, p
  c = load.i64 q
  store b, p+8
  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  s = iadd r, c
  return s
}",
    );
    assert_eq!(pairs(&v), (0, 0), "{v:#?}");
}

#[test]
fn a_store_pair_of_the_same_bytes_lets_the_loads_pair() {
    // Stores still pair whatever reads them back; a reload of exactly the
    // `stp`'s bytes is an `ldp`, a reload of half of them one `ldr`.
    let v = lower(
        "func @f(i64, i64, i64) -> i64 export {
block0(p: i64, a: i64, b: i64):
  store a, p
  store b, p+8
  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  return r
}",
    );
    assert_eq!(pairs(&v), (1, 1), "{v:#?}");
    let v = lower(
        "func @f(i64, i64, i64) -> i64 export {
block0(p: i64, a: i64, b: i64):
  store a, p
  store b, p+8
  x = load.i64 p+8
  return x
}",
    );
    assert_eq!(pairs(&v), (0, 1), "{v:#?}");
    // A 16-byte store of exactly the pair's bytes.
    let v = lower(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  w = load.v128 q
  store w, p
  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  return r
}",
    );
    assert_eq!(pairs(&v).0, 1, "{v:#?}");
}

#[test]
fn loads_away_from_stores_still_pair() {
    // Loads with no store before them.
    let v = lower(
        "func @f(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  x = load.i64 p
  y = load.i64 p+8
  store x, q
  store y, q+8
  r = iadd x, y
  return r
}",
    );
    assert_eq!(pairs(&v), (1, 1), "{v:#?}");
    // A store to other bytes of the same base, or through another base
    // (not surely the same memory), does not keep loads apart.
    for store in ["store a, p+16", "store a, p-8", "store a, q"] {
        let src = format!(
            "func @f(i64, i64, i64) -> i64 export {{
block0(p: i64, q: i64, a: i64):
  {store}
  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  return r
}}"
        );
        let v = lower(&src);
        assert_eq!(pairs(&v).0, 1, "{src}\n{v:#?}");
    }
    // 32-bit words: the same rules.
    for (store, n) in [("store a, p+8", 1), ("store a, p+4", 0)] {
        let src = format!(
            "func @f(i64, i32) -> i32 export {{
block0(p: i64, a: i32):
  {store}
  x = load.i32 p
  y = load.i32 p+4
  r = iadd x, y
  return r
}}"
        );
        let v = lower(&src);
        assert_eq!(pairs(&v).0, n, "{src}\n{v:#?}");
    }
}

#[test]
fn a_call_between_store_and_reload_lets_them_pair() {
    // The store is long done by the time the call returns.
    let v = lower(
        "decl @g() import
func @f(i64, i64) -> i64 export {
block0(p: i64, a: i64):
  store a, p+8
  call @g()
  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  return r
}",
    );
    assert_eq!(pairs(&v).0, 1, "{v:#?}");
}

#[test]
fn a_store_far_before_the_loads_lets_them_pair() {
    // More than the window's worth of instructions in between.
    let mut body = String::new();
    let mut prev = "a".to_string();
    for k in 0..24 {
        body += &format!("  t{k} = imul {prev}, {prev}\n");
        prev = format!("t{k}");
    }
    let src = format!(
        "func @f(i64, i64) -> i64 export {{
block0(p: i64, a: i64):
  store a, p+8
{body}  x = load.i64 p
  y = load.i64 p+8
  r = iadd x, y
  s = iadd r, {prev}
  return s
}}"
    );
    let v = lower(&src);
    assert_eq!(pairs(&v).0, 1, "{v:#?}");
}
