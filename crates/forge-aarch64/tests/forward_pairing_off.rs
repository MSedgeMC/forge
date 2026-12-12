//! `FORGE_NO_FORWARD_AWARE_PAIRING=1` pairs loads whatever stores they
//! read: the reload of a fresh store is an `ldp` again.
//! (A test binary of its own: the knob is read once.)

mod common;

use common::pairs::*;

#[test]
fn the_knob_pairs_a_reload_of_a_fresh_store() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_FORWARD_AWARE_PAIRING", "1") };
    for src in [RELOAD, RELOAD_ACROSS_JUMP] {
        let v = lower(src);
        assert_eq!(pairs(&v), (1, 0), "{src}\n{v:#?}");
        run_reload(src);
    }
}
