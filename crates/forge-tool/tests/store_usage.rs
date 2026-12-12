//! What `forge store` says about its own subcommands.

use std::process::Command;

#[test]
fn an_unknown_store_command_lists_every_subcommand() {
    let home = std::env::temp_dir().join(format!("forge-store-usage-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    let out = Command::new(env!("CARGO_BIN_EXE_forge")).args(["store", "bogus"]).env("FORGE_HOME", &home).output().unwrap();
    assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
    let err = String::from_utf8_lossy(&out.stderr);
    // `explain` is a subcommand too (`forge store explain PACKAGE`), and was missing.
    for command in ["status", "gc", "verify", "path", "config", "explain", "s3"] {
        assert!(err.contains(command), "`{command}`: {err}");
    }
}
