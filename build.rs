//! Embeds the tomoxide submodule commit as `TOMOXIDE_REV` for the op log, and
//! the `TOMOXIDE_CUDA_ARCH` tomoxide's kernels were built for, empty for its
//! default, so the CLI `recon.run` builds carries the same ones.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(["-C", "lib/tomoxide"])
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn main() {
    // The reflog moves on every commit, checkout and reset (a soft reset
    // leaves HEAD and the index alone); the sources make `-dirty` follow edits.
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        println!("cargo:rerun-if-changed={dir}/logs/HEAD");
        println!("cargo:rerun-if-changed={dir}/index");
    }
    // A new tag renames the commit; cargo reruns on every build for a path
    // that does not exist.
    for refs in ["refs/tags", "packed-refs"] {
        if let Some(path) = git(&["rev-parse", "--path-format=absolute", "--git-path", refs])
            .filter(|path| std::path::Path::new(path).exists())
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    println!("cargo:rerun-if-changed=lib/tomoxide/crates/tomoxide");
    println!("cargo:rerun-if-changed=lib/tomoxide/Cargo.toml");
    let rev = git(&["describe", "--tags", "--always", "--dirty", "--abbrev=12"])
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=TOMOXIDE_REV={rev}");
    println!("cargo:rerun-if-env-changed=TOMOXIDE_CUDA_ARCH");
    let arch = std::env::var("TOMOXIDE_CUDA_ARCH").unwrap_or_default();
    println!("cargo:rustc-env=TOMOXIDE_CUDA_ARCH={arch}");
}
