//! Two jobs: tell the program which commit it is built from (`env!("VIEWER2_COMMIT")`), and on
//! windows-gnu supply an import library.
use std::{env, fs, path::PathBuf, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// SOURCE_COMMIT if set, else git's HEAD ("-dirty" with local changes), else "unknown".
fn commit() {
    let commit = env::var("SOURCE_COMMIT").ok().filter(|c| !c.is_empty()).or_else(|| {
        let head = git(&["rev-parse", "HEAD"])?;
        let dirty = git(&["status", "--porcelain"]).is_none_or(|s| !s.is_empty());
        Some(if dirty { head + "-dirty" } else { head })
    });
    println!("cargo:rustc-env=VIEWER2_COMMIT={}", commit.as_deref().unwrap_or("unknown"));
    println!("cargo:rerun-if-env-changed=SOURCE_COMMIT");
    // logs/HEAD grows with every commit and checkout
    for path in ["HEAD", "logs/HEAD"].iter().filter_map(|p| git(&["rev-parse", "--git-path", p])) {
        println!("cargo:rerun-if-changed={path}");
    }
    for path in ["build.rs", "Cargo.toml", "Cargo.lock", "src"] {
        println!("cargo:rerun-if-changed={path}");
    }
}

fn main() {
    commit();
    imm32();
}

/// Rust's own MinGW (windows-gnu without an installed MinGW) has no import library for imm32.dll,
/// which the window code links as "imm32". The winapi crate, a dependency of that code, ships one
/// under another name: copy it.
fn imm32() {
    if env::var("TARGET").unwrap() != "x86_64-pc-windows-gnu" {
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let Some(home) = env::var_os("CARGO_HOME") else { return };
    let Ok(indexes) = fs::read_dir(PathBuf::from(home).join("registry/src")) else { return };
    for crates in indexes.flatten().filter_map(|index| fs::read_dir(index.path()).ok()) {
        for krate in crates.flatten() {
            let lib = krate.path().join("lib/libwinapi_imm32.a");
            if krate.file_name().to_string_lossy().starts_with("winapi-x86_64-pc-windows-gnu-") && lib.exists() {
                fs::copy(lib, out.join("libimm32.a")).unwrap();
                println!("cargo:rustc-link-search=native={}", out.display());
                return;
            }
        }
    }
    // not found: an installed MinGW has the library anyway
}
