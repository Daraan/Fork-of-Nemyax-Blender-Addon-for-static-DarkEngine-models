//! Rust's own MinGW (windows-gnu without an installed MinGW) has no import library for imm32.dll,
//! which the window code links as "imm32". The winapi crate, a dependency of that code, ships one
//! under another name: copy it.
use std::{env, fs, path::PathBuf};

fn main() {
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
