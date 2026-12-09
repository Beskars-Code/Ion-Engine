//! Links cuBLASLt when a CUDA toolkit is present.
//!
//! The CUDA Driver API needs no build step: on Windows it binds to `nvcuda.dll`
//! with `raw-dylib`, and on Linux it links `libcuda`, which ships with the driver.
//! cuBLASLt ships with the toolkit, so its bindings compile only when
//! `cfg(ion_cublaslt)` is set here.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(ion_cublaslt)");
    println!("cargo::rustc-check-cfg=cfg(ion_nvrtc)");
    println!("cargo::rerun-if-env-changed=CUDA_PATH");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");

    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let Some(root) = cuda_root() else {
        println!(
            "cargo::warning=CUDA toolkit not found (set CUDA_PATH); building without cuBLASLt"
        );
        return;
    };

    let lib_dirs: Vec<PathBuf> = if windows {
        vec![root.join("lib").join("x64")]
    } else {
        vec![
            root.join("lib64"),
            root.join("targets").join("x86_64-linux").join("lib"),
            root.join("targets").join("sbsa-linux").join("lib"),
        ]
    };

    if !windows {
        // `libcuda.so` link stub for machines where only `libcuda.so.1` is installed.
        for dir in &lib_dirs {
            let stubs = dir.join("stubs");
            if stubs.exists() {
                println!("cargo::rustc-link-search=native={}", stubs.display());
            }
        }
    }

    let cublaslt = if windows {
        "cublasLt.lib"
    } else {
        "libcublasLt.so"
    };
    match lib_dirs.iter().find(|dir| dir.join(cublaslt).exists()) {
        Some(dir) => {
            println!("cargo::rustc-link-search=native={}", dir.display());
            println!("cargo::rustc-link-lib=dylib=cublasLt");
            println!("cargo::rustc-cfg=ion_cublaslt");
        }
        None => println!(
            "cargo::warning=cuBLASLt not found under {}; building without cuBLASLt",
            root.display()
        ),
    }

    let nvrtc = if windows { "nvrtc.lib" } else { "libnvrtc.so" };
    if let Some(dir) = lib_dirs.iter().find(|dir| dir.join(nvrtc).exists()) {
        println!("cargo::rustc-link-search=native={}", dir.display());
        println!("cargo::rustc-link-lib=dylib=nvrtc");
        println!("cargo::rustc-cfg=ion_nvrtc");
    }
}

fn cuda_root() -> Option<PathBuf> {
    ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .chain(Some(PathBuf::from("/usr/local/cuda")))
        .find(|path| path.exists())
}
