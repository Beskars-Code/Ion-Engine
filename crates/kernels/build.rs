//! Compiles every `cuda/*.cu` file to a fatbin with nvcc and embeds the images.
//!
//! Targets default to Blackwell SASS for `sm_120` (RTX 50xx) and `sm_121`
//! (GB10) plus `compute_121` PTX, which the driver JIT-compiles on newer GPUs.
//! Override with `ION_CUDA_ARCHS="86;89;90;120;121"`; PTX is emitted for the
//! highest listed arch.
//!
//! When nvcc is missing or cannot compile (no host compiler, partial toolkit),
//! the crate still builds with no embedded images and the reason is reported
//! at runtime by `ion info`. Set `NVCC` to pick a compiler and `NVCC_CCBIN` to
//! override the host compiler directory (on Windows, MSVC's `Hostx64\x64` is
//! otherwise discovered via `vswhere.exe` when `cl.exe` is not on `PATH`).

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_ARCHS: &str = "120;121";

fn main() {
    for key in [
        "NVCC",
        "NVCC_CCBIN",
        "CUDA_PATH",
        "CUDA_HOME",
        "ION_CUDA_ARCHS",
    ] {
        println!("cargo::rerun-if-env-changed={key}");
    }
    println!("cargo::rerun-if-changed=cuda");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let sources = cuda_sources(Path::new("cuda"));
    let archs: Vec<u32> = env::var("ION_CUDA_ARCHS")
        .unwrap_or_else(|_| DEFAULT_ARCHS.to_owned())
        .split(';')
        .filter_map(|arch| arch.trim().parse().ok())
        .collect();

    let outcome = compile_all(&sources, &archs, &out_dir);
    let mut generated = String::new();
    match outcome {
        Ok(images) => {
            let targets = archs
                .iter()
                .map(|arch| format!("sm_{arch}"))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                generated,
                "pub(crate) const BUILD: KernelBuild = KernelBuild::Built {{ targets: {:?} }};",
                format!(
                    "{targets} + compute_{} PTX",
                    archs.iter().max().unwrap_or(&0)
                )
            )
            .unwrap();
            writeln!(generated, "pub(crate) static IMAGES: &[KernelImage] = &[").unwrap();
            for (name, path) in images {
                writeln!(
                    generated,
                    "    KernelImage {{ name: {name:?}, fatbin: include_bytes!({:?}) }},",
                    path.display().to_string()
                )
                .unwrap();
            }
            writeln!(generated, "];").unwrap();
        }
        Err(reason) => {
            println!("cargo::warning=CUDA kernels not built: {reason}");
            writeln!(
                generated,
                "pub(crate) const BUILD: KernelBuild = KernelBuild::Skipped {{ reason: {reason:?} }};"
            )
            .unwrap();
            writeln!(generated, "pub(crate) static IMAGES: &[KernelImage] = &[];").unwrap();
        }
    }
    fs::write(out_dir.join("kernel_images.rs"), generated).expect("write kernel_images.rs");
}

fn cuda_sources(dir: &Path) -> Vec<PathBuf> {
    let mut sources: Vec<PathBuf> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().is_some_and(|ext| ext == "cu"))
                .collect()
        })
        .unwrap_or_default();
    sources.sort();
    sources
}

fn compile_all(
    sources: &[PathBuf],
    archs: &[u32],
    out_dir: &Path,
) -> Result<Vec<(String, PathBuf)>, String> {
    let Some(&ptx_arch) = archs.iter().max() else {
        return Err("ION_CUDA_ARCHS lists no architectures".to_owned());
    };
    let nvcc = find_nvcc().ok_or("nvcc not found (set NVCC or CUDA_PATH)")?;
    let ccbin = find_ccbin();

    let mut images = Vec::new();
    for source in sources {
        let name = source.file_stem().unwrap().to_string_lossy().into_owned();
        let fatbin = out_dir.join(format!("{name}.fatbin"));
        let mut command = Command::new(&nvcc);
        command
            .args(["--fatbin", "-O3", "-std=c++17", "-lineinfo"])
            .arg(source)
            .arg("-o")
            .arg(&fatbin);
        if matches!(
            name.as_str(),
            "w3_fp4" | "dense_a4" | "fp4_prefill" | "moe_prefill"
        ) {
            // Block-scaled MMA is architecture-specific. Never emit a generic
            // PTX image for it; portable BF16 implementations remain available.
            if !archs.iter().any(|a| matches!(a, 120 | 121)) {
                continue;
            }
            for arch in archs.iter().filter(|a| matches!(a, 120 | 121)) {
                command.arg(format!("-gencode=arch=compute_{arch}a,code=sm_{arch}a"));
            }
        } else {
            for arch in archs {
                command.arg(format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
                // Blackwell arch-specific SASS (`sm_120a`/`sm_121a`) for FP4/FP8 block-scaled
                // instructions, alongside the forward-compatible non-`a` fallback in the same fatbin.
                if matches!(
                    name.as_str(),
                    "quant_linear" | "quant_media" | "moe" | "qsa"
                ) && (*arch == 120 || *arch == 121)
                {
                    command.arg(format!("-gencode=arch=compute_{arch}a,code=sm_{arch}a"));
                }
            }
            command.arg(format!(
                "-gencode=arch=compute_{ptx_arch},code=compute_{ptx_arch}"
            ));
        }
        if let Some(ref ccbin) = ccbin {
            command.arg("-ccbin").arg(ccbin);
        }

        let output = command
            .output()
            .map_err(|error| format!("could not run {}: {error}", nvcc.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let first = stderr
                .lines()
                .chain(stdout.lines())
                .find(|line| line.contains("error") || line.contains("fatal"))
                .unwrap_or("unknown nvcc failure")
                .trim()
                .to_owned();
            return Err(format!("nvcc failed on {}: {first}", source.display()));
        }
        images.push((name, fatbin));
    }
    Ok(images)
}

fn find_ccbin() -> Option<PathBuf> {
    if let Some(ccbin) = env::var_os("NVCC_CCBIN") {
        return Some(PathBuf::from(ccbin));
    }
    #[cfg(windows)]
    {
        if cl_on_path() {
            return None;
        }
        find_msvc_hostx64()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
fn cl_on_path() -> bool {
    env::var_os("PATH")
        .map(|path| env::split_paths(&path).any(|dir| dir.join("cl.exe").is_file()))
        .unwrap_or(false)
}

#[cfg(windows)]
fn find_msvc_hostx64() -> Option<PathBuf> {
    let vswhere = ["ProgramFiles(x86)", "ProgramFiles"]
        .iter()
        .filter_map(env::var_os)
        .map(|root| {
            PathBuf::from(root)
                .join("Microsoft Visual Studio")
                .join("Installer")
                .join("vswhere.exe")
        })
        .find(|path| path.is_file())?;
    let output = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let install = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if install.is_empty() {
        return None;
    }
    latest_msvc_bin(&PathBuf::from(install).join("VC").join("Tools").join("MSVC"))
}

#[cfg(windows)]
fn latest_msvc_bin(msvc_root: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<(Vec<u32>, PathBuf)> = fs::read_dir(msvc_root)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter_map(|version_dir| {
            let bin = version_dir.join("bin").join("Hostx64").join("x64");
            bin.join("cl.exe").is_file().then(|| {
                let key = version_dir
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(|name| {
                        name.split('.')
                            .map(|part| part.parse::<u32>().unwrap_or(0))
                            .collect()
                    })
                    .unwrap_or_default();
                (key, bin)
            })
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    candidates.pop().map(|(_, bin)| bin)
}

fn find_nvcc() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    env::var_os("NVCC")
        .map(PathBuf::from)
        .into_iter()
        .chain(
            ["CUDA_PATH", "CUDA_HOME"]
                .iter()
                .filter_map(env::var_os)
                .map(|root| PathBuf::from(root).join("bin").join(exe)),
        )
        .chain(Some(PathBuf::from("/usr/local/cuda/bin").join(exe)))
        .find(|path| path.exists())
        .or_else(|| {
            Command::new("nvcc")
                .arg("--version")
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|_| PathBuf::from("nvcc"))
        })
}
