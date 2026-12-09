//! Fatbins embedded by `build.rs`.

use crate::error::{KernelError, Result};

/// Whether nvcc produced kernel images for this build, and for which targets.
#[derive(Clone, Copy, Debug)]
pub enum KernelBuild {
    Built { targets: &'static str },
    Skipped { reason: &'static str },
}

pub struct KernelImage {
    pub name: &'static str,
    pub fatbin: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/kernel_images.rs"));

pub fn build() -> KernelBuild {
    BUILD
}

/// The embedded fatbin compiled from `cuda/<name>.cu`.
pub fn image(name: &'static str) -> Result<&'static [u8]> {
    if let KernelBuild::Skipped { reason } = BUILD {
        return Err(KernelError::NotBuilt(reason));
    }
    IMAGES
        .iter()
        .find(|image| image.name == name)
        .map(|image| image.fatbin)
        .ok_or(KernelError::MissingImage(name))
}

/// Loads one build-time `nvcc`-compiled embedded fatbin into the current CUDA context.
pub(crate) fn load_embedded(name: &'static str) -> Result<ion_hal::Module> {
    let bytes = image(name)?;
    // SAFETY: `bytes` is a complete fatbin compiled by `nvcc` in `crates/kernels/build.rs`
    // and embedded verbatim via `include_bytes!`.
    Ok(unsafe { ion_hal::Module::load_binary(bytes)? })
}

/// An arch-specific SASS image can be absent from a custom build or have no
/// binary compatible with the current GPU. Other CUDA failures remain errors.
pub(crate) fn optional_arch_module(name: &'static str) -> Result<Option<ion_hal::Module>> {
    match load_embedded(name) {
        Ok(module) => Ok(Some(module)),
        Err(KernelError::MissingImage(_))
        | Err(KernelError::Hal(ion_hal::HalError::Driver { code: 209, .. })) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Stable 64-bit FNV-1a hash over all embedded fatbin images (used to
/// invalidate the per-GPU autotune cache whenever kernels rebuild).
pub fn images_hash() -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for img in IMAGES {
        for &b in img.name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in img.fatbin {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}
