//! Custom CUDA kernels and the linear-layer seam.
//!
//! `.cu` sources in `cuda/` are compiled to fatbins by `build.rs` and embedded
//! in the binary; [`images`] loads them through `ion-hal`. Planned kernel
//! families (norms and gated residuals, Gated DeltaNet and QSA mixing, fused
//! MoE routing, PLE gather, sampling) are catalogued in `docs/kernels.md` and
//! land as their milestones do.
#![allow(clippy::missing_safety_doc)]

pub mod autotune;
mod error;
mod images;
pub mod linear;
pub mod ops;
mod sanity;

pub use error::{KernelError, Result};
pub use images::{KernelBuild, KernelImage, build, image};
pub use ops::KernelOps;
pub use sanity::run_sanity_kernel;
