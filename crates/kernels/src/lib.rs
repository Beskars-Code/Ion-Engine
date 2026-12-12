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
