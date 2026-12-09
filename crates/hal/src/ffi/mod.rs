//! Raw `extern "C"` boundary. Safe owners elsewhere in this crate are the
//! intended entry; these are public so kernel launchers can pass raw handles.

#![allow(non_camel_case_types, non_snake_case)]

#[cfg(ion_cublaslt)]
pub mod cublaslt;
pub mod driver;
#[cfg(ion_nvrtc)]
pub mod nvrtc;
