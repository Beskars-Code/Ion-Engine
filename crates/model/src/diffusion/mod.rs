//! Typed configuration structs and LoRA adapter loading for diffusion
//! transformers, VAEs, and multimodal text encoders.
//!
//! Pipeline registration lives in `ion-engine` (`load_media_pipeline` +
//! `MediaPipeline` + `ResidencyManager`), while this module holds the shared
//! checkpoint config schemas and memory-mapped `LoraAdapter`.

pub mod flux2;
pub mod ideogram46;
pub mod lora;
pub mod minimax_h3;
pub mod qwen3_vl;
pub mod qwen_image21;

pub use flux2::{Flux2TransformerConfig, Flux2VaeConfig};
pub use ideogram46::Ideogram46Config;
pub use lora::{LoraAdapter, LoraLayer, LoraTargetMapping};
pub use minimax_h3::{MiniMaxH3AudioVaeConfig, MiniMaxH3DiTConfig, MiniMaxH3VideoVaeConfig};
pub use qwen3_vl::{Qwen3VlConfig, Qwen3VlTextConfig, Qwen3VlVisionConfig};
pub use qwen_image21::{QwenImage21Config, QwenImage21VaeConfig};
