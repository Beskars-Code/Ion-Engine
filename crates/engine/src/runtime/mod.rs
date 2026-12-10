//! Concrete Qwen4-MoE GPU runtime behind the engine seams.

mod dequant;
mod dflash;
pub(crate) use dflash::dflash_memory;
mod expert_cache;
mod forward;
mod ple;
mod scratch;
pub(crate) mod state;
mod weights;

pub(crate) use expert_cache::ALIGN as EXPERT_SLOT_ALIGNMENT;
pub use expert_cache::ExpertCacheStats;
pub use forward::{CapturedTensor, Qwen4Runtime, RoutingPolicy, SpeculativeVerifyResult};
pub(crate) use forward::{filtered_probs, sample_from_probs, uniform_f32};
pub use ple::bf16_bytes_to_f32;
pub use state::KvResidency;
