//! The inference engine: decides how a model runs on this machine
//! ([`HardwarePlanner`]), how tokens are produced ([`DecodeStrategy`]), and
//! how many requests share the GPU ([`Scheduler`], [`HybridCacheManager`]).

mod cache;
mod decode;
mod error;
mod plan;
pub mod runtime;
mod scheduler;
pub mod speculative;

pub use cache::{
    HybridCacheManager, KV_PAGE_TOKENS, KvBlockId, PagedHybridCache, PrefixHit, StateSnapshotId,
};
pub use decode::{
    DecodeStrategy, StandardGraphDecode, StepOutput, strategy_for, strategy_for_with_draft,
};
pub use error::{EngineError, Result};
pub use plan::{
    ExecutionPlan, ExpertTiering, HardwarePlanner, KvPrecision, Placement, PlannerInput, Pool,
    recommended_speculation_depth,
};
pub use runtime::{
    CapturedTensor, ExpertCacheStats, KvResidency, Qwen4Runtime, RoutingPolicy,
    SpeculativeVerifyResult,
};
pub use scheduler::{
    AdmittedSequence, ContinuousScheduler, GenerationRequest, PrefillChunk, SamplingParams,
    ScheduledBatch, Scheduler, SequenceId,
};
pub use speculative::{
    AcceptancePolicy, DraftContext, DraftSource, DraftToken, HybridDraftSource, MtpDraftSource,
    NgramDraftSource, SmallDraftModelSource, SpeculativeMtpDecode, SpeculativeStats,
};
