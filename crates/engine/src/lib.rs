//! The inference engine: decides how a model runs on this machine
//! ([`HardwarePlanner`]), how tokens are produced ([`DecodeStrategy`]), and
//! how many requests share the GPU ([`Scheduler`], [`HybridCacheManager`]).

mod cache;
mod decode;
mod error;
pub mod media;
mod plan;
pub mod registry;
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
pub use media::{
    AudioBuffer, FlowMatchConfig, FlowMatchEulerScheduler, ImageBuffer, ImageOutput, ImageRequest,
    MediaPipeline, MeshOutput, MeshRequest, MeshSampling, NoiseScheduler, ProgressCallback,
    ProgressEvent, ProgressStage, SigmaSchedule, VideoOutput, VideoRequest, WorkflowArtifact,
    WorkflowGraph, WorkflowNode, WorkflowStage,
    factory::{default_media_loader, load_media_pipeline},
};
pub use plan::{
    ExecutionPlan, ExpertTiering, HardwarePlanner, KvPrecision, Placement, PlannerInput, Pool,
    recommended_speculation_depth,
};
pub use registry::{MediaPipelineLoader, ModelDescriptor, ModelRegistry, ResidencyManager};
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
