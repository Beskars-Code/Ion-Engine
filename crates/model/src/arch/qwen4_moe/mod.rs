//! Qwen4 MoE (`Qwen4MoeForConditionalGeneration`): 3:1 Gated DeltaNet to
//! Qwen Sparse Attention hybrid with 256-expert MoE, HyperConnections, a
//! layer-2 PLE table, and a native MTP head.

mod config;

pub use config::Qwen4MoeConfig;

use serde_json::Value;

use super::{
    Architecture, FfnSpec, LayerSpec, MixerSpec, ModelConfig, SparseIndexerSpec, WeightClass,
    checkpoint_format,
};
use crate::error::Result;
use crate::state::PleTable;

pub struct Qwen4Moe {
    config: ModelConfig,
}

impl Qwen4Moe {
    pub fn from_config(raw: &Value) -> Result<Box<dyn Architecture>> {
        let parsed = Qwen4MoeConfig::parse(raw)?;
        let layers = (0..parsed.num_hidden_layers)
            .map(|index| LayerSpec {
                mixer: if parsed.is_attention_layer(index) {
                    MixerSpec::SparseAttention {
                        q_heads: parsed.num_attention_heads,
                        kv_heads: parsed.num_key_value_heads,
                        head_dim: parsed.head_dim,
                        rope_dim: (parsed.head_dim as f64 * parsed.partial_rotary_factor) as u32,
                        indexer: SparseIndexerSpec {
                            heads: parsed.index_n_heads,
                            head_dim: parsed.index_head_dim,
                            block_tokens: parsed.index_block_size,
                            max_blocks: parsed.index_topk_blocks,
                        },
                    }
                } else {
                    MixerSpec::GatedDeltaNet {
                        qk_heads: parsed.linear_num_key_heads,
                        v_heads: parsed.linear_num_value_heads,
                        head_dim: parsed.linear_key_head_dim,
                        conv_kernel: parsed.linear_conv_kernel_dim,
                        sigmoid_gate: parsed.gdn_sigmoid_gate(),
                    }
                },
                ffn: FfnSpec::Moe {
                    routed_experts: parsed.num_experts,
                    active_experts: parsed.num_experts_per_tok,
                    expert_intermediate: parsed.moe_intermediate_size,
                    shared_intermediate: parsed.shared_expert_intermediate_size,
                },
            })
            .collect();

        let config = ModelConfig {
            architecture: "Qwen4Moe",
            hidden_size: parsed.hidden_size,
            vocab_size: parsed.vocab_size,
            max_context: parsed.max_position_embeddings,
            rms_norm_eps: parsed.rms_norm_eps,
            rope_theta: parsed.rope_theta,
            hyper_branches: parsed.hyper_branches,
            hyper_rank: parsed.hyper_rank,
            eos_token_ids: parsed
                .eos_token_id
                .map(config::EosTokenId::into_vec)
                .unwrap_or_default(),
            layers,
            ple: (parsed.ple_num_entries > 0).then_some(PleTable {
                layer: parsed.ple_layer,
                rows: parsed.ple_num_entries,
                row_dim: parsed.ple_dim,
                rows_per_token: parsed.ple_rows_per_token,
                ngram_size: parsed.ngram_size,
                conv_kernel: parsed.ple_conv_kernel_size,
            }),
            mtp_depth: parsed.mtp_num_hidden_layers,
            checkpoint_format: checkpoint_format(raw)?,
            dense_fp4_residual_m8: parsed.ion_dense_fp4_residual_m8,
            iq_experts: super::ggml_experts::parse(raw, parsed.num_hidden_layers)?,
        };
        Ok(Box::new(Self { config }))
    }
}

impl Architecture for Qwen4Moe {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Tensor-name patterns are provisional until checked against the
    /// published checkpoint; anything unmatched counts as dense, which is the
    /// conservative choice for placement.
    fn classify_tensor(&self, name: &str) -> WeightClass {
        if name.contains("visual") || name.contains("vision") {
            WeightClass::Unused
        } else if name.starts_with("mtp") || name.contains(".mtp.") {
            WeightClass::Mtp
        } else if name.contains("engram")
            || name.contains("per_layer_embed")
            || name.contains("ple_embedding")
            || name.contains("ngram_embedding")
        {
            WeightClass::Ple
        } else if name.contains(".mlp.experts.") {
            WeightClass::RoutedExpert
        } else if name.contains("embed_tokens") {
            WeightClass::Embedding
        } else if name.contains("lm_head") {
            WeightClass::LmHead
        } else {
            WeightClass::Dense
        }
    }
}
