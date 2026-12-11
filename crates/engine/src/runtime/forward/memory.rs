use ion_model::{FfnSpec, MixerSpec};

use super::super::expert_cache::TieredExpertCache;
use super::super::state::{
    MtpKvPool, PinnedU32Upload, RecurrentSnapshot, SequenceState, SpeculativeRollbackRing,
};
use super::super::weights::MixerWeights;
use super::Qwen4Runtime;
use super::ple::PleAsyncRing;

use crate::plan::KvPrecision;

impl Qwen4Runtime {
    pub fn vram_used_bytes(&self) -> usize {
        let slots_bytes: usize = self.slots.iter().map(SequenceState::used_bytes).sum();
        let snap_bytes: usize = self
            .snapshots
            .iter()
            .map(RecurrentSnapshot::vram_used_bytes)
            .sum();
        let spec_bytes = self
            .spec_ring
            .as_ref()
            .map_or(0, SpeculativeRollbackRing::used_bytes);
        self.weights.vram_used_bytes()
            + self
                .dflash
                .as_ref()
                .map_or(0, |df| df.model.vram_bytes() as usize + df.taps.bytes())
            + self
                .expert_cache
                .as_ref()
                .map_or(0, TieredExpertCache::vram_used_bytes)
            + self.kv_pool.used_bytes()
            + self.mtp_kv_pool.as_ref().map_or(0, MtpKvPool::used_bytes)
            + slots_bytes
            + snap_bytes
            + spec_bytes
            + self.scratch.used_bytes()
    }

    pub fn host_pinned_bytes(&self) -> usize {
        let host_snap_bytes: usize = self
            .snapshots
            .iter()
            .map(RecurrentSnapshot::pinned_host_used_bytes)
            .sum();
        let kv_upload_bytes: usize = self
            .slots
            .iter()
            .map(SequenceState::pinned_upload_bytes)
            .sum();
        let prefill_upload_bytes: usize =
            self.prefill_inputs.iter().map(PinnedU32Upload::bytes).sum();
        self.weights.pinned_used_bytes()
            + self.dflash.as_ref().map_or(0, |df| {
                df.model.pinned_bytes() as usize
                    + df.tree_ple.as_ref().map_or(0, |ple| ple.pinned_bytes())
            })
            + self
                .expert_cache
                .as_ref()
                .map_or(0, TieredExpertCache::host_pinned_bytes)
            + self.kv_pool.pinned_host_used_bytes()
            + host_snap_bytes
            + kv_upload_bytes
            + prefill_upload_bytes
            + self.ple_ring.as_ref().map_or(0, PleAsyncRing::used_bytes)
            + self.decode_inputs.used_bytes()
    }

    /// Modeled dense + LM head bytes read once per decode step (independent of batch size).
    pub fn decode_step_dense_bytes(&self) -> u64 {
        self.weights.dense_bytes_per_token
    }

    /// Modeled routed expert bytes read per batch-1 step using average expert size and
    /// configured `active_experts` per MoE layer.
    pub fn decode_step_modeled_expert_bytes(&self) -> u64 {
        let active_experts: u64 = self
            .config
            .layers
            .iter()
            .map(|l| match l.ffn {
                FfnSpec::Moe { active_experts, .. } => u64::from(active_experts),
            })
            .sum();
        active_experts * self.weights.routed_expert_bytes
    }

    /// Modeled per-sequence recurrent + QSA KV/scales/indexer traffic for one decode step at `seq_len`.
    pub fn decode_step_state_bytes(&self, seq_len: u32) -> u64 {
        let mut total = 0u64;
        for (layer_idx, layer) in self.config.layers.iter().enumerate() {
            match &layer.mixer {
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    let state_bytes =
                        u64::from(*v_heads) * u64::from(*head_dim) * u64::from(*head_dim) * 4;
                    let conv_bytes = u64::from(2 * qk_heads + v_heads)
                        * u64::from(*head_dim)
                        * u64::from(conv_kernel.saturating_sub(1))
                        * 2;
                    total += 2 * (state_bytes + conv_bytes);
                }
                MixerSpec::SparseAttention {
                    kv_heads,
                    head_dim,
                    indexer,
                    ..
                } => {
                    let official_qsa = matches!(
                        &self.weights.layers[layer_idx].mixer,
                        MixerWeights::SparseAttention(w) if w.idx_k_norm.is_some()
                    );
                    let budget_tokens =
                        u64::from(indexer.block_tokens) * u64::from(indexer.max_blocks);
                    let tail_tokens = if official_qsa {
                        u64::from(seq_len % indexer.block_tokens.max(1))
                    } else {
                        0
                    };
                    let selected_tokens = u64::from(seq_len).min(budget_tokens + tail_tokens);
                    let kv_read = match self.kv_precision {
                        KvPrecision::Bf16 => {
                            selected_tokens * 2 * u64::from(*kv_heads) * u64::from(*head_dim) * 2
                        }
                        KvPrecision::Fp8 => {
                            selected_tokens * 2 * u64::from(*kv_heads) * (u64::from(*head_dim) + 4)
                        }
                        KvPrecision::Nvfp4 => {
                            let half_d = u64::from(*head_dim).div_ceil(2);
                            let groups = u64::from(*head_dim).div_ceil(16);
                            selected_tokens * 2 * u64::from(*kv_heads) * (half_d + groups)
                        }
                    };
                    let idx_read = if self.kv_pool.layer(layer_idx).compressed_block_size > 0 {
                        u64::from(seq_len / indexer.block_tokens.max(1))
                            * u64::from(indexer.head_dim)
                    } else {
                        u64::from(seq_len) * u64::from(indexer.head_dim) * 2
                    };
                    total += kv_read + idx_read;
                }
            }
        }
        total
    }

    /// Modeled bytes read/written by one batch-1 decode step at `seq_len` cached tokens
    /// (dense weights + average top-k routed experts + recurrent/KV/indexer state, F24).
    pub fn decode_step_bytes(&self, seq_len: u32) -> u64 {
        self.decode_step_dense_bytes()
            + self.decode_step_modeled_expert_bytes()
            + self.decode_step_state_bytes(seq_len)
    }
}
