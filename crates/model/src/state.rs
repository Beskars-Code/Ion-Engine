//! Per-sequence state a hybrid model carries between tokens.
//!
//! Attention layers grow a KV cache with context and store it in fixed-size
//! pages; Gated DeltaNet layers keep one fixed-size matrix per head no matter
//! how long the context is. Prefix caching therefore needs both KV pages and
//! recurrent-state snapshots, so the cache manager works from this layout.

/// The cache shape of one decoder layer.
#[derive(Clone, Debug, PartialEq)]
pub enum HybridLayerState {
    PagedKv(PagedKvSpec),
    Recurrent(RecurrentSpec),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PagedKvSpec {
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Width of the sparse indexer's cached key per token; 0 for dense attention.
    pub indexer_key_dim: u32,
}

impl PagedKvSpec {
    /// Cached elements per token: K and V for every KV head plus the indexer key.
    pub fn elements_per_token(&self) -> u64 {
        2 * u64::from(self.kv_heads) * u64::from(self.head_dim) + u64::from(self.indexer_key_dim)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentSpec {
    pub heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    /// Channels of the short causal convolution ahead of the recurrence.
    pub conv_channels: u32,
    pub conv_kernel: u32,
}

impl RecurrentSpec {
    /// State elements per sequence: one `key_dim x value_dim` matrix per head
    /// plus the convolution's last `conv_kernel - 1` inputs.
    pub fn elements_per_sequence(&self) -> u64 {
        u64::from(self.heads) * u64::from(self.key_dim) * u64::from(self.value_dim)
            + u64::from(self.conv_channels) * u64::from(self.conv_kernel.saturating_sub(1))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HybridStateLayout {
    pub layers: Vec<HybridLayerState>,
}

impl HybridStateLayout {
    pub fn kv_elements_per_token(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match layer {
                HybridLayerState::PagedKv(kv) => kv.elements_per_token(),
                HybridLayerState::Recurrent(_) => 0,
            })
            .sum()
    }

    pub fn recurrent_elements_per_sequence(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match layer {
                HybridLayerState::Recurrent(state) => state.elements_per_sequence(),
                HybridLayerState::PagedKv(_) => 0,
            })
            .sum()
    }
}

/// The sparse per-layer embedding (PLE / Engram) table. Too large for VRAM on
/// discrete GPUs, but each token reads only `rows_per_token` rows, so it stays
/// in host memory and rows are gathered per step.
#[derive(Clone, Debug, PartialEq)]
pub struct PleTable {
    pub layer: u32,
    pub rows: u64,
    pub row_dim: u32,
    pub rows_per_token: u32,
    pub ngram_size: u32,
    pub conv_kernel: u32,
}
