#[derive(Clone, Debug, PartialEq)]
pub enum HybridLayerState {
    PagedKv(PagedKvSpec),
    Recurrent(RecurrentSpec),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PagedKvSpec {
    pub kv_heads: u32,
    pub head_dim: u32,
    pub indexer_key_dim: u32,
}

impl PagedKvSpec {
    pub fn elements_per_token(&self) -> u64 {
        2 * u64::from(self.kv_heads) * u64::from(self.head_dim) + u64::from(self.indexer_key_dim)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentSpec {
    pub heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_channels: u32,
    pub conv_kernel: u32,
}

impl RecurrentSpec {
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

#[derive(Clone, Debug, PartialEq)]
pub struct PleTable {
    pub layer: u32,
    pub rows: u64,
    pub row_dim: u32,
    pub rows_per_token: u32,
    pub ngram_size: u32,
    pub conv_kernel: u32,
}
