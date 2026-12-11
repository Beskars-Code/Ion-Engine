//! Host-side BF16 conversion and zero-copy PLE / Engram n-gram row gathering.

use ion_hal::{DevicePtr, DiscreteVramArena, MemoryBackend, ReadOnlyHostMapping, Region};
use ion_kernels::KernelOps;
use ion_model::{Dtype, Model};

use super::dequant::fp8_e4m3fn_to_f32;
use crate::error::{EngineError, Result};

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// IEEE round-to-nearest-even conversion from FP32 to BF16.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|chunk| bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
        .collect()
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic n-gram row index matching `scripts/reference_dump.py`.
pub fn ple_row_id(t0: u32, t1: u32, t2: u32, row_idx: u32, num_entries: u64) -> usize {
    let h = splitmix64(u64::from(t0));
    let h = splitmix64(h ^ u64::from(t1).wrapping_add(0x517C_C1B7_2722_0A95));
    let h = splitmix64(h ^ u64::from(t2).wrapping_add(0x94D0_49BB_1331_11EB));
    let h = splitmix64(h ^ u64::from(row_idx));
    (h % num_entries) as usize
}

/// Gathers and averages `rows_per_token` rows per token directly from the
/// memory-mapped BF16 PLE table into `out_bf16_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn gather_ple_rows(
    table_bytes: &[u8],
    row_dim: usize,
    num_entries: u64,
    rows_per_token: u32,
    history: &[u32],
    start_pos: usize,
    tokens: usize,
    out_bf16_bytes: &mut Vec<u8>,
) {
    let row_bytes = row_dim * 2;
    out_bf16_bytes.clear();
    out_bf16_bytes.reserve(tokens * row_bytes);
    let mut acc = vec![0.0f32; row_dim];
    let inv_rows = 1.0 / rows_per_token as f32;

    for step in 0..tokens {
        let pos = start_pos + step;
        let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
        let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
        let t2 = history[pos];
        acc.fill(0.0);

        for r in 0..rows_per_token {
            let row_id = ple_row_id(t0, t1, t2, r, num_entries);
            let offset = row_id * row_bytes;
            let row_slice = &table_bytes[offset..offset + row_bytes];
            for (dst, chunk) in acc.iter_mut().zip(row_slice.chunks_exact(2)) {
                *dst += bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        for &val in &acc {
            out_bf16_bytes.extend_from_slice(&f32_to_bf16(val * inv_rows).to_le_bytes());
        }
    }
}

/// Gathers and averages `rows_per_token` rows directly from a memory-mapped
/// FP8 E4M3fn PLE table (with optional block-128 FP32 `scale_inv`) into
/// `out_bf16_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn gather_ple_rows_fp8(
    table_bytes: &[u8],
    scale_inv_bytes: Option<&[u8]>,
    row_dim: usize,
    num_entries: u64,
    rows_per_token: u32,
    history: &[u32],
    start_pos: usize,
    tokens: usize,
    out_bf16_bytes: &mut Vec<u8>,
) {
    let scale_cols = row_dim.div_ceil(128);
    out_bf16_bytes.clear();
    out_bf16_bytes.reserve(tokens * row_dim * 2);
    let mut acc = vec![0.0f32; row_dim];
    let inv_rows = 1.0 / rows_per_token as f32;

    for step in 0..tokens {
        let pos = start_pos + step;
        let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
        let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
        let t2 = history[pos];
        acc.fill(0.0);

        for r in 0..rows_per_token {
            let row_id = ple_row_id(t0, t1, t2, r, num_entries);
            let offset = row_id * row_dim;
            let row_slice = &table_bytes[offset..offset + row_dim];
            let sr = row_id / 128;
            for (c, (dst, &byte)) in acc.iter_mut().zip(row_slice.iter()).enumerate() {
                let scale = match scale_inv_bytes {
                    Some(sb) => {
                        let idx = (sr * scale_cols + (c / 128)) * 4;
                        f32::from_le_bytes([sb[idx], sb[idx + 1], sb[idx + 2], sb[idx + 3]])
                    }
                    None => 1.0,
                };
                *dst += fp8_e4m3fn_to_f32(byte) * scale;
            }
        }
        for &val in &acc {
            out_bf16_bytes.extend_from_slice(&f32_to_bf16(val * inv_rows).to_le_bytes());
        }
    }
}

/// Appends one token's gathered PLE BF16 row (from BF16 or FP8 mmap table) into `out_bf16_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn append_ple_row_for_token(
    table_bytes: &[u8],
    scale_inv_bytes: Option<&[u8]>,
    is_fp8: bool,
    row_dim: usize,
    num_entries: u64,
    rows_per_token: u32,
    history: &[u32],
    pos: usize,
    out_bf16_bytes: &mut Vec<u8>,
) {
    let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
    let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
    let t2 = history[pos];
    let mut acc = vec![0.0f32; row_dim];
    let inv_rows = 1.0 / rows_per_token as f32;

    if is_fp8 {
        let scale_cols = row_dim.div_ceil(128);
        for r in 0..rows_per_token {
            let row_id = ple_row_id(t0, t1, t2, r, num_entries);
            let offset = row_id * row_dim;
            let row_slice = &table_bytes[offset..offset + row_dim];
            let sr = row_id / 128;
            for (c, (dst, &byte)) in acc.iter_mut().zip(row_slice.iter()).enumerate() {
                let scale = match scale_inv_bytes {
                    Some(sb) => {
                        let idx = (sr * scale_cols + (c / 128)) * 4;
                        f32::from_le_bytes([sb[idx], sb[idx + 1], sb[idx + 2], sb[idx + 3]])
                    }
                    None => 1.0,
                };
                *dst += fp8_e4m3fn_to_f32(byte) * scale;
            }
        }
    } else {
        let row_bytes = row_dim * 2;
        for r in 0..rows_per_token {
            let row_id = ple_row_id(t0, t1, t2, r, num_entries);
            let offset = row_id * row_bytes;
            let row_slice = &table_bytes[offset..offset + row_bytes];
            for (dst, chunk) in acc.iter_mut().zip(row_slice.chunks_exact(2)) {
                *dst += bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
    }
    for &val in &acc {
        out_bf16_bytes.extend_from_slice(&f32_to_bf16(val * inv_rows).to_le_bytes());
    }
}

/// Zero-copy mmap descriptor for official HuggingFace sharded Qwen4 PLE n-gram
/// embeddings (`layers.{i}.ple.ple_embedding.ngram_embedding.shard_0..N-1.weight`, F17).
#[derive(Clone, Debug)]
pub struct OfficialPleLookup {
    shard_names: Vec<String>,
    shard_row_starts: Vec<u64>,
    total_rows: u64,
    head_dim: usize,
    fp8_to_bf16: Option<Box<[u16; 256]>>,
    layer_multipliers: Vec<i64>,
    head_offsets: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    pub(crate) ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    preloaded: bool,
}

pub(crate) struct GpuOfficialPle {
    mappings: Vec<ReadOnlyHostMapping>,
    metadata: Region,
    lookup: Region,
    heads: u32,
    eos: u32,
}

impl GpuOfficialPle {
    pub(crate) fn pinned_bytes(&self) -> usize {
        self.mappings.iter().map(ReadOnlyHostMapping::bytes).sum()
    }

    pub(crate) unsafe fn gather_tree(
        &self,
        ops: &KernelOps,
        stream: &ion_hal::Stream,
        tree: [DevicePtr; 2],
        out: DevicePtr,
        prefix: &[u32],
    ) -> Result<()> {
        let mut tail = prefix.iter().rev().copied();
        let previous = tail.next().unwrap_or(self.eos);
        let older = tail.next().unwrap_or(self.eos);
        unsafe {
            ops.ple_gather_official_tree(
                stream,
                [self.metadata.device_ptr(), self.lookup.device_ptr()],
                tree,
                out,
                u64::from(previous) | (u64::from(older) << 32),
                self.heads,
            )?;
        }
        Ok(())
    }
}

impl OfficialPleLookup {
    pub(crate) unsafe fn pin_for_tree(&self, model: &Model) -> Option<GpuOfficialPle> {
        let lookup = self.fp8_to_bf16.as_ref()?;
        let heads = self.heads_per_ngram.checked_mul(2)?;
        if self.ngram_size != 3 || self.head_dim % 4 != 0 || heads != self.head_offsets.len() {
            return None;
        }
        let shards = self
            .shard_names
            .iter()
            .map(|name| {
                let (info, bytes) = model.weights.tensor(name)?;
                (info.dtype == Dtype::F8E4M3 && info.shape[1] == self.head_dim as u64)
                    .then_some(bytes)
            })
            .collect::<Option<Vec<_>>>()?;
        let bytes = usize::try_from(self.total_rows)
            .ok()?
            .checked_mul(self.head_dim)?;
        let reserve = (8u64 << 30).max(ion_hal::host_memory_bytes()? / 8);
        if ion_hal::available_host_memory_bytes()? < (bytes as u64).checked_add(reserve)?
            || shards.iter().map(|shard| shard.len()).sum::<usize>() != bytes
        {
            return None;
        }
        let mut ordered: Vec<_> = shards.iter().copied().enumerate().collect();
        ordered.sort_unstable_by_key(|(_, shard)| shard.as_ptr().addr());
        let mut mappings = Vec::new();
        let mut addresses = vec![0; shards.len()];
        let mut first = 0;
        while first < ordered.len() {
            let ptr = ordered[first].1.as_ptr();
            let mut len = ordered[first].1.len();
            let mut next = first + 1;
            while let Some((_, shard)) = ordered.get(next)
                && shard.as_ptr().addr() == ptr.addr() + len
            {
                len += shard.len();
                next += 1;
            }
            let mapping = unsafe { ReadOnlyHostMapping::new(ptr, len).ok()? };
            for &(index, shard) in &ordered[first..next] {
                addresses[index] = mapping
                    .device_ptr()
                    .offset(shard.as_ptr().addr() - ptr.addr())
                    .0;
            }
            mappings.push(mapping);
            first = next;
        }

        let metadata_bytes: Vec<_> = self
            .layer_multipliers
            .iter()
            .copied()
            .chain([
                self.heads_per_ngram as i64,
                i64::from(self.eos_token_id),
                self.head_dim as i64,
                self.total_rows as i64,
                shards.len() as i64,
            ])
            .chain(self.head_offsets.iter().copied())
            .chain(
                self.head_vocab_sizes
                    .iter()
                    .take(heads)
                    .map(|&size| size.max(1)),
            )
            .chain(self.shard_row_starts.iter().map(|&start| start as i64))
            .chain(addresses.into_iter().map(|address| address as i64))
            .flat_map(i64::to_le_bytes)
            .collect();
        let lookup_bytes: Vec<_> = lookup
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut arena =
            DiscreteVramArena::new(metadata_bytes.len().next_multiple_of(256) + lookup_bytes.len())
                .ok()?;
        let metadata = arena.reserve(metadata_bytes.len(), 256).ok()?;
        let lookup = arena.reserve(lookup_bytes.len(), 256).ok()?;
        metadata.write_from_host(&metadata_bytes).ok()?;
        lookup.write_from_host(&lookup_bytes).ok()?;
        Some(GpuOfficialPle {
            mappings,
            metadata,
            lookup,
            heads: heads as u32,
            eos: self.eos_token_id,
        })
    }

    /// Discovers official sharded PLE metadata under `{prefix}layers.{layer}.ple.ple_embedding.*`.
    /// Returns `Ok(None)` when the checkpoint uses the legacy single-tensor `engram.table.weight`.
    pub fn discover(
        model: &Model,
        prefix: &str,
        layer: u32,
        eos_token_id: u32,
    ) -> Result<Option<Self>> {
        let base = format!("{prefix}layers.{layer}.ple.ple_embedding");
        let shard0 = format!("{base}.ngram_embedding.shard_0.weight");
        if !model.weights.contains(&shard0) {
            return Ok(None);
        }

        let mut shard_names = Vec::new();
        let mut shard_row_starts = Vec::new();
        let mut total_rows = 0u64;
        let mut head_dim = 0usize;
        let mut is_fp8 = false;
        let mut idx = 0usize;
        loop {
            let name = format!("{base}.ngram_embedding.shard_{idx}.weight");
            let Some((info, _)) = model.weights.tensor(&name) else {
                break;
            };
            if info.shape.len() != 2 {
                return Err(EngineError::InvalidWeight {
                    name,
                    detail: format!("expected 2D PLE shard, got shape {:?}", info.shape),
                });
            }
            if idx == 0 {
                head_dim = info.shape[1] as usize;
                is_fp8 = info.dtype == Dtype::F8E4M3;
            }
            shard_row_starts.push(total_rows);
            total_rows += info.shape[0];
            shard_names.push(name);
            idx += 1;
        }

        let weight_scale = if let Some((s_info, s_bytes)) = model
            .weights
            .tensor(&format!("{base}.ngram_embedding.weight_scale"))
        {
            match s_info.dtype {
                Dtype::Bf16 if s_bytes.len() >= 2 => {
                    bf16_to_f32(u16::from_le_bytes([s_bytes[0], s_bytes[1]]))
                }
                Dtype::F32 if s_bytes.len() >= 4 => {
                    f32::from_le_bytes([s_bytes[0], s_bytes[1], s_bytes[2], s_bytes[3]])
                }
                _ => 1.0,
            }
        } else {
            1.0
        };

        let layer_multipliers = read_i64_tensor(model, &format!("{base}.layer_multipliers"))?;
        let head_offsets = read_i64_tensor(model, &format!("{base}.ngram_heads_offsets"))?;
        let head_vocab_sizes = read_i64_tensor(model, &format!("{base}.ngram_heads_vocab_sizes"))?;
        let ngram_size = layer_multipliers.len();
        let total_heads = head_offsets.len().min(head_vocab_sizes.len());
        let n_groups = ngram_size.saturating_sub(1).max(1);
        let heads_per_ngram = total_heads / n_groups;
        if ngram_size < 2 || heads_per_ngram == 0 || head_dim == 0 {
            return Err(EngineError::InvalidWeight {
                name: shard0,
                detail: "invalid official PLE head layout".to_owned(),
            });
        }

        Ok(Some(Self {
            shard_names,
            shard_row_starts,
            total_rows,
            head_dim,
            // Every host PLE lookup uses the same checkpoint scale. Cache the
            // exact BF16 result for each FP8 code before accepting requests.
            fp8_to_bf16: is_fp8.then(|| {
                Box::new(std::array::from_fn(|code| {
                    f32_to_bf16(fp8_e4m3fn_to_f32(code as u8) * weight_scale)
                }))
            }),
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            preloaded: false,
        }))
    }

    pub(crate) fn set_preloaded(&mut self, preloaded: bool) {
        self.preloaded = preloaded;
    }

    pub fn embed_dim(&self) -> usize {
        self.head_offsets.len() * self.head_dim
    }

    /// Gathers one token's official hashed n-gram PLE vector (`[embed_dim]` BF16) directly
    /// from mmap'd shard files with zero VRAM allocation (matching `Qwen4MoeTextNGramEmbedding`).
    pub fn append_row_for_token(
        &self,
        model: &Model,
        history: &[u32],
        pos: usize,
        out_bf16_bytes: &mut Vec<u8>,
    ) {
        self.visit_token_rows(history, pos, |row_id| {
            self.copy_shard_row(model, row_id, out_bf16_bytes);
        });
    }

    /// Batched zero-HashMap-per-head tree PLE gather: resolves shard slices once,
    /// prefetches all mapped pages in one OS advisory call on Windows, and expands
    /// all `tree_tokens.len()` rows into `out_bf16_bytes` in a single allocation.
    pub(crate) fn append_tree_rows(
        &self,
        model: &Model,
        prefix: &[u32],
        tree_tokens: &[u32],
        tree_parents: &[i32],
        out_bf16_bytes: &mut Vec<u8>,
    ) {
        let Some(shards) = self
            .shard_names
            .iter()
            .map(|name| model.weights.tensor(name).map(|(_, bytes)| bytes))
            .collect::<Option<Vec<_>>>()
        else {
            let mut suffix = Vec::with_capacity(self.ngram_size);
            for node in 0..tree_tokens.len() {
                fill_tree_suffix(
                    prefix,
                    tree_tokens,
                    tree_parents,
                    node,
                    self.ngram_size,
                    &mut suffix,
                );
                self.append_row_for_token(model, &suffix, suffix.len() - 1, out_bf16_bytes);
            }
            return;
        };

        let n = tree_tokens.len();
        let heads = self.heads_per_ngram * (self.ngram_size - 1);
        let elem_bytes = if self.fp8_to_bf16.is_some() { 1 } else { 2 };
        let src_row_bytes = self.head_dim * elem_bytes;
        let dst_row_bytes = self.head_dim * 2;
        let mut rows: Vec<&[u8]> = Vec::with_capacity(n * heads);
        let mut suffix = Vec::with_capacity(self.ngram_size);
        for node in 0..n {
            fill_tree_suffix(
                prefix,
                tree_tokens,
                tree_parents,
                node,
                self.ngram_size,
                &mut suffix,
            );
            self.visit_token_rows(&suffix, suffix.len() - 1, |row_id| {
                let (shard, local_row) = self.locate_shard_row(row_id);
                let offset = local_row * src_row_bytes;
                let row = &shards[shard][offset..offset + src_row_bytes];
                rows.push(row);
            });
        }
        #[cfg(windows)]
        if !self.preloaded {
            ion_hal::prefetch_readonly_rows(&rows);
        }

        let first_byte = out_bf16_bytes.len();
        out_bf16_bytes.resize(first_byte + rows.len() * dst_row_bytes, 0);
        if let Some(values) = &self.fp8_to_bf16 {
            for (i, (dst, row)) in out_bf16_bytes[first_byte..]
                .chunks_exact_mut(dst_row_bytes)
                .zip(&rows)
                .enumerate()
            {
                if let Some(ahead) = rows.get(i + 8) {
                    prefetch_row_lines(ahead);
                }
                expand_fp8_ple_row(values, row, dst);
            }
        } else {
            for (dst, row) in out_bf16_bytes[first_byte..]
                .chunks_exact_mut(dst_row_bytes)
                .zip(&rows)
            {
                dst.copy_from_slice(row);
            }
        }
    }

    pub(crate) fn append_prefill_rows(
        &self,
        model: &Model,
        history: &[u32],
        start: usize,
        count: usize,
        out_bf16_bytes: &mut Vec<u8>,
    ) {
        if count >= 32
            && let Some(values) = &self.fp8_to_bf16
            && let Some(shards) = self
                .shard_names
                .iter()
                .map(|name| model.weights.tensor(name).map(|(_, bytes)| bytes))
                .collect::<Option<Vec<_>>>()
        {
            const READ_TOKENS: usize = 512;
            let heads = self.heads_per_ngram * (self.ngram_size - 1);
            let mut rows = Vec::with_capacity(count.min(READ_TOKENS) * heads);
            let end = start + count;
            let workers = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
            for first in (start..end).step_by(READ_TOKENS) {
                rows.clear();
                for pos in first..(first + READ_TOKENS).min(end) {
                    self.visit_token_rows(history, pos, |row_id| {
                        let (shard, local_row) = self.locate_shard_row(row_id);
                        let offset = local_row * self.head_dim;
                        rows.push(&shards[shard][offset..offset + self.head_dim]);
                    });
                }
                #[cfg(windows)]
                if !self.preloaded {
                    ion_hal::prefetch_readonly_rows(&rows);
                }
                let first_byte = out_bf16_bytes.len();
                let row_bytes = self.head_dim * 2;
                out_bf16_bytes.resize(first_byte + rows.len() * row_bytes, 0);
                let out_slice = &mut out_bf16_bytes[first_byte..];
                if rows.len() >= 1024 && workers > 1 {
                    let rows_per_worker = rows.len().div_ceil(workers);
                    std::thread::scope(|scope| {
                        for (dst_chunk, src_chunk) in out_slice
                            .chunks_mut(rows_per_worker * row_bytes)
                            .zip(rows.chunks(rows_per_worker))
                        {
                            scope.spawn(move || {
                                for (i, (dst, row)) in dst_chunk
                                    .chunks_exact_mut(row_bytes)
                                    .zip(src_chunk)
                                    .enumerate()
                                {
                                    if let Some(ahead) = src_chunk.get(i + 8) {
                                        prefetch_row_lines(ahead);
                                    }
                                    expand_fp8_ple_row(values, row, dst);
                                }
                            });
                        }
                    });
                } else {
                    for (i, (dst, row)) in
                        out_slice.chunks_exact_mut(row_bytes).zip(&rows).enumerate()
                    {
                        if let Some(ahead) = rows.get(i + 8) {
                            prefetch_row_lines(ahead);
                        }
                        expand_fp8_ple_row(values, row, dst);
                    }
                }
            }
            return;
        }

        for pos in start..start + count {
            self.append_row_for_token(model, history, pos, out_bf16_bytes);
        }
    }

    fn visit_token_rows(&self, history: &[u32], pos: usize, mut visit: impl FnMut(u64)) {
        let mut mixed = i64::from(history[pos]).wrapping_mul(self.layer_multipliers[0]);
        let mut hit_eos = false;
        for (shift, &multiplier) in self.layer_multipliers.iter().enumerate().skip(1) {
            let token = if hit_eos || pos < shift {
                self.eos_token_id
            } else {
                let prev = history[pos - shift];
                hit_eos = prev == self.eos_token_id;
                prev
            };
            // Each wider n-gram extends the preceding hash by one token.
            mixed ^= i64::from(token).wrapping_mul(multiplier);

            let start_head = (shift - 1) * self.heads_per_ngram;
            let end_head = start_head + self.heads_per_ngram;
            for head in start_head..end_head {
                let vocab = self.head_vocab_sizes[head].max(1);
                let row_id = (mixed.rem_euclid(vocab) + self.head_offsets[head]) as u64;
                let clamped = row_id.min(self.total_rows.saturating_sub(1));
                visit(clamped);
            }
        }
    }

    fn locate_shard_row(&self, row_id: u64) -> (usize, usize) {
        let shard_idx = self
            .shard_row_starts
            .partition_point(|&start| start <= row_id)
            .saturating_sub(1);
        let local_row = (row_id - self.shard_row_starts[shard_idx]) as usize;
        (shard_idx, local_row)
    }

    fn copy_shard_row(&self, model: &Model, row_id: u64, out_bf16_bytes: &mut Vec<u8>) {
        let (shard_idx, local_row) = self.locate_shard_row(row_id);
        let Some((_, bytes)) = model.weights.tensor(&self.shard_names[shard_idx]) else {
            out_bf16_bytes.resize(out_bf16_bytes.len() + self.head_dim * 2, 0);
            return;
        };
        if let Some(values) = &self.fp8_to_bf16 {
            let off = local_row * self.head_dim;
            let row = &bytes[off..off + self.head_dim];
            let start = out_bf16_bytes.len();
            out_bf16_bytes.resize(start + self.head_dim * 2, 0);
            expand_fp8_ple_row(values, row, &mut out_bf16_bytes[start..]);
        } else {
            let row_bytes = self.head_dim * 2;
            let off = local_row * row_bytes;
            out_bf16_bytes.extend_from_slice(&bytes[off..off + row_bytes]);
        }
    }
}

fn fill_tree_suffix(
    prefix: &[u32],
    tree_tokens: &[u32],
    tree_parents: &[i32],
    node: usize,
    max_len: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let mut cur = node as i32;
    while cur >= 0 && out.len() < max_len {
        let u = cur as usize;
        out.push(tree_tokens[u]);
        cur = tree_parents[u];
    }
    let rem = max_len.saturating_sub(out.len());
    if rem > 0 && !prefix.is_empty() {
        let take = rem.min(prefix.len());
        let start = prefix.len() - take;
        for &tok in prefix[start..].iter().rev() {
            out.push(tok);
        }
    }
    out.reverse();
}

#[inline(always)]
fn prefetch_row_lines(row: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let ptr = row.as_ptr().cast::<i8>();
        let mut off = 0usize;
        while off < row.len() {
            _mm_prefetch(ptr.add(off), _MM_HINT_T0);
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = row;
}

fn expand_fp8_ple_row(values: &[u16; 256], row: &[u8], output: &mut [u8]) {
    for (dst, &code) in output.chunks_exact_mut(2).zip(row) {
        dst.copy_from_slice(&values[code as usize].to_le_bytes());
    }
}

fn read_i64_tensor(model: &Model, name: &str) -> Result<Vec<i64>> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    match info.dtype {
        Dtype::I64 => Ok(bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        Dtype::I32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| i64::from(i32::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        ref other => Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected I64 or I32 PLE buffer, got {other:?}"),
        }),
    }
}
