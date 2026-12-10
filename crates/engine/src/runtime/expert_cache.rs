//! Tiered VRAM + pinned-host MoE expert slot cache (M3).
//!
//! Holds `resident_slots` fixed-size expert slots in VRAM backed by
//! frequency + LRU eviction, prefetches missed experts on a dedicated copy
//! stream overlapped with the shared expert, and falls back to zero-copy
//! mapped pinned-host reads when the slot pool is thrashing.

use std::collections::HashMap;

use ion_hal::{
    DevicePtr, DiscreteVramArena, Event, LaunchConfig, MemoryBackend, Module, Region, Stream,
    TieredHostOffload,
};

use crate::error::Result;

pub(crate) const ALIGN: usize = 256;
/// Maximum `topk_ids` entries logged per layer for deferred end-of-step promotion
/// (`64` tokens x `8` active experts = `512` IDs = `2 KiB/layer`).
const MAX_LOGGED_IDS_PER_LAYER: usize = 512;
/// Caps async HtoD promotions per decode step so a cold burst cannot stall the next token.
const MAX_PROMOTIONS_PER_STEP: usize = 32;
/// Caps bulk async HtoD promotions from a prefill routing histogram so decode starts hot.
const MAX_PREFILL_PROMOTIONS: usize = 256;
/// Per-slot pinned staging buffer for async device pointer-table updates (F22).
/// One update contains the device address and the new 64-bit pointer.
const TABLE_STAGE_BYTES: usize = 64 * 1024;
const UPDATE_BYTES: usize = 2 * size_of::<u64>();
const MAX_ENTRY_BYTES: usize = 6 * UPDATE_BYTES;
const MAX_REPLACEMENT_BYTES: usize = 2 * MAX_ENTRY_BYTES;

/// Telemetry reported by `ion bench` for tiered expert caching.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertCacheStats {
    pub resident_slots: u64,
    pub total_experts: u64,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub zero_copy_fallbacks: u64,
    pub pcie_bytes: u64,
    pub vram_expert_bytes: u64,
}

impl ExpertCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Authoritative pinned-host backing regions for one routed expert.
pub struct ColdExpert {
    pub gu_data: Region,
    pub gu_scales: Option<Region>,
    pub gu_meta: Option<Region>,
    pub down_data: Region,
    pub down_scales: Option<Region>,
    pub down_meta: Option<Region>,
}

impl ColdExpert {
    pub fn total_bytes(&self) -> u64 {
        let opt = |r: &Option<Region>| r.as_ref().map_or(0, |reg| reg.bytes() as u64);
        self.gu_data.bytes() as u64
            + opt(&self.gu_scales)
            + opt(&self.gu_meta)
            + self.down_data.bytes() as u64
            + opt(&self.down_scales)
            + opt(&self.down_meta)
    }
}

/// Per-layer mutable GPU pointer tables that `TieredExpertCache` updates on
/// slot promotion or eviction.
pub struct LayerExpertTables {
    pub gu_data_ptrs: Region,
    pub gu_scale_ptrs: Option<Region>,
    pub gu_meta_ptrs: Option<Region>,
    pub down_data_ptrs: Region,
    pub down_scale_ptrs: Option<Region>,
    pub down_meta_ptrs: Option<Region>,
}

struct VramSlot {
    shape_group: usize,
    gu_data: Region,
    gu_scales: Option<Region>,
    gu_meta: Option<Region>,
    down_data: Region,
    down_scales: Option<Region>,
    down_meta: Option<Region>,
    occupant: Option<(usize, usize)>,
    frequency: u64,
    last_step: u64,
}

struct TableStager {
    scatter: Module,
    _arena: TieredHostOffload,
    bufs: [Region; 2],
    done: [Event; 2],
    in_flight: [bool; 2],
    active: usize,
    cursor: usize,
    cap: usize,
}

impl TableStager {
    /// Allocates two pinned staging buffers each sized to hold a full layer's
    /// worst-case promotions (evicted and replacement pointers for six tables)
    /// so a single `start_prefetch` batch never overflows or stalls mid-batch (F22).
    fn new(max_experts_per_layer: usize) -> Result<Self> {
        let cap = (max_experts_per_layer.max(1) * MAX_REPLACEMENT_BYTES)
            .max(TABLE_STAGE_BYTES)
            .div_ceil(ALIGN)
            * ALIGN;
        // SAFETY: the build embeds the complete nvcc-compiled fatbin in this binary.
        let scatter = unsafe { Module::load_binary(ion_kernels::image("pointer_table")?)? };
        let mut arena = TieredHostOffload::new(2 * cap + 4 * ALIGN)?;
        let bufs = [arena.reserve(cap, ALIGN)?, arena.reserve(cap, ALIGN)?];
        let done = [Event::new_sync_only()?, Event::new_sync_only()?];
        Ok(Self {
            scatter,
            _arena: arena,
            bufs,
            done,
            in_flight: [false, false],
            active: 0,
            cursor: 0,
            cap,
        })
    }

    fn remaining(&self) -> usize {
        self.cap.saturating_sub(self.cursor)
    }

    fn used_bytes(&self) -> usize {
        self._arena.used_bytes()
    }

    fn reset(&mut self) {
        self.in_flight = [false, false];
        self.cursor = 0;
    }

    fn rotate(&mut self) -> Result<()> {
        debug_assert_eq!(self.cursor, 0);
        let next = self.active ^ 1;
        if self.in_flight[next] {
            self.done[next].synchronize()?;
            self.in_flight[next] = false;
        }
        self.active = next;
        Ok(())
    }

    fn finish_batch(&mut self, stream: &Stream) -> Result<()> {
        if self.cursor == 0 {
            return Ok(());
        }
        let mut count = (self.cursor / UPDATE_BYTES) as u32;
        let mut pairs = self.bufs[self.active].device_ptr().0;
        let mut args = [(&raw mut pairs).cast(), (&raw mut count).cast()];
        let launch = LaunchConfig {
            grid: [count.div_ceil(128), 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: pinned pairs and their target tables outlive the stream. Within a
        // batch, distinct victims and distinct non-resident candidates address disjoint cells.
        unsafe {
            self.scatter
                .function(c"ion_scatter_pointer_table")?
                .launch(stream, launch, &mut args)?;
        }
        self.done[self.active].record(stream)?;
        self.in_flight[self.active] = true;
        self.cursor = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_entry(
        &mut self,
        table: &LayerExpertTables,
        exp_id: usize,
        gu_data: DevicePtr,
        gu_scale: Option<DevicePtr>,
        gu_meta: Option<DevicePtr>,
        down_data: DevicePtr,
        down_scale: Option<DevicePtr>,
        down_meta: Option<DevicePtr>,
    ) -> Result<()> {
        let entries = [
            Some((&table.gu_data_ptrs, gu_data)),
            table.gu_scale_ptrs.as_ref().zip(gu_scale),
            table.gu_meta_ptrs.as_ref().zip(gu_meta),
            Some((&table.down_data_ptrs, down_data)),
            table.down_scale_ptrs.as_ref().zip(down_scale),
            table.down_meta_ptrs.as_ref().zip(down_meta),
        ];
        let mut pairs = [0u8; MAX_ENTRY_BYTES];
        let mut used = 0;
        for (table, ptr) in entries.into_iter().flatten() {
            let address = table.subregion(exp_id * 8, 8)?.device_ptr().0;
            pairs[used..used + 8].copy_from_slice(&address.to_ne_bytes());
            pairs[used + 8..used + UPDATE_BYTES].copy_from_slice(&ptr.0.to_ne_bytes());
            used += UPDATE_BYTES;
        }
        let dst = self.bufs[self.active].subregion(self.cursor, used)?;
        // SAFETY: rotate waited for any previous scatter using this pinned buffer.
        unsafe {
            dst.write_host_mapped(&pairs[..used])?;
        }
        self.cursor += used;
        Ok(())
    }
}

/// Fixed-size VRAM slot pool for routed experts across all MoE layers.
///
/// Supports zero-sync CUDA-Graphed decode: each layer asynchronously logs its
/// routed `topk_ids` to pinned host memory (`record_layer_route_async`), reads
/// resident experts from VRAM and rare cold misses via PCIe zero-copy without
/// stalling the GPU, then runs one deferred promotion pass after the step's
/// end-of-token sync (`process_logged_step`).
pub struct TieredExpertCache {
    _vram_arena: DiscreteVramArena,
    stager: TableStager,
    route_log_arena: TieredHostOffload,
    route_log: Region,
    route_stride_bytes: usize,
    prefill_hist: Region,
    prefill_hist_stride_bytes: usize,
    prefill_hist_active: bool,
    slots: Vec<VramSlot>,
    layer_shape_group: Vec<usize>,
    shape_groups: usize,
    /// `(layer_idx, expert_id) -> ColdExpert` in pinned mapped host memory.
    cold: Vec<Vec<ColdExpert>>,
    /// Per-`(layer, expert)` miss count used for 2-hit admission filtering once warm.
    cold_seen: Vec<Vec<u16>>,
    /// Per-layer device pointer tables updated when an expert moves between VRAM and host.
    tables: Vec<LayerExpertTables>,
    /// Fast lookup of which VRAM slot currently holds `(layer_idx, expert_id)`.
    resident_map: HashMap<(usize, usize), usize>,
    copy_stream: Stream,
    /// Staging-buffer completion event for the most recently published pointer batch.
    prefetch_ready: Option<usize>,
    compute_done: Event,
    has_compute_done: bool,
    step_counter: u64,
    stats: ExpertCacheStats,
}

impl Drop for TieredExpertCache {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
    }
}

impl TieredExpertCache {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        resident_slots: usize,
        cold: Vec<Vec<ColdExpert>>,
        tables: Vec<LayerExpertTables>,
        layer_shapes: &[[usize; 6]],
    ) -> Result<Self> {
        let total_experts: usize = cold.iter().map(Vec::len).sum();
        let max_experts_per_layer = cold.iter().map(Vec::len).max().unwrap_or(1);
        let num_layers = cold.len().max(1);
        let prefill_hist_stride_bytes = (max_experts_per_layer * 4).div_ceil(ALIGN) * ALIGN;
        let prefill_hist_bytes = num_layers * prefill_hist_stride_bytes;

        let mut groups = Vec::new();
        let layer_shape_group: Vec<_> = layer_shapes
            .iter()
            .map(|shape| {
                if let Some(group) = groups.iter().position(|s| s == shape) {
                    group
                } else {
                    groups.push(*shape);
                    groups.len() - 1
                }
            })
            .collect();
        let initial_slots: Vec<_> = (0..max_experts_per_layer)
            .flat_map(|expert| {
                cold.iter().enumerate().filter_map(move |(layer, experts)| {
                    (expert < experts.len()).then_some((layer, expert))
                })
            })
            .take(resident_slots)
            .collect();
        let slot_bytes: usize = initial_slots
            .iter()
            .map(|&(layer, _)| {
                layer_shapes[layer]
                    .iter()
                    .map(|n| n.div_ceil(ALIGN) * ALIGN)
                    .sum::<usize>()
            })
            .sum();
        let arena_cap = (slot_bytes + prefill_hist_bytes + 12 * ALIGN).max(ALIGN);
        let mut arena = DiscreteVramArena::new(arena_cap)?;
        let prefill_hist = arena.reserve(prefill_hist_bytes, ALIGN)?;
        let mut slots = Vec::with_capacity(resident_slots);
        for &(layer, _) in &initial_slots {
            let [
                gu_data_bytes,
                gu_scale_bytes,
                gu_meta_bytes,
                down_data_bytes,
                down_scale_bytes,
                down_meta_bytes,
            ] = layer_shapes[layer];
            slots.push(VramSlot {
                shape_group: layer_shape_group[layer],
                gu_data: arena.reserve(gu_data_bytes.max(ALIGN), ALIGN)?,
                gu_scales: if gu_scale_bytes > 0 {
                    Some(arena.reserve(gu_scale_bytes.max(ALIGN), ALIGN)?)
                } else {
                    None
                },
                gu_meta: if gu_meta_bytes > 0 {
                    Some(arena.reserve(gu_meta_bytes.max(ALIGN), ALIGN)?)
                } else {
                    None
                },
                down_data: arena.reserve(down_data_bytes.max(ALIGN), ALIGN)?,
                down_scales: if down_scale_bytes > 0 {
                    Some(arena.reserve(down_scale_bytes.max(ALIGN), ALIGN)?)
                } else {
                    None
                },
                down_meta: if down_meta_bytes > 0 {
                    Some(arena.reserve(down_meta_bytes.max(ALIGN), ALIGN)?)
                } else {
                    None
                },
                occupant: None,
                frequency: 0,
                last_step: 0,
            });
        }

        let copy_stream = Stream::new()?;
        let stager = TableStager::new(max_experts_per_layer.max(MAX_PREFILL_PROMOTIONS))?;
        let route_stride_bytes = (MAX_LOGGED_IDS_PER_LAYER * 4).div_ceil(ALIGN) * ALIGN;
        let route_bytes = num_layers * route_stride_bytes;
        let mut route_log_arena = TieredHostOffload::new(route_bytes + 4 * ALIGN)?;
        let route_log = route_log_arena.reserve(route_bytes, ALIGN)?;
        let cold_seen: Vec<Vec<u16>> = cold.iter().map(|layer| vec![0u16; layer.len()]).collect();

        let mut cache = Self {
            _vram_arena: arena,
            stager,
            route_log_arena,
            route_log,
            route_stride_bytes,
            prefill_hist,
            prefill_hist_stride_bytes,
            prefill_hist_active: false,
            slots,
            layer_shape_group,
            shape_groups: groups.len(),
            cold,
            cold_seen,
            tables,
            resident_map: HashMap::with_capacity(resident_slots),
            copy_stream,
            prefetch_ready: None,
            compute_done: Event::new_sync_only()?,
            has_compute_done: false,
            step_counter: 0,
            stats: ExpertCacheStats {
                resident_slots: resident_slots as u64,
                total_experts: total_experts as u64,
                ..Default::default()
            },
        };

        // Pre-warm slots round-robin across all layers so every layer starts evenly populated.
        for (slot_idx, (layer_idx, exp_id)) in initial_slots.into_iter().enumerate() {
            if cache.stager.remaining() < MAX_ENTRY_BYTES {
                cache.stager.finish_batch(&cache.copy_stream)?;
                cache.stager.rotate()?;
            }
            cache.install_in_slot(slot_idx, layer_idx, exp_id, true)?;
        }
        cache.stager.finish_batch(&cache.copy_stream)?;
        cache.copy_stream.synchronize()?;
        cache.stager.reset();
        Ok(cache)
    }

    pub fn vram_used_bytes(&self) -> usize {
        self._vram_arena.used_bytes()
    }

    pub fn host_pinned_bytes(&self) -> usize {
        self.stager.used_bytes() + self.route_log_arena.used_bytes()
    }

    pub fn stats(&self) -> ExpertCacheStats {
        self.stats
    }

    pub fn max_logged_ids_per_layer(&self) -> usize {
        MAX_LOGGED_IDS_PER_LAYER
    }

    pub fn reset_stats(&mut self) {
        self.stats = ExpertCacheStats {
            resident_slots: self.slots.len() as u64,
            total_experts: self.stats.total_experts,
            ..Default::default()
        };
    }

    fn publish_table_updates(&mut self) -> Result<()> {
        if self.stager.cursor != 0 {
            self.stager.finish_batch(&self.copy_stream)?;
            self.prefetch_ready = Some(self.stager.active);
        }
        Ok(())
    }

    /// Makes `compute_stream` wait on any async expert promotions queued after the
    /// previous step before reading pointer tables or VRAM slots.
    pub fn wait_pending_prefetch(&mut self, compute_stream: &Stream) -> Result<()> {
        // A failed promotion may have already staged a completed install or eviction.
        self.publish_table_updates()?;
        if let Some(ready) = self.prefetch_ready {
            compute_stream.wait_event(&self.stager.done[ready])?;
            self.prefetch_ready = None;
        }
        Ok(())
    }

    /// Zeroes the GPU prefill routing histogram on the first tiled prefill chunk
    /// since the last flush so multi-chunk prefills accumulate exact expert counts.
    pub fn prepare_prefill_hist(&mut self, stream: &Stream) -> Result<()> {
        if !self.prefill_hist_active {
            self.prefill_hist.zero_async(stream)?;
            self.prefill_hist_active = true;
        }
        Ok(())
    }

    pub fn has_prefill_hist(&self) -> bool {
        self.prefill_hist_active
    }

    pub fn clear_prefill_hist(&mut self) {
        self.prefill_hist_active = false;
    }

    /// Returns the GPU histogram slice `uint32_t[num_experts]` for `layer_idx` when
    /// a tiled prefill histogram is active.
    pub fn prefill_hist_layer_ptr(&self, layer_idx: usize) -> Option<DevicePtr> {
        if self.prefill_hist_active && layer_idx < self.cold.len() {
            Some(
                self.prefill_hist
                    .device_ptr()
                    .offset(layer_idx * self.prefill_hist_stride_bytes),
            )
        } else {
            None
        }
    }

    /// Reads the GPU prefill routing histogram and asynchronously DMA-promotes
    /// the hottest missed experts into the coldest VRAM slots so decode starts
    /// warm without polluting decode-scoped hit/miss telemetry.
    pub fn promote_from_prefill_hist(
        &mut self,
        compute_stream: &Stream,
        allow_promote: bool,
    ) -> Result<bool> {
        if !self.prefill_hist_active {
            return Ok(false);
        }
        self.prefill_hist_active = false;
        if !allow_promote || self.slots.is_empty() {
            return Ok(false);
        }

        let mut buf = vec![0u8; self.prefill_hist.bytes()];
        self.prefill_hist
            .read_to_host_on_stream(&mut buf, compute_stream)?;

        self.step_counter += 1;
        let step = self.step_counter;
        let mut candidates: Vec<(usize, usize, u32)> = Vec::new();
        for (layer_idx, layer_cold) in self.cold.iter().enumerate() {
            let base = layer_idx * self.prefill_hist_stride_bytes;
            for exp_id in 0..layer_cold.len() {
                let off = base + exp_id * 4;
                let count = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                if count == 0 {
                    continue;
                }
                if let Some(&slot_idx) = self.resident_map.get(&(layer_idx, exp_id)) {
                    self.slots[slot_idx].frequency = self.slots[slot_idx]
                        .frequency
                        .saturating_add(u64::from(count).min(8));
                    self.slots[slot_idx].last_step = step;
                } else {
                    let seen = &mut self.cold_seen[layer_idx][exp_id];
                    *seen = seen.saturating_add(count.min(u32::from(u16::MAX)) as u16);
                    candidates.push((layer_idx, exp_id, count));
                }
            }
        }
        if candidates.is_empty() {
            return Ok(false);
        }
        candidates.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));
        let limit = candidates.len().min(MAX_PREFILL_PROMOTIONS);
        let mut victims = self.pick_victims(step, limit);

        let mut any_copy = false;
        for (layer_idx, exp_id, count) in candidates.into_iter().take(limit) {
            let Some(victim) = victims[self.layer_shape_group[layer_idx]].pop() else {
                continue;
            };
            let v_freq = self.slots[victim].frequency;
            if v_freq > 0 && count < 2 && u64::from(count) <= v_freq {
                continue;
            }
            if !any_copy {
                self.publish_table_updates()?;
                self.stager.rotate()?;
                if self.has_compute_done {
                    self.copy_stream.wait_event(&self.compute_done)?;
                }
            }
            if self.stager.remaining() < MAX_REPLACEMENT_BYTES {
                break;
            }
            let exp_bytes = self.cold[layer_idx][exp_id].total_bytes();
            self.install_in_slot(victim, layer_idx, exp_id, false)?;
            self.slots[victim].frequency = u64::from(count).min(16);
            self.stats.promotions += 1;
            self.stats.pcie_bytes += exp_bytes;
            any_copy = true;
        }
        if any_copy {
            self.publish_table_updates()?;
        }
        Ok(any_copy)
    }

    /// Asynchronously copies `count_u32` routed expert IDs for `layer_idx` into
    /// pinned host memory on `stream` without synchronizing. Safe inside CUDA Graphs.
    pub fn record_layer_route_async(
        &self,
        layer_idx: usize,
        topk_ids: &Region,
        count_u32: usize,
        stream: &Stream,
    ) -> Result<()> {
        if layer_idx >= self.cold.len() || count_u32 == 0 || count_u32 > MAX_LOGGED_IDS_PER_LAYER {
            return Ok(());
        }
        let bytes = count_u32 * 4;
        let dst = self
            .route_log
            .subregion(layer_idx * self.route_stride_bytes, bytes)?;
        // SAFETY: `route_log` is page-locked pinned host memory owned by `self`; host
        // reads only after `stream` synchronizes at the end of the step.
        unsafe {
            dst.copy_from_region_async(topk_ids, bytes, stream)?;
        }
        Ok(())
    }

    /// Processes all logged layer routes after `compute_stream` has synchronized,
    /// updating hit/miss telemetry and kicking off one async promotion batch on
    /// `copy_stream` for hot misses so the next step hits VRAM.
    pub fn process_logged_step(
        &mut self,
        ids_per_layer: usize,
        allow_promote: bool,
    ) -> Result<bool> {
        if ids_per_layer == 0 || ids_per_layer > MAX_LOGGED_IDS_PER_LAYER {
            return Ok(false);
        }
        self.step_counter += 1;
        let step = self.step_counter;
        let mut raw = vec![0u8; ids_per_layer * 4];
        let mut misses_to_promote: Vec<(usize, usize, u16)> = Vec::new();

        for layer_idx in 0..self.cold.len() {
            let src = self
                .route_log
                .subregion(layer_idx * self.route_stride_bytes, raw.len())?;
            // SAFETY: caller synchronized `compute_stream` before invoking this method.
            unsafe {
                src.read_host_mapped(&mut raw)?;
            }
            let mut active: Vec<usize> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
                .filter(|&id| id < self.cold[layer_idx].len())
                .collect();
            active.sort_unstable();
            active.dedup();

            for exp_id in active {
                let exp_bytes = self.cold[layer_idx][exp_id].total_bytes();
                if let Some(&slot_idx) = self.resident_map.get(&(layer_idx, exp_id)) {
                    self.slots[slot_idx].frequency =
                        self.slots[slot_idx].frequency.saturating_add(1);
                    self.slots[slot_idx].last_step = step;
                    self.stats.hits += 1;
                    self.stats.vram_expert_bytes += exp_bytes;
                } else {
                    // Already read directly via PCIe zero-copy during the step just executed.
                    self.stats.misses += 1;
                    self.stats.zero_copy_fallbacks += 1;
                    self.stats.pcie_bytes += exp_bytes;
                    let seen = &mut self.cold_seen[layer_idx][exp_id];
                    *seen = seen.saturating_add(1);
                    if allow_promote && !self.slots.is_empty() {
                        misses_to_promote.push((layer_idx, exp_id, *seen));
                    }
                }
            }
        }

        if misses_to_promote.is_empty() {
            return Ok(false);
        }
        // Promote highest-frequency misses first, bounded by `MAX_PROMOTIONS_PER_STEP`.
        misses_to_promote.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));
        let limit = misses_to_promote.len().min(MAX_PROMOTIONS_PER_STEP);
        let mut victims = self.pick_victims(step, limit);

        let mut any_copy = false;
        for (layer_idx, exp_id, seen) in misses_to_promote.into_iter().take(limit) {
            let Some(victim) = victims[self.layer_shape_group[layer_idx]].pop() else {
                continue;
            };
            // Protect genuinely hot slots (`frequency >= 2`) from one-hit wonders while
            // still replacing cold or single-hit slots promptly to avoid repeated zero-copy reads.
            if self.slots[victim].frequency >= 2 && seen < 2 {
                continue;
            }
            if !any_copy {
                self.publish_table_updates()?;
                self.stager.rotate()?;
                if self.has_compute_done {
                    self.copy_stream.wait_event(&self.compute_done)?;
                }
            }
            if self.stager.remaining() < MAX_REPLACEMENT_BYTES {
                break;
            }
            let exp_bytes = self.cold[layer_idx][exp_id].total_bytes();
            self.install_in_slot(victim, layer_idx, exp_id, false)?;
            self.stats.promotions += 1;
            self.stats.pcie_bytes += exp_bytes;
            any_copy = true;
        }

        if any_copy {
            self.publish_table_updates()?;
        }
        Ok(any_copy)
    }

    /// Marks completion of routed expert GEMVs on `compute_stream` so future
    /// evictions never overwrite a slot while kernels are still reading it.
    pub fn mark_layer_consumed(&mut self, compute_stream: &Stream) -> Result<()> {
        self.compute_done.record(compute_stream)?;
        self.has_compute_done = true;
        Ok(())
    }

    pub fn sync_all(&mut self) -> Result<()> {
        self.publish_table_updates()?;
        self.copy_stream.synchronize()?;
        self.has_compute_done = false;
        self.prefetch_ready = None;
        self.prefill_hist_active = false;
        self.stager.reset();
        Ok(())
    }

    /// A promoted expert can only replace a slot with the same component sizes.
    fn pick_victims(&self, current_step: u64, limit: usize) -> Vec<Vec<usize>> {
        let mut groups = vec![Vec::new(); self.shape_groups];
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.last_step != current_step {
                groups[slot.shape_group].push(idx);
            }
        }
        for ranked in &mut groups {
            let score =
                |&idx: &usize| (self.slots[idx].frequency.min(16), self.slots[idx].last_step);
            if ranked.len() > limit {
                ranked.select_nth_unstable_by_key(limit, score);
                ranked.truncate(limit);
            }
            ranked.sort_unstable_by_key(|i| std::cmp::Reverse(score(i)));
        }
        groups
    }

    fn install_in_slot(
        &mut self,
        slot_idx: usize,
        layer_idx: usize,
        exp_id: usize,
        initial: bool,
    ) -> Result<()> {
        // Point evicted occupant back to its pinned-host zero-copy address (async on copy_stream).
        if let Some((old_layer, old_exp)) = self.slots[slot_idx].occupant {
            let old_cold = &self.cold[old_layer][old_exp];
            self.stager.stage_entry(
                &self.tables[old_layer],
                old_exp,
                old_cold.gu_data.device_ptr(),
                old_cold.gu_scales.as_ref().map(Region::device_ptr),
                old_cold.gu_meta.as_ref().map(Region::device_ptr),
                old_cold.down_data.device_ptr(),
                old_cold.down_scales.as_ref().map(Region::device_ptr),
                old_cold.down_meta.as_ref().map(Region::device_ptr),
            )?;
            self.slots[slot_idx].occupant = None;
            self.resident_map.remove(&(old_layer, old_exp));
        }

        let cold = &self.cold[layer_idx][exp_id];
        let slot = &mut self.slots[slot_idx];
        // SAFETY: `copy_stream` waited on `compute_done` before overwriting this slot,
        // and both `cold` (pinned host) and `slot` (VRAM) live for the lifetime of `self`.
        unsafe {
            slot.gu_data.copy_from_region_async(
                &cold.gu_data,
                cold.gu_data.bytes(),
                &self.copy_stream,
            )?;
            if let (Some(dst), Some(src)) = (&slot.gu_scales, &cold.gu_scales) {
                dst.copy_from_region_async(src, src.bytes(), &self.copy_stream)?;
            }
            if let (Some(dst), Some(src)) = (&slot.gu_meta, &cold.gu_meta) {
                dst.copy_from_region_async(src, src.bytes(), &self.copy_stream)?;
            }
            slot.down_data.copy_from_region_async(
                &cold.down_data,
                cold.down_data.bytes(),
                &self.copy_stream,
            )?;
            if let (Some(dst), Some(src)) = (&slot.down_scales, &cold.down_scales) {
                dst.copy_from_region_async(src, src.bytes(), &self.copy_stream)?;
            }
            if let (Some(dst), Some(src)) = (&slot.down_meta, &cold.down_meta) {
                dst.copy_from_region_async(src, src.bytes(), &self.copy_stream)?;
            }
        }
        let gu_d = slot.gu_data.device_ptr();
        let gu_s = slot.gu_scales.as_ref().map(Region::device_ptr);
        let gu_m = slot.gu_meta.as_ref().map(Region::device_ptr);
        let dn_d = slot.down_data.device_ptr();
        let dn_s = slot.down_scales.as_ref().map(Region::device_ptr);
        let dn_m = slot.down_meta.as_ref().map(Region::device_ptr);

        self.stager.stage_entry(
            &self.tables[layer_idx],
            exp_id,
            gu_d,
            gu_s,
            gu_m,
            dn_d,
            dn_s,
            dn_m,
        )?;
        slot.occupant = Some((layer_idx, exp_id));
        slot.frequency = if initial { 0 } else { 1 };
        slot.last_step = self.step_counter;

        self.resident_map.insert((layer_idx, exp_id), slot_idx);
        Ok(())
    }
}
