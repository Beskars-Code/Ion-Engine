use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::error::Result;

#[derive(Clone, Copy)]
pub struct SampleArgs {
    pub logits: DevicePtr,
    pub scratch_probs: DevicePtr,
    pub out_token: DevicePtr,
    pub vocab_size: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Clone, Copy)]
pub struct LogitAdjustments {
    pub bias: DevicePtr,
    pub min_p: f32,
    pub penalties: Option<HistoryPenalties>,
}

#[derive(Clone, Copy)]
pub struct HistoryPenalties {
    pub counts: DevicePtr,
    pub repetition: f32,
    pub presence: f32,
    pub frequency: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdjustedSampling {
    seed: u64,
    seed_ptr: u64,
    depths: u64,
    seed_stride: u64,
    bias: u64,
    log_min_p: f64,
    history_counts: u64,
    repetition: f32,
    presence: f32,
    frequency: f32,
    padding: u32,
}

impl SampleArgs {
    pub fn shortlist_row_bytes(vocab_size: u32, top_k: u32, raw_topk: bool) -> usize {
        if raw_topk && vocab_size >= 8192 && (2..=64).contains(&top_k) {
            let tiles = vocab_size.div_ceil(1024);
            let first = tiles * top_k;
            let second = first.div_ceil(1024) * top_k;
            (first + second).next_multiple_of(2) as usize * 8
        } else {
            vocab_size.next_multiple_of(2) as usize * 4
        }
    }

    fn shortlist_tiles_for_rows(
        &self,
        rows: u32,
        scratch_bytes: usize,
        raw_topk: bool,
    ) -> Option<u32> {
        let tiles = self.shortlist_tiles()?;
        let row_bytes = Self::shortlist_row_bytes(self.vocab_size, self.top_k, raw_topk);
        ((2..=65535).contains(&rows) && rows as usize <= scratch_bytes / row_bytes).then_some(tiles)
    }

    fn shortlist_tiles(&self) -> Option<u32> {
        let k = self.top_k;
        if !(2..=64).contains(&k)
            || k >= self.vocab_size
            || self.temperature <= 0.0
            || !self.temperature.is_finite()
            || self.vocab_size > (1 << 24)
            || self.scratch_probs.0 % 8 != 0
        {
            return None;
        }
        let tiles = self.vocab_size.div_ceil(1024);
        let keys = tiles * k;
        let words = 4 + 2 * (keys + keys.div_ceil(1024) * k);
        (words <= self.vocab_size).then_some(tiles)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SparseProposal {
    pub token: u32,
    pub ids: [u32; 16],
    pub probs: [f32; 16],
}

const MAX_SPARSE_PROPOSALS: usize = 7;
const _: () = assert!(size_of::<[SparseProposal; MAX_SPARSE_PROPOSALS]>() == 924);

enum ShortlistDrafts<'a> {
    None,
    TreeDepths(DevicePtr),
    TreeDepthsDynSeed {
        depths: DevicePtr,
        seed_ptr: DevicePtr,
    },
    One(&'a SparseProposal),
    Batch(&'a [SparseProposal; MAX_SPARSE_PROPOSALS]),
}

pub struct LmHeadArgmaxArgs {
    pub weight: DevicePtr,
    pub x: DevicePtr,
    pub partial_val: DevicePtr,
    pub partial_idx: DevicePtr,
    pub out_token: DevicePtr,
    pub vocab_size: u32,
    pub hidden: u32,
    pub num_blocks: u32,
}

impl KernelOps {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_verify(
        &self,
        stream: &Stream,
        weight: DevicePtr,
        input: DevicePtr,
        logits: DevicePtr,
        mut rows: u32,
        mut vocab: u32,
        mut hidden: u32,
    ) -> Result<()> {
        let func = self.gemv.function(c"ion_lm_head_verify")?;
        let (mut w, mut x, mut y) = (weight.0, input.0, logits.0);
        let mut params = [
            (&raw mut w).cast::<c_void>(),
            (&raw mut x).cast::<c_void>(),
            (&raw mut y).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut vocab).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let elems = rows.min(8) * hidden;
        let cfg = LaunchConfig {
            grid: [vocab.div_ceil(4).min(2048), rows.div_ceil(8), 1],
            block: [128, 1, 1],
            shared_mem_bytes: if elems <= 16384 { elems * 2 } else { 32768 },
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn logits_argmax_rows(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        partial_val: DevicePtr,
        partial_idx: DevicePtr,
        output: DevicePtr,
        rows: u32,
        mut vocab: u32,
        mut tiles: u32,
    ) -> Result<()> {
        let (mut x, mut pv, mut pi, mut out) = (logits.0, partial_val.0, partial_idx.0, output.0);
        let mut p1 = [
            (&raw mut x).cast(),
            (&raw mut pv).cast(),
            (&raw mut pi).cast(),
            (&raw mut vocab).cast(),
        ];
        let mut p2 = [
            (&raw mut pv).cast(),
            (&raw mut pi).cast(),
            (&raw mut out).cast(),
            (&raw mut tiles).cast(),
        ];
        let cfg = LaunchConfig {
            grid: [tiles, rows, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe {
            self.gemv
                .function(c"ion_logits_argmax_tiles")?
                .launch(stream, cfg, &mut p1)?;
            self.gemv.function(c"ion_lm_head_argmax_stage2")?.launch(
                stream,
                LaunchConfig {
                    grid: [1, rows, 1],
                    ..cfg
                },
                &mut p2,
            )?;
        }
        Ok(())
    }

    pub unsafe fn sample_logits(&self, stream: &Stream, args: SampleArgs) -> Result<()> {
        unsafe { self.sample_row(stream, args, None) }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sample_adjusted_logits(
        &self,
        stream: &Stream,
        args: SampleArgs,
        adjustments: LogitAdjustments,
        rows: u32,
        scratch_bytes: usize,
        seed_stride: u64,
        tree: Option<(DevicePtr, DevicePtr)>,
    ) -> Result<()> {
        let (depths, seed_ptr) = tree.unwrap_or((DevicePtr(0), DevicePtr(0)));
        let penalties = adjustments.penalties.unwrap_or(HistoryPenalties {
            counts: DevicePtr(0),
            repetition: 1.0,
            presence: 0.0,
            frequency: 0.0,
        });
        let options = AdjustedSampling {
            seed: args.seed,
            seed_ptr: seed_ptr.0,
            depths: depths.0,
            seed_stride,
            bias: adjustments.bias.0,
            log_min_p: f64::from(adjustments.min_p).ln(),
            history_counts: penalties.counts.0,
            repetition: penalties.repetition,
            presence: penalties.presence,
            frequency: penalties.frequency,
            padding: 0,
        };
        let vocab = args.vocab_size;
        let tiles = vocab.div_ceil(1024);
        let greedy = args.temperature <= 0.0 || args.top_k == 1;
        let nucleus = args.top_p > 0.0 && args.top_p < 1.0;
        let untruncated = (args.top_k == 0 || args.top_k >= vocab) && !nucleus;
        if (greedy || untruncated) && tiles as usize * rows as usize * 16 <= scratch_bytes {
            let draw = |temperature: f32, peak_ids: u64| -> Result<()> {
                let config = |blocks| LaunchConfig {
                    grid: [blocks, rows, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.sample.function(c"ion_sample_adjusted_tiles")?.launch(
                        stream,
                        config(tiles),
                        &mut [
                            (&raw const args.logits.0).cast_mut().cast(),
                            (&raw const args.scratch_probs.0).cast_mut().cast(),
                            (&raw const vocab).cast_mut().cast(),
                            (&raw const temperature).cast_mut().cast(),
                            (&raw const options).cast_mut().cast(),
                            (&raw const peak_ids).cast_mut().cast(),
                        ],
                    )?;
                    self.sample.function(c"ion_sample_gumbel_finish")?.launch(
                        stream,
                        config(1),
                        &mut [
                            (&raw const args.scratch_probs.0).cast_mut().cast(),
                            (&raw const args.out_token.0).cast_mut().cast(),
                            (&raw const tiles).cast_mut().cast(),
                            (&raw const temperature).cast_mut().cast(),
                        ],
                    )?;
                }
                Ok(())
            };
            if greedy {
                return draw(0.0, 0);
            }
            let peak_ids = if adjustments.min_p > 0.0 {
                draw(0.0, 0)?;
                args.out_token.0
            } else {
                0
            };
            return draw(args.temperature, peak_ids);
        }

        let shortlist = args.shortlist_tiles().filter(|&tiles| {
            let len = tiles * args.top_k;
            let row_keys = (len + len.div_ceil(1024) * args.top_k).next_multiple_of(2);
            rows as usize * row_keys as usize * 8 <= scratch_bytes
        });
        if let Some(tiles) = shortlist {
            return unsafe { self.sample_adjusted_shortlist(stream, args, options, rows, tiles) };
        }
        let row_bytes = vocab as usize * size_of::<f32>();
        let chunk = (scratch_bytes / row_bytes).min(rows as usize);
        assert!(chunk > 0);
        for first in (0..rows as usize).step_by(chunk) {
            let count = (rows as usize - first).min(chunk) as u32;
            let logits = args.logits.offset(first * vocab as usize * 2);
            let out = args.out_token.offset(first * 4);
            let mut chunk_options = options;
            if depths.0 == 0 {
                chunk_options.seed = options
                    .seed
                    .wrapping_add((first as u64).wrapping_mul(seed_stride));
            } else {
                chunk_options.depths = depths.offset(first * 4).0;
            }
            unsafe {
                self.sample.function(c"ion_sample_adjusted_dense")?.launch(
                    stream,
                    LaunchConfig {
                        grid: [1, count, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut [
                        (&raw const logits.0).cast_mut().cast(),
                        (&raw const args.scratch_probs.0).cast_mut().cast(),
                        (&raw const out.0).cast_mut().cast(),
                        (&raw const vocab).cast_mut().cast(),
                        (&raw const args.temperature).cast_mut().cast(),
                        (&raw const args.top_k).cast_mut().cast(),
                        (&raw const args.top_p).cast_mut().cast(),
                        (&raw const chunk_options).cast_mut().cast(),
                    ],
                )?;
            }
        }
        Ok(())
    }

    unsafe fn sample_adjusted_shortlist(
        &self,
        stream: &Stream,
        args: SampleArgs,
        options: AdjustedSampling,
        rows: u32,
        tiles: u32,
    ) -> Result<()> {
        let k = args.top_k;
        let mut len = tiles * k;
        let row_keys = (len + len.div_ceil(1024) * k).next_multiple_of(2);
        let mut first = args.scratch_probs.0;
        let mut second = first + u64::from(len) * 8;
        let cfg = |blocks, threads| LaunchConfig {
            grid: [blocks, rows, 1],
            block: [threads, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe {
            self.sample
                .function(c"ion_sample_adjusted_topk_tiles")?
                .launch(
                    stream,
                    cfg(tiles, 128),
                    &mut [
                        (&raw const args.logits.0).cast_mut().cast(),
                        (&raw const first).cast_mut().cast(),
                        (&raw const args.vocab_size).cast_mut().cast(),
                        (&raw const k).cast_mut().cast(),
                        (&raw const row_keys).cast_mut().cast(),
                        (&raw const options).cast_mut().cast(),
                    ],
                )?;
            while len > k {
                let blocks = len.div_ceil(1024);
                self.sample
                    .function(c"ion_sample_raw_topk_merge_rows")?
                    .launch(
                        stream,
                        cfg(blocks, 128),
                        &mut [
                            (&raw const first).cast_mut().cast(),
                            (&raw const second).cast_mut().cast(),
                            (&raw const len).cast_mut().cast(),
                            (&raw const k).cast_mut().cast(),
                            (&raw const row_keys).cast_mut().cast(),
                        ],
                    )?;
                std::mem::swap(&mut first, &mut second);
                len = blocks * k;
            }
            self.sample
                .function(c"ion_sample_adjusted_topk_finish")?
                .launch(
                    stream,
                    cfg(1, 64),
                    &mut [
                        (&raw const first).cast_mut().cast(),
                        (&raw const args.out_token.0).cast_mut().cast(),
                        (&raw const args.temperature).cast_mut().cast(),
                        (&raw const k).cast_mut().cast(),
                        (&raw const args.top_p).cast_mut().cast(),
                        (&raw const row_keys).cast_mut().cast(),
                        (&raw const options).cast_mut().cast(),
                    ],
                )?;
        }
        Ok(())
    }

    pub unsafe fn try_sample_logits_rows(
        &self,
        stream: &Stream,
        args: SampleArgs,
        rows: u32,
        scratch_bytes: usize,
        seed_stride: u64,
    ) -> Result<bool> {
        let Some(tiles) = args.shortlist_tiles_for_rows(rows, scratch_bytes, true) else {
            return Ok(false);
        };
        unsafe {
            self.sample_shortlist(
                stream,
                args,
                tiles,
                ShortlistDrafts::None,
                rows,
                seed_stride,
            )?
        };
        Ok(true)
    }

    pub unsafe fn try_sample_logits_tree(
        &self,
        stream: &Stream,
        args: SampleArgs,
        rows: u32,
        scratch_bytes: usize,
        seed_stride: u64,
        node_depths: DevicePtr,
    ) -> Result<bool> {
        let Some(tiles) = args.shortlist_tiles_for_rows(rows, scratch_bytes, true) else {
            return Ok(false);
        };
        unsafe {
            self.sample_shortlist(
                stream,
                args,
                tiles,
                ShortlistDrafts::TreeDepths(node_depths),
                rows,
                seed_stride,
            )?
        };
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sample_logits_tree_dynseed(
        &self,
        stream: &Stream,
        args: SampleArgs,
        rows: u32,
        scratch_bytes: usize,
        seed_stride: u64,
        depths: DevicePtr,
        seed_ptr: DevicePtr,
    ) -> Result<()> {
        let vocab = args.vocab_size;
        let tiles = vocab.div_ceil(1024);
        let tile_bytes = tiles as usize * rows as usize * 16;
        if (args.top_k == 0 || args.top_k >= vocab)
            && !(args.top_p > 0.0 && args.top_p < 1.0)
            && args.temperature.is_finite()
            && args.temperature > 0.0
            && tile_bytes <= scratch_bytes
        {
            let config = |blocks| LaunchConfig {
                grid: [blocks, rows, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe {
                self.sample.function(c"ion_sample_gumbel_tiles")?.launch(
                    stream,
                    config(tiles),
                    &mut [
                        (&raw const args.logits.0).cast_mut().cast(),
                        (&raw const args.scratch_probs.0).cast_mut().cast(),
                        (&raw const vocab).cast_mut().cast(),
                        (&raw const args.temperature).cast_mut().cast(),
                        (&raw const depths.0).cast_mut().cast(),
                        (&raw const seed_ptr.0).cast_mut().cast(),
                        (&raw const seed_stride).cast_mut().cast(),
                    ],
                )?;
                self.sample.function(c"ion_sample_gumbel_finish")?.launch(
                    stream,
                    config(1),
                    &mut [
                        (&raw const args.scratch_probs.0).cast_mut().cast(),
                        (&raw const args.out_token.0).cast_mut().cast(),
                        (&raw const tiles).cast_mut().cast(),
                        (&raw const args.temperature).cast_mut().cast(),
                    ],
                )?;
            }
            return Ok(());
        }

        let shortlist_bytes = SampleArgs::shortlist_row_bytes(vocab, args.top_k, true);
        let shortlist = args
            .shortlist_tiles()
            .filter(|_| shortlist_bytes <= scratch_bytes);
        let row_bytes = shortlist.map_or(vocab as usize * size_of::<f32>(), |_| shortlist_bytes);
        let chunk = (scratch_bytes / row_bytes).min(rows as usize);
        assert!(chunk > 0);
        for first in (0..rows as usize).step_by(chunk) {
            let count = (rows as usize - first).min(chunk) as u32;
            let args = SampleArgs {
                logits: args.logits.offset(first * vocab as usize * 2),
                out_token: args.out_token.offset(first * 4),
                ..args
            };
            let depths = depths.offset(first * 4);
            if let Some(tiles) = shortlist {
                unsafe {
                    self.sample_shortlist(
                        stream,
                        args,
                        tiles,
                        ShortlistDrafts::TreeDepthsDynSeed { depths, seed_ptr },
                        count,
                        seed_stride,
                    )?
                };
                continue;
            }
            unsafe {
                self.sample.function(c"ion_sample_dense_tree")?.launch(
                    stream,
                    LaunchConfig {
                        grid: [1, count, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut [
                        (&raw const args.logits.0).cast_mut().cast(),
                        (&raw const args.scratch_probs.0).cast_mut().cast(),
                        (&raw const args.out_token.0).cast_mut().cast(),
                        (&raw const vocab).cast_mut().cast(),
                        (&raw const args.temperature).cast_mut().cast(),
                        (&raw const args.top_k).cast_mut().cast(),
                        (&raw const args.top_p).cast_mut().cast(),
                        (&raw const depths.0).cast_mut().cast(),
                        (&raw const seed_ptr.0).cast_mut().cast(),
                        (&raw const seed_stride).cast_mut().cast(),
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub unsafe fn try_verify_sparse_logits_rows(
        &self,
        stream: &Stream,
        args: SampleArgs,
        drafts: &[SparseProposal],
        scratch_bytes: usize,
        seed_stride: u64,
    ) -> Result<bool> {
        if drafts.is_empty() || drafts.len() > MAX_SPARSE_PROPOSALS {
            return Ok(false);
        }
        let rows = drafts.len() as u32 + 1;
        let Some(tiles) = args.shortlist_tiles_for_rows(rows, scratch_bytes, false) else {
            return Ok(false);
        };
        let mut records = [drafts[0]; MAX_SPARSE_PROPOSALS];
        records[..drafts.len()].copy_from_slice(drafts);
        unsafe {
            self.sample_shortlist(
                stream,
                args,
                tiles,
                ShortlistDrafts::Batch(&records),
                rows,
                seed_stride,
            )?
        };
        Ok(true)
    }

    pub unsafe fn verify_sparse_logits(
        &self,
        stream: &Stream,
        args: SampleArgs,
        proposal: &SparseProposal,
    ) -> Result<()> {
        unsafe { self.sample_row(stream, args, Some(proposal)) }
    }

    unsafe fn sample_row(
        &self,
        stream: &Stream,
        args: SampleArgs,
        proposal: Option<&SparseProposal>,
    ) -> Result<()> {
        if let Some(tiles) = args.shortlist_tiles() {
            let drafts = proposal.map_or(ShortlistDrafts::None, ShortlistDrafts::One);
            return unsafe { self.sample_shortlist(stream, args, tiles, drafts, 1, 0) };
        }
        let name = if proposal.is_some() {
            c"ion_verify_sparse_logits"
        } else {
            c"ion_sample_logits"
        };
        let func = self.sample.function(name)?;
        let (mut logits, mut scratch, mut out_token) =
            (args.logits.0, args.scratch_probs.0, args.out_token.0);
        let (mut vocab_size, mut temperature, mut top_k, mut top_p, mut seed) = (
            args.vocab_size,
            args.temperature,
            args.top_k,
            args.top_p,
            args.seed,
        );
        let mut params = [
            (&raw mut logits).cast::<c_void>(),
            (&raw mut scratch).cast::<c_void>(),
            (&raw mut out_token).cast::<c_void>(),
            (&raw mut vocab_size).cast::<c_void>(),
            (&raw mut temperature).cast::<c_void>(),
            (&raw mut top_k).cast::<c_void>(),
            (&raw mut top_p).cast::<c_void>(),
            (&raw mut seed).cast::<c_void>(),
            proposal.map_or(std::ptr::null_mut(), |q| {
                std::ptr::from_ref(q).cast_mut().cast()
            }),
        ];
        let cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe {
            func.launch(
                stream,
                cfg,
                &mut params[..8 + usize::from(proposal.is_some())],
            )?
        };
        Ok(())
    }

    unsafe fn sample_shortlist(
        &self,
        stream: &Stream,
        args: SampleArgs,
        tiles: u32,
        drafts: ShortlistDrafts<'_>,
        rows: u32,
        seed_stride: u64,
    ) -> Result<()> {
        let SampleArgs {
            logits,
            scratch_probs,
            out_token,
            vocab_size,
            temperature,
            top_k,
            top_p,
            seed,
        } = args;
        let cfg = |blocks, threads| LaunchConfig {
            grid: [blocks, rows, 1],
            block: [threads, 1, 1],
            shared_mem_bytes: 0,
        };
        let use_raw_topk = vocab_size >= 8192
            && !matches!(drafts, ShortlistDrafts::One(_) | ShortlistDrafts::Batch(_));
        if use_raw_topk {
            let mut len = tiles * top_k;
            let row_keys = (len + len.div_ceil(1024) * top_k).next_multiple_of(2);
            let mut first = scratch_probs.0;
            let mut second = first + u64::from(len) * 8;
            unsafe {
                self.sample.function(c"ion_sample_raw_topk_tiles")?.launch(
                    stream,
                    cfg(tiles, 128),
                    &mut [
                        (&raw const logits.0).cast_mut().cast(),
                        (&raw const first).cast_mut().cast(),
                        (&raw const vocab_size).cast_mut().cast(),
                        (&raw const top_k).cast_mut().cast(),
                        (&raw const row_keys).cast_mut().cast(),
                    ],
                )?;
                while len > top_k {
                    let blocks = len.div_ceil(1024);
                    self.sample
                        .function(c"ion_sample_raw_topk_merge_rows")?
                        .launch(
                            stream,
                            cfg(blocks, 128),
                            &mut [
                                (&raw const first).cast_mut().cast(),
                                (&raw const second).cast_mut().cast(),
                                (&raw const len).cast_mut().cast(),
                                (&raw const top_k).cast_mut().cast(),
                                (&raw const row_keys).cast_mut().cast(),
                            ],
                        )?;
                    std::mem::swap(&mut first, &mut second);
                    len = blocks * top_k;
                }
                match drafts {
                    ShortlistDrafts::None if rows == 1 => {
                        self.sample
                            .function(c"ion_sample_raw_topk_finish")?
                            .launch(
                                stream,
                                cfg(1, 64),
                                &mut [
                                    (&raw const first).cast_mut().cast(),
                                    (&raw const out_token.0).cast_mut().cast(),
                                    (&raw const temperature).cast_mut().cast(),
                                    (&raw const top_k).cast_mut().cast(),
                                    (&raw const top_p).cast_mut().cast(),
                                    (&raw const seed).cast_mut().cast(),
                                ],
                            )?;
                    }
                    ShortlistDrafts::None => {
                        self.sample
                            .function(c"ion_sample_raw_topk_finish_rows")?
                            .launch(
                                stream,
                                cfg(1, 64),
                                &mut [
                                    (&raw const first).cast_mut().cast(),
                                    (&raw const out_token.0).cast_mut().cast(),
                                    (&raw const temperature).cast_mut().cast(),
                                    (&raw const top_k).cast_mut().cast(),
                                    (&raw const top_p).cast_mut().cast(),
                                    (&raw const seed).cast_mut().cast(),
                                    (&raw const seed_stride).cast_mut().cast(),
                                    (&raw const row_keys).cast_mut().cast(),
                                ],
                            )?;
                    }
                    ShortlistDrafts::TreeDepths(depths) => {
                        let mut depths_ptr = depths.0;
                        self.sample
                            .function(c"ion_sample_raw_topk_finish_tree")?
                            .launch(
                                stream,
                                cfg(1, 64),
                                &mut [
                                    (&raw const first).cast_mut().cast(),
                                    (&raw const out_token.0).cast_mut().cast(),
                                    (&raw const temperature).cast_mut().cast(),
                                    (&raw const top_k).cast_mut().cast(),
                                    (&raw const top_p).cast_mut().cast(),
                                    (&raw const seed).cast_mut().cast(),
                                    (&raw const seed_stride).cast_mut().cast(),
                                    (&raw mut depths_ptr).cast::<c_void>(),
                                    (&raw const row_keys).cast_mut().cast(),
                                ],
                            )?;
                    }
                    ShortlistDrafts::TreeDepthsDynSeed { depths, seed_ptr } => {
                        let mut depths_ptr = depths.0;
                        let mut dyn_seed = seed_ptr.0;
                        self.sample
                            .function(c"ion_sample_raw_topk_finish_tree_dynseed")?
                            .launch(
                                stream,
                                cfg(1, 64),
                                &mut [
                                    (&raw const first).cast_mut().cast(),
                                    (&raw const out_token.0).cast_mut().cast(),
                                    (&raw const temperature).cast_mut().cast(),
                                    (&raw const top_k).cast_mut().cast(),
                                    (&raw const top_p).cast_mut().cast(),
                                    (&raw mut dyn_seed).cast::<c_void>(),
                                    (&raw const seed_stride).cast_mut().cast(),
                                    (&raw mut depths_ptr).cast::<c_void>(),
                                    (&raw const row_keys).cast_mut().cast(),
                                ],
                            )?;
                    }
                    ShortlistDrafts::One(_) | ShortlistDrafts::Batch(_) => {
                        unreachable!("sparse proposal verification uses full-vocab normalizer")
                    }
                }
            }
            return Ok(());
        }
        let mut len = tiles * top_k;
        let mut first = scratch_probs.offset(16).0;
        let mut second = first + u64::from(len) * 8;
        unsafe {
            if vocab_size >= 8192 {
                self.sample.function(c"ion_sample_norm_max_split")?.launch(
                    stream,
                    cfg(16, 256),
                    &mut [
                        (&raw const logits.0).cast_mut().cast(),
                        (&raw const scratch_probs.0).cast_mut().cast(),
                        (&raw const vocab_size).cast_mut().cast(),
                    ],
                )?;
                self.sample.function(c"ion_sample_norm_sum_split")?.launch(
                    stream,
                    cfg(16, 256),
                    &mut [
                        (&raw const logits.0).cast_mut().cast(),
                        (&raw const scratch_probs.0).cast_mut().cast(),
                        (&raw const vocab_size).cast_mut().cast(),
                        (&raw const temperature).cast_mut().cast(),
                    ],
                )?;
                self.sample.function(c"ion_sample_norm_finish")?.launch(
                    stream,
                    cfg(1, 32),
                    &mut [
                        (&raw const scratch_probs.0).cast_mut().cast(),
                        (&raw const vocab_size).cast_mut().cast(),
                    ],
                )?;
            } else {
                self.sample.function(c"ion_sample_normalizer")?.launch(
                    stream,
                    cfg(1, 256),
                    &mut [
                        (&raw const logits.0).cast_mut().cast(),
                        (&raw const scratch_probs.0).cast_mut().cast(),
                        (&raw const vocab_size).cast_mut().cast(),
                        (&raw const temperature).cast_mut().cast(),
                    ],
                )?;
            }
            self.sample.function(c"ion_sample_topk_tiles")?.launch(
                stream,
                cfg(tiles, 128),
                &mut [
                    (&raw const logits.0).cast_mut().cast(),
                    (&raw const scratch_probs.0).cast_mut().cast(),
                    (&raw const first).cast_mut().cast(),
                    (&raw const vocab_size).cast_mut().cast(),
                    (&raw const temperature).cast_mut().cast(),
                    (&raw const top_k).cast_mut().cast(),
                ],
            )?;
            while len > top_k {
                let blocks = len.div_ceil(1024);
                self.sample
                    .function(c"ion_sample_topk_merge_rows")?
                    .launch(
                        stream,
                        cfg(blocks, 128),
                        &mut [
                            (&raw const first).cast_mut().cast(),
                            (&raw const second).cast_mut().cast(),
                            (&raw const len).cast_mut().cast(),
                            (&raw const top_k).cast_mut().cast(),
                            (&raw const vocab_size).cast_mut().cast(),
                        ],
                    )?;
                std::mem::swap(&mut first, &mut second);
                len = blocks * top_k;
            }
            let mut depths_ptr = match drafts {
                ShortlistDrafts::TreeDepths(ptr)
                | ShortlistDrafts::TreeDepthsDynSeed { depths: ptr, .. } => ptr.0,
                _ => 0u64,
            };
            let mut dyn_seed_ptr = match drafts {
                ShortlistDrafts::TreeDepthsDynSeed { seed_ptr, .. } => seed_ptr.0,
                _ => 0u64,
            };
            let mut finish = [
                (&raw const logits.0).cast_mut().cast(),
                (&raw const scratch_probs.0).cast_mut().cast(),
                (&raw const out_token.0).cast_mut().cast(),
                (&raw const vocab_size).cast_mut().cast(),
                (&raw const temperature).cast_mut().cast(),
                (&raw const top_k).cast_mut().cast(),
                (&raw const top_p).cast_mut().cast(),
                (&raw const seed).cast_mut().cast(),
                (&raw const first).cast_mut().cast(),
                (&raw const seed_stride).cast_mut().cast(),
                std::ptr::null_mut(),
            ];
            let (name, argc) = match drafts {
                ShortlistDrafts::None if rows > 1 => (c"ion_sample_topk_finish_rows", 10),
                ShortlistDrafts::None => (c"ion_sample_topk_finish", 9),
                ShortlistDrafts::TreeDepths(_) => {
                    finish[10] = (&raw mut depths_ptr).cast::<c_void>();
                    (c"ion_sample_topk_finish_tree", 11)
                }
                ShortlistDrafts::TreeDepthsDynSeed { .. } => {
                    finish[7] = (&raw mut dyn_seed_ptr).cast::<c_void>();
                    finish[10] = (&raw mut depths_ptr).cast::<c_void>();
                    (c"ion_sample_topk_finish_tree_dynseed", 11)
                }
                ShortlistDrafts::One(q) => {
                    finish[9] = std::ptr::from_ref(q).cast_mut().cast();
                    (c"ion_verify_sparse_topk", 10)
                }
                ShortlistDrafts::Batch(records) => {
                    finish[10] = std::ptr::from_ref(records).cast_mut().cast();
                    (c"ion_verify_sparse_topk_rows", 11)
                }
            };
            self.sample
                .function(name)?
                .launch(stream, cfg(1, 256), &mut finish[..argc])?;
        }
        Ok(())
    }

    pub unsafe fn lm_head_argmax(&self, stream: &Stream, args: LmHeadArgmaxArgs) -> Result<()> {
        let s1 = self.gemv.function(c"ion_lm_head_argmax_stage1")?;
        let s2 = self.gemv.function(c"ion_lm_head_argmax_stage2")?;

        let (mut w, mut x, mut pval, mut pidx, mut out_tok) = (
            args.weight.0,
            args.x.0,
            args.partial_val.0,
            args.partial_idx.0,
            args.out_token.0,
        );
        let (mut vocab, mut hidden, mut blocks) =
            (args.vocab_size, args.hidden, args.num_blocks.max(1));

        let mut p1 = [
            (&raw mut w).cast::<c_void>(),
            (&raw mut x).cast::<c_void>(),
            (&raw mut pval).cast::<c_void>(),
            (&raw mut pidx).cast::<c_void>(),
            (&raw mut vocab).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let shared_mem_bytes = if hidden <= 4096 { hidden * 2 } else { 0 };
        let cfg1 = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes,
        };
        unsafe { s1.launch(stream, cfg1, &mut p1)? };

        let mut p2 = [
            (&raw mut pval).cast::<c_void>(),
            (&raw mut pidx).cast::<c_void>(),
            (&raw mut out_tok).cast::<c_void>(),
            (&raw mut blocks).cast::<c_void>(),
        ];
        let cfg2 = LaunchConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { s2.launch(stream, cfg2, &mut p2)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tree_edge_logits(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        tree_tokens: DevicePtr,
        parents: DevicePtr,
        target_tokens: DevicePtr,
        out_logits: DevicePtr,
        mut n: u32,
        mut vocab: u32,
    ) -> Result<()> {
        let func = self.sample.function(c"ion_tree_edge_logits")?;
        let (mut l_p, mut tt_p, mut par_p, mut tgt_p, mut out_p) = (
            logits.0,
            tree_tokens.0,
            parents.0,
            target_tokens.0,
            out_logits.0,
        );
        let mut params = [
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut tt_p).cast::<c_void>(),
            (&raw mut par_p).cast::<c_void>(),
            (&raw mut tgt_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut vocab).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
