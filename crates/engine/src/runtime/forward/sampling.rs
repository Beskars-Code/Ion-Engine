use std::sync::Arc;

use ion_hal::{DevicePtr, DiscreteVramArena, MemoryBackend};
use ion_kernels::ops::{HistoryPenalties, LogitAdjustments, SampleArgs};

use super::Qwen4Runtime;

use super::spec_sample;
use crate::error::{EngineError, Result};
use crate::scheduler::SamplingParams;

fn cuda_block_reduce_sum(n: usize, elem: impl Fn(usize) -> f32) -> f32 {
    let mut lanes = [0.0f32; 256];
    for (tid, lane) in lanes.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n {
            acc += elem(i);
            i += 256;
        }
        *lane = acc;
    }
    let mut stride = 128usize;
    while stride > 0 {
        for tid in 0..stride {
            lanes[tid] += lanes[tid + stride];
        }
        stride >>= 1;
    }
    lanes[0]
}

pub(crate) fn filtered_probs(logits: &[f32], params: &SamplingParams) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let mut best_id = 0usize;
    let mut max_l = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > max_l {
            max_l = val;
            best_id = idx;
        }
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut one_hot = vec![0.0f32; n];
        one_hot[best_id] = 1.0;
        return one_hot;
    }

    let inv_temp = 1.0f32 / params.temperature;
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&x| ((x - max_l) * inv_temp).exp())
        .collect();
    let sum = cuda_block_reduce_sum(n, |i| probs[i]);
    if sum <= 0.0 || !sum.is_finite() {
        probs.fill(0.0);
        probs[best_id] = 1.0;
        return probs;
    }
    let inv_sum = 1.0f32 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }

    if params.top_k > 0 && (params.top_k as usize) < n {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| {
            probs[b]
                .to_bits()
                .cmp(&probs[a].to_bits())
                .then_with(|| a.cmp(&b))
        });
        for &idx in &order[params.top_k as usize..] {
            probs[idx] = 0.0;
        }
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let target_mass = cuda_block_reduce_sum(n, |i| probs[i]) * params.top_p;
        let mut lo = 0u32;
        let mut hi = 0x3F80_0000u32;
        for _ in 0..32 {
            let mid = lo + ((hi - lo + 1) >> 1);
            let above = cuda_block_reduce_sum(n, |i| {
                let p = probs[i];
                if p > 0.0 && p.to_bits() >= mid {
                    p
                } else {
                    0.0
                }
            });
            if above >= target_mass {
                lo = mid;
            } else {
                hi = mid.saturating_sub(1);
            }
        }
        let p_bits = lo;
        let strict_mass = cuda_block_reduce_sum(n, |i| {
            let p = probs[i];
            if p > 0.0 && p.to_bits() > p_bits {
                p
            } else {
                0.0
            }
        });
        if strict_mass >= target_mass {
            for p in &mut probs {
                if *p > 0.0 && p.to_bits() <= p_bits {
                    *p = 0.0;
                }
            }
        } else {
            let mut lo_id = 0usize;
            let mut hi_id = n - 1;
            for _ in 0..24 {
                if lo_id >= hi_id {
                    break;
                }
                let mid_id = lo_id + ((hi_id - lo_id) >> 1);
                let tie_mass = cuda_block_reduce_sum(mid_id + 1, |i| {
                    let p = probs[i];
                    if p > 0.0 && p.to_bits() == p_bits {
                        p
                    } else {
                        0.0
                    }
                });
                if strict_mass + tie_mass >= target_mass {
                    hi_id = mid_id;
                } else {
                    lo_id = mid_id + 1;
                }
            }
            let tie_id_cutoff = lo_id;
            for (idx, p) in probs.iter_mut().enumerate() {
                if *p > 0.0 {
                    let b = p.to_bits();
                    let keep = b > p_bits || (b == p_bits && idx <= tie_id_cutoff);
                    if !keep {
                        *p = 0.0;
                    }
                }
            }
        }
    }

    let kept_sum = cuda_block_reduce_sum(n, |i| probs[i]);
    if kept_sum > 0.0 {
        let inv_kept = 1.0f32 / kept_sum;
        for p in &mut probs {
            *p *= inv_kept;
        }
    }
    probs
}

pub(crate) fn uniform_f32(seed: Option<u64>, step: u64) -> f32 {
    let mut x = seed
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(step.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

pub(crate) fn sample_from_probs(probs: &[f32], seed: Option<u64>, step: u64) -> u32 {
    let u = uniform_f32(seed, step);
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return idx as u32;
        }
    }
    probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

impl Qwen4Runtime {
    pub(super) fn prepare_logit_bias(&mut self, params: &SamplingParams) -> Result<()> {
        let Some(options) = params
            .logit_options
            .as_ref()
            .filter(|o| !o.logit_bias.is_empty())
        else {
            return Ok(());
        };
        if self
            .resident_logit_bias
            .as_ref()
            .is_some_and(|(old, _)| Arc::ptr_eq(old, options))
        {
            return Ok(());
        }
        let mut bytes = vec![0; self.config.vocab_size as usize * size_of::<f32>()];
        for (&id, &bias) in &options.logit_bias {
            if id >= self.config.vocab_size {
                return Err(EngineError::InvalidTokenId {
                    token: id,
                    vocab_size: self.config.vocab_size,
                });
            }
            let offset = id as usize * size_of::<f32>();
            bytes[offset..offset + 4].copy_from_slice(&bias.to_le_bytes());
        }
        if let Some((owner, region)) = &mut self.resident_logit_bias {
            region.write_from_host_on_stream(&bytes, &self.stream)?;
            *owner = Arc::clone(options);
        } else {
            let region = DiscreteVramArena::new(bytes.len())?.reserve(bytes.len(), 4)?;
            region.write_from_host_on_stream(&bytes, &self.stream)?;
            self.resident_logit_bias = Some((Arc::clone(options), region));
        }
        Ok(())
    }

    pub(super) fn logit_adjustments(&self, params: &SamplingParams) -> Option<LogitAdjustments> {
        let options = params.logit_options.as_ref()?;
        let bias = if options.logit_bias.is_empty() {
            DevicePtr(0)
        } else {
            self.resident_logit_bias
                .as_ref()
                .expect("prepared logit bias")
                .1
                .device_ptr()
        };
        let penalties = options.has_history_penalties().then(|| HistoryPenalties {
            counts: self
                .penalty_counts
                .as_ref()
                .expect("prepared penalty counts")
                .device_ptr(),
            repetition: options.repetition_penalty,
            presence: options.presence_penalty,
            frequency: options.frequency_penalty,
        });
        (bias.0 != 0 || options.min_p > 0.0 || penalties.is_some()).then_some(LogitAdjustments {
            bias,
            min_p: options.min_p,
            penalties,
        })
    }

    fn prepare_penalty_counts(
        &mut self,
        slot: usize,
        params: &SamplingParams,
        generated: usize,
    ) -> Result<()> {
        let Some(options) = params
            .logit_options
            .as_ref()
            .filter(|o| o.has_history_penalties())
        else {
            return Ok(());
        };
        let history = &self.slots[slot].token_history;
        let (prompt, completion) = history.split_at(history.len().saturating_sub(generated));
        let mut counts = vec![0u32; self.config.vocab_size as usize];
        if options.repetition_penalty != 1.0 {
            for &id in prompt {
                counts[id as usize] = 1 << 31;
            }
        }
        for &id in completion {
            counts[id as usize] += 1;
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(
                counts.as_ptr().cast::<u8>(),
                std::mem::size_of_val(counts.as_slice()),
            )
        };
        if self.penalty_counts.is_none() {
            self.penalty_counts =
                Some(DiscreteVramArena::new(bytes.len())?.reserve(bytes.len(), 4)?);
        }
        self.penalty_counts
            .as_ref()
            .expect("penalty allocation")
            .write_from_host_on_stream(bytes, &self.stream)?;
        Ok(())
    }

    pub fn sample_next(&mut self, params: &SamplingParams) -> Result<u32> {
        if self.last_logits_rows == 0 {
            return Err(EngineError::NoLogitsAvailable);
        }
        let row_idx = self.last_logits_rows - 1;
        let mut counter = self.seq_draw_counter;
        let tok = self.sample_logits_row(0, row_idx, params, &mut counter)?;
        self.seq_draw_counter = counter;
        self.flush_tiered_expert_log(true)?;
        Ok(tok)
    }

    pub(super) fn sample_logits_row(
        &mut self,
        slot: usize,
        row_idx: usize,
        params: &SamplingParams,
        draw_counter: &mut u64,
    ) -> Result<u32> {
        let vocab = self.config.vocab_size;
        let row_offset = row_idx * vocab as usize * 2;
        let logits_ptr = self.scratch.logits.device_ptr().offset(row_offset);
        self.prepare_logit_bias(params)?;
        self.prepare_penalty_counts(slot, params, *draw_counter as usize)?;
        *draw_counter = draw_counter.wrapping_add(1);
        let seed = spec_sample::sampling_seed(params, *draw_counter);

        let args = SampleArgs {
            logits: logits_ptr,
            scratch_probs: self.scratch.sample_probs.device_ptr(),
            out_token: self.scratch.sampled_token.device_ptr(),
            vocab_size: vocab,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            seed,
        };
        unsafe {
            if let Some(adjustments) = self.logit_adjustments(params) {
                self.ops.sample_adjusted_logits(
                    &self.stream,
                    args,
                    adjustments,
                    1,
                    self.scratch.sample_probs.bytes(),
                    0,
                    None,
                )?;
            } else {
                self.ops.sample_logits(&self.stream, args)?;
            }
        }
        let mut out_bytes = [0u8; 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut out_bytes, &self.stream)?;
        Ok(u32::from_le_bytes(out_bytes))
    }
}
