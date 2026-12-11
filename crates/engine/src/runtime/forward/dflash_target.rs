use std::path::Path;

use ion_hal::{DiscreteVramArena, MemoryBackend, Region};
use ion_kernels::ops::SparseProposal;

use super::super::dflash::{Dflash, ProposalSampling, TAPS};
use super::super::ple::GpuOfficialPle;
use super::Qwen4Runtime;
use super::ple::PleSource;

use crate::error::{EngineError, Result};
use crate::scheduler::{SamplingParams, SequenceId};

// The five training taps follow the output of layers 19, 23, 27, 31, 35.
// Qwen4 reduces its four residual branches on entry to the following layer.
const TAP_ROW_BYTES: usize = TAPS.len() * 2048 * 2;

pub(super) struct DflashTarget {
    pub(super) model: Dflash,
    pub(super) taps: Region,
    pub(super) tree_ple: Option<GpuOfficialPle>,
    stochastic_proposals: bool,
}

impl DflashTarget {
    pub(super) fn allocate_taps(rows: usize) -> Result<Region> {
        let bytes = rows * TAP_ROW_BYTES;
        Ok(DiscreteVramArena::new(bytes)?.reserve(bytes, 256)?)
    }
}

impl Qwen4Runtime {
    /// Attaches a trained block drafter to a freshly loaded Qwen4-35B-A3B target.
    pub fn enable_dflash(&mut self, checkpoint: &Path) -> Result<()> {
        self.enable_dflash_with_sampling(checkpoint, false)
    }

    /// Enables optional temperature-conditioned lattice proposals for sampled requests.
    pub fn enable_dflash_with_sampling(
        &mut self,
        checkpoint: &Path,
        stochastic_proposals: bool,
    ) -> Result<()> {
        if self.config.hidden_size != 2048
            || self.config.vocab_size != 248320
            || self.config.layers.len() != 40
            || self.config.hyper_branches != 4
            || self.spec_ring.is_none()
            || self.weights.mtp.is_some()
            || !self.slot_map.is_empty()
            || self.slots[0].pos() != 0
        {
            return Err(EngineError::InvalidWeight {
                name: "DFlash2 target".to_owned(),
                detail: "requires a fresh Qwen4-35B-A3B runtime with a speculative rollback ring and the dedicated DFlash2 plan".to_owned(),
            });
        }
        let path = checkpoint
            .to_str()
            .ok_or_else(|| EngineError::InvalidWeight {
                name: "DFlash2 checkpoint".to_owned(),
                detail: "checkpoint path must be valid UTF-8".to_owned(),
            })?;
        let model = Dflash::load(
            path,
            self.max_context,
            self.slots.len() + self.snapshots.len(),
        )?;
        let taps = DflashTarget::allocate_taps(self.scratch.max_tokens)?;
        let tree_ple = self.ple_ring.as_ref().and_then(|ring| match &ring.source {
            PleSource::Official(official) => unsafe { official.pin_for_tree(&self.model) },
            PleSource::Legacy { .. } => None,
        });
        self.stream.synchronize()?;
        self.graphs.clear();
        self.dflash = Some(DflashTarget {
            model,
            taps,
            tree_ple,
            stochastic_proposals,
        });
        Ok(())
    }

    pub(crate) fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub(crate) fn stochastic_dflash_enabled(&self) -> bool {
        self.dflash
            .as_ref()
            .is_some_and(|draft| draft.stochastic_proposals)
    }

    pub(crate) fn draft_dflash_tree(
        &mut self,
        id: SequenceId,
        anchor: u32,
        tree_temp: f32,
    ) -> Result<Option<crate::speculative::DraftTree>> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let Some(df) = &mut self.dflash else {
            return Ok(None);
        };
        let (raw_ids, raw_parents) = unsafe {
            df.model.draft_tree(
                slot,
                self.slots[slot].pos(),
                anchor,
                self.weights.embed_tokens,
                &self.weights.lm_head,
                &self.stream,
                tree_temp,
            )?
        };
        Ok(crate::speculative::DraftTree::from_raw_nodes(
            &raw_ids,
            &raw_parents,
        ))
    }

    pub(super) fn commit_dflash_tree(
        &mut self,
        slot: usize,
        position: usize,
        path: ion_kernels::ops::TreeAcceptedPath,
    ) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            unsafe {
                df.model
                    .commit_tree(slot, position, df.taps.device_ptr(), path, &self.stream)?;
            }
        }
        Ok(())
    }

    pub(crate) fn draft_dflash(&mut self, id: SequenceId, anchor: u32) -> Result<Vec<u32>> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let Some(df) = &mut self.dflash else {
            return Ok(Vec::new());
        };
        // Both models and the target embedding/head live on this runtime's stream.
        unsafe {
            df.model.draft(
                slot,
                self.slots[slot].pos(),
                anchor,
                self.weights.embed_tokens,
                &self.weights.lm_head,
                &self.stream,
            )
        }
    }

    pub(crate) fn draft_dflash_sparse(
        &mut self,
        id: SequenceId,
        anchor: u32,
        sampling: &SamplingParams,
    ) -> Result<Vec<SparseProposal>> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let Some(df) = &mut self.dflash else {
            return Ok(Vec::new());
        };
        // The target verifier advances this counter only for emitted positions.
        // Computing unused proposal rows does not consume any target randomness.
        let sample = ProposalSampling {
            temperature: sampling.temperature,
            seed: sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
            draws: self.slot_draw_counters[slot],
        };
        unsafe {
            df.model.draft_sparse(
                slot,
                self.slots[slot].pos(),
                anchor,
                self.weights.embed_tokens,
                &self.weights.lm_head,
                &self.stream,
                sample,
            )
        }
    }

    pub(super) fn capture_dflash(&self, layer: usize, rows: usize) -> Result<()> {
        if let Some(df) = &self.dflash
            && let Some(tap) = TAPS.iter().position(|&index| index + 1 == layer)
        {
            // x_norm holds the mixed layer input for all rows. taps is sized with scratch.
            unsafe {
                self.ops.dflash_copy_tap(
                    &self.stream,
                    self.scratch.x_norm.device_ptr(),
                    df.taps.device_ptr(),
                    rows as u32,
                    self.config.hidden_size,
                    tap as u32,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn commit_dflash(
        &mut self,
        slot: usize,
        position: usize,
        row: usize,
        rows: usize,
    ) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            let taps = df
                .taps
                .subregion(row * TAP_ROW_BYTES, rows * TAP_ROW_BYTES)?;
            // Verification writes all tentative taps, but only accepted rows become draft KV.
            unsafe {
                df.model
                    .commit(slot, position, taps.device_ptr(), rows, &self.stream)?;
            }
        }
        Ok(())
    }

    /// Runs a forward pass over `tokens` on slot 0 (with DFlash2 enabled so
    /// `df.taps` is populated at layers 20, 24, 28, 32, and 36) and invokes
    /// `sink` after each chunk with `(taps_bf16_bytes, final_norm_bf16_bytes)`.
    pub fn forward_capture_dflash_taps(
        &mut self,
        tokens: &[u32],
        mut sink: impl FnMut(&[u8], &[u8]) -> Result<()>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.dflash.is_none() {
            return Err(EngineError::InvalidWeight {
                name: "DFlash2 target".to_owned(),
                detail: "enable_dflash must be called before forward_capture_dflash_taps"
                    .to_owned(),
            });
        }
        self.validate_input_tokens_slot(0, tokens)?;
        let h_bytes = self.config.hidden_size as usize * 2;
        for chunk in tokens.chunks(self.scratch.max_tokens) {
            self.forward_chunk_slot(0, chunk, None, None)?;
            let t = chunk.len();
            let tap_bytes = t * TAP_ROW_BYTES;
            let fn_bytes = t * h_bytes;
            let mut tap_buf = vec![0u8; tap_bytes];
            let mut fn_buf = vec![0u8; fn_bytes];
            if let Some(df) = &self.dflash {
                df.taps
                    .subregion(0, tap_bytes)?
                    .read_to_host_on_stream(&mut tap_buf, &self.stream)?;
            }
            self.scratch
                .final_norm
                .subregion(0, fn_bytes)?
                .read_to_host_on_stream(&mut fn_buf, &self.stream)?;
            self.stream.synchronize()?;
            sink(&tap_buf, &fn_buf)?;
        }
        Ok(())
    }
}
