use ion_hal::{Region, Stream};

use super::super::ple::bf16_bytes_to_f32;
use super::super::scratch::ForwardScratch;
use super::super::state::PinnedU32Upload;
use super::dflash_target::DflashTarget;
use super::ple::PleAsyncRing;
use super::{CapturedTensor, Qwen4Runtime};

use crate::error::Result;

pub(super) type MoeCaptureCallback<'a> =
    &'a mut dyn FnMut(usize, &[u8], &[u8], &[u8]) -> Result<()>;

pub(super) type DenseCaptureCallback<'a> = &'a mut dyn FnMut(&str, &[u8]) -> Result<()>;

pub(super) enum CalibrationCapture<'a> {
    Moe(MoeCaptureCallback<'a>),
    Dense(DenseCaptureCallback<'a>),
}

pub(super) fn capture_dense_input(
    stream: &Stream,
    region: &Region,
    name: &str,
    rows: usize,
    cols: usize,
    sink: &mut DenseCaptureCallback<'_>,
) -> Result<()> {
    let mut raw = vec![0u8; rows * cols * 2];
    region.read_to_host_on_stream(&mut raw, stream)?;
    sink(name, &raw)
}

pub(super) fn capture_bf16(
    stream: &Stream,
    region: &Region,
    name: &str,
    shape: &[u64],
    sink: &mut Vec<CapturedTensor>,
) -> Result<()> {
    let elems: usize = shape.iter().map(|&d| d as usize).product();
    let mut raw = vec![0u8; elems * 2];
    region.read_to_host_on_stream(&mut raw, stream)?;
    sink.push(CapturedTensor {
        name: name.to_owned(),
        shape: shape.to_vec(),
        data_f32: bf16_bytes_to_f32(&raw),
    });
    Ok(())
}

impl Qwen4Runtime {
    pub fn forward_capture_moe_inputs(
        &mut self,
        tokens: &[u32],
        mut sink: impl FnMut(usize, &[u8], &[u8], &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.forward_capture_calibration(tokens, &mut CalibrationCapture::Moe(&mut sink))
    }

    pub fn forward_capture_dense_inputs(
        &mut self,
        tokens: &[u32],
        mut sink: impl FnMut(&str, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.forward_capture_calibration(tokens, &mut CalibrationCapture::Dense(&mut sink))
    }

    fn forward_capture_calibration(
        &mut self,
        tokens: &[u32],
        capture: &mut CalibrationCapture<'_>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_input_tokens_slot(0, tokens)?;
        for chunk in tokens.chunks(self.scratch.max_tokens) {
            self.forward_chunk_slot(0, chunk, None, Some(capture))?;
        }
        Ok(())
    }

    pub fn forward_with_capture(&mut self, tokens: &[u32]) -> Result<Vec<CapturedTensor>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_input_tokens_slot(0, tokens)?;
        let rows = tokens.len().max(self.scratch.max_tokens);
        if tokens.len() > self.scratch.max_tokens
            || tokens.len() * self.config.vocab_size as usize * 2 > self.scratch.logits.bytes()
        {
            self.stream.synchronize()?;
            self.graphs.clear();
            if rows > self.scratch.max_tokens
                && let Some(ring) = &mut self.ple_ring
            {
                ring.sync_all()?;
                *ring = PleAsyncRing::new(ring.source.clone(), ring.row_dim, rows)?;
            }
            let stage_prec = self
                .scratch
                .qsa_kv_stage
                .as_ref()
                .map(|_| self.kv_precision);
            self.prefill_inputs = [PinnedU32Upload::new(rows)?, PinnedU32Upload::new(rows)?];
            self.scratch =
                ForwardScratch::new(&self.config, rows, self.max_context, rows, stage_prec)?;
            if let Some(df) = &mut self.dflash {
                df.taps = DflashTarget::allocate_taps(rows)?;
            }
        }
        let mut captured = Vec::with_capacity(3 + 2 * self.config.layers.len());
        self.forward_chunk_slot(0, tokens, Some(&mut captured), None)?;
        Ok(captured)
    }
}
