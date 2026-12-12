use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_model::{Qwen3VlTextConfig, Tokenizer, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::check_cancelled;
use crate::media::qwen3::{Qwen3Text, TextSequence, user_turn};
use crate::media::qwen3_vl::mrope::build_mrope_tables;

pub const FLUX2_MAX_SEQ_LEN: usize = 512;
const FLUX2_TAP_LAYERS: [usize; 3] = [8, 17, 26];

#[derive(Clone, Debug)]
pub struct Flux2PromptEmbeds {
    pub hidden_bf16: Vec<u8>,
    pub seq_len: usize,
    pub joint_dim: usize,
}

pub struct Flux2PromptCache {
    capacity: usize,
    entries: VecDeque<(String, Flux2PromptEmbeds)>,
}

impl Flux2PromptCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(&mut self, prompt: &str) -> Option<Flux2PromptEmbeds> {
        let pos = self.entries.iter().position(|(k, _)| k == prompt)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_front(entry);
        Some(val)
    }

    pub fn insert(&mut self, prompt: &str, val: Flux2PromptEmbeds) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == prompt) {
            self.entries.remove(pos);
        }
        self.entries.push_front((prompt.to_owned(), val));
        while self.entries.len() > self.capacity {
            self.entries.pop_back();
        }
    }
}

pub struct Flux2TextEncoder {
    cfg: Qwen3VlTextConfig,
    tokenizer: Tokenizer,
    weights: WeightIndex,
    pad_token_id: u32,
}

impl Flux2TextEncoder {
    pub fn open(
        cfg: Qwen3VlTextConfig,
        tokenizer_path: &Path,
        weight_paths: &[PathBuf],
    ) -> Result<Self> {
        let max_tap = *FLUX2_TAP_LAYERS.last().unwrap();
        if cfg.num_hidden_layers <= max_tap {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/config.json".into(),
                detail: format!(
                    "Qwen3 text encoder has {} layers, need at least {} for FLUX.2-klein taps",
                    cfg.num_hidden_layers,
                    max_tap + 1
                ),
            });
        }
        let tokenizer = Tokenizer::from_file(tokenizer_path)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let pad_token_id = tokenizer
            .special_token_id("<|endoftext|>")
            .or(cfg.bos_token_id)
            .unwrap_or(151_643);
        Ok(Self {
            cfg,
            tokenizer,
            weights,
            pad_token_id,
        })
    }

    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
    ) -> Result<Flux2PromptEmbeds> {
        let mut embeds = self.encode_prompts(ops, linear, stream, &[prompt], None)?;
        Ok(embeds.pop().expect("one prompt was encoded"))
    }

    pub(super) fn encode_pair(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        positive: &str,
        negative: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Flux2PromptEmbeds, Flux2PromptEmbeds)> {
        if positive == negative {
            let mut embeds = self.encode_prompts(ops, linear, stream, &[positive], cancel)?;
            let embeds = embeds.pop().expect("one prompt was encoded");
            return Ok((embeds.clone(), embeds));
        }
        let mut embeds = self.encode_prompts(ops, linear, stream, &[positive, negative], cancel)?;
        let negative = embeds.pop().expect("negative prompt was encoded");
        let positive = embeds.pop().expect("positive prompt was encoded");
        Ok((positive, negative))
    }

    fn encode_prompts(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompts: &[&str],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<Flux2PromptEmbeds>> {
        let seq_len = FLUX2_MAX_SEQ_LEN;
        let h_dim = self.cfg.hidden_size;
        let text = Qwen3Text {
            cfg: &self.cfg,
            weights: &self.weights,
            prefix: "model.",
            exact_attention: false,
        };
        let mut inputs = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let mut formatted = user_turn(prompt, true);
            formatted.push_str("<think>\n\n</think>\n\n");
            let mut ids = self.tokenizer.encode(&formatted);
            if ids.is_empty() {
                ids.push(self.pad_token_id);
            }
            let attended_tokens = ids.len().min(seq_len);
            ids.resize(seq_len, self.pad_token_id);
            inputs.push((text.embed(None, stream, &ids)?, attended_tokens));
        }

        let positions: Vec<_> = (0..seq_len).map(|i| [i as i32; 3]).collect();
        let rope = build_mrope_tables(
            &positions,
            self.cfg.head_dim,
            self.cfg.rope_theta,
            [self.cfg.head_dim / 2, 0, 0],
            false,
        );
        let layers = FLUX2_TAP_LAYERS[FLUX2_TAP_LAYERS.len() - 1] + 1;
        let mut sequences: Vec<_> = inputs
            .iter_mut()
            .map(|(hidden, attended_tokens)| TextSequence {
                hidden,
                attended_tokens: *attended_tokens,
            })
            .collect();
        let mut outputs: Vec<_> = (0..prompts.len())
            .map(|_| Vec::with_capacity(FLUX2_TAP_LAYERS.len()))
            .collect();
        text.run(
            ops,
            linear,
            stream,
            &mut sequences,
            seq_len,
            rope,
            layers,
            text.slot_bytes(1),
            |idx, sequences| {
                check_cancelled(cancel)?;
                if FLUX2_TAP_LAYERS.contains(&idx) {
                    stream.synchronize()?;
                    for (taps, sequence) in outputs.iter_mut().zip(sequences) {
                        taps.push(sequence.hidden.read_to_vec(seq_len * h_dim * 2)?);
                    }
                }
                Ok(())
            },
        )?;

        Ok(outputs
            .into_iter()
            .map(|taps| {
                let num_taps = taps.len();
                let row_bytes = h_dim * 2;
                let mut out_bf16 = Vec::with_capacity(seq_len * num_taps * row_bytes);
                for tok in 0..seq_len {
                    let start = tok * row_bytes;
                    for tap in &taps {
                        out_bf16.extend_from_slice(&tap[start..start + row_bytes]);
                    }
                }
                Flux2PromptEmbeds {
                    hidden_bf16: out_bf16,
                    seq_len,
                    joint_dim: num_taps * h_dim,
                }
            })
            .collect())
    }
}
