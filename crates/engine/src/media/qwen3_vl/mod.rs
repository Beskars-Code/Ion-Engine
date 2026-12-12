pub mod mrope;
pub mod vision;

use std::path::Path;

use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_kernels::ops::RmsNormArgs;
use ion_model::{ChatMessage, Qwen3VlConfig, Tokenizer, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::ImageBuffer;
use crate::media::qwen3::{Qwen3Text, TextSequence, user_turn};
use crate::media::streaming::GpuBuffer;

use self::mrope::{build_mrope_tables, build_qwen3vl_positions};
use self::vision::{
    EncodedImage, ImageNormalization, PixelWindow, encode_image_vit_with_normalization,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3VlPromptStyle {
    QwenImage21,
    MiniMaxH3,
    Ideogram46T2i,
    Ideogram46I2i,
    /// `BLIP-3D`: one ChatML user turn whose `<|image_pad|>` markers expand to the
    /// matching image's tokens, final-layer hidden states after the final norm.
    Blip3d,
}

impl Qwen3VlPromptStyle {
    fn applies_final_norm(self) -> bool {
        matches!(self, Self::MiniMaxH3 | Self::Blip3d)
    }

    fn pixel_window(self) -> PixelWindow {
        match self {
            Self::Blip3d => PixelWindow::QWEN3_VL,
            _ => PixelWindow::MEDIA_PIPELINE,
        }
    }

    /// BLIP-3D reads the image rows themselves, and FP8 keys and values move
    /// them far more than they move a pooled prompt embedding.
    fn needs_exact_attention(self) -> bool {
        matches!(self, Self::Blip3d)
    }
}

#[derive(Clone, Debug)]
pub struct Qwen3VlOutput {
    pub hidden_bf16: Vec<u8>,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub image_pad_mask: Vec<bool>,
    /// Token id behind each row of `hidden_bf16` (BLIP-3D filters rows by id).
    pub token_ids: Vec<u32>,
    /// Merged token grid `(rows, cols)` of each input image, in prompt order.
    pub image_grids: Vec<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PromptCacheKey {
    prompt: String,
    style: Qwen3VlPromptStyle,
    image_dims: Vec<(u32, u32)>,
    images_hash: u128,
}

impl PromptCacheKey {
    fn new(prompt: &str, images: &[ImageBuffer], style: Qwen3VlPromptStyle) -> Self {
        let image_dims = images.iter().map(|img| (img.width, img.height)).collect();
        let images_hash = hash_images_128(images);
        Self {
            prompt: prompt.to_owned(),
            style,
            image_dims,
            images_hash,
        }
    }
}

fn hash_images_128(images: &[ImageBuffer]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0xaf63_dc4c_8601_ec8c;
    for img in images {
        for b in img
            .width
            .to_le_bytes()
            .into_iter()
            .chain(img.height.to_le_bytes())
        {
            h1 = (h1 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01e5);
        }
        let mut chunks = img.rgba.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            h1 = (h1 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ word.rotate_left(29)).wrapping_mul(0x0000_0100_0000_01e5);
        }
        for &b in chunks.remainder() {
            h1 = (h1 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01e5);
        }
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

pub struct PromptCache {
    capacity: usize,
    entries: std::collections::VecDeque<(PromptCacheKey, Qwen3VlOutput)>,
}

impl PromptCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: std::collections::VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(
        &mut self,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
    ) -> Option<Qwen3VlOutput> {
        self.lookup(&PromptCacheKey::new(prompt, images, style))
    }

    fn lookup(&mut self, key: &PromptCacheKey) -> Option<Qwen3VlOutput> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_front(entry);
        Some(val)
    }

    pub fn insert(
        &mut self,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
        val: Qwen3VlOutput,
    ) {
        self.store(PromptCacheKey::new(prompt, images, style), val);
    }

    fn store(&mut self, key: PromptCacheKey, val: Qwen3VlOutput) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        self.entries.push_front((key, val));
        while self.entries.len() > self.capacity {
            self.entries.pop_back();
        }
    }

    pub(super) fn lookup_pair(
        &mut self,
        positive: &str,
        negative: Option<&str>,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
    ) -> PromptPair {
        let pos_key = PromptCacheKey::new(positive, images, style);
        let neg_key = negative.map(|prompt| PromptCacheKey {
            prompt: prompt.to_owned(),
            style,
            image_dims: pos_key.image_dims.clone(),
            images_hash: pos_key.images_hash,
        });
        let pos = self.lookup(&pos_key);
        let neg = neg_key.as_ref().map(|key| self.lookup(key));
        match (pos, neg) {
            (Some(pos), None) => PromptPair::Ready(pos, None),
            (Some(pos), Some(Some(neg))) => PromptPair::Ready(pos, Some(neg)),
            (pos, neg) => PromptPair::Pending(PendingPromptPair {
                positive: (pos_key, pos),
                negative: neg_key.map(|key| (key, neg.flatten())),
            }),
        }
    }

    pub(super) fn encode_pair(
        &mut self,
        pending: PendingPromptPair,
        mut encode: impl FnMut(&str) -> Result<Qwen3VlOutput>,
    ) -> Result<(Qwen3VlOutput, Option<Qwen3VlOutput>)> {
        let mut resolve = |(key, cached): (PromptCacheKey, Option<Qwen3VlOutput>)| -> Result<_> {
            if let Some(output) = cached {
                return Ok(output);
            }
            let output = encode(&key.prompt)?;
            self.store(key, output.clone());
            Ok(output)
        };
        let pos = resolve(pending.positive)?;
        let neg = pending.negative.map(resolve).transpose()?;
        Ok((pos, neg))
    }
}

pub(super) enum PromptPair {
    Ready(Qwen3VlOutput, Option<Qwen3VlOutput>),
    Pending(PendingPromptPair),
}

pub(super) struct PendingPromptPair {
    positive: (PromptCacheKey, Option<Qwen3VlOutput>),
    negative: Option<(PromptCacheKey, Option<Qwen3VlOutput>)>,
}

pub struct Qwen3VlEncoder {
    cfg: Qwen3VlConfig,
    tokenizer: Tokenizer,
    image_normalization: ImageNormalization,
    weights: WeightIndex,
    effective_layers: usize,
    visual_prefix: &'static str,
    text_prefix: &'static str,
}

impl Qwen3VlEncoder {
    pub fn open(
        cfg: Qwen3VlConfig,
        tokenizer_path: &Path,
        weight_paths: &[std::path::PathBuf],
        num_layers_override: Option<usize>,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)?;
        let image_normalization = ImageNormalization::load(tokenizer_path)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let effective_layers = cfg.effective_text_layers(num_layers_override);
        let visual_prefix = if weights.contains("model.visual.patch_embed.proj.weight") {
            "model.visual."
        } else {
            "visual."
        };
        let text_prefix =
            if weights.contains("model.language_model.layers.0.input_layernorm.weight") {
                "model.language_model."
            } else {
                "model."
            };
        Ok(Self {
            cfg,
            tokenizer,
            image_normalization,
            weights,
            effective_layers,
            visual_prefix,
            text_prefix,
        })
    }

    pub fn config(&self) -> &Qwen3VlConfig {
        &self.cfg
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
    ) -> Result<Qwen3VlOutput> {
        let mut encoded_imgs = Vec::with_capacity(images.len());
        for img in images {
            encoded_imgs.push(encode_image_vit_with_normalization(
                &self.cfg.vision_config,
                &self.weights,
                self.visual_prefix,
                ops,
                linear,
                stream,
                img,
                self.image_normalization,
                style.pixel_window(),
            )?);
        }

        let (token_ids, drop_prefix) = self.build_token_sequence(prompt, &encoded_imgs, style)?;
        let seq_len = token_ids.len();
        let h_dim = self.cfg.text_config.hidden_size;

        let mut hidden = self.text().embed(Some(ops), stream, &token_ids)?;

        let image_positions =
            self.inject_visual_tokens(stream, &mut hidden, &token_ids, &encoded_imgs)?;

        let grids: Vec<_> = encoded_imgs
            .iter()
            .map(|e| (e.grid_t, e.merged_h, e.merged_w))
            .collect();
        let positions = build_qwen3vl_positions(&token_ids, self.cfg.image_token_id, &grids);
        let tc = &self.cfg.text_config;
        let text = Qwen3Text {
            exact_attention: style.needs_exact_attention(),
            ..self.text()
        };
        let norm_buf = text.run(
            ops,
            linear,
            stream,
            &mut [TextSequence {
                hidden: &mut hidden,
                attended_tokens: seq_len,
            }],
            seq_len,
            self.rope(&positions),
            self.effective_layers,
            text.slot_bytes(self.effective_layers),
            |idx, sequences| {
                let hidden = &mut *sequences[0].hidden;
                if idx < self.cfg.vision_config.deepstack_visual_indexes.len()
                    && !image_positions.is_empty()
                {
                    self.add_deepstack_layer(stream, hidden, &image_positions, &encoded_imgs, idx)?;
                }
                Ok(())
            },
        )?;

        let final_norm_key = format!("{}norm.weight", self.text_prefix);
        if style.applies_final_norm() {
            if let Some(nw) = load_optional_bf16_vec(&self.weights, &final_norm_key, h_dim)? {
                unsafe {
                    ops.rmsnorm(
                        stream,
                        RmsNormArgs {
                            x: hidden.ptr(),
                            weight: nw.ptr(),
                            out: norm_buf.ptr(),
                            rows: seq_len as u32,
                            dim: h_dim as u32,
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                }
                stream.synchronize()?;
                let raw = norm_buf.read_to_vec(seq_len * h_dim * 2)?;
                return Ok(self.slice_output(raw, &token_ids, drop_prefix, &encoded_imgs));
            }
        }

        stream.synchronize()?;
        let raw = hidden.read_to_vec(seq_len * h_dim * 2)?;
        Ok(self.slice_output(raw, &token_ids, drop_prefix, &encoded_imgs))
    }

    fn slice_output(
        &self,
        raw: Vec<u8>,
        token_ids: &[u32],
        drop_prefix: usize,
        imgs: &[EncodedImage],
    ) -> Qwen3VlOutput {
        let hidden_size = self.cfg.text_config.hidden_size;
        let start = drop_prefix.min(token_ids.len());
        let token_ids = token_ids[start..].to_vec();
        Qwen3VlOutput {
            hidden_bf16: raw[start * hidden_size * 2..].to_vec(),
            seq_len: token_ids.len(),
            hidden_size,
            image_pad_mask: token_ids.iter().map(|&t| t == self.cfg.image_token_id).collect(),
            token_ids,
            image_grids: imgs.iter().map(|img| (img.merged_h, img.merged_w)).collect(),
        }
    }

    pub fn encode_ideogram46_taps(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
        add_generation_prompt: bool,
        tap_layers: &[usize],
    ) -> Result<Qwen3VlOutput> {
        let token_ids = self
            .tokenizer
            .encode(&user_turn(prompt, add_generation_prompt));
        let seq_len = token_ids.len();
        if seq_len > 2048 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "Ideogram-4.6 prompt has {seq_len} tokens, exceeds the 2048 token limit"
            )));
        }
        let h_dim = self.cfg.text_config.hidden_size;
        let max_tap = tap_layers.iter().copied().max().unwrap_or(0);
        if max_tap >= self.effective_layers {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/config.json".into(),
                detail: format!(
                    "Qwen3-VL has {} layers, need at least {} for Ideogram-4.6 taps",
                    self.effective_layers,
                    max_tap + 1
                ),
            });
        }

        let mut hidden = self.text().embed(Some(ops), stream, &token_ids)?;
        let positions: Vec<_> = (0..seq_len).map(|i| [i as i32; 3]).collect();
        let layers = max_tap + 1;
        let text = self.text();
        let mut captured = std::collections::HashMap::with_capacity(tap_layers.len());
        text.run(
            ops,
            linear,
            stream,
            &mut [TextSequence {
                hidden: &mut hidden,
                attended_tokens: seq_len,
            }],
            seq_len,
            self.rope(&positions),
            layers,
            text.slot_bytes(layers),
            |idx, sequences| {
                let hidden = &mut *sequences[0].hidden;
                if tap_layers.contains(&idx) {
                    stream.synchronize()?;
                    captured.insert(idx, hidden.read_to_vec(seq_len * h_dim * 2)?);
                }
                Ok(())
            },
        )?;

        let num_taps = tap_layers.len();
        let ordered_taps: Vec<&[u8]> = tap_layers
            .iter()
            .map(|idx| captured[idx].as_slice())
            .collect();
        let mut packed = Vec::with_capacity(seq_len * h_dim * num_taps * 2);
        for tok in 0..seq_len {
            let tok_base = tok * h_dim;
            for h in 0..h_dim {
                let byte_off = (tok_base + h) * 2;
                for tap in &ordered_taps {
                    packed.push(tap[byte_off]);
                    packed.push(tap[byte_off + 1]);
                }
            }
        }

        Ok(Qwen3VlOutput {
            hidden_bf16: packed,
            seq_len,
            hidden_size: h_dim * num_taps,
            image_pad_mask: vec![false; seq_len],
            token_ids,
            image_grids: Vec::new(),
        })
    }

    fn build_token_sequence(
        &self,
        prompt: &str,
        imgs: &[EncodedImage],
        style: Qwen3VlPromptStyle,
    ) -> Result<(Vec<u32>, usize)> {
        let safe_prompt = if prompt.is_empty() { " " } else { prompt };
        let sequence = match style {
            Qwen3VlPromptStyle::QwenImage21 => {
                let sys =
                    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
                let sys_tokens = self.tokenizer.encode(sys);
                let mut ids = sys_tokens.clone();
                ids.extend(self.tokenizer.encode("<|im_start|>user\n"));
                for (i, img) in imgs.iter().enumerate() {
                    ids.extend(self.tokenizer.encode(&format!("<image{}>", i + 1)));
                    ids.push(self.cfg.vision_start_token_id);
                    ids.extend(std::iter::repeat_n(
                        self.cfg.image_token_id,
                        img.merged_tokens(),
                    ));
                    ids.push(self.cfg.vision_end_token_id);
                }
                ids.extend(self.tokenizer.encode(safe_prompt));
                ids.extend(self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));
                (ids, sys_tokens.len())
            }
            Qwen3VlPromptStyle::MiniMaxH3
            | Qwen3VlPromptStyle::Ideogram46T2i
            | Qwen3VlPromptStyle::Ideogram46I2i => {
                let mut ids = Vec::new();
                for (i, img) in imgs.iter().enumerate() {
                    ids.extend(self.tokenizer.encode(&format!("<Picture {}>", i + 1)));
                    ids.push(self.cfg.vision_start_token_id);
                    ids.extend(std::iter::repeat_n(
                        self.cfg.image_token_id,
                        img.merged_tokens(),
                    ));
                    ids.push(self.cfg.vision_end_token_id);
                }
                let cleaned = safe_prompt.replace("\\(", "(").replace("\\)", ")");
                ids.extend(self.tokenizer.encode(&cleaned));
                if ids.is_empty() {
                    ids.push(self.cfg.text_config.bos_token_id.unwrap_or(151_643));
                }
                (ids, 0)
            }
            Qwen3VlPromptStyle::Blip3d => (self.build_chat_turn_tokens(prompt, imgs)?, 0),
        };
        Ok(sequence)
    }

    /// Tokenizes one ChatML user turn plus the generation prompt (the released
    /// Qwen3-VL template adds no default system turn) and expands the k-th
    /// `<|image_pad|>` marker to the k-th image's merged token count.
    fn build_chat_turn_tokens(&self, content: &str, imgs: &[EncodedImage]) -> Result<Vec<u32>> {
        let turn = ChatMessage {
            role: "user".to_owned(),
            content: content.to_owned(),
        };
        let rendered = self.tokenizer.format_chat(&[turn], true);
        let mut remaining = imgs.iter();
        let mut ids = Vec::new();
        for id in self.tokenizer.encode(&rendered) {
            if id != self.cfg.image_token_id {
                ids.push(id);
                continue;
            }
            let img = remaining.next().ok_or_else(|| {
                EngineError::InvalidMediaRequest(
                    "prompt holds more <|image_pad|> markers than input images".into(),
                )
            })?;
            ids.extend(std::iter::repeat_n(id, img.merged_tokens()));
        }
        if remaining.next().is_some() {
            return Err(EngineError::InvalidMediaRequest(
                "prompt holds fewer <|image_pad|> markers than input images".into(),
            ));
        }
        Ok(ids)
    }

    fn inject_visual_tokens(
        &self,
        stream: &Stream,
        hidden: &mut GpuBuffer,
        token_ids: &[u32],
        imgs: &[EncodedImage],
    ) -> Result<Vec<usize>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let positions: Vec<usize> = token_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &tid)| (tid == self.cfg.image_token_id).then_some(i))
            .collect();
        let h_dim = self.cfg.text_config.hidden_size;
        let row_bytes = h_dim * 2;
        stream.synchronize()?;
        let mut host = hidden.read_to_vec(token_ids.len() * row_bytes)?;
        let mut cursor = 0usize;
        for img in imgs {
            let count = img.merged_tokens();
            for j in 0..count {
                if let Some(&pos) = positions.get(cursor) {
                    let src = &img.merged_bf16[j * row_bytes..(j + 1) * row_bytes];
                    host[pos * row_bytes..(pos + 1) * row_bytes].copy_from_slice(src);
                }
                cursor += 1;
            }
        }
        hidden.write_from_host_on_stream(stream, &host)?;
        Ok(positions)
    }

    fn add_deepstack_layer(
        &self,
        stream: &Stream,
        hidden: &mut GpuBuffer,
        positions: &[usize],
        imgs: &[EncodedImage],
        ds_idx: usize,
    ) -> Result<()> {
        let h_dim = self.cfg.text_config.hidden_size;
        let row_bytes = h_dim * 2;
        stream.synchronize()?;
        let total_rows = hidden.bytes() / row_bytes;
        let mut host = hidden.read_to_vec(total_rows * row_bytes)?;
        let mut cursor = 0usize;
        for img in imgs {
            let Some(ds_bytes) = img.deepstack_bf16.get(ds_idx) else {
                continue;
            };
            for j in 0..img.merged_tokens() {
                if let Some(&pos) = positions.get(cursor) {
                    add_bf16_row_inplace(
                        &mut host[pos * row_bytes..(pos + 1) * row_bytes],
                        &ds_bytes[j * row_bytes..(j + 1) * row_bytes],
                    );
                }
                cursor += 1;
            }
        }
        hidden.write_from_host_on_stream(stream, &host)?;
        Ok(())
    }

    fn text(&self) -> Qwen3Text<'_> {
        Qwen3Text {
            cfg: &self.cfg.text_config,
            weights: &self.weights,
            prefix: self.text_prefix,
            exact_attention: false,
        }
    }

    fn rope(&self, positions: &[[i32; 3]]) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg.text_config;
        let (section, interleaved) = cfg.rope_scaling.as_ref().map_or(([24, 20, 20], true), |r| {
            (r.mrope_section, r.mrope_interleaved)
        });
        build_mrope_tables(
            positions,
            cfg.head_dim,
            cfg.rope_theta,
            section,
            interleaved,
        )
    }
}

fn load_optional_bf16_vec(
    weights: &WeightIndex,
    key: &str,
    expected_len: usize,
) -> Result<Option<GpuBuffer>> {
    if weights.tensor(key).is_none() {
        return Ok(None);
    }
    Ok(Some(crate::media::streaming::load_bf16_vec_checked(
        weights,
        key,
        expected_len,
    )?))
}

fn add_bf16_row_inplace(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let a = f32::from_bits((u16::from_le_bytes([d[0], d[1]]) as u32) << 16);
        let b = f32::from_bits((u16::from_le_bytes([s[0], s[1]]) as u32) << 16);
        let sum = a + b;
        let bits = sum
            .to_bits()
            .wrapping_add(0x7FFF + ((sum.to_bits() >> 16) & 1));
        d.copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
}
