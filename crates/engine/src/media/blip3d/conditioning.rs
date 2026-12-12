//! Turns a request into the context tokens a flow stage attends to.
//!
//! One encoding pass per request yields a [`ConditionRecord`]: the Qwen rows and,
//! for image requests, the DINOv3 rows of every view. Every stage then runs its
//! own connector and codes over that record to get a [`StageCondition`].

use ion_model::{DinoV3Config, ModelManifest, Qwen3VlConfig, WeightIndex};

use super::codes::{ConditionCodes, Segment};
use super::connector::Connector;
use super::prompt::{StructuralFilter, image_prompt, text_prompt};
use super::runtime::Blip3dRuntime;
use super::sampler::ConditionKind;
use super::views::{DINO_SIZE, PreparedView, prepare_views};
use crate::error::{EngineError, Result};
use crate::media::birefnet::BiRefNet;
use crate::media::dinov3::DinoV3Encoder;
use crate::media::qwen3_vl::{Qwen3VlEncoder, Qwen3VlOutput, Qwen3VlPromptStyle};
use crate::media::streaming::{GpuBuffer, f32_to_bf16_bytes};
use crate::media::{ImageBuffer, ProgressStage};

/// Opens the Qwen3-VL model that reads the request.
pub fn open_encoder(manifest: &ModelManifest) -> Result<Qwen3VlEncoder> {
    let component = manifest.component("text_encoder")?;
    let cfg = Qwen3VlConfig::from_json(&manifest.read_component_json("text_encoder")?)?;
    let tokenizer = manifest
        .component("tokenizer")?
        .path
        .as_deref()
        .map(|path| manifest.resolve_path(path))
        .ok_or_else(|| EngineError::InvalidMediaRequest("missing tokenizer path".into()))?;
    let weights = manifest.component_weight_paths("text_encoder")?;
    Qwen3VlEncoder::open(cfg, &tokenizer, &weights, component.num_layers_override)
}

/// Where a Qwen image token sits: its view and the center of its cell in that
/// view's token grid, both coordinates in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCell {
    pub view: usize,
    pub row: f32,
    pub col: f32,
}

/// The image half of a record.
pub struct ViewRecord {
    /// Number of input views.
    pub count: usize,
    /// DINOv3 rows of every view, view after view, row-major `[count * rows per view, dim]`.
    pub dino: Vec<f32>,
    /// One entry per Qwen row: the cell of an image token, `None` for a text token.
    pub cells: Vec<Option<ViewCell>>,
}

/// What the encoders made of one request, with the chat scaffolding rows removed.
pub struct ConditionRecord {
    /// Qwen rows, row-major `[tokens, hidden_size]` BF16.
    pub hidden_bf16: Vec<u8>,
    pub tokens: usize,
    pub hidden_size: usize,
    /// Present when the request conditions on images.
    pub views: Option<ViewRecord>,
}

impl ConditionRecord {
    pub fn encode_text(
        rt: &Blip3dRuntime,
        encoder: &Qwen3VlEncoder,
        caption: &str,
    ) -> Result<Self> {
        let encoded = encoder.encode(
            &rt.ops,
            &rt.linear,
            &rt.stream,
            &text_prompt(caption),
            &[],
            Qwen3VlPromptStyle::Blip3d,
        )?;
        let (hidden_bf16, is_image) = content_rows(encoder, &encoded);
        Ok(Self {
            tokens: is_image.len(),
            hidden_size: encoded.hidden_size,
            hidden_bf16,
            views: None,
        })
    }

    /// Encodes one to four views of an object. Each encoder is loaded, run and
    /// dropped in turn; `announce` hears every step before it starts.
    pub fn encode_views(
        rt: &Blip3dRuntime,
        manifest: &ModelManifest,
        images: &[ImageBuffer],
        announce: impl Fn(ProgressStage, &str),
    ) -> Result<Self> {
        let views = prepare_views(images, || background_remover(rt, manifest, &announce))?;
        announce(ProgressStage::LoadingEncoder, "Loading DINOv3");
        let dino_encoder = open_dino_encoder(manifest)?;
        announce(ProgressStage::EncodingPrompt, "Encoding views with DINOv3");
        let dino = dino_rows(rt, &dino_encoder, &views)?;
        drop(dino_encoder);

        announce(ProgressStage::LoadingEncoder, "Loading Qwen3-VL");
        let encoder = open_encoder(manifest)?;
        announce(
            ProgressStage::EncodingPrompt,
            "Encoding views with Qwen3-VL",
        );
        let frames: Vec<ImageBuffer> = views.into_iter().map(|view| view.qwen).collect();
        let encoded = encoder.encode(
            &rt.ops,
            &rt.linear,
            &rt.stream,
            &image_prompt(frames.len()),
            &frames,
            Qwen3VlPromptStyle::Blip3d,
        )?;
        let (hidden_bf16, is_image) = content_rows(&encoder, &encoded);
        let mut cells = view_cells(&encoded.image_grids);
        Ok(Self {
            tokens: is_image.len(),
            hidden_size: encoded.hidden_size,
            hidden_bf16,
            views: Some(ViewRecord {
                count: frames.len(),
                dino,
                cells: is_image
                    .iter()
                    .map(|image| image.then(|| cells.next()).flatten())
                    .collect(),
            }),
        })
    }

    /// Which guidance settings the samplers use for this record.
    pub fn kind(&self) -> ConditionKind {
        match self.views {
            Some(_) => ConditionKind::Image,
            None => ConditionKind::Text,
        }
    }
}

/// Loads BiRefNet and returns what cuts one view out with it; the model stays
/// on the GPU as long as that lives.
pub fn background_remover<'a>(
    rt: &'a Blip3dRuntime,
    manifest: &ModelManifest,
    announce: &'a impl Fn(ProgressStage, &str),
) -> Result<impl Fn(&ImageBuffer) -> Result<ImageBuffer> + 'a> {
    announce(ProgressStage::RemovingBackground, "Loading BiRefNet");
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("background_remover")?)?;
    let model = BiRefNet::load(&weights)?;
    Ok(move |image: &ImageBuffer| {
        announce(ProgressStage::RemovingBackground, "Removing background");
        model.cut_out(&rt.ops, rt.linear.cublas(), &rt.stream, image)
    })
}

/// Opens the DINOv3 model that reads the object crops.
pub fn open_dino_encoder(manifest: &ModelManifest) -> Result<DinoV3Encoder> {
    let cfg = DinoV3Config::from_json(&manifest.read_component_json("image_encoder")?)?;
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("image_encoder")?)?;
    DinoV3Encoder::load(cfg, &weights)
}

/// DINOv3 rows of every view, view after view.
pub fn dino_rows(
    rt: &Blip3dRuntime,
    encoder: &DinoV3Encoder,
    views: &[PreparedView],
) -> Result<Vec<f32>> {
    let mut rows = Vec::new();
    for view in views {
        rows.extend(encoder.encode(
            &rt.ops, &rt.linear, &rt.stream, &view.dino, DINO_SIZE, DINO_SIZE,
        )?);
    }
    Ok(rows)
}

/// The Qwen rows that are conditioning rather than chat scaffolding, and for
/// each of them whether it is an image token.
fn content_rows(encoder: &Qwen3VlEncoder, encoded: &Qwen3VlOutput) -> (Vec<u8>, Vec<bool>) {
    let filter = StructuralFilter::new(encoder.tokenizer());
    let rows = encoded.hidden_bf16.chunks_exact(encoded.hidden_size * 2);
    let tokens = encoded.token_ids.iter().zip(&encoded.image_pad_mask);
    let kept = tokens.zip(rows).filter(|((id, _), _)| filter.keeps(**id));
    let (mut hidden_bf16, mut is_image) = (Vec::new(), Vec::new());
    for ((_, image), row) in kept {
        hidden_bf16.extend_from_slice(row);
        is_image.push(*image);
    }
    (hidden_bf16, is_image)
}

/// Cells of every image token in prompt order, raster order inside each view's
/// `(rows, cols)` grid.
fn view_cells(grids: &[(usize, usize)]) -> impl Iterator<Item = ViewCell> + '_ {
    grids.iter().enumerate().flat_map(|(view, &(rows, cols))| {
        (0..rows * cols).map(move |index| ViewCell {
            view,
            row: ((index / cols) as f32 + 0.5) / rows as f32,
            col: ((index % cols) as f32 + 0.5) / cols as f32,
        })
    })
}

/// One context sequence on the GPU, row-major `[tokens, cond_channels]` BF16.
pub struct ContextTokens {
    pub buf: GpuBuffer,
    pub tokens: usize,
}

impl ContextTokens {
    fn upload(rows: &[f32], width: usize) -> Result<Self> {
        Ok(Self {
            buf: GpuBuffer::from_bytes(&f32_to_bf16_bytes(rows))?,
            tokens: rows.len() / width,
        })
    }
}

/// What one flow stage attends to: the conditional sequence and its guidance null twin.
pub struct StageCondition {
    pub cond: ContextTokens,
    pub null: ContextTokens,
}

impl StageCondition {
    /// Lays out the DINOv3 rows of every view, then the Qwen rows.
    ///
    /// The null twin has the same length: its Qwen rows are the connector run on
    /// zeroed hidden states plus the same codes, its DINOv3 rows are all zero.
    pub fn assemble(
        rt: &Blip3dRuntime,
        connector: &Connector,
        record: &ConditionRecord,
    ) -> Result<Self> {
        let width = connector.config().dim;
        let zeros = vec![0u8; record.hidden_bf16.len()];
        let qwen = qwen_context(rt, connector, record, &record.hidden_bf16)?;
        let null_qwen = qwen_context(rt, connector, record, &zeros)?;
        let dino = match &record.views {
            Some(views) => dino_context(connector.codes(), views, width)?,
            None => Vec::new(),
        };
        let null_dino = vec![0.0; dino.len()];
        Ok(Self {
            cond: ContextTokens::upload(&[dino, qwen].concat(), width)?,
            null: ContextTokens::upload(&[null_dino, null_qwen].concat(), width)?,
        })
    }
}

/// Connector output for `hidden_bf16` with the codes of every row added.
fn qwen_context(
    rt: &Blip3dRuntime,
    connector: &Connector,
    record: &ConditionRecord,
    hidden_bf16: &[u8],
) -> Result<Vec<f32>> {
    let codes = connector.codes();
    let width = connector.config().dim;
    let mut rows = connector.forward(rt, hidden_bf16, record.tokens)?;
    if let Some(views) = &record.views {
        for (row, cell) in rows.chunks_exact_mut(width).zip(&views.cells) {
            let Some(cell) = cell else { continue };
            // Views are told apart only when there are several.
            if views.count > 1 {
                add_code(row, codes.view(cell.view)?);
            }
            add_code(row, &codes.patch(cell.row, cell.col));
        }
    }
    for row in rows.chunks_exact_mut(width) {
        add_code(row, codes.segment(Segment::Qwen));
    }
    Ok(rows)
}

/// DINOv3 rows with their view and segment codes; they bypass the connector.
fn dino_context(codes: &ConditionCodes, views: &ViewRecord, width: usize) -> Result<Vec<f32>> {
    let per_view = views.dino.len() / views.count.max(1);
    if views.count == 0 || per_view == 0 || per_view % width != 0 {
        return Err(EngineError::InvalidMediaRequest(format!(
            "{} DINOv3 values do not split into {} views of {width}-wide rows",
            views.dino.len(),
            views.count
        )));
    }
    let mut rows = views.dino.clone();
    for (view, view_rows) in rows.chunks_exact_mut(per_view).enumerate() {
        let view_code = codes.view(view)?;
        for row in view_rows.chunks_exact_mut(width) {
            add_code(row, view_code);
            add_code(row, codes.segment(Segment::Dino));
        }
    }
    Ok(rows)
}

fn add_code(row: &mut [f32], code: &[f32]) {
    for (value, offset) in row.iter_mut().zip(code) {
        *value += offset;
    }
}
