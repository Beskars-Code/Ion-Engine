//! Stage-managed `BLIP-3D` pipeline: a text prompt (or views of an object) to a
//! textured 3D mesh through three cascaded flow stages.
//!
//! One component is resident at a time so the cascade fits 16 GB:
//! 1. The request is encoded once into a [`ConditionRecord`]: for input images,
//!    BiRefNet cuts out the views without alpha, then DINOv3 reads them; then
//!    Qwen3-VL. Each model is dropped after its pass
//! 2. Structure stage: its connector builds the context, the structure flow samples
//!    a 16^3 latent, the structure decoder turns it into a [`SparseStructure`]
//! 3. Geometry stage: the shape flow samples a latent on the occupied cells of the
//!    [`SparseStructure`], the shape decoder turns it into a [`DecodedShape`]
//! 4. Material stage: the texture flow samples a latent on the same cells from the
//!    same noise, reading the shape latent; the texture decoder replays the shape
//!    decoder's subdivision, so its rows are the materials of the shape's voxels
//! 5. On the CPU the mesh is extracted, cleaned and simplified, the materials are
//!    baked into its textures, and the GLB is written

pub mod codes;
pub mod conditioning;
pub mod connector;
pub mod f32_linear;
pub mod flow;
pub mod material_decoder;
pub mod mesh_export;
pub mod preview;
pub mod progress;
pub mod prompt;
pub mod runtime;
pub mod sampler;
pub mod shape_decoder;
pub mod sparse_decoder;
pub mod structure_decoder;
pub mod views;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_hal::Context;
use ion_mesh::voxel::VoxelField;
use ion_model::{
    Blip3dLatentNormalization, Blip3dSparseDecoderConfig, Blip3dStage,
    Blip3dStructureDecoderConfig, ModelManifest, WeightIndex,
};

use self::conditioning::{ConditionRecord, StageCondition, open_encoder};
use self::connector::Connector;
use self::flow::{FlowTransformer, dense_grid_coords};
use self::material_decoder::material_field;
use self::mesh_export::{build_mesh, export_textured};
use self::preview::render_views;
use self::progress::Reporter;
use self::runtime::Blip3dRuntime;
use self::sampler::{GuidanceBranch, SamplerPreset};
use self::shape_decoder::DecodedShape;
use self::sparse_decoder::subdivision::SubdivisionGuide;
use self::sparse_decoder::{SparseDecoder, SparseDecoding};
use self::structure_decoder::{SparseStructure, StructureDecoder};
use crate::error::{EngineError, Result};
use crate::media::codec::encode_png_bytes;
use crate::media::{MediaPipeline, MeshOutput, MeshRequest, ProgressCallback, ProgressStage};

/// Edge length of the dense latent grid the structure flow samples.
const STRUCTURE_LATENT_RES: usize = 16;

/// A flow stage of the cascade with the labels of its progress events.
struct FlowStage {
    stage: Blip3dStage,
    progress: ProgressStage,
    name: &'static str,
}

const STRUCTURE_FLOW: FlowStage = FlowStage {
    stage: Blip3dStage::Structure,
    progress: ProgressStage::SamplingStructure,
    name: "structure",
};
const SHAPE_FLOW: FlowStage = FlowStage {
    stage: Blip3dStage::Shape,
    progress: ProgressStage::SamplingShape,
    name: "shape",
};
const TEXTURE_FLOW: FlowStage = FlowStage {
    stage: Blip3dStage::Texture,
    progress: ProgressStage::SamplingTexture,
    name: "texture",
};

/// A sparse decoder of the cascade with the labels of its progress events.
struct DecoderStage {
    /// The stage whose latent it decodes.
    stage: Blip3dStage,
    component: &'static str,
    progress: ProgressStage,
    name: &'static str,
}

const SHAPE_DECODER: DecoderStage = DecoderStage {
    stage: Blip3dStage::Shape,
    component: "shape_decoder",
    progress: ProgressStage::DecodingShape,
    name: "shape",
};
const TEXTURE_DECODER: DecoderStage = DecoderStage {
    stage: Blip3dStage::Texture,
    component: "tex_decoder",
    progress: ProgressStage::DecodingTexture,
    name: "texture",
};

/// What the GPU stages make of a request: the surface and its materials.
pub struct DecodedAsset {
    pub shape: DecodedShape,
    pub materials: VoxelField,
}

pub struct Blip3dPipeline {
    manifest: ModelManifest,
    ctx: Arc<Context>,
    rt: Blip3dRuntime,
    active_vram: u64,
}

impl Blip3dPipeline {
    pub fn open(manifest: ModelManifest, ctx: Arc<Context>) -> Result<Self> {
        Ok(Self {
            manifest,
            ctx,
            rt: Blip3dRuntime::new()?,
            active_vram: 0,
        })
    }

    /// Runs the GPU stages of a request and stops before the mesh export, for
    /// tools that replay the export on saved outputs.
    pub fn decode(
        &mut self,
        req: &MeshRequest,
        on_progress: Option<&ProgressCallback>,
    ) -> Result<DecodedAsset> {
        let reporter = Reporter::new(Arc::clone(&self.ctx), on_progress, None);
        let result = self.decode_asset(req, &reporter);
        self.finish(&reporter);
        result
    }

    fn finish(&mut self, reporter: &Reporter) {
        let _ = self.rt.ops.release_scratch(&self.rt.stream);
        let _ = self.ctx.synchronize();
        self.active_vram = reporter.vram_bytes().0;
    }

    fn decode_asset(&self, req: &MeshRequest, reporter: &Reporter) -> Result<DecodedAsset> {
        let record = self.encode_condition(req, reporter)?;
        let coords = dense_grid_coords(STRUCTURE_LATENT_RES);
        let latent = self.sample_latent(&STRUCTURE_FLOW, &coords, &[], req, &record, reporter)?;
        let structure = self.decode_structure(&latent, reporter)?;
        report_structure(&structure, reporter)?;
        let cells = &structure.coords;
        if cells.is_empty() {
            return Err(EngineError::InvalidMediaRequest(
                "the coarse shape came out empty for this prompt and seed, try another seed".into(),
            ));
        }

        let shape_latent = self.sample_latent(&SHAPE_FLOW, cells, &[], req, &record, reporter)?;
        let decoding =
            self.decode_sparse(&SHAPE_DECODER, &structure, &shape_latent, None, reporter)?;
        let shape = DecodedShape::from_decoding(decoding)?;

        let texture_latent =
            self.sample_latent(&TEXTURE_FLOW, cells, &shape_latent, req, &record, reporter)?;
        let guide = Some(&shape.guide);
        let decoding = self.decode_sparse(
            &TEXTURE_DECODER,
            &structure,
            &texture_latent,
            guide,
            reporter,
        )?;
        Ok(DecodedAsset {
            materials: material_field(decoding)?,
            shape,
        })
    }

    /// Input images take the place of the prompt when the request has any.
    fn encode_condition(&self, req: &MeshRequest, reporter: &Reporter) -> Result<ConditionRecord> {
        if !req.input_images.is_empty() {
            let announce = |stage, message: &str| reporter.emit(stage, 0, 0, message, None);
            return ConditionRecord::encode_views(
                &self.rt,
                &self.manifest,
                &req.input_images,
                announce,
            );
        }
        reporter.emit(
            ProgressStage::LoadingEncoder,
            0,
            0,
            "Loading Qwen3-VL",
            None,
        );
        let encoder = open_encoder(&self.manifest)?;
        reporter.emit(ProgressStage::EncodingPrompt, 0, 0, "Encoding prompt", None);
        ConditionRecord::encode_text(&self.rt, &encoder, &req.prompt)
    }

    /// Samples the latent of one flow stage over the tokens at `coords`, row-major
    /// `[tokens, out_channels]`, still in the flow's normalized units.
    ///
    /// `known` holds rows the flow reads after each token's own state (the texture
    /// flow reads the shape latent this way), or nothing. The noise depends on the
    /// seed and the latent size alone, so the stages that share a token set start
    /// from the same noise.
    fn sample_latent(
        &self,
        flow_stage: &FlowStage,
        coords: &[[u32; 3]],
        known: &[f32],
        req: &MeshRequest,
        record: &ConditionRecord,
        reporter: &Reporter,
    ) -> Result<Vec<f32>> {
        let FlowStage {
            stage,
            progress,
            name,
        } = *flow_stage;
        let preset = SamplerPreset::requested(stage, record.kind(), &req.sampler);
        // Reported under the sampling stage, so a job's stages only move forward.
        let loading = format!("Loading {name} flow");
        reporter.emit(progress, 0, preset.steps, loading, None);
        let weights =
            WeightIndex::open_files(&self.manifest.component_weight_paths(stage.component())?)?;
        let condition = StageCondition::assemble(&self.rt, &Connector::load(&weights)?, record)?;
        let flow = FlowTransformer::load(&weights, stage)?;
        let session = flow.begin(coords, condition.cond.tokens)?;
        let noise = self
            .rt
            .gaussian_noise(coords.len() * flow.config().out_channels, req.seed)?;
        preset.sample(
            noise,
            |x, t, branch| {
                let context = match branch {
                    GuidanceBranch::Conditional => &condition.cond,
                    GuidanceBranch::Null => &condition.null,
                };
                if known.is_empty() {
                    return flow.velocity(&self.rt, &session, x, t, context);
                }
                let input = join_rows(x, known, coords.len());
                flow.velocity(&self.rt, &session, &input, t, context)
            },
            |step| {
                reporter.check_cancelled()?;
                let message = format!("Sampling {name} {}/{}", step + 1, preset.steps);
                reporter.emit(progress, step, preset.steps, message, None);
                Ok(())
            },
        )
    }

    fn decode_structure(
        &self,
        latent_tokens: &[f32],
        reporter: &Reporter,
    ) -> Result<SparseStructure> {
        reporter.check_cancelled()?;
        reporter.emit(
            ProgressStage::DecodingStructure,
            0,
            0,
            "Decoding structure",
            None,
        );
        let cfg = Blip3dStructureDecoderConfig::from_json(
            &self.manifest.read_component_json("ss_decoder")?,
        )?;
        let resolution = STRUCTURE_LATENT_RES * cfg.upsample_factor();
        let latent = channel_major(latent_tokens, cfg.latent_channels);
        let weights =
            WeightIndex::open_files(&self.manifest.component_weight_paths("ss_decoder")?)?;
        let decoder = StructureDecoder::load(&weights, cfg)?;
        let logits = decoder.decode(&self.rt, &latent, STRUCTURE_LATENT_RES)?;
        Ok(SparseStructure::from_logits(&logits, resolution))
    }

    /// Decodes a sampled latent on the occupied cells of `structure` to rows on the
    /// finest voxel grid. With `guide` the decoder replays that subdivision.
    fn decode_sparse(
        &self,
        decoder_stage: &DecoderStage,
        structure: &SparseStructure,
        latent: &[f32],
        guide: Option<&SubdivisionGuide>,
        reporter: &Reporter,
    ) -> Result<SparseDecoding> {
        let DecoderStage {
            stage,
            component,
            progress,
            name,
        } = *decoder_stage;
        reporter.check_cancelled()?;
        let cfg =
            Blip3dSparseDecoderConfig::from_json(&self.manifest.read_component_json(component)?)?;
        let levels = cfg.model_channels.len() as u32;
        let loading = format!("Loading {name} decoder");
        reporter.emit(progress, 0, levels, loading, None);
        let mut latent = latent.to_vec();
        Blip3dLatentNormalization::load(&self.manifest, stage)?.denormalize(&mut latent);
        let weights = WeightIndex::open_files(&self.manifest.component_weight_paths(component)?)?;
        let decoder = SparseDecoder::load(&weights, cfg)?;
        let mut voxel_counts = Vec::new();
        let on_level = |level: usize, voxels: usize| {
            reporter.check_cancelled()?;
            voxel_counts.push(voxels.to_string());
            let message = format!(
                "Decoding {name} level {}/{levels}: {} voxels",
                level + 1,
                voxel_counts.join(" > ")
            );
            reporter.emit(progress, level as u32, levels, message, None);
            Ok(())
        };
        let cell_resolution = structure.resolution / 2;
        decoder.decode(
            &self.rt,
            &structure.coords,
            cell_resolution,
            &latent,
            guide,
            on_level,
        )
    }
}

/// Appends the row of `known` to each row of `state`: both hold `rows` rows.
fn join_rows(state: &[f32], known: &[f32], rows: usize) -> Vec<f32> {
    state
        .chunks_exact(state.len() / rows)
        .zip(known.chunks_exact(known.len() / rows))
        .flat_map(|(state, known)| state.iter().chain(known).copied())
        .collect()
}

/// Reorders token rows `[tokens, channels]` into the volume layout `[channels, tokens]`.
fn channel_major(tokens: &[f32], channels: usize) -> Vec<f32> {
    let count = tokens.len() / channels;
    (0..channels * count)
        .map(|index| tokens[index % count * channels + index / count])
        .collect()
}

/// Sends the coarse shape to the caller as a preview image with its cell counts.
fn report_structure(structure: &SparseStructure, reporter: &Reporter) -> Result<()> {
    let png = encode_png_bytes(&render_views(structure)?)?;
    let message = format!(
        "Coarse shape: {} of {res}^3 voxels, {} of {half}^3 cells",
        structure.occupied_voxels(),
        structure.coords.len(),
        res = structure.resolution,
        half = structure.resolution / 2,
    );
    reporter.emit(
        ProgressStage::DecodingStructure,
        1,
        1,
        message,
        Some(BASE64.encode(png)),
    );
    Ok(())
}

/// Builds the mesh within the request's triangle budget, bakes the materials onto
/// it and writes the GLB.
fn export_mesh(
    req: &MeshRequest,
    shape: &DecodedShape,
    materials: &VoxelField,
    reporter: &Reporter,
) -> Result<MeshOutput> {
    reporter.check_cancelled()?;
    reporter.emit(ProgressStage::BuildingMesh, 0, 1, "Building mesh", None);
    let built = build_mesh(&shape.grid, req.target_faces)?;
    let message = format!(
        "Mesh: {} triangles ({} extracted, {} after cleanup)",
        built.mesh.triangles.len(),
        built.extracted.triangles.len(),
        built.cleaned_triangles
    );
    reporter.emit(ProgressStage::BuildingMesh, 1, 1, message, None);

    reporter.check_cancelled()?;
    let size = req.texture_size;
    let baking = format!("Baking {size}x{size} textures");
    reporter.emit(ProgressStage::BakingTexture, 0, 1, baking, None);
    let mesh = export_textured(&built, materials, size)?;
    let message = format!(
        "GLB: {:.1} MB, {} vertices, {} triangles",
        mesh.glb.len() as f64 / 1e6,
        mesh.vertices,
        mesh.triangles
    );
    reporter.emit(ProgressStage::BakingTexture, 1, 1, message, None);
    Ok(MeshOutput {
        glb: mesh.glb,
        vertex_count: mesh.vertices as u32,
        face_count: mesh.triangles as u32,
        seed: req.seed,
        elapsed_ms: reporter.elapsed_ms(),
    })
}

impl MediaPipeline for Blip3dPipeline {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    fn active_vram_bytes(&self) -> u64 {
        self.active_vram
    }

    fn generate_mesh(
        &mut self,
        req: &MeshRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<MeshOutput> {
        let reporter = Reporter::new(Arc::clone(&self.ctx), on_progress, cancel);
        let result = self
            .decode_asset(req, &reporter)
            .and_then(|asset| export_mesh(req, &asset.shape, &asset.materials, &reporter));
        self.finish(&reporter);
        result
    }
}
