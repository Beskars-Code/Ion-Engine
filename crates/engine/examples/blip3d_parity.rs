//! Dev tool: runs each BLIP-3D structure component on the inputs of the fp32
//! reference dumps and writes its outputs next to them for comparison.
//!
//! `cargo run --release -p ion-engine --example blip3d_parity -- <models_root> <reference_dir> <out_dir> [view.png ...]`
//!
//! With views, it dumps the image conditioning of those views instead (one to
//! four RGBA images, the inputs of the `img_` reference scripts).
//!
//! Tensors are raw little-endian `f32` files (`dec_coords` is `i32`), the format
//! of the reference scripts.

use std::error::Error;
use std::path::Path;

use ion_engine::media::blip3d::conditioning::{
    ConditionRecord, ContextTokens, StageCondition, ViewRecord, background_remover, open_encoder,
};
use ion_engine::media::blip3d::connector::Connector;
use ion_engine::media::blip3d::flow::{FlowTransformer, dense_grid_coords};
use ion_engine::media::blip3d::runtime::Blip3dRuntime;
use ion_engine::media::blip3d::sparse_decoder::SparseDecoder;
use ion_engine::media::blip3d::sparse_decoder::blocks::{ConvNextBlock, UpBlock};
use ion_engine::media::blip3d::sparse_decoder::subdivision::SubdivisionGuide;
use ion_engine::media::blip3d::sparse_decoder::voxels::{SparseConv, SparsePass, VoxelLevel};
use ion_engine::media::blip3d::structure_decoder::{SparseStructure, StructureDecoder};
use ion_engine::media::blip3d::views::prepare_views;
use ion_engine::media::codec::load_image_file;
use ion_engine::media::streaming::{GpuBuffer, bf16_bytes_to_f32, f32_to_bf16_bytes};
use ion_engine::media::{ImageBuffer, ProgressStage};
use ion_engine::registry::ModelRegistry;
use ion_hal::Context;
use ion_model::{
    Blip3dSparseDecoderConfig, Blip3dStage, Blip3dStructureDecoderConfig, ModelKind, ModelManifest,
    WeightIndex,
};

/// Caption and flow time the reference scripts were run with.
const CAPTION: &str = "a red wooden chair";
const FLOW_TIME: f64 = 0.7;
const LATENT_RES: usize = 16;
/// Grid of the reference cells, and the width of the shape decoder blocks dumped alone.
const CELL_RES: usize = 32;
const BLOCK_CHANNELS: usize = 128;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [root, reference, out, views @ ..] = args.as_slice() else {
        return Err("usage: blip3d_parity <models_root> <reference_dir> <out_dir> [view.png ...]".into());
    };
    let (reference, out) = (Path::new(reference), Path::new(out));
    std::fs::create_dir_all(out)?;
    let registry = ModelRegistry::from_specs(std::slice::from_ref(root))?;
    let manifest = registry
        .iter()
        .find(|manifest| manifest.kind == ModelKind::Mesh)
        .ok_or("no 3D mesh model under the models root")?;
    let _ctx = Context::new(0)?;
    let rt = Blip3dRuntime::new()?;

    if !views.is_empty() {
        return dump_image_condition(&rt, manifest, reference, out, views);
    }
    dump_encoder(&rt, manifest, out)?;
    dump_structure_flow(&rt, manifest, reference, out)?;
    dump_decoder(&rt, manifest, reference, out)?;
    dump_shape_blocks(&rt, manifest, reference, out)?;
    dump_shape_decoder(&rt, manifest, reference, out)?;
    dump_texture_decoder(&rt, manifest, reference, out)?;
    dump_sparse_flow(&rt, manifest, reference, out, (Blip3dStage::Shape, "geo"))?;
    dump_sparse_flow(&rt, manifest, reference, out, (Blip3dStage::Texture, "mat"))
}

/// Prepared pixels, DINOv3 rows and kept Qwen rows of the views, then the
/// structure stage's context twice: from these rows (`_e2e`) and from the
/// reference rows, which isolates the assembly.
fn dump_image_condition(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
    paths: &[String],
) -> Result<(), Box<dyn Error>> {
    let images = paths
        .iter()
        .map(|path| load_image_file(Path::new(path)))
        .collect::<Result<Vec<ImageBuffer>, _>>()?;
    let silent = |_: ProgressStage, _: &str| {};
    let prepared = prepare_views(&images, || background_remover(rt, manifest, &silent))?;
    let frames: Vec<f32> = prepared
        .iter()
        .flat_map(|view| view.qwen.rgba.chunks_exact(4))
        .flat_map(|px| px[..3].iter().map(|value| f32::from(*value)))
        .collect();
    let crops: Vec<f32> = prepared.iter().flat_map(|view| view.dino.clone()).collect();
    write_f32(out, "qwen_px", &frames)?;
    write_f32(out, "dino_px", &crops)?;

    let record = ConditionRecord::encode_views(rt, manifest, &images, |_, _| {})?;
    let Some(views) = &record.views else {
        return Err("image encoding returned no views".into());
    };
    let image_tokens = views.cells.iter().flatten().count();
    println!("qwen_kept: {} tokens, {image_tokens} of them image tokens", record.tokens);
    write_f32(out, "dino", &views.dino)?;
    write_f32(out, "qwen_kept", &bf16_bytes_to_f32(&record.hidden_bf16))?;

    let stage = Blip3dStage::Structure;
    let weights = WeightIndex::open_files(&manifest.component_weight_paths(stage.component())?)?;
    let connector = Connector::load(&weights)?;
    let width = connector.config().dim;
    let condition = StageCondition::assemble(rt, &connector, &record)?;
    println!("context: {} tokens", condition.cond.tokens);
    write_f32(out, "cond_e2e", &read_context(&condition.cond, width)?)?;
    write_f32(out, "uncond_e2e", &read_context(&condition.null, width)?)?;

    let reference_record = ConditionRecord {
        hidden_bf16: f32_to_bf16_bytes(&read_f32(reference, "qwen_kept")?),
        tokens: record.tokens,
        hidden_size: record.hidden_size,
        views: Some(ViewRecord {
            count: views.count,
            dino: read_f32(reference, "dino")?,
            cells: views.cells.clone(),
        }),
    };
    let condition = StageCondition::assemble(rt, &connector, &reference_record)?;
    write_f32(out, "cond", &read_context(&condition.cond, width)?)?;
    write_f32(out, "uncond", &read_context(&condition.null, width)?)
}

/// Qwen hidden states of the kept prompt tokens.
fn dump_encoder(rt: &Blip3dRuntime, manifest: &ModelManifest, out: &Path) -> Result<(), Box<dyn Error>> {
    let record = ConditionRecord::encode_text(rt, &open_encoder(manifest)?, CAPTION)?;
    println!("qwen_kept: {} tokens", record.tokens);
    write_f32(out, "qwen_kept", &bf16_bytes_to_f32(&record.hidden_bf16))
}

/// Connector output and null condition for the reference hidden states, then one
/// flow velocity for the reference sample and condition.
fn dump_structure_flow(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let stage = Blip3dStage::Structure;
    let weights = WeightIndex::open_files(&manifest.component_weight_paths(stage.component())?)?;
    let connector = Connector::load(&weights)?;
    let hidden = read_f32(reference, "qwen_kept")?;
    let record = ConditionRecord {
        tokens: hidden.len() / connector.config().in_dim,
        hidden_size: connector.config().in_dim,
        hidden_bf16: f32_to_bf16_bytes(&hidden),
        views: None,
    };
    let condition = StageCondition::assemble(rt, &connector, &record)?;
    let width = connector.config().dim;
    write_f32(out, "cond", &read_context(&condition.cond, width)?)?;
    write_f32(out, "uncond", &read_context(&condition.null, width)?)?;
    drop(connector);

    let flow = FlowTransformer::load(&weights, stage)?;
    let reference_cond = read_f32(reference, "cond")?;
    let context = ContextTokens {
        tokens: reference_cond.len() / width,
        buf: GpuBuffer::from_bytes(&f32_to_bf16_bytes(&reference_cond))?,
    };
    let session = flow.begin(&dense_grid_coords(LATENT_RES), context.tokens)?;
    let x = read_f32(reference, "flow_x")?;
    write_f32(out, "flow_v", &flow.velocity(rt, &session, &x, FLOW_TIME, &context)?)
}

/// Decoder logits and occupied cells for the reference latent.
fn dump_decoder(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let cfg = Blip3dStructureDecoderConfig::from_json(&manifest.read_component_json("ss_decoder")?)?;
    let resolution = LATENT_RES * cfg.upsample_factor();
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("ss_decoder")?)?;
    let decoder = StructureDecoder::load(&weights, cfg)?;
    let logits = decoder.decode(rt, &read_f32(reference, "dec_z")?, LATENT_RES)?;
    write_f32(out, "dec_logits", &logits)?;
    let structure = SparseStructure::from_logits(&logits, resolution);
    let coords: Vec<u8> = structure
        .coords
        .iter()
        .flatten()
        .flat_map(|c| (*c as i32).to_le_bytes())
        .collect();
    std::fs::write(out.join("dec_coords.bin"), coords)?;
    println!("dec_coords: {} cells", structure.coords.len());
    Ok(())
}

/// One sparse convolution, one subdividing block and one residual block of the
/// shape decoder on the reference cells and features.
fn dump_shape_blocks(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let (channels, block, up_block) = (BLOCK_CHANNELS, "blocks.3.0", "blocks.3.4");
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("shape_decoder")?)?;
    let cells = read_coords(reference, "geo_coords")?;
    let pass = SparsePass::new(rt)?;
    let level = VoxelLevel::new(rt, &cells, CELL_RES)?;
    let x = pass.upload(&read_f32(reference, "geo_x128")?)?;

    let conv = SparseConv::load(&weights, &format!("{block}.conv"), channels, channels)?;
    let convolved = pass.conv(&conv, &level, &x)?;
    write_f32(
        out,
        "geo_conv",
        &pass.download(&convolved, cells.len() * channels)?,
    )?;

    let up = UpBlock::load(&weights, up_block, (channels, channels / 2), true)?;
    let fine = up.apply(&pass, &level, &cells, &x, None)?;
    std::fs::write(out.join("geo_up_masks.bin"), &fine.masks)?;
    write_coords(out, "geo_up_coords", &fine.coords)?;
    write_f32(
        out,
        "geo_up",
        &pass.download(&fine.features, fine.coords.len() * channels / 2)?,
    )?;

    // Last, because the block updates `x` in place.
    ConvNextBlock::load(&weights, block, channels)?.apply(&pass, &level, &x)?;
    write_f32(
        out,
        "geo_convnext",
        &pass.download(&x, cells.len() * channels)?,
    )
}

/// The whole shape decoder on the reference cells and latent.
fn dump_shape_decoder(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let cfg =
        Blip3dSparseDecoderConfig::from_json(&manifest.read_component_json("shape_decoder")?)?;
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("shape_decoder")?)?;
    let decoder = SparseDecoder::load(&weights, cfg)?;
    let cells = read_coords(reference, "geo_coords")?;
    let latent = read_f32(reference, "geo_latent")?;
    let decoding = decoder.decode(rt, &cells, CELL_RES, &latent, None, |level, voxels| {
        println!("shape decoder level {level}: {voxels} voxels");
        Ok(())
    })?;
    for (level, masks) in decoding.guide.level_masks.iter().enumerate() {
        std::fs::write(out.join(format!("geo_dec_masks{level}.bin")), masks)?;
    }
    write_coords(out, "geo_dec_coords", &decoding.guide.coords)?;
    write_f32(out, "geo_dec_rows", &decoding.rows)
}

/// The whole texture decoder on the reference cells and latent, replaying the
/// reference's subdivision masks.
fn dump_texture_decoder(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let cfg = Blip3dSparseDecoderConfig::from_json(&manifest.read_component_json("tex_decoder")?)?;
    let guide = SubdivisionGuide {
        level_masks: (1..cfg.model_channels.len())
            .map(|level| std::fs::read(reference.join(format!("mat_masks{}.bin", level - 1))))
            .collect::<Result<_, _>>()?,
        ..SubdivisionGuide::default()
    };
    let weights = WeightIndex::open_files(&manifest.component_weight_paths("tex_decoder")?)?;
    let decoder = SparseDecoder::load(&weights, cfg)?;
    let cells = read_coords(reference, "geo_coords")?;
    let latent = read_f32(reference, "mat_latent")?;
    let decoding = decoder.decode(rt, &cells, CELL_RES, &latent, Some(&guide), |_, _| Ok(()))?;
    write_coords(out, "mat_dec_coords", &decoding.guide.coords)?;
    write_f32(out, "mat_dec_rows", &decoding.rows)
}

/// One velocity of a sparse flow stage on the reference cells, input rows and
/// condition. The texture stage's input rows already hold the shape latent.
fn dump_sparse_flow(
    rt: &Blip3dRuntime,
    manifest: &ModelManifest,
    reference: &Path,
    out: &Path,
    (stage, name): (Blip3dStage, &str),
) -> Result<(), Box<dyn Error>> {
    let weights = WeightIndex::open_files(&manifest.component_weight_paths(stage.component())?)?;
    let flow = FlowTransformer::load(&weights, stage)?;
    let cond = read_f32(reference, "cond")?;
    let context = ContextTokens {
        tokens: cond.len() / flow.config().cond_channels,
        buf: GpuBuffer::from_bytes(&f32_to_bf16_bytes(&cond))?,
    };
    let session = flow.begin(&read_coords(reference, "geo_coords")?, context.tokens)?;
    let x = read_f32(reference, &format!("{name}_flow_x"))?;
    write_f32(
        out,
        &format!("{name}_flow_v"),
        &flow.velocity(rt, &session, &x, FLOW_TIME, &context)?,
    )
}

fn read_coords(dir: &Path, name: &str) -> Result<Vec<[u32; 3]>, Box<dyn Error>> {
    let bytes = std::fs::read(dir.join(format!("{name}.bin")))?;
    let values: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
        .collect();
    Ok(values.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

fn write_coords(dir: &Path, name: &str, coords: &[[u32; 3]]) -> Result<(), Box<dyn Error>> {
    let bytes: Vec<u8> = coords
        .iter()
        .flatten()
        .flat_map(|c| (*c as i32).to_le_bytes())
        .collect();
    std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
    println!("wrote {name}.bin ({} voxels)", coords.len());
    Ok(())
}

fn read_context(context: &ContextTokens, width: usize) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(bf16_bytes_to_f32(&context.buf.read_to_vec(context.tokens * width * 2)?))
}

fn read_f32(dir: &Path, name: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = std::fs::read(dir.join(format!("{name}.bin")))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_f32(dir: &Path, name: &str, values: &[f32]) -> Result<(), Box<dyn Error>> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
    println!("wrote {name}.bin ({} values)", values.len());
    Ok(())
}
