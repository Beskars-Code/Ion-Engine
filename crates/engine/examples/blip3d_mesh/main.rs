//! Dev tool: runs the whole BLIP-3D pipeline for one prompt or a few views and
//! writes the GLB, material and clay renders, a clay render of the raw
//! extraction, the coarse-shape preview and the mesh quality numbers, with
//! stage timings and peak VRAM.
//!
//! `--dump <dir>` also saves what the GPU stages decoded; `--replay <dir>` loads
//! such a dump and runs only the export, without a GPU.
//!
//! `cargo run --release -p ion-engine --example blip3d_mesh -- <models_root> "<prompt>" [seed] [out_dir] [--dump <dir>] [--view <png>]... [--<stage>-steps <n>] [--<stage>-guidance <w>]`
//! with `<stage>` one of `structure`, `shape`, `texture`.
//! `cargo run --release -p ion-engine --example blip3d_mesh -- --replay <dump_dir> [out_dir]`
//! Either form takes `--focus name:yaw:pitch:x:y:zoom`, repeated, for extra
//! close views of every stage around one spot (see [`views::Focus`]), and
//! `--faces <n>` and `--texture <px>` for the export budget (the server's
//! defaults otherwise).

mod distance;
mod dump;
mod stats;
mod uvs;
mod views;

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::StageSampling;
use ion_engine::media::mesh::{DEFAULT_MESH_FACES, DEFAULT_MESH_TEXTURE_SIZE};
use ion_engine::media::blip3d::mesh_export::{BuiltMesh, export_textured};
use ion_engine::media::blip3d::{Blip3dPipeline, DecodedAsset};
use ion_engine::media::codec::load_image_file;
use ion_engine::registry::ModelRegistry;
use ion_engine::{MeshRequest, MeshSampling, ProgressCallback, ProgressEvent};
use ion_hal::Context;
use ion_mesh::clean::{CleanOptions, clean};
use ion_mesh::dual_grid::extract;
use ion_mesh::simplify::simplify;
use ion_model::ModelKind;
use views::Focus;

/// Triangle and texel budget of the exported file.
#[derive(Clone, Copy)]
struct Budget {
    faces: u32,
    texture: u32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut focus = Vec::new();
    while let Some(spot) = take_flag(&mut args, "--focus") {
        focus.push(spot.parse()?);
    }
    let budget = Budget {
        faces: take_flag(&mut args, "--faces")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(DEFAULT_MESH_FACES),
        texture: take_flag(&mut args, "--texture")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(DEFAULT_MESH_TEXTURE_SIZE),
    };
    if let Some(dir) = take_flag(&mut args, "--replay") {
        let dir = PathBuf::from(dir);
        let out = args
            .first()
            .map_or_else(|| dir.join("replay"), PathBuf::from);
        let asset = dump::read(&dir)?;
        return export(&asset, budget, &focus, &out);
    }
    let dump_dir = take_flag(&mut args, "--dump");
    let mut views = Vec::new();
    while let Some(view) = take_flag(&mut args, "--view") {
        views.push(view);
    }
    let sampler = MeshSampling {
        structure: stage_flags(&mut args, "structure")?,
        shape: stage_flags(&mut args, "shape")?,
        texture: stage_flags(&mut args, "texture")?,
    };
    let [root, prompt, rest @ ..] = args.as_slice() else {
        return Err("usage: blip3d_mesh <models_root> <prompt> [seed] [out_dir] [--dump <dir>] [--view <png>]... | --replay <dir> [out_dir]".into());
    };
    let seed: u64 = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let out = rest
        .get(1)
        .map_or_else(|| PathBuf::from("blip3d_mesh"), PathBuf::from);
    std::fs::create_dir_all(&out)?;
    let request = MeshRequest {
        prompt: prompt.clone(),
        input_images: views
            .iter()
            .map(|path| load_image_file(Path::new(path)))
            .collect::<Result<_, _>>()?,
        seed,
        texture_size: budget.texture,
        target_faces: budget.faces,
        sampler,
    };
    let asset = decode(root, &request, &out)?;
    if let Some(dir) = dump_dir {
        dump::write(&asset, Path::new(&dir))?;
        println!("dump: {dir}");
    }
    export(&asset, budget, &focus, &out)
}

/// Removes `flag` and the value after it from `args`, and returns that value.
fn take_flag(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let at = args.iter().position(|arg| arg == flag)?;
    let value = args.get(at + 1).cloned();
    args.drain(at..(at + 2).min(args.len()));
    value
}

/// Takes the `--<stage>-steps` and `--<stage>-guidance` overrides from `args`.
fn stage_flags(args: &mut Vec<String>, stage: &str) -> Result<StageSampling, Box<dyn Error>> {
    Ok(StageSampling {
        steps: take_flag(args, &format!("--{stage}-steps"))
            .map(|v| v.parse())
            .transpose()?,
        guidance: take_flag(args, &format!("--{stage}-guidance"))
            .map(|v| v.parse())
            .transpose()?,
    })
}

// The engine shares one single-threaded CUDA context through an `Arc`.
#[allow(clippy::arc_with_non_send_sync)]
fn decode(root: &str, request: &MeshRequest, out: &Path) -> Result<DecodedAsset, Box<dyn Error>> {
    let registry = ModelRegistry::from_specs(&[root.to_owned()])?;
    let manifest = registry
        .iter()
        .find(|manifest| manifest.kind == ModelKind::Mesh)
        .cloned()
        .ok_or("no 3D mesh model under the models root")?;
    let mut pipeline = Blip3dPipeline::open(manifest, Arc::new(Context::new(0)?))?;
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let callback: ProgressCallback = Arc::new(move |event| sink.lock().unwrap().push(event));
    let asset = pipeline.decode(request, Some(&callback));
    report(&events.lock().unwrap(), out)?;
    Ok(asset?)
}

/// The engine's export path, one call at a time with its timing, then the
/// quality numbers and the renders.
fn export(
    asset: &DecodedAsset,
    budget: Budget,
    focus: &[Focus],
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(out)?;
    let start = Instant::now();
    let extracted = extract(&asset.shape.grid)?;
    let extract_ms = start.elapsed().as_millis();
    let start = Instant::now();
    let options = CleanOptions {
        resolution: asset.shape.grid.resolution,
        ..CleanOptions::default()
    };
    let cleaned = clean(&extracted, &options);
    let clean_ms = start.elapsed().as_millis();
    let start = Instant::now();
    let simplified = simplify(&cleaned.mesh, budget.faces as usize);
    let simplify_ms = start.elapsed().as_millis();
    let built = BuiltMesh {
        mesh: simplified,
        extracted,
        cleaned_triangles: cleaned.mesh.triangles.len(),
    };
    let extracted = &built.extracted;
    let start = Instant::now();
    let exported = export_textured(&built, &asset.materials, budget.texture)?;
    let bake_ms = start.elapsed().as_millis();
    std::fs::write(out.join("mesh.glb"), &exported.glb)?;

    let mut lines = vec![
        format!(
            "time ms: extract {extract_ms}, clean {clean_ms}, simplify {simplify_ms}, bake and glb {bake_ms}"
        ),
        format!("{:?}", cleaned.report),
        stats::summary("extracted", extracted),
        stats::summary("cleaned", &cleaned.mesh),
        stats::summary("simplified", &built.mesh),
        distance::summary(
            "cleaned to extracted",
            &cleaned.mesh,
            extracted,
            asset.shape.grid.resolution,
        ),
        distance::summary(
            "simplified to cleaned",
            &built.mesh,
            &cleaned.mesh,
            asset.shape.grid.resolution,
        ),
        format!(
            "simplified faces flipped against cleaned: {}",
            distance::flipped(&built.mesh, &cleaned.mesh, asset.shape.grid.resolution)
        ),
    ];
    lines.push(format!(
        "glb: {} bytes, {} vertices, {} triangles",
        exported.glb.len(),
        exported.vertices,
        exported.triangles
    ));
    lines.push(format!(
        "bake fallbacks: {} of {} samples ({:.3}%)",
        exported.bake.fallbacks,
        exported.bake.samples,
        exported.bake.fallbacks as f64 * 100.0 / exported.bake.samples.max(1) as f64
    ));
    lines.push(format!(
        "faces: {} opaque, {} translucent",
        exported.bake.opaque_faces, exported.bake.translucent_faces
    ));
    lines.push(uvs::summary(
        &ion_mesh::glb::read(&exported.glb)?.mesh,
        budget.texture,
    ));
    let text = lines.join("\n");
    println!("{text}");
    std::fs::write(out.join("metrics.txt"), text + "\n")?;

    views::render_glb(&exported.glb, focus, out)?;
    views::render_flat(extracted, focus, out, "raw")?;
    views::render_flat(&cleaned.mesh, focus, out, "cleaned")?;
    views::render_flat(&built.mesh, focus, out, "simplified")
}

/// Prints the last message and the duration of each stage, and saves the coarse-shape preview.
fn report(events: &[ProgressEvent], out: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(png) = events
        .iter()
        .rev()
        .find_map(|event| event.preview_b64.as_ref())
    {
        std::fs::write(out.join("structure.png"), BASE64.decode(png)?)?;
    }
    let mut stage_start = 0;
    for (index, event) in events.iter().enumerate() {
        let next = events.get(index + 1);
        if next.is_some_and(|next| next.stage == event.stage) {
            continue;
        }
        let end = next.map_or(event.elapsed_ms, |next| next.elapsed_ms);
        let took = end - events[stage_start].elapsed_ms;
        println!("{:?}: {took} ms ({})", event.stage, event.message);
        stage_start = index + 1;
    }
    let peak = events
        .iter()
        .map(|event| event.vram_used_mib)
        .max()
        .unwrap_or(0);
    let total = events.last().map_or(0, |event| event.elapsed_ms);
    println!("total: {total} ms, peak VRAM at a progress event: {peak} MiB");
    Ok(())
}
