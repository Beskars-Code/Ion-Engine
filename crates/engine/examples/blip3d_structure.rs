//! Dev tool: runs the BLIP-3D structure stage for one prompt, or for one to four
//! RGBA views of an object, and writes the coarse-shape preview, with cell
//! counts, stage timings and peak VRAM.
//!
//! `cargo run --release -p ion-engine --example blip3d_structure -- <models_root> "<prompt>" [seed] [out.png] [view.png ...]`

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::codec::load_image_file;
use ion_engine::registry::{ModelRegistry, ResidencyManager};
use ion_engine::{
    EngineError, MeshRequest, ProgressCallback, ProgressEvent, default_media_loader,
};
use ion_hal::Context;
use ion_model::ModelKind;

// The engine shares one single-threaded CUDA context through an `Arc`.
#[allow(clippy::arc_with_non_send_sync)]
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [root, prompt, rest @ ..] = args.as_slice() else {
        return Err("usage: blip3d_structure <models_root> <prompt> [seed] [out.png] [view.png ...]".into());
    };
    let seed: u64 = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let out = rest.get(1).map_or_else(|| PathBuf::from("blip3d_structure.png"), PathBuf::from);
    let input_images = rest
        .iter()
        .skip(2)
        .map(|path| load_image_file(Path::new(path)))
        .collect::<Result<Vec<_>, _>>()?;

    let registry = ModelRegistry::from_specs(std::slice::from_ref(root))?;
    let model_id = registry
        .iter()
        .find(|manifest| manifest.kind == ModelKind::Mesh)
        .map(|manifest| manifest.id.clone())
        .ok_or("no 3D mesh model under the models root")?;
    let mut manager =
        ResidencyManager::new(Arc::new(Context::new(0)?), registry, default_media_loader());

    let events = Arc::new(Mutex::new(Vec::new()));
    let has_shape = Arc::new(AtomicBool::new(false));
    let (sink, seen) = (Arc::clone(&events), Arc::clone(&has_shape));
    let callback: ProgressCallback = Arc::new(move |event: ProgressEvent| {
        if event.preview_b64.is_some() {
            seen.store(true, Ordering::Relaxed);
        }
        sink.lock().unwrap().push(event);
    });
    let request = MeshRequest {
        prompt: prompt.clone(),
        input_images,
        seed,
        texture_size: 1024,
        target_faces: 100_000,
        sampler: Default::default(),
    };
    // The run is cancelled once the coarse shape arrives, before the geometry stage samples.
    match manager.generate_mesh(&model_id, &request, Some(&callback), Some(&has_shape)) {
        Err(EngineError::Cancelled) => println!("stopped after the coarse shape"),
        other => {
            other?;
        }
    }
    report(&events.lock().unwrap(), &out)
}

fn report(events: &[ProgressEvent], out: &Path) -> Result<(), Box<dyn Error>> {
    let preview = events
        .iter()
        .rev()
        .find_map(|event| event.preview_b64.as_ref().map(|png| (event, png)));
    let (event, png) = preview.ok_or("the run sent no coarse-shape preview")?;
    std::fs::write(out, BASE64.decode(png)?)?;
    println!("{}", event.message);
    println!("preview: {}", out.display());

    let mut stage_start = 0;
    for (index, event) in events.iter().enumerate() {
        let next = events.get(index + 1);
        if next.is_some_and(|next| next.stage == event.stage) {
            continue;
        }
        let end = next.map_or(event.elapsed_ms, |next| next.elapsed_ms);
        let took = end - events[stage_start].elapsed_ms;
        println!("{:?}: {took} ms", event.stage);
        stage_start = index + 1;
    }
    let peak = events.iter().map(|event| event.vram_used_mib).max().unwrap_or(0);
    println!("total: {} ms, peak VRAM: {peak} MiB", event.elapsed_ms);
    Ok(())
}
