//! Dev tool: runs BiRefNet on the input of the fp32 reference (`bg_reference.py`)
//! and writes its outputs next to it for comparison, then cuts out each image
//! given and reports the time and VRAM of a cut-out.
//!
//! `cargo run --release -p ion-engine --example birefnet_parity -- <model.safetensors> <out_dir> <image> [reference_dir]`
//!
//! Tensors are raw little-endian `f32` files: `pixels` (this port's model input),
//! `stage_full_{i}` and `stage_half_{i}` (pixel-major), `logits`. With a
//! reference directory the network runs on the reference's `pixels.bin`, which
//! isolates it from the resize. Writes `mask.png` and `cutout.png`.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use ion_engine::media::ImageBuffer;
use ion_engine::media::birefnet::{BiRefNet, model_input};
use ion_engine::media::codec::{load_image_file, save_png_file};
use ion_hal::{Context, CublasLt, Stream};
use ion_kernels::KernelOps;
use ion_model::WeightIndex;

const MIB: usize = 1 << 20;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, out, image, rest @ ..] = args.as_slice() else {
        return Err(
            "usage: birefnet_parity <model.safetensors> <out_dir> <image> [reference_dir]".into(),
        );
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    let ctx = Context::new(0)?;
    let used = || {
        ctx.memory_info()
            .map_or(0, |(free, total)| (total - free) / MIB)
    };
    let (ops, cublas, stream) = (KernelOps::load()?, CublasLt::new()?, Stream::new()?);
    let before = used();
    let started = Instant::now();
    let net = BiRefNet::load(&WeightIndex::open_files(&[model.into()])?)?;
    println!(
        "load: {:.2} s, weights {} MiB",
        started.elapsed().as_secs_f64(),
        used() - before
    );

    let image = load_image_file(Path::new(image))?;
    let pixels = model_input(&image)?;
    write_f32(out, "pixels", &pixels)?;
    let network_input = match rest.first() {
        Some(reference) => read_f32(&Path::new(reference).join("pixels.bin"))?,
        None => pixels,
    };
    let features = net.backbone_features(&ops, &cublas, &stream, &network_input)?;
    for (index, feature) in features.iter().enumerate() {
        let scale = if index < 4 { "full" } else { "half" };
        write_f32(out, &format!("stage_{scale}_{}", index % 4), feature)?;
    }
    write_f32(
        out,
        "logits",
        &net.logits(&ops, &cublas, &stream, &network_input)?,
    )?;

    for run in 1..=2 {
        let started = Instant::now();
        let cut = net.cut_out(&ops, &cublas, &stream, &image)?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        println!("cut-out run {run}: {ms:.0} ms, {} MiB in use after", used());
        save_cut(out, &cut)?;
    }
    Ok(())
}

fn save_cut(out: &Path, cut: &ImageBuffer) -> Result<(), Box<dyn Error>> {
    let mask: Vec<u8> = cut
        .rgba
        .chunks_exact(4)
        .flat_map(|px| [px[3], px[3], px[3], u8::MAX])
        .collect();
    save_png_file(
        &ImageBuffer::new(cut.width, cut.height, mask)?,
        &out.join("mask.png"),
    )?;
    save_png_file(cut, &out.join("cutout.png"))?;
    Ok(())
}

fn write_f32(dir: &Path, name: &str, values: &[f32]) -> Result<(), Box<dyn Error>> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
    Ok(())
}

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
