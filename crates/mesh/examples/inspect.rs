//! Runs cleanup and simplification on a GLB file and reports what they did:
//! edge counts, timings, and clay renders from four sides.
//!
//! `cargo run -p ion-mesh --release --example inspect -- <in.glb> <out_dir> [target_triangles]`

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

use ion_mesh::clean::{self, CleanOptions};
use ion_mesh::render::{Camera, Quality, RenderMesh, Shading};
use ion_mesh::{Asset, Mesh, glb, simplify};

const FOV_Y: f32 = 0.6;
const SIDES: [&str; 4] = ["front", "right", "back", "left"];

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: inspect <in.glb> <out_dir> [target_triangles]";
    let input = args.next().ok_or(usage)?;
    let out_dir = args.next().ok_or(usage)?;
    let target: usize = args.next().map_or(Ok(200_000), |value| value.parse())?;
    let out = Path::new(&out_dir);
    std::fs::create_dir_all(out)?;

    let raw = glb::read(&std::fs::read(input)?)?.mesh;
    report("raw", &raw);

    let start = Instant::now();
    let cleaned = clean::clean(&raw, &CleanOptions::default());
    let clean_ms = start.elapsed().as_secs_f64() * 1e3;
    report("cleaned", &cleaned.mesh);
    println!("  {:?}", cleaned.report);

    let start = Instant::now();
    let simplified = simplify::simplify(&cleaned.mesh, target);
    let simplify_ms = start.elapsed().as_secs_f64() * 1e3;
    report("simplified", &simplified);
    println!("clean {clean_ms:.0} ms, simplify {simplify_ms:.0} ms");

    render(cleaned.mesh, out, "cleaned")?;
    render(simplified, out, "simplified")
}

/// Prints triangle and vertex counts, and how many edges have one triangle
/// (boundary) or more than two (non-manifold).
fn report(label: &str, mesh: &Mesh) {
    let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
    for triangle in &mesh.triangles {
        for corner in 0..3 {
            let (a, b) = (triangle[corner], triangle[(corner + 1) % 3]);
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let boundary = uses.values().filter(|&&count| count == 1).count();
    let non_manifold = uses.values().filter(|&&count| count > 2).count();
    println!(
        "{label}: {} triangles, {} vertices, {} edges, {boundary} boundary, {non_manifold} non-manifold",
        mesh.triangles.len(),
        mesh.positions.len(),
        uses.len(),
    );
}

fn render(mesh: Mesh, out: &Path, prefix: &str) -> Result<(), Box<dyn Error>> {
    let prepared = RenderMesh::new(&Asset::untextured(mesh));
    for (side, name) in SIDES.iter().enumerate() {
        let camera = Camera {
            yaw: (30.0 + 90.0 * side as f32).to_radians(),
            pitch: 20f32.to_radians(),
            distance: prepared.framing_distance(FOV_Y),
            fov_y: FOV_Y,
        };
        let image = prepared.render(&camera, Shading::Clay, Quality::Final, 1024, 1024);
        image.save(out.join(format!("{prefix}_{name}.png")))?;
    }
    Ok(())
}
