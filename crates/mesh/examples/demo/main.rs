//! End-to-end run of the mesh pipeline on a synthetic asset, with timings.
//!
//! `cargo run -p ion-mesh --release --example demo -- <out_dir> [resolution]`

mod shape;

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use ion_mesh::bake::{self, BakeOptions};
use ion_mesh::clean::{self, CleanOptions};
use ion_mesh::render::{Camera, Quality, RenderMesh, Shading};
use ion_mesh::voxel::VoxelField;
use ion_mesh::{Asset, blocks, dual_grid, glb, simplify};

const SHADINGS: [(Shading, &str); 3] = [
    (Shading::Material, "material"),
    (Shading::Clay, "clay"),
    (Shading::Normals, "normals"),
];
const FOV_Y: f32 = 0.6;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let out_dir = args.next().ok_or("usage: demo <out_dir> [resolution]")?;
    let resolution: u32 = args.next().map_or(Ok(256), |value| value.parse())?;
    let out = Path::new(&out_dir);
    std::fs::create_dir_all(out)?;

    let grid = timed("synthesize dual grid", || shape::dual_grid(resolution));
    println!("  resolution {resolution}, {} voxels", grid.coords.len());
    let values: Vec<f32> = grid
        .coords
        .iter()
        .flat_map(|coord| shape::attributes(shape::voxel_center(*coord, resolution)))
        .collect();
    let field = VoxelField::new(resolution, &grid.coords, bake::CHANNELS, values)?;

    let raw = timed("extract", || dual_grid::extract(&grid))?;
    println!(
        "  {} vertices, {} triangles",
        raw.positions.len(),
        raw.triangles.len()
    );

    let options = CleanOptions {
        min_component_area_fraction: 1e-3,
        resolution,
    };
    let cleaned = timed("clean", || clean::clean(&raw, &options));
    println!(
        "  {} vertices, {} triangles",
        cleaned.mesh.positions.len(),
        cleaned.mesh.triangles.len()
    );
    println!("  {:?}", cleaned.report);

    let simplified = timed("simplify to 50,000", || {
        simplify::simplify(&cleaned.mesh, 50_000)
    });
    println!(
        "  {} vertices, {} triangles",
        simplified.positions.len(),
        simplified.triangles.len()
    );

    let asset = timed("bake 2048", || {
        bake::bake(&simplified, &raw, &field, &BakeOptions::default())
    })?
    .asset;
    let textures = asset.textures.as_ref().ok_or("bake returned no textures")?;
    println!(
        "  {} vertices, parts {:?}",
        asset.mesh.positions.len(),
        asset.parts
    );
    textures.base_color.save(out.join("base_color.png"))?;
    textures
        .metallic_roughness
        .save(out.join("metallic_roughness.png"))?;

    let bytes = timed("write demo.glb", || glb::write(&asset))?;
    println!("  {} bytes", bytes.len());
    std::fs::write(out.join("demo.glb"), &bytes)?;

    let mut shape_mesh = cleaned.mesh.clone();
    shape_mesh.normals = Some(shape_mesh.smooth_normals());
    let shape_bytes = timed("write demo_shape.glb", || {
        glb::write(&Asset::untextured(shape_mesh))
    })?;
    println!("  {} bytes", shape_bytes.len());
    std::fs::write(out.join("demo_shape.glb"), &shape_bytes)?;

    let file = std::fs::read(out.join("demo.glb"))?;
    let loaded = timed("read demo.glb", || glb::read(&file))?;
    println!(
        "  round trip matches: {}",
        round_trip_matches(&asset, &loaded)
    );
    third_party_check(&bytes)?;
    third_party_check(&shape_bytes)?;

    render_views(&loaded, out, "view")?;
    let occupied = shape::occupancy(64);
    let block_mesh = timed("occupancy blocks 64", || {
        blocks::occupancy_blocks(64, &occupied)
    })?;
    println!(
        "  {} voxels, {} triangles",
        occupied.len(),
        block_mesh.triangles.len()
    );
    render_views(&Asset::untextured(block_mesh), out, "blocks")?;

    time_renderer(&cleaned.mesh, &raw, &field)
}

fn timed<T>(label: &str, step: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = step();
    println!("{label}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    result
}

fn round_trip_matches(written: &Asset, loaded: &Asset) -> bool {
    let (a, b) = (written.textures.as_ref(), loaded.textures.as_ref());
    written.mesh.triangles == loaded.mesh.triangles
        && written.mesh.uvs == loaded.mesh.uvs
        && written.mesh.positions == loaded.mesh.positions
        && written.mesh.normals == loaded.mesh.normals
        && written.parts == loaded.parts
        && a.map(|t| (&t.base_color, &t.metallic_roughness))
            == b.map(|t| (&t.base_color, &t.metallic_roughness))
}

/// Parses the file with the `gltf` crate, which shares no code with this one.
fn third_party_check(bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    let (document, buffers, images) = gltf::import_slice(bytes)?;
    let materials: Vec<_> = document
        .materials()
        .map(|material| (material.alpha_mode(), material.double_sided()))
        .collect();
    println!(
        "  gltf crate: {} accessors, {} images, {} buffer bytes, materials (alpha, double sided) {materials:?}",
        document.accessors().count(),
        images.len(),
        buffers.iter().map(|buffer| buffer.len()).sum::<usize>(),
    );
    Ok(())
}

fn render_views(asset: &Asset, out: &Path, prefix: &str) -> Result<(), Box<dyn Error>> {
    let mesh = RenderMesh::new(asset);
    for view in 0..4 {
        let camera = Camera {
            yaw: (30.0 + 90.0 * view as f32).to_radians(),
            pitch: 25f32.to_radians(),
            distance: mesh.framing_distance(FOV_Y),
            fov_y: FOV_Y,
        };
        for (shading, name) in SHADINGS {
            let image = mesh.render(&camera, shading, Quality::Final, 768, 768);
            image.save(out.join(format!("{prefix}{view}_{name}.png")))?;
        }
    }
    Ok(())
}

fn time_renderer(
    mesh: &ion_mesh::Mesh,
    surface: &ion_mesh::Mesh,
    field: &VoxelField,
) -> Result<(), Box<dyn Error>> {
    const FRAMES: u32 = 24;
    let target = simplify::simplify(mesh, 200_000);
    let asset = bake::bake(&target, surface, field, &BakeOptions::default())?.asset;
    let prepared = timed("prepare render mesh", || RenderMesh::new(&asset));
    println!(
        "renderer at {} triangles, 1024x1024:",
        asset.mesh.triangles.len()
    );
    for (shading, name) in SHADINGS {
        for quality in [Quality::Draft, Quality::Final] {
            let start = Instant::now();
            for frame in 0..FRAMES {
                let camera = Camera {
                    yaw: frame as f32 * 0.26,
                    pitch: 0.4,
                    distance: prepared.framing_distance(FOV_Y),
                    fov_y: FOV_Y,
                };
                std::hint::black_box(prepared.render(&camera, shading, quality, 1024, 1024));
            }
            let per_frame = start.elapsed().as_secs_f64() * 1e3 / f64::from(FRAMES);
            println!("  {name} {quality:?}: {per_frame:.1} ms per frame");
        }
    }
    Ok(())
}
