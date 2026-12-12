//! The render set: four sides, a close-up and any focus views, 1024 pixels
//! square.

use std::error::Error;
use std::path::Path;
use std::str::FromStr;

use image::imageops;

use ion_mesh::render::{Camera, Quality, RenderMesh, Shading};
use ion_mesh::{Asset, Mesh, Part};

const SIZE: u32 = 1024;
const PITCH_DEGREES: f32 = 20.0;
const FOV_DEGREES: f32 = 40.0;
/// The close-up narrows the field of view around the middle of the front view.
const CLOSE_UP_ZOOM: f32 = 3.0;
/// Name, yaw in degrees, zoom.
const VIEWS: [(&str, f32, f32); 5] = [
    ("front", 30.0, 1.0),
    ("right", 120.0, 1.0),
    ("back", 210.0, 1.0),
    ("left", 300.0, 1.0),
    ("closeup", 30.0, CLOSE_UP_ZOOM),
];

/// A view aimed at one spot: from `yaw` and `pitch` degrees, `zoom` times
/// closer, centered on pixel `at` of the full view from there. Written
/// `name:yaw:pitch:x:y:zoom`.
#[derive(Debug, Clone)]
pub struct Focus {
    name: String,
    yaw: f32,
    pitch: f32,
    at: [u32; 2],
    zoom: u32,
}

impl FromStr for Focus {
    type Err = Box<dyn Error>;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let [name, yaw, pitch, x, y, zoom] = text.split(':').collect::<Vec<_>>()[..] else {
            return Err(format!("focus {text:?} is not name:yaw:pitch:x:y:zoom").into());
        };
        Ok(Self {
            name: name.to_owned(),
            yaw: yaw.parse()?,
            pitch: pitch.parse()?,
            at: [x.parse()?, y.parse()?],
            zoom: zoom.parse::<u32>()?.max(1),
        })
    }
}

/// Material and clay renders of an exported file.
pub fn render_glb(glb: &[u8], focus: &[Focus], out: &Path) -> Result<(), Box<dyn Error>> {
    let scene = RenderMesh::new(&ion_mesh::glb::read(glb)?);
    render(
        &scene,
        &[("material", Shading::Material), ("clay", Shading::Clay)],
        focus,
        out,
    )
}

/// Clay renders with one normal per triangle, seen from both sides, so they show
/// the triangles exactly as they are, whatever their winding.
pub fn render_flat(
    mesh: &Mesh,
    focus: &[Focus],
    out: &Path,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let positions: Vec<[f32; 3]> = mesh
        .triangles
        .iter()
        .flat_map(|t| t.map(|v| mesh.positions[v as usize]))
        .collect();
    let triangles = (0..mesh.triangles.len() as u32)
        .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
        .collect();
    let mut flat = Mesh::new(positions, triangles);
    flat.normals = Some(flat.smooth_normals());
    let faces = flat.triangles.len();
    let asset = Asset {
        mesh: flat,
        textures: None,
        parts: vec![Part {
            double_sided: true,
            ..Part::opaque(0..faces)
        }],
    };
    render(
        &RenderMesh::new(&asset),
        &[(label, Shading::Clay)],
        focus,
        out,
    )
}

fn render(
    scene: &RenderMesh,
    shadings: &[(&str, Shading)],
    focus: &[Focus],
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let fov = FOV_DEGREES.to_radians();
    let camera = |yaw: f32, pitch: f32, zoom: f32| Camera {
        yaw: yaw.to_radians(),
        pitch: pitch.to_radians(),
        distance: scene.framing_distance(fov),
        fov_y: 2.0 * ((fov * 0.5).tan() / zoom).atan(),
    };
    for (label, shading) in shadings {
        for (name, yaw, zoom) in VIEWS {
            let image = scene.render(
                &camera(yaw, PITCH_DEGREES, zoom),
                *shading,
                Quality::Final,
                SIZE,
                SIZE,
            );
            image.save(out.join(format!("{label}_{name}.png")))?;
        }
        for f in focus {
            // The whole view drawn `zoom` times larger, cropped around the spot.
            let side = SIZE * f.zoom;
            let image = scene.render(
                &camera(f.yaw, f.pitch, 1.0),
                *shading,
                Quality::Final,
                side,
                side,
            );
            let [x, y] =
                f.at.map(|c| (c * f.zoom).saturating_sub(SIZE / 2).min(side - SIZE));
            let crop = imageops::crop_imm(&image, x, y, SIZE, SIZE).to_image();
            crop.save(out.join(format!("{label}_{}.png", f.name)))?;
        }
    }
    Ok(())
}
