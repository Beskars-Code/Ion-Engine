//! Turns a decoded asset into the exported file: mesh extraction, cleanup,
//! simplification to the triangle budget, texture bake, GLB.

use ion_mesh::bake::{BakeOptions, BakeReport, bake};
use ion_mesh::clean::{CleanOptions, clean};
use ion_mesh::dual_grid::{DualGrid, extract};
use ion_mesh::simplify::simplify;
use ion_mesh::voxel::VoxelField;
use ion_mesh::{Mesh, glb};

use crate::error::Result;

/// The surface within the triangle budget, with the decoded surface it was
/// rebuilt from, which the bake reads colors on.
pub struct BuiltMesh {
    pub mesh: Mesh,
    pub extracted: Mesh,
    pub cleaned_triangles: usize,
}

pub fn build_mesh(grid: &DualGrid, target_faces: u32) -> Result<BuiltMesh> {
    let extracted = extract(grid)?;
    let options = CleanOptions {
        resolution: grid.resolution,
        ..CleanOptions::default()
    };
    let cleaned = clean(&extracted, &options);
    Ok(BuiltMesh {
        mesh: simplify(&cleaned.mesh, target_faces as usize),
        extracted,
        cleaned_triangles: cleaned.mesh.triangles.len(),
    })
}

/// A textured GLB with the size of the mesh it holds.
pub struct ExportedMesh {
    pub glb: Vec<u8>,
    pub vertices: usize,
    pub triangles: usize,
    pub bake: BakeReport,
}

/// Bakes `materials` onto the surface into square textures of `texture_size` texels.
pub fn export_textured(
    built: &BuiltMesh,
    materials: &VoxelField,
    texture_size: u32,
) -> Result<ExportedMesh> {
    let options = BakeOptions { texture_size };
    let baked = bake(&built.mesh, &built.extracted, materials, &options)?;
    let asset = baked.asset;
    Ok(ExportedMesh {
        glb: glb::write(&asset)?,
        vertices: asset.mesh.positions.len(),
        triangles: asset.mesh.triangles.len(),
        bake: baked.report,
    })
}
