//! A mesh together with the material data a GLB file carries.

use std::ops::Range;

use image::{RgbImage, RgbaImage};

use crate::Mesh;

/// How a viewer must treat the base color alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Blend,
}

/// The two images of a glTF metallic-roughness material.
#[derive(Debug, Clone)]
pub struct PbrTextures {
    /// sRGB base color with straight alpha.
    pub base_color: RgbaImage,
    /// glTF layout: G = roughness, B = metallic, R unused.
    pub metallic_roughness: RgbImage,
}

/// A run of the mesh's triangles drawn with one alpha mode and sidedness. A GLB file
/// holds each part as one primitive with its own material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// Indices into `mesh.triangles`.
    pub faces: Range<usize>,
    pub alpha_mode: AlphaMode,
    /// Set this when face orientation is not reliable, so viewers skip back-face culling.
    pub double_sided: bool,
}

impl Part {
    /// Opaque, single-sided faces.
    pub fn opaque(faces: Range<usize>) -> Self {
        Self {
            faces,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
        }
    }

    /// Faces blended over what lies behind them, seen from both sides.
    pub fn translucent(faces: Range<usize>) -> Self {
        Self {
            faces,
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
        }
    }
}

/// What one GLB file holds: one vertex set, optional textures, and the parts the
/// triangles are grouped into. The parts cover `mesh.triangles` in order, without gaps.
#[derive(Debug, Clone)]
pub struct Asset {
    pub mesh: Mesh,
    pub textures: Option<PbrTextures>,
    pub parts: Vec<Part>,
}

impl Asset {
    /// A geometry-only asset with single-sided faces.
    pub fn untextured(mesh: Mesh) -> Self {
        Self {
            parts: vec![Part::opaque(0..mesh.triangles.len())],
            mesh,
            textures: None,
        }
    }
}
