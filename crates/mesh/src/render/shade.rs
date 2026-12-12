use glam::{Vec2, Vec3, Vec4};

use super::camera::View;
use super::light::Rig;
use super::raster::{Facing, ScreenTriangle, ScreenVertex};
use super::srgb;
use super::texture::Material;
use super::{RenderMesh, Shading};

const CLAY: Material = Material {
    albedo: Vec3::splat(0.62),
    alpha: 1.0,
    roughness: 0.55,
    metallic: 0.0,
};

/// Per-frame shading state.
pub(crate) struct Shader<'a> {
    mesh: &'a RenderMesh,
    view: &'a View,
    screen: &'a [ScreenVertex],
    shading: Shading,
    rig: Rig,
}

impl<'a> Shader<'a> {
    pub fn new(
        mesh: &'a RenderMesh,
        view: &'a View,
        screen: &'a [ScreenVertex],
        shading: Shading,
    ) -> Self {
        Self {
            mesh,
            view,
            screen,
            shading,
            rig: Rig::new(view),
        }
    }

    /// The linear color and straight alpha of pixel (x, y), known to show triangle `id`.
    pub fn pixel(&self, x: u32, y: u32, id: u32) -> Vec4 {
        let indices = self.mesh.triangles[id as usize];
        let triangle = ScreenTriangle::new(self.screen, indices, Facing::Both)
            .expect("a visible triangle projects");
        let inside = triangle
            .weights(x as i32, y as i32)
            .expect("the pixel is inside its triangle");
        let weights = triangle.perspective(inside);
        let blend = |values: &[Vec3]| -> Vec3 {
            (0..3)
                .map(|i| values[indices[i] as usize] * weights[i])
                .sum()
        };

        let to_eye = (self.view.eye - blend(&self.mesh.positions)).normalize();
        let mut normal = blend(&self.mesh.normals).try_normalize().unwrap_or(to_eye);
        if normal.dot(to_eye) < 0.0 {
            normal = -normal;
        }
        if self.shading == Shading::Normals {
            return self.normal_color(normal);
        }
        let material = self.material(&triangle, indices, weights, (x as i32, y as i32));
        self.rig
            .lit(&material, normal, to_eye)
            .extend(material.alpha)
    }

    /// Unlit, so the sRGB values themselves show the normal; returned as linear light.
    fn normal_color(&self, normal: Vec3) -> Vec4 {
        let view = self.view;
        let camera_space = Vec3::new(
            normal.dot(view.right),
            normal.dot(view.up),
            normal.dot(-view.forward),
        );
        let [r, g, b] = (camera_space * 0.5 + 0.5)
            .to_array()
            .map(|c| srgb::to_linear((c * 255.0).round() as u8));
        Vec4::new(r, g, b, 1.0)
    }

    /// The texture under the pixel, filtered over the texels the pixel spans: the UV
    /// steps to the next pixel right and down, measured on the triangle's plane.
    fn material(
        &self,
        triangle: &ScreenTriangle,
        indices: [u32; 3],
        weights: [f32; 3],
        (x, y): (i32, i32),
    ) -> Material {
        let (Shading::Material, Some(texture), Some(uvs)) =
            (self.shading, &self.mesh.texture, &self.mesh.uvs)
        else {
            return CLAY;
        };
        let uv_at = |weights: [f32; 3]| -> Vec2 {
            (0..3)
                .map(|i| Vec2::from(uvs[indices[i] as usize]) * weights[i])
                .sum()
        };
        let uv = uv_at(weights);
        let step = |dx: i32, dy: i32| {
            let next = triangle.perspective(triangle.barycentric(x + dx, y + dy));
            ((uv_at(next) - uv) * texture.size()).length()
        };
        texture.sample(uv, step(1, 0).max(step(0, 1)))
    }
}
