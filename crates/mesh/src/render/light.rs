//! The studio light rig, after BLIP-3D's demo stage: a warm key above left of the
//! camera, a dim white fill low right, a cool and a warm rim behind the model, and a
//! sky over ground ambient. The lights turn with the camera, so every side of the
//! model is lit the way its front is.

use glam::Vec3;

use super::camera::View;
use super::texture::Material;

/// Per light: the direction toward it in camera axes (right, up, toward the viewer),
/// and its linear color times its intensity.
const LIGHTS: [(Vec3, Vec3); 4] = [
    (Vec3::new(-0.5, 0.6, 0.62), Vec3::new(1.05, 1.0, 0.94)),
    (Vec3::new(0.7, -0.1, 0.7), Vec3::new(0.16, 0.16, 0.16)),
    (Vec3::new(-0.55, 0.3, -0.78), Vec3::new(0.5, 0.82, 0.9)),
    (Vec3::new(0.6, 0.25, -0.76), Vec3::new(0.9, 0.56, 0.36)),
];
const AMBIENT_GROUND: f32 = 0.08;
const AMBIENT_SKY: f32 = 0.24;
/// Caps a highlight at a few times the light's own brightness: sharper peaks would
/// be single bright samples that flicker as the model turns.
const SPECULAR_LIMIT: f32 = 4.0;

pub(crate) struct Rig {
    /// Unit vector toward each light in world space, and its color.
    lights: [(Vec3, Vec3); 4],
}

impl Rig {
    pub fn new(view: &View) -> Self {
        Self {
            lights: LIGHTS.map(|(toward, color)| {
                let world = view.right * toward.x + view.up * toward.y - view.forward * toward.z;
                (world.normalize(), color)
            }),
        }
    }

    /// Linear light leaving a surface point toward the eye: Lambert diffuse and a
    /// Blinn-Phong highlight per light that widens with roughness and takes the base
    /// color on metals, plus the ambient.
    pub fn lit(&self, material: &Material, normal: Vec3, to_eye: Vec3) -> Vec3 {
        let sky = normal.z * 0.5 + 0.5;
        let ambient = AMBIENT_GROUND + (AMBIENT_SKY - AMBIENT_GROUND) * sky;
        let diffuse = material.albedo * (1.0 - material.metallic);
        let reflectance = Vec3::splat(0.04).lerp(material.albedo, material.metallic);
        let width = material.roughness.clamp(0.08, 1.0).powi(2);
        let exponent = 2.0 / (width * width) - 2.0;

        let mut light = (diffuse + reflectance * material.metallic) * ambient;
        for (toward, color) in &self.lights {
            let facing = normal.dot(*toward);
            if facing <= 0.0 {
                continue;
            }
            let half = (*toward + to_eye).normalize();
            let peak = normal.dot(half).max(0.0).powf(exponent) * (exponent + 2.0) / 8.0;
            light += *color * facing * (diffuse + reflectance * peak.min(SPECULAR_LIMIT));
        }
        light
    }
}
