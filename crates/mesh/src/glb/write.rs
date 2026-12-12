use std::io::Cursor;

use image::ImageFormat;
use serde_json::{Map, Value, json};

use super::{CHUNK_BIN, CHUNK_JSON, COMPONENT_F32, COMPONENT_U32, MAGIC, VERSION, to_y_up};
use crate::{AlphaMode, Asset, MeshError, Part, PbrTextures};

const TARGET_VERTICES: u32 = 34962;
const TARGET_INDICES: u32 = 34963;
const FILTER_LINEAR: u32 = 9729;
const FILTER_LINEAR_MIPMAP_LINEAR: u32 = 9987;
const WRAP_CLAMP: u32 = 33071;

/// Encodes the asset as a GLB file: one primitive and one material per non-empty part,
/// all sharing the vertices and textures. Normals and UVs are written when the mesh has
/// them; without textures the materials are a plain light gray.
pub fn write(asset: &Asset) -> Result<Vec<u8>, MeshError> {
    let mesh = &asset.mesh;
    let mut buffer = Buffer::default();
    let mut attributes = Map::new();
    let positions: Vec<[f32; 3]> = mesh.positions.iter().map(|p| to_y_up(*p)).collect();
    attributes.insert(
        "POSITION".into(),
        buffer.floats(&positions, "VEC3", true).into(),
    );
    if let Some(normals) = &mesh.normals {
        let normals: Vec<[f32; 3]> = normals.iter().map(|n| to_y_up(*n)).collect();
        attributes.insert(
            "NORMAL".into(),
            buffer.floats(&normals, "VEC3", false).into(),
        );
    }
    if let Some(uvs) = &mesh.uvs {
        attributes.insert(
            "TEXCOORD_0".into(),
            buffer.floats(uvs, "VEC2", false).into(),
        );
    }
    let parts: Vec<&Part> = asset
        .parts
        .iter()
        .filter(|part| !part.faces.is_empty())
        .collect();
    let mut primitives = Vec::new();
    for (material, part) in parts.iter().enumerate() {
        let faces = &mesh.triangles[part.faces.clone()];
        primitives.push(json!({
            "attributes": attributes, "indices": buffer.indices(faces.as_flattened()),
            "material": material, "mode": 4,
        }));
    }

    let mut document = json!({
        "asset": { "version": "2.0", "generator": "ion-mesh" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": primitives }],
    });
    let textured = asset.textures.is_some();
    let materials: Vec<Value> = parts.iter().map(|part| material(part, textured)).collect();
    if let Some(textures) = &asset.textures {
        document["images"] = buffer.images(textures)?;
        document["textures"] =
            json!([{ "source": 0, "sampler": 0 }, { "source": 1, "sampler": 0 }]);
        document["samplers"] = json!([{
            "magFilter": FILTER_LINEAR, "minFilter": FILTER_LINEAR_MIPMAP_LINEAR,
            "wrapS": WRAP_CLAMP, "wrapT": WRAP_CLAMP,
        }]);
    }
    document["materials"] = materials.into();
    document["buffers"] = json!([{ "byteLength": buffer.bytes.len() }]);
    document["bufferViews"] = buffer.views.into();
    document["accessors"] = buffer.accessors.into();
    Ok(container(document.to_string().into_bytes(), buffer.bytes))
}

fn material(part: &Part, textured: bool) -> Value {
    let pbr = if textured {
        json!({
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
            "baseColorTexture": { "index": 0 },
            "metallicRoughnessTexture": { "index": 1 },
        })
    } else {
        json!({
            "baseColorFactor": [0.8, 0.8, 0.8, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.6,
        })
    };
    json!({
        "pbrMetallicRoughness": pbr,
        "alphaMode": alpha_mode_name(part.alpha_mode),
        "doubleSided": part.double_sided,
    })
}

fn alpha_mode_name(mode: AlphaMode) -> &'static str {
    match mode {
        AlphaMode::Opaque => "OPAQUE",
        AlphaMode::Blend => "BLEND",
    }
}

/// The binary chunk under construction, with the views and accessors that describe it.
#[derive(Default)]
struct Buffer {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Buffer {
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        pad(&mut self.bytes, 0);
        let mut view = json!({
            "buffer": 0, "byteOffset": self.bytes.len(), "byteLength": data.len(),
        });
        if let Some(target) = target {
            view["target"] = target.into();
        }
        self.bytes.extend_from_slice(data);
        self.views.push(view);
        self.views.len() - 1
    }

    fn floats<const N: usize>(&mut self, rows: &[[f32; N]], kind: &str, bounds: bool) -> usize {
        let data: Vec<u8> = rows
            .as_flattened()
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let view = self.view(&data, Some(TARGET_VERTICES));
        let mut accessor = json!({
            "bufferView": view, "componentType": COMPONENT_F32, "count": rows.len(), "type": kind,
        });
        if bounds {
            let fold = |pick: fn(f32, f32) -> f32, start: f32| {
                rows.iter().fold([start; N], |acc, row| {
                    std::array::from_fn(|i| pick(acc[i], row[i]))
                })
            };
            accessor["min"] = fold(f32::min, f32::INFINITY).to_vec().into();
            accessor["max"] = fold(f32::max, f32::NEG_INFINITY).to_vec().into();
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    fn indices(&mut self, indices: &[u32]) -> usize {
        let data: Vec<u8> = indices
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let view = self.view(&data, Some(TARGET_INDICES));
        self.accessors.push(json!({
            "bufferView": view, "componentType": COMPONENT_U32,
            "count": indices.len(), "type": "SCALAR",
        }));
        self.accessors.len() - 1
    }

    fn images(&mut self, textures: &PbrTextures) -> Result<Value, MeshError> {
        let base_color = self.png(|out| textures.base_color.write_to(out, ImageFormat::Png))?;
        let metallic_roughness =
            self.png(|out| textures.metallic_roughness.write_to(out, ImageFormat::Png))?;
        Ok(json!([base_color, metallic_roughness]))
    }

    fn png(
        &mut self,
        encode: impl FnOnce(&mut Cursor<Vec<u8>>) -> image::ImageResult<()>,
    ) -> Result<Value, MeshError> {
        let mut out = Cursor::new(Vec::new());
        encode(&mut out)?;
        let view = self.view(out.get_ref(), None);
        Ok(json!({ "bufferView": view, "mimeType": "image/png" }))
    }
}

fn pad(bytes: &mut Vec<u8>, filler: u8) {
    bytes.resize(bytes.len().next_multiple_of(4), filler);
}

fn container(mut json: Vec<u8>, mut bin: Vec<u8>) -> Vec<u8> {
    pad(&mut json, b' ');
    pad(&mut bin, 0);
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    for word in [MAGIC, VERSION, total as u32, json.len() as u32, CHUNK_JSON] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(&json);
    for word in [bin.len() as u32, CHUNK_BIN] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(&bin);
    out
}
