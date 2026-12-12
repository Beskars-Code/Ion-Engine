use image::ImageFormat;
use serde_json::Value;

use super::{CHUNK_BIN, CHUNK_JSON, COMPONENT_F32, COMPONENT_U32, MAGIC, from_y_up};
use crate::{AlphaMode, Asset, Mesh, MeshError, Part, PbrTextures};

/// Decodes a GLB file written by [`super::write`]. Other glTF files are rejected
/// unless they happen to use the same layout (one mesh whose primitives share
/// their vertex attributes, float attributes, 32-bit indices, embedded PNG
/// textures, the same textures in every material).
pub fn read(bytes: &[u8]) -> Result<Asset, MeshError> {
    let (json, bin) = chunks(bytes)?;
    let document: Value =
        serde_json::from_slice(json).map_err(|error| invalid(error.to_string()))?;
    let file = File {
        document: &document,
        bin,
    };
    let primitives = document["meshes"][0]["primitives"]
        .as_array()
        .filter(|primitives| !primitives.is_empty())
        .ok_or_else(|| invalid("no mesh primitive"))?;
    let attributes = &primitives[0]["attributes"];
    let vectors = |name: &str| -> Result<Option<Vec<[f32; 3]>>, MeshError> {
        let rows = file.optional_floats::<3>(&attributes[name])?;
        Ok(rows.map(|rows| rows.into_iter().map(from_y_up).collect()))
    };

    let positions = vectors("POSITION")?.ok_or_else(|| invalid("no POSITION attribute"))?;
    let mut triangles = Vec::new();
    let mut parts = Vec::with_capacity(primitives.len());
    for primitive in primitives {
        if &primitive["attributes"] != attributes {
            return Err(invalid("primitives do not share their vertices"));
        }
        let first = triangles.len();
        triangles.extend(file.triangles(&primitive["indices"])?);
        parts.push(part(file.material(primitive), first..triangles.len()));
    }
    Ok(Asset {
        mesh: Mesh {
            positions,
            triangles,
            normals: vectors("NORMAL")?,
            uvs: file.optional_floats::<2>(&attributes["TEXCOORD_0"])?,
        },
        textures: file.textures(file.material(&primitives[0]))?,
        parts,
    })
}

fn part(material: &Value, faces: std::ops::Range<usize>) -> Part {
    let alpha_mode = match material["alphaMode"].as_str() {
        Some("BLEND") => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    };
    Part {
        faces,
        alpha_mode,
        double_sided: material["doubleSided"].as_bool().unwrap_or(false),
    }
}

fn invalid(message: impl Into<String>) -> MeshError {
    MeshError::InvalidGlb(message.into())
}

/// A JSON array index; a missing one points past any array, which reads as null.
fn index(value: &Value) -> usize {
    value.as_u64().map_or(usize::MAX, |index| index as usize)
}

fn word(bytes: &[u8], at: usize) -> Result<u32, MeshError> {
    let slice = bytes
        .get(at..at + 4)
        .ok_or_else(|| invalid("file is truncated"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Splits the container into its JSON and binary chunks.
fn chunks(bytes: &[u8]) -> Result<(&[u8], &[u8]), MeshError> {
    if word(bytes, 0)? != MAGIC {
        return Err(invalid("not a GLB file"));
    }
    let json_end = 20 + word(bytes, 12)? as usize;
    if word(bytes, 16)? != CHUNK_JSON || word(bytes, json_end + 4)? != CHUNK_BIN {
        return Err(invalid("expected a JSON chunk followed by a BIN chunk"));
    }
    let bin_start = json_end + 8;
    let bin_end = bin_start + word(bytes, json_end)? as usize;
    let bin = bytes
        .get(bin_start..bin_end)
        .ok_or_else(|| invalid("BIN chunk is truncated"))?;
    Ok((&bytes[20..json_end], bin))
}

struct File<'a> {
    document: &'a Value,
    bin: &'a [u8],
}

impl File<'_> {
    fn view(&self, view_index: &Value) -> Result<&[u8], MeshError> {
        let view = &self.document["bufferViews"][index(view_index)];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"]
            .as_u64()
            .ok_or_else(|| invalid("missing buffer view"))?;
        self.bin
            .get(start..start + length as usize)
            .ok_or_else(|| invalid("buffer view is out of range"))
    }

    /// The bytes of an accessor of 4-byte components, checked against its declared type.
    fn accessor(
        &self,
        accessor_index: &Value,
        component_type: u64,
        components: usize,
    ) -> Result<&[u8], MeshError> {
        let accessor = &self.document["accessors"][index(accessor_index)];
        if accessor["componentType"].as_u64() != Some(component_type) {
            return Err(invalid("missing accessor or unsupported component type"));
        }
        let start = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = accessor["count"].as_u64().unwrap_or(0) as usize * components * 4;
        self.view(&accessor["bufferView"])?
            .get(start..start + length)
            .ok_or_else(|| invalid("accessor is out of range"))
    }

    fn material(&self, primitive: &Value) -> &Value {
        &self.document["materials"][index(&primitive["material"])]
    }

    fn triangles(&self, accessor_index: &Value) -> Result<Vec<[u32; 3]>, MeshError> {
        let indices = self.accessor(accessor_index, COMPONENT_U32, 1)?;
        let word =
            |t: &[u8], at: usize| u32::from_le_bytes([t[at], t[at + 1], t[at + 2], t[at + 3]]);
        Ok(indices
            .chunks_exact(12)
            .map(|t| [0, 4, 8].map(|at| word(t, at)))
            .collect())
    }

    fn optional_floats<const N: usize>(
        &self,
        accessor_index: &Value,
    ) -> Result<Option<Vec<[f32; N]>>, MeshError> {
        if accessor_index.is_null() {
            return Ok(None);
        }
        let bytes = self.accessor(accessor_index, COMPONENT_F32, N)?;
        let float = |at: usize| {
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let rows = (0..bytes.len() / (4 * N))
            .map(|row| std::array::from_fn(|column| float((row * N + column) * 4)))
            .collect();
        Ok(Some(rows))
    }

    fn textures(&self, material: &Value) -> Result<Option<PbrTextures>, MeshError> {
        let pbr = &material["pbrMetallicRoughness"];
        if pbr["baseColorTexture"].is_null() {
            return Ok(None);
        }
        Ok(Some(PbrTextures {
            base_color: self.image(&pbr["baseColorTexture"])?.into_rgba8(),
            metallic_roughness: self.image(&pbr["metallicRoughnessTexture"])?.into_rgb8(),
        }))
    }

    fn image(&self, texture_info: &Value) -> Result<image::DynamicImage, MeshError> {
        let texture = &self.document["textures"][index(&texture_info["index"])];
        let image = &self.document["images"][index(&texture["source"])];
        let png = self.view(&image["bufferView"])?;
        Ok(image::load_from_memory_with_format(png, ImageFormat::Png)?)
    }
}
