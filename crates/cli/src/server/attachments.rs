use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::codec::{decode_image_bytes, inspect_image_dimensions};
use ion_engine::media::{MAX_AGGREGATE_INPUT_PIXELS, MAX_INPUT_IMAGE_DIM};
use ion_engine::{ImageBuffer, VideoRequest};
use ion_model::ModelManifest;
use tokio::sync::Semaphore;

use super::hub::HubError;

const MAX_ENCODED_IMAGE_BYTES: usize = 24 * 1024 * 1024;
static ATTACHMENT_DECODERS: Semaphore = Semaphore::const_new(4);

pub(super) async fn decode_attachments<T: Send + 'static>(
    decode: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, HubError> {
    let permit = ATTACHMENT_DECODERS
        .acquire()
        .await
        .map_err(|err| HubError::Internal(err.to_string()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        decode().map_err(HubError::InvalidRequest)
    })
    .await
    .map_err(|err| HubError::Internal(err.to_string()))?
}

pub(super) fn decode_image_inputs(
    manifest: &ModelManifest,
    guidance_scale: f32,
    images: &[String],
) -> Result<Vec<ImageBuffer>, String> {
    let mut pixels = 0;
    let raws = parse_b64_headers_checked(images, &mut pixels)?;
    let dims: Vec<_> = raws.iter().map(|(_, dims)| *dims).collect();
    ion_engine::media::factory::validate_family_image_headers(manifest, &dims, guidance_scale)
        .map_err(|err| err.to_string())?;
    raws.into_iter().map(decode_image).collect()
}

pub(super) fn decode_mesh_inputs(images: &[String]) -> Result<Vec<ImageBuffer>, String> {
    let mut pixels = 0;
    let raws = parse_b64_headers_checked(images, &mut pixels)?;
    raws.into_iter().map(decode_image).collect()
}

pub(super) fn decode_video_inputs(
    req: &mut VideoRequest,
    first: Option<&str>,
    last: Option<&str>,
    references: &[String],
) -> Result<(), String> {
    let mut pixels = 0;
    let first = first
        .map(|payload| decode_b64_and_check_header(payload, &mut pixels))
        .transpose()?;
    let last = last
        .map(|payload| decode_b64_and_check_header(payload, &mut pixels))
        .transpose()?;
    let raws = parse_b64_headers_checked(references, &mut pixels)?;
    req.first_frame = first.map(decode_image).transpose()?;
    req.last_frame = last.map(decode_image).transpose()?;
    req.reference_images = raws
        .into_iter()
        .map(decode_image)
        .collect::<Result<_, _>>()?;
    Ok(())
}

fn decode_image((bytes, _): EncodedImageHeader) -> Result<ImageBuffer, String> {
    decode_image_bytes(&bytes).map_err(|err| err.to_string())
}

type EncodedImageHeader = (Vec<u8>, (u32, u32));

fn parse_b64_headers_checked(
    items: &[String],
    running_pixels: &mut u64,
) -> Result<Vec<EncodedImageHeader>, String> {
    let mut out = Vec::with_capacity(items.len());
    for s in items {
        out.push(decode_b64_and_check_header(s, running_pixels)?);
    }
    Ok(out)
}

fn decode_b64_and_check_header(
    s: &str,
    running_pixels: &mut u64,
) -> Result<(Vec<u8>, (u32, u32)), String> {
    let payload = s.split_once(',').map_or(s, |(_, rhs)| rhs).trim();
    if payload.len() > (MAX_ENCODED_IMAGE_BYTES * 4) / 3 + 4 {
        return Err(format!(
            "encoded image exceeds {} MiB limit",
            MAX_ENCODED_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let raw = BASE64
        .decode(payload)
        .map_err(|e| format!("invalid base64 image: {e}"))?;
    if raw.len() > MAX_ENCODED_IMAGE_BYTES {
        return Err(format!(
            "decoded image file exceeds {} MiB limit",
            MAX_ENCODED_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let (w, h) = inspect_image_dimensions(&raw).map_err(|e| e.to_string())?;
    if w == 0 || h == 0 || w > MAX_INPUT_IMAGE_DIM || h > MAX_INPUT_IMAGE_DIM {
        return Err(format!(
            "input image {w}x{h} exceeds maximum 1..={MAX_INPUT_IMAGE_DIM}"
        ));
    }
    *running_pixels = running_pixels.saturating_add((w as u64).saturating_mul(h as u64));
    if *running_pixels > MAX_AGGREGATE_INPUT_PIXELS {
        return Err(format!(
            "aggregate input image area exceeds {MAX_AGGREGATE_INPUT_PIXELS} pixels"
        ));
    }
    Ok((raw, (w, h)))
}
