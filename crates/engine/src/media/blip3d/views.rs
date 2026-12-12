//! Turns request images into the two framings `BLIP-3D` conditions on.
//!
//! Every input is framed like a training render: the object centered on a
//! transparent square at a fixed share of the frame. An input without usable
//! alpha is scaled to fit the frame and cut out by the background remover
//! first, as the upstream demo does. Qwen3-VL then reads that
//! whole frame, while DINOv3 reads a tight square crop around the object. Both
//! see the colors premultiplied onto black.

use crate::error::{EngineError, Result};
use crate::media::ImageBuffer;
use crate::media::resample::{Filter, resize, resize_rgba};

/// Edge length of a framed view, the size of the training renders.
const FRAME_SIZE: u32 = 1024;
/// Share of the frame the object's longer side takes in the training renders.
const OBJECT_FILL: f64 = 0.55;
/// Alpha above which a pixel counts as the object (80% opaque).
const SOLID_ALPHA: u8 = 204;
/// Edge length of the Qwen3-VL frame when several views share the prompt
/// (256 tokens per view instead of 1024).
const MULTI_VIEW_QWEN_SIZE: u32 = 512;
/// Edge length DINOv3 reads the object crop at.
pub const DINO_SIZE: usize = 512;
/// Smallest object crop that is resampled to `DINO_SIZE` in one step.
const MIN_CROP_SIZE: u32 = 64;
const DINO_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DINO_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// One input image, ready for both encoders.
pub struct PreparedView {
    /// What Qwen3-VL reads: the whole frame, opaque.
    pub qwen: ImageBuffer,
    /// What DINOv3 reads: the object crop, normalized, channel-major
    /// `[3, DINO_SIZE, DINO_SIZE]`.
    pub dino: Vec<f32>,
}

/// Prepares the views of one request in the order given. When a view has no
/// usable alpha, `open_remover` is called once for what cuts a view out, which
/// is dropped before this returns.
pub fn prepare_views<R>(
    images: &[ImageBuffer],
    open_remover: impl FnOnce() -> Result<R>,
) -> Result<Vec<PreparedView>>
where
    R: Fn(&ImageBuffer) -> Result<ImageBuffer>,
{
    let frames = frames(images, open_remover)?;
    let qwen_size = match frames.len() {
        1 => FRAME_SIZE,
        _ => MULTI_VIEW_QWEN_SIZE,
    };
    frames
        .iter()
        .enumerate()
        .map(|(index, frame)| prepare_view(frame, index + 1, qwen_size))
        .collect()
}

/// Whether an image carries usable alpha: some pixel is not solid, so the alpha
/// separates an object from its surroundings. Upstream only asks for one pixel
/// below 255, which lets a nearly opaque generated image through uncut.
pub(crate) fn has_alpha(image: &ImageBuffer) -> bool {
    image.rgba.chunks_exact(4).any(|px| px[3] <= SOLID_ALPHA)
}

/// The images framed, the remover opened only when one lacks usable alpha.
fn frames<R>(
    images: &[ImageBuffer],
    open_remover: impl FnOnce() -> Result<R>,
) -> Result<Vec<ImageBuffer>>
where
    R: Fn(&ImageBuffer) -> Result<ImageBuffer>,
{
    let cut_out = match images.iter().all(has_alpha) {
        true => None,
        false => Some(open_remover()?),
    };
    images
        .iter()
        .enumerate()
        .map(|(index, image)| frame(image, index + 1, cut_out.as_ref()))
        .collect()
}

/// One input framed. A `FRAME_SIZE` square that comes with alpha is taken as
/// already framed, the upstream demo's test for a prepared input.
fn frame<R>(image: &ImageBuffer, ordinal: usize, cut_out: Option<&R>) -> Result<ImageBuffer>
where
    R: Fn(&ImageBuffer) -> Result<ImageBuffer>,
{
    validate_view(image, ordinal)?;
    let given_alpha = has_alpha(image);
    if given_alpha && image.width == FRAME_SIZE && image.height == FRAME_SIZE {
        return Ok(image.clone());
    }
    let fitted = within_frame(image)?;
    let object = match cut_out {
        Some(cut_out) if !given_alpha => cut_out(&fitted)?,
        _ => fitted,
    };
    center_object(&object, ordinal)
}

fn prepare_view(frame: &ImageBuffer, ordinal: usize, qwen_size: u32) -> Result<PreparedView> {
    let bounds = SolidBounds::of(frame).ok_or_else(|| no_object(ordinal))?;
    let mut crop = onto_black(&object_crop(frame, &bounds));
    if crop.width < MIN_CROP_SIZE {
        crop = resize(&crop, MIN_CROP_SIZE, MIN_CROP_SIZE, Filter::Lanczos)?;
    }
    let crop = resize(&crop, DINO_SIZE as u32, DINO_SIZE as u32, Filter::Lanczos)?;
    Ok(PreparedView {
        qwen: resize(&onto_black(frame), qwen_size, qwen_size, Filter::Lanczos)?,
        dino: normalized_planes(&crop),
    })
}

/// Bounding box of the solid pixels, edges inclusive.
struct SolidBounds {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl SolidBounds {
    fn of(img: &ImageBuffer) -> Option<Self> {
        let solid = img
            .rgba
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, px)| px[3] > SOLID_ALPHA)
            .map(|(index, _)| (index as u32 % img.width, index as u32 / img.width));
        solid.fold(None, |bounds: Option<Self>, (x, y)| {
            let b = bounds.unwrap_or(Self {
                x0: x,
                y0: y,
                x1: x,
                y1: y,
            });
            Some(Self {
                x0: b.x0.min(x),
                y0: b.y0.min(y),
                x1: b.x1.max(x),
                y1: b.y1.max(y),
            })
        })
    }

    /// Longer side of the box, as the distance between its edge pixels.
    fn extent(&self) -> u32 {
        (self.x1 - self.x0).max(self.y1 - self.y0)
    }
}

/// Reject unsuitable inputs before the server switches the resident model: a
/// view with alpha must have a solid object. A view without alpha is checked
/// once it is cut out.
pub(crate) fn validate_view(image: &ImageBuffer, ordinal: usize) -> Result<()> {
    if has_alpha(image) && SolidBounds::of(image).is_none() {
        return Err(no_object(ordinal));
    }
    Ok(())
}

/// Centers the object on a transparent square at the training share of the
/// frame.
fn center_object(image: &ImageBuffer, ordinal: usize) -> Result<ImageBuffer> {
    let bounds = SolidBounds::of(image)
        .filter(|bounds| bounds.extent() > 0)
        .ok_or_else(|| no_object(ordinal))?;
    let side = (f64::from(bounds.extent()) / OBJECT_FILL) as u32;
    // Source coordinate that lands on canvas coordinate 0: the box center goes to the canvas center.
    let origin = |low: u32, high: u32| i64::from(low + (high - low) / 2) - i64::from(side / 2);
    let (left, top) = (origin(bounds.x0, bounds.x1), origin(bounds.y0, bounds.y1));
    let canvas = shifted(image, side, left, top, |x, y| {
        (bounds.x0..=bounds.x1).contains(&x) && (bounds.y0..=bounds.y1).contains(&y)
    });
    resize_rgba(&canvas, FRAME_SIZE, FRAME_SIZE, Filter::Lanczos)
}

/// Scales an image down until its longer side fits the frame.
fn within_frame(image: &ImageBuffer) -> Result<ImageBuffer> {
    let longest = image.width.max(image.height);
    if longest <= FRAME_SIZE {
        return Ok(image.clone());
    }
    let scale = f64::from(FRAME_SIZE) / f64::from(longest);
    let scaled = |side: u32| (f64::from(side) * scale).round_ties_even().max(1.0) as u32;
    resize_rgba(
        image,
        scaled(image.width),
        scaled(image.height),
        Filter::Lanczos,
    )
}

/// The square around the solid pixels that DINOv3 reads. Its corner is rounded
/// half to even like the reference crop, so both sample the same pixels.
fn object_crop(frame: &ImageBuffer, bounds: &SolidBounds) -> ImageBuffer {
    let half = i64::from(bounds.extent().max(2) / 2);
    let corner = |low: u32, high: u32| {
        let doubled = i64::from(low) + i64::from(high) - 2 * half;
        let floor = doubled.div_euclid(2);
        floor + i64::from(doubled % 2 != 0 && floor % 2 != 0)
    };
    let (left, top) = (corner(bounds.x0, bounds.x1), corner(bounds.y0, bounds.y1));
    shifted(frame, (2 * half) as u32, left, top, |_, _| true)
}

/// A transparent `side` square whose pixel `(x, y)` is the source pixel at
/// `(x + left, y + top)` when that pixel exists and `keeps` it.
fn shifted(
    source: &ImageBuffer,
    side: u32,
    left: i64,
    top: i64,
    keeps: impl Fn(u32, u32) -> bool,
) -> ImageBuffer {
    let mut rgba = vec![0u8; side as usize * side as usize * 4];
    for (index, px) in rgba.chunks_exact_mut(4).enumerate() {
        let x = (index as u32 % side) as i64 + left;
        let y = (index as u32 / side) as i64 + top;
        let inside =
            (0..i64::from(source.width)).contains(&x) && (0..i64::from(source.height)).contains(&y);
        if inside && keeps(x as u32, y as u32) {
            let start = (y as usize * source.width as usize + x as usize) * 4;
            px.copy_from_slice(&source.rgba[start..start + 4]);
        }
    }
    ImageBuffer {
        width: side,
        height: side,
        rgba,
    }
}

/// Premultiplies the colors by alpha and makes the image opaque. The float
/// steps and the truncation mirror the reference, value for value.
fn onto_black(img: &ImageBuffer) -> ImageBuffer {
    let mut out = img.clone();
    for px in out.rgba.chunks_exact_mut(4) {
        let alpha = f32::from(px[3]) / 255.0;
        for color in &mut px[..3] {
            *color = (f32::from(*color) / 255.0 * alpha * 255.0) as u8;
        }
        px[3] = u8::MAX;
    }
    out
}

/// Channel-major `[3, height, width]` pixels under the ImageNet statistics.
fn normalized_planes(img: &ImageBuffer) -> Vec<f32> {
    (0..3)
        .flat_map(|channel| {
            img.rgba.chunks_exact(4).map(move |px| {
                (f32::from(px[channel]) / 255.0 - DINO_MEAN[channel]) / DINO_STD[channel]
            })
        })
        .collect()
}

fn no_object(ordinal: usize) -> EngineError {
    EngineError::InvalidMediaRequest(format!("input image {ordinal} shows no solid object"))
}
