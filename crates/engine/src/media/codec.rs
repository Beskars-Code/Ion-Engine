//! Image (PNG/JPEG/WebP), Audio (16-bit PCM WAV), and Video (MJPEG+PCM AVI
//! with optional `ffmpeg` H.264/AAC MP4 remux) encoding and decoding.

use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use image::{ImageFormat, ImageReader, RgbaImage};

use super::{AudioBuffer, ImageBuffer, VideoOutput};
use crate::error::{EngineError, Result};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Reads image dimensions from the encoded header without decoding pixels.
pub fn inspect_image_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| EngineError::InvalidMediaRequest(format!("invalid image header: {e}")))?;
    reader
        .into_dimensions()
        .map_err(|e| EngineError::InvalidMediaRequest(format!("cannot read image dimensions: {e}")))
}

/// Decodes PNG, JPEG, or WebP bytes into an RGBA8 [`ImageBuffer`] after verifying
/// header dimensions stay within `(max_dim, max_pixels)`.
pub fn decode_image_bytes_checked(
    bytes: &[u8],
    max_dim: u32,
    max_pixels: u64,
) -> Result<ImageBuffer> {
    let (w, h) = inspect_image_dimensions(bytes)?;
    if w == 0 || h == 0 || w > max_dim || h > max_dim {
        return Err(EngineError::InvalidMediaRequest(format!(
            "input image {w}x{h} exceeds maximum 1..={max_dim}"
        )));
    }
    let area = (w as u64).saturating_mul(h as u64);
    if area > max_pixels {
        return Err(EngineError::InvalidMediaRequest(format!(
            "input image {w}x{h} ({area} px) exceeds maximum {max_pixels} pixels"
        )));
    }
    decode_image_bytes(bytes)
}

/// Decodes PNG, JPEG, or WebP bytes into an RGBA8 [`ImageBuffer`].
pub fn decode_image_bytes(bytes: &[u8]) -> Result<ImageBuffer> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| EngineError::InvalidMediaRequest(format!("invalid image bytes: {e}")))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    ImageBuffer::new(width, height, img.into_raw())
}

pub fn load_image_file(path: &Path) -> Result<ImageBuffer> {
    let bytes = fs::read(path).map_err(|e| {
        EngineError::InvalidMediaRequest(format!("cannot read {}: {e}", path.display()))
    })?;
    decode_image_bytes(&bytes)
}

/// Encodes an RGBA8 [`ImageBuffer`] as PNG bytes.
pub fn encode_png_bytes(img: &ImageBuffer) -> Result<Vec<u8>> {
    let rgba = RgbaImage::from_raw(img.width, img.height, img.rgba.clone())
        .ok_or_else(|| EngineError::InvalidMediaRequest("invalid RGBA buffer dimensions".into()))?;
    let mut buf = Cursor::new(Vec::new());
    rgba.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| EngineError::InvalidMediaRequest(format!("PNG encode failed: {e}")))?;
    Ok(buf.into_inner())
}

pub fn save_png_file(img: &ImageBuffer, path: &Path) -> Result<()> {
    let bytes = encode_png_bytes(img)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, bytes).map_err(|e| {
        EngineError::InvalidMediaRequest(format!("cannot write {}: {e}", path.display()))
    })
}

/// Bilinearly resizes an RGBA8 image to `target_w x target_h`.
pub fn resize_image(img: &ImageBuffer, target_w: u32, target_h: u32) -> Result<ImageBuffer> {
    if img.width == target_w && img.height == target_h {
        return Ok(img.clone());
    }
    let rgba = RgbaImage::from_raw(img.width, img.height, img.rgba.clone())
        .ok_or_else(|| EngineError::InvalidMediaRequest("invalid RGBA buffer dimensions".into()))?;
    let resized = image::imageops::resize(
        &rgba,
        target_w,
        target_h,
        image::imageops::FilterType::CatmullRom,
    );
    ImageBuffer::new(target_w, target_h, resized.into_raw())
}

/// Encodes interleaved F32 PCM (`[-1.0, 1.0]`) as standard 16-bit PCM WAV bytes.
pub fn encode_wav_bytes(audio: &AudioBuffer) -> Vec<u8> {
    let num_samples = audio.samples.len();
    let data_bytes = (num_samples * 2) as u32;
    let byte_rate = audio.sample_rate * (audio.channels as u32) * 2;
    let block_align = audio.channels * 2;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &audio.samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

pub fn save_wav_file(audio: &AudioBuffer, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, encode_wav_bytes(audio)).map_err(|e| {
        EngineError::InvalidMediaRequest(format!("cannot write {}: {e}", path.display()))
    })
}

/// Writes a generated video (and optional stereo audio) to disk.
///
/// Writes a pure-Rust MJPEG AVI (plus sibling `.wav` if audio is present), or
/// remuxes to H.264/AAC MP4 through `ffmpeg` when `path` ends with `.mp4`.
/// Never silently writes AVI bytes into an `.mp4` path.
pub fn save_video_output(video: &VideoOutput, path: &Path) -> Result<()> {
    if video.frames.is_empty() {
        return Err(EngineError::InvalidMediaRequest(
            "video has 0 frames".into(),
        ));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    let wants_mp4 = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));

    if wants_mp4 {
        return save_mp4(video, path);
    }
    let avi_bytes = encode_mjpeg_avi(video)?;
    fs::write(path, avi_bytes).map_err(|e| {
        EngineError::InvalidMediaRequest(format!("cannot write {}: {e}", path.display()))
    })?;
    if let Some(audio) = &video.audio {
        save_wav_file(audio, &path.with_extension("wav"))?;
    }
    Ok(())
}

fn save_mp4(video: &VideoOutput, path: &Path) -> Result<()> {
    let (width, height) = (video.frames[0].width, video.frames[0].height);
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4));
    if width == 0
        || height == 0
        || video.frames.iter().any(|frame| {
            frame.width != width || frame.height != height || Some(frame.rgba.len()) != frame_bytes
        })
    {
        return Err(EngineError::InvalidMediaRequest(
            "video frames must have matching dimensions and valid RGBA buffers".into(),
        ));
    }

    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let wav = video
        .audio
        .as_ref()
        .map(|audio| create_unique_temp_file(dir, "wav", &encode_wav_bytes(audio)))
        .transpose()?;
    let output = create_unique_temp_file(dir, "mp4", &[])?;
    let dimensions = format!("{width}x{height}");
    let fps = video.fps.max(1).to_string();
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        &dimensions,
        "-framerate",
        &fps,
        "-i",
        "pipe:0",
    ]);
    if let Some(wav) = &wav {
        cmd.arg("-i").arg(&wav.0);
        cmd.args(["-c:a", "aac", "-b:a", "192k"]);
    }
    cmd.args([
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]);
    let mut child = cmd
        .arg(&output.0)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|err| {
            EngineError::InvalidMediaRequest(format!("cannot start ffmpeg for MP4 encoding: {err}"))
        })?;
    let mut stdin = child.stdin.take().unwrap();
    let mut rgb = Vec::with_capacity(frame_bytes.unwrap() / 4 * 3);
    let written = video.frames.iter().try_for_each(|frame| {
        rgb.clear();
        for pixel in frame.rgba.chunks_exact(4) {
            rgb.extend_from_slice(&pixel[..3]);
        }
        stdin.write_all(&rgb)
    });
    drop(stdin);
    let status = child.wait().map_err(|err| {
        EngineError::InvalidMediaRequest(format!("cannot wait for ffmpeg: {err}"))
    })?;
    if !status.success() {
        return Err(EngineError::InvalidMediaRequest(format!(
            "ffmpeg MP4 encoding failed ({status})"
        )));
    }
    written
        .and_then(|()| fs::rename(&output.0, path))
        .map_err(|err| {
            EngineError::InvalidMediaRequest(format!("cannot write {}: {err}", path.display()))
        })
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create_unique_temp_file(dir: &Path, ext: &str, bytes: &[u8]) -> Result<TempFileGuard> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".ion-remux-{pid}-{seq}.{ext}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                file.write_all(bytes).map_err(|e| {
                    let _ = fs::remove_file(&candidate);
                    EngineError::InvalidMediaRequest(format!(
                        "cannot write temporary file {}: {e}",
                        candidate.display()
                    ))
                })?;
                return Ok(TempFileGuard(candidate));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "cannot create temporary file in {}: {e}",
                    dir.display()
                )));
            }
        }
    }
    Err(EngineError::InvalidMediaRequest(
        "failed to allocate unique temporary file for MP4 remux".into(),
    ))
}

/// Remuxes AVI video bytes and optional WAV audio bytes into an H.264/AAC MP4
/// using exclusively created temporary files that are cleaned up on exit.
pub fn remux_avi_to_mp4(dst: &Path, avi_bytes: &[u8], wav_bytes: Option<&[u8]>) -> Result<()> {
    let temp_dir = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let _ = fs::create_dir_all(&temp_dir);

    let tmp_avi = create_unique_temp_file(&temp_dir, "avi", avi_bytes)?;
    let tmp_wav = match wav_bytes {
        Some(wav) => Some(create_unique_temp_file(&temp_dir, "wav", wav)?),
        None => None,
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-loglevel", "error", "-i"]).arg(&tmp_avi.0);
    if let Some(wav) = &tmp_wav {
        cmd.arg("-i").arg(&wav.0);
    }
    cmd.args([
        "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
    ]);
    if tmp_wav.is_some() {
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    }
    cmd.arg(dst);
    match cmd.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(EngineError::InvalidMediaRequest(format!(
            "ffmpeg remux to {} failed (exit {status})",
            dst.display()
        ))),
        Err(err) => Err(EngineError::InvalidMediaRequest(format!(
            "cannot write MP4 without `ffmpeg` on PATH ({err}); save as `.avi` instead"
        ))),
    }
}

/// Pure-Rust Motion-JPEG AVI container encoder (zero external binaries needed).
pub fn encode_mjpeg_avi(video: &VideoOutput) -> Result<Vec<u8>> {
    let width = video.frames[0].width;
    let height = video.frames[0].height;
    let fps = video.fps.max(1);
    let mut jpegs = Vec::with_capacity(video.frames.len());
    for frame in &video.frames {
        jpegs.push(encode_jpeg_bytes(frame)?);
    }

    let mut movi = Vec::new();
    movi.extend_from_slice(b"movi");
    let mut offsets = Vec::with_capacity(jpegs.len());
    for jpg in &jpegs {
        let rel_offset = (movi.len() - 4) as u32;
        offsets.push((rel_offset, jpg.len() as u32));
        movi.extend_from_slice(b"00dc");
        movi.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
        movi.extend_from_slice(jpg);
        if jpg.len() % 2 == 1 {
            movi.push(0);
        }
    }

    let hdrl = build_avi_hdrl(width, height, fps, jpegs.len() as u32);
    let idx1 = build_avi_idx1(&offsets);

    let total_size = 4 + (8 + hdrl.len()) + (8 + movi.len()) + (8 + idx1.len());
    let mut out = Vec::with_capacity(total_size + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(total_size as u32).to_le_bytes());
    out.extend_from_slice(b"AVI ");
    write_list(&mut out, &hdrl);
    write_list(&mut out, &movi);
    out.extend_from_slice(b"idx1");
    out.extend_from_slice(&(idx1.len() as u32).to_le_bytes());
    out.extend_from_slice(&idx1);
    Ok(out)
}

fn encode_jpeg_bytes(img: &ImageBuffer) -> Result<Vec<u8>> {
    let rgba = RgbaImage::from_raw(img.width, img.height, img.rgba.clone())
        .ok_or_else(|| EngineError::InvalidMediaRequest("invalid frame RGBA buffer".into()))?;
    let rgb = image::DynamicImage::ImageRgba8(rgba).to_rgb8();
    let mut out = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95);
    encoder
        .encode_image(&rgb)
        .map_err(|e| EngineError::InvalidMediaRequest(format!("JPEG encode failed: {e}")))?;
    Ok(out)
}

fn write_list(dst: &mut Vec<u8>, payload: &[u8]) {
    dst.extend_from_slice(b"LIST");
    dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    dst.extend_from_slice(payload);
}

fn build_avi_hdrl(width: u32, height: u32, fps: u32, frames: u32) -> Vec<u8> {
    let usec_per_frame = 1_000_000u32 / fps;
    let mut avih = Vec::with_capacity(56);
    for v in [
        usec_per_frame,
        0,
        0,
        0x10, // AVIF_HASINDEX
        frames,
        0,
        1, // 1 stream
        0,
        width,
        height,
        0,
        0,
        0,
        0,
    ] {
        avih.extend_from_slice(&v.to_le_bytes());
    }

    let mut strh = Vec::with_capacity(56);
    strh.extend_from_slice(b"vids");
    strh.extend_from_slice(b"MJPG");
    for v in [0u32, 0, 0, 1, fps, 0, frames, 0, 0, 0] {
        strh.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0i16, 0, width as i16, height as i16] {
        strh.extend_from_slice(&v.to_le_bytes());
    }

    let mut strf = Vec::with_capacity(40);
    strf.extend_from_slice(&40u32.to_le_bytes());
    strf.extend_from_slice(&(width as i32).to_le_bytes());
    strf.extend_from_slice(&(height as i32).to_le_bytes());
    strf.extend_from_slice(&1u16.to_le_bytes());
    strf.extend_from_slice(&24u16.to_le_bytes());
    strf.extend_from_slice(b"MJPG");
    strf.extend_from_slice(&(width * height * 3).to_le_bytes());
    for _ in 0..4 {
        strf.extend_from_slice(&0u32.to_le_bytes());
    }

    let mut strl = Vec::new();
    strl.extend_from_slice(b"strl");
    strl.extend_from_slice(b"strh");
    strl.extend_from_slice(&(strh.len() as u32).to_le_bytes());
    strl.extend_from_slice(&strh);
    strl.extend_from_slice(b"strf");
    strl.extend_from_slice(&(strf.len() as u32).to_le_bytes());
    strl.extend_from_slice(&strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);
    write_list(&mut hdrl, &strl);
    hdrl
}

fn build_avi_idx1(offsets: &[(u32, u32)]) -> Vec<u8> {
    let mut idx = Vec::with_capacity(offsets.len() * 16);
    for &(off, len) in offsets {
        idx.extend_from_slice(b"00dc");
        idx.extend_from_slice(&0x10u32.to_le_bytes()); // AVIIF_KEYFRAME
        idx.extend_from_slice(&off.to_le_bytes());
        idx.extend_from_slice(&len.to_le_bytes());
    }
    idx
}

/// Helper to write raw frame PNGs when exporting a frame folder.
pub fn save_frame_sequence(frames: &[ImageBuffer], dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).map_err(|e| {
        EngineError::InvalidMediaRequest(format!("cannot create {}: {e}", dir.display()))
    })?;
    for (i, frame) in frames.iter().enumerate() {
        let file = dir.join(format!("frame_{i:04}.png"));
        let mut f = File::create(&file).map_err(|e| {
            EngineError::InvalidMediaRequest(format!("cannot create {}: {e}", file.display()))
        })?;
        f.write_all(&encode_png_bytes(frame)?).map_err(|e| {
            EngineError::InvalidMediaRequest(format!("cannot write {}: {e}", file.display()))
        })?;
    }
    Ok(())
}

/// Fast CPU-only latent-to-PNG preview of a FlowMatch `x0_hat` estimate (`[h, w, c]`).
///
/// Extracts the top 3 orthogonal spatial principal axes via 6-step deflated power
/// iteration (zero extra VRAM, <2 ms on CPU), maps them to a crisp perceptual RGB
/// preview with `[p2, p98]` contrast stretch, and bilinearly scales to `max_dim`.
pub fn encode_latent_preview_png(
    latents_hwc: &[f32],
    h: usize,
    w: usize,
    c: usize,
    max_dim: u32,
) -> Option<Vec<u8>> {
    let hw = h.checked_mul(w)?;
    if hw == 0 || c == 0 || latents_hwc.len() < hw.checked_mul(c)? {
        return None;
    }
    let rgb = project_latent_rgb(latents_hwc, hw, c);
    let bounds = percentile_rgb_bounds(&rgb, hw);
    let img = rgb_f32_to_rgba_with_bounds(&rgb, h, w, bounds)?;
    let (tw, th) = fit_max_dim(w as u32, h as u32, max_dim.max(16));
    let scaled = image::imageops::resize(&img, tw, th, image::imageops::FilterType::Triangle);
    encode_rgba_png(&scaled)
}

/// Fast CPU-only multi-frame filmstrip preview of MiniMax-H3 `x0_hat` video patches (`[lt, ph, pw, c*4]`).
///
/// Unpatchifies up to 4 evenly spaced latent frames (`2x2` spatial patches), fits one
/// shared 3-axis projection across all sampled frames for temporal consistency, and
/// composites them horizontally with crisp 2 px dividers.
pub fn encode_video_latent_filmstrip_png(
    vid_patches: &[f32],
    lt: usize,
    lh: usize,
    lw: usize,
    c: usize,
    tile_max_w: u32,
) -> Option<Vec<u8>> {
    if lt == 0 || lh < 2 || lw < 2 || c == 0 {
        return None;
    }
    let ph = lh / 2;
    let pw = lw / 2;
    let frame_patch_elems = ph.checked_mul(pw)?.checked_mul(c)?.checked_mul(4)?;
    if vid_patches.len() < lt.checked_mul(frame_patch_elems)? {
        return None;
    }
    let sample_ts: Vec<usize> = if lt <= 4 {
        (0..lt).collect()
    } else {
        vec![0, lt / 3, (2 * lt) / 3, lt - 1]
    };
    let n_tiles = sample_ts.len();
    let hw = lh * lw;
    let mut joined = vec![0f32; n_tiles * hw * c];
    for (ti, &t) in sample_ts.iter().enumerate() {
        let base_dst = ti * hw * c;
        for py in 0..ph {
            for px in 0..pw {
                let src = ((t * ph + py) * pw + px) * c * 4;
                let mut k = 0;
                for ch in 0..c {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let p = (py * 2 + dy) * lw + (px * 2 + dx);
                            joined[base_dst + p * c + ch] = vid_patches[src + k];
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    let rgb = project_latent_rgb(&joined, n_tiles * hw, c);
    let bounds = percentile_rgb_bounds(&rgb, n_tiles * hw);
    let (tw, th) = fit_max_width(lw as u32, lh as u32, tile_max_w.max(32));
    let gap = 2u32;
    let total_w = tw * (n_tiles as u32) + gap * ((n_tiles as u32).saturating_sub(1));
    let mut strip = RgbaImage::from_pixel(total_w, th, image::Rgba([0x26, 0x2b, 0x38, 0xff]));
    for ti in 0..n_tiles {
        let slice = &rgb[ti * hw * 3..(ti + 1) * hw * 3];
        let tile = rgb_f32_to_rgba_with_bounds(slice, lh, lw, bounds)?;
        let scaled = image::imageops::resize(&tile, tw, th, image::imageops::FilterType::Triangle);
        let x0 = (ti as u32) * (tw + gap);
        image::imageops::overlay(&mut strip, &scaled, i64::from(x0), 0);
    }
    encode_rgba_png(&strip)
}

fn project_latent_rgb(data: &[f32], n: usize, c: usize) -> Vec<f32> {
    let mut mean = vec![0f32; c];
    let inv_n = 1.0 / (n.max(1) as f32);
    for p in 0..n {
        let row = &data[p * c..(p + 1) * c];
        for (ch, &v) in row.iter().enumerate() {
            if v.is_finite() {
                mean[ch] += v * inv_n;
            }
        }
    }
    let mut centered = vec![0f32; n * c];
    for p in 0..n {
        let src = &data[p * c..(p + 1) * c];
        let dst = &mut centered[p * c..(p + 1) * c];
        for ch in 0..c {
            let v = src[ch];
            dst[ch] = if v.is_finite() { v - mean[ch] } else { 0.0 };
        }
    }

    let n_comp = 3.min(c);
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(n_comp);
    let mut proj_u = vec![0f32; n];
    for comp in 0..n_comp {
        let mut v: Vec<f32> = (0..c)
            .map(|ch| ((ch + 1 + comp * 7) as f32 * 1.618_034).sin() + 0.15)
            .collect();
        orthogonalize_and_normalize(&mut v, &basis);
        let mut next = vec![0f32; c];
        for _ in 0..6 {
            for (p, u) in proj_u.iter_mut().enumerate() {
                let row = &centered[p * c..(p + 1) * c];
                let mut s = 0.0f32;
                for ch in 0..c {
                    s += row[ch] * v[ch];
                }
                *u = s;
            }
            next.fill(0.0);
            for (p, &u) in proj_u.iter().enumerate() {
                let row = &centered[p * c..(p + 1) * c];
                for ch in 0..c {
                    next[ch] += row[ch] * u;
                }
            }
            if !orthogonalize_and_normalize(&mut next, &basis) {
                break;
            }
            v.copy_from_slice(&next);
        }
        let sum_v: f32 = v.iter().sum();
        if sum_v < 0.0 {
            for val in &mut v {
                *val = -*val;
            }
        }
        basis.push(v);
    }

    let mut axes = vec![[0f32; 3]; n];
    let mut var = [0f32; 3];
    for p in 0..n {
        let row = &centered[p * c..(p + 1) * c];
        for (comp, b) in basis.iter().enumerate() {
            let mut s = 0.0f32;
            for ch in 0..c {
                s += row[ch] * b[ch];
            }
            axes[p][comp] = s;
            var[comp] += s * s * inv_n;
        }
    }
    let inv_std = [
        1.0 / var[0].sqrt().max(1e-4),
        1.0 / var[1].sqrt().max(1e-4),
        1.0 / var[2].sqrt().max(1e-4),
    ];

    let mut rgb = vec![0f32; n * 3];
    for p in 0..n {
        let y = axes[p][0] * inv_std[0];
        let cb = axes[p][1] * inv_std[1];
        let cr = axes[p][2] * inv_std[2];
        rgb[p * 3] = y + 0.65 * cr;
        rgb[p * 3 + 1] = y - 0.25 * cb - 0.25 * cr;
        rgb[p * 3 + 2] = y + 0.65 * cb;
    }
    rgb
}

fn orthogonalize_and_normalize(v: &mut [f32], prev: &[Vec<f32>]) -> bool {
    for b in prev {
        let dot: f32 = v.iter().zip(b.iter()).map(|(&a, &x)| a * x).sum();
        for (a, &x) in v.iter_mut().zip(b.iter()) {
            *a -= dot * x;
        }
    }
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-7 {
        return false;
    }
    let inv = 1.0 / norm;
    for a in v.iter_mut() {
        *a *= inv;
    }
    true
}

fn percentile_rgb_bounds(rgb: &[f32], n: usize) -> [(f32, f32); 3] {
    let mut out = [(0.0f32, 1.0f32); 3];
    if n == 0 {
        return out;
    }
    let mut vals = Vec::with_capacity(n);
    for ch in 0..3 {
        vals.clear();
        for p in 0..n {
            let v = rgb[p * 3 + ch];
            if v.is_finite() {
                vals.push(v);
            }
        }
        if vals.is_empty() {
            continue;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let lo_idx = ((vals.len() - 1) * 2) / 100;
        let hi_idx = ((vals.len() - 1) * 98) / 100;
        out[ch] = (vals[lo_idx], vals[hi_idx]);
    }
    out
}

fn rgb_f32_to_rgba_with_bounds(
    rgb: &[f32],
    h: usize,
    w: usize,
    bounds: [(f32, f32); 3],
) -> Option<RgbaImage> {
    let mut raw = vec![0u8; h * w * 4];
    for p in 0..(h * w) {
        for ch in 0..3 {
            let (lo, hi) = bounds[ch];
            let span = hi - lo;
            let u = if span > 1e-6 {
                ((rgb[p * 3 + ch] - lo) / span).clamp(0.0, 1.0)
            } else {
                0.28
            };
            raw[p * 4 + ch] = (u * 255.0).round() as u8;
        }
        raw[p * 4 + 3] = 255;
    }
    RgbaImage::from_raw(w as u32, h as u32, raw)
}

fn fit_max_dim(w: u32, h: u32, max_dim: u32) -> (u32, u32) {
    let m = w.max(h).max(1);
    let scale = (max_dim as f32) / (m as f32);
    (
        ((w as f32) * scale).round().max(16.0) as u32,
        ((h as f32) * scale).round().max(16.0) as u32,
    )
}

fn fit_max_width(w: u32, h: u32, target_w: u32) -> (u32, u32) {
    let scale = (target_w as f32) / (w.max(1) as f32);
    (
        target_w.max(16),
        ((h as f32) * scale).round().max(16.0) as u32,
    )
}

fn encode_rgba_png(img: &RgbaImage) -> Option<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png).ok()?;
    Some(buf.into_inner())
}
