use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use gpui::RenderImage;

use crate::workflow::decode_render_image;

#[derive(Clone, Default)]
pub struct VideoFrames {
    bytes: Arc<Vec<u8>>,
    frames: Arc<[Range<usize>]>,
}

impl VideoFrames {
    pub fn from_avi(bytes: Vec<u8>) -> Self {
        let mut frames = Vec::new();
        if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"AVI ") {
            for (tag, list) in avi_chunks(&bytes, 12..bytes.len()) {
                if tag == b"LIST" && bytes[list.clone()].starts_with(b"movi") {
                    frames.extend(
                        avi_chunks(&bytes, list.start + 4..list.end)
                            .filter(|(tag, range)| {
                                (tag == b"00dc" || tag == b"00db") && !range.is_empty()
                            })
                            .map(|(_, range)| range),
                    );
                }
            }
        }
        Self {
            bytes: Arc::new(bytes),
            frames: frames.into(),
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn encoded(&self, index: usize) -> Option<&[u8]> {
        self.frames
            .get(index)
            .map(|range| &self.bytes[range.clone()])
    }

    pub fn decode(&self, index: usize) -> Option<Arc<RenderImage>> {
        decode_render_image(self.encoded(index)?)
    }
}

fn avi_chunks(bytes: &[u8], range: Range<usize>) -> impl Iterator<Item = (&[u8], Range<usize>)> {
    let mut pos = range.start;
    std::iter::from_fn(move || {
        let header = bytes.get(pos..range.end)?.get(..8)?;
        let size = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
        let start = pos + 8;
        let end = start.checked_add(size)?;
        if end > range.end {
            return None;
        }
        pos = end.checked_add(size & 1)?;
        Some((&header[..4], start..end))
    })
}

pub fn extract_wav_waveform(wav_bytes: &[u8], num_bars: usize) -> (Vec<f32>, f32) {
    if num_bars == 0
        || wav_bytes.len() < 12
        || &wav_bytes[0..4] != b"RIFF"
        || &wav_bytes[8..12] != b"WAVE"
    {
        return (Vec::new(), 0.0);
    }
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= wav_bytes.len() {
        let tag = &wav_bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            wav_bytes[pos + 4],
            wav_bytes[pos + 5],
            wav_bytes[pos + 6],
            wav_bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(size).min(wav_bytes.len());

        if tag == b"fmt " && data_end - data_start >= 16 {
            let b = &wav_bytes[data_start..data_end];
            channels = u16::from_le_bytes([b[2], b[3]]);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if tag == b"data" {
            data_slice = Some(&wav_bytes[data_start..data_end]);
        }

        let next = data_end.saturating_add(size & 1);
        if next <= pos {
            break;
        }
        pos = next;
    }

    let Some(pcm) = data_slice else {
        return (Vec::new(), 0.0);
    };
    if channels == 0 || sample_rate == 0 || bits_per_sample != 16 {
        return (Vec::new(), 0.0);
    }
    let frame_bytes = (channels as usize) * 2;
    let total_frames = pcm.len() / frame_bytes;
    if total_frames == 0 {
        return (Vec::new(), 0.0);
    }
    let duration_secs = total_frames as f32 / sample_rate as f32;
    let mut bars = Vec::with_capacity(num_bars);
    for bi in 0..num_bars {
        let f0 = (bi * total_frames) / num_bars;
        let f1 = (((bi + 1) * total_frames) / num_bars)
            .max(f0 + 1)
            .min(total_frames);
        let mut peak = 0.0f32;
        for f in f0..f1 {
            let base = f * frame_bytes;
            for ch in 0..(channels as usize) {
                let off = base + ch * 2;
                let s = i16::from_le_bytes([pcm[off], pcm[off + 1]]);
                let amp = (s as f32).abs() / 32768.0;
                if amp > peak {
                    peak = amp;
                }
            }
        }
        bars.push(peak.clamp(0.0, 1.0).sqrt());
    }
    (bars, duration_secs)
}

#[cfg(windows)]
#[link(name = "winmm")]
unsafe extern "system" {
    fn PlaySoundW(psz_sound: *const u8, hmod: *mut core::ffi::c_void, fdw_sound: u32) -> i32;
}

#[cfg(windows)]
const SND_ASYNC: u32 = 0x0001;
#[cfg(windows)]
const SND_MEMORY: u32 = 0x0004;

#[derive(Default)]
pub struct AudioPlayer {
    active_wav: Option<Arc<Vec<u8>>>,
    playing_item_id: Option<String>,
    started_at: Option<Instant>,
    duration_secs: f32,
}

impl AudioPlayer {
    pub fn play(&mut self, item_id: String, wav: Arc<Vec<u8>>, duration_secs: f32) -> bool {
        self.stop();
        if wav.is_empty() {
            return false;
        }
        #[cfg(windows)]
        {
            self.active_wav = Some(wav);
            let ptr = self.active_wav.as_ref().expect("stored").as_ptr();
            let ok = unsafe { PlaySoundW(ptr, core::ptr::null_mut(), SND_MEMORY | SND_ASYNC) } != 0;
            if ok {
                self.playing_item_id = Some(item_id);
                self.started_at = Some(Instant::now());
                self.duration_secs = duration_secs.max(0.1);
                true
            } else {
                self.active_wav = None;
                false
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (item_id, wav, duration_secs);
            false
        }
    }

    pub fn stop(&mut self) {
        #[cfg(windows)]
        if self.active_wav.is_some() {
            unsafe {
                PlaySoundW(core::ptr::null(), core::ptr::null_mut(), 0);
            }
        }
        self.active_wav = None;
        self.playing_item_id = None;
        self.started_at = None;
        self.duration_secs = 0.0;
    }

    pub fn is_playing_item(&self, item_id: &str) -> bool {
        self.playing_item_id.as_deref() == Some(item_id) && self.started_at.is_some()
    }

    pub fn poll_progress(&mut self, item_id: &str) -> Option<f32> {
        let started = self.started_at?;
        let elapsed = started.elapsed().as_secs_f32();
        if elapsed >= self.duration_secs + 0.05 {
            self.stop();
            return None;
        }
        if self.playing_item_id.as_deref() == Some(item_id) {
            Some((elapsed / self.duration_secs.max(0.1)).clamp(0.0, 1.0))
        } else {
            None
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}
