//! Progress reporting of one `BLIP-3D` generation: live VRAM, elapsed time,
//! the caller's callback and its cancel flag.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ion_hal::Context;

use crate::error::Result;
use crate::media::{ProgressCallback, ProgressEvent, ProgressStage, check_cancelled};

const MIB: u64 = 1024 * 1024;

pub struct Reporter<'a> {
    ctx: Arc<Context>,
    callback: Option<&'a ProgressCallback>,
    cancel: Option<&'a AtomicBool>,
    started: Instant,
}

impl<'a> Reporter<'a> {
    pub fn new(
        ctx: Arc<Context>,
        callback: Option<&'a ProgressCallback>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            ctx,
            callback,
            cancel,
            started: Instant::now(),
        }
    }

    /// Used and total VRAM in bytes, zero when the driver cannot report it.
    pub fn vram_bytes(&self) -> (u64, u64) {
        self.ctx.memory_info().map_or((0, 0), |(free, total)| {
            (total.saturating_sub(free) as u64, total as u64)
        })
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    pub fn check_cancelled(&self) -> Result<()> {
        check_cancelled(self.cancel)
    }

    pub fn emit(
        &self,
        stage: ProgressStage,
        step: u32,
        total_steps: u32,
        message: impl Into<String>,
        preview_b64: Option<String>,
    ) {
        let Some(callback) = self.callback else {
            return;
        };
        let (used, total) = self.vram_bytes();
        callback(ProgressEvent {
            stage,
            step,
            total_steps,
            vram_used_mib: used / MIB,
            vram_total_mib: total / MIB,
            elapsed_ms: self.elapsed_ms(),
            message: message.into(),
            preview_b64,
        });
    }
}
