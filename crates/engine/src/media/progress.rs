use std::time::Instant;

use ion_hal::Context;

use crate::media::{ProgressCallback, ProgressEvent, ProgressStage};

#[derive(Default)]
pub(super) struct VramProgress {
    pub used: u64,
    total: u64,
}

impl VramProgress {
    pub fn sample(&mut self, ctx: &Context) {
        if let Ok((free, total)) = ctx.memory_info() {
            self.used = total.saturating_sub(free) as u64;
            self.total = total as u64;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit(
        &mut self,
        ctx: &Context,
        cb: Option<&ProgressCallback>,
        started: Instant,
        stage: ProgressStage,
        step: u32,
        total_steps: u32,
        message: impl Into<String>,
        preview_b64: Option<String>,
    ) {
        self.sample(ctx);
        if let Some(cb) = cb {
            cb(ProgressEvent {
                stage,
                step,
                total_steps,
                vram_used_mib: self.used / (1024 * 1024),
                vram_total_mib: self.total / (1024 * 1024),
                elapsed_ms: started.elapsed().as_millis() as u64,
                message: message.into(),
                preview_b64,
            });
        }
    }
}
