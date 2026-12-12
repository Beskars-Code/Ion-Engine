use std::ffi::c_void;

use ion_hal::{DiscreteVramArena, Event, HalError, LaunchConfig, MemoryBackend, Region, Stream};

use super::{GdnRecurrenceArgs, KernelOps};
use crate::error::Result;

const TILE_TOKENS: u32 = 16;
const MIN_TOKENS: u32 = 64;
const BATCH_TOKENS: u32 = 512;
const VECTOR_BYTES: usize = 12352;
const WEIGHT_BYTES: usize = 2244;
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
const CUDA_ERROR_NOT_FOUND: i32 = 500;

pub(super) struct GdnChunkScratch {
    workspace: Region,
    ready: Event,
}

impl GdnChunkScratch {
    fn new(bytes: usize) -> Result<Self> {
        let mut arena = DiscreteVramArena::new(bytes)?;
        Ok(Self {
            workspace: arena.reserve(bytes, 256)?,
            ready: Event::new_sync_only()?,
        })
    }
}

impl KernelOps {
    pub(super) unsafe fn try_gdn_chunk(
        &self,
        stream: &Stream,
        args: &GdnRecurrenceArgs,
    ) -> Result<bool> {
        if args.tokens < MIN_TOKENS {
            return Ok(false);
        }
        let prepare = match self.gdn_chunk.function(c"ion_gdn_chunk_prepare") {
            Ok(prepare) => prepare,
            Err(HalError::Driver {
                code: CUDA_ERROR_NOT_FOUND,
                ..
            }) => return Ok(false),
            Err(err) => return Err(err.into()),
        };
        let recur = self.gdn_chunk.function(c"ion_gdn_chunk_recur")?;
        let tiles = args.tokens.min(BATCH_TOKENS).div_ceil(TILE_TOKENS) as usize;
        let bytes =
            tiles * (args.qk_heads as usize * VECTOR_BYTES + args.v_heads as usize * WEIGHT_BYTES);
        let mut guard = self
            .gdn_chunk_scratch
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if guard.as_ref().is_none_or(|s| s.workspace.bytes() < bytes) {
            let scratch = match GdnChunkScratch::new(bytes) {
                Ok(scratch) => scratch,
                Err(crate::error::KernelError::Hal(HalError::Driver {
                    code: CUDA_ERROR_OUT_OF_MEMORY,
                    ..
                })) => {
                    return Ok(false);
                }
                Err(err) => return Err(err),
            };
            if let Some(previous) = guard.as_ref() {
                previous.ready.synchronize()?;
            }
            *guard = Some(scratch);
        }
        let scratch = guard.as_ref().expect("GDN chunk workspace initialized");
        stream.wait_event(&scratch.ready)?;

        let (mut a_log, mut dt_bias, mut state) = (args.a_log.0, args.dt_bias.0, args.rec_state.0);
        let (mut qk_heads, mut v_heads, mut eps) = (args.qk_heads, args.v_heads, args.eps);
        let mut workspace = scratch.workspace.device_ptr().0;
        let qkv_stride = (2 * qk_heads as usize + v_heads as usize) * 128;
        let v_stride = v_heads as usize * 128;
        let launched = (|| -> Result<()> {
            for start in (0..args.tokens).step_by(BATCH_TOKENS as usize) {
                let mut tokens = (args.tokens - start).min(BATCH_TOKENS);
                let tiles = tokens.div_ceil(TILE_TOKENS);
                let mut qkv = args.qkv_conv.offset(start as usize * qkv_stride * 2).0;
                let mut ab = args.ab_raw.offset(start as usize * v_heads as usize * 4).0;
                let mut out = args.out.offset(start as usize * v_stride * 2).0;
                let mut prepare_params = [
                    (&raw mut qkv).cast::<c_void>(),
                    (&raw mut ab).cast::<c_void>(),
                    (&raw mut a_log).cast::<c_void>(),
                    (&raw mut dt_bias).cast::<c_void>(),
                    (&raw mut workspace).cast::<c_void>(),
                    (&raw mut tokens).cast::<c_void>(),
                    (&raw mut qk_heads).cast::<c_void>(),
                    (&raw mut v_heads).cast::<c_void>(),
                    (&raw mut eps).cast::<c_void>(),
                ];
                let mut recur_params = [
                    (&raw mut qkv).cast::<c_void>(),
                    (&raw mut workspace).cast::<c_void>(),
                    (&raw mut state).cast::<c_void>(),
                    (&raw mut out).cast::<c_void>(),
                    (&raw mut tokens).cast::<c_void>(),
                    (&raw mut qk_heads).cast::<c_void>(),
                    (&raw mut v_heads).cast::<c_void>(),
                ];
                let prepare_cfg = LaunchConfig {
                    grid: [qk_heads, tiles, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                let recur_cfg = LaunchConfig {
                    grid: [v_heads, 8, 1],
                    ..prepare_cfg
                };
                unsafe {
                    prepare.launch(stream, prepare_cfg, &mut prepare_params)?;
                    recur.launch(stream, recur_cfg, &mut recur_params)?;
                }
            }
            Ok(())
        })();
        let recorded = scratch.ready.record(stream);
        if recorded.is_err() {
            stream.synchronize()?;
        }
        launched?;
        recorded?;
        Ok(true)
    }
}
