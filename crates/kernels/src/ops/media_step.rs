use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Module, Stream};

use crate::{error::Result, images};

pub struct MediaStep {
    module: Module,
}

pub struct MediaStepArgs {
    pub sample: DevicePtr,
    pub velocity: DevicePtr,
    pub previous: Option<DevicePtr>,
    pub preview: Option<DevicePtr>,
    pub count: usize,
    pub dt: f32,
    pub ratio: f32,
    pub preview_sigma: f32,
}

pub struct MediaAudioStepArgs {
    pub sample: DevicePtr,
    pub velocity: DevicePtr,
    pub count: usize,
    pub dt: f32,
    pub carry: f32,
    pub audio_scale: f32,
    pub sigma: f32,
}

#[allow(clippy::missing_safety_doc)]
impl MediaStep {
    pub fn load() -> Result<Self> {
        Ok(Self {
            module: images::load_embedded("media_step")?,
        })
    }

    pub unsafe fn update(&self, stream: &Stream, args: MediaStepArgs) -> Result<()> {
        let mut sample = args.sample.0;
        let mut velocity = args.velocity.0;
        let mut previous = args.previous.map_or(0, |ptr| ptr.0);
        let mut preview = args.preview.map_or(0, |ptr| ptr.0);
        let mut count = args.count as u64;
        let (mut dt, mut ratio, mut sigma) = (args.dt, args.ratio, args.preview_sigma);
        let mut params = [
            (&raw mut sample).cast::<c_void>(),
            (&raw mut velocity).cast(),
            (&raw mut previous).cast(),
            (&raw mut preview).cast(),
            (&raw mut count).cast(),
            (&raw mut dt).cast(),
            (&raw mut ratio).cast(),
            (&raw mut sigma).cast(),
        ];
        let func = self.module.function(c"ion_media_step")?;
        unsafe { func.launch(stream, launch_config(count), &mut params)? };
        Ok(())
    }

    pub unsafe fn true_cfg(
        &self,
        stream: &Stream,
        positive: DevicePtr,
        negative: DevicePtr,
        tokens: usize,
        mut channels: u32,
        mut guidance: f32,
    ) -> Result<()> {
        let (mut positive, mut negative, mut tokens) = (positive.0, negative.0, tokens as u64);
        let mut params = [
            (&raw mut positive).cast::<c_void>(),
            (&raw mut negative).cast(),
            (&raw mut tokens).cast(),
            (&raw mut channels).cast(),
            (&raw mut guidance).cast(),
        ];
        let func = self.module.function(c"ion_media_true_cfg")?;
        unsafe { func.launch(stream, launch_config(tokens), &mut params)? };
        Ok(())
    }

    pub unsafe fn audio_input(
        &self,
        stream: &Stream,
        sample: DevicePtr,
        input: DevicePtr,
        count: usize,
        mut carry: f32,
    ) -> Result<()> {
        let (mut sample, mut input, mut count) = (sample.0, input.0, count as u64);
        let mut params = [
            (&raw mut sample).cast::<c_void>(),
            (&raw mut input).cast(),
            (&raw mut count).cast(),
            (&raw mut carry).cast(),
        ];
        let func = self.module.function(c"ion_media_audio_input")?;
        unsafe { func.launch(stream, launch_config(count), &mut params)? };
        Ok(())
    }

    pub unsafe fn audio_update(&self, stream: &Stream, args: MediaAudioStepArgs) -> Result<()> {
        let (mut sample, mut velocity) = (args.sample.0, args.velocity.0);
        let mut count = args.count as u64;
        let (mut dt, mut carry) = (args.dt, args.carry);
        let (mut scale, mut sigma) = (args.audio_scale, args.sigma);
        let mut params = [
            (&raw mut sample).cast::<c_void>(),
            (&raw mut velocity).cast(),
            (&raw mut count).cast(),
            (&raw mut dt).cast(),
            (&raw mut carry).cast(),
            (&raw mut scale).cast(),
            (&raw mut sigma).cast(),
        ];
        let func = self.module.function(c"ion_media_audio_step")?;
        unsafe { func.launch(stream, launch_config(count), &mut params)? };
        Ok(())
    }
}

fn launch_config(count: u64) -> LaunchConfig {
    LaunchConfig {
        grid: [count.div_ceil(256) as u32, 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    }
}
