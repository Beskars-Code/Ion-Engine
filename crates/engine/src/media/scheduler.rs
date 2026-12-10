//! Flow-matching noise scheduler seam (`FlowMatchEulerScheduler`).
//!
//! Covers both `Qwen-Image-2.1` (exponential dynamic shift based on latent
//! sequence length, `shift_terminal = 0.02`) and `MiniMax-H3` (fixed shift
//! schedules: `video = 12.0`, `audio = 3.0`).

use serde::{Deserialize, Serialize};

/// Configuration for a rectified-flow discrete Euler schedule.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlowMatchConfig {
    pub num_train_timesteps: u32,
    pub shift: f32,
    pub use_dynamic_shifting: bool,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub base_shift: f32,
    pub max_shift: f32,
    pub shift_terminal: Option<f32>,
}

impl FlowMatchConfig {
    /// Matches `Qwen/Qwen-Image-2.1/scheduler/scheduler_config.json`.
    pub fn qwen_image_21() -> Self {
        Self {
            num_train_timesteps: 1000,
            shift: 1.0,
            use_dynamic_shifting: true,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            base_shift: 0.5,
            max_shift: 0.9,
            shift_terminal: Some(0.02),
        }
    }

    /// Matches `MiniMaxAI/MiniMax-H3` fixed shift schedules (`12.0` video, `3.0` audio).
    pub fn fixed_shift(shift: f32) -> Self {
        Self {
            num_train_timesteps: 1000,
            shift,
            use_dynamic_shifting: false,
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            base_shift: 0.5,
            max_shift: 0.9,
            shift_terminal: None,
        }
    }

    /// Matches `black-forest-labs/FLUX.2-klein` `FlowMatchEulerDiscreteScheduler`.
    pub fn flux2_klein() -> Self {
        Self {
            num_train_timesteps: 1000,
            shift: 3.0,
            use_dynamic_shifting: true,
            base_image_seq_len: 256,
            max_image_seq_len: 4096,
            base_shift: 0.5,
            max_shift: 1.15,
            shift_terminal: None,
        }
    }
}

/// Computed denoising trajectory: `steps + 1` sigmas ending at `0.0`.
#[derive(Clone, Debug)]
pub struct SigmaSchedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl SigmaSchedule {
    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    pub fn dt(&self, step_idx: usize) -> f32 {
        self.sigmas[step_idx + 1] - self.sigmas[step_idx]
    }
}

/// Extension seam for noise schedulers (FlowMatch Euler, DPM-Solver++, UniPC, ...).
pub trait NoiseScheduler: Send + Sync {
    fn build_schedule(&self, steps: usize, seq_len: usize) -> SigmaSchedule;
    fn step_host(&self, sample: &mut [f32], model_output: &[f32], dt: f32);
}

pub struct FlowMatchEulerScheduler {
    config: FlowMatchConfig,
}

impl FlowMatchEulerScheduler {
    pub fn new(config: FlowMatchConfig) -> Self {
        Self { config }
    }

    fn compute_mu(&self, seq_len: usize) -> f32 {
        let base_len = self.config.base_image_seq_len as f32;
        let max_len = self.config.max_image_seq_len as f32;
        let m = (self.config.max_shift - self.config.base_shift) / (max_len - base_len);
        let b = self.config.base_shift - m * base_len;
        // Cap mu at `max_shift * 1.35` (~1.215, e^mu = 3.37) so 2K/4K schedules keep
        // sufficient low-noise detail steps (`sigma < 0.4`) for fine anatomy.
        (seq_len as f32 * m + b).clamp(self.config.base_shift, self.config.max_shift * 1.35)
    }

    fn apply_shift(&self, raw_sigma: f32, seq_len: usize) -> f32 {
        if self.config.use_dynamic_shifting {
            let mu = self.compute_mu(seq_len);
            let e_mu = mu.exp();
            return e_mu / (e_mu + (1.0 / raw_sigma - 1.0));
        }
        let s = self.config.shift;
        (s * raw_sigma) / (1.0 + (s - 1.0) * raw_sigma)
    }

    /// Builds a partial rectified-flow refinement schedule descending smoothly from
    /// `start_sigma` (e.g. `0.52` for coarse-to-4K refinement) to `0.0` in `steps` steps,
    /// preserving the exact shifted curvature of [`Self::build_schedule`].
    pub fn build_refinement_schedule(
        &self,
        steps: usize,
        seq_len: usize,
        start_sigma: f32,
    ) -> SigmaSchedule {
        let n = steps.max(1);
        let s0 = start_sigma.clamp(0.05, 0.98);
        let shift_factor = if self.config.use_dynamic_shifting {
            self.compute_mu(seq_len).exp()
        } else {
            self.config.shift
        };
        let t_start = 1.0 / (1.0 + shift_factor * (1.0 / s0 - 1.0));
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = t_start * (1.0 - (i as f32) / (n as f32));
            let shifted = if t <= 0.0 {
                0.0
            } else {
                self.apply_shift(t, seq_len)
            };
            sigmas.push(shifted);
        }
        let timesteps = sigmas
            .iter()
            .map(|&s| s * self.config.num_train_timesteps as f32)
            .collect();
        sigmas.push(0.0);
        SigmaSchedule { sigmas, timesteps }
    }

    /// Builds the official `FLUX.2-klein` empirical-mu exponential time-shift schedule
    /// (`compute_empirical_mu(seq_len, steps)` + `e^mu / (e^mu + (1/t - 1))`).
    pub fn build_flux2_schedule(&self, steps: usize, seq_len: usize) -> SigmaSchedule {
        let n = steps.max(1);
        let mu = flux2_empirical_mu(seq_len, n);
        let e_mu = mu.exp();
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = 1.0 - (i as f32) / (n as f32);
            let shifted = if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                e_mu / (e_mu + (1.0 / t - 1.0))
            };
            sigmas.push(shifted);
        }
        let timesteps = sigmas
            .iter()
            .map(|&s| s * self.config.num_train_timesteps as f32)
            .collect();
        sigmas.push(0.0);
        SigmaSchedule { sigmas, timesteps }
    }

    /// Variable-step 2nd-order multistep rectified-flow update (`AB2` / FlowMatch-2M).
    ///
    /// Integrates the linear velocity interpolant through `(prev_dt, prev_v)` and `v`
    /// with zero extra model evaluations; falls back to 1st-order Euler when `prev` is
    /// absent or on the final terminal step (`sigma_next == 0`) to prevent overshoot.
    pub fn step_2m_host(
        &self,
        sample: &mut [f32],
        velocity: &[f32],
        dt: f32,
        prev: Option<(&[f32], f32)>,
        is_final: bool,
    ) {
        if is_final {
            self.step_host(sample, velocity, dt);
            return;
        }
        if let Some((prev_v, prev_dt)) = prev
            && prev_v.len() == velocity.len()
            && prev_dt.abs() > 1e-6
        {
            let r = (dt / (2.0 * prev_dt)).clamp(0.0, 0.5);
            let w_cur = 1.0 + r;
            let w_prev = -r;
            for ((x, &v), &vp) in sample.iter_mut().zip(velocity.iter()).zip(prev_v.iter()) {
                *x += dt * (w_cur * v + w_prev * vp);
            }
            return;
        }
        self.step_host(sample, velocity, dt);
    }
}

impl NoiseScheduler for FlowMatchEulerScheduler {
    fn build_schedule(&self, steps: usize, seq_len: usize) -> SigmaSchedule {
        let n = steps.max(1);
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = 1.0 - (i as f32) / (n as f32);
            let shifted = if t <= 0.0 {
                0.0
            } else {
                self.apply_shift(t, seq_len)
            };
            sigmas.push(shifted);
        }
        if let Some(terminal) = self.config.shift_terminal {
            stretch_to_terminal(&mut sigmas, terminal);
        }
        let timesteps = sigmas
            .iter()
            .map(|&s| s * self.config.num_train_timesteps as f32)
            .collect();
        sigmas.push(0.0);
        SigmaSchedule { sigmas, timesteps }
    }

    fn step_host(&self, sample: &mut [f32], model_output: &[f32], dt: f32) {
        for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
            *x += dt * v;
        }
    }
}

/// Matches Diffusers `FlowMatchEulerDiscreteScheduler._stretch_shift_to_terminal`.
fn stretch_to_terminal(sigmas: &mut [f32], terminal: f32) {
    let Some(&last) = sigmas.last() else {
        return;
    };
    let one_minus_last = 1.0 - last;
    if one_minus_last <= 1e-7 {
        return;
    }
    let scale_factor = one_minus_last / (1.0 - terminal);
    for s in sigmas.iter_mut() {
        *s = 1.0 - (1.0 - *s) / scale_factor;
    }
}

/// Official `FLUX.2-klein` empirical shift schedule (`compute_empirical_mu` in Diffusers).
pub fn flux2_empirical_mu(image_seq_len: usize, num_steps: usize) -> f32 {
    const A1: f64 = 8.73809524e-5;
    const B1: f64 = 1.89833333;
    const A2: f64 = 0.00016927;
    const B2: f64 = 0.45666666;
    let seq = image_seq_len as f64;
    if image_seq_len > 4300 {
        return (A2 * seq + B2) as f32;
    }
    let m_200 = A2 * seq + B2;
    let m_10 = A1 * seq + B1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    (a * (num_steps as f64) + b) as f32
}

/// Official norm-rescaled True CFG across latent channels per token:
/// `comb = v_neg + guidance * (v_pos - v_neg)`, then `comb * (norm(v_pos) / norm(comb))`.
/// Prevents CFG velocity blow-up on high-frequency anatomy borders (toes, fingers, hair).
pub fn blend_true_cfg(v_pos: &[f32], v_neg: &[f32], guidance: f32, channels: usize) -> Vec<f32> {
    let mut out = vec![0f32; v_pos.len()];
    let c = channels.max(1);
    for ((dst, p_tok), n_tok) in out
        .chunks_exact_mut(c)
        .zip(v_pos.chunks_exact(c))
        .zip(v_neg.chunks_exact(c))
    {
        let mut cond_sq = 0.0f64;
        let mut comb_sq = 0.0f64;
        for ((d, &p), &n) in dst.iter_mut().zip(p_tok.iter()).zip(n_tok.iter()) {
            let comb = n + guidance * (p - n);
            *d = comb;
            cond_sq += (p as f64) * (p as f64);
            comb_sq += (comb as f64) * (comb as f64);
        }
        if comb_sq > 1e-16 {
            let scale = (cond_sq.sqrt() / comb_sq.sqrt()) as f32;
            for d in dst.iter_mut() {
                *d *= scale;
            }
        }
    }
    out
}
