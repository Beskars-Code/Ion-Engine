//! Euler flow-matching sampler of the `BLIP-3D` stages: a rescaled time grid,
//! classifier-free guidance inside a time interval, and guidance rescale.

use ion_model::Blip3dStage;

use crate::error::Result;
use crate::media::mesh::MeshSampling;

/// Noise floor of the flow; it only enters the guidance rescale.
const SIGMA_MIN: f64 = 1e-5;

/// What the request conditions on; text and image use different guidance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionKind {
    Text,
    Image,
}

/// Which context sequence a velocity is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuidanceBranch {
    Conditional,
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerPreset {
    pub steps: u32,
    pub guidance: f64,
    pub guidance_rescale: f64,
    /// Inclusive range of rescaled flow times in which guidance is applied.
    pub guidance_interval: (f64, f64),
    pub time_rescale: f64,
}

impl SamplerPreset {
    pub fn released(stage: Blip3dStage, kind: ConditionKind) -> Self {
        let preset = |guidance, guidance_rescale, interval_start, time_rescale| Self {
            steps: 24,
            guidance,
            guidance_rescale,
            guidance_interval: (interval_start, 1.0),
            time_rescale,
        };
        match (stage, kind) {
            (Blip3dStage::Structure, ConditionKind::Text) => preset(10.0, 0.7, 0.6, 5.0),
            (Blip3dStage::Structure, ConditionKind::Image) => preset(7.5, 0.7, 0.6, 5.0),
            (Blip3dStage::Shape, _) => preset(7.5, 0.5, 0.6, 3.0),
            (Blip3dStage::Texture, ConditionKind::Text) => preset(7.5, 0.5, 0.9, 5.0),
            (Blip3dStage::Texture, ConditionKind::Image) => preset(2.0, 0.7, 0.9, 5.0),
        }
    }

    /// The released preset with the request's steps and guidance for `stage` on top.
    pub fn requested(stage: Blip3dStage, kind: ConditionKind, sampling: &MeshSampling) -> Self {
        let released = Self::released(stage, kind);
        let overrides = sampling.stage(stage);
        Self {
            steps: overrides.steps.unwrap_or(released.steps),
            guidance: overrides.guidance.unwrap_or(released.guidance),
            ..released
        }
    }

    /// Flow times from 1 down to exactly 0, `steps + 1` of them.
    ///
    /// Kept in `f64` with the reference's operation order: one step lands on the
    /// inclusive guidance edge and would fall off it in `f32`.
    pub fn times(&self) -> Vec<f64> {
        let step = -1.0 / f64::from(self.steps);
        let r = self.time_rescale;
        (0..=self.steps)
            .map(|i| {
                if i == self.steps {
                    0.0
                } else {
                    f64::from(i) * step + 1.0
                }
            })
            .map(|t| r * t / (1.0 + (r - 1.0) * t))
            .collect()
    }

    fn guides_at(&self, t: f64) -> bool {
        let (start, end) = self.guidance_interval;
        self.guidance != 1.0 && start <= t && t <= end
    }

    /// Blends the two predictions at time `t`, then pulls the guided clean-sample
    /// estimate back to the spread of the conditional one.
    fn guide(&self, x: &[f32], t: f64, cond: &[f32], null: &[f32]) -> Vec<f32> {
        let w = self.guidance;
        let guided: Vec<f64> = cond
            .iter()
            .zip(null)
            .map(|(c, n)| w * f64::from(*c) + (1.0 - w) * f64::from(*n))
            .collect();
        if self.guidance_rescale <= 0.0 {
            return guided.iter().map(|v| *v as f32).collect();
        }
        let keep = 1.0 - SIGMA_MIN;
        let reach = SIGMA_MIN + keep * t;
        let clean = |x: &f32, v: f64| keep * f64::from(*x) - reach * v;
        let clean_cond: Vec<f64> = x
            .iter()
            .zip(cond)
            .map(|(x, v)| clean(x, f64::from(*v)))
            .collect();
        let clean_guided: Vec<f64> = x.iter().zip(&guided).map(|(x, v)| clean(x, *v)).collect();
        let ratio = spread(&clean_cond) / spread(&clean_guided);
        let mix = self.guidance_rescale * ratio + (1.0 - self.guidance_rescale);
        x.iter()
            .zip(&clean_guided)
            .map(|(x, x0)| ((keep * f64::from(*x) - mix * x0) / reach) as f32)
            .collect()
    }

    /// Integrates `noise` from flow time 1 to 0. `velocity` predicts for one
    /// context branch; `on_step` runs before each step with its index.
    pub fn sample(
        &self,
        noise: Vec<f32>,
        mut velocity: impl FnMut(&[f32], f64, GuidanceBranch) -> Result<Vec<f32>>,
        mut on_step: impl FnMut(u32) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let mut x = noise;
        for (step, pair) in self.times().windows(2).enumerate() {
            let (t, t_next) = (pair[0], pair[1]);
            on_step(step as u32)?;
            let cond = velocity(&x, t, GuidanceBranch::Conditional)?;
            let v = if self.guides_at(t) {
                let null = velocity(&x, t, GuidanceBranch::Null)?;
                self.guide(&x, t, &cond, &null)
            } else {
                cond
            };
            let dt = (t - t_next) as f32;
            for (value, v) in x.iter_mut().zip(&v) {
                *value -= dt * v;
            }
        }
        Ok(x)
    }
}

/// Population standard deviation over every value.
fn spread(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let mean_sq = values.iter().map(|v| v * v).sum::<f64>() / n;
    (mean_sq - mean * mean).max(0.0).sqrt()
}
