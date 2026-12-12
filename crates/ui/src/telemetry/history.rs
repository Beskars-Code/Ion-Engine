use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub const RETENTION: Duration = Duration::from_secs(15 * 60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    GpuUtilization,
    GpuMemoryActivity,
    VramUsed,
    VramModel,
    Temperature,
    Power,
    Cpu,
    ProcessCpu,
    RamUsed,
    ProcessRam,
    DecodeRate,
    StepRate,
}

const METRIC_COUNT: usize = Metric::StepRate as usize + 1;

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub age_secs: f32,
    pub value: f32,
}

#[derive(Default)]
pub struct History {
    rings: [VecDeque<(Instant, f32)>; METRIC_COUNT],
}

impl History {
    pub fn record(&mut self, metric: Metric, at: Instant, value: Option<f32>) {
        let Some(value) = value else {
            return;
        };
        let ring = &mut self.rings[metric as usize];
        ring.push_back((at, value));
        while ring
            .front()
            .is_some_and(|(taken, _)| at.duration_since(*taken) > RETENTION)
        {
            ring.pop_front();
        }
    }

    pub fn latest(&self, metric: Metric) -> Option<f32> {
        self.rings[metric as usize].back().map(|(_, value)| *value)
    }

    pub fn window(&self, metric: Metric, now: Instant, span: Duration) -> Vec<Point> {
        self.rings[metric as usize]
            .iter()
            .filter(|(taken, _)| now.duration_since(*taken) <= span)
            .map(|(taken, value)| Point {
                age_secs: now.duration_since(*taken).as_secs_f32(),
                value: *value,
            })
            .collect()
    }
}
