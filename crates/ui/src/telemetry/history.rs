//! Time-stamped sample rings behind every chart, sparkline and stat tile.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// How long samples are kept. The longest chart range reads the whole ring.
pub const RETENTION: Duration = Duration::from_secs(15 * 60);

/// One charted quantity, stored in the unit it is displayed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Percent.
    GpuUtilization,
    /// Percent of time the memory controller was busy.
    GpuMemoryActivity,
    /// GiB in use on the device, all processes.
    VramUsed,
    /// GiB held by the resident model.
    VramModel,
    /// Degrees Celsius.
    Temperature,
    /// Watts.
    Power,
    /// Percent of the whole machine.
    Cpu,
    /// Percent of the whole machine used by `ion serve`.
    ProcessCpu,
    /// GiB in use on the host.
    RamUsed,
    /// GiB resident in `ion serve`.
    ProcessRam,
    /// Tokens per second being decoded.
    DecodeRate,
    /// Denoising steps per second.
    StepRate,
}

const METRIC_COUNT: usize = Metric::StepRate as usize + 1;

/// A sample positioned by how long ago it was taken.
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
    /// Appends a reading. A sensor that reported nothing leaves a gap.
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

    /// Samples taken within `span` of `now`, oldest first.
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
