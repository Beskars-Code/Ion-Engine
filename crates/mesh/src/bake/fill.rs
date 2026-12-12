use rayon::prelude::*;

use super::CHANNELS;
use super::texels::{NO_CHART, Texel};

/// Grows the baked area by one texel per pass. An empty texel takes the mean
/// of its baked neighbors from one chart only: its own when a triangle covers
/// it, else the chart most of those neighbors belong to, which it joins. So
/// holes close from inside their chart and gutters extend each chart's own
/// colors, and filtering near a chart border never reads another chart.
pub(crate) fn fill(values: &mut Vec<Texel>, charts: &mut Vec<u32>, texture_size: u32, passes: u32) {
    let size = texture_size as i64;
    for _ in 0..passes {
        let grown: Vec<(Texel, u32)> = (0..values.len())
            .into_par_iter()
            .map(|index| match values[index] {
                Some(_) => (values[index], charts[index]),
                None => from_neighbors(values, charts, size, index as i64),
            })
            .collect();
        (*values, *charts) = grown.into_iter().unzip();
    }
}

fn from_neighbors(values: &[Texel], charts: &[u32], size: i64, index: i64) -> (Texel, u32) {
    let (x, y) = (index % size, index / size);
    let baked: Vec<(usize, [u8; CHANNELS])> = (-1..=1)
        .flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
        .filter(|(nx, ny)| (0..size).contains(nx) && (0..size).contains(ny))
        .filter_map(|(nx, ny)| {
            let neighbor = (ny * size + nx) as usize;
            values[neighbor].map(|value| (neighbor, value))
        })
        .collect();
    let own = charts[index as usize];
    let chart = match own {
        NO_CHART => most_common(baked.iter().map(|(n, _)| charts[*n])),
        _ => Some(own),
    };
    let Some(chart) = chart else {
        return (None, own);
    };
    let mut sums = [0u32; CHANNELS];
    let mut count = 0;
    for (_, value) in baked.iter().filter(|(n, _)| charts[*n] == chart) {
        sums.iter_mut()
            .zip(value)
            .for_each(|(s, v)| *s += u32::from(*v));
        count += 1;
    }
    let value = (count > 0).then(|| sums.map(|sum| ((sum + count / 2) / count) as u8));
    (value, chart)
}

/// The chart named most often, the lowest on ties.
fn most_common(charts: impl Iterator<Item = u32>) -> Option<u32> {
    let mut charts: Vec<u32> = charts.collect();
    charts.sort_unstable();
    charts
        .chunk_by(|a, b| a == b)
        .max_by(|a, b| a.len().cmp(&b.len()).then(b[0].cmp(&a[0])))
        .map(|run| run[0])
}
