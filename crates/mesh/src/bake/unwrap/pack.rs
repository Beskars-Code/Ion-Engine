//! Packs flattened charts into the square texture: each turned to its smallest
//! bounding box and lying flat, then dropped largest first onto a skyline by
//! its real outline, as is or turned a quarter, so bent and slotted charts
//! nest instead of each taking a whole box, at the largest scale that fits.

use glam::{UVec2, Vec2};
use rayon::prelude::*;

use crate::MeshError;

/// Turns tried between 0 and 90 degrees when fitting a chart's bounding box.
const TURNS: usize = 32;
/// Halvings of the scale search.
const SEARCH_STEPS: usize = 12;

/// Moves every chart's points, in surface units, to texture coordinates in
/// `0..1`, leaving `gutter` texels between charts and half that at the border.
/// `corners` lists each chart's triangles as three point indices apiece.
pub(crate) fn pack(
    charts: &mut [Vec<Vec2>],
    corners: &[Vec<u32>],
    size: u32,
    gutter: u32,
) -> Result<(), MeshError> {
    let boxes: Vec<Vec2> = charts
        .par_iter_mut()
        .map(|points| lay_flat(points))
        .collect();
    let order = {
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by(|a, b| {
            boxes[*b]
                .element_product()
                .total_cmp(&boxes[*a].element_product())
        });
        order
    };
    let area: f32 = charts
        .iter()
        .zip(corners)
        .map(|(points, corners)| flat_area(points, corners))
        .sum();
    let half = gutter.div_ceil(2);
    let (mut low, mut high) = (0.0f32, size as f32 / area.max(f32::MIN_POSITIVE).sqrt());
    let mut best = None;
    for _ in 0..SEARCH_STEPS {
        let scale = (low + high) / 2.0;
        match skyline(charts, corners, &order, scale, size, half) {
            Some(placed) => {
                best = Some((scale, placed));
                low = scale;
            }
            None => high = scale,
        }
    }
    let (scale, placed) = best.ok_or(MeshError::AtlasTooSmall {
        texture_size: size,
        charts: charts.len(),
    })?;
    charts
        .par_iter_mut()
        .zip(placed)
        .for_each(|(points, (corner, turned))| {
            if turned {
                *points = quarter(points).collect();
            }
            for p in points.iter_mut() {
                *p = (corner.as_vec2() + half as f32 + *p * scale) / size as f32;
            }
        });
    Ok(())
}

fn flat_area(points: &[Vec2], corners: &[u32]) -> f32 {
    corners
        .chunks_exact(3)
        .map(|c| {
            let [a, b, c] = [c[0], c[1], c[2]].map(|v| points[v as usize]);
            (b - a).perp_dot(c - a).abs() / 2.0
        })
        .sum()
}

/// Turns and moves the points so their bounding box is smallest, wider than
/// tall, and starts at the origin; returns its size.
fn lay_flat(points: &mut [Vec2]) -> Vec2 {
    let extent = |turn: Vec2| {
        let (low, high) = points
            .iter()
            .fold((Vec2::MAX, Vec2::MIN), |(low, high), p| {
                let q = turn.rotate(*p);
                (low.min(q), high.max(q))
            });
        (high - low, low)
    };
    let turn = (0..TURNS)
        .map(|k| Vec2::from_angle(k as f32 / TURNS as f32 * std::f32::consts::FRAC_PI_2))
        .min_by(|a, b| {
            extent(*a)
                .0
                .element_product()
                .total_cmp(&extent(*b).0.element_product())
        })
        .expect("at least one turn");
    let (size, low) = extent(turn);
    let upright = size.y > size.x;
    for p in points.iter_mut() {
        let q = turn.rotate(*p) - low;
        *p = if upright {
            Vec2::new(size.y - q.y, q.x)
        } else {
            q
        };
    }
    if upright {
        Vec2::new(size.y, size.x)
    } else {
        size
    }
}

/// Texel corner of each chart dropped in `order` onto the lowest spot of the
/// skyline, as laid flat or turned a quarter, and whether it was turned; or
/// `None` when they overflow the texture at this scale.
fn skyline(
    charts: &[Vec<Vec2>],
    corners: &[Vec<u32>],
    order: &[usize],
    scale: f32,
    size: u32,
    half: u32,
) -> Option<Vec<(UVec2, bool)>> {
    let outlines: Vec<[Vec<[u32; 2]>; 2]> = charts
        .par_iter()
        .zip(corners)
        .map(|(points, corners)| {
            let turned: Vec<Vec2> = quarter(points).collect();
            [
                outline(points, corners, scale, half),
                outline(&turned, corners, scale, half),
            ]
        })
        .collect();
    let mut heights = vec![0u32; size as usize];
    let mut placed = vec![(UVec2::ZERO, false); charts.len()];
    for &index in order {
        let (spot, turn) = (0..2)
            .filter_map(|turn| {
                lowest(&heights, &outlines[index][turn], size).map(|spot| (spot, turn))
            })
            .min()?;
        raise(&mut heights, &outlines[index][turn], spot);
        placed[index] = (UVec2::new(spot.1 as u32, spot.0), turn == 1);
    }
    Some(placed)
}

/// The points turned a quarter counterclockwise, still starting at the origin.
fn quarter(points: &[Vec2]) -> impl Iterator<Item = Vec2> + '_ {
    let top = points.iter().fold(0.0f32, |top, p| top.max(p.y));
    points.iter().map(move |p| Vec2::new(top - p.y, p.x))
}

fn filled(outline: &[[u32; 2]]) -> impl Iterator<Item = (usize, &[u32; 2])> {
    outline
        .iter()
        .enumerate()
        .filter(|(_, rows)| rows[0] < rows[1])
}

/// Row and column where an outline rests lowest on the skyline, leftmost on
/// ties, if it fits there.
fn lowest(heights: &[u32], outline: &[[u32; 2]], size: u32) -> Option<(u32, usize)> {
    let width = outline.len() as u32;
    if width > size {
        return None;
    }
    let rest = |x: usize| {
        filled(outline)
            .map(|(c, rows)| heights[x + c].saturating_sub(rows[0]))
            .max()
            .unwrap_or(0)
    };
    let (y, x) = (0..=(size - width) as usize)
        .into_par_iter()
        .map(|x| (rest(x), x))
        .min()?;
    let top = filled(outline).map(|(_, rows)| rows[1]).max().unwrap_or(0);
    (y + top <= size).then_some((y, x))
}

fn raise(heights: &mut [u32], outline: &[[u32; 2]], (y, x): (u32, usize)) {
    for (c, rows) in filled(outline) {
        heights[x + c] = heights[x + c].max(y + rows[1]);
    }
}

/// Rows a chart covers in each texel column at `scale`, as a first and one
/// past the last row, grown by `half` texels on every side; empty columns
/// have the first row past the last.
fn outline(points: &[Vec2], corners: &[u32], scale: f32, half: u32) -> Vec<[u32; 2]> {
    let width = points.iter().fold(0.0f32, |w, p| w.max(p.x * scale)) as usize + 1;
    let mut core = vec![[u32::MAX, 0]; width];
    for c in corners.chunks_exact(3) {
        let triangle = [c[0], c[1], c[2]].map(|v| points[v as usize] * scale);
        let (left, right) = triangle
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, r), p| (l.min(p.x), r.max(p.x)));
        let columns = core.iter_mut().enumerate().skip(left as usize);
        for (column, rows) in columns.take_while(|(column, _)| *column <= right as usize) {
            let (top, bottom) = slab(triangle, column as f32);
            *rows = [
                rows[0].min(top.max(0.0) as u32),
                rows[1].max(bottom as u32 + 1),
            ];
        }
    }
    let half = half as usize;
    (0..width + 2 * half)
        .map(|column| {
            let sources = &core[column.saturating_sub(2 * half)..=column.min(width - 1)];
            sources
                .iter()
                .filter(|rows| rows[0] < rows[1])
                .fold([u32::MAX, 0], |grown, rows| {
                    [
                        grown[0].min(rows[0]),
                        grown[1].max(rows[1] + 2 * half as u32),
                    ]
                })
        })
        .collect()
}

/// Lowest and highest point of a triangle within the column from `left` to
/// one texel right of it.
fn slab(triangle: [Vec2; 3], left: f32) -> (f32, f32) {
    let right = left + 1.0;
    let mut range = (f32::MAX, f32::MIN);
    let mut take = |y: f32| range = (range.0.min(y), range.1.max(y));
    for k in 0..3 {
        let (p, q) = (triangle[k], triangle[(k + 1) % 3]);
        if (left..=right).contains(&p.x) {
            take(p.y);
        }
        for x in [left, right] {
            if (p.x - x) * (q.x - x) < 0.0 {
                take(p.y + (q.y - p.y) * (x - p.x) / (q.x - p.x));
            }
        }
    }
    range
}
