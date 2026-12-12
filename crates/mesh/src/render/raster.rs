use std::ops::Range;

use rayon::prelude::*;

use super::camera::SUBPIXEL;

/// Triangle id of a pixel nothing covers.
pub(crate) const BACKGROUND: u32 = u32::MAX;
/// Rows per parallel band. A band is drawn and shaded as one task, so bands stay
/// short enough for the rows the model covers to spread over every thread.
pub(crate) const BAND_ROWS: usize = 4;
/// Triangles binned per parallel task.
const BIN_CHUNK: usize = 4096;

/// Which side of its faces a pass draws. Screen y points down, so a front
/// (counter-clockwise) face has negative area on screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Facing {
    Front,
    Back,
    Both,
}

impl Facing {
    fn keeps(self, area: i64) -> bool {
        match self {
            Facing::Front => area < 0,
            Facing::Back => area > 0,
            Facing::Both => area != 0,
        }
    }
}

/// A run of triangles a pass draws, and the side of them it draws.
#[derive(Debug, Clone)]
pub(crate) struct Batch {
    pub faces: Range<usize>,
    pub facing: Facing,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScreenVertex {
    pub x: i32,
    pub y: i32,
    pub inv_depth: f32,
}

/// A projected triangle with exact integer edge functions, so two triangles
/// sharing an edge never leave a gap between them.
pub(crate) struct ScreenTriangle {
    vertices: [ScreenVertex; 3],
    area: i64,
}

impl ScreenTriangle {
    /// `None` when the triangle reaches behind the camera, or shows no side `facing` keeps.
    pub fn new(screen: &[ScreenVertex], triangle: [u32; 3], facing: Facing) -> Option<Self> {
        let vertices = triangle.map(|vertex| screen[vertex as usize]);
        if vertices.iter().any(|vertex| vertex.inv_depth <= 0.0) {
            return None;
        }
        let area = edge(vertices[0], vertices[1], vertices[2].x, vertices[2].y);
        if !facing.keeps(area) {
            return None;
        }
        Some(Self { vertices, area })
    }

    /// Barycentric weights of the pixel center, or `None` when it lies outside.
    pub fn weights(&self, x: i32, y: i32) -> Option<[f32; 3]> {
        let edges = self.edges(x, y);
        if edges.iter().any(|&value| value * self.area.signum() < 0) {
            return None;
        }
        Some(edges.map(|value| value as f32 / self.area as f32))
    }

    /// Barycentric weights of the pixel center on the triangle's plane, also outside it.
    pub fn barycentric(&self, x: i32, y: i32) -> [f32; 3] {
        self.edges(x, y)
            .map(|value| value as f32 / self.area as f32)
    }

    fn edges(&self, x: i32, y: i32) -> [i64; 3] {
        let px = x * SUBPIXEL + SUBPIXEL / 2;
        let py = y * SUBPIXEL + SUBPIXEL / 2;
        let [a, b, c] = self.vertices;
        [edge(b, c, px, py), edge(c, a, px, py), edge(a, b, px, py)]
    }

    /// Perspective-correct weights for interpolating vertex attributes.
    pub fn perspective(&self, weights: [f32; 3]) -> [f32; 3] {
        let scaled = [0, 1, 2].map(|i| weights[i] * self.vertices[i].inv_depth);
        let total: f32 = scaled.iter().sum();
        scaled.map(|value| value / total)
    }

    fn inv_depth(&self, weights: [f32; 3]) -> f32 {
        (0..3)
            .map(|i| weights[i] * self.vertices[i].inv_depth)
            .sum()
    }

    /// Pixel range covered along one axis, clipped to `first..=last`. Empty when it misses.
    fn pixels(
        &self,
        pick: fn(&ScreenVertex) -> i32,
        first: i32,
        last: i32,
    ) -> std::ops::RangeInclusive<i32> {
        let [a, b, c] = self.vertices.map(|vertex| pick(&vertex));
        let min = a.min(b).min(c).div_euclid(SUBPIXEL);
        let max = a.max(b).max(c).div_euclid(SUBPIXEL);
        min.max(first)..=max.min(last)
    }
}

fn edge(a: ScreenVertex, b: ScreenVertex, x: i32, y: i32) -> i64 {
    i64::from(b.x - a.x) * i64::from(y - a.y) - i64::from(b.y - a.y) * i64::from(x - a.x)
}

/// Per band of rows, the triangles of one pass that touch it.
pub(crate) struct Bins {
    /// `chunks[chunk][band]`, ids into the triangles the bins were made from.
    chunks: Vec<Vec<Vec<u32>>>,
}

impl Bins {
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    fn band(&self, index: usize) -> impl Iterator<Item = u32> + '_ {
        self.chunks
            .iter()
            .flat_map(move |chunk| chunk[index].iter().copied())
    }
}

/// Sorts the triangles of `batches` into the bands of a frame `height` pixels tall.
pub(crate) fn bin(
    screen: &[ScreenVertex],
    triangles: &[[u32; 3]],
    batches: &[Batch],
    height: u32,
) -> Bins {
    let chunks: Vec<Batch> = batches
        .iter()
        .flat_map(|batch| {
            batch.faces.clone().step_by(BIN_CHUNK).map(|start| Batch {
                faces: start..(start + BIN_CHUNK).min(batch.faces.end),
                facing: batch.facing,
            })
        })
        .collect();
    Bins {
        chunks: chunks
            .par_iter()
            .map(|chunk| bin_chunk(screen, triangles, chunk, height))
            .collect(),
    }
}

fn bin_chunk(
    screen: &[ScreenVertex],
    triangles: &[[u32; 3]],
    chunk: &Batch,
    height: u32,
) -> Vec<Vec<u32>> {
    let mut bands = vec![Vec::new(); (height as usize).div_ceil(BAND_ROWS)];
    for id in chunk.faces.clone() {
        let Some(projected) = ScreenTriangle::new(screen, triangles[id], chunk.facing) else {
            continue;
        };
        let rows = projected.pixels(|vertex| vertex.y, 0, height as i32 - 1);
        if rows.is_empty() {
            continue;
        }
        let touched = *rows.start() as usize / BAND_ROWS..=*rows.end() as usize / BAND_ROWS;
        touched.for_each(|band| bands[band].push(id as u32));
    }
    bands
}

/// A horizontal strip of the frame with its own depth buffer: per pixel, the
/// nearest triangle drawn so far, or [`BACKGROUND`], and its inverse depth.
pub(crate) struct Band {
    index: usize,
    pub first_row: u32,
    pub width: u32,
    pub ids: Vec<u32>,
    /// Larger is nearer.
    depth: Vec<f32>,
}

impl Band {
    /// Band `index` of a frame of `size` pixels, empty.
    pub fn new(index: usize, (width, height): (u32, u32)) -> Self {
        let first_row = (index * BAND_ROWS) as u32;
        let pixels = width as usize * BAND_ROWS.min((height - first_row) as usize);
        Self {
            index,
            first_row,
            width,
            ids: vec![BACKGROUND; pixels],
            depth: vec![0.0; pixels],
        }
    }

    /// An empty band in which only what lies in front of this band's surfaces can be drawn.
    pub fn in_front(&self) -> Self {
        Self {
            ids: vec![BACKGROUND; self.ids.len()],
            depth: self.depth.clone(),
            ..*self
        }
    }

    /// Draws every triangle `bins` holds for this band; ids index `triangles`.
    pub fn draw(&mut self, screen: &[ScreenVertex], triangles: &[[u32; 3]], bins: &Bins) {
        for id in bins.band(self.index) {
            let triangle = ScreenTriangle::new(screen, triangles[id as usize], Facing::Both);
            self.draw_triangle(&triangle.expect("binned triangles are drawable"), id);
        }
    }

    fn draw_triangle(&mut self, triangle: &ScreenTriangle, id: u32) {
        let (first_row, width) = (self.first_row as i32, self.width as i32);
        let last_row = first_row + self.ids.len() as i32 / width - 1;
        let columns = triangle.pixels(|vertex| vertex.x, 0, width - 1);
        for y in triangle.pixels(|vertex| vertex.y, first_row, last_row) {
            for x in columns.clone() {
                let Some(weights) = triangle.weights(x, y) else {
                    continue;
                };
                let inv_depth = triangle.inv_depth(weights);
                let pixel = ((y - first_row) * width + x) as usize;
                if inv_depth > self.depth[pixel] {
                    self.depth[pixel] = inv_depth;
                    self.ids[pixel] = id;
                }
            }
        }
    }
}
