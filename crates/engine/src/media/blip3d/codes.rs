//! Fixed codes a flow stage adds to its context rows so cross-attention can tell
//! them apart: which encoder a row came from, which view it shows and where in
//! that view it sits. Every stage checkpoint ships its own tables.

use ion_model::{BLIP3D_CONNECTOR_PREFIX, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::read_tensor_f32;

/// Top-level checkpoint table of one code per view ordinal.
const VIEW_TABLE: &str = "dino_view_embed";

/// Which encoder produced a context row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Dino = 0,
    Qwen = 1,
}

pub struct ConditionCodes {
    dim: usize,
    /// Row-major `[2, dim]`, indexed by [`Segment`].
    segments: Vec<f32>,
    /// Row-major `[views, dim]`.
    views: Vec<f32>,
    /// Row-major `[patch_side * patch_side, dim]` lattice over one view.
    patches: Vec<f32>,
    patch_side: usize,
}

impl ConditionCodes {
    pub fn load(weights: &WeightIndex, dim: usize) -> Result<Self> {
        let prefix = BLIP3D_CONNECTOR_PREFIX;
        let patches = read_table(weights, &format!("{prefix}.cond_patch_pos"), dim)?;
        let patch_side = (patches.len() / dim).isqrt();
        if patch_side * patch_side * dim != patches.len() {
            return Err(EngineError::InvalidWeight {
                name: format!("{prefix}.cond_patch_pos"),
                detail: format!("{} rows do not form a square lattice", patches.len() / dim),
            });
        }
        Ok(Self {
            dim,
            segments: read_tensor_f32(weights, &format!("{prefix}.cond_seg_embed"), 2 * dim)?,
            views: read_table(weights, VIEW_TABLE, dim)?,
            patches,
            patch_side,
        })
    }

    pub fn segment(&self, segment: Segment) -> &[f32] {
        self.row(&self.segments, segment as usize)
    }

    /// Code of the `view`-th input image.
    pub fn view(&self, view: usize) -> Result<&[f32]> {
        if (view + 1) * self.dim > self.views.len() {
            return Err(EngineError::InvalidMediaRequest(format!(
                "view {view} is beyond the {} views this model has codes for",
                self.views.len() / self.dim
            )));
        }
        Ok(self.row(&self.views, view))
    }

    /// Position code at a point of a view, both coordinates in `[0, 1]`: the
    /// lattice sampled bilinearly, clamped at its border cells.
    pub fn patch(&self, row: f32, col: f32) -> Vec<f32> {
        let last = self.patch_side - 1;
        let locate = |at: f32| {
            let scaled = (at * self.patch_side as f32 - 0.5).clamp(0.0, last as f32);
            let low = scaled.floor() as usize;
            (low, (low + 1).min(last), scaled - low as f32)
        };
        let (y0, y1, wy) = locate(row);
        let (x0, x1, wx) = locate(col);
        let cell = |y: usize, x: usize| self.row(&self.patches, y * self.patch_side + x);
        let corners = [
            (cell(y0, x0), (1.0 - wy) * (1.0 - wx)),
            (cell(y1, x0), wy * (1.0 - wx)),
            (cell(y0, x1), (1.0 - wy) * wx),
            (cell(y1, x1), wy * wx),
        ];
        (0..self.dim)
            .map(|channel| {
                corners
                    .iter()
                    .map(|(code, weight)| code[channel] * weight)
                    .sum()
            })
            .collect()
    }

    fn row<'a>(&self, table: &'a [f32], index: usize) -> &'a [f32] {
        &table[index * self.dim..(index + 1) * self.dim]
    }
}

/// Reads a `[rows, dim]` table whose row count the checkpoint decides.
fn read_table(weights: &WeightIndex, key: &str, dim: usize) -> Result<Vec<f32>> {
    let (info, _) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let [rows, width] = info.shape[..] else {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected a 2D table, got shape {:?}", info.shape),
        });
    };
    if width as usize != dim || rows == 0 {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected rows of {dim} values, got shape {:?}", info.shape),
        });
    }
    read_tensor_f32(weights, key, rows as usize * dim)
}
