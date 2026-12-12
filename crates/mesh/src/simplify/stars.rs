//! The triangles around each vertex.

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

pub(crate) struct Stars {
    /// Vertex `v` has `triangles[starts[v]..starts[v + 1]]`, in increasing order.
    starts: Vec<u32>,
    triangles: Vec<u32>,
}

impl Stars {
    pub fn new(vertex_count: usize, triangles: &[[u32; 3]]) -> Self {
        let counts: Vec<AtomicU32> = (0..vertex_count).map(|_| AtomicU32::new(0)).collect();
        triangles.as_flattened().par_iter().for_each(|&v| {
            counts[v as usize].fetch_add(1, Ordering::Relaxed);
        });
        let mut starts = Vec::with_capacity(vertex_count + 1);
        starts.push(0u32);
        for count in &counts {
            starts.push(starts[starts.len() - 1] + count.load(Ordering::Relaxed));
        }
        let fill: Vec<AtomicU32> = starts[..vertex_count]
            .iter()
            .map(|&s| AtomicU32::new(s))
            .collect();
        let around: Vec<AtomicU32> = (0..triangles.len() * 3)
            .map(|_| AtomicU32::new(0))
            .collect();
        triangles.par_iter().enumerate().for_each(|(t, triangle)| {
            for &v in triangle {
                let slot = fill[v as usize].fetch_add(1, Ordering::Relaxed);
                around[slot as usize].store(t as u32, Ordering::Relaxed);
            }
        });
        let mut triangles: Vec<u32> = around.into_iter().map(AtomicU32::into_inner).collect();
        sort_each(&mut triangles, &starts);
        Self { starts, triangles }
    }

    pub fn of(&self, vertex: u32) -> &[u32] {
        &self.triangles
            [self.starts[vertex as usize] as usize..self.starts[vertex as usize + 1] as usize]
    }
}

/// The parallel fill leaves each star in a racy order, and the quadric sums
/// over a star round differently in each order: sorting makes the whole
/// simplification repeat exactly.
fn sort_each(triangles: &mut [u32], starts: &[u32]) {
    let mut rest = triangles;
    let mut stars = Vec::with_capacity(starts.len() - 1);
    for range in starts.windows(2) {
        let (star, tail) = std::mem::take(&mut rest).split_at_mut((range[1] - range[0]) as usize);
        stars.push(star);
        rest = tail;
    }
    stars.into_par_iter().for_each(|star| star.sort_unstable());
}
