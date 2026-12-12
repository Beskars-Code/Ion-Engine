//! Picks collapses that can all run at once: each is the cheapest among the
//! collapses touching any triangle around its two ends, so no two share a
//! triangle and each one's checks still hold after the others.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::collapse::Collapse;
use super::stars::Stars;

/// Times the pick repeats among the candidates clear of every winner so far.
const PASSES: usize = 3;
/// Marks a triangle a winner touches.
const CLAIMED: u64 = 0;

/// The winners among `candidates`, cheapest first.
pub(crate) fn independent(
    candidates: &[Collapse],
    stars: &Stars,
    triangle_count: usize,
) -> Vec<Collapse> {
    let owner: Vec<AtomicU64> = (0..triangle_count)
        .map(|_| AtomicU64::new(u64::MAX))
        .collect();
    // A non-negative float's bits sort like the float; the index keeps keys
    // unique and above `CLAIMED`.
    let key = |index: usize| u64::from(candidates[index].cost.to_bits()) << 32 | (index as u64 + 1);
    let around = |index: usize| {
        let c = &candidates[index];
        stars
            .of(c.keep)
            .iter()
            .chain(stars.of(c.remove))
            .map(|&t| t as usize)
    };
    let mut open: Vec<usize> = (0..candidates.len()).collect();
    let mut winners = Vec::new();
    for _ in 0..PASSES {
        open.par_iter().for_each(|&index| {
            around(index).for_each(|t| owner[t].store(u64::MAX, Ordering::Relaxed))
        });
        open.par_iter().for_each(|&index| {
            around(index).for_each(|t| {
                owner[t].fetch_min(key(index), Ordering::Relaxed);
            });
        });
        let won: Vec<usize> = open
            .par_iter()
            .copied()
            .filter(|&index| around(index).all(|t| owner[t].load(Ordering::Relaxed) == key(index)))
            .collect();
        won.par_iter().for_each(|&index| {
            around(index).for_each(|t| owner[t].store(CLAIMED, Ordering::Relaxed))
        });
        open = open
            .into_par_iter()
            .filter(|&index| around(index).all(|t| owner[t].load(Ordering::Relaxed) != CLAIMED))
            .collect();
        winners.extend(won.into_iter().map(|index| candidates[index]));
    }
    winners.par_sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
    winners
}
