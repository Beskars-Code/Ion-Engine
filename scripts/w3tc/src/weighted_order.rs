use super::WIDTH;
use std::cmp::Ordering;

type WeightedMagnitude = (f64, f64);

pub(super) fn sort_like_msvc(group: &mut [WeightedMagnitude; WIDTH]) {
    sort_partition(group);
}

fn sort_partition(group: &mut [WeightedMagnitude]) {
    if group.len() <= 32 {
        group.sort_by(|a, b| a.0.total_cmp(&b.0));
        return;
    }
    let (low, high) = partition(group);
    sort_partition(&mut group[..low]);
    sort_partition(&mut group[high..]);
}

fn place_median(group: &mut [WeightedMagnitude], low: usize, mid: usize, high: usize) {
    if group[mid].0 < group[low].0 {
        group.swap(mid, low);
    }
    if group[high].0 < group[mid].0 {
        group.swap(high, mid);
        if group[mid].0 < group[low].0 {
            group.swap(mid, low);
        }
    }
}

fn place_pivot(group: &mut [WeightedMagnitude]) -> usize {
    let mid = group.len() / 2;
    let last = group.len() - 1;
    if last <= 40 {
        place_median(group, 0, mid, last);
    } else {
        let step = group.len() / 8;
        place_median(group, 0, step, 2 * step);
        place_median(group, mid - step, mid, mid + step);
        place_median(group, last - 2 * step, last - step, last);
        place_median(group, step, mid, last - step);
    }
    mid
}

fn partition(group: &mut [WeightedMagnitude]) -> (usize, usize) {
    let mid = place_pivot(group);
    let pivot = group[mid].0;
    let mut low = mid;
    let mut high = mid + 1;
    while low > 0 && group[low - 1].0 == pivot {
        low -= 1;
    }
    while high < group.len() && group[high].0 == pivot {
        high += 1;
    }

    let (mut left, mut right) = (low, high);
    loop {
        while right < group.len() {
            match group[right].0.total_cmp(&pivot) {
                Ordering::Less => break,
                Ordering::Equal => {
                    group.swap(high, right);
                    high += 1;
                }
                Ordering::Greater => {}
            }
            right += 1;
        }
        while left > 0 {
            match group[left - 1].0.total_cmp(&pivot) {
                Ordering::Greater => break,
                Ordering::Equal => {
                    low -= 1;
                    group.swap(low, left - 1);
                }
                Ordering::Less => {}
            }
            left -= 1;
        }
        match (left == 0, right == group.len()) {
            (true, true) => return (low, high),
            (true, false) => {
                if high != right {
                    group.swap(low, high);
                }
                high += 1;
                group.swap(low, right);
                low += 1;
                right += 1;
            }
            (false, true) => {
                left -= 1;
                low -= 1;
                group.swap(left, low);
                high -= 1;
                group.swap(low, high);
            }
            (false, false) => {
                left -= 1;
                group.swap(left, right);
                right += 1;
            }
        }
    }
}
