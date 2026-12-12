mod gptq;
mod w2;
mod w3;
mod w3_v2;
mod weighted_order;

use std::mem::MaybeUninit;
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const WIDTH: usize = 64;
const SCALE_COUNT: usize = 127;
static PACKING_PROCESSES: AtomicUsize = AtomicUsize::new(1);

type Weights = [f32; WIDTH];
type Scales = [f32; SCALE_COUNT];
type Codes = [u8; WIDTH];
type Magnitudes = [f64; WIDTH];
type Prefix = [f64; WIDTH + 1];

#[unsafe(no_mangle)]
extern "C" fn configure_encoder_threads(packing_processes: u32) {
    PACKING_PROCESSES.store(packing_processes.max(1) as usize, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn encode_w3_groups(
    weights: *const Weights,
    groups: u32,
    e4m3: *const Scales,
    codes: *mut MaybeUninit<Codes>,
    metadata: *mut MaybeUninit<u8>,
) {
    if groups == 0 {
        return;
    }
    let e4m3 = unsafe { &*e4m3 };
    unsafe {
        encode_groups(weights, groups, codes, metadata, |_, row| {
            w3::encode(row, e4m3)
        })
    };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn encode_w3_groups_v2(
    weights: *const Weights,
    groups: u32,
    e4m3: *const Scales,
    codes: *mut MaybeUninit<Codes>,
    metadata: *mut MaybeUninit<u8>,
) {
    if groups == 0 {
        return;
    }
    let scales = unsafe { (*e4m3).map(|value| value / 512.0) };
    unsafe {
        encode_groups(weights, groups, codes, metadata, |_, row| {
            w3_v2::encode(row, &scales)
        })
    };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn encode_w2_groups(
    weights: *const Weights,
    groups: u32,
    e4m3: *const Scales,
    codes: *mut MaybeUninit<Codes>,
    metadata: *mut MaybeUninit<u8>,
) {
    if groups == 0 {
        return;
    }
    let scales = unsafe { (*e4m3).map(|value| value / 512.0) };
    unsafe {
        encode_groups(weights, groups, codes, metadata, |_, row| {
            w2::encode(row, &scales)
        })
    };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn encode_w2_groups_weighted(
    weights: *const Weights,
    col_weights: *const Weights,
    groups: u32,
    cols: u32,
    e4m3: *const Scales,
    codes: *mut MaybeUninit<Codes>,
    metadata: *mut MaybeUninit<u8>,
) {
    if groups == 0 {
        return;
    }
    let groups_per_row = cols as usize / WIDTH;
    let channels = unsafe { from_raw_parts(col_weights, groups_per_row.min(groups as usize)) };
    let scales = unsafe { (*e4m3).map(|value| value / 512.0) };
    unsafe {
        encode_groups(weights, groups, codes, metadata, |group, row| {
            w2::encode_weighted(row, &channels[group % groups_per_row], &scales)
        });
    }
}

unsafe fn encode_groups(
    weights: *const Weights,
    groups: u32,
    codes: *mut MaybeUninit<Codes>,
    metadata: *mut MaybeUninit<u8>,
    encode: impl Fn(usize, &Weights) -> (Codes, u8) + Sync,
) {
    let groups = groups as usize;
    let weights = unsafe { from_raw_parts(weights, groups) };
    let codes = unsafe { from_raw_parts_mut(codes, groups) };
    let metadata = unsafe { from_raw_parts_mut(metadata, groups) };
    let cpus = thread::available_parallelism().map_or(1, |count| count.get());
    let threads = (cpus / PACKING_PROCESSES.load(Ordering::Relaxed)).max(1);
    let chunk_size = groups.div_ceil(threads).max(512);
    let encode_chunk = |start,
                        weights: &[Weights],
                        codes: &mut [MaybeUninit<Codes>],
                        metadata: &mut [MaybeUninit<u8>]| {
        for (index, ((row, output), flag)) in weights.iter().zip(codes).zip(metadata).enumerate() {
            let (row_codes, row_flag) = encode(start + index, row);
            output.write(row_codes);
            flag.write(row_flag);
        }
    };
    if groups <= chunk_size {
        encode_chunk(0, weights, codes, metadata);
        return;
    }
    thread::scope(|scope| {
        let chunks = weights
            .chunks(chunk_size)
            .zip(codes.chunks_mut(chunk_size))
            .zip(metadata.chunks_mut(chunk_size));
        for (index, ((weights, codes), metadata)) in chunks.enumerate() {
            scope.spawn(move || encode_chunk(index * chunk_size, weights, codes, metadata));
        }
    });
}

fn sort_magnitudes(row: &Weights) -> (Magnitudes, Prefix, f64) {
    let mut sorted = row.map(|value| f64::from(value.abs()));
    let energy = sorted.iter().map(|value| value * value).sum();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut prefix = [0.0; WIDTH + 1];
    for (index, value) in sorted.iter().enumerate() {
        prefix[index + 1] = prefix[index] + value;
    }
    (sorted, prefix, energy)
}

#[derive(Clone, Copy)]
struct Fit {
    loss: f32,
    scale: usize,
}
