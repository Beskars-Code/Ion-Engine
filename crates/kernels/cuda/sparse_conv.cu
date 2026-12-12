// Sparse voxel kernels: the neighbor map of a voxel set, the tap gather that turns
// a 3x3x3 submanifold convolution into one GEMM, and the child gather that
// subdivides voxels (channel to spatial).

#include <cuda_fp16.h>
#include <stdint.h>

static const uint32_t MISSING = 0xFFFFFFFFu;
static const uint32_t TAPS = 27;
// FP16 values one thread copies; one 16-byte span keeps the copy coalesced.
static const uint32_t SPAN = 8;

__device__ __forceinline__ uint64_t global_index() {
    return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

extern "C" __global__ void ion_sparse_grid_clear(uint32_t* grid, uint64_t cells) {
    uint64_t cell = global_index();
    if (cell >= cells) return;
    grid[cell] = MISSING;
}

// Writes each voxel's row into the dense `[res, res, res]` lookup grid.
extern "C" __global__ void ion_sparse_grid_scatter(
    const uint32_t* coords,
    uint32_t* grid,
    uint32_t rows,
    uint32_t res
) {
    uint64_t row = global_index();
    if (row >= rows) return;
    const uint32_t* c = coords + row * 3;
    grid[(static_cast<uint64_t>(c[0]) * res + c[1]) * res + c[2]] = static_cast<uint32_t>(row);
}

// `neighbors[row, tap]` = row of the voxel at `coord + (k0 - 1, k1 - 1, k2 - 1)` with
// `tap = k0 * 9 + k1 * 3 + k2`, or MISSING. The first kernel axis follows x.
extern "C" __global__ void ion_sparse_neighbor_map(
    const uint32_t* coords,
    const uint32_t* grid,
    uint32_t* neighbors,
    uint32_t rows,
    uint32_t res
) {
    uint64_t idx = global_index();
    uint64_t row = idx / TAPS;
    if (row >= rows) return;
    uint32_t tap = static_cast<uint32_t>(idx % TAPS);
    const uint32_t* c = coords + row * 3;
    // Unsigned wrap sends a coordinate below zero above `res`.
    uint32_t x = c[0] + tap / 9 - 1;
    uint32_t y = c[1] + tap / 3 % 3 - 1;
    uint32_t z = c[2] + tap % 3 - 1;
    bool inside = x < res && y < res && z < res;
    neighbors[idx] = inside ? grid[(static_cast<uint64_t>(x) * res + y) * res + z] : MISSING;
}

// `out[row, tap * cin + c] = x[neighbors[row, tap], c]`, zero for a missing neighbor.
extern "C" __global__ void ion_sparse_gather_taps_f16(
    const __half* x,
    const uint32_t* neighbors,
    __half* out,
    uint32_t rows,
    uint32_t cin
) {
    uint32_t spans = (cin + SPAN - 1) / SPAN;
    uint64_t idx = global_index();
    uint64_t pair = idx / spans;
    if (pair >= static_cast<uint64_t>(rows) * TAPS) return;
    uint32_t first = static_cast<uint32_t>(idx % spans) * SPAN;
    uint32_t last = min(first + SPAN, cin);
    uint32_t source = neighbors[pair];
    __half* dst = out + pair * cin;
    if (source == MISSING) {
        for (uint32_t c = first; c < last; ++c) dst[c] = __float2half(0.0f);
        return;
    }
    const __half* src = x + static_cast<uint64_t>(source) * cin;
    for (uint32_t c = first; c < last; ++c) dst[c] = src[c];
}

// `out[row, c] = src[groups[row], c / repeat]` over `group_channels * repeat` columns,
// with `src` viewed as `[groups, group_channels]`. `accumulate != 0` adds to `out`.
extern "C" __global__ void ion_sparse_child_gather_f16(
    const __half* src,
    const uint32_t* groups,
    __half* out,
    uint32_t rows,
    uint32_t group_channels,
    uint32_t repeat,
    uint32_t accumulate
) {
    uint32_t cols = group_channels * repeat;
    uint64_t idx = global_index();
    uint64_t row = idx / cols;
    if (row >= rows) return;
    uint32_t c = static_cast<uint32_t>(idx % cols);
    __half value = src[static_cast<uint64_t>(groups[row]) * group_channels + c / repeat];
    if (accumulate) {
        value = __float2half(__half2float(out[idx]) + __half2float(value));
    }
    out[idx] = value;
}
