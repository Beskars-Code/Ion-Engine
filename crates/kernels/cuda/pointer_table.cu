#include <stdint.h>

struct PointerUpdate {
    uint64_t* address;
    uint64_t value;
};
static_assert(sizeof(PointerUpdate) == 16, "expected 64-bit device pointers");

// The host submits each table address at most once in a promotion batch.
extern "C" __global__ void ion_scatter_pointer_table(const PointerUpdate* updates, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const PointerUpdate entry = updates[i];
        *entry.address = entry.value;
    }
}
