// Toolchain sanity kernel: proves nvcc -> fatbin -> cuModuleLoadData -> launch
// works end to end on this machine. `ion info` runs it.

extern "C" __global__ void ion_sanity_iota(unsigned int* out, unsigned int base, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = base + i;
    }
}
