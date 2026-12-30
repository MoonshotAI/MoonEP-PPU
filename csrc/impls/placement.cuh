#pragma once

namespace moonep {

// Use the same loader, driver attributes and stream as the communication
// kernels. Recording gridDim detects launch policies that split the grid.
template <int Threads>
__global__ __launch_bounds__(Threads) void record_placement(int* sm, int* size) {
    if (threadIdx.x == 0) {
        unsigned id;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
        sm[blockIdx.x] = id;
        size[blockIdx.x] = gridDim.x;
    }
}

}  // namespace moonep
