#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep {

template <int R>
__global__ void inter_rank_sync_impl(int* meta, int stride, int rank, int offset) {
    rank_barrier(meta, stride, offset, rank, R, blockDim.x, threadIdx.x);
}

}  // namespace moonep
