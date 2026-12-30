#pragma once

#include <moonep/impls/combine_reduce.cuh>
#include <type_traits>

namespace moonep {

namespace combine_detail {

template <int H>
struct DuplicateRows {
    const int* indices;
    int remaining;

    __device__ __forceinline__ bool valid() const { return remaining != 0; }

    __device__ __forceinline__ long long next(bool& remote) {
        remote = false;
        --remaining;
        return static_cast<long long>(*indices++) * H;
    }
};

// Reduce a fixed window of Chunks stripes (1024 B when H is divisible by 512).
// Accumulate the primary row followed by duplicates in plan order in FP32,
// then round once to BF16 in place.
template <int H, int Words, int Chunks>
__device__ __forceinline__ void reduce_window_local(
        BF16* __restrict__ base, int primary, const int* __restrict__ lptr, int n) {
    BF16* p_ptr = base + static_cast<long long>(primary) * H;
    Accumulator<Words, Chunks> acc{};
    acc.template consume<true>(p_ptr, false);
    #pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const long long offset = static_cast<long long>(__ldg(lptr + j)) * H;
        acc.template consume<false>(base + offset, false);
    }
    acc.store(p_ptr);
}

}  // namespace combine_detail

// Groups are disjoint. Each warp reduces one window in exact ascending plan
// order in FP32, then rounds once to BF16 in place. The following stream-
// ordered rank barrier publishes these write-through stores before peer reads.
template <int H, bool Bulk>
__global__ void __launch_bounds__(384, 4)
combine_prologue_impl(__ppu_bfloat16* __restrict__ hidden,
                      const int* __restrict__ groups,
                      const int* __restrict__ loffs,
                      const int* __restrict__ counts) {
    static_assert(H > 0);
    const int n_groups = __ppu_read_firstlane(counts[0]);
    if (n_groups <= 0) return;
    const int warp = __ppu_read_firstlane((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int warps = gridDim.x * (blockDim.x >> 5);

    if constexpr (Bulk) {
        constexpr int kWords = H % 256 == 0 ? 4 : H % 128 == 0 ? 2 : 1;
        constexpr int kElems = 64 * kWords;
        static_assert(H % kElems == 0);
        constexpr int kStripes = H / kElems;
        constexpr int kChunks = (kWords == 4 && kStripes >= 2 && kStripes % 2 == 0) ? 2 : 1;
        constexpr int kWindows = kStripes / kChunks;
        // The number of groups is bounded by NvS < 2^24.
        using Index = std::conditional_t<(kWindows <= 64), int, long long>;
        const Index count = static_cast<Index>(n_groups) * kWindows;
        #pragma unroll 1
        for (Index work = warp; work < count; work += warps) {
            const int group = static_cast<int>(work / kWindows);
            const int window = static_cast<int>(work - static_cast<Index>(group) * kWindows);
            const int primary = __ldg(&groups[3 * group]);
            const int begin = __ldg(&groups[3 * group + 1]);
            const int n = __ldg(&groups[3 * group + 2]);
            combine_detail::reduce_window_local<H, kWords, kChunks>(
                hidden + window * (kChunks * kElems), primary, loffs + begin, n);
        }
    } else {
        using Windows = combine_detail::Windows<H, false>;
        using Index = std::conditional_t<(Windows::kCount <= 64), int, long long>;
        const Index count = static_cast<Index>(n_groups) * Windows::kCount;
        for (Index work = warp; work < count; work += warps) {
            const int group = static_cast<int>(work / Windows::kCount);
            const int window = static_cast<int>(work - static_cast<Index>(group) * Windows::kCount);
            const int primary = __ldg(&groups[3 * group]);
            const int begin = __ldg(&groups[3 * group + 1]);
            const int n = __ldg(&groups[3 * group + 2]);
            auto* primary_ptr = hidden + static_cast<long long>(primary) * H;
            combine_detail::DuplicateRows<H> rows{loffs + begin, n};
            Windows::template reduce<true>(primary_ptr, hidden, window, rows);
        }
    }
}

}  // namespace moonep
