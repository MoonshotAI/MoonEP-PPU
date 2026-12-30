#pragma once

#include <moonep/common/moonep_common.cuh>
#include <type_traits>

namespace moonep {

// Every group has a unique primary and disjoint duplicate rows. Warps process
// fixed 2-stripe (1024 B) aligned windows across (group, window) with no shared
// state or grid barrier. On high-fanout workloads, capping active warps per CTA
// keeps concurrent groups within TLB/write-queue reach while using all CUs.
template <int H, bool Bulk = true>
__global__ void __launch_bounds__(512, 4)
dispatch_epilogue_impl(
        unsigned short* __restrict__ hidden,
        const int* __restrict__ groups,
        const int* __restrict__ loffs,
        const int* __restrict__ counts) {
    static_assert(H > 0);
    constexpr int kStripes = (Bulk && H % 64 == 0) ? (H / 256) : 0;
    constexpr int kWin = (kStripes >= 2 && kStripes % 2 == 0) ? 2 : 1;
    constexpr int kNWins = kStripes / kWin;
    constexpr int kFirstTail = kStripes * 256;

    const int n_groups = __ppu_read_firstlane(counts[0]);
    if (n_groups <= 0) return;

    const int wpb = __ppu_read_firstlane(static_cast<int>(blockDim.x) >> 5);
    const int w_in_blk = __ppu_read_firstlane(static_cast<int>(threadIdx.x) >> 5);
    int active_wpb = wpb;

    if constexpr (kStripes >= 2 && kWin == 2) {
        // Throttle active warps per CTA on large high-fanout workloads to bound
        // concurrent scattered write pages while keeping all CUs saturated.
        using Index = std::conditional_t<(kNWins <= 64), int, long long>;
        const Index total = static_cast<Index>(n_groups) * kNWins;
        const Index min_work = static_cast<Index>(static_cast<int>(gridDim.x) * wpb) * 4;
        if (wpb >= 16 && total > min_work) {
            const int n_dups = __ppu_read_firstlane(counts[1]);
            if (n_dups * 2 >= n_groups * 5) {
                active_wpb = wpb >> 1;          // mean fan-out >= 2.5
            } else if (n_dups * 2 >= n_groups * 3) {
                active_wpb = (wpb * 3) >> 2;    // mean fan-out >= 1.5
            }
        }
    }

    if (w_in_blk >= active_wpb) return;
    const int warp = __ppu_read_firstlane(static_cast<int>(blockIdx.x) * active_wpb + w_in_blk);
    const int warps = static_cast<int>(gridDim.x) * active_wpb;

    if constexpr (kStripes > 0) {
        using Index = std::conditional_t<(kNWins <= 64), int, long long>;
        const Index total = static_cast<Index>(n_groups) * kNWins;
        #pragma unroll 1
        for (Index work = warp; work < total; work += warps) {
            const int g = static_cast<int>(work / kNWins);
            const int w = static_cast<int>(work - static_cast<Index>(g) * kNWins);
            const int col = w * (kWin * 256);
            const int primary = __ldg(&groups[3 * g]);
            const int begin = __ldg(&groups[3 * g + 1]);
            const int n = __ldg(&groups[3 * g + 2]);
            unsigned short* base = hidden + col;
            const unsigned short* src = base + static_cast<long long>(primary) * H;

            uint4 values[kWin];
            #pragma unroll
            for (int i = 0; i < kWin; ++i)
                bulk_load(values[i], src + i * 256);

            const int* lptr = loffs + begin;
            #pragma unroll 1
            for (int j = 0; j < n; ++j) {
                unsigned short* dst = base + static_cast<long long>(__ldg(lptr + j)) * H;
                #pragma unroll
                for (int i = 0; i < kWin; ++i)
                    bulk_store_local(dst + i * 256, values[i]);
            }
        }
    }

    // Narrow rows, unaligned slices, and partial stripes beyond 256-elem bulk.
    if constexpr (kFirstTail < H) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        for (int g = warp; g < n_groups; g += warps) {
            const int primary = __ldg(&groups[3 * g]);
            const int begin = __ldg(&groups[3 * g + 1]);
            const int n = __ldg(&groups[3 * g + 2]);
            const unsigned short* src = hidden + static_cast<long long>(primary) * H;
            const int* lptr = loffs + begin;
            if constexpr (Bulk && H % 8 == 0) {
                for (int h = kFirstTail + lane * 8; h < H; h += 32 * 8) {
                    uint4 v;
                    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                 : "l"(src + h) : "memory");
                    for (int j = 0; j < n; ++j) {
                        unsigned short* row = hidden + static_cast<long long>(__ldg(lptr + j)) * H;
                        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(row + h), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                                     : "memory");
                    }
                }
            } else {
                for (int h = kFirstTail + lane; h < H; h += 32) {
                    unsigned short v;
                    asm volatile("ld.global.cv.u16 %0, [%1];"
                                 : "=h"(v) : "l"(src + h) : "memory");
                    for (int j = 0; j < n; ++j) {
                        unsigned short* row = hidden + static_cast<long long>(__ldg(lptr + j)) * H;
                        asm volatile("st.global.wt.u16 [%0], %1;"
                                     :: "l"(row + h), "h"(v) : "memory");
                    }
                }
            }
        }
    }
}

}  // namespace moonep
