#pragma once

#include <moonep/impls/combine_reduce.cuh>
#include <type_traits>

namespace moonep::combine_detail {

// Buffer limits the physical row to INT_MAX even with a padded VMM stride.
// Pack the locality bit into the same full-warp shuffle as the row number.
template <int H>
struct PeerRows {
    unsigned live, tagged;

    __device__ __forceinline__ bool valid() const { return live != 0; }

    __device__ __forceinline__ unsigned select(int k) const {
        return shuffle_lane(tagged, k);
    }

    __device__ __forceinline__ long long next(bool& remote) {
        const int k = __builtin_ctz(live);
        live &= live - 1;
        const unsigned word = select(k);
        remote = (word >> 31) != 0;
        return static_cast<long long>(word & 0x7fffffffu) * H;
    }
};

// Issue two independent 512 B loads per remote row before consuming any.
// A local primary still occupies its original position in the FP32 sum.
template <int N, int H>
__device__ __forceinline__ void add_remote_batch(
        Accumulator<4, 2>& acc, const BF16* in, PeerRows<H>& rows,
        const BF16* local_ptr, int local_pos) {
    uint4 data[N][2];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        bool ignored;
        const auto* row = in + rows.next(ignored);
        bulk_load_remote(data[i][0], row);
        bulk_load_remote(data[i][1], row + 256);
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i == local_pos) {
            uint4 loc;
            bulk_load(loc, local_ptr);
            acc.template add_chunk<0>(loc);
            bulk_load(loc, local_ptr + 256);
            acc.template add_chunk<1>(loc);
        }
        acc.template accumulate<false>(data[i]);
    }
}

template <int H>
__device__ __forceinline__ void reduce_routes(
        BF16* out, const BF16* in, PeerRows<H> rows,
        const BF16* local_ptr, int local_pos, int n) {
    Accumulator<4, 2> acc{};
    int i = 0;
    #pragma unroll 1
    for (; n - i >= 4; i += 4)
        add_remote_batch<4>(acc, in, rows, local_ptr, local_pos - i);
    // Keep each partial tail static so all remaining requests issue together
    // without PPU control-flow serialization.
    switch (n - i) {
        case 3: add_remote_batch<3>(acc, in, rows, local_ptr, local_pos - i); break;
        case 2: add_remote_batch<2>(acc, in, rows, local_ptr, local_pos - i); break;
        case 1: add_remote_batch<1>(acc, in, rows, local_ptr, local_pos - i); break;
    }
    if (local_pos == n)
        acc.template consume<false>(local_ptr, false);
    acc.store(out);
}

// Zero-spill ping-pong double-buffered stripe reduction for N in {1, 2, 3}.
// Static remote load count per slot lets the PPU compiler emit non-zero
// s.wait vldcnt(N) so the next stripe stays in flight while the current stripe
// reduces and stores. Local bulk_load is issued BEFORE remote loads so local
// HBM reads never sit behind remote ICN loads in vldcnt FIFO.
template <int H, int N, int GroupStripes>
__device__ __forceinline__ void reduce_small_n_db(
        BF16* out_row, const BF16* hidden, const unsigned* rows,
        const BF16* local_ptr, int local_pos, int base_c) {
    static_assert(N >= 1 && N <= 3 && GroupStripes >= 4 && GroupStripes % 2 == 0);
    const BF16* rptrs[N];
    #pragma unroll
    for (int i = 0; i < N; ++i)
        rptrs[i] = hidden + static_cast<long long>(rows[i]) * H;

    auto col_of = [&](int lc) -> int {
        return (base_c + lc) * 256;
    };

    const bool has_loc = (local_pos >= 0);
    uint4 locA{}, locB{};
    uint4 dA[N], dB[N];

    const int c0 = col_of(0);
    if (has_loc) bulk_load(locA, local_ptr + c0);
    #pragma unroll
    for (int i = 0; i < N; ++i) bulk_load_remote(dA[i], rptrs[i] + c0);

    const int c1 = col_of(1);
    if (has_loc) bulk_load(locB, local_ptr + c1);
    #pragma unroll
    for (int i = 0; i < N; ++i) bulk_load_remote(dB[i], rptrs[i] + c1);

    auto finish_stripe = [&](int col, const uint4& locV, const uint4 (&d)[N]) {
        Accumulator<4, 1> acc{};
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            if (i == local_pos) acc.add(locV);
            acc.add(d[i]);
        }
        if (local_pos == N) acc.add(locV);
        acc.store(out_row + col);
    };

    #pragma unroll 1
    for (int lc = 0; lc + 2 < GroupStripes; lc += 2) {
        finish_stripe(col_of(lc), locA, dA);
        const int ca = col_of(lc + 2);
        if (has_loc) bulk_load(locA, local_ptr + ca);
        #pragma unroll
        for (int i = 0; i < N; ++i) bulk_load_remote(dA[i], rptrs[i] + ca);

        finish_stripe(col_of(lc + 1), locB, dB);
        const int cb = col_of(lc + 3);
        if (has_loc) bulk_load(locB, local_ptr + cb);
        #pragma unroll
        for (int i = 0; i < N; ++i) bulk_load_remote(dB[i], rptrs[i] + cb);
    }

    finish_stripe(col_of(GroupStripes - 2), locA, dA);
    finish_stripe(col_of(GroupStripes - 1), locB, dB);
}

// Issue the whole batch before storing. Keep weights as integer bits,
// including NaN payloads and the independent weights of folded routes.
template <int Width>
__device__ __forceinline__ void gather_route_weights(
        int* out, const int* meta, const int* dst, int i, int stride, int nvs,
        long long meta_stride, int weights_off, unsigned inv) {
    const int* addr[Width];
    #pragma unroll
    for (int u = 0; u < Width; ++u) {
        const int d = dst[i + u * stride];
        const int raw = d < 0 ? ~d : d;
        const int peer = static_cast<int>(fast_owner(raw, inv, nvs));
        addr[u] = meta + static_cast<long long>(peer) * meta_stride
                + weights_off + (raw - peer * nvs);
    }
    int values[Width];
    #pragma unroll
    for (int u = 0; u < Width; ++u)
        values[u] = ld_global_cv_s32(addr[u]);
    #pragma unroll
    for (int u = 0; u < Width; ++u)
        out[i + u * stride] = values[u];
}

}  // namespace moonep::combine_detail

namespace moonep {

// Unified combine kernel for all EP sizes, sequence lengths, and top-k values.
// GroupStripes controls the per-warp stripe group on aligned 512 B-pair rows:
// multi-stripe groups (GroupStripes >= 4) enable ping-pong double buffering
// across stripes when n <= 3 remote primaries; 2-stripe groups maximize warp
// concurrency and contiguous HBM bursts across high-fanout routes.
template <int H, int GroupStripes, bool WithWeights, bool Bulk>
__global__ void __launch_bounds__(512, 4)
combine_impl(__ppu_bfloat16* output, int* output_sk, const __ppu_bfloat16* hidden,
             const int* meta, const int* dst, int tokens, int topk, int nvs,
             long long padded_rows, long long meta_stride, int rank, int weights_off) {
    using Windows = combine_detail::Windows<H, Bulk>;
    constexpr bool grouped = Bulk && H % 512 == 0;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = __ppu_read_firstlane(threadIdx.x >> 5);
    const int warp = __ppu_read_firstlane((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int warps = gridDim.x * (blockDim.x >> 5);
    const unsigned inv = 0xffffffffu / static_cast<unsigned>(nvs);
    const unsigned gap = static_cast<unsigned>(padded_rows - nvs);

    // Keep scattered weights out of the bulk-read loop. Every route,
    // including a folded duplicate, owns its own 32-bit weight slot.
    if constexpr (WithWeights) {
        const int threads = gridDim.x * blockDim.x;
        const int total = tokens * topk;
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        for (; i + 7 * threads < total; i += 8 * threads)
            combine_detail::gather_route_weights<8>(
                output_sk, meta, dst, i, threads, nvs, meta_stride, weights_off, inv);
        for (; i + 3 * threads < total; i += 4 * threads)
            combine_detail::gather_route_weights<4>(
                output_sk, meta, dst, i, threads, nvs, meta_stride, weights_off, inv);
        for (; i < total; i += threads)
            combine_detail::gather_route_weights<1>(
                output_sk, meta, dst, i, threads, nvs, meta_stride, weights_off, inv);
    }

    if constexpr (grouped) {
        constexpr int W = H / 256;
        static_assert(W % GroupStripes == 0 && GroupStripes >= 2 && GroupStripes % 2 == 0);
        constexpr int num_groups = W / GroupStripes;
        using Index = std::conditional_t<(num_groups <= 64), int, long long>;
        const Index total_work = static_cast<Index>(tokens) * num_groups;

        __shared__ unsigned smem_rows[GroupStripes > 2 ? 16 : 1][GroupStripes > 2 ? 4 : 1];
        unsigned* my_rows = GroupStripes > 2 ? smem_rows[warp_in_blk] : nullptr;

        for (Index work = warp; work < total_work; work += warps) {
            const int s = __ppu_read_firstlane(static_cast<int>(work / num_groups));
            const int grp = __ppu_read_firstlane(static_cast<int>(work - static_cast<Index>(s) * num_groups));
            const int d = lane < topk ? dst[s * topk + lane] : -1;
            const int raw = d < 0 ? ~d : d;
            const unsigned peer = fast_owner(static_cast<unsigned>(raw), inv, static_cast<unsigned>(nvs));
            const unsigned live = __ppu_read_firstlane(__ballot_sync(0xffffffffu, d >= 0));
            const unsigned local = __ppu_read_firstlane(__ballot_sync(0xffffffffu, d >= 0 && static_cast<int>(peer) == rank));
            const unsigned phys = static_cast<unsigned>(raw) + peer * gap;
            auto* out_row = output + static_cast<long long>(s) * H;

            if constexpr (GroupStripes > 2) {
                const int base_c = grp * GroupStripes;
                if (local & (local - 1u)) {
                    // Custom plans may supply multiple local primaries per token.
                    const unsigned tagged = phys | (static_cast<unsigned>(static_cast<int>(peer) != rank) << 31);
                    combine_detail::PeerRows<H> rows{live, tagged};
                    for (int lc = 0; lc < GroupStripes; ++lc) {
                        const int col = (base_c + lc) * 256;
                        combine_detail::reduce_bulk<false, 4, 1>(out_row + col, hidden + col, rows);
                    }
                    continue;
                }

                const int local_pos = local ? __ppu_read_firstlane(__popc(live & (local - 1u))) : -1;
                const unsigned rmt_mask = live ^ local;
                const int n = __ppu_read_firstlane(__popc(rmt_mask));
                const unsigned local_phys = __ppu_read_firstlane(shuffle_lane(phys, (__ffs(local) - 1) & 31));
                const auto* local_ptr = hidden + static_cast<long long>(local ? local_phys : 0u) * H;

                if (n == 0) {
                    for (int lc = 0; lc < GroupStripes; ++lc) {
                        const int col = (base_c + lc) * 256;
                        combine_detail::Accumulator<4, 1> acc{};
                        if (local) {
                            uint4 v;
                            bulk_load(v, local_ptr + col);
                            acc.add(v);
                        }
                        acc.store(out_row + col);
                    }
                } else if (n <= 3) {
                    if ((rmt_mask >> lane) & 1u) {
                        const int r_idx = __popc(rmt_mask & ((1u << lane) - 1u));
                        my_rows[r_idx] = phys;
                    }
                    __syncwarp();
                    if (n == 1) {
                        combine_detail::reduce_small_n_db<H, 1, GroupStripes>(
                            out_row, hidden, my_rows, local_ptr, local_pos, base_c);
                    } else if (n == 2) {
                        combine_detail::reduce_small_n_db<H, 2, GroupStripes>(
                            out_row, hidden, my_rows, local_ptr, local_pos, base_c);
                    } else {
                        combine_detail::reduce_small_n_db<H, 3, GroupStripes>(
                            out_row, hidden, my_rows, local_ptr, local_pos, base_c);
                    }
                } else {
                    const unsigned tagged = phys | (static_cast<unsigned>(static_cast<int>(peer) != rank) << 31);
                    combine_detail::PeerRows<H> rows{rmt_mask, tagged};
                    constexpr int pairs = GroupStripes / 2;
                    for (int lp = 0; lp < pairs; ++lp) {
                        const int col = (base_c + lp * 2) * 256;
                        combine_detail::reduce_routes(out_row + col, hidden + col, rows, local_ptr + col, local_pos, n);
                    }
                }
            } else {
                const int col = __ppu_read_firstlane(grp * 512);
                const unsigned tagged = phys | (static_cast<unsigned>(static_cast<int>(peer) != rank) << 31);
                combine_detail::PeerRows<H> rows{live, tagged};
                if (local & (local - 1u)) {
                    combine_detail::reduce_bulk<false, 4, 2>(out_row + col, hidden + col, rows);
                } else {
                    const int local_pos = local ? __ppu_read_firstlane(__popc(live & (local - 1u))) : -1;
                    rows.live ^= local;
                    const int n = __ppu_read_firstlane(__popc(rows.live));
                    const unsigned local_phys = __ppu_read_firstlane(shuffle_lane(phys, (__ffs(local) - 1) & 31));
                    const auto* local_ptr = hidden + static_cast<long long>(local ? local_phys : 0u) * H;
                    combine_detail::reduce_routes(out_row + col, hidden + col, rows, local_ptr + col, local_pos, n);
                }
            }
        }
    } else {
        constexpr int windows = Windows::kCount;
        // tokens <= NvS < 2^24. Use 32-bit window arithmetic for common widths.
        using Index = std::conditional_t<(windows <= 64), int, long long>;
        const Index count = static_cast<Index>(tokens) * windows;
        for (Index work = warp; work < count; work += warps) {
            const int s = static_cast<int>(work / windows);
            const int window = static_cast<int>(work % windows);
            const int d = lane < topk ? dst[s * topk + lane] : -1;
            const int raw = d < 0 ? ~d : d;
            const unsigned peer = fast_owner(static_cast<unsigned>(raw), inv, static_cast<unsigned>(nvs));
            const unsigned live = __ballot_sync(0xffffffffu, d >= 0);
            const unsigned tagged = (static_cast<unsigned>(raw) + peer * gap)
                                  | (static_cast<unsigned>(static_cast<int>(peer) != rank) << 31);
            combine_detail::PeerRows<H> rows{live, tagged};
            auto* out = output + static_cast<long long>(s) * H;
            Windows::template reduce<false>(out, hidden, window, rows);
        }
    }
}

}  // namespace moonep
