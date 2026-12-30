#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep {
namespace dispatch_detail {

// The rank-local epoch occupies the first cache line. Give each bank's
// three counters separate 128 B lines so their remote atomics can overlap.
constexpr int kDispatchMetaCtrlSlots = 256;
constexpr int kCounterStride = 128 / sizeof(int);
__host__ __device__ constexpr int wt_cnt_slot(int bank) { return (1 + 3 * bank) * kCounterStride; }
__host__ __device__ constexpr int dd_grp_cnt_slot(int bank) { return wt_cnt_slot(bank) + kCounterStride; }
__host__ __device__ constexpr int dd_loff_cnt_slot(int bank) { return dd_grp_cnt_slot(bank) + kCounterStride; }
static_assert(dd_loff_cnt_slot(1) < kDispatchMetaCtrlSlots,
              "dispatch control slots exceed DISPATCH_META_CTRL_SLOTS");

// Weight reservations, padding and bulk transfers all use whole 512 B stripes.
constexpr int kWeightItemsPerStripe = 512 / sizeof(int2);
template <typename T>
__host__ __device__ constexpr T padded_weights(T count) {
    return (count + (kWeightItemsPerStripe - 1)) & -kWeightItemsPerStripe;
}

// Broadcast `N` consecutive 512 B stripes from the 128 B-aligned source row.
// Load each stripe once into registers via L2 and reuse it for all primary
// destinations in `loc_mask` and `rmt_mask`.
template <int N, int H>
__device__ __forceinline__ void broadcast_stripes(
        const unsigned short* src, unsigned short* hidden,
        unsigned rmt_mask, unsigned loc_mask, unsigned phys_lane,
        int first_stripe) {
    uint4 v[N];
    const int off0 = first_stripe * 256;
    #pragma unroll
    for (int i = 0; i < N; ++i)
        bulk_load_l2(v[i], src + off0 + i * 256);

    unsigned lm = loc_mask;
    #pragma unroll 1
    while (lm) {
        const int k = ctz_b32(lm);
        lm &= lm - 1u;
        const long long phys = static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k)));
        auto* dst_row = hidden + phys * H + off0;
        #pragma unroll
        for (int i = 0; i < N; ++i)
            bulk_store_local(dst_row + i * 256, v[i]);
    }

    unsigned m = rmt_mask;
    #pragma unroll 1
    while (m) {
        const int k = ctz_b32(m);
        m &= m - 1u;
        const long long phys = static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k)));
        auto* dst_row = hidden + phys * H + off0;
        #pragma unroll
        for (int i = 0; i < N; ++i)
            bulk_store_remote(dst_row + i * 256, v[i]);
    }
}

// Broadcast a full token row `src` directly to all primary destinations
// without peer bucketing or manual swizzling.
template <int H, long long ColStride, bool Bulk>
__device__ __forceinline__ void broadcast_row(
        const unsigned short* src, unsigned short* hidden,
        unsigned rmt_mask, unsigned loc_mask, unsigned phys_lane, int lane) {
    if (!(rmt_mask | loc_mask)) return;
    if constexpr (Bulk) {
        static_assert(H % 64 == 0 && ColStride == 1);
        constexpr int stripes = H / 256;
        constexpr int tail = H - stripes * 256;
        constexpr int full = stripes - stripes % 4;
        #pragma unroll 1
        for (int first = 0; first < full; first += 4)
            broadcast_stripes<4, H>(src, hidden, rmt_mask, loc_mask, phys_lane, first);
        constexpr int rem = stripes % 4;
        if constexpr (rem > 0)
            broadcast_stripes<rem, H>(src, hidden, rmt_mask, loc_mask, phys_lane, stripes - rem);

        int off = stripes * 256;
        if constexpr (tail >= 128) {
            const uint2 v2 = __ppu_global_ldcg_bulk_b32x2(src + off);
            unsigned lm = loc_mask;
            while (lm) {
                const int k = ctz_b32(lm);
                lm &= lm - 1u;
                auto* dst_row = hidden + static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k))) * H + off;
                __ppu_global_stwt_bulk_b32x2(dst_row, v2);
            }
            unsigned m = rmt_mask;
            while (m) {
                const int k = ctz_b32(m);
                m &= m - 1u;
                auto* dst_row = hidden + static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k))) * H + off;
                __ppu_remote_store_bulk_ncp_b32x2(dst_row, v2, 0);
            }
            off += 128;
        }
        if constexpr ((tail & 64) != 0) {
            const unsigned v1 = __ppu_global_ldcg_bulk_b32(src + off);
            unsigned lm = loc_mask;
            while (lm) {
                const int k = ctz_b32(lm);
                lm &= lm - 1u;
                auto* dst_row = hidden + static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k))) * H + off;
                __ppu_global_stwt_bulk_b32(dst_row, v1);
            }
            unsigned m = rmt_mask;
            while (m) {
                const int k = ctz_b32(m);
                m &= m - 1u;
                auto* dst_row = hidden + static_cast<long long>(read_uniform(shuffle_lane(phys_lane, k))) * H + off;
                __ppu_remote_store_bulk_ncp_b32(dst_row, v1, 0);
            }
        }
    } else {
        const unsigned all_mask = rmt_mask | loc_mask;
        // Even lanes without a tail column can supply a destination row.
        for (int col = 0; col < H; col += 32) {
            const int h = col + lane;
            const unsigned short val = h < H ? src[static_cast<long long>(h) * ColStride] : 0;
            unsigned m = all_mask;
            while (m) {
                const int k = ctz_b32(m);
                m &= m - 1u;
                const long long phys = read_uniform(shuffle_lane(phys_lane, k));
                if (h < H) hidden[phys * H + h] = val;
            }
        }
    }
}

// Pipelined 4x / 2x / 1x warp-strided 512B (128-int32) bulk copy loop.
template <typename LoadFn, typename StoreFn>
__device__ __forceinline__ void copy_512b_stripes(
        int chunks512, int warp_id, int num_warps, LoadFn load, StoreFn store) {
    if (chunks512 <= 0) return;
    int done = 0;
    if (chunks512 >= 4 * num_warps) {
        const int quads = chunks512 >> 2;
        #pragma unroll 1
        for (int q = warp_id; q < quads; q += num_warps) {
            const int base = q << 9;  // q * 4 * 128
            uint4 v0, v1, v2, v3;
            load(base, v0);
            load(base + 128, v1);
            load(base + 256, v2);
            load(base + 384, v3);
            store(base, v0);
            store(base + 128, v1);
            store(base + 256, v2);
            store(base + 384, v3);
        }
        done = quads << 2;
    } else if (chunks512 >= 2 * num_warps) {
        const int pairs = chunks512 >> 1;
        #pragma unroll 1
        for (int pr = warp_id; pr < pairs; pr += num_warps) {
            const int base = pr << 8;  // pr * 2 * 128
            uint4 v0, v1;
            load(base, v0);
            load(base + 128, v1);
            store(base, v0);
            store(base + 128, v1);
        }
        done = pairs << 1;
    }
    #pragma unroll 1
    for (int c = done + warp_id; c < chunks512; c += num_warps) {
        const int off = c << 7;
        uint4 v;
        load(off, v);
        store(off, v);
    }
}

// Remote L2-allocating 512 B store (.kp2) for peer metadata inbox pushes,
// matching bulk_load_l2 (.cg) in the post-barrier local unpack pass.
__device__ __forceinline__ void bulk_store_remote_l2(void* to, uint4 value) {
    __ppu_remote_store_bulk_volatile_b32x4(to, value, 0);
}

// Push `count` int32 values (128-int32 / 512B aligned) to a remote peer inbox.
__device__ __forceinline__ void copy_meta_512b(
        int* dst_int, const int* src_int, int count,
        int warp, int pack_warps) {
    copy_512b_stripes(
        count >> 7, warp, pack_warps,
        [&](int off, uint4& v) { bulk_load_l2(v, src_int + off); },
        [&](int off, const uint4& v) { bulk_store_remote_l2(dst_int + off, v); });
}

// Copy `count` int32 values from a staged metadata buffer to a peer (IsRemote)
// or local (!IsRemote) inbox, using 512B bulk stores across the aligned interior.
template <bool IsRemote>
__device__ __forceinline__ void copy_meta_ints(
        int* dst_int, const int* src_int, int count,
        int warp, int pack_warps, int lane) {
    if (count <= 0) return;
    const unsigned dst_mod = static_cast<unsigned>(
        (reinterpret_cast<uintptr_t>(dst_int) >> 2) & 31u);
    int lead = static_cast<int>((32u - dst_mod) & 31u);
    if (lead > count) lead = count;
    if (lead > 0 && warp == 0) {
        if (lane < lead) dst_int[lane] = src_int[lane];
    }
    const int after_lead = count - lead;
    if (after_lead <= 0) return;

    int* dst_a = dst_int + lead;
    const int* src_a = src_int + lead;
    const bool src_aligned = ((reinterpret_cast<uintptr_t>(src_a) & 127u) == 0u);
    const int chunks512 = after_lead >> 7;
    copy_512b_stripes(
        chunks512, warp, pack_warps,
        [&](int off, uint4& v) {
            const int* sp = src_a + off;
            if (src_aligned) {
                bulk_load_l2(v, sp);
            } else {
                v.x = static_cast<unsigned>(sp[lane]);
                v.y = static_cast<unsigned>(sp[32 + lane]);
                v.z = static_cast<unsigned>(sp[64 + lane]);
                v.w = static_cast<unsigned>(sp[96 + lane]);
            }
        },
        [&](int off, const uint4& v) {
            if constexpr (IsRemote) bulk_store_remote_l2(dst_a + off, v);
            else bulk_store_local(dst_a + off, v);
        });
    int rem = after_lead - (chunks512 << 7);
    if (rem > 0 && warp == pack_warps - 1) {
        int* dst_t = dst_a + (chunks512 << 7);
        const int* src_t = src_a + (chunks512 << 7);
        if constexpr (IsRemote) {
            for (int j = lane; j < rem; j += 32) dst_t[j] = src_t[j];
        } else {
            if (rem >= 64) {
                uint2 v2;
                if (src_aligned) v2 = __ppu_global_ldcg_bulk_b32x2(src_t);
                else { v2.x = static_cast<unsigned>(src_t[lane]); v2.y = static_cast<unsigned>(src_t[32 + lane]); }
                __ppu_global_stwt_bulk_b32x2(dst_t, v2);
                dst_t += 64; src_t += 64; rem -= 64;
            }
            if (rem >= 32) {
                unsigned v1 = src_aligned ? __ppu_global_ldcg_bulk_b32(src_t) : static_cast<unsigned>(src_t[lane]);
                __ppu_global_stwt_bulk_b32(dst_t, v1);
                dst_t += 32; src_t += 32; rem -= 32;
            }
            if (lane < rem) dst_t[lane] = src_t[lane];
        }
    }
}

template <int R, int WarpEntries, bool Enabled>
struct PeerBuckets {
    int wcnt[Enabled ? WarpEntries : 1];
    int off[Enabled ? R : 1];
    int tot[Enabled ? R : 1];
    int dst[Enabled ? R : 1];
};

template <bool IsRemote, typename Buckets>
__device__ __forceinline__ void copy_peer_dedup(
        int* peer_inbox, int nvs_align, int peer,
        const Buckets& grps, const int2* blk_grps,
        const Buckets& loffs, const int* blk_loffs,
        int warp, int pack_warps, int lane) {
    const int gcnt = read_uniform(grps.tot[peer]);
    if (gcnt > 0) {
        copy_meta_ints<IsRemote>(
            peer_inbox + static_cast<long long>(nvs_align) * 2
                + static_cast<long long>(read_uniform(grps.dst[peer])) * 2,
            reinterpret_cast<const int*>(blk_grps + read_uniform(grps.off[peer])),
            gcnt * 2, warp, pack_warps, lane);
    }
    const int lcnt = read_uniform(loffs.tot[peer]);
    if (lcnt > 0) {
        copy_meta_ints<IsRemote>(
            peer_inbox + static_cast<long long>(nvs_align) * 3
                + read_uniform(loffs.dst[peer]),
            blk_loffs + read_uniform(loffs.off[peer]),
            lcnt, warp, pack_warps, lane);
    }
}

// Vectorized 128-bit (int4 = 2 int2s) grid-wide inbox unpacker with 4x unrolling.
template <int Blocks, int Threads, typename EmitFn>
__device__ __forceinline__ void unpack_inbox_int2(
        const int2* inbox, int total, int block, int tid, EmitFn emit) {
    if (total <= 0) return;
    const int chunk = (((total + Blocks - 1) / Blocks) + 1) & ~1;
    const long long i0_ll = static_cast<long long>(block) * chunk;
    const int i0 = i0_ll < total ? static_cast<int>(i0_ll) : total;
    const int i1 = i0 + chunk < total ? i0 + chunk : total;
    const int pairs_begin = i0 >> 1;
    const int pairs_end = i1 >> 1;
    const int4* inbox4 = reinterpret_cast<const int4*>(inbox);

    int p = pairs_begin + tid;
    #pragma unroll 1
    for (; p + 3 * Threads < pairs_end; p += 4 * Threads) {
        const int4 v0 = ld_global_cg_v4_s32(inbox4 + p);
        const int4 v1 = ld_global_cg_v4_s32(inbox4 + p + Threads);
        const int4 v2 = ld_global_cg_v4_s32(inbox4 + p + 2 * Threads);
        const int4 v3 = ld_global_cg_v4_s32(inbox4 + p + 3 * Threads);
        emit(p * 2, v0.x, v0.y);
        emit(p * 2 + 1, v0.z, v0.w);
        emit((p + Threads) * 2, v1.x, v1.y);
        emit((p + Threads) * 2 + 1, v1.z, v1.w);
        emit((p + 2 * Threads) * 2, v2.x, v2.y);
        emit((p + 2 * Threads) * 2 + 1, v2.z, v2.w);
        emit((p + 3 * Threads) * 2, v3.x, v3.y);
        emit((p + 3 * Threads) * 2 + 1, v3.z, v3.w);
    }
    for (; p < pairs_end; p += Threads) {
        const int4 v = ld_global_cg_v4_s32(inbox4 + p);
        emit(p * 2, v.x, v.y);
        emit(p * 2 + 1, v.z, v.w);
    }
    if (i0 < i1 && (i1 & 1) != 0 && tid == 0) {
        const int2 tail = ld_global_cv_v2_s32(inbox + (i1 - 1));
        emit(i1 - 1, tail.x, tail.y);
    }
}

template <int H, int ZeroGroups, int Blocks, int ZeroWarps, bool WithWeights>
__device__ __forceinline__ void zero_fill(
        unsigned short* local_hid, int* local_meta, int weights_off,
        const int* ranges, int block, int zw, int lane) {
    constexpr int writers = Blocks * ZeroWarps;
    const int writer = __ppu_read_firstlane(block * ZeroWarps + zw);
    for (int g = 0; g < ZeroGroups; ++g) {
        const int n = ranges[2 * g + 1];
        if (!n) continue;
        const int begin = ranges[2 * g];
        auto* out = local_hid + static_cast<long long>(begin) * H;
        const long long elements = static_cast<long long>(n) * H;
        long long first = 0;
        if constexpr (H % 64 == 0) {
            const uint4 zeros = {};
            const long long stripes = elements / 256;
            #pragma unroll 4
            for (long long i = writer; i < stripes; i += writers)
                bulk_store_local(out + i * 256, zeros);
            first = stripes * 256;
        }
        if constexpr (H % 256 != 0) {
            for (long long i = first + writer * 32 + lane; i < elements; i += writers * 32)
                out[i] = 0;
        }
        if constexpr (WithWeights) {
            for (int j = writer * 32 + lane; j < n; j += writers * 32)
                local_meta[weights_off + begin + j] = 0;
        }
    }
}

}  // namespace dispatch_detail

// Broadcast hidden rows directly to primary destinations without staging
// per-peer lists or synchronizing between peers. Other warps stage route
// weights and deduplication metadata in double-buffered inboxes and clear
// local padding. Unpack the inboxes after grid and rank synchronization.
template <int H, int R, int S, int K, int ZeroGroups, int NvS,
          long long NvSPadded, long long MetaStride, int Blocks, int Threads,
          bool WithWeights, bool BuildDedupMap, long long HiddenRowStride,
          long long HiddenColStride, long long WeightRowStride,
          long long WeightColStride, bool Bulk>
__global__ void __launch_bounds__(Threads, 1)
dispatch_impl(
        const unsigned short* input, unsigned short* hidden, const int* weights,
        const int* dst, int* meta, const int* ranges, int* grid_bar,
        int* groups, int* loffs, int* counts,
        int rank, int weights_off, int barrier_off, int ctrl_off, int inbox_off,
        int nvs_align, int2* wt_items, int2* dd_grps, int* dd_loffs) {
    static_assert(K > 0 && K <= 32 && R > 0 && Threads % 32 == 0);
    static_assert(NvS < (1 << 25),
                  "packed_hdr packs (n_peers - 1) in bits [31:25] and loff in bits [24:0]");
    constexpr int warps = Threads / 32;
    constexpr long long extra = NvS - S * K;
    constexpr long long rmt_est = R > 1
        ? static_cast<long long>(S) * (K < R - 1 ? K : R - 1) : 1;
    constexpr bool heavy_pad = (R > 1 && warps >= 32 && extra > rmt_est);
    constexpr int s_per_blk = (S + Blocks - 1) / Blocks;
    constexpr bool StageWeights = WithWeights && (R > 1);
    constexpr bool StageDedup = BuildDedupMap && (K > 1);
    constexpr bool HasMetaStage = StageWeights || StageDedup;

    // Limit concurrent sends for wide rows in small groups to reduce
    // pressure on the write queue. Short rows need more warps to hide latency.
    constexpr bool intra_node_cap_tx = (R > 1 && R <= 8 && warps >= 32 && H >= 2048);
    constexpr int zero_warps = (R == 1) ? 0
        : (warps >= 32 ? ((intra_node_cap_tx || heavy_pad || H > 4096) ? 8 : 4) : 2);
    constexpr int meta_warps = HasMetaStage ? (warps >= 32 ? 8 : 4) : 0;
    constexpr int tx_warps = intra_node_cap_tx
        ? (warps - zero_warps - 8)
        : (warps - zero_warps - meta_warps);
    static_assert(tx_warps > 0 && tx_warps + meta_warps + zero_warps <= warps
                  && (R == 1 || zero_warps > 0));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = __ppu_read_firstlane(tid >> 5);
    const int lane = tid & 31;
    const int block = static_cast<int>(blockIdx.x);
    int* local_meta = meta + static_cast<long long>(rank) * MetaStride;
    const unsigned inv = 0xffffffffu / static_cast<unsigned>(NvS);
    const long long pad_gap = NvSPadded - NvS;

    int epoch = 0;
    int bank = 0;
    if constexpr (HasMetaStage) {
        epoch = read_uniform(ld_global_cv_s32(local_meta + ctrl_off));
        bank = epoch & 1;
    }

    if constexpr (BuildDedupMap && !StageDedup) {
        if (block == 0 && tid < 2) counts[tid] = 0;
    }

    constexpr int WStride = R + 1;
    constexpr int meta_entries = (meta_warps > 0 ? meta_warps : 1) * WStride;
    const int s_begin = block * s_per_blk < S ? block * s_per_blk : S;
    const int s_end = s_begin + s_per_blk < S ? s_begin + s_per_blk : S;
    constexpr long long blk_cap = static_cast<long long>(s_per_blk) * K;
    using dispatch_detail::kWeightItemsPerStripe;
    constexpr long long blk_wt_stride = dispatch_detail::padded_weights(
        blk_cap + static_cast<long long>(R) * kWeightItemsPerStripe);
    constexpr long long blk_dd_grp_cap = static_cast<long long>(s_per_blk) * (K / 2);

    int2* blk_wt_items = StageWeights ? (wt_items + static_cast<long long>(block) * blk_wt_stride) : nullptr;
    int2* blk_dd_grps = StageDedup ? (dd_grps + static_cast<long long>(block) * blk_dd_grp_cap) : nullptr;
    int* blk_dd_loffs = StageDedup ? (dd_loffs + static_cast<long long>(block) * blk_cap) : nullptr;

    __shared__ dispatch_detail::PeerBuckets<R, meta_entries, StageWeights> wt;
    __shared__ dispatch_detail::PeerBuckets<R, meta_entries, StageDedup> ddg;
    __shared__ dispatch_detail::PeerBuckets<R, meta_entries, StageDedup> ddl;
    __shared__ int smem_dd_l_delta[StageDedup ? R : 1];

    const long long bank_stride = static_cast<long long>(nvs_align) * 4;
    const long long bank_inbox_off = static_cast<long long>(inbox_off)
                                   + static_cast<long long>(bank) * bank_stride;

    if (warp < tx_warps) {
        // Role 1: Direct token-fanout hidden-row broadcast from t=0.
        const int gwarp = __ppu_read_firstlane(block * tx_warps + warp);
        constexpr int gwarps = Blocks * tx_warps;
        for (int s = gwarp; s < S; s += gwarps) {
            const int d = lane < K ? dst[s * K + lane] : -1;
            const unsigned live = __ppu_read_firstlane(__ballot_sync(0xffffffffu, d >= 0));
            if (!live) continue;
            const int owner = (d >= 0) ? static_cast<int>(fast_owner(static_cast<unsigned>(d), inv, static_cast<unsigned>(NvS))) : 0;
            const unsigned phys = (d >= 0) ? static_cast<unsigned>(d + static_cast<long long>(owner) * pad_gap) : 0u;
            const unsigned loc_mask = __ppu_read_firstlane(__ballot_sync(0xffffffffu, d >= 0 && owner == rank));
            const unsigned rmt_mask = live ^ loc_mask;
            dispatch_detail::broadcast_row<H, HiddenColStride, Bulk>(
                input + static_cast<long long>(s) * HiddenRowStride,
                hidden, rmt_mask, loc_mask, phys, lane);
        }
        if constexpr (R == 1 && WithWeights && !HasMetaStage) {
            for (int s = gwarp; s < S; s += gwarps) {
                if (lane < K) {
                    const int d = dst[s * K + lane];
                    const int raw = d < 0 ? ~d : d;
                    local_meta[weights_off + raw] = weights[static_cast<long long>(s) * WeightRowStride
                                                          + static_cast<long long>(lane) * WeightColStride];
                }
            }
        }
        if constexpr (R == 1) {
            dispatch_detail::zero_fill<H, ZeroGroups, Blocks, tx_warps, WithWeights>(
                hidden + static_cast<long long>(rank) * NvSPadded * H,
                local_meta, weights_off, ranges, block, warp, lane);
        }
    } else if (warp < tx_warps + meta_warps) {
        // Role 2: Concurrent metadata staging and bulk peer-inbox push.
        if constexpr (HasMetaStage) {
            const int mw = __ppu_read_firstlane(warp - tx_warps);
            const int mtid = mw * 32 + lane;
            constexpr int meta_threads = meta_warps * 32;
            constexpr int toks_per_warp = 32 / K;
            constexpr unsigned sub_mask_0 = (K == 32) ? 0xffffffffu : ((1u << K) - 1u);
            const int sub_id = lane / K;
            const int sub_lane = lane - sub_id * K;
            const bool valid_lane = (sub_id < toks_per_warp);
            const unsigned sub_mask = valid_lane ? (sub_mask_0 << (sub_id * K)) : 0u;
            const unsigned before_lane = (1u << lane) - 1u;
            const unsigned before_sub = valid_lane ? ((sub_mask & (0u - sub_mask)) - 1u) : 0u;
            const int step_toks = meta_warps * toks_per_warp;
            const int cn_toks = s_end - s_begin;
            const int cn_aligned = ((cn_toks + step_toks - 1) / step_toks) * step_toks;

            for (int p = lane; p < R; p += 32) {
                if constexpr (StageWeights) wt.wcnt[mw * WStride + p] = 0;
                if constexpr (StageDedup) {
                    ddg.wcnt[mw * WStride + p] = 0;
                    ddl.wcnt[mw * WStride + p] = 0;
                }
            }
            fast_warpsync();

            for (int base_t = mw * toks_per_warp; base_t < cn_aligned; base_t += step_toks) {
                const int s = s_begin + base_t + sub_id;
                const bool valid = valid_lane && s < s_end;
                const int d = valid ? dst[s * K + sub_lane] : -1;
                const int raw = d < 0 ? ~d : d;
                const int owner = valid ? static_cast<int>(fast_owner(static_cast<unsigned>(raw), inv, static_cast<unsigned>(NvS))) : -1;
                const unsigned owner_m = fast_match_any_b32(static_cast<unsigned>(owner));
                if constexpr (StageWeights) {
                    if (owner >= 0 && owner != rank && ctz_b32(owner_m) == lane)
                        wt.wcnt[mw * WStride + owner] += __popc(owner_m);
                }
                if constexpr (StageDedup) {
                    const unsigned peers = owner_m & sub_mask;
                    const int n_peers = __popc(peers);
                    const bool in_dup = (owner >= 0 && n_peers > 1);
                    const bool is_grp = in_dup && (ctz_b32(peers) == lane);
                    const bool is_loff = in_dup && (ctz_b32(peers) != lane);
                    const unsigned grp_m = owner_m & fast_ballot_sync(is_grp);
                    const unsigned loff_m = owner_m & fast_ballot_sync(is_loff);
                    if (is_grp && ctz_b32(grp_m) == lane) {
                        ddg.wcnt[mw * WStride + owner] += __popc(grp_m);
                        ddl.wcnt[mw * WStride + owner] += __popc(loff_m);
                    }
                } else {
                    // The next weight update for a peer may come from another lane.
                    // The dedup ballots already synchronize the warp above.
                    fast_warpsync();
                }
            }
            named_barrier_sync(9, meta_threads);

            auto scan_warps = [&](int* wcnt, int* tot, int p) {
                int acc = 0;
                for (int w = 0; w < meta_warps; ++w) {
                    const int c = wcnt[w * WStride + p];
                    wcnt[w * WStride + p] = acc;
                    acc += c;
                }
                tot[p] = acc;
            };
            for (int p = mtid; p < R; p += meta_threads) {
                if constexpr (StageWeights) scan_warps(wt.wcnt, wt.tot, p);
                if constexpr (StageDedup) {
                    scan_warps(ddg.wcnt, ddg.tot, p);
                    scan_warps(ddl.wcnt, ddl.tot, p);
                }
            }
            named_barrier_sync(9, meta_threads);

            if (mtid == 0) {
                if constexpr (StageWeights) {
                    int wrun = 0;
                    for (int p = 0; p < R; ++p) {
                        wt.off[p] = wrun;
                        wrun += dispatch_detail::padded_weights(wt.tot[p]);
                    }
                }
                if constexpr (StageDedup) {
                    int grun = 0, lrun = 0;
                    for (int p = 0; p < R; ++p) {
                        ddg.off[p] = grun; grun += ddg.tot[p];
                        ddl.off[p] = lrun; lrun += ddl.tot[p];
                    }
                }
            }
            named_barrier_sync(9, meta_threads);

            for (int t = mtid; t < 3 * R; t += meta_threads) {
                const int kind = t / R;
                const int p = t - kind * R;
                int* peer_meta = meta + static_cast<long long>(p) * MetaStride;
                if (kind == 0) {
                    if constexpr (StageWeights) {
                        const int wpad = dispatch_detail::padded_weights(wt.tot[p]);
                        wt.dst[p] = (p != rank && wpad > 0)
                            ? atom_add_relaxed_sys_s32(peer_meta + ctrl_off + dispatch_detail::wt_cnt_slot(bank), wpad)
                            : 0;
                    }
                } else if (kind == 1) {
                    if constexpr (StageDedup) {
                        const int gc = ddg.tot[p];
                        ddg.dst[p] = (gc > 0)
                            ? atom_add_relaxed_sys_s32(peer_meta + ctrl_off + dispatch_detail::dd_grp_cnt_slot(bank), gc)
                            : 0;
                    }
                } else {
                    if constexpr (StageDedup) {
                        const int lc = ddl.tot[p];
                        const int ldst = (lc > 0)
                            ? atom_add_relaxed_sys_s32(peer_meta + ctrl_off + dispatch_detail::dd_loff_cnt_slot(bank), lc)
                            : 0;
                        ddl.dst[p] = ldst;
                        smem_dd_l_delta[p] = ldst - ddl.off[p];
                    }
                }
            }
            for (int idx = mtid; idx < meta_warps * R; idx += meta_threads) {
                const int w = idx / R;
                const int p = idx - w * R;
                if constexpr (StageWeights) wt.wcnt[w * WStride + p] += wt.off[p];
                if constexpr (StageDedup) {
                    ddg.wcnt[w * WStride + p] += ddg.off[p];
                    ddl.wcnt[w * WStride + p] += ddl.off[p];
                }
            }
            if constexpr (StageWeights) {
                for (int idx = mtid; idx < R * kWeightItemsPerStripe; idx += meta_threads) {
                    const int p = idx / kWeightItemsPerStripe;
                    const int j = idx % kWeightItemsPerStripe;
                    const int wc = wt.tot[p];
                    const int wpad = dispatch_detail::padded_weights(wc);
                    if (wc + j < wpad) blk_wt_items[wt.off[p] + wc + j] = make_int2(-1, 0);
                }
            }
            named_barrier_sync(9, meta_threads);

            for (int base_t = mw * toks_per_warp; base_t < cn_aligned; base_t += step_toks) {
                const int s = s_begin + base_t + sub_id;
                const bool valid = valid_lane && s < s_end;
                const int d = valid ? dst[s * K + sub_lane] : -1;
                const int raw = d < 0 ? ~d : d;
                const int owner = valid ? static_cast<int>(fast_owner(static_cast<unsigned>(raw), inv, static_cast<unsigned>(NvS))) : -1;
                const int loff = (owner >= 0) ? (raw - owner * NvS) : 0;
                const unsigned primary_sub_mask = fast_ballot_sync(d >= 0) & sub_mask;
                int wt_bits = 0;
                if constexpr (WithWeights) {
                    if (owner >= 0) {
                        wt_bits = weights[static_cast<long long>(s) * WeightRowStride
                                        + static_cast<long long>(sub_lane) * WeightColStride];
                    }
                }
                fast_warpsync();
                const unsigned owner_m = fast_match_any_b32(static_cast<unsigned>(owner));
                const bool send_wt = StageWeights && (owner >= 0 && owner != rank);
                int wbase = 0;
                if constexpr (StageWeights) wbase = send_wt ? wt.wcnt[mw * WStride + owner] : 0;
                fast_warpsync();
                if constexpr (WithWeights) {
                    if (owner == rank) local_meta[weights_off + loff] = wt_bits;
                    if constexpr (StageWeights) {
                        if (send_wt) {
                            const int r_in_wm = __popc(owner_m & before_lane);
                            blk_wt_items[wbase + r_in_wm] = make_int2(loff, wt_bits);
                            if (r_in_wm == 0) wt.wcnt[mw * WStride + owner] = wbase + __popc(owner_m);
                        }
                    }
                }
                if constexpr (StageDedup) {
                    const unsigned peers = owner_m & sub_mask;
                    const int n_peers = __popc(peers);
                    const bool in_dup = (owner >= 0 && n_peers > 1);
                    const unsigned primary_mask = peers & primary_sub_mask;
                    const int primary_lane = in_dup
                        ? (primary_mask ? ctz_b32(primary_mask) : ctz_b32(peers))
                        : -1;
                    const bool is_dup_grp = in_dup && (lane == primary_lane);
                    const bool is_dup_loff = in_dup && (lane != primary_lane);
                    const unsigned grp_m = owner_m & fast_ballot_sync(is_dup_grp);
                    const unsigned loff_m = owner_m & fast_ballot_sync(is_dup_loff);
                    const int g_base = is_dup_grp ? ddg.wcnt[mw * WStride + owner] : 0;
                    const int l_base = in_dup ? ddl.wcnt[mw * WStride + owner] : 0;
                    fast_warpsync();
                    if (is_dup_grp) {
                        const int g_pos = g_base + __popc(grp_m & before_lane);
                        const int l_start = l_base + __popc(loff_m & before_sub);
                        const int dup_start_final = l_start + smem_dd_l_delta[owner];
                        const unsigned packed_hdr =
                            (static_cast<unsigned>(n_peers - 1) << 25) | static_cast<unsigned>(loff);
                        blk_dd_grps[g_pos] = make_int2(static_cast<int>(packed_hdr), dup_start_final);
                        if (ctz_b32(grp_m) == lane) {
                            ddg.wcnt[mw * WStride + owner] = g_base + __popc(grp_m);
                            ddl.wcnt[mw * WStride + owner] = l_base + __popc(loff_m);
                        }
                    } else if (is_dup_loff) {
                        const int l_pos = l_base + __popc(loff_m & before_lane);
                        blk_dd_loffs[l_pos] = loff;
                    }
                }
            }
            __threadfence();
            named_barrier_sync(9, meta_threads);

            if constexpr (R > 1) {
                auto push_peer = [&](int peer, int w_id, int n_w) {
                    int* peer_inbox = meta + static_cast<long long>(peer) * MetaStride + bank_inbox_off;
                    if constexpr (StageWeights) {
                        const int wcnt = read_uniform(wt.tot[peer]);
                        if (wcnt > 0) {
                            const int wpad = dispatch_detail::padded_weights(wcnt);
                            dispatch_detail::copy_meta_512b(
                                peer_inbox + static_cast<long long>(read_uniform(wt.dst[peer])) * 2,
                                reinterpret_cast<const int*>(blk_wt_items + read_uniform(wt.off[peer])),
                                wpad * 2, w_id, n_w);
                        }
                    }
                    if constexpr (StageDedup) {
                        dispatch_detail::copy_peer_dedup<true>(
                            peer_inbox, nvs_align, peer,
                            ddg, blk_dd_grps, ddl, blk_dd_loffs, w_id, n_w, lane);
                    }
                };
                if constexpr (R <= meta_warps) {
                    for (int peer = 0; peer < R; ++peer)
                        if (peer != rank) push_peer(peer, mw, meta_warps);
                } else {
                    for (int peer = mw; peer < R; peer += meta_warps)
                        if (peer != rank) push_peer(peer, 0, 1);
                }
            }
            if constexpr (StageDedup) {
                dispatch_detail::copy_peer_dedup<false>(
                    local_meta + bank_inbox_off, nvs_align, rank,
                    ddg, blk_dd_grps, ddl, blk_dd_loffs, mw, meta_warps, lane);
            }
        }
    } else if (warp < tx_warps + meta_warps + zero_warps) {
        if constexpr (zero_warps > 0) {
            // Role 3: Concurrent zero-fill of local segment padding.
            const int zw = warp - (tx_warps + meta_warps);
            dispatch_detail::zero_fill<H, ZeroGroups, Blocks, zero_warps, WithWeights>(
                hidden + static_cast<long long>(rank) * NvSPadded * H,
                local_meta, weights_off, ranges, block, zw, lane);
        }
    }

    __syncthreads();
    __threadfence_system();
    grid_sync(grid_bar, Blocks, tid);

    // Cross-rank publication barrier. Block 0 snapshots incoming metadata totals,
    // resets this bank's counters for the next reuse, and advances the epoch.
    int* cnt_scratch = reinterpret_cast<int*>(wt_items);
    if (block == 0) {
        int b0_epoch = epoch;
        int b0_bank = bank;
        if constexpr (!HasMetaStage && R > 1) {
            if (tid == 0) {
                b0_epoch = ld_global_cv_s32(local_meta + ctrl_off);
                b0_bank = b0_epoch & 1;
            }
        }
        rank_barrier(meta, MetaStride, barrier_off, rank, R, Threads, tid);
        if constexpr (R > 1 || StageDedup) {
            if (tid == 0) {
                if constexpr (R > 1) {
                    const int tot_wt = ld_global_cv_s32(
                        local_meta + ctrl_off + dispatch_detail::wt_cnt_slot(b0_bank));
                    cnt_scratch[0] = tot_wt;
                    if (tot_wt > 0) {
                        if constexpr (!HasMetaStage) cnt_scratch[1] = b0_bank;
                        st_release_sys_s32(
                            local_meta + ctrl_off + dispatch_detail::wt_cnt_slot(b0_bank), 0);
                    }
                }
                if constexpr (StageDedup) {
                    const int tot_grps = ld_global_cv_s32(
                        local_meta + ctrl_off + dispatch_detail::dd_grp_cnt_slot(b0_bank));
                    const int tot_loffs = ld_global_cv_s32(
                        local_meta + ctrl_off + dispatch_detail::dd_loff_cnt_slot(b0_bank));
                    cnt_scratch[1] = tot_grps;
                    cnt_scratch[2] = tot_loffs;
                    if (tot_grps > 0)
                        st_release_sys_s32(
                            local_meta + ctrl_off + dispatch_detail::dd_grp_cnt_slot(b0_bank), 0);
                    if (tot_loffs > 0)
                        st_release_sys_s32(
                            local_meta + ctrl_off + dispatch_detail::dd_loff_cnt_slot(b0_bank), 0);
                }
                local_meta[ctrl_off] = static_cast<int>(static_cast<unsigned>(b0_epoch) + 1u);
            }
        }
    }
    grid_sync(grid_bar, Blocks, tid);

    // Local unpack of incoming bulk-pushed peer weights.
    if constexpr (R > 1) {
        const int total_wt = read_uniform(ld_global_cg_s32(cnt_scratch + 0));
        if (total_wt > 0) {
            long long wt_inbox_off = bank_inbox_off;
            if constexpr (!HasMetaStage) {
                wt_inbox_off = static_cast<long long>(inbox_off)
                             + static_cast<long long>(read_uniform(ld_global_cg_s32(cnt_scratch + 1))) * bank_stride;
            }
            dispatch_detail::unpack_inbox_int2<Blocks, Threads>(
                reinterpret_cast<const int2*>(local_meta + wt_inbox_off),
                total_wt, block, tid,
                [&](int, int loff, int wt_bits) {
                    if (loff >= 0) local_meta[weights_off + loff] = wt_bits;
                });
        }
    }

    // Local unpack of incoming bulk-pushed dedup groups and duplicate loffs.
    if constexpr (StageDedup) {
        const int total_grps = read_uniform(ld_global_cg_s32(cnt_scratch + 1));
        const int total_loffs = read_uniform(ld_global_cg_s32(cnt_scratch + 2));
        if (block == 0 && tid == 0) {
            counts[0] = total_grps;
            counts[1] = total_loffs;
        }
        if (total_loffs > 0) {
            const int* inbox_dd_loffs = local_meta + bank_inbox_off
                                      + static_cast<long long>(nvs_align) * 3;
            const bool loffs_aligned128 = ((reinterpret_cast<uintptr_t>(loffs) & 127u) == 0u);
            if (loffs_aligned128) {
                const int chunks512 = total_loffs >> 7;
                constexpr int total_warps = Blocks * warps;
                const int gwarp = read_uniform(block * warps + warp);
                dispatch_detail::copy_512b_stripes(
                    chunks512, gwarp, total_warps,
                    [&](int off, uint4& v) { bulk_load_l2(v, inbox_dd_loffs + off); },
                    [&](int off, const uint4& v) { bulk_store_local(loffs + off, v); });
                const int tail_base = chunks512 << 7;
                if (block == 0) {
                    for (int i = tail_base + tid; i < total_loffs; i += Threads) {
                        loffs[i] = ld_global_cg_s32(inbox_dd_loffs + i);
                    }
                }
            } else {
                const int gid = block * Threads + tid;
                constexpr int nthreads = Blocks * Threads;
                for (int i = gid; i < total_loffs; i += nthreads) {
                    loffs[i] = ld_global_cg_s32(inbox_dd_loffs + i);
                }
            }
        }
        dispatch_detail::unpack_inbox_int2<Blocks, Threads>(
            reinterpret_cast<const int2*>(
                local_meta + bank_inbox_off + static_cast<long long>(nvs_align) * 2),
            total_grps, block, tid,
            [&](int g, int hdr, int start) {
                int* dst_g = groups + g * 3;
                dst_g[0] = hdr & 0x01ffffff;
                dst_g[1] = start;
                dst_g[2] = static_cast<int>(static_cast<unsigned>(hdr) >> 25);
            });
    }
}

}  // namespace moonep
