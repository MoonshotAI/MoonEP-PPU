#pragma once

#include <moonep/common/expert_transfer.cuh>
#include <moonep/common/oki_prefetch.cuh>
#include <lt_oki_device.cuh>

namespace moonep::oki {

static constexpr int kBatchEntries = kThreads;
static_assert(kMaxWorldSize <= 64, "each remote peer must fit in the QP's uint64_t mask");
static constexpr int kMaxFenceSlots = kMaxWorldSize * kMaxQPs; // 64 ranks * 8 QPs = 512 slots
static constexpr int kFenceGapU64 = 16;                        // 16 * 8B = 128B cache-line spacing
static_assert(static_cast<int64_t>(kMaxFenceSlots) * kFenceGapU64 * 2 == kFenceReserveInt32,
              "kFenceReserveInt32 must match 64 ranks x 8 QPs x 128B in int32s");
// Bound in-flight WQEs well below LT_OKI_QP_DEPTH (32768), safe even with 2x wrap padding.
static constexpr uint32_t kMaxWindowWqes = 8192u;
// Split larger projection ranges across multiple WQEs.
static constexpr uint64_t kMaxWqeBytes = 24ULL << 20;
static constexpr int kSbMaxEdges = kSbMaxExperts;
static_assert(kMaxWorldSize * 4 * 4 <= kSbMaxTasks,
              "ready-first relay queue fits all (w, ti) pairs: W==1 -> slots<=1024; W<=4 -> n_active_sb<4*R<=256 -> <1024");

struct OwnedEntry {
    int local_expert;
    int peer;
    int slot;
};

struct SbOwnTask {
    uint16_t local_expert;
    uint16_t edge_base;
    uint8_t fan;
};

struct SbRelayTask {
    uint16_t my_slot;
    uint16_t edge_base;
    uint8_t my_idx;
    uint8_t fan;
};

// Packed 16-bit relay task entry: bits 0..9 = ti, 10..12 = w, 13 = n_sig - 1, 14 = fan2_sub.
struct SbTaskEntry {
    uint16_t raw;

    __device__ __forceinline__ static SbTaskEntry pack(int ti, int w, uint32_t n_sig, uint32_t fan2_sub) {
        return {static_cast<uint16_t>(static_cast<uint32_t>(ti)
                                      | (static_cast<uint32_t>(w) << 10)
                                      | ((n_sig - 1u) << 13)
                                      | (fan2_sub << 14))};
    }
    __device__ __forceinline__ int ti() const { return static_cast<int>(raw & 0x3ffu); }
    __device__ __forceinline__ int w() const { return static_cast<int>((raw >> 10) & 7u); }
    __device__ __forceinline__ uint64_t target() const {
        return 4ULL * static_cast<uint64_t>(((raw >> 13) & 1u) + 1u);
    }
    __device__ __forceinline__ int fan2_sub() const { return static_cast<int>((raw >> 14) & 1u); }
};

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t proj_src_addr(const ProjectionDesc& d, int local_expert) {
    return d.src_ptr + static_cast<uint64_t>(local_expert) * static_cast<uint64_t>(d.row_bytes);
}

__device__ __forceinline__ uint64_t proj_dst_addr(const ProjectionDesc& d, int peer, int slot) {
    return d.dst_ptr
        + static_cast<uint64_t>(peer) * static_cast<uint64_t>(d.dst_rank_stride_bytes)
        + static_cast<uint64_t>(slot) * static_cast<uint64_t>(d.row_bytes);
}

__device__ __forceinline__ int64_t fence_off_bytes(int64_t base_off_bytes, int rank, int q) {
    static_assert((kMaxWorldSize - 1) * kMaxQPs + (kMaxQPs - 1) < kMaxFenceSlots,
                  "fence slot index must fit in kMaxFenceSlots");
    const int slot = (rank & 63) * kMaxQPs + (q & 7);
    return base_off_bytes + static_cast<int64_t>(slot * kFenceGapU64) * 8LL;
}

__device__ __forceinline__ void copy_local_row_sm(
    const char* src, char* dst, int64_t row_bytes, int worker_tid, int worker_threads) {
    const int64_t vecs = row_bytes >> 4; // uint4 = 16 B
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (int64_t i = worker_tid; i < vecs; i += worker_threads) {
        d[i] = s[i];
    }
}

// Compute 128B-aligned byte range [wb0, wb1) for relay `j` of `fan`, wave `w` of `W`,
// then split into Die-0 (half == 0) and Die-1 (half == 1) 128B-aligned subranges.
// Small projections (<= 384 KiB, e.g. quantized block scales) are assigned intact to
// a single relay `j == (p % fan)` on Wave 0 / `half == (p & 1)` to avoid scale
// fragmentation while keeping 512 KiB / 1 MiB weights split across both dies.
__device__ __forceinline__ void sb_half_range(
    int p, uint64_t rb, int j, int fan, int w, int W, int half, uint64_t& hb0, uint64_t& hb1) {
    if (rb <= kSmallProjBytes) {
        if (w == 0 && j == (p % fan) && half == (p & 1)) {
            hb0 = 0ULL;
            hb1 = rb;
        } else {
            hb0 = 0ULL;
            hb1 = 0ULL;
        }
        return;
    }
    const uint64_t units = rb >> 7;
    const uint64_t u0 = (units * static_cast<uint64_t>(j)) / static_cast<uint64_t>(fan);
    const uint64_t u1 = (units * static_cast<uint64_t>(j + 1)) / static_cast<uint64_t>(fan);
    const uint64_t su = u1 - u0;
    const uint64_t wu0 = u0 + (su * static_cast<uint64_t>(w)) / static_cast<uint64_t>(W);
    const uint64_t wu1 = u0 + (su * static_cast<uint64_t>(w + 1)) / static_cast<uint64_t>(W);
    const uint64_t w_units = wu1 - wu0;
    const uint64_t mid = wu0 + ((w_units + 1ULL) >> 1);
    if (half == 0) {
        hb0 = wu0 << 7;
        hb1 = mid << 7;
    } else {
        hb0 = mid << 7;
        hb1 = wu1 << 7;
    }
}

// Streaming per-QP WQE emitter shared by both direct-only pushes and
// multi-phase scatter-broadcast. Strictly owned by lane 0 of warp `q`.
struct OkiStreamQp {
    ltOkiQP_t qp;
    uint64_t seq;
    uint64_t final_peer_mask;
    int ring;
    uint32_t window_wqes;
    bool db_dirty;

    __device__ __forceinline__ static OkiStreamQp init(const KernelArgs& a, int q) {
        return {a.qps[q], a.seqs[q], 0ULL, ring_id(q), 0u, false};
    }

    __device__ __forceinline__ void drain_if_needed(uint32_t incoming) {
        if (window_wqes + incoming < kMaxWindowWqes) return;
        uint32_t one = 1u;
        uint32_t skip = 0;
        const uint32_t base = ltOkiReserveWqeSlots(qp, one, skip);
        const uint64_t wait_seq = seq + 1ULL;
        ltOkiQPWriteFenceWqe(qp, reinterpret_cast<uint64_t>(ltOkiQPGetCQ(qp)),
                             wait_seq, ring >= 8, true);
        ltOkiPostSend(qp, base, one);
        ltOkiRingDB(qp);
        ltOkiPollCQ(ltOkiQPGetCQ(qp), wait_seq);
        seq = wait_seq;
        window_wqes = 0;
        db_dirty = false;
    }

    __device__ __forceinline__ void ring_if_dirty() {
        if (db_dirty) {
            ltOkiRingDB(qp);
            db_dirty = false;
        }
    }

    __device__ __forceinline__ static uint32_t copy_wqes(uint64_t bytes) {
        return static_cast<uint32_t>((bytes + kMaxWqeBytes - 1) / kMaxWqeBytes);
    }

    __device__ __forceinline__ void write_copy_wqes(
        uint64_t src_base, uint64_t dst_base, uint64_t b0, uint64_t b1) {
        for (uint64_t off = b0; off < b1; off += kMaxWqeBytes) {
            const uint32_t seg = static_cast<uint32_t>(
                (off + kMaxWqeBytes <= b1) ? kMaxWqeBytes : (b1 - off));
            ltOkiQPWriteIcnDmaCopyWqe(qp, src_base + off, dst_base + off, seg, true);
        }
    }

    // Emit copies across all projections for one (src_slot -> dst_peer, dst_slot)
    // half-wave (or sub-half `sub` of `n_sub` when splitting across multiple QP
    // pairs for fan == 2 relay), optionally followed by an ICN fence.
    __device__ __forceinline__ void emit_sb_edge(
        const KernelArgs& a, bool src_is_pool, int src_idx, int dst_peer, int dst_slot,
        int relay_j, int fan, int w, int W, int half, uint64_t opt_fence_addr,
        int sub = 0, int n_sub = 1) {
        uint64_t hb0[kMaxProjections];
        uint64_t hb1[kMaxProjections];
        uint32_t data_wqes = 0;
        for (int p = 0; p < a.num_projs; ++p) {
            const uint64_t rb = static_cast<uint64_t>(a.projs[p].row_bytes);
            uint64_t r0, r1;
            sb_half_range(p, rb, relay_j, fan, w, W, half, r0, r1);
            if (n_sub > 1 && r0 < r1) {
                if (rb <= kSmallProjBytes) {
                    if (sub != 0) {
                        r0 = 0ULL;
                        r1 = 0ULL;
                    }
                } else {
                    const uint64_t units = (r1 - r0) >> 7;
                    const uint64_t s0 = r0 + (((units * static_cast<uint64_t>(sub)) / static_cast<uint64_t>(n_sub)) << 7);
                    const uint64_t s1 = r0 + (((units * static_cast<uint64_t>(sub + 1)) / static_cast<uint64_t>(n_sub)) << 7);
                    r0 = s0;
                    r1 = s1;
                }
            }
            hb0[p] = r0;
            hb1[p] = r1;
            if (r0 < r1) {
                const uint64_t len = r1 - r0;
                data_wqes += copy_wqes(len);
            }
        }
        if (data_wqes == 0) return;

        uint32_t total_wqes = data_wqes + (opt_fence_addr != 0ULL ? 1u : 0u);
        drain_if_needed(total_wqes);

        uint32_t skip = 0;
        const uint32_t base = ltOkiReserveWqeSlots(qp, total_wqes, skip);
        for (int p = 0; p < a.num_projs; ++p) {
            if (hb0[p] >= hb1[p]) continue;
            const ProjectionDesc& d = a.projs[p];
            const uint64_t src_base = src_is_pool
                ? proj_dst_addr(d, a.rank, src_idx)
                : proj_src_addr(d, src_idx);
            const uint64_t dst_base = proj_dst_addr(d, dst_peer, dst_slot);
            write_copy_wqes(src_base, dst_base, hb0[p], hb1[p]);
        }
        if (opt_fence_addr != 0ULL) {
            // The relay protocol expects the ICN fence to atomically add 4 to
            // *(uint64_t*)opt_fence_addr after all prior ICN DMA writes on this QP
            // reach the destination's memory domain.
            ltOkiQPWriteIcnFenceWqe(qp, opt_fence_addr, seq + 1ULL, false);
        }
        ltOkiPostSend(qp, base, total_wqes);
        window_wqes += total_wqes;
        final_peer_mask |= (1ULL << dst_peer);
        db_dirty = true;
    }

    __device__ __forceinline__ void emit_direct_range(
        uint64_t src_base, uint64_t dst_base, uint64_t b0, uint64_t b1, int dst_peer) {
        if (b0 >= b1) return;
        const uint64_t len = b1 - b0;
        uint32_t n_wqes = copy_wqes(len);
        drain_if_needed(n_wqes);
        uint32_t skip = 0;
        const uint32_t base = ltOkiReserveWqeSlots(qp, n_wqes, skip);
        write_copy_wqes(src_base, dst_base, b0, b1);
        ltOkiPostSend(qp, base, n_wqes);
        window_wqes += n_wqes;
        final_peer_mask |= (1ULL << dst_peer);
        db_dirty = true;
    }

    // Reserve the entire direct batch at once when it fits. A direct-only
    // batch also includes the remote and completion fences in the same post.
    template <bool FuseFinalize = false>
    __device__ __forceinline__ void emit_direct_batch(
        const KernelArgs& a, const OwnedEntry* entries, int n_remote, int dq, int dir_nq,
        const char* meta_bytes = nullptr, int64_t meta_stride_bytes = 0, int64_t my_fence_off_bytes = 0) {
        // Count and emit the same intervals. Keep small projections whole.
        // Only the tail of a large equal-size run is split among all QPs.
        auto for_each_range = [&](auto visit) {
            for (int p = 0; p < a.num_projs; ) {
                const uint64_t bytes = a.projs[p].row_bytes;
                int end = p + 1;
                while (end < a.num_projs && static_cast<uint64_t>(a.projs[end].row_bytes) == bytes) ++end;
                const int projs = end - p;
                const int items = n_remote * projs;
                const int whole = bytes <= kSmallProjBytes ? items : items / dir_nq * dir_nq;
                if (dq < whole) visit(p, projs, dq, whole, dir_nq, 0ULL, bytes);
                if (whole < items) {
                    const uint64_t units = bytes >> 7;
                    const uint64_t b0 = (units * dq / dir_nq) << 7;
                    const uint64_t b1 = (units * (dq + 1) / dir_nq) << 7;
                    if (b0 < b1) visit(p, projs, whole, items, 1, b0, b1);
                }
                p = end;
            }
        };

        uint32_t data_wqes = 0u;
        uint64_t peer_mask = 0ULL;
        for_each_range([&](int, int projs, int first, int end, int step, uint64_t b0, uint64_t b1) {
            const uint32_t count = (end - 1 - first) / step + 1;
            data_wqes += count * copy_wqes(b1 - b0);
            if constexpr (FuseFinalize) {
                for (int i = first; i < end; i += step)
                    peer_mask |= 1ULL << entries[i / projs].peer;
            }
        });
        if (data_wqes == 0u) return;

        uint32_t total_wqes = FuseFinalize
            ? (data_wqes + static_cast<uint32_t>(__popcll(peer_mask)) + 1u)
            : data_wqes;
        const bool single_post = FuseFinalize
            ? (window_wqes == 0u && total_wqes < kMaxWindowWqes)
            : (data_wqes < kMaxWindowWqes);
        uint32_t base = 0u;
        if (single_post) {
            if constexpr (!FuseFinalize) drain_if_needed(data_wqes);
            uint32_t skip = 0u;
            base = ltOkiReserveWqeSlots(qp, total_wqes, skip);
        }

        for_each_range([&](int p, int projs, int first, int end, int step, uint64_t b0, uint64_t b1) {
            for (int i = first; i < end; i += step) {
                const int idx = i / projs;
                const OwnedEntry& e = entries[idx];
                const ProjectionDesc& d = a.projs[p + (i - idx * projs)];
                const uint64_t src = proj_src_addr(d, e.local_expert);
                const uint64_t dst = proj_dst_addr(d, e.peer, e.slot);
                if (single_post) {
                    write_copy_wqes(src, dst, b0, b1);
                    if constexpr (!FuseFinalize) final_peer_mask |= 1ULL << e.peer;
                } else {
                    emit_direct_range(src, dst, b0, b1, e.peer);
                }
            }
        });

        if constexpr (FuseFinalize) {
            if (single_post) {
                post_and_poll(base, total_wqes, peer_mask, meta_bytes, meta_stride_bytes, my_fence_off_bytes);
            } else {
                finalize_and_poll(meta_bytes, meta_stride_bytes, my_fence_off_bytes);
            }
        } else if (single_post) {
            // Reserve adds the SDK trailer and any wrap padding to total_wqes.
            ltOkiPostSend(qp, base, total_wqes);
            window_wqes += total_wqes;
            db_dirty = true;
        }
    }

    __device__ __forceinline__ void finalize_and_poll(
        const char* meta_bytes, int64_t meta_stride_bytes, int64_t my_fence_off_bytes) {
        if (!final_peer_mask) return;
        const uint32_t n_rfence = static_cast<uint32_t>(__popcll(final_peer_mask));
        uint32_t total = n_rfence + 1u;
        drain_if_needed(total);
        uint32_t skip = 0;
        const uint32_t base = ltOkiReserveWqeSlots(qp, total, skip);
        post_and_poll(base, total, final_peer_mask, meta_bytes, meta_stride_bytes, my_fence_off_bytes);
    }

    __device__ __forceinline__ void post_and_poll(
        uint32_t base, uint32_t total, uint64_t peers,
        const char* meta_bytes, int64_t meta_stride_bytes, int64_t my_fence_off_bytes) {
        const uint64_t wait_seq = seq + 1ULL;
        while (peers) {
            const int target_peer = __ffsll(peers) - 1;
            peers &= peers - 1ULL;
            const uint64_t rf_addr = reinterpret_cast<uint64_t>(
                meta_bytes + static_cast<int64_t>(target_peer) * meta_stride_bytes
                + my_fence_off_bytes);
            ltOkiQPWriteIcnFenceWqe(qp, rf_addr, wait_seq, false);
        }
        ltOkiQPWriteFenceWqe(qp, reinterpret_cast<uint64_t>(ltOkiQPGetCQ(qp)),
                             wait_seq, ring >= 8, true);
        ltOkiPostSend(qp, base, total);
        ltOkiRingDB(qp);
        ltOkiPollCQ(ltOkiQPGetCQ(qp), wait_seq);
        seq = wait_seq;
        window_wqes = 0;
        final_peer_mask = 0ULL;
        db_dirty = false;
    }
};

// Compact up to kBatchEntries owned direct remote entries in peer-rotated order
// (`rank+1 .. rank+world_size-1`). Shared by direct-only (FilterSb=false) and
// hybrid SB (FilterSb=true) paths.
template <bool FilterSb>
__device__ __forceinline__ int collect_direct_remote_batch(
    const KernelArgs& a, int first_id, int last_id, const uint32_t* s_sb_elig_bits,
    int& cell_base, int total_remote_cells, int tid, int warp, int lane,
    unsigned (&s_warp_counts)[kThreads / 32], OwnedEntry* s_remote) {
    int n_remote = 0;
    while (cell_base < total_remote_cells) {
        const int cell = cell_base + tid;
        int peer = -1;
        int slot = -1;
        int id = -1;
        bool owned = false;
        if (cell < total_remote_cells) {
            const int step = cell / a.slots;
            slot = cell - step * a.slots;
            peer = a.rank + 1 + step;
            if (peer >= a.world_size) peer -= a.world_size;
            id = a.plan[peer * a.slots + slot];
            if (id >= first_id && id < last_id) {
                if constexpr (FilterSb) {
                    owned = (((s_sb_elig_bits[id >> 5] >> (id & 31)) & 1u) == 0u);
                } else {
                    owned = true;
                }
            }
        }

        int pos_in_tile;
        const int tile_count = block_ballot_scan(owned, warp, lane, s_warp_counts, pos_in_tile);
        if (n_remote + tile_count > kBatchEntries) break;

        if (owned) {
            s_remote[n_remote + pos_in_tile] = {id - first_id, peer, slot};
        }
        n_remote += tile_count;
        cell_base += kBatchEntries;
        __syncthreads();
    }
    return n_remote;
}

// Single-CTA (1 CU, 512 threads) fused OKI ICN DMA prefetch kernel supporting:
//   1. Local self-copies (`peer == rank`): SM vectorized copy.
//   2. Direct remote pushes (`fan == 1 || two_stage[e] == 0`): fused multi-QP OKI push.
//   3. Two-stage scatter-broadcast (`fan >= 2 && two_stage[e] == 1`):
//      deterministic ascending-e classification -> peer-rotated owner scatter ->
//      non-blocking ready-first local SB_FLAG poll -> staggered cyclic relay broadcast
//      across all 8 OKI QPs (4 Die-0 / Die-1 pairs).
extern "C" __global__ void oki_prefetch_kernel(KernelArgs a) {
    constexpr int Warps = kThreads / 32;
    const int tid = threadIdx.x;
    const int warp = read_uniform(tid >> 5);
    const int lane = tid & 31;
    const unsigned before = (1u << lane) - 1u;

    // Phase-disjoint batch scratch (6 KiB): pre-barrier SB saved-bytes gate vs
    // post-barrier local/direct OwnedEntry batches.
    __shared__ union {
        OwnedEntry entries[kBatchEntries];
        struct {
            int dir_tx[kMaxWorldSize];
            int sb_tx[kMaxWorldSize];
            int rx[kMaxWorldSize];
        } gate;
    } s_batch;
    __shared__ unsigned s_warp_counts[Warps];
    __shared__ int s_n_local;

    // Permanent scatter-broadcast tables (~24.5 KiB).
    __shared__ int s_n_sb_own;
    __shared__ int s_n_sb_relay;
    __shared__ uint32_t s_sb_elig_bits[kSbMaxExperts / 32];
    __shared__ SbOwnTask s_sb_own[kSbMaxTasks];
    __shared__ SbRelayTask s_sb_relay[kSbMaxTasks];
    __shared__ uint8_t s_sb_edge_peer[kSbMaxEdges];
    __shared__ uint16_t s_sb_edge_slot[kSbMaxEdges];
    // Classification finishes before the relay queues reuse this storage.
    __shared__ union {
        struct {
            uint16_t active_sb_e[kSbMaxExperts];
            TransferCells<kSbMaxExperts> cells;
            uint32_t act_meta[kSbMaxExperts];
        } cls;
        SbTaskEntry q_tasks[kMaxQPs][kSbMaxTasks];
    } s_sb_scratch;
    // Per-QP streaming state persisted across Step 2B phases.
    __shared__ OkiStreamQp s_qp[kMaxQPs];

    const int E = a.world_size * a.slots;
    const int first_id = a.rank * a.slots;
    const int last_id = first_id + a.local_count;
    const int64_t fence_base_off_bytes = (a.meta_stride_int32 - kFenceReserveInt32) * 4LL;
    const int64_t meta_stride_bytes = a.meta_stride_int32 * 4LL;
    const char* meta_bytes = reinterpret_cast<const char*>(a.meta_buf);

    int64_t total_proj_bytes = 0;
    int64_t max_proj_bytes = 0;
    for (int p = 0; p < a.num_projs; ++p) {
        total_proj_bytes += a.projs[p].row_bytes;
        if (a.projs[p].row_bytes > max_proj_bytes) max_proj_bytes = a.projs[p].row_bytes;
    }

    // Classify single-batch candidates before the entry barrier. A peer that
    // had to split projections will veto SB for the whole group there.
    const bool sb_supported = (a.two_stage != nullptr && a.world_size >= 3 &&
                               E <= kSbMaxExperts && a.slots <= kSbMaxTasks &&
                               a.sb_flag_slots_int32 >= 2 * a.slots &&
                               a.first_batch && a.last_batch);
    int n_active_sb = 0;
    int W = 1;
    int64_t sb_flag_stride_u64 = 1;
    bool has_sb = false;
    if (sb_supported) {
        int local_cnt = 0;
        for (int e = tid; e < E; e += kThreads) {
            if (a.two_stage[e] != 0) ++local_cnt;
        }
        unsigned total_act_sb;
        block_warp_prefix(static_cast<unsigned>(warp_redux_add_s32(local_cnt)),
                          warp, lane, s_warp_counts, total_act_sb);
        n_active_sb = static_cast<int>(total_act_sb);

        if (n_active_sb > 0) {
            // Large weights benefit from overlapping scatter and relay waves.
            // Dense plans already overlap work across experts.
            if (n_active_sb >= a.world_size * 4) {
                W = 1;
            } else if (total_proj_bytes >= (96LL << 20) ||
                       ((n_active_sb <= 2 || n_active_sb * 4 <= a.world_size) && total_proj_bytes >= (48LL << 20))) {
                W = 4;
            } else if (total_proj_bytes >= (24LL << 20)) {
                W = 2;
            } else {
                W = 1;
            }
            const int64_t max_u64 = static_cast<int64_t>(a.sb_flag_slots_int32) >> 1;
            while (W > 1 && static_cast<int64_t>(a.slots) * W > max_u64) W >>= 1;
            sb_flag_stride_u64 = (static_cast<int64_t>(a.slots) * W * 16LL <= max_u64) ? 16LL : 1LL;

            // Step 2B.0: Compact active two_stage experts and valid plan[] cells into SMEM
            // once, classify across all 16 warps, and compute exact per-rank direct vs SB
            // bottleneck volumes (fixed-point 256 units/expert) deterministically from
            // (plan, two_stage) so every rank computes the identical has_sb gate.
            if (tid < kSbMaxExperts / 32) s_sb_elig_bits[tid] = 0u;
            if (tid < a.world_size) {
                s_batch.gate.dir_tx[tid] = 0;
                s_batch.gate.sb_tx[tid] = 0;
                s_batch.gate.rx[tid] = 0;
            }
            __syncthreads();

            // Fused 0..E compaction (16-bit packed dual prefix in a single s_warp_counts pass).
            // Barrier before the next chunk prevents clobbering s_warp_counts; on the final
            // chunk it publishes the active experts and compacted cells to the classifier.
            auto& cells = s_sb_scratch.cls.cells;
            int n_act = 0, n_valid = 0;
            for (int base = 0; base < E; base += kThreads) {
                const int i = base + tid;
                const bool hit_act = (i < E && a.two_stage[i] != 0);
                const int pe = (i < E) ? a.plan[i] : -1;
                const bool hit_val = (pe >= 0 && pe < E);
                const unsigned m_act = __ballot_sync(0xffffffffu, hit_act);
                const unsigned m_val = __ballot_sync(0xffffffffu, hit_val);
                unsigned packed_tot;
                const unsigned packed_off = block_warp_prefix(
                    static_cast<unsigned>(__popc(m_act)) | (static_cast<unsigned>(__popc(m_val)) << 16),
                    warp, lane, s_warp_counts, packed_tot);
                if (hit_act) {
                    const int pos = n_act + static_cast<int>(packed_off & 0xffffu) + __popc(m_act & before);
                    s_sb_scratch.cls.active_sb_e[pos] = static_cast<uint16_t>(i);
                }
                if (hit_val) {
                    const int pos = n_valid + static_cast<int>(packed_off >> 16) + __popc(m_val & before);
                    cells.cell[pos] = static_cast<uint16_t>(i);
                    cells.expert[pos] = static_cast<uint16_t>(pe);
                }
                n_act += static_cast<int>(packed_tot & 0xffffu);
                n_valid += static_cast<int>(packed_tot >> 16);
                __syncthreads();
            }

            for (int idx = warp; idx < n_act; idx += Warps) {
                const int e = read_uniform(static_cast<int>(s_sb_scratch.cls.active_sb_e[idx]));
                const int owner = e / a.slots;
                const int loc = e - owner * a.slots;

                const auto peers = cells.classify<false>(e, owner, a.slots, a.rank, lane, n_valid);
                const int fan = peers.fan;
                if (!fan) {
                    if (lane == 0) s_sb_scratch.cls.act_meta[idx] = 0u;
                    continue;
                }

                if (lane == 0) {
                    atomicOr_block(&s_sb_elig_bits[e >> 5], 1u << (e & 31));
                    atomicAdd_block(&s_batch.gate.sb_tx[owner], 256);
                }
                const int relay_tx = (256 * (fan - 1) + (fan >> 1)) / fan;
                if (lane < a.world_size && ((peers.mask >> lane) & 1ULL)) {
                    atomicAdd_block(&s_batch.gate.sb_tx[lane], relay_tx);
                }
                if (lane + 32 < a.world_size && ((peers.mask >> (lane + 32)) & 1ULL)) {
                    atomicAdd_block(&s_batch.gate.sb_tx[lane + 32], relay_tx);
                }

                const bool i_am_owner = (owner == a.rank && loc < a.local_count);
                if (lane == 0) {
                    s_sb_scratch.cls.act_meta[idx] = (i_am_owner || peers.my_slot >= 0) ? peers.pack(a.rank) : 0u;
                }
            }
            __syncthreads();

            for (int k = tid; k < n_valid; k += kThreads) {
                const int cell = static_cast<int>(cells.cell[k]);
                const int e = static_cast<int>(cells.expert[k]);
                const int owner = e / a.slots;
                const int peer = cell / a.slots;
                if (peer != owner) {
                    atomicAdd_block(&s_batch.gate.dir_tx[owner], 256);
                    atomicAdd_block(&s_batch.gate.rx[peer], 256);
                    if (((s_sb_elig_bits[e >> 5] >> (e & 31)) & 1u) == 0u) {
                        atomicAdd_block(&s_batch.gate.sb_tx[owner], 256);
                    }
                }
            }
            __syncthreads();

            int my_dir = 0, my_sb = 0;
            if (lane < a.world_size) {
                const int rx = s_batch.gate.rx[lane];
                const int dt = s_batch.gate.dir_tx[lane];
                const int st = s_batch.gate.sb_tx[lane];
                my_dir = (dt > rx) ? dt : rx;
                my_sb = (st > rx) ? st : rx;
            }
            if (lane + 32 < a.world_size) {
                const int rx = s_batch.gate.rx[lane + 32];
                const int dt = s_batch.gate.dir_tx[lane + 32];
                const int st = s_batch.gate.sb_tx[lane + 32];
                const int d = (dt > rx) ? dt : rx;
                const int s = (st > rx) ? st : rx;
                if (d > my_dir) my_dir = d;
                if (s > my_sb) my_sb = s;
            }
            const int v_dir_max_256 = warp_redux_max_s32(my_dir);
            const int v_sb_max_256 = warp_redux_max_s32(my_sb);
            const int64_t delta_256 = static_cast<int64_t>(v_dir_max_256) - static_cast<int64_t>(v_sb_max_256);
            const int64_t saved_bytes = (delta_256 > 0LL)
                ? ((delta_256 * total_proj_bytes) >> 8)
                : 0LL;
            has_sb = saved_bytes >= sb_min_saved_bytes(a.world_size, a.num_projs);

            if (has_sb) {
                // Emit s_sb_own / s_sb_relay in deterministic ascending `e` order with
                // sequential edge_base offsets (owner and relay are mutually exclusive
                // since peer != owner, so every active expert maps to exactly one task).
                if (tid == 0) {
                    int n_own = 0, n_rel = 0, n_edges = 0;
                    for (int idx = 0; idx < n_act; ++idx) {
                        const uint32_t meta = s_sb_scratch.cls.act_meta[idx];
                        const int fan = static_cast<int>(meta & 0xffu);
                        if (fan == 0) continue;
                        const int e = static_cast<int>(s_sb_scratch.cls.active_sb_e[idx]);
                        const int owner = e / a.slots;
                        const int loc = e - owner * a.slots;
                        const uint16_t ebase = static_cast<uint16_t>(n_edges);
                        n_edges += fan;
                        if (owner == a.rank && loc < a.local_count) {
                            s_sb_own[n_own++] = {static_cast<uint16_t>(loc), ebase, static_cast<uint8_t>(fan)};
                        } else {
                            const int my_slot = static_cast<int>(meta >> 16) - 1;
                            const int my_idx = static_cast<int>((meta >> 8) & 0xffu);
                            s_sb_relay[n_rel++] = {static_cast<uint16_t>(my_slot), ebase,
                                                   static_cast<uint8_t>(my_idx), static_cast<uint8_t>(fan)};
                        }
                    }
                    s_n_sb_own = n_own;
                    s_n_sb_relay = n_rel;
                }
                __syncthreads();

                // Defer CSR (peer, slot) scatter until has_sb is confirmed so direct fallback pays 0 CSR cost.
                const int n_own = read_uniform(s_n_sb_own);
                const int n_tasks = n_own + read_uniform(s_n_sb_relay);
                for (int ti = warp; ti < n_tasks; ti += Warps) {
                    const bool is_own = (ti < n_own);
                    const int e = is_own
                        ? (first_id + static_cast<int>(s_sb_own[ti].local_expert))
                        : read_uniform(a.plan[first_id + static_cast<int>(s_sb_relay[ti - n_own].my_slot)]);
                    const int edge_base = is_own
                        ? static_cast<int>(s_sb_own[ti].edge_base)
                        : static_cast<int>(s_sb_relay[ti - n_own].edge_base);
                    const int owner = e / a.slots;

                    uint64_t lmask = 0ULL;
                    for (int k = lane; k < n_valid; k += 32) {
                        if (static_cast<int>(cells.expert[k]) == e) {
                            const int peer = static_cast<int>(cells.cell[k]) / a.slots;
                            if (peer != owner) lmask |= (1ULL << peer);
                        }
                    }
                    const uint64_t peer_mask =
                        static_cast<uint64_t>(warp_redux_or_b32(static_cast<unsigned>(lmask)))
                        | (static_cast<uint64_t>(warp_redux_or_b32(static_cast<unsigned>(lmask >> 32))) << 32);

                    cells.scatter(e, owner, a.slots, lane, n_valid, peer_mask,
                                  s_sb_edge_peer + edge_base, s_sb_edge_slot + edge_base);
                }
            }
        }
    }

    // Zero our local SB_PREFETCH_FLAG_OFF slots BEFORE the entry rank_barrier so every
    // peer's OKI ICN fence starts cleanly from 0 with zero cross-call drift.
    if (a.first_batch) {
        if (has_sb) {
            uint64_t* local_flags = reinterpret_cast<uint64_t*>(
                a.meta_buf + static_cast<int64_t>(a.rank) * a.meta_stride_int32 + a.sb_flag_off_int32);
            const int64_t n_flags = static_cast<int64_t>(a.slots) * W;
            for (int64_t i = tid; i < n_flags; i += kThreads) {
                local_flags[i * sb_flag_stride_u64] = 0ULL;
            }
            __threadfence_system();
            __syncthreads();
        }
        // All ranks enter exactly once, including idle and multi-batch ranks.
        // Later batches cannot relay and always use the direct path.
        has_sb = rank_barrier<true, true>(a.meta_buf, a.meta_stride_int32, a.barrier_off_int32,
                                          a.rank, a.world_size, kThreads, tid, has_sb);
    }

    // 1. Local self-copy entries (`peer == a.rank`).
    for (int slot_base = 0; slot_base < a.slots; slot_base += kBatchEntries) {
        if (tid == 0) s_n_local = 0;
        __syncthreads();
        const int slot = slot_base + tid;
        int id = -1;
        bool is_local = false;
        if (slot < a.slots) {
            id = a.plan[a.rank * a.slots + slot];
            is_local = (id >= first_id && id < last_id);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, is_local);
        int base_idx = 0;
        if (lane == 0 && mask != 0u) {
            base_idx = atomicAdd_block(&s_n_local, __popc(mask));
        }
        base_idx = read_uniform(__shfl_sync(0xffffffffu, base_idx, 0));
        if (is_local) {
            const int pos = base_idx + __popc(mask & before);
            s_batch.entries[pos] = {id - first_id, a.rank, slot};
        }
        __syncthreads();
        const int n_local = read_uniform(s_n_local);
        if (n_local > 0) {
            for (int i = 0; i < n_local; ++i) {
                const OwnedEntry e = s_batch.entries[i];
                for (int p = 0; p < a.num_projs; ++p) {
                    const ProjectionDesc& d = a.projs[p];
                    copy_local_row_sm(reinterpret_cast<const char*>(proj_src_addr(d, e.local_expert)),
                                      reinterpret_cast<char*>(proj_dst_addr(d, a.rank, e.slot)),
                                      d.row_bytes, tid, kThreads);
                }
            }
        }
        if (n_local > 0 || slot_base + kBatchEntries < a.slots) {
            __syncthreads();
        }
    }

    // 2A. Fast direct-only path when no two-stage experts are active (or SB gate fell back).
    if (!has_sb) {
        const int total_remote_cells = (a.world_size - 1) * a.slots;
        int cell_base = 0;
        while (cell_base < total_remote_cells) {
            const int n_remote = collect_direct_remote_batch<false>(
                a, first_id, last_id, nullptr, cell_base, total_remote_cells,
                tid, warp, lane, s_warp_counts, s_batch.entries);
            if (n_remote == 0) continue;

            const int64_t batch_bytes = static_cast<int64_t>(n_remote) * total_proj_bytes;
            const int nq = (batch_bytes <= (6LL << 20)) ? 2
                         : ((max_proj_bytes <= (1LL << 20) && batch_bytes >= (24LL << 20)
                             && n_remote * a.num_projs >= 48) ? 8 : 4);

            if (warp < nq && lane == 0) {
                const int q = warp;
                OkiStreamQp st = OkiStreamQp::init(a, q);
                st.emit_direct_batch<true>(a, s_batch.entries, n_remote, q, nq,
                                           meta_bytes, meta_stride_bytes,
                                           fence_off_bytes(fence_base_off_bytes, a.rank, q));
                a.seqs[q] = st.seq;
            }
            __syncthreads();
        }

        if (a.last_batch) {
            rank_barrier(a.meta_buf, a.meta_stride_int32, a.barrier_off_int32,
                         a.rank, a.world_size, kThreads, tid);
        }
        return;
    }

    // The entry barrier published the task tables and confirmed SB on all ranks.
    const int n_sb_own = read_uniform(s_n_sb_own);
    const int n_sb_relay = read_uniform(s_n_sb_relay);

    // Rotate the starting peer to spread traffic across destinations. Each
    // QP pair sends the two die halves of a single relay slice.
    auto emit_own_wave = [&](OkiStreamQp& st, int q, int w) {
        const int half = q & 1;
        const int my_pair = q >> 1;
        for (int ti = 0; ti < n_sb_own; ++ti) {
            const SbOwnTask t = s_sb_own[ti];
            const int fan = static_cast<int>(t.fan);
            for (int k = 0; k < fan; ++k) {
                const int j = (k + a.rank + ti) % fan;
                if (((j + ti + w * fan) & 3) != my_pair) continue;
                const int relay_peer = static_cast<int>(s_sb_edge_peer[t.edge_base + j]);
                const int relay_slot = static_cast<int>(s_sb_edge_slot[t.edge_base + j]);
                const uint64_t fl_addr = reinterpret_cast<uint64_t>(
                    meta_bytes + static_cast<int64_t>(relay_peer) * meta_stride_bytes
                    + static_cast<int64_t>(a.sb_flag_off_int32) * 4LL
                    + (static_cast<int64_t>(relay_slot) * W + w) * sb_flag_stride_u64 * 8LL);
                st.emit_sb_edge(a, false, static_cast<int>(t.local_expert),
                                relay_peer, relay_slot, j, fan, w, W, half, fl_addr);
            }
            // Let relays start this expert while the owner posts the next one.
            st.ring_if_dirty();
        }
    };

    // Post all owner waves before polling. An owner can also be a relay.
    if (warp < kMaxQPs && lane == 0) {
        const int q = warp;
        OkiStreamQp st = OkiStreamQp::init(a, q);
        if (n_sb_own > 0) {
            // Work around an hgcc w == 0 loop-peeling miscompile.
            #pragma unroll 1
            for (int w = 0; w < W; ++w) {
                emit_own_wave(st, q, w);
            }
        }
        s_qp[q] = st;
    }
    __syncthreads();

    // Use the time before the first relay wave arrives to post direct pushes.
    {
        const int total_remote_cells = (a.world_size - 1) * a.slots;
        int cell_base = 0;
        while (cell_base < total_remote_cells) {
            const int n_remote = collect_direct_remote_batch<true>(
                a, first_id, last_id, s_sb_elig_bits, cell_base, total_remote_cells,
                tid, warp, lane, s_warp_counts, s_batch.entries);
            if (n_remote == 0) continue;

            // Keep the first two QP pairs available for relay traffic.
            const int dir_q0 = (n_sb_relay > 0) ? 4 : 0;
            const int dir_nq = kMaxQPs - dir_q0;
            if (warp >= dir_q0 && warp < kMaxQPs && lane == 0) {
                const int q = warp;
                OkiStreamQp st = s_qp[q];
                st.emit_direct_batch(a, s_batch.entries, n_remote, q - dir_q0, dir_nq);
                st.ring_if_dirty();
                s_qp[q] = st;
            }
            __syncthreads();
        }
    }

    // Each QP forwards ready slices and drains its own peers independently.
    if (warp < kMaxQPs && lane == 0) {
        const int q = warp;
        const int half = q & 1;
        const int my_pair = q >> 1;
        OkiStreamQp st = s_qp[q];

        if (n_sb_relay > 0) {
            const uint64_t* local_flags = reinterpret_cast<const uint64_t*>(
                a.meta_buf + static_cast<int64_t>(a.rank) * a.meta_stride_int32 + a.sb_flag_off_int32);

            SbTaskEntry* my_tasks = s_sb_scratch.q_tasks[q];
            int pending = 0;
            // Work around an hgcc w == 0 loop-peeling miscompile.
            #pragma unroll 1
            for (int w = 0; w < W; ++w) {
                #pragma unroll 1
                for (int ti = 0; ti < n_sb_relay; ++ti) {
                    const SbRelayTask t = s_sb_relay[ti];
                    const int fan = static_cast<int>(t.fan);
                    const int my_idx = static_cast<int>(t.my_idx);

                    uint32_t has_h0 = 0u, has_h1 = 0u;
                    #pragma unroll 1
                    for (int p = 0; p < a.num_projs; ++p) {
                        const uint64_t rb = static_cast<uint64_t>(a.projs[p].row_bytes);
                        uint64_t a0, a1, b0, b1;
                        sb_half_range(p, rb, my_idx, fan, w, W, 0, a0, a1);
                        sb_half_range(p, rb, my_idx, fan, w, W, 1, b0, b1);
                        if (a0 < a1) has_h0 = 1u;
                        if (b0 < b1) has_h1 = 1u;
                    }
                    const uint32_t n_sig = has_h0 + has_h1;
                    bool active = (n_sig != 0u) && ((half == 0) ? (has_h0 != 0u) : (has_h1 != 0u));

                    // For a single target peer, stripe the relay across two
                    // QP pairs so each die can use two queues concurrently.
                    uint32_t fan2_bit = 0u;
                    if (active) {
                        if (fan == 2) {
                            const int p0 = (ti + w * 2) & 3;
                            const int p1 = (p0 + 1) & 3;
                            if (my_pair == p0) fan2_bit = 0u;
                            else if (my_pair == p1) fan2_bit = 1u;
                            else active = false;
                        } else {
                            // Exists step in [1, fan - 1] with ((step - 1 + ti + w) & 3) == my_pair
                            // iff ((my_pair - (ti + w)) & 3) < fan - 1.
                            const int delta = (my_pair - (ti + w)) & 3;
                            active = (delta < fan - 1);
                        }
                    }

                    if (active) {
                        if (pending >= kSbMaxTasks) device_trap();
                        my_tasks[pending++] = SbTaskEntry::pack(ti, w, n_sig, fan2_bit);
                    }
                }
            }

            long long t0 = clock64_ptx();
            while (pending > 0) {
                bool progressed = false;
                int i = 0;
                while (i < pending) {
                    const SbTaskEntry entry = my_tasks[i];
                    const int ti = entry.ti();
                    const int w = entry.w();
                    const SbRelayTask t = s_sb_relay[ti];
                    const uint64_t* fl_ptr = local_flags
                        + (static_cast<int64_t>(t.my_slot) * W + w) * sb_flag_stride_u64;
                    if (ld_acquire_sys_u64(fl_ptr) >= entry.target()) {
                        const int fan = static_cast<int>(t.fan);
                        const int my_idx = static_cast<int>(t.my_idx);
                        if (fan == 2) {
                            const int peer_pos = my_idx ^ 1;
                            const int dst_peer = static_cast<int>(s_sb_edge_peer[t.edge_base + peer_pos]);
                            const int dst_slot = static_cast<int>(s_sb_edge_slot[t.edge_base + peer_pos]);
                            st.emit_sb_edge(a, true, static_cast<int>(t.my_slot),
                                            dst_peer, dst_slot, my_idx, fan, w, W, half, 0ULL,
                                            entry.fan2_sub(), 2);
                        } else {
                            for (int step = 1; step < fan; ++step) {
                                if ((((step - 1) + ti + w) & 3) != my_pair) continue;
                                int peer_pos = my_idx + step;
                                if (peer_pos >= fan) peer_pos -= fan;
                                const int dst_peer = static_cast<int>(s_sb_edge_peer[t.edge_base + peer_pos]);
                                const int dst_slot = static_cast<int>(s_sb_edge_slot[t.edge_base + peer_pos]);
                                st.emit_sb_edge(a, true, static_cast<int>(t.my_slot),
                                                dst_peer, dst_slot, my_idx, fan, w, W, half, 0ULL);
                            }
                        }
                        my_tasks[i] = my_tasks[--pending];
                        progressed = true;
                    } else {
                        ++i;
                    }
                }
                if (progressed) {
                    // Ring doorbell once per ready sweep while more tasks remain;
                    // if pending == 0, finalize_and_poll rings immediately below.
                    if (pending > 0) st.ring_if_dirty();
                    t0 = clock64_ptx();
                } else {
                    const long long now = clock64_ptx();
                    if (now - t0 >= BARRIER_TIMEOUT_CYCLES) {
                        const SbTaskEntry entry = my_tasks[0];
                        const SbRelayTask t = s_sb_relay[entry.ti()];
                        const uint64_t* fl_ptr = local_flags
                            + (static_cast<int64_t>(t.my_slot) * W + entry.w()) * sb_flag_stride_u64;
                        printf("MoonEP OKI SB prefetch timeout rank=%d slot=%d w=%d got=%llu want=%llu\n",
                               a.rank, static_cast<int>(t.my_slot), entry.w(),
                               static_cast<unsigned long long>(ld_acquire_sys_u64(fl_ptr)),
                               static_cast<unsigned long long>(entry.target()));
                        device_trap();
                    }
                    while (clock64_ptx() - now < 128LL) {
                    }
                }
            }
        }

        st.finalize_and_poll(meta_bytes, meta_stride_bytes,
                             fence_off_bytes(fence_base_off_bytes, a.rank, q));
        a.seqs[q] = st.seq;
    }
    __syncthreads();

    // 3. Publish the complete pool after all local copies, direct pushes, and SB relays complete.
    if (a.last_batch) {
        rank_barrier(a.meta_buf, a.meta_stride_int32, a.barrier_off_int32,
                     a.rank, a.world_size, kThreads, tid);
    }
}

}  // namespace moonep::oki
