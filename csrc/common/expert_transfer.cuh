#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep {

// Prefix-sum per-warp counts in SMEM (supports single or 16-bit packed dual counts).
template <int Warps>
__device__ __forceinline__ unsigned block_warp_prefix(
    unsigned warp_count, int warp, int lane, unsigned (&s_warp_counts)[Warps], unsigned& total) {
    if (lane == 0) s_warp_counts[warp] = warp_count;
    __syncthreads();
    unsigned w_off = 0u, sum = 0u;
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        const unsigned c = read_uniform(s_warp_counts[w]);
        if (w < warp) w_off += c;
        sum += c;
    }
    total = sum;
    return w_off;
}

template <int Warps>
__device__ __forceinline__ int block_ballot_scan(
    bool pred, int warp, int lane, unsigned (&s_warp_counts)[Warps], int& thread_off) {
    const unsigned mask = __ballot_sync(0xffffffffu, pred);
    unsigned total;
    const unsigned w_off = block_warp_prefix(static_cast<unsigned>(__popc(mask)), warp, lane, s_warp_counts, total);
    thread_off = static_cast<int>(w_off) + __popc(mask & ((1u << lane) - 1u));
    return static_cast<int>(total);
}

// One warp classifies an expert. Each participating remote rank needs a
// unique relay slot. Prefetch handles owner copies separately,
// while reduction must leave the owner out of the in-place relay phase.
struct RelayPeers {
    uint64_t mask;
    int fan;  // Zero if this expert needs direct transfers.
    int my_slot;

    // Low bytes hold fan and relay index. The high half is zero for non-relays.
    __device__ __forceinline__ uint32_t pack(int rank) const {
        const unsigned idx = my_slot >= 0 ? __popcll(mask & ((1ULL << rank) - 1ULL)) : 0u;
        return static_cast<uint32_t>(fan) | (idx << 8) | (static_cast<uint32_t>(my_slot + 1) << 16);
    }
};

// Only used by plans with at most 4096 cells. The compacted list is in
// ascending (rank, slot) order on every peer.
template <int Capacity>
struct TransferCells {
    uint16_t cell[Capacity];
    uint16_t expert[Capacity];

    template <bool RejectOwner>
    __device__ __forceinline__ RelayPeers classify(
            int e, int owner, int slots, int rank, int lane, int count) const {
        uint64_t mask = 0;
        int hits = 0, my_slot = -1, self = 0;
        for (int k = lane; k < count; k += 32) {
            if (expert[k] != e) continue;
            const int peer = cell[k] / slots;
            if (peer == owner) {
                self = 1;
            } else {
                mask |= 1ULL << peer;
                ++hits;
                if (peer == rank) my_slot = cell[k] - peer * slots;
            }
        }
        const unsigned lo = warp_redux_or_b32(static_cast<unsigned>(mask));
        const unsigned hi = warp_redux_or_b32(static_cast<unsigned>(mask >> 32));
        mask = lo | (static_cast<uint64_t>(hi) << 32);
        hits = warp_redux_add_s32(hits);
        if constexpr (RejectOwner) self = warp_redux_or_b32(self);
        my_slot = warp_redux_max_s32(my_slot);
        const int fan = __popcll(mask);
        const bool valid = fan >= 2 && hits == fan && !(RejectOwner && self);
        return {mask, valid ? fan : 0, my_slot};
    }

    // The popcount assigns each unique remote peer its rank-ordered CSR index.
    __device__ __forceinline__ void scatter(
            int e, int owner, int slots, int lane, int count, uint64_t mask,
            uint8_t* peers, uint16_t* slots_out) const {
        for (int k = lane; k < count; k += 32) {
            if (expert[k] != e) continue;
            const int peer = cell[k] / slots;
            if (peer == owner) continue;
            const int pos = __popcll(mask & ((1ULL << peer) - 1ULL));
            peers[pos] = static_cast<uint8_t>(peer);
            slots_out[pos] = static_cast<uint16_t>(cell[k] - peer * slots);
        }
    }
};

}  // namespace moonep
