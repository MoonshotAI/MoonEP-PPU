#pragma once

#include <cstdint>

namespace moonep::expert_transfer {

// The host allocates one schedule per Buffer. The plan kernel fills the
// header and descriptors, then all execution CTAs read the same sequence.
constexpr int kSbSchedHeaderWords = 128;
constexpr int kMaxSbOps = 24576;

struct alignas(16) SbExecOp {
    // meta bit layout:
    //   bits  0..2 : mode (0=local, 1..3=1..3 remote peers)
    //   bits  3..4 : proj (0..2 = single projection, 3 = fused all 3 projections)
    //   bit      5 : dst_is_pool (1=Phase 0 relay pool, 0=Phase 1/2 local grad)
    //   bit      6 : wait_before (1=Phase 2 op -> uniform acquire poll on sync_peer)
    //   bit      7 : signal_after (1=final peer chunk of Phase 0 wave -> signal sync_peer)
    //   bits  8..13: sync_peer (owner rank for signal_after; relay rank for wait_before)
    //   bits 14..15: w (wave index 0..W-1)
    //   bits 16..18: W (wave count 1..2)
    //   bits 19..24: peer0
    //   bits 25..30: peer1
    //   bit      31: reserved (0)
    uint32_t meta;
    // bits 0..5: peer2, bits 16..31: dst_slot
    uint32_t dst_and_p2;
    // bits 0..15: slot0, bits 16..31: slot1
    uint32_t slots01;
    // bits 0..15: slot2
    uint32_t slot2;
    // stripe element offset (st0 * 128)
    int32_t stripe_off;
    // per-projection stripe count in this op's slice (TotalStripes or relay_stripes)
    int32_t n_stripes;
    // monotonic per-(rank, peer) sequence number for Phase 0 signal / Phase 2 poll
    int32_t sync_seq;
    // padding to 32-byte (16B-aligned) descriptor size
    int32_t pad;
};
static_assert(sizeof(SbExecOp) == 32 && alignof(SbExecOp) == 16);

static_assert(kSbSchedHeaderWords * sizeof(int32_t) % alignof(SbExecOp) == 0);
constexpr int kSbSchedWords = kSbSchedHeaderWords + kMaxSbOps * (sizeof(SbExecOp) / sizeof(int32_t));

}  // namespace moonep::expert_transfer
