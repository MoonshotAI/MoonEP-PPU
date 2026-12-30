#pragma once

#include <cstdint>
#include <hggc_runtime.h>
#include <lt_oki.h>

namespace moonep::oki {

static constexpr int kThreads = 512;
static constexpr int kMaxProjections = 6;
static constexpr int kMaxQPs = 8;
static constexpr int kMaxWorldSize = 64;

// Shared by the OKI scheduler and the benchmark's per-rank traffic model.
static constexpr int kSbMaxExperts = 4096;
static constexpr int kSbMaxTasks = 1024;
static constexpr uint64_t kSmallProjBytes = 384ULL << 10;

__host__ __device__ __forceinline__ int64_t sb_min_saved_bytes(int ranks, int projections) {
    if (ranks >= 16) return 15LL << 20;
    if (ranks >= 8) return (projections > 3 ? 11LL : 6LL) << 20;
    return (projections > 3 ? 14LL : 9LL) << 20;
}

// Tail reservation in each rank's meta_buf shard (64 KiB = 16384 int32s).
// Gives all 64 ranks x 8 QPs dedicated 128-byte-spaced remote ICN fence slots
// (full cache-line isolation, zero false sharing) with zero overlap with
// WEIGHTS/TPE/BARRIER/DISPATCH_META_CTRL/DISPATCH_INBOX/SB_FLAGS.
static constexpr int64_t kFenceReserveInt32 = 16384;

struct ProjectionDesc {
    uint64_t src_ptr;
    uint64_t dst_ptr;
    int64_t dst_rank_stride_bytes;
    int64_t row_bytes;
};

// Passed by value from the host extension to the JIT-compiled OKI kernel.
struct KernelArgs {
    ltOkiQP_t* qps;
    uint64_t* seqs;
    const int* plan;
    const int* two_stage;
    int* meta_buf;
    int64_t meta_stride_int32;
    int barrier_off_int32;
    int sb_flag_off_int32;
    int sb_flag_slots_int32;
    int world_size;
    int slots;
    int rank;
    int local_count;
    int num_projs;
    int first_batch;
    int last_batch;
    ProjectionDesc projs[kMaxProjections];
};

__host__ __device__ __forceinline__ int ring_id(int j) {
    return ((j & 15) >> 1) + 8 * (j & 1);
}

}  // namespace moonep::oki
