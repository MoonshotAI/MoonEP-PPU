#pragma once

// PPU device primitives shared by the cooperative routing and transfer kernels.
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>

namespace moonep {

// grid_sync sentinel: per-round whole-grid increments sum to 0x80000000; a
// flipped top bit means all arrived.
__device__ constexpr int GRID_SYNC_TAG = static_cast<int>(0x80000000u);
__device__ constexpr int WARP_SYNC_TAG = static_cast<int>(0x80000000u);
// spin-wait timeout, fail-fast on hang.
__device__ constexpr long long BARRIER_TIMEOUT_CYCLES = 100LL * 2000000000LL;

// ============================================================================
// Low-level inline-PTX helpers
// ============================================================================

__device__ __forceinline__ long long clock64_ptx() {
    long long v;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(v) :: "memory");
    return v;
}

__device__ __forceinline__ void device_trap() {
    asm volatile("trap;" ::: "memory");
}

__device__ __forceinline__ int atom_add_release_gpu(int* ptr, int val) {
    int old;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int atom_add_relaxed_gpu_s32(int* ptr, int val) {
    int old;
    asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int atom_add_relaxed_sys_s32(int* ptr, int val) {
    int old;
    asm volatile("atom.add.relaxed.sys.global.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ unsigned atom_or_relaxed_gpu_b32(unsigned* ptr, unsigned val) {
    unsigned old;
    asm volatile("atom.or.relaxed.gpu.global.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int ld_acquire_gpu_s32(const int* ptr) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void red_add_release_sys(int* ptr, int val) {
    asm volatile("red.release.sys.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int ld_acquire_sys_s32(const int* ptr) {
    int v;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_s32(int* ptr, int val) {
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int ld_global_cv_s32(const int* ptr) {
    int v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int ld_global_cg_s32(const int* ptr) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int4 ld_global_cg_v4_s32(const int4* ptr) {
    int x, y, z, w;
    asm volatile("ld.global.cg.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(ptr) : "memory");
    return make_int4(x, y, z, w);
}

__device__ __forceinline__ int2 ld_global_cv_v2_s32(const int2* ptr) {
    int x, y;
    asm volatile("ld.global.cv.v2.s32 {%0, %1}, [%2];"
                 : "=r"(x), "=r"(y) : "l"(ptr) : "memory");
    return make_int2(x, y);
}

__device__ __forceinline__ int4 ld_global_cv_v4_s32(const int4* ptr) {
    int x, y, z, w;
    asm volatile("ld.global.cv.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(ptr) : "memory");
    return make_int4(x, y, z, w);
}

// Count trailing zeros = bit-reverse then count leading zeros. Returns 32 for
// input 0; callers must guarantee non-zero input.
__device__ __forceinline__ int ctz_b32(unsigned v) {
    unsigned r;
    asm("brev.b32 %0, %1; clz.b32 %0, %0;" : "=r"(r) : "r"(v));
    return static_cast<int>(r);
}

// For raw < 2^31, multiply-high with inv = floor(2^32 / d) (d > 1) or
// 0xFFFFFFFFu (d == 1) is at most one short of the exact quotient.
__device__ __forceinline__ unsigned fast_owner(unsigned raw, unsigned inv, unsigned d) {
    const unsigned q = __umulhi(raw, inv);
    return q + (raw - q * d >= d);
}

// The PPU index mode 0x3e0 selects a source lane across the full warp.
// All 32 lanes must execute the same instruction with a valid source index.
__device__ __forceinline__ unsigned shuffle_lane(unsigned value, int lane) {
    return __ppu_shfl_idx_b32(value, lane, 0x3e0);
}

// Store four adjacent expert counts per ICN transaction.
__device__ __forceinline__ void st_global_v4_s32(void* addr, int x, int y, int z, int w) {
    asm volatile("st.global.v4.s32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

// Warp-wide 512-byte transfers. Only use remote opcodes on peers. Lane L
// holds words L + 32*i, i=0..3. Bypass the cache on mutable peer data.
__device__ __forceinline__ void bulk_load(uint4& value, const void* from) {
    value = __ppu_global_ldcv_bulk_b32x4(from);
}

__device__ __forceinline__ void bulk_load_l2(uint4& value, const void* from) {
    value = __ppu_global_ldcg_bulk_b32x4(from);
}

__device__ __forceinline__ void bulk_load_remote(uint4& value, const void* from) {
    value = __ppu_remote_load_bulk_ncp_b32x4(from, 0);
}

__device__ __forceinline__ void bulk_store_remote(void* to, uint4 value) {
    __ppu_remote_store_bulk_ncp_b32x4(to, value, 0);
}

__device__ __forceinline__ void bulk_store_local(void* to, uint4 value) {
    __ppu_global_stwt_bulk_b32x4(to, value);
}

// Broadcast lane 0's value into a uniform scalar register (SGPR), preventing
// LLVM divergence analysis from tainting warp-uniform branches/loops.
__device__ __forceinline__ int read_uniform(int v) {
    return static_cast<int>(__ppu_read_firstlane(static_cast<unsigned>(v)));
}

__device__ __forceinline__ unsigned read_uniform(unsigned v) {
    return __ppu_read_firstlane(v);
}

// Hardware single-instruction warp reductions (v.red.*) returning a uniform
// SGPR via read_uniform. When all enclosing branches/loops are uniform
// (read_uniform), PPU 1.5 lowers redux.sync directly to inline v.red.* with
// zero out-of-line stubs and zero pqchk2s. bar.warp.sync reconverges all 32
// lanes inline before the reduction.
__device__ __forceinline__ int warp_redux_max_s32_nosync(int v) {
    int r;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return read_uniform(r);
}

__device__ __forceinline__ int warp_redux_min_s32_nosync(int v) {
    int r;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return read_uniform(r);
}

__device__ __forceinline__ int warp_redux_add_s32_nosync(int v) {
    int r;
    asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return read_uniform(r);
}

__device__ __forceinline__ int warp_redux_max_s32(int v) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    return warp_redux_max_s32_nosync(v);
}

__device__ __forceinline__ int warp_redux_min_s32(int v) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    return warp_redux_min_s32_nosync(v);
}

__device__ __forceinline__ int warp_redux_add_s32(int v) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    return warp_redux_add_s32_nosync(v);
}

__device__ __forceinline__ unsigned warp_redux_or_b32(unsigned v) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    unsigned r;
    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return read_uniform(r);
}

// Inline PPU 1.5 warp primitives (0 out-of-line stub calls).
// bar.warp.sync reconverges all 32 lanes inline before every cross-lane op.
__device__ __forceinline__ void fast_warpsync() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

__device__ __forceinline__ unsigned fast_match_any_b32(unsigned v) {
    unsigned r;
    asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ int fast_any_sync(bool p) {
    fast_warpsync();
    return read_uniform(__any(static_cast<int>(p)));
}

__device__ __forceinline__ unsigned fast_ballot_sync(bool p) {
    fast_warpsync();
    return read_uniform(__ballot(static_cast<int>(p)));
}

__device__ __forceinline__ unsigned warp_bcast_u32(unsigned value, int src_lane) {
    fast_warpsync();
    return read_uniform(shuffle_lane(value, src_lane));
}

__device__ __forceinline__ int fast_warp_inclusive_scan(int v, int lane) {
    fast_warpsync();
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = static_cast<int>(__ppu_shfl_up_b32(static_cast<unsigned>(v), offset, 0));
        if (lane >= offset) v += y;
    }
    return v;
}

__device__ __forceinline__ void named_barrier_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
}

// bar_ptr[0] is the arrive counter: SM0 adds TAG-(nsm-1), every other SM adds
// 1, totaling exactly +0x80000000 per round, so the low 31 bits stay 0 and no
// reset is needed; a flipped top bit means all have arrived.
__device__ __forceinline__ void grid_sync(int* bar_ptr, int nsm, int tid) {
    __syncthreads();
    if (tid == 0) {
        const int pid = static_cast<int>(blockIdx.x);
        int inc = (pid == 0) ? static_cast<int>(0x80000000u - (nsm - 1)) : 1;
        const int old = atom_add_release_gpu(bar_ptr, inc);
        const long long start = clock64_ptx();
        while (((ld_acquire_gpu_s32(bar_ptr) ^ old) & GRID_SYNC_TAG) == 0) {
            if (clock64_ptx() - start >= BARRIER_TIMEOUT_CYCLES) {
                printf("MoonEP grid barrier timeout block=%d/%d old=%x current=%x\n",
                       pid, nsm, old, ld_acquire_gpu_s32(bar_ptr));
                device_trap();
            }
        }
    }
    __syncthreads();

}

// Two system-scope signals per rank, alternating +1 and -1 rounds. A rank
// can enter the next phase before all peers have left the current one.
// The third slot is local state. Each sender must notify *all* peers, even
// when a plan-reuse kernel has fewer threads than ranks.
// The OKI entry barrier can also count yes votes in the high 16 bits (<= 64
// ranks). The low half still moves monotonically between 0 and ranks. Only
// the local waiter consumes the vote count, after every sender has arrived.
template <bool PrintOnTimeout = true, bool CollectVotes = false>
__device__ __forceinline__ bool rank_barrier(int* meta, long long stride, int offset,
                                             int rank, int ranks, int threads, int tid,
                                             bool vote = false) {
    constexpr int vote_unit = 1 << 16;
    int* local = meta + static_cast<int64_t>(rank) * stride + offset;
    const int status = local[2] & 3;
    const int phase = status & 1;
    const int delta = (status & 2) ? -1 : 1;
    const int arrival = delta + (CollectVotes && vote ? vote_unit : 0);
    for (int peer = tid; peer < ranks; peer += threads) {
        red_add_release_sys(meta + static_cast<int64_t>(peer) * stride + offset + phase, arrival);
    }
    __syncthreads();
    // The vote is CTA-uniform. Only a CTA that voted yes needs to read
    // the group's decision after the existing block barrier.
    __shared__ int unanimous;
    if (tid == 0) {
        local[2] = (status + 1) & 3;
        const int target = delta > 0 ? ranks : 0;
        const long long start = clock64_ptx();
        int value;
        for (;;) {
            value = ld_acquire_sys_s32(local + phase);
            if ((CollectVotes ? (value & (vote_unit - 1)) : value) == target) break;
            if (clock64_ptx() - start >= BARRIER_TIMEOUT_CYCLES) {
                if constexpr (PrintOnTimeout) {
                    printf("MoonEP rank barrier timeout rank=%d phase=%d target=%d\n", rank, phase, target);
                }
                device_trap();
            }
        }
        if constexpr (CollectVotes) {
            if (vote) unanimous = value == target + ranks * vote_unit;
            // Restore the normal counter before the intervening exit barrier
            // lets any peer start the next use of this phase.
            if (value != target) st_release_sys_s32(local + phase, target);
        }
    }
    __syncthreads();
    if constexpr (CollectVotes) return vote && read_uniform(unanimous) != 0;
    return true;
}

// Single-warp counterpart of rank_barrier for sub-CTA cross-rank synchronization
// (e.g., periodic peer-phase alignment without stalling concurrent aux warps).
__device__ __forceinline__ void warp_rank_barrier(int* meta, long long stride, int offset,
                                                  int rank, int ranks, int lane) {
    int* local = meta + static_cast<int64_t>(rank) * stride + offset;
    const int status = local[2] & 3;
    const int phase = status & 1;
    const int delta = (status & 2) ? -1 : 1;
    for (int peer = lane; peer < ranks; peer += 32) {
        red_add_release_sys(meta + static_cast<int64_t>(peer) * stride + offset + phase, delta);
    }
    __syncwarp();
    if (lane == 0) {
        local[2] = (status + 1) & 3;
        const int target = delta > 0 ? ranks : 0;
        const long long start = clock64_ptx();
        while (ld_acquire_sys_s32(local + phase) != target) {
            if (clock64_ptx() - start >= BARRIER_TIMEOUT_CYCLES) {
                printf("MoonEP warp rank barrier timeout rank=%d phase=%d target=%d\n", rank, phase, target);
                device_trap();
            }
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void cross_rank_barrier(int* meta, long long stride, int offset,
                                                    int rank, int ranks, int* bar,
                                                    int blocks, int threads, int tid) {
    grid_sync(bar, blocks, tid);
    if (blockIdx.x == 0)
        rank_barrier(meta, stride, offset, rank, ranks, threads, tid);
    grid_sync(bar, blocks, tid);
}

// lane 0 of each participating warp arrives once and spin-waits until all have
// arrived. `leader` must be non-zero on exactly one participating warp (it
// contributes the large self-resetting increment).
__device__ __forceinline__ void cross_warp_sync(int* bar_ptr, int nparticipants, int leader) {
    __syncwarp();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int inc = (leader != 0) ? static_cast<int>(0x80000000u - (nparticipants - 1)) : 1;
    if (lane == 0) {
        const int old = atom_add_release_gpu(bar_ptr, inc);
        bool done = false;
        const long long start = clock64_ptx();
        while (not done) {
            const int cur = ld_acquire_gpu_s32(bar_ptr);
            done = ((cur ^ old) & WARP_SYNC_TAG) != 0;
            if ((clock64_ptx() - start) >= BARRIER_TIMEOUT_CYCLES) {
                printf("MoonEP builder barrier timeout, trapping\n");
                device_trap();
            }
        }
    }
    __syncwarp();
}

}  // namespace moonep
