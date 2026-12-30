#pragma once

#include <moonep/common/expert_transfer.cuh>
#include <moonep/common/grad_reduce.cuh>
#include <type_traits>

namespace moonep::expert_transfer {

// Compact all owned entries across the full plan [0, size) into a single
// shared-memory batch of capacity Cap (512..2048). Decode (peer, slot) once
// during collection to avoid division by Slots in the reduction loops.
// Stagger unique expert heads by peer (rank+1 .. rank+R) to avoid N-to-1 peer
// TX incast while keeping every expert's FP32 accumulation strictly in
// ascending (src_rank, slot) order.
template <int Threads, int Cap = 512>
struct FullGradRows {
    static constexpr int Warps = Threads / 32;
    static_assert(Threads % 32 == 0 && Warps <= 32 && Cap >= Threads && Cap <= 32767);

    uint16_t local[Cap];   // local expert index in [0, local_count)
    uint16_t peer[Cap];    // contributor rank in [0, R)
    uint16_t slot[Cap];    // contributor slot in [0, Slots)
    uint16_t next[Cap];    // next entry with same local expert, or count if last
    uint16_t order[Cap];   // unique head indices sorted by (peer - rank - 1 + R) % R
    uint8_t is_head[Cap];  // 1 if first occurrence of local[i], else 0
    int offsets[Warps];
    int count;
    int num_heads;

    template <int R, int Slots>
    __device__ __forceinline__ int collect_batch(
            const int* plan, int& tile_pos, int size, int rank, int local_count) {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int first = rank * Slots;
        int total = 0;

        while (tile_pos < size) {
            const int row = tile_pos + tid;
            const int id = row < size ? plan[row] : -1;
            const bool owned = id >= first && id < first + local_count;
            const unsigned mask = __ballot_sync(0xffffffffu, owned);
            if (lane == 0)
                offsets[warp] = __popc(mask);
            __syncthreads();
            if (warp == 0) {
                const int n = lane < Warps ? offsets[lane] : 0;
                int sum = n;
#pragma unroll
                for (int delta = 1; delta < Warps; delta <<= 1) {
                    const int value = __shfl_up_sync(0xffffffffu, sum, delta);
                    if (lane >= delta)
                        sum += value;
                }
                if (lane < Warps)
                    offsets[lane] = sum - n;
                if (lane == Warps - 1)
                    count = sum;
            }
            __syncthreads();
            const int tile_count = count;
            if (total + tile_count > Cap)
                break;
            if (owned) {
                const int index = total + offsets[warp] + __popc(mask & ((1u << lane) - 1));
                const unsigned urow = static_cast<unsigned>(row);
                local[index] = static_cast<uint16_t>(id - first);
                peer[index] = static_cast<uint16_t>(urow / static_cast<unsigned>(Slots));
                slot[index] = static_cast<uint16_t>(urow % static_cast<unsigned>(Slots));
            }
            total += tile_count;
            tile_pos += Threads;
            __syncthreads();
        }

        // Parallel linked-list + head detection across [0, total).
        for (int idx = tid; idx < total; idx += Threads) {
            const uint16_t loc = local[idx];
            uint8_t head_flag = 1;
            for (int j = 0; j < idx; ++j) {
                if (local[j] == loc) {
                    head_flag = 0;
                    break;
                }
            }
            int j = idx + 1;
            while (j < total && local[j] != loc)
                ++j;
            next[idx] = static_cast<uint16_t>(j);
            is_head[idx] = head_flag;
        }
        __syncthreads();

        // Compact unique head indices in peer-staggered order: (rank + 1) % R .. rank.
        if (tid == 0) {
            // Keep the batch count store. Removing it changes code generation
            // in the single-projection fast path on PPU SDK 2.2.
            count = total;
            int nh = 0;
#pragma unroll 1
            for (int step = 1; step <= R; ++step) {
                const uint16_t target = static_cast<uint16_t>((rank + step) % R);
                for (int i = 0; i < total; ++i) {
                    if (is_head[i] && peer[i] == target)
                        order[nh++] = static_cast<uint16_t>(i);
                }
            }
            num_heads = nh;
        }
        __syncthreads();
        return total;
    }
};

__device__ __forceinline__ uint4 add_f32x4(uint4 a, uint4 b) {
    return make_uint4(
        __float_as_uint(__uint_as_float(a.x) + __uint_as_float(b.x)),
        __float_as_uint(__uint_as_float(a.y) + __uint_as_float(b.y)),
        __float_as_uint(__uint_as_float(a.z) + __uint_as_float(b.z)),
        __float_as_uint(__uint_as_float(a.w) + __uint_as_float(b.w)));
}

// Compiler-only scheduling barrier (0 hardware instructions via PPU builtin
// __ppu_sched_bound). Prevents LLVM from interleaving local HBM loads ahead of
// the 6 remote bulk loads even in kernels with sys-scope fences (unlike
// `asm volatile("" ::: "memory")`, which emits vmem.fence.blk or s.wait vldcnt(0)).
__device__ __forceinline__ void sched_barrier() {
    __ppu_sched_bound();
}

// Single-stripe generic fallback (safe for any count, including peer == rank).
template <int Threads, int Cap>
__device__ __forceinline__ void reduce_single_stripe_generic(
        float* grad, const float* pool, long long stride, long long Matrix,
        int rank, const FullGradRows<Threads, Cap>& rows, int first, int n,
        long long offset) {
    uint4 acc;
    bulk_load(acc, grad + offset);
    for (int i = first; i < n; i = rows.next[i]) {
        const int p = rows.peer[i];
        const float* src = pool + static_cast<long long>(p) * stride
                           + static_cast<long long>(rows.slot[i]) * Matrix + offset;
        uint4 part;
        if (p == rank)
            bulk_load(part, src);
        else
            bulk_load_remote(part, src);
        acc = add_f32x4(acc, part);
    }
    bulk_store_local(grad + offset, acc);
}

__device__ __forceinline__ void split_range_fast(
        unsigned n, unsigned bid, unsigned inv_blocks, unsigned blocks, int& lo, int& hi) {
    lo = static_cast<int>(fast_owner(n * bid, inv_blocks, blocks));
    hi = static_cast<int>(fast_owner(n * (bid + 1u), inv_blocks, blocks));
}

// Every mode must map a stripe to the same warp across consecutive ops.
// Rotate within groups of four warps for full triples and use a linear tail.
// Mode 0 reads one local row. Modes 1..3 read that many remote rows, with
// up to six remote loads in flight before touching the local accumulator.
template <int Peers, int Warps>
__device__ __forceinline__ void reduce_range(
        float* __restrict__ dst, int t0, int t1, int warp, int phase,
        const float* __restrict__ src0, const float* __restrict__ src1 = nullptr,
        const float* __restrict__ src2 = nullptr) {
    static_assert(Peers >= 0 && Peers <= 3 && Warps % 4 == 0);
    constexpr int Triple = Warps * 3;
    int delta[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
        delta[i] = (Warps * i + (warp & ~3) + ((warp + phase + i) & 3)) * 128;

    int cur = t0;
    if constexpr (Peers == 1) {
        // Issue both triples together but reuse three uint4 accumulators.
#pragma unroll 1
        for (; cur + 2 * Triple <= t1; cur += 2 * Triple) {
            uint4 remote[6];
#pragma unroll
            for (int i = 0; i < 6; ++i)
                bulk_load_remote(remote[i], src0 + (cur + (i / 3) * Triple) * 128 + delta[i % 3]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float* base = dst + (cur + j * Triple) * 128;
                uint4 acc[3];
                sched_barrier();
#pragma unroll
                for (int i = 0; i < 3; ++i) bulk_load(acc[i], base + delta[i]);
                sched_barrier();
#pragma unroll
                for (int i = 0; i < 3; ++i)
                    bulk_store_local(base + delta[i], add_f32x4(acc[i], remote[3 * j + i]));
            }
        }
    }

#pragma unroll 1
    for (; cur + Triple <= t1; cur += Triple) {
        int off[3];
        uint4 a[3], b[3], acc[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            off[i] = cur * 128 + delta[i];
            if constexpr (Peers == 0) bulk_load(a[i], src0 + off[i]);
            else bulk_load_remote(a[i], src0 + off[i]);
        }
        if constexpr (Peers >= 2) {
#pragma unroll
            for (int i = 0; i < 3; ++i) bulk_load_remote(b[i], src1 + off[i]);
        }
        if constexpr (Peers > 0) sched_barrier();
#pragma unroll
        for (int i = 0; i < 3; ++i) bulk_load(acc[i], dst + off[i]);
        if constexpr (Peers > 0) sched_barrier();
        if constexpr (Peers == 3) {
            // Reuse the first row's registers for the third. Keep FP32 order.
#pragma unroll
            for (int i = 0; i < 3; ++i) acc[i] = add_f32x4(acc[i], a[i]);
            sched_barrier();
#pragma unroll
            for (int i = 0; i < 3; ++i) bulk_load_remote(a[i], src2 + off[i]);
            sched_barrier();
#pragma unroll
            for (int i = 0; i < 3; ++i) acc[i] = add_f32x4(acc[i], b[i]);
            sched_barrier();
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            uint4 sum = add_f32x4(acc[i], a[i]);
            if constexpr (Peers == 2) sum = add_f32x4(sum, b[i]);
            bulk_store_local(dst + off[i], sum);
        }
    }
#pragma unroll 1
    for (int s = cur + warp; s < t1; s += Warps) {
        const int off = s * 128;
        uint4 a, b, c, acc;
        if constexpr (Peers == 0) bulk_load(a, src0 + off);
        else bulk_load_remote(a, src0 + off);
        if constexpr (Peers >= 2) bulk_load_remote(b, src1 + off);
        if constexpr (Peers == 3) bulk_load_remote(c, src2 + off);
        if constexpr (Peers > 0) sched_barrier();
        bulk_load(acc, dst + off);
        if constexpr (Peers > 0) sched_barrier();
        acc = add_f32x4(acc, a);
        if constexpr (Peers >= 2) acc = add_f32x4(acc, b);
        if constexpr (Peers == 3) acc = add_f32x4(acc, c);
        bulk_store_local(dst + off, acc);
    }
}

// Small-matrix or general (Matrix < 6 MiB or > 4 GiB) quad-stripe path.
template <long long Matrix, int Threads, int Cap>
__device__ __forceinline__ void reduce_quad_generic(
        float* grad, const float* pool, long long stride, int rank,
        const FullGradRows<Threads, Cap>& rows, int first, int n,
        int warp, int phase) {
    constexpr int Warps = Threads / 32;
    constexpr long long stripes = Matrix / 128;
    constexpr long long quads = stripes / 4;
    const int local = rows.local[first];
    constexpr bool wide = Matrix > (1LL << 30);
    using Index = std::conditional_t<wide, long long, int>;
    const Index begin = static_cast<Index>(quads * blockIdx.x / gridDim.x);
    const Index end = static_cast<Index>(quads * (blockIdx.x + 1) / gridDim.x);
#pragma unroll 1
    for (Index q = begin + warp; q < end; q += Warps) {
        const Index base = q * 512;
        const Index shift = wide ? base : 0;
        int offset[4];
        uint4 acc[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            offset[u] = (wide ? 0 : static_cast<int>(base)) + ((phase + u) & 3) * 128;
            bulk_load(acc[u], grad + shift + offset[u]);
        }
        for (int i = first; i < n; i = rows.next[i]) {
            const int peer = rows.peer[i];
            const float* src = pool + static_cast<long long>(peer) * stride
                               + static_cast<long long>(rows.slot[i]) * Matrix + shift;
            uint4 part[4];
            if (peer == rank) {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    bulk_load(part[u], src + offset[u]);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    bulk_load_remote(part[u], src + offset[u]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
                acc[u] = add_f32x4(acc[u], part[u]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            bulk_store_local(grad + shift + offset[u], acc[u]);
    }
    constexpr long long covered = quads * 4;
    if constexpr (covered < stripes) {
        if (blockIdx.x == local % gridDim.x) {
            for (long long s = covered + warp; s < stripes; s += Warps) {
                reduce_single_stripe_generic<Threads, Cap>(
                    grad, pool, stride, Matrix, rank, rows, first, n, s * 128LL);
            }
        }
    }
}

template <long long Matrix, int Threads, int Cap>
__device__ __forceinline__ void reduce_row(
        float* grads, const float* pool, long long stride, int rank,
        const FullGradRows<Threads, Cap>& rows, int first, int n) {
    const int local = rows.local[first];
    float* grad = grads + static_cast<long long>(local) * Matrix;

    if constexpr (Matrix % 128 == 0) {
        constexpr int Warps = Threads / 32;
        constexpr long long stripes = Matrix / 128;
        const int warp = threadIdx.x >> 5;

        constexpr long long groups6 = stripes / (Warps * 6);
        if constexpr (Matrix <= (1LL << 30) && groups6 >= 128) {
            const int begin_g6 = static_cast<int>(groups6 * blockIdx.x / gridDim.x);
            const int end_g6 = static_cast<int>(groups6 * (blockIdx.x + 1) / gridDim.x);
            bool all_remote = true;
            for (int i = first; i < n; i = rows.next[i]) {
                if (rows.peer[i] == rank) {
                    all_remote = false;
                    break;
                }
            }
            if (all_remote) {
                const int super_phase = ((blockIdx.x >> 2) + (blockIdx.x & 3)) & 3;
                const int t0 = begin_g6 * Warps * 6;
                const int t1 = (blockIdx.x + 1 == gridDim.x) ? static_cast<int>(stripes) : (end_g6 * Warps * 6);
                int cur = first;
                while (cur < n) {
                    const int i1 = rows.next[cur];
                    const float* src0 = pool + static_cast<long long>(rows.peer[cur]) * stride
                                        + static_cast<long long>(rows.slot[cur]) * Matrix;
                    if (i1 >= n) {
                        reduce_range<1, Warps>(grad, t0, t1, warp, super_phase, src0);
                        break;
                    }
                    const int i2 = rows.next[i1];
                    const float* src1 = pool + static_cast<long long>(rows.peer[i1]) * stride
                                        + static_cast<long long>(rows.slot[i1]) * Matrix;
                    if (i2 >= n) {
                        reduce_range<2, Warps>(grad, t0, t1, warp, super_phase, src0, src1);
                        break;
                    }
                    const float* src2 = pool + static_cast<long long>(rows.peer[i2]) * stride
                                        + static_cast<long long>(rows.slot[i2]) * Matrix;
                    reduce_range<3, Warps>(grad, t0, t1, warp, super_phase, src0, src1, src2);
                    cur = rows.next[i2];
                    if (cur < n)
                        __syncthreads();
                }
                return;
            }
            const long long begin = static_cast<long long>(begin_g6) * Warps * 6;
            const long long end = (blockIdx.x + 1 == gridDim.x)
                ? stripes
                : static_cast<long long>(end_g6) * Warps * 6;
            for (long long s = begin + warp; s < end; s += Warps) {
                reduce_single_stripe_generic<Threads, Cap>(
                    grad, pool, stride, Matrix, rank, rows, first, n, s * 128LL);
            }
        } else {
            const int quad_phase = (warp + blockIdx.x) & 3;
            reduce_quad_generic<Matrix, Threads, Cap>(
                grad, pool, stride, rank, rows, first, n, warp, quad_phase);
        }
    } else {
        for (long long col = (blockIdx.x * Threads + threadIdx.x) * 4LL;
             col < Matrix; col += gridDim.x * Threads * 4LL) {
            float4 x = *reinterpret_cast<const float4*>(grad + col);
            for (int i = first; i < n; i = rows.next[i]) {
                const volatile float* p = pool + static_cast<long long>(rows.peer[i]) * stride
                                          + static_cast<long long>(rows.slot[i]) * Matrix + col;
                x.x += p[0];
                x.y += p[1];
                x.z += p[2];
                x.w += p[3];
            }
            *reinterpret_cast<float4*>(grad + col) = x;
        }
    }
}

template <long long Matrix, int Projections>
__device__ __forceinline__ void clear_slot_projs(
        float* pool0, float* pool1, float* pool2, long long offset) {
    // The single-projection launcher passes null for the other two pools.
    float* rows[Projections] = {pool0 + offset};
    if constexpr (Projections == 3) {
        rows[1] = pool1 + offset;
        rows[2] = pool2 + offset;
    }
    if constexpr (Matrix % 128 == 0) {
        constexpr long long stripes = Matrix / 128;
        constexpr long long quads_per_proj = stripes / 4;
        constexpr long long total_quads = quads_per_proj * Projections;
        const int warps = blockDim.x >> 5;
        const int warp = threadIdx.x >> 5;
        const uint4 zero = make_uint4(0, 0, 0, 0);
        const long long begin = total_quads * blockIdx.x / gridDim.x;
        const long long end = total_quads * (blockIdx.x + 1) / gridDim.x;
#pragma unroll 1
        for (long long q = begin + warp; q < end; q += warps) {
            float* dst;
            if constexpr (Projections == 1) {
                dst = rows[0] + q * 512LL;
            } else {
                const int p = (q >= quads_per_proj) ? ((q >= 2 * quads_per_proj) ? 2 : 1) : 0;
                const long long lp = q - static_cast<long long>(p) * quads_per_proj;
                dst = rows[p] + lp * 512LL;
            }
            bulk_store_local(dst + 0, zero);
            bulk_store_local(dst + 128, zero);
            bulk_store_local(dst + 256, zero);
            bulk_store_local(dst + 384, zero);
        }
        constexpr long long covered = quads_per_proj * 4;
        if constexpr (covered < stripes) {
            if (blockIdx.x == 0) {
                for (int p = 0; p < Projections; ++p) {
                    float* row = rows[p];
                    for (long long s = covered + warp; s < stripes; s += warps)
                        bulk_store_local(row + s * 128LL, zero);
                }
            }
        }
    } else {
        constexpr long long vecs_per_proj = Matrix / 4;
        constexpr long long total_vecs = vecs_per_proj * Projections;
        for (long long c = blockIdx.x * blockDim.x + threadIdx.x;
             c < total_vecs; c += gridDim.x * blockDim.x) {
            float4* dst;
            if constexpr (Projections == 1) {
                dst = reinterpret_cast<float4*>(rows[0]) + c;
            } else {
                const int p = (c >= vecs_per_proj) ? ((c >= 2 * vecs_per_proj) ? 2 : 1) : 0;
                const long long lc = c - static_cast<long long>(p) * vecs_per_proj;
                dst = reinterpret_cast<float4*>(rows[p]) + lc;
            }
            *dst = make_float4(0, 0, 0, 0);
        }
    }
}

enum SbSchedSlot : int {
    kSchedNumOps = 0,
    kSchedRecvStride = 1,
    kSchedRecvBase = 2,
    kSchedBarrierOff = 3,
    kSchedInvBlocks = 4,
    kSchedExitCounter = 32,  // own 128B cache line for fused-epilogue CTA counter
};
static_assert(kSchedExitCounter < kSbSchedHeaderWords);

struct SbGradOwnTask {
    uint16_t local_expert;
    uint16_t edge_base;
    uint8_t fan;
    uint8_t pad[3];
};

struct SbGradRelTask {
    uint16_t my_slot;
    uint16_t edge_base;
    uint8_t owner;
    uint8_t my_idx;
    uint8_t fan;
    uint8_t pad;
};

struct SbGradDirTask {
    uint16_t local_expert;
    uint16_t edge_base;
    uint16_t cnt;
    uint16_t first_peer;
};

__device__ __forceinline__ uint32_t pack_sb_op_meta(
        int mode, int proj, bool dst_is_pool, bool wait_before, bool signal_after,
        int sync_peer, int w, int W, int peer0, int peer1) {
    return (static_cast<uint32_t>(mode) & 7u)
         | ((static_cast<uint32_t>(proj) & 3u) << 3)
         | (dst_is_pool ? (1u << 5) : 0u)
         | (wait_before ? (1u << 6) : 0u)
         | (signal_after ? (1u << 7) : 0u)
         | ((static_cast<uint32_t>(sync_peer) & 63u) << 8)
         | ((static_cast<uint32_t>(w) & 3u) << 14)
         | ((static_cast<uint32_t>(W) & 7u) << 16)
         | ((static_cast<uint32_t>(peer0) & 63u) << 19)
         | ((static_cast<uint32_t>(peer1) & 63u) << 25);
}

__device__ __forceinline__ int sb_wave_count(
        int R, int total_stripes, int fan, int warps, int blocks, int n_elig_sb) {
    // All ranks must choose the same wave count regardless of projection.
    // Dense scatter-broadcast schedules already have enough work for one wave.
    if (n_elig_sb >= 4 * R) return 1;  // The SB launcher requires R >= 2.
    const int min_g6 = (total_stripes / fan) / (warps * 6);
    return min_g6 >= blocks * 2 ? 2 : 1;
}

// A fused op covers all three projections with one signal per relay.
// Large slices use separate waves so transfers can overlap.
constexpr int kDirectFuseStripes = 16384;
constexpr int kRelayFuseStripes = 4096;

constexpr bool sb_can_fuse_3proj(int projections, int total_stripes, int R) {
    // Keep the fused executor out of the generated code when even the
    // largest possible fan cannot bring a slice below the relay threshold.
    return projections == 3 && (total_stripes <= kDirectFuseStripes
                                 || total_stripes / (R - 1) <= kRelayFuseStripes);
}

__device__ __forceinline__ bool sb_fuse_3proj_slice(
        int projections, int W, int total_stripes, int fan) {
    return projections == 3 && W == 1 && total_stripes / fan <= kRelayFuseStripes;
}

__device__ __forceinline__ void st_sb_op_v4(SbExecOp* dst, const SbExecOp& op) {
    int* p = reinterpret_cast<int*>(dst);
    st_global_v4_s32(p, static_cast<int>(op.meta), static_cast<int>(op.dst_and_p2),
                     static_cast<int>(op.slots01), static_cast<int>(op.slot2));
    st_global_v4_s32(p + 4, op.stripe_off, op.n_stripes, op.sync_seq, op.pad);
}

}  // namespace moonep::expert_transfer

namespace moonep {

// One CTA builds the schedule, including sequence numbers, so the execution
// kernel can read a uniform list of operations without updating peer counters.
template <int R, int Slots, long long Matrix, int Projections, int Threads>
__global__ void grad_reduce_sb_plan_impl(
        const int* plan, const int* two_stage, int* sched_buf,
        int* meta_buf, long long meta_stride,
        int sb_flag_off, int sb_flag_slots, int exec_blocks,
        int barrier_off, int rank, int local_count) {
    static_assert(R >= 2 && R <= 64, "grad_reduce_sb_plan_impl requires 2 <= R <= 64");
    static_assert(Matrix >= 128 && Matrix % 128 == 0 && Matrix <= (1LL << 30),
                  "grad_reduce_sb_plan_impl requires 512B-multiple Matrix <= 4 GiB");
    static_assert(Projections == 1 || Projections == 3);
    static_assert(Threads == 512, "grad_reduce_sb_plan_impl uses 16 warps");
    using namespace expert_transfer;

    constexpr int E = R * Slots;
    static_assert(E <= 4096 && Slots <= 1024);
    constexpr int Warps = Threads / 32;
    constexpr int TotalStripes = static_cast<int>(Matrix / 128);
    constexpr bool FuseDirect3Proj = (Projections == 3) && (TotalStripes <= kDirectFuseStripes);

    const int tid = threadIdx.x;
    const int warp = read_uniform(tid >> 5);
    const int lane = tid & 31;
    const int first_id = rank * Slots;
    const int last_id = first_id + local_count;

    __shared__ unsigned s_warp_cnt[Warps];
    __shared__ int s_n_edges;
    __shared__ uint16_t s_active_e[E];
    __shared__ TransferCells<E> cells;
    __shared__ uint32_t s_act_meta[E];
    __shared__ uint16_t s_act_ebase[E];
    __shared__ SbGradOwnTask s_own[Slots];
    __shared__ SbGradRelTask s_rel[Slots];
    __shared__ SbGradDirTask s_dir[Slots];
    __shared__ uint8_t s_edge_peer[E];
    __shared__ uint16_t s_edge_slot[E];
    __shared__ int s_p0_load[64];
    __shared__ int s_previous_blocks;

    // Keep both sequence tables at fixed offsets. No relay signals itself,
    // so sent[rank] can track the last grid that used this flag region.
    int* local_flags = meta_buf + static_cast<long long>(rank) * meta_stride + sb_flag_off;
    const int sent_base = sb_flag_slots - 2 * R;
    const int exp_base = sent_base + R;
    const int rb_pairs = R * exec_blocks;
    // Prefer a full 128B cache line per (peer, CTA) when there is space.
    const int recv_stride = 32 * rb_pairs <= sent_base ? 32 : (16 * rb_pairs <= sent_base ? 16 : 1);
    if (tid == 0) s_previous_blocks = local_flags[sent_base + rank];

    // Single parallel scan to detect whether any two_stage[e] != 0 exists.
    int local_any = 0;
    for (int e = tid; e < E; e += Threads) {
        if (two_stage[e] != 0) { local_any = 1; break; }
    }
    const bool any_sb = (__syncthreads_or(local_any) != 0);

    // All ranks enter with the same grid history, including direct-only plans.
    // Changing the grid can assign a receive slot to a different peer, or
    // reintroduce a CTA with a stale sequence. Start a fresh epoch only then.
    // The preceding exec's exit barrier drained all old readers and writers.
    if (s_previous_blocks != exec_blocks) {
        if (s_previous_blocks != 0) {
            for (int i = tid; i < rb_pairs; i += Threads) local_flags[i * recv_stride] = 0;
            if (tid < 2 * R) local_flags[sent_base + tid] = 0;
            __threadfence_system();
            __syncthreads();
            // No relay may publish until every destination has reset its slots.
            rank_barrier<false>(meta_buf, meta_stride, barrier_off, rank, R, Threads, tid);
        }
        if (tid == 0) local_flags[sent_base + rank] = exec_blocks;
    }

    // Compact items in [0, E) in strict ascending index order using 1-barrier
    // warp-count prefix sums.
    auto compact_range = [&](auto predicate_and_emit) -> int {
        int count = 0;
        for (int base = 0; base < E; base += Threads) {
            const int idx = base + tid;
            int payload = 0;
            const bool hit = (idx < E) && predicate_and_emit(idx, payload, -1);
            int pos;
            const int chunk = block_ballot_scan(hit, warp, lane, s_warp_cnt, pos);
            if (hit) predicate_and_emit(idx, payload, count + pos);
            count += chunk;
            if (base + Threads < E) __syncthreads();
        }
        return count;
    };

    // On direct-only (!any_sb), keep ONLY cells owned by this rank and skip all SB work.
    const int n_valid = compact_range([&](int cell, int& pe, int pos) -> bool {
        if (pos < 0) {
            pe = plan[cell];
            return any_sb ? (pe >= 0 && pe < E) : (pe >= first_id && pe < last_id);
        }
        cells.cell[pos] = static_cast<uint16_t>(cell);
        cells.expert[pos] = static_cast<uint16_t>(pe);
        return true;
    });

    int n_act = 0;
    if (any_sb) {
        if (tid == 0) s_n_edges = 0;
        if (tid < R) s_p0_load[tid] = 0;
        __syncthreads();

        // Compact all two_stage[e] != 0 experts in strict ascending e order.
        n_act = compact_range([&](int e, int&, int pos) -> bool {
            if (pos < 0) return two_stage[e] != 0;
            s_active_e[pos] = static_cast<uint16_t>(e);
            return true;
        });
        __syncthreads();

        // All 16 warps classify active SB experts in parallel and scatter each
        // active expert's CSR edges (in ascending peer order) into s_edge_*.
        for (int idx = warp; idx < n_act; idx += Warps) {
            const int e = read_uniform(static_cast<int>(s_active_e[idx]));
            const int owner = e / Slots;
            const int loc = e - owner * Slots;

            const auto peers = cells.template classify<true>(e, owner, Slots, rank, lane, n_valid);
            const int fan = peers.fan;
            if (!fan) {
                if (lane == 0) s_act_meta[idx] = 0u;
                continue;
            }

            // Tally each peer's exact global Phase 0 relay pull work across all
            // eligible SB experts so Phase 2 waits on lightest-loaded relays first.
            for (int r = lane; r < R; r += 32) {
                if ((peers.mask >> r) & 1ULL) atomicAdd_block(&s_p0_load[r], fan - 1);
            }

            const bool i_am_owner = (owner == rank && loc < local_count);
            const bool i_am_relay = (peers.my_slot >= 0);
            if (!i_am_owner && !i_am_relay) {
                // Eligible on other ranks (counts toward collective n_elig), not local.
                if (lane == 0) s_act_meta[idx] = static_cast<uint32_t>(fan);
                continue;
            }

            int edge_base = 0;
            if (lane == 0) {
                edge_base = atomicAdd_block(&s_n_edges, fan);
                s_act_meta[idx] = peers.pack(rank);
                s_act_ebase[idx] = static_cast<uint16_t>(edge_base);
            }
            edge_base = read_uniform(__shfl_sync(0xffffffffu, edge_base, 0));

            cells.scatter(e, owner, Slots, lane, n_valid, peers.mask,
                          s_edge_peer + edge_base, s_edge_slot + edge_base);
        }
    }
    __syncthreads();

    if (warp != 0) return;

    int n_elig = 0;
    int n_own = 0;
    int n_rel = 0;
    int n_edges = any_sb ? s_n_edges : 0;
    if (any_sb && lane == 0) {
        // Reconstruct s_own[] and s_rel[] in strict ascending e order in O(n_act)
        // before s_act_meta[] is reused as the direct-expert count table below.
        for (int idx = 0; idx < n_act; ++idx) {
            const uint32_t meta = s_act_meta[idx];
            const int fan = static_cast<int>(meta & 0xffu);
            if (fan == 0) continue;
            ++n_elig;
            const int e = static_cast<int>(s_active_e[idx]);
            const int owner = e / Slots;
            const int loc = e - owner * Slots;
            const int my_slot = static_cast<int>(meta >> 16) - 1;
            const bool i_am_owner = (owner == rank && loc < local_count);
            const bool i_am_relay = (my_slot >= 0);
            if (i_am_owner) {
                s_own[n_own++] = {static_cast<uint16_t>(loc), s_act_ebase[idx],
                                  static_cast<uint8_t>(fan), {0, 0, 0}};
            }
            if (i_am_relay) {
                const int my_idx = static_cast<int>((meta >> 8) & 0xffu);
                s_rel[n_rel++] = {static_cast<uint16_t>(my_slot), s_act_ebase[idx],
                                  static_cast<uint8_t>(owner), static_cast<uint8_t>(my_idx),
                                  static_cast<uint8_t>(fan), 0};
            }
        }
    }
    __syncwarp();

    // Reuse dead s_act_meta[0..local_count-1] as a 32-lane warp-parallel direct-expert
    // count table (bit 31 sentinel excludes SB-owned experts without a separate bitset).
    n_own = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(n_own), 0));
    int n_dir = 0;
    if (n_valid > 0 && local_count > 0) {
        for (int l = lane; l < local_count; l += 32) s_act_meta[l] = 0u;
        __syncwarp();
        for (int i = lane; i < n_own; i += 32) s_act_meta[s_own[i].local_expert] = 0x80000000u;
        __syncwarp();
        unsigned has_dir = 0u;
        for (int k = lane; k < n_valid; k += 32) {
            const int e = static_cast<int>(cells.expert[k]);
            if (!any_sb || (e >= first_id && e < last_id)) {
                const int loc = e - first_id;
                if ((s_act_meta[loc] & 0x80000000u) == 0u) {
                    atomicAdd_block(&s_act_meta[loc], 1u);
                    has_dir = 1u;
                }
            }
        }
        if (warp_redux_or_b32(has_dir) != 0u) {
            for (int base = 0; base < local_count; base += 32) {
                const int l = base + lane;
                const uint32_t cnt = (l < local_count) ? s_act_meta[l] : 0u;
                const bool is_dir = (l < local_count) && (cnt > 0u) && ((cnt & 0x80000000u) == 0u);
                const unsigned mask = fast_ballot_sync(is_dir);
                if (l < local_count && !is_dir) s_act_meta[l] = 0u;
                unsigned bits = mask;
                while (bits != 0u) {
                    const int b = static_cast<int>(ctz_b32(bits));
                    bits &= bits - 1u;
                    const int c = static_cast<int>(warp_bcast_u32(cnt, b));
                    if (lane == 0) {
                        const int ll = base + b;
                        s_dir[n_dir] = {static_cast<uint16_t>(ll), static_cast<uint16_t>(n_edges),
                                        0, static_cast<uint16_t>(R)};
                        s_act_meta[ll] = static_cast<uint32_t>(n_dir + 1);
                    }
                    n_edges += c;
                    ++n_dir;
                }
            }
            __syncwarp();
        }
    }

    if (lane != 0) return;

    // Scatter direct (peer, slot) edges from compacted plan cells.
    if (n_dir > 0) {
        for (int k = 0; k < n_valid; ++k) {
            const int e = static_cast<int>(cells.expert[k]);
            if (!any_sb || (e >= first_id && e < last_id)) {
                const int idx1 = static_cast<int>(s_act_meta[e - first_id]);
                if (idx1 > 0) {
                    SbGradDirTask& dt = s_dir[idx1 - 1];
                    const int cell = static_cast<int>(cells.cell[k]);
                    const int peer = cell / Slots;
                    const int sl = cell - peer * Slots;
                    const int pos = static_cast<int>(dt.edge_base) + static_cast<int>(dt.cnt);
                    s_edge_peer[pos] = static_cast<uint8_t>(peer);
                    s_edge_slot[pos] = static_cast<uint16_t>(sl);
                    if (dt.cnt == 0) dt.first_peer = static_cast<uint16_t>(peer);
                    dt.cnt += 1;
                }
            }
        }
    }
    for (int i = 1; i < n_dir; ++i) {
        const SbGradDirTask cur = s_dir[i];
        const int key = (static_cast<int>(cur.first_peer) - rank - 1 + R) % R;
        int j = i - 1;
        while (j >= 0 && ((static_cast<int>(s_dir[j].first_peer) - rank - 1 + R) % R) > key) {
            s_dir[j + 1] = s_dir[j];
            --j;
        }
        s_dir[j + 1] = cur;
    }

    sched_buf[kSchedRecvStride] = recv_stride;
    sched_buf[kSchedRecvBase] = sb_flag_off;
    sched_buf[kSchedBarrierOff] = barrier_off;
    // Reset the fused-epilogue CTA arrival counter on its own 128B-aligned cache
    // line. Safe on every CUDA Graph replay because plan runs strictly before exec.
    sched_buf[kSchedExitCounter] = 0;

    SbExecOp* ops = reinterpret_cast<SbExecOp*>(sched_buf + kSbSchedHeaderWords);
    int n_ops = 0;
    auto push_op = [&](const SbExecOp& op) {
        if (n_ops >= kMaxSbOps) device_trap();
        st_sb_op_v4(&ops[n_ops++], op);
    };

    // Emit flat execution schedule:
    //   Phase 0 (RELAY_LOCAL) -> Phase 1 (DIRECT) -> Phase 2 (LOCAL_RETURN).
    // Shared fused-then-unfused wave walker keeps Phase 0 and Phase 2 sync_seq
    // ordering 1-to-1 lockstep by construction.
    auto emit_sb_waves = [&](const auto* tasks, int n_tasks, auto emit_wave) {
        for (int ti = 0; ti < n_tasks; ++ti) {
            const int fan = static_cast<int>(tasks[ti].fan);
            const int W = sb_wave_count(R, TotalStripes, fan, Warps, exec_blocks, n_elig);
            if (sb_fuse_3proj_slice(Projections, W, TotalStripes, fan)) {
                emit_wave(ti, 3, 0, 1);
            }
        }
        for (int p = 0; p < Projections; ++p) {
            for (int ti = 0; ti < n_tasks; ++ti) {
                const int fan = static_cast<int>(tasks[ti].fan);
                const int W = sb_wave_count(R, TotalStripes, fan, Warps, exec_blocks, n_elig);
                if (sb_fuse_3proj_slice(Projections, W, TotalStripes, fan)) continue;
                for (int w = 0; w < W; ++w) {
                    emit_wave(ti, p, w, W);
                }
            }
        }
    };

    // Phase 0: RELAY_LOCAL.
    emit_sb_waves(s_rel, n_rel, [&](int ti, int proj_arg, int w, int W) {
        const int fan = static_cast<int>(s_rel[ti].fan);
        const int my_idx = static_cast<int>(s_rel[ti].my_idx);
        const int owner = static_cast<int>(s_rel[ti].owner);
        const int my_slot = static_cast<int>(s_rel[ti].my_slot);
        const int edge_base = static_cast<int>(s_rel[ti].edge_base);
        const int st0 = (TotalStripes * my_idx) / fan;
        const int st1 = (TotalStripes * (my_idx + 1)) / fan;
        const int relay_stripes = st1 - st0;
        const int stripe_off = st0 * 128;

        for (int step = 1; step < fan; ) {
            const int rem = fan - step;
            const int take = (rem >= 3) ? 3 : rem;
            const bool is_last = (step + take >= fan);
            int idx0 = my_idx + step; if (idx0 >= fan) idx0 -= fan;
            const int p0 = static_cast<int>(s_edge_peer[edge_base + idx0]);
            const int s0 = static_cast<int>(s_edge_slot[edge_base + idx0]);
            int p1 = 0, s1 = 0, p2 = 0, s2 = 0;
            if (take >= 2) {
                int idx1 = my_idx + step + 1; if (idx1 >= fan) idx1 -= fan;
                p1 = static_cast<int>(s_edge_peer[edge_base + idx1]);
                s1 = static_cast<int>(s_edge_slot[edge_base + idx1]);
            }
            if (take == 3) {
                int idx2 = my_idx + step + 2; if (idx2 >= fan) idx2 -= fan;
                p2 = static_cast<int>(s_edge_peer[edge_base + idx2]);
                s2 = static_cast<int>(s_edge_slot[edge_base + idx2]);
            }
            int sseq = 0;
            if (is_last) {
                sseq = static_cast<int>(static_cast<unsigned>(local_flags[sent_base + owner]) + 1u);
                local_flags[sent_base + owner] = sseq;
            }
            SbExecOp op;
            op.meta = pack_sb_op_meta(take, proj_arg, true, false, is_last, owner, w, W, p0, p1);
            op.dst_and_p2 = (static_cast<uint32_t>(my_slot) << 16) | (static_cast<uint32_t>(p2) & 63u);
            op.slots01 = (static_cast<uint32_t>(s1) << 16) | static_cast<uint32_t>(s0);
            op.slot2 = static_cast<uint32_t>(s2);
            op.stripe_off = stripe_off;
            op.n_stripes = relay_stripes;
            op.sync_seq = sseq;
            op.pad = 0;
            push_op(op);
            step += take;
        }
    });

    // Phase 1: DIRECT (non-SB owned experts in peer-staggered expert order).
    // On small matrices, fuse all three projections into one op per peer chunk.
    for (int ti = 0; ti < n_dir; ++ti) {
        const int cnt = static_cast<int>(s_dir[ti].cnt);
        const int loc = static_cast<int>(s_dir[ti].local_expert);
        const int edge_base = static_cast<int>(s_dir[ti].edge_base);
        const int p_begin = FuseDirect3Proj ? 3 : 0;
        const int p_end = FuseDirect3Proj ? 4 : Projections;
        for (int p = p_begin; p < p_end; ++p) {
            for (int jj = 0; jj < cnt; ) {
                const int p0 = static_cast<int>(s_edge_peer[edge_base + jj]);
                const int s0 = static_cast<int>(s_edge_slot[edge_base + jj]);
                int mode = 0, take = 1, p1 = 0, s1 = 0, p2 = 0, s2 = 0;
                if (p0 != rank) {
                    mode = 1;
                    if (jj + 1 < cnt && static_cast<int>(s_edge_peer[edge_base + jj + 1]) != rank) {
                        p1 = static_cast<int>(s_edge_peer[edge_base + jj + 1]);
                        s1 = static_cast<int>(s_edge_slot[edge_base + jj + 1]);
                        mode = take = 2;
                        if (jj + 2 < cnt && static_cast<int>(s_edge_peer[edge_base + jj + 2]) != rank) {
                            p2 = static_cast<int>(s_edge_peer[edge_base + jj + 2]);
                            s2 = static_cast<int>(s_edge_slot[edge_base + jj + 2]);
                            mode = take = 3;
                        }
                    }
                }
                SbExecOp op;
                op.meta = pack_sb_op_meta(mode, p, false, false, false, 0, 0, 1, p0, p1);
                op.dst_and_p2 = (static_cast<uint32_t>(loc) << 16) | (static_cast<uint32_t>(p2) & 63u);
                op.slots01 = (static_cast<uint32_t>(s1) << 16) | static_cast<uint32_t>(s0);
                op.slot2 = static_cast<uint32_t>(s2);
                op.stripe_off = 0;
                op.n_stripes = TotalStripes;
                op.sync_seq = 0;
                op.pad = 0;
                push_op(op);
                jj += take;
            }
        }
    }

    // Waiting on a busy relay first stalls the entire CTA. Prefer relays
    // with less Phase 0 work, using peer rotation to break ties.
    emit_sb_waves(s_own, n_own, [&](int ti, int proj_arg, int w, int W) {
        const int fan = static_cast<int>(s_own[ti].fan);
        const int edge_base = static_cast<int>(s_own[ti].edge_base);
        const int loc = static_cast<int>(s_own[ti].local_expert);
        uint8_t ord[64];
        for (int k = 0; k < fan; ++k) {
            ord[k] = static_cast<uint8_t>((k + ti) % fan);
        }
        for (int i = 1; i < fan; ++i) {
            const uint8_t cur = ord[i];
            const int key = s_p0_load[s_edge_peer[edge_base + cur]];
            int j = i - 1;
            while (j >= 0 && s_p0_load[s_edge_peer[edge_base + ord[j]]] > key) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = cur;
        }
        for (int k = 0; k < fan; ++k) {
            const int j = static_cast<int>(ord[k]);
            const int relay = static_cast<int>(s_edge_peer[edge_base + j]);
            const int rslot = static_cast<int>(s_edge_slot[edge_base + j]);
            const int st0 = (TotalStripes * j) / fan;
            const int st1 = (TotalStripes * (j + 1)) / fan;
            const int relay_stripes = st1 - st0;
            const int eseq = static_cast<int>(static_cast<unsigned>(local_flags[exp_base + relay]) + 1u);
            local_flags[exp_base + relay] = eseq;
            SbExecOp op;
            op.meta = pack_sb_op_meta(1, proj_arg, false, true, false, relay, w, W, relay, 0);
            op.dst_and_p2 = static_cast<uint32_t>(loc) << 16;
            op.slots01 = static_cast<uint32_t>(rslot);
            op.slot2 = 0u;
            op.stripe_off = st0 * 128;
            op.n_stripes = relay_stripes;
            op.sync_seq = eseq;
            op.pad = 0;
            push_op(op);
        }
    });

    sched_buf[kSchedNumOps] = n_ops;
    sched_buf[kSchedInvBlocks] = static_cast<int>(0xffffffffu / static_cast<unsigned>(exec_blocks));
}

// Split stripes using the reciprocal from the plan. Two waves subdivide
// each CTA's own range so all wave counts preserve stripe ownership.
template <int Warps, bool CanFuse3Proj>
__device__ __forceinline__ void compute_sb_cta_range(
        uint32_t m, int n_stripes, bool is_fused,
        unsigned ubid, unsigned ublocks, unsigned inv_blocks, int& r0, int& r1) {
    if constexpr (CanFuse3Proj) {
        if (is_fused) {
            expert_transfer::split_range_fast(3u * static_cast<unsigned>(n_stripes), ubid, inv_blocks, ublocks, r0, r1);
            return;
        }
    }
    const int w = static_cast<int>((m >> 14) & 3u);
    const int W = static_cast<int>((m >> 16) & 7u);
    constexpr int Group = Warps * 6;
    const unsigned g6 = static_cast<unsigned>(n_stripes) / Group;
    if (g6 >= ublocks * static_cast<unsigned>(W)) {
        int b_g0, b_g1;
        expert_transfer::split_range_fast(g6, ubid, inv_blocks, ublocks, b_g0, b_g1);
        int wg0 = b_g0, wg1 = b_g1;
        if (W == 2) {
            const int mid = (b_g1 - b_g0) >> 1;
            if (w == 0) wg1 = b_g0 + mid;
            else wg0 = b_g0 + mid;
        }
        r0 = wg0 * Group;
        r1 = (ubid == ublocks - 1u && w == W - 1) ? n_stripes : (wg1 * Group);
    } else {
        // sb_wave_count only emits W == 2 when min_g6 >= blocks * 2, so W == 1 here.
        expert_transfer::split_range_fast(static_cast<unsigned>(n_stripes), ubid, inv_blocks, ublocks, r0, r1);
    }
}

// ExecFilter 0 runs the whole schedule. For overlapping outputs, run relay
// work once (1), then serialize direct and return work by projection (2..4).
// Only the final pass needs the exit rank barrier before clearing slots.
template <int R, int Slots, long long Matrix, int Projections, int Threads, int ExecFilter = 0>
__global__ __launch_bounds__(Threads, 4) void grad_reduce_sb_exec_impl(
        float* __restrict__ grad0, float* __restrict__ pool0, long long stride0,
        float* __restrict__ grad1, float* __restrict__ pool1, long long stride1,
        float* __restrict__ grad2, float* __restrict__ pool2, long long stride2,
        int* __restrict__ sched_buf, int* __restrict__ meta_buf, long long meta_stride, int rank) {
    static_assert(R >= 2 && R <= 64);
    static_assert(Matrix >= 128 && Matrix % 128 == 0 && Matrix <= (1LL << 30));
    static_assert(Projections == 1 || Projections == 3);
    static_assert(Threads == 512);
    static_assert(ExecFilter >= 0 && ExecFilter <= 4);
    using namespace expert_transfer;

    constexpr int Warps = Threads / 32;
    constexpr int TotalStripes = static_cast<int>(Matrix / 128);
    constexpr bool CanFuse3Proj = sb_can_fuse_3proj(Projections, TotalStripes, R);
    constexpr bool RunExitBarrier = (ExecFilter == 0 || ExecFilter == 4);
    constexpr int TargetProj = (ExecFilter >= 2) ? (ExecFilter - 2) : -1;

    const int tid = static_cast<int>(threadIdx.x);
    // Keep warp-derived offsets in vector registers. Using read_uniform here
    // exceeds the 96 scalar registers available at four CTAs per SM.
    const int warp = tid >> 5;
    const int super_phase = ((static_cast<int>(blockIdx.x) >> 2) + (static_cast<int>(blockIdx.x) & 3)) & 3;

    // Stage the descriptors in shared memory to keep the hot loop spill-free.
    __shared__ float* s_grads[3];
    __shared__ float* s_pools[3];
    __shared__ long long s_strides[3];
    __shared__ int* s_meta_buf;
    __shared__ long long s_meta_stride;
    if (tid == 0) {
        s_meta_buf = meta_buf;
        s_meta_stride = meta_stride;
        if constexpr (Projections == 3) {
            s_grads[0] = grad0; s_pools[0] = pool0; s_strides[0] = stride0;
            s_grads[1] = grad1; s_pools[1] = pool1; s_strides[1] = stride1;
            s_grads[2] = grad2; s_pools[2] = pool2; s_strides[2] = stride2;
        }
    }
    __syncthreads();

    const int n_ops = read_uniform(sched_buf[kSchedNumOps]);
    if (n_ops > 0) {
        const SbExecOp* __restrict__ ops = reinterpret_cast<const SbExecOp*>(sched_buf + kSbSchedHeaderWords);

#pragma unroll 1
        for (int op_idx = 0; op_idx < n_ops; ++op_idx) {
            const uint32_t m0 = read_uniform(ops[op_idx].meta);
            const bool dip0 = ((m0 >> 5) & 1u) != 0u;
            if constexpr (ExecFilter == 1) {
                if (!dip0) continue;
            } else if constexpr (ExecFilter >= 2) {
                if (dip0) continue;
            }

            const int op_proj = static_cast<int>((m0 >> 3) & 3u);
            if constexpr (Projections == 3 && ExecFilter >= 2) {
                if (op_proj != 3 && op_proj != TargetProj) continue;
            }

            if constexpr (ExecFilter != 1) {
                if (((m0 >> 6) & 1u) != 0u) {
                    // The entire CTA waits for the same relay sequence.
                    const int sync_peer = static_cast<int>((m0 >> 8) & 63u);
                    const int bid = static_cast<int>(blockIdx.x);
                    const int blocks = static_cast<int>(gridDim.x);
                    const int* fp = s_meta_buf + static_cast<long long>(rank) * s_meta_stride
                                  + sched_buf[kSchedRecvBase]
                                  + (sync_peer * blocks + bid) * sched_buf[kSchedRecvStride];
                    const unsigned expected = static_cast<unsigned>(read_uniform(ops[op_idx].sync_seq));
                    const long long t0 = clock64_ptx();
                    while (static_cast<int>(static_cast<unsigned>(ld_acquire_sys_s32(fp)) - expected) < 0) {
                        if (clock64_ptx() - t0 >= BARRIER_TIMEOUT_CYCLES) device_trap();
                    }
                }
            }

            const bool is_fused = CanFuse3Proj && (op_proj == 3);
            int r0, r1;
            compute_sb_cta_range<Warps, CanFuse3Proj>(
                m0, read_uniform(ops[op_idx].n_stripes), is_fused,
                static_cast<unsigned>(blockIdx.x), static_cast<unsigned>(gridDim.x),
                static_cast<unsigned>(read_uniform(sched_buf[kSchedInvBlocks])), r0, r1);

            auto exec_proj = [&](int p) {
                int seg0 = r0, seg1 = r1;
                if (is_fused) {
                    const int n_st = read_uniform(ops[op_idx].n_stripes);
                    const int start = p * n_st;
                    seg0 = r0 > start ? r0 - start : 0;
                    seg1 = r1 < start + n_st ? r1 - start : n_st;
                }
                if (seg0 >= seg1) return;
                const SbExecOp* __restrict__ op_ptr = ops + op_idx;
                const uint32_t m = read_uniform(op_ptr->meta);
                const int mode = static_cast<int>(m & 7u);
                const bool dst_is_pool = ((m >> 5) & 1u) != 0u;
                const long long soff = static_cast<long long>(read_uniform(op_ptr->stripe_off));
                const uint32_t dp2 = read_uniform(op_ptr->dst_and_p2);
                const int dst_slot = static_cast<int>(dp2 >> 16);
                const uint32_t s01 = read_uniform(op_ptr->slots01);
                const int p0 = static_cast<int>((m >> 19) & 63u);
                const int s0 = static_cast<int>(s01 & 0xffffu);

                float* grad_p = grad0;
                float* pool_p = pool0;
                long long stride_p = stride0;
                if constexpr (Projections == 3) {
                    grad_p = s_grads[p];
                    pool_p = s_pools[p];
                    stride_p = s_strides[p];
                }
                float* __restrict__ dst = dst_is_pool
                    ? (pool_p + static_cast<long long>(rank) * stride_p
                       + static_cast<long long>(dst_slot) * Matrix + soff)
                    : (grad_p + static_cast<long long>(dst_slot) * Matrix + soff);
                const float* __restrict__ src0 = pool_p + static_cast<long long>(p0) * stride_p
                                                 + static_cast<long long>(s0) * Matrix + soff;
                if (mode == 0) {
                    reduce_range<0, Warps>(dst, seg0, seg1, warp, super_phase, src0);
                } else if (mode == 1) {
                    reduce_range<1, Warps>(dst, seg0, seg1, warp, super_phase, src0);
                } else {
                    const int p1 = static_cast<int>((m >> 25) & 63u);
                    const int s1 = static_cast<int>(s01 >> 16);
                    const float* __restrict__ src1 = pool_p + static_cast<long long>(p1) * stride_p
                                                     + static_cast<long long>(s1) * Matrix + soff;
                    if (mode == 2) {
                        reduce_range<2, Warps>(dst, seg0, seg1, warp, super_phase, src0, src1);
                    } else {
                        const int p2 = static_cast<int>(dp2 & 63u);
                        const int s2 = static_cast<int>(read_uniform(op_ptr->slot2) & 0xffffu);
                        const float* __restrict__ src2 = pool_p + static_cast<long long>(p2) * stride_p
                                                         + static_cast<long long>(s2) * Matrix + soff;
                        reduce_range<3, Warps>(dst, seg0, seg1, warp, super_phase, src0, src1, src2);
                    }
                }
            };

            if constexpr (ExecFilter >= 2) {
                exec_proj(TargetProj);
            } else if constexpr (!CanFuse3Proj) {
                exec_proj(Projections == 1 ? 0 : op_proj);
            } else {
                const int p_start = is_fused ? 0 : op_proj;
                const int p_end = is_fused ? 3 : op_proj + 1;
#pragma unroll 1
                for (int p = p_start; p < p_end; ++p) exec_proj(p);
            }

            if constexpr (ExecFilter == 0 || ExecFilter == 1) {
                const uint32_t ms = read_uniform(ops[op_idx].meta);
                if (((ms >> 7) & 1u) != 0u) {
                    const int sync_peer = static_cast<int>((ms >> 8) & 63u);
                    __threadfence_system();
                    __syncthreads();
                    if (tid == 0) {
                        const int bid = static_cast<int>(blockIdx.x);
                        const int blocks = static_cast<int>(gridDim.x);
                        int* owner_flag = s_meta_buf + static_cast<long long>(sync_peer) * s_meta_stride
                                          + sched_buf[kSchedRecvBase]
                                          + (rank * blocks + bid) * sched_buf[kSchedRecvStride];
                        st_release_sys_s32(owner_flag, ops[op_idx].sync_seq);
                    }
                }
            }
        }
    }

    // Fused epilogue cross-rank barrier (replaces standalone launch_inter_rank_sync).
    // Every CTA (including n_ops == 0) completes its prior remote reads and local
    // writes at system scope, arrives on the local CTA counter sched_buf[kSchedExitCounter],
    // and the unique last CTA acquires all sibling CTAs' arrivals, resets the counter,
    // and runs printf-free rank_barrier<false> before clear launches next on this stream.
    if constexpr (RunExitBarrier) {
        __threadfence_system();
        __syncthreads();
        __shared__ int s_is_last;
        if (tid == 0) {
            const int blocks = static_cast<int>(gridDim.x);
            const int prev = atom_add_release_gpu(&sched_buf[kSchedExitCounter], 1);
            s_is_last = (prev == blocks - 1) ? 1 : 0;
            if (prev == blocks - 1) {
                (void)ld_acquire_gpu_s32(&sched_buf[kSchedExitCounter]);
                sched_buf[kSchedExitCounter] = 0;
            }
        }
        __syncthreads();
        if (read_uniform(s_is_last)) {
            rank_barrier<false>(s_meta_buf, s_meta_stride,
                                read_uniform(sched_buf[kSchedBarrierOff]), rank, R, Threads, tid);
        }
    }
}

// Direct-only fallback for launches outside SB plan bounds (e.g. R == 1,
// R > 64, E > 4096, Matrix not 512B-aligned, or two_stage == nullptr).
// Multiple CTAs per SM keep peer reads in flight. No block can wait for
// another block to be scheduled: the rank barrier is a separate launch.
template <int R, int Slots, long long Matrix, int Projections, int Threads>
__global__ __launch_bounds__(Threads, 4) void grad_reduce_impl(
        float* grad0, const float* pool0, long long stride0,
        float* grad1, const float* pool1, long long stride1,
        float* grad2, const float* pool2, long long stride2,
        const int* plan, int rank, int local_count) {
    static_assert(Matrix > 0 && Matrix % 32 == 0,
                  "gradient expert projection physical size must be a positive multiple of 128 bytes");
    static_assert(Projections == 1 || Projections == 3);
    constexpr int Cap = (R * Slots <= 512) ? 512 : ((R * Slots <= 1024) ? 1024 : ((R * Slots <= 2048) ? 2048 : 512));
    __shared__ expert_transfer::FullGradRows<Threads, Cap> rows;
    __shared__ float* s_grads[3];
    __shared__ const float* s_pools[3];
    __shared__ long long s_strides[3];

    if constexpr (Projections == 3) {
        if (threadIdx.x == 0) {
            s_grads[0] = grad0; s_pools[0] = pool0; s_strides[0] = stride0;
            s_grads[1] = grad1; s_pools[1] = pool1; s_strides[1] = stride1;
            s_grads[2] = grad2; s_pools[2] = pool2; s_strides[2] = stride2;
        }
    }

    int tile_pos = 0;
    do {
        const int n = rows.template collect_batch<R, Slots>(plan, tile_pos, R * Slots, rank, local_count);
        const int nh = rows.num_heads;
        for (int h = 0; h < nh; ++h) {
            const int first = rows.order[h];
            if constexpr (Projections == 1) {
                expert_transfer::reduce_row<Matrix, Threads, Cap>(
                    grad0, pool0, stride0, rank, rows, first, n);
            } else {
#pragma unroll 1
                for (int p = 0; p < 3; ++p) {
                    expert_transfer::reduce_row<Matrix, Threads, Cap>(
                        s_grads[p], s_pools[p], s_strides[p], rank, rows, first, n);
                }
            }
        }
        if constexpr (R * Slots <= Cap) break;
        if (nh != 0 && tile_pos < R * Slots)
            __syncthreads();
    } while (tile_pos < R * Slots);
}

// All peers finished reading before this kernel runs. Only the consumed
// slots of the local physical rank are cleared. Leave gaps and padding alone.
template <int Slots, long long Matrix, int Projections>
__global__ void grad_reduce_clear_impl(float* pool0, float* pool1, float* pool2,
                                      const int* plan, int rank) {
    static_assert(Matrix > 0 && Matrix % 32 == 0,
                  "gradient expert projection physical size must be a positive multiple of 128 bytes");
    const int lane = threadIdx.x & 31;
    const int* row_plan = plan + static_cast<long long>(rank) * Slots;
    for (int base = 0; base < Slots; base += 32) {
        const int slot = base + lane;
        unsigned mask = __ballot_sync(0xffffffffu, slot < Slots && row_plan[slot] >= 0);
        while (mask) {
            const long long offset = static_cast<long long>(base + __ffs(mask) - 1) * Matrix;
            expert_transfer::clear_slot_projs<Matrix, Projections>(pool0, pool1, pool2, offset);
            mask &= mask - 1;
        }
    }
}

}  // namespace moonep
