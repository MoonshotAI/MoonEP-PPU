#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep::combine_detail {

using BF16 = __ppu_bfloat16;

// BF16 occupies the high 16 bits of FP32. Preserve those bits, including
// NaN payloads that the native HGCC conversion would canonicalize.
__device__ __forceinline__ float widen(BF16 value) {
    return __uint_as_float(static_cast<unsigned>(__bfloat16_as_ushort(value)) << 16);
}

__device__ __forceinline__ float2 widen(__ppu_bfloat162 pair) {
    return make_float2(widen(pair.x), widen(pair.y));
}

// A warp moves 32 words per stripe. A full window issues four adjacent
// 512-byte requests to cover all four ICN links on the issuing die. Keep
// the lane layout through the reduction and store (word i -> lane + 32*i).
template <int Words>
__device__ __forceinline__ uint4 load_stripe(const BF16* ptr, bool remote) {
    if constexpr (Words == 4) {
        uint4 v;
        if (remote)
            bulk_load_remote(v, ptr);
        else
            bulk_load(v, ptr);
        return v;
    } else if constexpr (Words == 2) {
        uint2 v = remote ? __ppu_remote_load_bulk_ncp_b32x2(ptr, 0)
                         : __ppu_global_ldcv_bulk_b32x2(ptr);
        return make_uint4(v.x, v.y, 0, 0);
    } else {
        unsigned v = remote ? __ppu_remote_load_bulk_ncp_b32(ptr, 0)
                            : __ppu_global_ldcv_bulk_b32(ptr);
        return make_uint4(v, 0, 0, 0);
    }
}

template <int Words>
__device__ __forceinline__ void store_stripe(BF16* ptr, uint4 v) {
    if constexpr (Words == 4)
        bulk_store_local(ptr, v);
    else if constexpr (Words == 2)
        __ppu_global_stwt_bulk_b32x2(ptr, make_uint2(v.x, v.y));
    else
        __ppu_global_stwt_bulk_b32(ptr, v.x);
}

// Statically index all registers. Only the inner chunk and word loops are
// unrolled; retaining K rows of loaded values would spill on long routes.
template <int Words, int Chunks>
struct Accumulator {
    static constexpr int kElems = 64 * Words;
    float2 sums[Chunks][Words];

    template <int C>
    __device__ __forceinline__ void add_chunk(uint4 value) {
        const auto* packed = reinterpret_cast<const __ppu_bfloat162*>(&value);
        #pragma unroll
        for (int i = 0; i < Words; ++i) {
            const float2 v = widen(packed[i]);
            sums[C][i].x += v.x;
            sums[C][i].y += v.y;
        }
    }

    __device__ __forceinline__ void add(uint4 value) {
        static_assert(Chunks == 1);
        add_chunk<0>(value);
    }

    template <bool Initialize>
    __device__ __forceinline__ void consume(const BF16* row, bool remote) {
        uint4 data[Chunks];
        #pragma unroll
        for (int c = 0; c < Chunks; ++c)
            data[c] = load_stripe<Words>(row + c * kElems, remote);
        accumulate<Initialize>(data);
    }

    template <bool Initialize>
    __device__ __forceinline__ void accumulate(const uint4 (&data)[Chunks]) {
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            const auto* packed = reinterpret_cast<const __ppu_bfloat162*>(&data[c]);
            #pragma unroll
            for (int i = 0; i < Words; ++i) {
                const float2 value = widen(packed[i]);
                if constexpr (Initialize) {
                    sums[c][i] = value;
                } else {
                    sums[c][i].x += value.x;
                    sums[c][i].y += value.y;
                }
            }
        }
    }

    __device__ __forceinline__ void store(BF16* row) const {
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            uint4 data{};
            auto* packed = reinterpret_cast<__ppu_bfloat162*>(&data);
            #pragma unroll
            for (int i = 0; i < Words; ++i)
                packed[i] = __float22bfloat162_rn(sums[c][i]);
            store_stripe<Words>(row + c * kElems, data);
        }
    }
};

template <bool InPlace, int Words, int Chunks, class Rows>
__device__ __forceinline__ void reduce_bulk(BF16* out, const BF16* in, Rows rows) {
    Accumulator<Words, Chunks> acc{};
    if constexpr (InPlace)
        acc.template consume<true>(out, false);
    #pragma unroll 1
    while (rows.valid()) {
        bool remote;
        const long long offset = rows.next(remote);
        acc.template consume<false>(in + offset, remote);
    }
    acc.store(out);
}

// Each warp handles a disjoint interval of a row. Width is fixed per kernel,
// so neither a short row nor a final partial window reads the next row.
template <int H, bool Bulk>
struct Windows {
    static_assert(H > 0);
    static constexpr int kWords = H % 256 == 0 ? 4 : H % 128 == 0 ? 2 : 1;
    static constexpr int kChunk = 64 * kWords;
    static constexpr int kElems = Bulk ? 4 * kChunk : 32;
    static constexpr int kCount = (H + kElems - 1) / kElems;

    template <bool InPlace, class Rows>
    __device__ static __forceinline__ void reduce(BF16* out, const BF16* in, int window, Rows rows) {
        const int col = window * kElems;
        if constexpr (Bulk) {
            static_assert(H % kChunk == 0);
            constexpr int tail = H / kChunk % 4;
            if constexpr (tail != 0) {
                if (window == kCount - 1) {
                    reduce_bulk<InPlace, kWords, tail>(out + col, in + col, rows);
                    return;
                }
            }
            if constexpr (H >= kElems)
                reduce_bulk<InPlace, kWords, 4>(out + col, in + col, rows);
        } else {
            // All lanes participate in the route shuffles, including the
            // inactive columns of the final warp on an odd-width row.
            const int h = col + (threadIdx.x & 31);
            float acc = 0.0f;
            if constexpr (InPlace) {
                if (h < H)
                    acc = widen(out[h]);
            }
            #pragma unroll 1
            while (rows.valid()) {
                bool remote;
                const long long offset = rows.next(remote);
                if (h < H) {
                    // A peer can reuse this slot on every graph replay.
                    unsigned short bits;
                    asm volatile("ld.global.cv.u16 %0, [%1];"
                                 : "=h"(bits) : "l"(in + offset + h) : "memory");
                    acc += widen(__ushort_as_bfloat16(bits));
                }
            }
            if (h < H)
                out[h] = __float2bfloat16_rn(acc);
        }
    }
};

}  // namespace moonep::combine_detail
