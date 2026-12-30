#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep {
namespace planning_detail {

// Keep shared accesses relative to this symbol so the compiler can use
// tsm.ld / tsm.st without generic address-space conversion.
extern __shared__ __align__(16) int kPlanSmem[];

template <bool IsSmem>
struct SpSlice {
    int* g;
    int off;

    __device__ __forceinline__ int& operator[](int i) const {
        if constexpr (IsSmem) return kPlanSmem[off + i];
        else return g[off + i];
    }
    __device__ __forceinline__ int ld_cg(int i) const {
        if constexpr (IsSmem) return kPlanSmem[off + i];
        else return ld_global_cg_s32(g + off + i);
    }
    __device__ __forceinline__ SpSlice operator+(int delta) const {
        return {g, off + delta};
    }
    __device__ __forceinline__ unsigned& u32(int i) const {
        if constexpr (IsSmem) return reinterpret_cast<unsigned*>(kPlanSmem)[off + i];
        else return reinterpret_cast<unsigned*>(g)[off + i];
    }
    __device__ __forceinline__ void atom_or_u32(int i, unsigned mask) const {
        if constexpr (IsSmem) atomicOr_block(reinterpret_cast<unsigned*>(kPlanSmem) + off + i, mask);
        else atom_or_relaxed_gpu_b32(reinterpret_cast<unsigned*>(g) + off + i, mask);
    }
    __device__ __forceinline__ int atom_add_s32(int i, int val) const {
        if constexpr (IsSmem) return atomicAdd_block(kPlanSmem + off + i, val);
        else return atom_add_relaxed_gpu_s32(g + off + i, val);
    }
};

// Compact per-rank receipt list table: stores slots [0, s_cap) per rank in
// kPlanSmem (pure tsm.ld / tsm.st) when IsSmem is true, spilling transparently
// to global g_ids/g_amts[r * E + j] if any rank temporarily exceeds s_cap.
template <bool IsSmem>
struct ReceiptTable {
    int* g_ids;
    int* g_amts;
    int E;
    int s_ids_off;
    int s_amts_off;
    int s_cap;

    __device__ __forceinline__ int get_id(int r, int j) const {
        if constexpr (IsSmem) {
            if (j < s_cap) return kPlanSmem[s_ids_off + r * s_cap + j];
        }
        return g_ids[static_cast<long long>(r) * E + j];
    }
    __device__ __forceinline__ int get_amt(int r, int j) const {
        if constexpr (IsSmem) {
            if (j < s_cap) return kPlanSmem[s_amts_off + r * s_cap + j];
        }
        return g_amts[static_cast<long long>(r) * E + j];
    }
    __device__ __forceinline__ void set_id(int r, int j, int v) const {
        if constexpr (IsSmem) {
            if (j < s_cap) {
                kPlanSmem[s_ids_off + r * s_cap + j] = v;
                return;
            }
        }
        g_ids[static_cast<long long>(r) * E + j] = v;
    }
    __device__ __forceinline__ void set_amt(int r, int j, int v) const {
        if constexpr (IsSmem) {
            if (j < s_cap) {
                kPlanSmem[s_amts_off + r * s_cap + j] = v;
                return;
            }
        }
        g_amts[static_cast<long long>(r) * E + j] = v;
    }
    __device__ __forceinline__ void add_amt(int r, int j, int delta) const {
        if constexpr (IsSmem) {
            if (j < s_cap) {
                kPlanSmem[s_amts_off + r * s_cap + j] += delta;
                return;
            }
        }
        g_amts[static_cast<long long>(r) * E + j] += delta;
    }
    __device__ __forceinline__ int index_of(int r, int size, int expert) const {
        for (int i = 0; i < size; ++i) {
            if (get_id(r, i) == expert) return i;
        }
        return -1;
    }
};

constexpr int kInf = 2147483647;

// Rank, expert, and control table column indices.
enum RdCol { RD_CAP = 0, RD_DELTA = 1, RD_PEAK = 2, RD_LARGEST = 3, RD_LENGTH = 4, RD_INVALID = 5 };
enum EdCol { ED_COUNT = 0, ED_SORTED = 1, ED_KEPT = 2, ED_FAN = 3 };
enum CtrlCol { CTRL_POST_NEEDED = 0, CTRL_OVERFLOW = 1 };
enum RouteCursorCol { RC_INTERVALS = 0, RC_NEXT_WT = 1 };

// Single-domain placement scratch layout.
enum PlaceRankCol {
    RW_BAL = 0, RW_RECEIPTS = 1, RW_OPEN = 2,
    RW_INITIAL = 3, RW_TOP = 4, RW_TOTAL_STOCK = 5, RW_RCAP = 6,
    RW_FIRST_ID = 7, RW_FIRST_N = 8, RW_SIZE = 9
};

__device__ __forceinline__ int align4(int x) { return (x + 3) & ~3; }
__device__ __forceinline__ int place_scratch_words(int R, int E) { return 3 * E + 11 * R + 4; }
__device__ __forceinline__ int merge_scratch_words(int R, int E, int slots) {
    const int a = R + E + slots, b = 3 * R + 2 * slots;
    return a > b ? a : b;
}
__device__ __forceinline__ int rail_scratch_words(int R, int E) { return 2 * E + R + 2; }
__device__ __forceinline__ int layout_scratch_words(int E, int warps) { return 3 * E + warps; }

// Exact magic multiply for unsigned / 17 across all 32-bit values (17 * 0xf0f0f0f1 == 2^36 + 1).
__device__ __forceinline__ int pack_stripe17_qr(int total) {
    const unsigned u = static_cast<unsigned>(total);
    const unsigned tq = __umulhi(u, 0xf0f0f0f1u) >> 4;
    const unsigned tr = u - tq * 17u;
    return static_cast<int>((tq << 5) | tr);
}

__device__ __forceinline__ int stripe17_index(unsigned ord, unsigned tq, unsigned tr) {
    const unsigned row = __umulhi(ord, 0xf0f0f0f1u) >> 4;
    const unsigned col = ord - row * 17u;
    return static_cast<int>(col * tq + (col < tr ? col : tr) + row);
}

// Lexicographic tuple minimum helpers.
// Per-field scalar selects prevent LLVM from lowering struct ternaries to private-stack
// alloca + generic-address loads (eliminating stack spills across all solver loops).
struct Key2 { int a, b; };
struct Key3 { int a, b, c; };
struct Key6 { int a, b, c, d, e, f; };

__device__ __forceinline__ bool key_less(Key2 x, Key2 y) {
    return (x.a < y.a) || (x.a == y.a && x.b < y.b);
}
__device__ __forceinline__ bool key_less(Key3 x, Key3 y) {
    return (x.a < y.a) || (x.a == y.a && ((x.b < y.b) || (x.b == y.b && x.c < y.c)));
}
__device__ __forceinline__ bool key_less(Key6 x, Key6 y) {
    return (x.a < y.a) || (x.a == y.a && (
           (x.b < y.b) || (x.b == y.b && (
           (x.c < y.c) || (x.c == y.c && (
           (x.d < y.d) || (x.d == y.d && (
           (x.e < y.e) || (x.e == y.e && x.f < y.f)))))))));
}

__device__ __forceinline__ Key2 key_min(Key2 x, Key2 y) {
    const bool t = key_less(x, y);
    return {t ? x.a : y.a, t ? x.b : y.b};
}
__device__ __forceinline__ Key3 key_min(Key3 x, Key3 y) {
    const bool t = key_less(x, y);
    return {t ? x.a : y.a, t ? x.b : y.b, t ? x.c : y.c};
}
__device__ __forceinline__ Key6 key_min(Key6 x, Key6 y) {
    const bool t = key_less(x, y);
    return {t ? x.a : y.a, t ? x.b : y.b, t ? x.c : y.c, t ? x.d : y.d, t ? x.e : y.e, t ? x.f : y.f};
}

__device__ __forceinline__ Key2 warp_key(Key2 k) {
    fast_warpsync();
    const int va = warp_redux_min_s32_nosync(k.a);
    const int vb = warp_redux_min_s32_nosync(k.a == va ? k.b : kInf);
    return {va, vb};
}
__device__ __forceinline__ Key3 warp_key(Key3 k) {
    fast_warpsync();
    const int va = warp_redux_min_s32_nosync(k.a);
    bool eq = (k.a == va);
    const int vb = warp_redux_min_s32_nosync(eq ? k.b : kInf);
    eq = eq && (k.b == vb);
    const int vc = warp_redux_min_s32_nosync(eq ? k.c : kInf);
    return {va, vb, vc};
}
__device__ __forceinline__ Key6 warp_key(Key6 k) {
    fast_warpsync();
    const int va = warp_redux_min_s32_nosync(k.a);
    bool eq = (k.a == va);
    const int vb = warp_redux_min_s32_nosync(eq ? k.b : kInf);
    eq = eq && (k.b == vb);
    const int vc = warp_redux_min_s32_nosync(eq ? k.c : kInf);
    eq = eq && (k.c == vc);
    const int vd = warp_redux_min_s32_nosync(eq ? k.d : kInf);
    eq = eq && (k.d == vd);
    const int ve = warp_redux_min_s32_nosync(eq ? k.e : kInf);
    eq = eq && (k.e == ve);
    const int vf = warp_redux_min_s32_nosync(eq ? k.f : kInf);
    return {va, vb, vc, vd, ve, vf};
}

// 64-bit unsigned warp max reduction using inline shfl_down (exact, overflow-free, uniform result).
template <int Width>
__device__ __forceinline__ unsigned long long warp_max_u64(unsigned long long v) {
    constexpr int Start = (Width <= 1) ? 0 : (Width <= 2) ? 1 : (Width <= 4) ? 2
                        : (Width <= 8) ? 4 : (Width <= 16) ? 8 : 16;
    fast_warpsync();
    #pragma unroll
    for (int d = Start; d > 0; d >>= 1) {
        const unsigned lo = __ppu_shfl_down_b32(static_cast<unsigned>(v), d, 0x3e0);
        const unsigned hi = __ppu_shfl_down_b32(static_cast<unsigned>(v >> 32), d, 0x3e0);
        const unsigned long long o = static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
        if (o > v) v = o;
    }
    const unsigned rlo = read_uniform(static_cast<unsigned>(v));
    const unsigned rhi = read_uniform(static_cast<unsigned>(v >> 32));
    return static_cast<unsigned long long>(rlo) | (static_cast<unsigned long long>(rhi) << 32);
}

struct Routes {
    const int* topk;
    const int* tpe;
    const int* shards;
    int experts, real, k;
    long long stride_s, stride_k;

    __device__ __forceinline__ int count(int slot) const {
        const int e = shards ? shards[slot] : slot;
        return e < 0 ? 0 : tpe[e];
    }

    __device__ __forceinline__ bool is_flat_unsharded() const {
        return stride_s == k && stride_k == 1 && shards == nullptr;
    }

    template <bool FlatUnsharded>
    __device__ __forceinline__ int slot(int i, unsigned& any_bad) const {
        long long off = i;
        if constexpr (!FlatUnsharded) {
            if (stride_s != k || stride_k != 1) {
                off = static_cast<long long>(i / k) * stride_s + static_cast<long long>(i % k) * stride_k;
            }
        }
        const int e = topk[off];
        const bool bad = static_cast<unsigned>(e) >= static_cast<unsigned>(real);
        any_bad |= static_cast<unsigned>(bad);
        if constexpr (FlatUnsharded) return bad ? 0 : e;
        if (bad) return 0;
        return shards ? shards[experts + e] : e;
    }
};

// ============================================================================
// Receipt list helpers
// ============================================================================

template <bool IsSmem>
__device__ __forceinline__ void append_receipt(
        SpSlice<IsSmem> rd, int R, const ReceiptTable<IsSmem>& receipts,
        int r, int expert, int n) {
    const int length = rd[RD_LENGTH * R + r];
    const int j = receipts.index_of(r, length, expert);
    if (j < 0) {
        receipts.set_id(r, length, expert);
        receipts.set_amt(r, length, n);
        rd[RD_LENGTH * R + r] = length + 1;
    } else {
        receipts.add_amt(r, j, n);
    }
}

template <bool IsSmem>
__device__ __forceinline__ void remove_receipt(
        SpSlice<IsSmem> rd, int R, const ReceiptTable<IsSmem>& receipts,
        int r, int idx) {
    const int size = rd[RD_LENGTH * R + r] - 1;
    for (int j = idx; j < size; ++j) {
        receipts.set_id(r, j, receipts.get_id(r, j + 1));
        receipts.set_amt(r, j, receipts.get_amt(r, j + 1));
    }
    rd[RD_LENGTH * R + r] = size;
}

// ============================================================================
// Phase B1b. Local and global placement use the same ordering and tie-breaks.
// ============================================================================

template <int R, bool IsSmem>
__device__ __forceinline__ void write_rank_stats(
        SpSlice<IsSmem> rd, int r, int quota, int capacity, int lo, int hi) {
    const long long total = (static_cast<long long>(hi) << 16) + lo;
    const bool invalid = quota < 0 || quota > capacity || total < 0 || total > static_cast<long long>(R) * capacity;
    rd[RD_CAP * R + r] = quota;
    rd[RD_INVALID * R + r] = invalid;
    rd[RD_DELTA * R + r] = static_cast<int>(total) - quota;
    rd[RD_LENGTH * R + r] = 0;
}

template <int R, bool IsSmem>
__device__ __forceinline__ void sort_rank_experts(
        SpSlice<IsSmem> rd, SpSlice<IsSmem> ed, int r, int slots, int first, int step) {
    const int E = R * slots;
    const int start = r * slots;
    const auto cnt = ed + (ED_COUNT * E + start);
    const int slots4 = slots & ~3;
    for (int slot = first; slot < slots; slot += step) {
        const int n = cnt.ld_cg(slot);
        int pos = 0;
        int j = 0;
        for (; j < slots4; j += 4) {
            const int o0 = cnt.ld_cg(j + 0);
            const int o1 = cnt.ld_cg(j + 1);
            const int o2 = cnt.ld_cg(j + 2);
            const int o3 = cnt.ld_cg(j + 3);
            pos += ((o0 > n) || (o0 == n && (j + 0) < slot)) ? 1 : 0;
            pos += ((o1 > n) || (o1 == n && (j + 1) < slot)) ? 1 : 0;
            pos += ((o2 > n) || (o2 == n && (j + 2) < slot)) ? 1 : 0;
            pos += ((o3 > n) || (o3 == n && (j + 3) < slot)) ? 1 : 0;
        }
        for (; j < slots; ++j) {
            const int o = cnt.ld_cg(j);
            pos += ((o > n) || (o == n && j < slot)) ? 1 : 0;
        }
        ed[ED_SORTED * E + start + pos] = start + slot;
        if (pos == 0) {
            rd[RD_LARGEST * R + r] = start + slot;
            rd[RD_PEAK * R + r] = n;
        }
    }
}

// In the global fallback one CTA computes the rank's totals and sort.
template <int R, int Threads>
__device__ __forceinline__ void owner_stats_cta_global(
        int r, int slots, int capacity, const int* quotas,
        int* rd, int* ed, int tid) {
    constexpr int Warps = Threads / 32;
    const int E = R * slots;
    const int start = r * slots;
    const int warp = read_uniform(tid >> 5);
    const int lane = tid & 31;
    const int q_r = quotas[r];
    SpSlice<false> global_rd{rd, 0};

    const int* cnt = ed + ED_COUNT * E + start;
    long long subtotal = 0;
    for (int slot = tid; slot < slots; slot += Threads) {
        subtotal += static_cast<long long>(ld_global_cg_s32(cnt + slot));
    }
    const int wlo = warp_redux_add_s32(static_cast<int>(subtotal & 65535LL));
    const int whi = warp_redux_add_s32(static_cast<int>(subtotal >> 16));
    if (lane == 0) {
        kPlanSmem[warp] = wlo;
        kPlanSmem[32 + warp] = whi;
    }
    __syncthreads();

    if (warp == 0) {
        const int tlo = warp_redux_add_s32(lane < Warps ? kPlanSmem[lane] : 0);
        const int thi = warp_redux_add_s32(lane < Warps ? kPlanSmem[32 + lane] : 0);
        if (lane == 0) {
            write_rank_stats<R>(global_rd, r, q_r, capacity, tlo, thi);
        }
    }
    sort_rank_experts<R>(global_rd, SpSlice<false>{ed, 0}, r, slots, tid, Threads);
    __syncthreads();
}

// ============================================================================
// Phase B2: resolve_targets for D == 1
// ============================================================================

template <int R, bool IsSmem>
__device__ __forceinline__ void prepare_d1_warp(SpSlice<IsSmem> rd, SpSlice<IsSmem> ctrl, int lane) {
    constexpr int Chunks = (R + 31) / 32;
    int room[Chunks], cap[Chunks], delta[Chunks];
    long long wide_load = 0, wide_quota = 0;
    int invalid = 0;
    #pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int r = c * 32 + lane;
        if (r < R) {
            const int qr = rd.ld_cg(RD_CAP * R + r);
            const int dr = rd.ld_cg(RD_DELTA * R + r);
            const int ld = dr + qr;
            cap[c] = qr;
            delta[c] = dr;
            room[c] = (qr > ld) ? (qr - ld) : 0;
            wide_load += static_cast<long long>(ld);
            wide_quota += static_cast<long long>(qr);
            invalid |= rd.ld_cg(RD_INVALID * R + r);
        } else {
            cap[c] = 0; delta[c] = 0; room[c] = 0;
        }
    }
    const long long tot_load =
        (static_cast<long long>(warp_redux_add_s32(static_cast<int>(wide_load >> 16))) << 16)
        + static_cast<long long>(warp_redux_add_s32(static_cast<int>(wide_load & 65535LL)));
    const long long tot_quota =
        (static_cast<long long>(warp_redux_add_s32(static_cast<int>(wide_quota >> 16))) << 16)
        + static_cast<long long>(warp_redux_add_s32(static_cast<int>(wide_quota & 65535LL)));
    invalid = warp_redux_max_s32(invalid);
    if (invalid != 0 || tot_load > tot_quota) device_trap();

    long long slack = tot_quota - tot_load;
    while (slack > 0) {
        Key2 best{kInf, kInf};
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            const int r = c * 32 + lane;
            if (r < R && room[c] > 0) best = key_min(Key2{room[c], r}, best);
        }
        const Key2 win = warp_key(best);
        if (win.b == kInf) device_trap();
        const int take = (static_cast<long long>(win.a) < slack) ? win.a : static_cast<int>(slack);
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            const int r = c * 32 + lane;
            if (r == win.b) {
                room[c] -= take;
                cap[c] -= take;
                delta[c] += take;
            }
        }
        slack -= take;
    }

    #pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int r = c * 32 + lane;
        if (r < R) {
            rd[RD_CAP * R + r] = cap[c];
            rd[RD_DELTA * R + r] = delta[c];
        }
    }
    if (lane == 0) {
        ctrl[CTRL_POST_NEEDED] = 0;
        ctrl[CTRL_OVERFLOW] = 0;
    }
}

// ============================================================================
// Phase B3a: single-domain placement (carry_isolated + settle)
// ============================================================================

// 32-lane warp shift maintaining descending sorted sv_arr = (stock << 1) | exported.
template <bool IsSmem>
__device__ __forceinline__ void sift_down_sv_warp(
        SpSlice<IsSmem> labels, SpSlice<IsSmem> sv_arr, SpSlice<IsSmem> nz_arr,
        int r, int slots, int pos_w, int e, unsigned new_v, int lane) {
    const int base = r * slots;
    const int old_nz = read_uniform(nz_arr[r]);
    int shift = 0;
    if (new_v == 0u) {
        shift = (old_nz - 1) - pos_w;
    } else {
        for (int p = pos_w + 1 + lane; p < old_nz; p += 32) {
            const unsigned vn = sv_arr.u32(base + p) >> 1;
            const int nxt = labels[base + p];
            if (vn > new_v || (vn == new_v && nxt < e)) ++shift;
        }
        shift = warp_redux_add_s32(shift);
    }
    const int new_pos = pos_w + shift;
    const unsigned new_sv = (new_v << 1) | 1u;
    if (shift == 0) {
        if (lane == 0) sv_arr.u32(base + pos_w) = new_sv;
    } else {
        for (int blk = pos_w + 1; blk <= new_pos; blk += 32) {
            const int p = blk + lane;
            const int lv = (p <= new_pos) ? labels[base + p] : 0;
            const unsigned sv = (p <= new_pos) ? sv_arr.u32(base + p) : 0u;
            fast_warpsync();
            if (p <= new_pos) { labels[base + p - 1] = lv; sv_arr.u32(base + p - 1) = sv; }
            if (blk + 32 <= new_pos) fast_warpsync();
        }
        if (lane == 0) { labels[base + new_pos] = e; sv_arr.u32(base + new_pos) = new_sv; }
    }
    if (new_v == 0u && lane == 0) nz_arr[r] = old_nz - 1;
}

template <bool IsSmem>
__device__ __forceinline__ void resort_multi_sv_warp(
        SpSlice<IsSmem> labels, SpSlice<IsSmem> sv_arr, SpSlice<IsSmem> nz_arr,
        int r, int slots, int num_labels, int e_last, unsigned v_last, int lane) {
    const int base = r * slots;
    const int old_nz = read_uniform(nz_arr[r]);
    const int rem_nz = old_nz - num_labels;
    int before_last = 0;
    for (int k = lane; k < rem_nz; k += 32) {
        if (v_last > 0u) {
            const unsigned vn = sv_arr.u32(base + num_labels + k) >> 1;
            const int nxt = labels[base + num_labels + k];
            if (vn > v_last || (vn == v_last && nxt < e_last)) ++before_last;
        }
    }
    before_last = warp_redux_add_s32(before_last);
    const int ins = (v_last > 0u) ? before_last : (rem_nz + 1);
    for (int blk = 0; blk < rem_nz; blk += 32) {
        const int k = blk + lane;
        const int lv = (k < rem_nz) ? labels[base + num_labels + k] : 0;
        const unsigned sv = (k < rem_nz) ? sv_arr.u32(base + num_labels + k) : 0u;
        fast_warpsync();
        if (k < rem_nz) {
            const int d = k < ins ? k : k + 1;
            labels[base + d] = lv;
            sv_arr.u32(base + d) = sv;
        }
        if (blk + 32 < rem_nz) fast_warpsync();
    }
    if (lane == 0) {
        if (v_last > 0u) { labels[base + ins] = e_last; sv_arr.u32(base + ins) = (v_last << 1) | 1u; }
        nz_arr[r] = rem_nz + (v_last > 0u ? 1 : 0);
    }
}

template <int R, bool Relay>
__device__ __forceinline__ unsigned long long choose_leaf_d1(
        const int* mag, const int* aux, const int* state, int n, int lane) {
    constexpr int Chunks = (R + 31) / 32;
    unsigned long long choice = 0ULL;
    #pragma unroll
    for (int j = 0; j < Chunks; ++j) {
        const int i = lane + 32 * j;
        if (i < R && state[j] < 0 && mag[j] <= n) {
            // Exact overflow-free 64-bit encoding:
            // bit 63: relay_ok; bits [20..62]: need (>0); bits [0..19]: i + 1
            unsigned long long code =
                (static_cast<unsigned long long>(static_cast<unsigned>(mag[j])) << 20)
                | static_cast<unsigned long long>(static_cast<unsigned>(i + 1));
            if constexpr (Relay) {
                if (n <= aux[j]) code |= (1ULL << 63);
            }
            if (code > choice) choice = code;
        }
    }
    return warp_max_u64<R>(choice);
}

template <int R>
__device__ __forceinline__ unsigned long long choose_peel_leaf_d1(
        const int* mag, const int* top_r, const int* cap_r, const int* state,
        int rem_left, int chain_sum, int lane) {
    constexpr int Chunks = (R + 31) / 32;
    unsigned long long choice = 0ULL;
    #pragma unroll
    for (int j = 0; j < Chunks; ++j) {
        const int li = lane + 32 * j;
        if (li < R && state[j] < 0 && mag[j] <= rem_left &&
            chain_sum <= top_r[j] && chain_sum + mag[j] <= cap_r[j]) {
            const unsigned long long c64 =
                (static_cast<unsigned long long>(static_cast<unsigned>(mag[j])) << 20)
                | static_cast<unsigned long long>(static_cast<unsigned>(li + 1));
            if (c64 > choice) choice = c64;
        }
    }
    return warp_max_u64<R>(choice);
}

template <bool IsSmem>
__device__ __forceinline__ void carry_receipt_d1(SpSlice<IsSmem> rw, int R, int e, int t, int n, int lane) {
    if (lane == 0) {
        rw[RW_FIRST_ID * R + t] = e;
        rw[RW_FIRST_N * R + t] = n;
        rw[RW_SIZE * R + t] = 1;
    }
    fast_warpsync();
}

template <int R, bool IsSmem>
__device__ __forceinline__ void pass_leaves_d1(
        SpSlice<IsSmem> labels, SpSlice<IsSmem> rw, int slots,
        const int* mag, const int* aux, int* state,
        int& e, int& n, bool& paid, int lane) {
    constexpr int Chunks = (R + 31) / 32;
    bool done = false;
    paid = false;
    while (n > 0 && !done) {
        const unsigned long long code = choose_leaf_d1<R, true>(mag, aux, state, n, lane);
        if (code == 0ULL) {
            done = true;
        } else {
            const int i = static_cast<int>(code & 0xfffffULL) - 1;
            const int amount = static_cast<int>((code >> 20) & 0x7ffffffffffULL);
            const bool relay = (code >> 63) != 0ULL;
            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                if (lane + 32 * j == i) state[j] = 0;
            }
            carry_receipt_d1(rw, R, e, i, relay ? n : amount, lane);
            n -= amount;
            paid = !relay;
            if (relay) {
                e = read_uniform(labels[i * slots]);
                done = true;
            }
        }
    }
}

template <int R, bool IsSmem>
__device__ __forceinline__ bool carry_isolated_d1(
        SpSlice<IsSmem> stock, SpSlice<IsSmem> labels, SpSlice<IsSmem> rw, int slots,
        int& multi_ship, int lane) {
    constexpr int Chunks = (R + 31) / 32;
    // Compact 5-array state per chunk (donors: state=+1, mag=d, aux=tot_stock;
    // leaves: state=-1, mag=-d, aux=min(cap, top+need)).
    int state[Chunks], cap_r[Chunks], mag[Chunks], top_r[Chunks], aux[Chunks];
    int nd = 0, max_leaf = 0, max_peak = 0;
    #pragma unroll
    for (int j = 0; j < Chunks; ++j) {
        const int r = lane + 32 * j;
        const bool member = (r < R);
        const int d = member ? rw[RW_INITIAL * R + r] : 0;
        const int top = member ? rw[RW_TOP * R + r] : 0;
        const int cap = member ? rw[RW_RCAP * R + r] : 0;
        const bool donor = member && (d > 0);
        const bool leaf = member && (d < 0);
        state[j] = donor ? 1 : (leaf ? -1 : 0);
        cap_r[j] = cap;
        mag[j] = donor ? d : (leaf ? -d : 0);
        top_r[j] = top;
        const int lim = (cap < top - d) ? cap : (top - d);
        aux[j] = donor ? rw[RW_TOTAL_STOCK * R + r] : (leaf ? lim : 0);
        nd += donor ? 1 : 0;
        if (leaf && -d > max_leaf) max_leaf = -d;
        if (member && top > max_peak) max_peak = top;
    }
    multi_ship = 0;
    // Sound fast-reject: every parcel in _carry_parcels (distribute, peel, or final
    // drain) has size <= max_r peak[r], so if any leaf needs more than max_r peak[r],
    // carry_isolated_d1 is mathematically guaranteed to fail.
    if (warp_redux_max_s32(max_leaf) > warp_redux_max_s32_nosync(max_peak)) {
        return false;
    }
    nd = warp_redux_add_s32_nosync(nd);
    int e = 0, n = 0;
    bool good = true, paid = false;

    while (good && nd > 0) {
        const bool multicast = paid;
        // Minimizing (top_r - d_r, -d_r, r) directly is bitwise identical to
        // the rank-sorted donor key while eliminating the O(R^2) SMEM loop.
        Key3 best{kInf, kInf, kInf};
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const int r = lane + 32 * j;
            if (state[j] > 0 && n <= cap_r[j] &&
                mag[j] + n <= (multicast ? top_r[j] : aux[j])) {
                best = key_min(Key3{top_r[j] - mag[j], -mag[j], r}, best);
            }
        }
        const int r = warp_key(best).c;
        if (r == kInf) {
            good = false;
        } else {
            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                if (lane + 32 * j == r) state[j] = 0;
            }
            if (n > 0) carry_receipt_d1(rw, R, e, r, n, lane);
            int out = read_uniform(rw[RW_INITIAL * R + r]) + n;
            int peel_idx = 1;
            const int r_top = read_uniform(rw[RW_TOP * R + r]);
            while (out > r_top && good) {
                multi_ship = 1;
                if (peel_idx >= slots) {
                    good = false;
                } else {
                    const int peel_e = read_uniform(labels[r * slots + peel_idx]);
                    const int se = read_uniform(stock[peel_e]);
                    const int budget = (se < out) ? se : out;
                    ++peel_idx;
                    if (budget <= 0) {
                        good = false;
                    } else {
                        int chain_sum = 0;
                        int prev = -1;
                        int rem_left = budget;
                        bool peeling = true;
                        while (out - chain_sum > r_top && rem_left > 0 && peeling) {
                            const unsigned long long code = choose_peel_leaf_d1<R>(
                                mag, top_r, cap_r, state, rem_left, chain_sum, lane);
                            if (code != 0ULL) {
                                const int sel = static_cast<int>(code & 0xfffffULL) - 1;
                                const int amt = static_cast<int>((code >> 20) & 0x7ffffffffffULL);
                                #pragma unroll
                                for (int j = 0; j < Chunks; ++j) {
                                    if (lane + 32 * j == sel) state[j] = 0;
                                }
                                if (prev >= 0) {
                                    carry_receipt_d1(rw, R, read_uniform(labels[sel * slots]), prev, chain_sum, lane);
                                }
                                prev = sel;
                                chain_sum += amt;
                                rem_left -= amt;
                            } else {
                                if (prev >= 0) {
                                    carry_receipt_d1(rw, R, peel_e, prev, chain_sum, lane);
                                    out -= chain_sum;
                                    chain_sum = 0;
                                    prev = -1;
                                }
                                const unsigned long long code2 = choose_leaf_d1<R, false>(mag, aux, state, rem_left, lane);
                                if (code2 == 0ULL) {
                                    peeling = false;
                                } else {
                                    const int sel2 = static_cast<int>(code2 & 0xfffffULL) - 1;
                                    const int amt2 = static_cast<int>((code2 >> 20) & 0x7ffffffffffULL);
                                    #pragma unroll
                                    for (int j = 0; j < Chunks; ++j) {
                                        if (lane + 32 * j == sel2) state[j] = 0;
                                    }
                                    carry_receipt_d1(rw, R, peel_e, sel2, amt2, lane);
                                    rem_left -= amt2;
                                    out -= amt2;
                                }
                            }
                        }
                        if (prev >= 0) {
                            carry_receipt_d1(rw, R, peel_e, prev, chain_sum, lane);
                            out -= chain_sum;
                        }
                        if (rem_left == budget) good = false;
                    }
                }
            }
            if (good) {
                e = read_uniform(labels[r * slots]);
                n = out;
                pass_leaves_d1<R>(labels, rw, slots, mag, aux, state, e, n, paid, lane);
            }
        }
        --nd;
    }

    if (good) {
        while (n > 0) {
            const int prev_n = n;
            pass_leaves_d1<R>(labels, rw, slots, mag, aux, state, e, n, paid, lane);
            if (n >= prev_n) break;
        }
    }

    bool settled = false;
    if (good) {
        int total = 0;
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            if (state[j] < 0) total += mag[j];
        }
        if (warp_redux_add_s32(total) == n) {
            settled = true;
            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                const int t = lane + 32 * j;
                if (t < R && state[j] < 0) {
                    rw[RW_FIRST_ID * R + t] = e;
                    rw[RW_FIRST_N * R + t] = mag[j];
                    rw[RW_SIZE * R + t] = 1;
                }
            }
        }
    }
    fast_warpsync();
    if (!settled) {
        for (int t = lane; t < R; t += 32) rw[RW_SIZE * R + t] = 0;
        fast_warpsync();
    }
    return settled;
}

template <int R, bool IsSmem>
__device__ __forceinline__ bool settle_single_labels_d1(
        SpSlice<IsSmem> stock, SpSlice<IsSmem> exported, SpSlice<IsSmem> rw,
        SpSlice<IsSmem> rd, int slots, int capacity, int lane) {
    const int slot_bits = 32 - __clz(slots > 1 ? static_cast<unsigned>(slots - 1) : 1u);
    const int slot_mask = (1 << slot_bits) - 1;
    const int stride = slot_mask + 1;
    if (R > 128 || static_cast<long long>(R) * capacity > static_cast<long long>(kInf / stride)) {
        return false;
    }
    constexpr int Chunks = (R + 31) / 32;
    int balances[Chunks], receipts[Chunks], opened[Chunks], largest[Chunks], largest_open[Chunks];
    #pragma unroll
    for (int j = 0; j < Chunks; ++j) {
        const int r = 32 * j + lane;
        if (r < R) {
            balances[j] = rw[RW_BAL * R + r];
            receipts[j] = rw[RW_RECEIPTS * R + r];
            opened[j] = rw[RW_OPEN * R + r];
            // O(1) init from already-sorted rd[RD_PEAK] / rd[RD_LARGEST] (exported[*] == 0 initially).
            const int peak_slot = rd.ld_cg(RD_LARGEST * R + r) - r * slots;
            largest[j] = rd.ld_cg(RD_PEAK * R + r) * stride + (slot_mask - peak_slot);
            largest_open[j] = -1;
        } else {
            balances[j] = 0; receipts[j] = 0; opened[j] = 0;
            largest[j] = -1; largest_open[j] = -1;
        }
    }
    bool done = false, active = true;
    while (active) {
        Key3 sink{kInf, kInf, kInf};
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const int i = 32 * j + lane;
            if (i < R && balances[j] < 0) {
                sink = key_min(Key3{-2 * receipts[j] + (opened[j] == 0 ? 1 : 0), balances[j], i}, sink);
            }
        }
        sink = warp_key(sink);
        const int t = sink.c;
        if (t == kInf) {
            done = true;
            active = false;
        } else {
            const int need = -sink.b;
            Key3 donor{kInf, kInf, kInf};
            int chosen = 0;
            #pragma unroll
            for (int j = 0; j < Chunks; ++j) {
                const int i = 32 * j + lane;
                if (i < R && balances[j] > 0 && (largest[j] >> slot_bits) >= need) {
                    const bool fresh = (largest_open[j] < (need << slot_bits));
                    const int after = balances[j] - need;
                    const int priority = 2 * (opened[j] + (fresh ? 1 : 0))
                                       + ((after < 0 && receipts[j] > 0) ? 1 : 0);
                    const int abs_after = after < 0 ? -after : after;
                    donor = key_min(Key3{priority, abs_after, i}, donor);
                    if (donor.c == i) chosen = fresh ? largest[j] : largest_open[j];
                }
            }
            const int winner = warp_key(donor).c;
            if (winner == kInf) {
                active = false;
            } else {
                chosen = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(chosen), winner & 31));
                const int r = winner;
                const int e = r * slots + (slot_mask - (chosen & slot_mask));
                fast_warpsync();
                // Every sink in settle_single_labels_d1 starts with RW_SIZE == 0 and
                // transitions directly to balance == 0 (never revisited), so a 1-receipt
                // SMEM write is provably exact without touching global ids/amounts.
                if (lane == 0) {
                    rw[RW_FIRST_ID * R + t] = e;
                    rw[RW_FIRST_N * R + t] = need;
                    rw[RW_SIZE * R + t] = 1;
                    stock[e] -= need;
                    rw[RW_BAL * R + r] -= need;
                    rw[RW_BAL * R + t] = 0;
                    rw[RW_RECEIPTS * R + t] += 1;
                    if (exported[e] == 0) {
                        exported[e] = 1;
                        rw[RW_OPEN * R + r] += 1;
                    }
                }
                fast_warpsync();
                // Recompute donor r's (top, used) directly from stock[]/exported[] in one
                // warp pass without maintaining labels[] (if we fall back to settle_d1_cta,
                // touched donor ranks are re-sorted in parallel across all warps).
                const int rem_bal = read_uniform(rw[RW_BAL * R + r]);
                int top = -1;
                int used = -1;
                if (rem_bal > 0) {
                    const int r_base = r * slots;
                    for (int slot = lane; slot < slots; slot += 32) {
                        const int x = r_base + slot;
                        const int key = (stock[x] << slot_bits) | (slot_mask - slot);
                        if (key > top) top = key;
                        if (exported[x] != 0 && key > used) used = key;
                    }
                    top = warp_redux_max_s32(top);
                    used = warp_redux_max_s32(used);
                }
                const int new_open = read_uniform(rw[RW_OPEN * R + r]);
                #pragma unroll
                for (int j = 0; j < Chunks; ++j) {
                    const int i = 32 * j + lane;
                    if (i == winner) {
                        balances[j] -= need;
                        opened[j] = new_open;
                        largest[j] = top;
                        largest_open[j] = used;
                    }
                    if (i == t) {
                        balances[j] = 0;
                        receipts[j] += 1;
                    }
                }
            }
        }
    }
    return done;
}

// First try settle_single_labels_d1 to avoid building and sifting sv_arr.
// If work remains, the general solver proceeds in two steps.
//  - All warps build sorted sv_arr = (stock << 1) | exported and nz_arr[] in parallel once
//    (multi-warp per dirty rank when Warps >= 2*R).
//  - Warp 0 runs the iterative solver 1-lane-per-rank with ZERO loop __syncthreads(),
//    register-cached (balances, receipts, opened_r, top_sv, open_sv, open_pos),
//    and the any_single zero-SMEM Key3 fast path.
template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void settle_d1_cta(
        SpSlice<IsSmem> stock, SpSlice<IsSmem> labels, SpSlice<IsSmem> exported, SpSlice<IsSmem> rw,
        SpSlice<IsSmem> nz_arr, SpSlice<IsSmem> sctrl,
        SpSlice<IsSmem> rd, const ReceiptTable<IsSmem>& rtbl,
        int slots, int capacity, int w_in_blk, int lane) {
    constexpr int Warps = Threads / 32;
    const int E = R * slots;
    const unsigned before = (1u << lane) - 1u;

    if (w_in_blk == 0) {
        const bool ssl_ok = settle_single_labels_d1<R, IsSmem>(
            stock, exported, rw, rd, slots, capacity, lane);
        if (lane == 0) sctrl[1] = ssl_ok ? 1 : 0;
    }
    __syncthreads();
    if (read_uniform(sctrl[1]) != 0) return;

    // Pack unsigned (stock[e] << 1) | exported[e] into sorted sv_arr[] (reusing `exported`,
    // which is dead after settle_d1) via temporary in-place pack in stock[] (overflow-free
    // for all 0 <= stock[e] <= INT_MAX). For any donor rank whose stock[] was modified by
    // settle_single_labels_d1, re-sort labels[]/sv_arr[] in parallel here.
    for (int e = w_in_blk * 32 + lane; e < E; e += Threads) {
        stock.u32(e) = (static_cast<unsigned>(stock[e]) << 1) | (exported.u32(e) & 1u);
    }
    __syncthreads();
    SpSlice<IsSmem> sv_arr = exported;
    constexpr int Wpr = (Warps >= 2 * R) ? (Warps / R) : 1;
    if constexpr (Wpr > 1) {
        const int my_r = w_in_blk / Wpr;
        if (my_r < R) {
            const int local_w = w_in_blk - my_r * Wpr;
            const int local_tid = local_w * 32 + lane;
            constexpr int LocalStep = Wpr * 32;
            const int base_r = my_r * slots;
            const bool dirty = (read_uniform(rw[RW_OPEN * R + my_r]) > 0)
                            && (read_uniform(rw[RW_BAL * R + my_r]) > 0);
            if (dirty) {
                for (int slot = local_tid; slot < slots; slot += LocalStep) {
                    const unsigned sv = stock.u32(base_r + slot);
                    const unsigned v = sv >> 1;
                    int pos = 0;
                    for (int j = 0; j < slots; ++j) {
                        const unsigned ov = stock.u32(base_r + j) >> 1;
                        pos += (ov > v || (ov == v && j < slot)) ? 1 : 0;
                    }
                    labels[base_r + pos] = base_r + slot;
                    sv_arr.u32(base_r + pos) = sv;
                }
            } else {
                for (int j = local_tid; j < slots; j += LocalStep) {
                    sv_arr.u32(base_r + j) = stock.u32(labels[base_r + j]);
                }
            }
        }
        __syncthreads();
        for (int e = w_in_blk * 32 + lane; e < E; e += Threads) {
            stock[e] = static_cast<int>(stock.u32(e) >> 1);
        }
        for (int r = w_in_blk; r < R; r += Warps) {
            const int base_r = r * slots;
            int nz_r = slots;
            for (int base = 0; base < slots; base += 32) {
                const int j = base + lane;
                const unsigned sv = (j < slots) ? sv_arr.u32(base_r + j) : 0u;
                const unsigned zm = fast_ballot_sync(j < slots && (sv >> 1) == 0u);
                if (nz_r == slots && zm != 0u) nz_r = base + ctz_b32(zm);
            }
            if (lane == 0) nz_arr[r] = nz_r;
        }
    } else {
        for (int r = w_in_blk; r < R; r += Warps) {
            const int base_r = r * slots;
            const bool dirty = (read_uniform(rw[RW_OPEN * R + r]) > 0)
                            && (read_uniform(rw[RW_BAL * R + r]) > 0);
            int nz_r = slots;
            if (dirty) {
                for (int slot = lane; slot < slots; slot += 32) {
                    const unsigned sv = stock.u32(base_r + slot);
                    const unsigned v = sv >> 1;
                    int pos = 0;
                    for (int j = 0; j < slots; ++j) {
                        const unsigned ov = stock.u32(base_r + j) >> 1;
                        pos += (ov > v || (ov == v && j < slot)) ? 1 : 0;
                    }
                    labels[base_r + pos] = base_r + slot;
                    sv_arr.u32(base_r + pos) = sv;
                }
                fast_warpsync();
                for (int base = 0; base < slots; base += 32) {
                    const int j = base + lane;
                    const unsigned sv = (j < slots) ? sv_arr.u32(base_r + j) : 0u;
                    const unsigned zm = fast_ballot_sync(j < slots && (sv >> 1) == 0u);
                    if (nz_r == slots && zm != 0u) nz_r = base + ctz_b32(zm);
                }
            } else {
                for (int base = 0; base < slots; base += 32) {
                    const int j = base + lane;
                    const unsigned sv = (j < slots) ? stock.u32(labels[base_r + j]) : 0u;
                    if (j < slots) sv_arr.u32(base_r + j) = sv;
                    const unsigned zm = fast_ballot_sync(j < slots && (sv >> 1) == 0u);
                    if (nz_r == slots && zm != 0u) nz_r = base + ctz_b32(zm);
                }
            }
            if (lane == 0) nz_arr[r] = nz_r;
        }
        __syncthreads();
        for (int e = w_in_blk * 32 + lane; e < E; e += Threads) {
            stock[e] = static_cast<int>(stock.u32(e) >> 1);
        }
    }
    __syncthreads();

    if (w_in_blk != 0) return;

    constexpr int Chunks = (R + 31) / 32;
    int balances[Chunks], receipts[Chunks], opened_r[Chunks];
    unsigned top_sv[Chunks], open_sv[Chunks];
    int open_pos[Chunks];
    #pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int r = c * 32 + lane;
        if (r < R) {
            balances[c] = rw[RW_BAL * R + r];
            receipts[c] = rw[RW_RECEIPTS * R + r];
            opened_r[c] = rw[RW_OPEN * R + r];
            const int nz_r = nz_arr[r];
            const int base_r = r * slots;
            top_sv[c] = (nz_r > 0) ? sv_arr.u32(base_r) : 0u;
            unsigned osv = 0u;
            int opos = -1;
            if (opened_r[c] > 0) {
                for (int j = 0; j < nz_r; ++j) {
                    const unsigned sv = sv_arr.u32(base_r + j);
                    if ((sv & 1u) != 0u) { osv = sv; opos = j; break; }
                }
            }
            open_sv[c] = osv;
            open_pos[c] = opos;
        } else {
            balances[c] = 0; receipts[c] = 0; opened_r[c] = 0;
            top_sv[c] = 0u; open_sv[c] = 0u; open_pos[c] = -1;
        }
    }

    bool active = true;
    while (active) {
        // (-receipts, opened==0 ? 1 : 0) packs losslessly into -2*receipts + (opened==0 ? 1 : 0).
        Key3 sink{kInf, kInf, kInf};
        #pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            const int t = c * 32 + lane;
            if (t < R && balances[c] < 0) {
                sink = key_min(Key3{-2 * receipts[c] + (opened_r[c] == 0 ? 1 : 0), balances[c], t}, sink);
            }
        }
        sink = warp_key(sink);
        const int t = sink.c;
        if (t == kInf) {
            active = false;
        } else {
            const int need = -sink.b;
            // If any donor satisfies `need` with 1 label (top_sv >> 1 >= need), its
            // (take<need=0, size=1) strictly dominates every multi-label or short donor,
            // letting all lanes skip SMEM reads and reduce Key6 to Key3.
            bool has_single = false;
            #pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                if (c * 32 + lane < R && balances[c] > 0 && static_cast<int>(top_sv[c] >> 1) >= need) {
                    has_single = true;
                }
            }
            int r, num_labels;
            int chosen_pos = 0;
            if (fast_any_sync(has_single)) {
                Key3 donor1{kInf, kInf, kInf};
                #pragma unroll
                for (int c = 0; c < Chunks; ++c) {
                    const int cand_r = c * 32 + lane;
                    if (cand_r < R && balances[c] > 0 && static_cast<int>(top_sv[c] >> 1) >= need) {
                        const unsigned tsv = top_sv[c];
                        int first_pos, opened_cnt;
                        if ((tsv & 1u) != 0u) {
                            first_pos = 0;
                            opened_cnt = 0;
                        } else if (static_cast<int>(open_sv[c] >> 1) >= need) {
                            first_pos = open_pos[c];
                            opened_cnt = 0;
                        } else {
                            first_pos = 0;
                            opened_cnt = 1;
                        }
                        const int after = balances[c] - need;
                        const int pri = 2 * (opened_r[c] + opened_cnt)
                                      + ((after < 0 && receipts[c] > 0) ? 1 : 0);
                        const int abs_after = after < 0 ? -after : after;
                        const Key3 dk{pri, abs_after, cand_r};
                        if (key_less(dk, donor1)) {
                            donor1 = dk;
                            chosen_pos = first_pos;
                        }
                    }
                }
                r = warp_key(donor1).c;
                num_labels = 1;
            } else {
                Key6 donor{kInf, kInf, kInf, kInf, kInf, kInf};
                #pragma unroll
                for (int c = 0; c < Chunks; ++c) {
                    const int cand_r = c * 32 + lane;
                    if (cand_r < R && balances[c] > 0) {
                        const int base_r = cand_r * slots;
                        const int nz_r = nz_arr[cand_r];
                        int total = 0, size = 0, opened_cnt = 0;
                        while (size < nz_r && total < need) {
                            const unsigned sv = sv_arr.u32(base_r + size);
                            total += static_cast<int>(sv >> 1);
                            if ((sv & 1u) == 0u) ++opened_cnt;
                            ++size;
                        }
                        int first_pos = 0;
                        const int take = (need < total) ? need : total;
                        if (size == 1 && opened_cnt != 0 && static_cast<int>(open_sv[c] >> 1) >= take) {
                            first_pos = open_pos[c];
                            opened_cnt = 0;
                        }
                        const int after = balances[c] - take;
                        const int abs_after = after < 0 ? -after : after;
                        const Key6 dk{
                            (take < need) ? 1 : 0,
                            size,
                            opened_r[c] + opened_cnt,
                            (after < 0 && receipts[c] > 0) ? 1 : 0,
                            abs_after,
                            cand_r
                        };
                        if (key_less(dk, donor)) {
                            donor = dk;
                            chosen_pos = first_pos;
                        }
                    }
                }
                const Key6 win = warp_key(donor);
                r = win.f;
                num_labels = win.b;
            }

            const int base_r = r * slots;
            const int old_size = read_uniform(rw[RW_SIZE * R + t]);
            const int first_id_t = (old_size > 0) ? read_uniform(rw[RW_FIRST_ID * R + t]) : -1;
            int paid_amt = 0;
            int open_delta = 0;

            if (num_labels == 1) {
                const int pos_w = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(chosen_pos), r & 31));
                const int e = read_uniform(labels[base_r + pos_w]);
                const unsigned sv = read_uniform(sv_arr.u32(base_r + pos_w));
                const int se = static_cast<int>(sv >> 1);
                const int amt = (need < se) ? need : se;
                const unsigned new_v = static_cast<unsigned>(se - amt);
                paid_amt = amt;
                open_delta = ((sv & 1u) == 0u) ? 1 : 0;
                int found_pos = (old_size > 0 && e == first_id_t) ? 0 : -1;
                if (found_pos < 0 && old_size > 1) {
                    for (int k = 1 + lane; k < old_size; k += 32) {
                        if (rtbl.get_id(t, k) == e) found_pos = k;
                    }
                    found_pos = warp_redux_max_s32(found_pos);
                }
                if (lane == 0) {
                    if (found_pos == 0) rw[RW_FIRST_N * R + t] += amt;
                    else if (found_pos > 0) rtbl.add_amt(t, found_pos, amt);
                    else if (old_size == 0) {
                        rw[RW_FIRST_ID * R + t] = e;
                        rw[RW_FIRST_N * R + t] = amt;
                        rw[RW_SIZE * R + t] = 1;
                    } else {
                        rtbl.set_id(t, old_size, e);
                        rtbl.set_amt(t, old_size, amt);
                        rw[RW_SIZE * R + t] = old_size + 1;
                    }
                    stock[e] = static_cast<int>(new_v);
                    rw[RW_BAL * R + r] -= amt;
                    rw[RW_BAL * R + t] += amt;
                    rw[RW_RECEIPTS * R + t] += 1;
                    rw[RW_OPEN * R + r] += open_delta;
                }
                fast_warpsync();
                if (read_uniform(rw[RW_BAL * R + r]) > 0) {
                    sift_down_sv_warp(labels, sv_arr, nz_arr, r, slots, pos_w, e, new_v, lane);
                }
            } else if (num_labels >= 2) {
                int sum_prev = 0;
                for (int j = lane; j < num_labels - 1; j += 32) {
                    sum_prev += static_cast<int>(sv_arr.u32(base_r + j) >> 1);
                }
                sum_prev = warp_redux_add_s32(sum_prev);
                const int last_e = read_uniform(labels[base_r + num_labels - 1]);
                const int last_se = static_cast<int>(read_uniform(sv_arr.u32(base_r + num_labels - 1)) >> 1);
                const int left_last = need - sum_prev;
                const int last_amt = (left_last < last_se) ? left_last : last_se;
                const unsigned new_v_last = static_cast<unsigned>(last_se - last_amt);
                paid_amt = sum_prev + last_amt;
                int cur_size = old_size;
                int my_open = 0;

                for (int base = 0; base < num_labels; base += 32) {
                    const int j = base + lane;
                    const bool valid = (j < num_labels);
                    int e = -1, amt = 0, pos = -1;
                    if (valid) {
                        e = labels[base_r + j];
                        const unsigned sv = sv_arr.u32(base_r + j);
                        if ((sv & 1u) == 0u) ++my_open;
                        if (j == num_labels - 1) {
                            amt = last_amt;
                            stock[e] = static_cast<int>(new_v_last);
                        } else {
                            amt = static_cast<int>(sv >> 1);
                            stock[e] = 0;
                        }
                        if (old_size > 0 && e == first_id_t) pos = 0;
                    }
                    for (int k = 1; k < old_size; ++k) {
                        const int id_k = read_uniform(rtbl.get_id(t, k));
                        if (valid && id_k == e) pos = k;
                    }
                    const bool is_new = valid && (pos < 0);
                    const unsigned nm = fast_ballot_sync(is_new);
                    if (valid) {
                        if (pos == 0) rw[RW_FIRST_N * R + t] += amt;
                        else if (pos > 0) rtbl.add_amt(t, pos, amt);
                        else {
                            const int idx = cur_size + __popc(nm & before);
                            if (idx == 0) { rw[RW_FIRST_ID * R + t] = e; rw[RW_FIRST_N * R + t] = amt; }
                            else { rtbl.set_id(t, idx, e); rtbl.set_amt(t, idx, amt); }
                        }
                    }
                    cur_size += __popc(nm);
                }
                open_delta = warp_redux_add_s32(my_open);
                if (lane == 0) {
                    rw[RW_SIZE * R + t] = cur_size;
                    rw[RW_BAL * R + r] -= paid_amt;
                    rw[RW_BAL * R + t] += paid_amt;
                    rw[RW_RECEIPTS * R + t] += num_labels;
                    rw[RW_OPEN * R + r] += open_delta;
                }
                fast_warpsync();
                if (read_uniform(rw[RW_BAL * R + r]) > 0) {
                    resort_multi_sv_warp(labels, sv_arr, nz_arr, r, slots, num_labels, last_e, new_v_last, lane);
                }
            }

            // Refresh register cache only for the single modified donor `r` (when still > 0).
            const int rem_bal = read_uniform(rw[RW_BAL * R + r]);
            unsigned new_top_sv = 0u, new_open_sv = 0u;
            int new_open_pos = -1;
            if (rem_bal > 0) {
                fast_warpsync();
                const int nz_r = read_uniform(nz_arr[r]);
                if (nz_r > 0) {
                    new_top_sv = read_uniform(sv_arr.u32(base_r));
                    for (int base = 0; base < nz_r && new_open_pos < 0; base += 32) {
                        const int j = base + lane;
                        const unsigned om = fast_ballot_sync(j < nz_r && ((sv_arr.u32(base_r + j) & 1u) != 0u));
                        if (om != 0u) {
                            new_open_pos = base + ctz_b32(om);
                            new_open_sv = read_uniform(sv_arr.u32(base_r + new_open_pos));
                        }
                    }
                }
            }
            #pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                const int i = c * 32 + lane;
                if (i == r) {
                    balances[c] -= paid_amt;
                    opened_r[c] += open_delta;
                    top_sv[c] = new_top_sv;
                    open_sv[c] = new_open_sv;
                    open_pos[c] = new_open_pos;
                }
                if (i == t) {
                    balances[c] += paid_amt;
                    receipts[c] += num_labels;
                }
            }
        }
    }
}

// ============================================================================
// Phase B3b: merge, pack, commit for D == 1
// ============================================================================

template <int R, bool IsSmem>
__device__ __forceinline__ void merge_d1_warp(
        SpSlice<IsSmem> sp, SpSlice<IsSmem> rd, SpSlice<IsSmem> ed,
        const ReceiptTable<IsSmem>& rtbl, int slots, unsigned inv_slots, int lane) {
    const int E = R * slots;
    const unsigned u_slots = static_cast<unsigned>(slots);
    SpSlice<IsSmem> order = sp;
    SpSlice<IsSmem> saved = order + R;
    SpSlice<IsSmem> piv = saved + E;
    for (int i = 0; i < R; ++i) {
        const int r = read_uniform(order[i]);
        const int size = read_uniform(rd[RD_LENGTH * R + r]);
        if (size <= 1) continue;
        const int num = (size < slots) ? size : slots;
        for (int j = lane; j < size; j += 32) {
            const int e = rtbl.get_id(r, j);
            const int n = rtbl.get_amt(r, j);
            const int order_key = (ed[ED_FAN * E + e] > 1) ? 1 : 0;
            int pos = 0;
            int pivot_pos = (size > slots) ? 0 : j;
            for (int k = 0; k < size; ++k) {
                const int z = rtbl.get_id(r, k);
                const int v = rtbl.get_amt(r, k);
                const int kkey = (ed[ED_FAN * E + z] > 1) ? 1 : 0;
                if (kkey < order_key || (kkey == order_key && (v < n || (v == n && k < j)))) {
                    ++pos;
                }
                if (size > slots && (v > n || (v == n && k < j))) {
                    ++pivot_pos;
                }
            }
            saved[pos] = e;
            if (pivot_pos < num) piv[pivot_pos] = e;
        }
        fast_warpsync();
        for (int j = 0; j < size; ++j) {
            const int cur_len = read_uniform(rd[RD_LENGTH * R + r]);
            if (cur_len <= 1) break;
            const int e = read_uniform(saved[j]);
            const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(e), inv_slots, u_slots));
            int idx = -1;
            for (int m = lane; m < cur_len; m += 32) {
                if (rtbl.get_id(r, m) == e) idx = m;
            }
            idx = warp_redux_max_s32(idx);
            const int n = read_uniform(rtbl.get_amt(r, idx));
            const int e_fan = read_uniform(ed[ED_FAN * E + e]);
            // Exact bit-pack of (fresh, slen, -kept_p, s, p) -> Key3 (E <= 65536 < 2^30):
            //   a = (fresh << 30) | slen,  b = -kept_p,  c = p
            // (s = p / slots is monotone in p, so comparing p is identical to (s, p)).
            Key3 best{kInf, kInf, kInf};
            for (int k = lane; k < num; k += 32) {
                const int p = piv[k];
                if (p != e) {
                    const int kept_p = ed[ED_KEPT * E + p];
                    if (kept_p >= n && rtbl.index_of(r, cur_len, p) >= 0) {
                        const int s = static_cast<int>(fast_owner(static_cast<unsigned>(p), inv_slots, u_slots));
                        const int slen = rd[RD_LENGTH * R + s];
                        const bool fresh = (s != owner) && (rtbl.index_of(s, slen, e) < 0);
                        bool ok = (!fresh || slen < slots) && (slen + (fresh ? 1 : 0) < cur_len);
                        ok = ok && !(fresh && e_fan > 1 && cur_len <= 2);
                        if (ok) {
                            best = key_min(Key3{((fresh ? 1 : 0) << 30) | slen, -kept_p, p}, best);
                        }
                    }
                }
            }
            best = warp_key(best);
            if (best.a != kInf) {
                const int win_fresh = (best.a >> 30) & 1;
                const int win_p = best.c;
                const int win_s = static_cast<int>(fast_owner(static_cast<unsigned>(win_p), inv_slots, u_slots));
                if (lane == 0) {
                    remove_receipt<IsSmem>(rd, R, rtbl, r, idx);
                    const int kp = rtbl.index_of(r, rd[RD_LENGTH * R + r], win_p);
                    rtbl.add_amt(r, kp, n);
                    ed[ED_KEPT * E + win_p] -= n;
                    ed[ED_FAN * E + e] += win_fresh - 1;
                    if (win_s == owner) {
                        ed[ED_KEPT * E + e] += n;
                    } else {
                        append_receipt<IsSmem>(rd, R, rtbl, win_s, e, n);
                    }
                }
                fast_warpsync();
            }
        }
    }
}

template <int R, bool IsSmem>
__device__ __forceinline__ void pack_d1_warp(
        SpSlice<IsSmem> sp, SpSlice<IsSmem> rd, SpSlice<IsSmem> ed,
        const ReceiptTable<IsSmem>& rtbl, int owner, int slots, unsigned inv_slots, int lane) {
    const int E = R * slots;
    const unsigned u_slots = static_cast<unsigned>(slots);
    SpSlice<IsSmem> tmp0 = sp;
    SpSlice<IsSmem> tmp1 = tmp0 + R;
    SpSlice<IsSmem> bin_e = tmp1 + R;
    SpSlice<IsSmem> bin_r = bin_e + slots;
    int total = 0;
    for (int t = lane; t < R; t += 32) {
        const int size = rd[RD_LENGTH * R + t];
        int kept = 0, amt = 0;
        for (int j = 0; j < size; ++j) {
            const int e = rtbl.get_id(t, j);
            const int n = rtbl.get_amt(t, j);
            if (static_cast<int>(fast_owner(static_cast<unsigned>(e), inv_slots, u_slots)) == owner) {
                amt += n;
            } else {
                if (j != kept) {
                    rtbl.set_id(t, kept, e);
                    rtbl.set_amt(t, kept, n);
                }
                ++kept;
            }
        }
        tmp0[t] = size;
        tmp1[t] = amt;
        rd[RD_LENGTH * R + t] = kept;
        total += amt;
    }
    total = warp_redux_add_s32(total);
    int num = 0;
    if (lane == 0) {
        int remaining = total;
        for (int j = 0; j < slots; ++j) {
            const int e = ed[ED_SORTED * E + owner * slots + j];
            if (remaining > 0) {
                const int cnt = ed[ED_COUNT * E + e];
                bin_e[num] = e;
                bin_r[num] = cnt;
                remaining -= cnt;
                ++num;
            }
        }
    }
    num = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(num), 0));
    for (int slot = lane; slot < slots; slot += 32) {
        const int e = owner * slots + slot;
        ed[ED_KEPT * E + e] = ed[ED_COUNT * E + e];
    }
    fast_warpsync();
    while (total > 0) {
        Key3 key{kInf, kInf, kInf};
        for (int t = lane; t < R; t += 32) {
            if (tmp1[t] > 0) key = key_min(Key3{-tmp0[t], -tmp1[t], t}, key);
        }
        const Key3 win = warp_key(key);
        const int t = win.c;
        int left = -win.b;
        total -= left;
        fast_warpsync();
        if (lane == 0) tmp1[t] = 0;
        while (left > 0) {
            Key3 bk{kInf, kInf, kInf};
            for (int slot = lane; slot < num; slot += 32) {
                const int room = bin_r[slot];
                const Key3 cand{room < left ? 1 : 0, room < left ? -room : room, slot};
                bk = key_min(bk, cand);
            }
            const int j = warp_key(bk).c;
            const int room = read_uniform(bin_r[j]);
            const int amt = (room < left) ? room : left;
            fast_warpsync();
            if (lane == 0) {
                const int pos = rd[RD_LENGTH * R + t];
                rtbl.set_id(t, pos, bin_e[j]);
                rtbl.set_amt(t, pos, amt);
                rd[RD_LENGTH * R + t] = pos + 1;
                bin_r[j] = room - amt;
            }
            left -= amt;
            fast_warpsync();
        }
    }
    for (int slot = lane; slot < num; slot += 32) {
        ed[ED_KEPT * E + bin_e[slot]] = bin_r[slot];
    }
    fast_warpsync();
}

template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void merge_pack_d1_cta(
        SpSlice<IsSmem> sp, SpSlice<IsSmem> rd, SpSlice<IsSmem> ed,
        const ReceiptTable<IsSmem>& rtbl, SpSlice<IsSmem> ctrl, int slots, unsigned inv_slots) {
    constexpr int Warps = Threads / 32;
    const int tid = threadIdx.x, warp = read_uniform(tid >> 5), lane = tid & 31;
    const int E = R * slots;
    const unsigned u_slots = static_cast<unsigned>(slots);

    // Parallelize the `possible` pre-check across ALL CTA warps (1 warp per rank
    // with 32 lanes scanning i) instead of serializing on warp 0.
    int possible = 0;
    for (int r = warp; r < R; r += Warps) {
        const int size = read_uniform(rd[RD_LENGTH * R + r]);
        if (size > 1) {
            for (int i = lane; i < size && !possible; i += 32) {
                const int e = rtbl.get_id(r, i);
                const int n = rtbl.get_amt(r, i);
                const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(e), inv_slots, u_slots));
                const int e_fan = ed[ED_FAN * E + e];
                for (int j = 0; j < size; ++j) {
                    const int p = rtbl.get_id(r, j);
                    if (p != e && ed[ED_KEPT * E + p] >= n) {
                        const int s = static_cast<int>(fast_owner(static_cast<unsigned>(p), inv_slots, u_slots));
                        const int slen = rd[RD_LENGTH * R + s];
                        const bool fresh = (s != owner) && (rtbl.index_of(s, slen, e) < 0);
                        const bool allowed = (!fresh || slen < slots) && (slen + (fresh ? 1 : 0) < size);
                        if (allowed && !(fresh && e_fan > 1 && size <= 2)) {
                            possible = 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (__syncthreads_or(possible) != 0) {
        if (warp == 0) {
            SpSlice<IsSmem> order = sp;
            for (int r = lane; r < R; r += 32) {
                const int lr = rd[RD_LENGTH * R + r];
                int pos = 0;
                for (int j = 0; j < R; ++j) {
                    const int lj = rd[RD_LENGTH * R + j];
                    if (lj > lr || (lj == lr && j < r)) ++pos;
                }
                order[pos] = r;
            }
            fast_warpsync();
            merge_d1_warp<R, IsSmem>(sp, rd, ed, rtbl, slots, inv_slots, lane);
            fast_warpsync();
        }
        __syncthreads();
    }

    SpSlice<IsSmem> pending = sp + (2 * R + 2 * slots);
    for (int r = warp; r < R; r += Warps) {
        int used = 0, total = 0, has_fan_gt1 = 0;
        for (int slot = lane; slot < slots; slot += 32) {
            const int e = r * slots + slot;
            const int shipped = ed[ED_COUNT * E + e] - ed[ED_KEPT * E + e];
            if (shipped > 0) {
                ++used;
                total += shipped;
                if (ed[ED_FAN * E + e] > 1) has_fan_gt1 = 1;
            }
        }
        used = warp_redux_add_s32(used);
        total = warp_redux_add_s32(total);
        has_fan_gt1 = warp_redux_max_s32(has_fan_gt1);
        if (used >= 2) {
            int top_sum = 0;
            for (int slot = lane; slot < used - 1; slot += 32) {
                const int x = ed[ED_SORTED * E + r * slots + slot];
                top_sum += ed[ED_COUNT * E + x];
            }
            total -= warp_redux_add_s32(top_sum);
        }
        bool need_pack = (used >= 2 && total <= 0);
        if (need_pack && has_fan_gt1 == 0) {
            int has_multi_rx = 0;
            for (int t = lane; t < R; t += 32) {
                const int sz = rd[RD_LENGTH * R + t];
                if (sz > 1) {
                    for (int j = 0; j < sz; ++j) {
                        if (static_cast<int>(fast_owner(static_cast<unsigned>(rtbl.get_id(t, j)), inv_slots, u_slots)) == r) has_multi_rx = 1;
                    }
                }
            }
            need_pack = (warp_redux_max_s32(has_multi_rx) != 0);
        }
        if (lane == 0) pending[r] = need_pack ? 1 : 0;
    }
    __syncthreads();

    if (warp == 0) {
        for (int base = 0; base < R; base += 32) {
            const int r = base + lane;
            fast_warpsync();
            unsigned bits = fast_ballot_sync(r < R && pending[r] != 0);
            while (bits) {
                const int owner = base + ctz_b32(bits);
                pack_d1_warp<R, IsSmem>(sp, rd, ed, rtbl, owner, slots, inv_slots, lane);
                bits &= bits - 1u;
            }
        }
        int over = 0;
        for (int r = lane; r < R; r += 32) {
            if (rd[RD_LENGTH * R + r] > slots) over = 1;
        }
        if (warp_redux_max_s32(over) != 0 && lane == 0) {
            ctrl[CTRL_OVERFLOW] = 1;
        }
    }
    __syncthreads();
}

template <int R, bool IsSmem>
__device__ __forceinline__ void commit_d1_tid0(
        SpSlice<IsSmem> sp, SpSlice<IsSmem> rd, SpSlice<IsSmem> ed,
        const ReceiptTable<IsSmem>& rtbl, int slots, unsigned inv_slots) {
    const int E = R * slots;
    const unsigned u_slots = static_cast<unsigned>(slots);
    SpSlice<IsSmem> deferred = sp;
    SpSlice<IsSmem> bal = deferred + R;
    for (int r = 0; r < R; ++r) deferred[r] = (rd[RD_LENGTH * R + r] > slots) ? 1 : 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int t = 0; t < R; ++t) {
            if (deferred[t] != 0) {
                const int len = rd[RD_LENGTH * R + t];
                for (int j = 0; j < len; ++j) {
                    const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(rtbl.get_id(t, j)), inv_slots, u_slots));
                    if (deferred[owner] == 0) {
                        deferred[owner] = 1;
                        changed = true;
                    }
                }
            }
        }
    }
    for (int t = 0; t < R; ++t) {
        if (deferred[t] != 0) {
            const int len = rd[RD_LENGTH * R + t];
            for (int j = 0; j < len; ++j) {
                ed[ED_KEPT * E + rtbl.get_id(t, j)] += rtbl.get_amt(t, j);
            }
            rd[RD_LENGTH * R + t] = 0;
        }
    }
    for (int r = 0; r < R; ++r) {
        int n = -rd[RD_CAP * R + r];
        for (int j = 0; j < slots; ++j) n += ed[ED_KEPT * E + r * slots + j];
        const int len = rd[RD_LENGTH * R + r];
        for (int j = 0; j < len; ++j) n += rtbl.get_amt(r, j);
        bal[r] = n;
    }
    while (true) {
        int best_ss = -kInf, best_bal = -kInf, best_negr = -kInf;
        int src = -1, src_stock = 0;
        for (int r = 0; r < R; ++r) {
            if (bal[r] > 0) {
                int ss = 0;
                for (int j = 0; j < slots; ++j) ss += ed[ED_KEPT * E + r * slots + j];
                const bool better = (src < 0) || (ss > best_ss)
                    || (ss == best_ss && (bal[r] > best_bal || (bal[r] == best_bal && -r > best_negr)));
                if (better) {
                    best_ss = ss; best_bal = bal[r]; best_negr = -r;
                    src = r; src_stock = ss;
                }
            }
        }
        if (src < 0) break;
        Key2 sink{kInf, kInf};
        for (int t = 0; t < R; ++t) {
            if (bal[t] < 0) sink = key_min(Key2{bal[t], t}, sink);
        }
        const int t = sink.b;
        int need = -bal[t];
        if (src_stock < need || rd[RD_LENGTH * R + t] != 0) device_trap();
        bal[src] -= need;
        bal[t] = 0;
        while (need > 0) {
            int e = src * slots;
            for (int j = 1; j < slots; ++j) {
                const int z = src * slots + j;
                if (ed[ED_KEPT * E + z] > ed[ED_KEPT * E + e]) e = z;
            }
            const int avail = ed[ED_KEPT * E + e];
            const int take = (need < avail) ? need : avail;
            append_receipt<IsSmem>(rd, R, rtbl, t, e, take);
            ed[ED_KEPT * E + e] -= take;
            need -= take;
        }
    }
}

// ============================================================================
// Phase B4: local_two_stage for D == 1
// Reuses `route_masks` directly (built by rank_layout, bit-for-bit identical
// to the recipient bitmask from `copies`, read-only here). Scratch needs only
// 2*E + R + 2 ints: flags[E], candidates[E], writes[R], control[2].
// ============================================================================

template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void local_two_stage_d1_cta(
        SpSlice<IsSmem> sp, const unsigned* route_masks,
        int* two_stage, int slots, unsigned inv_slots) {
    constexpr int Words = (R + 31) / 32;
    const int E = R * slots;
    const unsigned u_slots = static_cast<unsigned>(slots);
    const int tid = threadIdx.x, warp = read_uniform(tid >> 5), lane = tid & 31;

    SpSlice<IsSmem> flags = sp;
    SpSlice<IsSmem> candidates = flags + E;
    SpSlice<IsSmem> writes = candidates + E;
    SpSlice<IsSmem> control = writes + R;

    for (int r = tid; r < R; r += Threads) writes[r] = 0;
    if (tid < 2) control[tid] = 0;
    if constexpr (!IsSmem) __threadfence();
    __syncthreads();

    for (int i = tid; i < E; i += Threads) {
        int fan = 0;
        unsigned m[Words];
        #pragma unroll
        for (int w = 0; w < Words; ++w) {
            m[w] = static_cast<unsigned>(
                ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + i * Words + w)));
            fan += __popc(m[w]);
        }
        int flag = 0;
        if (fan > 1) {
            flag = 1;
            const int pos = control.atom_add_s32(0, 1);
            candidates[pos] = (fan << 16) | i;
            #pragma unroll
            for (int w = 0; w < Words; ++w) {
                unsigned bits = m[w];
                while (bits) {
                    const int r = w * 32 + ctz_b32(bits);
                    writes.atom_add_s32(r, 1);
                    bits &= bits - 1u;
                }
            }
        }
        if (fan > 0) writes.atom_add_s32(static_cast<int>(fast_owner(static_cast<unsigned>(i), inv_slots, u_slots)), 1);
        flags[i] = flag;
    }
    if constexpr (!IsSmem) __threadfence();
    __syncthreads();
    if constexpr (!IsSmem) {
        // Refresh CTA 0 L1 from L2 after global atomics before plain reads below.
        for (int r = tid; r < R; r += Threads) writes[r] = writes.ld_cg(r);
        __syncthreads();
    }

    const int n = read_uniform(control.ld_cg(0));
    if (n > 0) {
        for (int j = tid; j < n; j += Threads) {
            const int key = candidates[j];
            const int i = key & 0xffff;
            const int kfan = key >> 16;
            int peak = -1, ties = 0;
            #pragma unroll
            for (int w = 0; w < Words; ++w) {
                unsigned bits = static_cast<unsigned>(
                    ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + i * Words + w)));
                while (bits) {
                    const int load = writes[w * 32 + ctz_b32(bits)];
                    if (load > peak) { peak = load; ties = 1; }
                    else if (load == peak) { ++ties; }
                    bits &= bits - 1u;
                }
            }
            const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(i), inv_slots, u_slots));
            const int cost = writes[owner] + kfan;
            if (cost < peak || (cost == peak && ties > 1)) {
                control.atom_or_u32(1, 1u);
            }
        }
        if constexpr (!IsSmem) __threadfence();
        __syncthreads();

        if (warp == 0 && read_uniform(control.ld_cg(1)) != 0) {
            int last = -1;
            for (int iter = 0; iter < n; ++iter) {
                int best = kInf;
                for (int j = lane; j < n; j += 32) {
                    const int key = candidates[j];
                    if (key > last && key < best) best = key;
                }
                last = warp_redux_min_s32(best);
                const int i = last & 0xffff;
                const int kfan = last >> 16;
                const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(i), inv_slots, u_slots));
                int peak = -1;
                for (int r = lane; r < R; r += 32) {
                    const unsigned rm = static_cast<unsigned>(
                        ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + i * Words + (r >> 5))));
                    const bool hit = ((rm >> (r & 31)) & 1u) != 0u;
                    if (hit && writes[r] > peak) peak = writes[r];
                }
                peak = warp_redux_max_s32(peak);
                int ties = 0;
                for (int r = lane; r < R; r += 32) {
                    const unsigned rm = static_cast<unsigned>(
                        ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + i * Words + (r >> 5))));
                    const bool hit = ((rm >> (r & 31)) & 1u) != 0u;
                    if (hit && writes[r] == peak) ++ties;
                }
                ties = warp_redux_add_s32(ties);
                const int cost = read_uniform(writes[owner]) + kfan;
                if (cost < peak || (cost == peak && ties > 1)) {
                    fast_warpsync();
                    if (lane == 0) {
                        flags[i] = 0;
                        writes[owner] = cost;
                    }
                    for (int r = lane; r < R; r += 32) {
                        const unsigned rm = static_cast<unsigned>(
                            ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + i * Words + (r >> 5))));
                        const bool hit = ((rm >> (r & 31)) & 1u) != 0u;
                        if (hit) writes[r] -= 1;
                    }
                    fast_warpsync();
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < E; i += Threads) {
        two_stage[i] = flags[i];
    }
}

}  // namespace planning_detail
}  // namespace moonep
