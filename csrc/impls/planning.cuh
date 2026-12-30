#pragma once

#include <moonep/impls/planning_common.cuh>
#include <type_traits>

namespace moonep {
namespace planning_detail {

// Split moonep_common.cuh's three-slot rank barrier around local ordinal
// computation to overlap it with the cross-rank round trip.
template <int R>
__device__ __forceinline__ int rank_barrier_arrive(
    int* meta, long long stride, int offset, int rank, int tid) {
    if (tid < 32) {
        int* local = meta + static_cast<long long>(rank) * stride + offset;
        const int status = local[2] & 3;
        const int phase = status & 1;
        const int delta = (status & 2) ? -1 : 1;
        for (int peer = tid; peer < R; peer += 32) {
            red_add_release_sys(meta + static_cast<long long>(peer) * stride + offset + phase, delta);
        }
        fast_warpsync();
        if (tid == 0) local[2] = (status + 1) & 3;
        return status;
    }
    return 0;
}

__device__ __forceinline__ void rank_barrier_wait(
    int* meta, long long stride, int offset, int rank, int ranks, int status, int tid) {
    if (tid == 0) {
        int* local = meta + static_cast<long long>(rank) * stride + offset;
        const int phase = status & 1;
        const int target = (status & 2) ? 0 : ranks;
        const long long start = clock64_ptx();
        while (ld_acquire_sys_s32(local + phase) != target) {
            if (clock64_ptx() - start >= BARRIER_TIMEOUT_CYCLES) {
                printf("MoonEP rank barrier timeout rank=%d phase=%d target=%d\n",
                       rank, phase, target);
                device_trap();
            }
        }
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void zero_wcount_smem_u32(int warps_times_bins, int tid) {
    int4* p = reinterpret_cast<int4*>(kPlanSmem);
    const int n4 = warps_times_bins >> 2;
    const int4 z = make_int4(0, 0, 0, 0);
    for (int i = tid; i < n4; i += Threads) p[i] = z;
}

// Phase A3. Each warp builds its private histogram while assigning ordinals.
// Only the first lane for each expert updates the count, avoiding atomics.
template <int Threads, bool FlatUnsharded>
__device__ __forceinline__ void local_ordinals_pass_warptile(
    const Routes& routes, int n, int E, int bins, int s_per_warp, int k,
    int active_warps, int expert_bits, int max_packed_ord,
    int* warp_hist, int* dst,
    int bid, int tid) {
    constexpr int Warps = Threads / 32;
    const int warp = read_uniform(tid >> 5);
    const int lane = tid & 31;
    const unsigned before = (1u << lane) - 1u;
    const int my_off = warp * bins;
    const int gw = bid * Warps + warp;
    unsigned int* s_wcount = reinterpret_cast<unsigned int*>(kPlanSmem);

    zero_wcount_smem_u32<Threads>(Warps * bins, tid);
    __syncthreads();

    if (gw >= active_warps) return;

    const long long warp_tile_sz = static_cast<long long>(s_per_warp) * static_cast<long long>(k);
    const long long wb_ll = static_cast<long long>(gw) * warp_tile_sz;
    const int w_begin = read_uniform((wb_ll < static_cast<long long>(n)) ? static_cast<int>(wb_ll) : n);
    const int w_end = read_uniform((wb_ll + warp_tile_sz < static_cast<long long>(n))
                                       ? static_cast<int>(wb_ll + warp_tile_sz)
                                       : n);
    const int full_end = read_uniform(w_begin + ((w_end - w_begin) & ~127));
    unsigned any_bad = 0;

    auto emit_ordinal = [&](int e, int i, bool valid) {
        const unsigned peers = fast_match_any_b32(static_cast<unsigned>(e));
        const unsigned count = s_wcount[my_off + e];
        const int ord = static_cast<int>(count + __popc(peers & before));
        fast_warpsync();
        if (lane == ctz_b32(peers)) s_wcount[my_off + e] = count + __popc(peers);
        if (valid) dst[i] = ord <= max_packed_ord ? ((ord << expert_bits) | e) : ~ord;
    };

    int base = w_begin;
    fast_warpsync();
    for (; base < full_end; base += 128) {
        int e_buf[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            e_buf[u] = routes.slot<FlatUnsharded>(base + u * 32 + lane, any_bad);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            emit_ordinal(e_buf[u], base + u * 32 + lane, true);
            fast_warpsync();
        }
    }

    for (; base < w_end; base += 32) {
        const int i = base + lane;
        // Invalid lanes participate in match.any using the extra histogram bin.
        const int e = i < w_end ? routes.slot<FlatUnsharded>(i, any_bad) : E;
        fast_warpsync();
        emit_ordinal(e, i, i < w_end);
    }

    if (any_bad) device_trap();
    fast_warpsync();

    int* g_wh = warp_hist + static_cast<long long>(gw) * E;
    for (int e = lane; e < E; e += 32) {
        g_wh[e] = static_cast<int>(s_wcount[my_off + e]);
    }
}

__device__ __forceinline__ int pad_token_count(int n, int padding, int pad_mask, bool pow2_pad) {
    return pow2_pad ? ((n + padding - 1) & pad_mask)
                    : (((n + padding - 1) / padding) * padding);
}

// Phase B4a. Sort replicas, scan padded counts and publish routing addresses.
// Fused placement assigns one or more warps to each rank on CTA 0. In the
// global fallback each CTA processes whole ranks, reusing the output tensors
// for the sort and reading the preceding CTA's receipts through L2.
template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void rank_layout(
    int scratch_off, int rank, int slots, int local, int padding, bool pow2_pad, int nvs,
    SpSlice<IsSmem> rd, SpSlice<IsSmem> ed, const ReceiptTable<IsSmem>& receipts,
    int* slot_counts, int* copies, int* route_desc, unsigned* route_masks,
    int* cu, int* zero, int warp, int lane) {
    constexpr int Warps = Threads / 32;
    constexpr int MaskWords = (R + 31) / 32;
    constexpr int Wpr = IsSmem ? (Warps >= R ? Warps / R : 1) : Warps;
    constexpr int Step = Wpr * 32;
    const int E = R * slots;
    const int pad_mask = ~(padding - 1);
    const int total_slots = 2 * slots;

    auto layout_rank = [&](int r, int local_warp) {
        const int local_tid = local_warp * 32 + lane;
        const bool active = !IsSmem || Wpr == 1 || r < R;
        const int size = active ? read_uniform(rd.ld_cg(RD_LENGTH * R + r)) : 0;
        const long long rbase = static_cast<long long>(r) * E;
        const int sizes_off = scratch_off + r * 3 * slots;
        SpSlice<IsSmem> sizes{slot_counts, IsSmem ? sizes_off : r * total_slots};
        SpSlice<IsSmem> labels{copies, IsSmem ? sizes_off + total_slots : r * slots};
        auto receipt_id = [&](int j) {
            if constexpr (IsSmem) return receipts.get_id(r, j);
            else return ld_global_cg_s32(receipts.g_ids + rbase + j);
        };

        if (active) {
            for (int slot = local_tid; slot < slots; slot += Step) {
                sizes[slot] = ed.ld_cg(ED_KEPT * E + r * slots + slot);
                if (slot < size) {
                    const int e = receipt_id(slot);
                    int pos = 0;
                    for (int j = 0; j < size; ++j) {
                        if (receipt_id(j) < e) ++pos;
                    }
                    labels[pos] = e;
                    if constexpr (IsSmem) sizes[slots + pos] = receipts.get_amt(r, slot);
                    else sizes[slots + pos] = ld_global_cg_s32(receipts.g_amts + rbase + slot);
                } else {
                    labels[slot] = -1;
                    sizes[slots + slot] = 0;
                }
            }
        }
        if constexpr (IsSmem && Wpr == 1) fast_warpsync();
        else __syncthreads();

        // Warp totals follow all R rank-local size and label arrays.
        const int wsum_base = scratch_off + 3 * E + r * Wpr;
        int running = 0;
        for (int base = 0; base < total_slots; base += Step) {
            const int slot = base + local_tid;
            int n = 0, label = -1, padded = 0;
            if (active && slot < total_slots) {
                n = sizes[slot];
                if constexpr (IsSmem) slot_counts[r * total_slots + slot] = n;
                if (slot >= slots) {
                    label = labels[slot - slots];
                    if constexpr (IsSmem) copies[r * slots + slot - slots] = label;
                }
                padded = pad_token_count(n, padding, pad_mask, pow2_pad);
            }
            const int w_inc = fast_warp_inclusive_scan(padded, lane);
            int end;
            if constexpr (!IsSmem) {
                if (lane == 31) kPlanSmem[warp] = w_inc;
                __syncthreads();
                if (warp == 0) {
                    const int v = (lane < Warps) ? kPlanSmem[lane] : 0;
                    const int prefix = fast_warp_inclusive_scan(v, lane);
                    if (lane < Warps) kPlanSmem[lane] = prefix - v;
                    if (lane == Warps - 1) kPlanSmem[Warps] = prefix;
                }
                __syncthreads();
                end = running + read_uniform(kPlanSmem[warp]) + w_inc;
                running += read_uniform(kPlanSmem[Warps]);
            } else if constexpr (Wpr > 1) {
                if (active && lane == 31) kPlanSmem[wsum_base + local_warp] = w_inc;
                __syncthreads();
            } else {
                end = running + w_inc;
                running += static_cast<int>(warp_bcast_u32(static_cast<unsigned>(w_inc), 31));
            }

            if (active) {
                if constexpr (IsSmem && Wpr > 1) {
                    int prefix = 0, total = 0;
                    #pragma unroll
                    for (int k = 0; k < Wpr; ++k) {
                        const int v = read_uniform(kPlanSmem[wsum_base + k]);
                        if (k < local_warp) prefix += v;
                        total += v;
                    }
                    end = running + prefix + w_inc;
                    running += total;
                }
                const int address = r * nvs + end - padded;
                if (slot < slots) {
                    route_desc[r * slots + slot] = address;
                } else if (slot < slots + size) {
                    receipts.g_ids[rbase + label] = n;
                    receipts.g_amts[rbase + label] = address;
                    atom_or_relaxed_gpu_b32(route_masks + label * MaskWords + (r >> 5), 1u << (r & 31));
                }
                if (r == rank && slot < total_slots) {
                    if (slot < local) cu[slot] = end;
                    else if (slot >= slots) cu[local + slot - slots] = end;
                    const int gap = padded - n;
                    zero[slot * 2] = gap > 0 ? (end - gap) : 0;
                    zero[slot * 2 + 1] = gap;
                }
            }
            if constexpr (!IsSmem || Wpr > 1) {
                if (base + Step < total_slots) __syncthreads();
            }
        }
        if (active && local_tid == 0 && running > nvs) device_trap();
        if constexpr (!IsSmem) __syncthreads();
    };

    if constexpr (!IsSmem) {
        for (int r = blockIdx.x; r < R; r += gridDim.x) layout_rank(r, warp);
    } else {
        if constexpr (Wpr > 1) {
            // Leftover warps still participate in the CTA barriers.
            const int r = warp / Wpr;
            layout_rank(r, warp - r * Wpr);
        } else {
            for (int r = warp; r < R; r += Warps) layout_rank(r, 0);
        }
        __syncthreads();
    }
}

// Phase B3a. CTA 0 tries isolated placement first, then settles any imbalance.
template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void place_receipts(
    SpSlice<IsSmem> place_sp, SpSlice<IsSmem> rd, SpSlice<IsSmem> ed,
    const ReceiptTable<IsSmem>& rtbl, SpSlice<IsSmem> ctrl,
    int slots, int capacity, int tid, int w_in_blk, int lane) {
    const int E = R * slots;
    SpSlice<IsSmem> stock = place_sp;
    SpSlice<IsSmem> labels = stock + E;
    SpSlice<IsSmem> exported = labels + E;
    SpSlice<IsSmem> rw = exported + E;
    SpSlice<IsSmem> nz_arr = rw + 10 * R;
    SpSlice<IsSmem> sctrl = nz_arr + R;

    for (int e = tid; e < E; e += Threads) {
        stock[e] = ed.ld_cg(ED_COUNT * E + e);
        labels[e] = ed.ld_cg(ED_SORTED * E + e);
        exported[e] = 0;
    }
    for (int r = tid; r < R; r += Threads) {
        // RD_CAP and RD_DELTA were written by prepare_d1_warp on CTA 0 (plain L1
        // stores); read via plain loads so !IsSmem stays CTA-0-L1 coherent.
        // RD_PEAK was written across CTAs in owner_stats_cta_global -> ld_cg.
        const int cap_r = rd[RD_CAP * R + r];
        const int del_r = rd[RD_DELTA * R + r];
        rw[RW_SIZE * R + r] = 0;
        rw[RW_RECEIPTS * R + r] = 0;
        rw[RW_OPEN * R + r] = 0;
        rw[RW_RCAP * R + r] = cap_r;
        rw[RW_BAL * R + r] = del_r;
        rw[RW_INITIAL * R + r] = del_r;
        rw[RW_TOP * R + r] = rd.ld_cg(RD_PEAK * R + r);
        rw[RW_TOTAL_STOCK * R + r] = del_r + cap_r;
        rw[RW_FIRST_ID * R + r] = 0;
        rw[RW_FIRST_N * R + r] = 0;
    }
    __syncthreads();

    int multi_ship = 0;
    if (w_in_blk == 0) {
        const bool settled = carry_isolated_d1<R, IsSmem>(stock, labels, rw, slots, multi_ship, lane);
        if (lane == 0) sctrl[0] = settled ? 1 : 0;
    }
    __syncthreads();

    const bool settled = (read_uniform(sctrl[0]) != 0);
    if (!settled) {
        settle_d1_cta<R, Threads, IsSmem>(
            stock, labels, exported, rw, nz_arr, sctrl,
            rd, rtbl, slots, capacity, w_in_blk, lane);
    }

    if (w_in_blk == 0) {
        fast_warpsync();
        // Do not spill `multi_ship` from a failed carry_isolated_d1 attempt into
        // the settle_d1_cta path: if settle_d1_cta produced sz <= 1 and RW_OPEN <= 1
        // for all ranks, merge_pack and commit are provably no-ops.
        int need_post = settled ? multi_ship : 0;
        for (int r = lane; r < R; r += 32) {
            const int sz = rw[RW_SIZE * R + r];
            rd[RD_LENGTH * R + r] = sz;
            if (sz > 1 || (!settled && rw[RW_OPEN * R + r] >= 2)) need_post = 1;
            if (sz > 0) {
                rtbl.set_id(r, 0, rw[RW_FIRST_ID * R + r]);
                rtbl.set_amt(r, 0, rw[RW_FIRST_N * R + r]);
            }
        }
        if (warp_redux_max_s32(need_post) == 0 && !settled) {
            for (int r = lane; r < R; r += 32) {
                int shipped = 0;
                for (int j = 0; j < slots; ++j) {
                    const int e = r * slots + j;
                    if (stock[e] < ed.ld_cg(ED_COUNT * E + e)) ++shipped;
                }
                if (shipped >= 2) need_post = 1;
            }
        }
        if (warp_redux_max_s32(need_post) != 0 && lane == 0) {
            ctrl[CTRL_POST_NEEDED] = 1;
        }
    }
    __syncthreads();
}

template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void publish_receipts(
    SpSlice<IsSmem> rd, SpSlice<IsSmem> ed, const ReceiptTable<IsSmem>& rtbl,
    int E, int tid) {
    for (int r = tid; r < R; r += Threads) {
        const int sz = rd[RD_LENGTH * R + r];
        for (int j = 0; j < sz; ++j) {
            const int e = rtbl.get_id(r, j);
            const int amt = rtbl.get_amt(r, j);
            ed.atom_add_s32(ED_KEPT * E + e, -amt);
            ed.atom_add_s32(ED_FAN * E + e, 1);
        }
    }
    if constexpr (!IsSmem) {
        // Flush L2 atomic updates to ed[ED_KEPT/ED_FAN] before subsequent
        // plain L1 loads / L1 refresh in the FusedSmem == 0 fallback.
        __threadfence();
    }
    __syncthreads();
}

template <int R, int Threads, bool WriteEd>
__device__ __forceinline__ void scan_warp_hist_and_tqr(
    const Routes& routes, const int* source_counts,
    int* warp_hist, int* total_qr_arr, int* ed,
    int E, int rank, int active_warps, long long max_exp_total,
    int group_bid, int num_blocks, int w_in_blk, int lane) {
    constexpr int Warps = Threads / 32;
    const int num_groups = (E + 31) >> 5;
    const long long es = static_cast<long long>(E);
    const int rows4 = active_warps & ~3;
    for (int g = group_bid + w_in_blk * num_blocks; g < num_groups; g += num_blocks * Warps) {
        const int e = (g << 5) + lane;
        if (e < E) {
            long long total = 0, prior = 0;
            for (int r = 0; r < R; ++r) {
                if (r == rank) prior = total;
                const int c = ld_global_cv_s32(source_counts + r * E + e);
                if constexpr (WriteEd) {
                    if (c < 0) device_trap();
                }
                total += static_cast<long long>(c);
            }
            if constexpr (WriteEd) {
                if (total < 0 || total > max_exp_total) device_trap();
            }
            const int tot_i = static_cast<int>(total);
            const int pri_i = static_cast<int>(prior);
            if constexpr (WriteEd) {
                ed[ED_COUNT * E + e] = tot_i;
                ed[ED_KEPT * E + e] = tot_i;
                ed[ED_FAN * E + e] = 0;
            }
            total_qr_arr[e] = pack_stripe17_qr(tot_i);

            int* wh = warp_hist + e;
            int cursor = pri_i;
            int local_sum = 0;
            int row = 0;
            for (; row < rows4; row += 4) {
                const int c0 = ld_global_cg_s32(wh);
                const int c1 = ld_global_cg_s32(wh + es);
                const int c2 = ld_global_cg_s32(wh + 2 * es);
                const int c3 = ld_global_cg_s32(wh + 3 * es);
                wh[0] = cursor;
                const int prefix1 = cursor + c0;
                wh[es] = prefix1;
                const int prefix2 = prefix1 + c1;
                wh[2 * es] = prefix2;
                const int prefix3 = prefix2 + c2;
                wh[3 * es] = prefix3;
                cursor = prefix3 + c3;
                local_sum += c0 + c1 + c2 + c3;
                wh += 4 * es;
            }
            for (; row < active_warps; ++row) {
                const int c = ld_global_cg_s32(wh);
                wh[0] = cursor;
                cursor += c;
                local_sum += c;
                wh += es;
            }
            if (local_sum != routes.count(e)) device_trap();
        }
    }
}

// Phase B2/B3. Only CTA 0 owns the placement and merge tables. In shared
// memory the two phases can reuse the same scratch after publishing receipts.
template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void place_and_merge(
    SpSlice<IsSmem> place_sp, SpSlice<IsSmem> merge_sp,
    SpSlice<IsSmem> rd, SpSlice<IsSmem> ed, const ReceiptTable<IsSmem>& rtbl,
    SpSlice<IsSmem> ctrl, int slots, int capacity, unsigned inv_slots,
    int tid, int warp, int lane) {
    if (warp == 0) prepare_d1_warp<R>(rd, ctrl, lane);
    __syncthreads();

    if constexpr (R > 1) {
        const int E = R * slots;
        place_receipts<R, Threads>(place_sp, rd, ed, rtbl, ctrl, slots, capacity, tid, warp, lane);
        publish_receipts<R, Threads>(rd, ed, rtbl, E, tid);
        if (read_uniform(ctrl[CTRL_POST_NEEDED]) == 0) return;

        if constexpr (!IsSmem) {
            // Refresh L1 after the L2 atomics in publish_receipts.
            for (int i = tid; i < 4 * E; i += Threads) ed[i] = ed.ld_cg(i);
            __syncthreads();
        }
        merge_pack_d1_cta<R, Threads>(merge_sp, rd, ed, rtbl, ctrl, slots, inv_slots);
        if (read_uniform(ctrl[CTRL_OVERFLOW]) != 0) {
            if (tid == 0) commit_d1_tid0<R>(merge_sp, rd, ed, rtbl, slots, inv_slots);
            __syncthreads();
        }
    }
}

// Phase B4b: Build route_desc[0..3, E] and compact interval tables (ends, biases)
// for multi-replica experts.
// For R <= 64, bit-packs route_desc[3*E + e] as (head << 7) | size to eliminate
// signed division in Phase C (size <= R - 1 <= 63 < 128, head < E < 2^25).
template <int R, int Threads, bool IsSmem>
__device__ __forceinline__ void build_intervals_range(
    int E, int slots, unsigned inv_slots,
    SpSlice<IsSmem> ed, const int* ids, const int* amounts, const unsigned* route_masks,
    int* route_desc, int* route_ends, int* route_biases, int* route_cursor,
    int start_bid, int num_active_blocks) {
    constexpr int Warps = Threads / 32;
    constexpr int MaskWords = (R + 31) / 32;
    const int bid = static_cast<int>(blockIdx.x) - start_bid;
    const int warp = read_uniform(static_cast<int>(threadIdx.x >> 5));
    const int lane = threadIdx.x & 31;
    const int team = bid * Warps + warp;
    const int stride_teams = num_active_blocks * Warps;
    const unsigned u_slots = static_cast<unsigned>(slots);

    for (int group = team; group < (E + 31) / 32; group += stride_teams) {
        const int expert = group * 32 + lane;
        int fan = 0, receiver = 0;
        if (expert < E) {
            #pragma unroll
            for (int w = 0; w < MaskWords; ++w) {
                const unsigned bits = static_cast<unsigned>(
                    ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + expert * MaskWords + w)));
                fan += __popc(bits);
                if (bits != 0u) receiver = w * 32 + ctz_b32(bits);
            }
            if (fan == 1) {
                const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(expert), inv_slots, u_slots));
                const int kept = ed.ld_cg(ED_KEPT * E + expert);
                const int lower = (receiver < owner)
                    ? (IsSmem ? ids[static_cast<long long>(receiver) * E + expert]
                              : ld_global_cg_s32(ids + static_cast<long long>(receiver) * E + expert))
                    : 0;
                const int amt_r = IsSmem
                    ? amounts[static_cast<long long>(receiver) * E + expert]
                    : ld_global_cg_s32(amounts + static_cast<long long>(receiver) * E + expert);
                const int alt = amt_r - (receiver > owner ? kept : 0);
                if (kept == 0) {
                    route_desc[expert] = alt;
                } else {
                    const int base_desc = IsSmem ? route_desc[expert] : ld_global_cg_s32(route_desc + expert);
                    route_desc[expert] = ~(base_desc - lower);
                    route_desc[E + expert] = lower;
                    route_desc[2 * E + expert] = lower + kept;
                    route_desc[3 * E + expert] = alt;
                }
            }
        }
        fast_warpsync();
        unsigned multiple = fast_ballot_sync(fan > 1);
        while (multiple) {
            const int chosen = ctz_b32(multiple);
            const int e = group * 32 + chosen;
            const int size = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(fan), chosen));
            int head = 0;
            if (lane == 0) head = atom_add_relaxed_gpu_s32(route_cursor + RC_INTERVALS, size);
            head = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(head), 0));
            const int owner = static_cast<int>(fast_owner(static_cast<unsigned>(e), inv_slots, u_slots));
            int cursor = head, carried = 0, earlier = 0;
            #pragma unroll
            for (int w = 0; w < MaskWords; ++w) {
                const unsigned mask = read_uniform(static_cast<unsigned>(
                    ld_global_cg_s32(reinterpret_cast<const int*>(route_masks + e * MaskWords + w))));
                if (mask != 0u) {
                    const int r = w * 32 + lane;
                    const bool hit = ((mask >> lane) & 1u) != 0u;
                    const int n = hit
                        ? (IsSmem ? ids[static_cast<long long>(r) * E + e]
                                  : ld_global_cg_s32(ids + static_cast<long long>(r) * E + e))
                        : 0;
                    const int addr = hit
                        ? (IsSmem ? amounts[static_cast<long long>(r) * E + e]
                                  : ld_global_cg_s32(amounts + static_cast<long long>(r) * E + e))
                        : 0;
                    const int interval_end = carried + fast_warp_inclusive_scan(n, lane);
                    if (hit) {
                        const int index = cursor + __popc(mask & ((1u << lane) - 1u));
                        route_ends[index] = interval_end;
                        route_biases[index] = addr - interval_end + n;
                    }
                    earlier += warp_redux_add_s32((r < owner) ? n : 0);
                    carried = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(interval_end), 31));
                    cursor += __popc(mask);
                }
            }
            if (lane == 0) {
                const int base_desc = IsSmem ? route_desc[e] : ld_global_cg_s32(route_desc + e);
                route_desc[e] = ~(base_desc - earlier);
                route_desc[E + e] = -earlier - 1;
                route_desc[2 * E + e] = earlier + ed.ld_cg(ED_KEPT * E + e);
                if constexpr (R <= 64) {
                    route_desc[3 * E + e] = static_cast<int>(
                        (static_cast<unsigned>(head) << 7) | static_cast<unsigned>(size));
                } else {
                    route_desc[3 * E + e] = head * (R + 1) + size;
                }
            }
            multiple &= multiple - 1u;
        }
    }
}

// Phase C looks up routes directly in shared memory.
// Requires R <= 64, packed home owner in tqr[31:26], non-overflowing dst entries,
// and warp-private s_wh cache in kPlanSmem.
// Packed SMEM layout (all offsets in int32 units, E_pad = align4(E)):
//   [0, 2*E_pad)              : int2 s_hot[E]   = {bias, tqr_packed}
//   [2*E_pad, 6*E_pad)        : int4 s_cold[E]  = {lower, hi, alt, cold_w}
//                               (cold_w = receiver rank for fan==1, mid_end for fan>1)
//   [6*E_pad, 6*E_pad + U)    : int  s_ends[U]
//   [6*E_pad + U, 6*E_pad+2U) : int  s_biases[U]
//   [wh_base, +W*E_pad)       : int  s_wh[W][E_pad]
__device__ __forceinline__ int resolve_raw_dst_smem(
    int entry, int E_pad, int ends_base, int biases_base, int wh_off,
    int expert_bits, int expert_mask, unsigned u_nvs, unsigned inv_nvs,
    unsigned& out_rank) {
    const int e = entry & expert_mask;
    const int within = entry >> expert_bits;
    const unsigned ord = static_cast<unsigned>(within + kPlanSmem[wh_off + e]);
    const int2 hot = reinterpret_cast<const int2*>(kPlanSmem)[e];
    const int bias = hot.x;
    const unsigned tqr = static_cast<unsigned>(hot.y);
    const unsigned tq = (tqr >> 5) & 0x1fffffu;
    const unsigned tr = tqr & 31u;
    const int v = stripe17_index(ord, tq, tr);

    int raw = v + bias;
    out_rank = tqr >> 26;
    if (bias < 0) {
        raw = v + ~bias;
        const int4 cold = reinterpret_cast<const int4*>(kPlanSmem + 2 * E_pad)[e];
        const int lower = cold.x;
        const int hi = cold.y;
        const int lo = (lower >= 0) ? lower : (-lower - 1);
        if (v < lo || v >= hi) {
            const int alt = cold.z;
            if (lower >= 0) {
                raw = v + alt;
                out_rank = static_cast<unsigned>(cold.w);
            } else {
                const int u = v - (v >= hi ? (hi - lo) : 0);
                const unsigned ualt = static_cast<unsigned>(alt);
                int a = static_cast<int>(ualt >> 7);
                const int sz = static_cast<int>(ualt & 0x7fu);
                int b = a + sz - 1;
                const int mid0 = a + ((sz - 1) >> 1);
                if (cold.w > u) b = mid0;
                else a = mid0 + 1;
                while (a < b) {
                    const int mid = (a + b) >> 1;
                    if (kPlanSmem[ends_base + mid] > u) b = mid;
                    else a = mid + 1;
                }
                raw = u + kPlanSmem[biases_base + a];
                out_rank = fast_owner(static_cast<unsigned>(raw), inv_nvs, u_nvs);
            }
        }
    }
    return raw;
}

template <int R>
__device__ __forceinline__ int resolve_raw_dst_global(
    int entry, int i, int gw, int E, int expert_bits, int expert_mask,
    const Routes& routes, const int* warp_hist,
    const int* d0, const int* d1, const int* d2, const int* d3,
    const int* tqr_ptr, const int* ends_ptr, const int* biases_ptr) {
    int e, within;
    if (entry >= 0) {
        e = entry & expert_mask;
        within = entry >> expert_bits;
    } else {
        unsigned dummy = 0;
        e = routes.slot<false>(i, dummy);
        within = ~entry;
    }
    const unsigned ord = static_cast<unsigned>(within + ld_global_cg_s32(warp_hist + static_cast<long long>(gw) * E + e));
    const unsigned tqr = static_cast<unsigned>(ld_global_cg_s32(tqr_ptr + e));
    const unsigned tq = tqr >> 5;
    const unsigned tr = tqr & 31u;
    const int v = stripe17_index(ord, tq, tr);

    const int bias = ld_global_cg_s32(d0 + e);
    int raw = v + bias;
    if (bias < 0) {
        raw = v + ~bias;
        const int lower = ld_global_cg_s32(d1 + e);
        const int hi = ld_global_cg_s32(d2 + e);
        const int lo = (lower >= 0) ? lower : (-lower - 1);
        if (v < lo || v >= hi) {
            const int alt = ld_global_cg_s32(d3 + e);
            if (lower >= 0) {
                raw = v + alt;
            } else {
                const int u = v - (v >= hi ? (hi - lo) : 0);
                int a, sz;
                if constexpr (R <= 64) {
                    const unsigned ualt = static_cast<unsigned>(alt);
                    a = static_cast<int>(ualt >> 7);
                    sz = static_cast<int>(ualt & 0x7fu);
                } else {
                    a = alt / (R + 1);
                    sz = alt - a * (R + 1);
                }
                int b = a + sz - 1;
                while (a < b) {
                    const int mid = (a + b) >> 1;
                    if (ld_global_cg_s32(ends_ptr + mid) > u) b = mid;
                    else a = mid + 1;
                }
                raw = u + ld_global_cg_s32(biases_ptr + a);
            }
        }
    }
    return raw;
}

template <int R, typename MaskT>
__device__ __forceinline__ MaskT shfl_mask(MaskT v, int src) {
    if constexpr (R <= 32) {
        return shuffle_lane(static_cast<unsigned>(v), src);
    } else {
        const unsigned lo = shuffle_lane(static_cast<unsigned>(v), src);
        const unsigned hi = shuffle_lane(static_cast<unsigned>(v >> 32), src);
        return static_cast<MaskT>(lo) | (static_cast<MaskT>(hi) << 32);
    }
}

// Each lane handles four routes. Synchronize once before exchanging masks
// across the lanes of a token, then combine only earlier lanes' destinations.
template <int R, int KVal, typename MaskT>
__device__ __forceinline__ MaskT canonicalize_subwarp_prior(MaskT m, int lane) {
    MaskT prior = 0;
    if constexpr (KVal == 8) {
        fast_warpsync();
        const MaskT pm = shfl_mask<R, MaskT>(m, lane ^ 1);
        prior = (lane & 1) ? pm : static_cast<MaskT>(0);
    } else if constexpr (KVal == 16) {
        const int sub = lane & 3;
        const int bl = lane & ~3;
        fast_warpsync();
        const MaskT m0 = shfl_mask<R, MaskT>(m, bl);
        const MaskT m1 = shfl_mask<R, MaskT>(m, bl + 1);
        const MaskT m2 = shfl_mask<R, MaskT>(m, bl + 2);
        prior = (sub >= 1 ? m0 : static_cast<MaskT>(0))
              | (sub >= 2 ? m1 : static_cast<MaskT>(0))
              | (sub >= 3 ? m2 : static_cast<MaskT>(0));
    } else if constexpr (KVal == 32) {
        const int sub = lane & 7;
        MaskT run = m;
        fast_warpsync();
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int src = sub >= off ? lane - off : lane;
            const MaskT y = shfl_mask<R, MaskT>(run, src);
            run |= (sub >= off ? y : static_cast<MaskT>(0));
        }
        const int prev_lane = sub > 0 ? lane - 1 : lane;
        const MaskT pm = shfl_mask<R, MaskT>(run, prev_lane);
        prior = (sub > 0) ? pm : static_cast<MaskT>(0);
    }
    return prior;
}

// Each warp claims a tile and caches its own histogram. With no CTA barrier
// inside the loop the last CTA can join after local_two_stage_d1_cta.
template <int R, int KVal>
__device__ __forceinline__ void emit_and_canonicalize_warptile_smem_k(
    int* dst, int s, int E, int E_pad, int ends_base, int biases_base, int wh_base,
    int s_per_warp, int active_warps, int expert_bits, int expert_mask,
    unsigned u_nvs, unsigned inv_nvs,
    const int* warp_hist, int* next_wt) {
    static_assert(R <= 64);
    using MaskT = typename std::conditional<(R <= 32), unsigned int, unsigned long long>::type;
    const int tid = threadIdx.x;
    const int warp = read_uniform(tid >> 5);
    const int lane = tid & 31;
    const int wh_off = wh_base + warp * E_pad;
    int4* dst4 = reinterpret_cast<int4*>(dst);
    const int n4 = (s * KVal) >> 2;
    const long long wt_n4 = (static_cast<long long>(s_per_warp) * KVal) >> 2;

    auto process_chunk = [&](int idx, int4 in, bool valid) {
        int4 v = make_int4(0, 0, 0, 0);
        MaskT b0 = 0, b1 = 0, b2 = 0, b3 = 0, m = 0;
        if (valid) {
            unsigned r0, r1, r2, r3;
            v.x = resolve_raw_dst_smem(
                in.x, E_pad, ends_base, biases_base, wh_off,
                expert_bits, expert_mask, u_nvs, inv_nvs, r0);
            v.y = resolve_raw_dst_smem(
                in.y, E_pad, ends_base, biases_base, wh_off,
                expert_bits, expert_mask, u_nvs, inv_nvs, r1);
            v.z = resolve_raw_dst_smem(
                in.z, E_pad, ends_base, biases_base, wh_off,
                expert_bits, expert_mask, u_nvs, inv_nvs, r2);
            v.w = resolve_raw_dst_smem(
                in.w, E_pad, ends_base, biases_base, wh_off,
                expert_bits, expert_mask, u_nvs, inv_nvs, r3);
            b0 = static_cast<MaskT>(1) << r0;
            b1 = static_cast<MaskT>(1) << r1;
            b2 = static_cast<MaskT>(1) << r2;
            b3 = static_cast<MaskT>(1) << r3;
            m = b0 | b1 | b2 | b3;
        }
        MaskT prior = canonicalize_subwarp_prior<R, KVal, MaskT>(m, lane);
        if (valid) {
            v.x = (prior & b0) ? ~v.x : v.x; prior |= b0;
            v.y = (prior & b1) ? ~v.y : v.y; prior |= b1;
            v.z = (prior & b2) ? ~v.z : v.z; prior |= b2;
            v.w = (prior & b3) ? ~v.w : v.w;
            dst4[idx] = v;
        }
    };

    while (true) {
        int gw = 0;
        if (lane == 0) gw = atom_add_relaxed_gpu_s32(next_wt, 1);
        gw = static_cast<int>(warp_bcast_u32(static_cast<unsigned>(gw), 0));
        if (gw >= active_warps) break;

        const int* g_wh = warp_hist + static_cast<long long>(gw) * E;
        if (((E & 3) == 0) && ((reinterpret_cast<uintptr_t>(g_wh) & 15u) == 0u)) {
            const int4* g4 = reinterpret_cast<const int4*>(g_wh);
            int4* s4 = reinterpret_cast<int4*>(kPlanSmem + wh_off);
            const int e4 = E >> 2;
            for (int j = lane; j < e4; j += 32) s4[j] = ld_global_cg_v4_s32(g4 + j);
        } else {
            for (int j = lane; j < E; j += 32) kPlanSmem[wh_off + j] = ld_global_cg_s32(g_wh + j);
        }
        fast_warpsync();

        const long long tb_ll = static_cast<long long>(gw) * wt_n4;
        const int t_begin = read_uniform((tb_ll < static_cast<long long>(n4)) ? static_cast<int>(tb_ll) : n4);
        const int t_end = read_uniform((tb_ll + wt_n4 < static_cast<long long>(n4))
                                           ? static_cast<int>(tb_ll + wt_n4)
                                           : n4);
        const int t_full = read_uniform(t_begin + ((t_end - t_begin) & ~31));

        // Software-pipelined 32-lane full chunks (128B global read overlaps resolve + shuffles).
        if (t_begin < t_full) {
            int4 cur = ld_global_cg_v4_s32(dst4 + t_begin + lane);
            for (int idx = t_begin + lane; idx < t_full; idx += 32) {
                const int next_idx = idx + 32;
                const int4 nxt = (next_idx < t_full) ? ld_global_cg_v4_s32(dst4 + next_idx) : make_int4(0, 0, 0, 0);
                process_chunk(idx, cur, true);
                cur = nxt;
            }
        }

        if (t_end > t_full) {
            const int idx = t_full + lane;
            const bool valid = (idx < t_end);
            const int4 in = valid ? ld_global_cg_v4_s32(dst4 + idx) : make_int4(0, 0, 0, 0);
            process_chunk(idx, in, valid);
        }
    }
}

template <int R, int Threads>
__device__ __forceinline__ void emit_and_canonicalize_global_fallback(
    int* dst, int s, int k, int E, int s_per_warp, int expert_bits, int expert_mask,
    unsigned u_nvs, unsigned inv_nvs, const Routes& routes, const int* warp_hist,
    const int* d0, const int* d1, const int* d2, const int* d3,
    const int* tqr_ptr, const int* ends_ptr, const int* biases_ptr) {
    const int gid = blockIdx.x * Threads + threadIdx.x;
    const int step = gridDim.x * Threads;
    const int n = s * k;
    if (k == 1) {
        for (int i = gid; i < n; i += step) {
            const int gw = i / s_per_warp;
            dst[i] = resolve_raw_dst_global<R>(ld_global_cg_s32(dst + i), i, gw, E, expert_bits, expert_mask,
                                               routes, warp_hist, d0, d1, d2, d3,
                                               tqr_ptr, ends_ptr, biases_ptr);
        }
        return;
    }
    for (int token = gid; token < s; token += step) {
        const int gw = token / s_per_warp;
        const int base = token * k;
        unsigned long long low = 0ull, high = 0ull;
        for (int c = 0; c < k; ++c) {
            const int raw = resolve_raw_dst_global<R>(ld_global_cg_s32(dst + base + c), base + c, gw, E,
                                                      expert_bits, expert_mask, routes, warp_hist,
                                                      d0, d1, d2, d3, tqr_ptr, ends_ptr, biases_ptr);
            const unsigned d = fast_owner(static_cast<unsigned>(raw), inv_nvs, u_nvs);
            bool dup = false;
            if constexpr (R <= 64) {
                const unsigned long long bit = 1ull << d;
                dup = (low & bit) != 0ull;
                low |= bit;
            } else if constexpr (R <= 128) {
                const unsigned long long bit = 1ull << (d & 63u);
                if (d < 64u) { dup = (low & bit) != 0ull; low |= bit; }
                else { dup = (high & bit) != 0ull; high |= bit; }
            } else {
                for (int j = 0; j < c; ++j) {
                    const int prev = dst[base + j];
                    if (fast_owner(static_cast<unsigned>(prev < 0 ? ~prev : prev), inv_nvs, u_nvs) == d) {
                        dup = true;
                        break;
                    }
                }
            }
            dst[base + c] = dup ? ~raw : raw;
        }
    }
}

}  // namespace planning_detail

template <int R, int Threads, int KSpec, int FusedSmem>
__global__ __launch_bounds__(Threads, 1)
void planning_impl(
    const int* tpe, const int* topk, const int* shards, const int* quotas,
    int* meta, int* dst, int* cu, int* copies, int* zero,
    int* slot_counts, int* two_stage, int* plan_ws, int* bar,
    int rank, int slots, unsigned inv_slots, int real, int local, int s, int k,
    long long stride_s, long long stride_k, int capacity, int nvs, unsigned inv_nvs,
    int meta_stride, int tpe_off, int barrier_off, unsigned inv_a1,
    int padding, int smem_bytes) {
    using namespace planning_detail;
    static_assert(Threads % 32 == 0);
    constexpr int Warps = Threads / 32;
    constexpr int MaskWords = (R + 31) / 32;
    const int E = R * slots;
    const int n = s * k;
    const int blocks = gridDim.x, bid = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, w_in_blk = read_uniform(tid >> 5);
    const int gid = bid * Threads + tid, step = blocks * Threads;
    const int total_warps = blocks * Warps;
    const int s_per_warp = (s + total_warps - 1) / total_warps;
    const int active_warps = (s_per_warp > 0) ? ((s + s_per_warp - 1) / s_per_warp) : 0;
    const Routes routes{topk, tpe, shards, E, real, k, stride_s, stride_k};

    const int bins = align4(E + 1);
    const int smem_words = smem_bytes >> 2;

    int ws_off = 0;
    int* warp_hist = plan_ws + ws_off; ws_off += align4(total_warps * E);
    int* rd = plan_ws + ws_off;        ws_off += align4(6 * R);
    int* ed = plan_ws + ws_off;        ws_off += align4(4 * E);
    int* ids = plan_ws + ws_off;       ws_off += align4(R * E);
    int* amounts = plan_ws + ws_off;   ws_off += align4(R * E);
    int* ctrl = plan_ws + ws_off;      ws_off += align4(4);
    int* route_desc = plan_ws + ws_off; ws_off += align4(4 * E);
    unsigned* route_masks = reinterpret_cast<unsigned*>(plan_ws + ws_off); ws_off += align4(E * MaskWords);
    int* route_ends = plan_ws + ws_off;
    int* route_biases = route_ends + E;
    ws_off += align4(2 * E);
    int* total_qr_arr = plan_ws + ws_off; ws_off += align4(E);
    // route_cursor: RC_INTERVALS, RC_NEXT_WT
    int* route_cursor = plan_ws + ws_off; ws_off += align4(4);
    int* g_place_sp = plan_ws + ws_off; ws_off += align4(place_scratch_words(R, E));
    int* g_rail_sp = plan_ws + ws_off;  ws_off += align4(rail_scratch_words(R, E));
    int* g_merge_sp = plan_ws + ws_off;

    int* local_meta = meta + static_cast<long long>(rank) * meta_stride;
    // Double-buffered TPE bank eliminates exit rank barrier even on back-to-back calls.
    // All CTAs read plan_epoch before grid_sync #2; bid == 0 updates it AFTER grid_sync #2
    // so no slow-starting CTA can ever observe plan_epoch + 1.
    const int plan_epoch = read_uniform(ld_global_cg_s32(local_meta + barrier_off + 3));
    const int bank = plan_epoch & 1;
    const int tpe_bank_off = tpe_off + bank * R * E;
    int* source_counts = local_meta + tpe_bank_off;

    // ------------------------------------------------------------------------
    // Phase A1: Broadcast local TPE row to every peer across all CTAs
    // (bank-selected, rank-rotated, multiply-high fast_owner with zero division).
    // ------------------------------------------------------------------------
    const bool a1_v4 = (((E | tpe_bank_off | meta_stride) & 3) == 0);
    if (a1_v4) {
        const int vectors = E >> 2;
        const unsigned u_vec = static_cast<unsigned>(vectors);
        const bool tpe_v4 = (!routes.shards) && ((reinterpret_cast<uintptr_t>(routes.tpe) & 15u) == 0u);
        for (int i = gid; i < R * vectors; i += step) {
            const int d_raw = static_cast<int>(fast_owner(static_cast<unsigned>(i), inv_a1, u_vec));
            const int v_idx = i - d_raw * vectors;
            const int e = v_idx << 2;
            const int d = (rank + d_raw) >= R ? (rank + d_raw - R) : (rank + d_raw);
            int* out = meta + static_cast<long long>(d) * meta_stride + tpe_bank_off + rank * E + e;
            if (tpe_v4) {
                const int4 c = reinterpret_cast<const int4*>(routes.tpe)[v_idx];
                st_global_v4_s32(out, c.x, c.y, c.z, c.w);
            } else {
                st_global_v4_s32(out, routes.count(e), routes.count(e + 1),
                                 routes.count(e + 2), routes.count(e + 3));
            }
        }
    } else {
        const unsigned u_E = static_cast<unsigned>(E);
        for (int i = gid; i < R * E; i += step) {
            const int d_raw = static_cast<int>(fast_owner(static_cast<unsigned>(i), inv_a1, u_E));
            const int e = i - d_raw * E;
            const int d = (rank + d_raw) >= R ? (rank + d_raw - R) : (rank + d_raw);
            meta[static_cast<long long>(d) * meta_stride + tpe_bank_off + rank * E + e] = routes.count(e);
        }
    }
    // Align all warps so an early system fence cannot stall in-flight
    // peer TPE stores on the CU.
    __syncthreads();
    __threadfence_system();
    grid_sync(bar, blocks, tid);

    int sync1_status = 0;
    if (bid == 0) {
        sync1_status = rank_barrier_arrive<R>(meta, meta_stride, barrier_off, rank, tid);
    }

    // ------------------------------------------------------------------------
    // Sync-1-overlapped rank-local work:
    //  - Zero rank-local route_masks and route_cursor[RC_INTERVALS, RC_NEXT_WT].
    //  - Phase A3: Single-pass match.any local ordinals into warp_hist + dst.
    // All fenced by post-A3 grid_sync #2 before Phase B / Phase C reads them.
    // ------------------------------------------------------------------------
    for (int i = gid; i < E * MaskWords; i += step) route_masks[i] = 0u;
    if (gid == 0) {
        route_cursor[RC_INTERVALS] = 0;
        route_cursor[RC_NEXT_WT] = 0;
    }

    const int expert_bits = 32 - __clz(E > 1 ? static_cast<unsigned>(E - 1) : 1u);
    const int expert_mask = (1 << expert_bits) - 1;
    const int max_packed_ord = 0x7fffffff >> expert_bits;
    const bool a3_no_overflow =
        (static_cast<long long>(s_per_warp) * k - 1 <= static_cast<long long>(max_packed_ord));

    if (routes.is_flat_unsharded()) {
        local_ordinals_pass_warptile<Threads, true>(
            routes, n, E, bins, s_per_warp, k, active_warps,
            expert_bits, max_packed_ord, warp_hist, dst, bid, tid);
    } else {
        local_ordinals_pass_warptile<Threads, false>(
            routes, n, E, bins, s_per_warp, k, active_warps,
            expert_bits, max_packed_ord, warp_hist, dst, bid, tid);
    }

    // Complete Sync 1 wait and fence remote source_counts, local warp_hist,
    // dst, route_masks, and route_cursor.
    __threadfence();
    if (bid == 0) {
        rank_barrier_wait(meta, meta_stride, barrier_off, rank, R, sync1_status, tid);
    }
    grid_sync(bar, blocks, tid);

    // Advance plan_epoch strictly AFTER grid_sync #2 so no slow-starting CTA
    // reading plan_epoch at kernel entry can ever observe plan_epoch + 1.
    if (bid == 0 && tid == 0) {
        local_meta[barrier_off + 3] = static_cast<int>(static_cast<unsigned>(plan_epoch) + 1u);
    }

    // ------------------------------------------------------------------------
    // Fused Phase B (B1a + B1b + B2 + B3 + B4a + B4b):
    //   - CTA 0 (bid == 0): runs B1a..B4b entirely in kPlanSmem[0..smem_words).
    //   - CTAs 1..blocks-1: simultaneously run round-robin 32-expert-group
    //     coalesced warp_hist prefix scan + total_qr_arr + tpe consistency check.
    // ------------------------------------------------------------------------
    const long long max_exp_total = static_cast<long long>(R) * static_cast<long long>(capacity);
    const bool pow2_pad = (padding & (padding - 1)) == 0;

    if constexpr (FusedSmem != 0) {
        if (bid == 0) {
            // Partition kPlanSmem[0 .. smem_words) into persistent Phase B tables + overlay:
            //   [0, 6*R)                     : s_rd
            //   [6*R, 6*R + 4*E)             : s_ed
            //   [6*R + 4*E, 6*R + 4*E + 4)   : s_ctrl
            //   [hdr_words, +2*R*s_cap)      : compact s_ids / s_amts
            //   [scratch_off, +overlay)      : reused sequentially by B3a/B3b/B4a
            const int rd_off = 0;
            const int ed_off = 6 * R;
            const int ctrl_off = ed_off + 4 * E;
            const int hdr_words = align4(ctrl_off + 4);
            const int pw = place_scratch_words(R, E);
            const int lw = layout_scratch_words(E, Warps);
            const int mw = merge_scratch_words(R, E, slots);
            const int m1 = pw > lw ? pw : lw;
            const int overlay_words = m1 > mw ? m1 : mw;
            int s_cap = 0;
            if (smem_words - hdr_words - overlay_words >= 2 * R) {
                s_cap = (smem_words - hdr_words - overlay_words) / (2 * R);
                if (s_cap > E) s_cap = E;
                while (s_cap > 0 && align4(hdr_words + 2 * R * s_cap) + overlay_words > smem_words) {
                    --s_cap;
                }
            }
            const int s_ids_off = hdr_words;
            const int s_amts_off = s_ids_off + R * s_cap;
            const int scratch_off = align4(s_amts_off + R * s_cap);

            SpSlice<true> s_rd{nullptr, rd_off};
            SpSlice<true> s_ed{nullptr, ed_off};
            SpSlice<true> s_ctrl{nullptr, ctrl_off};
            SpSlice<true> s_scratch{nullptr, scratch_off};
            const ReceiptTable<true> rtbl{ids, amounts, E, s_ids_off, s_amts_off, s_cap};

            // Fused B1a_ed: unrolled sum of source_counts -> s_ed[ED_COUNT/KEPT/FAN].
            for (int e = tid; e < E; e += Threads) {
                long long total = 0;
                if constexpr (R % 4 == 0) {
                    #pragma unroll 1
                    for (int r = 0; r < R; r += 4) {
                        const int c0 = ld_global_cv_s32(source_counts + (r + 0) * E + e);
                        const int c1 = ld_global_cv_s32(source_counts + (r + 1) * E + e);
                        const int c2 = ld_global_cv_s32(source_counts + (r + 2) * E + e);
                        const int c3 = ld_global_cv_s32(source_counts + (r + 3) * E + e);
                        if ((c0 | c1 | c2 | c3) < 0) device_trap();
                        total += static_cast<long long>(c0) + static_cast<long long>(c1)
                               + static_cast<long long>(c2) + static_cast<long long>(c3);
                    }
                } else {
                    for (int r = 0; r < R; ++r) {
                        const int c = ld_global_cv_s32(source_counts + r * E + e);
                        if (c < 0) device_trap();
                        total += static_cast<long long>(c);
                    }
                }
                if (total < 0 || total > max_exp_total) device_trap();
                const int tot_i = static_cast<int>(total);
                s_ed[ED_COUNT * E + e] = tot_i;
                s_ed[ED_KEPT * E + e] = tot_i;
                s_ed[ED_FAN * E + e] = 0;
            }
            __syncthreads();

            // B1b. Reduce each rank in one warp, then share the sort across
            // all available warps to cover ranks with many experts.
            for (int r = w_in_blk; r < R; r += Warps) {
                const int q_r = quotas[r];
                const int start = r * slots;
                long long sub = 0;
                for (int slot = lane; slot < slots; slot += 32) {
                    sub += static_cast<long long>(s_ed[ED_COUNT * E + start + slot]);
                }
                const int tlo = warp_redux_add_s32(static_cast<int>(sub & 65535LL));
                const int thi = warp_redux_add_s32(static_cast<int>(sub >> 16));
                if (lane == 0) {
                    write_rank_stats<R>(s_rd, r, q_r, capacity, tlo, thi);
                }
            }

            constexpr int Wpr = (Warps >= R) ? (Warps / R) : 1;
            for (int r = w_in_blk / Wpr; r < R; r += Warps) {
                sort_rank_experts<R>(s_rd, s_ed, r, slots, (w_in_blk % Wpr) * 32 + lane, Wpr * 32);
            }
            __syncthreads();

            place_and_merge<R, Threads>(
                s_scratch, s_scratch, s_rd, s_ed, rtbl, s_ctrl, slots, capacity, inv_slots, tid, w_in_blk, lane);

            rank_layout<R, Threads>(
                scratch_off, rank, slots, local, padding, pow2_pad, nvs,
                s_rd, s_ed, rtbl, slot_counts, copies, route_desc, route_masks,
                cu, zero, w_in_blk, lane);

            // Fused B4b: build_intervals on CTA 0.
            build_intervals_range<R, Threads, true>(
                E, slots, inv_slots, s_ed, ids, amounts, route_masks,
                route_desc, route_ends, route_biases, route_cursor,
                0, 1);
        } else {
            scan_warp_hist_and_tqr<R, Threads, false>(
                routes, source_counts, warp_hist, total_qr_arr, ed,
                E, rank, active_warps, max_exp_total,
                bid - 1, blocks - 1, w_in_blk, lane);
        }
        __threadfence();
        grid_sync(bar, blocks, tid);
    } else {
        // General fallback (blocks == 1 or huge E exceeding SMEM).
        scan_warp_hist_and_tqr<R, Threads, true>(
            routes, source_counts, warp_hist, total_qr_arr, ed,
            E, rank, active_warps, max_exp_total,
            bid, blocks, w_in_blk, lane);
        __threadfence();
        grid_sync(bar, blocks, tid);

        for (int r = bid; r < R; r += blocks) {
            owner_stats_cta_global<R, Threads>(r, slots, capacity, quotas, rd, ed, tid);
        }
        __threadfence();
        grid_sync(bar, blocks, tid);

        SpSlice<false> g_rd{rd, 0};
        SpSlice<false> g_ed{ed, 0};
        const ReceiptTable<false> g_rtbl{ids, amounts, E, 0, 0, 0};
        if (bid == 0) {
            place_and_merge<R, Threads>(
                SpSlice<false>{g_place_sp, 0}, SpSlice<false>{g_merge_sp, 0}, g_rd, g_ed, g_rtbl,
                SpSlice<false>{ctrl, 0}, slots, capacity, inv_slots, tid, w_in_blk, lane);
        }
        __threadfence();
        grid_sync(bar, blocks, tid);

        rank_layout<R, Threads>(
            0, rank, slots, local, padding, pow2_pad, nvs,
            g_rd, g_ed, g_rtbl, slot_counts, copies, route_desc, route_masks,
            cu, zero, w_in_blk, lane);
        __threadfence();
        grid_sync(bar, blocks, tid);

        if (blocks > 1) {
            if (bid == 0) {
                local_two_stage_d1_cta<R, Threads, false>(
                    SpSlice<false>{g_rail_sp, 0}, route_masks, two_stage, slots, inv_slots);
            } else {
                build_intervals_range<R, Threads, false>(
                    E, slots, inv_slots, g_ed, ids, amounts, route_masks,
                    route_desc, route_ends, route_biases, route_cursor,
                    1, blocks - 1);
            }
        } else {
            build_intervals_range<R, Threads, false>(
                E, slots, inv_slots, g_ed, ids, amounts, route_masks,
                route_desc, route_ends, route_biases, route_cursor,
                0, 1);
            __syncthreads();
            local_two_stage_d1_cta<R, Threads, false>(
                SpSlice<false>{g_rail_sp, 0}, route_masks, two_stage, slots, inv_slots);
        }
        __threadfence();
        grid_sync(bar, blocks, tid);
    }

    // ------------------------------------------------------------------------
    // Overlap local_two_stage on CTA blocks-1 with work-stealing Phase C on
    // CTAs 0..blocks-2 (zero extra grid_sync).
    // ------------------------------------------------------------------------
    if constexpr (FusedSmem != 0) {
        if (bid == blocks - 1) {
            local_two_stage_d1_cta<R, Threads, true>(
                SpSlice<true>{nullptr, 0}, route_masks, two_stage, slots, inv_slots);
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Phase C. Resolve destinations and mark duplicate ranks per token.
    // Cache per-expert descriptors, intervals and per-warp counts together.
    // ------------------------------------------------------------------------
    const unsigned u_nvs = static_cast<unsigned>(nvs);
    if constexpr (R <= 64 && (KSpec == 4 || KSpec == 8 || KSpec == 16 || KSpec == 32)) {
        const int used_intervals = read_uniform(ld_global_cg_s32(route_cursor + RC_INTERVALS));
        const int E_pad = align4(E);
        const int ends_base = 6 * E_pad;
        const int biases_base = ends_base + used_intervals;
        const int wh_base = align4(biases_base + used_intervals);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
        const bool smem_fits = smem_words >= wh_base + Warps * E_pad;
        const bool pack_owner = max_exp_total < (1LL << 21) * 17LL;
        if (smem_fits && aligned16 && pack_owner && a3_no_overflow) {
            const unsigned u_slots = static_cast<unsigned>(slots);
            for (int e = tid; e < E; e += Threads) {
                const int b = ld_global_cg_s32(route_desc + e);
                unsigned tqr = static_cast<unsigned>(ld_global_cg_s32(total_qr_arr + e));
                const unsigned home_dest = (b >= 0)
                    ? fast_owner(static_cast<unsigned>(b), inv_nvs, u_nvs)
                    : fast_owner(static_cast<unsigned>(e), inv_slots, u_slots);
                tqr |= ((home_dest & 63u) << 26);
                reinterpret_cast<int2*>(kPlanSmem)[e] = make_int2(b, static_cast<int>(tqr));
                if (b < 0) {
                    const int lower = ld_global_cg_s32(route_desc + E + e);
                    const int hi = ld_global_cg_s32(route_desc + 2 * E + e);
                    const int alt = ld_global_cg_s32(route_desc + 3 * E + e);
                    int cold_w = 0;
                    if (lower < 0) {
                        const unsigned ualt = static_cast<unsigned>(alt);
                        const int a = static_cast<int>(ualt >> 7);
                        const int sz = static_cast<int>(ualt & 0x7fu);
                        cold_w = ld_global_cg_s32(route_ends + a + ((sz - 1) >> 1));
                    } else {
                        const unsigned sample_raw = static_cast<unsigned>(alt + (lower > 0 ? 0 : hi));
                        cold_w = static_cast<int>(fast_owner(sample_raw, inv_nvs, u_nvs));
                    }
                    reinterpret_cast<int4*>(kPlanSmem + 2 * E_pad)[e] = make_int4(lower, hi, alt, cold_w);
                }
            }
            for (int i = tid; i < used_intervals; i += Threads) {
                kPlanSmem[ends_base + i] = ld_global_cg_s32(route_ends + i);
                kPlanSmem[biases_base + i] = ld_global_cg_s32(route_biases + i);
            }
            __syncthreads();

            emit_and_canonicalize_warptile_smem_k<R, KSpec>(
                dst, s, E, E_pad, ends_base, biases_base, wh_base,
                s_per_warp, active_warps, expert_bits, expert_mask,
                u_nvs, inv_nvs, warp_hist, route_cursor + RC_NEXT_WT);
            return;
        }
    }

    emit_and_canonicalize_global_fallback<R, Threads>(
        dst, s, k, E, s_per_warp, expert_bits, expert_mask, u_nvs, inv_nvs,
        routes, warp_hist, route_desc, route_desc + E, route_desc + 2 * E,
        route_desc + 3 * E, total_qr_arr, route_ends, route_biases);
}

}  // namespace moonep
