"""Build the ICN routing plan in one cooperative CUDA C++ launch."""

from __future__ import annotations

import torch

from ._jit import launch
from .comm_plan import MoonEPCommPlan, _align4, allocate_planning_outputs
from .expert_layout import _expert_range
from .rail_plan import FOREIGN, HOME, LOCAL_FORWARD, OWNER, REPLICA, RailPlan

__all__ = [
    "FOREIGN",
    "HOME",
    "LOCAL_FORWARD",
    "OWNER",
    "REPLICA",
    "MoonEPCommPlan",
    "RailPlan",
    "allocate_planning_outputs",
    "launch_planning",
]


def planning_shared_bytes(device) -> int:
    """Return usable dynamic SMEM bytes per block with 4 KiB compiler headroom."""
    props = torch.cuda.get_device_properties(device)
    return min(getattr(props, "shared_memory_per_block_optin", 0) or 192 * 1024, 256 * 1024) - 4096


def _scratch_words(R: int, E: int, warps: int = 32) -> tuple[int, int, int, int]:
    """Return int32 scratch word counts for (place, merge/pack, local_two_stage, layout).

    Single source of truth shared by SMEM sizing, workspace allocation, and the
    FusedSmem eligibility check (must match planning.cuh).
    """
    slots = E // R
    place_words = 3 * E + 11 * R + 4
    merge_words = max(R + E + slots, 3 * R + 2 * slots)
    rail_words = 2 * E + R + 2
    layout_words = 3 * E + warps
    return place_words, merge_words, rail_words, layout_words


def _planning_histogram(R: int, E: int, shared_bytes: int) -> tuple[int, int]:
    """Pick the largest CTA whose per-warp A3 histograms fit, returning threads and int32 words."""
    if E > 65536:
        raise ValueError(f"planning requires E <= 65536, got E={E}")
    bins = _align4(E + 1)
    for threads in (1024, 512, 256, 128, 64, 32):
        words = (threads // 32) * bins
        if 4 * words <= shared_bytes:
            return threads, words
    raise ValueError(f"planning R={R}, E={E} exceeds the {shared_bytes}-byte shared memory budget")


def _planning_config(
    R: int, E: int, num_sms: int, shared_bytes: int = 252 * 1024
) -> tuple[int, int, bool]:
    """Choose (threads, smem_bytes, fused_smem_ok) fitting inside the CU's shared memory."""
    threads, hist_words = _planning_histogram(R, E, shared_bytes)
    warps = threads // 32
    slots = E // R
    place_words, merge_words, rail_words, layout_words = _scratch_words(R, E, warps)

    # Phase B SMEM-resident persistent tables (s_rd, s_ed, s_ctrl, optional compact s_ids/s_amts)
    # plus sequential overlay scratch (B1a/B3a/B3b/B4a).
    hdr_words = _align4(6 * R + 4 * E + 4)
    overlay_words = max(place_words, merge_words, layout_words)
    fused_min_words = hdr_words + overlay_words
    ideal_cap = min(E, max(2 * slots, 32))
    fused_ideal_words = _align4(hdr_words + 2 * R * ideal_cap) + overlay_words

    # Phase C packed SMEM cache: int2 s_hot[E_pad] + int4 s_cold[E_pad] + intervals[2*E]
    # plus optional warp-private s_wh[warps][E_pad].
    e_pad = _align4(E)
    phase_c_base_words = _align4(6 * e_pad + 2 * E)
    phase_c_warptile_words = phase_c_base_words + warps * e_pad

    # All phases reuse the same allocation. Keep sizes in int32 words until launch.
    smem_words = hist_words
    for words in (rail_words, fused_min_words, fused_ideal_words, phase_c_base_words, phase_c_warptile_words):
        if 4 * words <= shared_bytes:
            smem_words = max(smem_words, words)
    smem_words = min(_align4(smem_words), (shared_bytes // 4) & ~3)
    fused_smem_ok = num_sms > 1 and smem_words >= max(fused_min_words, rail_words)
    return threads, 4 * smem_words, fused_smem_ok


def planning_workspace_words(R: int, E: int, num_sms: int, shared_bytes: int = 252 * 1024) -> int:
    """Return int32 workspace length needed for planning_impl."""
    threads, _ = _planning_histogram(R, E, shared_bytes)
    warps = threads // 32
    total_warps = num_sms * warps
    mask_words = (R + 31) // 32
    place_words, merge_words, rail_words, _ = _scratch_words(R, E, warps)
    words = 0
    words += _align4(total_warps * E)        # warp_hist [total_warps, E]
    words += _align4(6 * R)                  # rd [6, R]
    words += _align4(4 * E)                  # ed [4, E]
    words += _align4(R * E)                  # ids [R, E]
    words += _align4(R * E)                  # amounts [R, E]
    words += _align4(4)                      # ctrl [4]
    words += _align4(4 * E)                  # route_desc [4, E]
    words += _align4(E * mask_words)         # route_masks [E, mask_words]
    words += _align4(2 * E)                  # route_intervals (ends[E], biases[E])
    words += _align4(E)                      # total_qr packed ((tq << 5) | tr) [E]
    words += _align4(4)                      # route_cursor ([0]=intervals, [1]=next_wt)
    # Global spillbacks when E is huge (> ~12k) and exceeds SMEM:
    words += _align4(place_words)            # fallback place scratch
    words += _align4(rail_words)             # fallback rail scratch
    words += _align4(merge_words)            # fallback merge/pack scratch
    return words


def launch_planning(
    ctx: dict,
    topk_experts_flat: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    cu_seqlens: torch.Tensor,
    plan: MoonEPCommPlan,
) -> None:
    """Write routing, placement, slot counts, two-stage flags and padding metadata."""
    plan._check_token_layout(ctx)
    R, E = int(ctx["R"]), int(ctx["E"])
    rank = int(ctx["rank"])
    slots = E // R
    real = int(ctx.get("num_experts", E))
    local = len(_expert_range(real, R, rank))
    S, K = int(ctx["S"]), int(ctx["K"])
    N = S * K
    if cu_seqlens.shape != (local + slots,) or cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be contiguous int32 [local_experts + slots]")
    if topk_experts_flat.dtype != torch.int32 or topk_experts_flat.numel() != N:
        raise ValueError("topk_experts must contain S*K int32 entries")
    if tokens_per_expert.dtype != torch.int32 or tokens_per_expert.numel() != real or not tokens_per_expert.is_contiguous():
        raise ValueError("tokens_per_expert must contain one contiguous int32 count per real expert")
    for name, tensor, shape in (
        ("slot_counts", plan.rail.slot_counts, (R, 2 * slots)),
        ("two_stage", plan.rail.two_stage, (E,)),
    ):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32
                or tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError(f"plan.rail.{name} must be contiguous int32 with shape {shape}")

    meta = ctx["meta_buf"]
    if any(
        t.device != meta.device
        for t in (cu_seqlens, topk_experts_flat, tokens_per_expert, plan.dst,
                  plan.experts_to_copy, plan.zero_fill_ranges,
                  plan.rail.slot_counts, plan.rail.two_stage)
    ):
        raise ValueError("planning tensors must be on the Buffer device")

    topk = topk_experts_flat
    if topk.shape != (S, K):
        topk = topk.reshape(S, K)
    stride_s, stride_k = topk.stride()

    nvs = int(ctx["NvS"])
    inv_nvs = (1 << 32) // nvs if nvs > 1 else 0xFFFFFFFF
    inv_slots = (1 << 32) // slots if slots > 1 else 0xFFFFFFFF

    meta_stride = int(ctx["meta_chunk_padded"])
    tpe_off = int(ctx["TPE_OFF"])
    a1_div = (E >> 2) if ((E | tpe_off | meta_stride) & 3) == 0 else E
    inv_a1 = (1 << 32) // a1_div if a1_div > 1 else 0xFFFFFFFF

    max_shared = planning_shared_bytes(meta.device)
    num_sms = int(ctx["num_sms"])
    threads, smem, fused_smem_ok = _planning_config(R, E, num_sms, max_shared)

    k_spec = K if (R <= 64 and K in (4, 8, 16, 32)) else 0
    fused_smem = int(fused_smem_ok)
    with torch.cuda.device(meta.device):
        launch(
            "planning_impl",
            (R, threads, k_spec, fused_smem),
            (
                tokens_per_expert, topk, ctx.get("expert_shards"),
                ctx["rank_token_quotas"], meta,
                plan.dst, cu_seqlens, plan.experts_to_copy, plan.zero_fill_ranges,
                plan.rail.slot_counts, plan.rail.two_stage,
                ctx["plan_ws"], ctx["grid_sync_bar"],
                rank, slots, inv_slots, real, local, S, K,
                int(stride_s), int(stride_k), int(ctx["NvS_capacity"]), nvs, inv_nvs,
                meta_stride, tpe_off,
                int(ctx["BARRIER_OFF"]), inv_a1,
                int(ctx["token_padding"]), int(smem),
            ),
            blocks=num_sms, threads=threads, smem=smem,
            cooperative=True, header="planning",
        )
