"""
MoonEP Top-level API.

Notation: S = input tokens per rank, K = routed top-k per token, E = total routed
experts in the EP group, R = number of EP ranks (EP comm size), epn = ceil(E/R) replica
slots per rank, NvS = dispatched token slots per rank (S*K
real tokens plus per-VM-group padding), H = hidden size, H' = expert FFN
intermediate size.

Usage:
    buffer = Buffer(S, H, K, E, num_ep_ranks,
                    weight=ExpertSpec.from_tensors(local_gate_weight, local_up_weight, local_down_weight),
                    grad=ExpertSpec(torch.float32))

    # dispatch fwd
    hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buffer.dispatch(
        hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
    )
    buffer.prefetch_weight(
        plan=plan,
        local_gate_weight=local_gate_weight,
        local_up_weight=local_up_weight,
        local_down_weight=local_down_weight,
        gate_prefetch_buffer=gate_prefetch_buffer,
        up_prefetch_buffer=up_prefetch_buffer,
        down_prefetch_buffer=down_prefetch_buffer,
    )

    # combine fwd
    output_sh, gathered_route_weights_sk, _ = buffer.combine(
        plan=plan,
        hidden_nvsh=expert_output_nvsh,
        route_weights_nvs=route_weights_nvs,
    )

    # combine bwd: re-dispatch the output grad with the saved plan
    grad_expert_output_nvsh, _, _, _ = buffer.dispatch(grad_output_sh, plan=plan)

    # dispatch bwd: combine the hidden grad back to token-major, and reduce
    # duplicated experts' weight grads to their home ranks
    grad_hidden_sh, _, _ = buffer.combine(plan=plan, hidden_nvsh=grad_hidden_nvsh)
    buffer.reduce_grad(
        plan=plan,
        local_gate_grad=local_gate_grad,
        local_up_grad=local_up_grad,
        local_down_grad=local_down_grad,
        gate_reduce_buffer=gate_reduce_buffer,
        up_reduce_buffer=up_reduce_buffer,
        down_reduce_buffer=down_reduce_buffer,
    )

    buffer.destroy()
"""

from collections.abc import Sequence
import hashlib
import logging
import os
import warnings

import torch
import torch.distributed as dist

from . import _C
from ._handle import MoonEPHandle
from .buffer import ExpertPool, _collective_setup, _resolve_group
from .combine import launch_combine
from .combine_prologue import launch_combine_prologue
from .dispatch import launch_dispatch
from .dispatch_epilogue import launch_dispatch_epilogue
from .expert_layout import ExpertLayout, ExpertSpec, _expert_range
from .grad_reduce import SB_SCHED_WORDS, launch_grad_reduce, launch_grad_reduces
from .memory import (
    BARRIER_SLOTS,
    DISPATCH_INBOX_BANKS_MULTIPLIER,
    DISPATCH_META_CTRL_SLOTS,
    SB_PREFETCH_FLAG_SLOTS,
    SB_REDUCE_FLAG_SLOTS,
    create_icn_dist_tensor,
    create_hidden_buffer,
    create_meta_buffers,
    dispatch_inbox_nvs_align,
    get_comm_alignment,
    local_flat_region,
    local_rows,
    pad_dim0_for_alignment,
    physical_nbytes,
    release_comm_buffers,
)
from .planning import (
    MoonEPCommPlan,
    allocate_planning_outputs,
    launch_planning,
    planning_shared_bytes,
    planning_workspace_words,
)
from .prefetch import launch_prefetch
from .sync import launch_inter_rank_sync

# Keep the established MoonEP public names while the PPU implementation
# and extension ABI use ICN terminology internally.
create_nvl_dist_tensor = create_icn_dist_tensor

logger = logging.getLogger(__name__)


def _align_up(x: int, alignment: int) -> int:
    """Round x up to a multiple of alignment."""
    return ((x + alignment - 1) // alignment) * alignment


def _validate_rank_strided_pool(pool: torch.Tensor) -> int:
    """Validate a CUDA pool with contiguous rank payloads and optional gaps."""
    if pool.ndim < 2 or pool.shape[0] <= 0:
        raise ValueError("pool must have rank >= 2 and positive world dimension")
    if not pool[0].is_contiguous():
        raise ValueError("pools must be contiguous within each rank")
    rank_numel = pool[0].numel()
    rank_stride = int(pool.stride(0))
    if rank_numel <= 0 or (pool.shape[0] > 1 and rank_stride < rank_numel):
        raise ValueError("rank payloads must not overlap")
    stride_bytes = rank_stride * pool.element_size()
    if pool.shape[0] > 1 and (stride_bytes % 128 != 0 or not (0 < stride_bytes < (1 << 40))):
        raise ValueError("pool rank stride must be 128-byte aligned")
    if pool.data_ptr() % 128 != 0:
        raise ValueError("pools must be 128-byte aligned")
    end = pool.storage_offset() + (pool.shape[0] - 1) * rank_stride + rank_numel
    if end * pool.element_size() > pool.untyped_storage().nbytes():
        raise ValueError("pool view exceeds underlying storage")
    return rank_stride


def _num_sms_dedup_from_env(max_sms: int) -> int:
    """Resolve the local epilogue/prologue SM count.

    ``MOONEP_NUM_SMS_DEDUP`` is intentionally an environment override rather
    than a Buffer argument so benchmark jobs can sweep it without touching the
    public API surface.
    """
    raw = os.environ.get("MOONEP_NUM_SMS_DEDUP")
    if raw is None or raw == "":
        return max_sms
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"MOONEP_NUM_SMS_DEDUP must be an integer in [1, {max_sms}], got {raw!r}"
        ) from exc
    if not (1 <= value <= max_sms):
        raise ValueError(
            f"MOONEP_NUM_SMS_DEDUP must be in [1, {max_sms}], got {value}"
        )
    return value


def _sm_budget(num_sms: int | None) -> tuple[int, int]:
    if num_sms is not None:
        if not isinstance(num_sms, int) or isinstance(num_sms, bool):
            raise TypeError(
                f"num_sms must be a positive int, got "
                f"{type(num_sms).__name__}"
            )
        if num_sms <= 0:
            raise ValueError(f"num_sms must be a positive int, got {num_sms}")

    max_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if num_sms is None:
        num_sms = min(8, max_sms)
    if num_sms > max_sms:
        raise ValueError(
            f"num_sms ({num_sms}) must not exceed the device SM count "
            f"({max_sms})"
        )

    return num_sms, max_sms


def _normalize_token_quotas(
    token_quotas: Sequence[int] | torch.Tensor | None,
    R: int,
    N: int,
) -> tuple[tuple[int, ...], int]:
    """Validate and normalize per-rank token quotas, returning ``(quotas, max_quota)``."""
    int32_max = 2**31 - 1
    if token_quotas is None:
        return (N,) * R, N

    if isinstance(token_quotas, torch.Tensor):
        if token_quotas.ndim != 1:
            raise ValueError(
                f"token_quotas tensor must be 1D of length {R}, got shape {tuple(token_quotas.shape)}"
            )
        if token_quotas.dtype == torch.bool or token_quotas.is_floating_point() or token_quotas.is_complex():
            raise TypeError(
                f"token_quotas tensor must have an integer dtype, got {token_quotas.dtype}"
            )
        raw = token_quotas.detach().cpu().tolist()
    elif isinstance(token_quotas, Sequence) and not isinstance(token_quotas, (str, bytes, bytearray)):
        raw = list(token_quotas)
    else:
        raise TypeError(
            f"token_quotas must be a Sequence[int], 1D integer torch.Tensor, or None, "
            f"got {type(token_quotas).__name__}"
        )

    if len(raw) != R:
        raise ValueError(f"token_quotas length ({len(raw)}) must equal num_ep_ranks ({R})")

    for idx, q in enumerate(raw):
        if not isinstance(q, int) or isinstance(q, bool):
            raise TypeError(
                f"token_quotas[{idx}] must be an int, got {type(q).__name__}"
            )
        if q < 0:
            raise ValueError(f"token_quotas[{idx}] must be non-negative, got {q}")
        if q > int32_max:
            raise ValueError(
                f"token_quotas[{idx}] ({q}) exceeds int32 max ({int32_max})"
            )

    total = sum(raw)
    min_total = R * N
    if total < min_total:
        raise ValueError(
            f"sum(token_quotas) ({total}) must be >= R*S*K ({min_total})"
        )
    if total > int32_max:
        raise ValueError(
            f"sum(token_quotas) ({total}) exceeds int32 max ({int32_max})"
        )
    max_quota = max(raw)
    if (R - 1) * max_quota > total:
        raise ValueError(
            f"token_quotas violates (R - 1) * max(token_quotas) <= sum(token_quotas) "
            f"({R - 1} * {max_quota} = {(R - 1) * max_quota} > {total} for R={R}; "
            f"equivalently sum_r(1 - q_r / q_max) <= 1) "
            f"required to guarantee at most epn redundant experts per rank"
        )
    return tuple(raw), max_quota


def _log_context_buffer_size(ctx: dict) -> None:
    def tensor_nbytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def format_nbytes(nbytes: int) -> str:
        if nbytes >= 1 << 30:
            return f"{nbytes / (1 << 30):.2f} GiB"
        if nbytes >= 1 << 20:
            return f"{nbytes / (1 << 20):.2f} MiB"
        if nbytes >= 1 << 10:
            return f"{nbytes / (1 << 10):.2f} KiB"
        return f"{nbytes} B"

    if int(ctx['rank']) != 0:
        return

    R = int(ctx['R'])
    hidden_chunk_bytes = physical_nbytes(ctx['hidden_buf'], R)
    meta_chunk_bytes = physical_nbytes(ctx['meta_buf'], R)
    local_temp_bytes = sum(
        tensor_nbytes(ctx[name])
        for name in (
            'plan_ws',
            'rank_token_quotas',
            'grid_sync_bar',
            'dispatch_wt_items',
            'dispatch_dd_grps',
            'dispatch_dd_loffs',
            'sb_sched_buf',
            'expert_shards',
        )
        if name in ctx
    )

    total_buffer_bytes = hidden_chunk_bytes + meta_chunk_bytes + local_temp_bytes

    log_lines = [
        "MoonEP comm buffer sizes:",
        "  config                 : "
        f"R={ctx['R']}, S={ctx['S']}, H={ctx['H']}, E={ctx['num_experts']}, "
        f"K={ctx['K']}, NvS={ctx['NvS']}, NvS_padded={ctx['NvS_padded']}",
        "  sm_count               : "
        f"num_sms={ctx['num_sms']}, num_sms_dedup={ctx['num_sms_dedup']}",
        f"  hidden_buffer_size     : {format_nbytes(hidden_chunk_bytes)}",
        f"  meta_buffer_size       : {format_nbytes(meta_chunk_bytes)}",
        f"  local_temp_buffer_size : {format_nbytes(local_temp_bytes)}",
        f"  total_size             : {format_nbytes(total_buffer_bytes)}",
    ]
    logger.info("\n".join(log_lines))


def _create_context(
    S: int,
    H: int,
    K: int,
    num_experts: int,
    num_ep_ranks: int,
    num_sms: int | None = None,
    token_padding: int = 128,
    group: "dist.ProcessGroup | None" = None,
    allocator=None,
    comm_stream_priority: int = -1,
    token_quotas: Sequence[int] | torch.Tensor | None = None,
) -> tuple[dict, torch.cuda.Stream]:
    """Allocate the rank mappings and compute the communication layout.

    E includes unused slots in the rectangular expert table. The extra logical
    NvS slots from token_padding are bounded by (token_padding - 1) * 2 * E / R.
    The logical capacity is rounded up to token_padding. Physical storage
    is separately aligned by the selected memory backend:
      - hidden_buf: one [NvS_padded, H] bf16 shard per rank
      - meta_buf:   [meta_chunk_padded] int32 — merged allocation containing:
          [0, NvS):                weights (fp32, alias as int32)
          [TPE_OFF, +2*R*E):       double-buffered source expert counts
          [BARRIER_OFF, +4):       cross-rank phase barrier (3) + planning bank epoch (1)
          [DISPATCH_META_CTRL_OFF, +256): 2-bank epoch and dispatch inbox counters
          [DISPATCH_INBOX_OFF, +8*NvS_align): double-buffered bulk dispatch metadata inbox
          [SB_PREFETCH_FLAG_OFF, +32768): OKI scatter-broadcast per-wave flags
          [SB_REDUCE_FLAG_OFF, +131072):  grad_reduce scatter-broadcast per-CTA flags
          [tail, +64 KiB):         per-rank and per-queue OKI fence targets
    """
    rank = dist.get_rank(group=group)
    R = num_ep_ranks
    assert R == dist.get_world_size(group=group), (
        f"num_ep_ranks ({R}) must equal group world size "
        f"({dist.get_world_size(group=group)})"
    )
    N = S * K
    assert 1 <= K <= 32, f"K must be in [1, 32], got {K}"
    # Compare effective budgets and token_quotas collectively before allocating mappings.
    with _collective_setup(
        group, "Validate Buffer configuration",
        mismatch="num_sms must match across the EP group",
    ) as record_sms:
        num_sms, max_sms = _sm_budget(num_sms)
        record_sms(num_sms)
        num_sms_dedup = _num_sms_dedup_from_env(max_sms)
    with _collective_setup(
        group, "Validate Buffer token_quotas",
        mismatch="token_quotas must match across the EP group",
    ) as record_quotas:
        quotas_tuple, NvS_capacity = _normalize_token_quotas(token_quotas, R, N)
        digest = hashlib.blake2b(
            ",".join(str(q) for q in quotas_tuple).encode("ascii"),
            digest_size=7,
        ).digest()
        record_quotas(int.from_bytes(digest, "little"))
    device = torch.cuda.current_device()
    dev = f"cuda:{device}"
    epn = (num_experts + R - 1) // R
    E = epn * R
    assert isinstance(token_padding, int) and token_padding > 0, \
        f"token_padding must be a positive int, got {token_padding}"

    token_padding_extra = (token_padding - 1) * 2 * epn
    NvS = _align_up(NvS_capacity + token_padding_extra, token_padding)
    if NvS >= (1 << 24):
        raise ValueError(
            f"NvS ({NvS}) derived from max(token_quotas) ({NvS_capacity}) exceeds "
            f"the supported 24-bit local row range"
        )

    # ================================================================
    # Planning constexpr computation and int32 range guards
    # ================================================================
    int32_max = 2**31 - 1
    assert 0 < N < int32_max, (
        "planning requires 0 < S*K < int32_max: "
        f"S={S}, K={K}, S*K={N}, int32_max={int32_max}"
    )
    if R * NvS > int32_max:
        raise ValueError(
            "dst linear rank/offset encoding would overflow int32 arithmetic: "
            f"R={R}, S={S}, K={K}, max(token_quotas)={NvS_capacity}, "
            f"NvS={NvS}, R*NvS={R * NvS}, int32_max={int32_max}"
        )

    # ================================================================
    # Compute padded dimensions for backend memory alignment
    # ================================================================
    chunk_align_bytes = get_comm_alignment(R)
    NvS_padded = pad_dim0_for_alignment([NvS, H], torch.bfloat16, granularity=chunk_align_bytes)

    # Meta offsets are int32 elements. Vectorized regions are 16B/512B-aligned.
    WEIGHTS_OFF = 0
    TPE_OFF = _align_up(NvS, 4)
    # Double-buffered TPE banks eliminate the exit rank barrier in planning.
    BARRIER_OFF = _align_up(TPE_OFF + 2 * R * E, 4)
    DISPATCH_META_CTRL_OFF = _align_up(BARRIER_OFF + BARRIER_SLOTS, 128)
    DISPATCH_INBOX_NVS_ALIGN = dispatch_inbox_nvs_align(NvS, R, num_sms)
    DISPATCH_INBOX_OFF = _align_up(DISPATCH_META_CTRL_OFF + DISPATCH_META_CTRL_SLOTS, 128)
    DISPATCH_INBOX_SLOTS = DISPATCH_INBOX_BANKS_MULTIPLIER * DISPATCH_INBOX_NVS_ALIGN
    SB_PREFETCH_FLAG_OFF = _align_up(DISPATCH_INBOX_OFF + DISPATCH_INBOX_SLOTS, 128)
    SB_REDUCE_FLAG_OFF = _align_up(SB_PREFETCH_FLAG_OFF + SB_PREFETCH_FLAG_SLOTS, 128)
    # The OKI fence targets occupy the tail of each metadata shard.
    meta_chunk_logical = _align_up(SB_REDUCE_FLAG_OFF + SB_REDUCE_FLAG_SLOTS, 32) + int(_C.OKI_FENCE_RESERVE_INT32)

    meta_chunk_bytes = meta_chunk_logical * 4
    meta_chunk_padded = _align_up(meta_chunk_bytes, chunk_align_bytes) // 4

    # Planning and inter_rank_sync take an int32 shard stride. All kernels
    # widen rank * stride before addressing a peer's metadata.
    if meta_chunk_padded > int32_max:
        raise ValueError(f"meta_buf rank stride {meta_chunk_padded} exceeds int32 indexing")
    # Dispatch stores (rank * stride + row) as int32, including when an
    # external allocator rounds the physical stride up beyond NvS_padded.
    max_hidden_stride = (int32_max - NvS + 1) // (R - 1) if R > 1 else None
    if max_hidden_stride is not None and NvS_padded > max_hidden_stride:
        raise ValueError(
            f"hidden_buf rank stride {NvS_padded} exceeds int32 indexing "
            f"(R={R}, NvS={NvS}, max_stride={max_hidden_stride})"
        )

    # ================================================================
    # Allocate backend communication buffers
    # ================================================================
    hidden_buf = create_hidden_buffer(
        [NvS_padded, H], torch.bfloat16, rank, R, group=group,
        allocator=allocator, granularity=chunk_align_bytes,
        max_rank_rows=max_hidden_stride,
    )
    try:
        meta_buf = create_meta_buffers(
            [meta_chunk_padded], torch.int32, rank, R, group=group,
            allocator=allocator, granularity=chunk_align_bytes,
        )[0]
    except BaseException:
        # Do not keep the first mapping alive through the exception traceback.
        del hidden_buf
        raise

    # An external allocator can round up to a larger whole-row stride.
    NvS_padded = hidden_buf.shape[0] // R
    meta_chunk_padded = meta_buf.shape[0] // R
    ctx = {
        'rank': rank,
        'group': group,
        'R': R, 'E': E, 'S': S, 'K': K, 'H': H,
        'N': N, 'NvS': NvS, 'num_experts': num_experts,
        'NvS_capacity': NvS_capacity,
        'token_quotas': quotas_tuple,
        'NvS_padded': NvS_padded,
        'num_sms': num_sms,
        'max_sms': max_sms,
        'num_sms_dedup': num_sms_dedup,
        'token_padding': token_padding,
        'device': device,
        # Backend communication buffers
        'hidden_buf': hidden_buf,
        'meta_buf': meta_buf,
        # Meta layout
        'meta_chunk_padded': meta_chunk_padded,
        'WEIGHTS_OFF': WEIGHTS_OFF,
        'TPE_OFF': TPE_OFF,
        'BARRIER_OFF': BARRIER_OFF,
        'DISPATCH_META_CTRL_OFF': DISPATCH_META_CTRL_OFF,
        'DISPATCH_INBOX_OFF': DISPATCH_INBOX_OFF,
        'DISPATCH_INBOX_NVS_ALIGN': DISPATCH_INBOX_NVS_ALIGN,
        'SB_PREFETCH_FLAG_OFF': SB_PREFETCH_FLAG_OFF,
        'SB_PREFETCH_FLAG_SLOTS': SB_PREFETCH_FLAG_SLOTS,
        'SB_REDUCE_FLAG_OFF': SB_REDUCE_FLAG_OFF,
        'SB_REDUCE_FLAG_SLOTS': SB_REDUCE_FLAG_SLOTS,
    }
    try:
        with _collective_setup(group, "Initialize MoonEP communication buffers"):
            ctx['hidden_buf_local'] = local_rows(hidden_buf, rank, NvS_padded, NvS)
            ctx['meta_buf_local'] = local_flat_region(meta_buf, rank, meta_chunk_padded, 0, meta_chunk_padded)
            ctx['weights_buf_local'] = ctx['meta_buf_local'][WEIGHTS_OFF:WEIGHTS_OFF + NvS]
            ctx['meta_buf_local'][BARRIER_OFF:BARRIER_OFF + BARRIER_SLOTS].zero_()
            ctx['meta_buf_local'][DISPATCH_META_CTRL_OFF:DISPATCH_META_CTRL_OFF + DISPATCH_META_CTRL_SLOTS].zero_()
            ctx['meta_buf_local'][SB_PREFETCH_FLAG_OFF:SB_PREFETCH_FLAG_OFF + SB_PREFETCH_FLAG_SLOTS].zero_()
            ctx['meta_buf_local'][SB_REDUCE_FLAG_OFF:SB_REDUCE_FLAG_OFF + SB_REDUCE_FLAG_SLOTS].zero_()
            ctx['oki_queues'] = _C.oki_prefetch_create_queues(device)
            comm_stream = torch.cuda.Stream(device=device, priority=comm_stream_priority)

            max_shared = planning_shared_bytes(device)
            ctx['plan_ws'] = torch.empty(
                planning_workspace_words(R, E, num_sms, max_shared),
                dtype=torch.int32, device=dev,
            )
            ctx['rank_token_quotas'] = torch.tensor(quotas_tuple, dtype=torch.int32, device=dev)
            # This software barrier flips its high bit and needs zeroing only once.
            ctx['grid_sync_bar'] = torch.zeros(1, dtype=torch.int32, device=dev)
            s_per_blk = (S + num_sms - 1) // num_sms
            blk_wt_stride = _align_up(s_per_blk * K + R * 64, 64)
            ctx['dispatch_wt_items'] = torch.empty(num_sms * blk_wt_stride * 2, dtype=torch.int32, device=dev)
            ctx['dispatch_dd_grps'] = torch.empty(num_sms * s_per_blk * K, dtype=torch.int32, device=dev)
            ctx['dispatch_dd_loffs'] = torch.empty(num_sms * s_per_blk * K, dtype=torch.int32, device=dev)
            ctx['sb_sched_buf'] = torch.empty(SB_SCHED_WORDS, dtype=torch.int32, device=dev)

            if num_experts != E:
                slot_ids = [r * epn + i for r in range(R)
                            for i in range(len(_expert_range(num_experts, R, r)))]
                real_ids = [-1] * E
                for expert, slot in enumerate(slot_ids):
                    real_ids[slot] = expert
                ctx['expert_shards'] = torch.tensor(real_ids + slot_ids, dtype=torch.int32, device=dev)

            # Finish both SDK queue initialization and construction-stream writes
            # before the collective releases any rank to use this Buffer.
            torch.cuda.synchronize(device)
            _log_context_buffer_size(ctx)
    except BaseException:
        if 'oki_queues' in ctx:
            _C.oki_prefetch_destroy_queues(ctx['oki_queues'])
        # A retained traceback must not pin the workspace or peer mappings.
        ctx.clear()
        del hidden_buf, meta_buf
        raise
    return ctx, comm_stream


class Buffer:
    """MoonEP communication buffer owner.

    A Buffer owns rank-mapped communication shards, local scratch tensors,
    and the async communication stream used by dispatch/prefetch/combine/reduce.
    Order calls and graph replays that use the same Buffer across all ranks
    and streams. Call ``destroy()`` before tearing down the process group.
    """

    def __init__(
        self,
        S: int,
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        num_sms: int | None = None,
        token_padding: int = 128,
        group: "dist.ProcessGroup | None" = None,
        comm_stream_priority: int = -1,
        *,
        explicitly_destroy: bool = False,
        weight: ExpertSpec,
        grad: ExpertSpec | None,
        scale: ExpertSpec | None = None,
        num_contexts: int | None = 0,
        allocator=None,
        token_quotas: Sequence[int] | torch.Tensor | None = None,
    ):
        """Allocate and hold all communication buffers.

        Args:
            S: input tokens per rank.
            H: hidden size.
            K: routed top-k per token.
            E: real expert count, at least R. Rank r owns [r*E//R, (r+1)*E//R).
            num_ep_ranks: EP group size (R); must equal the group world size.
            num_sms: SM count for the comm kernels. None uses min(8, device SM count).
                The resolved count must be identical on all ranks in the group.
            token_padding: each non-empty VM group is padded up to a multiple
                of this token count.
            group: torch.distributed process group; None uses the default
                group. Must be called after ``init_process_group``.
            weight: dtype and physical per-expert gate/up/down matrix shapes.
            grad: FP32 gradient spec for training, or None for inference.
            scale: optional physical gate/up/down scale layouts.
            num_contexts: caller's optional GIN budget. Peer-mapped transport uses zero contexts.
            allocator: optional callable receiving the padded local byte count for each
                hidden and metadata shard. Return a fresh, aligned, ICN-exportable 1D
                PPU uint8 tensor on the current device. MoonEP manages peer mappings.
            token_quotas: optional per-rank real token quotas (length R, non-negative
                int32s); None uses ``S * K`` for every rank. Must satisfy
                ``sum(token_quotas) >= R * S * K`` and
                ``(R - 1) * max(token_quotas) <= sum(token_quotas)`` (equivalently
                ``sum_r(1 - q_r / q_max) <= 1``) so every rank requires at most
                ``epn`` redundant experts, and must match across the EP group.
                Changing these quotas requires a fresh dispatch plan.
            comm_stream_priority: priority of the async comm stream; the
                default -1 gives it higher priority than the main stream.
            explicitly_destroy: if True, warn (instead of auto-destroying)
                when the Buffer is garbage-collected without ``destroy()``.
        """
        assert E >= num_ep_ranks > 0, f"MoonEP requires E >= EP > 0, got E={E}, EP={num_ep_ranks}"
        assert isinstance(comm_stream_priority, int), (
            f"comm_stream_priority must be an int, got "
            f"{type(comm_stream_priority).__name__}"
        )
        if num_contexts is not None and (type(num_contexts) is not int or num_contexts < 0):
            raise ValueError("num_contexts must be a non-negative integer or None")
        self._expert_layout = ExpertLayout(H, weight, grad, scale)
        for spec in (self._expert_layout.weight, self._expert_layout.grad, scale):
            if spec is not None and any(n <= 0 or n % 128 for n in spec._row_bytes):
                raise ValueError(
                    "every expert projection must have a physical byte size that is a positive multiple of 128 bytes"
                )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct Buffer before CUDA Graph capture")
        group = _resolve_group(group)
        self.explicitly_destroy = explicitly_destroy
        self.comm_stream_priority = comm_stream_priority
        self._comm_stream: torch.cuda.Stream | None = None
        self._destroyed = False
        self._expert_pools: dict[ExpertPool, torch.Tensor] = {}
        self._ctx = None
        try:
            self._ctx, self._comm_stream = _create_context(
                S, H, K, E, num_ep_ranks, num_sms=num_sms, token_padding=token_padding, group=group,
                allocator=allocator, comm_stream_priority=comm_stream_priority,
                token_quotas=token_quotas,
            )
        except BaseException:
            self.destroy()
            raise

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def num_sms(self) -> int:
        return self._require_ctx()['num_sms']

    @property
    def token_quotas(self) -> tuple[int, ...]:
        """Per-rank real token quotas configured for this Buffer."""
        return self._require_ctx()['token_quotas']

    @property
    def rdma_enabled(self) -> bool:
        return False

    @property
    def num_contexts(self) -> int:
        return 0

    @property
    def allocated_gin_contexts(self) -> int:
        return 0

    def _expert_pool_view(self, pool):
        ctx = self._require_ctx()
        if isinstance(pool, torch.Tensor):
            return pool
        if not isinstance(pool, ExpertPool):
            raise TypeError("expected an ExpertPool or a rank-strided tensor")
        if pool not in self._expert_pools:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Call prepare_expert_pools before CUDA Graph capture")
            with _collective_setup(ctx['group'], "Validate expert pool"):
                if pool.group is not ctx['group'] or pool.local.device.index != ctx['device']:
                    raise ValueError("expert pool must belong to this Buffer's group and device")
                if torch.cuda.current_device() != ctx['device']:
                    raise ValueError("expert pool must be mapped on the Buffer's device")
            self._expert_pools[pool] = pool._rank_view()
        return self._expert_pools[pool]

    def prepare_expert_pools(self, pools) -> None:
        """Prepare replica pools in the same order on all ranks before graph capture."""
        for pool in pools:
            self._expert_pool_view(pool)

    def release_expert_pools(self, pools) -> None:
        """After releasing captured graphs, drain peer accesses and detach these pools."""
        bound = [pool for pool in pools if pool in self._expert_pools]
        if bound:
            ctx = self._require_ctx()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Release expert pools outside CUDA Graph capture")
            torch.cuda.synchronize(ctx['device'])
            dist.barrier(group=ctx['group'])
            for pool in bound:
                self._expert_pools.pop(pool, None)

    @property
    def hidden_nvsh_buffer_view(self) -> torch.Tensor:
        """The local rank's [NvS, H] bf16 communication-buffer view.

        The view aliases persistent state overwritten by later communication
        calls and must not cross into autograd-saved state.
        """
        return self._require_ctx()['hidden_buf_local']

    @property
    def router_weight_buffer_view(self) -> torch.Tensor:
        """The local rank's [NvS] fp32 router-weight buffer view."""
        return self._require_ctx()['weights_buf_local'].view(torch.float32)

    def _require_ctx(self) -> dict:
        assert not self._destroyed, "MoonEP Buffer has been destroyed"
        assert self._ctx is not None, "MoonEP Buffer is not initialized"
        return self._ctx

    def destroy(self) -> None:
        """Synchronize and release this Buffer's communication resources.

        Must be called before tearing down the process group. Idempotent.
        """
        if self._destroyed:
            return
        ctx = self._ctx
        if ctx is None:
            self._destroyed = True
            return

        if self._comm_stream is not None:
            self._comm_stream.synchronize()
        torch.cuda.synchronize(ctx['device'])
        group = ctx.get('group')
        if dist.is_initialized():
            dist.barrier(group=group)

        oki_queues = ctx.pop('oki_queues', 0)
        if oki_queues:
            _C.oki_prefetch_destroy_queues(oki_queues)

        # Drop local views before owners. Torch storage deleters own the VMM
        # mappings in both builds; the PPU adapter only forgets Python metadata.
        ctx.pop('hidden_buf_local', None)
        ctx.pop('meta_buf_local', None)
        ctx.pop('weights_buf_local', None)
        hidden_owner = ctx.get('hidden_buf')
        meta_owner = ctx.get('meta_buf')
        if hidden_owner is not None and meta_owner is not None:
            release_comm_buffers(hidden_owner, meta_owner, group=group)

        ctx.clear()
        self._expert_pools.clear()
        self._ctx = None
        self._comm_stream = None
        self._destroyed = True

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        if getattr(self, "explicitly_destroy", False):
            if self._comm_stream is not None:
                self._comm_stream.synchronize()
            warnings.warn(
                "MoonEP Buffer was not destroyed explicitly; resources may leak.",
                ResourceWarning,
            )
            return
        try:
            self.destroy()
        except Exception as exc:
            warnings.warn(
                f"MoonEP Buffer destructor failed to destroy resources: {exc!r}",
                ResourceWarning,
            )

    def _launch(self, async_finish: bool, operation, *args, **kwargs) -> MoonEPHandle | None:
        if not async_finish:
            operation(*args, **kwargs)
            return None

        comm = self._comm_stream
        assert comm is not None, "MoonEP Buffer communication stream is not initialized"
        origin = torch.cuda.current_stream(comm.device)
        comm.wait_stream(origin)
        with torch.cuda.stream(comm):
            try:
                operation(*args, **kwargs)
                # The launch arguments include every input, plan and output used on comm.
                return MoonEPHandle(comm.record_event(), origin, (args, kwargs))
            except BaseException:
                # A launcher can fail after submitting work, before it returns a handle.
                # Drain comm in eager mode while args/kwargs stay alive so inputs
                # allocated on another stream cannot be reused before submitted work finishes.
                if torch.cuda.is_current_stream_capturing():
                    try:
                        origin.wait_stream(comm)
                    except RuntimeError:
                        pass
                else:
                    try:
                        comm.synchronize()
                    except RuntimeError:
                        try:
                            origin.wait_stream(comm)
                        except RuntimeError:
                            pass
                raise

    def _run_dispatch_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None,
        planning_args,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        *,
        zero_copy: bool,
        route_weights_zero_copy: bool,
    ) -> None:
        launch_inter_rank_sync(ctx)

        if planning_args is not None:
            launch_planning(ctx, *planning_args, plan)

        # Fresh planning publishes plan.dst immediately before dispatch, so
        # dispatch can safely materialize the plan-owned dedup structures from
        # it. Plan-reuse paths must keep the saved structures untouched.
        # Dispatch also zero-fills the segment-padding rows of the local shard
        # (zero warp, plan.zero_fill_ranges).
        launch_dispatch(
            ctx,
            hidden_sh,
            route_weights_sk,
            plan,
            build_dedup_map=planning_args is not None,
        )
        # In-place duplicate expansion leaves the local mapped shard in
        # the full user-visible [NvS, H] layout.
        launch_dispatch_epilogue(ctx, plan)
        # Boundary copies are independently controlled for hidden states and
        # router weights.
        if not zero_copy:
            hidden_nvsh.copy_(ctx['hidden_buf_local'])
        if route_weights_nvs is not None and not route_weights_zero_copy:
            route_weights_nvs.copy_(
                ctx['weights_buf_local'].view(torch.float32)
            )

    def _run_combine_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        route_weights_sk: torch.Tensor | None,
        *,
        zero_copy: bool,
        router_weights_zero_copy: bool,
    ) -> None:
        # Retire previous peer reads before any rank overwrites its shard.
        # All ranks participate even when this rank can skip the local copies.
        launch_inter_rank_sync(ctx)
        # Boundary copies are independently controlled for hidden states and
        # router weights.
        if not zero_copy:
            ctx['hidden_buf_local'].copy_(hidden_nvsh)
        if route_weights_nvs is not None and not router_weights_zero_copy:
            ctx['weights_buf_local'].view(torch.float32).copy_(route_weights_nvs)
        launch_combine_prologue(ctx, plan)
        launch_combine(
            ctx,
            hidden_sh,
            plan.dst,
            output_sk=route_weights_sk,
        )

    def _run_reduce_grad_on_current_stream(
        self,
        ctx: dict,
        plan: MoonEPCommPlan,
        grad_reduce_args,
    ) -> None:
        launch_grad_reduces(
            *grad_reduce_args,
            plan.experts_to_copy,
            rank=int(ctx['rank']),
            num_sms=int(ctx['num_sms']),
            meta_buf=ctx['meta_buf'],
            meta_stride=int(ctx['meta_chunk_padded']),
            barrier_off=int(ctx['BARRIER_OFF']),
            grid_sync_bar=ctx['grid_sync_bar'],
            two_stage=plan.rail.two_stage,
            sb_flag_off=int(ctx['SB_REDUCE_FLAG_OFF']),
            sb_flag_slots=int(ctx['SB_REDUCE_FLAG_SLOTS']),
            sched_buf=ctx['sb_sched_buf'],
        )

    def _run_prefetch_weight_on_current_stream(
        self,
        ctx: dict,
        plan: MoonEPCommPlan,
        weight_prefetch_args,
        scale_prefetch_args=None,
    ) -> None:
        launch_prefetch(
            *weight_prefetch_args,
            plan.experts_to_copy,
            scales=scale_prefetch_args,
            rank=int(ctx['rank']),
            num_sms=int(ctx['num_sms']),
            meta_buf=ctx['meta_buf'],
            meta_stride=int(ctx['meta_chunk_padded']),
            barrier_off=int(ctx['BARRIER_OFF']),
            grid_sync_bar=ctx['grid_sync_bar'],
            oki_queues=ctx['oki_queues'],
            two_stage=plan.rail.two_stage,
            sb_flag_off=int(ctx['SB_PREFETCH_FLAG_OFF']),
            sb_flag_slots=int(ctx['SB_PREFETCH_FLAG_SLOTS']),
        )

    def dispatch(
        self,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        tokens_per_expert: torch.Tensor | None = None,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """dispatch fwd: run planning (unless reusing a plan) and scatter tokens
        to their expert-grouped positions on remote ranks. All ranks synchronize
        on the execution stream before planning or reusing a plan.

        Args:
            hidden_sh: [S, H] bf16 input tokens.
            route_weights_sk: [S, K] fp32 routing weights. None skips sending
                this rank's weights. Only routes with supplied weights have
                defined values in the returned weight tensor.
            topk_experts_sk: [S, K] int32 expert ids; required when ``plan``
                is None.
            tokens_per_expert: [E] int32 local token count per expert;
                required when ``plan`` is None.
            plan: saved MoonEPCommPlan to reuse — planning is skipped and
                ``topk_experts_sk`` / ``tokens_per_expert`` are ignored. This
                is the combine bwd path: re-dispatching ``grad_output_sh``
                with the fwd plan scatters the output grad back to VM group
                order. Reuse requires the same token quotas even if the two
                Buffers have identical ``NvS``. Omit the plan to replan after
                a quota change.
            async_finish: run on the comm stream and append a MoonEPHandle to
                the return value.
            zero_copy: return the ``hidden_buf_local`` communication-buffer
                view instead of a fresh hidden tensor. The view aliases state
                that the next dispatch/combine on this Buffer overwrites, so
                callers must not keep it across communication calls (in
                particular autograd must not save it for backward
                — that is exactly the case that requires ``zero_copy=False``).
                Row content is only defined within the ``cu_seqlens``-covered
                padded segments.
            router_weights_zero_copy: independently return the fp32
                ``weights_buf_local`` view. Defaults to False because router
                weights are small and are commonly saved for backward.

        Returns:
            ``(hidden_nvsh, route_weights_nvs, cu_seqlens, plan)``, plus a
            ``MoonEPHandle`` when ``async_finish=True``:

            - hidden_nvsh: [NvS, H] bf16 dispatched tokens in physical VM
              group order.
            - route_weights_nvs: [NvS] fp32, or None when ``route_weights_sk``
              is None.
            - cu_seqlens: int32 token end offsets for the local experts followed
              by ceil(E/R) replica rows. None on the plan-reuse path.
            - plan: MoonEPCommPlan; save it for prefetch/combine and both
              backward passes.
        """
        ctx = self._require_ctx()

        if plan is None:
            assert topk_experts_sk is not None and tokens_per_expert is not None
            assert topk_experts_sk.dtype == torch.int32 and topk_experts_sk.numel() == int(ctx['N'])
            assert tokens_per_expert.dtype == torch.int32
            assert tokens_per_expert.numel() == ctx['num_experts'] and tokens_per_expert.is_contiguous()
            plan, cu_seqlens = allocate_planning_outputs(ctx)
            planning_args = (
                topk_experts_sk,
                tokens_per_expert,
                cu_seqlens,
            )
        else:
            cu_seqlens = None
            planning_args = None
            assert isinstance(plan, MoonEPCommPlan)
            plan._check_token_layout(ctx)

        assert hidden_sh is not None
        assert hidden_sh.dtype == torch.bfloat16, "hidden_sh must be bf16"
        assert hidden_sh.is_cuda, "hidden_sh must be an accelerator tensor"
        assert tuple(hidden_sh.shape) == (int(ctx['S']), int(ctx['H'])), (
            f"hidden_sh must be shape [S={int(ctx['S'])}, H={int(ctx['H'])}], got {tuple(hidden_sh.shape)}"
        )
        assert hidden_sh.device == ctx['hidden_buf_local'].device
        if route_weights_sk is not None:
            assert route_weights_sk.dtype == torch.float32, "route_weights_sk must be fp32"
            assert tuple(route_weights_sk.shape) == (int(ctx['S']), int(ctx['K'])), (
                f"route_weights_sk must be shape [S={int(ctx['S'])}, K={int(ctx['K'])}], "
                f"got {tuple(route_weights_sk.shape)}"
            )
            assert route_weights_sk.device == hidden_sh.device

        hidden_nvsh = (
            # Return an independent Tensor object sharing the shard storage so
            # autograd.Function cannot attach grad_fn to Buffer._ctx['hidden_buf_local'].
            ctx['hidden_buf_local'].detach()
            if zero_copy else torch.empty_like(ctx['hidden_buf_local'])
        )
        if route_weights_sk is None:
            route_weights_nvs = None
        elif router_weights_zero_copy:
            route_weights_nvs = ctx['weights_buf_local'].view(torch.float32)
        else:
            route_weights_nvs = torch.empty(
                ctx['NvS'],
                dtype=torch.float32,
                device=ctx['meta_buf'].device,
            )

        # Detach returned outputs inside the handle so storing the handle on an
        # autograd.Function ctx cannot close a cycle through output.grad_fn.
        done = self._launch(
            async_finish,
            self._run_dispatch_on_current_stream,
            ctx,
            hidden_sh,
            route_weights_sk,
            planning_args,
            plan,
            hidden_nvsh.detach() if async_finish else hidden_nvsh,
            (
                None
                if route_weights_nvs is None
                else (route_weights_nvs.detach() if async_finish else route_weights_nvs)
            ),
            zero_copy=zero_copy,
            route_weights_zero_copy=router_weights_zero_copy,
        )
        result = (hidden_nvsh, route_weights_nvs, cu_seqlens, plan)
        return (*result, done) if async_finish else result

    def _validate_expert_pairs(self, ctx, spec, sources, pools, role):
        if any(x is None for x in (*sources, *pools)):
            raise ValueError(f"provide gate/up/down {role} tensors and pools together")
        if not all(isinstance(t, torch.Tensor) for t in sources):
            raise TypeError(f"{role} sources must be tensors")
        slots = ctx['E'] // ctx['R']
        local = len(_expert_range(ctx['num_experts'], ctx['R'], ctx['rank']))
        spec._validate(sources, local, role)
        views = tuple(self._expert_pool_view(pool) for pool in pools)
        for source, view, pool in zip(sources, views, pools, strict=True):
            if (source.device != ctx['hidden_buf'].device or not source.is_contiguous()
                    or view.device != source.device or view.dtype != source.dtype
                    or tuple(view.shape) != (ctx['R'], slots, *source.shape[1:])):
                raise ValueError(f"invalid {role} source or rank-strided pool")
            if source.data_ptr() % 128 != 0:
                raise ValueError(f"{role} source must be 128-byte aligned")
            _validate_rank_strided_pool(view)
            # Peers may write a replica at any point during the push. A
            # projection cannot also use those bytes as its local source.
            local_view = pool.local if isinstance(pool, ExpertPool) else view[ctx["rank"]]
            if (source.data_ptr() < local_view.data_ptr() + local_view.nbytes
                    and local_view.data_ptr() < source.data_ptr() + source.nbytes):
                raise ValueError(f"{role} source and replica pool must not overlap")
        return views

    def prefetch_weight(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        local_gate_weight: torch.Tensor | None = None,
        local_up_weight: torch.Tensor | None = None,
        local_down_weight: torch.Tensor | None = None,
        gate_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
        up_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
        down_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
        local_gate_scale: torch.Tensor | None = None,
        local_up_scale: torch.Tensor | None = None,
        local_down_scale: torch.Tensor | None = None,
        gate_scale_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
        up_scale_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
        down_scale_prefetch_buffer: ExpertPool | torch.Tensor | None = None,
    ) -> MoonEPHandle | None:
        """Push local expert weights selected by ``plan`` into all ranks'
        prefetch slots (dispatch fwd, weight side).

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            async_finish: run on the comm stream and return a MoonEPHandle.
            local_gate_weight / local_up_weight / local_down_weight:
                [local_experts, H, H'] contiguous local expert weights.
                The dtype and physical shapes must match the weight ExpertSpec.
            gate_prefetch_buffer / up_prefetch_buffer /
            down_prefetch_buffer:
                ExpertPools matching the weights, or rank-strided all-rank tensors.
            local_gate_scale / local_up_scale / local_down_scale:
                optional [local_experts, ...] contiguous local block-scale tensors.
            gate_scale_prefetch_buffer / up_scale_prefetch_buffer /
            down_scale_prefetch_buffer:
                ExpertPools or rank-strided tensors matching the configured scales.

        Returns:
            None in synchronous mode, or a ``MoonEPHandle`` when
            ``async_finish=True``.

        Before reusing a pool, order its previous readers before this call
        on each rank. The first prefetch batch waits for all ranks to arrive
        before writing, and the last batch publishes the completed transfers.
        Two-stage experts use direct sends if any rank must split the batch.

        Kept separate from ``dispatch`` so the plan-reuse path (combine bwd)
        can skip re-prefetching. Dispatch and prefetch run in order on the comm
        stream. Retain and wait on both handles to release each launch's inputs.
        """
        ctx = self._require_ctx()

        assert isinstance(plan, MoonEPCommPlan), "Buffer.prefetch_weight: plan is required"
        plan._check_expert_layout(ctx)
        local_weights = (local_gate_weight, local_up_weight, local_down_weight)
        prefetch_buffers = (gate_prefetch_buffer, up_prefetch_buffer, down_prefetch_buffer)
        weight_views = self._validate_expert_pairs(
            ctx, self._expert_layout.weight, local_weights, prefetch_buffers, "weight",
        )
        weight_prefetch_args = (local_weights, weight_views)
        local_scales = (local_gate_scale, local_up_scale, local_down_scale)
        scale_prefetch_buffers = (gate_scale_prefetch_buffer, up_scale_prefetch_buffer, down_scale_prefetch_buffer)
        scale_prefetch_args = None
        if self._expert_layout.scale is not None:
            scale_views = self._validate_expert_pairs(
                ctx, self._expert_layout.scale, local_scales, scale_prefetch_buffers, "scale",
            )
            scale_prefetch_args = tuple(zip(local_scales, scale_views, strict=True))
        elif any(t is not None for t in (*local_scales, *scale_prefetch_buffers)):
            raise ValueError("scale tensors require a scale ExpertSpec at Buffer construction")

        return self._launch(
            async_finish, self._run_prefetch_weight_on_current_stream,
            ctx, plan, weight_prefetch_args, scale_prefetch_args,
        )

    def combine(
        self,
        plan: MoonEPCommPlan | None = None,
        hidden_nvsh: torch.Tensor | None = None,
        route_weights_nvs: torch.Tensor | None = None,
        async_finish: bool = False,
        *,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """combine fwd: gather expert outputs from rank-mapped shards and K-sum
        back to token-major [S, H]. All ranks synchronize before staging outputs.

        Also serves as dispatch bwd: combining ``grad_hidden_nvsh`` sums each
        token's K dispatched grad copies back to its token-major grad.

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            hidden_nvsh: [NvS, H] bf16 expert outputs in physical VM group
                order.
            route_weights_nvs: [NvS] fp32, optional; pass the
                dispatch-returned weights to also gather them back to
                token-major.
            async_finish: run on the comm stream and return a MoonEPHandle.
            zero_copy: ``hidden_nvsh`` must be exactly the view returned by a
                ``zero_copy=True`` dispatch. With ``zero_copy=False`` it is
                copied into the communication shard.
            router_weights_zero_copy: independently require
                ``route_weights_nvs`` to alias ``router_weight_buffer_view``.
                With the default False, router weights are copied into the
                communication shard.
        Returns:
            ``(hidden_sh, route_weights_sk, handle)``:

            - hidden_sh: [S, H] bf16 combined token-major output, allocated
              by MoonEP.
            - route_weights_sk: [S, K] fp32 gathered routing weights, or None
              when ``route_weights_nvs`` is None.
            - handle: ``MoonEPHandle`` when ``async_finish=True``, else
              None.
        """
        ctx = self._require_ctx()

        assert isinstance(plan, MoonEPCommPlan), "Buffer.combine: plan is required"
        plan._check_token_layout(ctx)

        assert hidden_nvsh is not None
        assert hidden_nvsh.dtype == torch.bfloat16
        assert hidden_nvsh.is_contiguous()
        assert tuple(hidden_nvsh.shape) == (int(ctx['NvS']), int(ctx['H']))
        if route_weights_nvs is not None:
            assert route_weights_nvs.dtype == torch.float32
            assert route_weights_nvs.is_contiguous()
            assert tuple(route_weights_nvs.shape) == (int(ctx['NvS']),)
        if zero_copy:
            assert not hidden_nvsh.is_neg() and hidden_nvsh.data_ptr() == ctx['hidden_buf_local'].data_ptr(), (
                "combine(zero_copy=True): hidden_nvsh must alias the mapped shard "
                "view returned by dispatch(zero_copy=True)"
            )
        if router_weights_zero_copy and route_weights_nvs is not None:
            assert not route_weights_nvs.is_neg() and (
                route_weights_nvs.data_ptr() == ctx['weights_buf_local'].data_ptr()
            ), (
                "combine(router_weights_zero_copy=True): route_weights_nvs "
                "must alias the mapped weights view returned by "
                "dispatch(router_weights_zero_copy=True)"
            )

        hidden_sh = torch.empty(
            int(ctx['S']),
            int(ctx['H']),
            dtype=hidden_nvsh.dtype,
            device=hidden_nvsh.device,
        )
        route_weights_sk = (
            torch.empty(
                int(ctx['S']),
                int(ctx['K']),
                dtype=torch.float32,
                device=hidden_nvsh.device,
            )
            if route_weights_nvs is not None else None
        )

        # Detach returned outputs inside the handle so storing the handle on an
        # autograd.Function ctx cannot close a cycle through output.grad_fn.
        done = self._launch(
            async_finish,
            self._run_combine_on_current_stream,
            ctx,
            hidden_sh.detach() if async_finish else hidden_sh,
            plan,
            hidden_nvsh,
            route_weights_nvs,
            (
                None
                if route_weights_sk is None
                else (route_weights_sk.detach() if async_finish else route_weights_sk)
            ),
            zero_copy=zero_copy,
            router_weights_zero_copy=router_weights_zero_copy,
        )
        return hidden_sh, route_weights_sk, done

    def reduce_grad(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        local_gate_grad: torch.Tensor | None = None,
        local_up_grad: torch.Tensor | None = None,
        local_down_grad: torch.Tensor | None = None,
        gate_reduce_buffer: ExpertPool | torch.Tensor | None = None,
        up_reduce_buffer: ExpertPool | torch.Tensor | None = None,
        down_reduce_buffer: ExpertPool | torch.Tensor | None = None,
    ) -> MoonEPHandle | None:
        """Reduce duplicated experts' weight grads back to their home ranks
        (dispatch bwd, weight side).

        Owners accumulate replica gradients into their local grad rows.
        For two-stage experts, replicas first reduce disjoint stripes in
        place and the owner gathers those stripes. After all peer reads
        finish, each rank clears its consumed slots for the next microbatch.

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            async_finish: run on the comm stream and return a MoonEPHandle.
            local_gate_grad / local_up_grad / local_down_grad:
                [local_experts, H, H'] fp32 contiguous local parameter grads.
            gate_reduce_buffer / up_reduce_buffer / down_reduce_buffer:
                FP32 ExpertPools or rank-strided tensors matching the local grads.

        Returns:
            None in synchronous mode, or a ``MoonEPHandle`` when
            ``async_finish=True``.

        Kept separate from ``combine``; running on the shared comm stream
        keeps the Buffer's barrier/meta resources serialized. The caller
        must ensure all ranks' reduce-buffer writes are visible to remote
        ICN reads and prior reductions' clears have completed before buffer
        reuse.
        """
        ctx = self._require_ctx()

        gradient = self._expert_layout.grad
        if gradient is None:
            raise ValueError("reduce_grad requires a grad ExpertSpec for training")
        if not isinstance(plan, MoonEPCommPlan):
            raise TypeError("Buffer.reduce_grad requires the dispatch plan")
        plan._check_expert_layout(ctx)
        local_grads = (local_gate_grad, local_up_grad, local_down_grad)
        reduce_buffers = (gate_reduce_buffer, up_reduce_buffer, down_reduce_buffer)
        grad_views = self._validate_expert_pairs(ctx, gradient, local_grads, reduce_buffers, "gradient")
        grad_reduce_args = (local_grads, grad_views)

        return self._launch(async_finish, self._run_reduce_grad_on_current_stream, ctx, plan, grad_reduce_args)
