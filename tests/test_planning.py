"""Planning kernel correctness tests.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s tests/test_planning.py
"""

from dataclasses import replace

import pytest
import torch

from tests.kernel_test_utils import (
    DEFAULT_TOKEN_PADDING,
    KernelCase,
    assert_all_ranks,
    assert_tensor_equal_all_ranks,
    case_params,
    init_case,
    make_topk,
    planning_invariant_errors,
    skip_if_unsupported_world_size,
)
from tests.planning_reference import launch_planning_torch_reference


PLANNING_CASES = [
    KernelCase(
        "balanced_epn16",
        S=256,
        K=8,
        epn=16,
        H=128,
        num_sms=32,
        token_padding=DEFAULT_TOKEN_PADDING,
    ),
    KernelCase(
        "4096_experts",
        S=17,
        K=3,
        epn=1024,
        H=16,
        num_sms=4,
        token_padding=4,
        routing="duplicate_topk",
        min_R=4,
        max_R=4,
    ),
    KernelCase("tiny_s1_k1", S=1, K=1, epn=1, H=16, num_sms=1, token_padding=8),
    KernelCase("three_tiles_2sm", S=513, K=8, epn=8, H=16, num_sms=2, token_padding=1),
    KernelCase("three_tiles_8sm", S=513, K=8, epn=8, H=16, num_sms=8, token_padding=1),
    KernelCase(
        "tiny_biased_with_prefetch",
        S=3,
        K=5,
        epn=3,
        H=16,
        num_sms=1,
        token_padding=32,
        routing="biased",
        bias_ratio=1.0,
        seed=9002,
        min_R=2,
    ),
    KernelCase(
        "no_padding",
        S=33,
        K=2,
        epn=2,
        H=16,
        num_sms=1,
        token_padding=1,
        routing="biased",
        bias_ratio=1.0,
        seed=10001,
    ),
    KernelCase(
        "non_power_mild_bias",
        S=17,
        K=3,
        epn=3,
        H=16,
        num_sms=1,
        token_padding=16,
        routing="biased",
        bias_ratio=0.5,
        seed=10501,
    ),
    KernelCase(
        "small_balanced_with_prefetch",
        S=17,
        K=3,
        epn=3,
        H=16,
        num_sms=1,
        token_padding=16,
        seed=11001,
    ),
    KernelCase(
        "near_degenerate_bias",
        S=64,
        K=2,
        epn=5,
        H=32,
        num_sms=32,
        routing="biased",
        bias_ratio=5.0,
        seed=12001,
    ),
    KernelCase(
        "typical_bias",
        S=32,
        K=4,
        epn=4,
        H=32,
        num_sms=32,
        token_padding=64,
        routing="biased",
        bias_ratio=1.0,
        seed=13001,
    ),
    KernelCase(
        "heavy_bias",
        S=96,
        K=3,
        epn=7,
        H=48,
        num_sms=1,
        routing="biased",
        bias_ratio=2.0,
        seed=14001,
    ),
    KernelCase(
        "routes_epn256",
        S=1024,
        K=1,
        epn=256,
        H=16,
        num_sms=8,
        token_padding=1,
    ),
    KernelCase(
        "routes_full_tiles_epn1024",
        S=2048,
        K=1,
        epn=1024,
        H=16,
        num_sms=4,
        token_padding=1,
        min_R=4,
        max_R=4,
    ),
    KernelCase(
        "routes_full_tiles_epn640",
        S=1536,
        K=1,
        epn=640,
        H=16,
        num_sms=4,
        token_padding=1,
        min_R=4,
        max_R=4,
    ),
    KernelCase(
        "routes_repeated_cta_one_token_tail",
        S=8193,
        K=1,
        epn=4,
        H=16,
        num_sms=4,
        token_padding=1,
        routing="single_expert",
    ),
    KernelCase(
        "experts_gt_block_size",
        S=256,
        K=1,
        epn=1025,
        H=16,
        num_sms=8,
        token_padding=1,
        max_R=2,
    ),
    KernelCase(
        "biased_experts_gt_threads",
        S=256,
        K=8,
        epn=144,
        H=32,
        num_sms=16,
        token_padding=16,
        routing="biased",
        bias_ratio=2.0,
        seed=15001,
        min_R=4,
        max_R=16,
    ),
    KernelCase(
        "all_local",
        S=32,
        K=4,
        epn=8,
        H=32,
        num_sms=8,
        token_padding=16,
        routing="all_local",
    ),
    KernelCase(
        "all_remote_with_prefetch_slots",
        S=32,
        K=4,
        epn=8,
        H=32,
        num_sms=8,
        token_padding=16,
        routing="all_remote",
        min_R=2,
    ),
    KernelCase(
        "duplicate_topk",
        S=16,
        K=4,
        epn=4,
        H=32,
        num_sms=8,
        token_padding=8,
        routing="duplicate_topk",
        min_R=2,
    ),
    KernelCase(
        "single_expert_exact_padding",
        S=8,
        K=2,
        epn=4,
        H=16,
        num_sms=1,
        token_padding=8,
        routing="single_expert",
    ),
    KernelCase(
        "single_expert_padding_tail",
        S=9,
        K=2,
        epn=4,
        H=16,
        num_sms=1,
        token_padding=8,
        routing="single_expert",
    ),
]


@pytest.mark.parametrize("case", case_params(PLANNING_CASES))
def test_planning_matches_reference_and_invariants(dist_env, case):
    from moonep.api import allocate_planning_outputs, launch_planning

    rank, R = dist_env
    skip_if_unsupported_world_size(case, R)

    ctx = init_case(case, R)
    topk, tpe = make_topk(case, rank, R)

    plan, cu_seqlens = allocate_planning_outputs(ctx)
    if case.S * case.K > 2048:
        # Reuse the same workspace after a different per-expert histogram.
        prior, counts = make_topk(replace(case, routing="all_local"), rank, R)
        launch_planning(ctx, prior, counts, cu_seqlens, plan)
    assert (
        launch_planning(ctx, topk.reshape(-1).contiguous(), tpe, cu_seqlens, plan)
        is None
    )
    dst = plan.dst
    experts_to_copy = plan.experts_to_copy
    (
        ref_dst,
        ref_cu_seqlens,
        ref_experts_to_copy,
        ref_zero_fill_ranges,
        ref_rail,
        _ref_dedup_plan,
    ) = launch_planning_torch_reference(ctx, topk, tpe)

    assert_tensor_equal_all_ranks("cu_seqlens", cu_seqlens, ref_cu_seqlens, rank, R)
    assert_tensor_equal_all_ranks(
        "zero_fill_ranges", plan.zero_fill_ranges, ref_zero_fill_ranges, rank, R
    )
    assert_tensor_equal_all_ranks(
        "experts_to_copy", experts_to_copy, ref_experts_to_copy, rank, R
    )
    assert_tensor_equal_all_ranks(
        "rail.allocation", plan.rail.allocation, ref_rail.allocation, rank, R
    )
    assert_tensor_equal_all_ranks(
        "rail.two_stage", plan.rail.two_stage, ref_rail.two_stage, rank, R
    )
    assert_tensor_equal_all_ranks(
        "dst", dst.reshape(case.S, case.K), ref_dst.reshape(case.S, case.K), rank, R
    )

    errors = planning_invariant_errors(case, ctx, dst, cu_seqlens, experts_to_copy)
    assert_all_ranks(
        not errors,
        rank,
        R,
        f"{case.name} planning invariants",
        "; ".join(errors[:5]),
    )


@pytest.mark.parametrize(
    "mode,token_padding",
    [(mode, p) for mode in ("half_slow", "zero_slow", "headroom") for p in (1, 16)]
    + [("uneven", 5)],
)
def test_planning_heterogeneous_quotas(dist_env, token_padding, mode):
    from moonep import Buffer, ExpertSpec
    from moonep.api import allocate_planning_outputs, launch_planning

    rank, R = dist_env
    if R < 2:
        pytest.skip("requires at least two EP ranks")
    H = 128
    if mode == "uneven":
        S, K, E = 17, 3, 2 * R - 1
    else:
        K, E = 4, 4 * R
        S = max(60, (R - 1 + K - 1) // K)
    N = S * K
    if mode == "uneven":
        # EP=4 has 7 experts and quotas [68, 68, 68, 0]. The last
        # rank must export its experts despite owning a full shard.
        quotas = [(R * N + R - 2) // (R - 1)] * (R - 1) + [0]
    elif mode == "half_slow":
        quotas = [N // 2] + [
            N + (N - N // 2) // (R - 1) + (1 if i < (N - N // 2) % (R - 1) else 0)
            for i in range(R - 1)
        ]
    elif mode == "zero_slow":
        max_drop = (N // (R - 1)) * (R - 1)
        quotas = [N - max_drop] + [N + max_drop // (R - 1)] * (R - 1)
    else:
        quotas = [N - 32] + [N + 64] * (R - 1)

    buf = Buffer(
        S,
        H,
        K,
        E,
        R,
        num_sms=4,
        token_padding=token_padding,
        token_quotas=quotas,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, H)),
        grad=None,
    )
    graph = None
    try:
        ctx = buf._require_ctx()
        gen = torch.Generator(device="cuda").manual_seed(777 + rank)
        topk = torch.randint(0, E, (S, K), dtype=torch.int32, device="cuda", generator=gen)
        tpe = torch.bincount(topk.flatten(), minlength=E).to(torch.int32)
        plan, cu = allocate_planning_outputs(ctx)
        launch_planning(ctx, topk.reshape(-1), tpe, cu, plan)
        torch.cuda.synchronize()

        # Capture planning into a CUDA graph and replay across changing routing inputs.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_planning(ctx, topk.reshape(-1), tpe, cu, plan)

        for _ in range(3):
            topk.copy_(
                torch.randint(0, E, (S, K), dtype=torch.int32, device="cuda", generator=gen)
            )
            tpe.copy_(torch.bincount(topk.flatten(), minlength=E).to(torch.int32))
            graph.replay()
            torch.cuda.synchronize()
            (
                ref_dst,
                ref_cu,
                ref_etc,
                ref_zfr,
                ref_rail,
                _,
            ) = launch_planning_torch_reference(ctx, topk, tpe)
            assert_tensor_equal_all_ranks("cu_seqlens", cu, ref_cu, rank, R)
            assert_tensor_equal_all_ranks(
                "zero_fill_ranges", plan.zero_fill_ranges, ref_zfr, rank, R
            )
            assert_tensor_equal_all_ranks(
                "experts_to_copy", plan.experts_to_copy, ref_etc, rank, R
            )
            assert_tensor_equal_all_ranks(
                "rail.allocation", plan.rail.allocation, ref_rail.allocation, rank, R
            )
            assert_tensor_equal_all_ranks(
                "rail.two_stage", plan.rail.two_stage, ref_rail.two_stage, rank, R
            )
            assert_tensor_equal_all_ranks(
                "dst", plan.dst.reshape(S, K), ref_dst.reshape(S, K), rank, R
            )
    finally:
        if graph is not None:
            graph.reset()
        buf.destroy()


def test_saved_plan_requires_matching_token_quotas(multi_rank_env):
    """Swapping the zero-quota rank preserves capacity but changes destinations."""
    from moonep import Buffer, ExpertSpec

    rank, R = multi_rank_env
    S, H, E = 64 * (R - 1), 128, 2 * R
    full = [64 * R] * (R - 1)
    kwargs = dict(token_padding=1, weight=ExpertSpec.from_gate_shape("bf16", (H, H)), grad=None)
    source = Buffer(S, H, 1, E, R, token_quotas=full + [0], **kwargs)
    target = Buffer(S, H, 1, E, R, token_quotas=[0] + full, **kwargs)
    try:
        x = torch.ones((S, H), dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros((S, 1), dtype=torch.int32, device="cuda")
        counts = torch.zeros(E, dtype=torch.int32, device="cuda")
        counts[0] = S
        rows, _, _, plan = source.dispatch(x, None, ids, counts)
        saved = plan.clone()
        assert plan.token_quotas == saved.token_quotas == source.token_quotas
        assert saved.NvS == target.hidden_nvsh_buffer_view.size(0)
        source.dispatch(x, plan=saved)
        saved._check_expert_layout(target._require_ctx())
        with pytest.raises(ValueError, match="token_quotas"):
            target.dispatch(x, plan=saved)
        with pytest.raises(ValueError, match="token_quotas"):
            target.combine(plan=plan, hidden_nvsh=rows)
        _, _, ends, _ = target.dispatch(x, None, ids, counts)
        assert ends[-1].item() == target.token_quotas[rank]
    finally:
        target.destroy()
        source.destroy()


@pytest.mark.parametrize("field", ["slot_counts", "two_stage"])
def test_planning_rejects_invalid_rail_outputs(field):
    """Check mutable outputs on the host before the JIT sees their pointers."""
    from moonep.planning import allocate_planning_outputs, launch_planning

    ctx = dict(S=4, K=1, N=4, NvS=4, R=2, E=4, rank=0, meta_buf=torch.empty(0, dtype=torch.int32))
    plan, cu = allocate_planning_outputs(ctx)
    assert plan.token_quotas == (4, 4)
    ids = torch.zeros((4, 1), dtype=torch.int32)
    counts = torch.tensor([4, 0, 0, 0], dtype=torch.int32)
    output = getattr(plan.rail, field)
    strided = torch.empty((*output.shape, 2), dtype=torch.int32)[..., 0]
    for invalid in (None, output.bool(), strided, output[..., :-1]):
        setattr(plan.rail, field, invalid)
        with pytest.raises(ValueError, match=rf"plan\.rail\.{field} must be contiguous int32"):
            launch_planning(ctx, ids, counts, cu, plan)


@pytest.mark.parametrize("split", [False, True], ids=["ragged", "replicated"])
def test_interleaved_rows(multi_rank_env, split):
    """Check width-17 interleaved routing independently of the general reference."""
    from moonep.api import allocate_planning_outputs, launch_planning

    rank, R = multi_rank_env
    S = 17 if split else 18
    case = KernelCase("interleave", S=S, K=1, epn=1, H=128, num_sms=8, token_padding=1)
    ctx = init_case(case, R)
    plan, cu = allocate_planning_outputs(ctx)
    expert = 0 if split else rank
    ids = torch.full((S, 1), expert, dtype=torch.int32, device="cuda")
    counts = torch.zeros(R, dtype=torch.int32, device="cuda")
    counts[expert] = S
    launch_planning(ctx, ids, counts, cu, plan)

    if split:
        # One expert gets 17 routes from each rank. Transposing the R by 17
        # rectangle splits each source's routes across destination ranks.
        dst = torch.arange(S, dtype=torch.int32) * R + rank
    else:
        # At 18 rows only column zero has a second row. It follows row zero.
        dst = rank * S + torch.tensor([0, *range(2, 18), 1], dtype=torch.int32)
    assert_tensor_equal_all_ranks("interleaved dst", plan.dst, dst, rank, R)
