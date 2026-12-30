"""External VMM storage, collective failure recovery and lifetime on ICN."""

import os
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec, _C, api, buffer, memory


def make_buffer(world, allocator):
    return Buffer(8, 128, 1, 2 * world, world, allocator=allocator,
                  weight=ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)


@pytest.mark.parametrize("failure", ["queues", "stream"])
def test_buffer_initialization_failure_is_collective(multi_rank_env, monkeypatch, failure):
    rank, world = multi_rank_env
    before = set(memory._MAPPINGS)
    create = _C.oki_prefetch_create_queues
    destroy = _C.oki_prefetch_destroy_queues
    live = set()

    def create_queues(device):
        if rank == 1 and failure == "queues":
            raise RuntimeError("injected queue failure")
        handle = create(device)
        live.add(handle)
        return handle

    def destroy_queues(handle):
        destroy(handle)
        live.remove(handle)

    def fail_stream(**kwargs):
        raise RuntimeError("injected stream failure")

    with monkeypatch.context() as patch:
        patch.setattr(_C, "oki_prefetch_create_queues", create_queues)
        patch.setattr(_C, "oki_prefetch_destroy_queues", destroy_queues)
        if rank == 1 and failure == "stream":
            patch.setattr(torch.cuda, "Stream", fail_stream)
        with pytest.raises(RuntimeError, match="injected" if rank == 1 else "EP rank 1") as error:
            make_buffer(world, None)
    # A retained traceback must not keep the peer mappings or successful QPs alive.
    assert error.value is not None and not live
    assert set(memory._MAPPINGS) == before
    make_buffer(world, None).destroy()


def test_external_allocator_views_and_lifetime(multi_rank_env, icn_allocator):
    rank, world = multi_rank_env
    gran = buffer.get_vmm_granularity()
    allocations = []

    def allocate(size):
        assert size > 0 and size % gran == 0
        backing = icn_allocator(size + gran)
        allocations.append(weakref.ref(backing))
        return backing

    buf = make_buffer(world, allocate)
    try:
        pool = ExpertPool((2, 128, 128), torch.bfloat16, allocator=allocate)
        assert len(allocations) == 3
        hidden, meta, storage = allocations
        assert pool.local.data_ptr() == storage().data_ptr()
        assert pool.local.shape == (2, 128, 128)
        assert pool.allocation_nbytes == storage().nbytes
        with pytest.raises(RuntimeError, match="externally allocated"):
            _ = pool.shareable_handle

        ctx = buf._require_ctx()
        assert ctx["NvS_padded"] * 128 * 2 == hidden().nbytes
        assert ctx["meta_chunk_padded"] * 4 == meta().nbytes
        alias = buf.hidden_nvsh_buffer_view.detach()
        alias.fill_(rank + 1)
        buf.router_weight_buffer_view.fill_(rank + 2)
        assert hidden().view(torch.bfloat16)[0].item() == rank + 1
        assert meta().view(torch.float32)[0].item() == rank + 2

        buf.prepare_expert_pools([pool])
        pool.local.fill_(rank + 3)
        torch.cuda.synchronize()
        dist.barrier()
        peer = (rank + 1) % world
        assert torch.all(buf._expert_pool_view(pool)[peer] == peer + 3)
        del pool
        assert storage() is not None
    finally:
        buf.destroy()
    assert meta() is None and storage() is None
    assert hidden() is not None
    del alias
    assert hidden() is None


@pytest.mark.parametrize(("failure", "local_error"), [
    ("second", "injected failure"),
    ("invalid", "allocator must return"),
    ("export", "Export ICN fabric handle"),
    ("different_size", "different sizes"),
    ("pool", "injected failure"),
])
def test_external_allocator_one_rank_failure(multi_rank_env, icn_allocator, failure, local_error):
    rank, world = multi_rank_env
    before = set(memory._MAPPINGS)
    allocations = []
    if failure == "export" and not buffer._use_fabric_for_group(dist.group.WORLD):
        pytest.skip("requires a fabric group to inject a POSIX-only allocation")

    def allocate(size):
        inject = rank == 1 and (failure == "pool" or len(allocations) == 1)
        if inject:
            if failure == "invalid":
                return torch.empty(size, dtype=torch.uint8, device="cpu")
            if failure == "different_size":
                size += buffer.get_vmm_granularity()
            elif failure != "export":
                raise RuntimeError("injected failure on EP rank 1")
        backing = icn_allocator(size, use_fabric=False) if inject and failure == "export" else icn_allocator(size)
        allocations.append(weakref.ref(backing))
        return backing

    buf = make_buffer(world, icn_allocator) if failure == "pool" else None
    try:
        expected = local_error if rank == 1 or failure == "different_size" else "EP rank 1"
        with pytest.raises((RuntimeError, ValueError), match=expected) as error:
            if failure == "pool":
                ExpertPool((2, 32), torch.float32, allocator=allocate)
            else:
                make_buffer(world, allocate)

        # Holding the exception must not pin the successful peers' allocations.
        assert error.value is not None and all(ref() is None for ref in allocations)
        if buf is None:
            assert set(memory._MAPPINGS) == before
            buf = make_buffer(world, icn_allocator)
        pool = ExpertPool((2, 32), torch.float32, allocator=icn_allocator)
        buf.prepare_expert_pools([pool])
        buf._expert_pool_view(pool)[rank].fill_(rank + 1)
        assert torch.all(pool.local == rank + 1)
    finally:
        if buf is not None:
            buf.destroy()
    assert set(memory._MAPPINGS) == before


def test_external_allocator_rejects_invalid_storage(dist_env, icn_allocator):
    gran = buffer.get_vmm_granularity()
    backing = icn_allocator(2 * gran)
    for invalid in (None, backing.view(torch.int32), backing.view(2, -1), backing[::2],
                    backing[:1], backing[:gran], backing[gran:], backing[1:]):
        with pytest.raises(ValueError, match="allocator must return"):
            ExpertPool((1,), torch.uint8, allocator=lambda _: invalid)
    with pytest.raises(ValueError, match="allocator must return at least"):
        ExpertPool((3 * gran,), torch.uint8, allocator=lambda _: backing)


def test_expert_pool_mapping_failure_releases_temporary_view(multi_rank_env, icn_allocator, monkeypatch):
    """Retaining a pool-mapping failure must not pin uncommitted peer mappings on other ranks."""
    rank, world = multi_rank_env
    buf = make_buffer(world, icn_allocator)
    pool = ExpertPool((2, 32), torch.float32, allocator=icn_allocator)
    original_map = buffer.icn_dist_map
    mapped_storage_refs = []
    should_fail = [True]

    def guarded_map(*args, **kwargs):
        if should_fail[0] and rank == 1:
            raise RuntimeError("injected pool mapping failure on EP rank 1")
        mapped = original_map(*args, **kwargs)
        if should_fail[0]:
            mapped_storage_refs.append(weakref.ref(mapped.untyped_storage()))
        return mapped

    try:
        with monkeypatch.context() as patch:
            patch.setattr(buffer, "icn_dist_map", guarded_map)
            expected = "injected pool mapping failure" if rank == 1 else "EP rank 1"
            with pytest.raises(RuntimeError, match=expected) as error:
                buf.prepare_expert_pools([pool])

        assert error.value is not None
        assert pool._mapped is None
        if rank != 1:
            assert len(mapped_storage_refs) == 1 and mapped_storage_refs[0]() is None

        should_fail[0] = False
        buf.prepare_expert_pools([pool])
        pool.local.fill_(rank + 7)
        torch.cuda.synchronize()
        dist.barrier()
        peer = (rank + 1) % world
        assert torch.all(buf._expert_pool_view(pool)[peer] == peer + 7)
    finally:
        buf.destroy()


def test_long_sequence_meta_layout(monkeypatch):
    """Validate a large EP=64 layout without mapping the shards."""
    world = 64
    gran = 8 << 20
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(api, "_collective_setup", lambda *a, **kw: nullcontext(lambda value: None))
    monkeypatch.setattr(api, "_sm_budget", lambda sms: (sms, 128))
    monkeypatch.delenv("MOONEP_NUM_SMS_DEDUP", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(api, "get_comm_alignment", lambda _: gran)
    monkeypatch.setattr(api, "create_hidden_buffer", lambda *a, **kw: None)

    class LayoutChecked(Exception):
        pass

    def check_meta(shape, dtype, rank, world_size, **kwargs):
        assert shape[0] < 1 << 31
        assert (world_size - 1) * shape[0] >= 1 << 31
        raise LayoutChecked

    def build():
        api._create_context(262144, 128, 16, 768, world, num_sms=8, token_padding=128)

    monkeypatch.setattr(api, "create_meta_buffers", check_meta)
    with pytest.raises(LayoutChecked):
        build()

    # Keep the local int32 metadata stride and the hidden peer-item limit.
    monkeypatch.setattr(api, "get_comm_alignment", lambda _: 8 << 30)
    with pytest.raises(ValueError, match="meta_buf rank stride"):
        build()
    monkeypatch.setattr(api, "get_comm_alignment", lambda _: gran)
    monkeypatch.setattr(api, "pad_dim0_for_alignment", lambda *a, **kw: 1 << 26)
    with pytest.raises(ValueError, match="hidden_buf rank stride"):
        build()


def test_external_allocator_rejects_oversized_meta_stride(dist_env, monkeypatch):
    """The metadata stride itself is still an int32 number of words."""
    rank, world = dist_env
    backing = SimpleNamespace(nbytes=(1 << 31) * 4)
    monkeypatch.setattr(buffer, "_use_fabric_for_group", lambda _: True)
    monkeypatch.setattr(buffer, "_allocate_chunk", lambda *a: (backing, None, None))
    with pytest.raises(ValueError, match="rank stride"):
        memory.create_meta_buffers([32], torch.int32, rank, world, allocator=lambda _: backing)


def test_large_meta_stride_weight_store(multi_rank_env, icn_allocator):
    """Exercise 64-bit remote offsets, including >2**31 int32 words on four ranks."""
    rank, world = multi_rank_env
    gran = buffer.get_vmm_granularity()
    target = (4 << 30) if world >= 4 else (2 << 30)
    if world == 4:
        target = 8 << 30
    per_rank_meta = ((target // (world - 1)) // gran + 2) * gran
    assert (world - 1) * per_rank_meta > target
    assert per_rank_meta // 4 < 1 << 31

    calls = 0

    def allocate(size):
        nonlocal calls
        calls += 1
        return icn_allocator(max(size, per_rank_meta) if calls == 2 else size)

    S, H, K, E = 64, 128, 1, world
    buf = Buffer(S, H, K, E, world, allocator=allocate,
                 weight=ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)
    try:
        ctx = buf._require_ctx()
        assert ctx["meta_chunk_padded"] * 4 == per_rank_meta
        dst_rank = (rank + 1) % world
        topk_idx = torch.full((S, K), dst_rank, dtype=torch.int32, device="cuda")
        tokens_per_expert = torch.zeros(E, dtype=torch.int32, device="cuda")
        tokens_per_expert[dst_rank] = S
        weights = (1000.0 * (rank + 1) + torch.arange(1, S + 1, dtype=torch.float32, device="cuda")).view(S, K)
        hidden = torch.full((S, H), float(rank + 1), dtype=torch.bfloat16, device="cuda")

        buf.router_weight_buffer_view.zero_()
        api.launch_inter_rank_sync(ctx)
        _hidden_nvsh, weights_nvs, _cu_seqlens, plan = buf.dispatch(
            hidden, weights, topk_idx, tokens_per_expert,
        )

        NvS = int(ctx["NvS"])
        all_dst = torch.empty((world, S), dtype=torch.int32, device="cuda")
        all_weights = torch.empty((world, S), dtype=torch.float32, device="cuda")
        dist.all_gather_into_tensor(all_dst, plan.dst)
        dist.all_gather_into_tensor(all_weights, weights.reshape(-1))
        expected_slots = {}
        for src in range(world):
            for tok in range(S):
                entry = int(all_dst[src, tok].item())
                raw = ~entry if entry < 0 else entry
                if raw // NvS == rank:
                    expected_slots[raw % NvS] = float(all_weights[src, tok].item())
        assert len(expected_slots) == S
        slots_idx = torch.tensor(sorted(expected_slots), dtype=torch.long)
        expected = torch.tensor([expected_slots[i] for i in slots_idx.tolist()], dtype=torch.float32)

        torch.testing.assert_close(weights_nvs.cpu()[slots_idx], expected, rtol=0, atol=0)

        # Issue a different payload using the saved plan. Checking the
        # remote shard detects both stride truncation and stale weights.
        _, reused, ends, same = buf.dispatch(
            hidden, weights.neg(), plan=plan, zero_copy=True, router_weights_zero_copy=True,
        )
        assert same is plan and ends is None
        torch.testing.assert_close(reused.cpu()[slots_idx], -expected, rtol=0, atol=0)
        _, gathered, _ = buf.combine(
            plan, buf.hidden_nvsh_buffer_view, reused, zero_copy=True, router_weights_zero_copy=True,
        )
        torch.testing.assert_close(gathered, -weights, rtol=0, atol=0)
    finally:
        buf.destroy()


def test_icn_dist_map_regions_rolls_back_on_import_failure(dist_env):
    """Variable-region mapping must unwind already-mapped prefix chunks when a later import fails."""
    use_fabric = buffer._use_fabric_for_group(dist.group.WORLD)
    gran = buffer.get_vmm_granularity()
    backing0, handle0, owned0 = buffer.icn_dist_alloc([gran], torch.uint8, use_fabric)
    tail, tail_handle, tail_owned = buffer.icn_dist_alloc([gran], torch.uint8, use_fabric)
    try:
        sizes = torch.tensor([gran, gran], dtype=torch.int64)
        if use_fabric:
            bad_handles = torch.stack([handle0, torch.zeros_like(handle0)])
            good_handles = torch.stack([handle0, handle0])
        else:
            fd0 = int(handle0.item())
            bad_handles = torch.tensor([fd0, 1 << 20], dtype=torch.int64)
            good_handles = torch.tensor([fd0, fd0], dtype=torch.int64)

        for _ in range(4):
            with pytest.raises(RuntimeError, match="Import ICN"):
                _C.icn_dist_map_regions(
                    [3 * gran], torch.uint8, bad_handles, sizes, tail,
                    2 * gran, gran, 0, 2, use_fabric,
                )

        mapped = _C.icn_dist_map_regions(
            [3 * gran], torch.uint8, good_handles, sizes, tail,
            2 * gran, gran, 0, 2, use_fabric,
        )
        backing0.fill_(11)
        tail.fill_(22)
        torch.cuda.synchronize()
        assert int(mapped[0].item()) == 11
        assert int(mapped[gran].item()) == 11
        assert int(mapped[2 * gran].item()) == 22
        del mapped
    finally:
        if not use_fabric:
            os.close(int(handle0.item()))
            os.close(int(tail_handle.item()))
        buffer.icn_release_mem_handle(owned0)
        buffer.icn_release_mem_handle(tail_owned)
