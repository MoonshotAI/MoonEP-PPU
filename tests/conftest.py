import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


@pytest.fixture(autouse=True)
def cleanup_moonep_buffers():
    yield
    from tests.kernel_test_utils import destroy_active_buffers

    destroy_active_buffers()


@pytest.fixture(scope="session")
def dist_env():
    if "RANK" not in os.environ:
        pytest.skip("distributed kernel tests must be launched with torchrun")

    from tests.kernel_test_utils import local_device_index

    device = local_device_index()
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    rank = dist.get_rank()

    yield rank, dist.get_world_size()

    dist.barrier(device_ids=[device])
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture(scope="session")
def multi_rank_env(dist_env):
    if dist_env[1] < 2:
        pytest.skip("peer communication tests require at least two ranks")
    return dist_env


@pytest.fixture
def icn_allocator(dist_env):
    """Supply only VMM storage, dropping the original export before MoonEP sees it."""
    from moonep import buffer

    fabric = buffer._use_fabric_for_group(dist.group.WORLD)

    def allocate(nbytes, *, use_fabric=fabric):
        backing, handle, owned = buffer.icn_dist_alloc([nbytes], torch.uint8, use_fabric)
        buffer.icn_release_mem_handle(owned)
        if not use_fabric:
            os.close(handle.item())
        return backing

    return allocate
