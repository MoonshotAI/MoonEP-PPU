"""PPU rank-mapped communication buffers used internally by MoonEP kernels.

Expert weights and gradients remain caller-owned local tensors, with
rank-strided distributed pools for prefetch and gradient reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import weakref
import torch
import torch.distributed as dist

from . import buffer as _vmm


@dataclass(slots=True)
class _RankMapping:
    key: int
    tensor: weakref.ReferenceType[torch.Tensor]
    base: int
    nbytes: int
    rank_stride: int
    local_rank: int
    world_size: int
    layout: str
    logical_rows: int


_MAPPING_LOCK = threading.Lock()
_NEXT_MAPPING_KEY = 0
_MAPPINGS: dict[int, _RankMapping] = {}


pad_to_granularity = _vmm.pad_to_granularity


def pad_dim0_for_alignment(shape: list[int], dtype: torch.dtype, *, granularity=None) -> int:
    return _vmm.pad_dim0_for_alignment(shape, dtype, granularity=granularity)


def get_comm_alignment(_world_size: int) -> int:
    return int(_vmm.get_vmm_granularity())


def _register_mapping(
    tensor: torch.Tensor,
    *,
    rank_stride: int,
    local_rank: int,
    world_size: int,
    layout: str,
    logical_rows: int,
) -> torch.Tensor:
    global _NEXT_MAPPING_KEY

    with _MAPPING_LOCK:
        key = _NEXT_MAPPING_KEY
        _NEXT_MAPPING_KEY += 1

        def unregister(_reference, *, mapping_key=key):
            with _MAPPING_LOCK:
                _MAPPINGS.pop(mapping_key, None)

        _MAPPINGS[key] = _RankMapping(
            key=key,
            tensor=weakref.ref(tensor, unregister),
            base=int(tensor.data_ptr()),
            nbytes=int(tensor.numel()) * int(tensor.element_size()),
            rank_stride=int(rank_stride),
            local_rank=int(local_rank),
            world_size=int(world_size),
            layout=layout,
            logical_rows=int(logical_rows),
        )
    return tensor


def mapping_info(tensor: torch.Tensor) -> dict:
    address = int(tensor.data_ptr())
    with _MAPPING_LOCK:
        mappings = tuple(_MAPPINGS.values())
    for mapping in mappings:
        if mapping.tensor() is None:
            continue
        if mapping.base <= address < mapping.base + mapping.nbytes:
            return {
                "rank_mapped": True,
                "mapping_key": mapping.key,
                "layout": mapping.layout,
                "world_size": mapping.world_size,
                "logical_rows": mapping.logical_rows,
                "local_rank": mapping.local_rank,
                "rank": mapping.local_rank,
                "rank_stride": mapping.rank_stride,
                "base": mapping.base,
                "offset_bytes": address - mapping.base,
                "bytes": mapping.nbytes,
            }
    return {"rank_mapped": False}


allocation_info = mapping_info


def create_rank_mapped_tensor(
    shape: list[int],
    dtype: torch.dtype,
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None = None,
    *,
    layout: str = "rank",
    logical_rows: int | None = None,
    allocator=None,
    granularity=None,
    max_rank_rows: int | None = None,
) -> torch.Tensor:
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before VMM mapping")
    actual_rank = dist.get_rank(group=group)
    actual_world_size = dist.get_world_size(group=group)
    if (local_rank, world_size) != (actual_rank, actual_world_size):
        raise ValueError(
            "rank-mapped allocation does not match the process group: "
            f"got {local_rank}/{world_size}, expected "
            f"{actual_rank}/{actual_world_size}"
        )

    full = _vmm.create_icn_dist_tensor(
        shape, dtype, local_rank, world_size, group=group, allocator=allocator, granularity=granularity,
        max_rank_rows=max_rank_rows,
    )
    rank_stride = int(full.numel() // world_size) * int(full.element_size())
    return _register_mapping(
        full,
        rank_stride=rank_stride,
        local_rank=local_rank,
        world_size=world_size,
        layout=layout,
        logical_rows=shape[0] if logical_rows is None else logical_rows,
    )


create_hidden_buffer = create_rank_mapped_tensor
create_icn_dist_tensor = create_rank_mapped_tensor


def create_meta_buffers(
    shape: list[int],
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    group: dist.ProcessGroup | None = None,
    *,
    allocator=None,
    granularity=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensor = create_rank_mapped_tensor(
        shape, dtype, rank, world_size, group=group, allocator=allocator, granularity=granularity,
        max_rank_rows=torch.iinfo(torch.int32).max,
    )
    return tensor, tensor


def local_rows(
    tensor: torch.Tensor,
    rank: int,
    padded_rows: int,
    logical_rows: int,
) -> torch.Tensor:
    begin = rank * padded_rows
    return tensor[begin : begin + logical_rows]


def local_flat_region(
    tensor: torch.Tensor,
    rank: int,
    padded_elements: int,
    offset: int,
    length: int,
) -> torch.Tensor:
    begin = rank * padded_elements + offset
    return tensor[begin : begin + length]


def physical_nbytes(tensor: torch.Tensor, _world_size: int) -> int:
    info = mapping_info(tensor)
    if info.get("rank_mapped", False) and int(info["rank_stride"]) > 0:
        return int(info["rank_stride"])
    return int(tensor.numel()) * int(tensor.element_size())


def release_mapped_tensor(tensor: torch.Tensor) -> None:
    info = mapping_info(tensor)
    if not info.get("rank_mapped", False):
        return
    key = int(info["mapping_key"])
    with _MAPPING_LOCK:
        _MAPPINGS.pop(key, None)


def release_comm_buffers(
    hidden: torch.Tensor,
    meta: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> None:
    del group
    release_mapped_tensor(hidden)
    release_mapped_tensor(meta)


# Shared metadata-buffer region geometry (int32 elements).
# Must stay in sync with csrc/common/moonep_common.cuh and csrc/impls/{dispatch,oki_prefetch,grad_reduce}.cuh.
BARRIER_SLOTS = 4                   # 3 cross-rank barrier slots + 1 planning TPE bank epoch
DISPATCH_META_CTRL_SLOTS = 256      # 8 x 128B cache lines: [0]=epoch, [32/64/96]=bank0, [128/160/192]=bank1
DISPATCH_INBOX_BANKS_MULTIPLIER = 8 # 2 banks x (2*wt + 1*dd_grp + 1*dd_loff) * nvs_align
SB_PREFETCH_FLAG_SLOTS = 32768      # 128 KiB per-rank OKI SB wave flags (zeroed before entry barrier)
SB_REDUCE_FLAG_SLOTS = 131072       # 512 KiB per-rank monotonic SB grad-reduce flags (persistent)


def dispatch_inbox_nvs_align(nvs: int, r: int, num_sms: int) -> int:
    """Return 128-int32-aligned per-bank dispatch inbox stride."""
    return ((nvs + r * num_sms * 64 + 127) // 128) * 128
