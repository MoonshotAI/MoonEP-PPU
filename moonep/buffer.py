"""Expert replica pools and PPU ICN VMM bindings."""

from contextlib import contextmanager
import hashlib
import math
import os
import shutil
import socket
import struct
import tempfile
import weakref

import torch
import torch.distributed as dist

from moonep._C import (
    FABRIC_HANDLE_BYTES as _FABRIC_HANDLE_BYTES,
    icn_dist_alloc,
    icn_dist_map,
    icn_export_tensor,
    icn_fabric_supported,
    icn_release_mem_handle,
    get_vmm_granularity,
)

# How VMM allocations are shared between the ranks of an EP group. "auto" (the
# default) picks fabric handles when every rank supports creating them and
# falls back to same-node POSIX fds otherwise; "fabric" / "fd" force one.
_HANDLE_TYPE_ENV = "MOONEP_MEM_HANDLE_TYPE"


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _use_fabric_for_group(group: dist.ProcessGroup | None) -> bool:
    mode = os.environ.get(_HANDLE_TYPE_ENV, "auto").lower()
    assert mode in ("auto", "fabric", "fd"), (
        f"{_HANDLE_TYPE_ENV} must be one of auto/fabric/fd, got {mode!r}"
    )
    supported = mode != "fd" and bool(icn_fabric_supported())
    world_size = (dist.get_world_size(group=group)
                  if dist.is_available() and dist.is_initialized() else 1)
    if world_size == 1:
        unsupported = [] if supported else [0]
        cross_node = False
    else:
        host_tag = int.from_bytes(
            hashlib.sha256(socket.gethostname().encode()).digest()[:8],
            "little",
        ) & ((1 << 63) - 1)
        local = torch.tensor(
            [int(supported), host_tag], dtype=torch.int64, device=_device()
        )
        gathered = torch.empty(
            world_size, 2, dtype=torch.int64, device=_device()
        )
        dist.all_gather_into_tensor(gathered, local, group=group)
        rows = gathered.cpu().tolist()
        unsupported = [rank for rank, row in enumerate(rows) if row[0] == 0]
        cross_node = len({row[1] for row in rows}) > 1

    if mode == "fd":
        if cross_node:
            raise RuntimeError(
                f"{_HANDLE_TYPE_ENV}=fd cannot share VMM allocations across nodes"
            )
        return False

    if mode == "fabric":
        assert not unsupported, (
            f"{_HANDLE_TYPE_ENV}=fabric, but fabric memory handles are "
            f"unsupported on group ranks {unsupported}."
        )
        return True

    if unsupported and cross_node:
        raise RuntimeError(
            "cross-node MoonEP requires fabric memory handles, but they are "
            f"unsupported on group ranks {unsupported}"
        )
    return not unsupported


def _all_gather_shareables(
    local_handle: torch.Tensor,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Gather every rank's fabric handle into a uint8[world_size, 64] CPU tensor."""
    world_size = dist.get_world_size(group=group)
    gathered = torch.empty(world_size, _FABRIC_HANDLE_BYTES, dtype=torch.uint8, device=_device())
    local = local_handle.to(device=_device()).view(1, _FABRIC_HANDLE_BYTES)
    dist.all_gather_into_tensor(gathered, local, group=group)
    return gathered.cpu()


def pad_to_granularity(nbytes: int) -> int:
    """Round up nbytes to VMM granularity."""
    gran = get_vmm_granularity()
    return ((nbytes + gran - 1) // gran) * gran


def pad_dim0_for_alignment(chunk_shape: list[int], dtype: torch.dtype, *, granularity=None) -> int:
    """Compute the padded dim0 so that chunk bytes are aligned to VMM granularity.

    Returns the padded dim0 value (>= chunk_shape[0]).
    """
    if granularity is None:
        granularity = get_vmm_granularity()
    row_bytes = math.prod(chunk_shape[1:]) * dtype.itemsize
    rows = granularity // math.gcd(granularity, row_bytes)
    return (chunk_shape[0] + rows - 1) // rows * rows


def _allocate_chunk(shape, dtype, use_fabric, allocator, granularity):
    """Allocate and export one padded shard without entering a collective."""
    if allocator is None:
        return icn_dist_alloc(shape, dtype, use_fabric)
    if granularity is None:
        granularity = get_vmm_granularity()
    row_bytes = math.prod(shape[1:]) * dtype.itemsize
    nbytes = shape[0] * row_bytes
    device = _device()
    backing = allocator(nbytes)
    try:
        # ICN maps from offset zero of one physical allocation. An aligned
        # slice of a larger block would silently expose the wrong bytes.
        if (not isinstance(backing, torch.Tensor) or backing.device != device
                or backing.dtype != torch.uint8 or backing.ndim != 1 or not backing.is_contiguous()
                or backing.storage_offset() or backing.nbytes != backing.untyped_storage().nbytes()
                or backing.nbytes % granularity or backing.data_ptr() % granularity):
            raise ValueError("allocator must return one aligned, contiguous 1D PPU uint8 allocation")
        if backing.nbytes < nbytes or backing.nbytes % row_bytes:
            raise ValueError(f"allocator must return at least {nbytes} bytes in whole {row_bytes}-byte rows")
        return backing, icn_export_tensor(backing, use_fabric), None
    finally:
        # Even a retained exception must not pin a rejected allocation.
        del backing


def _exchange_ipc_fds(
    local_fd: int | None,
    sender_ranks: list[int],
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None,
) -> dict[int, int]:
    """Pass POSIX fds between ranks via per-rank unix datagram sockets.

    Ranks listed in ``sender_ranks`` must pass their exported fd as
    ``local_fd`` (other ranks pass None). Every rank receives one fd from
    each sender; the kernel dups the fd into the receiving process
    (SCM_RIGHTS), so the returned fds are owned by this process and must be
    closed by the caller after import. The sender's own fd may be closed as
    soon as this function returns — a trailing barrier guarantees all peers
    have already received their copy.
    """
    # Group-rank 0 creates a shared dir; broadcast the path to the group.
    if local_rank == 0:
        dir_path = tempfile.mkdtemp(prefix="moonep_ipc_")
    else:
        dir_path = None
    obj = [dir_path]
    src = dist.get_global_rank(group, 0) if group is not None else 0
    dist.broadcast_object_list(obj, src=src, group=group)
    dir_path = obj[0]

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(os.path.join(dir_path, f"rank_{local_rank}"))
    sock.settimeout(120)
    # All sockets must be bound before any send.
    dist.barrier(group=group)

    try:
        if local_fd is not None:
            payload = struct.pack("<i", local_rank)
            anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS,
                    struct.pack("<i", local_fd))]
            for dst in range(world_size):
                sock.sendmsg([payload], anc, 0,
                             os.path.join(dir_path, f"rank_{dst}"))

        fds = {}
        while len(fds) < len(sender_ranks):
            msg, ancdata, _flags, _addr = sock.recvmsg(16, socket.CMSG_SPACE(4))
            src_rank = struct.unpack("<i", msg[:4])[0]
            for level, ctype, cdata in ancdata:
                if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                    fds[src_rank] = struct.unpack("<i", cdata[:4])[0]
                    break
            else:
                raise RuntimeError("received IPC message without an fd")
    finally:
        sock.close()
        # Everyone has received their fds; safe to tear down the sockets and
        # for senders to close their original fd.
        dist.barrier(group=group)
        if local_rank == 0:
            shutil.rmtree(dir_path, ignore_errors=True)
    return fds


def _map_icn_dist_tensor(
    chunk_shape: list[int],
    dtype: torch.dtype,
    shareable: torch.Tensor,
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None,
    use_fabric: bool,
) -> torch.Tensor:
    """Map the peer chunks while borrowing the caller's local shareable handle."""
    if use_fabric:
        shareables = _all_gather_shareables(shareable, group)
        mapped = icn_dist_map(
            chunk_shape=chunk_shape,
            dtype=dtype,
            shareables=shareables,
            local_rank=local_rank,
            world_size=world_size,
            use_fabric=True,
        )
    else:
        local_fd = int(shareable.item())
        fds = _exchange_ipc_fds(local_fd, list(range(world_size)),
                                local_rank, world_size, group)
        all_fds = [fds[r] for r in range(world_size)]
        try:
            mapped = icn_dist_map(
                chunk_shape=chunk_shape,
                dtype=dtype,
                shareables=torch.tensor(all_fds, dtype=torch.int64),
                local_rank=local_rank,
                world_size=world_size,
                use_fabric=False,
            )
        finally:
            for fd in all_fds:
                os.close(fd)
    return mapped


def create_icn_dist_tensor(
    chunk_shape: list[int],
    dtype: torch.dtype,
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None = None,
    *,
    allocator=None,
    granularity=None,
    max_rank_rows: int | None = None,
) -> torch.Tensor:
    """Allocate an ICN distributed tensor with all-RW access.

    chunk_shape MUST already be padded to VMM granularity alignment.
    Use pad_dim0_for_alignment() to compute the padded dim0.

    `local_rank` and `world_size` must match the given `group` (or the default
    group when `group is None`). All ranks in the group exchange memory handles.
    `max_rank_rows` bounds a larger stride returned by an external allocator.
    By default, such allocations must fit int32 indexing across the whole group.
    """
    use_fabric = _use_fabric_for_group(group)
    backing = shareable = owned_handle = mapped = None
    try:
        with _collective_setup(group, "Allocate communication buffer") as record_size:
            backing, shareable, owned_handle = _allocate_chunk(
                chunk_shape, dtype, use_fabric, allocator, granularity,
            )
            if allocator is not None:
                # Map whole VMM blocks. Larger allocations change the rank stride.
                record_size(backing.nbytes)
                row_bytes = math.prod(chunk_shape[1:]) * dtype.itemsize
                rows = backing.nbytes // row_bytes
                if max_rank_rows is None:
                    max_rank_rows = ((1 << 31) - 1) // world_size
                if rows > chunk_shape[0] and rows > max_rank_rows:
                    raise ValueError("allocator returned a rank stride that exceeds int32 indexing")
                chunk_shape = [rows, *chunk_shape[1:]]
        with _collective_setup(group, "Map communication buffer"):
            mapped = _map_icn_dist_tensor(
                chunk_shape, dtype, shareable, local_rank, world_size, group, use_fabric,
            )
            # A detached or dtype-reinterpreted view can outlive the original Tensor.
            mapped.untyped_storage()._moonep_keepalive = backing
        return mapped
    finally:
        if not use_fabric and shareable is not None:
            os.close(int(shareable.item()))
        if owned_handle is not None:
            icn_release_mem_handle(owned_handle)
        del mapped, backing


_map_dist_tensor = _map_icn_dist_tensor
create_nvl_dist_tensor = create_icn_dist_tensor


def _resolve_group(group):
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("torch.distributed process group must be initialized")
    return dist.group.WORLD if group is None else group


@contextmanager
def _collective_setup(group, operation, *, mismatch="allocator returned different sizes across EP ranks"):
    """Propagate local failures and optionally compare one integer across ranks."""
    world = dist.get_world_size(group)
    device = "cpu" if dist.get_backend(group) == dist.Backend.GLOO else _device()
    # Reserve before invoking an allocator that may fail.
    status = torch.tensor([world, 0, 0], dtype=torch.int64, device=device)

    def record_value(value):
        # MIN over (value, -value) checks both bounds in the same collective.
        status[1].fill_(value)
        status[2].fill_(-value)

    error = None
    try:
        yield record_value
    except BaseException as exc:
        error = exc
        status[0].fill_(dist.get_rank(group))
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
    first, smallest, neg_largest = status.tolist()
    if error is not None:
        raise error
    if first != world:
        raise RuntimeError(f"{operation} failed on EP rank {first}")
    if smallest != -neg_largest:
        raise ValueError(f"{operation}: {mismatch}")


class ExpertPool:
    """Rank-local expert replica slots shared by Buffers on the same EP group.

    Allocate in the same order with the same shape and dtype on every rank.
    Compute uses ``local`` or imports the borrowed ``shareable_handle``.
    Optional ``allocator(padded_bytes)`` supplies a fresh, aligned, ICN-exportable
    1D PPU uint8 tensor on the current device. Its owner manages compute aliases.
    """

    def __init__(self, shape, dtype: torch.dtype, group: dist.ProcessGroup | None = None, *, allocator=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate expert pools before CUDA Graph capture")
        self.group = _resolve_group(group)
        self._use_fabric = _use_fabric_for_group(self.group)
        backing = local = handle = owned = None
        try:
            with _collective_setup(self.group, "Allocate expert pool") as record_size:
                shape = torch.Size(shape)
                if not shape or any(d <= 0 for d in shape):
                    raise ValueError("expert pool dimensions must be positive")
                nbytes = shape.numel() * dtype.itemsize
                gran = get_vmm_granularity()
                padded = (nbytes + gran - 1) // gran * gran
                backing, handle, owned = _allocate_chunk(
                    [padded], torch.uint8, self._use_fabric, allocator, gran,
                )
                if allocator is not None:
                    record_size(backing.nbytes)
                local = backing[:nbytes].view(dtype).view(shape)
            # Commit only after every rank has a usable allocation.
            self._backing, self.local = backing, local
            self.allocation_nbytes = backing.nbytes
            self._external = allocator is not None
            self._handle = handle
            if not self._use_fabric:
                weakref.finalize(self, os.close, int(handle.item()))
                handle = None
        finally:
            if not self._use_fabric and handle is not None:
                os.close(int(handle.item()))
            if owned is not None:
                icn_release_mem_handle(owned)
            del local, backing
        self._mapped = None

    @property
    def shareable_handle(self) -> torch.Tensor | int:
        """Borrow the local allocation's fabric handle or POSIX fd for a compute alias."""
        if self._external:
            raise RuntimeError("use the supplied allocator to alias externally allocated expert pools")
        return self._handle if self._use_fabric else int(self._handle.item())

    def _rank_view(self):
        if self._mapped is None:
            world = dist.get_world_size(self.group)
            flat = rows = view = None
            try:
                with _collective_setup(self.group, "Map expert pool"):
                    flat = _map_dist_tensor(
                        [self.allocation_nbytes], torch.uint8, self._handle,
                        dist.get_rank(self.group), world, self.group, self._use_fabric,
                    )
                    flat.untyped_storage()._moonep_keepalive = self._backing
                    rows = flat.view(self.local.dtype).view(world, -1)
                    view = rows[:, :self.local.numel()].view(world, *self.local.shape)
                self._mapped = view
            finally:
                # Even a retained exception must not pin uncommitted peer mappings.
                del flat, rows, view
        return self._mapped
