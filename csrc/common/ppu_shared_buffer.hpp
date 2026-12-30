#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <tuple>
#include <vector>

#include <hggc.h>

#include <ATen/ATen.h>
#include <ATen/DeviceAccelerator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/ScopeExit.h>

#ifndef HGCHECK
#define HGCHECK(cmd) do {                                      \
    HGresult err = cmd;                                            \
    if (err != HGGC_SUCCESS) {                                     \
        const char *errStr;                                        \
        hgGetErrorString(err, &errStr);                            \
        fprintf(stderr, "Failed: HG error %s:%d '%s'\n",          \
            __FILE__, __LINE__, errStr);                           \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while(0)
#endif

static inline c10::Device icn_device(int device_id) {
    return c10::Device(at::accelerator::getAccelerator(true).value(), device_id);
}

static inline at::Tensor wrap_vmm_tensor(
    void *ptr,
    size_t nbytes,
    const std::vector<int64_t> &shape,
    at::ScalarType dtype,
    int device_id,
    std::function<void(void *)> deleter
) {
    auto options = at::TensorOptions().dtype(dtype).device(icn_device(device_id));
    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        static_cast<int64_t>(nbytes),
        at::InefficientStdFunctionContext::makeDataPtr(
            ptr, std::move(deleter), options.device()),
        /*allocator=*/nullptr,
        /*resizable=*/false);

    auto impl = c10::make_intrusive<at::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(options.computeDispatchKey()),
        c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(shape);
    return at::Tensor(std::move(impl));
}

static inline bool icn_fabric_supported() {
    const int device_id = at::accelerator::getDeviceIndex();
    HGdevice hg_device;
    HGCHECK(hgDeviceGet(&hg_device, device_id));
    int supported = 0;
    HGresult err = hgDeviceGetAttribute(&supported,
        HG_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, hg_device);
    // Older drivers do not know the attribute at all.
    if (err != HGGC_SUCCESS || !supported) return false;

    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
    size_t size;
    if (hgMemGetAllocationGranularity(
            &size, &prop, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED) != HGGC_SUCCESS)
        return false;

    HGmemGenericAllocationHandle handle;
    if (hgMemCreate(&handle, size, &prop, 0) != HGGC_SUCCESS) return false;
    HGCHECK(hgMemRelease(handle));
    return true;
}

static inline size_t icn_granularity_for(int device_id,
                                         HGmemAllocationHandleType ht) {
    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = ht;

    size_t granularity;
    HGCHECK(hgMemGetAllocationGranularity(
        &granularity, &prop, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    return granularity;
}

static inline size_t icn_granularity_max(int device_id) {
    size_t gran = icn_granularity_for(
        device_id, HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    if (icn_fabric_supported()) {
        gran = std::max(
            gran, icn_granularity_for(device_id, HG_MEM_HANDLE_TYPE_FABRIC));
    }
    return gran;
}

static inline HGmemAllocationHandleType icn_handle_type(bool use_fabric) {
    return use_fabric ? HG_MEM_HANDLE_TYPE_FABRIC
                      : HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
}

static inline std::tuple<size_t, size_t, int> icn_prepare(
    const std::vector<int64_t> &shape,
    at::ScalarType dtype,
    bool use_fabric
) {
    TORCH_CHECK(!shape.empty(), "Shape must be non-empty");

    const int device_id = at::accelerator::getDeviceIndex();

    size_t size = c10::elementSize(dtype);
    for (auto dim : shape) {
        TORCH_CHECK(dim > 0, "Size dimensions must be positive");
        size *= static_cast<size_t>(dim);
    }

    size_t granularity = icn_granularity_for(
        device_id, icn_handle_type(use_fabric));
    size_t allocated_size = (size + granularity - 1) / granularity * granularity;

    return {size, allocated_size, device_id};
}

static inline at::Tensor make_vmm_tensor(
    void *ptr,
    size_t nbytes,
    size_t allocated_size,
    int device_id,
    const std::vector<int64_t> &shape,
    at::ScalarType dtype
) {
    auto deleter = [device_id, ptr, allocated_size](void *p) {
        if (!p) return;
        c10::DeviceGuard guard(icn_device(device_id));
        at::accelerator::synchronizeDevice(device_id);
        hgMemUnmap(reinterpret_cast<HGdeviceptr>(ptr), allocated_size);
        hgMemAddressFree(reinterpret_cast<HGdeviceptr>(ptr), allocated_size);
    };
    return wrap_vmm_tensor(
        ptr, nbytes, shape, dtype, device_id, std::move(deleter));
}

static constexpr int64_t kFabricHandleBytes =
    static_cast<int64_t>(sizeof(HGmemFabricHandle::data));

// Failures during local setup must reach Python so peers can agree on the
// outcome before exchanging handles.
static inline void icn_check(HGresult result, const char *operation) {
    if (result != HGGC_SUCCESS) {
        const char *reason = nullptr;
        hgGetErrorString(result, &reason);
        TORCH_CHECK(false, operation, " failed: ", reason ? reason : "unknown HG error");
    }
}

// Export an allocation as a CPU tensor matching
// `use_fabric`: uint8[64] holding a HGmemFabricHandle, or int64[] (a scalar
// tensor) holding a POSIX fd.
static inline at::Tensor icn_export_shareable(
    HGmemGenericAllocationHandle handle, bool use_fabric
) {
    if (use_fabric) {
        HGmemFabricHandle fabric = {};
        icn_check(hgMemExportToShareableHandle(
            &fabric, handle, HG_MEM_HANDLE_TYPE_FABRIC, 0), "Export ICN fabric handle");
        auto out = at::empty({kFabricHandleBytes},
                             at::TensorOptions().dtype(at::kByte));
        std::memcpy(out.data_ptr(), fabric.data, sizeof(fabric.data));
        return out;
    }
    auto out = at::empty({}, at::TensorOptions().dtype(at::kLong));
    int fd = -1;
    icn_check(hgMemExportToShareableHandle(
        &fd, handle, HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0), "Export ICN file descriptor");
    TORCH_CHECK(fd >= 0, "hgMemExportToShareableHandle returned invalid fd");
    *out.data_ptr<int64_t>() = fd;
    return out;
}

// Re-export a caller-owned VMM mapping without taking ownership of its VA.
inline at::Tensor icn_export_tensor(const at::Tensor &backing, bool use_fabric) {
    TORCH_CHECK(backing.device() == icn_device(at::accelerator::getDeviceIndex())
                && backing.storage_offset() == 0 && backing.numel() > 0,
                "Expected the base of a local ICN allocation");
    // PyTorch storage can itself be a suballocation of a larger driver range.
    auto ptr = reinterpret_cast<HGdeviceptr>(backing.data_ptr());
    HGdeviceptr base;
    size_t bytes;
    icn_check(hgMemGetAddressRange(&base, &bytes, ptr), "Query allocator's ICN address range");
    TORCH_CHECK(ptr == base && bytes == backing.nbytes(),
                "allocator must return a complete ICN VMM allocation");
    HGmemGenericAllocationHandle handle;
    icn_check(hgMemRetainAllocationHandle(&handle, backing.data_ptr()),
              "Retain allocator's ICN VMM allocation");
    auto release = c10::make_scope_exit([&] { hgMemRelease(handle); });
    return icn_export_shareable(handle, use_fabric);
}

static inline void icn_check_handles(
    const at::Tensor &handles, int64_t world_size, bool use_fabric
) {
    TORCH_CHECK(handles.device().is_cpu() && handles.is_contiguous(),
        "shareable handles must be a contiguous CPU tensor, got device=",
        handles.device(), " contiguous=", handles.is_contiguous());
    if (use_fabric) {
        TORCH_CHECK(handles.scalar_type() == at::kByte && handles.dim() == 2
                    && handles.size(0) == world_size
                    && handles.size(1) == kFabricHandleBytes,
            "fabric handles must be uint8[", world_size, ", ",
            kFabricHandleBytes, "], got ", handles.scalar_type(), handles.sizes());
    } else {
        TORCH_CHECK(handles.scalar_type() == at::kLong
                    && handles.numel() == world_size,
            "fd handles must be int64 with ", world_size, " elements, got ",
            handles.scalar_type(), handles.sizes());
    }
}

// Import row `index` of a handle tensor already validated by icn_check_handles.
static inline HGmemGenericAllocationHandle icn_import_shareable(
    const at::Tensor &handles, int64_t index, bool use_fabric
) {
    HGmemGenericAllocationHandle handle;
    if (use_fabric) {
        HGmemFabricHandle fabric = {};
        std::memcpy(fabric.data,
                    handles.const_data_ptr<uint8_t>() + index * kFabricHandleBytes,
                    sizeof(fabric.data));
        icn_check(hgMemImportFromShareableHandle(
            &handle, &fabric, HG_MEM_HANDLE_TYPE_FABRIC), "Import ICN fabric handle");
    } else {
        int64_t fd = handles.const_data_ptr<int64_t>()[index];
        TORCH_CHECK(fd >= 0, "invalid fd ", fd, " at index ", index);
        icn_check(hgMemImportFromShareableHandle(
            &handle, reinterpret_cast<void *>(static_cast<intptr_t>(fd)),
            HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "Import ICN file descriptor");
    }
    return handle;
}

// Returns (keepalive VA tensor, shareable handle, owned mem handle as int64).
// The caller must release the owned handle after all required mappings exist;
// the physical allocation then remains alive through those mappings.
// The shareable handle is what peers import: an int64 scalar tensor holding an
// fd the caller must close once all peers have imported it, or a uint8[64]
// fabric handle that needs no cleanup.
inline std::tuple<at::Tensor, at::Tensor, int64_t> icn_dist_alloc(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    bool use_fabric
) {
    auto [nbytes, allocated_size, device_id] =
        icn_prepare(chunk_shape, dtype, use_fabric);

    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = icn_handle_type(use_fabric);

    HGmemGenericAllocationHandle mem_handle;
    icn_check(hgMemCreate(&mem_handle, allocated_size, &prop, 0), "Allocate ICN memory");
    auto release = c10::make_scope_exit([&] { hgMemRelease(mem_handle); });

    HGdeviceptr dptr;
    icn_check(hgMemAddressReserve(&dptr, allocated_size, 0, 0, 0), "Reserve ICN address");
    auto free_va = c10::make_scope_exit([dptr, bytes = allocated_size] { hgMemAddressFree(dptr, bytes); });
    icn_check(hgMemMap(dptr, allocated_size, 0, mem_handle, 0), "Map local ICN memory");
    auto keepalive = make_vmm_tensor(
        reinterpret_cast<void *>(dptr), nbytes, allocated_size,
        device_id, chunk_shape, dtype);
    free_va.release();

    HGmemAccessDesc access_desc = {};
    access_desc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = device_id;
    access_desc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    icn_check(hgMemSetAccess(dptr, allocated_size, &access_desc, 1), "Set local ICN access");

    // Export for other processes to import. The caller releases mem_handle
    // after every required mapping has been established.
    auto shareable = icn_export_shareable(mem_handle, use_fabric);
    release.release();
    return {std::move(keepalive), std::move(shareable),
            static_cast<int64_t>(mem_handle)};
}

// Release the owned mem handle returned by icn_dist_alloc (the physical memory
// stays alive via the existing maps).
static inline void icn_release_mem_handle(int64_t mem_handle_u64) {
    HGCHECK(hgMemRelease(static_cast<HGmemGenericAllocationHandle>(mem_handle_u64)));
}

/**
 * Map all chunk handles into a contiguous VA region.
 * Grant read/write access to every chunk so dispatch can write to remote
 * ranks' regions.
 *
 * `shareables` are the handles exported by each rank via icn_dist_alloc and
 * routed to this process by the caller: POSIX fds (already valid here, the
 * caller may close them once imported) or 64-byte fabric blobs.
 */
inline at::Tensor icn_dist_map(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    const at::Tensor &shareables,
    int64_t local_rank,
    int64_t world_size,
    bool use_fabric
) {
    icn_check_handles(shareables, world_size, use_fabric);

    auto [chunk_nbytes, chunk_allocated_size, device_id] =
        icn_prepare(chunk_shape, dtype, use_fabric);

    TORCH_CHECK(chunk_allocated_size == chunk_nbytes,
        "Chunk byte size (", chunk_nbytes, ") must be aligned to VMM granularity (",
        chunk_allocated_size, "). Adjust chunk dimensions so that the total bytes "
        "are a multiple of the allocation granularity.");

    size_t total_allocated_size = chunk_allocated_size * world_size;

    HGdeviceptr dptr;
    icn_check(hgMemAddressReserve(&dptr, total_allocated_size, 0, 0, 0), "Reserve ICN peer addresses");
    size_t mapped_bytes = 0;
    auto rollback = c10::make_scope_exit([&, chunk = chunk_allocated_size] {
        for (size_t off = 0; off < mapped_bytes; off += chunk) {
            hgMemUnmap(dptr + off, chunk);
        }
        hgMemAddressFree(dptr, total_allocated_size);
    });

    for (int64_t i = 0; i < world_size; i++) {
        HGmemGenericAllocationHandle mem_handle =
            icn_import_shareable(shareables, i, use_fabric);
        auto release = c10::make_scope_exit([&] { hgMemRelease(mem_handle); });

        HGdeviceptr chunk_va = dptr + i * chunk_allocated_size;
        icn_check(hgMemMap(chunk_va, chunk_allocated_size, 0, mem_handle, 0), "Map ICN peer memory");
        mapped_bytes += chunk_allocated_size;

        // All chunks get RW access for dispatch writes
        HGmemAccessDesc access = {};
        access.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id;
        access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
        icn_check(hgMemSetAccess(chunk_va, chunk_allocated_size, &access, 1), "Set ICN peer access");
    }

    std::vector<int64_t> full_shape = chunk_shape;
    full_shape[0] *= world_size;

    int ws = world_size;
    size_t cas = chunk_allocated_size;
    size_t tas = total_allocated_size;
    auto deleter = [device_id, dptr, cas, ws, tas](void *p) {
        if (!p) return;
        c10::DeviceGuard guard(icn_device(device_id));
        at::accelerator::synchronizeDevice(device_id);
        for (int i = 0; i < ws; i++) {
            hgMemUnmap(dptr + i * cas, cas);
        }
        hgMemAddressFree(dptr, tas);
    };

    auto mapped = wrap_vmm_tensor(
        reinterpret_cast<void *>(dptr), chunk_nbytes * world_size,
        full_shape, dtype, device_id, std::move(deleter));
    rollback.release();
    return mapped;
}

/**
 * Map variable-sized peer allocations as one byte-dense prefix, followed by
 * a local allocation. This is a generic VMM composition primitive; tensor
 * layout and ownership remain the caller's responsibility.
 */
inline at::Tensor icn_dist_map_regions(
    const std::vector<int64_t> &full_shape,
    at::ScalarType dtype,
    const at::Tensor &shareables,
    const at::Tensor &owned_allocated_sizes,
    const at::Tensor &local_tail,
    int64_t owned_mapped_nbytes,
    int64_t tail_allocated_nbytes,
    int64_t local_rank,
    int64_t world_size,
    bool use_fabric
) {
    icn_check_handles(shareables, world_size, use_fabric);
    TORCH_CHECK(local_rank >= 0 && local_rank < world_size,
        "local_rank must be in [0, world_size), got local_rank=", local_rank,
        " world_size=", world_size);
    TORCH_CHECK(owned_allocated_sizes.device().is_cpu()
                && owned_allocated_sizes.is_contiguous()
                && owned_allocated_sizes.scalar_type() == at::kLong
                && owned_allocated_sizes.numel() == world_size,
        "owned_allocated_sizes must be contiguous CPU int64[", world_size,
        "], got device=", owned_allocated_sizes.device(), " dtype=",
        owned_allocated_sizes.scalar_type(), " shape=",
        owned_allocated_sizes.sizes());
    TORCH_CHECK(local_tail.is_contiguous(),
        "local_tail must be contiguous, got strides=", local_tail.strides());

    const int device_id = at::accelerator::getDeviceIndex();
    const size_t granularity = icn_granularity_for(
        device_id, icn_handle_type(use_fabric));
    TORCH_CHECK(owned_mapped_nbytes > 0
                && static_cast<size_t>(owned_mapped_nbytes) % granularity == 0,
        "owned_mapped_nbytes must be a positive multiple of VMM granularity ",
        granularity, ", got ", owned_mapped_nbytes);
    TORCH_CHECK(tail_allocated_nbytes > 0
                && static_cast<size_t>(tail_allocated_nbytes) % granularity == 0,
        "tail_allocated_nbytes must be a positive multiple of VMM granularity ",
        granularity, ", got ", tail_allocated_nbytes);

    std::vector<size_t> owned_sizes;
    owned_sizes.reserve(world_size);
    size_t owned_total = 0;
    const auto *size_data = owned_allocated_sizes.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < world_size; ++i) {
        TORCH_CHECK(size_data[i] > 0
                    && static_cast<size_t>(size_data[i]) % granularity == 0,
            "owned allocation size for rank ", i,
            " must be a positive multiple of ", granularity,
            ", got ", size_data[i]);
        owned_sizes.push_back(static_cast<size_t>(size_data[i]));
        owned_total += owned_sizes.back();
    }
    TORCH_CHECK(owned_total == static_cast<size_t>(owned_mapped_nbytes),
        "owned allocation sizes sum to ", owned_total,
        " bytes, expected owned_mapped_nbytes=", owned_mapped_nbytes);

    size_t full_nbytes = c10::elementSize(dtype);
    for (auto dim : full_shape) {
        TORCH_CHECK(dim > 0, "full_shape dimensions must be positive");
        full_nbytes *= static_cast<size_t>(dim);
    }
    const size_t tail_size = static_cast<size_t>(tail_allocated_nbytes);
    TORCH_CHECK(full_nbytes > owned_total
                && full_nbytes <= owned_total + tail_size,
        "full tensor byte size ", full_nbytes,
        " must fit in the mapped prefix+tail range (", owned_total + tail_size,
        " bytes)");
    TORCH_CHECK(static_cast<size_t>(local_tail.numel())
                    * local_tail.element_size() <= tail_size,
        "local_tail logical byte size exceeds tail_allocated_nbytes");
    const size_t total_allocated_size = owned_total + tail_size;

    HGdeviceptr dptr;
    icn_check(hgMemAddressReserve(&dptr, total_allocated_size, 0, 0, 0),
              "Reserve ICN region addresses");
    int64_t mapped_owned = 0;
    bool mapped_tail = false;
    auto rollback = c10::make_scope_exit([&] {
        size_t chunk_offset = 0;
        for (int64_t i = 0; i < mapped_owned; ++i) {
            hgMemUnmap(dptr + chunk_offset, owned_sizes[i]);
            chunk_offset += owned_sizes[i];
        }
        if (mapped_tail) {
            hgMemUnmap(dptr + owned_total, tail_size);
        }
        hgMemAddressFree(dptr, total_allocated_size);
    });

    size_t offset = 0;
    for (int64_t i = 0; i < world_size; ++i) {
        HGmemGenericAllocationHandle mem_handle =
            icn_import_shareable(shareables, i, use_fabric);
        auto release = c10::make_scope_exit([&] { hgMemRelease(mem_handle); });
        const HGdeviceptr chunk_va = dptr + offset;
        icn_check(hgMemMap(chunk_va, owned_sizes[i], 0, mem_handle, 0),
                  "Map ICN region memory");
        mapped_owned = i + 1;

        HGmemAccessDesc access = {};
        access.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id;
        access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
        icn_check(hgMemSetAccess(chunk_va, owned_sizes[i], &access, 1),
                  "Set ICN region access");
        offset += owned_sizes[i];
    }

    {
        HGmemGenericAllocationHandle pool_handle;
        icn_check(hgMemRetainAllocationHandle(
            &pool_handle, reinterpret_cast<void *>(local_tail.data_ptr())),
            "Retain local tail ICN memory");
        auto release = c10::make_scope_exit([&] { hgMemRelease(pool_handle); });
        const HGdeviceptr pool_va = dptr + owned_total;
        icn_check(hgMemMap(pool_va, tail_size, 0, pool_handle, 0),
                  "Map local tail ICN memory");
        mapped_tail = true;
        HGmemAccessDesc pool_access = {};
        pool_access.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        pool_access.location.id = device_id;
        pool_access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
        icn_check(hgMemSetAccess(pool_va, tail_size, &pool_access, 1),
                  "Set local tail ICN access");
    }

    const int ws = static_cast<int>(world_size);
    auto deleter = [device_id, dptr, owned_sizes,
                    owned_total, tail_size,
                    total_allocated_size, ws](void *p) {
        if (!p) return;
        c10::DeviceGuard guard(icn_device(device_id));
        at::accelerator::synchronizeDevice(device_id);
        size_t chunk_offset = 0;
        for (int i = 0; i < ws; ++i) {
            hgMemUnmap(dptr + chunk_offset, owned_sizes[i]);
            chunk_offset += owned_sizes[i];
        }
        hgMemUnmap(dptr + owned_total, tail_size);
        hgMemAddressFree(dptr, total_allocated_size);
    };

    auto mapped = wrap_vmm_tensor(
        reinterpret_cast<void *>(dptr), full_nbytes, full_shape, dtype,
        device_id, std::move(deleter));
    rollback.release();
    return mapped;
}
