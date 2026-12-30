#include <torch/extension.h>
#include <ATen/DeviceAccelerator.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common/grad_reduce.cuh"
#include "common/ppu_shared_buffer.hpp"
#include "impls/oki_prefetch.hpp"
#include "jit/compiler.hpp"

namespace {
namespace jit = moonep::jit;

const jit::KernelRuntime& specialize(int device, uintptr_t stream,
                                     const std::string& header, const std::string& name,
                                     const std::vector<int64_t>& params,
                                     const jit::LaunchConfig& config) {
    pybind11::gil_scoped_release release;
    return jit::get_kernel(device, stream, header, name, params, config);
}

void jit_launch(const std::string& header, const std::string& name,
                const std::vector<int64_t>& params, const pybind11::tuple& args,
                int device, uintptr_t stream, unsigned blocks, unsigned threads,
                unsigned smem, unsigned bpm, bool cooperative, bool unconstrained) {
    // Multiple CTAs require full CEs. Respect irregular constrained SM
    // budgets by launching a single CTA per SM.
    if (!unconstrained && bpm > 1 && blocks % (8ULL * bpm)) {
        blocks /= bpm;
        bpm = 1;
    }
    const auto& kernel = specialize(device, stream, header, name, params,
                                   {blocks, threads, smem, bpm, cooperative, unconstrained});

    // Driver copies the parameter's declared size from each pointer. On
    // little-endian PPU hosts one 64-bit slot fits a pointer, i32 or i64.
    constexpr size_t max_args = 64;
    std::array<uint64_t, max_args> slots;
    std::array<void*, max_args> pointers;
    TORCH_CHECK(args.size() <= max_args, "too many PPU kernel arguments");
    for (size_t i = 0; i < args.size(); ++i) {
        auto arg = args[i];
        if (arg.is_none()) {
            slots[i] = 0;
        } else if (PyLong_Check(arg.ptr())) {
            slots[i] = arg.cast<int64_t>();
        } else {
            const auto tensor = arg.cast<at::Tensor>();
            TORCH_CHECK(tensor.get_device() == device, "MoonEP kernel argument ", i,
                        " must be on device ", device, ", got ", tensor.device());
            slots[i] = reinterpret_cast<uintptr_t>(tensor.data_ptr());
        }
        pointers[i] = &slots[i];
    }

    kernel.launch(stream, pointers.data());
}

/**
 * Return the VMM allocation granularity in bytes for the current device.
 */
int64_t get_vmm_granularity() {
    const int device_id = at::accelerator::getDeviceIndex();
    return static_cast<int64_t>(icn_granularity_max(device_id));
}

void oki_prefetch_launch(
    int device_id,
    uintptr_t stream,
    int world_size,
    int slots,
    int rank,
    int local_count,
    const std::vector<at::Tensor>& sources,
    const std::vector<at::Tensor>& pools,
    const std::vector<int64_t>& dst_rank_strides_bytes,
    const std::vector<int64_t>& row_bytes,
    const at::Tensor& plan,
    const at::Tensor& meta_buf,
    int64_t meta_stride_int32,
    int barrier_off_int32,
    bool first_batch,
    bool last_batch,
    uint64_t queue_handle,
    const std::optional<at::Tensor>& two_stage,
    int sb_flag_off_int32,
    int sb_flag_slots_int32) {
    TORCH_CHECK(queue_handle != 0, "oki_prefetch_launch: a live queue_handle is required");
    TORCH_CHECK(world_size >= 1 && world_size <= moonep::oki::kMaxWorldSize,
                "oki_prefetch_launch: world_size must be in [1, ", moonep::oki::kMaxWorldSize,
                "], got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size,
                "oki_prefetch_launch: rank ", rank, " out of range for world_size ", world_size);
    TORCH_CHECK(slots > 0 && local_count >= 0 && local_count <= slots,
                "oki_prefetch_launch: invalid slots=", slots, " local_count=", local_count);
    const int num_projs = static_cast<int>(sources.size());
    TORCH_CHECK(num_projs > 0 && num_projs <= moonep::oki::kMaxProjections,
                "oki_prefetch_launch: expected 1..", moonep::oki::kMaxProjections,
                " projections, got ", num_projs);
    TORCH_CHECK(static_cast<int>(pools.size()) == num_projs &&
                static_cast<int>(dst_rank_strides_bytes.size()) == num_projs &&
                static_cast<int>(row_bytes.size()) == num_projs,
                "oki_prefetch_launch: mismatched projection metadata lengths");
    TORCH_CHECK(plan.get_device() == device_id && plan.scalar_type() == at::kInt &&
                plan.is_contiguous() && plan.numel() == static_cast<int64_t>(world_size) * slots,
                "oki_prefetch_launch: plan must be contiguous int32 [world_size * slots] on device ", device_id);
    TORCH_CHECK(meta_buf.get_device() == device_id && meta_buf.scalar_type() == at::kInt &&
                meta_buf.is_contiguous() &&
                meta_stride_int32 >= moonep::oki::kFenceReserveInt32 &&
                meta_stride_int32 <= meta_buf.numel() / world_size,
                "oki_prefetch_launch: expected a contiguous int32 meta_buf on device ", device_id,
                " covering every rank's fence reserve");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(meta_buf.data_ptr()) % 128 == 0 && meta_stride_int32 % 32 == 0,
                "oki_prefetch_launch: meta_buf and its rank stride must be 128-byte aligned");
    TORCH_CHECK(barrier_off_int32 >= 0 && static_cast<int64_t>(barrier_off_int32) + 3 <=
                meta_stride_int32 - moonep::oki::kFenceReserveInt32,
                "oki_prefetch_launch: barrier_off_int32 overlaps OKI fence reserve or is out of bounds");

    const int* two_stage_ptr = nullptr;
    if (two_stage.has_value()) {
        const auto& ts = *two_stage;
        TORCH_CHECK(ts.get_device() == device_id && ts.scalar_type() == at::kInt &&
                    ts.is_contiguous() && ts.numel() == static_cast<int64_t>(world_size) * slots,
                    "oki_prefetch_launch: two_stage must be contiguous int32 [world_size * slots] on device ", device_id);
        TORCH_CHECK(sb_flag_off_int32 >= 0 && sb_flag_slots_int32 > 0 &&
                    (sb_flag_off_int32 % 32) == 0 &&
                    static_cast<int64_t>(sb_flag_off_int32) + sb_flag_slots_int32 <=
                        meta_stride_int32 - moonep::oki::kFenceReserveInt32 &&
                    (static_cast<int64_t>(barrier_off_int32) + 3 <= sb_flag_off_int32 ||
                     static_cast<int64_t>(sb_flag_off_int32) + sb_flag_slots_int32 <= barrier_off_int32),
                    "oki_prefetch_launch: sb_flag region must be 128-byte aligned, disjoint from barrier, and fit before OKI fence reserve");
        two_stage_ptr = static_cast<const int*>(ts.data_ptr());
    }

    moonep::oki::KernelArgs args{};
    args.plan = static_cast<const int*>(plan.data_ptr());
    args.two_stage = two_stage_ptr;
    args.meta_buf = static_cast<int*>(meta_buf.data_ptr());
    args.meta_stride_int32 = meta_stride_int32;
    args.barrier_off_int32 = barrier_off_int32;
    args.sb_flag_off_int32 = sb_flag_off_int32;
    args.sb_flag_slots_int32 = sb_flag_slots_int32;
    args.world_size = world_size;
    args.slots = slots;
    args.rank = rank;
    args.local_count = local_count;
    args.num_projs = num_projs;
    args.first_batch = first_batch;
    args.last_batch = last_batch;
    for (int i = 0; i < num_projs; ++i) {
        TORCH_CHECK(sources[i].get_device() == device_id && pools[i].get_device() == device_id,
                    "oki_prefetch_launch: projection ", i, " must reside on device ", device_id);
        TORCH_CHECK(row_bytes[i] > 0 && (row_bytes[i] % 128) == 0,
                    "oki_prefetch_launch: projection ", i,
                    " row_bytes must be a positive multiple of 128, got ", row_bytes[i]);
        const uint64_t src_ptr = reinterpret_cast<uint64_t>(sources[i].data_ptr());
        const uint64_t dst_ptr = reinterpret_cast<uint64_t>(pools[i].data_ptr());
        TORCH_CHECK((src_ptr % 128) == 0 && (dst_ptr % 128) == 0,
                    "oki_prefetch_launch: projection ", i,
                    " source and pool pointers must be 128-byte aligned");
        TORCH_CHECK(dst_rank_strides_bytes[i] >= 0 &&
                    (world_size == 1 || (dst_rank_strides_bytes[i] > 0 && (dst_rank_strides_bytes[i] % 128) == 0)),
                    "oki_prefetch_launch: projection ", i,
                    " dst_rank_stride_bytes must be a positive multiple of 128 for world_size > 1, got ",
                    dst_rank_strides_bytes[i]);
        args.projs[i] = {src_ptr, dst_ptr, dst_rank_strides_bytes[i], row_bytes[i]};
    }
    moonep::oki::launch_oki_prefetch(device_id, stream, args, queue_handle);
}

}  // namespace

PYBIND11_MODULE(_C, m) {
    m.def("init_jit", &moonep::jit::init, pybind11::arg("include_dir"),
          pybind11::arg("extra_flags") = std::vector<std::string>{});
    m.def("jit_launch", &jit_launch,
          pybind11::arg("header"), pybind11::arg("name"), pybind11::arg("params"),
          pybind11::arg("args"), pybind11::arg("device"), pybind11::arg("stream"),
          pybind11::arg("blocks"), pybind11::arg("threads"), pybind11::arg("smem"),
          pybind11::arg("bpm"), pybind11::arg("cooperative"), pybind11::arg("unconstrained"));
    m.attr("FABRIC_HANDLE_BYTES") = kFabricHandleBytes;
    m.def("icn_export_tensor", &icn_export_tensor,
          pybind11::arg("backing"), pybind11::arg("use_fabric"),
          "Export a local VMM allocation. The caller owns any returned fd.");
    m.def("icn_dist_alloc", &icn_dist_alloc,
          pybind11::arg("shape"), pybind11::arg("dtype"),
          pybind11::arg("use_fabric") = false,
          "Allocate a local chunk and export it for sharing, as a POSIX fd "
          "(same node) or a 64-byte fabric handle (ICN).");
    m.def("icn_dist_map", &icn_dist_map,
          pybind11::arg("chunk_shape"), pybind11::arg("dtype"),
          pybind11::arg("shareables"), pybind11::arg("local_rank"),
          pybind11::arg("world_size"), pybind11::arg("use_fabric") = false,
          "Map all ranks' chunks into a contiguous VA region (all RW).");
    m.def("icn_dist_map_regions", &icn_dist_map_regions,
          pybind11::arg("full_shape"), pybind11::arg("dtype"),
          pybind11::arg("shareables"),
          pybind11::arg("owned_allocated_sizes"),
          pybind11::arg("local_tail"),
          pybind11::arg("owned_mapped_nbytes"),
          pybind11::arg("tail_allocated_nbytes"),
          pybind11::arg("local_rank"), pybind11::arg("world_size"),
          pybind11::arg("use_fabric") = false,
          "Map variable-sized peer regions and a local tail as one tensor.");
    m.def("icn_fabric_supported", &icn_fabric_supported,
          "Whether the current device can export/import fabric handles.");
    m.def("get_vmm_granularity", &get_vmm_granularity,
          "Return VMM allocation granularity in bytes.");
    m.def("icn_release_mem_handle", &icn_release_mem_handle,
          pybind11::arg("mem_handle"),
          "Release an owned mem handle returned by icn_dist_alloc.");
    m.attr("GRAD_REDUCE_SCHED_WORDS") = moonep::expert_transfer::kSbSchedWords;
    m.attr("OKI_FENCE_RESERVE_INT32") = moonep::oki::kFenceReserveInt32;
    m.attr("OKI_MAX_WORLD_SIZE") = moonep::oki::kMaxWorldSize;
    m.attr("OKI_MAX_PROJECTIONS") = moonep::oki::kMaxProjections;
    m.attr("OKI_QP_DEPTH") = LT_OKI_QP_DEPTH;
    m.attr("OKI_SMALL_PROJ_BYTES") = moonep::oki::kSmallProjBytes;
    m.attr("OKI_SB_MAX_EXPERTS") = moonep::oki::kSbMaxExperts;
    m.attr("OKI_SB_MAX_TASKS") = moonep::oki::kSbMaxTasks;
    m.def("oki_sb_min_saved_bytes", &moonep::oki::sb_min_saved_bytes,
          pybind11::arg("world_size"), pybind11::arg("num_projs"));
    m.def("oki_prefetch_create_queues", &moonep::oki::create_queues,
          pybind11::arg("device_id"),
          "Create an independent per-Buffer set of OKI ICN DMA QPs on device_id.");
    m.def("oki_prefetch_destroy_queues", &moonep::oki::destroy_queues,
          pybind11::arg("handle"),
          "Destroy an OKI ICN DMA QP set created by oki_prefetch_create_queues.");
    m.def("oki_prefetch_launch", &oki_prefetch_launch,
          pybind11::arg("device_id"),
          pybind11::arg("stream"),
          pybind11::arg("world_size"),
          pybind11::arg("slots"),
          pybind11::arg("rank"),
          pybind11::arg("local_count"),
          pybind11::arg("sources"),
          pybind11::arg("pools"),
          pybind11::arg("dst_rank_strides_bytes"),
          pybind11::arg("row_bytes"),
          pybind11::arg("plan"),
          pybind11::arg("meta_buf"),
          pybind11::arg("meta_stride_int32"),
          pybind11::arg("barrier_off_int32"),
          pybind11::arg("first_batch"),
          pybind11::arg("last_batch"),
          pybind11::arg("queue_handle"),
          pybind11::arg("two_stage") = std::nullopt,
          pybind11::arg("sb_flag_off_int32") = 0,
          pybind11::arg("sb_flag_slots_int32") = 0,
          "Launch OKI ICN DMA expert prefetch kernel.");
}
