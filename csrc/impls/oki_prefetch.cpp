#include "oki_prefetch.hpp"
#include "../jit/compiler.hpp"

#include <hggc.h>
#include <pybind11/pybind11.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace moonep::oki {

namespace {

struct OkiQueueSet {
    int device_id = -1;
    ltOkiDevice_t oki_dev = nullptr; // borrowed from process-global DeviceState
    int num_qps = 0;
    ltOkiQP_t host_qps[kMaxQPs]{};
    ltOkiQP_t* dev_qps = nullptr;
    uint64_t* dev_seqs = nullptr;
};

struct DeviceState {
    ltOkiDevice_t oki_dev = nullptr;
    int cu_mask = 0;
};

static constexpr int kMaxDevices = 16;
std::mutex g_oki_mu;
DeviceState g_devices[kMaxDevices];
std::unordered_set<uint64_t> g_live_queue_handles;

class DeviceGuard {
    int previous_ = -1;

public:
    explicit DeviceGuard(int device) {
        int current;
        jit::check_runtime(hggcGetDevice(&current), "hggcGetDevice");
        if (current != device) {
            jit::check_runtime(hggcSetDevice(device), "hggcSetDevice");
            previous_ = current;
        }
    }

    ~DeviceGuard() {
        if (previous_ >= 0) (void)hggcSetDevice(previous_);
    }
};

inline void check_oki(ltOkiStatus_t st, const char* what) {
    if (st != LT_OKI_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with status " + std::to_string(int(st)));
    }
}

int single_cu_mask(int device_id) {
    HGdevice dev;
    jit::check_driver(hgDeviceGet(&dev, device_id), "hgDeviceGet");
    int ce_mask = 0;
    jit::check_driver(hgDeviceGetAttribute(&ce_mask, HG_DEVICE_ATTRIBUTE_ICN_DISPATCH_MASK, dev),
                      "hgDeviceGetAttribute(ICN_DISPATCH_MASK)");
    unsigned avail = static_cast<unsigned>(ce_mask) & 0x1fu;
    if (!avail) avail = static_cast<unsigned>(ce_mask) & 0x1f00u;
    if (!avail) return 0;
    unsigned ce_bit = avail & (~avail + 1u);
    return static_cast<int>((1u << 28) | ce_bit);
}

std::filesystem::path oki_archive(const std::filesystem::path& sdk) {
    for (const auto* dir : {"targets/x86_64-linux/lib", "lib", "lib64"}) {
        auto archive = sdk / dir / "liblt_oki_device_simt.a";
        if (std::filesystem::is_regular_file(archive)) return archive;
    }
    throw std::runtime_error("oki_prefetch: cannot find liblt_oki_device_simt.a under " + sdk.string());
}

const jit::KernelRuntime& prefetch_kernel(int device_id, uintptr_t stream) {
    // Compile before borrowing a per-Buffer queue handle. Other Python
    // threads may run while we wait on HGCC or another rank's file lock.
    const jit::LaunchConfig config{1, kThreads, 0, 0, false, true, g_devices[device_id].cu_mask};
    pybind11::gil_scoped_release release;
    const auto& sdk = jit::sdk_root();
    static const jit::CompileOptions options{
        {"-rdc=true", "-Xllvm", "-ppu-simt-branch=true", "-I" + (sdk / "include").string()},
        oki_archive(sdk),
        {sdk / "include/lt_oki.h", sdk / "include/lt_oki_device.cuh"}};
    return jit::get_kernel(device_id, stream, "oki_prefetch", "oki_prefetch_kernel", {}, config, options);
}

void destroy_queue_set_locked(OkiQueueSet* qs) {
    if (qs == nullptr) return;
    int prev_dev = -1;
    const bool have_prev = (hggcGetDevice(&prev_dev) == hggcSuccess);
    if (!have_prev || prev_dev != qs->device_id) {
        (void)hggcSetDevice(qs->device_id);
    }
    if (qs->dev_seqs != nullptr) {
        (void)hggcFree(qs->dev_seqs);
        qs->dev_seqs = nullptr;
    }
    if (qs->dev_qps != nullptr) {
        (void)hggcFree(qs->dev_qps);
        qs->dev_qps = nullptr;
    }
    // Clear any benign OKI teardown error flag after each ltOkiDestroyQP.
    for (int q = qs->num_qps - 1; q >= 0; --q) {
        (void)ltOkiDestroyQP(qs->oki_dev, qs->host_qps[q]);
        (void)hggcGetLastError();
    }
    qs->num_qps = 0;
    if (have_prev && prev_dev != qs->device_id) {
        (void)hggcSetDevice(prev_dev);
    }
    delete qs;
}

DeviceState& get_or_init_device_locked(int device_id) {
    if (device_id < 0 || device_id >= kMaxDevices) {
        throw std::runtime_error("oki_prefetch: invalid device_id " + std::to_string(device_id));
    }
    DeviceState& dev = g_devices[device_id];
    if (dev.oki_dev) return dev;

    dev.cu_mask = single_cu_mask(device_id);
    ltOkiDevice_t handle = nullptr;
    check_oki(ltOkiOpenDevice(&handle, device_id), "ltOkiOpenDevice");
    dev.oki_dev = handle;
    return dev;
}

OkiQueueSet* allocate_queue_set_locked(int device_id) {
    const DeviceGuard guard(device_id);
    DeviceState& dev = get_or_init_device_locked(device_id);
    auto qs = std::make_unique<OkiQueueSet>();
    qs->device_id = device_id;
    qs->oki_dev = dev.oki_dev;

    try {
        for (int q = 0; q < kMaxQPs; ++q) {
            check_oki(ltOkiCreateQP(&qs->host_qps[q], dev.oki_dev, true, ring_id(q), LT_OKI_QP_DEPTH),
                      "ltOkiCreateQP");
            qs->num_qps = q + 1;
        }
        jit::check_runtime(hggcMalloc(&qs->dev_qps, kMaxQPs * sizeof(ltOkiQP_t)), "hggcMalloc(dev_qps)");
        jit::check_runtime(hggcMalloc(&qs->dev_seqs, kMaxQPs * sizeof(uint64_t)), "hggcMalloc(dev_seqs)");
        jit::check_runtime(hggcMemcpy(qs->dev_qps, qs->host_qps, kMaxQPs * sizeof(ltOkiQP_t), hggcMemcpyHostToDevice),
                           "hggcMemcpy(dev_qps)");
        jit::check_runtime(hggcMemset(qs->dev_seqs, 0, kMaxQPs * sizeof(uint64_t)), "hggcMemset(dev_seqs)");
    } catch (...) {
        destroy_queue_set_locked(qs.release());
        throw;
    }
    return qs.release();
}

}  // namespace

uint64_t create_queues(int device_id) {
    std::lock_guard<std::mutex> lock(g_oki_mu);
    OkiQueueSet* qs = allocate_queue_set_locked(device_id);
    const uint64_t handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qs));
    try {
        g_live_queue_handles.insert(handle);
    } catch (...) {
        destroy_queue_set_locked(qs);
        throw;
    }
    return handle;
}

void destroy_queues(uint64_t handle) {
    if (handle == 0) return;
    std::lock_guard<std::mutex> lock(g_oki_mu);
    auto it = g_live_queue_handles.find(handle);
    if (it == g_live_queue_handles.end()) return;
    g_live_queue_handles.erase(it);
    auto* qs = reinterpret_cast<OkiQueueSet*>(static_cast<uintptr_t>(handle));
    destroy_queue_set_locked(qs);
}

void launch_oki_prefetch(int device_id, uintptr_t stream, KernelArgs& args, uint64_t queue_handle) {
    const DeviceGuard guard(device_id);
    if (device_id < 0 || device_id >= kMaxDevices)
        throw std::runtime_error("oki_prefetch: invalid device_id " + std::to_string(device_id));
    const auto& kernel = prefetch_kernel(device_id, stream);
    std::lock_guard<std::mutex> lock(g_oki_mu);
    if (!g_live_queue_handles.count(queue_handle))
        throw std::runtime_error("oki_prefetch: invalid or released queue_handle");
    const auto* qs = reinterpret_cast<const OkiQueueSet*>(static_cast<uintptr_t>(queue_handle));
    if (qs->device_id != device_id) {
        throw std::runtime_error(
            "oki_prefetch: queue_handle belongs to device " + std::to_string(qs->device_id) +
            ", cannot launch on device " + std::to_string(device_id));
    }

    args.qps = qs->dev_qps;
    args.seqs = qs->dev_seqs;
    void* kargs[] = {&args};
    kernel.launch(stream, kargs);
}

}  // namespace moonep::oki
