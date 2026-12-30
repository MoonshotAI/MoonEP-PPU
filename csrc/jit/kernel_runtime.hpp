#pragma once

#include <cstdint>
#include <filesystem>

#include "handle.hpp"

namespace moonep::jit {

// Function attributes belong to the module. Keep a separate, immutable handle
// per device and launch configuration, including the dispatch mask.
class KernelRuntime {
    HGmodule module_ = nullptr;
    HGfunction function_ = nullptr;
    HGlaunchConfigAD config_{};
    HGlaunchAttributeAD attributes_[2]{};

public:
    KernelRuntime(const std::filesystem::path& binary, const std::string& entry,
                  int device, const LaunchConfig& cfg) {
        const auto [blocks, threads, smem, bpm, cooperative, unconstrained, dispatch_mask] = cfg;
        if (!blocks || !threads || bpm > 8 || (!unconstrained && !bpm))
            throw std::invalid_argument("Invalid PPU launch shape");
        check_driver(hgModuleLoad(&module_, binary.c_str()), "hgModuleLoad");
        try {
            check_driver(hgModuleGetFunction(&function_, module_, entry.c_str()), "hgModuleGetFunction");
            int mask = dispatch_mask;
            if (!unconstrained && !mask) {
                // Keep the single-CTA rank signal on the communication SMs too.
                const unsigned sms = blocks == 1 ? 8 : blocks / bpm;
                if (sms && sms % 8 == 0 && sms <= 32) mask = communication_mask(device, sms);
            }
            if (mask)
                check_driver(hgFuncSetAttribute(function_, HG_FUNC_ATTRIBUTE_DISPATCH_MASK, mask),
                             "hgFuncSetAttribute(DISPATCH_MASK)");
            if (smem)
                check_driver(hgFuncSetAttribute(function_, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                smem), "hgFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
        } catch (...) {
            hgModuleUnload(module_);
            throw;
        }
        // SYMM can report gridDim.x == blocks/2 on the first die, breaking
        // grid barriers and grid-stride loops. Use the function mask instead.
        unsigned num_attrs = 0;
        if (bpm) {
            auto& attr = attributes_[num_attrs++];
            attr.id = HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE;
            attr.value.schedPreference = {bpm, 1, 1, HGAD_SCHED_PREFER_NONE};
        }
        if (cooperative) {
            auto& attr = attributes_[num_attrs++];
            attr.id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
        }
        config_ = {blocks, 1, 1, threads, 1, 1, smem, nullptr,
                   num_attrs ? attributes_ : nullptr, num_attrs};
    }

    KernelRuntime(const KernelRuntime&) = delete;
    KernelRuntime& operator=(const KernelRuntime&) = delete;
    ~KernelRuntime() { hgModuleUnload(module_); }

    void launch(uintptr_t stream, void** args) const {
        auto config = config_;
        config.hStream = reinterpret_cast<HGstream>(stream);
        check_driver(hgLaunchKernelExAD(&config, function_, args, nullptr), "hgLaunchKernelExAD");
    }
};

}  // namespace moonep::jit
