#pragma once

#include <hggc_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace moonep::jit {

inline void check_runtime(hggcError_t status, const char* api) {
    if (status != hggcSuccess)
        throw std::runtime_error(std::string(api) + " failed: " + hggcGetErrorString(status));
}

inline void require_warmup_outside_capture(uintptr_t stream, const std::string& name) {
    hggcStreamCaptureStatus status;
    check_runtime(hggcStreamIsCapturing(reinterpret_cast<hggcStream_t>(stream), &status),
                  "hggcStreamIsCapturing");
    if (status != hggcStreamCaptureStatusNone)
        throw std::runtime_error("MoonEP JIT kernel " + name + " must be warmed up before graph capture");
}

inline std::string arch_flag(int device) {
    hggcDeviceProp prop{};
    check_runtime(hggcGetDeviceProperties(&prop, device), "hggcGetDeviceProperties");
    if (prop.major == 8 && prop.minor == 0) return "-arch=ppu_10";
    if (prop.major == 8 && prop.minor == 9) return "-arch=ppu_15";
    throw std::runtime_error("Unsupported PPU architecture " + std::to_string(prop.major) + "." +
                             std::to_string(prop.minor));
}

}  // namespace moonep::jit
