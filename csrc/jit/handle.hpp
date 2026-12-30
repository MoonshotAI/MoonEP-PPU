#pragma once

#include <hggc.h>
#include <hggc_ad.h>

#include <stdexcept>
#include <string>
#include <tuple>

namespace moonep::jit {

inline void check_driver(HGresult status, const char* api) {
    if (status == HGGC_SUCCESS) return;
    const char* message = nullptr;
    hgGetErrorString(status, &message);
    throw std::runtime_error(std::string(api) + " failed (" + std::to_string(status) + "): " +
                             (message ? message : "unknown error"));
}

struct LaunchConfig {
    unsigned blocks, threads, smem, bpm;
    bool cooperative, unconstrained;
    int dispatch_mask = 0;

    auto key() const {
        return std::make_tuple(blocks, threads, smem, bpm, cooperative, unconstrained, dispatch_mask);
    }
};

// The ICN dispatch mask must exclude partial CEs with disabled SMs.
// Each die owns five CE bits in a separate byte. On the 8-SM path, select
// two SMs in each of two complete CEs per die to share less L1.5 bandwidth.
inline int communication_mask(int device, unsigned sms) {
    HGdevice dev;
    check_driver(hgDeviceGet(&dev, device), "hgDeviceGet");
    int ce_mask;
    check_driver(hgDeviceGetAttribute(&ce_mask, HG_DEVICE_ATTRIBUTE_ICN_DISPATCH_MASK, dev),
                 "hgDeviceGetAttribute(ICN_DISPATCH_MASK)");
    const unsigned ces_per_die = sms == 8 ? 2 : sms / 8;
    // Bits 31..28 select the same SM positions in every selected CE.
    unsigned mask = sms == 8 ? 0x50000000u : 0xf0000000u;
    for (unsigned die : {0u, 8u}) {
        unsigned available = ce_mask & (0x1fu << die);
        for (unsigned i = 0; i < ces_per_die; ++i) {
            if (!available) throw std::runtime_error("Not enough full ICN CEs for MoonEP kernel");
            mask |= available & -available;
            available &= available - 1;
        }
    }
    return static_cast<int>(mask);
}

}  // namespace moonep::jit
