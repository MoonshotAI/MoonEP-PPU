// Host-only adapter for PPU SDK 2.2. Compile on demand for --pm, never in the wheel.
#include <hgpti.h>
#include <hgpti_pmsampling.h>
#include <hgpti_profiler_host.h>
#include <hgpti_profiler_target.h>
#include <hgpti_target.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "activity.hpp"

namespace py = pybind11;

// SDK 2.2 exports its Activity clock calibration from libhgpti, but does not
// export the hgTimestampCalibrate entry point declared by hggc_pti.h.
namespace hgpti {
bool HgtoolTimeStampCalibrate(unsigned, uint64_t*, uint64_t*) __attribute__((weak));
}

namespace {
void check(HGptiResult rc, const char* call) {
    if (rc == HGPTI_SUCCESS) return;
    const char* msg = nullptr;
    hgptiGetResultString(rc, &msg);
    throw std::runtime_error(std::string(call) + ": " + (msg ? msg : "unknown HGPTI error") +
                             " (" + std::to_string(rc) + ")");
}

#define CHECK(call) check((call), #call)
#define PARAM(type, name) HGpti_##type##_Params name{HGpti_##type##_Params_STRUCT_SIZE}

using Sample = std::tuple<uint64_t, uint64_t, std::vector<double>>;
constexpr std::array kinds{HGPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, HGPTI_ACTIVITY_KIND_MEMCPY,
                           HGPTI_ACTIVITY_KIND_MEMSET};

// HGPTI has one pair of Activity callbacks per process. Only one capture is
// active in a benchmark rank. Copy names before returning the SDK buffer.
bench::ActivityBuffer<HGPTI_SUCCESS> activities;

void request(uint8_t** buffer, size_t* size, size_t* count) {
    *size = 1 << 20;
    *count = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) *size = 0;
}

void complete(HGcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard guard(activities.lock);
    auto& batch = activities.pending;
    HGpti_Activity* row = nullptr;
    while (valid) {
        auto rc = hgptiActivityGetNextRecord(buffer, valid, &row);
        if (rc == HGPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (rc != HGPTI_SUCCESS) {
            batch.error = rc;
            break;
        }
        if (row->kind == HGPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || row->kind == HGPTI_ACTIVITY_KIND_KERNEL) {
            auto* k = reinterpret_cast<HGpti_ActivityKernel9*>(row);
            batch.records.emplace_back(uint64_t(k->start), uint64_t(k->end), k->name ? k->name : "kernel");
        } else if (row->kind == HGPTI_ACTIVITY_KIND_MEMCPY) {
            auto* c = reinterpret_cast<HGpti_ActivityMemcpy6*>(row);
            batch.records.emplace_back(uint64_t(c->start), uint64_t(c->end), "memcpy");
        } else if (row->kind == HGPTI_ACTIVITY_KIND_MEMSET) {
            auto* s = reinterpret_cast<HGpti_ActivityMemset4*>(row);
            batch.records.emplace_back(uint64_t(s->start), uint64_t(s->end), "memset");
        }
    }
    std::free(buffer);
}

auto flush_activities() {
    const auto flush = hgptiActivityFlushAll(0);
    auto batch = activities.take();
    check(flush, "hgptiActivityFlushAll");
    size_t dropped = 0;
    CHECK(hgptiActivityGetNumDroppedRecords(nullptr, 0, &dropped));
    if (dropped) throw std::runtime_error("HGPTI dropped Activity records");
    return batch;
}

// Activity uses host ns. PM timestamps are in device ns. This adapter
// expects 10 ns ticks from the calibration routine. Host preemption
// can delay one side of the reading. Keep the shortest round trip and
// check the offset again after the replay.
uint64_t clock_offset(unsigned device) {
    if (!hgpti::HgtoolTimeStampCalibrate)
        throw std::runtime_error("Missing HGPTI clock calibration. Check the PPU SDK 2.2 installation.");
    uint64_t shortest = UINT64_MAX, offset = 0;
    // On a busy host, several consecutive queries can stall. If none
    // completed in 8 us, allow a few more reads before judging the drift.
    for (int i = 0; i < 24 || (shortest > 8000 && i < 96); ++i) {
        uint64_t cpu = 0, gpu = 0, begin, end;
        CHECK(hgptiGetTimestamp(&begin));
        if (!hgpti::HgtoolTimeStampCalibrate(device, &cpu, &gpu) || !cpu || !gpu || cpu < gpu * 10)
            throw std::runtime_error("Cannot calibrate the HGPTI Activity and PM clocks");
        CHECK(hgptiGetTimestamp(&end));
        if (end - begin < shortest) {
            shortest = end - begin;
            offset = cpu - gpu * 10;
        }
    }
    return offset;
}

class Sampler {
    unsigned device = 0;
    bool initialized = false, running = false;
    size_t enabled = 0;
    HGpti_Profiler_Host_Object* host = nullptr;
    HGpti_PmSampling_Object* pm = nullptr;
    std::vector<uint8_t> availability, config, data;
    std::vector<std::string> metrics;
    std::vector<const char*> names;
    uint64_t before = 0;

public:
    size_t configure(unsigned ordinal, uint64_t cycles, std::vector<std::string> metric_names) {
        if (initialized || cycles == 0 || cycles > UINT32_MAX || metric_names.empty())
            throw std::invalid_argument("Expected one nonempty PM configuration per session");
        device = ordinal;
        metrics = std::move(metric_names);
        for (const auto& name : metrics) names.push_back(name.c_str());

        PARAM(Profiler_Initialize, init);
        CHECK(hgptiProfilerInitialize(&init));
        initialized = true;
        PARAM(Device_GetChipName, chip);
        chip.deviceIndex = device;
        CHECK(hgptiDeviceGetChipName(&chip));
        PARAM(PmSampling_GetCounterAvailability, avail);
        avail.deviceIndex = device;
        CHECK(hgptiPmSamplingGetCounterAvailability(&avail));
        availability.resize(avail.counterAvailabilityImageSize);
        avail.pCounterAvailabilityImage = availability.data();
        CHECK(hgptiPmSamplingGetCounterAvailability(&avail));

        PARAM(Profiler_Host_Initialize, h);
        h.pChipName = chip.pChipName;
        h.profilerType = HGPTI_PROFILER_TYPE_PM_SAMPLING;
        h.pCounterAvailabilityImage = availability.data();
        CHECK(hgptiProfilerHostInitialize(&h));
        host = h.pHostObject;
        PARAM(Profiler_Host_ConfigAddMetrics, add);
        add.pHostObject = host;
        add.ppMetricNames = names.data();
        add.numMetrics = names.size();
        CHECK(hgptiProfilerHostConfigAddMetrics(&add));
        PARAM(Profiler_Host_GetConfigImageSize, size);
        size.pHostObject = host;
        CHECK(hgptiProfilerHostGetConfigImageSize(&size));
        config.resize(size.configImageSize);
        PARAM(Profiler_Host_GetConfigImage, image);
        image.pHostObject = host;
        image.configImageSize = config.size();
        image.pConfigImage = config.data();
        CHECK(hgptiProfilerHostGetConfigImage(&image));
        PARAM(Profiler_Host_GetNumOfPasses, passes);
        passes.configImageSize = config.size();
        passes.pConfigImage = config.data();
        CHECK(hgptiProfilerHostGetNumOfPasses(&passes));
        if (passes.numOfPasses != 1)
            throw std::runtime_error("Selected metrics require " + std::to_string(passes.numOfPasses) +
                                     " HGPTI passes, expected one. Select fewer --metrics.");

        PARAM(PmSampling_Enable, enable);
        enable.deviceIndex = device;
        CHECK(hgptiPmSamplingEnable(&enable));
        pm = enable.pPmSamplingObject;
        PARAM(PmSampling_SetConfig, cfg);
        cfg.pPmSamplingObject = pm;
        cfg.configSize = config.size();
        cfg.pConfig = config.data();
        cfg.hardwareBufferSize = 64 << 20;
        // Use the system clock trigger to make the interval units explicit.
        cfg.samplingInterval = cycles;
        cfg.triggerMode = HGPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL;
        cfg.hwBufferAppendMode = HGPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
        CHECK(hgptiPmSamplingSetConfig(&cfg));

        PARAM(PmSampling_GetCounterDataSize, bytes);
        bytes.pPmSamplingObject = pm;
        bytes.pMetricNames = names.data();
        bytes.numMetrics = names.size();
        bytes.maxSamples = 65536;
        CHECK(hgptiPmSamplingGetCounterDataSize(&bytes));
        data.resize(bytes.counterDataSize);
        PARAM(PmSampling_CounterDataImage_Initialize, ci);
        ci.pPmSamplingObject = pm;
        ci.counterDataSize = data.size();
        ci.pCounterData = data.data();
        CHECK(hgptiPmSamplingCounterDataImageInitialize(&ci));

        static std::once_flag registered;
        std::call_once(registered, [] { CHECK(hgptiActivityRegisterCallbacks(request, complete)); });
        for (auto kind : kinds) {
            CHECK(hgptiActivityEnable(kind));
            ++enabled;
        }
        return passes.numOfPasses;
    }

    void start() {
        // Discard warmup records together with any error parsing that batch.
        flush_activities();
        before = clock_offset(device);
        PARAM(PmSampling_Start, start);
        start.pPmSamplingObject = pm;
        CHECK(hgptiPmSamplingStart(&start));
        running = true;
    }

    py::tuple stop() {
        PARAM(PmSampling_Stop, stop);
        stop.pPmSamplingObject = pm;
        CHECK(hgptiPmSamplingStop(&stop));
        running = false;
        const auto after = clock_offset(device);
        auto records = flush_activities().checked_records([](HGptiResult error) {
            check(error, "hgptiActivityGetNextRecord");
        });

        PARAM(PmSampling_DecodeData, decode);
        decode.pPmSamplingObject = pm;
        decode.pCounterDataImage = data.data();
        decode.counterDataImageSize = data.size();
        CHECK(hgptiPmSamplingDecodeData(&decode));
        if (decode.overflow || decode.decodeStopReason != HGPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS)
            throw std::runtime_error("Truncated HGPTI capture. Increase --pm-interval-ns.");

        PARAM(PmSampling_GetCounterDataInfo, info);
        info.pCounterDataImage = data.data();
        info.counterDataImageSize = data.size();
        CHECK(hgptiPmSamplingGetCounterDataInfo(&info));
        std::vector<Sample> samples;
        std::vector<double> values(names.size());
        PARAM(PmSampling_CounterData_GetSampleInfo, stamp);
        stamp.pPmSamplingObject = pm;
        stamp.pCounterDataImage = data.data();
        stamp.counterDataImageSize = data.size();
        PARAM(Profiler_Host_EvaluateToGpuValues, eval);
        eval.pHostObject = host;
        eval.pCounterDataImage = data.data();
        eval.counterDataImageSize = data.size();
        eval.ppMetricNames = names.data();
        eval.numMetrics = names.size();
        eval.pMetricValues = values.data();
        for (size_t i = 0; i < info.numCompletedSamples; ++i) {
            stamp.sampleIndex = eval.rangeIndex = i;
            CHECK(hgptiPmSamplingCounterDataGetSampleInfo(&stamp));
            CHECK(hgptiProfilerHostEvaluateToGpuValues(&eval));
            samples.emplace_back(stamp.startTimestamp, stamp.endTimestamp, values);
        }
        return py::make_tuple(records, samples, before, after);
    }

    ~Sampler() {
        if (running) {
            PARAM(PmSampling_Stop, stop);
            stop.pPmSamplingObject = pm;
            hgptiPmSamplingStop(&stop);
        }
        if (enabled) {
            while (enabled) hgptiActivityDisable(kinds[--enabled]);
            // stop() can fail before flushing, e.g. during clock calibration.
            activities.take();
        }
        if (pm) {
            PARAM(PmSampling_Disable, d);
            d.pPmSamplingObject = pm;
            hgptiPmSamplingDisable(&d);
        }
        if (host) {
            PARAM(Profiler_Host_Deinitialize, d);
            d.pHostObject = host;
            hgptiProfilerHostDeinitialize(&d);
        }
        if (initialized) {
            PARAM(Profiler_DeInitialize, d);
            hgptiProfilerDeInitialize(&d);
        }
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Sampler>(m, "Sampler")
        .def(py::init<>())
        .def("configure", &Sampler::configure)
        .def("start", &Sampler::start)
        .def("stop", &Sampler::stop);
}
