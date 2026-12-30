// Host-only regression for the process-wide Activity buffer, no PPU counters needed.
#include <stdexcept>

#include "../benchmarks/utils/activity.hpp"

enum class Result { success, parse_error };

int main() {
    bench::ActivityBuffer<Result::success> activities;
    const auto check = [](Result status) {
        if (status == Result::parse_error) throw std::runtime_error("invalid record");
    };
    const auto capture = [&] { return activities.take().checked_records(check); };

    // start() discards the whole warmup batch, even if it failed partway through.
    activities.pending.records.emplace_back(1, 2, "warmup");
    activities.pending.error = Result::parse_error;
    activities.take();
    activities.pending.records.emplace_back(3, 4, "measured");
    if (capture() != std::vector<bench::Activity>{{3, 4, "measured"}})
        throw std::runtime_error("warmup leaked into capture");

    // The callback parsed one record before failing. Only this stop() should fail.
    activities.pending.records.emplace_back(1, 2, "partial");
    activities.pending.error = Result::parse_error;
    try {
        capture();
        return 1;
    } catch (const std::runtime_error&) {
    }

    // A failed capture leaves no records or parse error for the next attempt.
    if (!capture().empty()) throw std::runtime_error("stale records on retry");
    activities.pending.records.emplace_back(5, 6, "second");
    activities.pending.records.emplace_back(3, 4, "first");
    const std::vector<bench::Activity> expected{{3, 4, "first"}, {5, 6, "second"}};
    if (capture() != expected) throw std::runtime_error("unexpected retry records");
    if (!capture().empty()) throw std::runtime_error("records returned twice");

    // An earlier stop failure can also leave a partial batch for teardown.
    activities.pending.records.emplace_back(7, 8, "aborted");
    activities.pending.error = Result::parse_error;
    activities.take();
    if (!capture().empty()) throw std::runtime_error("stale records after teardown");
}
