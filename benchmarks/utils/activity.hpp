#pragma once

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace bench {

using Activity = std::tuple<uint64_t, uint64_t, std::string>;

// Callbacks append records and report parse failures under the same lock.
// Consume both before validation can throw, even for a partially parsed batch.
template <auto Success>
struct ActivityBuffer {
    struct Batch {
        std::vector<Activity> records;
        decltype(Success) error = Success;

        template <typename Validate>
        std::vector<Activity> checked_records(Validate validate) && {
            validate(error);
            std::sort(records.begin(), records.end());
            return std::move(records);
        }
    };

    std::mutex lock;
    Batch pending;

    Batch take() {
        std::lock_guard guard(lock);
        return std::exchange(pending, {});
    }
};

}  // namespace bench
