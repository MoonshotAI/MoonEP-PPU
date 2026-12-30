#pragma once

#include "../common/oki_prefetch.cuh"

namespace moonep::oki {

// Allocate / destroy an independent per-Buffer set of 8 OKI remote QPs and
// device sequence counters on `device_id`. Must be called outside graph capture.
// destroy_queues is safe and idempotent on handle == 0.
uint64_t create_queues(int device_id);
void destroy_queues(uint64_t handle);

// Calls and graph replays using one queue set must be stream ordered.
void launch_oki_prefetch(int device_id, uintptr_t stream, KernelArgs& args, uint64_t queue_handle);

}  // namespace moonep::oki
