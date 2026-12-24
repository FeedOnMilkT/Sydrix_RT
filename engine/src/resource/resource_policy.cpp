#include "resource/resource_policy.hpp"

#include <algorithm>

namespace sydrix::resource {

ResourcePolicy resource_policy(Profile profile, uint64_t ram_bytes,
                               uint64_t gpu_working_set_bytes) {
  constexpr uint64_t kGiB = 1ULL << 30;
  ResourcePolicy p;
  switch (profile) {
    case Profile::kDedicated: {
      const uint64_t base = gpu_working_set_bytes != 0 ? gpu_working_set_bytes : ram_bytes / 4 * 3;
      p.memory_budget_bytes = base / 10 * 9;
      p.headroom_bytes = std::max(2 * kGiB, ram_bytes * 12 / 100);
      p.min_headroom_bytes = p.headroom_bytes / 2;
      p.max_command_buffer_us = 50000;
      p.l1_step_pause_ms = 0;
      p.l2_step_pause_ms = 10;
      p.keep_weights_s = 180;  // reading an answer or running a tool in between
      break;
    }
    case Profile::kCompanion:
      p.memory_budget_bytes = ram_bytes / 16 * 7;
      p.headroom_bytes = std::max(4 * kGiB, ram_bytes / 4);
      p.min_headroom_bytes = p.headroom_bytes;  // it is there to leave room
      p.max_command_buffer_us = 4000;
      p.gpu_duty_cycle_pct = 40;  // measured, see ADR-012
      p.l1_step_pause_ms = 2;
      p.l2_step_pause_ms = 25;
      p.release_model_on_pressure = true;
      p.idle_release_s = 300;
      break;
  }
  return p;
}

void lower_min_headroom(ResourcePolicy& policy, uint32_t mib) {
  if (mib != 0) {
    policy.min_headroom_bytes = std::min(policy.min_headroom_bytes, uint64_t{mib} << 20);
  }
}

}  // namespace sydrix::resource
