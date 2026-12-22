#pragma once

#include <cstdint>

namespace sydrix::resource {

enum class Profile : uint8_t { kDedicated = 0, kCompanion = 1 };

// Everything a resource profile decides (development-plan.md §6.2), as data: the rest of the
// engine reads these numbers and never asks which profile is active. Adding a profile = one enum
// value + one case in resource_policy(). Sizes scale with the machine; on 16 GiB the companion
// budget is 7 GiB.
struct ResourcePolicy {
  uint64_t memory_budget_bytes = 0;    // what models and sessions may hold
  uint64_t headroom_bytes = 0;         // reclaimable memory left to the rest of the system
  uint32_t max_command_buffer_us = 0;  // longest single command buffer (ADR-007 ⑤)
  uint32_t l1_step_pause_ms = 0;       // pause between decode steps at watchdog L1
  uint32_t l2_step_pause_ms = 0;       // and at L2
};

// `gpu_working_set_bytes`: Metal's recommended maximum, 0 when there is no GPU.
ResourcePolicy resource_policy(Profile profile, uint64_t ram_bytes, uint64_t gpu_working_set_bytes);

}  // namespace sydrix::resource
