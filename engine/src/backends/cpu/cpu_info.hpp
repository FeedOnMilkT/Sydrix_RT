#pragma once

#include <cstdint>

namespace sydrix::backends::cpu {

struct CpuInfo {
  uint32_t performance_cores = 0;
  uint32_t efficiency_cores = 0;
  uint64_t physical_memory_bytes = 0;
};

// Queries sysctl (hw.perflevel0/1.physicalcpu, hw.memsize). Never fails; unknown fields stay 0.
CpuInfo query_cpu_info();

}  // namespace sydrix::backends::cpu
