#include "backends/cpu/cpu_info.hpp"

#include <sys/sysctl.h>
#include <sys/types.h>

namespace sydrix::backends::cpu {

namespace {

template <typename T>
T sysctl_value(const char* name) {
  T value{};
  size_t size = sizeof(value);
  if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
    return T{};
  }
  return value;
}

}  // namespace

CpuInfo query_cpu_info() {
  CpuInfo info;
  // perflevel0 = performance cluster, perflevel1 = efficiency cluster on Apple Silicon.
  info.performance_cores =
      static_cast<uint32_t>(sysctl_value<int32_t>("hw.perflevel0.physicalcpu"));
  info.efficiency_cores = static_cast<uint32_t>(sysctl_value<int32_t>("hw.perflevel1.physicalcpu"));
  info.physical_memory_bytes = sysctl_value<uint64_t>("hw.memsize");
  return info;
}

}  // namespace sydrix::backends::cpu
