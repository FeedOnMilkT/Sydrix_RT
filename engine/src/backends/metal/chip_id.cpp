#include "backends/metal/chip_id.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>

#include <cctype>

namespace sydrix::backends::metal {

namespace {

std::string cpu_brand() {
  char brand[128] = {};
  size_t size = sizeof(brand) - 1;
  return sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0 ? brand : "";
}

// 0 when the IORegistry does not say.
int gpu_core_count() {
  const io_service_t gpu =
      IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
  if (gpu == IO_OBJECT_NULL) {
    return 0;
  }
  int cores = 0;
  const CFTypeRef value =
      IORegistryEntryCreateCFProperty(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
  if (value != nullptr) {
    if (CFGetTypeID(value) == CFNumberGetTypeID()) {
      CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberIntType, &cores);
    }
    CFRelease(value);
  }
  IOObjectRelease(gpu);
  return cores;
}

}  // namespace

std::string make_chip_id(std::string_view brand, int gpu_cores) {
  std::string id;
  for (const char c : brand) {
    const auto u = static_cast<unsigned char>(c);
    if (std::isalnum(u) != 0) {
      id += static_cast<char>(std::tolower(u));
    } else if (!id.empty() && id.back() != '-') {
      id += '-';
    }
  }
  if (!id.empty() && id.back() == '-') {
    id.pop_back();
  }
  return id + "-" + std::to_string(gpu_cores) + "gc";
}

std::string current_chip_id() { return make_chip_id(cpu_brand(), gpu_core_count()); }

}  // namespace sydrix::backends::metal
