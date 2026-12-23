#include "hw_counters.hpp"

#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <utility>

namespace sydrix::eval {

namespace {

using Subscription = void*;
using MutableDict = CFMutableDictionaryRef;

constexpr const char* kLibrary = "/usr/lib/libIOReport.dylib";

// The Energy Model counters in mJ (CPU, Neural Engine, DRAM) stay at the value of boot time for
// every process that is not root: checked for 100 s idle and 12 s with six busy cores.
constexpr const char* kFrozenEnergy =
    "energy of the CPU, Neural Engine and DRAM: those IOReport counters do not move without root";

std::string to_string(CFStringRef s) {
  if (s == nullptr) {
    return {};
  }
  char buffer[160];
  return CFStringGetCString(s, buffer, sizeof buffer, kCFStringEncodingUTF8) ? buffer : "";
}

CFStringRef cf(const char* s) {
  return CFStringCreateWithCString(kCFAllocatorDefault, s, kCFStringEncodingUTF8);
}

double uptime() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9; }

// The unit of an AMC channel "DIE0 <master> DCS RD", or empty.
struct AmcChannel {
  std::string unit;  // gpu, ane, cpu, other
  bool read = true;
};

std::string master_unit(const std::string& master) {
  if (master == "GFX") {
    return "gpu";
  }
  if (master == "ANE") {
    return "ane";
  }
  if (master.starts_with("PCPU") || master.starts_with("ECPU")) {
    return "cpu";
  }
  return "other";
}

bool parse_amc(const std::string& name, AmcChannel& out) {
  if (!name.starts_with("DIE")) {
    return false;
  }
  const bool rd = name.ends_with(" DCS RD");
  if (!rd && !name.ends_with(" DCS WR")) {
    return false;
  }
  const size_t first = name.find(' ');
  const size_t last = name.rfind(" DCS ");
  if (first == std::string::npos || last <= first) {
    return false;
  }
  out.unit = master_unit(name.substr(first + 1, last - first - 1));
  out.read = rd;
  return true;
}

// The voltage-state table of the GPU in MHz, index 0 being the powered-off row. Empty when the
// registry has none: the clock is then not reported rather than guessed.
std::vector<double> gpu_clocks() {
  std::vector<double> mhz;
  const io_service_t pmgr =
      IOServiceGetMatchingService(kIOMainPortDefault, IOServiceNameMatching("pmgr"));
  if (pmgr == IO_OBJECT_NULL) {
    return mhz;
  }
  CFStringRef key = cf("voltage-states9");
  const CFTypeRef value = IORegistryEntryCreateCFProperty(pmgr, key, kCFAllocatorDefault, 0);
  CFRelease(key);
  IOObjectRelease(pmgr);
  if (value != nullptr && CFGetTypeID(value) == CFDataGetTypeID()) {
    const auto* data = static_cast<CFDataRef>(value);
    const UInt8* bytes = CFDataGetBytePtr(data);
    for (CFIndex at = 0; at + 8 <= CFDataGetLength(data); at += 8) {
      uint32_t hz = 0;
      std::memcpy(&hz, bytes + at, sizeof hz);  // little endian pairs of (Hz, voltage)
      mhz.push_back(hz / 1e6);
    }
  }
  if (value != nullptr) {
    CFRelease(value);
  }
  return mhz;
}

}  // namespace

struct HwCounters::Impl {
  void* lib = nullptr;
  MutableDict (*in_group)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t) = nullptr;
  void (*merge)(MutableDict, MutableDict, CFTypeRef) = nullptr;
  Subscription (*subscribe)(void*, MutableDict, MutableDict*, uint64_t, CFTypeRef) = nullptr;
  CFDictionaryRef (*sample)(Subscription, MutableDict, CFTypeRef) = nullptr;
  CFDictionaryRef (*sample_delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef) = nullptr;
  int64_t (*integer)(CFDictionaryRef, int32_t) = nullptr;
  CFStringRef (*channel_name)(CFDictionaryRef) = nullptr;
  CFStringRef (*channel_group)(CFDictionaryRef) = nullptr;
  CFStringRef (*channel_unit)(CFDictionaryRef) = nullptr;
  int32_t (*state_count)(CFDictionaryRef) = nullptr;
  CFStringRef (*state_name)(CFDictionaryRef, int32_t) = nullptr;
  int64_t (*state_residency)(CFDictionaryRef, int32_t) = nullptr;

  Subscription subscription = nullptr;
  MutableDict subscribed = nullptr;
  std::vector<double> clocks;
  bool have_amc = false;
  bool have_gpu_states = false;
  bool have_ane = false;
  bool have_gpu_energy = false;

  template <typename F>
  bool load(F& fn, const char* symbol) {
    fn = reinterpret_cast<F>(dlsym(lib, symbol));
    return fn != nullptr;
  }

  CFArrayRef channels(CFDictionaryRef d) const {
    return static_cast<CFArrayRef>(CFDictionaryGetValue(d, CFSTR("IOReportChannels")));
  }

  // The channels of `group`/`subgroup` that `keep` accepts; fewer channels make a sample cheaper.
  template <typename Keep>
  MutableDict select(const char* group, const char* subgroup, Keep keep) const {
    CFStringRef g = cf(group);
    CFStringRef s = subgroup != nullptr ? cf(subgroup) : nullptr;
    MutableDict all = in_group(g, s, 0, 0, 0);
    CFRelease(g);
    if (s != nullptr) {
      CFRelease(s);
    }
    if (all == nullptr) {
      return nullptr;
    }
    const CFArrayRef list = channels(all);
    CFMutableArrayRef kept = CFArrayCreateMutable(kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
    for (CFIndex i = 0; list != nullptr && i < CFArrayGetCount(list); ++i) {
      const auto ch = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
      if (keep(to_string(channel_name(ch)))) {
        CFArrayAppendValue(kept, ch);
      }
    }
    CFDictionarySetValue(all, CFSTR("IOReportChannels"), kept);
    CFRelease(kept);
    return all;
  }

  bool add(MutableDict& into, MutableDict part) const {
    if (part == nullptr) {
      return false;
    }
    if (into == nullptr) {
      into = part;
    } else {
      merge(into, part, nullptr);
      CFRelease(part);
    }
    return true;
  }
};

HwSample& HwSample::operator=(HwSample&& o) noexcept {
  if (this != &o) {
    if (data_ != nullptr) {
      CFRelease(data_);
    }
    data_ = o.data_;
    time_ = o.time_;
    o.data_ = nullptr;
  }
  return *this;
}

HwSample::~HwSample() {
  if (data_ != nullptr) {
    CFRelease(data_);
  }
}

std::unique_ptr<HwCounters> HwCounters::open(std::string* why) {
  const auto fail = [&](const std::string& message) -> std::unique_ptr<HwCounters> {
    if (why != nullptr) {
      *why = message;
    }
    return nullptr;
  };
  std::unique_ptr<HwCounters> self(new HwCounters());
  self->impl_ = std::make_unique<Impl>();
  Impl& m = *self->impl_;
  m.lib = dlopen(kLibrary, RTLD_NOW);
  if (m.lib == nullptr) {
    return fail(std::string("cannot load ") + kLibrary);
  }
  const bool loaded = m.load(m.in_group, "IOReportCopyChannelsInGroup") &&
                      m.load(m.merge, "IOReportMergeChannels") &&
                      m.load(m.subscribe, "IOReportCreateSubscription") &&
                      m.load(m.sample, "IOReportCreateSamples") &&
                      m.load(m.sample_delta, "IOReportCreateSamplesDelta") &&
                      m.load(m.integer, "IOReportSimpleGetIntegerValue") &&
                      m.load(m.channel_name, "IOReportChannelGetChannelName") &&
                      m.load(m.channel_group, "IOReportChannelGetGroup") &&
                      m.load(m.channel_unit, "IOReportChannelGetUnitLabel") &&
                      m.load(m.state_count, "IOReportStateGetCount") &&
                      m.load(m.state_name, "IOReportStateGetNameForIndex") &&
                      m.load(m.state_residency, "IOReportStateGetResidency");
  if (!loaded) {
    return fail("libIOReport lacks a function the counters need");
  }

  MutableDict wanted = nullptr;
  m.have_amc = m.add(wanted, m.select("AMC Stats", "Perf Counters", [](const std::string& n) {
    AmcChannel c;
    return parse_amc(n, c) || n == "DCS RD" || n == "DCS WR";
  }));
  m.have_gpu_energy = m.add(wanted, m.select("Energy Model", nullptr, [](const std::string& n) {
    return n == "GPU Energy";
  }));
  m.have_gpu_states = m.add(wanted, m.select("GPU Stats", "GPU Performance States",
                                             [](const std::string& n) { return n == "GPUPH"; }));
  m.have_ane = m.add(wanted, m.select("SoC Stats", "Cluster Power States",
                                      [](const std::string& n) { return n == "ANE0"; }));
  if (wanted == nullptr) {
    return fail("libIOReport has none of the groups the counters need");
  }
  m.subscription = m.subscribe(nullptr, wanted, &m.subscribed, 0, nullptr);
  if (m.subscription == nullptr) {
    return fail("libIOReport refused the subscription");
  }
  m.clocks = gpu_clocks();

  if (!m.have_amc) {
    self->missing_.emplace_back("DRAM bytes: no AMC Stats channels");
  }
  if (!m.have_gpu_energy) {
    self->missing_.emplace_back("GPU energy: no channel");
  }
  if (!m.have_gpu_states) {
    self->missing_.emplace_back("GPU states and clock: no GPUPH channel");
  }
  if (m.clocks.empty()) {
    self->missing_.emplace_back("GPU clock: no voltage-states9 table in the registry");
  }
  if (!m.have_ane) {
    self->missing_.emplace_back("Neural Engine power state: no ANE0 channel");
  }
  self->missing_.emplace_back(kFrozenEnergy);
  return self;
}

HwCounters::~HwCounters() = default;

HwSample HwCounters::snapshot() const {
  const double t = uptime();
  CFDictionaryRef data = impl_->sample(impl_->subscription, impl_->subscribed, nullptr);
  return {data, t};
}

HwValues HwCounters::delta(const HwSample& from, const HwSample& to) const {
  HwValues out;
  out["seconds"] = to.time() - from.time();
  if (from.data() == nullptr || to.data() == nullptr) {
    return out;
  }
  const Impl& m = *impl_;
  CFDictionaryRef d = m.sample_delta(from.data(), to.data(), nullptr);
  if (d == nullptr) {
    return out;
  }
  std::map<std::string, double> amc;  // unit.read/write -> bytes
  double total_read = -1.0;
  double total_write = -1.0;
  const CFArrayRef list = m.channels(d);
  for (CFIndex i = 0; list != nullptr && i < CFArrayGetCount(list); ++i) {
    const auto ch = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
    const std::string name = to_string(m.channel_name(ch));
    const std::string group = to_string(m.channel_group(ch));
    if (group == "AMC Stats") {
      AmcChannel c;
      const auto bytes = static_cast<double>(m.integer(ch, 0));
      if (parse_amc(name, c)) {
        amc[c.unit + (c.read ? ".read" : ".write")] += bytes;
      } else if (name == "DCS RD") {
        total_read = bytes;
      } else if (name == "DCS WR") {
        total_write = bytes;
      }
    } else if (name == "GPU Energy") {
      const std::string unit = to_string(m.channel_unit(ch));
      const double scale = unit == "nJ" ? 1e-9 : unit == "uJ" ? 1e-6 : unit == "mJ" ? 1e-3 : 0.0;
      if (scale > 0.0) {
        out["gpu_energy_j"] = static_cast<double>(m.integer(ch, 0)) * scale;
      }
    } else if (name == "GPUPH") {
      const int32_t n = m.state_count(ch);
      double sum = 0.0;
      double off = 0.0;
      for (int32_t k = 0; k < n; ++k) {
        const auto r = static_cast<double>(m.state_residency(ch, k));
        sum += r;
        if (to_string(m.state_name(ch, k)) == "OFF") {
          off = r;
        }
      }
      if (sum > 0.0) {
        out["gpu_active"] = (sum - off) / sum;
      }
      // P<k> runs at clocks[k]; the table has a row for OFF in front. States past the table are
      // never entered on the chips seen; if one is, the clock is not reported.
      if (sum > off && !m.clocks.empty()) {
        double weighted = 0.0;
        double top = 0.0;
        double unknown = 0.0;
        for (int32_t k = 0; k < n; ++k) {
          const std::string state = to_string(m.state_name(ch, k));
          if (state.size() < 2 || state[0] != 'P') {
            continue;
          }
          const size_t row = std::strtoul(state.c_str() + 1, nullptr, 10);
          const auto r = static_cast<double>(m.state_residency(ch, k));
          if (row >= m.clocks.size() || m.clocks[row] <= 0.0) {
            unknown += r;
            continue;
          }
          weighted += r * m.clocks[row];
          top += row + 1 == m.clocks.size() ? r : 0.0;
        }
        if (unknown < 0.001 * (sum - off)) {
          out["gpu_mean_mhz"] = weighted / (sum - off);
          out["gpu_top_state"] = top / (sum - off);
        }
      }
    } else if (name == "ANE0" && group == "SoC Stats") {
      const int32_t n = m.state_count(ch);
      double sum = 0.0;
      double on = 0.0;
      bool named = false;
      for (int32_t k = 0; k < n; ++k) {
        const auto r = static_cast<double>(m.state_residency(ch, k));
        sum += r;
        if (to_string(m.state_name(ch, k)) == "ACT") {
          on = r;
          named = true;
        }
      }
      if (named && sum > 0.0) {
        out["ane_powered"] = on / sum;
      }
    }
  }
  CFRelease(d);
  if (!amc.empty()) {
    double read_sum = 0.0;
    double write_sum = 0.0;
    for (const char* unit : {"gpu", "ane", "cpu", "other"}) {
      read_sum += amc[std::string(unit) + ".read"];
      write_sum += amc[std::string(unit) + ".write"];
    }
    for (const char* unit : {"gpu", "ane", "cpu"}) {
      out[std::string("dram_read_bytes.") + unit] = amc[std::string(unit) + ".read"];
      out[std::string("dram_write_bytes.") + unit] = amc[std::string(unit) + ".write"];
    }
    // Total from the controller's own counter; what no named master owns is "other".
    const double read_total = total_read >= 0.0 ? total_read : read_sum;
    const double write_total = total_write >= 0.0 ? total_write : write_sum;
    const auto named = [&](const char* kind) {
      double s = 0.0;
      for (const char* unit : {"gpu", "ane", "cpu"}) {
        s += out[std::string("dram_") + kind + "_bytes." + unit];
      }
      return s;
    };
    out["dram_read_bytes.total"] = read_total;
    out["dram_write_bytes.total"] = write_total;
    out["dram_read_bytes.other"] = std::max(0.0, read_total - named("read"));
    out["dram_write_bytes.other"] = std::max(0.0, write_total - named("write"));
  }
  return out;
}

}  // namespace sydrix::eval
