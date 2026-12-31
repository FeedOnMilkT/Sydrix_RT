#include "resource/memory.hpp"

#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iterator>
#include <limits>
#include <thread>
#include <utility>

#include "core/clock.hpp"

namespace sydrix::resource {

std::string_view category_name(MemCategory c) {
  switch (c) {
    case MemCategory::kWeights:
      return "weights";
    case MemCategory::kState:
      return "state";
    case MemCategory::kActivations:
      return "activations";
    case MemCategory::kNeuralEngine:
      return "neural engine";
  }
  return "?";
}

std::string_view pressure_name(PressureLevel level) {
  switch (level) {
    case PressureLevel::kNormal:
      return "normal";
    case PressureLevel::kWarn:
      return "warn";
    case PressureLevel::kCritical:
      return "critical";
  }
  return "unknown";
}

std::string format_bytes(uint64_t bytes) {
  char buf[32];
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  if (bytes >= (1ULL << 30)) {
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / kGiB);
  } else {
    std::snprintf(buf, sizeof(buf), "%llu MiB",
                  static_cast<unsigned long long>((bytes + (1ULL << 20) - 1) >> 20));
  }
  return buf;
}

uint64_t reclaimable_pages(const vm_statistics64& vm) {
  // Speculative (read-ahead) pages are in both free_count and external_page_count.
  const uint64_t free = vm.free_count - std::min(vm.free_count, vm.speculative_count);
  return free + vm.external_page_count + vm.purgeable_count;
}

SystemMemorySnapshot SystemMemory::probe() {
  SystemMemorySnapshot snap;

  uint64_t memsize = 0;
  size_t len = sizeof(memsize);
  if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
    snap.total_bytes = memsize;
  }

  mach_port_t host = mach_host_self();
  vm_size_t page_size = 0;
  if (host_page_size(host, &page_size) == KERN_SUCCESS && page_size > 0) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
        KERN_SUCCESS) {
      const uint64_t ps = static_cast<uint64_t>(page_size);
      snap.reclaimable_bytes = reclaimable_pages(vm) * ps;
      if (snap.total_bytes != 0 && snap.reclaimable_bytes > snap.total_bytes) {
        snap.reclaimable_bytes = snap.total_bytes;
      }
      snap.swapouts_bytes = static_cast<uint64_t>(vm.swapouts) * ps;
      snap.pageouts_bytes = static_cast<uint64_t>(vm.pageouts) * ps;
      snap.valid = true;
    }
  }

  struct xsw_usage swap{};
  len = sizeof(swap);
  if (sysctlbyname("vm.swapusage", &swap, &len, nullptr, 0) == 0) {
    snap.swap_used_bytes = static_cast<uint64_t>(swap.xsu_used);
  }

  task_vm_info_data_t task_vm{};
  mach_msg_type_number_t task_count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&task_vm),
                &task_count) == KERN_SUCCESS) {
    snap.process_footprint_bytes = static_cast<uint64_t>(task_vm.phys_footprint);
  }

  int32_t pressure_raw = 0;
  len = sizeof(pressure_raw);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure_raw, &len, nullptr, 0) == 0) {
    // macOS memorystatus levels: 1 = normal, 2 = warn, 4 = critical.
    if (pressure_raw >= 4) {
      snap.pressure = PressureLevel::kCritical;
    } else if (pressure_raw >= 2) {
      snap.pressure = PressureLevel::kWarn;
    } else {
      snap.pressure = PressureLevel::kNormal;
    }
  }
  return snap;
}

Reservation::Reservation(Reservation&& other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)), held_(other.held_) {}

Reservation& Reservation::operator=(Reservation&& other) noexcept {
  if (this != &other) {
    release();
    ledger_ = std::exchange(other.ledger_, nullptr);
    held_ = other.held_;
  }
  return *this;
}

void Reservation::release() {
  if (ledger_ != nullptr) {
    ledger_->give_back(held_);
    ledger_ = nullptr;
  }
}

void Reservation::mark_taken(double until) {
  if (ledger_ == nullptr) {
    return;
  }
  const double before = held_->taken_until.exchange(until, std::memory_order_acq_rel);
  if (before == until) {
    return;
  }
  const double now = ledger_->clock_();
  if (before <= now && until > now) {
    ledger_->notify_changed();
  }
}

MemoryLedger::MemoryLedger(uint64_t budget) : budget_(budget), clock_(core::monotonic_seconds) {}

void MemoryLedger::set_system_policy(ProbeFn probe, uint64_t headroom_bytes,
                                     uint64_t min_headroom_bytes, uint64_t useful_headroom_bytes) {
  std::lock_guard lock(mu_);
  probe_ = std::move(probe);
  headroom_bytes_ = headroom_bytes;
  full_headroom_bytes_ = headroom_bytes;
  min_headroom_bytes_ = std::min(min_headroom_bytes, headroom_bytes);
  useful_headroom_bytes_ = std::clamp(useful_headroom_bytes, min_headroom_bytes_, headroom_bytes);
}

uint64_t MemoryLedger::make_room(uint64_t bytes, Need need) {
  uint64_t headroom = 0;
  bool changed = false;
  {
    std::lock_guard lock(mu_);
    headroom = fitted_headroom(admission_view_locked(), bytes, need);
    changed = headroom != headroom_bytes_;
    headroom_bytes_ = headroom;
  }
  if (changed) {
    notify_changed();
  }
  return headroom;
}

uint64_t MemoryLedger::fitted_headroom(const AdmissionView& v, uint64_t bytes, Need need) const {
  if (bytes == 0 || !v.system_checked) {
    return full_headroom_bytes_;
  }
  // The system's free memory moves between this and the reservations.
  constexpr uint64_t kSlack = 64ULL << 20;
  const uint64_t taken = bytes + kSlack + v.peer_uncommitted + v.self_uncommitted;
  const uint64_t spare = v.system_reclaimable > taken ? v.system_reclaimable - taken : 0;
  const uint64_t least = need == Need::kEssential ? min_headroom_bytes_ : useful_headroom_bytes_;
  return std::clamp(spare, least, full_headroom_bytes_);
}

void MemoryLedger::set_peer_reserved_probe(PeerReservedFn fn) {
  std::lock_guard lock(mu_);
  peer_reserved_ = std::move(fn);
}

void MemoryLedger::set_growth_veto(bool veto, std::string reason) {
  std::lock_guard lock(mu_);
  growth_veto_ = veto;
  veto_reason_ = veto ? std::move(reason) : std::string{};
}

AdmissionView MemoryLedger::admission_view_locked() const {
  AdmissionView v;
  v.profile_budget = budget_;
  v.held_total = usage_.total;
  v.profile_remaining = budget_ > usage_.total ? budget_ - usage_.total : 0;
  if (probe_) {
    const SystemMemorySnapshot snap = probe_();
    if (snap.valid) {
      v.system_checked = true;
      v.system_reclaimable = snap.reclaimable_bytes;
      v.swap_used = snap.swap_used_bytes;
      v.pressure = snap.pressure;
      if (peer_reserved_) {
        v.peer_uncommitted = peer_reserved_();
      }
      v.self_uncommitted = self_uncommitted_locked(snap);
    }
  }
  set_headroom(v, headroom_bytes_);
  return v;
}

uint64_t MemoryLedger::self_uncommitted_locked(const SystemMemorySnapshot& snap) const {
  // Reservations the system has not handed out yet must not be granted twice. What it has shows
  // up in the footprint or was marked as taken, and a mark runs out.
  const double now = clock_();
  uint64_t taken = 0;
  for (const HeldBlock& block : held_) {
    if (block.taken_until.load(std::memory_order_relaxed) > now) {
      taken += block.bytes;
    }
  }
  const uint64_t accounted = snap.process_footprint_bytes + taken;
  return usage_.total > accounted ? usage_.total - accounted : 0;
}

uint64_t MemoryLedger::self_uncommitted() const {
  std::lock_guard lock(mu_);
  if (!probe_) {
    return 0;
  }
  const SystemMemorySnapshot snap = probe_();
  return snap.valid ? self_uncommitted_locked(snap) : 0;
}

void MemoryLedger::set_headroom(AdmissionView& v, uint64_t headroom) const {
  v.headroom = headroom;
  v.available = v.profile_remaining;
  if (v.system_checked) {
    const uint64_t reserved_floor = headroom + v.peer_uncommitted + v.self_uncommitted;
    v.system_remaining =
        v.system_reclaimable > reserved_floor ? v.system_reclaimable - reserved_floor : 0;
    v.available = std::min(v.available, v.system_remaining);
  }
  if (vetoed_locked() || v.pressure != PressureLevel::kNormal) {
    v.available = 0;
  }
}

Status MemoryLedger::refusal_locked(std::string_view what, uint64_t bytes,
                                    const AdmissionView& v) const {
  std::string msg = std::string(what) + " needs " + format_bytes(bytes) + " but only " +
                    format_bytes(v.available) + " is available (" + describe_locked(v) + ")";
  if (vetoed_locked() && !veto_reason_.empty()) {
    msg += "; growth blocked: " + veto_reason_;
  } else if (v.system_checked && v.pressure != PressureLevel::kNormal) {
    msg += "; system memory pressure is " + std::string(pressure_name(v.pressure));
  }
  return Status(Code::kOutOfMemory, std::move(msg));
}

Status MemoryLedger::refusal(std::string_view what, uint64_t bytes, const AdmissionView& v) const {
  std::lock_guard lock(mu_);
  return refusal_locked(what, bytes, v);
}

Result<std::vector<Reservation>> MemoryLedger::grant(std::string_view what, const Room& room,
                                                     const SizeFn& size) {
  std::vector<Reservation> granted;
  bool changed = false;
  {
    std::lock_guard lock(mu_);
    AdmissionView v = admission_view_locked();
    const uint64_t headroom_before = headroom_bytes_;
    if (room.bytes != 0) {
      headroom_bytes_ = fitted_headroom(v, room.bytes, room.need);
      set_headroom(v, headroom_bytes_);
    }
    auto parts = size(v);
    if (!parts.is_ok()) {
      headroom_bytes_ = headroom_before;
      return parts.status();
    }
    constexpr uint64_t kMost = std::numeric_limits<uint64_t>::max();
    uint64_t total = 0;
    for (const Part& part : parts.value()) {
      total = part.bytes > kMost - total ? kMost : total + part.bytes;
    }
    if (total > v.available) {
      headroom_bytes_ = headroom_before;
      return refusal_locked(what, total, v);
    }
    granted.reserve(parts.value().size());
    for (const Part& part : parts.value()) {
      held_.emplace_back(part.category, part.bytes);
      usage_.bytes[static_cast<size_t>(part.category)] += part.bytes;
      granted.push_back(Reservation(this, std::prev(held_.end())));
    }
    usage_.total += total;
    usage_.peak = std::max(usage_.peak, usage_.total);
    changed = total != 0 || headroom_bytes_ != headroom_before;
  }
  if (changed) {
    notify_changed();
  }
  return Result<std::vector<Reservation>>(std::move(granted));
}

Result<Reservation> MemoryLedger::reserve(MemCategory c, uint64_t bytes, std::string_view what) {
  auto granted = grant(what, Room{}, [&](const AdmissionView&) -> Result<std::vector<Part>> {
    return std::vector<Part>{Part{c, bytes}};
  });
  if (!granted.is_ok()) {
    return granted.status();
  }
  return std::move(granted.value().front());
}

bool MemoryLedger::wait_available(uint64_t bytes, double max_wait_seconds) const {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(max_wait_seconds);
  for (;;) {
    const AdmissionView v = admission_view();
    if (bytes <= v.available) {
      return true;
    }
    if (bytes > v.profile_remaining || std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

void MemoryLedger::give_back(std::list<HeldBlock>::iterator held) {
  bool changed = false;
  {
    std::lock_guard lock(mu_);
    const uint64_t bytes = held->bytes;
    usage_.bytes[static_cast<size_t>(held->category)] -= bytes;
    usage_.total -= bytes;
    held_.erase(held);
    // A headroom that a grant gave up is for what it took; nothing is held any more.
    const uint64_t headroom_before = headroom_bytes_;
    if (usage_.total == 0) {
      headroom_bytes_ = full_headroom_bytes_;
    }
    changed = bytes != 0 || headroom_bytes_ != headroom_before;
  }
  if (changed) {
    notify_changed();
  }
}

uint64_t MemoryLedger::available() const {
  std::lock_guard lock(mu_);
  return admission_view_locked().available;
}

AdmissionView MemoryLedger::admission_view() const {
  std::lock_guard lock(mu_);
  return admission_view_locked();
}

AdmissionView MemoryLedger::admission_view(uint64_t bytes, Need need) const {
  std::lock_guard lock(mu_);
  AdmissionView v = admission_view_locked();
  set_headroom(v, fitted_headroom(v, bytes, need));
  return v;
}

MemoryUsage MemoryLedger::usage() const {
  std::lock_guard lock(mu_);
  return usage_;
}

uint64_t MemoryLedger::budget() const {
  std::lock_guard lock(mu_);
  return budget_;
}

uint64_t MemoryLedger::headroom_bytes() const {
  std::lock_guard lock(mu_);
  return headroom_bytes_;
}

void MemoryLedger::set_budget(uint64_t budget) {
  std::lock_guard lock(mu_);
  budget_ = budget;
}

std::string MemoryLedger::describe_locked(const AdmissionView& v) const {
  std::string s;
  for (size_t i = 0; i < kMemCategoryCount; ++i) {
    if (usage_.bytes[i] != 0) {
      s += std::string(category_name(static_cast<MemCategory>(i))) + " " +
           format_bytes(usage_.bytes[i]) + " + ";
    }
  }
  std::string out =
      (s.empty() ? std::string("nothing held") : s.substr(0, s.size() - 3) + " held") +
      " of budget " + format_bytes(budget_);
  if (v.system_checked) {
    out += "; system reclaimable " + format_bytes(v.system_reclaimable) + " - headroom " +
           format_bytes(v.headroom);
    if (v.self_uncommitted != 0) {
      out += " - pending " + format_bytes(v.self_uncommitted);
    }
    if (v.peer_uncommitted != 0) {
      out += " - peers " + format_bytes(v.peer_uncommitted);
    }
    if (v.pressure != PressureLevel::kNormal) {
      out += " [pressure: " + std::string(pressure_name(v.pressure)) + "]";
    }
  }
  return out;
}

std::string MemoryLedger::describe() const {
  std::lock_guard lock(mu_);
  return describe_locked(admission_view_locked());
}

}  // namespace sydrix::resource
