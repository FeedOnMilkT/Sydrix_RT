#pragma once

#include <mach/vm_statistics.h>

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

#include "core/status.hpp"

namespace sydrix::resource {

// What a reserved block of memory holds (ADR-007 ①). kNeuralEngine: weights the system wires for
// the Neural Engine; they never show up in this process's footprint.
enum class MemCategory : uint8_t { kWeights, kState, kActivations, kStaging, kNeuralEngine };
inline constexpr size_t kMemCategoryCount = 5;

std::string_view category_name(MemCategory c);

// OS VM pressure level (kern.memorystatus_vm_pressure_level; ADR-007 ②, ④).
enum class PressureLevel : uint8_t { kNormal = 0, kWarn = 1, kCritical = 2 };

std::string_view pressure_name(PressureLevel level);

// Point-in-time snapshot of system-wide memory health on macOS.
struct SystemMemorySnapshot {
  uint64_t total_bytes = 0;              // hw.memsize
  uint64_t reclaimable_bytes = 0;        // see reclaimable_pages()
  uint64_t process_footprint_bytes = 0;  // this process's task_vm_info.phys_footprint
  uint64_t swap_used_bytes = 0;          // vm.swapusage xsu_used
  uint64_t swapouts_bytes = 0;           // cumulative vm_statistics64.swapouts * page_size
  uint64_t pageouts_bytes = 0;           // cumulative vm_statistics64.pageouts * page_size
  PressureLevel pressure = PressureLevel::kNormal;
  bool valid = false;
};

// Pages the system can hand out without compressing or swapping anything: free, file cache (active
// or not) and purgeable. Inactive anonymous pages are other programs' data and do not count.
uint64_t reclaimable_pages(const vm_statistics64& vm);

// Queries macOS VM statistics and sysctl counters (host_statistics64, vm.swapusage,
// kern.memorystatus_vm_pressure_level). Injectable into MemoryLedger and MemoryWatchdog for tests.
class SystemMemory {
 public:
  static SystemMemorySnapshot probe();
};

// Bytes held per category, as recorded by the ledger.
struct MemoryUsage {
  std::array<uint64_t, kMemCategoryCount> bytes{};
  uint64_t total = 0;
  uint64_t peak = 0;  // highest total since the runtime was created

  [[nodiscard]] uint64_t of(MemCategory c) const { return bytes[static_cast<size_t>(c)]; }
};

// Breakdown of what MemoryLedger::available() sees right now.
struct AdmissionView {
  uint64_t profile_budget = 0;
  uint64_t held_total = 0;
  uint64_t profile_remaining = 0;
  uint64_t system_reclaimable = 0;
  uint64_t peer_uncommitted = 0;
  uint64_t self_uncommitted = 0;
  uint64_t headroom = 0;
  uint64_t system_remaining = 0;
  uint64_t available = 0;
  uint64_t swap_used = 0;
  PressureLevel pressure = PressureLevel::kNormal;
  bool system_checked = false;
};

// What memory about to be reserved is for.
enum class Need : uint8_t {
  kEssential,  // the model does not run without it
  kUseful,     // it runs faster with it
};

class MemoryLedger;

// Bytes granted by MemoryLedger::reserve, returned when the Reservation is destroyed. Whoever
// allocates the memory holds the Reservation for as long as the memory lives.
class Reservation {
 public:
  Reservation() = default;
  Reservation(Reservation&& other) noexcept;
  Reservation& operator=(Reservation&& other) noexcept;
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;
  ~Reservation() { release(); }

  [[nodiscard]] uint64_t bytes() const { return bytes_; }

  // Tells the ledger that the system has handed out this memory although it never shows up in the
  // process's footprint: weights the GPU has used, anything the Neural Engine holds. Until then
  // it counts as still to be taken from what the system has left. Cheap to repeat.
  void mark_taken();

 private:
  friend class MemoryLedger;
  Reservation(MemoryLedger* ledger, MemCategory c, uint64_t bytes)
      : ledger_(ledger), category_(c), bytes_(bytes) {}
  void release();

  MemoryLedger* ledger_ = nullptr;
  MemCategory category_ = MemCategory::kStaging;
  uint64_t bytes_ = 0;
  bool taken_ = false;
};

// The one place that records the memory a Runtime holds (ADR-007 ①) and admits new allocations
// (②): every Metal buffer and the mapped weights are reserved here before they exist, so a
// request that does not fit fails before anything is allocated. Thread-safe (the watchdog reads
// it while the engine thread reserves).
class MemoryLedger {
 public:
  using ProbeFn = std::function<SystemMemorySnapshot()>;
  using PeerReservedFn = std::function<uint64_t()>;

  // budget: the profile's ceiling for everything this runtime holds.
  explicit MemoryLedger(uint64_t budget) : budget_(budget) {}

  // Attaches a system memory probe and the headroom to leave to the rest of the system (ADR-007
  // ②), all but `min_headroom_bytes` of which make_room() may give up. A model may be allowed a
  // lower minimum than others, for what it cannot run without: `useful_headroom_bytes`, if it is
  // more, is the minimum for the rest. Passing an empty ProbeFn disables system-level admission
  // (profile budget only, used by unit tests).
  void set_system_policy(ProbeFn probe, uint64_t headroom_bytes, uint64_t min_headroom_bytes,
                         uint64_t useful_headroom_bytes = 0);
  // Sets the headroom to what the system can spare next to `bytes` about to be reserved, between
  // the minimum and the full one, and returns it. What a model cannot run without is worth some
  // headroom, and so are the buffers through which the Neural Engine shares prefill; a longer
  // context or a second copy of the weights is not, and since they are reserved without a call to
  // this, they only get what the headroom leaves. 0: the full headroom.
  uint64_t make_room(uint64_t bytes, Need need = Need::kEssential);
  void set_peer_reserved_probe(PeerReservedFn fn);
  // External veto (e.g., watchdog L1/L2/L3 refusing growth). The watchdog keeps a level for seconds
  // after its cause is gone, so that what this process holds does not swing. It does not bind a
  // process that has never held anything: what the system has free right now decides about that.
  void set_growth_veto(bool veto, std::string reason = {});

  // Grants `bytes` if they fit; otherwise kOutOfMemory naming `what` and the current breakdown.
  Result<Reservation> reserve(MemCategory c, uint64_t bytes, std::string_view what);
  // Waits for up to `max_wait_seconds` while only the system's free memory is short of `bytes`:
  // macOS takes a moment to reclaim the wired pages of a process that has just exited. Returns
  // whether they are available; at once if they are beyond the profile budget.
  bool wait_available(uint64_t bytes, double max_wait_seconds) const;
  // Bytes reserve() would grant right now.
  [[nodiscard]] uint64_t available() const;
  [[nodiscard]] AdmissionView admission_view() const;
  // The same after make_room(bytes, need).
  [[nodiscard]] AdmissionView admission_view(uint64_t bytes, Need need = Need::kEssential) const;
  [[nodiscard]] MemoryUsage usage() const;
  [[nodiscard]] uint64_t budget() const;
  [[nodiscard]] uint64_t headroom_bytes() const;
  void set_budget(uint64_t budget);

  // "weights 3.98 GiB + state 2.25 GiB + ... of budget 10.6 GiB", for error messages and logs.
  [[nodiscard]] std::string describe() const;

 private:
  friend class Reservation;
  void give_back(MemCategory c, uint64_t bytes, bool taken);
  [[nodiscard]] AdmissionView admission_view_locked() const;
  // What make_room() would set, seen from `v`; and `v` with that headroom.
  [[nodiscard]] uint64_t fitted_headroom(const AdmissionView& v, uint64_t bytes, Need need) const;
  void set_headroom(AdmissionView& v, uint64_t headroom) const;
  [[nodiscard]] bool vetoed_locked() const { return growth_veto_ && usage_.peak != 0; }
  [[nodiscard]] std::string describe_locked(const AdmissionView& view) const;

  mutable std::mutex mu_;
  uint64_t budget_;
  uint64_t headroom_bytes_ = 0;  // in force
  uint64_t full_headroom_bytes_ = 0;
  uint64_t min_headroom_bytes_ = 0;
  uint64_t useful_headroom_bytes_ = 0;  // the minimum for Need::kUseful
  ProbeFn probe_;
  PeerReservedFn peer_reserved_;
  bool growth_veto_ = false;
  std::string veto_reason_;
  MemoryUsage usage_;
  uint64_t taken_ = 0;  // bytes of reservations marked as taken
};

// Human-readable size: "512 MiB", "3.98 GiB".
std::string format_bytes(uint64_t bytes);

}  // namespace sydrix::resource
