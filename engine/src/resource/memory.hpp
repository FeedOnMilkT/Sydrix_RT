#pragma once

#include <mach/vm_statistics.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace sydrix::resource {

// What a reserved block of memory holds (ADR-007 ①). kNeuralEngine: weights the system wires for
// the Neural Engine; they never show up in this process's footprint.
enum class MemCategory : uint8_t { kWeights, kState, kActivations, kNeuralEngine };
inline constexpr size_t kMemCategoryCount = 4;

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

// What the ledger keeps of one reservation. The ledger owns it, the Reservation points to it, and
// it lives in a std::list so that its place holds while others come and go.
struct HeldBlock {
  HeldBlock(MemCategory c, uint64_t b) : category(c), bytes(b) {}

  const MemCategory category;
  const uint64_t bytes;
  // Until when (core::monotonic_seconds()) the system is known to have handed this memory out.
  // Written by the holder without a lock, read by the ledger under its own.
  std::atomic<double> taken_until{-std::numeric_limits<double>::infinity()};
};

// Bytes granted by MemoryLedger::grant or reserve, returned when the Reservation is destroyed.
// Whoever allocates the memory holds the Reservation for as long as the memory lives.
class Reservation {
 public:
  Reservation() = default;
  Reservation(Reservation&& other) noexcept;
  Reservation& operator=(Reservation&& other) noexcept;
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;
  ~Reservation() { release(); }

  [[nodiscard]] uint64_t bytes() const { return ledger_ != nullptr ? held_->bytes : 0; }

  // Tells the ledger that the system has handed out this memory although it never shows up in the
  // process's footprint (weights the GPU has used, anything the Neural Engine holds), and that it
  // stays out of the system's hands until `until` (the ledger's clock, core::monotonic_seconds()
  // unless set_clock() says otherwise). Before that time the memory does not count as still to be
  // taken from what the system has left; after it, it does again. A later call moves the time
  // forward or back. Weights need such a time because MappedFile maps them MAP_SHARED: once macOS
  // lets go of them they are pages of the file cache, which the reading of reclaimable memory
  // contains (ADR-020). Takes no lock, so it may be called for every token; only a change from not
  // taken to taken tells the ledger's listener. Of two threads the one whose call comes second sees
  // everything that the other did before its own.
  void mark_taken(double until = std::numeric_limits<double>::infinity());

 private:
  friend class MemoryLedger;
  Reservation(MemoryLedger* ledger, std::list<HeldBlock>::iterator held)
      : ledger_(ledger), held_(held) {}
  void release();

  MemoryLedger* ledger_ = nullptr;  // null: holds nothing
  std::list<HeldBlock>::iterator held_{};
};

// The one place that records the memory a Runtime holds (ADR-007 ①) and admits new allocations
// (②): every Metal buffer and the mapped weights are reserved here before they exist, so a
// request that does not fit fails before anything is allocated. Thread-safe (the watchdog reads
// it while the engine thread reserves), except for the set_* calls that say they are not.
class MemoryLedger {
 public:
  using ProbeFn = std::function<SystemMemorySnapshot()>;
  using PeerReservedFn = std::function<uint64_t()>;

  // How far a grant may cut into the headroom (make_room()): for `bytes`, which can be more than
  // the grant itself takes. 0 bytes: not at all, the headroom stays as it is.
  struct Room {
    uint64_t bytes = 0;
    Need need = Need::kEssential;
  };
  struct Part {
    MemCategory category;
    uint64_t bytes = 0;
  };
  // Chooses what to take of `v.available` bytes. Runs under the ledger's lock: it must not call it.
  using SizeFn = std::function<Result<std::vector<Part>>(const AdmissionView& v)>;
  // Called, with no lock of the ledger held, after usage or headroom has changed.
  using ChangeFn = std::function<void()>;

  // budget: the profile's ceiling for everything this runtime holds.
  explicit MemoryLedger(uint64_t budget);

  // Attaches a system memory probe and the headroom to leave to the rest of the system (ADR-007
  // ②), all but `min_headroom_bytes` of which a grant may give up. A model may be allowed a
  // lower minimum than others, for what it cannot run without: `useful_headroom_bytes`, if it is
  // more, is the minimum for the rest. Passing an empty ProbeFn disables system-level admission
  // (profile budget only, used by unit tests).
  void set_system_policy(ProbeFn probe, uint64_t headroom_bytes, uint64_t min_headroom_bytes,
                         uint64_t useful_headroom_bytes = 0);
  // Sets the headroom to what the system can spare next to `bytes` about to be reserved, between
  // the minimum and the full one, and returns it. What a model cannot run without is worth some
  // headroom, and so are the buffers through which the Neural Engine shares prefill; a longer
  // context or a second copy of the weights is not, and since they are reserved without a call to
  // this, they only get what the headroom leaves. 0: the full headroom. The headroom also goes
  // back to the full one when the last reservation is given back.
  uint64_t make_room(uint64_t bytes, Need need = Need::kEssential);
  void set_peer_reserved_probe(PeerReservedFn fn);
  // External veto (e.g., watchdog L1/L2/L3 refusing growth). The watchdog keeps a level for seconds
  // after its cause is gone, so that what this process holds does not swing. It does not bind a
  // process that has never held anything: what the system has free right now decides about that.
  void set_growth_veto(bool veto, std::string reason = {});
  // Who is told when usage or the headroom has changed, or when a reservation has gone from not
  // taken to taken (Reservation::mark_taken); not for a repeated mark_taken(), and not for the
  // veto. The call is made by the thread that made the change, after the ledger's lock is
  // released, and may come from any thread that holds or gives back a reservation, so it must do
  // its own serializing and read the state it reports from the ledger. It must not reserve or give
  // back memory. Not thread-safe: install it once, before the first reservation.
  void set_on_change(ChangeFn fn) { on_change_ = std::move(fn); }
  // Replaces the clock that Reservation::mark_taken times are measured with (default
  // core::monotonic_seconds). For tests; not thread-safe: set it before the first reservation.
  void set_clock(std::function<double()> clock) { clock_ = std::move(clock); }

  // Under one lock: probes the system once, fits the headroom to `room`, asks `size` what to take
  // of what is available, and reserves it: one Reservation per part, in the same order. All or
  // none. An error of `size` is returned as it is; parts that add up to more than is available
  // give kOutOfMemory naming `what` and the current breakdown. If nothing is granted the headroom
  // is what it was before the call.
  Result<std::vector<Reservation>> grant(std::string_view what, const Room& room,
                                         const SizeFn& size);
  // Grants `bytes` if they fit; otherwise kOutOfMemory naming `what` and the current breakdown. A
  // grant of one part that does not touch the headroom.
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
  // Reserved bytes that the system has not handed out yet (AdmissionView::self_uncommitted),
  // without looking at the other processes. 0 without a system probe.
  [[nodiscard]] uint64_t self_uncommitted() const;
  [[nodiscard]] MemoryUsage usage() const;
  [[nodiscard]] uint64_t budget() const;
  [[nodiscard]] uint64_t headroom_bytes() const;
  void set_budget(uint64_t budget);

  // "weights 3.98 GiB + state 2.25 GiB + ... of budget 10.6 GiB", for error messages and logs. It
  // looks again: an error about a grant takes refusal(), or its numbers do not add up.
  [[nodiscard]] std::string describe() const;
  // The error for `bytes` that `v`, what the size function of a grant was shown, has no room for.
  // For a caller whose size function refuses and says more than grant() does by itself.
  [[nodiscard]] Status refusal(std::string_view what, uint64_t bytes, const AdmissionView& v) const;

 private:
  friend class Reservation;
  void give_back(std::list<HeldBlock>::iterator held);
  void notify_changed() const {
    if (on_change_) {
      on_change_();
    }
  }
  [[nodiscard]] AdmissionView admission_view_locked() const;
  // Reserved bytes that neither this process's footprint nor a mark of Reservation::mark_taken
  // accounts for, seen from `snap`.
  [[nodiscard]] uint64_t self_uncommitted_locked(const SystemMemorySnapshot& snap) const;
  // What make_room() would set, seen from `v`; and `v` with that headroom.
  [[nodiscard]] uint64_t fitted_headroom(const AdmissionView& v, uint64_t bytes, Need need) const;
  void set_headroom(AdmissionView& v, uint64_t headroom) const;
  [[nodiscard]] bool vetoed_locked() const { return growth_veto_ && usage_.peak != 0; }
  [[nodiscard]] std::string describe_locked(const AdmissionView& view) const;
  [[nodiscard]] Status refusal_locked(std::string_view what, uint64_t bytes,
                                      const AdmissionView& v) const;

  mutable std::mutex mu_;
  uint64_t budget_;
  std::function<double()> clock_;
  ChangeFn on_change_;
  uint64_t headroom_bytes_ = 0;  // in force
  uint64_t full_headroom_bytes_ = 0;
  uint64_t min_headroom_bytes_ = 0;
  uint64_t useful_headroom_bytes_ = 0;  // the minimum for Need::kUseful
  ProbeFn probe_;
  PeerReservedFn peer_reserved_;
  bool growth_veto_ = false;
  std::string veto_reason_;
  MemoryUsage usage_;
  std::list<HeldBlock> held_;  // one per live Reservation
};

// Human-readable size: "512 MiB", "3.98 GiB".
std::string format_bytes(uint64_t bytes);

}  // namespace sydrix::resource
