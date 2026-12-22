#pragma once

#include <sys/types.h>

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/status.hpp"

namespace sydrix::resource {

struct ProcessRecord {
  int32_t pid = 0;
  std::string command;
  uint64_t reserved_bytes = 0;
  uint64_t uncommitted_bytes = 0;
  bool holding_gpu_slot = false;
  int64_t updated_at = 0;
};

class MachineCoordinator;

// RAII lease on the machine-wide GPU heavy-task slot (ADR-007 ⑥). Released on destruction.
class GpuSlotLease {
 public:
  GpuSlotLease() = default;
  GpuSlotLease(GpuSlotLease&& other) noexcept;
  GpuSlotLease& operator=(GpuSlotLease&& other) noexcept;
  GpuSlotLease(const GpuSlotLease&) = delete;
  GpuSlotLease& operator=(const GpuSlotLease&) = delete;
  ~GpuSlotLease() { release(); }

  void release();
  [[nodiscard]] bool held() const { return coordinator_ != nullptr; }

 private:
  friend class MachineCoordinator;
  explicit GpuSlotLease(MachineCoordinator* coord) : coordinator_(coord) {}

  MachineCoordinator* coordinator_ = nullptr;
};

// Coordinates memory reservations and the single machine-wide GPU heavy-task slot across all
// Sydrix processes via $SYDRIX_HOME/run/memory.json guarded by flock() (ADR-007 ⑥).
class MachineCoordinator {
 public:
  // Uses `run_dir` if non-empty, otherwise $SYDRIX_HOME/run (default ~/.sydrix/run).
  explicit MachineCoordinator(std::filesystem::path run_dir = {}, int32_t self_pid = 0);
  ~MachineCoordinator();
  MachineCoordinator(const MachineCoordinator&) = delete;
  MachineCoordinator& operator=(const MachineCoordinator&) = delete;

  // Resolves $SYDRIX_HOME/run (or ~/.sydrix/run).
  static std::filesystem::path default_run_dir();
  // Resolves effective wait seconds: explicit > 0 wins, else $SYDRIX_MEMORY_WAIT, else 0.
  static uint32_t resolve_wait_seconds(uint32_t configured_seconds);

  // Registers/updates this process's reserved bytes in memory.json.
  void update_usage(uint64_t reserved_bytes, uint64_t uncommitted_bytes = 0);

  // Sum of uncommitted_bytes held by other live Sydrix processes (for MemoryLedger admission).
  [[nodiscard]] uint64_t peer_uncommitted_bytes() const;

  // Snapshot of all live registered processes (dead PIDs pruned via kill(pid, 0)).
  [[nodiscard]] std::vector<ProcessRecord> live_processes() const;

  // Acquires the single machine-wide GPU heavy-task slot (re-entrant within the same PID).
  // If held by another live PID, waits up to `wait_seconds` (0 = fail immediately).
  Result<GpuSlotLease> acquire_gpu_slot(uint32_t wait_seconds);

  [[nodiscard]] const std::filesystem::path& registry_path() const { return registry_path_; }

 private:
  friend class GpuSlotLease;
  void release_gpu_slot();

  struct LockedState {
    int lock_fd = -1;
    std::vector<ProcessRecord> records;
    LockedState() = default;
    LockedState(LockedState&& other) noexcept
        : lock_fd(std::exchange(other.lock_fd, -1)), records(std::move(other.records)) {}
    LockedState& operator=(LockedState&& other) noexcept {
      if (this != &other) {
        unlock();
        lock_fd = std::exchange(other.lock_fd, -1);
        records = std::move(other.records);
      }
      return *this;
    }
    LockedState(const LockedState&) = delete;
    LockedState& operator=(const LockedState&) = delete;
    ~LockedState() { unlock(); }
    void unlock();
  };

  // Locks memory.lock, reads memory.json, and prunes dead PIDs.
  Result<LockedState> lock_and_load() const;
  Status save_locked(const LockedState& state) const;
  void remove_self();

  std::filesystem::path run_dir_;
  std::filesystem::path lock_path_;
  std::filesystem::path registry_path_;
  int32_t self_pid_ = 0;
  std::string command_;

  mutable std::mutex mu_;
  uint32_t local_slot_refs_ = 0;
  uint64_t last_reserved_ = 0;
  uint64_t last_uncommitted_ = 0;
  bool registered_ = false;
};

}  // namespace sydrix::resource
