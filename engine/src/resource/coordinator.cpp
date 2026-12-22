#include "resource/coordinator.hpp"

#include <fcntl.h>
#include <libproc.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <nlohmann/json.hpp>
#include <thread>
#include <utility>

#include "core/log.hpp"

namespace sydrix::resource {

namespace {

// An exited process whose parent has not reaped it yet. Its memory and GPU work are gone, but
// kill(pid, 0) still succeeds.
bool pid_is_zombie(int32_t pid) {
  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
  struct kinfo_proc info{};
  size_t len = sizeof(info);
  return sysctl(mib, 4, &info, &len, nullptr, 0) == 0 && len == sizeof(info) &&
         info.kp_proc.p_stat == SZOMB;
}

bool pid_is_alive(int32_t pid) {
  if (pid <= 0 || pid_is_zombie(pid)) {
    return false;
  }
  if (kill(static_cast<pid_t>(pid), 0) == 0) {
    return true;
  }
  return errno == EPERM;
}

std::string current_command_name(int32_t pid) {
  char buf[PROC_PIDPATHINFO_MAXSIZE] = {};
  if (proc_name(pid, buf, static_cast<uint32_t>(sizeof(buf))) > 0 && buf[0] != '\0') {
    return std::string(buf);
  }
  return "sydrix";
}

int64_t unix_now() { return static_cast<int64_t>(std::time(nullptr)); }

}  // namespace

GpuSlotLease::GpuSlotLease(GpuSlotLease&& other) noexcept
    : coordinator_(std::exchange(other.coordinator_, nullptr)) {}

GpuSlotLease& GpuSlotLease::operator=(GpuSlotLease&& other) noexcept {
  if (this != &other) {
    release();
    coordinator_ = std::exchange(other.coordinator_, nullptr);
  }
  return *this;
}

void GpuSlotLease::release() {
  if (coordinator_ != nullptr) {
    coordinator_->release_gpu_slot();
    coordinator_ = nullptr;
  }
}

void MachineCoordinator::LockedState::unlock() {
  if (lock_fd >= 0) {
    flock(lock_fd, LOCK_UN);
    close(lock_fd);
    lock_fd = -1;
  }
}

std::filesystem::path MachineCoordinator::default_run_dir() {
  if (const char* home = std::getenv("SYDRIX_HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / "run";
  }
  if (const char* user_home = std::getenv("HOME"); user_home != nullptr && user_home[0] != '\0') {
    return std::filesystem::path(user_home) / ".sydrix" / "run";
  }
  return std::filesystem::temp_directory_path() / "sydrix-run";
}

uint32_t MachineCoordinator::resolve_wait_seconds(uint32_t configured_seconds) {
  if (configured_seconds > 0) {
    return configured_seconds;
  }
  if (const char* env = std::getenv("SYDRIX_MEMORY_WAIT"); env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long val = std::strtoul(env, &end, 10);
    if (end != env && *end == '\0') {
      return static_cast<uint32_t>(std::min<unsigned long>(val, 86400UL));
    }
  }
  return 0;
}

MachineCoordinator::MachineCoordinator(std::filesystem::path run_dir, int32_t self_pid)
    : run_dir_(run_dir.empty() ? default_run_dir() : std::move(run_dir)),
      lock_path_(run_dir_ / "memory.lock"),
      registry_path_(run_dir_ / "memory.json"),
      self_pid_(self_pid > 0 ? self_pid : static_cast<int32_t>(getpid())),
      command_(current_command_name(self_pid_)) {
  std::error_code ec;
  std::filesystem::create_directories(run_dir_, ec);
}

MachineCoordinator::~MachineCoordinator() { remove_self(); }

Result<MachineCoordinator::LockedState> MachineCoordinator::lock_and_load() const {
  std::error_code ec;
  std::filesystem::create_directories(run_dir_, ec);

  int fd = open(lock_path_.c_str(), O_CREAT | O_RDWR, 0644);
  if (fd < 0) {
    return Status(Code::kIo, "failed to open coordinator lock " + lock_path_.string());
  }
  while (flock(fd, LOCK_EX) != 0) {
    if (errno == EINTR) {
      continue;
    }
    close(fd);
    return Status(Code::kIo, "failed to flock " + lock_path_.string());
  }

  LockedState st;
  st.lock_fd = fd;

  std::ifstream in(registry_path_);
  if (in.is_open()) {
    try {
      const auto j = nlohmann::json::parse(in);
      if (j.is_object() && j.contains("processes") && j["processes"].is_array()) {
        for (const auto& item : j["processes"]) {
          if (!item.is_object()) {
            continue;
          }
          ProcessRecord r;
          r.pid = item.value("pid", 0);
          if (!pid_is_alive(r.pid)) {
            continue;  // Prune dead processes automatically (ADR-007 ⑥).
          }
          r.command = item.value("command", std::string("sydrix"));
          r.reserved_bytes = item.value("reserved_bytes", uint64_t{0});
          r.uncommitted_bytes = item.value("uncommitted_bytes", uint64_t{0});
          r.holding_gpu_slot = item.value("holding_gpu_slot", false);
          r.updated_at = item.value("updated_at", int64_t{0});
          st.records.push_back(std::move(r));
        }
      }
    } catch (...) {
      // Corrupt JSON: treat as empty and rewrite cleanly on next save.
      st.records.clear();
    }
  }
  return st;
}

Status MachineCoordinator::save_locked(const LockedState& state) const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& r : state.records) {
    arr.push_back({{"pid", r.pid},
                   {"command", r.command},
                   {"reserved_bytes", r.reserved_bytes},
                   {"uncommitted_bytes", r.uncommitted_bytes},
                   {"holding_gpu_slot", r.holding_gpu_slot},
                   {"updated_at", r.updated_at}});
  }
  const nlohmann::json root = {{"version", 1}, {"processes", std::move(arr)}};
  const auto tmp = run_dir_ / ("memory.json.tmp." + std::to_string(self_pid_));
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out.is_open()) {
      return Status(Code::kIo, "failed to write " + tmp.string());
    }
    out << root.dump(2) << '\n';
    out.flush();
    if (!out.good()) {
      return Status(Code::kIo, "failed to flush " + tmp.string());
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp, registry_path_, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return Status(Code::kIo, "failed to rename coordinator registry: " + ec.message());
  }
  return Status::ok();
}

void MachineCoordinator::update_usage(uint64_t reserved_bytes, uint64_t uncommitted_bytes) {
  std::lock_guard lock(mu_);
  last_reserved_ = reserved_bytes;
  last_uncommitted_ = uncommitted_bytes;
  auto loaded = lock_and_load();
  if (!loaded.is_ok()) {
    return;
  }
  auto& st = loaded.value();
  auto it = std::find_if(st.records.begin(), st.records.end(),
                         [this](const ProcessRecord& r) { return r.pid == self_pid_; });
  const bool holding = local_slot_refs_ > 0;
  if (reserved_bytes == 0 && uncommitted_bytes == 0 && !holding) {
    if (it != st.records.end()) {
      st.records.erase(it);
      (void)save_locked(st);
    }
    registered_ = false;
    return;
  }
  ProcessRecord rec{self_pid_, command_, reserved_bytes, uncommitted_bytes, holding, unix_now()};
  if (it != st.records.end()) {
    *it = std::move(rec);
  } else {
    st.records.push_back(std::move(rec));
  }
  registered_ = true;
  (void)save_locked(st);
}

void MachineCoordinator::remove_self() {
  std::lock_guard lock(mu_);
  if (!registered_ && local_slot_refs_ == 0) {
    return;
  }
  auto loaded = lock_and_load();
  if (!loaded.is_ok()) {
    return;
  }
  auto& st = loaded.value();
  const auto before = st.records.size();
  st.records.erase(std::remove_if(st.records.begin(), st.records.end(),
                                  [this](const ProcessRecord& r) { return r.pid == self_pid_; }),
                   st.records.end());
  if (st.records.size() != before) {
    (void)save_locked(st);
  }
  local_slot_refs_ = 0;
  registered_ = false;
}

uint64_t MachineCoordinator::peer_uncommitted_bytes() const {
  auto loaded = lock_and_load();
  if (!loaded.is_ok()) {
    return 0;
  }
  uint64_t sum = 0;
  for (const auto& r : loaded.value().records) {
    if (r.pid != self_pid_) {
      sum += r.uncommitted_bytes;
    }
  }
  return sum;
}

std::vector<ProcessRecord> MachineCoordinator::live_processes() const {
  auto loaded = lock_and_load();
  if (!loaded.is_ok()) {
    return {};
  }
  return loaded.value().records;
}

Result<GpuSlotLease> MachineCoordinator::acquire_gpu_slot(uint32_t wait_seconds) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(wait_seconds);
  bool logged_wait = false;

  while (true) {
    int32_t holder_pid = 0;
    std::string holder_cmd;
    {
      std::lock_guard lock(mu_);
      if (local_slot_refs_ > 0) {
        ++local_slot_refs_;
        return GpuSlotLease(this);
      }
      auto loaded = lock_and_load();
      if (!loaded.is_ok()) {
        // Degrade gracefully if registry dir is unwritable (e.g., restricted sandbox).
        ++local_slot_refs_;
        return GpuSlotLease(this);
      }
      auto& st = loaded.value();
      auto other = std::find_if(
          st.records.begin(), st.records.end(),
          [this](const ProcessRecord& r) { return r.pid != self_pid_ && r.holding_gpu_slot; });
      if (other == st.records.end()) {
        // Slot is free: claim it atomically under flock.
        auto self_it = std::find_if(st.records.begin(), st.records.end(),
                                    [this](const ProcessRecord& r) { return r.pid == self_pid_; });
        ProcessRecord rec{self_pid_, command_, last_reserved_, last_uncommitted_, true, unix_now()};
        if (self_it != st.records.end()) {
          *self_it = std::move(rec);
        } else {
          st.records.push_back(std::move(rec));
        }
        (void)save_locked(st);
        ++local_slot_refs_;
        registered_ = true;
        return GpuSlotLease(this);
      }
      holder_pid = other->pid;
      holder_cmd = other->command;
    }

    if (wait_seconds == 0 || std::chrono::steady_clock::now() >= deadline) {
      return Status(
          Code::kDevice,
          "GPU heavy-task slot is held by PID " + std::to_string(holder_pid) + " (" + holder_cmd +
              "); retry with SYDRIX_MEMORY_WAIT=600 or stop it with scripts/dev gpu-stop");
    }
    if (!logged_wait) {
      logged_wait = true;
      log::info("waiting up to " + std::to_string(wait_seconds) +
                " s for GPU heavy-task slot held by PID " + std::to_string(holder_pid) + " (" +
                holder_cmd + ")");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
}

void MachineCoordinator::release_gpu_slot() {
  std::lock_guard lock(mu_);
  if (local_slot_refs_ == 0) {
    return;
  }
  --local_slot_refs_;
  if (local_slot_refs_ > 0) {
    return;
  }
  auto loaded = lock_and_load();
  if (!loaded.is_ok()) {
    return;
  }
  auto& st = loaded.value();
  auto it = std::find_if(st.records.begin(), st.records.end(),
                         [this](const ProcessRecord& r) { return r.pid == self_pid_; });
  if (it != st.records.end()) {
    if (last_reserved_ == 0 && last_uncommitted_ == 0) {
      st.records.erase(it);
      registered_ = false;
    } else {
      it->holding_gpu_slot = false;
      it->updated_at = unix_now();
    }
    (void)save_locked(st);
  }
}

}  // namespace sydrix::resource
