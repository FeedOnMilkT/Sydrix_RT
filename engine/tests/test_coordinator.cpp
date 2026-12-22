// Machine-wide registry and GPU slot across processes (ADR-007 ⑥).
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

#include "resource/coordinator.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::test::kMiB;

}  // namespace

TEST_CASE("coordinator: flock registry prunes dead PIDs and serializes the GPU slot") {
  using sydrix::resource::MachineCoordinator;

  const auto run_dir = sydrix::test::test_tmp_dir() / "coord_test";
  std::error_code ec;
  std::filesystem::remove_all(run_dir, ec);

  // Two distinct live PIDs (self and parent) simulate two concurrent processes sharing run_dir.
  const int32_t pid_a = static_cast<int32_t>(getpid());
  const int32_t pid_b = static_cast<int32_t>(getppid());
  MachineCoordinator coord_a(run_dir, pid_a);
  MachineCoordinator coord_b(run_dir, pid_b);

  // Seed a dead PID row in memory.json and verify it gets pruned automatically.
  {
    std::ofstream out(coord_a.registry_path(), std::ios::trunc);
    out << R"({"version":1,"processes":[{"pid":999999,"command":"dead","reserved_bytes":100,"uncommitted_bytes":100,"holding_gpu_slot":true,"updated_at":0}]})";
  }
  CHECK(coord_a.live_processes().empty());

  // A slot holder that exited but was not reaped by its parent must not block anyone either.
  {
    const pid_t child = fork();
    if (child == 0) {
      _exit(0);
    }
    siginfo_t info{};
    CHECK(waitid(P_PID, static_cast<id_t>(child), &info, WEXITED | WNOWAIT) == 0);
    std::ofstream(coord_a.registry_path(), std::ios::trunc)
        << R"({"version":1,"processes":[{"pid":)" << child
        << R"(,"command":"zombie","reserved_bytes":100,"uncommitted_bytes":100,"holding_gpu_slot":true,"updated_at":0}]})";
    CHECK(kill(child, 0) == 0);
    CHECK(coord_a.live_processes().empty());
    auto lease = coord_a.acquire_gpu_slot(0);
    CHECK(lease.is_ok());
    CHECK(waitpid(child, nullptr, 0) == child);
  }

  // A acquires the GPU slot; B sees it busy when wait=0.
  auto lease_a = coord_a.acquire_gpu_slot(0);
  CHECK(lease_a.is_ok());
  coord_a.update_usage(500 * kMiB, 200 * kMiB);
  CHECK(coord_b.peer_uncommitted_bytes() == 200 * kMiB);

  // Re-entrant within the same PID succeeds.
  auto lease_a2 = coord_a.acquire_gpu_slot(0);
  CHECK(lease_a2.is_ok());

  // Different PID fails immediately with wait=0.
  auto lease_b_fail = coord_b.acquire_gpu_slot(0);
  CHECK(!lease_b_fail.is_ok());
  CHECK(lease_b_fail.status().code() == Code::kDevice);

  // B with wait=3 blocks until A releases its leases in a background thread.
  std::thread releaser([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    lease_a2.value().release();
    lease_a.value().release();
  });
  auto lease_b_ok = coord_b.acquire_gpu_slot(3);
  releaser.join();
  REQUIRE(lease_b_ok.is_ok());
  lease_b_ok.value().release();
}
