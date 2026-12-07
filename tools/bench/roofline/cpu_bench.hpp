// CPU side of the roofline microbenchmark: NEON streams/FMA, Accelerate (AMX) SGEMM.
#pragma once

#include <atomic>
#include <cstddef>

#include "bench_common.hpp"

namespace roofline {

struct CpuTopology {
  int performance_cores = 0;
  int efficiency_cores = 0;
};

CpuTopology query_cpu_topology();

// Read bandwidth with 1 thread, all P-cores, and all cores; NEON FP32/FP16 FMA peaks with the
// same thread counts; Accelerate SGEMM (runs on the AMX units).
void cpu_bandwidth(JsonWriter& out, const CpuTopology& topo, size_t bytes);
void cpu_compute(JsonWriter& out, const CpuTopology& topo);

// Contention mode: allocates `bytes`, sets `prepared`, waits for `go`, then `threads`
// P-core-QoS threads stream the buffer until `stop`. Returns bytes/s.
double cpu_sustained_read(size_t bytes, int threads, std::atomic<bool>& prepared,
                          const std::atomic<bool>& go, const std::atomic<bool>& stop);

}  // namespace roofline
