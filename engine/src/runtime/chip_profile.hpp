#pragma once

#include <cstdint>

namespace sydrix::runtime {

// Per-chip launch parameters that are free to tune (development-conventions.md §5.2). Kernel
// geometry the shaders are written for (rows per matmul threadgroup, threads per norm row, ...)
// is a contract, not a tunable, and lives in engine/shaders/common/sdx_shared.h.
//
// The defaults are the values used on the only tuned chip, the M2 Pro with a 16-core GPU
// (docs/kb/decisions/bench-roofline-m2pro.md). P2.4 adds the kernel-selection thresholds (GEMV
// vs GEMM by M, split-K chunking) here; deriving the table from roofline.json on other chips is
// development-plan.md §10.1.
struct ChipProfile {
  // Threadgroup width of the elementwise kernels (embed, add, bias, swiglu, rope, kv_store).
  uint32_t elementwise_threads = 256;
};

}  // namespace sydrix::runtime
