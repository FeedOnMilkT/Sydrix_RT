#pragma once

#include <cstdint>
#include <filesystem>

#include "core/status.hpp"
#include "resource/memory.hpp"
#include "runtime/model_source.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"

namespace sydrix::runtime {

// What loading a model and opening one session would take (ADR-007 ③).
struct MemoryEstimate {
  uint32_t max_context = 0;
  uint32_t fit_context = 0;
  uint32_t model_context_length = 0;
  uint64_t weight_bytes = 0;
  uint64_t state_bytes = 0;
  uint64_t state_bytes_per_token = 0;
  uint64_t activations_bytes = 0;
  // What the Neural Engine would hold once weights and session are there: the graphs that
  // AneShare::load() would load with what is left, 0 for none or none that fit. It never costs
  // the session context, so it does not decide `fits`.
  uint64_t neural_engine_bytes = 0;
  uint64_t total_bytes = 0;  // weights, activations, state and the Neural Engine's share
  resource::AdmissionView admission;
  bool fits = false;
};

// Reads only the .sdx header and the calibration data: maps no weights, allocates no GPU memory.
// Starts from find_model(), as Model::load() does, and sizes the session with the same code as
// Session::create(), against the runtime's budget and the live system memory.
Result<MemoryEstimate> estimate_memory(const Runtime& runtime,
                                       const std::filesystem::path& sdx_path,
                                       const LoadOptions& load, const SessionOptions& options);

}  // namespace sydrix::runtime
