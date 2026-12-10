#pragma once
// CPU fp32 reference forward pass (test oracle). Straightforward full-sequence computation from
// position 0 with no KV cache; matmuls go through Accelerate's cblas_sgemm with f16 weights
// widened to f32. Same ExecutionPlan and weights as the engine, independent code path.
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "runtime/execution_plan.hpp"

namespace sydrix::test {

struct RefOutput {
  std::map<std::string, std::vector<float>> taps;  // same names as metal::ForwardTap, [T, hidden]
  std::vector<float> logits;                       // [T, vocab]
};

RefOutput ref_forward(const runtime::ExecutionPlan& plan, const uint8_t* file_base,
                      std::span<const int32_t> tokens, bool want_taps);

// Cosine similarity of two equally sized vectors (double accumulation).
double cosine(std::span<const float> a, std::span<const float> b);

// Smallest per-row cosine of [rows, width] matrices.
double min_row_cosine(std::span<const float> a, std::span<const float> b, size_t width);

}  // namespace sydrix::test
