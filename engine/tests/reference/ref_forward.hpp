#pragma once
// CPU fp32 reference forward pass (test oracle). Straightforward full-sequence computation from
// position 0 with no KV cache; matmuls go through Accelerate's cblas_sgemm with f16 weights
// widened to f32. Same ExecutionPlan and weights as the engine, independent code path. The
// operators themselves live in ref_ops.hpp; this file only composes them along the plan.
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

// What ExecutionPlan::draft_head makes of rows that it was run for, one after another: `hidden` is
// the normed output of the last layer for each of them, [T, hidden], and `next` the tokens after
// them. A guess goes on from `hidden` of the row before.
struct RefGuesses {
  std::vector<float> hidden;  // [T, hidden], normed
  std::vector<float> logits;  // [T, DraftHead::vocab]
};
RefGuesses ref_draft_head(const runtime::ExecutionPlan& plan, const uint8_t* file_base,
                          std::span<const float> hidden, std::span<const int32_t> next);

// By how much a mixture-of-experts layer decided for the experts of every token (ref::route()). x:
// [T, hidden], what goes into the norm before the FFN.
std::vector<double> route_margins(const runtime::ExecutionPlan& plan, const uint8_t* base,
                                  size_t layer, std::vector<float> x);

}  // namespace sydrix::test
