#pragma once

#include <cstdint>
#include <vector>

#include "blocks/block_types.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// ffn kind "dense_swiglu" (arch-descriptor.md §4): down(silu(gate(x)) * up(x)), gate/up fused.
struct DenseSwigluParams {
  uint32_t intermediate = 0;
};

Result<DenseSwigluParams> parse_dense_swiglu(const core::SubBlockDesc& ffn);

void dense_swiglu_tensors(const DenseSwigluParams& p, uint32_t hidden, uint32_t layer,
                          std::vector<TensorRequirement>& out);

}  // namespace sydrix::blocks
