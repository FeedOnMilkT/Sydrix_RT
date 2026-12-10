#pragma once

#include <cstdint>
#include <vector>

#include "blocks/block_types.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kind "gqa" (arch-descriptor.md §4): grouped-query attention with optional per-head
// QK RMSNorm and QKV bias, rotary embedding from ArchDescriptor::rope, KV cache in StatePool.
struct GqaParams {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t rotary_dim = 0;  // resolved: rope.rotary_dim or head_dim; 0 when rope.kind == none
  bool qk_norm = false;
  bool bias = false;

  [[nodiscard]] uint32_t q_width() const { return n_heads * head_dim; }
  [[nodiscard]] uint32_t kv_width() const { return n_kv_heads * head_dim; }
  [[nodiscard]] uint32_t qkv_width() const { return q_width() + 2 * kv_width(); }
};

// Largest head_dim the attention kernel handles (8 values per SIMD lane).
inline constexpr uint32_t kMaxHeadDim = 256;

// Parses and validates the "gqa" parameters, including the limits of the current kernels
// (kUnsupported) — Block::validate() in development-plan.md §4.
Result<GqaParams> parse_gqa(const core::SubBlockDesc& mixer, const core::ArchDescriptor& arch);

void gqa_tensors(const GqaParams& p, uint32_t hidden, uint32_t layer,
                 std::vector<TensorRequirement>& out);

}  // namespace sydrix::blocks
