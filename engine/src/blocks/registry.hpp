#pragma once

#include <cstdint>
#include <vector>

#include "blocks/attention/gqa.hpp"
#include "blocks/block_types.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// BlockRegistry (development-plan.md §4): maps a layer's mixer/ffn "kind" to its implementation.
// Unknown kinds fail at load time with kUnsupported; the engine never looks at the model name.

enum class MixerKind : uint8_t { kGqa };
enum class FfnKind : uint8_t { kDenseSwiglu };

struct LayerBlocks {
  MixerKind mixer_kind = MixerKind::kGqa;
  GqaParams gqa;
  FfnKind ffn_kind = FfnKind::kDenseSwiglu;
  DenseSwigluParams swiglu;
};

Result<LayerBlocks> resolve_layer(const core::LayerDesc& layer, const core::ArchDescriptor& arch);

// Every tensor layer `index` needs, including its pre-norms.
void layer_tensors(const LayerBlocks& blocks, uint32_t hidden, uint32_t index,
                   std::vector<TensorRequirement>& out);

}  // namespace sydrix::blocks
