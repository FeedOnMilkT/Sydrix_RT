#pragma once

#include <memory>

#include "blocks/block.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// BlockRegistry (development-plan.md §4): maps a layer's mixer / ffn "kind" to the Block that
// implements it. Unknown kinds fail at load time with kUnsupported; the engine never looks at the
// model name. Adding a kind = one Block file + one row in registry.cpp.
Result<std::unique_ptr<Block>> make_mixer(const core::SubBlockDesc& desc,
                                          const core::ArchDescriptor& arch);
Result<std::unique_ptr<Block>> make_ffn(const core::SubBlockDesc& desc,
                                        const core::ArchDescriptor& arch);

}  // namespace sydrix::blocks
