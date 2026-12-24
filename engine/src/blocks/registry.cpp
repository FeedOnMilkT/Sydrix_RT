#include "blocks/registry.hpp"

#include <span>
#include <string>
#include <string_view>

#include "blocks/attention/gated_mla.hpp"
#include "blocks/attention/gqa.hpp"
#include "blocks/ffn/dense.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "blocks/ffn/moe.hpp"
#include "blocks/linear_attn/delta_net.hpp"
#include "blocks/linear_attn/mamba2.hpp"

namespace sydrix::blocks {

namespace {

using Factory = Result<std::unique_ptr<Block>> (*)(const core::SubBlockDesc&,
                                                   const core::ArchDescriptor&);

struct Entry {
  std::string_view kind;
  Factory create;
};

constexpr Entry kMixers[] = {{"gqa", &GqaBlock::create},
                             {"swa", &GqaBlock::create},
                             {"gated_mla", &GatedMlaBlock::create},
                             {"kda", &DeltaNetBlock::create},
                             {"gated_delta_net", &DeltaNetBlock::create},
                             {"mamba2", &Mamba2Block::create}};
constexpr Entry kFfns[] = {{"dense_swiglu", &DenseSwigluBlock::create},
                           {"dense", &DenseBlock::create},
                           {"moe", &MoeBlock::create}};

Result<std::unique_ptr<Block>> make(std::span<const Entry> table, const char* role,
                                    const core::SubBlockDesc& desc,
                                    const core::ArchDescriptor& arch) {
  for (const auto& e : table) {
    if (e.kind == desc.kind) {
      return e.create(desc, arch);
    }
  }
  return Status(Code::kUnsupported,
                std::string("no Block implements ") + role + " kind \"" + desc.kind + "\"");
}

}  // namespace

Result<std::unique_ptr<Block>> make_mixer(const core::SubBlockDesc& desc,
                                          const core::ArchDescriptor& arch) {
  return make(kMixers, "mixer", desc, arch);
}

Result<std::unique_ptr<Block>> make_ffn(const core::SubBlockDesc& desc,
                                        const core::ArchDescriptor& arch) {
  return make(kFfns, "ffn", desc, arch);
}

}  // namespace sydrix::blocks
