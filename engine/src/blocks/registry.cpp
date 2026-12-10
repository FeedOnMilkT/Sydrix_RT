#include "blocks/registry.hpp"

#include <string>

namespace sydrix::blocks {

Result<LayerBlocks> resolve_layer(const core::LayerDesc& layer, const core::ArchDescriptor& arch) {
  if (layer.post_mixer_norm || layer.post_ffn_norm) {
    return Status(Code::kUnsupported, "post_mixer_norm / post_ffn_norm are not implemented yet");
  }
  LayerBlocks out;
  if (layer.mixer.kind == "gqa") {
    auto p = parse_gqa(layer.mixer, arch);
    if (!p.is_ok()) {
      return p.status();
    }
    out.mixer_kind = MixerKind::kGqa;
    out.gqa = p.value();
  } else {
    return Status(Code::kUnsupported,
                  "no Block implements mixer kind \"" + layer.mixer.kind + "\"");
  }
  if (layer.ffn.kind == "dense_swiglu") {
    auto p = parse_dense_swiglu(layer.ffn);
    if (!p.is_ok()) {
      return p.status();
    }
    out.ffn_kind = FfnKind::kDenseSwiglu;
    out.swiglu = p.value();
  } else {
    return Status(Code::kUnsupported, "no Block implements ffn kind \"" + layer.ffn.kind + "\"");
  }
  return out;
}

void layer_tensors(const LayerBlocks& blocks, uint32_t hidden, uint32_t index,
                   std::vector<TensorRequirement>& out) {
  const std::string prefix = "layers." + std::to_string(index) + ".";
  out.push_back({prefix + "attn_norm", {hidden}});
  switch (blocks.mixer_kind) {
    case MixerKind::kGqa:
      gqa_tensors(blocks.gqa, hidden, index, out);
      break;
  }
  out.push_back({prefix + "ffn_norm", {hidden}});
  switch (blocks.ffn_kind) {
    case FfnKind::kDenseSwiglu:
      dense_swiglu_tensors(blocks.swiglu, hidden, index, out);
      break;
  }
}

}  // namespace sydrix::blocks
