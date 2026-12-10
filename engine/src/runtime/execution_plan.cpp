#include "runtime/execution_plan.hpp"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "core/log.hpp"

namespace sydrix::runtime {

namespace {

std::string shape_text(const std::vector<uint64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    s += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return s + "]";
}

class Binder {
 public:
  explicit Binder(const format::SdxHeader& header) : header_(header) {
    for (const auto& t : header.tensors) {
      by_name_.emplace(t.name, &t);
    }
  }

  // 1-D tensors must be f32; matrices f16 (the only matrix dtype with kernels in P1).
  Status bind(const blocks::TensorRequirement& req, WeightRef& out) {
    const auto it = by_name_.find(req.name);
    if (it == by_name_.end()) {
      return {Code::kFormat, "missing tensor \"" + req.name + "\""};
    }
    const auto& t = *it->second;
    if (t.shape != req.shape) {
      return {Code::kFormat, "tensor \"" + req.name + "\" has shape " + shape_text(t.shape) +
                                 ", expected " + shape_text(req.shape)};
    }
    const bool vector = req.shape.size() == 1;
    if (vector && t.dtype != format::SdxDtype::kF32) {
      return {Code::kFormat, "1-D tensor \"" + req.name + "\" must be f32"};
    }
    if (!vector && t.dtype != format::SdxDtype::kF16) {
      return {Code::kUnsupported,
              "tensor \"" + req.name + "\": only f16 matrices have kernels so far"};
    }
    used_.insert(req.name);
    out = {header_.file.data_offset + t.offset, t.bytes, t.dtype, true};
    return Status::ok();
  }

  void warn_unused() const {
    for (const auto& t : header_.tensors) {
      if (used_.count(t.name) == 0) {
        log::warn("ignoring tensor \"" + t.name + "\" not required by the ArchDescriptor");
      }
    }
  }

 private:
  const format::SdxHeader& header_;
  std::unordered_map<std::string, const format::SdxTensor*> by_name_;
  std::unordered_set<std::string> used_;
};

}  // namespace

Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header) {
  auto arch = core::parse_arch_descriptor(header.arch);
  if (!arch.is_ok()) {
    return arch.status();
  }
  ExecutionPlan plan;
  plan.arch = std::move(arch.value());
  const auto& a = plan.arch;

  if (a.norm.kind != core::NormKind::kRmsNorm) {
    return Status(Code::kUnsupported, "norm kind layernorm is not implemented yet");
  }
  if (!a.rope.scaling.is_null()) {
    return Status(Code::kUnsupported, "rope scaling is not implemented yet");
  }
  if (a.has_mtp) {
    log::warn("heads.mtp is present but not used yet (single-token decode)");
  }
  if (a.hidden % 4 != 0) {
    return Status(Code::kUnsupported, "hidden must be a multiple of 4 for the matmul kernels");
  }

  Binder binder(header);
  const uint64_t hidden = a.hidden;
  if (auto st = binder.bind({"tok_embd", {a.vocab_size, hidden}}, plan.tok_embd); !st.is_ok()) {
    return st;
  }
  if (a.final_norm) {
    if (auto st = binder.bind({"output_norm", {hidden}}, plan.output_norm); !st.is_ok()) {
      return st;
    }
  }
  if (a.tie_embeddings) {
    plan.lm_head = plan.tok_embd;
  } else if (auto st = binder.bind({"lm_head", {a.vocab_size, hidden}}, plan.lm_head);
             !st.is_ok()) {
    return st;
  }

  plan.layers.reserve(a.n_layers);
  for (uint32_t i = 0; i < a.n_layers; ++i) {
    auto blocks = blocks::resolve_layer(a.layers[i], a);
    if (!blocks.is_ok()) {
      return Status(blocks.status().code(),
                    "layer " + std::to_string(i) + ": " + blocks.status().message());
    }
    LayerPlan layer;
    layer.blocks = blocks.value();
    std::vector<blocks::TensorRequirement> reqs;
    blocks::layer_tensors(layer.blocks, a.hidden, i, reqs);

    const std::string prefix = "layers." + std::to_string(i) + ".";
    const std::unordered_map<std::string, WeightRef*> slots = {
        {prefix + "attn_norm", &layer.attn_norm},    {prefix + "attn.qkv", &layer.qkv},
        {prefix + "attn.qkv_bias", &layer.qkv_bias}, {prefix + "attn.q_norm", &layer.q_norm},
        {prefix + "attn.k_norm", &layer.k_norm},     {prefix + "attn.o", &layer.o},
        {prefix + "ffn_norm", &layer.ffn_norm},      {prefix + "ffn.gate_up", &layer.gate_up},
        {prefix + "ffn.down", &layer.down}};
    for (const auto& req : reqs) {
      const auto slot = slots.find(req.name);
      if (slot == slots.end()) {
        return Status(Code::kInternal, "no weight slot for " + req.name);
      }
      if (auto st = binder.bind(req, *slot->second); !st.is_ok()) {
        return st;
      }
    }

    const auto& g = layer.blocks.gqa;
    const auto inter = layer.blocks.swiglu.intermediate;
    if (g.q_width() % 4 != 0 || inter % 4 != 0) {
      return Status(Code::kUnsupported, "layer " + std::to_string(i) +
                                            ": matmul inner dimensions must be multiples of 4");
    }
    plan.max_qkv_width = std::max(plan.max_qkv_width, g.qkv_width());
    plan.max_q_width = std::max(plan.max_q_width, g.q_width());
    plan.max_head_dim = std::max(plan.max_head_dim, g.head_dim);
    plan.max_intermediate = std::max(plan.max_intermediate, inter);
    plan.kv_bytes_per_token += 2ULL * g.kv_width() * sizeof(uint16_t);
    plan.layers.push_back(layer);
  }
  binder.warn_unused();
  return plan;
}

}  // namespace sydrix::runtime
