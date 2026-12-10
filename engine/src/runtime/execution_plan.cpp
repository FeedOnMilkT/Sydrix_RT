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

Status check_dtype(const format::SdxTensor& t) {
  using format::SdxDtype;
  if (t.shape.size() == 1) {
    if (t.dtype != SdxDtype::kF32) {
      return {Code::kFormat, "1-D tensor \"" + t.name + "\" must be f32"};
    }
    return Status::ok();
  }
  switch (t.dtype) {
    case SdxDtype::kF16:
    case SdxDtype::kQ8_0:
    case SdxDtype::kQ4K:
    case SdxDtype::kQ6K:
      return Status::ok();
    default:
      return {Code::kUnsupported,
              "tensor \"" + t.name + "\": only f16, q8_0, q4_k and q6_k matrices have kernels"};
  }
}

class Binder {
 public:
  explicit Binder(const format::SdxHeader& header) : header_(header) {
    for (const auto& t : header.tensors) {
      by_name_.emplace(t.name, &t);
    }
  }

  // 1-D tensors must be f32; matrices one of the dtypes with matmul / embedding kernels.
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
    if (auto st = check_dtype(t); !st.is_ok()) {
      return st;
    }
    used_.insert(req.name);
    out = {header_.file.data_offset + t.offset, t.bytes, t.dtype, true};
    return Status::ok();
  }

  // A matrix stored whole as `name`, or as row parts `name.part0`, `name.part1`, ... whose
  // rows add up to the required shape (arch-descriptor.md §5).
  Status bind_matrix(const blocks::TensorRequirement& req, MatrixRef& out) {
    out.parts.clear();
    if (by_name_.count(req.name) != 0) {
      if (by_name_.count(req.name + ".part0") != 0) {
        return {Code::kFormat, "\"" + req.name + "\" is stored both whole and as row parts"};
      }
      MatrixPart part{{}, 0, static_cast<uint32_t>(req.shape[0])};
      if (auto st = bind(req, part.w); !st.is_ok()) {
        return st;
      }
      out.parts.push_back(part);
      return Status::ok();
    }
    uint64_t rows = 0;
    for (uint32_t k = 0;; ++k) {
      const std::string name = req.name + ".part" + std::to_string(k);
      const auto it = by_name_.find(name);
      if (it == by_name_.end()) {
        break;
      }
      const auto& shape = it->second->shape;
      if (shape.size() != 2 || shape[1] != req.shape[1] || rows + shape[0] > req.shape[0]) {
        return {Code::kFormat, "row part \"" + name + "\" has shape " + shape_text(shape) +
                                   ", which does not fit " + shape_text(req.shape)};
      }
      MatrixPart part{{}, static_cast<uint32_t>(rows), static_cast<uint32_t>(shape[0])};
      if (auto st = bind({name, shape}, part.w); !st.is_ok()) {
        return st;
      }
      out.parts.push_back(part);
      rows += shape[0];
    }
    if (out.parts.empty()) {
      return {Code::kFormat, "missing tensor \"" + req.name + "\""};
    }
    if (rows != req.shape[0]) {
      return {Code::kFormat, "row parts of \"" + req.name + "\" have " + std::to_string(rows) +
                                 " rows, expected " + std::to_string(req.shape[0])};
    }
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
    plan.lm_head.parts = {{plan.tok_embd, 0, a.vocab_size}};
  } else if (auto st = binder.bind_matrix({"lm_head", {a.vocab_size, hidden}}, plan.lm_head);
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
    const std::unordered_map<std::string, WeightRef*> vectors = {
        {prefix + "attn_norm", &layer.attn_norm},
        {prefix + "attn.qkv_bias", &layer.qkv_bias},
        {prefix + "attn.q_norm", &layer.q_norm},
        {prefix + "attn.k_norm", &layer.k_norm},
        {prefix + "ffn_norm", &layer.ffn_norm}};
    const std::unordered_map<std::string, MatrixRef*> matrices = {
        {prefix + "attn.qkv", &layer.qkv},
        {prefix + "attn.o", &layer.o},
        {prefix + "ffn.gate_up", &layer.gate_up},
        {prefix + "ffn.down", &layer.down}};
    for (const auto& req : reqs) {
      Status st = Status::ok();
      if (const auto v = vectors.find(req.name); v != vectors.end()) {
        st = binder.bind(req, *v->second);
      } else if (const auto m = matrices.find(req.name); m != matrices.end()) {
        st = binder.bind_matrix(req, *m->second);
      } else {
        return Status(Code::kInternal, "no weight slot for " + req.name);
      }
      if (!st.is_ok()) {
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
