#include "runtime/execution_plan.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "blocks/registry.hpp"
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
  if (!format::traits(t.dtype).matrix_kernels) {
    return {Code::kUnsupported, "tensor \"" + t.name + "\": no matrix kernels for dtype " +
                                    std::string(format::traits(t.dtype).name)};
  }
  return Status::ok();
}

// A tensor the plan needs: canonical name (arch-descriptor.md §5) and logical shape [out, in].
struct TensorRequirement {
  std::string name;
  std::vector<uint64_t> shape;
};

class Binder final : public blocks::WeightBinder {
 public:
  Binder(const format::SdxHeader& header, ExecutionPlan& plan)
      : header_(header), shapes_(plan.matrix_shapes), head_shapes_(plan.head_shapes) {
    for (const auto& t : header.tensors) {
      by_name_.emplace(t.name, &t);
    }
  }

  // 1-D tensors must be f32; matrices one of the dtypes with matmul / embedding kernels.
  Status bind(const TensorRequirement& req, format::WeightRef& out) {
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

  // Files the part under its shape, so that the backend selects its kernels once, at load.
  void assign_shape(format::MatrixPart& part, uint64_t cols, uint64_t out_width) {
    const format::MatrixShape shape{
        part.w.dtype, part.rows, static_cast<uint32_t>(cols), static_cast<uint32_t>(out_width),
        part.stored_rows != 0 ? part.stored_cols : static_cast<uint32_t>(cols)};
    const auto it = std::find(shapes_.begin(), shapes_.end(), shape);
    part.shape = static_cast<uint32_t>(it - shapes_.begin());
    if (it == shapes_.end()) {
      shapes_.push_back(shape);
    }
  }

  // A matrix stored whole as `name`, or as row parts `name.part0`, `name.part1`, ... whose
  // rows add up to the required shape (arch-descriptor.md §5).
  Status bind_matrix(const TensorRequirement& req, format::MatrixRef& out) {
    out.parts.clear();
    if (by_name_.count(req.name) != 0) {
      if (by_name_.count(req.name + ".part0") != 0) {
        return {Code::kFormat, "\"" + req.name + "\" is stored both whole and as row parts"};
      }
      format::MatrixPart part{{}, 0, static_cast<uint32_t>(req.shape[0])};
      if (auto st = bind(req, part.w); !st.is_ok()) {
        return st;
      }
      assign_shape(part, req.shape[1], req.shape[0]);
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
      format::MatrixPart part{{}, static_cast<uint32_t>(rows), static_cast<uint32_t>(shape[0])};
      if (auto st = bind({name, shape}, part.w); !st.is_ok()) {
        return st;
      }
      assign_shape(part, req.shape[1], req.shape[0]);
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

  Status vector(const std::string& name, uint64_t length, format::WeightRef& out) override {
    return bind({name, {length}}, out);
  }
  Status matrix(const std::string& name, uint64_t rows, uint64_t cols,
                format::MatrixRef& out) override {
    return bind_matrix({name, {rows, cols}}, out);
  }
  void window(uint64_t rows, uint64_t cols, format::MatrixRef& m) override {
    for (auto& part : m.parts) {
      assign_shape(part, cols, rows);
    }
  }
  void heads(format::HeadShape& h) override {
    const auto it = std::find_if(head_shapes_.begin(), head_shapes_.end(), [&](const auto& s) {
      return s.n_heads == h.n_heads && s.n_kv_heads == h.n_kv_heads && s.head_dim == h.head_dim;
    });
    h.shape = static_cast<uint32_t>(it - head_shapes_.begin());
    if (it == head_shapes_.end()) {
      head_shapes_.push_back(h);
    }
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
  std::vector<format::MatrixShape>& shapes_;
  std::vector<format::HeadShape>& head_shapes_;
  std::unordered_map<std::string, const format::SdxTensor*> by_name_;
  std::unordered_set<std::string> used_;
};

// Pre-norms bound here, mixer and FFN created by the registry and binding their own weights.
Result<LayerPlan> build_layer(const core::ArchDescriptor& a, uint32_t i, Binder& binder) {
  const auto& desc = a.layers[i];
  if (desc.post_mixer_norm || desc.post_ffn_norm) {
    return Status(Code::kUnsupported, "post_mixer_norm / post_ffn_norm are not implemented yet");
  }
  LayerPlan L;
  const std::string prefix = "layers." + std::to_string(i) + ".";
  auto mixer = blocks::make_mixer(desc.mixer, a);
  if (!mixer.is_ok()) {
    return mixer.status();
  }
  L.mixer = std::move(mixer.value());
  auto ffn = blocks::make_ffn(desc.ffn, a);
  if (!ffn.is_ok()) {
    return ffn.status();
  }
  L.ffn = std::move(ffn.value());
  if (auto st = binder.vector(prefix + "attn_norm", a.hidden, L.attn_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = L.mixer->bind(binder, i); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "ffn_norm", a.hidden, L.ffn_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = L.ffn->bind(binder, i); !st.is_ok()) {
    return st;
  }
  L.state_bytes_per_position =
      L.mixer->footprint().state_bytes_per_position + L.ffn->footprint().state_bytes_per_position;
  return L;
}

Status split_ffns(const format::AneManifest& split, ExecutionPlan& plan, Binder& binder) {
  if (split.hidden != plan.arch.hidden || split.layers.back().layer >= plan.layers.size()) {
    return {Code::kFormat, "the Neural Engine graphs do not match the model's shape"};
  }
  for (const auto& layer : split.layers) {
    auto& L = plan.layers[layer.layer];
    auto share = L.ffn->without_last_units(split.units, binder);
    if (!share.is_ok()) {
      return share.status();
    }
    L.ffn_shared = true;
    L.ffn_gpu_share = std::move(share.value());
  }
  return Status::ok();
}

}  // namespace

Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header,
                                           const format::AneManifest* split) {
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

  Binder binder(header, plan);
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
    binder.assign_shape(plan.lm_head.parts[0], hidden, a.vocab_size);
  } else if (auto st = binder.bind_matrix({"lm_head", {a.vocab_size, hidden}}, plan.lm_head);
             !st.is_ok()) {
    return st;
  }

  plan.layers.reserve(a.n_layers);
  for (uint32_t i = 0; i < a.n_layers; ++i) {
    auto layer = build_layer(a, i, binder);
    if (!layer.is_ok()) {
      return Status(layer.status().code(),
                    "layer " + std::to_string(i) + ": " + layer.status().message());
    }
    LayerPlan& L = plan.layers.emplace_back(std::move(layer.value()));
    plan.state_bytes_per_position += L.state_bytes_per_position;
    for (const auto* b : {L.mixer.get(), L.ffn.get()}) {
      const auto fp = b->footprint();
      plan.scratch_bytes_per_row = std::max(plan.scratch_bytes_per_row, fp.scratch_bytes_per_row);
      if (fp.rotary_dim != 0) {
        if (plan.rotary_dim != 0 && fp.rotary_dim != plan.rotary_dim) {
          return Status(Code::kUnsupported,
                        "per-layer rotary_dim differences are not supported yet");
        }
        plan.rotary_dim = fp.rotary_dim;
      }
    }
  }
  if (split != nullptr) {
    if (auto st = split_ffns(*split, plan, binder); !st.is_ok()) {
      return st;
    }
  }
  binder.warn_unused();
  return plan;
}

std::vector<float> rope_inv_freq(const ExecutionPlan& plan) {
  const uint32_t rd = plan.rotary_dim;
  std::vector<float> inv(rd / 2);
  const auto theta = static_cast<float>(plan.arch.rope.theta);
  for (uint32_t i = 0; i < inv.size(); ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(rd);
    inv[i] = 1.0F / std::pow(theta, e);
  }
  return inv;
}

}  // namespace sydrix::runtime
