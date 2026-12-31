#include "runtime/execution_plan.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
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

Status check_dtype(const format::SdxTensor& t, bool f32) {
  using format::SdxDtype;
  if (f32) {
    if (t.dtype != SdxDtype::kF32) {
      return {Code::kFormat, "tensor \"" + t.name + "\" must be f32"};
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
      : header_(header), needs_(plan.kernels) {
    for (const auto& t : header.tensors) {
      by_name_.emplace(t.name, &t);
    }
  }

  // 1-D tensors (and with `f32` a matrix) must be f32; other matrices one of the dtypes with matmul
  // / embedding kernels.
  Status bind(const TensorRequirement& req, format::WeightRef& out, bool f32 = false) {
    const auto it = by_name_.find(req.name);
    if (it == by_name_.end()) {
      return {Code::kFormat, "missing tensor \"" + req.name + "\""};
    }
    const auto& t = *it->second;
    if (t.shape != req.shape) {
      return {Code::kFormat, "tensor \"" + req.name + "\" has shape " + shape_text(t.shape) +
                                 ", expected " + shape_text(req.shape)};
    }
    if (auto st = check_dtype(t, f32 || t.shape.size() == 1); !st.is_ok()) {
      return st;
    }
    used_.insert(req.name);
    out = {header_.file.data_offset + t.offset, t.bytes, t.dtype, true};
    end_ = std::max(end_, out.offset + t.bytes);
    return Status::ok();
  }

  // Files the part under its shape, so that the backend selects its kernels once, at load.
  void assign_shape(format::MatrixPart& part, uint64_t cols, uint64_t out_width,
                    format::MatrixUse use = format::MatrixUse::kDense) {
    file_shape(part, {.dtype = part.w.dtype,
                      .rows = part.rows,
                      .cols = static_cast<uint32_t>(cols),
                      .out_width = static_cast<uint32_t>(out_width),
                      .stored_cols =
                          part.stored_rows != 0 ? part.stored_cols : static_cast<uint32_t>(cols),
                      .in_width = static_cast<uint32_t>(cols),
                      .use = use});
  }
  void file_shape(format::MatrixPart& part, const format::MatrixShape& shape) {
    auto& shapes = needs_.matrix_shapes;
    const auto it = std::ranges::find(shapes, shape);
    part.shape = static_cast<uint32_t>(it - shapes.begin());
    if (it == shapes.end()) {
      shapes.push_back(shape);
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
  Status f32_matrix(const std::string& name, uint64_t rows, uint64_t cols,
                    format::WeightRef& out) override {
    return bind({name, {rows, cols}}, out, /*f32=*/true);
  }
  Status experts(const std::string& name, uint32_t n_experts, uint32_t rows, uint32_t cols,
                 format::MatrixUse use, format::MatrixPart& out) override {
    out = {.w = {}, .row0 = 0, .rows = rows, .stored_rows = n_experts * rows, .stored_cols = cols};
    if (auto st = bind({name, {out.stored_rows, cols}}, out.w); !st.is_ok()) {
      return st;
    }
    assign_shape(out, cols, rows, use);
    return Status::ok();
  }
  Status grouped(const std::string& name, const format::GroupedShape& g,
                 format::MatrixPart& out) override {
    out = {.w = {},
           .row0 = 0,
           .rows = g.rows,
           .stored_rows = g.groups * g.rows,
           .stored_cols = g.cols};
    if (auto st = bind({name, {out.stored_rows, g.cols}}, out.w); !st.is_ok()) {
      return st;
    }
    file_shape(out, {.dtype = out.w.dtype,
                     .rows = g.rows,
                     .cols = g.cols,
                     .out_width = g.groups * g.rows,
                     .stored_cols = g.cols,
                     .in_width = g.groups * g.in_part,
                     .groups = g.groups});
    return Status::ok();
  }
  void uses(const backends::metal::OpFamily& ops) override { needs_.add(ops); }
  void heads(format::HeadShape& h) override {
    auto& heads = needs_.head_shapes;
    const auto it = std::ranges::find_if(heads, [&](const auto& s) {
      return s.n_heads == h.n_heads && s.n_kv_heads == h.n_kv_heads && s.head_dim == h.head_dim;
    });
    h.shape = static_cast<uint32_t>(it - heads.begin());
    if (it == heads.end()) {
      heads.push_back(h);
    }
  }

  void warn_unused() const {
    size_t mtp = 0;
    for (const auto& t : header_.tensors) {
      if (used_.count(t.name) != 0) {
        continue;
      }
      if (t.name.starts_with("mtp.")) {
        ++mtp;
      } else {
        log::warn("ignoring tensor \"" + t.name + "\" not required by the ArchDescriptor");
      }
    }
    if (mtp != 0) {
      log::info("not using the " + std::to_string(mtp) + " tensors of the MTP head");
    }
  }

  // Where the last bound tensor ends in the file.
  [[nodiscard]] uint64_t end() const { return end_; }

 private:
  const format::SdxHeader& header_;
  backends::metal::KernelNeeds& needs_;
  std::unordered_map<std::string, const format::SdxTensor*> by_name_;
  std::unordered_set<std::string> used_;
  uint64_t end_ = 0;
};

// Pre-norms bound here, mixer and FFN created by the registry and binding their own weights. A
// sub-block that the descriptor does not have gets neither a Block nor a norm.
Result<LayerPlan> build_layer(const core::ArchDescriptor& a, const core::LayerDesc& desc,
                              const std::string& prefix, Binder& binder) {
  if (desc.post_mixer_norm || desc.post_ffn_norm) {
    return Status(Code::kUnsupported, "post_mixer_norm / post_ffn_norm are not implemented yet");
  }
  LayerPlan L;
  if (desc.mixer.present()) {
    auto mixer = blocks::make_mixer(desc.mixer, a);
    if (!mixer.is_ok()) {
      return mixer.status();
    }
    L.mixer = std::move(mixer.value());
    if (auto st = binder.vector(prefix + "attn_norm", a.hidden, L.attn_norm); !st.is_ok()) {
      return st;
    }
    if (auto st = L.mixer->bind(binder, prefix); !st.is_ok()) {
      return st;
    }
  }
  if (desc.ffn.present()) {
    auto ffn = blocks::make_ffn(desc.ffn, a);
    if (!ffn.is_ok()) {
      return ffn.status();
    }
    L.ffn = std::move(ffn.value());
    if (auto st = binder.vector(prefix + "ffn_norm", a.hidden, L.ffn_norm); !st.is_ok()) {
      return st;
    }
    if (auto st = L.ffn->bind(binder, prefix); !st.is_ok()) {
      return st;
    }
  }
  L.each_block([&](const blocks::Block& b) {
    L.state_bytes_per_position += b.footprint().state_bytes_per_position;
  });
  return L;
}

// Finds or adds the layer's rotary table.
void place_rope(LayerPlan& L, ExecutionPlan& plan) {
  if (L.mixer == nullptr) {
    return;
  }
  const auto rope = L.mixer->footprint().rope;
  if (rope.rotary_dim == 0) {
    return;
  }
  for (const auto& known : plan.ropes) {
    if (known == rope) {
      return;
    }
    L.rope_offset += known.rotary_dim / 2;
  }
  plan.ropes.push_back(rope);
}

// Adds what the layer's Blocks need to the plan's sums and maxima.
void account(LayerPlan& L, ExecutionPlan& plan) {
  plan.state_bytes_per_position += L.state_bytes_per_position;
  L.kept_offset = plan.kept_bytes_per_token;
  L.each_block([&](const blocks::Block& b) {
    const auto fp = b.footprint();
    plan.carry_bytes += fp.carry_bytes;
    plan.kept_bytes_per_token += fp.kept_bytes_per_token;
    plan.half_input_rows = std::min(plan.half_input_rows, fp.half_input_rows);
    plan.prefill_rows = std::max(plan.prefill_rows, std::min(fp.full_speed_rows, kMaxPrefillRows));
  });
  place_rope(L, plan);
}

// The MTP block of the file, as far as drafts can use it: without one the model takes them all the
// same.
Status build_draft_head(ExecutionPlan& plan, Binder& binder) {
  const auto& a = plan.arch;
  if (a.mtp_layers.size() != 1) {
    log::info(std::to_string(a.mtp_layers.size()) +
              " MTP blocks in the file: drafts come from the context only");
    return Status::ok();
  }
  // Attention reads a window here, whatever it does in training.
  auto desc = a.mtp_layers.front();
  if (desc.mixer.kind == "gqa") {
    desc.mixer.kind = "swa";
    desc.mixer.params["kind"] = "swa";
    desc.mixer.params["window"] = DraftHead::kWindow;
  }
  const std::string prefix = "mtp.0.";
  auto layer = build_layer(a, desc, prefix, binder);
  if (!layer.is_ok()) {
    return layer.status();
  }
  DraftHead head{.layer = std::move(layer.value())};
  bool fits = head.layer.mixer != nullptr && head.layer.ffn != nullptr;
  head.layer.each_block([&](const blocks::Block& b) {
    const auto fp = b.footprint();
    fits = fits && fp.carry_bytes == 0 && fp.half_input_rows >= plan.draft_rows &&
           (fp.state_bytes_per_position == 0 || fp.state_window != 0);
  });
  if (!fits) {
    log::warn("not using the MTP block: it is not of a kind that drafts can use");
    return Status::ok();
  }
  const uint64_t hidden = a.hidden;
  if (auto st = binder.vector(prefix + "enorm", hidden, head.embd_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "hnorm", hidden, head.hidden_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "norm", hidden, head.norm); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.matrix(prefix + "eh_proj", hidden, 2 * hidden, head.proj); !st.is_ok()) {
    return st;
  }
  head.vocab = std::min(a.vocab_size, DraftHead::kVocab);
  format::append_rows(plan.lm_head, a.hidden, 0, head.vocab, 0, head.lm_head);
  for (auto& part : head.lm_head.parts) {
    binder.assign_shape(part, hidden, head.vocab);
  }
  place_rope(head.layer, plan);
  plan.draft_head = std::move(head);
  return Status::ok();
}

}  // namespace

Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header, bool draft_head) {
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
  if (a.hidden % 4 != 0) {
    return Status(Code::kUnsupported, "hidden must be a multiple of 4 for the matmul kernels");
  }

  Binder binder(header, plan);
  const uint64_t hidden = a.hidden;
  if (auto st = binder.bind({"tok_embd", {a.vocab_size, hidden}}, plan.tok_embd); !st.is_ok()) {
    return st;
  }
  plan.kernels.tables = {plan.tok_embd.dtype};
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
    auto layer = build_layer(a, a.layers[i], "layers." + std::to_string(i) + ".", binder);
    if (!layer.is_ok()) {
      return Status(layer.status().code(),
                    "layer " + std::to_string(i) + ": " + layer.status().message());
    }
    account(plan.layers.emplace_back(std::move(layer.value())), plan);
  }
  const bool can_go_back = std::ranges::all_of(plan.layers, [](const LayerPlan& layer) {
    bool can = true;
    layer.each_block([&](const blocks::Block& b) {
      const auto fp = b.footprint();
      can = can && (fp.carry_bytes == 0 || fp.kept_bytes_per_token != 0);
    });
    return can;
  });
  if (can_go_back && a.final_norm) {  // without a final norm no pass has half inputs
    plan.draft_rows = std::min(plan.half_input_rows, kMaxDraftRows);
  }
  if (draft_head && plan.draft_rows > 1) {
    if (auto st = build_draft_head(plan, binder); !st.is_ok()) {
      return Status(st.code(), "MTP block: " + st.message());
    }
  }
  binder.warn_unused();
  plan.weights_end = binder.end();
  return plan;
}

std::vector<float> rope_inv_freq(const ExecutionPlan& plan) {
  std::vector<float> table;
  for (const auto& rope : plan.ropes) {
    const uint32_t n = rope.rotary_dim / 2;
    const auto theta = static_cast<float>(rope.theta);
    // YaRN: frequencies that turn less than beta_slow times over the original context are divided
    // by `factor`, those above beta_fast are kept, with a ramp over the dims in between.
    double low = 0.0;
    double high = 0.0;
    if (rope.yarn) {
      const auto dim_of = [&](double turns) {
        return rope.rotary_dim *
               std::log(rope.yarn->original_context / (turns * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(rope.theta));
      };
      low = std::max(std::floor(dim_of(rope.yarn->beta_fast)), 0.0);
      high = std::min(std::ceil(dim_of(rope.yarn->beta_slow)), rope.rotary_dim - 1.0);
      high = high == low ? high + 0.001 : high;
    }
    for (uint32_t i = 0; i < n; ++i) {
      const float e = static_cast<float>(2 * i) / static_cast<float>(rope.rotary_dim);
      const float freq = 1.0F / std::pow(theta, e);
      if (!rope.yarn) {
        table.push_back(freq);
        continue;
      }
      const double kept = 1.0 - std::clamp((i - low) / (high - low), 0.0, 1.0);
      table.push_back(static_cast<float>(freq * (kept + (1.0 - kept) / rope.yarn->factor)));
    }
  }
  return table;
}

uint64_t ExecutionPlan::scratch_bytes(uint32_t rows) const {
  uint64_t most = 0;
  for (const auto& layer : layers) {
    layer.each_block(
        [&](const blocks::Block& block) { most = std::max(most, block.scratch_bytes(rows)); });
  }
  if (draft_head) {
    draft_head->layer.each_block([&](const blocks::Block& block) {
      most = std::max(most, block.scratch_bytes(std::min(rows, draft_rows)));
    });
  }
  return most;
}

}  // namespace sydrix::runtime
