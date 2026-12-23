#include "blocks/ffn/moe.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace sydrix::blocks {

namespace {

using backends::metal::BufView;
using backends::metal::MoeRouting;

Status bad(const std::string& what) { return {Code::kFormat, "moe: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "moe: " + what}; }

constexpr uint64_t kAlign = 256;
constexpr uint64_t aligned(uint64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

// Values per entry of the buffer that takes gate | up first and the results of `down` later.
uint64_t wide(const MoeParams& p, uint32_t hidden) {
  return std::max(2 * p.expert_intermediate, hidden);
}

}  // namespace

Result<MoeParams> parse_moe(const core::SubBlockDesc& ffn) {
  const auto& j = ffn.params;
  const auto number = [&](const char* key, uint32_t& out) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer() || it->get<int64_t>() <= 0 ||
        it->get<int64_t>() > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    out = static_cast<uint32_t>(it->get<int64_t>());
    return true;
  };
  MoeParams p;
  if (!number("n_experts", p.n_experts) || !number("top_k", p.top_k) ||
      !number("expert_intermediate", p.expert_intermediate) || p.top_k > p.n_experts) {
    return bad("n_experts, top_k (<= n_experts) and expert_intermediate must be positive integers");
  }
  if (const auto it = j.find("n_shared"); it != j.end() && *it != 0) {
    return unsupported("shared experts are not implemented yet");
  }
  const auto router = j.find("router");
  if (router == j.end() || !router->is_object() || !router->contains("score") ||
      !router->contains("norm_topk") || !(*router)["norm_topk"].is_boolean()) {
    return bad("\"router\" must be {score, norm_topk}");
  }
  if ((*router)["score"] != "softmax") {
    return unsupported("only a softmax router is implemented");
  }
  p.norm_topk = (*router)["norm_topk"].get<bool>();
  // Limits of k_moe.metal.
  if (p.n_experts > SDX_MOE_MAX_EXPERTS || p.top_k > SDX_MOE_MAX_TOP_K) {
    return unsupported("at most " + std::to_string(SDX_MOE_MAX_EXPERTS) + " experts and top_k " +
                       std::to_string(SDX_MOE_MAX_TOP_K));
  }
  if (p.expert_intermediate % SDX_GEMM_K != 0) {
    return unsupported("expert_intermediate must be a multiple of " + std::to_string(SDX_GEMM_K));
  }
  return p;
}

Result<std::unique_ptr<Block>> MoeBlock::create(const core::SubBlockDesc& desc,
                                                const core::ArchDescriptor& arch) {
  auto p = parse_moe(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  if (arch.hidden % SDX_GEMM_K != 0) {
    return unsupported("hidden must be a multiple of " + std::to_string(SDX_GEMM_K));
  }
  return std::unique_ptr<Block>(new MoeBlock(p.value(), arch.hidden));
}

BlockFootprint MoeBlock::footprint() const {
  // The regions of encode(): per row the router's logits, per entry the routing (4 values), a share
  // of a tile and the activations; besides, the grids, the partial tiles of every expert and the
  // alignment of 10 regions.
  const uint64_t per_entry = 4 * sizeof(uint32_t) + sizeof(SdxMoeTile) +
                             (wide(p_, hidden_) + p_.expert_intermediate) * sizeof(float);
  return {
      .scratch_bytes_per_row = p_.n_experts * sizeof(float) + p_.top_k * per_entry,
      .scratch_bytes_fixed =
          MoeRouting::kGridsBytes +
          (sdx_moe_tiles_at(0, p_.n_experts, SDX_GEMM_SHAPES) + p_.n_experts) * sizeof(SdxMoeTile) +
          10 * kAlign};
}

Status MoeBlock::bind(WeightBinder& binder, const std::string& layer) {
  const uint32_t inter = p_.expert_intermediate;
  if (auto st = binder.f32_matrix(layer + "ffn.router", p_.n_experts, hidden_, w_.router);
      !st.is_ok()) {
    return st;
  }
  if (auto st = binder.experts(layer + "ffn.experts.gate_up", p_.n_experts, 2 * inter, hidden_,
                               format::MatrixUse::kExpertGateUp, w_.gate_up);
      !st.is_ok()) {
    return st;
  }
  return binder.experts(layer + "ffn.experts.down", p_.n_experts, hidden_, inter,
                        format::MatrixUse::kExpertDown, w_.down);
}

struct MoeBlock::Regions {
  MoeRouting routing;
  BufView act;
  BufView results;
};

MoeBlock::Regions MoeBlock::regions(const BlockIo& io) const {
  const uint64_t entries = static_cast<uint64_t>(io.rows) * p_.top_k;
  uint64_t at = 0;
  const auto take = [&](uint64_t bytes) {
    const BufView v = io.scratch.bytes_at(at);
    at += aligned(bytes);
    return v;
  };
  Regions s;
  MoeRouting& r = s.routing;
  r.grids = take(MoeRouting::kGridsBytes);
  r.tiles = take(sdx_moe_tiles_at(static_cast<uint32_t>(entries), p_.n_experts, SDX_GEMM_SHAPES) *
                 sizeof(SdxMoeTile));
  r.picked = take(p_.n_experts * sizeof(SdxMoeTile));
  r.logits = take(static_cast<uint64_t>(io.rows) * p_.n_experts * sizeof(float));
  for (BufView* v : {&r.experts, &r.probs, &r.order, &r.place}) {
    *v = take(entries * sizeof(uint32_t));
  }
  s.act = take(entries * p_.expert_intermediate * sizeof(float));
  s.results = take(entries * wide(p_, hidden_) * sizeof(float));
  return s;
}

backends::metal::MoeSpec MoeBlock::spec() const {
  backends::metal::MoeSpec spec{p_.n_experts, p_.top_k, hidden_, p_.expert_intermediate,
                                p_.norm_topk};
  for (const uint32_t e : missing_) {
    spec.absent[e / 32] |= 1U << (e % 32);
  }
  return spec;
}

Result<std::unique_ptr<Block>> MoeBlock::without_experts(std::span<const uint32_t> experts) const {
  if (std::ranges::any_of(experts, [&](uint32_t e) { return e >= p_.n_experts; })) {
    return bad("there are only " + std::to_string(p_.n_experts) + " experts");
  }
  std::unique_ptr<MoeBlock> rest(new MoeBlock(p_, hidden_));
  rest->w_ = w_;
  rest->missing_.assign(experts.begin(), experts.end());
  return std::unique_ptr<Block>(std::move(rest));
}

void MoeBlock::route(backends::metal::MetalOps& ops, const BlockIo& io, BufView rows,
                     uint32_t stride) const {
  const MoeRouting r = regions(io).routing;
  ops.moe_route(io.in, w_.router, r, spec(), io.rows);
  ops.moe_channel_rows(r, missing_, rows, spec(), io.rows, stride);
}

void MoeBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const auto [r, act, results] = regions(io);
  auto spec = this->spec();
  if (missing_.empty()) {
    ops.moe_route(io.in, w_.router, r, spec, io.rows);
  }
  // Only the sorted path can leave experts out.
  if (!missing_.empty() || ops.moe_sorts(w_.gate_up, spec, io.rows)) {
    const bool shared = io.unit != nullptr && missing_.empty() && io.unit->pick_experts(spec);
    ops.moe_sort(r, spec, io.rows);
    if (shared) {
      io.unit->begin_experts(ops, io.in, w_.gate_up, w_.down, r, spec, io.rows);
    }
    ops.moe_ffn_sorted(io.in, w_.gate_up, w_.down, r, results, act, io.out, spec, io.rows);
    if (shared) {
      io.unit->end_experts(ops, r, io.out, spec, io.rows);
    }
  } else {
    ops.moe_gate_up(io.in, w_.gate_up, r, act, spec, io.rows);
    ops.moe_down(act, w_.down, r, io.out, spec, io.rows);
  }
}

}  // namespace sydrix::blocks
