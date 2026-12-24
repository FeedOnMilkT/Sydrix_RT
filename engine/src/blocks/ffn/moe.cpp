#include "blocks/ffn/moe.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

#include "blocks/params.hpp"

namespace sydrix::blocks {

namespace {

using backends::metal::BufView;
using backends::metal::MoeRouting;

Status bad(const std::string& what) { return {Code::kFormat, "moe: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "moe: " + what}; }

}  // namespace

Result<MoeParams> parse_moe(const core::SubBlockDesc& ffn) {
  // False if `key` is there but no integer from `least` on; without it `out` keeps its value.
  const auto number = [](const nlohmann::json& j, const char* key, int64_t least, uint32_t& out) {
    const auto it = j.find(key);
    if (it == j.end()) {
      return true;
    }
    if (!it->is_number_integer() || it->get<int64_t>() < least ||
        it->get<int64_t>() > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    out = static_cast<uint32_t>(it->get<int64_t>());
    return true;
  };
  const auto& j = ffn.params;
  MoeParams p;
  if (auto st = check_keys(
          j, {"kind", "n_experts", "top_k", "n_shared", "expert_intermediate", "router"}, "moe");
      !st.is_ok()) {
    return st;
  }
  if (!number(j, "n_experts", 1, p.n_experts) || !number(j, "top_k", 1, p.top_k) ||
      !number(j, "expert_intermediate", 1, p.expert_intermediate) || p.top_k == 0 ||
      p.expert_intermediate == 0 || p.top_k > p.n_experts) {
    return bad("n_experts, top_k (<= n_experts) and expert_intermediate must be positive integers");
  }
  if (!number(j, "n_shared", 0, p.n_shared)) {
    return bad("n_shared must be an integer >= 0");
  }
  const auto router = j.find("router");
  if (router == j.end() || !router->is_object() || !router->contains("score") ||
      !router->contains("norm_topk") || !(*router)["norm_topk"].is_boolean()) {
    return bad("\"router\" must have score and norm_topk");
  }
  if (auto st = check_keys(
          *router, {"score", "norm_topk", "scale", "bias", "groups", "groups_used"}, "moe router");
      !st.is_ok()) {
    return st;
  }
  const auto& score = (*router)["score"];
  if (score != "softmax" && score != "sigmoid") {
    return unsupported("the router's score must be softmax or sigmoid");
  }
  p.sigmoid = score == "sigmoid";
  p.norm_topk = (*router)["norm_topk"].get<bool>();
  if (const auto it = router->find("scale"); it != router->end()) {
    if (!it->is_number() || !(it->get<double>() > 0.0)) {
      return bad("the router's scale must be a positive number");
    }
    p.scale = it->get<float>();
  }
  if (const auto it = router->find("bias"); it != router->end()) {
    if (!it->is_boolean()) {
      return bad("the router's bias must be true or false");
    }
    p.bias = it->get<bool>();
  }
  if (!number(*router, "groups", 1, p.groups) ||
      !number(*router, "groups_used", 1, p.groups_used) || p.groups_used > p.groups ||
      p.n_experts % p.groups != 0 || p.n_experts / p.groups * p.groups_used < p.top_k) {
    return bad("the router's groups must divide the experts, and groups_used hold top_k of them");
  }
  // Limits of k_moe.metal.
  if (!p.sigmoid && (p.bias || p.groups != 1)) {
    return unsupported("a bias and groups are implemented for a sigmoid router only");
  }
  if (p.groups > SDX_MOE_MAX_GROUPS || (p.groups != 1 && p.n_experts / p.groups < 2)) {
    return unsupported("at most " + std::to_string(SDX_MOE_MAX_GROUPS) +
                       " groups, of two experts or more");
  }
  if (p.n_shared > SDX_MOE_MAX_TOP_K || p.stacked() > SDX_MOE_MAX_EXPERTS ||
      p.per_token() > SDX_MOE_MAX_TOP_K) {
    return unsupported("at most " + std::to_string(SDX_MOE_MAX_EXPERTS) + " experts and top_k " +
                       std::to_string(SDX_MOE_MAX_TOP_K) + ", the shared ones included");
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
  // Enough for an average expert to fill the largest matrix tile.
  return {.full_speed_rows = (SDX_GEMM_TOKENS(0) * p_.n_experts + p_.top_k - 1) / p_.top_k};
}

Status MoeBlock::bind(WeightBinder& binder, const std::string& layer) {
  binder.uses(backends::metal::OpSet::kMoe);
  const uint32_t inter = p_.expert_intermediate;
  if (auto st = binder.f32_matrix(layer + "ffn.router", p_.n_experts, hidden_, w_.router);
      !st.is_ok()) {
    return st;
  }
  if (p_.bias) {
    if (auto st = binder.vector(layer + "ffn.router_bias", p_.n_experts, w_.router_bias);
        !st.is_ok()) {
      return st;
    }
  }
  if (auto st = binder.experts(layer + "ffn.experts.gate_up", p_.stacked(), 2 * inter, hidden_,
                               format::MatrixUse::kExpertGateUp, w_.gate_up);
      !st.is_ok()) {
    return st;
  }
  return binder.experts(layer + "ffn.experts.down", p_.stacked(), hidden_, inter,
                        format::MatrixUse::kExpertDown, w_.down);
}

struct MoeBlock::Layout {
  MoeRouting routing;
  BufView act;
  BufView results;
};

MoeBlock::Layout MoeBlock::layout(uint32_t rows, Regions& scratch) const {
  const uint64_t entries = static_cast<uint64_t>(rows) * p_.per_token();
  Layout l;
  MoeRouting& r = l.routing;
  r.grids = scratch.take(MoeRouting::kGridsBytes);
  r.tiles =
      scratch.take(sdx_moe_tiles_at(static_cast<uint32_t>(entries), p_.stacked(), SDX_GEMM_SHAPES) *
                   sizeof(SdxMoeTile));
  r.picked = scratch.take(p_.stacked() * sizeof(SdxMoeTile));
  r.logits = scratch.take_f32(static_cast<uint64_t>(rows) * p_.n_experts);
  for (BufView* v : {&r.experts, &r.probs, &r.order, &r.place}) {
    *v = scratch.take(entries * sizeof(uint32_t));
  }
  l.act = scratch.take_f32(entries * p_.expert_intermediate);
  l.results = scratch.take_f32(entries * hidden_);
  return l;
}

uint64_t MoeBlock::scratch_bytes(uint32_t rows) const {
  Regions counted;
  static_cast<void>(layout(rows, counted));
  return counted.bytes();
}

backends::metal::MoeSpec MoeBlock::spec() const {
  backends::metal::MoeSpec spec{.n_experts = p_.stacked(),
                                .top_k = p_.per_token(),
                                .hidden = hidden_,
                                .inter = p_.expert_intermediate,
                                .n_shared = p_.n_shared,
                                .norm_topk = p_.norm_topk,
                                .sigmoid = p_.sigmoid,
                                .groups = p_.groups,
                                .groups_used = p_.groups_used,
                                .scale = p_.scale};
  for (const uint32_t e : missing_) {
    spec.absent[e / 32] |= 1U << (e % 32);
  }
  return spec;
}

Result<std::unique_ptr<Block>> MoeBlock::without_experts(std::span<const uint32_t> experts) const {
  if (std::ranges::any_of(experts, [&](uint32_t e) { return e >= p_.stacked(); })) {
    return bad("there are only " + std::to_string(p_.stacked()) + " experts");
  }
  std::unique_ptr<MoeBlock> rest(new MoeBlock(p_, hidden_));
  rest->w_ = w_;
  rest->missing_.assign(experts.begin(), experts.end());
  return std::unique_ptr<Block>(std::move(rest));
}

void MoeBlock::route(backends::metal::MetalOps& ops, const BlockIo& io, BufView rows,
                     uint32_t stride) const {
  Regions scratch(io.scratch);
  const MoeRouting r = layout(io.rows, scratch).routing;
  ops.moe_route(io.in, w_.router, w_.router_bias, r, spec(), io.rows);
  ops.moe_channel_rows(r, missing_, rows, spec(), io.rows, stride);
}

Routes MoeBlock::routes(const BlockIo& io) const {
  Regions scratch(io.scratch);
  return {.chosen = layout(io.rows, scratch).routing.experts,
          .per_token = p_.per_token(),
          .experts = p_.stacked()};
}

void MoeBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  Regions scratch(io.scratch);
  const auto [r, act, results] = layout(io.rows, scratch);
  auto spec = this->spec();
  if (missing_.empty()) {
    ops.moe_route(io.in, w_.router, w_.router_bias, r, spec, io.rows);
  }
  // Only the sorted path can leave experts out.
  if (!missing_.empty() || ops.moe_sorts(io.rows)) {
    const bool shared = io.unit != nullptr && missing_.empty() && io.unit->pick_experts(spec);
    ops.moe_sort(r, spec, io.rows);
    if (shared) {
      io.unit->begin_experts(ops, io.in, w_.gate_up, w_.down, r, spec, io.rows);
    }
    ops.moe_ffn_sorted(io.in, w_.gate_up, w_.down, r, act, results, io.out, spec, io.rows);
    if (shared) {
      io.unit->end_experts(ops, r, io.out, spec, io.rows);
    }
  } else {
    ops.moe_gate_up(io.in, w_.gate_up, r, act, spec, io.rows);
    ops.moe_down(act, w_.down, r, io.out, spec, io.rows);
  }
}

}  // namespace sydrix::blocks
