#include "reference/ref_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "blocks/attention/gated_mla.hpp"
#include "blocks/attention/gqa.hpp"
#include "blocks/ffn/dense.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "blocks/ffn/moe.hpp"
#include "blocks/linear_attn/delta_net.hpp"
#include "blocks/linear_attn/mamba2.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_ops.hpp"

namespace sydrix::test {

namespace {

using format::WeightRef;

// Reaches the parameters and weights of a Block by its kind.
template <typename B>
const B& block_as(const blocks::Block& b) {
  if (b.kind() != B::kKind) {
    std::fprintf(stderr, "ref_forward: a Block of kind %s, not %s\n", std::string(b.kind()).c_str(),
                 std::string(B::kKind).c_str());
    std::abort();
  }
  return static_cast<const B&>(b);
}

// Whole-tensor f32 view of a weight, through the dtype's codec. n = element count, needed for the
// quantized dtypes (their byte size includes plane padding).
std::vector<float> load(const uint8_t* base, const WeightRef& w, size_t n = 0) {
  return codec(w.dtype).dequant_row(StoredTensor{w.dtype, base + w.offset, w.bytes, n});
}

// y[T, N] = x[T, K] . W[N, K]^T, one sgemm per row part of W (into columns row0.. of y).
std::vector<float> matmul(const std::vector<float>& x, size_t T, size_t K, const uint8_t* base,
                          const format::MatrixRef& w, size_t N) {
  std::vector<float> y(T * N);
  for (const auto& part : w.parts) {
    const auto W = load(base, part.w, static_cast<size_t>(part.rows) * K);
    ref::matmul(x, W, std::span<float>(y).subspan(part.row0), T, part.rows, K, N);
  }
  return y;
}

ref::RopePairing pairing(const core::RopeDesc& r) {
  return r.kind == core::RopeKind::kNeox ? ref::RopePairing::kNeox : ref::RopePairing::kGptj;
}

std::vector<float> gqa_forward(const blocks::GqaBlock& gqa, const std::vector<float>& x, size_t T,
                               const core::ArchDescriptor& a, const uint8_t* base) {
  const auto& g = gqa.params();
  const auto& w = gqa.weights();
  const size_t H = a.hidden;
  const size_t hd = g.head_dim;
  const size_t row_w = g.heads().row_width();
  const size_t q_w = g.heads().q_width();
  const size_t kv_w = g.heads().kv_width();
  auto row = matmul(x, T, H, base, w.qkv, row_w);  // (gate |) Q | K | V
  if (g.bias) {
    ref::add_bias(row, T, row_w, load(base, w.bias));
  }
  const auto qkv = std::span<float>(row).subspan(g.heads().lead);
  if (g.qk_norm) {
    ref::qk_norm(qkv, T, row_w, g.n_heads, g.n_kv_heads, hd, load(base, w.q_norm),
                 load(base, w.k_norm), a.norm.eps, a.norm.offset);
  }
  double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  if (const auto& r = g.rope; r.rotary_dim != 0) {
    const auto freqs =
        r.yarn ? ref::yarn_freqs(r.rotary_dim, r.theta, r.yarn->factor, r.yarn->original_context,
                                 r.yarn->beta_fast, r.yarn->beta_slow)
               : ref::rope_freqs(r.rotary_dim, static_cast<float>(r.theta));
    ref::rope(qkv, T, row_w, g.n_heads + g.n_kv_heads, hd, freqs, pairing(r));
    if (r.yarn) {  // cos and sin are multiplied by it, so Q and K both are
      scale *= r.yarn->attention_factor * r.yarn->attention_factor;
    }
  }
  auto attn = ref::causal_attention(qkv, row_w, qkv.subspan(q_w), qkv.subspan(q_w + kv_w), row_w, T,
                                    g.n_heads, g.n_kv_heads, hd, static_cast<float>(scale),
                                    g.window == SDX_ATTN_NO_WINDOW ? 0 : g.window);
  if (g.output_gate) {
    ref::sigmoid_gate(attn, row, T, q_w, row_w);
  }
  return matmul(attn, T, q_w, base, w.o, H);
}

std::vector<float> delta_net_forward(const blocks::DeltaNetBlock& net, const std::vector<float>& x,
                                     size_t T, const core::ArchDescriptor& a, const uint8_t* base) {
  const auto& p = net.params();
  const auto& w = net.weights();
  const auto conv = load(base, w.state.conv);
  const auto decay_bias = load(base, w.state.decay_bias);
  const auto decay_scale = load(base, w.state.decay_scale);
  const auto o_norm = load(base, w.state.o_norm);
  const auto y = ref::delta_net(matmul(x, T, a.hidden, base, w.proj, p.proj_width()), T,
                                {.gated = p.gated,
                                 .heads = p.n_heads,
                                 .qk_heads = p.n_qk_heads,
                                 .dim = p.head_dim,
                                 .taps = p.conv_kernel,
                                 .decay_floor = p.decay_floor,
                                 .conv = conv,
                                 .decay_bias = decay_bias,
                                 .decay_scale = decay_scale,
                                 .o_norm = o_norm,
                                 .eps = a.norm.eps,
                                 .offset = p.o_norm_offset});
  return matmul(y, T, p.width(), base, w.o, a.hidden);
}

std::vector<float> mamba2_forward(const blocks::Mamba2Block& mamba, const std::vector<float>& x,
                                  size_t T, const core::ArchDescriptor& a, const uint8_t* base) {
  const auto& p = mamba.params();
  const auto& w = mamba.weights();
  const auto conv = load(base, w.state.conv);
  const auto conv_bias = p.conv_bias ? load(base, w.state.conv_bias) : std::vector<float>{};
  const auto decay_scale = load(base, w.state.decay_scale);
  const auto dt_bias = load(base, w.state.dt_bias);
  const auto skip = load(base, w.state.skip);
  const auto o_norm = load(base, w.state.o_norm);
  const auto y = ref::mamba2(matmul(x, T, a.hidden, base, w.proj, p.proj_width()), T,
                             {.heads = p.n_heads,
                              .dim = p.head_dim,
                              .state = p.d_state,
                              .groups = p.n_groups,
                              .taps = p.conv_kernel,
                              .conv = conv,
                              .conv_bias = conv_bias,
                              .decay_scale = decay_scale,
                              .dt_bias = dt_bias,
                              .skip = skip,
                              .o_norm = o_norm,
                              .eps = a.norm.eps,
                              .offset = p.o_norm_offset});
  return matmul(y, T, p.width(), base, w.o, a.hidden);
}

std::vector<float> gated_mla_forward(const blocks::GatedMlaBlock& mla, const std::vector<float>& x,
                                     size_t T, const core::ArchDescriptor& a, const uint8_t* base) {
  const auto& p = mla.params();
  const auto& w = mla.weights();
  const size_t down_w = p.down_width();
  auto down = matmul(x, T, a.hidden, base, w.down, down_w);
  ref::rmsnorm_rows(down, T, p.q_rank, down_w, load(base, w.q_norm), a.norm.eps, a.norm.offset);
  ref::rmsnorm_rows(std::span(down).subspan(p.q_rank), T, p.kv_rank, down_w, load(base, w.kv_norm),
                    a.norm.eps, a.norm.offset);
  std::vector<float> q_latent(T * p.q_rank);
  for (size_t t = 0; t < T; ++t) {
    std::copy_n(down.begin() + static_cast<ptrdiff_t>(t * down_w), p.q_rank,
                q_latent.begin() + static_cast<ptrdiff_t>(t * p.q_rank));
  }
  const auto q = matmul(q_latent, T, p.q_rank, base, w.q_up, p.q_width());
  const auto freqs = ref::rope_freqs(p.rope.rotary_dim, static_cast<float>(p.rope.theta));
  const auto k_up_t = load(base, w.k_up_t.w, size_t{p.n_heads} * p.kv_rank * p.nope_dim);
  const auto v_up = load(base, w.v_up.w, size_t{p.v_width()} * p.kv_rank);
  const auto v = ref::gated_mla(down, q, T,
                                {.heads = p.n_heads,
                                 .q_rank = p.q_rank,
                                 .kv_rank = p.kv_rank,
                                 .nope = p.nope_dim,
                                 .v_dim = p.v_dim,
                                 .freqs = freqs,
                                 .pairing = pairing(p.rope),
                                 .k_up_t = k_up_t,
                                 .v_up = v_up});
  return matmul(v, T, p.v_width(), base, w.o, a.hidden);
}

std::vector<float> mixer_forward(const blocks::Block& block, const std::vector<float>& x, size_t T,
                                 const core::ArchDescriptor& a, const uint8_t* base) {
  if (block.kind() == blocks::DeltaNetBlock::kKind) {
    return delta_net_forward(block_as<blocks::DeltaNetBlock>(block), x, T, a, base);
  }
  if (block.kind() == blocks::Mamba2Block::kKind) {
    return mamba2_forward(block_as<blocks::Mamba2Block>(block), x, T, a, base);
  }
  if (block.kind() == blocks::GatedMlaBlock::kKind) {
    return gated_mla_forward(block_as<blocks::GatedMlaBlock>(block), x, T, a, base);
  }
  return gqa_forward(block_as<blocks::GqaBlock>(block), x, T, a, base);
}

ref::Router router_of(const blocks::MoeParams& p, std::span<const float> bias) {
  return {.top_k = p.top_k,
          .norm_topk = p.norm_topk,
          .sigmoid = p.sigmoid,
          .scale = p.scale,
          .bias = bias,
          .groups = p.groups,
          .groups_used = p.groups_used};
}

std::vector<float> ffn_forward(const blocks::Block& block, const std::vector<float>& x, size_t T,
                               size_t H, const uint8_t* base) {
  if (block.kind() == blocks::MoeBlock::kKind) {
    const auto& moe = block_as<blocks::MoeBlock>(block);
    const auto& p = moe.params();
    const auto& w = moe.weights();
    const size_t I = p.expert_intermediate;
    const size_t n = static_cast<size_t>(p.stacked()) * H * I;
    const auto bias = p.bias ? load(base, w.router_bias) : std::vector<float>{};
    const auto router = router_of(p, bias);
    return ref::moe(x, load(base, w.router), load(base, w.gate_up.w, 2 * n),
                    load(base, w.down.w, n), T, H, I, p.n_experts, router, p.n_shared);
  }
  if (block.kind() == blocks::DenseBlock::kKind) {
    const auto& dense = block_as<blocks::DenseBlock>(block);
    const size_t I = dense.params().intermediate;
    return matmul(ref::relu2(matmul(x, T, H, base, dense.weights().up, I)), T, I, base,
                  dense.weights().down, H);
  }
  const auto& dense = block_as<blocks::DenseSwigluBlock>(block);
  const size_t I = dense.params().intermediate;
  const auto gu = matmul(x, T, H, base, dense.weights().gate_up, 2 * I);
  return matmul(ref::swiglu(gu, T, I), T, I, base, dense.weights().down, H);
}

// x += block(norm(x))
std::vector<float> add_step(std::vector<float>& x, const WeightRef& norm,
                            const core::ArchDescriptor& a, const uint8_t* base,
                            const auto& forward) {
  std::vector<float> xn = x;
  ref::rmsnorm_rows(xn, x.size() / a.hidden, a.hidden, a.hidden, load(base, norm), a.norm.eps,
                    a.norm.offset);
  auto delta = forward(xn);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] += delta[i];
  }
  return delta;
}

std::vector<float> embeddings(const runtime::ExecutionPlan& plan, const uint8_t* base,
                              std::span<const int32_t> tokens) {
  const size_t H = plan.arch.hidden;
  const auto emb = load(base, plan.tok_embd, static_cast<size_t>(plan.arch.vocab_size) * H);
  std::vector<float> x;
  for (const int32_t t : tokens) {
    const auto row = emb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(t) * H);
    x.insert(x.end(), row, row + static_cast<ptrdiff_t>(H));
  }
  return x;
}

}  // namespace

RefOutput ref_forward(const runtime::ExecutionPlan& plan, const uint8_t* base,
                      std::span<const int32_t> tokens, bool want_taps) {
  const auto& a = plan.arch;
  const size_t T = tokens.size();
  const size_t H = a.hidden;
  RefOutput out;

  std::vector<float> x = embeddings(plan, base, tokens);
  if (want_taps) {
    out.taps["embd"] = x;
  }

  for (size_t li = 0; li < plan.layers.size(); ++li) {
    const auto& L = plan.layers[li];
    const std::string prefix = "layers." + std::to_string(li) + ".";
    // x += block(norm(x)) for each sub-block the layer has.
    const auto step = [&](const blocks::Block& block, const WeightRef& norm, const char* tap,
                          const auto& forward) {
      const auto delta =
          add_step(x, norm, a, base, [&](const auto& xn) { return forward(block, xn); });
      if (want_taps) {
        out.taps[prefix + tap] = delta;
      }
    };
    if (L.mixer != nullptr) {
      step(*L.mixer, L.attn_norm, "attn_out", [&](const blocks::Block& b, const auto& xn) {
        return mixer_forward(b, xn, T, a, base);
      });
    }
    if (L.ffn != nullptr) {
      step(*L.ffn, L.ffn_norm, "ffn_out",
           [&](const blocks::Block& b, const auto& xn) { return ffn_forward(b, xn, T, H, base); });
    }
    if (want_taps) {
      out.taps[prefix + "out"] = x;
    }
  }

  if (a.final_norm) {
    ref::rmsnorm_rows(x, T, H, H, load(base, plan.output_norm), a.norm.eps, a.norm.offset);
    if (want_taps) {
      out.taps["output_norm"] = x;
    }
  }
  out.logits = matmul(x, T, H, base, plan.lm_head, a.vocab_size);
  return out;
}

RefGuesses ref_draft_head(const runtime::ExecutionPlan& plan, const uint8_t* base,
                          std::span<const float> hidden, std::span<const int32_t> next) {
  const auto& a = plan.arch;
  const auto& head = *plan.draft_head;
  const size_t T = next.size();
  const size_t H = a.hidden;
  const auto norm = [&](std::vector<float>& x, const WeightRef& w) {
    ref::rmsnorm_rows(x, T, H, H, load(base, w), a.norm.eps, a.norm.offset);
  };
  auto e = embeddings(plan, base, next);
  std::vector<float> h(hidden.begin(), hidden.end());
  norm(e, head.embd_norm);
  norm(h, head.hidden_norm);
  std::vector<float> both(2 * T * H);
  for (size_t t = 0; t < T; ++t) {
    std::copy_n(&e[t * H], H, &both[2 * t * H]);
    std::copy_n(&h[t * H], H, &both[(2 * t + 1) * H]);
  }
  RefGuesses out;
  auto& x = out.hidden;
  x = matmul(both, T, 2 * H, base, head.proj, H);
  add_step(x, head.layer.attn_norm, a, base,
           [&](const auto& xn) { return mixer_forward(*head.layer.mixer, xn, T, a, base); });
  add_step(x, head.layer.ffn_norm, a, base,
           [&](const auto& xn) { return ffn_forward(*head.layer.ffn, xn, T, H, base); });
  norm(x, head.norm);
  const auto all = matmul(x, T, H, base, plan.lm_head, a.vocab_size);
  for (size_t t = 0; t < T; ++t) {  // those of the first tokens
    const auto row = all.begin() + static_cast<ptrdiff_t>(t * a.vocab_size);
    out.logits.insert(out.logits.end(), row, row + head.vocab);
  }
  return out;
}

std::vector<double> route_margins(const runtime::ExecutionPlan& plan, const uint8_t* base,
                                  size_t layer, std::vector<float> x) {
  const auto& L = plan.layers[layer];
  const auto& moe = block_as<blocks::MoeBlock>(*L.ffn);
  const auto& p = moe.params();
  const size_t H = plan.arch.hidden;
  const size_t T = x.size() / H;
  ref::rmsnorm_rows(x, T, H, H, load(base, L.ffn_norm), plan.arch.norm.eps, plan.arch.norm.offset);
  std::vector<float> logits(T * p.n_experts);
  ref::matmul(x, load(base, moe.weights().router), logits, T, p.n_experts, H, p.n_experts);
  const auto bias = p.bias ? load(base, moe.weights().router_bias) : std::vector<float>{};
  std::vector<double> margins(T);
  for (size_t t = 0; t < T; ++t) {
    ref::route(std::span(logits).subspan(t * p.n_experts, p.n_experts), router_of(p, bias),
               &margins[t]);
  }
  return margins;
}

}  // namespace sydrix::test
