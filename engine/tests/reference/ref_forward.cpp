#include "reference/ref_forward.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "blocks/attention/gqa.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "blocks/ffn/moe.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_ops.hpp"

namespace sydrix::test {

namespace {

using format::WeightRef;

// Reaches the parameters and weights of a Block by its kind.
template <typename B>
const B& block_as(const blocks::Block& b) {
  if (b.kind() != B::kKind) {
    std::fprintf(stderr, "ref_forward: Block kind %d has no CPU reference\n",
                 static_cast<int>(b.kind()));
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

std::vector<float> ffn_forward(const blocks::Block& block, const std::vector<float>& x, size_t T,
                               size_t H, const uint8_t* base) {
  if (block.kind() == blocks::BlockKind::kMoe) {
    const auto& moe = block_as<blocks::MoeBlock>(block);
    const auto& p = moe.params();
    const auto& w = moe.weights();
    const size_t I = p.expert_intermediate;
    const size_t n = static_cast<size_t>(p.n_experts) * H * I;
    return ref::moe(x, load(base, w.router), load(base, w.gate_up.w, 2 * n),
                    load(base, w.down.w, n), T, H, I, p.n_experts, p.top_k, p.norm_topk);
  }
  const auto& dense = block_as<blocks::DenseSwigluBlock>(block);
  const size_t I = dense.params().intermediate;
  const auto gu = matmul(x, T, H, base, dense.weights().gate_up, 2 * I);
  return matmul(ref::swiglu(gu, T, I), T, I, base, dense.weights().down, H);
}

}  // namespace

RefOutput ref_forward(const runtime::ExecutionPlan& plan, const uint8_t* base,
                      std::span<const int32_t> tokens, bool want_taps) {
  const auto& a = plan.arch;
  const size_t T = tokens.size();
  const size_t H = a.hidden;
  RefOutput out;

  std::vector<float> x(T * H);
  {
    const auto emb = load(base, plan.tok_embd, static_cast<size_t>(a.vocab_size) * H);
    for (size_t t = 0; t < T; ++t) {
      for (size_t i = 0; i < H; ++i) {
        x[t * H + i] = emb[static_cast<size_t>(tokens[t]) * H + i];
      }
    }
  }
  if (want_taps) {
    out.taps["embd"] = x;
  }

  for (size_t li = 0; li < plan.layers.size(); ++li) {
    const auto& L = plan.layers[li];
    const auto& gqa = block_as<blocks::GqaBlock>(*L.mixer);
    const auto& g = gqa.params();
    const auto& gw = gqa.weights();
    const size_t hd = g.head_dim;
    const size_t qkv_w = g.heads().qkv_width();
    const size_t q_w = g.heads().q_width();
    const size_t kv_w = g.heads().kv_width();

    std::vector<float> xn = x;
    ref::rmsnorm_rows(xn, T, H, H, load(base, L.attn_norm), a.norm.eps, a.norm.offset);
    auto qkv = matmul(xn, T, H, base, gw.qkv, qkv_w);
    if (g.bias) {
      ref::add_bias(qkv, T, qkv_w, load(base, gw.bias));
    }
    if (g.qk_norm) {
      ref::qk_norm(qkv, T, qkv_w, g.n_heads, g.n_kv_heads, hd, load(base, gw.q_norm),
                   load(base, gw.k_norm), a.norm.eps, a.norm.offset);
    }
    double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    if (const auto& r = g.rope; r.rotary_dim != 0) {
      const auto freqs =
          r.yarn ? ref::yarn_freqs(r.rotary_dim, r.theta, r.yarn->factor, r.yarn->original_context,
                                   r.yarn->beta_fast, r.yarn->beta_slow)
                 : ref::rope_freqs(r.rotary_dim, static_cast<float>(r.theta));
      ref::rope(
          qkv, T, qkv_w, g.n_heads + g.n_kv_heads, hd, freqs,
          r.kind == core::RopeKind::kNeox ? ref::RopePairing::kNeox : ref::RopePairing::kGptj);
      if (r.yarn) {  // cos and sin are multiplied by it, so Q and K both are
        scale *= r.yarn->attention_factor * r.yarn->attention_factor;
      }
    }
    const std::span<const float> qkv_view(qkv);
    const auto attn = ref::causal_attention(
        qkv_view, qkv_w, qkv_view.subspan(q_w), qkv_view.subspan(q_w + kv_w), qkv_w, T, g.n_heads,
        g.n_kv_heads, hd, static_cast<float>(scale), g.window == SDX_ATTN_NO_WINDOW ? 0 : g.window);
    const auto mix = matmul(attn, T, q_w, base, gw.o, H);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += mix[i];
    }

    xn = x;
    ref::rmsnorm_rows(xn, T, H, H, load(base, L.ffn_norm), a.norm.eps, a.norm.offset);
    const auto ffn = ffn_forward(*L.ffn, xn, T, H, base);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += ffn[i];
    }
    if (want_taps) {
      const std::string prefix = "layers." + std::to_string(li) + ".";
      out.taps[prefix + "attn_out"] = mix;
      out.taps[prefix + "ffn_out"] = ffn;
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

}  // namespace sydrix::test
