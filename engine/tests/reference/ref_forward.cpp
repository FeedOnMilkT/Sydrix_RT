#include "reference/ref_forward.hpp"

#include <cstdio>
#include <cstdlib>

#include "blocks/attention/gqa.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "reference/dtype_codec.hpp"
#include "reference/ref_ops.hpp"

namespace sydrix::test {

namespace {

using format::WeightRef;

// The reference implements one Block kind per role; reach its parameters and weights by kind.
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
    if (g.rotary_dim != 0) {
      ref::rope(
          qkv, T, qkv_w, g.n_heads + g.n_kv_heads, hd, g.rotary_dim,
          static_cast<float>(a.rope.theta),
          a.rope.kind == core::RopeKind::kNeox ? ref::RopePairing::kNeox : ref::RopePairing::kGptj);
    }
    const std::span<const float> qkv_view(qkv);
    const auto attn =
        ref::causal_attention(qkv_view, qkv_w, qkv_view.subspan(q_w), qkv_view.subspan(q_w + kv_w),
                              qkv_w, T, g.n_heads, g.n_kv_heads, hd);
    const auto mix = matmul(attn, T, q_w, base, gw.o, H);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += mix[i];
    }

    xn = x;
    ref::rmsnorm_rows(xn, T, H, H, load(base, L.ffn_norm), a.norm.eps, a.norm.offset);
    const auto& ffn_block = block_as<blocks::DenseSwigluBlock>(*L.ffn);
    const size_t I = ffn_block.params().intermediate;
    const auto gu = matmul(xn, T, H, base, ffn_block.weights().gate_up, 2 * I);
    const auto act = ref::swiglu(gu, T, I);
    const auto ffn = matmul(act, T, I, base, ffn_block.weights().down, H);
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
