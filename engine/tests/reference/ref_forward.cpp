#include "reference/ref_forward.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "blocks/attention/gqa.hpp"
#include "blocks/ffn/dense_swiglu.hpp"
#include "reference/dtype_codec.hpp"

namespace sydrix::test {

namespace {

using runtime::WeightRef;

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
                          const runtime::MatrixRef& w, size_t N) {
  std::vector<float> y(T * N);
  for (const auto& part : w.parts) {
    const auto W = load(base, part.w, static_cast<size_t>(part.rows) * K);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(T),
                static_cast<int>(part.rows), static_cast<int>(K), 1.0F, x.data(),
                static_cast<int>(K), W.data(), static_cast<int>(K), 0.0F, y.data() + part.row0,
                static_cast<int>(N));
  }
  return y;
}

void rmsnorm_rows(float* x, size_t rows, size_t width, size_t stride, const std::vector<float>& w,
                  float eps, float offset) {
  for (size_t r = 0; r < rows; ++r) {
    float* v = x + r * stride;
    double ss = 0.0;
    for (size_t i = 0; i < width; ++i) {
      ss += static_cast<double>(v[i]) * v[i];
    }
    const auto inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(width) + eps));
    for (size_t i = 0; i < width; ++i) {
      v[i] = v[i] * inv * (w[i] + offset);
    }
  }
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
    rmsnorm_rows(xn.data(), T, H, H, load(base, L.attn_norm), a.norm.eps, a.norm.offset);
    auto qkv = matmul(xn, T, H, base, gw.qkv, qkv_w);
    if (g.bias) {
      const auto b = load(base, gw.bias);
      for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < qkv_w; ++i) {
          qkv[t * qkv_w + i] += b[i];
        }
      }
    }
    if (g.qk_norm) {
      const auto qn = load(base, gw.q_norm);
      const auto kn = load(base, gw.k_norm);
      for (size_t t = 0; t < T; ++t) {
        rmsnorm_rows(qkv.data() + t * qkv_w, g.n_heads, hd, hd, qn, a.norm.eps, a.norm.offset);
        rmsnorm_rows(qkv.data() + t * qkv_w + q_w, g.n_kv_heads, hd, hd, kn, a.norm.eps,
                     a.norm.offset);
      }
    }
    if (g.rotary_dim != 0) {
      const size_t half_rot = g.rotary_dim / 2;
      const bool neox = a.rope.kind == core::RopeKind::kNeox;
      for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < g.n_heads + g.n_kv_heads; ++h) {
          float* v = qkv.data() + t * qkv_w + h * hd;
          for (size_t i = 0; i < half_rot; ++i) {
            const float e = static_cast<float>(2 * i) / static_cast<float>(g.rotary_dim);
            const float inv = 1.0F / std::pow(static_cast<float>(a.rope.theta), e);
            const float ang = static_cast<float>(t) * inv;
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const size_t ia = neox ? i : 2 * i;
            const size_t ib = neox ? i + half_rot : 2 * i + 1;
            const float x1 = v[ia];
            const float x2 = v[ib];
            v[ia] = x1 * c - x2 * s;
            v[ib] = x2 * c + x1 * s;
          }
        }
      }
    }
    std::vector<float> attn(T * q_w, 0.0F);
    const size_t group = g.n_heads / g.n_kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
    std::vector<double> scores(T);
    for (size_t t = 0; t < T; ++t) {
      for (size_t h = 0; h < g.n_heads; ++h) {
        const float* q = qkv.data() + t * qkv_w + h * hd;
        const size_t kvh = h / group;
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j <= t; ++j) {
          const float* k = qkv.data() + j * qkv_w + q_w + kvh * hd;
          double s = 0.0;
          for (size_t d = 0; d < hd; ++d) {
            s += static_cast<double>(q[d]) * k[d];
          }
          scores[j] = s * scale;
          mx = std::max(mx, scores[j]);
        }
        double sum = 0.0;
        for (size_t j = 0; j <= t; ++j) {
          scores[j] = std::exp(scores[j] - mx);
          sum += scores[j];
        }
        float* o = attn.data() + t * q_w + h * hd;
        for (size_t j = 0; j <= t; ++j) {
          const float* v = qkv.data() + j * qkv_w + q_w + kv_w + kvh * hd;
          const auto p = static_cast<float>(scores[j] / sum);
          for (size_t d = 0; d < hd; ++d) {
            o[d] += p * v[d];
          }
        }
      }
    }
    const auto mix = matmul(attn, T, q_w, base, gw.o, H);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += mix[i];
    }

    xn = x;
    rmsnorm_rows(xn.data(), T, H, H, load(base, L.ffn_norm), a.norm.eps, a.norm.offset);
    const auto& ffn_block = block_as<blocks::DenseSwigluBlock>(*L.ffn);
    const size_t I = ffn_block.params().intermediate;
    const auto gu = matmul(xn, T, H, base, ffn_block.weights().gate_up, 2 * I);
    std::vector<float> act(T * I);
    for (size_t t = 0; t < T; ++t) {
      for (size_t i = 0; i < I; ++i) {
        const float gv = gu[t * 2 * I + i];
        const float uv = gu[t * 2 * I + I + i];
        act[t * I + i] = gv / (1.0F + std::exp(-gv)) * uv;
      }
    }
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
    rmsnorm_rows(x.data(), T, H, H, load(base, plan.output_norm), a.norm.eps, a.norm.offset);
    if (want_taps) {
      out.taps["output_norm"] = x;
    }
  }
  out.logits = matmul(x, T, H, base, plan.lm_head, a.vocab_size);
  return out;
}

double cosine(std::span<const float> a, std::span<const float> b) {
  double ab = 0.0;
  double aa = 0.0;
  double bb = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  if (aa == 0.0 && bb == 0.0) {
    return 1.0;
  }
  return ab / std::sqrt(aa * bb + 1e-300);
}

double min_row_cosine(std::span<const float> a, std::span<const float> b, size_t width) {
  double worst = 1.0;
  for (size_t r = 0; r * width < a.size(); ++r) {
    worst = std::min(worst, cosine(a.subspan(r * width, width), b.subspan(r * width, width)));
  }
  return worst;
}

}  // namespace sydrix::test
