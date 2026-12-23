#include "reference/ref_ops.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace sydrix::test::ref {

void matmul(std::span<const float> x, std::span<const float> w, std::span<float> y, size_t T,
            size_t N, size_t K, size_t ldy) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(T), static_cast<int>(N),
              static_cast<int>(K), 1.0F, x.data(), static_cast<int>(K), w.data(),
              static_cast<int>(K), 0.0F, y.data(), static_cast<int>(ldy));
}

void matmul_naive(std::span<const float> x, std::span<const float> w, std::span<float> y, size_t T,
                  size_t N, size_t K, size_t ldy) {
  for (size_t t = 0; t < T; ++t) {
    for (size_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (size_t k = 0; k < K; ++k) {
        acc += static_cast<double>(x[t * K + k]) * w[n * K + k];
      }
      y[t * ldy + n] = static_cast<float>(acc);
    }
  }
}

void rmsnorm_rows(std::span<float> x, size_t rows, size_t width, size_t stride,
                  std::span<const float> w, float eps, float offset) {
  for (size_t r = 0; r < rows; ++r) {
    float* v = x.data() + r * stride;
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

void add_bias(std::span<float> x, size_t T, size_t width, std::span<const float> bias) {
  for (size_t t = 0; t < T; ++t) {
    for (size_t i = 0; i < width; ++i) {
      x[t * width + i] += bias[i];
    }
  }
}

void qk_norm(std::span<float> qkv, size_t T, size_t qkv_w, size_t n_heads, size_t n_kv_heads,
             size_t head_dim, std::span<const float> q_weight, std::span<const float> k_weight,
             float eps, float offset) {
  const size_t q_w = n_heads * head_dim;
  for (size_t t = 0; t < T; ++t) {
    rmsnorm_rows(qkv.subspan(t * qkv_w), n_heads, head_dim, head_dim, q_weight, eps, offset);
    rmsnorm_rows(qkv.subspan(t * qkv_w + q_w), n_kv_heads, head_dim, head_dim, k_weight, eps,
                 offset);
  }
}

std::vector<float> rope_freqs(size_t rotary_dim, float theta) {
  std::vector<float> f(rotary_dim / 2);
  for (size_t i = 0; i < f.size(); ++i) {
    f[i] = 1.0F / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
  }
  return f;
}

std::vector<float> yarn_freqs(size_t rotary_dim, double theta, double factor,
                              double original_context, double beta_fast, double beta_slow) {
  const auto dim = static_cast<double>(rotary_dim);
  const auto correction_dim = [&](double rotations) {
    return dim * std::log(original_context / (rotations * 2 * M_PI)) / (2 * std::log(theta));
  };
  const double low = std::max(std::floor(correction_dim(beta_fast)), 0.0);
  double high = std::min(std::ceil(correction_dim(beta_slow)), dim - 1);
  if (low == high) {
    high += 0.001;
  }
  std::vector<float> f(rotary_dim / 2);
  for (size_t i = 0; i < f.size(); ++i) {
    const double extra = 1.0 / std::pow(theta, static_cast<double>(2 * i) / dim);
    const double inter = extra / factor;
    const double ramp = std::min(1.0, std::max(0.0, (static_cast<double>(i) - low) / (high - low)));
    const double extra_mask = 1.0 - ramp;
    f[i] = static_cast<float>(inter * (1 - extra_mask) + extra * extra_mask);
  }
  return f;
}

void rope(std::span<float> qkv, size_t T, size_t row_width, size_t n_heads, size_t head_dim,
          std::span<const float> freqs, RopePairing pairing) {
  const size_t half_rot = freqs.size();
  const bool neox = pairing == RopePairing::kNeox;
  for (size_t t = 0; t < T; ++t) {
    for (size_t h = 0; h < n_heads; ++h) {
      float* v = qkv.data() + t * row_width + h * head_dim;
      for (size_t i = 0; i < half_rot; ++i) {
        const float ang = static_cast<float>(t) * freqs[i];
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

std::vector<float> causal_attention(std::span<const float> q, size_t q_stride,
                                    std::span<const float> k, std::span<const float> v,
                                    size_t kv_stride, size_t T, size_t n_heads, size_t n_kv_heads,
                                    size_t head_dim, float scale, size_t window) {
  const size_t hd = head_dim;
  const size_t q_w = n_heads * hd;
  std::vector<float> attn(T * q_w, 0.0F);
  const size_t group = n_heads / n_kv_heads;
  std::vector<double> scores(T);
  for (size_t t = 0; t < T; ++t) {
    const size_t begin = window != 0 && t + 1 > window ? t + 1 - window : 0;
    for (size_t h = 0; h < n_heads; ++h) {
      const float* qh = q.data() + t * q_stride + h * hd;
      const size_t kvh = h / group;
      double mx = -std::numeric_limits<double>::infinity();
      for (size_t j = begin; j <= t; ++j) {
        const float* kj = k.data() + j * kv_stride + kvh * hd;
        double s = 0.0;
        for (size_t d = 0; d < hd; ++d) {
          s += static_cast<double>(qh[d]) * kj[d];
        }
        scores[j] = s * scale;
        mx = std::max(mx, scores[j]);
      }
      double sum = 0.0;
      for (size_t j = begin; j <= t; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        sum += scores[j];
      }
      float* o = attn.data() + t * q_w + h * hd;
      for (size_t j = begin; j <= t; ++j) {
        const float* vj = v.data() + j * kv_stride + kvh * hd;
        const auto p = static_cast<float>(scores[j] / sum);
        for (size_t d = 0; d < hd; ++d) {
          o[d] += p * vj[d];
        }
      }
    }
  }
  return attn;
}

std::vector<float> swiglu(std::span<const float> gate_up, size_t T, size_t I) {
  std::vector<float> act(T * I);
  for (size_t t = 0; t < T; ++t) {
    for (size_t i = 0; i < I; ++i) {
      const float gv = gate_up[t * 2 * I + i];
      const float uv = gate_up[t * 2 * I + I + i];
      act[t * I + i] = gv / (1.0F + std::exp(-gv)) * uv;
    }
  }
  return act;
}

std::vector<float> moe(std::span<const float> x, std::span<const float> router,
                       std::span<const float> gate_up, std::span<const float> down, size_t T,
                       size_t H, size_t I, size_t E, size_t top_k, bool norm_topk) {
  std::vector<float> out(T * H, 0.0F);
  std::vector<float> logits(E);
  std::vector<float> gu(2 * I);
  std::vector<float> y(H);
  std::vector<size_t> order(E);
  for (size_t t = 0; t < T; ++t) {
    const auto xt = x.subspan(t * H, H);
    matmul_naive(xt, router, logits, 1, E, H, E);
    std::vector<double> p(E);
    const double top = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (size_t e = 0; e < E; ++e) {
      p[e] = std::exp(logits[e] - top);
      sum += p[e];
      order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
    if (norm_topk) {
      sum = 0.0;
      for (size_t i = 0; i < top_k; ++i) {
        sum += p[order[i]];
      }
    }
    for (size_t i = 0; i < top_k; ++i) {
      const size_t e = order[i];
      matmul_naive(xt, gate_up.subspan(e * 2 * I * H, 2 * I * H), gu, 1, 2 * I, H, 2 * I);
      matmul_naive(swiglu(gu, 1, I), down.subspan(e * H * I, H * I), y, 1, H, I, H);
      for (size_t h = 0; h < H; ++h) {
        out[t * H + h] += static_cast<float>(p[e] / sum) * y[h];
      }
    }
  }
  return out;
}

}  // namespace sydrix::test::ref
