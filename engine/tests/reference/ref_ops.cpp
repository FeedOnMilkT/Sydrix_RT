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

void rope(std::span<float> qkv, size_t T, size_t row_width, size_t n_heads, size_t head_dim,
          size_t rotary_dim, float theta, RopePairing pairing) {
  const size_t half_rot = rotary_dim / 2;
  const bool neox = pairing == RopePairing::kNeox;
  for (size_t t = 0; t < T; ++t) {
    for (size_t h = 0; h < n_heads; ++h) {
      float* v = qkv.data() + t * row_width + h * head_dim;
      for (size_t i = 0; i < half_rot; ++i) {
        const float e = static_cast<float>(2 * i) / static_cast<float>(rotary_dim);
        const float inv = 1.0F / std::pow(theta, e);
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

std::vector<float> causal_attention(std::span<const float> q, size_t q_stride,
                                    std::span<const float> k, std::span<const float> v,
                                    size_t kv_stride, size_t T, size_t n_heads, size_t n_kv_heads,
                                    size_t head_dim) {
  const size_t hd = head_dim;
  const size_t q_w = n_heads * hd;
  std::vector<float> attn(T * q_w, 0.0F);
  const size_t group = n_heads / n_kv_heads;
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
  std::vector<double> scores(T);
  for (size_t t = 0; t < T; ++t) {
    for (size_t h = 0; h < n_heads; ++h) {
      const float* qh = q.data() + t * q_stride + h * hd;
      const size_t kvh = h / group;
      double mx = -std::numeric_limits<double>::infinity();
      for (size_t j = 0; j <= t; ++j) {
        const float* kj = k.data() + j * kv_stride + kvh * hd;
        double s = 0.0;
        for (size_t d = 0; d < hd; ++d) {
          s += static_cast<double>(qh[d]) * kj[d];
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

}  // namespace sydrix::test::ref
