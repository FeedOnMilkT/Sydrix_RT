#include "reference/ref_forward.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace sydrix::test {

namespace {

using runtime::WeightRef;

float f16_at(const uint8_t* p, size_t i) {
  return static_cast<float>(reinterpret_cast<const __fp16*>(p)[i]);
}

// Dequantizes a whole tensor to f32, written straight from the GGML reference dequantizers
// (dequantize_row_q8_0 / q4_K / q6_K) over the .sdx planes. n = element count, needed for the
// quantized dtypes, whose byte size includes plane padding; rows are whole groups.
std::vector<float> load(const uint8_t* base, const WeightRef& w, size_t n = 0) {
  using format::SdxDtype;
  const uint8_t* p = base + w.offset;
  auto plane = [&](uint32_t i) { return p + format::plane_offset(w.dtype, n, i); };
  if (w.dtype == SdxDtype::kQ8_0) {
    const auto* qs = reinterpret_cast<const int8_t*>(p);
    const uint8_t* scales = plane(1);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i] = static_cast<float>(qs[i]) * f16_at(scales, i / 32);
    }
    return v;
  }
  if (w.dtype == SdxDtype::kQ4K) {
    const uint8_t* qs = p;
    const uint8_t* scales = plane(1);
    const uint8_t* dm = plane(2);
    std::vector<float> v(n);
    for (size_t b = 0; b < n / 256; ++b) {
      const uint8_t* q = qs + b * 128;
      const uint8_t* sc = scales + b * 12;
      const float d = f16_at(dm, 2 * b);
      const float dmin = f16_at(dm, 2 * b + 1);
      float* y = v.data() + b * 256;
      for (int j = 0; j < 8; j += 2) {  // 64 weights per step, as get_scale_min_k4 pairs them
        auto scale_min = [&](int k, int* s, int* m) {
          if (k < 4) {
            *s = sc[k] & 63;
            *m = sc[k + 4] & 63;
          } else {
            *s = (sc[k + 4] & 0xF) | ((sc[k - 4] >> 6) << 4);
            *m = (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4);
          }
        };
        int s1 = 0, m1 = 0, s2 = 0, m2 = 0;
        scale_min(j, &s1, &m1);
        scale_min(j + 1, &s2, &m2);
        const float d1 = d * static_cast<float>(s1), mn1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(s2), mn2 = dmin * static_cast<float>(m2);
        for (int l = 0; l < 32; ++l) {
          y[l] = d1 * static_cast<float>(q[l] & 0xF) - mn1;
          y[l + 32] = d2 * static_cast<float>(q[l] >> 4) - mn2;
        }
        q += 32;
        y += 64;
      }
    }
    return v;
  }
  if (w.dtype == SdxDtype::kQ6K) {
    const uint8_t* qh_all = plane(1);
    const auto* sc_all = reinterpret_cast<const int8_t*>(plane(2));
    const uint8_t* d_all = plane(3);
    std::vector<float> v(n);
    for (size_t b = 0; b < n / 256; ++b) {
      const uint8_t* ql = p + b * 128;
      const uint8_t* qh = qh_all + b * 64;
      const int8_t* sc = sc_all + b * 16;
      const float d = f16_at(d_all, b);
      float* y = v.data() + b * 256;
      for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
          const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
          y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
          y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
          y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
      }
    }
    return v;
  }
  if (w.dtype == SdxDtype::kF32) {
    std::vector<float> v(w.bytes / 4);
    std::memcpy(v.data(), p, w.bytes);
    return v;
  }
  std::vector<float> v(w.bytes / 2);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = f16_at(p, i);
  }
  return v;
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
    const auto& g = L.blocks.gqa;
    const size_t hd = g.head_dim;
    const size_t qkv_w = g.qkv_width();
    const size_t q_w = g.q_width();
    const size_t kv_w = g.kv_width();

    std::vector<float> xn = x;
    rmsnorm_rows(xn.data(), T, H, H, load(base, L.attn_norm), a.norm.eps, a.norm.offset);
    auto qkv = matmul(xn, T, H, base, L.qkv, qkv_w);
    if (g.bias) {
      const auto b = load(base, L.qkv_bias);
      for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < qkv_w; ++i) {
          qkv[t * qkv_w + i] += b[i];
        }
      }
    }
    if (g.qk_norm) {
      const auto qn = load(base, L.q_norm);
      const auto kn = load(base, L.k_norm);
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
    const auto mix = matmul(attn, T, q_w, base, L.o, H);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] += mix[i];
    }

    xn = x;
    rmsnorm_rows(xn.data(), T, H, H, load(base, L.ffn_norm), a.norm.eps, a.norm.offset);
    const size_t I = L.blocks.swiglu.intermediate;
    const auto gu = matmul(xn, T, H, base, L.gate_up, 2 * I);
    std::vector<float> act(T * I);
    for (size_t t = 0; t < T; ++t) {
      for (size_t i = 0; i < I; ++i) {
        const float gv = gu[t * 2 * I + i];
        const float uv = gu[t * 2 * I + I + i];
        act[t * I + i] = gv / (1.0F + std::exp(-gv)) * uv;
      }
    }
    const auto ffn = matmul(act, T, I, base, L.down, H);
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
