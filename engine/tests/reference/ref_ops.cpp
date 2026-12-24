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

namespace {

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }
double softplus(double x) { return std::log1p(std::exp(-std::abs(x))) + std::max(x, 0.0); }

// Causal convolution of one channel at token t: `x` is its value at token 0, `stride` apart from
// token to token; the last of the `taps` weights is that of token t.
double convolve(const float* x, size_t stride, const float* w, size_t taps, size_t t) {
  double sum = 0.0;
  for (size_t back = 0; back < taps && back <= t; ++back) {
    sum += static_cast<double>(w[taps - 1 - back]) * x[(t - back) * stride];
  }
  return sum;
}

}  // namespace

std::vector<float> delta_net(std::span<const float> proj, size_t T, const DeltaNet& p) {
  const size_t D = p.dim;
  const size_t width = p.heads * D;
  const size_t qk = p.qk_heads * D;
  // Where the parts of a row start; q is the first one.
  const size_t v_at = p.gated ? 2 * qk : 4 * width + p.heads;
  const size_t gate_at = p.gated ? 2 * qk + width : 3 * width;
  const size_t beta_at = p.gated ? 2 * qk + 2 * width : 4 * width;
  const size_t decay_at = p.gated ? beta_at + p.heads : 2 * width;
  const size_t stride = p.gated ? decay_at + p.heads : 5 * width + p.heads;
  // Channel `i` of those with a convolution, which starts at `at` in a row, at token t.
  const auto convolved = [&](size_t i, size_t at, size_t t) {
    return silu(convolve(proj.data() + at, stride, p.conv.data() + i * p.taps, p.taps, t));
  };
  std::vector<float> out(T * width);
  for (size_t h = 0; h < p.heads; ++h) {
    const size_t shared = h % p.qk_heads * D;
    std::vector<double> S(D * D, 0.0);  // [key dim, value dim]
    for (size_t t = 0; t < T; ++t) {
      const float* row = proj.data() + t * stride;
      std::vector<double> q(D);
      std::vector<double> k(D);
      std::vector<double> recalled(D, 0.0);
      double qq = 1e-6;
      double kk = 1e-6;
      for (size_t i = 0; i < D; ++i) {
        q[i] = convolved(shared + i, shared + i, t);
        k[i] = convolved(qk + shared + i, qk + shared + i, t);
        qq += q[i] * q[i];
        kk += k[i] * k[i];
      }
      for (size_t i = 0; i < D; ++i) {
        q[i] /= std::sqrt(qq);
        k[i] /= std::sqrt(kk);
        double decay = 0.0;
        if (p.gated) {
          decay = std::exp(p.decay_scale[h] *
                           softplus(row[decay_at + h] + static_cast<double>(p.decay_bias[h])));
        } else {
          const double f = row[decay_at + h * D + i] + static_cast<double>(p.decay_bias[h * D + i]);
          decay = std::exp(p.decay_floor * sigmoid(p.decay_scale[h] * f));
        }
        for (size_t j = 0; j < D; ++j) {
          S[i * D + j] *= decay;
          recalled[j] += k[i] * S[i * D + j];
        }
      }
      const double beta = sigmoid(row[beta_at + h]);
      std::vector<double> o(D, 0.0);
      for (size_t j = 0; j < D; ++j) {
        const double v = convolved(2 * qk + h * D + j, v_at + h * D + j, t);
        const double change = beta * (v - recalled[j]);
        for (size_t i = 0; i < D; ++i) {
          S[i * D + j] += k[i] * change;
          o[j] += q[i] * S[i * D + j];
        }
      }
      double squares = 0.0;
      for (auto& v : o) {
        v /= std::sqrt(static_cast<double>(D));
        squares += v * v;
      }
      const double inv = 1.0 / std::sqrt(squares / static_cast<double>(D) + p.eps);
      for (size_t j = 0; j < D; ++j) {
        const double gate = row[gate_at + h * D + j];
        out[t * width + h * D + j] = static_cast<float>(o[j] * inv * (p.o_norm[j] + p.offset) *
                                                        (p.gated ? silu(gate) : sigmoid(gate)));
      }
    }
  }
  return out;
}

std::vector<float> mamba2(std::span<const float> proj, size_t T, const Mamba2& p) {
  const size_t N = p.state;
  const size_t width = p.heads * p.dim;
  const size_t dt_at = 2 * (width + p.groups * N);
  const size_t stride = dt_at + p.heads;
  // Channel `i` of x, B and C, which come after z.
  const auto input = [&](size_t i, size_t t) {
    const double bias = p.conv_bias.empty() ? 0.0 : p.conv_bias[i];
    return silu(bias +
                convolve(proj.data() + width + i, stride, p.conv.data() + i * p.taps, p.taps, t));
  };
  std::vector<double> y(T * width);
  for (size_t h = 0; h < p.heads; ++h) {
    const size_t b_at = width + h / (p.heads / p.groups) * N;
    const size_t c_at = b_at + p.groups * N;
    std::vector<double> S(p.dim * N, 0.0);
    for (size_t t = 0; t < T; ++t) {
      const double dt = softplus(proj[t * stride + dt_at + h] + static_cast<double>(p.dt_bias[h]));
      const double fade = std::exp(dt * p.decay_scale[h]);
      std::vector<double> b(N);
      std::vector<double> c(N);
      for (size_t n = 0; n < N; ++n) {
        b[n] = input(b_at + n, t);
        c[n] = input(c_at + n, t);
      }
      for (size_t d = 0; d < p.dim; ++d) {
        const double x = input(h * p.dim + d, t);
        double read = 0.0;
        for (size_t n = 0; n < N; ++n) {
          auto& s = S[d * N + n];
          s = fade * s + dt * x * b[n];
          read += s * c[n];
        }
        y[t * width + h * p.dim + d] = read + p.skip[h] * x;
      }
    }
  }
  std::vector<float> out(T * width);
  const size_t group = width / p.groups;
  for (size_t first = 0; first < T * width; first += group) {
    const float* z = proj.data() + first / width * stride + first % width;
    double squares = 0.0;
    for (size_t i = 0; i < group; ++i) {
      y[first + i] *= silu(z[i]);
      squares += y[first + i] * y[first + i];
    }
    const double inv = 1.0 / std::sqrt(squares / static_cast<double>(group) + p.eps);
    for (size_t i = 0; i < group; ++i) {
      out[first + i] =
          static_cast<float>(y[first + i] * inv * (p.o_norm[first % width + i] + p.offset));
    }
  }
  return out;
}

std::vector<float> relu2(std::span<const float> x) {
  std::vector<float> out(x.size());
  std::ranges::transform(x, out.begin(), [](float v) { return v > 0.0F ? v * v : 0.0F; });
  return out;
}

void sigmoid_gate(std::span<float> x, std::span<const float> gate, size_t T, size_t width,
                  size_t gate_stride) {
  for (size_t t = 0; t < T; ++t) {
    for (size_t i = 0; i < width; ++i) {
      x[t * width + i] = static_cast<float>(x[t * width + i] * sigmoid(gate[t * gate_stride + i]));
    }
  }
}

std::vector<float> gated_mla(std::span<const float> down, std::span<const float> q, size_t T,
                             const GatedMla& p) {
  const size_t R = 2 * p.freqs.size();
  const size_t dim = p.nope + R;
  const size_t down_w = p.q_rank + p.kv_rank + R + p.heads;
  std::vector<float> out(T * p.heads * p.v_dim);
  for (size_t h = 0; h < p.heads; ++h) {
    std::vector<float> latents(T * p.kv_rank);
    std::vector<float> qh(T * dim);
    std::vector<float> kh(T * dim);
    for (size_t t = 0; t < T; ++t) {
      const auto row = down.subspan(t * down_w + p.q_rank);
      std::copy_n(row.begin(), p.kv_rank, latents.begin() + static_cast<ptrdiff_t>(t * p.kv_rank));
      std::copy_n(q.begin() + static_cast<ptrdiff_t>((t * p.heads + h) * dim), dim,
                  qh.begin() + static_cast<ptrdiff_t>(t * dim));
      for (size_t i = 0; i < p.nope; ++i) {
        double sum = 0.0;
        for (size_t r = 0; r < p.kv_rank; ++r) {
          sum += static_cast<double>(row[r]) * p.k_up_t[(h * p.kv_rank + r) * p.nope + i];
        }
        kh[t * dim + i] = static_cast<float>(sum);
      }
      std::copy_n(row.begin() + static_cast<ptrdiff_t>(p.kv_rank), R,
                  kh.begin() + static_cast<ptrdiff_t>(t * dim + p.nope));
    }
    // The rotary part comes last in a head.
    rope(std::span(qh).subspan(p.nope), T, dim, 1, R, p.freqs, p.pairing);
    rope(std::span(kh).subspan(p.nope), T, dim, 1, R, p.freqs, p.pairing);
    std::vector<float> vh(T * p.v_dim);
    matmul_naive(latents, p.v_up.subspan(h * p.v_dim * p.kv_rank, p.v_dim * p.kv_rank), vh, T,
                 p.v_dim, p.kv_rank, p.v_dim);
    for (size_t t = 0; t < T; ++t) {
      std::vector<double> scores(t + 1);
      for (size_t j = 0; j <= t; ++j) {
        for (size_t i = 0; i < dim; ++i) {
          scores[j] += static_cast<double>(qh[t * dim + i]) * kh[j * dim + i];
        }
        scores[j] /= std::sqrt(static_cast<double>(dim));
      }
      const double top = *std::ranges::max_element(scores);
      double total = 0.0;
      for (auto& s : scores) {
        s = std::exp(s - top);
        total += s;
      }
      const double gate = 1.0 / (1.0 + std::exp(-double{down[(t + 1) * down_w - p.heads + h]}));
      for (size_t i = 0; i < p.v_dim; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j <= t; ++j) {
          sum += scores[j] * vh[j * p.v_dim + i];
        }
        out[(t * p.heads + h) * p.v_dim + i] = static_cast<float>(sum / total * gate);
      }
    }
  }
  return out;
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

std::vector<std::pair<size_t, double>> route(std::span<const float> logits, const Router& r,
                                             double* margin) {
  double closest = std::numeric_limits<double>::infinity();
  const size_t E = logits.size();
  std::vector<double> score(E);
  double sum = 0.0;
  const double top = *std::max_element(logits.begin(), logits.end());
  for (size_t e = 0; e < E; ++e) {
    score[e] = r.sigmoid ? 1.0 / (1.0 + std::exp(-static_cast<double>(logits[e])))
                         : std::exp(logits[e] - top);
    sum += score[e];
  }
  for (size_t e = 0; e < E && !r.sigmoid; ++e) {
    score[e] /= sum;
  }
  std::vector<double> rank = score;
  for (size_t e = 0; e < r.bias.size(); ++e) {
    rank[e] += r.bias[e];
  }
  std::vector<size_t> allowed;
  if (r.groups_used < r.groups) {
    const size_t size = E / r.groups;
    std::vector<std::pair<double, size_t>> groups;
    for (size_t g = 0; g < r.groups; ++g) {
      const auto first = rank.begin() + static_cast<ptrdiff_t>(g * size);
      std::vector<double> members(first, first + static_cast<ptrdiff_t>(size));
      std::sort(members.rbegin(), members.rend());
      groups.emplace_back(-(members[0] + members[1]), g);  // the best first, then the lowest index
    }
    std::sort(groups.begin(), groups.end());
    closest = groups[r.groups_used].first - groups[r.groups_used - 1].first;
    for (size_t i = 0; i < r.groups_used; ++i) {
      for (size_t e = 0; e < size; ++e) {
        allowed.push_back(groups[i].second * size + e);
      }
    }
    std::sort(allowed.begin(), allowed.end());
  } else {
    for (size_t e = 0; e < E; ++e) {
      allowed.push_back(e);
    }
  }
  std::stable_sort(allowed.begin(), allowed.end(),
                   [&](size_t a, size_t b) { return rank[a] > rank[b]; });
  if (allowed.size() > r.top_k) {
    closest = std::min(closest, rank[allowed[r.top_k - 1]] - rank[allowed[r.top_k]]);
  }
  if (margin != nullptr) {
    *margin = closest;
  }
  allowed.resize(r.top_k);
  double chosen = 0.0;
  for (const size_t e : allowed) {
    chosen += score[e];
  }
  std::vector<std::pair<size_t, double>> out;
  for (const size_t e : allowed) {
    out.emplace_back(e, r.scale * score[e] / (r.norm_topk ? chosen : 1.0));
  }
  return out;
}

std::vector<float> moe(std::span<const float> x, std::span<const float> router,
                       std::span<const float> gate_up, std::span<const float> down, size_t T,
                       size_t H, size_t I, size_t E, const Router& r, size_t shared) {
  std::vector<float> out(T * H, 0.0F);
  std::vector<float> logits(E);
  std::vector<float> gu(2 * I);
  std::vector<float> y(H);
  for (size_t t = 0; t < T; ++t) {
    const auto xt = x.subspan(t * H, H);
    matmul_naive(xt, router, logits, 1, E, H, E);
    auto experts = route(logits, r);
    for (size_t s = 0; s < shared; ++s) {
      experts.emplace_back(E + s, 1.0);
    }
    for (const auto& [e, p] : experts) {
      matmul_naive(xt, gate_up.subspan(e * 2 * I * H, 2 * I * H), gu, 1, 2 * I, H, 2 * I);
      matmul_naive(swiglu(gu, 1, I), down.subspan(e * H * I, H * I), y, 1, H, I, H);
      for (size_t h = 0; h < H; ++h) {
        out[t * H + h] += static_cast<float>(p) * y[h];
      }
    }
  }
  return out;
}

}  // namespace sydrix::test::ref
