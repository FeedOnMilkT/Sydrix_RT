#include "reference/dtype_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "format/sdx_file.hpp"

namespace sydrix::test {

namespace {

using format::SdxDtype;

const uint8_t* plane(const StoredTensor& t, uint32_t i) {
  return t.data + format::plane_offset(t.dtype, t.n, i);
}

float f16_at(const uint8_t* p, size_t i) {
  return static_cast<float>(reinterpret_cast<const __fp16*>(p)[i]);
}

void put_f16(std::vector<uint8_t>& out, float v) {
  const auto h = static_cast<__fp16>(v);
  uint8_t b[2];
  std::memcpy(b, &h, 2);
  out.insert(out.end(), b, b + 2);
}

float round_f16(float v) { return static_cast<float>(static_cast<__fp16>(v)); }

// Dequantizers: written straight from the GGML reference (dequantize_row_q8_0 / q5_0 / q4_K /
// q5_K / q6_K), so the engine's kernels are checked against a second implementation, not against
// themselves.

std::vector<float> dequant_f32(const StoredTensor& t) {
  std::vector<float> v(t.bytes / 4);
  std::memcpy(v.data(), t.data, t.bytes);
  return v;
}

std::vector<float> dequant_f16(const StoredTensor& t) {
  std::vector<float> v(t.bytes / 2);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = f16_at(t.data, i);
  }
  return v;
}

std::vector<float> dequant_q8_0(const StoredTensor& t) {
  const auto* qs = reinterpret_cast<const int8_t*>(t.data);
  const uint8_t* scales = plane(t, 1);
  std::vector<float> v(t.n);
  for (size_t i = 0; i < t.n; ++i) {
    v[i] = static_cast<float>(qs[i]) * f16_at(scales, i / 32);
  }
  return v;
}

std::vector<float> dequant_q5_0(const StoredTensor& t) {
  const uint8_t* qh = plane(t, 1);
  const uint8_t* scales = plane(t, 2);
  std::vector<float> v(t.n);
  for (size_t b = 0; b < t.n / 32; ++b) {
    uint32_t high = 0;
    std::memcpy(&high, qh + 4 * b, 4);
    const float d = f16_at(scales, b);
    for (size_t j = 0; j < 16; ++j) {
      const uint8_t two = t.data[16 * b + j];
      const uint32_t x0 = (two & 0x0F) | (((high >> j) & 1U) << 4);
      const uint32_t x1 = (two >> 4) | (((high >> (j + 16)) & 1U) << 4);
      v[32 * b + j] = (static_cast<float>(x0) - 16.0F) * d;
      v[32 * b + j + 16] = (static_cast<float>(x1) - 16.0F) * d;
    }
  }
  return v;
}

// q4_k and q5_k, which has a fifth bit in the plane qh: bit j of byte l for weight l of sub-block
// j.
std::vector<float> dequant_sub_blocks(const StoredTensor& t, const uint8_t* qh,
                                      const uint8_t* scales, const uint8_t* dm) {
  const uint8_t* qs = t.data;
  std::vector<float> v(t.n);
  for (size_t b = 0; b < t.n / 256; ++b) {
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
        const int fifths = qh != nullptr ? qh[b * 32 + static_cast<size_t>(l)] >> j : 0;
        y[l] = d1 * static_cast<float>((q[l] & 0xF) + (fifths & 1) * 16) - mn1;
        y[l + 32] = d2 * static_cast<float>((q[l] >> 4) + ((fifths >> 1) & 1) * 16) - mn2;
      }
      q += 32;
      y += 64;
    }
  }
  return v;
}

std::vector<float> dequant_q4_k(const StoredTensor& t) {
  return dequant_sub_blocks(t, nullptr, plane(t, 1), plane(t, 2));
}

std::vector<float> dequant_q5_k(const StoredTensor& t) {
  return dequant_sub_blocks(t, plane(t, 1), plane(t, 2), plane(t, 3));
}

std::vector<float> dequant_q6_k(const StoredTensor& t) {
  const uint8_t* ql_all = t.data;
  const uint8_t* qh_all = plane(t, 1);
  const auto* sc_all = reinterpret_cast<const int8_t*>(plane(t, 2));
  const uint8_t* d_all = plane(t, 3);
  std::vector<float> v(t.n);
  for (size_t b = 0; b < t.n / 256; ++b) {
    const uint8_t* ql = ql_all + b * 128;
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

// Quantizers for test models. q8_0 and q5_0 follow llama.cpp's reference quantizer; K-quants use a
// simple min/max encoding (llama.cpp searches better scales). Any valid encoding exercises the
// kernels, because the CPU reference dequantizes the same bytes.

std::vector<std::vector<uint8_t>> quantize_f32(std::span<const float> values) {
  const auto* p = reinterpret_cast<const uint8_t*>(values.data());
  return {std::vector<uint8_t>(p, p + values.size() * 4)};
}

std::vector<std::vector<uint8_t>> quantize_f16(std::span<const float> values) {
  std::vector<uint8_t> out;
  for (const float v : values) {
    put_f16(out, v);
  }
  return {out};
}

std::vector<std::vector<uint8_t>> quantize_q8_0(std::span<const float> values) {
  std::vector<std::vector<uint8_t>> planes(2);  // qs, scales
  for (size_t g = 0; g < values.size(); g += 32) {
    float amax = 0.0F;
    for (size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::fabs(values[g + j]));
    }
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    for (size_t j = 0; j < 32; ++j) {
      planes[0].push_back(
          static_cast<uint8_t>(static_cast<int8_t>(std::lround(values[g + j] * id))));
    }
    put_f16(planes[1], d);
  }
  return planes;
}

std::vector<std::vector<uint8_t>> quantize_q5_0(std::span<const float> values) {
  std::vector<std::vector<uint8_t>> planes(3);  // qs, qh, scales
  for (size_t g = 0; g < values.size(); g += 32) {
    float peak = 0.0F;  // the value of largest magnitude, with its sign: it maps to -16
    for (size_t j = 0; j < 32; ++j) {
      peak = std::fabs(values[g + j]) > std::fabs(peak) ? values[g + j] : peak;
    }
    const float d = peak / -16.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    const auto level = [&](size_t j) {
      return static_cast<uint32_t>(std::min(31, static_cast<int>(values[g + j] * id + 16.5F)));
    };
    uint32_t high = 0;
    for (size_t j = 0; j < 16; ++j) {
      const uint32_t x0 = level(j);
      const uint32_t x1 = level(j + 16);
      planes[0].push_back(static_cast<uint8_t>((x0 & 0x0F) | ((x1 & 0x0F) << 4)));
      high |= ((x0 >> 4) << j) | ((x1 >> 4) << (j + 16));
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(&high);
    planes[1].insert(planes[1].end(), bytes, bytes + 4);
    put_f16(planes[2], d);
  }
  return planes;
}

// `bits`: 4 or 5. Planes qs, [qh,] scales, dm.
std::vector<std::vector<uint8_t>> quantize_sub_blocks(std::span<const float> values, int bits) {
  std::vector<uint8_t> qs, qh, scales, dm;
  const int most = (1 << bits) - 1;
  for (size_t g = 0; g < values.size(); g += 256) {
    const float* x = values.data() + g;
    float scale[8], min[8], max_scale = 0.0F, max_min = 0.0F;
    for (int s = 0; s < 8; ++s) {
      float lo = 0.0F, hi = x[32 * s];
      for (int l = 0; l < 32; ++l) {
        lo = std::min(lo, x[32 * s + l]);
        hi = std::max(hi, x[32 * s + l]);
      }
      scale[s] = (hi - lo) / static_cast<float>(most);
      min[s] = -lo;
      max_scale = std::max(max_scale, scale[s]);
      max_min = std::max(max_min, min[s]);
    }
    const float d = round_f16(max_scale / 63.0F);
    const float dmin = round_f16(max_min / 63.0F);
    int ls[8], lm[8];
    uint8_t q[256];
    for (int s = 0; s < 8; ++s) {
      ls[s] = d > 0.0F ? std::clamp(static_cast<int>(std::lround(scale[s] / d)), 0, 63) : 0;
      lm[s] = dmin > 0.0F ? std::clamp(static_cast<int>(std::lround(min[s] / dmin)), 0, 63) : 0;
      const float d1 = d * static_cast<float>(ls[s]);
      const float m1 = dmin * static_cast<float>(lm[s]);
      for (int l = 0; l < 32; ++l) {
        const float v = d1 > 0.0F ? (x[32 * s + l] + m1) / d1 : 0.0F;
        q[32 * s + l] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, most));
      }
    }
    for (int c = 0; c < 4; ++c) {  // byte 32c + l: q[64c + l] low, q[64c + 32 + l] high
      for (int l = 0; l < 32; ++l) {
        qs.push_back(static_cast<uint8_t>((q[64 * c + l] & 0xF) | (q[64 * c + 32 + l] << 4)));
      }
    }
    for (int l = 0; l < 32; ++l) {
      uint32_t fifths = 0;
      for (int s = 0; s < 8; ++s) {
        fifths |= static_cast<uint32_t>(q[32 * s + l] >> 4) << s;
      }
      qh.push_back(static_cast<uint8_t>(fifths));
    }
    uint8_t sc[12] = {};
    for (int j = 0; j < 8; ++j) {  // quantize_row_q4_K_ref's packing
      if (j < 4) {
        sc[j] = static_cast<uint8_t>(ls[j]);
        sc[j + 4] = static_cast<uint8_t>(lm[j]);
      } else {
        sc[j + 4] = static_cast<uint8_t>((ls[j] & 0xF) | ((lm[j] & 0xF) << 4));
        sc[j - 4] |= static_cast<uint8_t>((ls[j] >> 4) << 6);
        sc[j] |= static_cast<uint8_t>((lm[j] >> 4) << 6);
      }
    }
    scales.insert(scales.end(), sc, sc + 12);
    put_f16(dm, d);
    put_f16(dm, dmin);
  }
  if (bits == 4) {
    return {qs, scales, dm};
  }
  return {qs, qh, scales, dm};
}

std::vector<std::vector<uint8_t>> quantize_q4_k(std::span<const float> values) {
  return quantize_sub_blocks(values, 4);
}

std::vector<std::vector<uint8_t>> quantize_q5_k(std::span<const float> values) {
  return quantize_sub_blocks(values, 5);
}

std::vector<std::vector<uint8_t>> quantize_q6_k(std::span<const float> values) {
  std::vector<std::vector<uint8_t>> planes(4);  // ql, qh, scales, d
  for (size_t g = 0; g < values.size(); g += 256) {
    const float* x = values.data() + g;
    float scale[16], max_scale = 0.0F;
    for (int s = 0; s < 16; ++s) {
      float amax = 0.0F;
      for (int l = 0; l < 16; ++l) {
        amax = std::max(amax, std::fabs(x[16 * s + l]));
      }
      scale[s] = amax / 31.0F;
      max_scale = std::max(max_scale, scale[s]);
    }
    const float d = round_f16(max_scale / 127.0F);
    int8_t ls[16];
    uint8_t q[256];
    for (int s = 0; s < 16; ++s) {
      ls[s] = static_cast<int8_t>(
          d > 0.0F ? std::clamp(static_cast<int>(std::lround(scale[s] / d)), 0, 127) : 0);
      const float d1 = d * static_cast<float>(ls[s]);
      for (int l = 0; l < 16; ++l) {
        const float v = d1 > 0.0F ? x[16 * s + l] / d1 : 0.0F;
        q[16 * s + l] =
            static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), -32, 31) + 32);
      }
    }
    uint8_t ql[128], qh[64];
    for (int h = 0; h < 2; ++h) {  // quantize_row_q6_K_ref's packing
      for (int l = 0; l < 32; ++l) {
        const uint8_t q1 = q[128 * h + l], q2 = q[128 * h + l + 32];
        const uint8_t q3 = q[128 * h + l + 64], q4 = q[128 * h + l + 96];
        ql[64 * h + l] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
        ql[64 * h + l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
        qh[32 * h + l] = static_cast<uint8_t>((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) |
                                              ((q4 >> 4) << 6));
      }
    }
    planes[0].insert(planes[0].end(), ql, ql + 128);
    planes[1].insert(planes[1].end(), qh, qh + 64);
    for (const int8_t v : ls) {
      planes[2].push_back(static_cast<uint8_t>(v));
    }
    put_f16(planes[3], d);
  }
  return planes;
}

// Rows follow format::kDtypes. The static_assert below rejects a missing or misplaced row, so a
// dtype cannot be added to the engine without a way to read and write it in the tests.
constexpr std::array<DtypeCodec, format::kDtypeCount> kCodecs = {{
    {SdxDtype::kF32, dequant_f32, quantize_f32},
    {SdxDtype::kF16, dequant_f16, quantize_f16},
    {SdxDtype::kQ8_0, dequant_q8_0, quantize_q8_0},
    {SdxDtype::kQ4K, dequant_q4_k, quantize_q4_k},
    {SdxDtype::kQ6K, dequant_q6_k, quantize_q6_k},
    {SdxDtype::kQ5_0, dequant_q5_0, quantize_q5_0},
    {SdxDtype::kQ5K, dequant_q5_k, quantize_q5_k},
}};

constexpr bool codecs_match_table() {
  for (size_t i = 0; i < kCodecs.size(); ++i) {
    if (kCodecs[i].id != format::kDtypes[i].id || kCodecs[i].dequant_row == nullptr ||
        kCodecs[i].quantize_row == nullptr) {
      return false;
    }
  }
  return true;
}
static_assert(
    codecs_match_table(),
    "every format::kDtypes row needs a DtypeCodec with both functions, in the same order");

}  // namespace

const DtypeCodec& codec(format::SdxDtype d) { return kCodecs[format::index_of(d)]; }

}  // namespace sydrix::test
