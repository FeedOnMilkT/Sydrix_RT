#include "support/tiny_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

#include "core/xxh64.hpp"
#include "format/sdx_file.hpp"

namespace sydrix::test {

using nlohmann::json;

std::filesystem::path test_tmp_dir() {
  std::filesystem::path dir(SYDRIX_TEST_TMP_DIR);
  std::filesystem::create_directories(dir);
  return dir;
}

json tiny_arch(const TinyConfig& c) {
  json rope = {
      {"kind", c.rope}, {"theta", 10000.0}, {"rotary_dim", c.rotary_dim}, {"scaling", nullptr}};
  if (c.rope == "none") {
    rope = {{"kind", "none"}};
  }
  return json{
      {"arch_version", 1},
      {"vocab_size", c.vocab},
      {"hidden", c.hidden},
      {"n_layers", c.n_layers},
      {"context_length", c.context_length},
      {"tie_embeddings", c.tie_embeddings},
      {"norm", {{"kind", "rmsnorm"}, {"eps", 1e-6}, {"offset", c.norm_offset}}},
      {"rope", rope},
      {"layers",
       {{"pattern",
         {{{"mixer",
            {{"kind", "gqa"},
             {"n_heads", c.n_heads},
             {"n_kv_heads", c.n_kv_heads},
             {"head_dim", c.head_dim},
             {"qk_norm", c.qk_norm},
             {"bias", c.bias}}},
           {"ffn", {{"kind", "dense_swiglu"}, {"intermediate", c.intermediate}}}}}},
        {"repeat", c.n_layers}}},
      {"final_norm", true},
      {"heads", {{"mtp", nullptr}}},
      {"activation_dtype", "f32"},
  };
}

std::vector<TinyTensor> tiny_tensors(const TinyConfig& c) {
  std::mt19937_64 rng(c.seed);
  auto random = [&](std::vector<uint64_t> shape, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    uint64_t n = 1;
    for (auto d : shape) {
      n *= d;
    }
    std::vector<float> v(n);
    for (auto& x : v) {
      x = dist(rng);
    }
    return v;
  };
  const uint64_t H = c.hidden;
  const uint64_t qkv = static_cast<uint64_t>(c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
  const uint64_t q = static_cast<uint64_t>(c.n_heads) * c.head_dim;
  std::vector<TinyTensor> out;
  auto or_matrix = [&](const std::string& d) { return d.empty() ? c.matrix_dtype : d; };
  auto add = [&](const std::string& name, std::vector<uint64_t> shape, float lo, float hi,
                 const std::string& dtype = "") {
    out.push_back({name, shape, random(shape, lo, hi), or_matrix(dtype)});
  };
  add("tok_embd", {c.vocab, H}, -1.0F, 1.0F, c.head_dtype);
  for (uint32_t i = 0; i < c.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    add(p + "attn_norm", {H}, 0.8F, 1.2F);
    add(p + "attn.qkv", {qkv, H}, -0.25F, 0.25F);
    if (or_matrix(c.v_dtype) != c.matrix_dtype) {
      // Row parts: Q+K rows keep matrix_dtype, V rows get v_dtype.
      TinyTensor whole = out.back();
      out.pop_back();
      const uint64_t v_rows = static_cast<uint64_t>(c.n_kv_heads) * c.head_dim;
      const auto split = (qkv - v_rows) * H;
      out.push_back({p + "attn.qkv.part0",
                     {qkv - v_rows, H},
                     {whole.values.begin(), whole.values.begin() + static_cast<ptrdiff_t>(split)},
                     c.matrix_dtype});
      out.push_back({p + "attn.qkv.part1",
                     {v_rows, H},
                     {whole.values.begin() + static_cast<ptrdiff_t>(split), whole.values.end()},
                     c.v_dtype});
    }
    if (c.bias) {
      add(p + "attn.qkv_bias", {qkv}, -0.2F, 0.2F);
    }
    if (c.qk_norm) {
      add(p + "attn.q_norm", {c.head_dim}, 0.8F, 1.2F);
      add(p + "attn.k_norm", {c.head_dim}, 0.8F, 1.2F);
    }
    add(p + "attn.o", {H, q}, -0.15F, 0.15F);
    add(p + "ffn_norm", {H}, 0.8F, 1.2F);
    add(p + "ffn.gate_up", {2ULL * c.intermediate, H}, -0.25F, 0.25F);
    add(p + "ffn.down", {H, c.intermediate}, -0.15F, 0.15F, c.down_dtype);
  }
  add("output_norm", {H}, 0.8F, 1.2F);
  if (!c.tie_embeddings) {
    add("lm_head", {c.vocab, H}, -0.3F, 0.3F, c.head_dtype);
  }
  return out;
}

namespace {

void put_f16(std::vector<uint8_t>& out, float v) {
  const auto h = static_cast<__fp16>(v);
  uint8_t b[2];
  std::memcpy(b, &h, 2);
  out.insert(out.end(), b, b + 2);
}

float round_f16(float v) { return static_cast<float>(static_cast<__fp16>(v)); }

// The planes of sdx-format.md §2.4 for `values` (row-major, rows whole groups), quantized like
// llama.cpp's reference quantizer for q8_0 and with a simple min/max encoding for the
// K-quants (llama.cpp searches better scales; any valid encoding exercises the kernels, since
// the CPU reference dequantizes the same bytes).
std::vector<std::vector<uint8_t>> quantize_planes(const std::string& dtype,
                                                  const std::vector<float>& values) {
  std::vector<std::vector<uint8_t>> planes;
  if (dtype == "q8_0") {
    planes.resize(2);  // qs, scales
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
  } else if (dtype == "q4_k") {
    planes.resize(3);  // qs, scales, dm
    for (size_t g = 0; g < values.size(); g += 256) {
      const float* x = values.data() + g;
      float scale[8], min[8], max_scale = 0.0F, max_min = 0.0F;
      for (int s = 0; s < 8; ++s) {
        float lo = 0.0F, hi = x[32 * s];
        for (int l = 0; l < 32; ++l) {
          lo = std::min(lo, x[32 * s + l]);
          hi = std::max(hi, x[32 * s + l]);
        }
        scale[s] = (hi - lo) / 15.0F;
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
          q[32 * s + l] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 15));
        }
      }
      for (int c = 0; c < 4; ++c) {  // byte 32c + l: q[64c + l] low, q[64c + 32 + l] high
        for (int l = 0; l < 32; ++l) {
          planes[0].push_back(static_cast<uint8_t>(q[64 * c + l] | (q[64 * c + 32 + l] << 4)));
        }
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
      planes[1].insert(planes[1].end(), sc, sc + 12);
      put_f16(planes[2], d);
      put_f16(planes[2], dmin);
    }
  } else if (dtype == "q6_k") {
    planes.resize(4);  // ql, qh, scales, d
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
  }
  return planes;
}

}  // namespace

void write_sdx_file(const std::filesystem::path& path, const json& arch,
                    const std::vector<TinyTensor>& tensors, const std::string& model_id) {
  std::vector<uint8_t> blob;
  json entries = json::array();
  for (const auto& t : tensors) {
    blob.resize(format::align_up(blob.size(), format::kSdxTensorAlignment), 0);
    const uint64_t offset = blob.size();
    const bool vec = t.shape.size() == 1;
    if (vec) {
      const auto* p = reinterpret_cast<const uint8_t*>(t.values.data());
      blob.insert(blob.end(), p, p + t.values.size() * 4);
    } else if (t.dtype != "f16") {
      const auto planes = quantize_planes(t.dtype, t.values);
      for (size_t i = 0; i < planes.size(); ++i) {
        if (i > 0) {
          blob.resize(format::align_up(blob.size(), format::kSdxTensorAlignment), 0);
        }
        blob.insert(blob.end(), planes[i].begin(), planes[i].end());
      }
    } else {
      for (const float v : t.values) {
        put_f16(blob, v);
      }
    }
    const uint64_t bytes = blob.size() - offset;
    entries.push_back({{"name", t.name},
                       {"dtype", vec ? "f32" : t.dtype},
                       {"layout", "row_major"},
                       {"shape", t.shape},
                       {"offset", offset},
                       {"bytes", bytes},
                       {"xxh64", core::xxh64_hex(core::xxh64(blob.data() + offset, bytes))}});
  }
  const json header = {
      {"format", "sdx"},
      {"model_id", model_id},
      {"converter", {{"name", "engine-tests"}, {"version", "0"}}},
      {"source", {{"kind", "hf"}, {"id", "test/tiny"}, {"revision", nullptr}}},
      {"arch", arch},
      {"tokenizer", {{"embedded", false}, {"files", json::array()}}},
      {"metadata", {{"quant", "f16"}}},
      {"tensors", entries},
  };
  const std::string text = header.dump();
  std::vector<uint8_t> file(format::kSdxPreambleBytes);
  std::memcpy(file.data(), "SYDX", 4);
  const uint32_t version = format::kSdxFormatVersion;
  std::memcpy(file.data() + 4, &version, 4);
  const uint64_t len = text.size();
  std::memcpy(file.data() + 8, &len, 8);
  file.insert(file.end(), text.begin(), text.end());
  file.resize(format::align_up(file.size(), format::kSdxDataAlignment), 0);
  file.insert(file.end(), blob.begin(), blob.end());
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
}

std::filesystem::path write_tiny_model(const TinyConfig& c, const std::string& file_name) {
  const auto path = test_tmp_dir() / file_name;
  write_sdx_file(path, tiny_arch(c), tiny_tensors(c));
  return path;
}

}  // namespace sydrix::test
