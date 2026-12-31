#include "support/tiny_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <random>

#include "core/xxh64.hpp"
#include "format/sdx_file.hpp"
#include "reference/dtype_codec.hpp"

namespace sydrix::test {

using nlohmann::json;

std::filesystem::path test_tmp_dir() {
  std::filesystem::path dir(SYDRIX_TEST_TMP_DIR);
  std::filesystem::create_directories(dir);
  return dir;
}

namespace {

const std::string& layer_parts_of(const TinyConfig& c, uint32_t layer) {
  static const std::string kBoth = "both";
  return c.layer_parts.empty() ? kBoth : c.layer_parts[layer % c.layer_parts.size()];
}

// Drops the tensors of the sub-blocks that the layers lack.
void drop_missing_parts(const TinyConfig& c, std::vector<TinyTensor>& tensors) {
  std::erase_if(tensors, [&](const TinyTensor& t) {
    if (!t.name.starts_with("layers.")) {
      return false;
    }
    const auto dot = t.name.find('.', 7);
    const auto layer = static_cast<uint32_t>(std::stoul(t.name.substr(7, dot - 7)));
    const std::string rest = t.name.substr(dot + 1);
    const auto& parts = layer_parts_of(c, layer);
    const bool mixer_tensor = rest.starts_with("attn");
    return mixer_tensor ? parts == "ffn" : parts == "mixer";
  });
}

uint32_t mamba_head_dim(const TinyConfig& c) {
  return c.mamba_head_dim != 0 ? c.mamba_head_dim : kTinyMambaHeadDim;
}

}  // namespace

json tiny_arch(const TinyConfig& c) {
  json rope = {
      {"kind", c.rope}, {"theta", 10000.0}, {"rotary_dim", c.rotary_dim}, {"scaling", nullptr}};
  if (c.rope == "none") {
    rope = {{"kind", "none"}};
  }
  json ffn = {{"kind", "dense_swiglu"}, {"intermediate", c.intermediate}};
  if (!c.ffn_gate) {
    ffn = {{"kind", "dense"}, {"intermediate", c.intermediate}, {"activation", "relu2"}};
  }
  if (c.n_experts != 0) {
    ffn = {{"kind", "moe"},
           {"n_experts", c.n_experts},
           {"top_k", c.top_k},
           {"n_shared", c.n_shared},
           {"expert_intermediate", c.intermediate},
           {"router", {{"score", "softmax"}, {"norm_topk", c.norm_topk}}}};
    if (c.expert_groups != 0) {
      ffn["router"].update({{"score", "sigmoid"},
                            {"scale", 2.5},
                            {"bias", true},
                            {"groups", c.expert_groups},
                            {"groups_used", (c.expert_groups + 1) / 2}});
    }
  }
  json gqa = {{"kind", "gqa"},          {"n_heads", c.n_heads}, {"n_kv_heads", c.n_kv_heads},
              {"head_dim", c.head_dim}, {"qk_norm", c.qk_norm}, {"bias", c.bias}};
  if (c.output_gate) {
    gqa["output_gate"] = true;
  }
  json mtp = nullptr;
  if (c.mtp) {
    mtp = {{"layers", json::array({{{"mixer", gqa}, {"ffn", ffn}}})}};
  }
  json pattern = json::array();
  for (uint32_t i = 0; i < c.n_layers; ++i) {
    json mixer = gqa;
    const std::string& kind = c.mixers[i % c.mixers.size()];
    if (kind == "kda") {
      mixer = {{"kind", kind},
               {"n_heads", c.n_heads},
               {"head_dim", kTinyDeltaHeadDim},
               {"conv_kernel", kTinyTaps},
               {"decay_floor", -5.0}};
    } else if (kind == "gated_delta_net") {
      mixer = {
          {"kind", kind},         {"n_heads", c.n_heads},          {"n_qk_heads", c.n_heads / 2},
          {"qk_layout", "tiled"}, {"head_dim", kTinyDeltaHeadDim}, {"conv_kernel", kTinyTaps}};
    } else if (kind == "mamba2") {
      mixer = {{"kind", kind},
               {"n_heads", c.n_heads},
               {"head_dim", mamba_head_dim(c)},
               {"d_state", kTinyMambaState},
               {"n_groups", c.n_heads / 2},
               {"conv_kernel", kTinyTaps},
               {"conv_bias", c.bias}};
    } else if (kind == "gated_mla") {
      mixer = {{"kind", kind},
               {"n_heads", c.n_heads},
               {"q_rank", kTinyQRank},
               {"kv_rank", kTinyKvRank},
               {"nope_dim", kTinyNopeDim},
               {"v_dim", kTinyVDim},
               {"rope",
                {{"kind", c.rope},
                 {"theta", 10000.0},
                 {"rotary_dim", kTinyLatentRotary},
                 {"scaling", nullptr}}}};
    } else if (c.window != 0 && i + 1 < c.n_layers) {
      mixer["kind"] = "swa";
      mixer["window"] = c.window;
    } else if (c.window != 0) {
      mixer["rope"] = rope;
      mixer["rope"]["scaling"] = {{"kind", "yarn"},
                                  {"factor", 16.0},
                                  {"original_context", 64},
                                  {"beta_fast", 32.0},
                                  {"beta_slow", 1.0}};
    }
    const bool has_o_norm = kind == "kda" || kind == "gated_delta_net" || kind == "mamba2";
    if (has_o_norm && c.o_norm_offset != 0.0F) {
      mixer["o_norm_offset"] = c.o_norm_offset;
    }
    json layer = {{"mixer", mixer}, {"ffn", ffn}};
    if (const auto& parts = layer_parts_of(c, i); parts == "ffn") {
      layer.erase("mixer");
    } else if (parts == "mixer") {
      layer["ffn"] = nullptr;
    }
    pattern.push_back(layer);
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
      {"layers", {{"pattern", pattern}, {"repeat", 1}}},
      {"final_norm", true},
      {"heads", {{"mtp", mtp}}},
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
  const uint64_t q = static_cast<uint64_t>(c.n_heads) * c.head_dim;
  const uint64_t qkv =
      (c.output_gate ? q : 0) + static_cast<uint64_t>(c.n_heads + 2 * c.n_kv_heads) * c.head_dim;
  std::vector<TinyTensor> out;
  auto add = [&](const std::string& name, std::vector<uint64_t> shape, float lo, float hi,
                 std::optional<format::SdxDtype> dtype = std::nullopt) {
    out.push_back({name, shape, random(shape, lo, hi), dtype.value_or(c.matrix_dtype)});
  };
  add("tok_embd", {c.vocab, H}, -1.0F, 1.0F, c.head_dtype);
  const auto add_layer = [&](const std::string& p, const std::string& kind) {
    add(p + "attn_norm", {H}, 0.8F, 1.2F);
    if (kind != "gqa") {
      const uint64_t n = c.n_heads;
      if (kind == "kda") {
        const uint64_t width = n * kTinyDeltaHeadDim;
        add(p + "attn.proj", {5 * width + n, H}, -0.25F, 0.25F);
        add(p + "attn.conv", {3 * width, kTinyTaps}, -0.6F, 0.8F, format::SdxDtype::kF32);
        add(p + "attn.decay_bias", {width}, -6.0F, 1.0F);
        add(p + "attn.decay_scale", {n}, 0.5F, 1.5F);
        add(p + "attn.o_norm", {kTinyDeltaHeadDim}, 0.8F, 1.2F);
        add(p + "attn.o", {H, width}, -0.15F, 0.15F);
      } else if (kind == "gated_delta_net") {
        const uint64_t width = n * kTinyDeltaHeadDim;  // the queries and the keys have half of it
        add(p + "attn.proj", {3 * width + 2 * n, H}, -0.25F, 0.25F);
        add(p + "attn.conv", {2 * width, kTinyTaps}, -0.6F, 0.8F, format::SdxDtype::kF32);
        add(p + "attn.decay_bias", {n}, -4.0F, 1.0F);
        add(p + "attn.decay_scale", {n}, -1.5F, -0.05F);
        add(p + "attn.o_norm", {kTinyDeltaHeadDim}, 0.8F, 1.2F);
        add(p + "attn.o", {H, width}, -0.15F, 0.15F);
      } else if (kind == "mamba2") {
        const uint64_t width = n * mamba_head_dim(c);
        const uint64_t channels = width + n * kTinyMambaState;  // B and C of n / 2 groups
        add(p + "attn.proj", {width + channels + n, H}, -0.25F, 0.25F);
        add(p + "attn.conv", {channels, kTinyTaps}, -0.6F, 0.8F, format::SdxDtype::kF32);
        if (c.bias) {
          add(p + "attn.conv_bias", {channels}, -0.2F, 0.2F);
        }
        add(p + "attn.decay_scale", {n}, -8.0F, -0.5F);
        add(p + "attn.dt_bias", {n}, -4.0F, 0.0F);
        add(p + "attn.skip", {n}, -1.0F, 1.0F);
        add(p + "attn.o_norm", {width}, 0.8F, 1.2F);
        add(p + "attn.o", {H, width}, -0.15F, 0.15F);
      } else {
        const bool k_quant = c.matrix_dtype == format::SdxDtype::kQ4K;
        add(p + "attn.down", {kTinyQRank + kTinyKvRank + kTinyLatentRotary + n, H}, -0.25F, 0.25F);
        add(p + "attn.q_norm", {kTinyQRank}, 0.8F, 1.2F);
        add(p + "attn.kv_norm", {kTinyKvRank}, 0.8F, 1.2F);
        add(p + "attn.q_up", {n * (kTinyNopeDim + kTinyLatentRotary), kTinyQRank}, -0.15F, 0.15F);
        // Its rows are shorter than a group of the k-quants, as in Ling.
        add(p + "attn.k_up_t", {n * kTinyKvRank, kTinyNopeDim}, -0.15F, 0.15F,
            k_quant ? format::SdxDtype::kQ5_0 : c.matrix_dtype);
        add(p + "attn.v_up", {n * kTinyVDim, kTinyKvRank}, -0.15F, 0.15F);
        add(p + "attn.o", {H, n * kTinyVDim}, -0.15F, 0.15F);
      }
    } else {
      add(p + "attn.qkv", {qkv, H}, -0.25F, 0.25F);
      const format::SdxDtype v_dtype = c.v_dtype.value_or(c.matrix_dtype);
      if (v_dtype != c.matrix_dtype) {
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
                       v_dtype});
      }
      if (c.bias) {
        add(p + "attn.qkv_bias", {qkv}, -0.2F, 0.2F);
      }
      if (c.qk_norm) {
        add(p + "attn.q_norm", {c.head_dim}, 0.8F, 1.2F);
        add(p + "attn.k_norm", {c.head_dim}, 0.8F, 1.2F);
      }
      add(p + "attn.o", {H, q}, -0.15F, 0.15F);
    }
    add(p + "ffn_norm", {H}, 0.8F, 1.2F);
    if (c.n_experts == 0 && !c.ffn_gate) {
      add(p + "ffn.up", {c.intermediate, H}, -0.25F, 0.25F);
      add(p + "ffn.down", {H, c.intermediate}, -0.15F, 0.15F, c.down_dtype);
    } else if (c.n_experts == 0) {
      add(p + "ffn.gate_up", {2ULL * c.intermediate, H}, -0.25F, 0.25F);
      add(p + "ffn.down", {H, c.intermediate}, -0.15F, 0.15F, c.down_dtype);
    } else {
      const uint64_t E = c.n_experts;
      const uint64_t stacked = E + c.n_shared;
      add(p + "ffn.router", {E, H}, -0.5F, 0.5F, format::SdxDtype::kF32);
      if (c.expert_groups != 0) {
        add(p + "ffn.router_bias", {E}, -0.3F, 0.3F);
      }
      add(p + "ffn.experts.gate_up", {stacked * 2 * c.intermediate, H}, -0.25F, 0.25F);
      add(p + "ffn.experts.down", {stacked * H, c.intermediate}, -0.15F, 0.15F, c.down_dtype);
    }
  };
  for (uint32_t i = 0; i < c.n_layers; ++i) {
    add_layer("layers." + std::to_string(i) + ".", c.mixers[i % c.mixers.size()]);
  }
  add("output_norm", {H}, 0.8F, 1.2F);
  if (!c.tie_embeddings) {
    add("lm_head", {c.vocab, H}, -0.3F, 0.3F, c.head_dtype);
  }
  drop_missing_parts(c, out);
  if (c.mtp) {
    add("mtp.0.enorm", {H}, 0.8F, 1.2F);
    add("mtp.0.hnorm", {H}, 0.8F, 1.2F);
    add("mtp.0.eh_proj", {H, 2 * H}, -0.15F, 0.15F);
    add("mtp.0.norm", {H}, 0.8F, 1.2F);
    add_layer("mtp.0.", "gqa");
  }
  if (c.mtp_mostly_right) {
    for (auto& t : out) {
      if (t.name.ends_with("attn.o") || t.name.ends_with("ffn.down")) {
        std::ranges::for_each(t.values, [](float& v) { v *= 0.1F; });
      } else if (t.name == "lm_head") {
        std::ranges::for_each(t.values, [](float& v) { v *= 4.0F; });
      } else if (t.name == "mtp.0.enorm") {
        std::ranges::fill(t.values, 1.0F);
      } else if (t.name == "mtp.0.norm") {
        t.values = std::ranges::find(out, "output_norm", &TinyTensor::name)->values;
      } else if (t.name == "mtp.0.eh_proj") {
        for (uint64_t row = 0; row < H; ++row) {
          for (uint64_t col = 0; col < 2 * H; ++col) {
            t.values[row * 2 * H + col] = row == col ? 1.0F : 0.0F;
          }
        }
      }
    }
  }
  return out;
}

void write_sdx_file(const std::filesystem::path& path, const json& arch,
                    const std::vector<TinyTensor>& tensors, const std::string& model_id) {
  std::vector<uint8_t> blob;
  json entries = json::array();
  for (const auto& t : tensors) {
    blob.resize(format::align_up(blob.size(), format::kSdxTensorAlignment), 0);
    const uint64_t offset = blob.size();
    const format::SdxDtype dtype = t.shape.size() == 1 ? format::SdxDtype::kF32 : t.dtype;
    const auto planes = codec(dtype).quantize_row(t.values);
    for (size_t i = 0; i < planes.size(); ++i) {
      if (i > 0) {
        blob.resize(format::align_up(blob.size(), format::kSdxTensorAlignment), 0);
      }
      blob.insert(blob.end(), planes[i].begin(), planes[i].end());
    }
    const uint64_t bytes = blob.size() - offset;
    entries.push_back({{"name", t.name},
                       {"dtype", std::string(format::traits(dtype).name)},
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
