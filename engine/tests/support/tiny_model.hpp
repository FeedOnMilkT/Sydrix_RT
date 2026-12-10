#pragma once
// Writes small synthetic .sdx models with random weights, so the load path and every kernel
// variant (bias, GPT-J / partial RoPE, untied head, ...) can be tested without real weights.
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace sydrix::test {

struct TinyConfig {
  uint32_t vocab = 96;
  uint32_t hidden = 64;
  uint32_t n_layers = 2;
  uint32_t n_heads = 4;
  uint32_t n_kv_heads = 2;
  uint32_t head_dim = 32;
  uint32_t intermediate = 96;
  uint32_t context_length = 256;
  bool tie_embeddings = false;
  bool bias = true;
  bool qk_norm = true;
  std::string rope = "gptj";  // "neox" | "gptj" | "none"
  uint32_t rotary_dim = 16;
  float norm_offset = 0.0F;
  uint64_t seed = 1;
};

struct TinyTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> values;  // stored f32 if 1-D, else f16
};

nlohmann::json tiny_arch(const TinyConfig& c);
std::vector<TinyTensor> tiny_tensors(const TinyConfig& c);

// Writes a complete, valid .sdx (correct offsets, padding and xxh64 hashes).
void write_sdx_file(const std::filesystem::path& path, const nlohmann::json& arch,
                    const std::vector<TinyTensor>& tensors, const std::string& model_id = "tiny");

std::filesystem::path write_tiny_model(const TinyConfig& c, const std::string& file_name);

// Directory for temporary test files in the build tree.
std::filesystem::path test_tmp_dir();

}  // namespace sydrix::test
