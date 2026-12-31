#pragma once
// Writes small synthetic .sdx models with random weights, so the load path and every kernel
// variant (bias, GPT-J / partial RoPE, untied head, ...) can be tested without real weights.
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "format/dtype.hpp"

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
  bool output_gate = false;
  std::string rope = "gptj";  // "neox" | "gptj" | "none"
  uint32_t rotary_dim = 16;
  float norm_offset = 0.0F;
  // Of the norm of the output of "kda", "gated_delta_net" and "mamba2", whatever norm_offset is.
  float o_norm_offset = 0.0F;
  // Quantized by default, like every real model (ADR-004); kF16 stays a supported stored dtype
  // for the occasional F16 matrix inside a quantized GGUF.
  format::SdxDtype matrix_dtype = format::SdxDtype::kQ8_0;
  // Per-tensor overrides (unset = matrix_dtype), to build Q4_K_M-like mixes: tok_embd / lm_head,
  // the V rows of attn.qkv (a different dtype makes the writer store attn.qkv as row parts
  // .part0 = Q+K, .part1 = V, like the converter does), and ffn.down.
  std::optional<format::SdxDtype> head_dtype;
  std::optional<format::SdxDtype> v_dtype;
  std::optional<format::SdxDtype> down_dtype;
  bool ffn_gate = true;  // of the dense FFN: "dense_swiglu", else "dense" with relu2
  // Experts per layer (0 = a dense FFN), each with `intermediate` units.
  uint32_t n_experts = 0;
  uint32_t top_k = 2;
  bool norm_topk = true;
  // Not 0: a router like Ling's, sigmoid with a bias and a scale, that chooses from half of so many
  // groups, and `n_shared` experts for every token.
  uint32_t expert_groups = 0;
  uint32_t n_shared = 0;
  // Mixers of the layers, repeated as needed: "gqa", "kda", "gated_delta_net", "mamba2" or
  // "gated_mla". All but the first take n_heads and nothing else from the attention fields above
  // but the kind of rope. "gated_delta_net" has half as many query and key heads, "mamba2" half as
  // many groups.
  std::vector<std::string> mixers = {"gqa"};
  // The head dim of "mamba2" layers; 0: kTinyMambaHeadDim.
  uint32_t mamba_head_dim = 0;
  // What each layer has, repeated as needed: "both", "mixer" or "ffn". A layer without one has
  // neither its Block, its norm nor its tensors; "ffn" layers leave the key out, the others null.
  std::vector<std::string> layer_parts = {"both"};
  // Positions seen by every layer but the last (0 = all). The last layer then gets a YaRN rope of
  // its own, like Mellum2.
  uint32_t window = 0;
  bool mtp = false;  // an MTP block with "gqa" and the FFN of the layers, which load_tiny() loads
  // The layers add little, so that a token says nearly all about the next one, and the MTP block
  // looks at that token: it is right most of the time, but not always, also when tokens are drawn
  // with a temperature. Needs `mtp` and an lm_head.
  bool mtp_mostly_right = false;
  uint64_t seed = 1;
};

struct TinyTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<float> values;
  format::SdxDtype dtype = format::SdxDtype::kF16;  // of 2-D tensors; 1-D tensors are always f32
};

// Sizes of the layers that are not "gqa"; cols of whole quantization groups in every matrix.
inline constexpr uint32_t kTinyTaps = 4;
inline constexpr uint32_t kTinyDeltaHeadDim = 128;
inline constexpr uint32_t kTinyMambaHeadDim = 64;
inline constexpr uint32_t kTinyMambaState = 128;
inline constexpr uint32_t kTinyQRank = 256;
inline constexpr uint32_t kTinyKvRank = 256;
inline constexpr uint32_t kTinyNopeDim = 32;
inline constexpr uint32_t kTinyLatentRotary = 32;
inline constexpr uint32_t kTinyVDim = 128;

nlohmann::json tiny_arch(const TinyConfig& c);
std::vector<TinyTensor> tiny_tensors(const TinyConfig& c);

// Writes a complete, valid .sdx (correct offsets, padding and xxh64 hashes).
void write_sdx_file(const std::filesystem::path& path, const nlohmann::json& arch,
                    const std::vector<TinyTensor>& tensors, const std::string& model_id = "tiny");

std::filesystem::path write_tiny_model(const TinyConfig& c, const std::string& file_name);

// Directory for temporary test files in the build tree.
std::filesystem::path test_tmp_dir();

}  // namespace sydrix::test
