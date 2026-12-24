#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/status.hpp"

namespace sydrix::core {

// In-memory form of the .sdx "arch" object, docs/specs/arch-descriptor.md (v1). Parsing checks
// the top-level schema (§6 rules 1, 2-length, 4); kind-specific parameters stay as JSON and are
// interpreted by the Block that owns the kind (engine/src/blocks/registry.hpp).

inline constexpr int kArchVersion = 1;

enum class NormKind : uint8_t { kRmsNorm, kLayerNorm };
enum class RopeKind : uint8_t { kNeox, kGptj, kNone };

struct NormDesc {
  NormKind kind = NormKind::kRmsNorm;
  float eps = 1e-6F;
  float offset = 0.0F;  // rmsnorm only: y = x_hat * (w + offset)
};

// rope.scaling "yarn", semantics of Hugging Face transformers.
struct YarnDesc {
  double factor = 1.0;
  uint32_t original_context = 0;
  double beta_fast = 32.0;
  double beta_slow = 1.0;
  double attention_factor = 1.0;  // multiplies the rotated Q and K
  bool operator==(const YarnDesc&) const = default;
};

struct RopeDesc {
  RopeKind kind = RopeKind::kNeox;
  double theta = 10000.0;
  uint32_t rotary_dim = 0;  // 0 = head_dim (resolved per layer)
  std::optional<YarnDesc> yarn;
  bool operator==(const RopeDesc&) const = default;
};

struct SubBlockDesc {
  std::string kind;       // empty = the layer has no such sub-block
  nlohmann::json params;  // the whole object, including "kind"

  [[nodiscard]] bool present() const { return !kind.empty(); }
};

// A layer has a mixer, an FFN or both, never neither; what is missing has no norm and no tensors.
struct LayerDesc {
  SubBlockDesc mixer;
  SubBlockDesc ffn;
  bool post_mixer_norm = false;
  bool post_ffn_norm = false;
};

struct ArchDescriptor {
  int arch_version = kArchVersion;
  uint32_t vocab_size = 0;
  uint32_t hidden = 0;
  uint32_t n_layers = 0;
  uint32_t context_length = 0;
  bool tie_embeddings = false;
  bool final_norm = true;
  NormDesc norm;
  RopeDesc rope;
  std::vector<LayerDesc> layers;      // expanded: size() == n_layers
  std::vector<LayerDesc> mtp_layers;  // heads.mtp: one per multi-token-prediction block
  std::string activation_dtype = "bf16";
};

// kFormat for malformed or missing fields, kUnsupported for a newer arch_version or an unknown
// norm/rope kind.
Result<ArchDescriptor> parse_arch_descriptor(const nlohmann::json& arch);

// The position encoding of a mixer: its own "rope" object, else the model's.
Result<RopeDesc> rope_of(const SubBlockDesc& mixer, const ArchDescriptor& arch);

}  // namespace sydrix::core
