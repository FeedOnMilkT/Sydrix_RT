#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"
#include "format/sdx_file.hpp"

namespace sydrix::format {

// 3: several parts of a model side by side, and the graphs in the order in which memory goes to
// them.
inline constexpr uint32_t kAneManifestVersion = 3;

// What of a layer a graph computes from the normed hidden state.
enum class AnePart : uint8_t {
  kQkv,      // the product with the fused QKV matrix: queries, keys, values
  kFfn,      // the FFN, or its last units: hidden
  kExperts,  // some experts of a mixture, times the tokens' probabilities for them: hidden
};
std::string_view ane_part_name(AnePart part);

// What the graphs of one part have in common.
struct AneShare {
  AnePart part = AnePart::kFfn;
  // A pass over fewer tokens is faster if the GPU does this part alone. At most two chunks.
  uint32_t min_tokens = 0;
  uint32_t inputs = 0;  // channels; for kExperts the hidden state, then a row per expert
  uint32_t outputs = 0;
  uint32_t units = 0;  // kFfn: the last `units` are in the graphs; kExperts: those of one expert
  // Floating-point operations of one call per token and expert (kExperts), or per token.
  [[nodiscard]] uint64_t flops() const {
    const uint64_t hidden = part == AnePart::kQkv ? inputs : outputs;
    return 2 * hidden * (part == AnePart::kQkv ? outputs : uint64_t{3} * units);  // SwiGLU
  }
};

// One graph: the part `share` of one layer.
struct AneGraph {
  uint32_t share = 0;  // index
  uint32_t layer = 0;
  std::vector<uint32_t> experts;  // kExperts: ascending; the i-th one reads channel hidden + i
  std::string file;               // compiled, relative to the manifest
  uint64_t bytes = 0;             // that the system locks for it, on top of fixed_bytes
  std::map<std::string, std::string> sources;  // .sdx tensor name -> xxh64 it was built from
};

// manifest.json of one set of Neural Engine graphs (docs/specs/ane-artifacts.md). Says what the
// graphs compute, never how: the framework's name is only compared, not interpreted.
struct AneManifest {
  std::string framework;
  uint32_t weight_bits = 0;
  uint32_t hidden = 0;
  uint32_t tokens = 0;  // tokens per call; the graphs have this one shape
  // A prompt that comes after a pause is faster on the GPU alone if it has fewer tokens than this:
  // the Neural Engine has to wake up first.
  uint32_t min_tokens_asleep = 0;
  uint64_t fixed_bytes = 0;      // locked as soon as any graph runs
  std::vector<AneShare> shares;  // one per part
  std::vector<AneGraph> graphs;  // short of memory, the first ones are loaded

  [[nodiscard]] uint64_t bytes() const;
};

Result<AneManifest> read_ane_manifest(const std::filesystem::path& path);

// kFormat unless the graphs were built from exactly the weights in the .sdx: every source tensor
// has the same hash there, and no tensor of the part they compute is missing from the sources.
// Graphs of another model, or of another quantization of it, must not be used.
Status check_ane_sources(const AneManifest& manifest, const SdxHeader& header);

}  // namespace sydrix::format
