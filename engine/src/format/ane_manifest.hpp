#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "core/status.hpp"
#include "format/sdx_file.hpp"

namespace sydrix::format {

// 2: graphs keep their intermediate values in range (version 1 could overflow).
inline constexpr uint32_t kAneManifestVersion = 2;

// One layer's FFN share, compiled for the Neural Engine.
struct AneLayer {
  uint32_t layer = 0;
  std::string file;                            // compiled graph, relative to the manifest
  std::map<std::string, std::string> sources;  // .sdx tensor name -> xxh64 it was built from
};

// manifest.json of one set of Neural Engine graphs (docs/specs/ane-artifacts.md). Says what the
// graphs compute, never how: the framework's name is only compared, not interpreted.
struct AneManifest {
  std::string framework;
  uint32_t weight_bits = 0;
  uint32_t tokens = 0;  // tokens per call; the graphs have this one shape
  // Fewer tokens than this are faster on the GPU alone; a call computes all `tokens` anyway.
  uint32_t min_tokens = 0;
  // The same for a prompt that comes after a pause: the Neural Engine has to wake up first.
  uint32_t min_tokens_asleep = 0;
  uint32_t hidden = 0;
  uint32_t units = 0;  // the last `units` intermediate units of every FFN are in the graphs
  uint64_t weight_bytes = 0;
  std::vector<AneLayer> layers;  // ascending
};

Result<AneManifest> read_ane_manifest(const std::filesystem::path& path);

// kFormat unless the graphs were built from exactly the FFN weights in the .sdx: every source
// tensor has the same hash there, and no FFN tensor of a covered layer is missing from the sources.
// Graphs of another model, or of another quantization of it, must not be used.
Status check_ane_sources(const AneManifest& manifest, const SdxHeader& header);

}  // namespace sydrix::format
