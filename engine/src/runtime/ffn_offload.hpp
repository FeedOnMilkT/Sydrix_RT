#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "backends/ane/graph_set.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "core/status.hpp"
#include "format/ane_manifest.hpp"
#include "format/sdx_file.hpp"
#include "resource/memory.hpp"

namespace sydrix::runtime {

// Neural Engine graphs on disk that fit a model.
struct OffloadArtifact {
  const backends::ane::Framework* framework = nullptr;
  std::filesystem::path dir;
  format::AneManifest manifest;
};

// Looks for <root>/<framework>-<weight_bits>bit/manifest.json, in the order of `frameworks`, and
// takes the first one that is available here and was built from the weights in `header`. Nothing
// found is the normal case of a model without artifacts; anything unusable is logged.
std::optional<OffloadArtifact> find_offload(const std::filesystem::path& root, uint32_t weight_bits,
                                            const format::SdxHeader& header,
                                            std::span<const backends::ane::Framework> frameworks);

// The Neural Engine's share of the FFNs of one model during prefill (ADR-010): the loaded graphs,
// their surfaces as Metal buffers, and the hand-over between GPU and Neural Engine. The split is
// fixed at load; nothing here decides anything per layer.
class FfnOffload {
 public:
  // Reserves the memory, loads the graphs and runs each one once.
  static Result<std::unique_ptr<FfnOffload>> create(backends::metal::MetalDevice& gpu,
                                                    resource::MemoryLedger& ledger,
                                                    const OffloadArtifact& artifact);

  // Forward passes over exactly this many tokens can be split.
  [[nodiscard]] uint32_t tokens() const { return tokens_; }
  [[nodiscard]] uint64_t bytes() const { return reservation_.bytes(); }
  // A graph failed: the pass it was in is void, and the offload must not be used again.
  [[nodiscard]] bool failed() const { return failed_; }
  // Time spent in graphs by the passes since the last call.
  double take_busy_seconds() { return busy_seconds_.exchange(0.0); }

  // One forward pass. The GPU commands of every layer are encoded first, around events; run() then
  // serves the events in order on the calling thread, which has nothing else to do.
  class Pass {
   public:
    // `stepwise`: run each graph while encoding, for passes that stop between layers (taps).
    Pass(FfnOffload& offload, bool stepwise)
        : lock_(offload.mutex_), o_(offload), stepwise_(stepwise) {
      o_.pending_.clear();
    }

    [[nodiscard]] bool covers(uint32_t layer) const;
    // Around the GPU's share of layer `layer`: begin() hands over the FFN input `x` [tokens,
    // hidden]; end() adds the Neural Engine's result to `out`.
    void begin(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView x, uint32_t layer);
    Status end(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView out);
    // After everything encoded has been committed. Always answers every event, also after an
    // error, so the GPU never waits for good.
    Status run();

   private:
    std::unique_lock<std::mutex> lock_;  // sessions share the surfaces
    FfnOffload& o_;
    bool stepwise_;
  };

 private:
  FfnOffload() = default;
  Status run_graph(uint32_t index);

  std::mutex mutex_;
  static constexpr uint32_t kNoGraph = 0xFFFFFFFFU;

  resource::Reservation reservation_;  // released after the graphs
  std::unique_ptr<backends::ane::GraphSet> graphs_;
  NS::SharedPtr<MTL::Buffer> input_, output_;  // around the graphs' surfaces
  NS::SharedPtr<MTL::SharedEvent> event_;
  uint64_t event_value_ = 0;  // last value handed out
  uint32_t tokens_ = 0;
  uint32_t hidden_ = 0;
  std::vector<uint32_t> graph_of_layer_;
  std::vector<uint32_t> pending_;  // graphs of the current pass, in order
  std::atomic<bool> failed_ = false;
  std::atomic<double> busy_seconds_ = 0.0;
};

}  // namespace sydrix::runtime
