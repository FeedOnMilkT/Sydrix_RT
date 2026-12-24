#pragma once

#include <algorithm>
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
#include "core/trace.hpp"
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

// The Neural Engine's share of one model during prefill (ADR-010): the loaded graphs, their
// surfaces as Metal buffers, and the hand-over between GPU and Neural Engine. The split is fixed at
// load; nothing here decides anything per layer.
class AneOffload {
 public:
  // Which graphs of `manifest` take `available` bytes: all of them, or the first ones that fit.
  // The first graph is always in, so that a request that cannot be met names what it lacks: it
  // is met when `bytes <= available`.
  struct Choice {
    uint32_t graphs = 0;
    uint64_t bytes = 0;  // of the copy of weights, with the buffers that all of them share
  };
  static Choice choose(const format::AneManifest& manifest, uint64_t available);
  // Has the ledger grant the memory of choose() for what is available then (no cut into the
  // headroom, as a copy of weights is worth none), loads the graphs and runs each one once. Short
  // of memory for all of them it takes the first ones of the manifest that fit; the GPU does the
  // rest.
  static Result<std::unique_ptr<AneOffload>> create(backends::metal::MetalDevice& gpu,
                                                    resource::MemoryLedger& ledger,
                                                    const OffloadArtifact& artifact);

  // The most tokens of one chunk, which is what the graphs always compute.
  [[nodiscard]] uint32_t tokens() const { return tokens_; }
  // The chunks of a pass over `rows` tokens, but for the last one. Two halves, also of what would
  // fit into one chunk: a chunk's own layers depend on each other, so only a second one gives the
  // GPU something to do while the Neural Engine works (ADR-010 ⑦).
  [[nodiscard]] uint32_t chunk_rows(uint32_t rows) const {
    constexpr uint32_t kStep = 32;  // whole tiles of the GPU's matrix products
    return std::min(tokens_, (rows + 2 * kStep - 1) / (2 * kStep) * kStep);
  }
  // Whether sharing pays at the time `now` (core::monotonic_seconds) when `remaining` tokens of a
  // prompt are left. Waking the Neural Engine up costs as much as sharing a short prompt saves.
  [[nodiscard]] bool pays(size_t remaining, double now) const {
    const bool asleep = now - last_used_ > backends::ane::kAsleepAfterSeconds;
    return remaining >= (asleep ? std::max(min_tokens_, min_tokens_asleep_) : min_tokens_);
  }
  // How many graphs are loaded, and in how many layers.
  [[nodiscard]] uint32_t graphs() const { return static_cast<uint32_t>(loaded_.size()); }
  [[nodiscard]] uint32_t layers() const { return layers_; }
  // For the calibration, which looks for the graphs worth having: from the next pass on only
  // `graphs` are used (indices in the manifest), of those that were loaded.
  void share_only(std::span<const uint32_t> graphs);
  [[nodiscard]] uint64_t bytes() const { return reservation_.bytes(); }
  // A graph failed: the pass it was in is void, and the offload must not be used again.
  [[nodiscard]] bool failed() const { return failed_; }
  // Time spent in graphs by the passes since the last call.
  double take_busy_seconds() { return busy_seconds_.exchange(0.0); }

  // One forward pass over up to kSlots chunks, each on surfaces of its own. The GPU commands of
  // every layer are encoded first, around events; run() then serves the graphs in the order of
  // begin() on the calling thread, which has nothing else to do.
  class Pass {
   public:
    // `rows`: tokens of the whole pass. `stepwise`: run each graph while encoding, for passes that
    // stop between layers (taps); every graph takes part in these, fast or not, because what they
    // are for is to see what the graphs compute. `trace`: gets one event per graph.
    Pass(AneOffload& offload, uint32_t rows, bool stepwise, core::Trace* trace = nullptr)
        : lock_(offload.mutex_), o_(offload), rows_(rows), stepwise_(stepwise), trace_(trace) {
      o_.calls_.clear();
    }

    // For CommandStream::time_waits(); null when the GPU cannot sample times, and the waits then
    // count as GPU work.
    [[nodiscard]] MTL::CounterSampleBuffer* encoder_samples() const {
      return o_.encoder_samples_.get();
    }
    // Whether a chunk of `rows` tokens shares `part` of `layer`.
    [[nodiscard]] bool covers(format::AnePart part, uint32_t layer, uint32_t rows) const;
    // The rows of the graphs' input after the hidden state, one per expert (Block::route()), to be
    // written before begin().
    struct ChannelRows {
      backends::metal::BufView rows;
      uint32_t stride = 0;
    };
    [[nodiscard]] ChannelRows expert_rows(uint32_t slot) const;
    // begin() hands over the graph's input `x` [rows, hidden] of the chunk in `slot`; end() waits
    // for the Neural Engine's result and adds it to `out`, or writes it there if `whole`. Whatever
    // the GPU does in between runs at the same time as the graph. One graph per slot at a time.
    void begin(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView x, format::AnePart part, uint32_t layer, uint32_t slot,
               uint32_t rows);
    Status end(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView out, uint32_t slot, bool whole);
    // After everything encoded has been committed. Always answers every event, also after an
    // error, so the GPU never waits for good.
    Status run();

   private:
    std::unique_lock<std::mutex> lock_;  // sessions share the surfaces
    AneOffload& o_;
    uint32_t rows_;
    bool stepwise_;
    core::Trace* trace_;
    size_t open_[backends::ane::kSlots] = {};  // per slot: its call that end() waits for
  };

 private:
  static constexpr uint32_t kNoGraph = 0xFFFFFFFFU;
  // The graphs of one part. They share their surfaces.
  struct Share {
    format::AneShare spec;
    std::unique_ptr<backends::ane::GraphSet> graphs;
    // Around the surfaces, per slot.
    NS::SharedPtr<MTL::Buffer> input[backends::ane::kSlots];
    NS::SharedPtr<MTL::Buffer> output[backends::ane::kSlots];
    std::vector<uint32_t> of_layer;  // in `loaded_`; kNoGraph for a layer that is not shared
  };
  struct Graph {
    uint32_t share;
    uint32_t layer;
    uint32_t index;  // in the share's GraphSet
    uint64_t flops;  // of a call
  };
  struct Call {
    uint32_t graph;  // in `loaded_`
    uint32_t slot;
    uint32_t rows;
  };

  AneOffload() = default;
  Status load(backends::metal::MetalDevice& gpu, const OffloadArtifact& artifact);
  [[nodiscard]] const Share* share(format::AnePart part) const;
  Status run_graph(const Call& call);

  std::mutex mutex_;

  resource::Reservation reservation_;  // released after the graphs
  std::vector<Share> shares_;
  std::vector<Graph> loaded_;  // the first graphs of the manifest
  // Both count the calls of all passes: `ready_` those whose input is there (the GPU signals),
  // `done_` those whose output is (run() signals). Two events, because the GPU may be a call ahead.
  NS::SharedPtr<MTL::SharedEvent> ready_, done_;
  uint64_t calls_before_ = 0;  // by earlier passes
  NS::SharedPtr<MTL::CounterSampleBuffer> encoder_samples_;
  uint32_t layers_ = 0;
  uint32_t tokens_ = 0;
  static constexpr uint32_t kNothingShared = 0xFFFFFFFFU;
  uint32_t min_tokens_ = kNothingShared;  // the least of all shares in use
  uint32_t min_tokens_asleep_ = 0;
  uint32_t hidden_ = 0;
  std::vector<Call> calls_;  // of the current pass, in order
  std::atomic<bool> failed_ = false;
  std::atomic<double> busy_seconds_ = 0.0;
  std::atomic<double> last_used_ = 0.0;
};

}  // namespace sydrix::runtime
