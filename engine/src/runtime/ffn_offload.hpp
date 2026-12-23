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

// The Neural Engine's share of the FFNs of one model during prefill (ADR-010): the loaded graphs,
// their surfaces as Metal buffers, and the hand-over between GPU and Neural Engine. The split is
// fixed at load; nothing here decides anything per layer.
class FfnOffload {
 public:
  // Reserves the memory, loads the graphs and runs each one once. Short of memory for all layers
  // it takes the last ones that fit; the others stay on the GPU.
  static Result<std::unique_ptr<FfnOffload>> create(backends::metal::MetalDevice& gpu,
                                                    resource::MemoryLedger& ledger,
                                                    const OffloadArtifact& artifact);

  // The most tokens that one forward pass can share, which is what the graphs always compute.
  [[nodiscard]] uint32_t tokens() const { return tokens_; }
  // Whether sharing pays at the time `now` (core::monotonic_seconds) when `remaining` tokens of a
  // prompt are left. Waking the Neural Engine up costs as much as sharing a short prompt saves.
  [[nodiscard]] bool pays(size_t remaining, double now) const {
    const bool asleep = now - last_used_ > kAsleepAfterSeconds;
    return remaining >= (asleep ? min_tokens_asleep_ : min_tokens_);
  }
  // How many layers are shared.
  [[nodiscard]] uint32_t layers() const { return layers_; }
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
    // `stepwise`: run each graph while encoding, for passes that stop between layers (taps).
    // `trace`: gets one event per graph.
    Pass(FfnOffload& offload, bool stepwise, core::Trace* trace = nullptr)
        : lock_(offload.mutex_), o_(offload), stepwise_(stepwise), trace_(trace) {
      o_.calls_.clear();
    }

    // For CommandStream::time_waits(); null when the GPU cannot sample times, and the waits then
    // count as GPU work.
    [[nodiscard]] MTL::CounterSampleBuffer* encoder_samples() const {
      return o_.encoder_samples_.get();
    }
    // Whether the FFN of `layer` is shared for a chunk of `rows` tokens.
    [[nodiscard]] bool covers(uint32_t layer, uint32_t rows) const;
    // begin() hands over the FFN input `x` [rows, hidden] of the chunk in `slot`; end() waits for
    // the Neural Engine's result and adds it to `out`, or writes it there if `whole`. Whatever the
    // GPU does in between runs at the same time as the graph. One layer per slot at a time.
    void begin(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView x, uint32_t layer, uint32_t slot, uint32_t rows);
    Status end(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
               backends::metal::BufView out, uint32_t slot, bool whole);
    // After everything encoded has been committed. Always answers every event, also after an
    // error, so the GPU never waits for good.
    Status run();

   private:
    std::unique_lock<std::mutex> lock_;  // sessions share the surfaces
    FfnOffload& o_;
    bool stepwise_;
    core::Trace* trace_;
    size_t open_[backends::ane::kSlots] = {};  // per slot: its call that end() waits for
  };

 private:
  struct Call {
    uint32_t graph;
    uint32_t slot;
    uint32_t rows;
  };

  FfnOffload() = default;
  Status run_graph(const Call& call);

  std::mutex mutex_;
  static constexpr uint32_t kNoGraph = 0xFFFFFFFFU;
  // The system lets the Neural Engine sleep 10 s after its last work (macOS 27.3.1, measured).
  static constexpr double kAsleepAfterSeconds = 9.0;

  resource::Reservation reservation_;  // released after the graphs
  std::unique_ptr<backends::ane::GraphSet> graphs_;
  // Around the graphs' surfaces, per slot.
  NS::SharedPtr<MTL::Buffer> input_[backends::ane::kSlots];
  NS::SharedPtr<MTL::Buffer> output_[backends::ane::kSlots];
  // Both count the calls of all passes: `ready_` those whose input is there (the GPU signals),
  // `done_` those whose output is (run() signals). Two events, because the GPU may be a call ahead.
  NS::SharedPtr<MTL::SharedEvent> ready_, done_;
  uint64_t calls_before_ = 0;  // by earlier passes
  NS::SharedPtr<MTL::CounterSampleBuffer> encoder_samples_;
  uint32_t layers_ = 0;
  uint32_t tokens_ = 0;
  uint32_t min_tokens_ = 0;
  uint32_t min_tokens_asleep_ = 0;
  uint32_t hidden_ = 0;
  uint64_t graph_flops_ = 0;
  std::vector<uint32_t> graph_of_layer_;
  std::vector<Call> calls_;  // of the current pass, in order
  std::atomic<bool> failed_ = false;
  std::atomic<double> busy_seconds_ = 0.0;
  std::atomic<double> last_used_ = 0.0;
};

}  // namespace sydrix::runtime
