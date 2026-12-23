#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <vector>

#include "backends/ane/product_graph.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "blocks/block.hpp"
#include "core/status.hpp"
#include "core/trace.hpp"
#include "format/ane_products.hpp"
#include "resource/memory.hpp"
#include "runtime/pass_planner.hpp"

namespace sydrix::runtime {

// Chunks that go through the layers side by side.
inline constexpr uint32_t kLanes = 2;

struct ProductsArtifact {
  const backends::ane::Framework* framework = nullptr;
  std::filesystem::path dir;
  format::AneProducts manifest;
};

// <root>/<framework>-<weight_bits>bit/products.json of the first framework that has one and is
// available here. Anything unusable is logged.
std::optional<ProductsArtifact> find_products(const std::filesystem::path& root,
                                              uint32_t weight_bits,
                                              std::span<const backends::ane::Framework> frameworks);

// Matrix products of a prefill on the Neural Engine, with weights that the GPU unpacks right before
// each call (ADR-015): no copy of the weights beyond the calls being prepared. Which experts it
// gets is decided by the GPU for every chunk.
class AneProducts {
 public:
  // With as many of the sets of graphs as there is memory for, the ones for smaller chunks first: a
  // long prompt can also go through in several passes. kOutOfMemory if there is none for any.
  static Result<std::unique_ptr<AneProducts>> create(backends::metal::MetalDevice& gpu,
                                                     resource::MemoryLedger& ledger,
                                                     const ProductsArtifact& artifact);
  // What all sets take.
  static uint64_t bytes_of(const ProductsArtifact& artifact);

  // The most tokens of a chunk.
  [[nodiscard]] uint32_t tokens() const { return sets_.back().tokens; }
  [[nodiscard]] uint32_t tokens(uint32_t set) const { return sets_[set].tokens; }
  // The chunks of a pass over `rows` tokens with a set, but for the last one. Two halves: while the
  // Neural Engine computes for one of them the GPU goes on with the other.
  [[nodiscard]] uint32_t chunk_rows(uint32_t set, uint32_t rows) const {
    constexpr uint32_t kHalf = PassPlanner::kStep / kLanes;
    return std::min(tokens(set), (rows + PassPlanner::kStep - 1) / PassPlanner::kStep * kHalf);
  }
  // The fastest first pass when `remaining` tokens are left at the time `now`
  // (core::monotonic_seconds).
  [[nodiscard]] PassPlanner::Pass next_pass(size_t remaining, double now) const {
    return planner_.next(remaining, now - last_used_ > kAsleepAfterSeconds);
  }
  // From now on plans only with these sets, by index; none = the GPU alone. For tools.
  void share_only(std::span<const uint32_t> sets) { planner_.share_only(sets); }
  [[nodiscard]] uint32_t sets() const { return static_cast<uint32_t>(sets_.size()); }
  [[nodiscard]] uint32_t graphs() const { return static_cast<uint32_t>(graphs_.size()); }
  [[nodiscard]] uint64_t bytes() const { return reservation_.bytes(); }
  // A call failed or a value overflowed: the pass is void, and this must not be used again.
  [[nodiscard]] bool failed() const { return failed_; }
  double take_busy_seconds() { return busy_seconds_.exchange(0.0); }

 private:
  static constexpr uint32_t kMaxInputs = 5;
  struct Instance {
    NS::SharedPtr<MTL::Buffer> in[kMaxInputs];
    uint32_t in_stride[kMaxInputs] = {};
    NS::SharedPtr<MTL::Buffer> out;
    uint32_t out_stride = 0;
  };
  struct Graph {
    format::AneProduct spec;
    std::shared_ptr<backends::ane::ProductGraph> graph;  // sets can have it in common
    std::vector<Instance> instances;                     // per lane, and per call for experts
    uint64_t flops = 0;                                  // of a call
    // kProduct: the matrix that the first lane has unpacked for both and the second one has not
    // used yet.
    const format::MatrixRef* unpacked = nullptr;
    uint32_t unpacked_place = 0;  // CommandStream::place() of the first lane then
    uint32_t used_place = 0;      // and of the second one when it had used the matrix before
  };
  struct Set {
    uint32_t tokens = 0;
    uint32_t experts_head = 0;
    uint32_t first_graph = 0;
    uint32_t graph_count = 0;
  };

 public:
  // One forward pass. The calling thread encodes the lanes' commands and in between runs the graphs
  // that they need, whichever lane is ready.
  class Pass {
   public:
    // `lanes`: how many chunks go through with the graphs of `set`. `stepwise`: run every graph
    // while encoding, for passes that stop between layers (taps).
    Pass(AneProducts& products, uint32_t set, uint32_t lanes, bool stepwise, core::Trace* trace);
    ~Pass();
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;

    blocks::ProductUnit* unit(uint32_t lane, backends::metal::CommandStream& stream);
    [[nodiscard]] MTL::CounterSampleBuffer* encoder_samples(uint32_t lane) const {
      return o_.encoder_samples_[lane].get();
    }
    // The calls encoded so far, and running them until `count` of the pass are done. What comes
    // before them must have been committed.
    [[nodiscard]] size_t calls() const { return o_.calls_[0].size() + o_.calls_[1].size(); }
    Status serve(size_t count);
    // Runs the rest. Always answers every event, also after an error, so that the GPU never waits
    // for good.
    Status finish();

   private:
    class Lane;
    std::unique_lock<std::mutex> lock_;  // sessions share the surfaces
    AneProducts& o_;
    const Set& set_;
    const std::span<Graph> graphs_;  // of the set
    uint32_t lane_count_;
    bool stepwise_;
    core::Trace* trace_;
    std::unique_ptr<Lane> lanes_[kLanes];
    size_t next_[kLanes] = {};      // calls done
    uint32_t state_place_ = 0;      // of the first lane when its state in this layer was written
    Status status_ = Status::ok();  // of the graphs that ran so far
  };
  // Tells the products that a pass has left values behind that are not finite.
  void note_overflow() { failed_ = true; }

 private:
  struct Call {
    const Graph* graph = nullptr;
    uint32_t instance = 0;
    uint32_t rows = 0;                   // kProduct: tokens in it
    const SdxMoeTile* picked = nullptr;  // kExperts: how many tokens each of them has; for a trace
  };

  explicit AneProducts(const format::AneProducts& manifest) : planner_(manifest) {}
  Status load(backends::metal::MetalDevice& gpu, const ProductsArtifact& artifact);
  [[nodiscard]] static uint64_t used_flops(const Call& call);
  Status run_call(const Call& call, core::Trace* trace);

  std::mutex mutex_;
  // The system lets the Neural Engine sleep 10 s after its last work (macOS 27.3.1, measured).
  static constexpr double kAsleepAfterSeconds = 9.0;

  resource::Reservation reservation_;  // released after the graphs
  std::vector<Graph> graphs_;          // of all sets
  std::vector<Set> sets_;              // by tokens
  PassPlanner planner_;
  // Per lane, counting its calls over all passes: `ready_` those whose inputs are there (the GPU
  // signals), `done_` those whose output is.
  NS::SharedPtr<MTL::SharedEvent> ready_[kLanes], done_[kLanes];
  uint64_t calls_before_[kLanes] = {};
  std::vector<Call> calls_[kLanes];  // of the current pass
  NS::SharedPtr<MTL::SharedEventListener> listener_;
  // Released at every signal of `ready_`; shared with callbacks that may come late.
  std::shared_ptr<std::counting_semaphore<>> wake_ = std::make_shared<std::counting_semaphore<>>(0);
  NS::SharedPtr<MTL::CounterSampleBuffer> encoder_samples_[kLanes];
  std::atomic<bool> failed_ = false;
  std::atomic<double> busy_seconds_ = 0.0;
  std::atomic<double> last_used_ = 0.0;
};

}  // namespace sydrix::runtime
