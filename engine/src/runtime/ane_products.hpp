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

#include "backends/ane/framework.hpp"
#include "backends/ane/product_graph.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "backends/metal/ops_moe.hpp"
#include "blocks/block.hpp"
#include "core/status.hpp"
#include "core/trace.hpp"
#include "format/ane_products.hpp"
#include "resource/memory.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/pass_planner.hpp"
#include "runtime/state_layout.hpp"

namespace sydrix::runtime {

// Chunks that go through the layers side by side.
inline constexpr uint32_t kLanes = kPassChunks;

struct ProductsArtifact {
  const backends::ane::Framework* framework = nullptr;
  std::filesystem::path dir;
  format::AneProducts manifest;
};

// What `plan` (format::Schedule::neural_engine) says, with its graphs in
// <root>/<framework>-<weight_bits>bit/. A model calibrated before schedules had room for it has no
// plan there, but a products.json next to the graphs, which then takes its place. None if it is for
// weights of another width or a framework that is not available here; anything unusable is logged.
std::optional<ProductsArtifact> find_products(const nlohmann::json& plan,
                                              const std::filesystem::path& root,
                                              uint32_t weight_bits,
                                              std::span<const backends::ane::Framework> frameworks);

// What the second chunk of a pass works in, next to the first one in the buffers of the session
// (GpuState): xn [rows, hidden], and Block scratch. What the Blocks leave behind goes to rows of
// the session's own block_out, which has room for both chunks.
struct SideBuffers {
  NS::SharedPtr<MTL::Buffer> xn;
  NS::SharedPtr<MTL::Buffer> scratch;
};

// Matrix products of a prefill on the Neural Engine, with weights that the GPU unpacks right before
// each call (ADR-015): no copy of the weights beyond the calls being prepared. Which experts it
// gets is decided by the GPU for every chunk.
class AneProducts {
 public:
  // Which sets of `artifact` take `available` bytes: all of them, or those with which prefill takes
  // the least time by the calibration. Without a choice that fits, all of them, so that a request
  // that cannot be met names what it lacks: it is met when `bytes <= available`.
  struct Choice {
    ProductsArtifact artifact;  // with only the sets chosen
    uint64_t bytes = 0;         // bytes_of() them
  };
  static Choice choose(const ProductsArtifact& artifact, const ExecutionPlan& plan,
                       uint64_t available);
  // Has the ledger grant the memory of choose() for what is available then, which may take the
  // headroom down to the minimum for what is useful (Need::kUseful), loads the graphs and runs each
  // one once. kOutOfMemory if there is room for none.
  static Result<std::unique_ptr<AneProducts>> create(backends::metal::MetalDevice& gpu,
                                                     resource::MemoryLedger& ledger,
                                                     const ExecutionPlan& plan,
                                                     const ProductsArtifact& artifact);
  // What all sets take, with the buffers for a second chunk: without graphs there is none.
  static uint64_t bytes_of(const ProductsArtifact& artifact, const ExecutionPlan& plan);
  // The part of it for a second chunk of up to `rows` tokens.
  static uint64_t side_bytes(const ExecutionPlan& plan, uint32_t rows);

  // Of a context, which are not for the Neural Engine.
  [[nodiscard]] uint32_t exact_first_tokens() const { return exact_first_tokens_; }
  [[nodiscard]] const SideBuffers& side() const { return side_; }
  // The most tokens of a chunk.
  [[nodiscard]] uint32_t tokens() const { return sets_.back().tokens; }
  [[nodiscard]] uint32_t tokens(uint32_t set) const { return sets_[set].tokens; }
  // The chunks of a pass over `rows` tokens with a set, but for the last one. Two halves: while the
  // Neural Engine computes for one of them the GPU goes on with the other.
  [[nodiscard]] uint32_t chunk_rows(uint32_t set, uint32_t rows) const {
    constexpr uint32_t kHalf = PassPlanner::kStep / kLanes;
    return std::min(tokens(set), (rows + PassPlanner::kStep - 1) / PassPlanner::kStep * kHalf);
  }
  // The fastest first pass when `remaining` tokens are left behind `context` others at the time
  // `now` (core::monotonic_seconds).
  [[nodiscard]] PassPlanner::Pass next_pass(size_t remaining, size_t context, double now) const {
    return planner_.next(remaining, context, now - last_used_ > backends::ane::kAsleepAfterSeconds);
  }
  // See PassPlanner. For tools.
  void share_only(std::span<const uint32_t> sets, bool always = false) {
    planner_.share_only(sets, always);
  }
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

  explicit AneProducts(const format::AneProducts& manifest)
      : exact_first_tokens_(manifest.exact_first_tokens), planner_(manifest) {}
  Status load(backends::metal::MetalDevice& gpu, const ExecutionPlan& plan,
              const ProductsArtifact& artifact);
  [[nodiscard]] static uint64_t used_flops(const Call& call);
  Status run_call(const Call& call, core::Trace* trace);

  std::mutex mutex_;

  const uint32_t exact_first_tokens_;
  resource::Reservation reservation_;  // released after the graphs
  std::vector<Graph> graphs_;          // of all sets
  std::vector<Set> sets_;              // by tokens
  SideBuffers side_;
  PassPlanner planner_;
  // Per lane, counting its calls over all passes: `ready_` those whose inputs are there (the GPU
  // signals), `done_` those whose output is.
  NS::SharedPtr<MTL::SharedEvent> ready_[kLanes], done_[kLanes];
  uint64_t calls_before_[kLanes] = {};
  std::vector<Call> calls_[kLanes];  // of the current pass
  NS::SharedPtr<MTL::CounterSampleBuffer> encoder_samples_[kLanes];
  std::atomic<bool> failed_ = false;
  std::atomic<double> busy_seconds_ = 0.0;
  std::atomic<double> last_used_ = 0.0;
};

}  // namespace sydrix::runtime
