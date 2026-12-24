#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

#include "backends/metal/metal_device.hpp"
#include "resource/memory.hpp"
#include "runtime/ane_offload.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/execution_plan.hpp"

namespace sydrix::runtime {

// What the Neural Engine does of a model's prefill, from the first graph that is loaded to the
// last that is given back. Two kinds of help, never both: matrix products with weights at run time
// (AneProducts, which hold no weights), and graphs with a copy of weights (AneOffload). It is an
// extra that takes only memory nobody else asked for, loaded once a session has its state.
//
// The three actions that end or begin it are all there is:
//   load()   with the memory that a session has left;
//   yield()  gives the memory back, and the next load() tries again;
//   retire() the graphs are broken: not used again until the model is loaded anew.
// Any thread may call any of it; a load() that finds another one under way returns at once.
class AneShare {
 public:
  // `plan` outlives the share. `reclaimed_by`: until when (core::monotonic_seconds) the system may
  // still be taking back the memory of the previous holder of the GPU slot, which a first load
  // waits for.
  AneShare(backends::metal::MetalDevice& gpu, resource::MemoryLedger& ledger,
           const ExecutionPlan& plan, std::optional<ProductsArtifact> products,
           std::optional<OffloadArtifact> split, double reclaimed_by);
  ~AneShare() = default;
  AneShare(const AneShare&) = delete;
  AneShare& operator=(const AneShare&) = delete;

  // The graphs that a pass uses; null while there are none. What was handed out stays alive until
  // the pass that holds it is over, also after yield() and retire().
  [[nodiscard]] std::shared_ptr<AneOffload> offload() const;
  [[nodiscard]] std::shared_ptr<AneProducts> products() const;
  // Whether any graph is loaded.
  [[nodiscard]] bool loaded() const;

  // Loads what is not loaded, for as many layers or sets as there is room for now. Does nothing if
  // all of it is. If some of it is, starts over only when there is room for all of it. Out of
  // memory leaves the GPU alone, and the next call tries again; any other failure retires.
  //  - Products only ever take the little that Need::kUseful may cut from the headroom.
  //  - Graphs with weights take none of it, and after yield() come back only when there is room
  //    for at least as much as they had, so that they do not return in part after a session has
  //    pushed them out.
  void load();
  // Frees the memory of what is loaded, and keeps what it needs to load it again.
  void yield();
  // Frees it for good, and says why.
  void retire(std::string_view reason);

 private:
  // The two kinds of load(); each does nothing without graphs of its kind.
  void load_products();
  void load_graphs();
  // Waits for the system to reclaim what the previous holder of the GPU slot had, if it may still.
  void wait_for(uint64_t bytes) const;

  backends::metal::MetalDevice& gpu_;
  resource::MemoryLedger& ledger_;
  const ExecutionPlan& plan_;
  const double reclaimed_by_;

  // Guards what follows. Never held while graphs are loaded or freed: a pass asks for them for
  // every chunk. What is freed is moved out first.
  mutable std::mutex mu_;
  // What there is to load; null once it is retired, or unusable.
  std::shared_ptr<const ProductsArtifact> products_found_;
  std::shared_ptr<const OffloadArtifact> split_;
  std::shared_ptr<AneProducts> products_;
  std::shared_ptr<AneOffload> offload_;
  uint64_t yielded_bytes_ = 0;  // of the graphs that yield() gave back, until they come back
  // Counts yield() and retire(), so that a load that they overtook does not install what it made.
  uint64_t epoch_ = 0;
  bool loading_ = false;  // a call of load() is under way
};

}  // namespace sydrix::runtime
