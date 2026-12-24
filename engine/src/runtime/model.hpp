#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "core/status.hpp"
#include "resource/coordinator.hpp"
#include "runtime/ane_offload.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/ane_share.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/gpu_forward.hpp"
#include "runtime/model_source.hpp"
#include "runtime/runtime.hpp"
#include "runtime/weight_store.hpp"

namespace sydrix::runtime {

// A loaded .sdx: the validated ExecutionPlan, the weights wrapped as one no-copy Metal buffer, and
// the GPU forward pass bound to them (c-abi.md §4.2). Every part that holds memory or a thread
// owns its own life; the members are declared in the order that the implicit destructor needs.
class Model {
 public:
  // Reserves the weights, and with them the session that a model is loaded to run: refused, before
  // anything is mapped, if the two do not fit.
  static Result<std::unique_ptr<Model>> load(Runtime& runtime, const std::filesystem::path& path,
                                             const LoadOptions& options);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] Runtime& runtime() const { return runtime_; }
  [[nodiscard]] const ExecutionPlan& plan() const { return plan_; }
  [[nodiscard]] const std::string& model_id() const { return model_id_; }
  [[nodiscard]] uint64_t weight_bytes() const { return weights_->bytes(); }
  // The weights; the GPU running over them is told to WeightStore::used().
  [[nodiscard]] WeightStore& weights() { return *weights_; }
  [[nodiscard]] const WeightStore& weights() const { return *weights_; }
  [[nodiscard]] uint32_t placed_units() const { return kUnitGpu | (ane_.loaded() ? kUnitAne : 0U); }
  [[nodiscard]] const runtime::GpuForward& forward() const { return *forward_; }

  // The Neural Engine's share of prefill: an extra that takes only memory nobody else asked for.
  [[nodiscard]] AneShare& ane() { return ane_; }
  [[nodiscard]] const AneShare& ane() const { return ane_; }
  // The graphs that share prefill, of either kind; null while the model runs on the GPU alone.
  [[nodiscard]] std::shared_ptr<AneOffload> offload() const { return ane_.offload(); }
  [[nodiscard]] std::shared_ptr<AneProducts> products() const { return ane_.products(); }

  // Sessions register themselves so destroying a model under a live session can be reported.
  void attach_session() { ++live_sessions_; }
  void detach_session() { --live_sessions_; }

 private:
  Model(Runtime& runtime, resource::GpuSlotLease slot, ModelSource&& source, double reclaimed_by);

  // Destroyed in reverse: the Neural Engine's share first, then the forward pass, then the
  // weights, and the GPU slot last. The coordinator forgets this process once it holds no memory
  // and no slot.
  Runtime& runtime_;
  resource::GpuSlotLease gpu_slot_;
  ExecutionPlan plan_;
  std::string model_id_;
  std::unique_ptr<WeightStore> weights_;
  std::unique_ptr<runtime::GpuForward> forward_;
  AneShare ane_;
  std::atomic<int> live_sessions_{0};
};

}  // namespace sydrix::runtime
