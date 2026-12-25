#include "runtime/model.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

namespace {

// Longest wait for the system to reclaim the memory of the previous GPU slot holder. The watchdog
// may have seen that memory in use, and then refuses growth for a while.
constexpr double kReclaimSettleSeconds = 8.0;
static_assert(kReclaimSettleSeconds > resource::WatchdogConfig{}.hysteresis_seconds + 1.0);

constexpr double kPressureSettleSeconds = 3.0;

// Waits for up to `seconds` until `bytes` are available once the headroom has given up what it
// may for them (MemoryLedger::grant() with the same room).
void wait_for_room(const resource::MemoryLedger& ledger, uint64_t bytes, double seconds) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
  for (;;) {
    const auto view = ledger.admission_view(bytes, resource::Need::kEssential);
    if (bytes <= view.available || bytes > view.profile_remaining ||
        std::chrono::steady_clock::now() >= deadline) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

}  // namespace

Model::Model(Runtime& runtime, resource::GpuSlotLease slot, ModelSource&& source,
             double reclaimed_by)
    : runtime_(runtime),
      gpu_slot_(std::move(slot)),
      plan_(std::move(source.plan)),
      model_id_(source.header.model_id),
      ane_(*runtime.gpu(), runtime.memory(), plan_, std::move(source.products),
           std::move(source.split), reclaimed_by) {}

Result<std::unique_ptr<Model>> Model::load(Runtime& runtime, const std::filesystem::path& path,
                                           const LoadOptions& options) {
  auto* gpu = runtime.gpu();
  if (gpu == nullptr) {
    return Status(Code::kUnsupported, "the GPU unit is required to run models (P1 plan)");
  }
  auto found = find_model(runtime, path, options);
  if (!found.is_ok()) {
    return found.status();
  }
  ModelSource source = std::move(found.value());

  // Acquire the machine-wide GPU heavy-task slot before mapping weights (ADR-007 ⑥).
  auto slot = runtime.coordinator().acquire_gpu_slot(runtime.memory_wait_seconds());
  if (!slot.is_ok()) {
    return slot.status();
  }

  // Counted in full: the GPU wires whatever it reads (ADR-007 ②). A caller that queues for the
  // slot gets it the moment the previous holder exits, before the system has reclaimed that
  // process's weights, so it also waits for the memory to come back. So do the Neural Engine
  // graphs, until the same moment.
  const double settle =
      std::min(static_cast<double>(runtime.memory_wait_seconds()), kReclaimSettleSeconds);
  const double reclaimed_by = core::monotonic_seconds() + settle;
  auto& ledger = runtime.memory();
  const uint64_t weight_bytes = source.weight_bytes();
  const uint64_t essential = source.essential_bytes();
  ledger.wait_available(essential, settle);
  // With room for the Neural Engine graphs too: they come later, when it is too late to squeeze.
  const bool squeezed = runtime.squeeze_for(
      essential, source.products ? AneProducts::bytes_of(*source.products, source.plan) : 0);
  if (squeezed) {
    // Pressure that the squeezing caused is over in a moment.
    wait_for_room(ledger, essential, kPressureSettleSeconds);
  }
  const resource::MemoryLedger::Room room{.bytes = essential, .need = resource::Need::kEssential};
  uint64_t available = 0;
  bool refused = false;
  auto granted = ledger.grant(
      "weights of " + source.header.model_id, room,
      [&](const resource::AdmissionView& v) -> Result<std::vector<resource::MemoryLedger::Part>> {
        if (v.available < essential) {
          available = v.available;
          refused = true;
          return Status(Code::kOutOfMemory, "");
        }
        return std::vector<resource::MemoryLedger::Part>{
            {resource::MemCategory::kWeights, weight_bytes}};
      });
  if (!granted.is_ok()) {
    if (!refused) {
      return granted.status();
    }
    // Under the ledger's lock it could not describe itself.
    return Status(Code::kOutOfMemory, "weights of " + source.header.model_id + " (" +
                                          resource::format_bytes(weight_bytes) +
                                          ") and the session that goes with " + "them need " +
                                          resource::format_bytes(essential) + " but only " +
                                          resource::format_bytes(available) + " is available (" +
                                          ledger.describe() + ")");
  }

  const auto throttled = [&runtime] {
    return runtime.watchdog_level() >= resource::WatchdogLevel::kL2Throttle;
  };
  auto weights = WeightStore::open(
      *gpu, source.path, source.header, source.plan.weights_end, std::move(granted.value().front()),
      {.verify_checksums = options.verify_checksums,
       .keep_seconds = static_cast<double>(runtime.policy().keep_weights_s),
       .throttled = throttled});
  if (!weights.is_ok()) {
    return weights.status();
  }
  const format::Schedule schedule = std::move(source.schedule);
  const auto schedule_file = source.schedule_file;
  bool defaults = schedule.sections().empty();
  std::unique_ptr<Model> model(
      new Model(runtime, std::move(slot.value()), std::move(source), reclaimed_by));
  model->weights_ = std::move(weights.value());
  auto forward =
      runtime::GpuForward::create(*gpu, model->plan_, model->weights_->views(), schedule);
  if (!forward.is_ok() && !schedule_file.empty()) {
    // Made for an engine with other parameters, or for more than this GPU can do. It is about speed
    // only, so the model loads without it.
    log::warn("ignoring " + schedule_file.string() + ": " + forward.status().message() +
              " (scripts/dev tune-gpu makes a new one)");
    forward = runtime::GpuForward::create(*gpu, model->plan_, model->weights_->views(), {});
    defaults = true;
  }
  if (!forward.is_ok()) {
    return forward.status();
  }
  model->forward_ = std::move(forward.value());
  log::info("loaded " + model->model_id_ + " (" + std::to_string(model->plan_.layers.size()) +
            " layers, " + std::to_string(weight_bytes >> 20) + " MiB" +
            (defaults ? ", default schedule)" : ")"));
  return model;
}

Model::~Model() {
  if (live_sessions_ != 0) {
    log::error("model " + model_id_ + " destroyed with " + std::to_string(live_sessions_.load()) +
               " live session(s); destroy sessions first");
  }
}

}  // namespace sydrix::runtime
