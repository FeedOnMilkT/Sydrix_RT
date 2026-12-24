#include "runtime/memory_estimate.hpp"

#include <algorithm>

#include "runtime/ane_offload.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/state_pool.hpp"

namespace sydrix::runtime {

namespace {

// What AneShare::load() would load once `held` bytes of weights and session are there. `view` is
// the ledger's as it would be then: with what is held, the room that load() asks for is made on
// top of it.
uint64_t neural_engine_bytes(const resource::MemoryLedger& ledger, const ModelSource& source,
                             const resource::AdmissionView& view, uint64_t held) {
  const auto left = [held](const resource::AdmissionView& v) {
    return v.available > held ? v.available - held : 0;
  };
  if (source.products) {
    const uint64_t all = AneProducts::bytes_of(*source.products, source.plan);
    const uint64_t spare = left(ledger.admission_view(all + held, resource::Need::kUseful));
    const auto choice = AneProducts::choose(*source.products, source.plan, spare);
    return choice.bytes <= spare ? choice.bytes : 0;
  }
  if (source.split) {
    const uint64_t spare = left(view);
    const auto choice = AneOffload::choose(source.split->manifest, spare);
    return choice.bytes <= spare ? choice.bytes : 0;
  }
  return 0;
}

}  // namespace

Result<MemoryEstimate> estimate_memory(const Runtime& runtime,
                                       const std::filesystem::path& sdx_path,
                                       const LoadOptions& load, const SessionOptions& options) {
  auto found = find_model(runtime, sdx_path, load);
  if (!found.is_ok()) {
    return found.status();
  }
  const ModelSource& source = found.value();
  const auto& plan = source.plan;
  const auto& ledger = runtime.memory();

  MemoryEstimate est;
  est.model_context_length = plan.arch.context_length;
  est.weight_bytes = source.weight_bytes();
  est.state_bytes_per_token = plan.state_bytes_per_position;
  const StatePool::Shape wanted = options.pool_shape(plan);
  est.admission = ledger.admission_view(
      est.weight_bytes + StatePool::essential_bytes(plan, wanted, options.allow_clamp_context));
  const uint64_t available = est.admission.available;
  const auto sized =
      StatePool::size(plan, wanted, options.allow_clamp_context,
                      available > est.weight_bytes ? available - est.weight_bytes : 0);
  if (!sized.is_ok()) {
    return sized.status();
  }
  const auto& [shape, fit, fits] = sized.value();
  est.max_context = shape.max_ctx;
  est.fit_context = fit;
  // The load is refused unless the ledger grants weights and the session that goes with them,
  // whatever the session of `options` asks for.
  const uint64_t essential = source.essential_bytes();
  est.fits =
      fits && ledger.admission_view(essential, resource::Need::kEssential).available >= essential;
  est.activations_bytes = StatePool::fixed_bytes(plan, shape);
  est.state_bytes = StatePool::state_bytes(plan, shape);
  const uint64_t held = est.weight_bytes + est.activations_bytes + est.state_bytes;
  if (est.fits) {
    est.neural_engine_bytes = neural_engine_bytes(ledger, source, est.admission, held);
  }
  est.total_bytes = held + est.neural_engine_bytes;
  return est;
}

}  // namespace sydrix::runtime
