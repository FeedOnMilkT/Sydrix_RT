#include "runtime/memory_estimate.hpp"

#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/state_pool.hpp"

namespace sydrix::runtime {

Result<MemoryEstimate> estimate_memory(const Runtime& runtime,
                                       const std::filesystem::path& sdx_path,
                                       const SessionOptions& options) {
  const auto header = format::read_sdx_header(sdx_path);
  if (!header.is_ok()) {
    return header.status();
  }
  const auto built = build_execution_plan(header.value());
  if (!built.is_ok()) {
    return built.status();
  }
  const auto& plan = built.value();

  MemoryEstimate est;
  est.model_context_length = plan.arch.context_length;
  est.weight_bytes = plan.weights_end - header.value().file.data_offset;
  est.state_bytes_per_token = plan.state_bytes_per_position;
  est.admission = runtime.memory().admission_view(
      est.weight_bytes +
      StatePool::essential_bytes(plan, options.pool_shape(plan), options.allow_clamp_context));
  const uint64_t available = est.admission.available;
  const auto sized =
      StatePool::size(plan, options.pool_shape(plan), options.allow_clamp_context,
                      available > est.weight_bytes ? available - est.weight_bytes : 0);
  if (!sized.is_ok()) {
    return sized.status();
  }
  const auto& [shape, fit, fits] = sized.value();
  est.max_context = shape.max_ctx;
  est.fit_context = fit;
  est.fits = fits;
  est.activations_bytes = StatePool::fixed_bytes(plan, shape);
  est.state_bytes = StatePool::state_bytes(plan, shape);
  est.total_bytes = est.weight_bytes + est.activations_bytes + est.state_bytes;
  return est;
}

}  // namespace sydrix::runtime
