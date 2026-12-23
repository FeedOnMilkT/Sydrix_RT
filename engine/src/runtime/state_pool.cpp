#include "runtime/state_pool.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace sydrix::runtime {

namespace {

using runtime::GpuState;

// Every per-session activation buffer with its size: the one list both fixed_bytes() (memory
// budgeting) and create() (allocation) read.
std::vector<std::pair<uint64_t, MTL::Buffer**>> activation_buffers(const ExecutionPlan& plan,
                                                                   const StatePool::Shape& s,
                                                                   GpuState& st) {
  const uint64_t rows = s.max_rows;
  const uint64_t residual = rows * plan.arch.hidden * sizeof(float);
  const uint64_t pass_residual = kPassChunks * residual;
  return {
      {kPassChunks * rows * sizeof(int32_t), &st.tokens},
      {pass_residual, &st.x},
      {residual, &st.xn},
      {residual, &st.mix_out},
      {pass_residual, &st.ffn_out},
      {rows * plan.scratch_bytes_per_row, &st.scratch},
      {static_cast<uint64_t>(s.max_logit_rows) * plan.arch.vocab_size * sizeof(float), &st.logits},
      // generate(): a second logits row, the token slots, the GPU sampler's candidate lists
      {static_cast<uint64_t>(plan.arch.vocab_size) * sizeof(float), &st.logits_alt},
      {runtime::kGenSlots * runtime::kGenSlotWords * sizeof(int32_t), &st.gen_tokens},
      {static_cast<uint64_t>(SDX_SAMPLE_GROUPS) * SDX_SAMPLE_MAX_K * sizeof(SdxCand),
       &st.sample_scratch}};
}

// The RoPE table: f32 [rotary_dim / 2].
uint64_t rope_table_bytes(const ExecutionPlan& plan) {
  return static_cast<uint64_t>(plan.rotary_dim / 2) * sizeof(float);
}

}  // namespace

uint64_t StatePool::fixed_bytes(const ExecutionPlan& plan, const Shape& shape) {
  GpuState unused;
  uint64_t total = rope_table_bytes(plan);
  for (const auto& [bytes, slot] : activation_buffers(plan, shape, unused)) {
    total += bytes;
  }
  return total;
}

uint64_t StatePool::state_bytes(const ExecutionPlan& plan, uint32_t max_ctx) {
  return plan.state_bytes_per_position * capacity(max_ctx);
}

uint32_t StatePool::fit_context(const ExecutionPlan& plan, const Shape& shape, uint64_t available) {
  const uint64_t fixed = fixed_bytes(plan, shape);
  if (fixed > available) {
    return 0;
  }
  const uint64_t limit = plan.arch.context_length;
  if (plan.state_bytes_per_position == 0) {
    return static_cast<uint32_t>(limit);
  }
  const uint64_t positions = (available - fixed) / plan.state_bytes_per_position;
  return static_cast<uint32_t>(std::min(limit, positions / 8 * 8));
}

Result<StatePool::Sizing> StatePool::size(const ExecutionPlan& plan, const Shape& wanted,
                                          bool clamp, uint64_t available) {
  if (wanted.max_ctx > plan.arch.context_length) {
    return Status(Code::kInvalidArgument, "max_context " + std::to_string(wanted.max_ctx) +
                                              " exceeds the model's context_length " +
                                              std::to_string(plan.arch.context_length));
  }
  Sizing s;
  s.shape = wanted;
  s.fit_context = fit_context(plan, wanted, available);
  if (wanted.max_ctx == 0 || (clamp && wanted.max_ctx > s.fit_context)) {
    s.shape.max_ctx = s.fit_context;
  }
  s.fits = s.shape.max_ctx > 0 && s.shape.max_ctx <= s.fit_context;
  if (s.shape.max_ctx > 0) {
    s.shape.max_rows = std::min(s.shape.max_rows, s.shape.max_ctx);
    s.shape.max_logit_rows = std::min(s.shape.max_logit_rows, s.shape.max_rows);
  }
  return s;
}

Result<MTL::Buffer*> StatePool::add(backends::metal::MetalDevice& gpu, uint64_t bytes) {
  if (bytes > gpu.max_buffer_bytes()) {
    return Status(Code::kOutOfMemory, "a session buffer of " + resource::format_bytes(bytes) +
                                          " exceeds the largest Metal buffer");
  }
  auto buf = gpu.new_buffer(bytes);
  if (!buf.is_ok()) {
    return buf.status();
  }
  buffers_.push_back(std::move(buf.value()));
  return buffers_.back().get();
}

Result<std::unique_ptr<StatePool>> StatePool::create(backends::metal::MetalDevice& gpu,
                                                     resource::MemoryLedger& ledger,
                                                     const ExecutionPlan& plan, const Shape& shape,
                                                     std::span<const float> rope_inv_freq) {
  if (shape.max_ctx == 0 || shape.max_rows == 0 || shape.max_logit_rows == 0 ||
      shape.max_logit_rows > shape.max_rows) {
    return Status(Code::kInvalidArgument, "StatePool: invalid shape");
  }
  std::unique_ptr<StatePool> pool(new StatePool());
  // Reserve everything first, so a pool that does not fit fails before any allocation.
  auto fixed = ledger.reserve(resource::MemCategory::kActivations, fixed_bytes(plan, shape),
                              "session activations");
  if (!fixed.is_ok()) {
    return fixed.status();
  }
  pool->fixed_ = std::move(fixed.value());
  auto state = ledger.reserve(
      resource::MemCategory::kState, state_bytes(plan, shape.max_ctx),
      "session state (KV cache) for " + std::to_string(shape.max_ctx) + " positions");
  if (!state.is_ok()) {
    return state.status();
  }
  pool->state_reservation_ = std::move(state.value());

  auto& st = pool->state_;
  st.max_ctx = capacity(shape.max_ctx);
  st.max_rows = shape.max_rows;
  st.max_logit_rows = shape.max_logit_rows;

  auto wanted = activation_buffers(plan, shape, st);
  wanted.emplace_back(rope_inv_freq.size_bytes(), &st.rope_inv_freq);
  for (const auto& [bytes, slot] : wanted) {
    auto buf = pool->add(gpu, bytes);
    if (!buf.is_ok()) {
      return buf.status();
    }
    *slot = buf.value();
  }
  if (!rope_inv_freq.empty()) {
    std::memcpy(st.rope_inv_freq->contents(), rope_inv_freq.data(), rope_inv_freq.size_bytes());
  }

  // One state buffer per layer whose Blocks keep state (the KV cache of an attention mixer).
  pool->layer_state_.reserve(plan.layers.size());
  for (const auto& layer : plan.layers) {
    MTL::Buffer* buf = nullptr;
    if (const uint64_t bytes = layer.state_bytes_per_position * st.max_ctx; bytes != 0) {
      auto added = pool->add(gpu, bytes);
      if (!added.is_ok()) {
        return added.status();
      }
      buf = added.value();
    }
    pool->layer_state_.push_back(buf);
  }
  st.layer_state = pool->layer_state_;
  return pool;
}

}  // namespace sydrix::runtime
