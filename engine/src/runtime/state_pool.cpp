#include "runtime/state_pool.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "runtime/carry_book.hpp"
#include "runtime/drafts.hpp"

namespace sydrix::runtime {

namespace {

using runtime::GpuState;

// Every per-session activation buffer with its size: the one list both fixed_bytes() (memory
// budgeting) and create() (allocation) read.
std::vector<std::pair<uint64_t, MTL::Buffer**>> activation_buffers(const ExecutionPlan& plan,
                                                                   const StatePool::Shape& s,
                                                                   GpuState& st) {
  const uint32_t rows = s.max_rows;
  const uint64_t residual = uint64_t{rows} * plan.arch.hidden * sizeof(float);
  const uint64_t pass_residual = kPassChunks * residual;
  const bool drafts = s.draft_rows > 1;
  std::vector<std::pair<uint64_t, MTL::Buffer**>> buffers = {
      {uint64_t{kPassChunks} * rows * sizeof(int32_t), &st.tokens},
      {pass_residual, &st.x},
      {residual, &st.xn},
      {pass_residual, &st.block_out},
      {plan.scratch_bytes(rows), &st.scratch},
      {static_cast<uint64_t>(s.max_logit_rows) * plan.arch.vocab_size * sizeof(float), &st.logits},
      // generate(): more rows of logits, the token slots, the GPU sampler's candidate lists
      {uint64_t{std::max(runtime::kGenSlots, s.draft_rows)} * plan.arch.vocab_size * sizeof(float),
       &st.logits_alt},
      {runtime::kGenSlots * runtime::kGenSlotWords * sizeof(int32_t), &st.gen_tokens},
      {static_cast<uint64_t>(SDX_SAMPLE_GROUPS) * SDX_SAMPLE_MAX_K * sizeof(SdxCand),
       &st.sample_scratch}};
  if (drafts) {
    buffers.emplace_back(DraftIndex::kBytes, &st.draft_index);
  }
  if (drafts && plan.kept_bytes_per_token != 0) {
    buffers.emplace_back(s.draft_rows * plan.kept_bytes_per_token, &st.kept);
  }
  if (drafts && plan.draft_head) {
    const uint64_t few = uint64_t{s.draft_rows} * plan.arch.hidden * sizeof(float);
    auto& head = st.draft_head;
    buffers.emplace_back(s.draft_rows * sizeof(int32_t), &head.tokens);
    buffers.emplace_back(few, &head.hidden);
    buffers.emplace_back(2 * few, &head.in);
    buffers.emplace_back(few, &head.x);
    buffers.emplace_back(uint64_t{plan.draft_head->vocab} * sizeof(float), &head.logits);
  }
  return buffers;
}

// The RoPE tables: f32 [rotary_dim / 2] each.
uint64_t rope_table_bytes(const ExecutionPlan& plan) {
  uint64_t values = 0;
  for (const auto& rope : plan.ropes) {
    values += rope.rotary_dim / 2;
  }
  return values * sizeof(float);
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

uint64_t StatePool::state_bytes(const ExecutionPlan& plan, const Shape& shape) {
  uint64_t total = 0;
  for (const auto& layer : plan.layers) {
    total += state_layout(layer, shape).bytes;
  }
  if (plan.draft_head && shape.draft_rows > 1) {
    total += draft_head_layout(*plan.draft_head, shape).bytes;
  }
  return total;
}

uint64_t StatePool::essential_bytes(const ExecutionPlan& plan, const Shape& wanted, bool clamp) {
  const uint32_t ctx = wanted.max_ctx != 0 ? wanted.max_ctx : plan.arch.context_length;
  const bool flexible = clamp || wanted.max_ctx == 0;
  Shape shape = wanted;
  shape.max_ctx = flexible ? std::min(ctx, kEssentialContext) : ctx;
  return fixed_bytes(plan, wanted) + state_bytes(plan, shape);
}

uint32_t StatePool::fit_context(const ExecutionPlan& plan, const Shape& shape, uint64_t available) {
  const uint64_t fixed = fixed_bytes(plan, shape);
  if (fixed > available) {
    return 0;
  }
  const auto fits = [&](uint32_t max_ctx) {
    Shape s = shape;
    s.max_ctx = max_ctx;
    return state_bytes(plan, s) <= available - fixed;
  };
  const uint32_t limit = plan.arch.context_length;
  if (fits(limit)) {
    return limit;
  }
  // Layers stop growing one after another, so search: the most groups of 8 that fit.
  uint32_t lo = 0;
  uint32_t hi = limit / 8 + 1;
  while (hi - lo > 1) {
    const uint32_t mid = lo + (hi - lo) / 2;
    (fits(mid * 8) ? lo : hi) = mid;
  }
  return lo * 8;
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
    s.shape.draft_rows = std::min(s.shape.draft_rows, s.shape.max_rows);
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

std::vector<resource::MemoryLedger::Part> StatePool::parts(const ExecutionPlan& plan,
                                                           const Shape& shape) {
  return {{resource::MemCategory::kActivations, fixed_bytes(plan, shape)},
          {resource::MemCategory::kState, state_bytes(plan, shape)}};
}

Result<std::unique_ptr<StatePool>> StatePool::create(backends::metal::MetalDevice& gpu,
                                                     const ExecutionPlan& plan, const Shape& shape,
                                                     std::span<const float> rope_inv_freq,
                                                     resource::Reservation activations,
                                                     resource::Reservation state) {
  if (shape.max_ctx == 0 || shape.max_rows == 0 || shape.max_logit_rows == 0 ||
      shape.max_logit_rows > shape.max_rows || shape.carry_slots < CarryBook::kMinSlots ||
      shape.draft_rows == 0 || shape.draft_rows > std::min(shape.max_rows, plan.draft_rows)) {
    return Status(Code::kInvalidArgument, "StatePool: invalid shape");
  }
  if (activations.bytes() != fixed_bytes(plan, shape) ||
      state.bytes() != state_bytes(plan, shape)) {
    return Status(Code::kInvalidArgument, "StatePool: the reservations do not fit the shape");
  }
  std::unique_ptr<StatePool> pool(new StatePool());
  pool->activations_ = std::move(activations);
  pool->state_reservation_ = std::move(state);

  auto& st = pool->state_;
  st.max_ctx = position_capacity(shape.max_ctx);
  st.max_rows = shape.max_rows;
  st.max_logit_rows = shape.max_logit_rows;
  st.draft_rows = shape.draft_rows;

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
    LayerState held{.layout = state_layout(layer, shape)};
    for (const BlockState& block : {held.layout.mixer, held.layout.ffn}) {
      const Window w{block.window, block.capacity};
      if (w.window != 0 && std::ranges::find(pool->windows_, w) == pool->windows_.end()) {
        pool->windows_.push_back(w);
      }
    }
    if (held.layout.bytes != 0) {
      auto added = pool->add(gpu, held.layout.bytes);
      if (!added.is_ok()) {
        return added.status();
      }
      held.buffer = added.value();
    }
    pool->layer_state_.push_back(held);
  }
  st.layer_state = pool->layer_state_;
  if (plan.draft_head && shape.draft_rows > 1) {
    st.draft_head.layer.layout = draft_head_layout(*plan.draft_head, shape);
    auto added = pool->add(gpu, st.draft_head.layer.layout.bytes);
    if (!added.is_ok()) {
      return added.status();
    }
    st.draft_head.layer.buffer = added.value();
  }
  return pool;
}

}  // namespace sydrix::runtime
