#include "runtime/state_pool.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "runtime/carry_book.hpp"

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
  return {
      {uint64_t{kPassChunks} * rows * sizeof(int32_t), &st.tokens},
      {pass_residual, &st.x},
      {residual, &st.xn},
      {residual, &st.mix_out},
      {pass_residual, &st.ffn_out},
      {plan.scratch_bytes(rows), &st.scratch},
      {static_cast<uint64_t>(s.max_logit_rows) * plan.arch.vocab_size * sizeof(float), &st.logits},
      // generate(): a second logits row, the token slots, the GPU sampler's candidate lists
      {static_cast<uint64_t>(plan.arch.vocab_size) * sizeof(float), &st.logits_alt},
      {runtime::kGenSlots * runtime::kGenSlotWords * sizeof(int32_t), &st.gen_tokens},
      {static_cast<uint64_t>(SDX_SAMPLE_GROUPS) * SDX_SAMPLE_MAX_K * sizeof(SdxCand),
       &st.sample_scratch}};
}

// The RoPE tables: f32 [rotary_dim / 2] each.
uint64_t rope_table_bytes(const ExecutionPlan& plan) {
  uint64_t values = 0;
  for (const auto& rope : plan.ropes) {
    values += rope.rotary_dim / 2;
  }
  return values * sizeof(float);
}

// Of the recurrent state of one layer in a slot.
uint64_t carry_stride(const LayerPlan& layer) {
  constexpr uint64_t kAlign = 256;
  const uint64_t bytes = layer.mixer->footprint().carry_bytes + layer.ffn->footprint().carry_bytes;
  return (bytes + kAlign - 1) / kAlign * kAlign;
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

uint32_t StatePool::capacity(const blocks::BlockFootprint& block, const Shape& shape) {
  const uint32_t all = capacity(shape.max_ctx);
  if (block.state_window == 0) {
    return all;
  }
  constexpr uint64_t kBlock = SDX_ATTN_MMA_KEY_BLOCK;
  const uint64_t more = std::max(uint64_t{kPassChunks} * shape.max_rows, uint64_t{shape.rewind});
  const uint64_t ring = (block.state_window + more + kBlock - 1) / kBlock * kBlock;
  return static_cast<uint32_t>(std::min<uint64_t>(ring, all));
}

uint64_t StatePool::state_bytes(const ExecutionPlan& plan, const Shape& shape) {
  uint64_t total = 0;
  for (const auto& layer : plan.layers) {
    for (const auto* block : {layer.mixer.get(), layer.ffn.get()}) {
      const auto fp = block->footprint();
      total += fp.state_bytes_per_position * capacity(fp, shape);
    }
    total += carry_stride(layer) * shape.carry_slots;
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
      shape.max_logit_rows > shape.max_rows || shape.carry_slots < CarryBook::kMinSlots) {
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
      resource::MemCategory::kState, state_bytes(plan, shape),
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
    const auto mixer = layer.mixer->footprint();
    const auto ffn = layer.ffn->footprint();
    for (const auto& fp : {mixer, ffn}) {
      const Window w{fp.state_window, capacity(fp, shape)};
      if (w.window != 0 && std::ranges::find(pool->windows_, w) == pool->windows_.end()) {
        pool->windows_.push_back(w);
      }
    }
    LayerState held{.mixer_capacity = capacity(mixer, shape), .ffn_capacity = capacity(ffn, shape)};
    held.ffn_offset = mixer.state_bytes_per_position * held.mixer_capacity;
    const uint64_t per_position =
        held.ffn_offset + ffn.state_bytes_per_position * held.ffn_capacity;
    held.carry_stride = carry_stride(layer);
    held.carry_offset = per_position;
    held.ffn_carry_offset = mixer.carry_bytes;
    const uint64_t bytes = per_position + held.carry_stride * shape.carry_slots;
    if (bytes != 0) {
      auto added = pool->add(gpu, bytes);
      if (!added.is_ok()) {
        return added.status();
      }
      held.buffer = added.value();
    }
    pool->layer_state_.push_back(held);
  }
  st.layer_state = pool->layer_state_;
  return pool;
}

}  // namespace sydrix::runtime
