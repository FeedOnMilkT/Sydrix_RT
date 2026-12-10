#include "runtime/state_pool.hpp"

#include <cstring>

namespace sydrix::runtime {

namespace {

constexpr uint64_t kF32 = sizeof(float);

struct ScratchSizes {
  uint64_t tokens, x, qkv, attn, gate_up, act, logits;
};

ScratchSizes scratch(const ExecutionPlan& plan, const StatePool::Shape& s) {
  const uint64_t r = s.max_rows;
  return {r * sizeof(int32_t),
          r * plan.arch.hidden * kF32,
          r * plan.max_qkv_width * kF32,
          r * plan.max_q_width * kF32,
          r * 2 * plan.max_intermediate * kF32,
          r * plan.max_intermediate * kF32,
          static_cast<uint64_t>(s.max_logit_rows) * plan.arch.vocab_size * kF32};
}

}  // namespace

uint64_t StatePool::kv_bytes(const ExecutionPlan& plan, uint32_t max_ctx) {
  return plan.kv_bytes_per_token * max_ctx;
}

uint64_t StatePool::scratch_bytes(const ExecutionPlan& plan, const Shape& shape) {
  const auto s = scratch(plan, shape);
  return s.tokens + 4 * s.x + s.qkv + s.attn + s.gate_up + s.act + s.logits;
}

Result<MTL::Buffer*> StatePool::add(backends::metal::MetalDevice& gpu, uint64_t bytes) {
  auto buf = gpu.new_buffer(bytes);
  if (!buf.is_ok()) {
    return buf.status();
  }
  bytes_ += bytes;
  buffers_.push_back(std::move(buf.value()));
  return buffers_.back().get();
}

Result<std::unique_ptr<StatePool>> StatePool::create(backends::metal::MetalDevice& gpu,
                                                     const ExecutionPlan& plan, const Shape& shape,
                                                     std::span<const float> rope_inv_freq) {
  if (shape.max_ctx == 0 || shape.max_rows == 0 || shape.max_logit_rows == 0 ||
      shape.max_logit_rows > shape.max_rows) {
    return Status(Code::kInvalidArgument, "StatePool: invalid shape");
  }
  std::unique_ptr<StatePool> pool(new StatePool());
  auto& st = pool->state_;
  st.max_ctx = shape.max_ctx;
  st.max_rows = shape.max_rows;
  st.max_logit_rows = shape.max_logit_rows;

  uint64_t kv_off = 0;
  for (const auto& layer : plan.layers) {
    pool->kv_offsets_.push_back(kv_off);
    kv_off += static_cast<uint64_t>(layer.blocks.gqa.kv_width()) * shape.max_ctx * sizeof(uint16_t);
  }
  if (kv_off > gpu.max_buffer_bytes()) {
    return Status(Code::kOutOfMemory, "KV cache for max_context " + std::to_string(shape.max_ctx) +
                                          " exceeds the largest Metal buffer");
  }
  st.kv_offsets = &pool->kv_offsets_;

  const auto s = scratch(plan, shape);
  const std::pair<uint64_t, MTL::Buffer**> wanted[] = {{s.tokens, &st.tokens},
                                                       {s.x, &st.x},
                                                       {s.x, &st.xn},
                                                       {s.qkv, &st.qkv},
                                                       {s.attn, &st.attn},
                                                       {s.x, &st.mix_out},
                                                       {s.x, &st.ffn_out},
                                                       {s.gate_up, &st.gate_up},
                                                       {s.act, &st.act},
                                                       {s.logits, &st.logits},
                                                       {kv_off, &st.k_cache},
                                                       {kv_off, &st.v_cache},
                                                       {rope_inv_freq.size_bytes(), &st.inv_freq}};
  for (const auto& [bytes, slot] : wanted) {
    auto buf = pool->add(gpu, bytes);
    if (!buf.is_ok()) {
      return buf.status();
    }
    *slot = buf.value();
  }
  if (!rope_inv_freq.empty()) {
    std::memcpy(st.inv_freq->contents(), rope_inv_freq.data(), rope_inv_freq.size_bytes());
  }
  return pool;
}

}  // namespace sydrix::runtime
