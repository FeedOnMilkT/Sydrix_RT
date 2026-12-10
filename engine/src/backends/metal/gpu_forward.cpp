#include "backends/metal/gpu_forward.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

using runtime::WeightRef;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// One command buffer with one serial compute encoder; dispatches run in order.
class Pass {
 public:
  explicit Pass(MTL::CommandQueue* queue) : queue_(queue) { begin(); }

  MTL::ComputeCommandEncoder* enc() const { return enc_; }

  Status finish(double* gpu_seconds) {
    enc_->endEncoding();
    cmd_->commit();
    cmd_->waitUntilCompleted();
    if (cmd_->status() != MTL::CommandBufferStatusCompleted) {
      return {Code::kDevice, "forward command buffer failed"};
    }
    if (gpu_seconds != nullptr) {
      *gpu_seconds += cmd_->GPUEndTime() - cmd_->GPUStartTime();
    }
    return Status::ok();
  }

  void begin() {
    cmd_ = queue_->commandBuffer();
    enc_ = cmd_->computeCommandEncoder();
  }

 private:
  MTL::CommandQueue* queue_;
  MTL::CommandBuffer* cmd_ = nullptr;
  MTL::ComputeCommandEncoder* enc_ = nullptr;
};

void groups(MTL::ComputeCommandEncoder* enc, MTL::ComputePipelineState* pso, MTL::Size grid,
            MTL::Size tg) {
  enc->setComputePipelineState(pso);
  enc->dispatchThreadgroups(grid, tg);
}

void threads(MTL::ComputeCommandEncoder* enc, MTL::ComputePipelineState* pso, MTL::Size grid,
             MTL::Size tg) {
  enc->setComputePipelineState(pso);
  enc->dispatchThreads(grid, tg);
}

template <typename P>
void bytes(MTL::ComputeCommandEncoder* enc, const P& params, NS::UInteger index) {
  enc->setBytes(&params, sizeof(P), index);
}

// Index into Pipelines::embed / matmul; ExecutionPlan only admits these four matrix dtypes.
size_t weight_kind(format::SdxDtype d) {
  switch (d) {
    case format::SdxDtype::kQ8_0:
      return 1;
    case format::SdxDtype::kQ4K:
      return 2;
    case format::SdxDtype::kQ6K:
      return 3;
    default:
      return 0;  // f16
  }
}

// Binds a weight matrix of `elements` weights: plane 0 (or the f16 data) at buffer(1), further
// planes of a quantized dtype at buffer(4), (5), (6) — the convention of every embed / matmul
// kernel.
void bind_weight(MTL::ComputeCommandEncoder* enc, MTL::Buffer* weights, const WeightRef& w,
                 uint64_t elements) {
  enc->setBuffer(weights, w.offset, 1);
  const auto planes = format::planes_of(w.dtype);
  for (uint32_t i = 1; i < planes.count; ++i) {
    enc->setBuffer(weights, w.offset + format::plane_offset(w.dtype, elements, i), 3 + i);
  }
}

}  // namespace

Result<std::unique_ptr<GpuForward>> GpuForward::create(MetalDevice& gpu,
                                                       const runtime::ExecutionPlan& plan,
                                                       MTL::Buffer* weights) {
  std::unique_ptr<GpuForward> fwd(new GpuForward(gpu, plan, weights));
  const std::pair<const char*, MTL::ComputePipelineState**> wanted[] = {
      {"k_embed_f16", &fwd->pso_.embed[0]},
      {"k_embed_q8_0", &fwd->pso_.embed[1]},
      {"k_embed_q4_k", &fwd->pso_.embed[2]},
      {"k_embed_q6_k", &fwd->pso_.embed[3]},
      {"k_rmsnorm", &fwd->pso_.rmsnorm},
      {"k_matmul_f16", &fwd->pso_.matmul[0]},
      {"k_matmul_q8_0", &fwd->pso_.matmul[1]},
      {"k_matmul_q4_k", &fwd->pso_.matmul[2]},
      {"k_matmul_q6_k", &fwd->pso_.matmul[3]},
      {"k_add_bias_f32", &fwd->pso_.bias},
      {"k_rope", &fwd->pso_.rope},
      {"k_kv_store", &fwd->pso_.kv_store},
      {"k_attention", &fwd->pso_.attention},
      {"k_add_inplace_f32", &fwd->pso_.add},
      {"k_swiglu_f32", &fwd->pso_.swiglu}};
  for (const auto& [name, slot] : wanted) {
    auto pso = gpu.pipeline(name);
    if (!pso.is_ok()) {
      return pso.status();
    }
    *slot = pso.value();
  }
  for (const auto& layer : plan.layers) {
    const auto rd = layer.blocks.gqa.rotary_dim;
    if (fwd->rotary_dim_ != 0 && rd != fwd->rotary_dim_) {
      return Status(Code::kUnsupported, "per-layer rotary_dim differences are not supported yet");
    }
    fwd->rotary_dim_ = rd;
  }
  return fwd;
}

std::vector<float> GpuForward::rope_inv_freq() const {
  std::vector<float> inv(rotary_dim_ / 2);
  const auto theta = static_cast<float>(plan_.arch.rope.theta);
  for (uint32_t i = 0; i < inv.size(); ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(rotary_dim_);
    inv[i] = 1.0F / std::pow(theta, e);
  }
  return inv;
}

Status GpuForward::run(const GpuState& s, uint32_t rows, uint32_t pos0, bool all_logits,
                       ForwardTap* tap, double* gpu_seconds) const {
  if (rows == 0 || rows > s.max_rows || (all_logits && rows > s.max_logit_rows) ||
      pos0 + rows > s.max_ctx) {
    return {Code::kInternal, "GpuForward::run: rows/positions exceed the StatePool"};
  }
  AutoreleaseScope pool;
  const auto& a = plan_.arch;
  const uint32_t H = a.hidden;
  const MTL::Size tg_matmul(SDX_MATMUL_ROWS_PER_TG * 32, 1, 1);
  const MTL::Size tg_norm(SDX_NORM_THREADS, 1, 1);
  constexpr NS::UInteger kF32 = sizeof(float);

  Pass pass(gpu_.queue());
  auto* enc = pass.enc();

  // y[n_rows, n] = x[n_rows, k] . W^T; one dispatch per row part of W, each writing its own
  // output columns (y row stride n).
  auto matmul = [&](MTL::Buffer* x, NS::UInteger x_off, const runtime::MatrixRef& w, MTL::Buffer* y,
                    uint32_t n_rows, uint32_t n, uint32_t k) {
    enc->setBuffer(x, x_off, 0);
    for (const auto& part : w.parts) {
      const SdxMatmulParams p{n_rows, part.rows, k, k, n};
      bind_weight(enc, weights_, part.w, static_cast<uint64_t>(part.rows) * k);
      enc->setBuffer(y, static_cast<NS::UInteger>(part.row0) * kF32, 2);
      bytes(enc, p, 3);
      groups(enc, pso_.matmul[weight_kind(part.w.dtype)],
             MTL::Size(ceil_div(part.rows, SDX_MATMUL_ROWS_PER_TG),
                       ceil_div(n_rows, SDX_MATMUL_TOKENS), 1),
             tg_matmul);
    }
  };
  auto rmsnorm = [&](MTL::Buffer* x, NS::UInteger x_off, MTL::Buffer* y, NS::UInteger y_off,
                     const WeightRef& w, uint32_t n_rows, uint32_t width, uint32_t per_group,
                     uint32_t group_stride, uint32_t row_stride) {
    const SdxRmsNormParams p{n_rows,     width,      per_group,    group_stride,
                             row_stride, a.norm.eps, a.norm.offset};
    enc->setBuffer(x, x_off, 0);
    enc->setBuffer(weights_, w.offset, 1);
    enc->setBuffer(y, y_off, 2);
    bytes(enc, p, 3);
    groups(enc, pso_.rmsnorm, MTL::Size(n_rows, 1, 1), tg_norm);
  };
  auto add = [&](MTL::Buffer* x, MTL::Buffer* y, uint32_t n) {
    const SdxAddParams p{n};
    enc->setBuffer(x, 0, 0);
    enc->setBuffer(y, 0, 1);
    bytes(enc, p, 2);
    threads(enc, pso_.add, MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
  };
  auto emit = [&](const std::string& name, MTL::Buffer* buf, NS::UInteger off, uint32_t n_rows,
                  uint32_t width) -> Status {
    if (auto st = pass.finish(gpu_seconds); !st.is_ok()) {
      return st;
    }
    const auto* base = static_cast<const uint8_t*>(buf->contents()) + off;
    tap->on_tensor(name, reinterpret_cast<const float*>(base), n_rows, width);
    pass.begin();
    enc = pass.enc();
    return Status::ok();
  };

  // Embedding.
  {
    const SdxEmbedParams p{rows, H};
    const auto& e = plan_.tok_embd;
    enc->setBuffer(s.tokens, 0, 0);
    bind_weight(enc, weights_, e, static_cast<uint64_t>(a.vocab_size) * H);
    enc->setBuffer(s.x, 0, 2);
    bytes(enc, p, 3);
    threads(enc, pso_.embed[weight_kind(e.dtype)], MTL::Size(H, rows, 1),
            MTL::Size(std::min(H, 256U), 1, 1));
  }
  if (tap != nullptr) {
    if (auto st = emit("embd", s.x, 0, rows, H); !st.is_ok()) {
      return st;
    }
  }

  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    const auto& L = plan_.layers[li];
    const auto& g = L.blocks.gqa;
    const uint32_t qkv_w = g.qkv_width();
    const uint32_t q_w = g.q_width();
    const uint32_t kv_w = g.kv_width();
    const uint32_t inter = L.blocks.swiglu.intermediate;
    const uint64_t kv_off = (*s.kv_offsets)[li];

    // --- mixer: gqa ---
    rmsnorm(s.x, 0, s.xn, 0, L.attn_norm, rows, H, 1, H, 0);
    matmul(s.xn, 0, L.qkv, s.qkv, rows, qkv_w, H);
    if (g.bias) {
      const SdxBiasParams p{rows, qkv_w, qkv_w};
      enc->setBuffer(s.qkv, 0, 0);
      enc->setBuffer(weights_, L.qkv_bias.offset, 1);
      bytes(enc, p, 2);
      threads(enc, pso_.bias, MTL::Size(qkv_w, rows, 1), MTL::Size(256, 1, 1));
    }
    if (g.qk_norm) {
      rmsnorm(s.qkv, 0, s.qkv, 0, L.q_norm, rows * g.n_heads, g.head_dim, g.n_heads, qkv_w,
              g.head_dim);
      rmsnorm(s.qkv, q_w * kF32, s.qkv, q_w * kF32, L.k_norm, rows * g.n_kv_heads, g.head_dim,
              g.n_kv_heads, qkv_w, g.head_dim);
    }
    if (g.rotary_dim != 0) {
      const SdxRopeParams p{rows,
                            pos0,
                            g.n_heads + g.n_kv_heads,
                            g.head_dim,
                            g.rotary_dim,
                            qkv_w,
                            a.rope.kind == core::RopeKind::kNeox ? 1U : 0U};
      enc->setBuffer(s.qkv, 0, 0);
      enc->setBuffer(s.inv_freq, 0, 1);
      bytes(enc, p, 2);
      threads(enc, pso_.rope, MTL::Size(g.rotary_dim / 2, g.n_heads + g.n_kv_heads, rows),
              MTL::Size(std::min(g.rotary_dim / 2, 64U), 1, 1));
    }
    {
      const SdxKvStoreParams p{rows,      pos0,  g.n_kv_heads, g.head_dim,
                               s.max_ctx, qkv_w, q_w,          q_w + kv_w};
      enc->setBuffer(s.qkv, 0, 0);
      enc->setBuffer(s.k_cache, kv_off, 1);
      enc->setBuffer(s.v_cache, kv_off, 2);
      bytes(enc, p, 3);
      threads(enc, pso_.kv_store, MTL::Size(g.head_dim, g.n_kv_heads, rows),
              MTL::Size(std::min(g.head_dim, 128U), 1, 1));
    }
    {
      const SdxAttentionParams p{
          rows,         pos0,       g.n_heads,
          g.n_kv_heads, g.head_dim, s.max_ctx,
          qkv_w,        q_w,        1.0F / std::sqrt(static_cast<float>(g.head_dim))};
      enc->setBuffer(s.qkv, 0, 0);
      enc->setBuffer(s.k_cache, kv_off, 1);
      enc->setBuffer(s.v_cache, kv_off, 2);
      enc->setBuffer(s.attn, 0, 3);
      bytes(enc, p, 4);
      groups(enc, pso_.attention, MTL::Size(g.n_heads, rows, 1), MTL::Size(32, 1, 1));
    }
    matmul(s.attn, 0, L.o, s.mix_out, rows, H, q_w);
    add(s.x, s.mix_out, rows * H);

    // --- ffn: dense_swiglu ---
    rmsnorm(s.x, 0, s.xn, 0, L.ffn_norm, rows, H, 1, H, 0);
    matmul(s.xn, 0, L.gate_up, s.gate_up, rows, 2 * inter, H);
    {
      const SdxSwigluParams p{rows, inter, 2 * inter, inter};
      enc->setBuffer(s.gate_up, 0, 0);
      enc->setBuffer(s.act, 0, 1);
      bytes(enc, p, 2);
      threads(enc, pso_.swiglu, MTL::Size(inter, rows, 1), MTL::Size(256, 1, 1));
    }
    matmul(s.act, 0, L.down, s.ffn_out, rows, H, inter);
    add(s.x, s.ffn_out, rows * H);

    if (tap != nullptr) {
      // The first emit() waits for the layer; the other two read already-finished buffers.
      const std::string prefix = "layers." + std::to_string(li) + ".";
      for (const auto& [name, buf] : {std::pair{"attn_out", s.mix_out},
                                      std::pair{"ffn_out", s.ffn_out}, std::pair{"out", s.x}}) {
        if (auto st = emit(prefix + name, buf, 0, rows, H); !st.is_ok()) {
          return st;
        }
      }
    }
  }

  // Output head: last row only, or every row for teacher-forced evaluation.
  const uint32_t out_rows = all_logits ? rows : 1;
  const NS::UInteger x_off = all_logits ? 0 : static_cast<NS::UInteger>(rows - 1) * H * kF32;
  MTL::Buffer* head_in = s.x;
  NS::UInteger head_off = x_off;
  if (a.final_norm) {
    rmsnorm(s.x, x_off, s.xn, 0, plan_.output_norm, out_rows, H, 1, H, 0);
    head_in = s.xn;
    head_off = 0;
    if (tap != nullptr) {
      if (auto st = emit("output_norm", s.xn, 0, out_rows, H); !st.is_ok()) {
        return st;
      }
    }
  }
  matmul(head_in, head_off, plan_.lm_head, s.logits, out_rows, a.vocab_size, H);
  return pass.finish(gpu_seconds);
}

}  // namespace sydrix::backends::metal
