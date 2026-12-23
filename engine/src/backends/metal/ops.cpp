#include "backends/metal/ops.hpp"

#include <algorithm>
#include <cmath>

#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kSimdWidth = 32;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

void set(MTL::ComputeCommandEncoder* enc, BufView v, NS::UInteger index) {
  enc->setBuffer(v.buf, v.offset, index);
}

template <typename P>
void set_params(MTL::ComputeCommandEncoder* enc, const P& params, NS::UInteger index) {
  enc->setBytes(&params, sizeof(P), index);
}

// Threadgroup of k_rmsnorm: one thread per float4 of the row, in whole simdgroups.
MTL::Size norm_group(uint32_t width) {
  const uint32_t threads = ceil_div(width / 4, kSimdWidth) * kSimdWidth;
  return {std::min<uint32_t>(threads, SDX_NORM_THREADS), 1, 1};
}

}  // namespace

MTL::Size MetalOps::line(uint32_t width) const {
  return {std::min(width, profile_.elementwise_threads), 1, 1};
}

// Plane 0 (or the f16 data) at buffer(1), further planes of a quantized dtype at buffer(4), (5),
// (6) — the convention of every embed / matmul kernel.
void MetalOps::bind_weight(MTL::ComputeCommandEncoder* e, const format::WeightRef& w,
                           uint64_t elements, uint64_t first) {
  const auto planes = format::planes_of(w.dtype);
  if (planes.count == 0) {
    e->setBuffer(weights_, w.offset + first * format::traits(w.dtype).elem_bytes, 1);
    return;
  }
  for (uint32_t i = 0; i < planes.count; ++i) {
    const uint64_t skipped = first / planes.group * planes.bytes[i];
    e->setBuffer(weights_, w.offset + format::plane_offset(w.dtype, elements, i) + skipped,
                 i == 0 ? 1 : 3 + i);
  }
}

void MetalOps::embed(BufView tokens, const format::WeightRef& table, uint32_t vocab, BufView y,
                     uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("embed");
  set(e, tokens, 0);
  bind_weight(e, table, static_cast<uint64_t>(vocab) * width);
  set(e, y, 2);
  set_params(e, SdxEmbedParams{rows, width}, 3);
  e->setComputePipelineState(k_.embed[format::index_of(table.dtype)]);
  const uint32_t threads = ceil_div(width, 16);  // each thread writes 16 values
  e->dispatchThreads(MTL::Size(threads, rows, 1), line(threads));
}

// Every row part of W writes its own output columns.
void MetalOps::matmul(BufView x, const format::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
                      uint32_t k) {
  for (const auto& part : w.parts) {
    const auto& kernels = part.shape < k_.shaped.size()
                              ? k_.shaped[part.shape]
                              : k_.generic[format::index_of(part.w.dtype)];
    const bool tiled = rows != 1 && rows >= kernels.gemm_min_rows;
    const auto& kernel = tiled ? kernels.gemm : kernels.gemv;
    const uint32_t passes = tiled ? 1 : rows;  // a GEMV reads the weights once per input row
    const bool sliced = part.stored_rows != 0;
    const uint64_t stored_rows = sliced ? part.stored_rows : part.rows;
    const uint32_t stored_cols = sliced ? part.stored_cols : k;
    const uint64_t read_bytes =
        part.w.bytes * part.rows * k / (stored_rows * std::max(stored_cols, 1U));
    auto* e = stream_.begin(kernel.name.c_str(), passes * read_bytes, 2ULL * rows * part.rows * k);
    e->setComputePipelineState(kernel.pso);
    bind_weight(e, part.w, stored_rows * stored_cols,
                static_cast<uint64_t>(part.first_row) * stored_cols);
    set_params(e, SdxMatmulParams{rows, part.rows, k, k, n, stored_cols}, 3);
    if (kernel.threadgroup_bytes != 0) {
      e->setThreadgroupMemoryLength(kernel.threadgroup_bytes, 0);
    }
    const uint32_t token_tiles = tiled ? ceil_div(rows, SDX_GEMM_TOKENS) : 1;
    const uint32_t row_tiles = ceil_div(part.rows, kernel.rows_per_tg);
    for (uint64_t t = 0; t < passes; ++t) {
      set(e, x.f32_at(t * k), 0);
      set(e, y.f32_at(t * n + part.row0), 2);
      e->dispatchThreadgroups(
          tiled ? MTL::Size(token_tiles, row_tiles, 1) : MTL::Size(row_tiles, 1, 1),
          MTL::Size(kernel.threads_per_tg, 1, 1));
    }
  }
}

void MetalOps::rmsnorm(BufView x, BufView y, const format::WeightRef& w, NormSpec norm,
                       uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("rmsnorm");
  set(e, x, 0);
  e->setBuffer(weights_, w.offset, 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  e->setComputePipelineState(k_.rmsnorm);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_rmsnorm(BufView x, BufView delta, BufView y, const format::WeightRef& w,
                           NormSpec norm, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("add_rmsnorm");
  set(e, x, 0);
  e->setBuffer(weights_, w.offset, 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  set(e, delta, 4);
  e->setComputePipelineState(k_.add_rmsnorm);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_bias(BufView x, const format::WeightRef& b, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("add_bias");
  set(e, x, 0);
  e->setBuffer(weights_, b.offset, 1);
  set_params(e, SdxBiasParams{rows, width, width}, 2);
  e->setComputePipelineState(k_.bias);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::qk_prep(BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                       BufView inv_freq, const KvView& kv, uint32_t rows, uint32_t pos0) {
  auto* e = stream_.begin("qk_prep");
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  e->setBuffer(weights_, spec.q_norm.offset, 1);
  e->setBuffer(weights_, spec.k_norm.offset, 2);
  set(e, inv_freq, 3);
  set(e, kv.k, 4);
  set(e, kv.v, 5);
  const SdxQkPrepParams p{rows,
                          pos0,
                          h.n_heads,
                          h.n_kv_heads,
                          h.head_dim,
                          spec.rotary_dim,
                          spec.neox ? 1U : 0U,
                          spec.q_norm.present ? 1U : 0U,
                          kv.max_ctx,
                          h.qkv_width(),
                          spec.norm.eps,
                          spec.norm.offset};
  set_params(e, p, 6);
  e->setComputePipelineState(k_.qk_prep);
  e->dispatchThreadgroups(MTL::Size(h.n_heads + h.n_kv_heads, rows, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                         uint32_t rows, uint32_t pos0) {
  const bool few = rows <= profile_.attention_decode_max_rows;
  // The matrix kernel reads keys in groups of 8, which must not run past the cache.
  const bool many = !few && rows >= profile_.attention_prefill_min_rows &&
                    h.head_dim == SDX_ATTN_MMA_HEAD_DIM &&
                    ceil_div(pos0 + rows, 8) * 8 <= kv.max_ctx;
  auto* e =
      stream_.begin(few ? "k_attention_decode" : (many ? "k_attention_prefill" : "k_attention"),
                    2ULL * h.kv_width() * sizeof(uint16_t) * (pos0 + rows));
  set(e, qkv, 0);
  set(e, kv.k, 1);
  set(e, kv.v, 2);
  set(e, out, 3);
  const SdxAttentionParams p{rows,
                             pos0,
                             h.n_heads,
                             h.n_kv_heads,
                             h.head_dim,
                             kv.max_ctx,
                             h.qkv_width(),
                             h.q_width(),
                             1.0F / std::sqrt(static_cast<float>(h.head_dim)),
                             0};
  set_params(e, p, 4);
  if (few) {
    auto* pso = k_.attention_decode[h.shape];
    e->setComputePipelineState(pso);
    const auto pso_sgs = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
    const uint32_t wanted = std::max(profile_.attention_decode_min_sgs,
                                     ceil_div(pos0 + rows, profile_.attention_decode_keys_per_sg));
    const uint32_t sgs = std::min({wanted, profile_.attention_decode_max_sgs, pso_sgs,
                                   uint32_t{SDX_ATTN_MERGE_FLOATS} / h.head_dim});
    e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(sgs * kSimdWidth, 1, 1));
    return;
  }
  if (many) {
    e->setComputePipelineState(k_.attention_prefill);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, ceil_div(rows, SDX_ATTN_MMA_ROWS), 1),
                            MTL::Size(SDX_ATTN_MMA_THREADS, 1, 1));
    return;
  }
  e->setComputePipelineState(k_.attention);
  // One simdgroup per (head, query token).
  e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("swiglu");
  set(e, gate_up, 0);
  set(e, out, 1);
  set_params(e, SdxSwigluParams{rows, width, 2 * width, width}, 2);
  e->setComputePipelineState(k_.swiglu);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::sample(BufView logits, BufView scratch, BufView out_token,
                      const SdxSampleParams& params) {
  auto* e = stream_.begin("sample_topk");
  set(e, logits, 0);
  set(e, scratch, 1);
  set_params(e, params, 2);
  e->setComputePipelineState(k_.sample_topk);
  e->dispatchThreadgroups(MTL::Size(SDX_SAMPLE_GROUPS, 1, 1), MTL::Size(SDX_SAMPLE_THREADS, 1, 1));
  e = stream_.begin("sample_merge");
  set(e, scratch, 0);
  set(e, out_token, 1);
  set_params(e, params, 2);
  e->setComputePipelineState(k_.sample_merge);
  e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(SDX_SAMPLE_THREADS, 1, 1));
}

void MetalOps::add(BufView x, BufView y, uint32_t n) {
  auto* e = stream_.begin("add");
  set(e, x, 0);
  set(e, y, 1);
  set_params(e, SdxAddParams{n}, 2);
  e->setComputePipelineState(k_.add);
  e->dispatchThreads(MTL::Size(n, 1, 1), line(n));
}

void MetalOps::channel_rows(MTL::ComputePipelineState* pso, const char* name, BufView x, BufView y,
                            uint32_t tokens, uint32_t channels, uint32_t stride) {
  auto* e = stream_.begin(name);
  set(e, x, 0);
  set(e, y, 1);
  set_params(e, SdxChannelRowsParams{channels, stride}, 2);
  e->setComputePipelineState(pso);
  e->dispatchThreads(MTL::Size(tokens, channels, 1),
                     MTL::Size(SDX_CHANNEL_ROWS_SIDE, SDX_CHANNEL_ROWS_SIDE, 1));
}

void MetalOps::to_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                               uint32_t stride) {
  channel_rows(k_.to_channel_rows, "to_channel_rows", x, y, tokens, channels, stride);
}

void MetalOps::from_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                                 uint32_t stride) {
  channel_rows(k_.from_channel_rows, "from_channel_rows", x, y, tokens, channels, stride);
}

void MetalOps::add_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                                uint32_t stride) {
  channel_rows(k_.add_channel_rows, "add_channel_rows", x, y, tokens, channels, stride);
}

}  // namespace sydrix::backends::metal
