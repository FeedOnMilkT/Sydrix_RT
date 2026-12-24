#include "backends/metal/ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>

#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kSimdWidth = 32;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// The one tile shape for a dense product. A second dispatch for the last rows costs more than it
// saves; a tile of 64 tokens costs 1.86 of 32 (M2 Pro), so an odd number of 32 rarely pays for it.
uint32_t dense_tile_shape(uint32_t rows) {
  const uint32_t large = ceil_div(rows, SDX_GEMM_TOKENS(0));
  return rows > SDX_GEMM_TOKENS(0) && 186 * large < 100 * ceil_div(rows, SDX_GEMM_TOKENS(1)) ? 0
                                                                                             : 1;
}

void set(MTL::ComputeCommandEncoder* enc, BufView v, NS::UInteger index) {
  enc->setBuffer(v.buf, v.offset, index);
}

template <typename P>
void set_params(MTL::ComputeCommandEncoder* enc, const P& params, NS::UInteger index) {
  enc->setBytes(&params, sizeof(P), index);
}

SdxMoeParams moe_params(const MoeSpec& s, uint32_t rows) {
  SdxMoeParams p{rows, s.n_experts, s.top_k,       s.hidden, s.inter, s.norm_topk ? 1U : 0U,
                 {},   s.picks,     s.pick_tokens, s.head};
  std::ranges::copy(s.absent, p.absent);
  return p;
}

SdxMoePickParams pick_params(const MoeSpec& s, const ExpertRows& y, uint32_t rows) {
  return {rows, s.top_k, s.hidden, y.experts, y.first_pick, s.pick_tokens, y.stride, y.shrink};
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

const MatmulKernel& MetalOps::few_rows(const MatmulKernels& kernels, uint32_t rows) const {
  return half_inputs_ ? kernels.gemv_half[rows - 1] : kernels.gemv;
}

// Every row part of W writes its own output columns.
void MetalOps::matmul(BufView x, const format::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
                      uint32_t k) {
  for (const auto& part : w.parts) {
    const auto& kernels = part.shape < k_.shaped.size()
                              ? k_.shaped[part.shape]
                              : k_.generic[format::index_of(part.w.dtype)];
    const bool tiled = !half_inputs_ && rows != 1 && rows >= kernels.gemm_min_rows;
    // A GEMV reads the weights once per input row, or once for two.
    const uint32_t passes = tiled || half_inputs_ ? 1 : rows;
    const bool sliced = part.stored_rows != 0;
    const uint64_t stored_rows = sliced ? part.stored_rows : part.rows;
    const uint32_t stored_cols = sliced ? part.stored_cols : k;
    const uint64_t read_bytes =
        part.w.bytes * part.rows * k / (stored_rows * std::max(stored_cols, 1U));
    const auto& single = few_rows(kernels, tiled ? 1 : rows);
    auto* e = stream_.begin(tiled ? kernels.gemm[0].name.c_str() : single.name.c_str(),
                            passes * read_bytes, 2ULL * rows * part.rows * k);
    bind_weight(e, part.w, stored_rows * stored_cols,
                static_cast<uint64_t>(part.first_row) * stored_cols);
    set_params(e, SdxMatmulParams{rows, part.rows, k, k, n, stored_cols}, 3);
    const auto dispatch = [&](const MatmulKernel& kernel, uint64_t first, MTL::Size grid) {
      set(e, x.f32_at(first * k), 0);
      set(e, y.f32_at(first * n + part.row0), 2);
      e->dispatchThreadgroups(grid, MTL::Size(kernel.threads_per_tg, 1, 1));
    };
    if (!tiled) {
      e->setComputePipelineState(single.pso);
      for (uint64_t t = 0; t < passes; ++t) {
        dispatch(single, t, MTL::Size(ceil_div(part.rows, single.rows_per_tg), 1, 1));
      }
      continue;
    }
    const uint32_t shape = dense_tile_shape(rows);
    const auto& kernel = kernels.gemm[shape];
    e->setComputePipelineState(kernel.pso);
    e->setThreadgroupMemoryLength(kernel.threadgroup_bytes, 0);
    dispatch(kernel, 0,
             MTL::Size(ceil_div(rows, SDX_GEMM_TOKENS(shape)),
                       ceil_div(part.rows, kernel.rows_per_tg), 1));
  }
}

void MetalOps::rmsnorm(BufView x, BufView y, const format::WeightRef& w, NormSpec norm,
                       uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("rmsnorm");
  set(e, x, 0);
  e->setBuffer(weights_, w.offset, 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  e->setComputePipelineState(k_.rmsnorm.get(half_inputs_));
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
  e->setComputePipelineState(k_.add_rmsnorm.get(half_inputs_));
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
                          kv.capacity,
                          h.qkv_width(),
                          spec.norm.eps,
                          spec.norm.offset};
  set_params(e, p, 6);
  e->setComputePipelineState(k_.qk_prep);
  e->dispatchThreadgroups(MTL::Size(h.n_heads + h.n_kv_heads, rows, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

uint32_t MetalOps::attention_decode_sgs(uint32_t keys, uint32_t most) const {
  const uint32_t wanted = std::max(profile_.attention_decode_min_sgs,
                                   ceil_div(keys, profile_.attention_decode_keys_per_sg));
  return std::min({wanted, profile_.attention_decode_max_sgs, most});
}

const SdxRotation& MetalOps::rotation(BufView inv_freq, uint32_t pos) {
  for (const auto& r : rotations_) {
    if (r.buf == inv_freq.buf && r.offset == inv_freq.offset && r.pos == pos) {
      return r.values;
    }
  }
  auto& r = rotations_[next_rotation_++ % rotations_.size()];
  r.buf = inv_freq.buf;
  r.offset = inv_freq.offset;
  r.pos = pos;
  const auto* f = reinterpret_cast<const float*>(
      static_cast<const std::byte*>(inv_freq.buf->contents()) + inv_freq.offset);
  for (uint32_t i = 0; i < SDX_ATTN_TOKEN_HEAD_DIM / 2; ++i) {
    const float angle = static_cast<float>(pos) * f[i];
    r.values.cosines[i] = std::cos(angle);
    r.values.sines[i] = std::sin(angle);
  }
  return r.values;
}

bool MetalOps::attention_token(BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                               BufView inv_freq, const KvView& kv, BufView out, uint32_t pos,
                               float scale, uint32_t window) {
  auto* pso = half_inputs_ ? k_.attention_token[h.shape] : nullptr;
  if (pso == nullptr || (spec.rotary_dim != 0 && spec.rotary_dim != h.head_dim)) {
    return false;
  }
  const uint32_t keys = std::min(pos + 1, window);
  auto* e = stream_.begin("k_attention_token", 2ULL * h.kv_width() * sizeof(uint16_t) * keys,
                          4ULL * h.n_heads * h.head_dim * keys);
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  e->setBuffer(weights_, spec.q_norm.offset, 1);
  e->setBuffer(weights_, spec.k_norm.offset, 2);
  set_params(e, spec.rotary_dim != 0 ? rotation(inv_freq, pos) : SdxRotation{}, 3);
  set(e, kv.k, 4);
  set(e, kv.v, 5);
  set(e, out, 6);
  set_params(e,
             SdxAttentionTokenParams{pos, kv.capacity, window, spec.rotary_dim != 0 ? 1U : 0U,
                                     spec.neox ? 1U : 0U, spec.q_norm.present ? 1U : 0U,
                                     spec.norm.eps, spec.norm.offset, scale},
             7);
  e->setComputePipelineState(pso);
  const auto pso_sgs = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
  const uint32_t sgs = attention_decode_sgs(keys, std::min(pso_sgs, uint32_t{SDX_ATTN_TOKEN_SGS}));
  e->dispatchThreadgroups(
      MTL::Size(h.n_heads / SDX_ATTN_TOKEN_SHARE(h.n_heads, h.n_kv_heads), 1, 1),
      MTL::Size(sgs * kSimdWidth, 1, 1));
  return true;
}

void MetalOps::attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                         uint32_t rows, uint32_t pos0, float scale, uint32_t window) {
  const bool few = half_inputs_ || rows <= profile_.attention_decode_max_rows;
  // The matrix kernel reads keys in groups of 8, which must not run past the cache, and those of a
  // ring in blocks of 32.
  const bool whole_groups =
      kv.capacity % SDX_ATTN_MMA_KEY_BLOCK == 0 || ceil_div(pos0 + rows, 8) * 8 <= kv.capacity;
  const bool many = !few && rows >= profile_.attention_prefill_min_rows &&
                    h.head_dim == SDX_ATTN_MMA_HEAD_DIM && whole_groups;
  // Keys that all queries together attend: the query at position t has min(t + 1, window). Each
  // costs q.k and p.v, 2 * head_dim flops per head.
  const uint64_t growing = std::min<uint64_t>(rows, window - std::min(window, pos0));
  const uint64_t keys =
      growing * pos0 + growing * (growing + 1) / 2 + (rows - growing) * uint64_t{window};
  auto* e =
      stream_.begin(few ? "k_attention_decode" : (many ? "k_attention_prefill" : "k_attention"),
                    2ULL * h.kv_width() * sizeof(uint16_t) *
                        std::min<uint64_t>(pos0 + rows, uint64_t{window} + rows - 1),
                    4ULL * h.n_heads * h.head_dim * keys);
  set(e, qkv, 0);
  set(e, kv.k, 1);
  set(e, kv.v, 2);
  set(e, out, 3);
  const SdxAttentionParams p{rows,        pos0,          h.n_heads,   h.n_kv_heads, h.head_dim,
                             kv.capacity, h.qkv_width(), h.q_width(), scale,        window};
  set_params(e, p, 4);
  if (few) {
    auto* pso = k_.attention_decode[h.shape].get(half_inputs_);
    e->setComputePipelineState(pso);
    const auto pso_sgs = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
    const uint32_t sgs =
        attention_decode_sgs(std::min(pos0 + rows, window),
                             std::min(pso_sgs, uint32_t{SDX_ATTN_MERGE_FLOATS} / h.head_dim));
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
  e->setComputePipelineState(k_.swiglu.get(half_inputs_));
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::moe_route(BufView x, const format::WeightRef& router, const MoeRouting& r,
                         const MoeSpec& spec, uint32_t rows) {
  // Many tokens fill the GPU by themselves.
  const uint32_t sgs = half_inputs_ ? SDX_MOE_ROUTE_SGS : 1;
  auto* e = stream_.begin("moe_logits", router.bytes, 2ULL * rows * spec.n_experts * spec.hidden);
  set(e, x, 0);
  e->setBuffer(weights_, router.offset, 1);
  set(e, r.logits, 2);
  set_params(e, moe_params(spec, rows), 3);
  e->setComputePipelineState(k_.moe_logits.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(ceil_div(spec.n_experts, SDX_MOE_ROUTE_EXPERTS), rows, 1),
                          MTL::Size(sgs * kSimdWidth, 1, 1));
  e = stream_.begin("moe_topk");
  set(e, r.logits, 0);
  set(e, r.experts, 1);
  set(e, r.probs, 2);
  set_params(e, moe_params(spec, rows), 3);
  e->setComputePipelineState(k_.moe_topk);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

bool MetalOps::moe_sorts(const format::MatrixPart& gate_up, const MoeSpec& spec,
                         uint32_t rows) const {
  // A tile costs as much as gemm_min_rows single rows, and nearly every expert needs one.
  return !half_inputs_ &&
         rows * spec.top_k >= spec.n_experts * k_.shaped[gate_up.shape].gemm_min_rows;
}

MTL::ComputeCommandEncoder* MetalOps::begin_experts(const MatmulKernel& kernel, uint32_t reads,
                                                    const format::MatrixPart& w, BufView x,
                                                    BufView y, const MoeSpec& spec, uint32_t rows) {
  // The host does not know how many tokens the absent experts have; counted as an average share.
  uint32_t present = spec.n_experts;
  for (const uint32_t bits : spec.absent) {
    present -= std::popcount(bits);
  }
  auto* e =
      stream_.begin(kernel.name.c_str(), std::min(reads, present) * (w.w.bytes / spec.n_experts),
                    2ULL * rows * spec.top_k * w.rows * w.stored_cols * present / spec.n_experts);
  set(e, x, 0);
  bind_weight(e, w.w, static_cast<uint64_t>(w.stored_rows) * w.stored_cols);
  set(e, y, 2);
  set_params(e, SdxMatmulParams{rows, w.rows, w.stored_cols, w.stored_cols, w.rows, w.stored_cols},
             3);
  return e;
}

void MetalOps::moe_gemv(format::MatrixUse use, const format::MatrixPart& w, BufView x, BufView y,
                        const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  const auto& kernel = few_rows(k_.shaped[w.shape], rows);
  const uint32_t entries = rows * spec.top_k;
  auto* e = begin_experts(kernel, entries, w, x, y, spec, rows);
  e->setComputePipelineState(kernel.pso);
  set(e, r.experts, 7);
  set(e, r.probs, 8);
  set_params(e, spec.top_k, 9);
  // `down` of two tokens is one job per output row.
  const uint32_t jobs =
      use == format::MatrixUse::kExpertGateUp ? entries : (half_inputs_ ? 1 : rows);
  e->dispatchThreadgroups(MTL::Size(ceil_div(w.rows, kernel.rows_per_tg), jobs, 1),
                          MTL::Size(kernel.threads_per_tg, 1, 1));
}

void MetalOps::moe_gemm(uint32_t grids, const format::MatrixPart& w, BufView x, BufView y,
                        const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  const auto& kernels = k_.shaped[w.shape].gemm;
  const uint32_t entries = rows * spec.top_k;
  auto* e = begin_experts(kernels[0], std::min(entries, spec.n_experts), w, x, y, spec, rows);
  if (grids != SDX_MOE_GRID_DOWN) {
    set(e, r.order, 7);
    set_params(e, spec.top_k, 9);
    set(e, r.probs, 11);
  }
  for (uint32_t shape = 0; shape < SDX_GEMM_SHAPES; ++shape) {
    e->setComputePipelineState(kernels[shape].pso);
    e->setThreadgroupMemoryLength(kernels[shape].threadgroup_bytes, 0);
    if (grids != SDX_MOE_GRID_DOWN) {
      set_params(e, grids == SDX_MOE_GRID_REST ? sdx_moe_head(w.rows, shape, spec.head) : 0U, 10);
    }
    set(e, r.tiles.bytes_at(sdx_moe_tiles_at(entries, spec.n_experts, shape) * sizeof(SdxMoeTile)),
        8);
    e->dispatchThreadgroups(
        r.grids.buf, r.grids.offset + (grids * SDX_GEMM_SHAPES + shape) * MoeRouting::kGridBytes,
        MTL::Size(kernels[shape].threads_per_tg, 1, 1));
  }
}

void MetalOps::moe_gate_up(BufView x, const format::MatrixPart& gate_up, const MoeRouting& r,
                           BufView act, const MoeSpec& spec, uint32_t rows) {
  moe_gemv(format::MatrixUse::kExpertGateUp, gate_up, x, act, r, spec, rows);
}

void MetalOps::moe_down(BufView act, const format::MatrixPart& down, const MoeRouting& r,
                        BufView out, const MoeSpec& spec, uint32_t rows) {
  moe_gemv(format::MatrixUse::kExpertDown, down, act, out, r, spec, rows);
}

void MetalOps::moe_sort(const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  auto* e = stream_.begin("moe_sort");
  set(e, r.experts, 0);
  set(e, r.order, 1);
  set(e, r.place, 2);
  set(e, r.tiles, 3);
  set(e, r.grids, 4);
  set_params(e, moe_params(spec, rows), 5);
  set(e, r.picked, 6);
  e->setComputePipelineState(k_.moe_sort);
  e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(spec.n_experts, 1, 1));
}

void MetalOps::moe_channel_rows(const MoeRouting& r, std::span<const uint32_t> experts, BufView y,
                                const MoeSpec& spec, uint32_t rows, uint32_t stride) {
  auto* e = stream_.begin("moe_channel_rows");
  set(e, r.experts, 0);
  set(e, r.probs, 1);
  set(e, y, 2);
  set_params(e, SdxMoeChannelRowsParams{spec.top_k, stride}, 3);
  e->setBytes(experts.data(), experts.size_bytes(), 4);
  e->setComputePipelineState(k_.moe_channel_rows);
  e->dispatchThreads(MTL::Size(rows, experts.size(), 1), line(rows));
}

void MetalOps::moe_gather(BufView x, const MoeRouting& r, const ExpertRows& y, const MoeSpec& spec,
                          uint32_t rows) {
  auto* e = stream_.begin("moe_gather");
  set(e, x, 0);
  set(e, y.rows, 1);
  set(e, r.order, 2);
  set(e, r.picked, 3);
  set_params(e, pick_params(spec, y, rows), 4);
  e->setComputePipelineState(k_.moe_gather);
  e->dispatchThreads(MTL::Size(spec.pick_tokens, spec.hidden, y.experts),
                     MTL::Size(SDX_CHANNEL_ROWS_SIDE, SDX_CHANNEL_ROWS_SIDE, 1));
}

void MetalOps::moe_add_picked(const ExpertRows& y, const MoeRouting& r, BufView out,
                              const MoeSpec& spec, uint32_t rows) {
  auto* e = stream_.begin("moe_add_picked");
  set(e, y.rows, 0);
  set(e, out, 1);
  set(e, r.place, 2);
  set(e, r.probs, 3);
  set_params(e, pick_params(spec, y, rows), 4);
  e->setComputePipelineState(k_.moe_add_picked);
  e->dispatchThreads(MTL::Size(spec.hidden / 4, rows, 1), line(spec.hidden / 4));
}

MTL::ComputeCommandEncoder* MetalOps::begin_unpack(const format::WeightRef& w, uint64_t bytes) {
  auto* e = stream_.begin("unpack", bytes);
  e->setComputePipelineState(k_.unpack[format::index_of(w.dtype)]);
  return e;
}

void MetalOps::unpack(const format::MatrixRef& w, uint32_t k, const Int8Rows& y) {
  for (const auto& part : w.parts) {
    const bool sliced = part.stored_rows != 0;
    const uint64_t stored_rows = sliced ? part.stored_rows : part.rows;
    const uint32_t stored_cols = sliced ? part.stored_cols : k;
    auto* e = begin_unpack(part.w, part.w.bytes * part.rows * k / (stored_rows * stored_cols));
    bind_weight(e, part.w, stored_rows * stored_cols,
                static_cast<uint64_t>(part.first_row) * stored_cols);
    set(e, y.rows, 2);
    set_params(e, SdxUnpackParams{part.rows, k, stored_cols, y.stride, part.row0, y.scale_stride},
               3);
    set_params(e, SdxMoeTile{0, 0, 1}, 7);
    set(e, y.scales, 8);
    e->dispatchThreadgroups(MTL::Size(part.rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
  }
}

void MetalOps::unpack_experts(const format::MatrixPart& w, BufView picked, uint32_t n,
                              const Int8Rows& y) {
  auto* e = begin_unpack(w.w, w.w.bytes * n * w.rows / w.stored_rows);
  bind_weight(e, w.w, static_cast<uint64_t>(w.stored_rows) * w.stored_cols);
  set(e, y.rows, 2);
  set_params(e, SdxUnpackParams{w.rows, w.stored_cols, w.stored_cols, y.stride, 0, y.scale_stride},
             3);
  set(e, picked, 7);
  set(e, y.scales, 8);
  e->dispatchThreadgroups(MTL::Size(w.rows, n, 1), MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::moe_ffn_sorted(BufView x, const format::MatrixPart& gate_up,
                              const format::MatrixPart& down, const MoeRouting& r, BufView act,
                              BufView results, BufView out, const MoeSpec& spec, uint32_t rows) {
  if (spec.head != 0) {
    moe_gemm(SDX_MOE_GRID_HEAD, gate_up, x, act, r, spec, rows);
    stream_.yield();
  }
  moe_gemm(SDX_MOE_GRID_REST, gate_up, x, act, r, spec, rows);
  moe_gemm(SDX_MOE_GRID_DOWN, down, act, results, r, spec, rows);
  auto* e = stream_.begin("moe_sum");
  set(e, results, 0);
  set(e, out, 1);
  set(e, r.place, 2);
  set_params(e, moe_params(spec, rows), 3);
  e->setComputePipelineState(k_.moe_sum);
  e->dispatchThreads(MTL::Size(spec.hidden / 4, rows, 1), line(spec.hidden / 4));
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
