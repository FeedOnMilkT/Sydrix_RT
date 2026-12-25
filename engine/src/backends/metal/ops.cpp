#include "backends/metal/ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"

namespace sydrix::backends::metal {

namespace {

// The one tile shape for a dense product. A second dispatch for the last rows costs more than it
// saves; a tile of 64 tokens costs 1.86 of 32 (M2 Pro), so an odd number of 32 rarely pays for it.
uint32_t dense_tile_shape(uint32_t rows) {
  const uint32_t large = ceil_div(rows, SDX_GEMM_TOKENS(0));
  return rows > SDX_GEMM_TOKENS(0) && 186 * large < 100 * ceil_div(rows, SDX_GEMM_TOKENS(1)) ? 0
                                                                                             : 1;
}

SdxMoeParams moe_params(const MoeSpec& s, uint32_t rows) {
  SdxMoeParams p{.rows = rows,
                 .n_experts = s.n_experts,
                 .top_k = s.top_k,
                 .hidden = s.hidden,
                 .inter = s.inter,
                 .norm_topk = s.norm_topk ? 1U : 0U,
                 .absent = {},
                 .picks = s.picks,
                 .pick_tokens = s.pick_tokens,
                 .head = s.head,
                 .n_shared = s.n_shared,
                 .sigmoid = s.sigmoid ? 1U : 0U,
                 .biased = 0,
                 .groups = s.groups,
                 .groups_used = s.groups_used,
                 .scale = s.scale};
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

// Every row part of W writes its own output columns, so the parts need not wait for each other.
void MetalOps::matmul(BufView x, const format::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
                      uint32_t k, Input input) {
  bool beside = false;
  for (const auto& part : w.parts) {
    const uint32_t stored_cols = part.stored_rows != 0 ? part.stored_cols : k;
    product(x, part, y.f32_at(part.row0), {rows, part.rows, k, k, n, stored_cols, 1, k}, input,
            beside);
    beside = true;
  }
}

void MetalOps::grouped_matmul(BufView x, const format::MatrixPart& w, const format::GroupedShape& g,
                              BufView y, uint32_t rows, Input input) {
  product(
      x, w, y,
      {rows, g.rows, g.cols, g.groups * g.in_part, g.groups * g.rows, g.cols, g.groups, g.in_part},
      input);
}

void MetalOps::product(BufView x, const format::MatrixPart& w, BufView y, const SdxMatmulParams& p,
                       Input input, bool beside) {
  const auto& kernels =
      w.shape < k_.shaped.size() ? k_.shaped[w.shape] : k_.generic[format::index_of(w.w.dtype)];
  const bool half = half_inputs_ && input == Input::kMatmul;
  const bool tiled = !half_inputs_ && p.rows != 1 && p.rows >= kernels.gemm_min_rows;
  // A GEMV reads the weights once per input row, or once for two.
  const uint32_t passes = tiled || half ? 1 : p.rows;
  const uint64_t stored_rows = w.stored_rows != 0 ? w.stored_rows : w.rows;
  const uint64_t used = uint64_t{p.groups} * p.n * p.k;
  const uint64_t read_bytes = w.w.bytes * used / (stored_rows * std::max(p.w_stride, 1U));
  const auto& single = half ? kernels.gemv_half[p.rows - 1] : kernels.gemv;
  auto* e = stream_.begin(tiled ? kernels.gemm[0].name.c_str() : single.name.c_str(),
                          passes * read_bytes, 2 * p.rows * used, beside);
  bind_weight(e, w.w, stored_rows * p.w_stride, uint64_t{w.first_row} * p.w_stride);
  set_params(e, p, 3);
  const auto dispatch = [&](const MatmulKernel& kernel, uint64_t first, MTL::Size grid) {
    set(e, x.f32_at(first * p.x_stride), 0);
    set(e, y.f32_at(first * p.y_stride), 2);
    e->dispatchThreadgroups(grid, MTL::Size(kernel.threads_per_tg, 1, 1));
  };
  if (!tiled) {
    e->setComputePipelineState(single.pso);
    for (uint64_t t = 0; t < passes; ++t) {
      dispatch(single, t, MTL::Size(ceil_div(p.n, single.rows_per_tg), p.groups, 1));
    }
    return;
  }
  const uint32_t shape = dense_tile_shape(p.rows);
  const auto& kernel = kernels.gemm[shape];
  e->setComputePipelineState(kernel.pso);
  e->setThreadgroupMemoryLength(kernel.threadgroup_bytes, 0);
  dispatch(kernel, 0,
           MTL::Size(ceil_div(p.rows, SDX_GEMM_TOKENS(shape)), ceil_div(p.n, kernel.rows_per_tg),
                     p.groups));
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
                          h.row_width(),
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

const SdxRotation& MetalOps::rotation(BufView inv_freq, uint32_t n, uint32_t pos) {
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
  for (uint32_t i = 0; i < n / 2; ++i) {
    const float angle = static_cast<float>(pos) * f[i];
    r.values.cosines[i] = std::cos(angle);
    r.values.sines[i] = std::sin(angle);
  }
  return r.values;
}

// Blocks of query heads that k_attention_token_matrix serves, those of all KV heads together.
static uint32_t query_blocks(const format::HeadShape& h) {
  return h.n_kv_heads * ceil_div(h.n_heads / h.n_kv_heads, SDX_ATTN_MATRIX_ROWS);
}

uint64_t MetalOps::attention_partial_bytes(const format::HeadShape& h) {
  return has_token_attention(h.head_dim)
             ? uint64_t{query_blocks(h)} * SDX_ATTN_MATRIX_ROWS * (SDX_ATTN_MATRIX_SCANNERS + 1) *
                   (h.head_dim + 4) * sizeof(float)
             : 0;
}

// The matrix kernels read keys in groups of 8, which must not run past the cache, and those of a
// ring in blocks of 32.
static bool in_whole_groups(const KvView& kv, uint32_t end) {
  return kv.capacity % SDX_ATTN_MMA_KEY_BLOCK == 0 || ceil_div(end, 8) * 8 <= kv.capacity;
}

bool MetalOps::attention_token(BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                               BufView inv_freq, const KvView& kv, BufView partials, BufView out,
                               uint32_t pos, float scale, uint32_t window) {
  const auto& kernels = k_.attention_token[h.shape];
  if (!half_inputs_ || kernels.direct == nullptr || spec.rotary_dim > SDX_ATTN_TOKEN_ROTARY ||
      (spec.rotary_dim != 0 && !std::has_single_bit(spec.rotary_dim))) {
    return false;
  }
  const uint32_t keys = std::min(pos + 1, window);
  const bool matrix = keys >= profile_.attention_matrix_min_keys && in_whole_groups(kv, pos);
  const uint32_t scanners =
      matrix ? std::clamp(ceil_div(profile_.attention_matrix_sgs, query_blocks(h)), 1U,
                          std::min(ceil_div(keys, SDX_ATTN_MMA_KEY_BLOCK),
                                   uint32_t{SDX_ATTN_MATRIX_SCANNERS}))
             : 0;
  auto* e = stream_.begin(matrix ? "k_attention_token_matrix" : "k_attention_token",
                          2ULL * h.kv_width() * sizeof(uint16_t) * keys,
                          4ULL * h.n_heads * h.head_dim * keys);
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  e->setBuffer(weights_, spec.q_norm.offset, 1);
  e->setBuffer(weights_, spec.k_norm.offset, 2);
  set_params(e, spec.rotary_dim != 0 ? rotation(inv_freq, spec.rotary_dim, pos) : SdxRotation{}, 3);
  set(e, kv.k, 4);
  set(e, kv.v, 5);
  set(e, matrix ? partials : out, 6);
  set_params(e,
             SdxAttentionTokenParams{pos, kv.capacity, window, spec.rotary_dim, spec.neox ? 1U : 0U,
                                     spec.q_norm.present ? 1U : 0U, spec.norm.eps, spec.norm.offset,
                                     scale, scanners},
             7);
  if (matrix) {
    e->setComputePipelineState(kernels.matrix);
    e->dispatchThreadgroups(MTL::Size(uint64_t{query_blocks(h)} * scanners, 1, 1),
                            MTL::Size(kSimdWidth, 1, 1));
    e = stream_.begin("k_attention_token_merge");
    set(e, partials, 0);
    set(e, out, 1);
    set_params(e, scanners, 2);
    e->setComputePipelineState(kernels.merge);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    return true;
  }
  const auto pso_sgs =
      static_cast<uint32_t>(kernels.direct->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
  const uint32_t sgs =
      attention_decode_sgs(keys, std::min(pso_sgs, uint32_t{SDX_ATTN_TOKEN_SGS(h.head_dim)}));
  e->setComputePipelineState(kernels.direct);
  e->dispatchThreadgroups(
      MTL::Size(h.n_heads / SDX_ATTN_TOKEN_SHARE(h.n_heads, h.n_kv_heads), 1, 1),
      MTL::Size(sgs * kSimdWidth, 1, 1));
  return true;
}

void MetalOps::attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                         uint32_t rows, uint32_t pos0, float scale, uint32_t window) {
  const bool few = half_inputs_ || rows <= profile_.attention_decode_max_rows;
  auto* prefill = k_.attention_prefill_for(h.head_dim);
  const bool many = !few && rows >= profile_.attention_prefill_min_rows && prefill != nullptr &&
                    in_whole_groups(kv, pos0 + rows);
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
                             kv.capacity, h.row_width(), h.q_width(), scale,        window};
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
    e->setComputePipelineState(prefill);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, ceil_div(rows, SDX_ATTN_MMA_ROWS(h.head_dim)), 1),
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

void MetalOps::relu2(BufView x, BufView out, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("relu2");
  set(e, x, 0);
  set(e, out, 1);
  e->setComputePipelineState(k_.relu2.get(half_inputs_));
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::sigmoid_gate(BufView x, BufView gate, uint32_t rows, uint32_t width,
                            uint32_t gate_stride) {
  auto* e = stream_.begin("sigmoid_gate");
  set(e, x, 0);
  set(e, gate, 1);
  set_params(e, SdxGateParams{width, gate_stride}, 2);
  e->setComputePipelineState(k_.sigmoid_gate.get(half_inputs_));
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::moe_route(BufView x, const format::WeightRef& router, const format::WeightRef& bias,
                         const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  // Many tokens fill the GPU by themselves.
  const uint32_t sgs = half_inputs_ ? SDX_MOE_ROUTE_SGS : 1;
  const uint32_t experts = spec.n_experts - spec.n_shared;
  auto params = moe_params(spec, rows);
  params.biased = bias.present ? 1U : 0U;
  auto* e = stream_.begin("moe_logits", router.bytes, 2ULL * rows * experts * spec.hidden);
  e->setBuffer(weights_, router.offset, 1);
  set_params(e, params, 3);
  const auto bind_from = [&](uint64_t token) {
    set(e, x.f32_at(token * spec.hidden), 0);
    set(e, r.logits.f32_at(token * experts), 2);
  };
  const bool tiled = !half_inputs_ && experts % SDX_MOE_TILE_EXPERTS == 0 && spec.hidden % 8 == 0;
  const uint32_t tiles = tiled ? rows / SDX_MOE_TILE_TOKENS : 0;
  if (tiles != 0) {
    bind_from(0);
    e->setComputePipelineState(k_.moe_logits_tiles);
    e->dispatchThreadgroups(MTL::Size(experts / SDX_MOE_TILE_EXPERTS, tiles, 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }
  if (const uint32_t done = tiles * SDX_MOE_TILE_TOKENS; done < rows) {
    bind_from(done);
    e->setComputePipelineState(k_.moe_logits.get(half_inputs_));
    e->dispatchThreadgroups(MTL::Size(ceil_div(experts, SDX_MOE_ROUTE_EXPERTS), rows - done, 1),
                            MTL::Size(sgs * kSimdWidth, 1, 1));
  }
  e = stream_.begin("moe_topk");
  set(e, r.logits, 0);
  set(e, r.experts, 1);
  set(e, r.probs, 2);
  set_params(e, params, 3);
  e->setBuffer(weights_, bias.offset, 4);  // absent: 0, bound but never read
  e->setComputePipelineState(k_.moe_topk);
  const uint32_t topk_sgs =
      half_inputs_ ? std::min(ceil_div(experts, kSimdWidth), kMoeTopkMaxSgs) : 1;
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(topk_sgs * kSimdWidth, 1, 1));
}

bool MetalOps::moe_sorts(uint32_t rows) const {
  return !half_inputs_ && rows >= profile_.moe_sort_min_rows;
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
  const uint32_t k = w.stored_cols;
  set_params(e, SdxMatmulParams{rows, w.rows, k, k, w.rows, k, 1, k}, 3);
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
                            uint32_t tokens, uint32_t channels, uint32_t stride,
                            uint32_t x_stride) {
  auto* e = stream_.begin(name);
  set(e, x, 0);
  set(e, y, 1);
  set_params(e, SdxChannelRowsParams{x_stride, stride}, 2);
  e->setComputePipelineState(pso);
  e->dispatchThreads(MTL::Size(tokens, channels, 1),
                     MTL::Size(SDX_CHANNEL_ROWS_SIDE, SDX_CHANNEL_ROWS_SIDE, 1));
}

void MetalOps::to_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                               uint32_t stride) {
  channel_rows(k_.to_channel_rows, "to_channel_rows", x, y, tokens, channels, stride, channels);
}

void MetalOps::from_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                                 uint32_t stride, uint32_t x_stride) {
  channel_rows(k_.from_channel_rows, "from_channel_rows", x, y, tokens, channels, stride, x_stride);
}

void MetalOps::add_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels,
                                uint32_t stride) {
  channel_rows(k_.add_channel_rows, "add_channel_rows", x, y, tokens, channels, stride, channels);
}

}  // namespace sydrix::backends::metal
