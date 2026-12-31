#include "backends/metal/ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>

#include "backends/metal/encode.hpp"
#include "common/sdx_params_moe.h"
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

// Threadgroup of k_rmsnorm: one thread per float4 of the row, in whole simdgroups.
MTL::Size norm_group(uint32_t width) {
  const uint32_t threads = ceil_div(width / 4, kSimdWidth) * kSimdWidth;
  return {std::min<uint32_t>(threads, SDX_NORM_THREADS), 1, 1};
}

}  // namespace

MTL::Size MetalOps::line(uint32_t width) const { return {std::min(width, k_.line_threads), 1, 1}; }

// Plane 0 (or the f16 data) at buffer(1), further planes of a quantized dtype at buffer(4), (5),
// (6) — the convention of every embed / matmul kernel.
void MetalOps::bind_weight(OpEncoder* e, const format::WeightRef& w, uint64_t elements,
                           uint64_t first) {
  const auto planes = format::planes_of(w.dtype);
  if (planes.count == 0) {
    set(e, weights_.at(w.offset + first * format::traits(w.dtype).elem_bytes), 1);
    return;
  }
  for (uint32_t i = 0; i < planes.count; ++i) {
    const uint64_t skipped = first / planes.group * planes.bytes[i];
    set(e, weights_.at(w.offset + format::plane_offset(w.dtype, elements, i) + skipped),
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

static_assert(MetalOps::kHalfInputRowsMax == MatmulKernels::kHalfTokens);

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
  const auto& kernels = matmul_kernels(w);
  const bool half = half_inputs_ && input == Input::kMatmul;
  // A tile of few tokens reads the weights once for all of them, whatever their number.
  const bool few = !half_inputs_ && kernels.gemm_few.pso != nullptr &&
                   p.rows >= kernels.few_min_rows && p.rows <= SDX_GEMM_FEW_TOKENS;
  const bool tiled = few || (!half_inputs_ && p.rows != 1 && p.rows >= kernels.gemm_min_rows);
  // A GEMV reads the weights once per input row, or once for two.
  const uint32_t passes = tiled || half ? 1 : p.rows;
  const uint64_t stored_rows = w.stored_rows != 0 ? w.stored_rows : w.rows;
  const uint64_t used = uint64_t{p.groups} * p.n * p.k;
  const uint64_t read_bytes = w.w.bytes * used / (stored_rows * std::max(p.w_stride, 1U));
  const auto& single = half ? kernels.gemv_half[p.rows - 1] : kernels.gemv;
  auto* e = stream_.begin(few ? kernels.gemm_few.name.c_str()
                              : (tiled ? kernels.gemm[0].name.c_str() : single.name.c_str()),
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
  if (few) {
    const auto& kernel = kernels.gemm_few;
    e->setComputePipelineState(kernel.pso);
    e->setThreadgroupMemoryLength(kernel.threadgroup_bytes, 0);
    dispatch(kernel, 0, MTL::Size(ceil_div(p.n, kernel.rows_per_tg), p.groups, 1));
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
  set(e, weights_.at(w.offset), 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  e->setComputePipelineState(k_.rmsnorm.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_rmsnorm(BufView x, BufView delta, BufView y, const format::WeightRef& w,
                           NormSpec norm, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("add_rmsnorm");
  set(e, x, 0);
  set(e, weights_.at(w.offset), 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  set(e, delta, 4);
  e->setComputePipelineState(k_.add_rmsnorm.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_bias(BufView x, const format::WeightRef& b, uint32_t rows, uint32_t width) {
  auto* e = stream_.begin("add_bias");
  set(e, x, 0);
  set(e, weights_.at(b.offset), 1);
  set_params(e, SdxBiasParams{rows, width, width}, 2);
  e->setComputePipelineState(k_.bias);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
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

OpEncoder* MetalOps::begin_unpack(const format::WeightRef& w, uint64_t bytes) {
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

}  // namespace sydrix::backends::metal
