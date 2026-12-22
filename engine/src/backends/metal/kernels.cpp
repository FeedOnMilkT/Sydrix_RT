#include "backends/metal/kernels.hpp"

#include <string>
#include <utility>
#include <vector>

#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kSimdWidth = 32;

// The matmul kernels of one dtype, compiled for `shape` when given.
Result<MatmulKernels> load_matmul(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                                  format::SdxDtype dtype, const format::MatrixShape* shape) {
  const auto i = format::index_of(dtype);
  const std::string name(format::kDtypes[i].name);
  const auto& g = profile.gemv[i];
  if (g.rows_per_sg == 0 || g.rows_per_sg > SDX_GEMV_MAX_ROWS || g.sgs_per_tg == 0) {
    return Status(Code::kInternal, "ChipProfile: invalid gemv shape for " + name);
  }
  MatmulKernels k;
  k.gemm_min_rows = profile.gemm_min_rows[i];
  k.gemv = {nullptr, "k_gemv_" + name, g.rows_per_sg * g.sgs_per_tg, 1, g.sgs_per_tg * kSimdWidth};
  k.matmul = {nullptr, "k_matmul_" + name, SDX_MATMUL_ROWS_PER_TG, SDX_MATMUL_TOKENS,
              SDX_MATMUL_ROWS_PER_TG * kSimdWidth};
  k.gemm = {nullptr,          "k_gemm_" + name,     SDX_GEMM_ROWS, SDX_GEMM_TOKENS,
            SDX_GEMM_THREADS, SDX_GEMM_SHMEM_BYTES, true};
  std::vector<MetalDevice::Constant> constants;
  if (shape != nullptr) {
    constants = {{SDX_FC_MATMUL_N, shape->rows},
                 {SDX_FC_MATMUL_K, shape->cols},
                 {SDX_FC_MATMUL_Y_STRIDE, shape->out_width}};
  }
  for (auto* kernel : {&k.matmul, &k.gemm, &k.gemv}) {
    if (kernel == &k.gemv) {
      constants.push_back({SDX_FC_GEMV_ROWS, g.rows_per_sg});
    }
    auto pso = gpu.pipeline(kernel->name, constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    kernel->pso = pso.value();
  }
  return k;
}

}  // namespace

Result<Kernels> Kernels::load(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                              std::span<const format::MatrixShape> shapes,
                              std::span<const HeadShape> head_shapes) {
  Kernels k;
  std::vector<std::pair<std::string, MTL::ComputePipelineState**>> wanted = {
      {"k_rmsnorm", &k.rmsnorm},         {"k_add_rmsnorm", &k.add_rmsnorm},
      {"k_add_bias_f32", &k.bias},       {"k_qk_prep", &k.qk_prep},
      {"k_attention", &k.attention},     {"k_attention_prefill", &k.attention_prefill},
      {"k_add_inplace_f32", &k.add},     {"k_swiglu_f32", &k.swiglu},
      {"k_sample_topk", &k.sample_topk}, {"k_sample_merge", &k.sample_merge}};
  for (const auto& t : format::kDtypes) {  // matrix kernels per dtype (ADR-005 A)
    if (t.matrix_kernels) {
      wanted.emplace_back("k_embed_" + std::string(t.name), &k.embed[format::index_of(t.id)]);
    }
  }
  for (const auto& [name, slot] : wanted) {
    auto pso = gpu.pipeline(name);
    if (!pso.is_ok()) {
      return pso.status();
    }
    *slot = pso.value();
  }
  for (const auto& t : format::kDtypes) {
    if (t.matrix_kernels) {
      auto set = load_matmul(gpu, profile, t.id, nullptr);
      if (!set.is_ok()) {
        return set.status();
      }
      k.generic[format::index_of(t.id)] = std::move(set.value());
    }
  }
  for (const auto& shape : shapes) {
    auto set = load_matmul(gpu, profile, shape.dtype, &shape);
    if (!set.is_ok()) {
      return set.status();
    }
    k.shaped.push_back(std::move(set.value()));
  }
  for (const auto& h : head_shapes) {
    const MetalDevice::Constant constants[] = {{SDX_FC_ATTN_HEADS, h.n_heads},
                                               {SDX_FC_ATTN_KV_HEADS, h.n_kv_heads},
                                               {SDX_FC_ATTN_HEAD_DIM, h.head_dim}};
    auto pso = gpu.pipeline("k_attention_decode", constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    k.attention_decode.push_back(pso.value());
  }
  return k;
}

}  // namespace sydrix::backends::metal
