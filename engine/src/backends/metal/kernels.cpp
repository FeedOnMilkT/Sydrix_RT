#include "backends/metal/kernels.hpp"

#include <string>
#include <utility>
#include <vector>

#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kSimdWidth = 32;
constexpr uint32_t kChannelRowsThreads = SDX_CHANNEL_ROWS_SIDE * SDX_CHANNEL_ROWS_SIDE;

// The kernels are written for 32-wide simdgroups and fixed or ChipProfile threadgroups; a GPU that
// cannot run them that way must be refused at load, not compute garbage.
Status check_fits(const MTL::ComputePipelineState* pso, const std::string& name,
                  uint32_t threads_per_tg) {
  if (pso->threadExecutionWidth() != kSimdWidth) {
    return Status(Code::kUnsupported, name + " needs 32-wide simdgroups; this GPU runs " +
                                          std::to_string(pso->threadExecutionWidth()));
  }
  if (pso->maxTotalThreadsPerThreadgroup() < threads_per_tg) {
    return Status(Code::kUnsupported, name + " needs " + std::to_string(threads_per_tg) +
                                          " threads per threadgroup; this GPU allows " +
                                          std::to_string(pso->maxTotalThreadsPerThreadgroup()));
  }
  return Status::ok();
}

// The matmul kernels of one dtype, compiled for `shape` when given.
Result<MatmulKernels> load_matmul(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                                  format::SdxDtype dtype, const format::MatrixShape* shape) {
  const auto i = format::index_of(dtype);
  const std::string name(format::kDtypes[i].name);
  const auto& g = profile.gemv[i];
  MatmulKernels k;
  k.gemm_min_rows = profile.gemm_min_rows[i];
  k.gemv = {nullptr, "k_gemv_" + name, g.rows_per_sg * g.sgs_per_tg, g.sgs_per_tg * kSimdWidth};
  k.gemm = {nullptr, "k_gemm_" + name, SDX_GEMM_ROWS, SDX_GEMM_THREADS, SDX_GEMM_SHMEM_BYTES};
  std::vector<MetalDevice::Constant> constants;
  if (shape != nullptr) {
    constants = {{SDX_FC_MATMUL_N, shape->rows},
                 {SDX_FC_MATMUL_K, shape->cols},
                 {SDX_FC_MATMUL_Y_STRIDE, shape->out_width},
                 {SDX_FC_MATMUL_W_STRIDE, shape->stored_cols}};
  }
  for (auto* kernel : {&k.gemm, &k.gemv}) {
    if (kernel == &k.gemv) {
      constants.push_back({SDX_FC_GEMV_ROWS, g.rows_per_sg});
    }
    auto pso = gpu.pipeline(kernel->name, constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    kernel->pso = pso.value();
    if (auto s = check_fits(kernel->pso, kernel->name, kernel->threads_per_tg); !s.is_ok()) {
      return s;
    }
  }
  return k;
}

}  // namespace

Result<Kernels> Kernels::load(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                              std::span<const format::MatrixShape> shapes,
                              std::span<const format::HeadShape> head_shapes) {
  if (auto s = validate(profile); !s.is_ok()) {
    return s;
  }
  if (!gpu.device()->supportsFamily(MTL::GPUFamilyApple7)) {
    return Status(Code::kUnsupported,
                  gpu.name() + " has no simdgroup matrices; an Apple M1 or newer is required");
  }
  Kernels k;
  struct Wanted {
    std::string name;
    MTL::ComputePipelineState** slot;
    uint32_t threads_per_tg;
  };
  const uint32_t line = profile.elementwise_threads;
  std::vector<Wanted> wanted = {{"k_rmsnorm", &k.rmsnorm, SDX_NORM_THREADS},
                                {"k_add_rmsnorm", &k.add_rmsnorm, SDX_NORM_THREADS},
                                {"k_add_bias_f32", &k.bias, line},
                                {"k_qk_prep", &k.qk_prep, kSimdWidth},
                                {"k_attention", &k.attention, kSimdWidth},
                                {"k_attention_prefill", &k.attention_prefill, SDX_ATTN_MMA_THREADS},
                                {"k_add_inplace_f32", &k.add, line},
                                {"k_swiglu_f32", &k.swiglu, line},
                                {"k_to_channel_rows", &k.to_channel_rows, kChannelRowsThreads},
                                {"k_from_channel_rows", &k.from_channel_rows, kChannelRowsThreads},
                                {"k_add_channel_rows", &k.add_channel_rows, kChannelRowsThreads},
                                {"k_sample_topk", &k.sample_topk, SDX_SAMPLE_THREADS},
                                {"k_sample_merge", &k.sample_merge, SDX_SAMPLE_THREADS}};
  for (const auto& t : format::kDtypes) {  // matrix kernels per dtype (ADR-005 A)
    if (t.matrix_kernels) {
      wanted.push_back({"k_embed_" + std::string(t.name), &k.embed[format::index_of(t.id)], line});
    }
  }
  for (const auto& [name, slot, threads] : wanted) {
    auto pso = gpu.pipeline(name);
    if (!pso.is_ok()) {
      return pso.status();
    }
    *slot = pso.value();
    if (auto s = check_fits(*slot, name, threads); !s.is_ok()) {
      return s;
    }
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
    // Its width is capped by the pipeline's limit at dispatch, so one simdgroup is enough here.
    if (auto s = check_fits(pso.value(), "k_attention_decode", kSimdWidth); !s.is_ok()) {
      return s;
    }
  }
  return k;
}

}  // namespace sydrix::backends::metal
