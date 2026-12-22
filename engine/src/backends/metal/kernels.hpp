#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "backends/metal/chip_profile.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "format/dtype.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::backends::metal {

// Attention heads of a fused QKV row: Q heads, then K heads, then V heads.
struct HeadShape {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t shape = 0;  // index into ExecutionPlan::head_shapes, set when the Block is bound

  [[nodiscard]] uint32_t q_width() const { return n_heads * head_dim; }
  [[nodiscard]] uint32_t kv_width() const { return n_kv_heads * head_dim; }
  [[nodiscard]] uint32_t qkv_width() const { return q_width() + 2 * kv_width(); }
};

// One matmul kernel and the launch shape it was compiled for.
struct MatmulKernel {
  MTL::ComputePipelineState* pso = nullptr;
  std::string name;
  uint32_t rows_per_tg = 0;    // output rows (N) per threadgroup
  uint32_t tokens_per_tg = 0;  // input rows (M) per threadgroup
  uint32_t threads_per_tg = 0;
  uint32_t threadgroup_bytes = 0;  // threadgroup(0) memory length, 0 = none
  bool tokens_on_x = false;        // grid x walks token tiles, y walks row tiles (k_gemm_*)
};

// The kernels of one matrix, by row count M (ADR-008 ②).
struct MatmulKernels {
  MatmulKernel gemv;    // M = 1
  MatmulKernel matmul;  // small M: MTP verify, MoE experts
  MatmulKernel gemm;    // M >= gemm_min_rows
  uint32_t gemm_min_rows = 0;

  [[nodiscard]] const MatmulKernel& select(uint32_t m) const {
    return m == 1 ? gemv : (m >= gemm_min_rows ? gemm : matmul);
  }
};

// Compute pipelines of every kernel the ops dispatch, resolved once per model.
struct Kernels {
  // Indexed by format::index_of(dtype); set for dtypes with matrix_kernels (ADR-005 A).
  MTL::ComputePipelineState* embed[format::kDtypeCount] = {};
  // Matmul kernels compiled for each ExecutionPlan::matrix_shapes entry (MatrixPart::shape), and
  // the generic ones per dtype for matrices outside a plan (kNoMatrixShape).
  std::vector<MatmulKernels> shaped;
  MatmulKernels generic[format::kDtypeCount];
  MTL::ComputePipelineState* rmsnorm = nullptr;
  MTL::ComputePipelineState* add_rmsnorm = nullptr;
  MTL::ComputePipelineState* bias = nullptr;
  MTL::ComputePipelineState* qk_prep = nullptr;
  MTL::ComputePipelineState* attention = nullptr;
  // k_attention_decode compiled for each ExecutionPlan::head_shapes entry (HeadShape::shape).
  std::vector<MTL::ComputePipelineState*> attention_decode;
  MTL::ComputePipelineState* attention_prefill = nullptr;
  MTL::ComputePipelineState* add = nullptr;
  MTL::ComputePipelineState* swiglu = nullptr;
  MTL::ComputePipelineState* sample_topk = nullptr;
  MTL::ComputePipelineState* sample_merge = nullptr;

  static Result<Kernels> load(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                              std::span<const format::MatrixShape> shapes = {},
                              std::span<const HeadShape> head_shapes = {});
};

}  // namespace sydrix::backends::metal
