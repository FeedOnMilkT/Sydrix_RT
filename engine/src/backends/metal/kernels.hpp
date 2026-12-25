#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "backends/metal/chip_profile.hpp"
#include "backends/metal/metal_device.hpp"
#include "common/sdx_shared.h"
#include "core/status.hpp"
#include "format/dtype.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::backends::metal {

// Simdgroups of the threadgroup of k_moe_topk, at most: one for each 32 experts. kernels.cpp asks
// the pipeline for this many threads, which is what MetalOps::moe_route() may dispatch.
inline constexpr uint32_t kMoeTopkMaxSgs = 4;

// One matmul kernel and the launch shape it was compiled for.
struct MatmulKernel {
  MTL::ComputePipelineState* pso = nullptr;
  std::string name;
  uint32_t rows_per_tg = 0;  // output rows (N) per threadgroup
  uint32_t threads_per_tg = 0;
  uint32_t threadgroup_bytes = 0;  // threadgroup(0) memory length, 0 = none
};

// The kernels of one matrix, by row count M (ADR-008 ②). For experts (MatrixShape::use)
// MetalOps::moe_sorts() decides instead.
struct MatmulKernels {
  MatmulKernel gemv;          // M < gemm_min_rows, one dispatch per input row
  MatmulKernel gemv_half[2];  // for half inputs: one token, and two with one read of the weights
  MatmulKernel gemm[SDX_GEMM_SHAPES];  // M >= gemm_min_rows, by tile shape
  uint32_t gemm_min_rows = 0;
};

// A kernel that writes or reads matmul inputs, for each of their formats (sdx_half_input.h).
struct InputKernel {
  MTL::ComputePipelineState* f32 = nullptr;
  MTL::ComputePipelineState* half = nullptr;
  [[nodiscard]] MTL::ComputePipelineState* get(bool half_inputs) const {
    return half_inputs ? half : f32;
  }
};

// Ops that only some models have. Their kernels are compiled for a plan that says so
// (Block::bind(), WeightBinder::uses()).
enum class OpSet : uint8_t { kMoe, kKda, kGatedDeltaNet, kMamba2, kLatentAttention };
using OpSets = uint32_t;  // a bit for each
constexpr OpSets bit(OpSet set) { return 1U << static_cast<uint32_t>(set); }

// The kernels of linear attention with the delta rule, for one of its kinds.
struct DeltaNetKernels {
  InputKernel few;  // for less than SDX_DELTA_BLOCK tokens, the next three for more
  MTL::ComputePipelineState* blocks = nullptr;
  MTL::ComputePipelineState* recur = nullptr;
  MTL::ComputePipelineState* out = nullptr;
};

// The attention of a single token for one shape of heads; all null if there are no kernels for it.
struct TokenAttention {
  MTL::ComputePipelineState* direct = nullptr;  // k_attention_token
  MTL::ComputePipelineState* matrix = nullptr;  // k_attention_token_matrix, then _merge
  MTL::ComputePipelineState* merge = nullptr;
};
constexpr bool has_token_attention(uint32_t head_dim) { return head_dim == 128 || head_dim == 256; }

// Compute pipelines of every kernel the ops dispatch, resolved once per model.
struct Kernels {
  // Indexed by format::index_of(dtype); set for dtypes with matrix_kernels (ADR-005 A).
  MTL::ComputePipelineState* embed[format::kDtypeCount] = {};
  MTL::ComputePipelineState* unpack[format::kDtypeCount] = {};  // of these, the quantized ones
  // Matmul kernels compiled for each ExecutionPlan::matrix_shapes entry (MatrixPart::shape), and
  // the generic ones per dtype for matrices outside a plan (kNoMatrixShape).
  std::vector<MatmulKernels> shaped;
  MatmulKernels generic[format::kDtypeCount];
  InputKernel rmsnorm;
  InputKernel add_rmsnorm;
  MTL::ComputePipelineState* bias = nullptr;
  MTL::ComputePipelineState* qk_prep = nullptr;
  MTL::ComputePipelineState* attention = nullptr;
  // k_attention_decode compiled for each ExecutionPlan::head_shapes entry (HeadShape::shape).
  std::vector<InputKernel> attention_decode;
  // For the same shapes.
  std::vector<TokenAttention> attention_token;
  std::array<MTL::ComputePipelineState*, 2> attention_prefill{};  // for heads of 128, 256 dims
  [[nodiscard]] MTL::ComputePipelineState* attention_prefill_for(uint32_t head_dim) const {
    return head_dim == 128   ? attention_prefill[0]
           : head_dim == 256 ? attention_prefill[1]
                             : nullptr;
  }
  MTL::ComputePipelineState* add = nullptr;
  InputKernel swiglu;
  InputKernel relu2;
  InputKernel sigmoid_gate;
  MTL::ComputePipelineState* to_channel_rows = nullptr;
  MTL::ComputePipelineState* from_channel_rows = nullptr;
  MTL::ComputePipelineState* add_channel_rows = nullptr;
  std::array<DeltaNetKernels, 2> delta_net;  // OpSet::kKda, OpSet::kGatedDeltaNet
  // OpSet::kMamba2
  MTL::ComputePipelineState* mamba2_conv = nullptr;
  MTL::ComputePipelineState* mamba2_step = nullptr;  // for less than SDX_MAMBA_BLOCK tokens
  MTL::ComputePipelineState* mamba2_mix = nullptr;   // these two for more
  MTL::ComputePipelineState* mamba2_recur = nullptr;
  InputKernel mamba2_out;
  // OpSet::kLatentAttention
  InputKernel latent_prep;
  MTL::ComputePipelineState* latent_queries = nullptr;
  // By 16 or 32 rows per tile; `few`: for few rows, with the keys in slices.
  std::array<MTL::ComputePipelineState*, 2> latent_attention{};
  std::array<MTL::ComputePipelineState*, 2> latent_attention_few{};
  MTL::ComputePipelineState* latent_unfolded_queries = nullptr;
  MTL::ComputePipelineState* latent_unfold = nullptr;
  MTL::ComputePipelineState* latent_unfolded_attention = nullptr;
  MTL::ComputePipelineState* latent_weights[format::kDtypeCount] = {};
  InputKernel latent_merge;
  // OpSet::kMoe
  InputKernel moe_logits;
  MTL::ComputePipelineState* moe_logits_tiles = nullptr;
  MTL::ComputePipelineState* moe_topk = nullptr;
  MTL::ComputePipelineState* moe_sort = nullptr;
  MTL::ComputePipelineState* moe_sum = nullptr;
  MTL::ComputePipelineState* moe_channel_rows = nullptr;
  MTL::ComputePipelineState* moe_gather = nullptr;
  MTL::ComputePipelineState* moe_add_picked = nullptr;
  MTL::ComputePipelineState* sample_topk = nullptr;
  MTL::ComputePipelineState* sample_merge = nullptr;

  static Result<Kernels> load(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                              std::span<const format::MatrixShape> shapes = {},
                              std::span<const format::HeadShape> head_shapes = {},
                              OpSets op_sets = 0);
};

}  // namespace sydrix::backends::metal
