#include "backends/metal/kernels.hpp"

#include <algorithm>
#include <string>
#include <tuple>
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
  uint32_t gemv_rows = shape != nullptr ? g.rows_for(shape->cols) : g.rows_per_sg;
  std::string gemv = "k_gemv_";
  std::string gemm = "k_gemm_";
  if (shape != nullptr && shape->use != format::MatrixUse::kDense) {
    const bool up = shape->use == format::MatrixUse::kExpertGateUp;
    gemv = up ? "k_moe_gemv_up_" : "k_moe_gemv_down_";
    gemm = up ? "k_moe_gemm_up_" : "k_moe_gemm_down_";
    if (up) {
      gemv_rows += gemv_rows % 2;  // the gate and the up row of each unit
    }
  }
  MatmulKernels k;
  k.gemm_min_rows = profile.gemm_min_rows[i];
  k.gemv = {nullptr, gemv + name, gemv_rows * g.sgs_per_tg, g.sgs_per_tg * kSimdWidth};
  k.gemv_half[0] = k.gemv;
  k.gemv_half[1] = k.gemv;
  k.gemv_half[1].name += "_x2";
  std::vector<MetalDevice::Constant> constants;
  if (shape != nullptr) {
    constants = {{SDX_FC_MATMUL_N, shape->rows},
                 {SDX_FC_MATMUL_K, shape->cols},
                 {SDX_FC_MATMUL_Y_STRIDE, shape->out_width},
                 {SDX_FC_MATMUL_W_STRIDE, shape->stored_cols},
                 {SDX_FC_MATMUL_X_STRIDE, shape->in_width},
                 {SDX_FC_MATMUL_GROUPS, shape->groups}};
  }
  auto gemv_constants = constants;
  gemv_constants.push_back({SDX_FC_GEMV_ROWS, gemv_rows});
  auto half_constants = gemv_constants;
  half_constants.push_back({SDX_FC_HALF_INPUT, 1});
  auto two_constants = half_constants;
  two_constants.push_back({SDX_FC_GEMV_TOKENS, 2});
  const auto compile = [&gpu](MatmulKernel& kernel, const std::string& function,
                              const std::vector<MetalDevice::Constant>& values) {
    auto pso = gpu.pipeline(function, values);
    if (!pso.is_ok()) {
      return pso.status();
    }
    kernel.pso = pso.value();
    return check_fits(kernel.pso, kernel.name, kernel.threads_per_tg);
  };
  gemv += name;
  gemm += name;
  for (const auto& [kernel, values] :
       {std::pair{&k.gemv, &gemv_constants}, std::pair{&k.gemv_half[0], &half_constants},
        std::pair{&k.gemv_half[1], &two_constants}}) {
    if (auto s = compile(*kernel, gemv, *values); !s.is_ok()) {
      return s;
    }
  }
  constants.push_back({SDX_FC_GEMM_SHAPE, 0});
  for (uint32_t i = 0; i < SDX_GEMM_SHAPES; ++i) {
    constants.back().value = i;
    k.gemm[i] = {nullptr, gemm, SDX_GEMM_ROWS(i), SDX_GEMM_THREADS, SDX_GEMM_SHMEM_BYTES(i)};
    if (auto s = compile(k.gemm[i], gemm, constants); !s.is_ok()) {
      return s;
    }
  }
  return k;
}

}  // namespace

Result<Kernels> Kernels::load(MetalDevice& gpu, const backends::metal::ChipProfile& profile,
                              std::span<const format::MatrixShape> shapes,
                              std::span<const format::HeadShape> head_shapes, OpSets op_sets) {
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
  std::vector<Wanted> wanted = {
      {"k_add_bias_f32", &k.bias, line},
      {"k_qk_prep", &k.qk_prep, kSimdWidth},
      {"k_attention", &k.attention, kSimdWidth},
      {"k_attention_prefill_128", &k.attention_prefill[0], SDX_ATTN_MMA_THREADS},
      {"k_attention_prefill_256", &k.attention_prefill[1], SDX_ATTN_MMA_THREADS},
      {"k_add_inplace_f32", &k.add, line},
      {"k_to_channel_rows", &k.to_channel_rows, kChannelRowsThreads},
      {"k_from_channel_rows", &k.from_channel_rows, kChannelRowsThreads},
      {"k_add_channel_rows", &k.add_channel_rows, kChannelRowsThreads},
      {"k_sample_topk", &k.sample_topk, SDX_SAMPLE_THREADS},
      {"k_sample_merge", &k.sample_merge, SDX_SAMPLE_THREADS}};
  for (const auto& t : format::kDtypes) {  // matrix kernels per dtype (ADR-005 A)
    if (t.matrix_kernels) {
      wanted.push_back({"k_embed_" + std::string(t.name), &k.embed[format::index_of(t.id)], line});
    }
    if (t.matrix_kernels && format::planes_of(t.id).count != 0) {
      wanted.push_back(
          {"k_unpack_" + std::string(t.name), &k.unpack[format::index_of(t.id)], kSimdWidth});
    }
  }
  const auto has = [op_sets](OpSet set) { return (op_sets & bit(set)) != 0; };
  if (has(OpSet::kMamba2)) {
    wanted.push_back({"k_mamba2_conv", &k.mamba2_conv, kSimdWidth});
    wanted.push_back({"k_mamba2_step", &k.mamba2_step,
                      SDX_MAMBA_MAX_HEAD_DIM / SDX_MAMBA_STEP_DIMS * kSimdWidth});
    wanted.push_back({"k_mamba2_mix", &k.mamba2_mix, kSimdWidth});
    wanted.push_back({"k_mamba2_recur", &k.mamba2_recur, kSimdWidth});
  }
  if (has(OpSet::kLatentAttention)) {
    wanted.push_back({"k_latent_queries", &k.latent_queries, line});
    constexpr uint32_t kThreads = SDX_LATENT_SGS * kSimdWidth;
    wanted.push_back({"k_latent_attention_16", &k.latent_attention[0], kThreads});
    wanted.push_back({"k_latent_attention_32", &k.latent_attention[1], kThreads});
    wanted.push_back({"k_latent_attention_few_16", &k.latent_attention_few[0], kThreads});
    wanted.push_back({"k_latent_attention_few_32", &k.latent_attention_few[1], kThreads});
    wanted.push_back({"k_latent_unfolded_queries", &k.latent_unfolded_queries, line});
    wanted.push_back({"k_latent_unfold", &k.latent_unfold, kSimdWidth});
    wanted.push_back({"k_latent_unfolded_attention", &k.latent_unfolded_attention, kThreads});
    for (const auto& t : format::kDtypes) {
      if (t.matrix_kernels) {
        wanted.push_back({"k_latent_weights_" + std::string(t.name),
                          &k.latent_weights[format::index_of(t.id)], kSimdWidth});
      }
    }
  }
  if (has(OpSet::kMoe)) {
    wanted.push_back({"k_moe_topk", &k.moe_topk, kMoeTopkMaxSgs * kSimdWidth});
    wanted.push_back({"k_moe_logits_tiles", &k.moe_logits_tiles, kSimdWidth});
    wanted.push_back({"k_moe_sort", &k.moe_sort, SDX_MOE_MAX_EXPERTS});
    wanted.push_back({"k_moe_sum", &k.moe_sum, line});
    wanted.push_back({"k_moe_channel_rows", &k.moe_channel_rows, line});
    wanted.push_back({"k_moe_gather", &k.moe_gather, kChannelRowsThreads});
    wanted.push_back({"k_moe_add_picked", &k.moe_add_picked, line});
  }
  const auto get = [&](const std::string& name, std::span<const MetalDevice::Constant> constants,
                       uint32_t threads, MTL::ComputePipelineState*& slot) {
    auto pso = gpu.pipeline(name, constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    slot = pso.value();
    return check_fits(slot, name, threads);
  };
  const auto get_input_kernel = [&](const std::string& name,
                                    std::vector<MetalDevice::Constant> constants, uint32_t threads,
                                    InputKernel& slot) {
    if (auto s = get(name, constants, threads, slot.f32); !s.is_ok()) {
      return s;
    }
    constants.push_back({SDX_FC_HALF_INPUT, 1});
    return get(name, constants, threads, slot.half);
  };
  for (const auto& [name, slot, threads] : wanted) {
    if (auto s = get(name, {}, threads, *slot); !s.is_ok()) {
      return s;
    }
  }
  struct WantedInput {
    const char* name;
    InputKernel* slot;
    uint32_t threads_per_tg;
  };
  std::vector<WantedInput> inputs = {{"k_rmsnorm", &k.rmsnorm, SDX_NORM_THREADS},
                                     {"k_add_rmsnorm", &k.add_rmsnorm, SDX_NORM_THREADS},
                                     {"k_swiglu_f32", &k.swiglu, line},
                                     {"k_relu2", &k.relu2, line},
                                     {"k_sigmoid_gate", &k.sigmoid_gate, line}};
  if (has(OpSet::kMoe)) {
    inputs.push_back({"k_moe_logits", &k.moe_logits, SDX_MOE_ROUTE_SGS * kSimdWidth});
  }
  if (has(OpSet::kMamba2)) {
    inputs.push_back({"k_mamba2_out", &k.mamba2_out, kSimdWidth});
  }
  if (has(OpSet::kLatentAttention)) {
    inputs.push_back({"k_latent_prep", &k.latent_prep, kSimdWidth});
    inputs.push_back({"k_latent_merge", &k.latent_merge, kSimdWidth});
  }
  for (const auto& [name, slot, threads] : inputs) {
    if (auto s = get_input_kernel(name, {}, threads, *slot); !s.is_ok()) {
      return s;
    }
  }
  for (const uint32_t gated : {0U, 1U}) {
    if (!has(gated != 0 ? OpSet::kGatedDeltaNet : OpSet::kKda)) {
      continue;
    }
    const std::vector<MetalDevice::Constant> kind = {{SDX_FC_DELTA_GATED, gated}};
    auto& set = k.delta_net[gated];
    if (auto s = get_input_kernel("k_delta_net", kind,
                                  SDX_DELTA_HEAD_DIM / SDX_DELTA_COLUMNS * kSimdWidth, set.few);
        !s.is_ok()) {
      return s;
    }
    for (const auto& [name, slot, threads] :
         {std::tuple{"k_delta_blocks", &set.blocks, SDX_DELTA_BLOCK * kSimdWidth},
          std::tuple{"k_delta_recur", &set.recur, kSimdWidth},
          std::tuple{"k_delta_out", &set.out, kSimdWidth}}) {
      if (auto s = get(name, kind, threads, *slot); !s.is_ok()) {
        return s;
      }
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
    // Its width is capped by the pipeline's limit at dispatch, so one simdgroup is enough here.
    if (auto s = get_input_kernel("k_attention_decode",
                                  {{SDX_FC_ATTN_HEADS, h.n_heads},
                                   {SDX_FC_ATTN_KV_HEADS, h.n_kv_heads},
                                   {SDX_FC_ATTN_HEAD_DIM, h.head_dim}},
                                  kSimdWidth, k.attention_decode.emplace_back());
        !s.is_ok()) {
      return s;
    }
    auto& token = k.attention_token.emplace_back();
    if (!has_token_attention(h.head_dim)) {
      continue;
    }
    const std::vector<MetalDevice::Constant> heads = {{SDX_FC_ATTN_HEADS, h.n_heads},
                                                      {SDX_FC_ATTN_KV_HEADS, h.n_kv_heads},
                                                      {SDX_FC_ATTN_HEAD_DIM, h.head_dim},
                                                      {SDX_FC_HALF_INPUT, 1}};
    const std::string matrix = "k_attention_token_matrix_" + std::to_string(h.head_dim);
    for (const auto& [name, pso] :
         {std::pair{"k_attention_token", &token.direct}, std::pair{matrix.c_str(), &token.matrix},
          std::pair{"k_attention_token_merge", &token.merge}}) {
      if (auto s = get(name, heads, kSimdWidth, *pso); !s.is_ok()) {
        return s;
      }
    }
  }
  return k;
}

}  // namespace sydrix::backends::metal
