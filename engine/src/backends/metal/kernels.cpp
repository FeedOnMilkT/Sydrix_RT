#include "backends/metal/kernels.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kChannelRowsThreads = SDX_CHANNEL_ROWS_SIDE * SDX_CHANNEL_ROWS_SIDE;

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

void add_once(std::vector<format::SdxDtype>& to, format::SdxDtype dtype) {
  if (std::ranges::find(to, dtype) == to.end()) {
    to.push_back(dtype);
  }
}

// How the products with one matrix are launched: a schedule names it for each of them, in the
// section "matmul".
struct MatmulTuning {
  // The kernel for one row of x (k_gemv_<dtype>): each simdgroup computes rows_per_sg output rows,
  // so x is loaded once per rows_per_sg rows; simdgroups of a threadgroup own disjoint rows.
  uint32_t rows_per_sg;
  uint32_t sgs_per_tg;
  // From this many rows of x on the simdgroup_matrix kernel is used (k_gemm_<dtype>), whose cost
  // hardly depends on the row count up to 32; below, one GEMV per row is faster.
  uint32_t gemm_min_rows;
  // From this many rows of x up to SDX_GEMM_FEW_TOKENS the tile of few tokens is used
  // (k_gemm_few_<dtype>): it reads the weights once and costs the same for 3 rows as for 8, which
  // neither the GEMV (a read for each row) nor the tile for many tokens (made for 32) does. It
  // takes the place of both there. Dense matrices only.
  uint32_t few_min_rows;
  // The kernels for 3 and 4 rows of half x, which read the weights once (k_gemv_<dtype>_x3, _x4),
  // keep a sum for each row and token in registers: rows_per_sg that suits one token may spill
  // them at four. Dense matrices only.
  uint32_t rows_per_sg_x3;
  uint32_t rows_per_sg_x4;
};

// Measured on the M2 Pro with 16 GPU cores, indexed by format::index_of(dtype):
// f32, f16 (not tuned), q8_0, q4_k, q6_k, q5_0, q5_k.
constexpr std::array<MatmulTuning, format::kDtypeCount> kMatmulDefaults = {{{4, 2, 3, 3, 2, 2},
      {4, 2, 3, 3, 2, 2},
      {4, 2, 4, 3, 2, 2},
      {2, 2, 7, 3, 4, 4},
      {2, 2, 7, 3, 2, 2},
      {2, 2, 4, 3, 2, 2},
      {2, 2, 7, 3, 4, 4}}};

void declare(format::Params& tuning, const format::MatrixShape* shape, MatmulTuning& t) {
  tuning.number("rows_per_sg", t.rows_per_sg, 1, SDX_GEMV_MAX_ROWS);
  tuning.number("sgs_per_tg", t.sgs_per_tg);
  tuning.number("gemm_min_rows", t.gemm_min_rows);
  tuning.number("few_min_rows", t.few_min_rows, 2);
  tuning.number("rows_per_sg_x3", t.rows_per_sg_x3, 1, SDX_GEMV_MAX_ROWS);
  tuning.number("rows_per_sg_x4", t.rows_per_sg_x4, 1, SDX_GEMV_MAX_ROWS);
  if (shape == nullptr) {
    return;  // only products that the Neural Engine shares use these kernels
  }
  tuning.try_each({"rows_per_sg", "sgs_per_tg"},
                  {{2, 1}, {2, 2}, {2, 4}, {4, 1}, {4, 2}, {4, 4}, {8, 1}, {8, 2}},
                  format::Params::kNoContext);
  if (shape->use == format::MatrixUse::kDense) {  // see MatmulKernels
    tuning.try_from("gemm_min_rows", {2, 3, 4, 5, 6, 7, 8}, format::Params::Size::kRows);
    tuning.try_from("few_min_rows", {3, 4, 5, 6, 7, 8}, format::Params::Size::kRows);
    tuning.try_each({"rows_per_sg_x3"}, {{1}, {2}, {4}}, format::Params::kNoContext, 3);
    tuning.try_each({"rows_per_sg_x4"}, {{1}, {2}, {4}}, format::Params::kNoContext, 4);
  }
}

// What a schedule calls a matrix. The rows that the Neural Engine leaves of one are not known when
// kernels are loaded: they go by their dtype alone, as a matrix of 0 x 0.
nlohmann::json matrix_key(format::SdxDtype dtype, const format::MatrixShape* shape) {
  const auto use = shape == nullptr ? format::MatrixUse::kDense : shape->use;
  return {{"dtype", format::traits(dtype).name},
          {"rows", shape == nullptr ? 0 : shape->rows},
          {"cols", shape == nullptr ? 0 : shape->cols},
          {"groups", shape == nullptr ? 1 : shape->groups},
          {"use", use == format::MatrixUse::kDense          ? "dense"
                  : use == format::MatrixUse::kExpertGateUp ? "expert_gate_up"
                                                            : "expert_down"}};
}

}  // namespace

KernelLoader::KernelLoader(MetalDevice& gpu, format::ScheduleReader& schedule,
                           std::span<const format::HeadShape> heads,
                           std::vector<format::SdxDtype> dtypes)
    : gpu_(gpu), schedule_(schedule), heads_(heads), dtypes_(std::move(dtypes)) {
  schedule_.read("elementwise",
                 [this](format::Params& tuning) { tuning.number("threads", line_threads_); });
}

void KernelLoader::get(const std::string& name, uint32_t threads, MTL::ComputePipelineState*& slot,
                       const Constants& constants) {
  if (!status_.is_ok()) {
    return;
  }
  auto pso = gpu_.pipeline(name, constants);
  status_ = pso.is_ok() ? check_fits(pso.value(), name, threads) : pso.status();
  if (status_.is_ok()) {
    slot = pso.value();
  }
}

void KernelLoader::get(const std::string& name, uint32_t threads, InputKernel& slot,
                       Constants constants) {
  get(name, threads, slot.f32, constants);
  constants.push_back({SDX_FC_HALF_INPUT, 1});
  get(name, threads, slot.half, constants);
}

void KernelLoader::get_matmul(format::SdxDtype dtype, const format::MatrixShape* shape,
                              MatmulKernels& k) {
  const auto i = format::index_of(dtype);
  const std::string name(format::kDtypes[i].name);
  MatmulTuning t = kMatmulDefaults[i];
  // How much work a row is decides between the launch shapes, so matrices that differ in their
  // rows are measured together.
  schedule_.read("matmul", matrix_key(dtype, shape), {"dtype", "cols"},
                 [&](format::Params& tuning) { declare(tuning, shape, t); });
  uint32_t gemv_rows = t.rows_per_sg;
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
  k.gemm_min_rows = t.gemm_min_rows;
  k.few_min_rows = t.few_min_rows;
  k.gemv = {nullptr, gemv + name, gemv_rows * t.sgs_per_tg, t.sgs_per_tg * kSimdWidth};
  for (uint32_t i = 0; i < MatmulKernels::kHalfTokens; ++i) {
    k.gemv_half[i] = k.gemv;
    if (i > 0) {
      k.gemv_half[i].name += "_x" + std::to_string(i + 1);
    }
  }
  Constants constants;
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
  auto many_constants = half_constants;
  many_constants.push_back({SDX_FC_GEMV_TOKENS, 1});
  const auto compile = [this](MatmulKernel& kernel, const std::string& function,
                              const Constants& values) {
    get(function, kernel.threads_per_tg, kernel.pso, values);
  };
  gemv += name;
  gemm += name;
  compile(k.gemv, gemv, gemv_constants);
  compile(k.gemv_half[0], gemv, half_constants);
  // Dense matrices only: the experts of a mixture take two tokens at most.
  const uint32_t most = shape == nullptr || shape->use == format::MatrixUse::kDense
                            ? MatmulKernels::kHalfTokens
                            : 2;
  for (uint32_t i = 1; i < MatmulKernels::kHalfTokens; ++i) {
    many_constants.back().value = i + 1;
    if (i >= 2) {  // their own number of rows per simdgroup
      const uint32_t own = i == 2 ? t.rows_per_sg_x3 : t.rows_per_sg_x4;
      k.gemv_half[i].rows_per_tg = own * t.sgs_per_tg;
      for (auto& [id, value] : many_constants) {
        if (id == SDX_FC_GEMV_ROWS) {
          value = own;
        }
      }
    }
    if (i < most) {
      compile(k.gemv_half[i], gemv, many_constants);
    }
  }
  constants.push_back({SDX_FC_GEMM_SHAPE, 0});
  for (uint32_t i = 0; i < SDX_GEMM_SHAPES; ++i) {
    constants.back().value = i;
    k.gemm[i] = {nullptr, gemm, SDX_GEMM_ROWS(i), SDX_GEMM_THREADS, SDX_GEMM_SHMEM_BYTES(i)};
    compile(k.gemm[i], gemm, constants);
  }
  if (shape == nullptr || shape->use == format::MatrixUse::kDense) {
    k.gemm_few = {nullptr, "k_gemm_few_" + name, SDX_GEMM_FEW_ROWS,
                  SDX_GEMM_FEW_SPLIT * kSimdWidth, SDX_GEMM_FEW_SHMEM_BYTES};
    constants.pop_back();  // it has no tile shapes
    compile(k.gemm_few, k.gemm_few.name, constants);
  }
}

std::shared_ptr<const void> KernelLoader::get_family(const OpFamily& family) {
  std::shared_ptr<const void> kernels;
  schedule_.read(family.name,
                 [&](format::Params& tuning) { kernels = family.load(*this, tuning); });
  return kernels;
}

void KernelNeeds::add(const OpFamily& family) {
  if (std::ranges::find(families, &family) == families.end()) {
    families.push_back(&family);
  }
}

const void* Kernels::of(const OpFamily& family) const {
  for (const auto& [loaded, kernels] : families_) {
    if (loaded == &family) {
      return kernels.get();
    }
  }
  return nullptr;
}

Result<Kernels> Kernels::load(MetalDevice& gpu, const KernelNeeds& needs,
                              format::ScheduleReader& schedule) {
  if (auto st = gpu.runs_kernels(); !st.is_ok()) {
    return st;
  }
  std::vector<format::SdxDtype> dtypes;
  for (const auto& shape : needs.matrix_shapes) {
    add_once(dtypes, shape.dtype);
  }
  if (needs.any_dtype) {
    for (const auto& t : format::kDtypes) {
      if (t.matrix_kernels) {  // ADR-005 A
        add_once(dtypes, t.id);
      }
    }
  }
  KernelLoader loader(gpu, schedule, needs.head_shapes, dtypes);
  const uint32_t line = loader.line_threads();
  Kernels k;
  k.line_threads = line;
  loader.get("k_rmsnorm", SDX_NORM_THREADS, k.rmsnorm);
  loader.get("k_add_rmsnorm", SDX_NORM_THREADS, k.add_rmsnorm);
  loader.get("k_add_bias_f32", line, k.bias);
  loader.get("k_add_inplace_f32", line, k.add);
  loader.get("k_swiglu_f32", line, k.swiglu);
  loader.get("k_relu2", line, k.relu2);
  loader.get("k_sigmoid_gate", line, k.sigmoid_gate);
  loader.get("k_to_channel_rows", kChannelRowsThreads, k.to_channel_rows);
  loader.get("k_from_channel_rows", kChannelRowsThreads, k.from_channel_rows);
  loader.get("k_sample_topk", SDX_SAMPLE_THREADS, k.sample_topk);
  loader.get("k_sample_merge", SDX_SAMPLE_THREADS, k.sample_merge);
  for (const auto dtype : needs.tables) {
    loader.get("k_embed_" + std::string(format::traits(dtype).name), line,
               k.embed[format::index_of(dtype)]);
  }
  for (const auto dtype : dtypes) {
    if (format::planes_of(dtype).count != 0) {
      loader.get("k_unpack_" + std::string(format::traits(dtype).name), kSimdWidth,
                 k.unpack[format::index_of(dtype)]);
    }
  }
  for (const auto dtype : dtypes) {
    loader.get_matmul(dtype, nullptr, k.generic[format::index_of(dtype)]);
  }
  for (const auto& shape : needs.matrix_shapes) {
    loader.get_matmul(shape.dtype, &shape, k.shaped.emplace_back());
  }
  for (const auto* family : needs.families) {
    k.families_.emplace_back(family, loader.get_family(*family));
  }
  if (!loader.status().is_ok()) {
    return loader.status();
  }
  return k;
}

Result<Kernels> Kernels::load(MetalDevice& gpu, const KernelNeeds& needs,
                              const format::Schedule& schedule) {
  format::ScheduleReader reader(schedule);
  auto kernels = load(gpu, needs, reader);
  if (auto st = reader.status(); !st.is_ok()) {
    return st;
  }
  return kernels;
}

}  // namespace sydrix::backends::metal
