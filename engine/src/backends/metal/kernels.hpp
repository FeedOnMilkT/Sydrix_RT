#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "common/sdx_shared.h"
#include "core/status.hpp"
#include "format/dtype.hpp"
#include "format/schedule.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::backends::metal {

// One matmul kernel and the launch shape it was compiled for.
struct MatmulKernel {
  MTL::ComputePipelineState* pso = nullptr;
  std::string name;
  uint32_t rows_per_tg = 0;  // output rows (N) per threadgroup
  uint32_t threads_per_tg = 0;
  uint32_t threadgroup_bytes = 0;  // threadgroup(0) memory length, 0 = none
};

// The kernels of one matrix, by row count M (ADR-008 ②). For experts (MatrixShape::use)
// moe_sorts() decides instead.
struct MatmulKernels {
  MatmulKernel gemv;          // M < gemm_min_rows, one dispatch per input row
  // For half inputs: one token, and 2 to kHalfTokens with one read of the weights.
  static constexpr uint32_t kHalfTokens = 4;
  MatmulKernel gemv_half[kHalfTokens];
  MatmulKernel gemm[SDX_GEMM_SHAPES];  // M >= gemm_min_rows, by tile shape
  // From few_min_rows to SDX_GEMM_FEW_TOKENS rows (k_gemm_few_*): dense matrices only, null for
  // the others.
  MatmulKernel gemm_few;
  uint32_t gemm_min_rows = 0;
  uint32_t few_min_rows = 0;
};

// A kernel that writes or reads matmul inputs, for each of their formats (sdx_half_input.h).
struct InputKernel {
  MTL::ComputePipelineState* f32 = nullptr;
  MTL::ComputePipelineState* half = nullptr;
  [[nodiscard]] MTL::ComputePipelineState* get(bool half_inputs) const {
    return half_inputs ? half : f32;
  }
};

struct OpFamily;

// What a family of ops loads its kernels with. The first error sticks, and what is asked for after
// it stays null.
class KernelLoader {
 public:
  using Constants = std::vector<MetalDevice::Constant>;

  KernelLoader(MetalDevice& gpu, format::ScheduleReader& schedule,
               std::span<const format::HeadShape> heads, std::vector<format::SdxDtype> dtypes);

  // `threads`: the most per threadgroup that the op dispatches. The kernels are written for 32-wide
  // simdgroups and threadgroups of a known size; a GPU that cannot run them that way is
  // refused here, not left to compute garbage.
  void get(const std::string& name, uint32_t threads, MTL::ComputePipelineState*& slot,
           const Constants& constants = {});
  // For both formats of matmul inputs.
  void get(const std::string& name, uint32_t threads, InputKernel& slot, Constants constants = {});
  // The matmul kernels of one dtype, compiled for `shape` when given.
  void get_matmul(format::SdxDtype dtype, const format::MatrixShape* shape, MatmulKernels& slot);
  // Loads a family with its section of the schedule.
  std::shared_ptr<const void> get_family(const OpFamily& family);

  // Threads per threadgroup of the elementwise kernels, at most.
  [[nodiscard]] uint32_t line_threads() const { return line_threads_; }
  // The attention heads and the dtypes of the matrices that the model has.
  [[nodiscard]] std::span<const format::HeadShape> heads() const { return heads_; }
  [[nodiscard]] std::span<const format::SdxDtype> dtypes() const { return dtypes_; }
  [[nodiscard]] const Status& status() const { return status_; }

 private:
  MetalDevice& gpu_;
  format::ScheduleReader& schedule_;
  uint32_t line_threads_ = 256;
  std::span<const format::HeadShape> heads_;
  std::vector<format::SdxDtype> dtypes_;
  Status status_ = Status::ok();
};

// Ops that only some models have, with the kernels they need: one ops_<family>.{hpp,cpp} each
// (ADR-024). A Block that calls them names the family when it is bound (WeightBinder::uses()), and
// only then its kernels are loaded, so a model carries nothing of the others. The family is the
// template and what load() returns the instance for one model: compiled for its shapes, with the
// choices that its section of the schedule makes, which are kept next to the kernels.
struct OpFamily {
  const char* name;  // also of the section
  std::shared_ptr<const void> (*load)(KernelLoader& loader, format::Params& tuning);
};
// For OpFamily::load: Kernels is a struct of pipelines that `Fill` gets from the loader.
template <typename Kernels, void (*Fill)(KernelLoader&, format::Params&, Kernels&)>
std::shared_ptr<const void> load_family(KernelLoader& loader, format::Params& tuning) {
  auto kernels = std::make_shared<Kernels>();
  Fill(loader, tuning, *kernels);
  return kernels;
}

// What a model needs kernels for: collected while its Blocks bind their weights.
struct KernelNeeds {
  // Distinct shapes of its matrices (MatrixPart::shape) and of its attention heads
  // (HeadShape::shape). Each gets kernels that are compiled for it.
  std::vector<format::MatrixShape> matrix_shapes;
  std::vector<format::HeadShape> head_shapes;
  std::vector<const OpFamily*> families;
  std::vector<format::SdxDtype> tables;  // of MetalOps::embed()
  // Every dtype that has matmul kernels, not only those of `matrix_shapes`. For tests.
  bool any_dtype = false;

  void add(const OpFamily& family);
};

// Compute pipelines of every kernel the ops dispatch, resolved once per model.
struct Kernels {
  // Indexed by format::index_of(dtype), null for a dtype that the model does not have.
  MTL::ComputePipelineState* embed[format::kDtypeCount] = {};
  MTL::ComputePipelineState* unpack[format::kDtypeCount] = {};  // of the quantized ones
  std::vector<MatmulKernels> shaped;  // for each of KernelNeeds::matrix_shapes
  // By dtype, for a matrix without a filed shape: the rows that the Neural Engine leaves of one,
  // which only its calibration knows.
  MatmulKernels generic[format::kDtypeCount];
  InputKernel rmsnorm;
  InputKernel add_rmsnorm;
  MTL::ComputePipelineState* bias = nullptr;
  MTL::ComputePipelineState* add = nullptr;
  InputKernel swiglu;
  InputKernel relu2;
  InputKernel sigmoid_gate;
  MTL::ComputePipelineState* to_channel_rows = nullptr;
  MTL::ComputePipelineState* from_channel_rows = nullptr;
  MTL::ComputePipelineState* sample_topk = nullptr;
  MTL::ComputePipelineState* sample_merge = nullptr;
  uint32_t line_threads = 0;  // KernelLoader::line_threads()

  // Those of a family, which has to be among KernelNeeds::families; null otherwise.
  [[nodiscard]] const void* of(const OpFamily& family) const;

  // The caller looks at the status of `schedule` when everybody has read it.
  static Result<Kernels> load(MetalDevice& gpu, const KernelNeeds& needs,
                              format::ScheduleReader& schedule);
  // For kernels alone, without a model.
  static Result<Kernels> load(MetalDevice& gpu, const KernelNeeds& needs,
                              const format::Schedule& schedule = {});

 private:
  std::vector<std::pair<const OpFamily*, std::shared_ptr<const void>>> families_;
};

}  // namespace sydrix::backends::metal
