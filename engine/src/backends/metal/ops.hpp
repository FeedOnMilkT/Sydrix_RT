#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "backends/metal/op_profiler.hpp"
#include "common/sdx_shared.h"
#include "core/status.hpp"
#include "format/dtype.hpp"
#include "runtime/chip_profile.hpp"
#include "runtime/weight_ref.hpp"

namespace sydrix::backends::metal {

// A position inside a Metal buffer. Offsets are bytes; f32_at() steps in f32 elements, so call
// sites never mix the two.
struct BufView {
  MTL::Buffer* buf = nullptr;
  uint64_t offset = 0;

  [[nodiscard]] BufView f32_at(uint64_t elements) const {
    return {buf, offset + elements * sizeof(float)};
  }
  [[nodiscard]] BufView bytes_at(uint64_t bytes) const { return {buf, offset + bytes}; }
};

// y = x * rsqrt(mean(x^2) + eps) * (w + offset)
struct NormSpec {
  float eps = 0.0F;
  float offset = 0.0F;
};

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

// What happens to Q and K heads between the projection and attention.
struct QkSpec {
  runtime::WeightRef q_norm, k_norm;  // [head_dim] each; absent = no QK norm
  NormSpec norm;
  uint32_t rotary_dim = 0;  // leading dims rotated, 0 = no RoPE
  bool neox = false;        // pairs (i, i + rotary_dim / 2), otherwise (2i, 2i + 1)
};

// One layer's f16 KV cache: K and V each [n_kv_heads, max_ctx, head_dim].
struct KvView {
  BufView k;
  BufView v;
  uint32_t max_ctx = 0;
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

  static Result<Kernels> load(MetalDevice& gpu, const runtime::ChipProfile& profile,
                              std::span<const runtime::MatrixShape> shapes = {},
                              std::span<const HeadShape> head_shapes = {});
};

// Timing and watchdog observations of finished command buffers.
struct CbTotals {
  double gpu_seconds = 0.0;
  double max_cb_gpu_seconds = 0.0;
  double cb_gap_seconds = 0.0;
  uint32_t cb_count = 0;
  bool impacting_interactivity = false;
};

// Command buffers of one forward pass that were committed without waiting (MetalOps::submit()).
// Fixed size, so a pipeline of them never allocates; reset by MetalOps::wait().
struct PendingCbs {
  static constexpr uint32_t kCapacity = 128;

  NS::SharedPtr<MTL::CommandBuffer> owned[kCapacity];
  MTL::CommandBuffer* raw[kCapacity] = {};  // owned[i].get()
  uint32_t count = 0;
  CbTotals drained;  // command buffers that had to be waited for while encoding
};

// The operator layer (ADR-005 B): encodes one op per call into the current command buffer. It
// knows tensors, kernels and launch geometry, never models — Blocks and the layer loop compose
// ops. One MetalOps lives for one forward pass on the stack: it owns that pass's command buffer
// (opened lazily by the first op, ended by sync()), so a GpuForward shared by several sessions
// stays immutable. Activations are f32, weights live in the mapped .sdx buffer.
class MetalOps {
 public:
  // `layers_per_cb`: commit a command buffer after every N split_point() calls (0 = single CB).
  MetalOps(MTL::CommandQueue* queue, const Kernels& kernels, MTL::Buffer* weights,
           const runtime::ChipProfile& profile, uint32_t layers_per_cb = 0,
           OpProfiler* profiler = nullptr)
      : queue_(queue),
        k_(kernels),
        weights_(weights),
        profile_(profile),
        layers_per_cb_(layers_per_cb),
        profiler_(profiler) {}
  ~MetalOps();
  MetalOps(const MetalOps&) = delete;
  MetalOps& operator=(const MetalOps&) = delete;

  // y[rows, width] = table[tokens[r]]
  void embed(BufView tokens, const runtime::WeightRef& table, uint32_t vocab, BufView y,
             uint32_t rows, uint32_t width);
  // y[rows, n] = x[rows, k] . W^T (row strides k and n)
  void matmul(BufView x, const runtime::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
              uint32_t k);
  // RMSNorm of `rows` contiguous rows of `width`; x == y is allowed.
  void rmsnorm(BufView x, BufView y, const runtime::WeightRef& w, NormSpec norm, uint32_t rows,
               uint32_t width);
  // x += delta, then y = RMSNorm(x), in one dispatch.
  void add_rmsnorm(BufView x, BufView delta, BufView y, const runtime::WeightRef& w, NormSpec norm,
                   uint32_t rows, uint32_t width);
  // x[rows, width] += b
  void add_bias(BufView x, const runtime::WeightRef& b, uint32_t rows, uint32_t width);
  // Fused QKV rows at positions pos0 ... -> what attention needs: QK norm (when `spec` has the
  // weights) and RoPE of every Q and K head; Q in place, K and V into the cache. The K rows of
  // `qkv` keep their projected values.
  void qk_prep(BufView qkv, const HeadShape& h, const QkSpec& spec, BufView inv_freq,
               const KvView& kv, uint32_t rows, uint32_t pos0);
  // Causal GQA attention of the Q heads of fused QKV rows over the cache; out [rows, q_width].
  void attention(BufView qkv, const HeadShape& h, const KvView& kv, BufView out, uint32_t rows,
                 uint32_t pos0);
  // out[rows, width] = silu(gate) * up, with gate_up rows [gate | up] of 2 * width
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width);
  // x[n] += y[n]
  void add(BufView x, BufView y, uint32_t n);
  // Draws one token from the logits row at `logits` on the GPU (ADR-008 ⑤) and writes its id to
  // out_token[0]. `scratch` holds SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K SdxCand.
  void sample(BufView logits, BufView scratch, BufView out_token, const SdxSampleParams& params);

  // Layer-boundary split hook (ADR-007 ⑤): commits the current command buffer without waiting
  // once `layers_per_cb_` layers have been encoded, so the GPU can interleave WindowServer work.
  void split_point();

  // Ends the current command buffer and waits for all committed command buffers (no-op when
  // nothing is encoded). Needed before the CPU reads results: at the end of a forward and at
  // every ForwardTap point.
  Status sync();
  // Like sync() without the wait: commits what is encoded and hands every command buffer of this
  // pass to `out` (replacing its contents). Pair with wait() once the results are needed.
  void submit(PendingCbs& out);
  // Waits for the command buffers of one submit() and adds their timing to `totals`; empties
  // `pending`. Needs an AutoreleaseScope for the error path.
  static Status wait(PendingCbs& pending, CbTotals& totals);
  // Timing and watchdog stats across every command buffer synced so far.
  [[nodiscard]] double gpu_seconds() const { return gpu_seconds_; }
  [[nodiscard]] double max_cb_gpu_seconds() const { return max_cb_gpu_seconds_; }
  [[nodiscard]] double cb_gap_seconds() const { return cb_gap_seconds_; }
  [[nodiscard]] uint32_t cb_count() const { return cb_count_; }
  [[nodiscard]] bool impacting_interactivity() const { return impacting_interactivity_; }

 private:
  static constexpr uint32_t kMaxCommitted = 128;

  MTL::ComputeCommandEncoder* enc();
  // Encoder for the next op. `bytes`: weights / state the op reads, for the profiler.
  MTL::ComputeCommandEncoder* begin(const char* op, uint64_t bytes = 0);
  void commit_current();
  void bind_weight(const runtime::WeightRef& w, uint64_t elements);
  // Threadgroup for an elementwise kernel over rows of `width` threads.
  [[nodiscard]] MTL::Size line(uint32_t width) const;

  MTL::CommandQueue* queue_;
  const Kernels& k_;
  MTL::Buffer* weights_;
  runtime::ChipProfile profile_;
  uint32_t layers_per_cb_ = 0;
  OpProfiler* profiler_ = nullptr;
  uint32_t layers_in_cb_ = 0;
  MTL::CommandBuffer* cmd_ = nullptr;  // autoreleased; the caller holds an AutoreleaseScope
  MTL::ComputeCommandEncoder* enc_ = nullptr;
  // Stack-allocated pending CB list so split_point() never heap-allocates on the decode path.
  MTL::CommandBuffer* committed_[kMaxCommitted] = {};
  uint32_t committed_count_ = 0;
  double gpu_seconds_ = 0.0;
  double max_cb_gpu_seconds_ = 0.0;
  double cb_gap_seconds_ = 0.0;
  uint32_t cb_count_ = 0;
  bool impacting_interactivity_ = false;
};

}  // namespace sydrix::backends::metal
