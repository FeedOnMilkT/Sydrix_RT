#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "backends/metal/buf_view.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/weight_views.hpp"
#include "common/sdx_shared.h"
#include "format/weight_ref.hpp"

namespace sydrix::backends::metal {

// y = x * rsqrt(mean(x^2) + eps) * (w + offset)
struct NormSpec {
  float eps = 0.0F;
  float offset = 0.0F;
};

// The format of what a product reads: that of the ops which write matmul inputs (half for few rows,
// see MetalOps::MetalOps()), or f32 in any case, as other products write it.
enum class Input : uint8_t { kMatmul, kF32 };

// Where unpack() writes weight rows: int8 rows of `stride` bytes, and one f16 scale per row every
// `scale_stride` elements. w = rows / 256 * scales.
struct Int8Rows {
  BufView rows;
  BufView scales;
  uint32_t stride = 0;
  uint32_t scale_stride = 0;
};

// The operator layer (ADR-005 B): encodes one op per call into a CommandStream. It knows tensors,
// kernels and launch geometry, never models — Blocks and the layer loop compose ops. Lives for one
// forward pass, like the stream it writes to. Activations are f32, weights live in the mapped
// .sdx file.
class MetalOps {
 public:
  // half_inputs: what matmul() and the MoE ops read (the outputs of the norms, attention() and
  // swiglu()) is half in buffers laid out for f32 (sdx_half_input.h). At most kHalfInputRowsMax rows;
  // which Blocks take more than kHalfInputRows is up to them (BlockFootprint::half_input_rows).
  MetalOps(CommandStream& stream, const Kernels& kernels, WeightSource weights,
           bool half_inputs = false)
      : stream_(stream), k_(kernels), weights_(weights), half_inputs_(half_inputs) {}
  static constexpr uint32_t kHalfInputRows = 2;     // every Block takes this many
  static constexpr uint32_t kHalfInputRowsMax = 4;  // the kernels of Kernels have this many
  MetalOps(const MetalOps&) = delete;
  MetalOps& operator=(const MetalOps&) = delete;

  // y[rows, width] = table[tokens[r]]
  void embed(BufView tokens, const format::WeightRef& table, uint32_t vocab, BufView y,
             uint32_t rows, uint32_t width);
  // y[rows, n] = x[rows, k] . W^T (row strides k and n). A sliced W may store longer rows than k.
  void matmul(BufView x, const format::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
              uint32_t k, Input input = Input::kMatmul);
  // The same with a matrix of its own for every part of a row: x[rows, groups, in_part] ->
  // y[rows, groups, g.rows].
  void grouped_matmul(BufView x, const format::MatrixPart& w, const format::GroupedShape& g,
                      BufView y, uint32_t rows, Input input = Input::kMatmul);
  // RMSNorm of `rows` contiguous rows of `width`; x == y is allowed.
  void rmsnorm(BufView x, BufView y, const format::WeightRef& w, NormSpec norm, uint32_t rows,
               uint32_t width);
  // x += delta, then y = RMSNorm(x), in one dispatch.
  void add_rmsnorm(BufView x, BufView delta, BufView y, const format::WeightRef& w, NormSpec norm,
                   uint32_t rows, uint32_t width);
  // x[rows, width] += b
  void add_bias(BufView x, const format::WeightRef& b, uint32_t rows, uint32_t width);
  // x[rows, width] *= sigmoid(gate), whose rows are gate_stride apart. x: a matmul input.
  void sigmoid_gate(BufView x, BufView gate, uint32_t rows, uint32_t width, uint32_t gate_stride);
  // out[rows, width] = silu(gate) * up, with gate_up rows [gate | up] of 2 * width
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width);
  // out[rows, width] = max(x, 0)^2, a matmul input: x == out only with more than kHalfInputRowsMax.
  void relu2(BufView x, BufView out, uint32_t rows, uint32_t width);
  // Quantized weights as int8 rows for a unit that takes its weights at run time: all of `w`
  // (`k` columns), or the matrices of `n` picked experts, stacked, from `picked` on.
  void unpack(const format::MatrixRef& w, uint32_t k, const Int8Rows& y);
  void unpack_experts(const format::MatrixPart& w, BufView picked, uint32_t n, const Int8Rows& y);
  // x[n] += y[n]
  void add(BufView x, BufView y, uint32_t n);
  // Hand-over to and from the Neural Engine, whose surfaces are f16 with one row of `stride`
  // elements per channel: y[c, t] = x[t, c]. from_channel_rows() writes the
  // first `channels` values of tokens that are `x_stride` values apart.
  void to_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  void from_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride,
                         uint32_t x_stride);
  // Draws one token from the logits row at `logits` on the GPU (ADR-008 ⑤) and writes its id to
  // out_token[0]. `scratch` holds SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K SdxCand.
  void sample(BufView logits, BufView scratch, BufView out_token, const SdxSampleParams& params);

  // For the ops of a family (OpFamily), which are functions of their own.
  OpEncoder* begin(const char* op, uint64_t bytes = 0, uint64_t flops = 0, bool beside = false) {
    return stream_.begin(op, bytes, flops, beside);
  }
  void yield() { stream_.yield(); }
  template <typename FamilyKernels>
  [[nodiscard]] const FamilyKernels& kernels(const OpFamily& family) const {
    return *static_cast<const FamilyKernels*>(k_.of(family));
  }
  [[nodiscard]] const MatmulKernels& matmul_kernels(const format::MatrixPart& w) const {
    return w.shape < k_.shaped.size() ? k_.shaped[w.shape]
                                      : k_.generic[format::index_of(w.w.dtype)];
  }
  // The one of these for rows that are too few for `gemm`.
  [[nodiscard]] const MatmulKernel& few_rows(const MatmulKernels& kernels, uint32_t rows) const;
  [[nodiscard]] bool half_inputs() const { return half_inputs_; }
  // Where a matmul input that starts at `v` has its value `at`: for ops that write one in parts.
  [[nodiscard]] BufView input_at(BufView v, uint64_t at) const {
    return v.bytes_at(at * (half_inputs_ ? sizeof(uint16_t) : sizeof(float)));
  }
  // An absent one is at 0: bound, but never read.
  [[nodiscard]] BufView weight(const format::WeightRef& w) const { return weights_.at(w.offset); }
  // All planes of a matrix, as every kernel for a dtype expects them. `first`: the weight to start
  // at, the beginning of a row.
  void bind_weight(OpEncoder* e, const format::WeightRef& w, uint64_t elements, uint64_t first = 0);
  // cos and sin of every angle at `pos`, kept for the layers to come.
  const SdxRotation& rotation(BufView inv_freq, uint32_t n, uint32_t pos);
  // Threadgroup for an elementwise kernel over rows of `width` threads.
  [[nodiscard]] MTL::Size line(uint32_t width) const;

 private:
  // The product with one stored matrix, or stack of them: y starts at its first output column.
  // `beside`: as in CommandStream::begin().
  void product(BufView x, const format::MatrixPart& w, BufView y, const SdxMatmulParams& p,
               Input input, bool beside = false);
  OpEncoder* begin_unpack(const format::WeightRef& w, uint64_t bytes);
  void channel_rows(MTL::ComputePipelineState* pso, const char* name, BufView x, BufView y,
                    uint32_t tokens, uint32_t channels, uint32_t stride, uint32_t x_stride);

  CommandStream& stream_;
  const Kernels& k_;
  WeightSource weights_;
  bool half_inputs_;
  struct Rotation {
    const MTL::Buffer* buf = nullptr;  // of the inverse frequencies
    uint64_t offset = 0;
    uint32_t pos = 0;
    SdxRotation values;
  };
  std::array<Rotation, 2> rotations_{};  // global and windowed layers differ in their frequencies
  uint32_t next_rotation_ = 0;
};

}  // namespace sydrix::backends::metal
