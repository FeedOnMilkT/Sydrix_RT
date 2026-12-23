#pragma once

#include <cstdint>

#include "backends/metal/chip_profile.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/metal_device.hpp"
#include "common/sdx_shared.h"
#include "format/weight_ref.hpp"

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

// What happens to Q and K heads between the projection and attention.
struct QkSpec {
  format::WeightRef q_norm, k_norm;  // [head_dim] each; absent = no QK norm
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

// The operator layer (ADR-005 B): encodes one op per call into a CommandStream. It knows tensors,
// kernels and launch geometry, never models — Blocks and the layer loop compose ops. Lives for one
// forward pass, like the stream it writes to. Activations are f32, weights live in the mapped
// .sdx buffer.
class MetalOps {
 public:
  MetalOps(CommandStream& stream, const Kernels& kernels, MTL::Buffer* weights,
           const ChipProfile& profile)
      : stream_(stream), k_(kernels), weights_(weights), profile_(profile) {}
  MetalOps(const MetalOps&) = delete;
  MetalOps& operator=(const MetalOps&) = delete;

  // y[rows, width] = table[tokens[r]]
  void embed(BufView tokens, const format::WeightRef& table, uint32_t vocab, BufView y,
             uint32_t rows, uint32_t width);
  // y[rows, n] = x[rows, k] . W^T (row strides k and n). A sliced W may store longer rows than k.
  void matmul(BufView x, const format::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
              uint32_t k);
  // RMSNorm of `rows` contiguous rows of `width`; x == y is allowed.
  void rmsnorm(BufView x, BufView y, const format::WeightRef& w, NormSpec norm, uint32_t rows,
               uint32_t width);
  // x += delta, then y = RMSNorm(x), in one dispatch.
  void add_rmsnorm(BufView x, BufView delta, BufView y, const format::WeightRef& w, NormSpec norm,
                   uint32_t rows, uint32_t width);
  // x[rows, width] += b
  void add_bias(BufView x, const format::WeightRef& b, uint32_t rows, uint32_t width);
  // Fused QKV rows at positions pos0 ... -> what attention needs: QK norm (when `spec` has the
  // weights) and RoPE of every Q and K head; Q in place, K and V into the cache. The K rows of
  // `qkv` keep their projected values.
  void qk_prep(BufView qkv, const format::HeadShape& h, const QkSpec& spec, BufView inv_freq,
               const KvView& kv, uint32_t rows, uint32_t pos0);
  // Causal GQA attention of the Q heads of fused QKV rows over the cache; out [rows, q_width].
  void attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                 uint32_t rows, uint32_t pos0);
  // out[rows, width] = silu(gate) * up, with gate_up rows [gate | up] of 2 * width
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width);
  // x[n] += y[n]
  void add(BufView x, BufView y, uint32_t n);
  // Hand-over to and from the Neural Engine, whose surfaces are f16 with one row of `stride`
  // elements per channel: y[c, t] = x[t, c], and x[t, c] += y[c, t].
  void to_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  void from_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  void add_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  // Draws one token from the logits row at `logits` on the GPU (ADR-008 ⑤) and writes its id to
  // out_token[0]. `scratch` holds SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K SdxCand.
  void sample(BufView logits, BufView scratch, BufView out_token, const SdxSampleParams& params);

 private:
  void channel_rows(MTL::ComputePipelineState* pso, const char* name, BufView x, BufView y,
                    uint32_t tokens, uint32_t channels, uint32_t stride);
  // `first`: the weight to start at, the beginning of a row.
  void bind_weight(MTL::ComputeCommandEncoder* e, const format::WeightRef& w, uint64_t elements,
                   uint64_t first = 0);
  // Threadgroup for an elementwise kernel over rows of `width` threads.
  [[nodiscard]] MTL::Size line(uint32_t width) const;

  CommandStream& stream_;
  const Kernels& k_;
  MTL::Buffer* weights_;
  const ChipProfile& profile_;
};

}  // namespace sydrix::backends::metal
