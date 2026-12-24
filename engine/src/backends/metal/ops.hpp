#pragma once

#include <array>
#include <cstdint>
#include <span>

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

// One layer's f16 KV cache: K and V each [n_kv_heads, capacity, head_dim], position p at
// p % capacity. What attention() reads must not have been overwritten yet.
struct KvView {
  BufView k;
  BufView v;
  uint32_t capacity = 0;
};

// A mixture-of-experts FFN (k_moe.metal).
struct MoeSpec {
  uint32_t n_experts = 0;
  uint32_t top_k = 0;
  uint32_t hidden = 0;
  uint32_t inter = 0;  // units of one expert
  bool norm_topk = false;
  // Bit e: expert e is left out of moe_ffn_sorted(), and another compute unit adds its share.
  std::array<uint32_t, SDX_MOE_MAX_EXPERTS / 32> absent{};
  // The busiest experts of a chunk leave their first entries to another compute unit:
  // moe_sort() picks them, moe_gather() and moe_add_picked() are the way there and back.
  uint32_t picks = 0;
  uint32_t pick_tokens = 0;
  uint32_t head = 0;  // eighths of the product with gate | up before a CommandStream::yield()
};

// Where the tokens of a chunk go: `entries` = rows * top_k pairs of a token and a chosen expert.
struct MoeRouting {
  BufView logits;   // f32 [rows, n_experts]
  BufView experts;  // uint32 [entries]
  BufView probs;    // f32 [entries]
  // Filled by moe_sort() only.
  BufView order;   // uint32 [entries]: sorted by expert
  BufView place;   // uint32 [entries]: its inverse
  BufView tiles;   // SdxMoeTile, sdx_moe_tiles_at(entries, n_experts, SDX_GEMM_SHAPES) of them
  BufView grids;   // indirect dispatch grids, see SDX_MOE_GRID_*
  BufView picked;  // SdxMoeTile [MoeSpec::picks]
  static constexpr uint32_t kGridBytes = 3 * sizeof(uint32_t);
  static constexpr uint32_t kGridsBytes = SDX_MOE_GRID_SETS * SDX_GEMM_SHAPES * kGridBytes;
};

// Where unpack() writes weight rows: int8 rows of `stride` bytes, and one f16 scale per row every
// `scale_stride` elements. w = rows / 256 * scales.
struct Int8Rows {
  BufView rows;
  BufView scales;
  uint32_t stride = 0;
  uint32_t scale_stride = 0;
};

// Surfaces of another compute unit, f16 in channel rows: [experts, channels, tokens].
struct ExpertRows {
  BufView rows;
  uint32_t stride = 0;
  uint32_t experts = 0;     // of one call
  uint32_t first_pick = 0;  // the first of them in MoeRouting::picked
  float shrink = 1.0F;      // the results are smaller by this factor, to stay in range
};

// The operator layer (ADR-005 B): encodes one op per call into a CommandStream. It knows tensors,
// kernels and launch geometry, never models — Blocks and the layer loop compose ops. Lives for one
// forward pass, like the stream it writes to. Activations are f32, weights live in the mapped
// .sdx buffer.
class MetalOps {
 public:
  // half_inputs: what matmul() and the MoE ops read (the outputs of the norms, attention() and
  // swiglu()) is half in buffers laid out for f32 (sdx_half_input.h). At most kHalfInputRows rows.
  MetalOps(CommandStream& stream, const Kernels& kernels, MTL::Buffer* weights,
           const ChipProfile& profile, bool half_inputs = false)
      : stream_(stream),
        k_(kernels),
        weights_(weights),
        profile_(profile),
        half_inputs_(half_inputs) {}
  static constexpr uint32_t kHalfInputRows = 2;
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
  // qk_prep() and attention() of a single token in one dispatch, from the same arguments. False,
  // and nothing encoded, if there is no kernel for that: the caller then uses those two.
  bool attention_token(BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                       BufView inv_freq, const KvView& kv, BufView out, uint32_t pos, float scale,
                       uint32_t window);
  // Causal GQA attention of the Q heads of fused QKV rows over the last `window` positions of the
  // cache (SDX_ATTN_NO_WINDOW = all); scores are multiplied by `scale`; out [rows, q_width].
  void attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                 uint32_t rows, uint32_t pos0, float scale, uint32_t window);
  // out[rows, width] = silu(gate) * up, with gate_up rows [gate | up] of 2 * width
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width);
  // Mixture of experts. route() fills `r` for x[rows, hidden]; `router` is f32 [n_experts, hidden].
  void moe_route(BufView x, const format::WeightRef& router, const MoeRouting& r,
                 const MoeSpec& spec, uint32_t rows);
  // Whether `rows` tokens are worth sorting by expert. If not: moe_gate_up() and moe_down().
  // Otherwise: moe_sort() and moe_ffn_sorted().
  [[nodiscard]] bool moe_sorts(const format::MatrixPart& gate_up, const MoeSpec& spec,
                               uint32_t rows) const;
  // act[entries, inter] = p * silu(gate x) * up x, then out[rows, hidden] = sum of down act.
  void moe_gate_up(BufView x, const format::MatrixPart& gate_up, const MoeRouting& r, BufView act,
                   const MoeSpec& spec, uint32_t rows);
  void moe_down(BufView act, const format::MatrixPart& down, const MoeRouting& r, BufView out,
                const MoeSpec& spec, uint32_t rows);
  void moe_sort(const MoeRouting& r, const MoeSpec& spec, uint32_t rows);
  // For another compute unit that has the shares of `experts`: how likely each token goes to each
  // of them (0: not chosen), f16 [experts, stride] in channel rows.
  void moe_channel_rows(const MoeRouting& r, std::span<const uint32_t> experts, BufView y,
                        const MoeSpec& spec, uint32_t rows, uint32_t stride);
  // The whole FFN after moe_sort(). act: f32 [entries, inter], results: f32 [entries, hidden].
  void moe_ffn_sorted(BufView x, const format::MatrixPart& gate_up, const format::MatrixPart& down,
                      const MoeRouting& r, BufView act, BufView results, BufView out,
                      const MoeSpec& spec, uint32_t rows);
  // For the unit that has picked experts, after moe_sort(): the activations of their entries, and
  // out[rows, hidden] += its results times the probabilities.
  void moe_gather(BufView x, const MoeRouting& r, const ExpertRows& y, const MoeSpec& spec,
                  uint32_t rows);
  void moe_add_picked(const ExpertRows& y, const MoeRouting& r, BufView out, const MoeSpec& spec,
                      uint32_t rows);
  // Quantized weights as int8 rows for a unit that takes its weights at run time: all of `w`
  // (`k` columns), or the matrices of `n` picked experts, stacked, from `picked` on.
  void unpack(const format::MatrixRef& w, uint32_t k, const Int8Rows& y);
  void unpack_experts(const format::MatrixPart& w, BufView picked, uint32_t n, const Int8Rows& y);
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
  MTL::ComputeCommandEncoder* begin_unpack(const format::WeightRef& w, uint64_t bytes);
  void channel_rows(MTL::ComputePipelineState* pso, const char* name, BufView x, BufView y,
                    uint32_t tokens, uint32_t channels, uint32_t stride);
  // `first`: the weight to start at, the beginning of a row.
  void bind_weight(MTL::ComputeCommandEncoder* e, const format::WeightRef& w, uint64_t elements,
                   uint64_t first = 0);
  // cos and sin of every angle at `pos`, kept for the layers to come.
  const SdxRotation& rotation(BufView inv_freq, uint32_t pos);
  // Simdgroups per threadgroup that scan `keys` cached keys, not more than `most`.
  [[nodiscard]] uint32_t attention_decode_sgs(uint32_t keys, uint32_t most) const;
  // The kernel for rows that are too few for `gemm`.
  [[nodiscard]] const MatmulKernel& few_rows(const MatmulKernels& kernels, uint32_t rows) const;
  // The products of all entries with the experts stacked in `w`: few tokens entry by entry, or the
  // tiles of a sorted chunk. `reads`: experts read, for the profile.
  void moe_gemv(format::MatrixUse use, const format::MatrixPart& w, BufView x, BufView y,
                const MoeRouting& r, const MoeSpec& spec, uint32_t rows);
  // `grids`: SDX_MOE_GRID_*.
  void moe_gemm(uint32_t grids, const format::MatrixPart& w, BufView x, BufView y,
                const MoeRouting& r, const MoeSpec& spec, uint32_t rows);
  MTL::ComputeCommandEncoder* begin_experts(const MatmulKernel& kernel, uint32_t reads,
                                            const format::MatrixPart& w, BufView x, BufView y,
                                            const MoeSpec& spec, uint32_t rows);
  // Threadgroup for an elementwise kernel over rows of `width` threads.
  [[nodiscard]] MTL::Size line(uint32_t width) const;

  CommandStream& stream_;
  const Kernels& k_;
  MTL::Buffer* weights_;
  const ChipProfile& profile_;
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
