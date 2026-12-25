#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "backends/metal/buf_view.hpp"
#include "backends/metal/chip_profile.hpp"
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

// A mixture-of-experts FFN (k_moe.metal). The last n_shared of the n_experts stacked matrices are
// not up to the router: they take the last n_shared of a token's top_k entries.
struct MoeSpec {
  uint32_t n_experts = 0;
  uint32_t top_k = 0;
  uint32_t hidden = 0;
  uint32_t inter = 0;  // units of one expert
  // The router, see SdxMoeParams.
  uint32_t n_shared = 0;
  bool norm_topk = false;
  bool sigmoid = false;
  uint32_t groups = 1;
  uint32_t groups_used = 1;
  float scale = 1.0F;
  // Bit e: expert e is left out of moe_ffn_sorted(), and another compute unit adds its share.
  std::array<uint32_t, SDX_MOE_MAX_EXPERTS / 32> absent{};
  // The busiest experts of a chunk leave their first entries to another compute unit:
  // moe_sort() picks them, moe_gather() and moe_add_picked() are the way there and back.
  uint32_t picks = 0;
  uint32_t pick_tokens = 0;
  uint32_t head = 0;  // eighths of the product with gate | up before a CommandStream::yield()
};

// Linear attention with the delta rule (k_delta_net.metal), see SdxDeltaParams. The weights are
// f32.
struct DeltaNetSpec {
  bool gated = false;  // "gated_delta_net", else "kda"
  uint32_t n_heads = 0;
  uint32_t n_qk_heads = 0;
  uint32_t taps = 0;         // of the convolutions
  float decay_floor = 0.0F;  // "kda" only
  NormSpec norm;             // of the output
  uint32_t proj_width = 0;   // values of a projected row

  // delta_net() works through the blocks of tokens in groups of at most this many bytes of them:
  // the matrices of a block are 17 KB per head, 2 KB per token and head, so 4096 tokens of a model
  // with 32 heads would take 275 MB. 16 MB is 30 blocks (240 tokens) of such a model: enough
  // threadgroups for the blocks kernel (32 x 30), the recurrence has a fixed number of them, and
  // each group costs it one read and write of S (4 MB, a quarter of what it reads of blocks).
  // Not measured; the number only has to be far from both ends.
  static constexpr uint64_t kGroupBytes = 16ULL << 20;
  [[nodiscard]] uint64_t block_bytes() const { return n_heads * sizeof(SdxDeltaBlock); }
  [[nodiscard]] uint32_t blocks_per_group() const {
    return static_cast<uint32_t>(std::max<uint64_t>(1, kGroupBytes / block_bytes()));
  }
};
struct DeltaNetWeightRefs {
  format::WeightRef conv;         // [(2 qk_heads + heads) * dim, taps]
  format::WeightRef decay_bias;   // [heads * dim], gated: [heads]
  format::WeightRef decay_scale;  // [heads]
  format::WeightRef o_norm;       // [dim]
};

// Mamba-2 (k_mamba2.metal), see SdxMambaParams. The weights are f32.
struct Mamba2Spec {
  uint32_t n_heads = 0;
  uint32_t head_dim = 0;
  uint32_t n_groups = 0;
  uint32_t taps = 0;  // of the convolutions
  NormSpec norm;      // of the output, over the heads of a group

  [[nodiscard]] uint32_t width() const { return n_heads * head_dim; }
  // Channels with a convolution: x, B and C.
  [[nodiscard]] uint32_t channels() const { return width() + 2 * n_groups * SDX_MAMBA_STATE; }
  // Scratch per started block of SDX_MAMBA_BLOCK tokens, or per token of less than a block.
  [[nodiscard]] uint64_t block_bytes() const {
    return uint64_t{n_groups} * SDX_MAMBA_BLOCK * SDX_MAMBA_BLOCK * sizeof(float);
  }
  [[nodiscard]] uint64_t token_bytes() const { return width() * sizeof(float); }
};
struct Mamba2WeightRefs {
  format::WeightRef conv;         // [channels, taps]
  format::WeightRef conv_bias;    // [channels], may be absent
  format::WeightRef decay_scale;  // [heads]
  format::WeightRef dt_bias;      // [heads]
  format::WeightRef skip;         // [heads]
  format::WeightRef o_norm;       // [width]
};

// Gated multi-head latent attention (k_latent.metal), see SdxLatentParams.
struct LatentSpec {
  uint32_t n_heads = 0;
  uint32_t q_rank = 0;
  uint32_t kv_rank = 0;
  uint32_t nope_dim = 0;
  uint32_t v_dim = 0;
  uint32_t rotary_dim = 0;
  bool neox = false;  // as QkSpec::neox
  NormSpec norm;      // of both latents
  float scale = 0.0F;

  static constexpr uint32_t kMaxTileRows = 32;
  // Attention rows (a head of a token each) per tile, for `rows` tokens, and those of all tiles.
  [[nodiscard]] uint32_t tile_rows(uint32_t rows) const {
    return rows * n_heads <= 16 ? 16 : kMaxTileRows;
  }
  [[nodiscard]] uint32_t padded_rows(uint32_t rows) const {
    const uint32_t tile = tile_rows(rows);
    return (rows * n_heads + tile - 1) / tile * tile;
  }
  // What latent_attention() needs for unfinished results: sums, then a maximum and a total per row.
  [[nodiscard]] uint64_t parts_bytes() const {
    return uint64_t{SDX_LATENT_MAX_GROUPS} * kMaxTileRows * (kv_rank + 2) * sizeof(float);
  }

  // Whether latent_attention_unfolded() is less work for `rows` tokens behind pos0 others: every
  // pair of a query and a key costs less, but every key has to be unfolded.
  [[nodiscard]] bool unfolds(uint32_t rows, uint32_t pos0) const;
  // The most tokens for which it may be more.
  [[nodiscard]] uint32_t max_folded_rows() const;
  // Of its scratch: per token, and for the matrices and a slab.
  [[nodiscard]] uint64_t unfolded_bytes_per_row() const {
    return uint64_t{n_heads} * ((nope_dim + rotary_dim) * sizeof(uint16_t) + 2 * sizeof(float));
  }
  [[nodiscard]] uint64_t unfolded_bytes_fixed() const;
};

// The format of what a product reads: that of the ops which write matmul inputs (half for few rows,
// see MetalOps::MetalOps()), or f32 in any case, as other products write it.
enum class Input : uint8_t { kMatmul, kF32 };

// Where the tokens of a chunk go: `entries` = rows * top_k pairs of a token and a chosen expert.
struct MoeRouting {
  BufView logits;   // f32 [rows, n_experts - n_shared]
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
// .sdx file.
class MetalOps {
 public:
  // half_inputs: what matmul() and the MoE ops read (the outputs of the norms, attention() and
  // swiglu()) is half in buffers laid out for f32 (sdx_half_input.h). At most kHalfInputRows rows.
  MetalOps(CommandStream& stream, const Kernels& kernels, WeightSource weights,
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
  // Fused QKV rows at positions pos0 ... -> what attention needs: QK norm (when `spec` has the
  // weights) and RoPE of every Q and K head; Q in place, K and V into the cache. The K rows of
  // `qkv` keep their projected values. Here and below `qkv` starts at the first Q head, behind
  // HeadShape::lead.
  void qk_prep(BufView qkv, const format::HeadShape& h, const QkSpec& spec, BufView inv_freq,
               const KvView& kv, uint32_t rows, uint32_t pos0);
  // qk_prep() and attention() of a single token in one dispatch, from the same arguments. False,
  // and nothing encoded, if there is no kernel for that: the caller then uses those two.
  // partials: attention_partial_bytes(), only written for long contexts.
  bool attention_token(BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                       BufView inv_freq, const KvView& kv, BufView partials, BufView out,
                       uint32_t pos, float scale, uint32_t window);
  static uint64_t attention_partial_bytes(const format::HeadShape& h);
  // Causal GQA attention of the Q heads of fused QKV rows over the last `window` positions of the
  // cache (SDX_ATTN_NO_WINDOW = all); scores are multiplied by `scale`; out [rows, q_width].
  void attention(BufView qkv, const format::HeadShape& h, const KvView& kv, BufView out,
                 uint32_t rows, uint32_t pos0, float scale, uint32_t window);
  // x[rows, width] *= sigmoid(gate), whose rows are gate_stride apart. x: a matmul input.
  void sigmoid_gate(BufView x, BufView gate, uint32_t rows, uint32_t width, uint32_t gate_stride);
  // Linear attention from `proj` rows (arch-descriptor.md §4.2, §4.5) to y[rows, heads * dim], a
  // matmul input. The carry is the state before and after these tokens, and may be the same twice.
  // fresh: no token came before. scratch: DeltaNetSpec::block_bytes() per started block of
  // SDX_DELTA_BLOCK tokens; y has room for whole blocks, too.
  void delta_net(BufView proj, const DeltaNetWeightRefs& w, BufView carry_in, BufView carry_out,
                 BufView scratch, BufView y, const DeltaNetSpec& spec, uint32_t rows, bool fresh);
  // Mamba-2 from `proj` rows (§4.6), which it overwrites, to y[rows, width], a matmul input. The
  // carry as in delta_net(). proj and y have room for whole blocks of SDX_MAMBA_BLOCK tokens;
  // scratch: Mamba2Spec::block_bytes() for each, or token_bytes() per token of less than one.
  void mamba2(BufView proj, const Mamba2WeightRefs& w, BufView carry_in, BufView carry_out,
              BufView scratch, BufView y, const Mamba2Spec& spec, uint32_t rows, bool fresh);
  // Gated multi-head latent attention of `rows` tokens at pos0 ..., whose `down` rows are query
  // latent, key latent, rotary key and gates. latent_prep(): normalizes the first into q_latent
  // [rows, q_rank], a matmul input, and the second into the cache, f16 [positions, kv_rank +
  // rotary_dim], next to the rotated third.
  void latent_prep(BufView down, const format::WeightRef& q_norm, const format::WeightRef& kv_norm,
                   BufView inv_freq, BufView cache, BufView q_latent, const LatentSpec& spec,
                   uint32_t rows, uint32_t pos0);
  // The queries as the cache is laid out, f16 [padded rows, kv_rank + rotary_dim] in tiles: from
  // `latent` [rows * heads, kv_rank] and the rotary part of q [rows, heads, nope_dim + rotary_dim].
  void latent_queries(BufView latent, BufView q, BufView inv_freq, BufView tiles,
                      const LatentSpec& spec, uint32_t rows, uint32_t pos0);
  // out[padded rows, kv_rank] = gate * softmax(scale * queries . keys) . latents, a matmul input.
  void latent_attention(BufView tiles, BufView cache, BufView down, BufView parts, BufView out,
                        const LatentSpec& spec, uint32_t rows, uint32_t pos0);
  // The same up to and including the value matrix, from q and `down`, if spec.unfolds(): out[rows,
  // heads, v_dim]. scratch: spec.unfolded_bytes_*, for `rows` rounded up to whole
  // SDX_LATENT_UNFOLDED_ROWS.
  void latent_attention_unfolded(BufView q, const format::MatrixPart& k_up_t,
                                 const format::MatrixPart& v_up, BufView inv_freq, BufView cache,
                                 BufView down, BufView scratch, BufView out, const LatentSpec& spec,
                                 uint32_t rows, uint32_t pos0);
  // out[rows, width] = silu(gate) * up, with gate_up rows [gate | up] of 2 * width
  void swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width);
  // out[rows, width] = max(x, 0)^2, a matmul input: x == out only with more than kHalfInputRows.
  void relu2(BufView x, BufView out, uint32_t rows, uint32_t width);
  // Mixture of experts. route() fills `r` for x[rows, hidden]; `router` is f32 [n_experts -
  // n_shared, hidden], `bias` (which may be absent) one value for each of its rows.
  void moe_route(BufView x, const format::WeightRef& router, const format::WeightRef& bias,
                 const MoeRouting& r, const MoeSpec& spec, uint32_t rows);
  // Whether `rows` tokens are worth sorting by expert. If not: moe_gate_up() and moe_down().
  // Otherwise: moe_sort() and moe_ffn_sorted().
  [[nodiscard]] bool moe_sorts(uint32_t rows) const;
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
  // elements per channel: y[c, t] = x[t, c], and x[t, c] += y[c, t]. from_channel_rows() writes the
  // first `channels` values of tokens that are `x_stride` values apart.
  void to_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  void from_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride,
                         uint32_t x_stride);
  void add_channel_rows(BufView x, BufView y, uint32_t tokens, uint32_t channels, uint32_t stride);
  // Draws one token from the logits row at `logits` on the GPU (ADR-008 ⑤) and writes its id to
  // out_token[0]. `scratch` holds SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K SdxCand.
  void sample(BufView logits, BufView scratch, BufView out_token, const SdxSampleParams& params);

 private:
  // The product with one stored matrix, or stack of them: y starts at its first output column.
  // `beside`: as in CommandStream::begin().
  void product(BufView x, const format::MatrixPart& w, BufView y, const SdxMatmulParams& p,
               Input input, bool beside = false);
  // Dequantizes the matrix of every head.
  void latent_weights(const format::MatrixPart& w, BufView y, const SdxLatentWeightsParams& p,
                      uint32_t heads);
  MTL::ComputeCommandEncoder* begin_unpack(const format::WeightRef& w, uint64_t bytes);
  void channel_rows(MTL::ComputePipelineState* pso, const char* name, BufView x, BufView y,
                    uint32_t tokens, uint32_t channels, uint32_t stride, uint32_t x_stride);
  // `first`: the weight to start at, the beginning of a row.
  void bind_weight(MTL::ComputeCommandEncoder* e, const format::WeightRef& w, uint64_t elements,
                   uint64_t first = 0);
  // cos and sin of every angle at `pos`, kept for the layers to come.
  const SdxRotation& rotation(BufView inv_freq, uint32_t n, uint32_t pos);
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
  WeightSource weights_;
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
